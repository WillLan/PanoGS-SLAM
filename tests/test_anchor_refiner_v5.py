"""Config-gated v5 voxel-anchor refiner (docs/system_plan_v5_2026-12-08.md, section 6).

Synthetic tensors and the synthetic renderer only.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from models.spherical_anchor_refiner_v5 import (
    GRADIENT_FEATURE_DIM,
    NEIGHBOUR_SLOTS,
    UPDATE_DIM,
    AnchorRefinerV5Config,
    GradientMoments,
    NeighbourAttentionAnchorRefiner,
    VoxelAnchorStage3ModelV5,
    anchor_neighbour_slots,
    anchor_photometric_gradients,
    apply_anchor_update,
    build_voxel_anchor_stage3_model,
    gradient_features,
    ray_aligned_basis,
    split_update,
)
from models.spherical_selfi_gaussian_head import SphericalSelfiGaussianHead
from models.spherical_voxel_anchor_refiner import (
    AnchorErrorPoolOutput,
    VoxelAnchorConfig,
    VoxelAnchorStage3Model,
    voxelize_per_pixel_gaussians,
)
from tests.test_stage3_voxel_anchor_refiner_wid3r import _smoke_config, _window_dataset

V5 = {"architecture": "neighbour_attention", "iterations": 4, "v5": {"latent_dim": 32, "max_iterations": 6}}


def _anchors(*, views: int = 3, height: int = 8, width: int = 16, far: bool = False, config: VoxelAnchorConfig | None = None):
    torch.manual_seed(11)
    features = torch.randn(1, views, 24, height, width)
    images = torch.rand(1, views, 3, height, width)
    depth = torch.full((1, views, 1, height, width), 2.0) + torch.rand(1, views, 1, height, width)
    if far:
        # Depths from 2 to 30 units cross three voxel tiers.
        depth = depth * torch.linspace(1.0, 12.0, width).view(1, 1, 1, 1, width)
    poses = torch.eye(4).view(1, 1, 4, 4).repeat(1, views, 1, 1)
    poses[0, :, 0, 3] = torch.arange(views).float() * 0.1
    head = SphericalSelfiGaussianHead(channels=(8, 16, 24, 32), mlp_hidden_dim=16)
    with torch.no_grad():
        observation = head(features, images, depth, poses)
    config = config or VoxelAnchorConfig(use_resnet_error=False, pretrained_resnet=False)
    return voxelize_per_pixel_gaussians(observation, features, images, config, valid_mask=observation.valid_mask), images


def _error(anchors, *, feedback: bool = True) -> AnchorErrorPoolOutput:
    count = anchors.num_anchors
    return AnchorErrorPoolOutput(
        feature=torch.randn(count, 32),
        raw_statistics=torch.zeros(count, 1),
        has_feedback=torch.full((count,), feedback, dtype=torch.bool),
        coverage=torch.full((count, 1), 0.5),
    )


def test_config_gates() -> None:
    default = VoxelAnchorConfig.from_mapping({})
    assert default.architecture == "gru_mlp" and default.v5 is None and default.max_log_scale_growth is None
    assert isinstance(build_voxel_anchor_stage3_model(VoxelAnchorConfig(use_resnet_error=False, pretrained_resnet=False)), VoxelAnchorStage3Model)
    with pytest.raises(ValueError):
        VoxelAnchorConfig(iterations=6)  # the original refiner has exactly three iterations
    with pytest.raises(ValueError):
        VoxelAnchorConfig(v5={"latent_dim": 32})
    with pytest.raises(ValueError):
        VoxelAnchorStage3Model(VoxelAnchorConfig(architecture="neighbour_attention"))
    config = VoxelAnchorConfig.from_mapping({**V5, "use_resnet_error": False, "pretrained_resnet": False, "max_log_scale_growth": 1.2})
    model = build_voxel_anchor_stage3_model(config)
    assert isinstance(model, VoxelAnchorStage3ModelV5) and model.v5.latent_dim == 32
    with pytest.raises(ValueError):
        build_voxel_anchor_stage3_model(VoxelAnchorConfig.from_mapping({**V5, "iterations": 7, "use_resnet_error": False, "pretrained_resnet": False}))
    with pytest.raises(ValueError):
        AnchorRefinerV5Config.from_mapping({"latent": 3})
    with pytest.raises(ValueError):
        AnchorRefinerV5Config.from_mapping({"trust": {"position": 0.1}})
    assert AnchorRefinerV5Config.from_mapping({"trust": {"opacity": 0.5}}).trust["sh_dc"] == 0.15
    # The scale ceiling of a merged anchor follows max_log_scale_growth.
    plain, _ = _anchors()
    grown, _ = _anchors(config=config)
    torch.testing.assert_close(grown.max_scales, plain.max_scales * math.exp(1.2 - 0.30), rtol=1e-5, atol=1e-8)


def test_update_coordinates() -> None:
    anchors, _ = _anchors()
    basis = ray_aligned_basis(anchors.xyz)
    identity = torch.eye(3).expand_as(basis)
    torch.testing.assert_close(basis @ basis.transpose(1, 2), identity, atol=1e-5, rtol=0)
    torch.testing.assert_close(basis[:, 2], torch.nn.functional.normalize(anchors.xyz, dim=-1), atol=1e-6, rtol=0)
    count = anchors.num_anchors
    same = apply_anchor_update(anchors, torch.zeros(count, UPDATE_DIM), constrain=False)
    for name in ("xyz", "rotation", "log_scales", "opacity_logit", "sh_coefficients"):
        torch.testing.assert_close(getattr(same, name), getattr(anchors, name), atol=1e-6, rtol=0)
    update = torch.zeros(count, UPDATE_DIM)
    update[:, 2] = 0.05  # along the ray, in voxel units
    moved = apply_anchor_update(anchors, update, constrain=False)
    step = (moved.xyz - anchors.xyz).norm(dim=-1)
    torch.testing.assert_close(step, 0.05 * anchors.voxel_size[:, 0], rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(moved.xyz.norm(dim=-1) - anchors.xyz.norm(dim=-1), step, rtol=1e-3, atol=1e-6)
    # Constrained updates never leave the voxel or the scale range; inactive anchors do not move.
    big = torch.full((count, UPDATE_DIM), 5.0)
    active = torch.zeros(count, dtype=torch.bool)
    active[::2] = True
    bounded = apply_anchor_update(anchors, big, active=active)
    assert bool(((bounded.xyz - anchors.voxel_center).abs() <= 0.5 * anchors.voxel_size + 1e-6).all())
    assert bool((bounded.log_scales <= anchors.max_scales.log() + 1e-6).all())
    torch.testing.assert_close(bounded.sh_coefficients[1::2], anchors.sh_coefficients[1::2])
    assert set(split_update(big)) == {"position", "rotation", "log_scale", "opacity", "sh"}


def test_neighbour_slots_match_a_brute_force_search() -> None:
    config = VoxelAnchorConfig(
        depth_boundaries=(5.0, 12.0, 20.0), voxel_sizes=(0.5, 1.0, 2.0, 4.0), use_resnet_error=False, pretrained_resnet=False
    )
    anchors, _ = _anchors(height=12, width=24, far=True, config=config)
    slots = anchor_neighbour_slots(anchors)
    assert slots.shape == (anchors.num_anchors, NEIGHBOUR_SLOTS)
    assert int(anchors.level.max()) >= 2
    keys = {
        (int(b), int(l), *(int(v) for v in g)): index
        for index, (b, l, g) in enumerate(zip(anchors.batch_index, anchors.level, anchors.grid_coord))
    }
    offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    found_face = found_parent = 0
    for index, (b, l, g) in enumerate(zip(anchors.batch_index, anchors.level, anchors.grid_coord)):
        g = [int(v) for v in g]
        for slot, offset in enumerate(offsets):
            expected = keys.get((int(b), int(l), g[0] + offset[0], g[1] + offset[1], g[2] + offset[2]), -1)
            assert int(slots[index, slot]) == expected
            found_face += expected >= 0
        parent = keys.get((int(b), int(l) + 1, g[0] // 2, g[1] // 2, g[2] // 2), -1)
        assert int(slots[index, 6]) == parent
        found_parent += parent >= 0
    assert found_face > 0 and found_parent > 0
    assert anchor_neighbour_slots(apply_anchor_update(anchors, torch.zeros(anchors.num_anchors, UPDATE_DIM))).equal(slots)


def test_gradient_feedback_matches_finite_differences_and_is_scale_free() -> None:
    import training.train_spherical_voxel_anchor_refiner as trainer

    anchors, images = _anchors()
    renderer = trainer.SyntheticVoxelAnchorRenderer()
    target = torch.ones_like(images)  # brighter than any render

    def loss_fn(group):
        return (group.rendered - target).abs().mean()

    gradient, feedback = anchor_photometric_gradients(anchors, renderer.render_group, loss_fn)
    assert gradient.shape == (anchors.num_anchors, UPDATE_DIM) and not gradient.requires_grad
    assert not feedback.rendered.requires_grad
    parts = split_update(gradient)
    # A brighter DC colour lowers the loss; the synthetic render ignores rotation and scale.
    assert float(parts["sh"][:, :3].max()) < 0.0
    assert float(parts["rotation"].abs().max()) == 0.0 and float(parts["log_scale"].abs().max()) == 0.0
    step = torch.zeros(anchors.num_anchors, UPDATE_DIM, dtype=torch.float64)
    step[0, 10] = 1.0e-3  # first DC coefficient of anchor 0
    double = anchors.with_updates(
        **{name: getattr(anchors, name).double() for name in ("xyz", "rotation", "log_scales", "opacity_logit", "sh_coefficients", "voxel_size")}
    )
    target64 = target.double()
    numeric = (
        (renderer.render_group(apply_anchor_update(double, step, constrain=False)).rendered - target64).abs().mean()
        - (renderer.render_group(apply_anchor_update(double, -step, constrain=False)).rendered - target64).abs().mean()
    ) / 2.0e-3
    assert float(gradient[0, 10]) == pytest.approx(float(numeric), rel=1e-3)
    # Works inside no_grad (the runtime loop) and with a loss that has no graph.
    with torch.no_grad():
        again, _ = anchor_photometric_gradients(anchors, renderer.render_group, loss_fn)
    torch.testing.assert_close(again, gradient)
    none, _ = anchor_photometric_gradients(anchors, renderer.render_group, lambda group: torch.zeros(()))
    assert float(none.abs().max()) == 0.0

    moments = GradientMoments.zeros(anchors.num_anchors, device=gradient.device, dtype=gradient.dtype)
    first = moments.updated(gradient, beta1=0.9, beta2=0.999)
    features = gradient_features(gradient, first)
    assert features.shape == (anchors.num_anchors, GRADIENT_FEATURE_DIM) and bool(torch.isfinite(features).all())
    # After one step the Adam-normalised gradient is its sign.
    torch.testing.assert_close(features[:, :UPDATE_DIM], torch.sign(gradient), atol=1e-3, rtol=0)
    scaled = gradient_features(1.0e4 * gradient, moments.updated(1.0e4 * gradient, beta1=0.9, beta2=0.999))
    torch.testing.assert_close(scaled, features, atol=1e-4, rtol=1e-4)
    assert float(features[:, -1].min()) == 1.0
    second = first.updated(-gradient, beta1=0.9, beta2=0.999)
    assert second.steps == 2 and float(gradient_features(-gradient, second)[:, :UPDATE_DIM].abs().max()) < 0.2


@pytest.mark.parametrize("feedback", ["error_and_gradient", "gradient", "error"])
def test_refiner_updates_are_zero_at_init_and_bounded_by_the_trust_radii(feedback) -> None:
    torch.manual_seed(0)
    config = AnchorRefinerV5Config.from_mapping({"latent_dim": 32, "feedback": feedback})
    refiner = NeighbourAttentionAnchorRefiner(24, config)
    anchors, _ = _anchors()
    count = anchors.num_anchors
    gradient = torch.randn(count, UPDATE_DIM)
    gradient[: count // 2] = 0.0  # anchors without gradient
    moments = GradientMoments.zeros(count, device=gradient.device, dtype=gradient.dtype).updated(gradient, beta1=0.9, beta2=0.999)
    inputs = {"gradient_feature": gradient_features(gradient, moments)} if config.uses_gradient else {}
    error = _error(anchors, feedback=False)

    initial = refiner(anchors, error, iteration_index=1, **inputs)
    for name in ("xyz", "rotation", "log_scales", "opacity_logit", "sh_coefficients"):
        torch.testing.assert_close(getattr(initial.observation, name), getattr(anchors, name), atol=1e-5, rtol=0)
    assert float(initial.normalized_update_energy) == 0.0 and initial.hidden.shape == (count, 32)

    with torch.no_grad():
        refiner.direction_head[-1].weight.normal_(std=2.0)
        refiner.magnitude_head[-1].bias.fill_(8.0)
    first = refiner(anchors, error, iteration_index=0, **inputs)
    # Appearance first: iteration 0 leaves the shape alone.
    for name in ("xyz", "rotation", "log_scales"):
        torch.testing.assert_close(getattr(first.observation, name), getattr(anchors, name), atol=1e-5, rtol=0)
    later = refiner(anchors, error, iteration_index=1, hidden=first.hidden, **inputs)
    moved = later.observation
    if feedback == "error":
        # No feedback at all: nothing may move.
        torch.testing.assert_close(moved.sh_coefficients, anchors.sh_coefficients)
        return
    active = gradient.abs().sum(dim=-1) > 0
    assert float((moved.sh_coefficients - anchors.sh_coefficients)[~active].abs().max()) == 0.0
    assert float((moved.xyz - anchors.xyz)[~active].abs().max()) < 1e-6
    assert float((moved.sh_coefficients - anchors.sh_coefficients)[active].abs().max()) > 1e-3
    trust = config.trust
    basis = ray_aligned_basis(anchors.xyz)
    offset = torch.einsum("nkd,nd->nk", basis, moved.xyz - anchors.xyz) / anchors.voxel_size
    # Keeping a centre inside its voxel clips world axes, which can only shorten the step.
    assert float(offset.norm(dim=-1).max()) <= math.hypot(trust["position_tangent"], trust["position_radial"]) + 1e-4
    raw = refiner._bounded_update(torch.randn(64, UPDATE_DIM) * 50.0, torch.full((64, 7), 20.0), 1)
    assert float(raw[:, :2].norm(dim=-1).max()) <= trust["position_tangent"] + 1e-5
    assert float(raw[:, 2].abs().max()) <= trust["position_radial"] + 1e-5
    assert float(raw[:, 3:6].norm(dim=-1).max()) <= math.radians(trust["rotation_deg"]) + 1e-6
    assert float((moved.log_scales - anchors.log_scales).abs().max()) <= trust["log_scale"] + 1e-5
    assert float((moved.opacity_logit - anchors.opacity_logit).abs().max()) <= trust["opacity"] + 1e-5
    delta_sh = (moved.sh_coefficients - anchors.sh_coefficients).abs()
    assert float(delta_sh[:, 0].max()) <= trust["sh_dc"] + 1e-5 and float(delta_sh[:, 1:].max()) <= trust["sh_ac"] + 1e-5
    assert 0.0 < float(later.aux["low_visibility_energy"]) <= float(later.normalized_update_energy) + 1e-6
    (later.normalized_update_energy + moved.sh_coefficients.sum()).backward()
    grads = [p.grad for p in refiner.blocks.parameters()]
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
    with pytest.raises(ValueError):
        refiner(anchors, error, iteration_index=config.max_iterations, **inputs)
    joint = NeighbourAttentionAnchorRefiner(24, AnchorRefinerV5Config.from_mapping({"latent_dim": 32, "feedback": feedback, "update_schedule": "joint"}))
    with torch.no_grad():
        joint.direction_head[-1].weight.normal_(std=2.0)
    assert not torch.allclose(joint(anchors, error, iteration_index=0, **inputs).observation.xyz, anchors.xyz)


def test_stage_bookkeeping_helpers() -> None:
    import training.train_spherical_voxel_anchor_refiner as trainer

    assert trainer.refiner_stage_weights({"loss": {}}, 3, legacy=True) == [0.64, 0.8, 1.0]
    assert trainer.refiner_stage_weights({"loss": {}}, 3, legacy=False) == pytest.approx([0.64, 0.8, 1.0])
    assert trainer.refiner_stage_weights({"loss": {"stage_weight_decay": 0.5}}, 2, legacy=False) == [0.5, 1.0]
    with pytest.raises(ValueError):
        trainer.refiner_stage_weights({"loss": {"stage_weights": [1.0]}}, 3, legacy=True)
    for iterations in range(1, 9):
        labels = [trainer.refiner_stage_labels(k, iterations) for k in range(iterations)]
        assert sorted(sum(labels, [])) == [1, 2, 3]
        assert 1 in labels[0] and 3 in labels[-1]
    assert [trainer.refiner_stage_labels(k, 6) for k in range(6)] == [[1], [], [2], [], [], [3]]
    config = VoxelAnchorConfig.from_mapping({**V5, "use_resnet_error": False, "pretrained_resnet": False})
    v5 = trainer.build_trainable_model(config)
    legacy = trainer.build_trainable_model(VoxelAnchorConfig(use_resnet_error=False, pretrained_resnet=False))
    assert isinstance(legacy, trainer.VoxelAnchorTrainableModel)
    generator = torch.Generator().manual_seed(0)
    cfg = {"train": {"iterations_range": [1, 6]}}
    samples = {trainer.sample_iterations(cfg, v5, training=True, generator=generator) for _ in range(200)}
    assert samples == {1, 2, 3, 4, 5, 6}
    assert trainer.sample_iterations(cfg, v5, training=False, generator=None) == 4
    assert trainer.sample_iterations(cfg, legacy, training=True, generator=generator) == 3
    with pytest.raises(ValueError):
        trainer.sample_iterations({"train": {"iterations_range": [1, 9]}}, v5, training=True, generator=generator)


@pytest.mark.parametrize("context", [False, True])
def test_v5_refiner_trainer_smoke_on_synthetic_windows(tmp_path, monkeypatch, context) -> None:
    import training.train_spherical_voxel_anchor_refiner as trainer

    config = _smoke_config(tmp_path, context=context)
    config["train"].update({"heldout_views": 2, "pose_source": "gt_scaled", "iterations_range": [1, 4]})
    config["loss"].update({"heldout_weight": 1.0, "monotonic_weight": 0.5, "low_visibility_weight": 0.1})
    config["VoxelAnchorRefiner"].update({**V5, "geometry_cues": True, "max_log_scale_growth": 1.2})
    windows = 2 if context else 0
    monkeypatch.setattr(
        trainer,
        "build_refiner_dataset",
        lambda cfg, *, split: _window_dataset(length=2, context_windows=windows, views=6),
    )
    seen = {"iterations": []}
    original = trainer.sample_iterations

    def recording(*args, **kwargs):
        value = original(*args, **kwargs)
        seen["iterations"].append((bool(kwargs["training"]), value))
        return value

    monkeypatch.setattr(trainer, "sample_iterations", recording)
    result = trainer.train(config)
    assert result["step"] == 2
    metrics = result["metrics"]
    for key in ("final_psnr", "stage1/rgb_l1", "stage2/rgb_l1", "stage3/rgb_l1", "stage3/heldout_psnr", "stage3/low_visibility_energy", "iterations"):
        assert key in metrics and np.isfinite(metrics[key]), key
    assert any(training and 1 <= value <= 4 for training, value in seen["iterations"])
    assert any(not training and value == 4 for training, value in seen["iterations"])
    payload = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    assert any(key.startswith("refiner.blocks.") for key in payload["model"])
    assert payload["training_config"]["VoxelAnchorRefiner"]["architecture"] == "neighbour_attention"
    assert any((Path(config["train"]["output_dir"]) / "visualizations").glob("val_*.png"))


def _runtime_frontend(model):
    from frontend.spherical_selfi.runtime import SphericalSelfiWindowFrontend
    import training.train_spherical_voxel_anchor_refiner as trainer

    frontend = SphericalSelfiWindowFrontend.__new__(SphericalSelfiWindowFrontend)
    frontend.voxel_anchor_enabled = True
    frontend.voxel_anchor_config = model.config
    frontend.voxel_anchor_model = model.eval()
    frontend.voxel_anchor_renderer = trainer.SyntheticVoxelAnchorRenderer()
    frontend.head_device = torch.device("cpu")
    frontend.sky_geometry_only = True
    frontend.sky_threshold = 0.5
    frontend.voxel_anchor_last_seconds = 0.0
    frontend.refiner_iterations_override = None
    return frontend


@pytest.mark.parametrize("context", [False, True])
def test_runtime_runs_the_v5_refiner_from_inference_mode(monkeypatch, context) -> None:
    """The SLAM runtime calls the refiner under inference mode; the gradient feedback needs autograd."""

    import frontend.spherical_selfi.runtime as runtime_module

    monkeypatch.setattr(
        runtime_module, "render_voxel_anchor_group", lambda renderer, current: renderer.render_group(current)
    )
    views, height, width = 3, 8, 16
    config = VoxelAnchorConfig.from_mapping({"use_resnet_error": False, "pretrained_resnet": False, **V5})
    torch.manual_seed(5)
    model = build_voxel_anchor_stage3_model(config)
    frontend = _runtime_frontend(model)
    head = SphericalSelfiGaussianHead(channels=(8, 16, 24, 32), mlp_hidden_dim=16)
    with torch.inference_mode():
        features = torch.randn(1, views, 24, height, width)
        images = torch.rand(1, views, 3, height, width)
        depth = torch.full((1, views, 1, height, width), 2.0) + torch.rand(1, views, 1, height, width)
        poses = torch.eye(4).view(1, 1, 4, 4).repeat(1, views, 1, 1)
        observation = head(features, images, depth, poses)
        render_context = None
        if context:
            render_context = {
                "rgb": torch.rand(views, 3, height, width),
                "depth": torch.full((views, 1, height, width), 5.0),
                "alpha": torch.full((views, 1, height, width), 0.8),
            }
        reference = voxelize_per_pixel_gaussians(observation, features, images, config, valid_mask=observation.valid_mask)

        # Zero-initialised direction heads: the loop runs and leaves the anchors unchanged.
        anchors, source_views = frontend._run_voxel_anchor_refiner(
            observation, features, images, None, render_context=render_context, return_refined_render=True
        )
        assert anchors.num_anchors == reference.num_anchors and int(source_views.numel()) == anchors.num_anchors
        torch.testing.assert_close(anchors.xyz, reference.xyz)
        torch.testing.assert_close(anchors.opacity_logit, reference.opacity_logit)
        assert frontend.voxel_anchor_last_final_render is not None

        # With a non-zero update head the anchors move, and fewer iterations move them less.
        with torch.inference_mode(False):
            for parameter in model.refiner.parameters():
                if float(parameter.detach().abs().max()) == 0.0:
                    torch.nn.init.normal_(parameter, std=0.2)
        moved, _ = frontend._run_voxel_anchor_refiner(observation, features, images, None, render_context=render_context)
        assert not torch.allclose(moved.sh_coefficients, reference.sh_coefficients)
        assert all(torch.isfinite(value).all() for value in (moved.xyz, moved.sh_coefficients, moved.opacity_logit))
        frontend.refiner_iterations_override = 0
        untouched, _ = frontend._run_voxel_anchor_refiner(observation, features, images, None, render_context=render_context)
        torch.testing.assert_close(untouched.sh_coefficients, reference.sh_coefficients)


def test_neighbour_attention_is_the_same_in_chunks_and_with_repeated_empty_slots() -> None:
    from models.spherical_anchor_refiner_v5 import NeighbourAttentionBlock

    torch.manual_seed(3)
    count = 50
    block = NeighbourAttentionBlock(16, 4, 5)
    latent = torch.randn(count, 16, requires_grad=True)
    slots = torch.randint(0, count, (count, NEIGHBOUR_SLOTS))
    slots[torch.rand(count, NEIGHBOUR_SLOTS) < 0.7] = -1
    relative = torch.randn(count, NEIGHBOUR_SLOTS + 1, 5)
    whole = block(latent, slots, relative)
    (whole_gradient,) = torch.autograd.grad(whole.square().sum(), latent)
    block.chunk_size = 7
    chunked = block(latent, slots, relative)
    (chunked_gradient,) = torch.autograd.grad(chunked.square().sum(), latent)
    torch.testing.assert_close(chunked, whole, rtol=1.0e-5, atol=1.0e-6)
    torch.testing.assert_close(chunked_gradient, whole_gradient, rtol=1.0e-4, atol=1.0e-6)
    with torch.no_grad():
        torch.testing.assert_close(block(latent, slots, relative), whole, rtol=1.0e-5, atol=1.0e-6)
    # An empty slot contributes nothing, whatever anchor its clamped index points at.
    isolated = torch.full_like(slots, -1)
    alone = block(latent, isolated, relative)
    moved = latent.detach().clone()
    moved[0] += 10.0
    torch.testing.assert_close(block(moved, isolated, relative)[1:], alone[1:], rtol=1.0e-5, atol=1.0e-6)
