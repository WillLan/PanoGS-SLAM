"""Wid3R-era Stage-3 voxel-anchor refiner training additions (synthetic only).

Covers the context-window dataset adapter, pose-noise augmentation, Sim(3)
placement / capping / compositing of context anchors, the GT-depth term, the
config gates, and trainer smokes with the synthetic frozen stack and renderer.
No real data, Wid3R checkpoint or CUDA is needed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from geometry.pose import relative_c2w
from losses.spherical_voxel_anchor_refinement_loss import (
    VoxelAnchorLossWeights,
    spherical_voxel_anchor_loss,
)
from models.per_pixel_gaussian_observation import real_sh_basis
from models.spherical_selfi_gaussian_head import SphericalSelfiGaussianHead
from models.spherical_voxel_anchor_refiner import (
    VoxelAnchorConfig,
    VoxelAnchorRenderGroup,
    quaternion_to_matrix,
    voxelize_per_pixel_gaussians,
)
from training.voxel_anchor_augmentation import (
    ContextLayers,
    PoseNoiseConfig,
    cap_anchors_per_batch,
    composite_with_context,
    concat_anchor_observations,
    context_to_current_sim3,
    median_depth_ratio,
    perturb_window_poses,
    rendered_depth_gt_loss,
    rotation_from_axis_angle,
    transform_anchor_observation,
    with_render_poses,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Fake Wid3R sequence source
# ---------------------------------------------------------------------------


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class _FakeSequence:
    """Returns ``frame_num`` consecutive views of a trajectory along +X."""

    def __init__(self, frame_num: int, *, sky: bool = True) -> None:
        self.frame_num = int(frame_num)
        self.sky = bool(sky)

    def _get_views(self, index, resolution, rng, is_flip=False):
        width, height = int(resolution[0]), int(resolution[1])
        start = int(rng.integers(0, 50))
        views = []
        for k in range(self.frame_num):
            frame = start + k
            c2w = np.eye(4)
            c2w[:3, :3] = _rot_y(0.05 * frame)
            c2w[:3, 3] = [0.3 * frame + 100.0, -2.0, 5.0]
            image = np.full((3, height, width), (frame % 10) / 10.0, dtype=np.float32)
            view = {
                "img": torch.from_numpy(image),
                "depthmap": np.full((height, width), 2.0 + 0.1 * frame, dtype=np.float32),
                "valid_mask": np.ones((height, width), dtype=bool),
                "camera_pose": torch.from_numpy(c2w).float(),
                "dataset": "fake",
                "filepath": f"frame_{frame}",
            }
            if self.sky:
                sky = np.zeros((height, width), dtype=bool)
                sky[: max(1, height // 4)] = True
                view["sky_mask"] = sky
            views.append(view)
        return views


def _window_dataset(*, height=64, width=128, length=4, context_windows=0, overlap=1, sky=True, views=4):
    from data.wid3r_pano_window_dataset import Wid3RPanoWindowDataset, WindowSource, frames_per_item

    frames = frames_per_item(views, context_windows, overlap)
    return Wid3RPanoWindowDataset(
        [WindowSource("fake", _FakeSequence(frames, sky=sky), 1.0)],
        length=length,
        image_size=(height, width),
        views_per_sample=views,
        seed=3,
        context_windows=context_windows,
        context_overlap=overlap,
    )


def test_context_window_dataset_splits_one_sequence_and_anchors_on_current_view():
    from data.wid3r_pano_window_dataset import wid3r_window_collate

    dataset = _window_dataset(context_windows=2, overlap=1)
    assert dataset.frames_per_item == 10
    assert dataset.window_frame_indices() == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    item = dataset[0]
    assert item["images"].shape == (4, 3, 64, 128)
    assert item["context_images"].shape == (2, 4, 3, 64, 128)
    assert item["context_poses_c2w"].shape == (2, 4, 4, 4)
    assert item["context_depths"].shape == item["context_sky"].shape == (2, 4, 64, 128)
    assert torch.allclose(item["poses_c2w"][0], torch.eye(4), atol=1e-5)
    # Overlap frame: last view of the previous window == first current view.
    assert torch.equal(item["context_images"][1, 3], item["images"][0])
    assert torch.allclose(item["context_poses_c2w"][1, 3], torch.eye(4), atol=1e-5)
    assert torch.equal(item["context_frame_ids"][1, 3], item["frame_ids"][0])
    # Earlier frames sit behind the current one along -X of the trajectory.
    assert float(item["context_poses_c2w"][0, 0, 0, 3]) < -1.0
    assert item["sky_known"] is True and bool(item["context_sky"].any())
    batch = wid3r_window_collate([item, dataset[1]])
    assert batch["context_images"].shape == (2, 2, 4, 3, 64, 128)
    plain = _window_dataset()[0]
    assert "context_images" not in plain and plain["images"].shape == (4, 3, 64, 128)
    with pytest.raises(ValueError, match="with and without global context"):
        wid3r_window_collate([item, plain])
    with pytest.raises(ValueError, match="context_overlap"):
        _window_dataset(context_windows=1, overlap=4)


def test_window_dataset_builder_requests_the_full_context_sequence(monkeypatch):
    import data.wid3r_pano_window_dataset as module

    captured = {}

    class Source:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(module, "_resolve_source_class", lambda name, root: Source)
    config = {"views_per_sample": 4, "context_windows": 2, "context_overlap": 1, "sources": [{"class": "ParAirsim360"}]}
    dataset = module.build_wid3r_window_dataset(config, split="train", image_size=(28, 56))
    assert captured["frame_num"] == 10 and dataset.context_windows == 2
    captured.clear()
    module.build_wid3r_window_dataset({"sources": [{"class": "ParAirsim360"}]}, split="train", image_size=(28, 56))
    assert captured["frame_num"] == 4


# ---------------------------------------------------------------------------
# Pose noise
# ---------------------------------------------------------------------------


def _trajectory(batch: int = 2, views: int = 4) -> torch.Tensor:
    poses = torch.eye(4).repeat(batch, views, 1, 1)
    for b in range(batch):
        for v in range(views):
            poses[b, v, :3, :3] = torch.from_numpy(_rot_y(0.1 * v + b)).float()
            poses[b, v, :3, 3] = torch.tensor([0.5 * v + b, 0.1 * v, 0.0])
    return poses


def test_pose_noise_is_reproducible_keeps_view0_and_matches_magnitudes():
    poses = _trajectory()
    depth = torch.full((2,), 4.0)
    off = PoseNoiseConfig(enabled=False, rotation_deg=1.0)
    assert perturb_window_poses(poses, off, depth_scale=depth) is poses
    config = PoseNoiseConfig(enabled=True, rotation_deg=0.5, translation_ratio=0.01, scale_log_sigma=0.0)
    first = perturb_window_poses(poses, config, depth_scale=depth, generator=torch.Generator().manual_seed(5))
    again = perturb_window_poses(poses, config, depth_scale=depth, generator=torch.Generator().manual_seed(5))
    assert torch.equal(first, again)
    assert torch.allclose(first[:, 0], poses[:, 0], atol=1e-6)
    clean_local = relative_c2w(poses, poses[:, :1].expand_as(poses))
    noisy_local = relative_c2w(first, first[:, :1].expand_as(first))
    delta_r = clean_local[:, 1:, :3, :3].transpose(-1, -2) @ noisy_local[:, 1:, :3, :3]
    angle = torch.rad2deg(torch.arccos(((delta_r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    assert float(angle.max()) > 0.0 and float(angle.max()) < 5.0
    shift = (noisy_local[:, 1:, :3, 3] - clean_local[:, 1:, :3, 3]).norm(dim=-1)
    assert 0.0 < float(shift.max()) < 0.04 * 6  # 0.01 * depth 4 per axis, 6 sigma bound
    # Scale-only noise rescales every view-0-relative translation by one factor.
    scale_only = PoseNoiseConfig(enabled=True, scale_log_sigma=0.1)
    scaled = perturb_window_poses(poses, scale_only, depth_scale=depth, generator=torch.Generator().manual_seed(1))
    scaled_local = relative_c2w(scaled, scaled[:, :1].expand_as(scaled))
    ratio = scaled_local[:, 1:, :3, 3].norm(dim=-1) / clean_local[:, 1:, :3, 3].norm(dim=-1)
    assert torch.allclose(ratio, ratio[:, :1].expand_as(ratio), atol=1e-5)
    assert torch.allclose(scaled_local[..., :3, :3], clean_local[..., :3, :3], atol=1e-6)
    with pytest.raises(ValueError):
        PoseNoiseConfig(enabled=True, loss_poses="gt")


# ---------------------------------------------------------------------------
# Context anchors: Sim(3) placement, concat / cap, composite
# ---------------------------------------------------------------------------


def _anchors(views: int = 3, height: int = 8, width: int = 16, seed: int = 11):
    torch.manual_seed(seed)
    features = torch.randn(1, views, 24, height, width)
    images = torch.rand(1, views, 3, height, width)
    depth = torch.full((1, views, 1, height, width), 2.0) + torch.rand(1, views, 1, height, width)
    poses = torch.eye(4).view(1, 1, 4, 4).repeat(1, views, 1, 1)
    poses[0, :, 0, 3] = torch.arange(views).float() * 0.1
    head = SphericalSelfiGaussianHead(channels=(8, 16, 24, 32), mlp_hidden_dim=16)
    with torch.no_grad():
        observation = head(features, images, depth, poses)
    config = VoxelAnchorConfig(use_resnet_error=False, pretrained_resnet=False)
    return voxelize_per_pixel_gaussians(observation, features, images, config, valid_mask=observation.valid_mask)


def test_sim3_transform_moves_positions_frames_scales_and_sh_consistently():
    anchors = _anchors()
    rotation = rotation_from_axis_angle(torch.tensor([[0.2, -0.4, 0.3]], dtype=torch.float64)).float()
    scale = torch.tensor([1.7])
    translation = torch.tensor([[0.5, -1.0, 2.0]])
    transform = torch.eye(4).view(1, 4, 4).clone()
    transform[0, :3, :3] = scale[0] * rotation[0]
    transform[0, :3, 3] = translation[0]
    moved = transform_anchor_observation(anchors, transform)
    expected = scale[0] * anchors.xyz @ rotation[0].T + translation[0]
    assert torch.allclose(moved.xyz, expected, atol=1e-5)
    assert torch.allclose(moved.scaling, anchors.scaling * scale[0], rtol=1e-5)
    assert torch.allclose(moved.voxel_size, anchors.voxel_size * scale[0])
    assert torch.allclose(
        quaternion_to_matrix(moved.rotation), rotation[0] @ quaternion_to_matrix(anchors.rotation), atol=1e-5
    )
    # Camera poses move with the anchors: anchor depth seen from each camera scales by s.
    for view in range(anchors.num_views):
        before = torch.linalg.norm(anchors.xyz - anchors.local_poses_c2w[0, view, :3, 3], dim=-1)
        after = torch.linalg.norm(moved.xyz - moved.local_poses_c2w[0, view, :3, 3], dim=-1)
        assert torch.allclose(after, before * scale[0], rtol=1e-4)
    # View-dependent colour: direction d in the old frame == R d in the new frame.
    direction = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
    old = torch.einsum("dk,nkc->ndc", real_sh_basis(2, direction), anchors.sh_coefficients)
    new = torch.einsum("dk,nkc->ndc", real_sh_basis(2, direction @ rotation[0].T), moved.sh_coefficients)
    assert torch.allclose(old, new, atol=1e-4)
    assert int(moved.membership.anchor_index.numel()) == 0


def test_context_to_current_sim3_recovers_gt_geometry():
    # Context view-0 GT pose in the current GT frame, and per-window GT/pred scales.
    pose = torch.eye(4).view(1, 4, 4).clone()
    pose[0, :3, :3] = rotation_from_axis_angle(torch.tensor([[0.0, 0.3, 0.0]], dtype=torch.float64)).float()[0]
    pose[0, :3, 3] = torch.tensor([-2.0, 0.1, 0.5])
    s_ctx, s_cur = torch.tensor([3.0]), torch.tensor([2.0])
    point_gt_ctx = torch.tensor([1.0, 2.0, 4.0])
    point_gt_cur = pose[0, :3, :3] @ point_gt_ctx + pose[0, :3, 3]
    transform = context_to_current_sim3(pose, s_ctx, s_cur)
    mapped = transform[0, :3, :3] @ (point_gt_ctx / s_ctx[0]) + transform[0, :3, 3]
    assert torch.allclose(mapped, point_gt_cur / s_cur[0], atol=1e-5)


def test_concat_and_cap_keep_the_most_opaque_context_anchors():
    first = transform_anchor_observation(_anchors(seed=1), torch.eye(4).view(1, 4, 4))
    second = transform_anchor_observation(_anchors(seed=2), torch.eye(4).view(1, 4, 4))
    merged = concat_anchor_observations([first, second])
    assert merged.num_anchors == first.num_anchors + second.num_anchors
    assert merged.num_views == first.num_views + second.num_views
    capped = cap_anchors_per_batch(merged, 10)
    assert capped.num_anchors == 10
    threshold = torch.sort(merged.opacity_logit[:, 0], descending=True).values[9]
    assert bool((capped.opacity_logit[:, 0] >= threshold - 1e-6).all())
    assert cap_anchors_per_batch(merged, 10**6) is merged
    with pytest.raises(ValueError, match="provenance"):
        concat_anchor_observations([_anchors(), first])


def test_composite_uses_the_nearer_layer_and_keeps_window_depth():
    shape = (1, 1, 1, 2, 2)
    window = VoxelAnchorRenderGroup(
        rendered=torch.full((1, 1, 3, 2, 2), 0.8),
        depth=torch.tensor([[[[[1.0, 5.0], [1.0, 5.0]]]]]),
        alpha=torch.tensor([[[[[1.0, 1.0], [0.0, 0.0]]]]]),
        anchor_visibility=torch.ones(1, 1, 0, dtype=torch.bool),
        profiles={},
    )
    context = ContextLayers(rgb=torch.full((1, 1, 3, 2, 2), 0.2), depth=torch.full(shape, 2.0), alpha=torch.ones(shape))
    rgb = composite_with_context(window, context)
    assert torch.allclose(rgb[0, 0, :, 0, 0], torch.full((3,), 0.8))  # window in front
    assert torch.allclose(rgb[0, 0, :, 0, 1], torch.full((3,), 0.2))  # context in front, opaque
    # Empty window pixel: the (premultiplied) window layer adds nothing behind
    # an opaque context; with a half-transparent context it shows through.
    assert torch.allclose(rgb[0, 0, :, 1, 0], torch.full((3,), 0.2))
    half = ContextLayers(rgb=context.rgb * 0.5, depth=context.depth, alpha=torch.full(shape, 0.5))
    assert torch.allclose(composite_with_context(window, half)[0, 0, :, 0, 1], torch.full((3,), 0.1 + 0.5 * 0.8))
    moved = with_render_poses(_anchors(), torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1))
    assert moved.num_views == 2 and tuple(moved.frame_ids.shape) == (1, 2)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_rendered_depth_gt_loss_is_scale_aligned_and_alpha_gated():
    gt = torch.full((1, 2, 1, 16, 32), 6.0)
    valid = torch.ones_like(gt, dtype=torch.bool)
    alpha = torch.ones_like(gt)
    scale = torch.tensor([3.0])
    loss, absrel = rendered_depth_gt_loss(torch.full_like(gt, 2.0), alpha, gt, valid, scale)
    assert float(loss) < 1e-6 and float(absrel) < 1e-6
    loss, absrel = rendered_depth_gt_loss(torch.full_like(gt, 4.0), alpha, gt, valid, scale)
    assert abs(float(loss) - math.log(2.0)) < 1e-4 and abs(float(absrel) - 1.0) < 1e-4
    loss, _ = rendered_depth_gt_loss(torch.full_like(gt, 4.0), torch.zeros_like(alpha), gt, valid, scale)
    assert float(loss) == 0.0
    ratio = median_depth_ratio(gt, torch.full_like(gt, 2.0), valid)
    assert torch.allclose(ratio, torch.tensor([3.0]))


def test_rgb_mask_restricts_rgb_terms_and_none_keeps_legacy_values():
    torch.manual_seed(0)
    rendered = torch.rand(1, 2, 3, 8, 16)
    target = torch.rand(1, 2, 3, 8, 16)
    depth = torch.ones(1, 2, 1, 8, 16)
    valid = torch.ones_like(depth, dtype=torch.bool)
    weights = VoxelAnchorLossWeights(dssim=0.2)
    energy = torch.tensor(0.0)
    base, parts = spherical_voxel_anchor_loss(rendered, target, depth, depth, depth, valid, energy, weights=weights)
    same, _ = spherical_voxel_anchor_loss(
        rendered, target, depth, depth, depth, valid, energy, weights=weights, rgb_valid=None
    )
    assert torch.equal(base, same)
    mask = torch.zeros_like(valid)
    mask[..., 4:, :] = True
    edited = target.clone()
    edited[..., :4, :] = 1.0 - edited[..., :4, :]
    masked_a, parts_a = spherical_voxel_anchor_loss(
        rendered, target, depth, depth, depth, valid, energy, weights=VoxelAnchorLossWeights(), rgb_valid=mask
    )
    masked_b, _ = spherical_voxel_anchor_loss(
        rendered, edited, depth, depth, depth, valid, energy, weights=VoxelAnchorLossWeights(), rgb_valid=mask
    )
    assert torch.allclose(masked_a, masked_b)
    assert not torch.allclose(parts_a["rgb_l1"], parts["rgb_l1"])


# ---------------------------------------------------------------------------
# Config gates and trainer smokes
# ---------------------------------------------------------------------------


def test_augmentation_gates_default_to_the_legacy_path():
    import training.train_spherical_voxel_anchor_refiner as trainer

    config = trainer.default_config()
    settings = trainer.augmentation_settings(config)
    assert settings.legacy and settings.input_ba and not settings.context.enabled
    assert trainer._dataset_kind(config) == "omni360"
    bad = trainer.default_config()
    bad["loss"]["gt_depth"] = 0.1
    with pytest.raises(ValueError, match="gt_depth"):
        trainer.augmentation_settings(bad)
    bad = trainer.default_config()
    bad["dataset"]["kind"] = "wid3r_pano"
    bad["train"]["context_mode"] = "map_composite"
    with pytest.raises(ValueError, match="context_windows"):
        trainer.augmentation_settings(bad)
    bad["train"]["context_mode"] = "none"
    bad["dataset"]["context_windows"] = 2
    with pytest.raises(ValueError, match="context_windows"):
        trainer.augmentation_settings(bad)
    bad = trainer.default_config()
    bad["loss"]["rgb_mask"] = "non_sky"
    with pytest.raises(ValueError, match="sky"):
        trainer.augmentation_settings(bad)
    assert settings.heldout_selection == "random"
    bad = trainer.default_config()
    bad["train"]["heldout_selection"] = "middle"
    with pytest.raises(ValueError, match="heldout_selection"):
        trainer.augmentation_settings(bad)
    bad = trainer.default_config()
    bad["loss"]["rgb_mask"] = "gt_valid"
    with pytest.raises(ValueError, match="gt_valid"):
        trainer.augmentation_settings(bad)




def _smoke_config(tmp_path: Path, *, context: bool) -> dict:
    import training.train_spherical_voxel_anchor_refiner as trainer

    config = trainer.default_config()
    config["dataset"].update({"synthetic": True, "kind": "wid3r_pano", "context_windows": 2 if context else 0})
    config["renderer"] = {"backend": "synthetic"}
    config["loss"].update({"gt_depth": 0.1, "rgb_mask": "non_sky", "dssim": 0.1})
    config["train"].update(
        {
            "max_steps": 2,
            "save_interval": 1,
            "diagnostics_interval": 1,
            "val_interval": 2,
            "max_val_batches": 1,
            "output_dir": str(tmp_path / ("context" if context else "plain")),
            "input_ba": "none",
            "sky_mask": "dataset",
            "pose_noise": {"enabled": True, "rotation_deg": 0.5, "translation_ratio": 0.01, "scale_log_sigma": 0.02},
        }
    )
    config["Visualization"] = {"enabled": True, "interval": 1, "save_dir": "visualizations"}
    if context:
        config["train"]["context_mode"] = "map_composite"
        config["train"]["context"] = {
            "max_anchors": 300,
            "refine_with_model": True,
            "context_view_loss_weight": 0.5,
            "context_view_max_views": 2,
            "min_scale_pixels": 16,
        }
    return config


@pytest.mark.parametrize("context", [False, True])
def test_wid3r_refiner_trainer_smoke_on_synthetic_windows(tmp_path, monkeypatch, context):
    import training.train_spherical_voxel_anchor_refiner as trainer

    config = _smoke_config(tmp_path, context=context)
    windows = 2 if context else 0
    monkeypatch.setattr(
        trainer,
        "build_refiner_dataset",
        lambda cfg, *, split: _window_dataset(length=2, context_windows=windows),
    )
    calls = {"context": 0}
    original = trainer.build_context_map

    def counting_builder(*args, **kwargs):
        calls["context"] += 1
        result = original(*args, **kwargs)
        assert result.anchors.num_anchors <= 300
        assert result.view_images is not None and int(result.view_images.shape[1]) == 2
        return result

    monkeypatch.setattr(trainer, "build_context_map", counting_builder)
    result = trainer.train(config)
    assert result["step"] == 2
    metrics = result["metrics"]
    for key in ("final_psnr", "stage3/rgb_l1", "stage3/gt_depth", "time/step_sec"):
        assert key in metrics and np.isfinite(metrics[key]), key
    assert "ba0/accepted_ratio" not in metrics  # input_ba=none
    assert metrics["pose_noise/translation_mean"] > 0.0
    if context:
        assert calls["context"] >= 3  # 2 train windows + 1 validation window
        assert metrics["context/anchors"] > 0
        assert "stage3/context_view_l1" in metrics and "composite_final_psnr" in metrics
        assert "val/context_anchors" in metrics
    else:
        assert calls["context"] == 0 and "context/anchors" not in metrics
    output = Path(config["train"]["output_dir"])
    assert any((output / "visualizations").glob("step_*.png"))
    assert any((output / "visualizations").glob("val_*.png"))
    payload = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    assert payload["format"] == "spherical_voxel_anchor_refiner_v1" and payload["global_step"] == 2
    assert payload["training_config"]["train"]["context_mode"] == ("map_composite" if context else "none")


@pytest.mark.parametrize("context", [False, True])
def test_v3_refiner_recipe_smoke_on_synthetic_windows(tmp_path, monkeypatch, context):
    """Held-out targets, GT-scaled poses, monotonic hinge, geometry cues, split heads, head context."""

    import training.train_spherical_voxel_anchor_refiner as trainer

    config = _smoke_config(tmp_path, context=context)
    config["train"].update({"heldout_views": 2, "pose_source": "gt_scaled", "heldout_selection": "interior"})
    config["loss"].update({"heldout_weight": 1.0, "monotonic_weight": 0.5})
    config["VoxelAnchorRefiner"].update({"geometry_cues": True, "split_heads": True})
    config["head"]["context_dim"] = int(config["synthetic_adapter"]["hidden_dim"])
    config["head"]["bearing_input"] = True
    windows = 2 if context else 0
    monkeypatch.setattr(
        trainer,
        "build_refiner_dataset",
        lambda cfg, *, split: _window_dataset(length=2, context_windows=windows, views=6),
    )
    seen = {"targets": 0}
    original = trainer.build_heldout_targets

    def checking_targets(batch, inputs, targets, scale, settings, **kwargs):
        assert inputs[0] == 0 and len(inputs) == 4 and len(targets) == 2
        assert settings.heldout_selection == "interior"
        result = original(batch, inputs, targets, scale, settings, **kwargs)
        assert result.masks.any() and torch.isfinite(result.poses).all()
        seen["targets"] += 1
        return result

    monkeypatch.setattr(trainer, "build_heldout_targets", checking_targets)
    selections = []
    original_split = trainer.split_window

    def recording_split(views, targets, generator=None, *, selection="random"):
        selections.append(selection)
        return original_split(views, targets, generator, selection=selection)

    monkeypatch.setattr(trainer, "split_window", recording_split)
    result = trainer.train(config)
    assert result["step"] == 2 and seen["targets"] >= 3
    # Training windows use the interior rule, validation windows the random one.
    assert selections.count("interior") == 2 and "random" in selections
    metrics = result["metrics"]
    for key in (
        "stage3/heldout_psnr",
        "stage3/heldout_l1",
        "heldout/initial_psnr",
        "stage3/monotonic_hinge",
        "val/stage3_heldout_psnr",
    ):
        assert key in metrics and np.isfinite(metrics[key]), key
    payload = torch.load(result["checkpoint"], map_location="cpu", weights_only=False)
    state = payload["model"]
    assert any(key.startswith("refiner.position_head") for key in state)
    assert not any(key.startswith("refiner.geometry_head") for key in state)
    assert state["error_pooler.output_projection.0.weight"].shape[1] == 79


@pytest.mark.parametrize("context", [False, True])
def test_gt_valid_rgb_mask_drops_invalid_gt_pixels_from_voxelization_and_losses(tmp_path, monkeypatch, context):
    """loss.rgb_mask=gt_valid: windows without sky labels (Holo360D) still lose their invalid-GT pixels."""

    import training.train_spherical_voxel_anchor_refiner as trainer

    config = _smoke_config(tmp_path, context=context)
    config["loss"]["rgb_mask"] = "gt_valid"
    settings = trainer.augmentation_settings(config)
    assert settings.rgb_mask == "gt_valid" and not settings.legacy
    windows = 2 if context else 0

    def invalid_bottom_half(cfg, *, split):
        base = _window_dataset(length=2, context_windows=windows, sky=False)

        class Wrapped(torch.utils.data.Dataset):
            def __len__(self):
                return len(base)

            def __getitem__(self, index):
                item = dict(base[index])
                for key in ("valid", "context_valid"):
                    if key in item:
                        value = torch.as_tensor(item[key]).clone()
                        value[..., value.shape[-2] // 2 :, :] = False
                        item[key] = value
                assert item["sky_known"] is False
                return item

        return Wrapped()

    monkeypatch.setattr(trainer, "build_refiner_dataset", invalid_bottom_half)
    seen = []
    original = trainer.voxelize_per_pixel_gaussians

    def checking_voxelize(observation, features, images, voxel_config, *, valid_mask=None, **kwargs):
        assert valid_mask is not None
        mask = valid_mask.bool().reshape(*valid_mask.shape[:2], *valid_mask.shape[-2:])
        height = int(mask.shape[-2])
        seen.append(bool(mask[..., height // 2 :, :].any()))
        return original(observation, features, images, voxel_config, valid_mask=valid_mask, **kwargs)

    monkeypatch.setattr(trainer, "voxelize_per_pixel_gaussians", checking_voxelize)
    result = trainer.train(config)
    assert result["step"] == 2 and seen and not any(seen)
    assert np.isfinite(result["metrics"]["stage3/rgb_l1"])
