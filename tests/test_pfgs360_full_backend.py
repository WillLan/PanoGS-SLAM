from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backend.pano_gs.mapper import PanoGaussianMap, PanoGaussianMapper
from backend.pano_gs.pfgs360_full import (
    PFGS360FullBackend,
    affine_align_depth,
    sample_erp_with_wrap,
)
from backend.pano_gs.pose_param import PoseDelta
from frontend.pano_droid.spherical_ba import skew
from geometry.sim3 import (
    project_rotation_to_so3,
    sim3_components,
    sim3_from_components,
    so3_log,
)
from system.pano_droid_gs_slam import (
    SlamRuntimeLogger,
)
from backend.pano_gs.spherical_selfi_global import SphericalSelfiGlobalBackend


def _config() -> dict:
    return {
        "MapRepresentation": {"gaussian_parameterization": "traditional_3dgs"},
        "BackendOptimization": {"sh_degree": 2},
        "SphericalSelfiGlobalBackend": {
            "enabled": True,
            "rgb_sh_degree": 2,
            "map_optimization": {"strategy": "pfgs360_full_50_50"},
        },
        "Training": {"pfgs360_absgrad": True, "pfgs360_distloss": True},
        "Mapping": {"sky_mask_source": "heuristic"},
    }


def test_pose_delta_rebase_preserves_photometric_residual() -> None:
    pose = PoseDelta(torch.eye(4), torch.tensor([0.0, 0.0, 0.0, 0.1, 0.0, 0.0]))
    before_delta = pose.delta.detach().clone()
    new_base = torch.eye(4)
    new_base[1, 3] = 2.0
    pose.rebase(new_base, preserve_delta=True)
    assert torch.equal(pose.delta.detach(), before_delta)
    assert torch.equal(pose.canonical_pose(), new_base)
    assert not torch.equal(pose().detach(), new_base)


def test_pose_delta_effective_pose_rebase_is_render_invariant() -> None:
    base = torch.eye(4)
    pose = PoseDelta(
        base,
        torch.tensor([0.1, -0.2, 0.05, 0.02, -0.03, 0.01]),
    )
    effective = pose().detach().clone()
    new_base = torch.eye(4)
    new_base[:3, :3] = torch.tensor(
        [
            [0.9950042, -0.0998334, 0.0],
            [0.0998334, 0.9950042, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    new_base[:3, 3] = torch.tensor([1.0, 0.5, -0.25])

    pose.rebase_preserving_effective_pose(new_base)

    torch.testing.assert_close(pose(), effective, atol=2.0e-5, rtol=2.0e-5)
    torch.testing.assert_close(pose.canonical_pose(), new_base)


def test_pose_delta_near_pi_rebase_is_render_invariant() -> None:
    base = torch.eye(4)
    base[:3, 3] = torch.tensor([125.0, -80.0, 40.0])
    pose = PoseDelta(
        base,
        torch.tensor([0.1, -0.2, 0.05, 3.14, 0.0, 0.0]),
    )
    effective = pose().detach().clone()
    new_base = torch.eye(4)
    new_base[:3, 3] = torch.tensor([-75.0, 45.0, 20.0])

    pose.rebase_preserving_effective_pose(new_base)

    rebased = pose()
    relative_error = rebased @ torch.linalg.inv(effective)
    rotation_error = torch.linalg.norm(
        so3_log(relative_error[:3, :3])
    )
    translation_error = torch.linalg.norm(rebased[:3, 3] - effective[:3, 3])

    assert float(rotation_error.detach()) <= 1.0e-4
    assert float(translation_error.detach()) <= 5.0e-4
    torch.testing.assert_close(pose.canonical_pose(), new_base)


def test_so3_log_roundtrips_random_axes_near_pi() -> None:
    generator = torch.Generator().manual_seed(19)
    axes = torch.randn(128, 3, generator=generator)
    axes = torch.nn.functional.normalize(axes, dim=-1)
    angles = torch.linspace(2.9, 3.14, 128)
    rotations = torch.stack(
        [torch.matrix_exp(skew(axis * angle)) for axis, angle in zip(axes, angles)]
    )

    recovered = so3_log(rotations)
    reconstructed = torch.stack(
        [torch.matrix_exp(skew(value)) for value in recovered]
    )

    torch.testing.assert_close(
        reconstructed,
        rotations,
        atol=1.0e-6,
        rtol=1.0e-6,
    )


def test_owner_rebase_preserves_world_gaussians_and_rebases_adam() -> None:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    gaussian_map.configure_lazy_owner_transforms(True)
    reference = torch.eye(4)
    gaussian_map.set_lazy_owner_transform(2, reference, set_reference=True)
    xyz = torch.stack(
        (
            torch.arange(12),
            torch.zeros(12),
            torch.ones(12),
        ),
        dim=-1,
    ).float() * 0.02
    result = gaussian_map.append_pfgs360_points(
        xyz,
        torch.rand(12, 3),
        owner_window_id=2,
        frame_id=0,
        min_raw_points=1,
        min_unique_voxels=1,
    )
    assert result["inserted"] == 12
    old_current = torch.eye(4)
    old_current[:3, :3] = torch.tensor(
        [
            [0.9950042, -0.0998334, 0.0],
            [0.0998334, 0.9950042, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    old_current[:3, 3] = torch.tensor([0.3, -0.1, 0.2])
    gaussian_map.set_lazy_owner_transform(2, old_current)
    xyz_before = gaussian_map.get_xyz.detach().clone()
    rotation_before = gaussian_map.get_rotation.detach().clone()
    scale_before = gaussian_map.get_scaling.detach().clone()
    moments = {
        "xyz": {
            "exp_avg": torch.ones_like(gaussian_map.xyz),
            "exp_avg_sq": torch.ones_like(gaussian_map.xyz),
        },
        "rotation": {
            "exp_avg": torch.ones_like(gaussian_map.rotation),
            "exp_avg_sq": torch.ones_like(gaussian_map.rotation),
        },
        "sh_rest": {
            "exp_avg": torch.ones_like(gaussian_map.sh_rest),
            "exp_avg_sq": torch.ones_like(gaussian_map.sh_rest),
        },
    }
    new_current = torch.eye(4)
    new_current[:3, :3] = torch.tensor(
        [
            [0.9800666, 0.0, 0.1986693],
            [0.0, 1.0, 0.0],
            [-0.1986693, 0.0, 0.9800666],
        ]
    ) * 0.33
    # Large owner coordinates reproduce the float32 T @ inv(T) cancellation
    # that previously made an exact reference/current pair move the map.
    new_current[:3, 3] = torch.tensor([10000.0, -5000.0, 2500.0])
    moments_before = moments["xyz"]["exp_avg"].clone()

    stats = gaussian_map.rebase_owner_preserving_world(
        2,
        new_current,
        adam_moments=moments,
    )

    assert stats["owner_rows_rebased"] == 12
    torch.testing.assert_close(gaussian_map.get_xyz, xyz_before)
    torch.testing.assert_close(
        gaussian_map.get_rotation,
        rotation_before,
        atol=1.0e-5,
        rtol=1.0e-5,
    )
    torch.testing.assert_close(gaussian_map.get_scaling, scale_before)
    assert not torch.equal(moments["xyz"]["exp_avg"], moments_before)
    state = gaussian_map.lazy_owner_transform_state()
    torch.testing.assert_close(state["reference"][2], new_current)
    torch.testing.assert_close(state["current"][2], new_current)


def test_progressive_sh_degree_rotates_full_lazy_owner_tensor() -> None:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    gaussian_map.configure_lazy_owner_transforms(True)
    gaussian_map.set_lazy_owner_transform(2, torch.eye(4), set_reference=True)
    gaussian_map.append_pfgs360_points(
        torch.tensor([[0.0, 0.0, 2.0]]),
        torch.tensor([[0.25, 0.5, 0.75]]),
        owner_window_id=2,
        frame_id=0,
        min_raw_points=1,
        min_unique_voxels=1,
    )
    current = torch.eye(4)
    current[:3, :3] = torch.tensor(
        [
            [0.9950042, -0.0998334, 0.0],
            [0.0998334, 0.9950042, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    gaussian_map.set_lazy_owner_transform(2, current)
    gaussian_map.active_sh_degree = 1

    coefficients = gaussian_map.get_sh_coefficients
    rotation = gaussian_map._lazy_sh_rotation_matrix(
        2,
        device=coefficients.device,
        dtype=coefficients.dtype,
    )

    assert coefficients.shape == (1, 9, 3)
    assert rotation.shape == (9, 9)
    assert torch.isfinite(coefficients).all()


def test_inference_cached_sh_rotation_supports_later_joint_backward() -> None:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    gaussian_map.configure_lazy_owner_transforms(True)
    gaussian_map.set_lazy_owner_transform(2, torch.eye(4), set_reference=True)
    gaussian_map.append_pfgs360_points(
        torch.tensor([[0.0, 0.0, 2.0]]),
        torch.tensor([[0.25, 0.5, 0.75]]),
        owner_window_id=2,
        frame_id=0,
        min_raw_points=1,
        min_unique_voxels=1,
    )
    current = torch.eye(4)
    current[:3, :3] = torch.tensor(
        [
            [0.9950042, -0.0998334, 0.0],
            [0.0998334, 0.9950042, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    gaussian_map.set_lazy_owner_transform(2, current)

    with torch.inference_mode():
        inference_coefficients = gaussian_map.get_sh_coefficients
    assert torch.isfinite(inference_coefficients).all()
    # The owner slot table is built outside inference mode even when first
    # requested inside it, so the later grad-mode pass can save it.
    table = gaussian_map._owner_transform_table(
        inference_coefficients.device, inference_coefficients.dtype
    )
    assert table is not None and not table.sh.is_inference() and not table.index.is_inference()

    gaussian_map.features.grad = None
    gaussian_map.sh_rest.grad = None
    gaussian_map.get_sh_coefficients.square().sum().backward()

    assert gaussian_map.features.grad is not None
    assert gaussian_map.sh_rest.grad is not None
    assert torch.isfinite(gaussian_map.features.grad).all()
    assert torch.isfinite(gaussian_map.sh_rest.grad).all()


def test_owner_writeback_rotation_projection_preserves_implicit_scale() -> None:
    scale = torch.tensor(0.037, dtype=torch.float32)
    old_rotation = torch.tensor(
        [
            [0.99995, -0.01, 0.0],
            [0.01, 0.99995, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    correction = torch.tensor(
        [
            [0.9950042, -0.0998334, 0.0],
            [0.0998334, 0.9950042, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    old_owner = sim3_from_components(
        scale,
        project_rotation_to_so3(old_rotation),
        torch.zeros(3),
    )
    old_scale, stored_rotation, translation = sim3_components(old_owner)
    new_owner = sim3_from_components(
        old_scale,
        project_rotation_to_so3(correction @ stored_rotation),
        translation,
    )
    new_scale = sim3_components(new_owner)[0]
    log_change = (new_scale.log() - old_scale.log()).abs()

    assert float(log_change) <= 1.0e-6


def test_erp_sampler_wraps_longitude_seam() -> None:
    image = torch.arange(8, dtype=torch.float32).view(1, 1, 8)
    pixels = torch.tensor([[[-0.25, 0.0], [7.75, 0.0], [8.25, 0.0]]])
    sampled, valid = sample_erp_with_wrap(image, pixels)
    assert bool(valid.all())
    assert torch.allclose(sampled[0, 0, 0], sampled[0, 0, 1])
    assert torch.allclose(sampled[0, 0, 2], torch.tensor(0.25), atol=1.0e-6)


def test_affine_depth_alignment_recovers_scale_and_shift() -> None:
    predicted = torch.arange(1, 17, dtype=torch.float32).view(1, 4, 4)
    rendered = 1.5 * predicted + 0.25
    aligned, scale, shift, count = affine_align_depth(
        predicted, rendered, torch.ones_like(predicted, dtype=torch.bool), max_depth=100.0
    )
    assert count == 16
    assert abs(scale - 1.5) < 1.0e-5
    assert abs(shift - 0.25) < 1.0e-5
    assert torch.allclose(aligned, rendered, atol=1.0e-5)


def test_official_dia_validity_ignores_alpha_and_confidence_but_keeps_sky() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    observation = mapper.observations[0]
    observation.depth_confidence = torch.zeros(1, 4, 8)
    observation.sky_mask = torch.zeros(1, 4, 8, dtype=torch.bool)
    observation.sky_mask[:, 0, 0] = True
    depth = torch.ones(1, 4, 8)
    alpha = torch.zeros_like(depth)

    official = PFGS360FullBackend(
        mapper,
        {"validity_gate": "pfgs360_official_sky_only"},
    )._dia_valid_mask(observation, depth, alpha)
    legacy = PFGS360FullBackend(mapper)._dia_valid_mask(
        observation,
        depth,
        alpha,
    )

    assert int(official.sum()) == depth.numel() - 1
    assert not bool(official[0, 0, 0])
    assert not bool(legacy.any())


def test_official_no_semantic_dia_validity_keeps_indoor_sky_labels() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    observation = mapper.observations[0]
    observation.depth_confidence = torch.zeros(1, 4, 8)
    observation.sky_mask = torch.ones(1, 4, 8, dtype=torch.bool)
    depth = torch.ones(1, 4, 8)
    depth[:, 0, 0] = float("nan")
    alpha = torch.zeros_like(depth)

    valid = PFGS360FullBackend(
        mapper,
        {"validity_gate": "pfgs360_official_no_semantic_gate"},
    )._dia_valid_mask(observation, depth, alpha)

    assert int(valid.sum()) == depth.numel() - 1
    assert not bool(valid[0, 0, 0])


def test_pfgs360_voxel_growth_uses_traditional_3dgs_initialization() -> None:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    grid_x, grid_y = torch.meshgrid(
        torch.arange(12), torch.arange(12), indexing="ij"
    )
    xyz = torch.stack(
        [grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1
    ).float() * 0.02
    rgb = torch.rand(144, 3)
    stats = gaussian_map.append_pfgs360_points(
        xyz,
        rgb,
        owner_window_id=3,
        frame_id=7,
        voxel_size=0.01,
        min_unique_voxels=100,
    )
    assert stats["inserted"] == 144
    assert gaussian_map.anchor_count() == 144
    assert torch.allclose(
        gaussian_map.get_opacity,
        torch.full((144, 1), 0.01),
        atol=1.0e-6,
    )
    assert bool(torch.isfinite(gaussian_map.scaling).all())
    assert torch.allclose(
        torch.linalg.norm(gaussian_map.get_rotation, dim=-1),
        torch.ones(144),
        atol=1.0e-5,
    )
    assert bool((gaussian_map._anchor_owner_window_id == 3).all())
    for name in gaussian_map._anchor_metadata_names():
        assert int(getattr(gaussian_map, name).shape[0]) == gaussian_map.anchor_count()


def test_pfgs360_refine_has_no_deletion_cap_and_keeps_metadata_aligned() -> None:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    xyz = torch.stack(
        [torch.arange(120), torch.zeros(120), torch.ones(120)], dim=-1
    ).float() * 0.02
    gaussian_map.append_pfgs360_points(
        xyz,
        torch.rand(120, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    with torch.no_grad():
        gaussian_map.opacity_logit.fill_(-20.0)
    result = gaussian_map.pfgs360_refine_topology(
        torch.zeros(120), torch.zeros(120), cull_opacity=0.005
    )
    assert result["culled"] == 120
    assert gaussian_map.anchor_count() == 0
    for name in gaussian_map._anchor_metadata_names():
        assert int(getattr(gaussian_map, name).shape[0]) == 0


class _DifferentiableFakeRenderer:
    def render(
        self,
        camera,
        gaussians,
        *,
        query_values=None,
        background=None,
    ):
        height, width = int(camera.image_height), int(camera.image_width)
        count = gaussians.anchor_count()
        if count:
            viewspace = gaussians.xyz[:, :2]
            scalar = (
                viewspace.mean()
                + gaussians.get_scaling.mean()
                + gaussians.get_rotation.mean()
                + gaussians.get_opacity.mean()
                + gaussians.get_sh_coefficients.mean()
                + camera.c2w[:3, 3].mean()
            )
            rgb = torch.sigmoid(scalar).expand(3, height, width)
            depth = (1.0 + 0.01 * gaussians.get_xyz.mean()).expand(1, height, width)
            radii = torch.ones(count, device=gaussians.xyz.device)
            accum = torch.ones(count, device=gaussians.xyz.device)
        else:
            viewspace = gaussians.xyz[:, :2]
            rgb = torch.zeros(3, height, width)
            depth = torch.ones(1, height, width)
            radii = torch.zeros(0)
            accum = torch.zeros(0)
        answers = None
        if query_values is not None:
            answers = torch.zeros(count, int(query_values.shape[-1]), device=depth.device)
        return {
            "render": rgb,
            "depth": depth,
            "alpha": torch.ones(1, height, width, device=depth.device),
            "opacity": torch.ones(1, height, width, device=depth.device),
            "render_distort": torch.zeros(1, height, width, device=depth.device),
            "radii": radii,
            "accum_visible": accum,
            "query_answers": answers,
            "viewspace_points": viewspace,
        }


class _AttributedFakeRenderer(_DifferentiableFakeRenderer):
    def __init__(self, *, fail_query: bool = False) -> None:
        self.fail_query = bool(fail_query)

    def render(self, camera, gaussians, *, query_values=None):
        output = super().render(camera, gaussians, query_values=query_values)
        if query_values is not None:
            if self.fail_query:
                output["query_answers"] = None
                return output
            count = gaussians.anchor_count()
            answers = torch.zeros(count, 2, device=gaussians.xyz.device)
            answers[:120, 0] = 1.0
            answers[120:240, 1] = 1.0
            output["query_answers"] = answers
        return output


class _MaskAwareAttributedFakeRenderer(_AttributedFakeRenderer):
    def render(self, camera, gaussians, *, query_values=None):
        output = super().render(
            camera, gaussians, query_values=query_values
        )
        if query_values is not None and not bool(
            (query_values > 0.0).any()
        ):
            output["query_answers"] = torch.zeros_like(
                output["query_answers"]
            )
        return output


class _SkyOccluderAttributedFakeRenderer(_DifferentiableFakeRenderer):
    def render(self, camera, gaussians, *, query_values=None):
        output = super().render(
            camera,
            gaussians,
            query_values=query_values,
        )
        if query_values is None:
            return output
        assert int(query_values.shape[-1]) == 1
        answers = torch.zeros(
            gaussians.anchor_count(),
            1,
            device=gaussians.xyz.device,
        )
        frame_x = float(camera.c2w[0, 3].detach().cpu())
        answers[0, 0] = 1.0
        answers[1 if frame_x < 0.025 else 2, 0] = 1.0
        output["query_answers"] = answers
        output["accum_visible"] = torch.ones(
            gaussians.anchor_count(),
            device=gaussians.xyz.device,
        )
        return output


class _SkyOccluderQueryFailureFakeRenderer(_AttributedFakeRenderer):
    def render(self, camera, gaussians, *, query_values=None):
        output = super().render(
            camera,
            gaussians,
            query_values=query_values,
        )
        if query_values is not None and int(query_values.shape[-1]) == 1:
            output["query_answers"] = None
        return output


class _PartiallyVisibleFakeRenderer(_DifferentiableFakeRenderer):
    def render(
        self,
        camera,
        gaussians,
        *,
        query_values=None,
        background=None,
    ):
        output = super().render(
            camera,
            gaussians,
            query_values=query_values,
            background=background,
        )
        count = gaussians.anchor_count()
        visible = torch.zeros(count, device=gaussians.xyz.device)
        visible[: count // 2] = 1.0
        output["accum_visible"] = visible
        output["radii"] = torch.ones_like(visible)
        return output


class _PartialContributorFakeRenderer(_DifferentiableFakeRenderer):
    def render(self, camera, gaussians, *, query_values=None):
        height, width = int(camera.image_height), int(camera.image_width)
        count = gaussians.anchor_count()
        contributor_count = max(0, count - 44)
        if contributor_count:
            rows = slice(0, contributor_count)
            viewspace = gaussians.xyz[:, :2]
            scalar = (
                gaussians.xyz[rows].mean()
                + gaussians.get_scaling[rows].mean()
                + gaussians.get_rotation[rows].mean()
                + gaussians.get_opacity[rows].mean()
                + gaussians.get_sh_coefficients[rows].mean()
                + camera.c2w[:3, 3].mean()
            )
            rgb = torch.sigmoid(scalar).expand(3, height, width)
            depth = (
                1.0 + 0.01 * gaussians.xyz[rows].mean()
            ).expand(1, height, width)
        else:
            viewspace = gaussians.xyz[:, :2]
            rgb = torch.zeros(3, height, width, device=gaussians.xyz.device)
            depth = torch.ones(1, height, width, device=gaussians.xyz.device)
        accumulated = torch.zeros(count, device=gaussians.xyz.device)
        accumulated[: count // 2] = 1.0
        answers = None
        if query_values is not None:
            answers = torch.zeros(
                count,
                int(query_values.shape[-1]),
                device=gaussians.xyz.device,
            )
        return {
            "render": rgb,
            "depth": depth,
            "alpha": torch.ones(1, height, width, device=gaussians.xyz.device),
            "opacity": torch.ones(1, height, width, device=gaussians.xyz.device),
            "render_distort": torch.zeros(
                1,
                height,
                width,
                device=gaussians.xyz.device,
            ),
            "radii": torch.ones(count, device=gaussians.xyz.device),
            "accum_visible": accumulated,
            "query_answers": answers,
            "viewspace_points": viewspace,
        }


class _NoAccumulatedVisibilityFakeRenderer(_DifferentiableFakeRenderer):
    def render(self, camera, gaussians, *, query_values=None):
        output = super().render(
            camera,
            gaussians,
            query_values=query_values,
        )
        output.pop("accum_visible", None)
        return output


def _registered_mapper(renderer) -> PanoGaussianMapper:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    gaussian_map.configure_lazy_owner_transforms(True)
    gaussian_map.set_lazy_owner_transform(0, torch.eye(4), set_reference=True)
    mapper = PanoGaussianMapper(gaussian_map, renderer=renderer)
    for frame_id in range(4):
        pose = torch.eye(4)
        pose[0, 3] = 0.01 * frame_id
        mapper.register_observation_values(
            frame_id=frame_id,
            image=torch.full((3, 4, 8), 0.2 + 0.05 * frame_id),
            c2w=pose,
            inverse_depth=torch.ones(1, 4, 8),
            depth_confidence=torch.ones(1, 4, 8),
            sky_mask=torch.zeros(1, 4, 8, dtype=torch.bool),
        )
    assert mapper.prepare_spherical_selfi_window((0, 1, 2, 3)) == 4
    return mapper


def test_full_backend_runs_camera_dia_joint_and_keeps_owner_transform() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    gaussian_map = mapper.map
    owner_before = gaussian_map.lazy_owner_transform_state()
    metrics = mapper.optimize_pfgs360_full_50_50(
        window_id=0,
        frame_ids=(0, 1, 2, 3),
        new_frame_ids=(0, 1, 2, 3),
        settings={
            "camera_steps": 2,
            "joint_steps": 2,
            "min_unique_growth_voxels": 1,
            "min_raw_growth_points": 1,
            "min_reset_gaussians": 10_000,
            "min_delete_gaussians": 10_000,
            "refine_every_joint_steps": 100,
        },
    )
    assert metrics["camera_steps"] == 2
    assert metrics["joint_steps"] == 2
    assert torch.equal(mapper.pose_deltas[0].delta, torch.zeros(6))
    assert any(
        float(mapper.pose_deltas[index].delta.detach().norm()) > 0.0
        for index in (1, 2, 3)
    )
    owner_after = gaussian_map.lazy_owner_transform_state()
    assert owner_before["enabled"] == owner_after["enabled"]
    assert torch.equal(owner_before["reference"][0], owner_after["reference"][0])
    assert torch.equal(owner_before["current"][0], owner_after["current"][0])


def _seed_official_map(mapper: PanoGaussianMapper, count: int = 120) -> None:
    xyz = torch.stack(
        (
            torch.arange(count),
            torch.zeros(count),
            torch.ones(count),
        ),
        dim=-1,
    ).float() * 0.02
    result = mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(count, 3),
        owner_window_id=0,
        frame_id=0,
        min_raw_points=1,
        min_unique_voxels=1,
    )
    assert result["inserted"] == count


def test_official_initial_freezes_xyz_and_all_poses() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    _seed_official_map(mapper)
    engine = PFGS360FullBackend(
        mapper,
        {
            "sampling_policy": "pfgs360_latter_half_biased",
            "random_background": True,
        },
    )
    observations = engine._observations((0, 1, 2, 3))
    xyz_before = mapper.map.xyz.detach().clone()
    pose_before = {
        frame_id: pose.delta.detach().clone()
        for frame_id, pose in mapper.pose_deltas.items()
    }
    opacity_before = mapper.map.opacity_logit.detach().clone()

    metrics = engine._initial_stage(observations, 3, 17)

    assert metrics["initial_steps"] == 3
    assert metrics["initial_xyz_frozen"] == 1
    assert metrics["initial_pose_frozen"] == 1
    assert torch.equal(mapper.map.xyz.detach(), xyz_before)
    assert all(
        torch.equal(mapper.pose_deltas[frame_id].delta, value)
        for frame_id, value in pose_before.items()
    )
    assert all(
        mapper.pose_deltas[frame_id].delta.grad is None
        for frame_id in pose_before
    )
    assert not torch.equal(
        mapper.map.opacity_logit.detach(),
        opacity_before,
    )


def test_official_sampler_is_latter_half_biased_over_all_history() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    engine = PFGS360FullBackend(
        mapper,
        {
            "sampling_policy": "pfgs360_latter_half_biased",
            "latter_half_sample_probability": 0.7,
        },
    )
    observations = engine._observations((0, 1, 2, 3))
    schedule = engine._sampling_schedule(observations, 1000, 31)
    latter = sum(int(value.frame_id) >= 2 for value in schedule)

    assert len(schedule) == 1000
    assert 650 <= latter <= 750
    assert {int(value.frame_id) for value in schedule} == {0, 1, 2, 3}


def test_owner_pose_writeback_robust_mean_rejects_large_outlier() -> None:
    corrections = []
    for value in (0.09, 0.10, 0.11, 0.10, 8.0):
        transform = torch.eye(4)
        transform[0, 3] = value
        corrections.append(transform)

    mean = SphericalSelfiGlobalBackend._pfgs360_huber_owner_correction(
        corrections,
        iterations=5,
    )

    assert float(mean[0, 3]) == pytest.approx(0.1, abs=4.0e-3)
    torch.testing.assert_close(mean[:3, :3], torch.eye(3), atol=1.0e-6, rtol=0)


def test_official_full_tensor_does_not_mask_invisible_adam_rows() -> None:
    mapper = _registered_mapper(_PartiallyVisibleFakeRenderer())
    _seed_official_map(mapper)
    count = mapper.map.anchor_count()
    mapper._pfgs360_gaussian_moments = {
        "xyz": {
            "step": torch.tensor(1.0),
            "exp_avg": torch.ones_like(mapper.map.xyz) * 0.1,
            "exp_avg_sq": torch.ones_like(mapper.map.xyz) * 0.01,
        }
    }
    engine = PFGS360FullBackend(
        mapper,
        {
            "gaussian_update_scope": "official_full_tensor",
            "sampling_policy": "pfgs360_latter_half_biased",
            "topology_refine_enabled": False,
        },
    )
    invisible = torch.arange(count) >= count // 2
    before = mapper.map.xyz.detach().clone()

    metrics = engine._official_joint_stage(
        engine._observations((0, 1, 2, 3)),
        1,
        41,
        stage_name="joint",
        topology_steps=0,
    )

    assert metrics["joint_full_tensor_gaussians"] == 1
    assert mapper.pose_deltas[0].delta.grad is None
    assert not torch.equal(
        mapper.map.xyz.detach()[invisible],
        before[invisible],
    )


def test_official_topology_ood_is_relative_to_all_visited_cameras() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    world = torch.tensor(
        [
            [100.0, 0.0, 0.0],
            [1000.0, 0.0, 0.0],
        ]
    )
    output = mapper.map.append_pfgs360_points(
        world,
        torch.rand(2, 3),
        owner_window_id=0,
        frame_id=0,
        voxel_size=0.01,
        initial_opacity=0.5,
        min_raw_points=1,
        min_unique_voxels=1,
    )
    assert output["inserted"] == 2

    metrics = mapper.map.pfgs360_refine_topology(
        torch.zeros(2),
        torch.zeros(2),
        grad_threshold=1.0,
        cull_opacity=0.0,
        ood_distance=10.0,
        camera_centers=torch.tensor([[100.0, 0.0, 0.0]]),
        ood_chunk_size=1,
    )

    assert metrics["culled"] == 1
    assert mapper.map.anchor_count() == 1
    torch.testing.assert_close(
        mapper.map.get_xyz[0],
        world[0],
        atol=1.0e-6,
        rtol=0,
    )


def test_official_joint_refines_topology_inside_stage_every_100_steps(
    monkeypatch,
) -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    _seed_official_map(mapper)
    calls: list[int] = []

    def refine(mean_absgrad, max_radii, **kwargs):
        calls.append(int(mapper._pfgs360_joint_steps))
        mapper.map._pfgs360_last_topology_mapping = torch.arange(
            mapper.map.anchor_count(),
            dtype=torch.long,
        )
        return {
            "split": 0,
            "split_children": 0,
            "duplicate": 0,
            "culled": 0,
            "after": mapper.map.anchor_count(),
        }

    monkeypatch.setattr(mapper.map, "pfgs360_refine_topology", refine)
    engine = PFGS360FullBackend(
        mapper,
        {
            "gaussian_update_scope": "official_full_tensor",
            "sampling_policy": "pfgs360_latter_half_biased",
            "refine_every_joint_steps": 100,
        },
    )
    metrics = engine._official_joint_stage(
        engine._observations((0, 1, 2, 3)),
        200,
        43,
        stage_name="joint",
        topology_steps=200,
    )

    assert metrics["joint_steps"] == 200
    assert calls == [100, 200]


def test_official_finetune_is_exactly_10000_with_first_500_topology(
    monkeypatch,
) -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    _seed_official_map(mapper)
    captured = {}
    engine = PFGS360FullBackend(mapper)

    def stage(observations, steps, seed, **kwargs):
        captured.update(steps=steps, seed=seed, **kwargs)
        return {"finetune_steps": float(steps)}

    monkeypatch.setattr(engine, "_official_joint_stage", stage)
    metrics = engine.run_official_finetune(
        frame_ids=(0, 1, 2, 3),
        steps=10000,
        topology_steps=500,
        seed=47,
    )

    assert metrics["finetune_steps"] == 10000
    assert captured["steps"] == 10000
    assert captured["topology_steps"] == 500
    assert captured["xyz_lr_final"] == pytest.approx(1.6e-6)
    assert captured["pose_lr_final"] == pytest.approx(5.0e-6)


def test_official_failure_does_not_restore_mutated_map(monkeypatch) -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    engine = PFGS360FullBackend(
        mapper,
        {"save_recovery_checkpoints": False},
    )

    def bootstrap(observations, owner_window_id):
        _seed_official_map(mapper)
        return {"raw": 120, "unique": 120, "occupied": 0, "inserted": 120}

    def fail_initial(observations, steps, seed):
        with torch.no_grad():
            mapper.map.xyz.add_(3.0)
        raise FloatingPointError("synthetic non-finite failure")

    monkeypatch.setattr(engine, "_bootstrap", bootstrap)
    monkeypatch.setattr(engine, "_initial_stage", fail_initial)

    with pytest.raises(FloatingPointError):
        engine.run_official_chunkwise(
            frame_ids=(0, 1, 2, 3),
            new_frame_ids=(0, 1, 2, 3),
            owner_window_id=0,
            initial_steps=1,
            camera_steps=1,
            joint_steps=1,
            seed=53,
        )

    assert mapper.map.anchor_count() == 120
    assert bool((mapper.map.xyz.detach() >= 3.0).any())


def test_official_recovery_checkpoint_contains_resume_state(tmp_path) -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    _seed_official_map(mapper)
    mapper._pfgs360_official_global_step = 321
    mapper._pfgs360_official_chunk_index = 7
    mapper._pfgs360_gaussian_moments = {
        "xyz": {
            "step": torch.tensor(4.0),
            "exp_avg": torch.ones_like(mapper.map.xyz),
            "exp_avg_sq": torch.full_like(mapper.map.xyz, 2.0),
        }
    }
    mapper._pfgs360_densification_state = {
        "grad_sum": torch.arange(
            mapper.map.anchor_count(),
            dtype=torch.float32,
        )
    }
    mapper.map.active_sh_degree = 2
    engine = PFGS360FullBackend(
        mapper,
        {
            "recovery_checkpoint_dir": str(tmp_path),
            "save_recovery_checkpoints": True,
        },
    )

    path = engine._save_recovery_checkpoint("before_joint")
    assert path is not None
    state = torch.load(path, map_location="cpu", weights_only=True)

    assert state["official_stage"] == "before_joint"
    assert state["official_global_step"] == 321
    assert state["official_chunk_index"] == 7
    assert state["active_sh_degree"] == 2
    assert "xyz" in state["moments"]
    assert "grad_sum" in state["densification"]
    assert torch.is_tensor(state["torch_rng_state"])


def test_official_four_chunk_state_machine_orders_all_stages(monkeypatch) -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    engine = PFGS360FullBackend(
        mapper,
        {"save_recovery_checkpoints": False},
    )
    calls: list[str] = []

    def bootstrap(observations, owner_window_id):
        calls.append("bootstrap")
        _seed_official_map(mapper)
        return {
            "raw": 120,
            "unique": 120,
            "occupied": 0,
            "inserted": 120,
        }

    def initial(observations, steps, seed):
        calls.append("initial")
        return {"initial_steps": float(steps)}

    def camera(observations, steps, seed):
        calls.append("camera")
        return {"camera_steps": float(steps)}

    def dia(observations, new_frame_ids, owner_window_id):
        calls.append("dia")
        return {"dia_render_views": float(len(observations))}

    def joint(observations, steps, seed, **kwargs):
        calls.append("joint")
        return {"joint_steps": float(steps)}

    monkeypatch.setattr(engine, "_bootstrap", bootstrap)
    monkeypatch.setattr(engine, "_initial_stage", initial)
    monkeypatch.setattr(engine, "_camera_stage", camera)
    monkeypatch.setattr(engine, "_dia", dia)
    monkeypatch.setattr(engine, "_official_joint_stage", joint)

    active_degrees = []
    for chunk_index in range(4):
        metrics = engine.run_official_chunkwise(
            frame_ids=(0, 1, 2, 3),
            new_frame_ids=(2, 3),
            owner_window_id=2 * chunk_index,
            initial_steps=1000,
            camera_steps=500,
            joint_steps=500,
            seed=101 + chunk_index,
        )
        active_degrees.append(int(metrics["active_sh_degree"]))

    assert calls == [
        "bootstrap",
        "initial",
        "camera",
        "dia",
        "joint",
        "camera",
        "dia",
        "joint",
        "camera",
        "dia",
        "joint",
    ]
    assert active_degrees == [0, 1, 2, 2]
    assert mapper._pfgs360_official_chunk_index == 4






def test_refined_anchor_bootstrap_never_calls_raw_point_growth(monkeypatch) -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    monkeypatch.setattr(
        mapper.map,
        "append_pfgs360_points",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("refined bootstrap called raw PFGS growth")
        ),
    )
    calls = []

    def update(**kwargs):
        calls.append(kwargs["event"])
        return {"candidate": 12, "selected": 12, "inserted": 10}

    engine = PFGS360FullBackend(
        mapper,
        {"growth_source": "refined_anchor"},
        refined_anchor_update=update,
    )
    output = engine._bootstrap(engine._observations((0, 1, 2, 3)), 0)
    assert calls == ["bootstrap"]
    assert output == {"raw": 12, "unique": 12, "occupied": 0, "inserted": 10}


def test_camera_stage_changes_pose_only_and_freezes_every_gaussian_parameter() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    grid_x, grid_y = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    xyz = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    before = {
        name: getattr(mapper.map, name).detach().clone()
        for name in mapper.map._gaussian_parameter_names()
    }
    engine = PFGS360FullBackend(mapper)
    metrics = engine._camera_stage(engine._observations((0, 1, 2, 3)), 2, 123)
    assert metrics["camera_steps"] == 2
    for name, expected in before.items():
        assert torch.equal(getattr(mapper.map, name).detach(), expected), name
    assert torch.equal(mapper.pose_deltas[0].delta.detach(), torch.zeros(6))
    assert any(
        float(mapper.pose_deltas[index].delta.detach().norm()) > 0.0
        for index in (1, 2, 3)
    )


def test_joint_stage_updates_all_six_gaussian_groups_and_keeps_first_pose_fixed() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    grid_x, grid_y = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    xyz = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    before = {
        name: getattr(mapper.map, name).detach().clone()
        for name in mapper.map._gaussian_parameter_names()
    }
    engine = PFGS360FullBackend(mapper, {"refine_every_joint_steps": 0})
    metrics = engine._joint_stage(engine._observations((0, 1, 2, 3)), 2, 124)
    assert metrics["joint_steps"] == 2
    for name, expected in before.items():
        assert not torch.equal(getattr(mapper.map, name).detach(), expected), name
    assert torch.equal(mapper.pose_deltas[0].delta.detach(), torch.zeros(6))
    assert any(
        float(mapper.pose_deltas[index].delta.detach().norm()) > 0.0
        for index in (1, 2, 3)
    )


def test_joint_stage_updates_only_sampled_view_visible_gaussian_rows() -> None:
    mapper = _registered_mapper(_PartiallyVisibleFakeRenderer())
    grid_x, grid_y = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    xyz = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    before = {
        name: getattr(mapper.map, name).detach().clone()
        for name in mapper.map._gaussian_parameter_names()
    }
    mapper._pfgs360_gaussian_moments = {}
    for name in mapper.map._gaussian_parameter_names():
        parameter = getattr(mapper.map, name)
        mapper._pfgs360_gaussian_moments[name] = {
            "step": torch.tensor(3.0),
            "exp_avg": torch.ones_like(parameter),
            "exp_avg_sq": torch.ones_like(parameter),
        }

    engine = PFGS360FullBackend(
        mapper,
        {
            "refine_every_joint_steps": 0,
            "gaussian_update_scope": "sampled_view_visible",
            "visibility_threshold": 0.0,
            "sampling_policy": "uniform",
        },
    )
    metrics = engine._joint_stage(engine._observations((0, 1, 2, 3)), 2, 124)

    assert metrics["joint_gaussian_scope_sampled_view_visible"] == 1.0
    assert metrics["joint_visible_gaussians_min"] == 72.0
    assert metrics["joint_visible_gaussians_max"] == 72.0
    for name, expected in before.items():
        actual = getattr(mapper.map, name).detach()
        assert not torch.equal(actual[:72], expected[:72]), name
        assert torch.equal(actual[72:], expected[72:]), name
        state = mapper._pfgs360_gaussian_moments[name]
        assert bool((state["exp_avg"][72:] == 0).all()), name
        assert bool((state["exp_avg_sq"][72:] == 0).all()), name


def test_sampled_view_visible_scope_requires_accumulated_visibility() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    engine = PFGS360FullBackend(
        mapper,
        {"gaussian_update_scope": "sampled_view_visible"},
    )
    try:
        engine._gaussian_visibility_mask({})
    except RuntimeError as error:
        assert "accum_visible" in str(error)
    else:
        raise AssertionError("Visible-only updates must require rasterizer visibility")


def test_joint_stage_updates_all_render_contributors_and_freezes_noncontributors() -> None:
    mapper = _registered_mapper(_PartialContributorFakeRenderer())
    grid_x, grid_y = torch.meshgrid(
        torch.arange(12),
        torch.arange(12),
        indexing="ij",
    )
    xyz = torch.stack(
        [grid_x.flatten(), grid_y.flatten(), torch.ones(144)],
        dim=-1,
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    before = {
        name: getattr(mapper.map, name).detach().clone()
        for name in mapper.map._gaussian_parameter_names()
    }
    mapper._pfgs360_gaussian_moments = {}
    for name in mapper.map._gaussian_parameter_names():
        parameter = getattr(mapper.map, name)
        mapper._pfgs360_gaussian_moments[name] = {
            "step": torch.tensor(3.0),
            "exp_avg": torch.ones_like(parameter),
            "exp_avg_sq": torch.ones_like(parameter),
        }

    engine = PFGS360FullBackend(
        mapper,
        {
            "refine_every_joint_steps": 0,
            "gaussian_update_scope": "all_render_contributors",
            "sampling_policy": "uniform",
        },
    )
    metrics = engine._joint_stage(
        engine._observations((0, 1, 2, 3)),
        2,
        124,
    )

    assert metrics["joint_gaussian_scope_all_render_contributors"] == 1.0
    assert metrics["joint_visible_gaussians_min"] == 100.0
    assert metrics["joint_visible_gaussians_max"] == 100.0
    assert metrics["joint_contributing_gaussians_mean"] == 100.0
    for name, expected in before.items():
        actual = getattr(mapper.map, name).detach()
        assert not torch.equal(actual[:100], expected[:100]), name
        assert torch.equal(actual[100:], expected[100:]), name
        state = mapper._pfgs360_gaussian_moments[name]
        assert bool((state["exp_avg"][100:] == 0).all()), name
        assert bool((state["exp_avg_sq"][100:] == 0).all()), name


def test_all_render_contributors_scope_does_not_require_accumulated_visibility() -> None:
    mapper = _registered_mapper(_NoAccumulatedVisibilityFakeRenderer())
    grid_x, grid_y = torch.meshgrid(
        torch.arange(12),
        torch.arange(12),
        indexing="ij",
    )
    xyz = torch.stack(
        [grid_x.flatten(), grid_y.flatten(), torch.ones(144)],
        dim=-1,
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    engine = PFGS360FullBackend(
        mapper,
        {
            "gaussian_update_scope": "all_render_contributors",
            "refine_every_joint_steps": 0,
        },
    )
    metrics = engine._joint_stage(
        engine._observations((0, 1, 2, 3)),
        1,
        124,
    )
    assert metrics["joint_contributing_gaussians_mean"] == 144.0


def test_recent_owner_chunks_scope_uses_only_owner_ids_without_visibility() -> None:
    mapper = _registered_mapper(_NoAccumulatedVisibilityFakeRenderer())
    grid_x, grid_y = torch.meshgrid(
        torch.arange(12),
        torch.arange(12),
        indexing="ij",
    )
    xyz = torch.stack(
        [grid_x.flatten(), grid_y.flatten(), torch.ones(144)],
        dim=-1,
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    mapper.map._anchor_owner_window_id[72:] = 6
    before = {
        name: getattr(mapper.map, name).detach().clone()
        for name in mapper.map._gaussian_parameter_names()
    }
    mapper._pfgs360_gaussian_moments = {}
    for name in mapper.map._gaussian_parameter_names():
        parameter = getattr(mapper.map, name)
        mapper._pfgs360_gaussian_moments[name] = {
            "step": torch.tensor(3.0),
            "exp_avg": torch.ones_like(parameter),
            "exp_avg_sq": torch.ones_like(parameter),
        }

    engine = PFGS360FullBackend(
        mapper,
        {
            "refine_every_joint_steps": 0,
            "gaussian_update_scope": "recent_owner_chunks",
            "active_owner_window_ids": (6,),
            "sampling_policy": "uniform",
        },
    )
    metrics = engine._joint_stage(
        engine._observations((0, 1, 2, 3)),
        2,
        124,
    )

    assert metrics["joint_gaussian_scope_recent_owner_chunks"] == 1.0
    assert metrics["joint_gaussian_owner_window_count"] == 1.0
    assert metrics["joint_gaussian_owner_rows"] == 72.0
    assert metrics["joint_visible_gaussians_min"] == 72.0
    assert metrics["joint_visible_gaussians_max"] == 72.0
    for name, expected in before.items():
        actual = getattr(mapper.map, name).detach()
        assert torch.equal(actual[:72], expected[:72]), name
        assert not torch.equal(actual[72:], expected[72:]), name
        state = mapper._pfgs360_gaussian_moments[name]
        assert bool((state["exp_avg"][:72] == 0).all()), name
        assert bool((state["exp_avg_sq"][:72] == 0).all()), name


def test_recent_owner_chunks_requires_explicit_owner_ids() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    with pytest.raises(ValueError, match="active_owner_window_ids"):
        PFGS360FullBackend(
            mapper,
            {"gaussian_update_scope": "recent_owner_chunks"},
        )


def test_refined_anchor_joint_path_never_runs_conventional_topology(monkeypatch) -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    grid_x, grid_y = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    xyz = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    monkeypatch.setattr(
        mapper.map,
        "pfgs360_refine_topology",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("refined-anchor path called conventional topology")
        ),
    )
    engine = PFGS360FullBackend(
        mapper,
        {
            "growth_source": "refined_anchor",
            "topology_refine_enabled": False,
            "refine_every_joint_steps": 1,
        },
        refined_anchor_update=lambda **kwargs: {},
    )
    metrics = engine._joint_stage(engine._observations((0, 1, 2, 3)), 2, 124)
    assert metrics["joint_steps"] == 2
    assert not any(key.startswith("refine_") for key in metrics)


def test_pfgs360_adam_moments_follow_append_and_prune_row_mapping() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    grid_x, grid_y = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    xyz = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    engine = PFGS360FullBackend(mapper)
    mapper._pfgs360_gaussian_moments = {}
    for name in mapper.map._gaussian_parameter_names():
        parameter = getattr(mapper.map, name)
        values = torch.arange(144, dtype=parameter.dtype).view(144, *([1] * (parameter.ndim - 1)))
        values = values.expand_as(parameter).clone()
        mapper._pfgs360_gaussian_moments[name] = {
            "step": torch.tensor(3.0),
            "exp_avg": values,
            "exp_avg_sq": values + 1000.0,
        }

    new_xyz = xyz + torch.tensor([10.0, 0.0, 0.0])
    inserted = mapper.map.append_pfgs360_points(
        new_xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=1,
        min_unique_voxels=100,
    )["inserted"]
    assert inserted == 144
    engine._remap_moments()
    for name, state in mapper._pfgs360_gaussian_moments.items():
        assert int(state["exp_avg"].shape[0]) == 288
        expected = torch.arange(144, dtype=state["exp_avg"].dtype).view(
            144, *([1] * (state["exp_avg"].ndim - 1))
        ).expand_as(state["exp_avg"][:144])
        assert torch.equal(state["exp_avg"][:144], expected)
        assert bool((state["exp_avg"][144:] == 0).all()), name

    prune = torch.zeros(288, dtype=torch.bool)
    prune[::2] = True
    mapper.map.prune_anchors(prune)
    engine._remap_moments()
    assert mapper.map.anchor_count() == 144
    for state in mapper._pfgs360_gaussian_moments.values():
        assert int(state["exp_avg"].shape[0]) == 144


def test_pfgs360_state_storage_uses_requested_map_device_and_rejects_unknown_mode() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    engine = PFGS360FullBackend(mapper, {"state_storage_device": "map"})
    assert engine._state_storage_device() == mapper.map.xyz.device
    snapshot = mapper.map.pfgs360_topology_snapshot(
        parameter_device=engine._state_storage_device()
    )
    assert all(
        value.device == mapper.map.xyz.device
        for value in snapshot["parameters"].values()
    )

    invalid = PFGS360FullBackend(mapper, {"state_storage_device": "elsewhere"})
    try:
        invalid._state_storage_device()
    except ValueError as error:
        assert "state_storage_device" in str(error)
    else:
        raise AssertionError("Unknown PFGS360 state storage must fail explicitly")


def test_conventional_refine_splits_large_and_duplicates_small_gaussians() -> None:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    grid_x, grid_y = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    xyz = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1).float() * 0.02
    gaussian_map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    with torch.no_grad():
        gaussian_map.scaling[0].fill_(torch.log(torch.tensor(0.02)))
        gaussian_map.scaling[1].fill_(torch.log(torch.tensor(0.005)))
    gradients = torch.zeros(144)
    gradients[:2] = 1.0
    result = gaussian_map.pfgs360_refine_topology(
        gradients,
        torch.zeros(144),
        grad_threshold=0.5,
        split_scale_threshold=0.01,
        split_samples=2,
    )
    assert result["split"] == 1
    assert result["split_children"] == 2
    assert result["duplicate"] == 1
    assert result["culled"] == 0
    assert gaussian_map.anchor_count() == 146
    for name in gaussian_map._anchor_metadata_names():
        assert int(getattr(gaussian_map, name).shape[0]) == 146


def test_pfgs360_checkpoint_contains_every_row_aligned_metadata_field(tmp_path: Path) -> None:
    gaussian_map = PanoGaussianMap(config=_config(), device="cpu")
    grid_x, grid_y = torch.meshgrid(torch.arange(12), torch.arange(12), indexing="ij")
    xyz = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(144)], dim=-1).float() * 0.02
    gaussian_map.append_pfgs360_points(
        xyz,
        torch.rand(144, 3),
        owner_window_id=7,
        frame_id=11,
        min_unique_voxels=100,
    )
    path = tmp_path / "map.pt"
    gaussian_map.save_checkpoint(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload["pfgs360_metadata"]
    assert set(metadata) == set(gaussian_map._anchor_metadata_names())
    for name in gaussian_map._anchor_metadata_names():
        assert torch.equal(metadata[name], getattr(gaussian_map, name))


def test_invalid_complete_geometry_snapshot_does_not_partially_rebase_poses() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    mapper.map.config["SphericalSelfiGlobalBackend"]["map_optimization"] = {
        "strategy": "pfgs360_full_50_50"
    }
    with torch.no_grad():
        mapper.pose_deltas[0].delta[3] = 0.25
    base_before = mapper.pose_deltas[0].base_c2w.detach().clone()

    class Update:
        def __init__(self, pose, owner=0, scale=1.0):
            self.pose_c2w = pose
            self.owner_window_id = owner
            self.depth_owner_window_id = owner
            self.depth_scale = scale
            self.depth_scales_by_window = {owner: scale}

    valid = torch.eye(4)
    valid[1, 3] = 3.0
    invalid = torch.full((4, 4), float("nan"))
    try:
        mapper.apply_frontend_geometry_snapshot(
            {0: Update(valid), 1: Update(invalid)}, revision=2
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid geometry snapshot must be rejected")
    assert torch.equal(mapper.pose_deltas[0].base_c2w.detach(), base_before)
    assert torch.equal(mapper.pose_deltas[0].delta.detach()[3], torch.tensor(0.25))


def test_dia_applies_official_100_threshold_without_deletion_cap() -> None:
    mapper = _registered_mapper(_AttributedFakeRenderer())
    xyz = torch.stack(
        [torch.arange(240), torch.zeros(240), torch.ones(240)], dim=-1
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(240, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    with torch.no_grad():
        mapper.map.opacity_logit.fill_(0.0)
    engine = PFGS360FullBackend(
        mapper,
        {"min_reset_gaussians": 100, "min_delete_gaussians": 100},
    )
    metrics = engine._dia(engine._observations((0, 1, 2, 3)), (), 0)
    assert metrics["dia_reset_applied"] == 120
    assert metrics["dia_deleted"] == 120
    assert mapper.map.anchor_count() == 120
    assert bool((mapper.map.get_opacity <= 0.010001).all())


def test_official_dia_never_uses_current_chunk_frames_as_delete_evidence() -> None:
    mapper = _registered_mapper(_AttributedFakeRenderer())
    xyz = torch.stack(
        [torch.arange(240), torch.zeros(240), torch.ones(240)], dim=-1
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(240, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    engine = PFGS360FullBackend(
        mapper,
        {
            "exclude_new_frames_from_delete_evidence": True,
            "min_reset_gaussians": 1,
            "min_delete_gaussians": 1,
        },
    )

    metrics = engine._dia(
        engine._observations((0, 1, 2, 3)),
        (0, 1, 2, 3),
        0,
    )

    assert metrics["dia_provisional_reset_candidates"] == 0
    assert metrics["dia_provisional_delete_candidates"] == 0
    assert metrics["dia_reset_applied"] == 0
    assert metrics["dia_deleted"] == 0


def test_reliable_sky_threshold_is_inclusive_at_point_six() -> None:
    mapper = _registered_mapper(_DifferentiableFakeRenderer())
    observation = mapper.observations[2]
    probability = torch.full((1, 4, 8), 0.59)
    probability[:, 1, 2] = 0.6
    probability[:, 1, 3] = 0.61
    observation.sky_probability = probability
    engine = PFGS360FullBackend(
        mapper,
        {
            "sky_occluder_cleanup": {
                "enabled": True,
                "sky_threshold": 0.6,
            }
        },
    )

    mask = engine._reliable_sky_mask(observation)

    assert mask is not None
    assert int(mask.sum()) == 2
    assert bool(mask[0, 1, 2])
    assert bool(mask[0, 1, 3])
    assert not bool(mask[0, 0, 0])


def test_sky_occluder_cleanup_resets_single_view_and_deletes_two_view_hits() -> None:
    mapper = _registered_mapper(_SkyOccluderAttributedFakeRenderer())
    mapper.map.append_pfgs360_points(
        torch.tensor(
            [
                [0.0, 0.0, 1.0],
                [0.1, 0.0, 1.0],
                [0.2, 0.0, 1.0],
            ]
        ),
        torch.rand(3, 3),
        owner_window_id=0,
        frame_id=0,
        min_raw_points=1,
        min_unique_voxels=1,
    )
    for frame_id in (2, 3):
        mapper.observations[frame_id].sky_probability = torch.full(
            (1, 4, 8),
            0.6,
        )
    engine = PFGS360FullBackend(
        mapper,
        {
            "sky_occluder_cleanup": {
                "enabled": True,
                "sky_threshold": 0.6,
                "responsibility_threshold": 0.8,
                "reset_opacity": 0.01,
            }
        },
    )

    metrics = engine._sky_occluder_cleanup(
        engine._observations((0, 1, 2, 3)),
        (2, 3),
    )

    assert metrics["sky_occluder_query_views"] == 2.0
    assert metrics["sky_occluder_reset"] == 2.0
    assert metrics["sky_occluder_deleted"] == 1.0
    assert mapper.map.anchor_count() == 2
    torch.testing.assert_close(
        mapper.map.get_opacity,
        torch.full((2, 1), 0.01),
        atol=1.0e-6,
        rtol=0.0,
    )


def test_sky_occluder_query_failure_rolls_back_dia_and_scene_map() -> None:
    mapper = _registered_mapper(_SkyOccluderQueryFailureFakeRenderer())
    xyz = torch.stack(
        [torch.arange(240), torch.zeros(240), torch.ones(240)], dim=-1
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(240, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    for frame_id in (2, 3):
        mapper.observations[frame_id].sky_probability = torch.full(
            (1, 4, 8),
            0.6,
        )
    before = mapper.map.pfgs360_topology_snapshot()
    engine = PFGS360FullBackend(
        mapper,
        {
            "sky_occluder_cleanup": {
                "enabled": True,
                "sky_threshold": 0.6,
                "responsibility_threshold": 0.8,
                "reset_opacity": 0.01,
            },
            "topology_refine_enabled": False,
        },
    )

    with pytest.raises(
        RuntimeError,
        match="Sky occluder cleanup requires one-channel query attribution",
    ):
        engine.run(
            frame_ids=(0, 1, 2, 3),
            new_frame_ids=(2, 3),
            owner_window_id=1,
            camera_steps=0,
            joint_steps=0,
        )

    assert mapper.map.anchor_count() == 240
    torch.testing.assert_close(
        mapper.map.xyz.detach().cpu(),
        before["parameters"]["xyz"],
    )
    torch.testing.assert_close(
        mapper.map.opacity_logit.detach().cpu(),
        before["parameters"]["opacity_logit"],
    )


def test_refined_anchor_growth_runs_only_after_dia_old_map_deletion() -> None:
    mapper = _registered_mapper(_AttributedFakeRenderer())
    xyz = torch.stack(
        [torch.arange(240), torch.zeros(240), torch.ones(240)], dim=-1
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(240, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    calls = []

    def update(**kwargs):
        calls.append(
            {
                "event": kwargs["event"],
                "count": mapper.map.anchor_count(),
                "visibility": {
                    key: int(value.numel())
                    for key, value in kwargs["existing_anchor_visibility"].items()
                },
            }
        )
        return {"candidate": 0, "selected": 0, "inserted": 0}

    engine = PFGS360FullBackend(
        mapper,
        {
            "growth_source": "refined_anchor",
            "validity_gate": "pfgs360_official_sky_only",
            "min_reset_gaussians": 100,
            "min_delete_gaussians": 100,
        },
        refined_anchor_update=update,
    )
    metrics = engine._dia(engine._observations((0, 1, 2, 3)), (2, 3), 1)
    assert metrics["dia_deleted"] == 120
    assert calls == [
        {
            "event": "growth",
            "count": 120,
            "visibility": {2: 120, 3: 120},
        }
    ]


def test_atomic_dia_preserves_old_points_without_admitted_footprint() -> None:
    mapper = _registered_mapper(_MaskAwareAttributedFakeRenderer())
    xyz = torch.stack(
        [torch.arange(240), torch.zeros(240), torch.ones(240)], dim=-1
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(240, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    opacity_before = mapper.map.opacity_logit.detach().clone()
    calls = []

    def update(**kwargs):
        event = kwargs["event"]
        calls.append(event)
        if event == "atomic_prepare":
            height, width = 4, 8
            return {
                "_atomic_plan": {"synthetic": True},
                "_footprint_masks": {
                    2: torch.zeros(1, height, width, dtype=torch.bool),
                    3: torch.zeros(1, height, width, dtype=torch.bool),
                },
                "_replacement_eligible_old_mask": torch.ones(
                    mapper.map.anchor_count(), dtype=torch.bool
                ),
            }
        if event == "atomic_finalize":
            return {"_atomic_plan": kwargs["atomic_plan"]}
        if event == "atomic_commit":
            return {
                "candidate": 0,
                "selected": 0,
                "inserted": 0,
                "incoming_retained": 0,
                "existing_removed_by_compaction": 0,
            }
        raise AssertionError(event)

    engine = PFGS360FullBackend(
        mapper,
        {
            "growth_source": "refined_anchor",
            "atomic_refined_anchor_replacement": True,
            "validity_gate": "pfgs360_official_sky_only",
            "min_reset_gaussians": 100,
            "min_delete_gaussians": 100,
        },
        refined_anchor_update=update,
    )
    metrics = engine._dia(
        engine._observations((0, 1, 2, 3)), (2, 3), 1
    )

    assert calls == [
        "atomic_prepare",
        "atomic_finalize",
        "atomic_commit",
    ]
    assert metrics["dia_provisional_delete_candidates"] == 120
    assert metrics["dia_provisional_reset_candidates"] == 120
    assert metrics["dia_deleted"] == 0
    assert metrics["dia_reset_applied"] == 0
    assert mapper.map.anchor_count() == 240
    torch.testing.assert_close(mapper.map.opacity_logit, opacity_before)


def test_query_failure_rolls_back_bootstrap_pose_and_topology() -> None:
    mapper = _registered_mapper(_AttributedFakeRenderer(fail_query=True))
    deltas_before = {
        frame_id: pose.delta.detach().clone()
        for frame_id, pose in mapper.pose_deltas.items()
    }
    try:
        mapper.optimize_pfgs360_full_50_50(
            window_id=0,
            frame_ids=(0, 1, 2, 3),
            new_frame_ids=(0, 1, 2, 3),
            settings={
                "camera_steps": 1,
                "joint_steps": 1,
                "min_unique_growth_voxels": 1,
                "min_raw_growth_points": 1,
            },
        )
    except RuntimeError as error:
        assert "query_answers" in str(error)
    else:
        raise AssertionError("Missing query attribution must abort the transaction")
    assert mapper.map.anchor_count() == 0
    for frame_id, expected in deltas_before.items():
        assert torch.equal(mapper.pose_deltas[frame_id].delta.detach(), expected)


def test_refined_anchor_insertion_failure_rolls_back_dia_and_optimizer_state() -> None:
    mapper = _registered_mapper(_AttributedFakeRenderer())
    xyz = torch.stack(
        [torch.arange(240), torch.zeros(240), torch.ones(240)], dim=-1
    ).float() * 0.02
    mapper.map.append_pfgs360_points(
        xyz,
        torch.rand(240, 3),
        owner_window_id=0,
        frame_id=0,
        min_unique_voxels=100,
    )
    before = mapper.map.pfgs360_topology_snapshot()
    mapper._pfgs360_gaussian_moments = {
        "xyz": {
            "step": torch.tensor(2.0),
            "exp_avg": torch.ones_like(mapper.map.xyz),
            "exp_avg_sq": torch.full_like(mapper.map.xyz, 2.0),
        }
    }
    moments_before = {
        key: {
            field: value.detach().clone() if torch.is_tensor(value) else value
            for field, value in state.items()
        }
        for key, state in mapper._pfgs360_gaussian_moments.items()
    }

    engine = PFGS360FullBackend(
        mapper,
        {
            "growth_source": "refined_anchor",
            "validity_gate": "pfgs360_official_sky_only",
            "topology_refine_enabled": False,
            "min_reset_gaussians": 100,
            "min_delete_gaussians": 100,
        },
        refined_anchor_update=lambda **kwargs: (_ for _ in ()).throw(
            RuntimeError("synthetic refined insertion failure")
        ),
    )
    try:
        engine.run(
            frame_ids=(0, 1, 2, 3),
            new_frame_ids=(2, 3),
            owner_window_id=1,
            camera_steps=0,
            joint_steps=0,
        )
    except RuntimeError as error:
        assert "synthetic refined insertion failure" in str(error)
    else:
        raise AssertionError("Refined insertion failure must abort the transaction")

    assert mapper.map.anchor_count() == 240
    assert torch.equal(mapper.map.xyz.detach().cpu(), before["parameters"]["xyz"])
    for key, state in moments_before.items():
        for field, value in state.items():
            actual = mapper._pfgs360_gaussian_moments[key][field]
            assert torch.equal(actual, value) if torch.is_tensor(value) else actual == value


def test_pose_gradient_clipping_skips_parameters_without_gradients() -> None:
    without_gradient = torch.nn.Parameter(torch.tensor([1.0]))
    with_gradient = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    with_gradient.grad = torch.tensor([2.0, -3.0])

    PFGS360FullBackend._clip_pose_gradients(
        [without_gradient, with_gradient],
        0.5,
    )
    torch.testing.assert_close(with_gradient.grad, torch.tensor([0.5, -0.5]))

    with_gradient.grad = None
    PFGS360FullBackend._clip_pose_gradients(
        [without_gradient, with_gradient],
        0.5,
    )










def test_refined_anchor_admission_saves_two_local_views_and_one_chunk_panel(
    tmp_path: Path,
) -> None:
    logger = SlamRuntimeLogger(
        {
            "WeightsAndBiases": {"enabled": False, "mode": "disabled"},
            "Visualization": {"save_local": True},
        },
        tmp_path,
    )
    views = []
    for frame_id in (4, 5):
        mask = torch.zeros(1, 4, 8, dtype=torch.bool)
        mask[:, 1, 0] = True
        views.append(
            {
                "frame_id": frame_id,
                "image": torch.full((3, 4, 8), 0.5),
                "mono_inlier_mask": mask,
                "candidate_pixels": torch.tensor([8]),
                "dia_selected_pixels": torch.tensor([8]),
                "hash_rejected_pixels": torch.tensor([9]),
                "inserted_pixels": torch.tensor([10]),
            }
        )

    path = logger.observe_pfgs360_new_anchor_admission(
        {"window_id": 2, "image_size": (4, 8), "views": views},
        step=6,
    )

    assert path is not None and path.exists()
    directory = path.parent
    assert (directory / "window_000002_frame_000004.png").exists()
    assert (directory / "window_000002_frame_000005.png").exists()




def test_strict_pfgs360_refined_packet_does_not_require_legacy_dedup() -> None:
    backend = SphericalSelfiGlobalBackend.__new__(SphericalSelfiGlobalBackend)
    backend.voxel_anchor_refiner_enabled = True
    backend.pose_canonicalized_packet_refiner = object()
    backend.two_frame_known_pose_bridge_enabled = False
    backend.two_frame_chunk_full_sim3_enabled = True
    backend.rendered_overlap_alignment_enabled = True
    backend.insertion_dedup_enabled = False
    backend.map_optimization_strategy = "pfgs360_full_50_50"
    backend.renderer = object()
    packet = SimpleNamespace(
        metadata={
            "voxel_anchor_refiner_requested": True,
            "voxel_anchor_refiner_pending": True,
        },
        anchor_observation=object(),
    )
    assert backend._validate_refined_packet(packet) is True
