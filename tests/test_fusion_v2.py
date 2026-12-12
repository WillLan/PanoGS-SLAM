"""Unit tests for upgrade-plan P4 Gaussian fusion v2 (no renderer, no data)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backend.pano_gs import fusion_v2 as fv2
from backend.pano_gs.fusion_v2 import FusionV2Config
from backend.pano_gs.pfgs360_full import PFGS360FullBackend
from backend.pano_gs.spherical_selfi_global import SphericalSelfiGlobalBackend
from frontend.pano_droid.spherical_camera import bearing_to_erp_pixel, erp_pixel_to_bearing
from geometry.sim3 import sim3_from_components

ROOT = Path(__file__).parents[1]
H, W = 16, 32


def _enabled(**overrides) -> FusionV2Config:
    return FusionV2Config.from_mapping({"enabled": True, **overrides})


def _flat_maps(depth: float = 2.0, alpha: float = 1.0) -> dict[str, torch.Tensor]:
    return {
        "depth": torch.full((1, H, W), float(depth)),
        "alpha": torch.full((1, H, W), float(alpha)),
        "p_new": torch.zeros(1, H, W),
    }


def _pixel(u: float, v: float) -> torch.Tensor:
    return torch.tensor([[u, v]], dtype=torch.float32)


# --------------------------------------------------------------------- config




def test_fusion_v2_rejects_unknown_or_invalid_keys() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        FusionV2Config.from_mapping({"enabled": True, "typo_key": 1})
    with pytest.raises(ValueError, match="dia_mask_policy"):
        FusionV2Config.from_mapping({"dia_mask_policy": "intersection"})
    with pytest.raises(ValueError, match="occlusion_relative_depth"):
        FusionV2Config.from_mapping(
            {"merge_relative_depth": 0.2, "occlusion_relative_depth": 0.1}
        )
    with pytest.raises(ValueError, match="lifecycle"):
        FusionV2Config.from_mapping({"lifecycle": {"bogus": True}})


# ------------------------------------------------------------- pixel maps


def test_latitude_weight_is_symmetric_and_vanishes_at_the_poles() -> None:
    weight = fv2.erp_latitude_weight(8, 4)
    assert tuple(weight.shape) == (1, 8, 4)
    column = weight[0, :, 0]
    assert torch.allclose(column, column.flip(0))
    assert float(column[0]) < 0.25 and float(column[3]) > 0.9


def test_saliency_prefers_texture_and_damps_polar_rows() -> None:
    image = torch.full((3, H, W), 0.5)
    image[:, 6:10, 10:12] = 1.0  # equatorial edge
    image[:, 0:2, 20:22] = 1.0  # polar edge of the same contrast
    saliency = fv2.image_saliency(image, None, _enabled())
    assert float(saliency.min()) >= 0.0 and float(saliency.max()) <= 1.0
    equator = float(saliency[0, 6:10, 9:13].max())
    pole = float(saliency[0, 0:2, 19:23].max())
    flat = float(saliency[0, 8, 28])
    assert equator > 0.5
    assert pole < equator
    assert flat < 0.05


def test_saliency_wraps_the_longitude_seam() -> None:
    image = torch.full((3, H, W), 0.2)
    image[:, 6:10, 0:2] = 0.9
    saliency = fv2.image_saliency(image, None, _enabled())
    assert float(saliency[0, 8, W - 1]) > 0.1  # seam neighbour sees the edge


def test_explained_probability_combines_alpha_photometric_and_depth() -> None:
    config = _enabled()
    image = torch.rand(3, H, W)
    depth = torch.full((1, H, W), 2.0)
    perfect = fv2.explained_probability(
        image, image, torch.ones(1, H, W), depth, depth, config
    )
    assert torch.allclose(perfect, torch.ones_like(perfect))
    empty = fv2.explained_probability(
        image, image, torch.zeros(1, H, W), depth, depth, config
    )
    assert float(empty.max()) == 0.0
    wrong_depth = fv2.explained_probability(
        image, image, torch.ones(1, H, W), depth * 1.5, depth, config
    )
    assert float(wrong_depth.max()) < 0.1


def test_admission_maps_follow_residual_probability_definition() -> None:
    config = _enabled(admission_threshold=0.1, missing_alpha=0.3)
    image = torch.full((3, H, W), 0.5)
    image[:, 6:10, 4:6] = 1.0
    render = torch.full((3, H, W), 0.5)  # misses the edge -> photometric error
    alpha = torch.ones(1, H, W)
    alpha[:, :, 24:] = 0.0  # unmapped longitudes
    depth = torch.full((1, H, W), 2.0)
    maps = fv2.admission_maps(
        image=image,
        rendered_rgb=render,
        rendered_depth=depth,
        rendered_alpha=alpha,
        reference_depth=depth,
        config=config,
    )
    expected = (maps["p_img"] - maps["p_hat"]).clamp_min(0.0)
    assert torch.allclose(maps["p_new"], expected)
    assert bool(maps["missing"][0, :, 24:].all())
    assert not bool(maps["missing"][0, :, :24].any())
    assert bool(maps["admission"][0, 7, 4:6].any())  # unexplained edge
    assert not bool(maps["admission"][0, 8, 16])  # flat and explained


# ---------------------------------------------------- candidate decisions


def _classify(depths, opacities, *, maps=None, dia=None, pixel=None, config=None):
    count = len(depths)
    if pixel is None:
        pixel = torch.tensor([[4.5 + 2.0 * index, 8.5] for index in range(count)])
    return fv2.classify_candidates(
        candidate_depth=torch.tensor(depths, dtype=torch.float32),
        pixel=pixel,
        supported=torch.ones(count, dtype=torch.bool),
        candidate_opacity=torch.tensor(opacities, dtype=torch.float32),
        maps=maps or _flat_maps(),
        dia_selected=dia,
        config=config or _enabled(),
    )


def test_visibility_fusion_merges_rejects_occluded_and_admits_occluders() -> None:
    codes, _ = _classify(
        [2.02, 3.0, 1.0, 1.0, 2.15],
        [0.5, 0.9, 0.9, 0.1, 0.5],
    )
    assert codes.tolist() == [
        fv2.CODE_MERGED,  # consistent with the visible surface
        fv2.CODE_OCCLUDED,  # 50 % behind it
        fv2.CODE_OCCLUDER,  # confidently in front
        fv2.CODE_FRONT_LOW_CONFIDENCE,  # in front but low opacity
        fv2.CODE_MERGED,  # 7.5 % behind: inside the 10 % occlusion tolerance
    ]


def test_missing_coverage_and_high_residual_pixels_are_admitted() -> None:
    maps = _flat_maps()
    maps["alpha"][0, :, 0:4] = 0.0
    maps["p_new"][0, 8, 10] = 0.8
    pixel = torch.tensor([[1.5, 8.5], [10.5, 8.5], [12.5, 8.5]])
    codes, score = _classify([5.0, 2.0, 2.0], [0.5, 0.5, 0.5], maps=maps, pixel=pixel)
    assert codes.tolist() == [fv2.CODE_MISSING, fv2.CODE_RESIDUAL, fv2.CODE_MERGED]
    assert float(score[1]) == pytest.approx(0.8)
    assert fv2.admitted(codes).tolist() == [True, True, False]


def test_dia_union_bypasses_visibility_but_replace_does_not() -> None:
    dia = torch.tensor([True])
    union, _ = _classify([3.0], [0.5], dia=dia)
    assert int(union[0]) == fv2.CODE_DIA
    replace, _ = _classify([3.0], [0.5], dia=dia, config=_enabled(dia_mask_policy="replace"))
    assert int(replace[0]) == fv2.CODE_OCCLUDED


def test_residual_only_ablation_skips_depth_tests() -> None:
    config = _enabled(visibility_fusion=False)
    maps = _flat_maps()
    maps["p_new"][0, 8, 4] = 0.9
    codes, _ = _classify([3.0, 3.0], [0.5, 0.5], maps=maps, config=config)
    assert codes.tolist() == [fv2.CODE_RESIDUAL, fv2.CODE_GATE_REJECTED]


def test_unsupported_and_invalid_candidates_are_ignored() -> None:
    codes, _ = fv2.classify_candidates(
        candidate_depth=torch.tensor([2.0, float("nan"), 2.0]),
        pixel=torch.tensor([[4.5, 8.5], [6.5, 8.5], [8.5, 8.5]]),
        supported=torch.tensor([False, True, True]),
        candidate_opacity=torch.ones(3),
        maps=_flat_maps(),
        dia_selected=None,
        config=_enabled(),
    )
    assert codes.tolist() == [fv2.CODE_UNSUPPORTED, fv2.CODE_UNSUPPORTED, fv2.CODE_MERGED]


def test_cell_nms_keeps_best_candidate_per_cell_across_the_seam() -> None:
    pixel = torch.tensor(
        [[4.2, 8.2], [5.7, 9.6], [10.5, 8.5], [W - 0.5, 8.5], [W + 0.4, 8.5]]
    )
    score = torch.tensor([0.3, 0.9, 0.5, 0.2, 0.4])
    keep = fv2.pixel_cell_nms(
        pixel,
        score,
        torch.ones(5, dtype=torch.bool),
        cell_pixels=2,
        max_per_cell=1,
        width=W,
    )
    # rows 0/1 share cell (2,4); row 4 wraps to column 0 and is alone there.
    assert keep.tolist() == [False, True, True, True, True]
    codes = torch.tensor(
        [fv2.CODE_RESIDUAL, fv2.CODE_RESIDUAL, fv2.CODE_MISSING, fv2.CODE_DIA, fv2.CODE_OCCLUDER]
    )
    pixel_same = torch.tensor([[4.5, 8.5]] * 5)
    suppressed = fv2.apply_candidate_nms(
        codes, torch.tensor([0.1, 0.9, 1.0, 1.0, 0.5]), pixel_same, width=W, config=_enabled()
    )
    # DIA and missing are never suppressed by default; one residual/occluder survives.
    assert suppressed.tolist() == [
        fv2.CODE_NMS_SUPPRESSED,
        fv2.CODE_RESIDUAL,
        fv2.CODE_MISSING,
        fv2.CODE_DIA,
        fv2.CODE_NMS_SUPPRESSED,
    ]


def test_multi_view_combination_prefers_admission_then_reason_priority() -> None:
    view_a = torch.tensor([fv2.CODE_OCCLUDED, fv2.CODE_MERGED, fv2.CODE_UNSUPPORTED])
    view_b = torch.tensor([fv2.CODE_MISSING, fv2.CODE_OCCLUDED, fv2.CODE_UNSUPPORTED])
    combined = fv2.combine_view_codes([view_a, view_b])
    assert combined.tolist() == [fv2.CODE_MISSING, fv2.CODE_OCCLUDED, fv2.CODE_UNSUPPORTED]
    stats = fv2.code_statistics(combined)
    assert stats["fusion_v2_candidates"] == 2.0
    assert stats["fusion_v2_admitted"] == 1.0
    assert stats["fusion_v2_rejected_occluded"] == 1.0


def test_global_backend_view_classifier_projects_world_candidates() -> None:
    """End-to-end decision on a tiny world map: camera at x=1, wall at 2 m."""

    pose = torch.eye(4)
    pose[:3, 3] = torch.tensor([1.0, 0.0, 0.0])
    pixels = torch.tensor([[8.5, 8.5], [16.5, 8.5], [24.5, 8.5]])
    bearing = erp_pixel_to_bearing(pixels, H, W)
    distance = torch.tensor([2.0, 3.0, 1.0])
    xyz = bearing * distance[:, None] + pose[:3, 3]
    batch = SimpleNamespace(xyz=xyz, opacity=torch.full((3, 1), 0.8))
    host = SimpleNamespace(
        _pfgs360_anchor_pixels=SphericalSelfiGlobalBackend._pfgs360_anchor_pixels
    )
    codes = SphericalSelfiGlobalBackend._fusion_v2_classify_view(
        host,
        batch,
        pose,
        supported=torch.ones(3, dtype=torch.bool),
        dia_selected=torch.zeros(3, dtype=torch.bool),
        frame_maps=_flat_maps(depth=2.0),
        config=_enabled(),
    )
    assert codes.tolist() == [fv2.CODE_MERGED, fv2.CODE_OCCLUDED, fv2.CODE_OCCLUDER]
    projected = bearing_to_erp_pixel(bearing, H, W)
    assert torch.allclose(projected, pixels, atol=1.0e-4)


def test_opacity_weighted_dc_blend_accumulates_duplicates() -> None:
    old_dc = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    old_opacity = torch.tensor([[1.0], [0.5]])
    new_dc = torch.tensor([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
    new_opacity = torch.tensor([[1.0], [1.0]])
    blended = fv2.opacity_weighted_dc_blend(
        old_dc, old_opacity, new_dc, new_opacity, torch.tensor([0, 0]), weight=0.5
    )
    # (1*0 + 0.5*1 + 0.5*3) / (1 + 0.5 + 0.5) = 1.0
    assert torch.allclose(blended[0], torch.ones(3))
    assert torch.equal(blended[1], old_dc[1])


# ------------------------------------------------------------ cheaper DIA


def test_covisible_frame_selection_keeps_new_frames_and_k_nearest() -> None:
    centers = {index: torch.tensor([float(index), 0.0, 0.0]) for index in range(8)}
    centers[1] = torch.tensor([6.4, 0.0, 0.0])  # revisited place, temporally old
    selected = fv2.select_covisible_frames((6, 7), centers, 2)
    assert selected == (1, 5, 6, 7)
    assert fv2.select_covisible_frames((6, 7), centers, -1) == tuple(range(8))
    assert fv2.select_covisible_frames((6, 7), centers, 0) == (6, 7)


def test_pfgs360_dia_scope_restriction_is_noop_when_disabled() -> None:
    engine = PFGS360FullBackend.__new__(PFGS360FullBackend)
    observations = [SimpleNamespace(frame_id=index) for index in range(6)]
    poses = {index: torch.eye(4) for index in range(6)}
    for index in range(6):
        poses[index][0, 3] = float(index)
    engine._pose = lambda observation: poses[int(observation.frame_id)]
    engine.fusion_v2 = FusionV2Config()
    kept, metrics = engine._fusion_v2_dia_observations(observations, (4, 5))
    assert [value.frame_id for value in kept] == list(range(6)) and metrics == {}
    engine.fusion_v2 = _enabled(dia_covisible_frames=2)
    kept, metrics = engine._fusion_v2_dia_observations(observations, (4, 5))
    assert [value.frame_id for value in kept] == [2, 3, 4, 5]
    assert metrics["fusion_v2_dia_frames"] == 4.0
    assert metrics["fusion_v2_dia_scope_frames"] == 6.0


# --------------------------------------------------------- two-stage Sim3


def _random_sim3(scale: float = 1.3) -> torch.Tensor:
    angle = torch.tensor(0.3)
    rotation = torch.tensor(
        [
            [torch.cos(angle), -torch.sin(angle), 0.0],
            [torch.sin(angle), torch.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    return sim3_from_components(
        torch.tensor(scale, dtype=torch.float64),
        rotation,
        torch.tensor([0.5, -0.2, 0.1], dtype=torch.float64),
    )


def test_relative_alignment_residual_is_zero_for_the_true_transform() -> None:
    generator = torch.Generator().manual_seed(0)
    current = torch.randn(64, 3, generator=generator, dtype=torch.float64) * 2.0
    truth = _random_sim3()
    global_points = current @ truth[:3, :3].T + truth[:3, 3]
    centers = torch.zeros_like(global_points)
    assert fv2.relative_alignment_residual(truth, current, global_points, centers) < 1e-9
    perturbed = truth.clone()
    perturbed[:3, 3] += 0.3
    assert fv2.relative_alignment_residual(perturbed, current, global_points, centers) > 1e-2


def test_two_stage_selection_requires_a_better_and_bounded_refined_fit() -> None:
    config = _enabled(two_stage_max_scale_change=0.1, two_stage_max_rotation_deg=2.0)
    coarse = _random_sim3(1.3)
    close = _random_sim3(1.35)
    use, diag = fv2.select_two_stage_sim3(
        coarse_transform=coarse,
        refined_transform=close,
        coarse_residual=0.05,
        refined_residual=0.03,
        config=config,
    )
    assert use and diag["two_stage_reason"] == "refined_residual_better"
    use, diag = fv2.select_two_stage_sim3(
        coarse_transform=coarse,
        refined_transform=close,
        coarse_residual=0.03,
        refined_residual=0.05,
        config=config,
    )
    assert not use and diag["two_stage_reason"] == "refined_residual_not_better"
    use, diag = fv2.select_two_stage_sim3(
        coarse_transform=coarse,
        refined_transform=_random_sim3(1.6),
        coarse_residual=0.05,
        refined_residual=0.01,
        config=config,
    )
    assert not use and diag["two_stage_reason"] == "scale_change_exceeds_limit"
    use, diag = fv2.select_two_stage_sim3(
        coarse_transform=coarse,
        refined_transform=None,
        coarse_residual=0.05,
        refined_residual=float("inf"),
        config=config,
    )
    assert not use and diag["two_stage_reason"] == "refined_estimate_unavailable"


# ------------------------------------------------- Refiner composite input


def test_composite_orders_layers_by_depth_and_ignores_empty_layers() -> None:
    shape = (1, 1, 1, 1, 3)
    red = torch.zeros(1, 1, 3, 1, 3)
    red[:, :, 0] = 1.0
    blue = torch.zeros(1, 1, 3, 1, 3)
    blue[:, :, 2] = 1.0
    window_depth = torch.tensor([1.0, 3.0, 1.0]).view(*shape)
    window_alpha = torch.tensor([1.0, 1.0, 0.0]).view(*shape)
    context_depth = torch.full(shape, 2.0)
    context_alpha = torch.tensor([0.5, 0.5, 1.0]).view(*shape)
    out = fv2.composite_render_layers(
        red * window_alpha, window_depth, window_alpha,
        blue * context_alpha, context_depth, context_alpha,
    )
    # pixel 0: opaque window in front -> red only.
    assert torch.allclose(out[0, 0, :, 0, 0], torch.tensor([1.0, 0.0, 0.0]))
    # pixel 1: half-transparent context in front -> 0.5 blue + 0.5 red.
    assert torch.allclose(out[0, 0, :, 0, 1], torch.tensor([0.5, 0.0, 0.5]))
    # pixel 2: empty window -> context.
    assert torch.allclose(out[0, 0, :, 0, 2], torch.tensor([0.0, 0.0, 1.0]))


# ---------------------------------------------------------------- lifecycle


def test_lifecycle_prunes_only_scored_low_contribution_with_cap() -> None:
    config = fv2.FusionV2LifecycleConfig(
        enabled=True, min_contribution=1.0, max_prune_fraction=0.5
    )
    contribution = torch.tensor([0.0, 0.2, 0.5, 5.0, 0.0])
    visible = torch.tensor([1, 1, 1, 1, 0])
    mask = fv2.lifecycle_prune_mask(contribution, visible, config)
    # three scored candidates below 1.0, cap = floor(0.5 * 4) = 2 lowest.
    assert mask.tolist() == [True, True, False, False, False]


# ------------------------------------------------------------ campaigns




# ------------------------------------- post-alignment Refiner + two-stage


def _overlap_frame(frame_id: int, current: torch.Tensor, transform: torch.Tensor):
    from backend.pano_gs.spherical_selfi_global import OverlapFrameGeometry

    global_points = current @ transform[:3, :3].T + transform[:3, 3]
    count = int(current.shape[0])
    pose = torch.eye(4, dtype=current.dtype)
    return OverlapFrameGeometry(
        frame_id=frame_id,
        previous_index=0,
        current_index=0,
        bearing=torch.nn.functional.normalize(current, dim=-1),
        uv=torch.zeros(count, 2, dtype=current.dtype),
        previous_depth=torch.linalg.norm(global_points, dim=-1),
        current_depth=torch.linalg.norm(current, dim=-1),
        previous_points=global_points,
        current_points=current,
        previous_pose=pose,
        current_pose=torch.eye(4, dtype=current.dtype),
        holdout_mask=torch.zeros(count, dtype=torch.bool),
    )


def _host_backend(**fusion_overrides):
    host = SphericalSelfiGlobalBackend.__new__(SphericalSelfiGlobalBackend)
    host.rendered_alignment_irls_iterations = 3
    host.rendered_alignment_holdout_stride = 5
    host.fusion_v2_config = _enabled(
        refiner_post_alignment=True, refiner_global_context=False, **fusion_overrides
    )
    host.map = SimpleNamespace(anchor_count=lambda: 0)
    return host


def test_extracted_irls_helper_recovers_a_known_sim3() -> None:
    generator = torch.Generator().manual_seed(1)
    truth = _random_sim3(1.2)
    frames = [
        _overlap_frame(
            index,
            torch.randn(200, 3, generator=generator, dtype=torch.float64) * 3.0,
            truth,
        )
        for index in range(2)
    ]
    estimate, weights, residual = SphericalSelfiGlobalBackend._fit_global_map_irls_sim3(
        _host_backend(), frames
    )
    assert torch.allclose(estimate, truth, atol=1.0e-6)
    assert int(weights.numel()) == 400 and float(residual.max()) < 1.0e-6


def _post_alignment_case(coarse: torch.Tensor, truth: torch.Tensor, **overrides):
    from dataclasses import dataclass, field

    @dataclass
    class FakeObservation:
        refined_depth: torch.Tensor

        def with_geometry(self, *, refined_depth):
            return FakeObservation(refined_depth=refined_depth)

    @dataclass
    class FakePacket:
        observation: FakeObservation
        anchor_observation: object = None
        metadata: dict = field(default_factory=dict)

    host = _host_backend(**overrides)
    calls: dict = {}

    def refiner(packet, **kwargs):
        calls.update(kwargs)
        return FakePacket(
            observation=packet.observation,
            anchor_observation=object(),
            metadata={
                "voxel_anchor_refiner_enabled": True,
                "voxel_anchor_refiner_pending": False,
                "voxel_anchor_refined_render_depth": torch.ones(1, 2, 1, 4, 8),
                "voxel_anchor_refined_render_alpha": torch.ones(1, 2, 1, 4, 8),
            },
        )

    generator = torch.Generator().manual_seed(2)
    host.pose_canonicalized_packet_refiner = refiner
    host._overlap_frame_ids = lambda previous, current: (3, 4)
    host._collect_global_map_overlap_frame_geometry = (
        lambda previous, current, transform, frame_id: _overlap_frame(
            frame_id,
            torch.randn(100, 3, generator=generator, dtype=torch.float64) * 3.0
            + torch.tensor([0.0, 0.0, 6.0], dtype=torch.float64),
            truth,
        )
    )
    packet = FakePacket(observation=FakeObservation(refined_depth=torch.ones(1, 2, 1, 4, 8)))
    refined, transform, diagnostics = host._fusion_v2_post_alignment_refiner(
        None, packet, torch.eye(4, dtype=torch.float64), coarse
    )
    assert calls == {"return_refined_render": True}
    assert "voxel_anchor_refined_render_depth" not in refined.metadata
    return transform, diagnostics


def test_two_stage_uses_refined_submap_fit_when_held_out_residual_drops() -> None:
    truth = _random_sim3(1.2)
    coarse = truth.clone()
    coarse[:3, 3] += 0.05  # coarse feed-forward registration is slightly off
    transform, diagnostics = _post_alignment_case(coarse, truth)
    assert diagnostics["two_stage_used_refined"] is True
    assert diagnostics["two_stage_holdout_points"] == 40
    assert diagnostics["two_stage_train_points"] == 160
    assert torch.allclose(transform, truth, atol=1.0e-6)


def test_two_stage_falls_back_to_coarse_without_enough_improvement() -> None:
    truth = _random_sim3(1.2)
    transform, diagnostics = _post_alignment_case(
        truth.clone(), truth, two_stage_min_improvement=0.05
    )
    assert diagnostics["two_stage_used_refined"] is False
    assert torch.equal(transform, truth)
