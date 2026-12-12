"""Track BA v2 (upgrade plan P3): synthetic spherical scenes only."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from geometry.spherical_erp import erp_pixel_to_unit_ray
from models.sphereglue_local_ba import SphereGlueLocalBAMatcher
from models.spherical_track_ba import (
    SphericalTrackBA,
    build_tracks_from_pairwise_matches,
    merge_track_ba_v2_config,
    track_ba_result_to_stage3_output,
)
from models.spherical_track_ba_synthetic import (
    make_synthetic_sphere_window,
    relative_pose_errors,
)
import time
from models.spherical_selfi_stage3_ba import BlockSparseSphericalBA


def formal_legacy_solver() -> BlockSparseSphericalBA:
    """The formal-mainline pose-only fixed-depth local BA configuration."""

    return BlockSparseSphericalBA(
        iterations=8,
        damping=1.0e-4,
        huber_delta_deg=0.5,
        pose_prior_weight=1.0e-3,
        depth_prior_weight=1.0e-2,
        max_pose_update_deg=30.0,
        max_translation_update=1.0,
        max_logdepth_update=0.7,
        min_factors=128,
        residual_worse_tolerance=1.05,
        min_depth=0.05,
        max_depth=20.0,
        solver_mode="standard_lm",
        dense_depth_mode="none",
        gauge_mode="initial_baseline",
        lm_max_trials=8,
        lm_acceptance_eta=1.0e-6,
        pose_update_side="right",
        jacobian_mode="analytic",
        depth_parameterization="fixed",
    )


def run_legacy(window, solver: BlockSparseSphericalBA) -> tuple[torch.Tensor, bool, float]:
    cache = window.legacy_cache()
    poses = window.init_poses_c2w.float().unsqueeze(0)
    queries = cache.queries_per_source
    dense = torch.ones(1, window.num_views, 1, 2, 4)
    start = time.perf_counter()
    output = solver(poses, dense, cache, initial_sparse_depth=cache.source_depth.clamp(0.05, 20.0))
    elapsed = 1000.0 * (time.perf_counter() - start)
    _ = queries
    return output.poses_c2w[0].double(), bool(output.accepted[0]), elapsed


def _max_rotation_error(poses: torch.Tensor, gt: torch.Tensor) -> float:
    return float(relative_pose_errors(poses, gt)["rotation_deg"].max())


def _mean_rotation_error(poses: torch.Tensor, gt: torch.Tensor) -> float:
    return float(relative_pose_errors(poses, gt)["rotation_deg"].mean())


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------


def _bearings(count: int) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn(count, 3), dim=-1)


def test_union_find_merges_tracks_and_rejects_inconsistent_components() -> None:
    torch.manual_seed(0)
    bearings = [_bearings(3) for _ in range(3)]
    depth = [torch.full((3,), 2.0) for _ in range(3)]
    pairs = [
        # keypoint 0 forms a consistent 3-view track.
        (0, 1, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([0.8, 0.9])),
        (1, 2, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([0.6, 0.9])),
        # (0,1)->(1,1)->(2,1) and (0,1)->(2,2): two frame-2 keypoints, inconsistent.
        (0, 2, torch.tensor([1]), torch.tensor([2]), torch.tensor([0.3])),
    ]
    rejected = build_tracks_from_pairwise_matches(bearings, depth, pairs, conflict_policy="reject")
    assert rejected.num_tracks == 1
    assert rejected.metadata["rejected_inconsistent"] == 1
    assert rejected.ref_frame.tolist() == [0]
    torch.testing.assert_close(rejected.track_confidence, torch.tensor([0.7]))
    assert rejected.obs_is_reference.sum() == 1
    assert sorted(rejected.obs_frame.tolist()) == [0, 1, 2]

    greedy = build_tracks_from_pairwise_matches(bearings, depth, pairs, conflict_policy="greedy")
    # The weakest conflicting match is skipped; both tracks survive.
    assert greedy.num_tracks == 2
    assert greedy.metadata["skipped_conflicting_matches"] == 1
    for track in range(greedy.num_tracks):
        frames = greedy.obs_frame[greedy.obs_track == track]
        assert frames.unique().numel() == frames.numel()

    pairwise = build_tracks_from_pairwise_matches(bearings, depth, pairs, merge=False)
    assert pairwise.num_tracks == 5
    assert (pairwise.obs_frame[pairwise.obs_is_reference] < 2).all()


def test_track_reference_requires_a_valid_prior_depth() -> None:
    bearings = [_bearings(1) for _ in range(2)]
    depth = [torch.tensor([float("nan")]), torch.tensor([3.0])]
    tracks = build_tracks_from_pairwise_matches(
        bearings, depth, [(0, 1, torch.tensor([0]), torch.tensor([0]), torch.tensor([1.0]))]
    )
    assert tracks.num_tracks == 1
    assert tracks.ref_frame.tolist() == [1]


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("track_bearing", [True, False])
def test_noise_free_bearings_recover_gt_poses_and_frame_scale(track_bearing: bool) -> None:
    window = make_synthetic_sphere_window(seed=3, prior_scale=[1.0, 1.0, 1.1, 1.0])
    solver = SphericalTrackBA(
        {"scale_prior_sigma": 0.0, "variables": {"track_bearing": track_bearing}}
    )
    result = solver(window.init_poses_c2w, window.tracks())
    assert result.accepted, result.diagnostics["reason"]
    assert _max_rotation_error(window.init_poses_c2w, window.gt_poses_c2w) > 0.3
    assert _max_rotation_error(result.poses_c2w, window.gt_poses_c2w) < 1.0e-4
    torch.testing.assert_close(result.poses_c2w, window.gt_poses_c2w, atol=1.0e-6, rtol=0.0)
    expected_scale = torch.tensor([1.0, 1.0, 1.0 / 1.1, 1.0], dtype=torch.float64)
    torch.testing.assert_close(torch.exp(result.log_scale), expected_scale, atol=1.0e-6, rtol=0.0)
    diagnostics = result.diagnostics
    for key in (
        "num_tracks",
        "num_inlier_tracks",
        "initial_cost",
        "final_cost",
        "iterations",
        "time_ms",
        "per_frame_scale",
    ):
        assert key in diagnostics
    assert diagnostics["final_cost"] < diagnostics["initial_cost"]
    assert 0 < diagnostics["iterations"] <= 20 + 10


def test_biased_prior_with_noisy_bearings_beats_legacy_pose_only_ba() -> None:
    # Wide baseline relative to depth, so a per-frame prior-depth bias leaks
    # into the fixed-depth legacy pose estimate.
    legacy = formal_legacy_solver()
    solver = SphericalTrackBA()
    v2_errors, legacy_errors, init_errors = [], [], []
    v2_direction, legacy_direction = [], []
    for seed in range(4):
        window = make_synthetic_sphere_window(
            seed=100 + seed,
            step_translation=1.0,
            bearing_noise_deg=0.1,
            prior_scale=[1.0, 0.85, 1.25, 1.1],
            prior_log_noise=0.03,
        )
        tracks = solver.build_tracks(
            window.keypoint_bearings, window.keypoint_prior_depth, window.pair_matches
        )
        result = solver(window.init_poses_c2w, tracks)
        assert result.accepted
        legacy_poses, _, _ = run_legacy(window, legacy)
        v2_errors.append(_mean_rotation_error(result.poses_c2w, window.gt_poses_c2w))
        legacy_errors.append(_mean_rotation_error(legacy_poses, window.gt_poses_c2w))
        init_errors.append(_mean_rotation_error(window.init_poses_c2w, window.gt_poses_c2w))
        v2_direction.append(float(relative_pose_errors(result.poses_c2w, window.gt_poses_c2w)["translation_dir_deg"].mean()))
        legacy_direction.append(float(relative_pose_errors(legacy_poses, window.gt_poses_c2w)["translation_dir_deg"].mean()))
        expected = torch.log(window.prior_scale[0] / window.prior_scale)
        assert float((result.log_scale - expected).abs().max()) < 0.02
    assert sum(v2_errors) < sum(legacy_errors)
    assert sum(v2_direction) < 0.5 * sum(legacy_direction)
    assert max(v2_errors) < 0.05
    assert sum(v2_errors) < 0.1 * sum(init_errors)


def _tiny_problem(kernel: str = "none"):
    window = make_synthetic_sphere_window(
        seed=7, views=3, num_points=12, bearing_noise_deg=0.2, prior_log_noise=0.05
    )
    solver = SphericalTrackBA(
        {
            "robust": {"kernel": kernel},
            "depth_prior": {"robust_k": 0.0},
            "solver": {"diagonal_floor": 1.0e-15},
            "min_tracks": 1,
        }
    )
    tracks = window.tracks()
    problem, state = solver.initial_state(window.init_poses_c2w, tracks)
    bearing_active = solver._bearing_active(problem)
    depth_active = solver._depth_active(problem)
    kwargs = {
        "width": solver.robust_end,
        "bearing_active": bearing_active,
        "depth_active": depth_active,
        "pose_prior_weight": 0.5,
        "initial_poses": state.poses.clone(),
    }
    return solver, problem, state, kwargs


def test_schur_step_equals_full_dense_normal_equation_solve() -> None:
    solver, problem, state, kwargs = _tiny_problem("cauchy")
    terms = solver._terms(problem, state, linearize=True, **kwargs)
    camera_dim = int(terms.gc.numel())
    tracks, point_dim = int(terms.hpp.shape[0]), int(terms.hpp.shape[-1])
    assert point_dim == 3
    size = camera_dim + tracks * point_dim
    full = torch.zeros(size, size, dtype=torch.float64)
    full[:camera_dim, :camera_dim] = terms.hcc
    for track in range(tracks):
        rows = slice(camera_dim + track * point_dim, camera_dim + (track + 1) * point_dim)
        full[:camera_dim, rows] = terms.hcp[track]
        full[rows, :camera_dim] = terms.hcp[track].T
        full[rows, rows] = terms.hpp[track]
    gradient = torch.cat([terms.gc, terms.gp.reshape(-1)])
    dense = -torch.linalg.solve(full, gradient)
    camera_step, point_step = solver._solve_schur(terms, 0.0)
    torch.testing.assert_close(camera_step, dense[:camera_dim], atol=1.0e-9, rtol=1.0e-7)
    torch.testing.assert_close(point_step.reshape(-1), dense[camera_dim:], atol=1.0e-9, rtol=1.0e-7)


def test_analytic_gradient_matches_finite_difference_of_the_cost() -> None:
    solver, problem, state, kwargs = _tiny_problem("none")
    # Move off the initialization so the pose prior is active as well.
    terms = solver._terms(problem, state, linearize=True, **kwargs)
    camera_step, point_step = solver._solve_schur(terms, 1.0)
    state = solver._retract(state, 0.3 * camera_step, 0.3 * point_step)
    terms = solver._terms(problem, state, linearize=True, **kwargs)
    camera_dim = int(terms.gc.numel())
    point_dim = int(terms.gp.shape[-1])

    def cost(camera: torch.Tensor, point: torch.Tensor) -> float:
        moved = solver._retract(state, camera, point)
        return float(solver._terms(problem, moved, linearize=False, **kwargs).cost)

    epsilon = 1.0e-6
    for column in range(camera_dim):
        step = torch.zeros(camera_dim, dtype=torch.float64)
        step[column] = epsilon
        zero = torch.zeros_like(terms.gp)
        numeric = (cost(step, zero) - cost(-step, zero)) / (2.0 * epsilon)
        assert numeric == pytest.approx(float(terms.gc[column]), rel=1.0e-4, abs=1.0e-4)
    for track in range(3):
        for column in range(point_dim):
            step = torch.zeros_like(terms.gp)
            step[track, column] = epsilon
            zero = torch.zeros(camera_dim, dtype=torch.float64)
            numeric = (cost(zero, step) - cost(zero, -step)) / (2.0 * epsilon)
            assert numeric == pytest.approx(float(terms.gp[track, column]), rel=1.0e-4, abs=1.0e-4)


def test_wrong_associations_are_handled_by_robust_kernel_and_outlier_stage() -> None:
    window = make_synthetic_sphere_window(
        seed=11, bearing_noise_deg=0.05, outlier_ratio=0.15, prior_scale=[1.0, 1.0, 1.1, 1.0]
    )
    robust = SphericalTrackBA()
    tracks = robust.build_tracks(window.keypoint_bearings, window.keypoint_prior_depth, window.pair_matches)
    result = robust(window.init_poses_c2w, tracks)
    assert result.accepted
    assert result.diagnostics["stage2"]["attempted"]
    assert result.diagnostics["num_inlier_tracks"] < tracks.num_tracks
    naive = SphericalTrackBA(
        {"robust": {"kernel": "none"}, "outlier_rejection": {"enabled": False}, "depth_prior": {"robust_k": 0.0}}
    )(window.init_poses_c2w, tracks)
    robust_error = _mean_rotation_error(result.poses_c2w, window.gt_poses_c2w)
    naive_error = _mean_rotation_error(naive.poses_c2w, window.gt_poses_c2w)
    assert robust_error < 0.02
    assert robust_error < naive_error


def test_relative_pose_covariance_is_symmetric_positive_definite() -> None:
    window = make_synthetic_sphere_window(seed=5, bearing_noise_deg=0.1)
    result = SphericalTrackBA()(window.init_poses_c2w, window.tracks())
    assert result.accepted
    covariance = result.camera_covariance
    assert covariance is not None and covariance.shape == (21, 21)
    torch.testing.assert_close(covariance, covariance.T, atol=1.0e-12, rtol=1.0e-9)
    assert sorted(result.relative_pose_covariance) == ["0-1", "0-2", "0-3", "1-2", "1-3", "2-3"]
    for value in result.relative_pose_covariance.values():
        assert value.shape == (6, 6)
        assert torch.linalg.eigvalsh(0.5 * (value + value.T)).min() > 0.0
    assert len(result.diagnostics["relative_pose_covariance"]["1-2"]) == 6


def test_insufficient_tracks_keep_the_feed_forward_poses() -> None:
    window = make_synthetic_sphere_window(seed=2, num_points=8)
    result = SphericalTrackBA({"min_tracks": 64})(window.init_poses_c2w, window.tracks())
    assert not result.accepted
    assert result.diagnostics["reason"] == "insufficient_tracks"
    torch.testing.assert_close(result.poses_c2w, window.init_poses_c2w)
    torch.testing.assert_close(result.log_scale, torch.zeros(4, dtype=torch.float64))


def test_erp_pixel_residual_is_an_explicit_ablation_only() -> None:
    assert SphericalTrackBA().residual_mode == "s2_tangent"
    window = make_synthetic_sphere_window(seed=4, bearing_noise_deg=0.05)
    result = SphericalTrackBA({"residual_mode": "erp_pixel"})(window.init_poses_c2w, window.tracks())
    assert result.diagnostics["residual_mode"] == "erp_pixel"
    nowrap = SphericalTrackBA({"residual_mode": "erp_pixel_nowrap"})(window.init_poses_c2w, window.tracks())
    assert nowrap.diagnostics["residual_mode"] == "erp_pixel_nowrap"
    with pytest.raises(ValueError, match="residual_mode"):
        SphericalTrackBA({"residual_mode": "pinhole"})


def test_config_merge_rejects_unknown_keys_and_inherits_legacy_trust_region() -> None:
    merged = merge_track_ba_v2_config(
        {"robust": {"end_deg": 0.2}},
        legacy_local_ba={"max_pose_update_deg": 12.0, "max_translation_update": 0.5},
    )
    assert merged["robust"]["end_deg"] == 0.2
    assert merged["robust"]["start_deg"] == 1.0
    assert merged["max_pose_update_deg"] == 12.0
    assert merged["max_translation_update"] == 0.5
    with pytest.raises(ValueError, match="Unknown track_ba_v2"):
        merge_track_ba_v2_config({"robust": {"widht": 1.0}})


def test_stage3_output_applies_per_frame_scale_to_dense_depth_only_when_accepted() -> None:
    window = make_synthetic_sphere_window(seed=3, prior_scale=[1.0, 1.0, 1.1, 1.0])
    result = SphericalTrackBA()(window.init_poses_c2w, window.tracks())
    assert result.accepted
    poses = window.init_poses_c2w.float().unsqueeze(0)
    dense = torch.full((1, 4, 1, 4, 8), 2.0)
    dense[0, 2, 0, 0, 0] = float("nan")
    sparse = torch.ones(1, 4, 5)
    output = track_ba_result_to_stage3_output(result, poses, dense, sparse, apply_depth_scale=True)
    assert bool(output.accepted[0])
    scale = torch.exp(result.log_scale).float()
    torch.testing.assert_close(output.dense_depth[0, 2, 0, 1], torch.full((8,), 2.0) * scale[2])
    assert torch.isnan(output.dense_depth[0, 2, 0, 0, 0])
    assert bool(output.depth_affine_accepted[0, 2]) and not bool(output.depth_affine_accepted[0, 0])
    torch.testing.assert_close(output.sparse_depth[0, 2], torch.ones(5) * scale[2])
    unscaled = track_ba_result_to_stage3_output(result, poses, dense, sparse, apply_depth_scale=False)
    torch.testing.assert_close(unscaled.dense_depth, dense, equal_nan=True)


# ---------------------------------------------------------------------------
# Full-resolution keypoints
# ---------------------------------------------------------------------------


class _RecordingSuperPoint(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shapes: list[tuple[int, ...]] = []

    def extract(self, image: torch.Tensor, *, resize=None):
        assert resize is None
        self.shapes.append(tuple(image.shape))
        height, width = int(image.shape[-2]), int(image.shape[-1])
        xs = torch.linspace(3.0, width - 4.0, 6)
        ys = torch.linspace(3.0, height - 4.0, 6)
        keypoints = torch.stack([xs, ys], dim=-1)
        descriptors = torch.zeros(6, 256)
        descriptors[:, :6] = torch.eye(6)
        return {
            "keypoints": keypoints.unsqueeze(0),
            "descriptors": descriptors.unsqueeze(0),
            "keypoint_scores": torch.linspace(0.9, 0.4, 6).unsqueeze(0),
        }


class _IdentitySphereGlue(torch.nn.Module):
    def forward(self, data):
        count = min(int(data["h1"].shape[1]), int(data["h2"].shape[1]))
        matches = torch.full((1, int(data["h1"].shape[1])), -1, dtype=torch.long)
        matches[0, :count] = torch.arange(count)
        confidence = torch.zeros(1, int(data["h1"].shape[1]))
        confidence[0, :count] = 0.7
        return {"matches0": matches, "matching_scores0": confidence}


def test_full_resolution_keypoints_use_exact_bearings_and_low_res_depth() -> None:
    superpoint = _RecordingSuperPoint()
    matcher = SphereGlueLocalBAMatcher(
        {"num_queries": 6, "extractor_max_keypoints": 6, "knn": 2, "full_resolution_keypoints": True},
        device="cpu",
        superpoint=superpoint,
        sphereglue=_IdentitySphereGlue(),
    )
    images = torch.rand(1, 3, 3, 8, 16)
    depth = torch.linspace(1.0, 3.0, 16).view(1, 1, 1, 1, 16).expand(1, 3, 1, 8, 16).contiguous()
    full = [torch.rand(3, 32, 64) for _ in range(3)]
    cache, window = matcher.build_window(images, depth, keypoint_images=full)
    assert superpoint.shapes == [(3, 32, 64)] * 3
    frame = window.frames[0]
    keypoints = frame.keypoints_xy
    expected_bearing = erp_pixel_to_unit_ray(keypoints + 0.5, 32, 64)
    torch.testing.assert_close(frame.bearing, expected_bearing)
    torch.testing.assert_close(frame.uv, (keypoints + 0.5) * 0.25)
    # The low-resolution bearing of the rescaled uv is the same ray.
    torch.testing.assert_close(erp_pixel_to_unit_ray(frame.uv, 8, 16), expected_bearing, atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(cache.source_ray[0, 0, : frame.count], expected_bearing)
    assert cache.metadata["full_resolution_keypoints"] is True
    assert len(window.pairs) == 3
    assert window.keypoint_hw == [(32, 64)] * 3
    # Disabled path: SuperPoint sees the resized network input.
    superpoint.shapes.clear()
    matcher.build_cache(images, depth)
    assert superpoint.shapes == [(3, 8, 16)] * 3


# ---------------------------------------------------------------------------
# Campaign configs
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Runtime integration (synthetic frozen stack, test-double matcher)
# ---------------------------------------------------------------------------


def _runtime_frontend(tmp_path: Path, local_ba: dict):
    from frontend.spherical_selfi.runtime import SphericalSelfiWindowFrontend
    from models.spherical_selfi_gaussian_head import SphericalSelfiGaussianHead
    from training.train_spherical_selfi_gaussian_head import default_config as stage2_default_config

    config = stage2_default_config()
    config["image"] = {"height": 16, "width": 32, "head_height": 16, "head_width": 32}
    config["head"].update({"channels": [8, 12, 16, 24], "mlp_hidden_dim": 12})
    head = SphericalSelfiGaussianHead(**config["head"], renderer_config=config)
    checkpoint = tmp_path / "stage2_track_ba_v2.pt"
    torch.save(
        {
            "format": "spherical_selfi_gaussian_head_v1",
            "head": head.state_dict(),
            "adapter_sha256": "synthetic-no-checkpoint",
            "global_step": 0,
            "metrics": {},
            "best_val_psnr": None,
        },
        checkpoint,
    )
    config["stage2_checkpoint"] = {"path": str(checkpoint)}
    config["SphericalSelfiRuntime"] = {
        "enabled": True,
        "feature_device": "cpu",
        "head_device": "cpu",
        "feature_amp": False,
        "window": {"size": 4, "stride": 2, "verification_size": [4, 8]},
        "local_ba": local_ba,
    }
    return SphericalSelfiWindowFrontend(config)


def test_default_runtime_keeps_the_legacy_solver(tmp_path: Path) -> None:
    frontend = _runtime_frontend(tmp_path, {"enabled": True})
    assert frontend.local_ba_solver == "legacy"
    assert frontend.track_ba_v2 is None
    assert frontend.local_ba_full_resolution_keypoints is False
    assert frontend._track_ba_v2_packet_metadata({"accepted": True}) == {}


def test_track_ba_v2_requires_the_sphereglue_matcher(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="track_ba_v2"):
        _runtime_frontend(tmp_path, {"enabled": True, "solver": "track_ba_v2"})
    with pytest.raises(ValueError, match="solver"):
        _runtime_frontend(tmp_path, {"enabled": True, "solver": "v3"})


def test_track_ba_v2_runtime_path_publishes_through_existing_outputs(tmp_path: Path) -> None:
    from PIL import Image

    from frontend.pano_droid.interfaces import FrontendOutput, PanoFrame

    frontend = _runtime_frontend(tmp_path, {"enabled": True})
    # Switch the constructed frontend to the v2 path with test-double networks
    # (the real SuperPoint/SphereGlue checkpoints are external research deps).
    superpoint = _RecordingSuperPoint()
    frontend.local_ba_matcher_name = "superpoint_sphereglue"
    frontend.local_ba_solver = "track_ba_v2"
    frontend.local_ba_full_resolution_keypoints = True
    frontend.sphereglue_local_ba_matcher = SphereGlueLocalBAMatcher(
        {"num_queries": 6, "extractor_max_keypoints": 6, "knn": 2, "min_depth": 1.0e-3, "max_depth": 1.0e3},
        device="cpu",
        superpoint=superpoint,
        sphereglue=_IdentitySphereGlue(),
    )
    frontend.track_ba_v2 = SphericalTrackBA({"min_tracks": 1, "min_depth": 1.0e-3, "max_depth": 1.0e3})
    frames = []
    for frame_id in range(4):
        path = tmp_path / f"frame_{frame_id}.png"
        Image.fromarray((torch.rand(32, 64, 3) * 255).byte().numpy()).save(path)
        frames.append(
            PanoFrame(torch.rand(3, 16, 32), float(frame_id), frame_id, meta={"path": str(path)})
        )
    for frame in frames:
        frontend.track(frame)
    outputs = frontend.pop_ready_outputs() + frontend.flush()
    diagnostics = frontend.consume_local_ba_diagnostics()
    packets = frontend.consume_local_gaussian_windows()

    assert superpoint.shapes and all(shape == (3, 32, 64) for shape in superpoint.shapes)
    assert len(diagnostics) == 1
    ba = diagnostics[0]["ba_diagnostics"]
    assert ba["solver"] == "track_ba_v2"
    assert ba["num_tracks"] == 6
    for key in ("per_frame_scale", "time_ms", "keypoint_counts", "reason"):
        assert key in ba
    assert diagnostics[0]["matching_metadata"]["full_resolution_keypoints"] is True
    assert len(packets) == 1
    metadata = packets[0].metadata
    assert metadata["local_ba_solver"] == "track_ba_v2"
    assert len(metadata["local_ba_v2_per_frame_scale"]) == 4
    assert all(isinstance(output, FrontendOutput) for output in outputs)
    assert sorted(int(output.frame_id) for output in outputs) == [0, 1, 2, 3]
    for output in outputs:
        assert output.pose_c2w.shape == (4, 4)
        assert output.world_points is not None
