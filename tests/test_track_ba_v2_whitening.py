import math

import pytest
import torch

from frontend.pano_droid.spherical_camera import spherical_log_residual
from geometry.bearing_noise import studentized_variance_factor
from models.spherical_selfi_stage3_ba import _so3_log_vector
from models.spherical_track_ba import SphericalTrackBA
from models.spherical_track_ba_synthetic import make_synthetic_sphere_window, relative_pose_errors


GRID = (128, 256)
DETECTION = {"bearing_noise": {"mode": "detection_domain"}}


def _window(seed: int):
    return make_synthetic_sphere_window(
        seed=seed,
        num_points=500,
        pixel_noise_sigma=1.0,
        pixel_noise_grid_hw=GRID,
        polar_point_fraction=0.6,
        prior_log_noise=0.1,
        init_rotation_noise_deg=1.0,
    )


def test_isotropic_mode_reproduces_default_solver_exactly():
    window = _window(0)
    default = SphericalTrackBA({})(window.init_poses_c2w, window.tracks())
    explicit = SphericalTrackBA({"bearing_noise": {"mode": "isotropic", "pixel_sigma": 3.0}})(
        window.init_poses_c2w, window.tracks(with_grid=True)
    )
    assert torch.equal(default.poses_c2w, explicit.poses_c2w)
    assert torch.equal(default.log_scale, explicit.log_scale)
    assert default.diagnostics["final_cost"] == explicit.diagnostics["final_cost"]
    assert explicit.diagnostics["bearing_noise_mode"] == "isotropic"


def test_detection_domain_requires_grid_and_s2_residual():
    window = _window(1)
    with pytest.raises(ValueError, match="detection grid"):
        SphericalTrackBA(DETECTION)(window.init_poses_c2w, window.tracks())
    with pytest.raises(ValueError, match="erp_pixel"):
        SphericalTrackBA({**DETECTION, "residual_mode": "erp_pixel"})


def test_track_selection_keeps_observation_grid():
    tracks = _window(2).tracks(with_grid=True)
    assert tracks.obs_grid_hw is not None
    assert torch.equal(tracks.obs_grid_hw[0], torch.tensor([float(GRID[0]), float(GRID[1])]))
    keep = torch.arange(tracks.num_tracks) % 2 == 0
    subset = tracks.select(keep)
    assert subset.obs_grid_hw is not None and int(subset.obs_grid_hw.shape[0]) == subset.num_observations


def test_whitened_residuals_are_chi_square_at_the_truth():
    window = _window(3)
    tracks = window.tracks(with_grid=True)
    solver = SphericalTrackBA(DETECTION)
    problem, _ = solver.initial_state(window.init_poses_c2w, tracks)
    truth = window.true_bearings(tracks.obs_frame, tracks.obs_keypoint).to(problem["obs_bearing"])
    residual = spherical_log_residual(problem["obs_bearing"], truth)
    whitened = torch.einsum("nij,nj->ni", problem["obs_sqrt_info"], residual)
    per_dof = float(whitened.square().sum(dim=-1).mean() / 2.0)
    assert 0.9 < per_dof < 1.1


def test_detection_domain_beats_isotropic_on_anisotropic_pixel_noise():
    isotropic_errors, detection_errors = [], []
    for seed in range(10):
        window = _window(seed)
        isotropic = SphericalTrackBA({})(window.init_poses_c2w, window.tracks())
        detection = SphericalTrackBA(DETECTION)(window.init_poses_c2w, window.tracks(with_grid=True))
        assert isotropic.accepted and detection.accepted
        isotropic_errors.append(float(relative_pose_errors(isotropic.poses_c2w, window.gt_poses_c2w)["rotation_deg"].mean()))
        detection_errors.append(float(relative_pose_errors(detection.poses_c2w, window.gt_poses_c2w)["rotation_deg"].mean()))
    assert sum(detection_errors) < 0.85 * sum(isotropic_errors)


def test_detection_domain_covariance_is_consistent():
    nees = []
    for seed in range(8):
        window = _window(seed)
        result = SphericalTrackBA(DETECTION)(window.init_poses_c2w, window.tracks(with_grid=True))
        assert result.accepted
        assert result.diagnostics["bearing_noise_mode"] == "detection_domain"
        assert 0.5 < result.diagnostics["bearing_variance_factor"] < 1.5
        for frame in range(1, window.num_views):
            estimate = torch.linalg.inv(result.poses_c2w[0]) @ result.poses_c2w[frame]
            truth = torch.linalg.inv(window.gt_poses_c2w[0]) @ window.gt_poses_c2w[frame]
            error = torch.linalg.inv(truth) @ estimate.double()
            vector = torch.cat([error[:3, 3], _so3_log_vector(error[:3, :3])])
            covariance = result.relative_pose_covariance[f"0-{frame}"].double()
            nees.append(float(vector @ torch.linalg.solve(covariance, vector)))
    mean = sum(nees) / len(nees)
    assert 3.0 < mean < 12.0  # 6-DoF: expectation 6


def test_score_table_moves_confidence_into_the_noise_model():
    window = _window(4)
    tracks = window.tracks(with_grid=True)
    tracks.track_confidence = torch.linspace(0.0, 1.0, tracks.num_tracks)
    solver = SphericalTrackBA(
        {"bearing_noise": {"mode": "detection_domain", "score_sigma_table": [[0.0, 2.0], [1.0, 0.0]]}}
    )
    problem, _ = solver.initial_state(window.init_poses_c2w, tracks)
    assert problem["score_in_sigma"]
    information = problem["obs_sqrt_info"].transpose(-1, -2) @ problem["obs_sqrt_info"]
    trace = information.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    score = tracks.track_confidence[tracks.obs_track]
    low, high = score < 0.2, score > 0.8
    assert float(trace[low].mean()) < 0.25 * float(trace[high].mean())


def test_studentized_variance_factor_is_unbiased_and_robust():
    generator = torch.Generator().manual_seed(5)
    count = 20000
    redundancy = 0.3 + 0.7 * torch.rand(count, generator=generator, dtype=torch.float64)
    # Anisotropic fitted residuals: row variances (2 rho) split unevenly.
    split = torch.rand(count, generator=generator, dtype=torch.float64)
    variance = torch.stack([2.0 * redundancy * split, 2.0 * redundancy * (1.0 - split)], dim=-1)
    residual = torch.randn(count, 2, generator=generator, dtype=torch.float64) * (2.25 * variance).sqrt()
    residual[:500] *= 30.0  # outliers
    factor = studentized_variance_factor(residual.norm(dim=-1), redundancy)
    assert factor == pytest.approx(2.25, rel=0.08)
    assert math.isfinite(factor)
