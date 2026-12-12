import math

import pytest
import torch

from frontend.spherical_selfi.keyframe_gate import (
    GateFeatures,
    KeyframeScheduler,
    angle_between,
    compose_relative_pose,
    interpolate_c2w,
    merge_keyframe_config,
    resolve_nonkeyframe_poses,
    rotation_ransac,
    so3_exp,
    solid_angle_weights,
    spherical_pose_only_ba,
)


def _pose(rotation_vector, center) -> torch.Tensor:
    pose = torch.eye(4, dtype=torch.float64)
    pose[:3, :3] = so3_exp(torch.tensor(rotation_vector, dtype=torch.float64))
    pose[:3, 3] = torch.tensor(center, dtype=torch.float64)
    return pose


class _Scene:
    """Random points around the trajectory; features remember point ids."""

    def __init__(self, count: int = 600, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        direction = torch.nn.functional.normalize(torch.randn(count, 3, generator=generator, dtype=torch.float64), dim=-1)
        self.points = direction * (2.0 + 6.0 * torch.rand(count, 1, generator=generator, dtype=torch.float64))
        self.ids: dict[int, torch.Tensor] = {}
        self.generator = generator

    def features(self, pose: torch.Tensor, *, keep: float = 0.9, noise_deg: float = 0.05) -> GateFeatures:
        count = int(self.points.shape[0])
        visible = torch.rand(count, generator=self.generator) < keep
        ids = torch.nonzero(visible).flatten()
        local = (self.points[ids] - pose[:3, 3]) @ pose[:3, :3]
        bearing = torch.nn.functional.normalize(local, dim=-1)
        bearing = torch.nn.functional.normalize(
            bearing + math.radians(noise_deg) * torch.randn(bearing.shape, generator=self.generator, dtype=torch.float64), dim=-1
        )
        features = GateFeatures(
            keypoints_xy=torch.zeros(len(ids), 2),
            descriptors=torch.zeros(len(ids), 4),
            scores=torch.ones(len(ids)),
            bearing=bearing.float(),
            keypoint_hw=(512, 1024),
        )
        self.ids[id(features)] = ids
        return features

    def match(self, first: GateFeatures, second: GateFeatures):
        a, b = self.ids[id(first)], self.ids[id(second)]
        position = {int(v): i for i, v in enumerate(b.tolist())}
        pairs = [(i, position[int(v)]) for i, v in enumerate(a.tolist()) if int(v) in position]
        first_index = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        second_index = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        return first_index, second_index, torch.ones(len(pairs))

    def depth_for(self, features: GateFeatures, pose: torch.Tensor) -> torch.Tensor:
        return (self.points[self.ids[id(features)]] - pose[:3, 3]).norm(dim=-1)


def test_config_validation_and_defaults():
    config = merge_keyframe_config({})
    assert config["mode"] == "all" and config["parallax_deg"] == 2.0
    with pytest.raises(ValueError):
        merge_keyframe_config({"mode": "every"})
    with pytest.raises(ValueError):
        merge_keyframe_config({"pose": {"bogus": 1}})
    with pytest.raises(ValueError):
        merge_keyframe_config({"min_gap": 3, "max_gap": 2})


def test_rotation_ransac_recovers_rotation_with_outliers():
    generator = torch.Generator().manual_seed(1)
    source = torch.nn.functional.normalize(torch.randn(400, 3, generator=generator, dtype=torch.float64), dim=-1)
    rotation = so3_exp(torch.tensor([0.3, -0.5, 0.2], dtype=torch.float64))
    target = source @ rotation.T
    target[:120] = torch.nn.functional.normalize(torch.randn(120, 3, generator=generator, dtype=torch.float64), dim=-1)
    estimate, inliers = rotation_ransac(
        source, target, solid_angle_weights(source), iterations=128, inlier_rad=math.radians(1.0), generator=generator
    )
    assert torch.allclose(estimate, rotation, atol=1.0e-6)
    assert int(inliers[120:].sum()) == 280


def test_pure_rotation_is_not_a_keyframe_but_translation_is():
    scene = _Scene()
    scheduler = KeyframeScheduler({"mode": "parallax", "min_matches": 32})
    origin = _pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert scheduler.decide(0, scene.features(origin), scene.match).is_keyframe
    turned = _pose([0.0, math.radians(35.0), 0.0], [0.0, 0.0, 0.0])
    decision = scheduler.decide(1, scene.features(turned), scene.match)
    assert not decision.is_keyframe and decision.reason == "redundant"
    assert decision.rotation_deg == pytest.approx(35.0, abs=0.5)
    assert decision.parallax_deg < 0.3
    moved = _pose([0.0, 0.0, 0.0], [0.6, 0.0, 0.0])
    decision = scheduler.decide(2, scene.features(moved), scene.match)
    assert decision.is_keyframe and decision.reason == "parallax"


def test_covisibility_drop_max_gap_heldout_and_weak_tracking():
    scene = _Scene()
    heldout = {3}
    scheduler = KeyframeScheduler(
        {"mode": "parallax", "min_matches": 32, "max_gap": 4, "min_covisibility": 0.6},
        is_heldout=lambda frame: frame in heldout,
    )
    pose = _pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    scheduler.decide(0, scene.features(pose, keep=0.95), scene.match)
    sparse = scene.features(pose, keep=0.5)
    assert scheduler.decide(1, sparse, scene.match).reason == "covisibility"
    # Same pose, every keyframe point visible: redundant until max_gap, but a
    # held-out frame is deferred.
    assert scheduler.decide(2, scene.features(pose, keep=1.0), scene.match).reason == "redundant"
    assert scheduler.decide(3, scene.features(pose, keep=1.0), scene.match).reason == "heldout_deferred"
    assert scheduler.decide(4, scene.features(pose, keep=1.0), scene.match).reason == "redundant"
    assert scheduler.decide(5, scene.features(pose, keep=1.0), scene.match).reason == "max_gap"
    scheduler.decide(6, scene.features(pose, keep=1.0), scene.match)
    weak = scene.features(pose, keep=0.02)
    assert scheduler.decide(7, weak, scene.match).reason == "weak_tracking"


def _track_all(scheduler: KeyframeScheduler, *, force: bool = False) -> None:
    for item, host in scheduler.ready_nonkeyframes(force=force):
        scheduler.track_nonkeyframe(item, host)


def test_stride_mode():
    scheduler = KeyframeScheduler({"mode": "stride", "stride": 3})
    flags = [scheduler.decide(frame, None, None).is_keyframe for frame in range(8)]
    assert flags == [True, False, False, True, False, False, True, False]
    # Non-keyframes wait for their host's window, then fall back to interpolation.
    assert scheduler.records == {} and len(scheduler.pending) == 5
    for keyframe in (0, 3):
        scheduler.register_host(keyframe, window_id=0, local_pose_c2w=torch.eye(4), keypoint_depth=None)
    _track_all(scheduler)
    assert sorted(scheduler.records) == [1, 2, 4, 5]
    assert all(record.mode == "interpolate" for record in scheduler.records.values())
    _track_all(scheduler, force=True)
    assert scheduler.records[7].next_keyframe_id is None


def test_pose_only_ba_recovers_relative_pose_with_outliers():
    generator = torch.Generator().manual_seed(2)
    points = torch.nn.functional.normalize(torch.randn(300, 3, generator=generator, dtype=torch.float64), dim=-1)
    points = points * (2.0 + 5.0 * torch.rand(300, 1, generator=generator, dtype=torch.float64))
    relative = _pose([0.05, -0.2, 0.03], [0.4, -0.1, 0.2])
    local = (points - relative[:3, 3]) @ relative[:3, :3]
    bearings = torch.nn.functional.normalize(local, dim=-1)
    bearings = torch.nn.functional.normalize(bearings + math.radians(0.1) * torch.randn(bearings.shape, generator=generator, dtype=torch.float64), dim=-1)
    bearings[:40] = torch.nn.functional.normalize(torch.randn(40, 3, generator=generator, dtype=torch.float64), dim=-1)
    result = spherical_pose_only_ba(
        points,
        bearings,
        relative[:3, :3] @ so3_exp(torch.tensor([0.02, 0.02, -0.01], dtype=torch.float64)),
        iterations=15,
        robust_width_deg=0.5,
        inlier_threshold_deg=2.0,
        min_inliers=32,
        max_median_residual_deg=2.0,
    )
    assert result.accepted
    assert torch.allclose(result.relative_c2w[:3, 3], relative[:3, 3], atol=0.02)
    assert float(angle_between(result.relative_c2w[:3, :3] @ torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), relative[:3, :3] @ torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))) < math.radians(0.2)


def test_scheduler_tracks_nonkeyframes_and_resolves_global_poses():
    """End-to-end: decide, register hosts after their window, track, resolve with a window scale."""

    scene = _Scene(count=800, seed=3)
    scheduler = KeyframeScheduler({"mode": "parallax", "min_matches": 32, "parallax_deg": 4.0})
    trajectory = [_pose([0.0, 0.15 * i, 0.0], [0.08 * i, 0.0, 0.02 * i]) for i in range(10)]
    features = []
    for frame, pose in enumerate(trajectory):
        feature = scene.features(pose)
        features.append(feature)
        scheduler.decide(frame, feature, scene.match)
    keyframes = list(scheduler.keyframe_ids)
    assert len(keyframes) < len(trajectory) and keyframes[0] == 0
    # Window "local" frame: the global frame scaled by 1 / s (s = local->global).
    scale = 2.5
    for frame in keyframes:
        host = scheduler.host_awaiting_window(frame)
        assert host is not None and host.features is not None
        host_features = host.features
        global_pose = trajectory[frame]
        local_pose = global_pose.clone()
        local_pose[:3, 3] /= scale
        scheduler.register_host(
            frame,
            window_id=7,
            local_pose_c2w=local_pose,
            keypoint_depth=scene.depth_for(host_features, global_pose) / scale,
        )
    for item, host in scheduler.ready_nonkeyframes():
        scheduler.track_nonkeyframe(item, host)
    assert scheduler.pending == []
    nonkeyframes = [frame for frame in range(len(trajectory)) if frame not in keyframes]
    assert all(scheduler.records[frame].mode == "pose_only" for frame in nonkeyframes)
    resolved = resolve_nonkeyframe_poses(
        scheduler.records,
        base_pose=lambda frame: trajectory[frame],
        window_scale=lambda window: scale,
    )
    for frame in nonkeyframes:
        assert torch.allclose(resolved[frame][:3, 3], trajectory[frame][:3, 3], atol=0.02)
        assert float(angle_between(resolved[frame][:3, 0], trajectory[frame][:3, 0])) < math.radians(0.3)
        local = scheduler.local_pose(scheduler.records[frame])
        assert local is not None and torch.allclose(local[:3, 3] * scale, trajectory[frame][:3, 3], atol=0.02)


def test_interpolation_fallback_waits_for_next_keyframe():
    scheduler = KeyframeScheduler({"mode": "stride", "stride": 4})
    scheduler.decide(0, None, None)
    scheduler.register_host(0, window_id=0, local_pose_c2w=torch.eye(4), keypoint_depth=None)
    scheduler.decide(1, None, None)
    _track_all(scheduler)  # frame 1 tracked before the next keyframe exists
    assert scheduler.records[1].next_keyframe_id is None
    for frame in range(2, 5):
        scheduler.decide(frame, None, None)
    _track_all(scheduler)
    for frame in (1, 2, 3):
        assert scheduler.records[frame].mode == "interpolate"
        assert scheduler.records[frame].next_keyframe_id == 4
    first = _pose([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    last = _pose([0.0, 0.4, 0.0], [4.0, 0.0, 0.0])
    resolved = resolve_nonkeyframe_poses(
        scheduler.records,
        base_pose=lambda frame: {0: first, 4: last}.get(frame),
        window_scale=lambda window: 1.0,
    )
    assert torch.allclose(resolved[2], interpolate_c2w(first, last, 0.5))
    assert resolved[1][0, 3] == pytest.approx(1.0)


def test_compose_relative_pose_scales_translation_only():
    host = _pose([0.0, 0.3, 0.0], [1.0, 2.0, 3.0])
    relative = _pose([0.1, 0.0, 0.0], [0.2, 0.0, 0.0])
    composed = compose_relative_pose(host, relative, 3.0)
    expected = host @ _pose([0.1, 0.0, 0.0], [0.6, 0.0, 0.0])
    assert torch.allclose(composed, expected)


def test_replay_tool_summarizes_decisions_with_ground_truth():
    from types import SimpleNamespace

    from tools.replay_keyframe_gate import replay

    scene = _Scene(count=500, seed=5)
    trajectory = [_pose([0.0, 0.3 * i, 0.0], [0.1 * i, 0.0, 0.0]) for i in range(20)]
    frames = [SimpleNamespace(frame_id=i, pose=pose) for i, pose in enumerate(trajectory)]
    summary = replay(
        frames,
        keyframe_config={"mode": "parallax", "parallax_deg": 3.0, "min_matches": 32},
        extract=lambda frame: scene.features(frame.pose),
        match=scene.match,
        gt_pose=lambda frame: frame.pose,
    )
    assert summary["frames"] == 20 and 1 < summary["keyframes"] < 20
    assert sum(summary["reasons"].values()) == 20
    assert summary["gt"]["median_frame_step"] == pytest.approx(0.1)
    assert summary["gt"]["median_keyframe_baseline_in_frame_steps"] >= 1.0


def test_rotate_erp_map_identity_and_yaw_shift() -> None:
    import math

    from frontend.spherical_selfi.keyframe_gate import rotate_erp_map

    height, width = 8, 16
    values = torch.arange(height * width, dtype=torch.float32).reshape(height, width)
    torch.testing.assert_close(rotate_erp_map(values, torch.eye(3)), values)
    # Yaw by +90 degrees about the up (y) axis: out(lambda) = values(lambda + 90deg),
    # i.e. a shift of W/4 columns.
    c, s = math.cos(math.pi / 2), math.sin(math.pi / 2)
    yaw = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    expected = torch.roll(values, shifts=-width // 4, dims=1)
    torch.testing.assert_close(rotate_erp_map(values, yaw), expected, atol=1e-3, rtol=0)
    stacked = torch.stack([values, 2 * values])
    torch.testing.assert_close(rotate_erp_map(stacked, yaw)[1], 2 * expected, atol=2e-3, rtol=0)
