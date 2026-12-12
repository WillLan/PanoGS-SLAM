"""AMB3R-style submap pose graph (SphericalSelfiGlobalBackend.amb3r_backend).

Synthetic only: no dataset, no PanoVGGT checkpoint.  The joint PanoVGGT
forward is replaced by a fake that returns exact world poses and depths.
"""

from __future__ import annotations

import math

import pytest
import torch

from backend.pano_gs import amb3r_backend as amb3r_ops
from backend.pano_gs.mapper import PanoGaussianMap
from backend.pano_gs.sim3_graph import GlobalSim3FactorGraph
from backend.pano_gs.spherical_selfi_global import SphericalSelfiGlobalBackend
from geometry.sim3 import (
    apply_sim3,
    canonicalize_sim3,
    apply_sim3_to_c2w,
    sim3_exp,
    sim3_from_components,
    sim3_identity,
    sim3_inverse,
)
from tests.test_spherical_selfi_global_backend import _packet


def _rotation(axis: list[float], angle: float) -> torch.Tensor:
    vector = torch.tensor(axis, dtype=torch.float64)
    vector = vector / torch.linalg.norm(vector) * angle
    return sim3_exp(torch.cat([torch.zeros(3, dtype=torch.float64), vector, torch.zeros(1, dtype=torch.float64)]))[:3, :3]


def test_config_defaults_and_validation() -> None:
    config = amb3r_ops.amb3r_backend_config({})
    assert config["enabled"] is False
    assert config["loop_weight"] == 5.0 and config["long_context_weight"] == 0.5
    assert config["span_weight"] == 0.7 and config["huber"] == 2.0
    assert config["iterations"] == 25 and config["long_context"]["views"] == 24
    with pytest.raises(ValueError, match="Unknown"):
        amb3r_ops.amb3r_backend_config({"bogus": 1})
    with pytest.raises(ValueError, match="Unknown"):
        amb3r_ops.amb3r_backend_config({"loop": {"bogus": 1}})
    with pytest.raises(ValueError):
        amb3r_ops.amb3r_backend_config({"loop_weight": 0.0})


def test_edge_information_and_whitening_refresh() -> None:
    config = amb3r_ops.amb3r_backend_config({"rotation_weight": 2.0})
    graph = GlobalSim3FactorGraph()
    for node in range(4):
        graph.add_node(node, sim3_identity())
    norms = [1.0, 2.0, 0.01]
    for index, norm in enumerate(norms):
        measurement = sim3_identity()
        measurement[0, 3] = norm
        edge = amb3r_ops.amb3r_edge(
            index, index + 1, measurement, weight=5.0, config=config, edge_type="amb3r_loop"
        )
        graph.add_edge(edge)
    edge = graph.edges[0]
    assert torch.allclose(edge.information_diag, torch.tensor([5.0, 5.0, 5.0, 10.0, 10.0, 10.0, 5.0]))
    assert edge.robust_delta == 2.0 and edge.metadata["amb3r"] is True
    stats = amb3r_ops.refresh_translation_whitening(graph, config)
    assert stats["median_translation"] == pytest.approx(1.0)
    scales = [edge.translation_residual_scale for edge in graph.edges]
    # 1/max(||t||, 0.25 * median): the 0.01 edge is floored at 0.25.
    assert scales == pytest.approx([1.0, 0.5, 4.0])
    off = amb3r_ops.amb3r_backend_config({"whitening": False})
    amb3r_ops.refresh_translation_whitening(graph, off)
    assert all(edge.translation_residual_scale == 1.0 for edge in graph.edges)
    with pytest.raises(ValueError):
        amb3r_ops.amb3r_edge(0, 1, sim3_identity(), weight=1.0, config=config, edge_type="loop")


def test_align_overlap_poses_recovers_known_sim3() -> None:
    torch.manual_seed(0)
    frames, pixels = 3, 400
    poses_b = torch.eye(4, dtype=torch.float64).repeat(frames, 1, 1)
    for index in range(frames):
        poses_b[index, :3, :3] = _rotation([0.1, 1.0, 0.2 * index], 0.2 * index)
        poses_b[index, :3, 3] = torch.tensor([0.3 * index, 0.05, -0.1 * index])
    rays = torch.nn.functional.normalize(torch.randn(frames, pixels, 3, dtype=torch.float64), dim=-1)
    depth = 1.0 + 3.0 * torch.rand(frames, pixels, 1, dtype=torch.float64)
    camera = rays * depth
    points_b = torch.einsum("fij,fnj->fni", poses_b[:, :3, :3], camera) + poses_b[:, None, :3, 3]
    truth = sim3_from_components(
        torch.tensor(1.7, dtype=torch.float64), _rotation([0.3, -0.2, 1.0], 0.6), torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    )
    points_a = apply_sim3(truth, points_b.reshape(-1, 3)).reshape(frames, pixels, 3)
    poses_a = apply_sim3_to_c2w(truth, poses_b)
    keep = torch.ones(frames, pixels, dtype=torch.bool)
    transform, info = amb3r_ops.align_overlap_poses(points_a, poses_a, points_b, poses_b, keep, min_points=100)
    assert transform is not None and info["method"] == "poses"
    assert torch.allclose(transform, truth, atol=1.0e-6)
    assert info["residual_rel"] < 1.0e-6
    missing, reason = amb3r_ops.align_overlap_poses(points_a, poses_a, points_b, poses_b, keep, min_points=10_000)
    assert missing is None and reason["reason"] == "too few points"


def test_cloud_overlap() -> None:
    torch.manual_seed(1)
    cloud = torch.randn(2000, 3, dtype=torch.float64) + 5.0
    assert amb3r_ops.cloud_overlap(cloud, cloud.clone()) == pytest.approx(1.0)
    assert amb3r_ops.cloud_overlap(cloud, cloud + 100.0) == pytest.approx(0.0)
    half = torch.cat([cloud[:1000], cloud[:1000] + 100.0])
    assert 0.3 < amb3r_ops.cloud_overlap(cloud, half) < 0.7


def _odometry(steps: int) -> list[torch.Tensor]:
    chain = [torch.eye(4, dtype=torch.float64)]
    for index in range(steps):
        step = sim3_from_components(
            torch.tensor(math.exp(0.01 * (-1) ** index), dtype=torch.float64),
            _rotation([0.0, 0.0, 1.0], 0.02),
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        )
        chain.append(chain[-1] @ step)
    return chain


def test_drift_gate_accepts_consistent_and_rejects_rotation_drift() -> None:
    odometry = _odometry(6)
    current = sim3_inverse(odometry[0]) @ odometry[6]
    ok, diagnostics = amb3r_ops.drift_gate(odometry, 0, 6, current, max_drift_chi=10.0, max_rot_drift_sqrt=20.0)
    assert ok and diagnostics["rotation_correction_deg"] < 1.0e-6
    rotated = current.clone()
    rotated[:3, :3] = rotated[:3, :3] @ _rotation([1.0, 0.0, 0.0], math.radians(80.0))
    ok, diagnostics = amb3r_ops.drift_gate(odometry, 0, 6, rotated, max_drift_chi=0.0, max_rot_drift_sqrt=20.0)
    assert not ok and diagnostics["reason"] == "rotation drift"
    shifted = current.clone()
    shifted[:3, 3] += 50.0
    ok, diagnostics = amb3r_ops.drift_gate(odometry, 0, 6, shifted, max_drift_chi=10.0, max_rot_drift_sqrt=0.0)
    assert not ok and diagnostics["reason"] == "drift"


def test_spherical_essential_ransac_separates_outliers() -> None:
    torch.manual_seed(2)
    points = torch.randn(200, 3, dtype=torch.float64) * 2.0 + torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    points = points[torch.linalg.norm(points, dim=-1) > 0.5]
    rotation = _rotation([0.2, 1.0, 0.1], 0.3)
    translation = torch.tensor([0.4, 0.1, -0.2], dtype=torch.float64)
    source = torch.nn.functional.normalize(points, dim=-1)
    target_points = points @ rotation.T + translation
    target = torch.nn.functional.normalize(target_points, dim=-1)
    count = int(source.shape[0])
    outliers = torch.arange(count) % 4 == 0
    target[outliers] = torch.nn.functional.normalize(torch.randn(int(outliers.sum()), 3, dtype=torch.float64), dim=-1)
    inliers = amb3r_ops.spherical_essential_inliers(source, target, threshold_deg=0.5, iterations=200)
    assert bool(inliers[~outliers].float().mean() > 0.95)
    assert bool(inliers[outliers].float().mean() < 0.2)


def _hierarchical_config(amb3r: dict | None) -> dict:
    config = {
        "enabled": True,
        "global_graph": {
            "node_mode": "boundary_frame",
            "min_overlap_points": 8,
            "max_overlap_points": 128,
            "min_dense_factors": 8,
            "min_match_cosine": 0.2,
            "max_match_entropy": 1.0,
            "forward_backward": False,
            "allow_boundary_matching_fallback": True,
            "optimization_start_nodes": 6,
            "optimization_interval_edges": 5,
            "active_nodes": 6,
        },
        "hierarchical_submaps": {
            "enabled": True,
            "windows_per_submap": 2,
            "shared_boundary_nodes": 1,
        },
        "loop_closure": {"exclude_recent_windows": 100, "min_matches": 8},
        "voxel_fusion": {"voxel_sizes": [0.25], "min_confidence": 0.0, "min_opacity": 0.0},
        "map_optimization": {"steps_per_window": 0, "final_steps": 0},
    }
    if amb3r is not None:
        config["amb3r_backend"] = amb3r
    return config


def test_amb3r_requires_hierarchical_submaps_and_joint_forward() -> None:
    config = _hierarchical_config({"enabled": True})
    with pytest.raises(ValueError, match="joint_geometry_forward"):
        SphericalSelfiGlobalBackend(PanoGaussianMap(config={}, device="cpu"), config=config)
    config["hierarchical_submaps"]["enabled"] = False
    with pytest.raises(ValueError, match="hierarchical_submaps"):
        SphericalSelfiGlobalBackend(
            PanoGaussianMap(config={}, device="cpu"), config=config, joint_geometry_forward=lambda *_: None
        )


def test_default_off_keeps_submap_sequential_edges() -> None:
    backend = SphericalSelfiGlobalBackend(PanoGaussianMap(config={}, device="cpu"), config=_hierarchical_config(None))
    assert backend.amb3r_enabled is False
    _run_windows(backend, windows=4)
    assert {edge.edge_type for edge in backend.submap_graph.edges} == {"submap_sequential"}
    assert "amb3r_backend" not in backend.finalize()


def _world_pose(frame_id: int) -> torch.Tensor:
    pose = torch.eye(4)
    pose[0, 3] = 0.1 * frame_id
    return pose


def _run_windows(backend: SphericalSelfiGlobalBackend, *, windows: int, store: dict | None = None) -> None:
    features = {frame_id: torch.randn(24, 6, 12) for frame_id in range(windows + 1)}
    shared = torch.randn(24, 6, 12)
    features = {frame_id: shared for frame_id in features}
    for window_id in range(windows):
        poses = torch.stack([_world_pose(window_id), _world_pose(window_id + 1)])
        # Window-local poses: first frame identity.
        local = sim3_inverse(poses[0]) @ poses
        packet = _packet(window_id, local, (window_id, window_id + 1), feature_by_frame=features)
        if store is not None:
            for index, frame_id in enumerate(packet.frame_ids):
                store.setdefault(
                    int(frame_id), packet.observation.refined_depth[0, index, 0].detach().clone()
                )
        backend.process_packet(packet)


def test_amb3r_backend_adds_adjacent_span_and_long_context_edges() -> None:
    depths: dict[int, torch.Tensor] = {}
    calls: list[list[int]] = []

    def joint_forward(frame_ids: list[int], size: tuple[int, int]) -> dict[str, torch.Tensor]:
        calls.append(list(frame_ids))
        depth = torch.stack([depths[int(frame)] for frame in frame_ids])
        assert tuple(depth.shape[-2:]) == tuple(size)
        # An arbitrary joint frame: a global Sim(3) of the world.
        joint = sim3_from_components(torch.tensor(0.5), _rotation([0, 0, 1], 0.4).float(), torch.tensor([1.0, 2.0, 0.0]))
        poses = torch.stack([_world_pose(int(frame)) for frame in frame_ids])
        poses = apply_sim3_to_c2w(joint, poses)
        return {"poses_c2w": poses, "depth": depth * 0.5}

    config = _hierarchical_config(
        {
            "enabled": True,
            "align": {"min_points": 50},
            "long_context": {"nodes_per_window": 4, "every_nodes": 2, "views": 24, "min_covis": 0.0},
        }
    )
    backend = SphericalSelfiGlobalBackend(
        PanoGaussianMap(config={}, device="cpu"), config=config, joint_geometry_forward=joint_forward
    )
    _run_windows(backend, windows=8, store=depths)
    kinds = [edge.edge_type for edge in backend.submap_graph.edges]
    assert kinds.count("amb3r_adjacent") == 3
    assert "submap_sequential" not in kinds
    final = backend.finalize()
    summary = final["amb3r_backend"]
    assert calls, "the long-context step must call the joint forward"
    assert summary["submap_nodes"] == 4
    edges = summary["submap_edges"]
    assert edges.get("amb3r_span", 0) >= 1, summary
    assert edges.get("amb3r_long_context", 0) >= 1, summary
    assert summary["optimizations"] >= 1
    for edge in backend.submap_graph.edges:
        assert bool(torch.isfinite(edge.measurement_target_to_source).all())
        assert edge.translation_residual_scale > 0.0
    for value in backend.submap_graph.nodes.values():
        assert bool(torch.isfinite(value).all())


def _random_sim3_graph(analytic: bool, *, seed: int = 0, dtype=torch.float64) -> GlobalSim3FactorGraph:
    generator = torch.Generator().manual_seed(seed)

    def random_sim3(scale: float) -> torch.Tensor:
        return sim3_exp((scale * torch.randn(7, generator=generator)).to(dtype))

    graph = GlobalSim3FactorGraph(max_iterations=10, analytic_sim3_linearization=analytic)
    nodes = 6
    for node in range(nodes):
        graph.add_node(node, random_sim3(0.8))
    config = amb3r_ops.amb3r_backend_config({"rotation_weight": 1.7, "scale_weight": 0.6})
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (1, 4), (0, 5), (2, 5)]
    for index, (i, j) in enumerate(pairs):
        measurement = random_sim3(0.9).to(dtype)
        graph.add_edge(
            amb3r_ops.amb3r_edge(
                i, j, measurement, weight=[1.0, 0.7, 0.5, 5.0][index % 4], config=config,
                edge_type="amb3r_loop", dcs_phi=(3.0 if index % 3 == 0 else None),
            )
        )
    # add_node / amb3r_edge store float32; re-project onto Sim(3) in float64
    # so both linearizations see exact group elements.
    for edge in graph.edges:
        edge.measurement_target_to_source = canonicalize_sim3(edge.measurement_target_to_source.to(dtype))
        edge.information_diag = edge.information_diag.to(dtype)
    amb3r_ops.refresh_translation_whitening(graph, config)
    graph.nodes = {node: canonicalize_sim3(value.to(dtype)) for node, value in graph.nodes.items()}
    graph.fixed_node_id = 0
    return graph


def test_analytic_sim3_linearization_matches_jacfwd() -> None:
    reference = _random_sim3_graph(False)
    analytic = _random_sim3_graph(True)
    trainable = {node: index for index, node in enumerate(range(1, 6))}
    batched = analytic._sim3_edge_batch_normal(analytic.edges, trainable)
    for edge, (ids, hessian, gradient) in zip(reference.edges, batched):
        expected_ids, expected_hessian, expected_gradient = reference._linearize_normal_factor(edge, trainable)
        assert ids == expected_ids
        torch.testing.assert_close(hessian, expected_hessian, rtol=1.0e-8, atol=1.0e-10)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1.0e-8, atol=1.0e-10)
    torch.testing.assert_close(analytic.objective(), reference.objective(), rtol=1.0e-10, atol=1.0e-12)


def test_analytic_sim3_optimize_matches_jacfwd() -> None:
    reference = _random_sim3_graph(False, seed=3)
    analytic = _random_sim3_graph(True, seed=3)
    # Run both to convergence: the analytic path solves the damped normal
    # equations exactly, the legacy path by PCG (tolerance 1e-6), so the LM
    # iterates differ slightly but must reach the same minimum.
    reference.max_iterations = analytic.max_iterations = 100
    expected = reference.optimize()
    result = analytic.optimize()
    assert result.accepted and expected.accepted
    assert result.final_objective == pytest.approx(expected.final_objective, rel=1.0e-6, abs=1.0e-9)
    for node in reference.nodes:
        torch.testing.assert_close(analytic.nodes[node], reference.nodes[node], rtol=1.0e-4, atol=1.0e-5)


def test_analytic_sim3_float32_graph_matches_jacfwd_to_float32_precision() -> None:
    reference = _random_sim3_graph(False, seed=5, dtype=torch.float32)
    analytic = _random_sim3_graph(True, seed=5, dtype=torch.float32)
    expected = reference.optimize()
    result = analytic.optimize()
    assert result.final_objective == pytest.approx(expected.final_objective, rel=1.0e-4, abs=1.0e-6)
    for node in reference.nodes:
        torch.testing.assert_close(analytic.nodes[node], reference.nodes[node], rtol=1.0e-4, atol=1.0e-5)
