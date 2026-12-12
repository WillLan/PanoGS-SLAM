"""P5b structure BA / keyframe graph tests on synthetic panoramic windows.

No real data and no checkpoints: a synthetic multi-window panoramic scene
with ground truth (4-frame windows, stride 2, per-window biased depth scale).
Runs under pytest or directly (``python tests/test_structure_ba.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import torch

from backend.pano_gs.sim3_graph import (
    DenseSphericalFactorBlock,
    GlobalSim3FactorGraph,
    Sim3GraphEdge,
)
from backend.pano_gs.structure_ba import (
    KeyframeGraphConfig,
    KeyframeWindowSpec,
    SharedFrameLink,
    StructureBAConfig,
    StructureBASolver,
    StructureTrackBlock,
    assemble_structure_problem,
    build_keyframe_graph,
    project_keyframes_to_windows,
    select_active_nodes,
    select_distributed_tracks,
    write_back_depths,
)
from geometry.sim3 import (
    sim3_components,
    sim3_from_components,
    sim3_inverse,
)


def _rotation(yaw: float, pitch: float = 0.0) -> torch.Tensor:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    yaw_m = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float64)
    pitch_m = torch.tensor([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=torch.float64)
    return yaw_m @ pitch_m


def _small_rotation(generator: torch.Generator, sigma_deg: float) -> torch.Tensor:
    axis = torch.randn(3, generator=generator, dtype=torch.float64)
    axis = axis / axis.norm()
    angle = math.radians(sigma_deg) * float(torch.randn(1, generator=generator))
    k = torch.tensor(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=torch.float64,
    )
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


@dataclass
class Scene:
    windows: int
    frame_rotation: list[torch.Tensor]
    frame_center: list[torch.Tensor]
    window_scale: list[float]  # c_k: local units = c_k * metric
    local_poses: list[torch.Tensor]  # per window V,4,4 (view 0 identity)
    true_nodes: list[torch.Tensor]
    init_nodes: list[torch.Tensor]
    blocks: list[StructureTrackBlock]
    stride_factors: list[DenseSphericalFactorBlock]


def make_scene(
    windows: int = 8,
    *,
    seed: int = 0,
    tracks_per_pair: int = 80,
    scale_sigma: float = 0.15,
    init_scale_noise: float = 0.06,
    init_rotation_deg: float = 0.6,
    init_translation_ratio: float = 0.03,
    bearing_noise_deg: float = 0.05,
    depth_noise: float = 0.03,
) -> Scene:
    generator = torch.Generator().manual_seed(seed)
    frames = 2 * windows + 2
    rotations = [_rotation(0.06 * f, 0.02 * math.sin(0.4 * f)) for f in range(frames)]
    centers = [
        torch.tensor([0.35 * f, 0.05 * math.sin(0.5 * f), 0.15 * math.sin(0.2 * f)], dtype=torch.float64)
        for f in range(frames)
    ]
    points = torch.rand(3000, 3, generator=generator, dtype=torch.float64)
    points = points * torch.tensor([0.35 * frames + 8.0, 4.0, 10.0], dtype=torch.float64) - torch.tensor(
        [4.0, 2.0, 5.0], dtype=torch.float64
    )
    scales = [float(math.exp(scale_sigma * float(torch.randn(1, generator=generator)))) for _ in range(windows)]
    local_poses: list[torch.Tensor] = []
    true_nodes: list[torch.Tensor] = []
    for k in range(windows):
        anchor = 2 * k
        poses = torch.eye(4, dtype=torch.float64).repeat(4, 1, 1)
        for view in range(4):
            f = anchor + view
            poses[view, :3, :3] = rotations[anchor].T @ rotations[f]
            poses[view, :3, 3] = scales[k] * (rotations[anchor].T @ (centers[f] - centers[anchor]))
        local_poses.append(poses)
        true_nodes.append(
            sim3_from_components(torch.tensor(1.0 / scales[k], dtype=torch.float64), rotations[anchor], centers[anchor])
        )

    def observe(frame: int, point: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        camera = rotations[frame].T @ (point - centers[frame])
        depth = camera.norm()
        return camera / depth, depth

    def noisy_bearing(bearing: torch.Tensor) -> torch.Tensor:
        noise = torch.randn(3, generator=generator, dtype=torch.float64) * math.radians(bearing_noise_deg)
        value = bearing + noise - (noise @ bearing) * bearing
        return value / value.norm()

    def noisy_depth(depth: torch.Tensor, scale: float) -> float:
        return float(scale * depth * math.exp(depth_noise * float(torch.randn(1, generator=generator))))

    blocks: list[StructureTrackBlock] = []
    stride_factors: list[DenseSphericalFactorBlock] = []
    for k in range(windows - 1):
        anchor, shared = 2 * k, 2 * k + 2
        chosen = torch.randperm(points.shape[0], generator=generator)[:tracks_per_pair]
        obs_window, obs_view, obs_frame, obs_bearing, obs_prior = [], [], [], [], []
        host = []
        source_bearing, target_bearing, source_depth, target_depth = [], [], [], []
        for track, index in enumerate(chosen.tolist()):
            point = points[index]
            b0, d0 = observe(anchor, point)
            b2, d2 = observe(shared, point)
            b0, b2 = noisy_bearing(b0), noisy_bearing(b2)
            host.append(len(obs_window))
            for window, view, frame, bearing, prior in (
                (k, 0, anchor, b0, noisy_depth(d0, scales[k])),
                (k, 2, shared, b2, noisy_depth(d2, scales[k])),
                (k + 1, 0, shared, b2, noisy_depth(d2, scales[k + 1])),
            ):
                obs_window.append(window)
                obs_view.append(view)
                obs_frame.append(frame)
                obs_bearing.append(bearing)
                obs_prior.append(prior)
            source_bearing.append(b0)
            target_bearing.append(b2)
            source_depth.append(obs_prior[-3])
            target_depth.append(obs_prior[-1])
        count = len(chosen)
        obs_count = len(obs_window)
        blocks.append(
            StructureTrackBlock(
                source_window=k,
                target_window=k + 1,
                track_host_obs=torch.tensor(host, dtype=torch.long),
                track_confidence=torch.ones(count, dtype=torch.float64),
                log_inv_depth=-torch.tensor([obs_prior[h] for h in host], dtype=torch.float64).log(),
                obs_track=torch.arange(count).repeat_interleave(3),
                obs_window=torch.tensor(obs_window, dtype=torch.long),
                obs_view=torch.tensor(obs_view, dtype=torch.long),
                obs_frame=torch.tensor(obs_frame, dtype=torch.long),
                obs_bearing=torch.stack(obs_bearing),
                obs_prior_depth=torch.tensor(obs_prior, dtype=torch.float64),
                obs_weight=torch.ones(obs_count, dtype=torch.float64),
            )
        )
        blocks[-1].validate()
        stride_factors.append(
            DenseSphericalFactorBlock(
                source=k,
                target=k + 1,
                source_local_pose=torch.eye(4),
                target_local_pose=torch.eye(4),
                source_bearing=torch.stack(source_bearing).float(),
                target_bearing=torch.stack(target_bearing).float(),
                source_depth=torch.tensor(source_depth).float(),
                target_depth=torch.tensor(target_depth).float(),
                factor_weight=torch.ones(count),
                use_depth=False,
                optimize_scale=False,
                edge_type="chunk_stride_dense_spherical",
            )
        )

    init_nodes = [true_nodes[0].clone()]
    for k in range(windows - 1):
        relative = sim3_inverse(true_nodes[k]) @ true_nodes[k + 1]
        scale, rotation, translation = sim3_components(relative)
        noisy = sim3_from_components(
            scale * math.exp(init_scale_noise * float(torch.randn(1, generator=generator))),
            _small_rotation(generator, init_rotation_deg) @ rotation,
            translation
            + init_translation_ratio
            * translation.norm()
            * torch.randn(3, generator=generator, dtype=torch.float64),
        )
        init_nodes.append(init_nodes[-1] @ noisy)
    return Scene(
        windows=windows,
        frame_rotation=rotations,
        frame_center=centers,
        window_scale=scales,
        local_poses=local_poses,
        true_nodes=true_nodes,
        init_nodes=init_nodes,
        blocks=blocks,
        stride_factors=stride_factors,
    )


def _window_graph(scene: Scene) -> GlobalSim3FactorGraph:
    graph = GlobalSim3FactorGraph(max_iterations=30, pcg_iterations=200)
    for k, node in enumerate(scene.init_nodes):
        graph.add_node(k, node.float())
    return graph


def _anchor_edges(scene: Scene, graph: GlobalSim3FactorGraph) -> list[Sim3GraphEdge]:
    """Mainline ``global_map_anchor_sim3`` root->node log-scale-only edges."""

    edges = []
    for k in range(1, scene.windows):
        edges.append(
            Sim3GraphEdge(
                source=0,
                target=k,
                measurement_target_to_source=(sim3_inverse(graph.nodes[0]) @ graph.nodes[k]).detach(),
                information_diag=torch.tensor([0, 0, 0, 0, 0, 0, 0.75 * 2.0], dtype=torch.float32),
                edge_type="global_map_anchor_sim3",
            )
        )
    return edges


def _resolver(scene: Scene):
    def resolve(window: int, view: int, frame: int):
        del frame
        if window >= scene.windows:
            return None
        return window, scene.local_poses[window][view]

    return resolve


def _errors(scene: Scene, nodes: dict[int, torch.Tensor]) -> tuple[float, float]:
    """(camera-center RMSE over all window views, max |log scale error|)."""

    squared = []
    scale_error = 0.0
    for k in range(scene.windows):
        node = nodes[k].double()
        for view in range(4):
            frame = 2 * k + view
            center = node[:3, :3] @ scene.local_poses[k][view, :3, 3] + node[:3, 3]
            squared.append(float((center - scene.frame_center[frame]).square().sum()))
        estimated = float(sim3_components(node)[0])
        scale_error = max(scale_error, abs(math.log(estimated * scene.window_scale[k])))
    return math.sqrt(sum(squared) / len(squared)), scale_error


def _config(**overrides) -> StructureBAConfig:
    base = {"enabled": True, "max_iterations": 15, "bearing_sigma_deg": 0.1, "depth_prior_sigma": 0.05}
    base.update(overrides)
    return StructureBAConfig.from_mapping(base)


# ---------------------------------------------------------------------------
# (a) Schur + direct sparse/dense solve equals the full dense solve
# ---------------------------------------------------------------------------


def test_schur_sparse_and_dense_match_full_dense_solve() -> None:
    scene = make_scene(4, tracks_per_pair=12, seed=3)
    graph = _window_graph(scene)
    anchors = _anchor_edges(scene, graph)
    for edge in anchors:
        graph.add_edge(edge)
    solver = StructureBASolver(_config())
    trainable = [1, 2, 3]
    assembled = assemble_structure_problem(scene.blocks, _resolver(scene), trainable)
    problem = assembled.problem
    prepared = solver._prepare(problem)
    trainable_map = {node: slot for slot, node in enumerate(trainable)}
    node_slot = torch.tensor([trainable_map.get(node, -1) for node in problem.node_ids])
    layout = solver._point_layout(prepared, node_slot, problem.num_tracks)
    with torch.enable_grad():
        lin = solver._linearize(
            graph,
            prepared,
            layout,
            problem.node_ids,
            trainable_map,
            problem.log_inv_depth.double(),
            graph.edges,
            lock_scale=False,
        )
    for damping in (0.0, 1.0e-3):
        reference_c, reference_p = solver.solve_step(lin, 3, damping, lock_scale=False, method="full_dense")
        for method in ("dense", "sparse"):
            camera, point = solver.solve_step(lin, 3, damping, lock_scale=False, method=method)
            assert torch.allclose(camera, reference_c, rtol=1.0e-7, atol=1.0e-9), method
            assert torch.allclose(point, reference_p, rtol=1.0e-7, atol=1.0e-9), method
    with torch.enable_grad():
        locked = solver._linearize(
            graph,
            prepared,
            layout,
            problem.node_ids,
            trainable_map,
            problem.log_inv_depth.double(),
            graph.edges,
            lock_scale=True,
        )
    camera_locked, _ = solver.solve_step(locked, 3, 1.0e-3, lock_scale=True, method="sparse")
    reference_locked, _ = solver.solve_step(locked, 3, 1.0e-3, lock_scale=True, method="full_dense")
    assert torch.allclose(camera_locked, reference_locked, rtol=1.0e-7, atol=1.0e-9)
    assert float(camera_locked[:, 6].abs().max()) == 0.0


def test_point_jacobian_matches_finite_differences() -> None:
    scene = make_scene(3, tracks_per_pair=5, seed=5)
    graph = _window_graph(scene)
    solver = StructureBASolver(_config(bearing_robust="none", depth_robust="none"))
    trainable = [1, 2]
    problem = assemble_structure_problem(scene.blocks, _resolver(scene), trainable).problem
    prepared = solver._prepare(problem)
    nodes = torch.stack([graph.nodes[n].double() for n in problem.node_ids])
    lam = problem.log_inv_depth.double()
    terms = solver._structure_terms(prepared, nodes, lam, linearize=True, lock_scale=False)
    eps = 1.0e-6
    shifted = lam.clone()
    shifted[0] += eps
    plus = solver._structure_terms(prepared, nodes, shifted, linearize=True, lock_scale=False)
    rows = prepared["obs_track"] == 0
    numeric = (plus["residual"][rows] - terms["residual"][rows]) / eps
    assert torch.allclose(numeric, terms["point_jacobian"][rows], atol=1.0e-4)
    # Camera Jacobian of node 1 (left perturbation) on its observations.
    from geometry.sim3 import sim3_exp

    index_1 = problem.node_ids.index(1)
    for column in range(7):
        delta = torch.zeros(7, dtype=torch.float64)
        delta[column] = eps
        moved = nodes.clone()
        moved[index_1] = sim3_exp(delta) @ nodes[index_1]
        plus = solver._structure_terms(prepared, moved, lam, linearize=False, lock_scale=False)
        plus_full = solver._structure_terms(prepared, moved, lam, linearize=True, lock_scale=False)
        observer_rows = (prepared["obs_node"] == index_1) & (prepared["host_node"] != index_1)
        numeric = (plus_full["residual"][observer_rows] - terms["residual"][observer_rows]) / eps
        analytic = terms["observer_jacobian"][observer_rows][:, :, column]
        assert torch.allclose(numeric, analytic, atol=2.0e-4), column
        del plus


# ---------------------------------------------------------------------------
# (b) structure BA reduces pose and scale drift vs the pose-only graph
# ---------------------------------------------------------------------------


def test_structure_ba_reduces_pose_and_scale_drift_vs_pose_only() -> None:
    scene = make_scene(8, seed=1)
    initial_nodes = {k: node.float() for k, node in enumerate(scene.init_nodes)}
    initial_ate, initial_scale = _errors(scene, initial_nodes)

    pose_graph = _window_graph(scene)
    for edge in _anchor_edges(scene, pose_graph):
        pose_graph.add_edge(edge)
    for factor in scene.stride_factors:
        pose_graph.add_edge(factor)
    pose_result = pose_graph.optimize()
    assert pose_result.accepted
    pose_ate, pose_scale = _errors(scene, pose_graph.nodes)

    structure_graph = _window_graph(scene)
    anchors = _anchor_edges(scene, structure_graph)
    for edge in anchors:
        structure_graph.add_edge(edge)
    trainable = list(range(1, scene.windows))
    assembled = assemble_structure_problem(scene.blocks, _resolver(scene), trainable)
    result = StructureBASolver(_config()).solve(
        structure_graph, assembled.problem, trainable_ids=trainable, pose_factors=anchors
    )
    assert result.accepted, result.reason
    assert result.final_cost < result.initial_cost
    assert result.num_tracks == 7 * 80
    write_back_depths(assembled, result.log_inv_depth)
    structure_ate, structure_scale = _errors(scene, structure_graph.nodes)

    # Pose-only keeps the drifting per-window scale (map anchor + locked
    # dense factor scale); structure BA recovers it from shared tracks.
    assert pose_scale > 0.5 * initial_scale
    assert structure_scale < 0.35 * pose_scale, (structure_scale, pose_scale)
    assert structure_ate < 0.5 * pose_ate, (structure_ate, pose_ate)
    assert structure_ate < 0.5 * initial_ate


def test_structure_ba_honours_scale_lock() -> None:
    scene = make_scene(5, seed=2)
    graph = _window_graph(scene)
    before = {k: float(sim3_components(v)[0]) for k, v in graph.nodes.items()}
    trainable = list(range(1, scene.windows))
    assembled = assemble_structure_problem(scene.blocks, _resolver(scene), trainable)
    result = StructureBASolver(_config()).solve(
        graph, assembled.problem, trainable_ids=trainable, lock_scale=True
    )
    assert result.accepted
    for k, value in graph.nodes.items():
        assert abs(float(sim3_components(value)[0]) - before[k]) < 1.0e-5 * before[k]


# ---------------------------------------------------------------------------
# (c) keyframe graph reduces to the window graph
# ---------------------------------------------------------------------------


def test_keyframe_graph_with_anchor_keyframes_reduces_to_window_graph() -> None:
    scene = make_scene(5, seed=4)
    window_graph = _window_graph(scene)
    factors = _anchor_edges(scene, window_graph) + list(scene.stride_factors)
    for factor in factors:
        window_graph.add_edge(factor)
    reference = _window_graph(scene)
    for factor in factors:
        reference.add_edge(factor)
    reference_result = reference.optimize()
    assert reference_result.accepted

    specs = [
        KeyframeWindowSpec(
            window_id=k,
            node_id=k,
            trainable=k > 0,
            frame_ids=tuple(range(2 * k, 2 * k + 4)),
            local_poses=scene.local_poses[k],
            keyframe_views=(0,),
        )
        for k in range(scene.windows)
    ]
    build = build_keyframe_graph(window_graph, specs, [], window_graph.edges, KeyframeGraphConfig.from_mapping({}))
    assert build.diagnostics["keyframe_nodes"] == scene.windows
    assert build.diagnostics["intra_window_edges"] == 0
    solver = StructureBASolver(_config(max_iterations=40, relative_cost_tolerance=1.0e-12))
    from backend.pano_gs.structure_ba import StructureProblem

    result = solver.solve(
        build.graph, StructureProblem.empty(), trainable_ids=build.trainable_ids, pose_factors=build.pose_factors
    )
    assert result.accepted
    projected = project_keyframes_to_windows(build)
    for k in range(1, scene.windows):
        assert torch.allclose(projected[k], reference.nodes[k], atol=2.0e-3), k
    # Same optimum as the existing PCG pose graph.
    assert abs(result.final_cost - reference_result.final_objective) <= 1.0e-3 * max(
        1.0, reference_result.final_objective
    )


def test_keyframe_graph_shared_frame_edges_and_covariance_information() -> None:
    scene = make_scene(4, seed=6, init_scale_noise=0.1)
    window_graph = _window_graph(scene)
    covariance = {f"{a}-{a + 1}": torch.eye(6, dtype=torch.float64) * 1.0e-4 for a in range(3)}
    specs = [
        KeyframeWindowSpec(
            window_id=k,
            node_id=k,
            trainable=k > 0,
            frame_ids=tuple(range(2 * k, 2 * k + 4)),
            local_poses=scene.local_poses[k],
            keyframe_views=(0, 1, 2, 3),
            relative_covariance=covariance,
        )
        for k in range(scene.windows)
    ]
    links = []
    for k in range(scene.windows - 1):
        for offset in (0, 1):
            links.append(
                SharedFrameLink(
                    source_window=k,
                    target_window=k + 1,
                    frame_id=2 * k + 2 + offset,
                    source_view=2 + offset,
                    target_view=offset,
                    # median d_k / d_{k+1} of a shared frame = c_k / c_{k+1}
                    scale_ratio=scene.window_scale[k] / scene.window_scale[k + 1],
                    support=100,
                )
            )
    build = build_keyframe_graph(window_graph, specs, links, [], KeyframeGraphConfig.from_mapping({}))
    assert build.diagnostics["covariance_intra_edges"] == 3 * scene.windows
    assert build.diagnostics["shared_frame_edges"] == 2 * (scene.windows - 1)
    intra = [edge for edge in build.graph.edges if edge.edge_type == "keyframe_intra_window"]
    assert all(edge.sqrt_information is not None for edge in intra)
    result = StructureBASolver(_config(max_iterations=30)).solve(
        build.graph, __import__("backend.pano_gs.structure_ba", fromlist=["x"]).StructureProblem.empty(),
        trainable_ids=build.trainable_ids, pose_factors=build.pose_factors,
    )
    assert result.accepted
    projected = project_keyframes_to_windows(build)
    # Shared frames with exact scale ratios and identity R/t chain the windows
    # back onto the ground truth relative to the fixed first window.
    for k in range(1, scene.windows):
        estimated = projected[k].double()
        assert torch.allclose(estimated, scene.true_nodes[k], atol=5.0e-3), (k, estimated, scene.true_nodes[k])


# ---------------------------------------------------------------------------
# (d) runtime is bounded with localization
# ---------------------------------------------------------------------------


def test_localized_structure_ba_runtime_is_bounded() -> None:
    windows = 40
    scene = make_scene(windows, seed=7, tracks_per_pair=60)
    graph = _window_graph(scene)
    config = _config(active_nodes=8, max_covisible_nodes=2, max_iterations=4)
    solver = StructureBASolver(config)
    timings = []
    node_counts = []
    for newest in range(8, windows):
        order = list(range(newest + 1))
        trainable, boundary = select_active_nodes(
            order, config.active_nodes, [], max_covisible=config.max_covisible_nodes, fixed=[0]
        )
        assert len(trainable) <= config.active_nodes - 1 + config.max_covisible_nodes
        assert boundary[0] == newest - config.active_nodes + 1
        blocks = [block for block in scene.blocks if block.target_window <= newest]
        assembled = assemble_structure_problem(blocks, _resolver(scene), trainable)
        assert set(assembled.problem.node_ids) <= set(trainable) | {boundary[0]}
        started = time.perf_counter()
        result = solver.solve(graph, assembled.problem, trainable_ids=trainable)
        timings.append(time.perf_counter() - started)
        node_counts.append(len(result.optimized_node_ids))
        write_back_depths(assembled, result.log_inv_depth)
    assert max(node_counts) <= config.active_nodes - 1
    early = sorted(timings[:8])[4]
    late = sorted(timings[-8:])[4]
    assert late < 3.0 * early + 0.05, (early, late)


def test_track_selection_is_capped_and_distributed() -> None:
    generator = torch.Generator().manual_seed(0)
    bearing = torch.nn.functional.normalize(torch.randn(5000, 3, generator=generator), dim=-1)
    score = torch.rand(5000, generator=generator)
    chosen = select_distributed_tracks(bearing, score, 256, (8, 16))
    assert int(chosen.numel()) == 256
    from backend.pano_gs.structure_ba import equal_area_cells

    cells = equal_area_cells(bearing[chosen], (8, 16))
    counts = torch.bincount(cells, minlength=128)
    assert int(counts.max()) - int(counts.min()) <= 1


def test_selection_includes_covisible_nodes() -> None:
    edge = Sim3GraphEdge(
        source=2,
        target=20,
        measurement_target_to_source=torch.eye(4),
        information_diag=torch.ones(7),
        edge_type="covisibility",
    )
    stride = Sim3GraphEdge(
        source=1,
        target=15,
        measurement_target_to_source=torch.eye(4),
        information_diag=torch.ones(7),
        edge_type="chunk_stride_dense_spherical",
    )
    trainable, boundary = select_active_nodes(
        list(range(21)), 5, [edge, stride], max_covisible=2,
        sequential_edge_types=["chunk_stride_dense_spherical"], fixed=[0],
    )
    assert trainable == [17, 18, 19, 20, 2]
    assert boundary == [16]


def test_structure_config_defaults_are_off() -> None:
    config = StructureBAConfig.from_mapping(None)
    assert config.enabled is False
    try:
        StructureBAConfig.from_mapping({"unknown": 1})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unknown key accepted")


def test_batched_sim3_edges_match_graph_linearization() -> None:
    from geometry.sim3 import sim3_exp

    generator = torch.Generator().manual_seed(9)
    graph = GlobalSim3FactorGraph(translation_whitening="baseline")
    for node in range(3):
        delta = 0.3 * torch.randn(7, generator=generator, dtype=torch.float64)
        graph.add_node(node, sim3_exp(delta).float())
    sqrt_information = torch.randn(7, 7, generator=generator) * 0.5 + torch.eye(7) * 3.0
    edges = [
        Sim3GraphEdge(
            source=0,
            target=1,
            measurement_target_to_source=sim3_exp(0.2 * torch.randn(7, generator=generator)),
            information_diag=torch.tensor([4.0, 4.0, 4.0, 9.0, 9.0, 9.0, 2.0]),
            robust_delta=0.5,
        ),
        Sim3GraphEdge(
            source=1,
            target=2,
            measurement_target_to_source=sim3_exp(0.2 * torch.randn(7, generator=generator)),
            information_diag=torch.ones(7),
            dcs_phi=0.3,
            sqrt_information=sqrt_information,
        ),
    ]
    for edge in edges:
        graph.add_edge(edge)
    solver = StructureBASolver(_config())
    trainable = {1: 0, 2: 1}
    batch = solver._sim3_edge_batch(
        edges, lambda node: graph.nodes[node].double(), trainable, lock_scale=False
    )
    reference_cost = float(graph.objective())
    assert abs(float(batch["cost"].sum()) - reference_cost) < 1.0e-4 * max(1.0, reference_cost)
    with torch.enable_grad():
        for index, edge in enumerate(edges):
            ids, hessian, gradient = graph._linearize_normal_factor(edge, trainable)
            blocks = {
                1: batch["jacobian_source"][index] if edge.source == 1 else batch["jacobian_target"][index],
                2: batch["jacobian_target"][index],
            }
            residual = batch["residual"][index]
            for local, node in enumerate(ids):
                expected = blocks[node].transpose(0, 1) @ residual
                assert torch.allclose(gradient[local].double(), expected, rtol=2.0e-3, atol=2.0e-4), (index, node)
                for other_local, other in enumerate(ids):
                    expected_h = blocks[node].transpose(0, 1) @ blocks[other]
                    assert torch.allclose(
                        hessian[local, other_local].double(), expected_h, rtol=2.0e-3, atol=2.0e-3
                    ), (index, node, other)


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            start = time.perf_counter()
            function()
            print(f"{name}: ok ({time.perf_counter() - start:.2f}s)")
