"""Sparse structure BA and keyframe-level Sim(3) graph (upgrade plan P5b).

Config-gated by ``SphericalSelfiGlobalBackend.global_graph.structure_ba`` and
``global_graph.node_mode: keyframe_sim3``; both are off by default and the
pose-only :class:`GlobalSim3FactorGraph` path is untouched when disabled.

Structure BA
------------
Variables: the Sim(3) graph nodes ``T_n`` (left perturbation
``T <- Exp(delta) T`` with ``delta = [t, omega, log s]``, the convention of
:mod:`backend.pano_gs.sim3_graph`) and one log inverse depth ``lambda_m`` per
cross-window track, measured along the bearing ``b_h`` of the track's host
observation.  With ``P`` the camera-to-node local pose of an observation::

    X_m   = T_h ( P_h ( b_h * exp(-lambda_m) ) )          (global point)
    c_o   = P_o^-1 ( T_o^-1 X_m )                          (observer camera)
    r_o   = Log_{b*_o}( c_o / |c_o| ) / sigma_b   in R^2   (main S^2 residual)
    r_d,o = ( log |c_o| - log d_ff,o ) / sigma_d           (log-depth prior)

``d_ff`` is the feed-forward depth of the observing window in that window's
local units, so the prior ties the node scale to the window's depth.  Both
residuals use robust kernels (Cauchy by default) through IRLS weights.
Additional pose-graph factors (loop / map-anchor / covisibility / keyframe
edges) are linearized with the existing graph code and added to the reduced
camera system.

Each LM step eliminates the 1x1 track blocks with a Schur complement and
solves the reduced 7x7-block camera system with a direct solver: dense
Cholesky for small systems and ``scipy.sparse`` LU (``spsolve``) otherwise.

Keyframe graph
--------------
One Sim(3) node per (window, keyframe view) with camera-centric transforms
``K_{w,v} = T_w P_{w,v}``.  Intra-window edges are relative SE(3) edges
(``P_a^-1 P_b``) whose 6x6 information is the inverse of the frontend BA v2
relative-pose covariance (fallback: fixed diagonal), plus a stiff log-scale
row.  Shared-frame edges connect the two copies of an overlap frame with
identity R/t and a log-scale measurement from the robust median depth ratio.
Existing window factors are attached to the anchor keyframe (``P_{w,0} = I``).
After the solve each window Sim(3) is recovered as the Karcher mean of
``K_{w,v} P_{w,v}^-1`` so frames, owners and Gaussians follow the existing
window-rigid propagation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import time
from typing import Any, Iterable, Mapping, Sequence

import torch

from geometry.bearing_noise import (
    BEARING_NOISE_DEFAULTS,
    BearingNoiseModel,
    bearing_noise_model_from_config,
    isotropic_variance,
    observation_sigmas,
    sqrt_information_from_covariance,
    tangent_covariance,
)
from geometry.sim3 import (
    canonicalize_sim3,
    sim3_components,
    sim3_exp,
    sim3_from_components,
    sim3_inverse,
    sim3_log,
)

from .sim3_graph import (
    CoincidentPanoramaFactor,
    DenseSphericalFactorBlock,
    GlobalSim3FactorGraph,
    GraphFactor,
    Sim3GraphEdge,
    Sim3GraphOptimizeResult,
    _skew_matrix,
    s2_log_tangent_basis,
    s2_log_tangent_coordinates,
    s2_log_tangent_jacobian,
)


STRUCTURE_BA_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    # replace: the periodic pose-only LM is replaced by structure BA;
    # after: pose-only LM first, then a structure pass over the same nodes.
    "periodic_mode": "replace",
    # Pose-only factors whose correspondences are re-expressed as tracks.
    "replace_edge_types": ["chunk_stride_dense_spherical"],
    "track_source": "chunk_stride",  # chunk_stride | track_ba_v2 | both
    "max_tracks_per_node": 300,
    "selection_grid": [8, 16],  # equal-area latitude bands x longitude bins
    "min_track_confidence": 0.0,
    "bearing_sigma_deg": 0.5,
    "bearing_robust": "cauchy",  # cauchy | huber | none
    "bearing_robust_k": 2.0,  # in sigma units
    # Observation noise model (geometry/bearing_noise.py).  "isotropic" keeps
    # bearing_sigma_deg; "detection_domain" whitens each S^2 residual with the
    # ERP localization covariance of its observation grid plus the host-ray
    # noise propagated to the observer (the host ray is not a variable).  A
    # score_sigma_table is applied to the per-observation track weight, which
    # is then not multiplied into the cost.
    "bearing_noise": dict(BEARING_NOISE_DEFAULTS),
    "depth_prior_sigma": 0.1,  # log-depth std of the feed-forward depth
    "depth_robust": "cauchy",
    "depth_robust_k": 3.0,
    "depth_prior_observations": "all",  # all | host
    "structure_weight": 1.0,
    # Localization: optimized nodes = last ``active_nodes`` graph nodes plus up
    # to ``max_covisible_nodes`` nodes linked to them by non-sequential
    # factors; every other referenced node is a fixed boundary.
    "active_nodes": 12,
    "max_covisible_nodes": 4,
    "max_iterations": 10,
    "relative_cost_tolerance": 1.0e-6,
    "damping": 1.0e-4,
    "damping_min": 1.0e-10,
    "damping_max": 1.0e8,
    "lm_max_trials": 6,
    "lm_acceptance_eta": 1.0e-4,
    "diagonal_floor": 1.0e-6,
    "linear_solver": "auto",  # auto | dense | sparse
    "dense_max_dim": 1024,
    "loop_pass": True,
    "loop_neighborhood_nodes": 3,
    "min_depth": 0.05,
    "max_depth": 80.0,
}

KEYFRAME_GRAPH_DEFAULTS: dict[str, Any] = {
    "keyframe_views": "all",  # all | anchor_and_shared
    "intra_edge_information": "ba_v2_covariance",  # ba_v2_covariance | fixed
    "covariance_information_scale": 1.0,
    "covariance_min_eigenvalue": 1.0e-10,
    "max_information": 1.0e10,
    "intra_fallback_information": [1.0e4, 1.0e4, 1.0e4, 1.0e5, 1.0e5, 1.0e5],
    "intra_scale_information": 1.0e4,
    "shared_frame_translation_information": 1.0e6,
    "shared_frame_rotation_information": 1.0e6,
    "shared_frame_scale_sigma": 0.05,
    "shared_frame_min_pixels": 64,
    "projection_iterations": 3,
}

ROBUST_KERNELS = ("cauchy", "huber", "none")


def _merge(base: Mapping[str, Any], update: Mapping[str, Any], name: str) -> dict[str, Any]:
    output = copy.deepcopy(dict(base))
    for key, value in dict(update or {}).items():
        if key not in output:
            raise ValueError(f"Unknown {name} config key: {key!r}")
        output[key] = copy.deepcopy(value)
    return output


@dataclass(frozen=True)
class StructureBAConfig:
    enabled: bool
    periodic_mode: str
    replace_edge_types: tuple[str, ...]
    track_source: str
    max_tracks_per_node: int
    selection_grid: tuple[int, int]
    min_track_confidence: float
    bearing_sigma: float  # radians
    bearing_robust: str
    bearing_robust_k: float
    bearing_noise: BearingNoiseModel
    depth_prior_sigma: float
    depth_robust: str
    depth_robust_k: float
    depth_prior_observations: str
    structure_weight: float
    active_nodes: int
    max_covisible_nodes: int
    max_iterations: int
    relative_cost_tolerance: float
    damping: float
    damping_min: float
    damping_max: float
    lm_max_trials: int
    lm_acceptance_eta: float
    diagonal_floor: float
    linear_solver: str
    dense_max_dim: int
    loop_pass: bool
    loop_neighborhood_nodes: int
    min_depth: float
    max_depth: float

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "StructureBAConfig":
        cfg = _merge(STRUCTURE_BA_DEFAULTS, dict(raw or {}), "global_graph.structure_ba")
        periodic_mode = str(cfg["periodic_mode"]).strip().lower()
        if periodic_mode not in {"replace", "after"}:
            raise ValueError("structure_ba.periodic_mode must be 'replace' or 'after'")
        track_source = str(cfg["track_source"]).strip().lower()
        if track_source not in {"chunk_stride", "track_ba_v2", "both"}:
            raise ValueError(
                "structure_ba.track_source must be 'chunk_stride', 'track_ba_v2', or 'both'"
            )
        for key in ("bearing_robust", "depth_robust"):
            if str(cfg[key]).lower() not in ROBUST_KERNELS:
                raise ValueError(f"structure_ba.{key} must be one of {ROBUST_KERNELS}")
        observations = str(cfg["depth_prior_observations"]).lower()
        if observations not in {"all", "host"}:
            raise ValueError("structure_ba.depth_prior_observations must be 'all' or 'host'")
        solver = str(cfg["linear_solver"]).lower()
        if solver not in {"auto", "dense", "sparse"}:
            raise ValueError("structure_ba.linear_solver must be 'auto', 'dense', or 'sparse'")
        grid = tuple(int(value) for value in cfg["selection_grid"])
        if len(grid) != 2 or min(grid) < 1:
            raise ValueError("structure_ba.selection_grid must be two positive integers")
        positive = {
            "bearing_sigma_deg": float(cfg["bearing_sigma_deg"]),
            "depth_prior_sigma": float(cfg["depth_prior_sigma"]),
            "min_depth": float(cfg["min_depth"]),
            "max_depth": float(cfg["max_depth"]),
        }
        for key, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"structure_ba.{key} must be positive")
        if positive["max_depth"] <= positive["min_depth"]:
            raise ValueError("structure_ba.max_depth must exceed min_depth")
        return cls(
            enabled=bool(cfg["enabled"]),
            periodic_mode=periodic_mode,
            replace_edge_types=tuple(str(value) for value in cfg["replace_edge_types"]),
            track_source=track_source,
            max_tracks_per_node=max(1, int(cfg["max_tracks_per_node"])),
            selection_grid=(grid[0], grid[1]),
            min_track_confidence=float(cfg["min_track_confidence"]),
            bearing_sigma=math.radians(positive["bearing_sigma_deg"]),
            bearing_robust=str(cfg["bearing_robust"]).lower(),
            bearing_robust_k=max(1.0e-6, float(cfg["bearing_robust_k"])),
            bearing_noise=bearing_noise_model_from_config(cfg["bearing_noise"]),
            depth_prior_sigma=positive["depth_prior_sigma"],
            depth_robust=str(cfg["depth_robust"]).lower(),
            depth_robust_k=max(1.0e-6, float(cfg["depth_robust_k"])),
            depth_prior_observations=observations,
            structure_weight=max(0.0, float(cfg["structure_weight"])),
            active_nodes=max(2, int(cfg["active_nodes"])),
            max_covisible_nodes=max(0, int(cfg["max_covisible_nodes"])),
            max_iterations=max(1, int(cfg["max_iterations"])),
            relative_cost_tolerance=max(0.0, float(cfg["relative_cost_tolerance"])),
            damping=float(cfg["damping"]),
            damping_min=float(cfg["damping_min"]),
            damping_max=float(cfg["damping_max"]),
            lm_max_trials=max(1, int(cfg["lm_max_trials"])),
            lm_acceptance_eta=float(cfg["lm_acceptance_eta"]),
            diagonal_floor=max(1.0e-12, float(cfg["diagonal_floor"])),
            linear_solver=solver,
            dense_max_dim=max(7, int(cfg["dense_max_dim"])),
            loop_pass=bool(cfg["loop_pass"]),
            loop_neighborhood_nodes=max(0, int(cfg["loop_neighborhood_nodes"])),
            min_depth=positive["min_depth"],
            max_depth=positive["max_depth"],
        )


@dataclass(frozen=True)
class KeyframeGraphConfig:
    keyframe_views: str
    intra_edge_information: str
    covariance_information_scale: float
    covariance_min_eigenvalue: float
    max_information: float
    intra_fallback_information: tuple[float, ...]
    intra_scale_information: float
    shared_frame_translation_information: float
    shared_frame_rotation_information: float
    shared_frame_scale_sigma: float
    shared_frame_min_pixels: int
    projection_iterations: int

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "KeyframeGraphConfig":
        cfg = _merge(KEYFRAME_GRAPH_DEFAULTS, dict(raw or {}), "global_graph.keyframe_graph")
        views = str(cfg["keyframe_views"]).strip().lower()
        if views not in {"all", "anchor_and_shared"}:
            raise ValueError("keyframe_graph.keyframe_views must be 'all' or 'anchor_and_shared'")
        information = str(cfg["intra_edge_information"]).strip().lower()
        if information not in {"ba_v2_covariance", "fixed"}:
            raise ValueError(
                "keyframe_graph.intra_edge_information must be 'ba_v2_covariance' or 'fixed'"
            )
        fallback = tuple(float(value) for value in cfg["intra_fallback_information"])
        if len(fallback) != 6 or min(fallback) < 0.0:
            raise ValueError("keyframe_graph.intra_fallback_information needs six non-negative values")
        sigma = float(cfg["shared_frame_scale_sigma"])
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("keyframe_graph.shared_frame_scale_sigma must be positive")
        return cls(
            keyframe_views=views,
            intra_edge_information=information,
            covariance_information_scale=max(0.0, float(cfg["covariance_information_scale"])),
            covariance_min_eigenvalue=max(1.0e-20, float(cfg["covariance_min_eigenvalue"])),
            max_information=max(1.0, float(cfg["max_information"])),
            intra_fallback_information=fallback,
            intra_scale_information=max(0.0, float(cfg["intra_scale_information"])),
            shared_frame_translation_information=max(
                0.0, float(cfg["shared_frame_translation_information"])
            ),
            shared_frame_rotation_information=max(
                0.0, float(cfg["shared_frame_rotation_information"])
            ),
            shared_frame_scale_sigma=sigma,
            shared_frame_min_pixels=max(1, int(cfg["shared_frame_min_pixels"])),
            projection_iterations=max(1, int(cfg["projection_iterations"])),
        )


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------


@dataclass
class StructureTrackBlock:
    """Cross-window tracks collected when one window pair is admitted.

    Observations are keyed by ``(window, view, frame)``; the graph node and the
    camera-in-node local pose are resolved at solve time so that later mapper
    pose refinements and keyframe-node layouts are honoured.
    """

    source_window: int
    target_window: int
    track_host_obs: torch.Tensor  # T long, block-local observation index
    track_confidence: torch.Tensor  # T
    log_inv_depth: torch.Tensor  # T (warm start, updated after every solve)
    obs_track: torch.Tensor  # O long
    obs_window: torch.Tensor  # O long
    obs_view: torch.Tensor  # O long
    obs_frame: torch.Tensor  # O long
    obs_bearing: torch.Tensor  # O,3
    obs_prior_depth: torch.Tensor  # O (NaN: no prior)
    obs_weight: torch.Tensor  # O
    source: str = "chunk_stride"
    metadata: dict[str, Any] = field(default_factory=dict)
    # O,2 (H, W) of the grid each bearing was localized on; required by the
    # detection_domain bearing noise model.
    obs_grid_hw: torch.Tensor | None = None
    # O bool: False for exact query bearings (e.g. Fibonacci dense-match
    # queries) that carry no localization noise; None means all True.
    obs_localized: torch.Tensor | None = None

    @property
    def num_tracks(self) -> int:
        return int(self.track_host_obs.shape[0])

    @property
    def num_observations(self) -> int:
        return int(self.obs_track.shape[0])

    def validate(self) -> None:
        tracks = self.num_tracks
        observations = self.num_observations
        for name in ("track_confidence", "log_inv_depth"):
            if int(getattr(self, name).shape[0]) != tracks:
                raise ValueError(f"StructureTrackBlock.{name} must have one entry per track")
        for name in ("obs_window", "obs_view", "obs_frame", "obs_prior_depth", "obs_weight"):
            if int(getattr(self, name).shape[0]) != observations:
                raise ValueError(f"StructureTrackBlock.{name} must have one entry per observation")
        if tuple(self.obs_bearing.shape) != (observations, 3):
            raise ValueError("StructureTrackBlock.obs_bearing must be Ox3")
        if self.obs_grid_hw is not None and tuple(self.obs_grid_hw.shape) != (observations, 2):
            raise ValueError("StructureTrackBlock.obs_grid_hw must be Ox2")
        if self.obs_localized is not None and tuple(self.obs_localized.shape) != (observations,):
            raise ValueError("StructureTrackBlock.obs_localized must have one entry per observation")
        if tracks and (
            int(self.track_host_obs.min()) < 0 or int(self.track_host_obs.max()) >= observations
        ):
            raise ValueError("StructureTrackBlock.track_host_obs is out of range")
        if tracks and not bool(
            (self.obs_track[self.track_host_obs] == torch.arange(tracks)).all()
        ):
            raise ValueError("Every track host observation must belong to its track")


def equal_area_cells(bearing: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Equal-area ERP cell index: uniform bins in ``y`` (sin latitude) x longitude."""

    bands, columns = int(grid[0]), int(grid[1])
    unit = torch.nn.functional.normalize(bearing.double(), dim=-1)
    band = ((unit[:, 1].clamp(-1.0, 1.0) + 1.0) * 0.5 * bands).long().clamp(0, bands - 1)
    longitude = torch.atan2(unit[:, 0], unit[:, 2])
    column = ((longitude / (2.0 * math.pi) + 0.5) * columns).long().clamp(0, columns - 1)
    return band * columns + column


def select_distributed_tracks(
    host_bearing: torch.Tensor,
    score: torch.Tensor,
    max_tracks: int,
    grid: tuple[int, int],
) -> torch.Tensor:
    """Pick up to ``max_tracks`` tracks round-robin over equal-area cells.

    Within a cell tracks are ordered by descending ``score``; the k-th best
    track of every cell is taken before any (k+1)-th, so the selection is both
    spatially well distributed and confidence ordered.  Returns sorted indices.
    """

    count = int(score.shape[0])
    if count <= max_tracks:
        return torch.arange(count, dtype=torch.long)
    cells = equal_area_cells(host_bearing.detach().cpu(), grid)
    score_cpu = score.detach().double().cpu()
    order = torch.argsort(-score_cpu, stable=True)
    order = order[torch.argsort(cells[order], stable=True)]
    sorted_cells = cells[order]
    first = torch.ones_like(sorted_cells, dtype=torch.bool)
    first[1:] = sorted_cells[1:] != sorted_cells[:-1]
    start_index = torch.cummax(
        torch.where(first, torch.arange(count), torch.zeros(count, dtype=torch.long)), dim=0
    ).values
    rank = torch.arange(count) - start_index
    priority = rank.double() * (score_cpu.abs().max().item() + 1.0) * 4.0 - score_cpu[order]
    chosen = order[torch.argsort(priority, stable=True)[:max_tracks]]
    return torch.sort(chosen).values


# ---------------------------------------------------------------------------
# Problem and solver
# ---------------------------------------------------------------------------


@dataclass
class StructureProblem:
    """Flat structure-BA problem in graph-node coordinates."""

    node_ids: list[int]
    obs_node: torch.Tensor  # O long index into node_ids
    obs_local_pose: torch.Tensor  # O,4,4 camera c2w in node coordinates
    obs_bearing: torch.Tensor  # O,3
    obs_prior_depth: torch.Tensor  # O (NaN: none)
    obs_weight: torch.Tensor  # O
    obs_track: torch.Tensor  # O long
    track_host_obs: torch.Tensor  # T long
    log_inv_depth: torch.Tensor  # T
    obs_grid_hw: torch.Tensor | None = None  # O,2 localization grid (H, W)
    obs_localized: torch.Tensor | None = None  # O bool

    @property
    def num_tracks(self) -> int:
        return int(self.track_host_obs.shape[0])

    @property
    def num_observations(self) -> int:
        return int(self.obs_track.shape[0])

    @classmethod
    def empty(cls) -> "StructureProblem":
        return cls(
            node_ids=[],
            obs_node=torch.zeros(0, dtype=torch.long),
            obs_local_pose=torch.zeros(0, 4, 4, dtype=torch.float64),
            obs_bearing=torch.zeros(0, 3, dtype=torch.float64),
            obs_prior_depth=torch.zeros(0, dtype=torch.float64),
            obs_weight=torch.zeros(0, dtype=torch.float64),
            obs_track=torch.zeros(0, dtype=torch.long),
            track_host_obs=torch.zeros(0, dtype=torch.long),
            log_inv_depth=torch.zeros(0, dtype=torch.float64),
        )


@dataclass
class StructureBAResult:
    accepted: bool
    reason: str
    iterations: int
    initial_cost: float
    final_cost: float
    optimized_node_ids: tuple[int, ...]
    fixed_node_ids: tuple[int, ...]
    num_tracks: int
    num_observations: int
    num_residuals: int
    num_pose_factors: int
    linear_solver: str
    max_update_norm: float
    rejected_trials: int
    final_damping: float
    solve_ms: float
    total_ms: float
    initial_median_bearing_deg: float
    final_median_bearing_deg: float
    log_inv_depth: torch.Tensor

    def diagnostics(self) -> dict[str, Any]:
        return {
            "accepted": bool(self.accepted),
            "reason": str(self.reason),
            "iterations": int(self.iterations),
            "initial_cost": float(self.initial_cost),
            "final_cost": float(self.final_cost),
            "num_nodes": len(self.optimized_node_ids),
            "num_fixed_nodes": len(self.fixed_node_ids),
            "optimized_node_ids": [int(node) for node in self.optimized_node_ids],
            "num_tracks": int(self.num_tracks),
            "num_observations": int(self.num_observations),
            "num_residuals": int(self.num_residuals),
            "num_pose_factors": int(self.num_pose_factors),
            "linear_solver": str(self.linear_solver),
            "max_update_norm": float(self.max_update_norm),
            "rejected_trials": int(self.rejected_trials),
            "final_damping": float(self.final_damping),
            "linear_solve_ms": float(self.solve_ms),
            "time_ms": float(self.total_ms),
            "initial_median_bearing_deg": float(self.initial_median_bearing_deg),
            "final_median_bearing_deg": float(self.final_median_bearing_deg),
        }

    def as_graph_result(self) -> Sim3GraphOptimizeResult:
        return Sim3GraphOptimizeResult(
            accepted=bool(self.accepted),
            iterations=int(self.iterations),
            initial_objective=float(self.initial_cost),
            final_objective=float(self.final_cost),
            max_update_norm=float(self.max_update_norm),
            optimized_node_ids=tuple(self.optimized_node_ids) if self.accepted else (),
            reason="accepted" if self.accepted else f"structure_ba:{self.reason}",
            final_damping=float(self.final_damping),
            rejected_trials=int(self.rejected_trials),
        )


def _robust(kernel: str, squared: torch.Tensor, k: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cost, IRLS weight) for a whitened squared residual norm."""

    if kernel == "cauchy":
        ratio = squared / (k * k)
        return 0.5 * k * k * torch.log1p(ratio), 1.0 / (1.0 + ratio)
    if kernel == "huber":
        norm = squared.clamp_min(0.0).sqrt()
        inside = norm <= k
        cost = torch.where(inside, 0.5 * squared, k * norm - 0.5 * k * k)
        weight = torch.where(inside, torch.ones_like(norm), k / norm.clamp_min(1.0e-12))
        return cost, weight
    return 0.5 * squared, torch.ones_like(squared)


@dataclass
class _Linearization:
    cost: float
    bearing_cost: float
    depth_cost: float
    pose_cost: float
    block_rows: torch.Tensor  # U long (slot)
    block_cols: torch.Tensor  # U long
    blocks: torch.Tensor  # U,7,7
    gradient_camera: torch.Tensor  # n,7
    hpp: torch.Tensor  # T
    gradient_point: torch.Tensor  # T
    hcp_pad: torch.Tensor  # T,K,7
    slot_pad: torch.Tensor  # T,K (-1 padding)
    median_bearing_deg: float


class StructureBASolver:
    """LM over node Sim(3) + per-track log inverse depth with Schur elimination."""

    def __init__(self, config: StructureBAConfig) -> None:
        self.config = config
        self.dtype = torch.float64
        self.device = torch.device("cpu")

    # -- geometry --------------------------------------------------------------------

    def _prepare(self, problem: StructureProblem) -> dict[str, torch.Tensor]:
        dtype, device = self.dtype, self.device
        obs_track = problem.obs_track.to(device=device, dtype=torch.long)
        host_obs = problem.track_host_obs.to(device=device, dtype=torch.long)
        host_of_obs = host_obs[obs_track]
        obs_node = problem.obs_node.to(device=device, dtype=torch.long)
        local = problem.obs_local_pose.to(device=device, dtype=dtype)
        bearing = torch.nn.functional.normalize(
            problem.obs_bearing.to(device=device, dtype=dtype), dim=-1
        )
        prior = problem.obs_prior_depth.to(device=device, dtype=dtype)
        is_host = torch.zeros(obs_track.shape[0], dtype=torch.bool, device=device)
        is_host[host_obs] = True
        has_prior = torch.isfinite(prior) & (prior > 0.0)
        if self.config.depth_prior_observations == "host":
            has_prior = has_prior & is_host
        weight = problem.obs_weight.to(device=device, dtype=dtype).clamp_min(0.0)
        extra: dict[str, torch.Tensor] = {}
        noise = self.config.bearing_noise
        if noise.enabled:
            if problem.obs_grid_hw is None:
                raise ValueError(
                    "structure_ba.bearing_noise.mode='detection_domain' requires the "
                    "localization grid of every observation (StructureTrackBlock.obs_grid_hw)"
                )
            grid = problem.obs_grid_hw.to(device=device, dtype=dtype)
            localized = (
                torch.ones(obs_track.shape[0], dtype=torch.bool, device=device)
                if problem.obs_localized is None
                else problem.obs_localized.to(device=device, dtype=torch.bool)
            )
            score = weight if noise.score_sigma_table is not None else None
            sigma_east, sigma_north = observation_sigmas(noise, bearing, grid, score=score)
            own = localized.to(dtype)
            # Host-ray noise moves the point laterally by d_host * dtheta; seen
            # from the observer at d_obs it is an angle d_host / d_obs larger.
            host_variance = isotropic_variance(noise, bearing, grid, score=score)[host_of_obs]
            host_variance = host_variance * localized[host_of_obs].to(dtype)
            host_prior = prior[host_of_obs]
            ratio = torch.where(
                torch.isfinite(prior) & (prior > 0.0) & torch.isfinite(host_prior) & (host_prior > 0.0),
                host_prior / prior.clamp_min(1.0e-12),
                torch.ones_like(prior),
            ).clamp(0.1, 10.0)
            floor = 1.0e-6 * torch.minimum(sigma_east, sigma_north).square()
            covariance = tangent_covariance(
                bearing,
                s2_log_tangent_basis(bearing),
                sigma_east * own,
                sigma_north * own,
                extra_isotropic_variance=host_variance * ratio.square() + floor,
            )
            extra["sqrt_information"] = sqrt_information_from_covariance(covariance)
            if score is not None:
                weight = torch.ones_like(weight)
        return {
            **extra,
            "obs_track": obs_track,
            "obs_node": obs_node,
            "host_node": obs_node[host_of_obs],
            "local": local,
            "host_local": local[host_of_obs],
            "bearing": bearing,
            "host_bearing": bearing[host_of_obs],
            "log_prior": torch.where(has_prior, prior.clamp_min(1.0e-12).log(), torch.zeros_like(prior)),
            "has_prior": has_prior,
            "is_host": is_host,
            "weight": weight * float(self.config.structure_weight),
        }

    def _structure_terms(
        self,
        prepared: dict[str, torch.Tensor],
        node_stack: torch.Tensor,
        lam: torch.Tensor,
        *,
        linearize: bool,
        lock_scale: bool,
    ) -> dict[str, Any]:
        cfg = self.config
        count = int(prepared["obs_track"].shape[0])
        if count == 0:
            empty = node_stack.new_zeros(0)
            return {"bearing_cost": 0.0, "depth_cost": 0.0, "angles": empty}
        host = node_stack[prepared["host_node"]]
        observer = node_stack[prepared["obs_node"]]
        host_scale = torch.linalg.det(host[:, :3, :3]).clamp_min(1.0e-30).pow(1.0 / 3.0)
        host_rotation = host[:, :3, :3] / host_scale[:, None, None]
        obs_scale = torch.linalg.det(observer[:, :3, :3]).clamp_min(1.0e-30).pow(1.0 / 3.0)
        obs_rotation = observer[:, :3, :3] / obs_scale[:, None, None]
        inverse_depth = torch.exp(-lam[prepared["obs_track"]])
        host_local = prepared["host_local"]
        ray_anchor = torch.einsum(
            "nij,nj->ni", host_local[:, :3, :3], prepared["host_bearing"]
        ) * inverse_depth[:, None]
        host_anchor = ray_anchor + host_local[:, :3, 3]
        global_point = (
            host_scale[:, None] * torch.einsum("nij,nj->ni", host_rotation, host_anchor)
            + host[:, :3, 3]
        )
        local = prepared["local"]
        camera_from_global = torch.einsum(
            "nji,nkj->nik", local[:, :3, :3], obs_rotation
        ) / obs_scale[:, None, None]
        anchor_point = torch.einsum(
            "nji,nj->ni", obs_rotation, global_point - observer[:, :3, 3]
        ) / obs_scale[:, None]
        camera = torch.einsum("nji,nj->ni", local[:, :3, :3], anchor_point - local[:, :3, 3])
        depth = torch.linalg.norm(camera, dim=-1).clamp_min(1.0e-12)
        predicted = camera / depth[:, None]
        target = prepared["bearing"]
        bearing_residual = s2_log_tangent_coordinates(target, predicted)
        bearing_mask = (~prepared["is_host"]).to(lam.dtype)
        sqrt_information = prepared.get("sqrt_information")
        if sqrt_information is None:
            whitened_bearing = bearing_residual / cfg.bearing_sigma
        else:
            whitened_bearing = torch.einsum("nij,nj->ni", sqrt_information, bearing_residual)
        bearing_sq = whitened_bearing.square().sum(dim=-1)
        bearing_cost, bearing_weight = _robust(cfg.bearing_robust, bearing_sq, cfg.bearing_robust_k)
        depth_mask = prepared["has_prior"].to(lam.dtype)
        depth_residual = (depth.log() - prepared["log_prior"]) / cfg.depth_prior_sigma
        depth_cost, depth_weight = _robust(
            cfg.depth_robust, depth_residual.square(), cfg.depth_robust_k
        )
        weight = prepared["weight"]
        angles = torch.linalg.norm(bearing_residual, dim=-1)
        output: dict[str, Any] = {
            "bearing_cost": float((weight * bearing_mask * bearing_cost).sum()),
            "depth_cost": float((weight * depth_mask * depth_cost).sum()),
            "angles": angles[~prepared["is_host"]],
        }
        if not linearize:
            return output
        identity = torch.eye(3, dtype=lam.dtype, device=lam.device)
        projection = (
            identity.unsqueeze(0) - predicted[:, :, None] * predicted[:, None, :]
        ) / depth[:, None, None]
        bearing_jacobian = s2_log_tangent_jacobian(target, predicted) @ projection
        if sqrt_information is None:
            bearing_jacobian = bearing_jacobian / cfg.bearing_sigma
        else:
            bearing_jacobian = sqrt_information @ bearing_jacobian
        depth_jacobian = (predicted / depth[:, None])[:, None, :] / cfg.depth_prior_sigma
        rows = torch.cat([bearing_jacobian, depth_jacobian], dim=1)  # O,3,3
        residual = torch.cat([whitened_bearing, depth_residual[:, None]], dim=1)  # O,3
        row_weight = torch.stack(
            [
                weight * bearing_mask * bearing_weight,
                weight * bearing_mask * bearing_weight,
                weight * depth_mask * depth_weight,
            ],
            dim=1,
        ).clamp_min(0.0)
        sqrt_weight = row_weight.sqrt()
        rows = rows * sqrt_weight[:, :, None]
        residual = residual * sqrt_weight
        generator = torch.cat(
            [
                identity.expand(count, 3, 3),
                -_skew_matrix(global_point),
                global_point[:, :, None],
            ],
            dim=-1,
        )  # dX/d(left delta)
        observer_jacobian = -rows @ (camera_from_global @ generator)  # O,3,7
        if lock_scale:
            observer_jacobian = observer_jacobian.clone()
            observer_jacobian[..., 6] = 0.0
        ray_global = host_scale[:, None] * torch.einsum("nij,nj->ni", host_rotation, ray_anchor)
        point_jacobian = -torch.einsum("nij,nj->ni", rows @ camera_from_global, ray_global)  # O,3
        output.update(
            {
                "residual": residual,
                "observer_jacobian": observer_jacobian,
                "point_jacobian": point_jacobian,
            }
        )
        return output

    # -- batched Sim(3) pose edges -------------------------------------------------------

    def _sim3_edge_batch(
        self,
        edges: Sequence[Sim3GraphEdge],
        node_value: Any,
        trainable: dict[int, int] | None,
        *,
        lock_scale: bool,
    ) -> dict[str, torch.Tensor]:
        """Residual/cost (and central-difference Jacobians) of Sim(3) edges.

        Mirrors ``GlobalSim3FactorGraph._linearize_factor``/``_robust_cost``
        (diagonal or full square-root information, translation whitening,
        DCS and Huber) but evaluates every edge in one batched float64 call.
        """

        dtype = self.dtype
        source = torch.stack([node_value(int(edge.source)) for edge in edges])
        target = torch.stack([node_value(int(edge.target)) for edge in edges])
        measurement_inverse = sim3_inverse(
            torch.stack([edge.measurement_target_to_source.detach().to(dtype=dtype, device=self.device) for edge in edges])
        )
        translation_scale = torch.tensor(
            [float(edge.translation_residual_scale) for edge in edges], dtype=dtype
        )
        sqrt_information = torch.stack(
            [
                edge.sqrt_information.detach().to(dtype=dtype, device=self.device)
                if getattr(edge, "sqrt_information", None) is not None
                else torch.diag(edge.information_diag.detach().to(dtype=dtype, device=self.device).reshape(7).clamp_min(0.0).sqrt())
                for edge in edges
            ]
        )
        phi = torch.tensor(
            [
                float(edge.dcs_phi)
                if edge.dcs_phi is not None and math.isfinite(float(edge.dcs_phi)) and float(edge.dcs_phi) > 0.0
                else float("nan")
                for edge in edges
            ],
            dtype=dtype,
        )
        delta = torch.tensor([max(float(edge.robust_delta), 1.0e-8) for edge in edges], dtype=dtype)

        def residual(source_value: torch.Tensor, target_value: torch.Tensor) -> torch.Tensor:
            predicted = sim3_inverse(source_value) @ target_value
            error = measurement_inverse.reshape(
                *measurement_inverse.shape[:1], *([1] * (predicted.dim() - 3)), 4, 4
            ) @ predicted
            value = sim3_log(error)
            scale = translation_scale.reshape(-1, *([1] * (value.dim() - 1)))
            value = torch.cat([value[..., :3] * scale, value[..., 3:]], dim=-1)
            information = sqrt_information.reshape(
                sqrt_information.shape[0], *([1] * (value.dim() - 2)), 7, 7
            )
            return torch.einsum("...ij,...j->...i", information, value)

        weighted = residual(source, target)
        chi_square = weighted.square().sum(dim=-1)
        dcs = torch.where(
            torch.isfinite(phi),
            torch.minimum(torch.ones_like(phi), 2.0 * phi / (phi + chi_square).clamp_min(1.0e-12)),
            torch.ones_like(phi),
        )
        norm = dcs * chi_square.sqrt()
        cost = torch.where(norm <= delta, 0.5 * norm.square(), delta * (norm - 0.5 * delta))
        output = {"cost": cost}
        if trainable is None:
            return output
        eps = 1.0e-6
        basis = torch.eye(7, dtype=dtype) * eps
        plus_minus = torch.cat([basis, -basis], dim=0)  # 14,7
        moved = sim3_exp(plus_minus)  # 14,4,4
        count = len(edges)
        source_moved = torch.cat(
            [moved[None] @ source[:, None], source[:, None].expand(count, 14, 4, 4)], dim=1
        )
        target_moved = torch.cat(
            [target[:, None].expand(count, 14, 4, 4), moved[None] @ target[:, None]], dim=1
        )
        perturbed = residual(source_moved, target_moved)  # E,28,7
        jacobian_source = (perturbed[:, 0:7] - perturbed[:, 7:14]).transpose(1, 2) / (2.0 * eps)
        jacobian_target = (perturbed[:, 14:21] - perturbed[:, 21:28]).transpose(1, 2) / (2.0 * eps)
        if lock_scale:
            jacobian_source[..., 6] = 0.0
            jacobian_target[..., 6] = 0.0
        unscaled_norm = (dcs[:, None] * weighted).norm(dim=-1)
        robust = torch.where(
            unscaled_norm <= delta, torch.ones_like(delta), delta / unscaled_norm.clamp_min(1.0e-12)
        )
        factor = (dcs * robust.sqrt())[:, None]
        output.update(
            {
                "residual": weighted * factor,
                "jacobian_source": jacobian_source * factor[:, :, None],
                "jacobian_target": jacobian_target * factor[:, :, None],
            }
        )
        return output

    # -- assembly --------------------------------------------------------------------

    @staticmethod
    def _unique_blocks(
        rows: torch.Tensor, cols: torch.Tensor, blocks: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if int(rows.numel()) == 0:
            return rows, cols, blocks
        keys = rows * max(1, count) + cols
        unique, inverse = torch.unique(keys, return_inverse=True)
        summed = blocks.new_zeros(int(unique.shape[0]), 7, 7)
        summed.index_add_(0, inverse, blocks)
        return unique // max(1, count), unique % max(1, count), summed

    def _point_layout(
        self,
        prepared: dict[str, torch.Tensor],
        node_slot: torch.Tensor,
        num_tracks: int,
    ) -> dict[str, torch.Tensor]:
        """Static per-track list of trainable node slots (Schur coupling)."""

        obs_slot = node_slot[prepared["obs_node"]]
        host_slot = node_slot[prepared["host_node"]]
        same = prepared["obs_node"] == prepared["host_node"]
        active_obs = (obs_slot >= 0) & ~same
        active_host = (host_slot >= 0) & ~same
        count = max(1, int(node_slot.max().item()) + 1 if node_slot.numel() else 1)
        tracks = prepared["obs_track"]
        keys = torch.cat(
            [tracks[active_obs] * count + obs_slot[active_obs], tracks[active_host] * count + host_slot[active_host]]
        )
        if int(keys.numel()) == 0:
            return {
                "obs_entry": torch.full_like(tracks, -1),
                "host_entry": torch.full_like(tracks, -1),
                "entry_track": torch.zeros(0, dtype=torch.long),
                "entry_slot": torch.zeros(0, dtype=torch.long),
                "entry_position": torch.zeros(0, dtype=torch.long),
                "width": torch.tensor(0),
            }
        unique, inverse = torch.unique(keys, return_inverse=True)
        entry_track = unique // count
        entry_slot = unique % count
        obs_entry = torch.full_like(tracks, -1)
        host_entry = torch.full_like(tracks, -1)
        split = int(active_obs.sum())
        obs_entry[active_obs] = inverse[:split]
        host_entry[active_host] = inverse[split:]
        # unique() sorts by key, therefore entries are grouped by track.
        first = torch.ones_like(entry_track, dtype=torch.bool)
        first[1:] = entry_track[1:] != entry_track[:-1]
        index = torch.arange(int(entry_track.shape[0]))
        start = torch.cummax(torch.where(first, index, torch.zeros_like(index)), dim=0).values
        position = index - start
        return {
            "obs_entry": obs_entry,
            "host_entry": host_entry,
            "entry_track": entry_track,
            "entry_slot": entry_slot,
            "entry_position": position,
            "width": position.max() + 1,
        }

    def _linearize(
        self,
        graph: GlobalSim3FactorGraph,
        prepared: dict[str, torch.Tensor],
        layout: dict[str, torch.Tensor],
        node_ids: list[int],
        trainable: dict[int, int],
        lam: torch.Tensor,
        pose_factors: Sequence[GraphFactor],
        *,
        lock_scale: bool,
    ) -> _Linearization:
        dtype = self.dtype
        count = len(trainable)
        node_stack = torch.stack([graph.nodes[int(node)].to(dtype=dtype, device=self.device) for node in node_ids]) if node_ids else torch.zeros(0, 4, 4, dtype=dtype)
        num_tracks = int(lam.shape[0])
        terms = self._structure_terms(prepared, node_stack, lam, linearize=True, lock_scale=lock_scale)
        node_slot = torch.tensor(
            [trainable.get(int(node), -1) for node in node_ids], dtype=torch.long
        ) if node_ids else torch.zeros(0, dtype=torch.long)
        rows_list: list[torch.Tensor] = []
        cols_list: list[torch.Tensor] = []
        blocks_list: list[torch.Tensor] = []
        gradient_camera = torch.zeros(count, 7, dtype=dtype)
        hpp = torch.zeros(num_tracks, dtype=dtype)
        gradient_point = torch.zeros(num_tracks, dtype=dtype)
        width = int(layout["width"]) if num_tracks else 0
        hcp_pad = torch.zeros(num_tracks, max(1, width), 7, dtype=dtype)
        slot_pad = torch.full((num_tracks, max(1, width)), -1, dtype=torch.long)
        if num_tracks and int(layout["entry_track"].shape[0]):
            slot_pad[layout["entry_track"], layout["entry_position"]] = layout["entry_slot"]
        if int(prepared["obs_track"].shape[0]):
            residual = terms["residual"]
            observer_jacobian = terms["observer_jacobian"]
            host_jacobian = -observer_jacobian
            point_jacobian = terms["point_jacobian"]
            obs_slot = node_slot[prepared["obs_node"]]
            host_slot = node_slot[prepared["host_node"]]
            same = prepared["obs_node"] == prepared["host_node"]
            use_obs = (obs_slot >= 0) & ~same
            use_host = (host_slot >= 0) & ~same
            pairs = (
                (use_obs, obs_slot, observer_jacobian, use_obs, obs_slot, observer_jacobian),
                (use_host, host_slot, host_jacobian, use_host, host_slot, host_jacobian),
                (use_obs & use_host, obs_slot, observer_jacobian, use_obs & use_host, host_slot, host_jacobian),
                (use_obs & use_host, host_slot, host_jacobian, use_obs & use_host, obs_slot, observer_jacobian),
            )
            for mask, first_slot, first_jac, _, second_slot, second_jac in pairs:
                if not bool(mask.any()):
                    continue
                rows_list.append(first_slot[mask])
                cols_list.append(second_slot[mask])
                blocks_list.append(
                    torch.einsum("nri,nrj->nij", first_jac[mask], second_jac[mask])
                )
            for mask, slot, jacobian in ((use_obs, obs_slot, observer_jacobian), (use_host, host_slot, host_jacobian)):
                if bool(mask.any()):
                    gradient_camera.index_add_(
                        0, slot[mask], torch.einsum("nri,nr->ni", jacobian[mask], residual[mask])
                    )
            tracks = prepared["obs_track"]
            hpp.index_add_(0, tracks, point_jacobian.square().sum(dim=-1))
            gradient_point.index_add_(0, tracks, (point_jacobian * residual).sum(dim=-1))
            for entry, jacobian in ((layout["obs_entry"], observer_jacobian), (layout["host_entry"], host_jacobian)):
                valid = entry >= 0
                if not bool(valid.any()):
                    continue
                coupling = torch.einsum("nri,nr->ni", jacobian[valid], point_jacobian[valid])
                selected = entry[valid]
                hcp_pad.index_put_(
                    (layout["entry_track"][selected], layout["entry_position"][selected]),
                    coupling,
                    accumulate=True,
                )
        pose_cost = 0.0
        sim3_edges = [factor for factor in pose_factors if isinstance(factor, Sim3GraphEdge)]
        other_factors = [factor for factor in pose_factors if not isinstance(factor, Sim3GraphEdge)]
        if sim3_edges:
            batch = self._sim3_edge_batch(
                sim3_edges,
                lambda node: graph.nodes[node].to(dtype=dtype, device=self.device),
                trainable,
                lock_scale=lock_scale,
            )
            pose_cost += float(batch["cost"].sum())
            for endpoint, key in (("source", "jacobian_source"), ("target", "jacobian_target")):
                slots = torch.tensor(
                    [trainable.get(int(getattr(edge, endpoint)), -1) for edge in sim3_edges],
                    dtype=torch.long,
                )
                valid = slots >= 0
                if not bool(valid.any()):
                    continue
                jacobian = batch[key][valid]
                gradient_camera.index_add_(
                    0, slots[valid], torch.einsum("nri,nr->ni", jacobian, batch["residual"][valid])
                )
                for other_endpoint, other_key in (("source", "jacobian_source"), ("target", "jacobian_target")):
                    other_slots = torch.tensor(
                        [trainable.get(int(getattr(edge, other_endpoint)), -1) for edge in sim3_edges],
                        dtype=torch.long,
                    )
                    both = valid & (other_slots >= 0)
                    if not bool(both.any()):
                        continue
                    rows_list.append(slots[both])
                    cols_list.append(other_slots[both])
                    blocks_list.append(
                        torch.einsum("nri,nrj->nij", batch[key][both], batch[other_key][both])
                    )
        if other_factors:
            pose_cost += float(graph.objective(factors=other_factors).detach().cpu())
            for factor in other_factors:
                ids, hessian, factor_gradient = graph._linearize_normal_factor(factor, trainable)
                if not ids:
                    continue
                hessian = hessian.detach().to(dtype=dtype, device=self.device)
                factor_gradient = factor_gradient.detach().to(dtype=dtype, device=self.device)
                if lock_scale:
                    hessian = hessian.clone()
                    factor_gradient = factor_gradient.clone()
                    hessian[..., 6, :] = 0.0
                    hessian[..., :, 6] = 0.0
                    factor_gradient[..., 6] = 0.0
                slots = torch.tensor([trainable[int(node)] for node in ids], dtype=torch.long)
                for first in range(len(ids)):
                    gradient_camera[slots[first]] += factor_gradient[first]
                    for second in range(len(ids)):
                        rows_list.append(slots[first : first + 1])
                        cols_list.append(slots[second : second + 1])
                        blocks_list.append(hessian[first, second].unsqueeze(0))
        if rows_list:
            rows = torch.cat(rows_list)
            cols = torch.cat(cols_list)
            blocks = torch.cat(blocks_list)
        else:
            rows = torch.zeros(0, dtype=torch.long)
            cols = torch.zeros(0, dtype=torch.long)
            blocks = torch.zeros(0, 7, 7, dtype=dtype)
        rows, cols, blocks = self._unique_blocks(rows, cols, blocks, count)
        angles = terms["angles"]
        median = float(torch.rad2deg(angles.median())) if int(angles.numel()) else 0.0
        return _Linearization(
            cost=float(terms["bearing_cost"]) + float(terms["depth_cost"]) + pose_cost,
            bearing_cost=float(terms["bearing_cost"]),
            depth_cost=float(terms["depth_cost"]),
            pose_cost=pose_cost,
            block_rows=rows,
            block_cols=cols,
            blocks=blocks,
            gradient_camera=gradient_camera,
            hpp=hpp,
            gradient_point=gradient_point,
            hcp_pad=hcp_pad,
            slot_pad=slot_pad,
            median_bearing_deg=median,
        )

    # -- linear algebra ----------------------------------------------------------------

    def _camera_damping(self, lin: _Linearization, count: int, lock_scale: bool) -> torch.Tensor:
        diagonal = torch.zeros(count, 7, dtype=self.dtype)
        on_diagonal = lin.block_rows == lin.block_cols
        if bool(on_diagonal.any()):
            diagonal.index_add_(
                0,
                lin.block_rows[on_diagonal],
                lin.blocks[on_diagonal].diagonal(dim1=-2, dim2=-1),
            )
        diagonal = diagonal.clamp_min(self.config.diagonal_floor)
        if lock_scale:
            diagonal[:, 6] = 1.0
        return diagonal

    def reduced_system(
        self,
        lin: _Linearization,
        count: int,
        damping: float,
        *,
        lock_scale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Schur-reduced camera system in block-triplet form.

        Returns ``(rows, cols, blocks, rhs, hpp_damped, damping_camera)`` where
        ``sum blocks`` is ``H_cc + mu D_c - H_cp (H_pp + mu D_p)^-1 H_pc``.
        """

        damping_camera = self._camera_damping(lin, count, lock_scale)
        hpp_damped = lin.hpp + damping * lin.hpp.clamp_min(self.config.diagonal_floor)
        hpp_damped = hpp_damped.clamp_min(1.0e-12)
        rows = [lin.block_rows]
        cols = [lin.block_cols]
        blocks = [lin.blocks]
        slots = torch.arange(count, dtype=torch.long)
        damping_blocks = torch.diag_embed(damping * damping_camera)
        if lock_scale:
            damping_blocks[:, 6, 6] = 1.0
        rows.append(slots)
        cols.append(slots)
        blocks.append(damping_blocks)
        rhs = -lin.gradient_camera.clone()
        if lock_scale:
            rhs[:, 6] = 0.0
        num_tracks = int(lin.hpp.shape[0])
        if num_tracks:
            inverse = 1.0 / hpp_damped
            width = int(lin.slot_pad.shape[1])
            valid = lin.slot_pad >= 0
            outer = (
                -inverse[:, None, None, None, None]
                * lin.hcp_pad[:, :, None, :, None]
                * lin.hcp_pad[:, None, :, None, :]
            )  # T,K,K,7,7
            pair_valid = valid[:, :, None] & valid[:, None, :]
            first = lin.slot_pad[:, :, None].expand(-1, -1, width)
            second = lin.slot_pad[:, None, :].expand(-1, width, -1)
            rows.append(first[pair_valid])
            cols.append(second[pair_valid])
            blocks.append(outer[pair_valid])
            correction = lin.hcp_pad * (lin.gradient_point * inverse)[:, None, None]
            if bool(valid.any()):
                rhs.index_add_(0, lin.slot_pad[valid], correction[valid])
        all_rows, all_cols, all_blocks = self._unique_blocks(
            torch.cat(rows), torch.cat(cols), torch.cat(blocks), count
        )
        return all_rows, all_cols, all_blocks, rhs, hpp_damped, damping_camera

    @staticmethod
    def _dense_from_blocks(rows: torch.Tensor, cols: torch.Tensor, blocks: torch.Tensor, count: int) -> torch.Tensor:
        dense = blocks.new_zeros(count, count, 7, 7)
        if int(rows.numel()):
            dense.index_put_((rows, cols), blocks, accumulate=True)
        return dense.permute(0, 2, 1, 3).reshape(7 * count, 7 * count)

    def _solve_reduced(
        self,
        rows: torch.Tensor,
        cols: torch.Tensor,
        blocks: torch.Tensor,
        rhs: torch.Tensor,
        count: int,
        method: str,
    ) -> torch.Tensor:
        vector = rhs.reshape(-1)
        if method == "dense":
            matrix = self._dense_from_blocks(rows, cols, blocks, count)
            matrix = 0.5 * (matrix + matrix.transpose(0, 1))
            factor, info = torch.linalg.cholesky_ex(matrix)
            if int(info) == 0:
                solution = torch.cholesky_solve(vector[:, None], factor)[:, 0]
            else:
                solution = torch.linalg.lstsq(matrix, vector[:, None]).solution[:, 0]
            return solution.reshape(count, 7)
        import numpy as np
        import scipy.sparse
        import scipy.sparse.linalg

        local_rows = torch.arange(7).repeat_interleave(7)
        local_cols = torch.arange(7).repeat(7)
        scalar_rows = (rows[:, None] * 7 + local_rows[None, :]).reshape(-1).numpy()
        scalar_cols = (cols[:, None] * 7 + local_cols[None, :]).reshape(-1).numpy()
        values = blocks.reshape(-1).numpy()
        matrix = scipy.sparse.coo_matrix(
            (values, (scalar_rows, scalar_cols)), shape=(7 * count, 7 * count)
        ).tocsc()
        solution = scipy.sparse.linalg.spsolve(matrix, vector.numpy())
        solution = np.asarray(solution, dtype=np.float64)
        return torch.from_numpy(solution).reshape(count, 7)

    def choose_method(self, count: int) -> str:
        method = self.config.linear_solver
        if method == "auto":
            return "dense" if 7 * count <= self.config.dense_max_dim else "sparse"
        return method

    def solve_step(
        self,
        lin: _Linearization,
        count: int,
        damping: float,
        *,
        lock_scale: bool,
        method: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve the damped normal equations; ``method`` in dense|sparse|full_dense."""

        if method == "full_dense":
            return self._solve_full_dense(lin, count, damping, lock_scale=lock_scale)
        rows, cols, blocks, rhs, hpp_damped, _ = self.reduced_system(
            lin, count, damping, lock_scale=lock_scale
        )
        camera_step = self._solve_reduced(rows, cols, blocks, rhs, count, method)
        num_tracks = int(lin.hpp.shape[0])
        point_step = torch.zeros(num_tracks, dtype=self.dtype)
        if num_tracks:
            valid = lin.slot_pad >= 0
            coupled = torch.zeros_like(lin.hpp)
            if bool(valid.any()):
                gathered = torch.zeros_like(lin.hcp_pad)
                gathered[valid] = camera_step[lin.slot_pad[valid]]
                coupled = (lin.hcp_pad * gathered).sum(dim=(1, 2))
            point_step = -(lin.gradient_point + coupled) / hpp_damped
        return camera_step, point_step

    def _solve_full_dense(
        self,
        lin: _Linearization,
        count: int,
        damping: float,
        *,
        lock_scale: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference solve of the full (cameras + points) system; tests only."""

        num_tracks = int(lin.hpp.shape[0])
        size = 7 * count + num_tracks
        matrix = torch.zeros(size, size, dtype=self.dtype)
        camera = self._dense_from_blocks(lin.block_rows, lin.block_cols, lin.blocks, count)
        damping_camera = self._camera_damping(lin, count, lock_scale)
        camera = camera + torch.diag(damping * damping_camera.reshape(-1))
        if lock_scale:
            for slot in range(count):
                camera[7 * slot + 6, 7 * slot + 6] = 1.0
        matrix[: 7 * count, : 7 * count] = camera
        hpp_damped = (lin.hpp + damping * lin.hpp.clamp_min(self.config.diagonal_floor)).clamp_min(1.0e-12)
        offset = 7 * count
        matrix[offset:, offset:] = torch.diag(hpp_damped)
        for track in range(num_tracks):
            for position in range(int(lin.slot_pad.shape[1])):
                slot = int(lin.slot_pad[track, position])
                if slot < 0:
                    continue
                matrix[7 * slot : 7 * slot + 7, offset + track] += lin.hcp_pad[track, position]
                matrix[offset + track, 7 * slot : 7 * slot + 7] += lin.hcp_pad[track, position]
        rhs = torch.cat([-lin.gradient_camera.reshape(-1), -lin.gradient_point])
        if lock_scale:
            for slot in range(count):
                rhs[7 * slot + 6] = 0.0
        solution = torch.linalg.solve(matrix, rhs)
        return solution[: 7 * count].reshape(count, 7), solution[7 * count :]

    # -- LM ----------------------------------------------------------------------------

    def _cost(
        self,
        graph: GlobalSim3FactorGraph,
        prepared: dict[str, torch.Tensor],
        node_ids: list[int],
        overrides: dict[int, torch.Tensor],
        lam: torch.Tensor,
        pose_factors: Sequence[GraphFactor],
    ) -> float:
        node_stack = (
            torch.stack(
                [
                    overrides.get(int(node), graph.nodes[int(node)]).to(dtype=self.dtype, device=self.device)
                    for node in node_ids
                ]
            )
            if node_ids
            else torch.zeros(0, 4, 4, dtype=self.dtype)
        )
        terms = self._structure_terms(prepared, node_stack, lam, linearize=False, lock_scale=False)
        cost = float(terms["bearing_cost"]) + float(terms["depth_cost"])
        sim3_edges = [factor for factor in pose_factors if isinstance(factor, Sim3GraphEdge)]
        other_factors = [factor for factor in pose_factors if not isinstance(factor, Sim3GraphEdge)]
        if sim3_edges:
            batch = self._sim3_edge_batch(
                sim3_edges,
                lambda node: overrides.get(node, graph.nodes[node]).to(dtype=self.dtype, device=self.device),
                None,
                lock_scale=False,
            )
            cost += float(batch["cost"].sum())
        if other_factors:
            cost += float(
                graph.objective(factors=other_factors, node_overrides=overrides).detach().cpu()
            )
        return cost

    def solve(
        self,
        graph: GlobalSim3FactorGraph,
        problem: StructureProblem,
        *,
        trainable_ids: Sequence[int],
        pose_factors: Sequence[GraphFactor] = (),
        lock_scale: bool = False,
        method: str | None = None,
    ) -> StructureBAResult:
        """Optimize ``trainable_ids`` (+ all track depths) in place on ``graph``."""

        started = time.perf_counter()
        cfg = self.config
        trainable_list = [int(node) for node in trainable_ids if int(node) in graph.nodes]
        trainable = {node: slot for slot, node in enumerate(trainable_list)}
        node_ids = list(problem.node_ids)
        for factor in pose_factors:
            for node in (int(factor.source), int(factor.target)):
                if node not in graph.nodes:
                    raise KeyError(f"Pose factor endpoint {node} is not a graph node")
        missing = [node for node in node_ids if int(node) not in graph.nodes]
        if missing:
            raise KeyError(f"Structure problem references unknown graph nodes {missing}")
        fixed = tuple(sorted({int(node) for node in node_ids} - set(trainable_list)))
        prepared = self._prepare(problem)
        lam = problem.log_inv_depth.to(dtype=self.dtype, device=self.device).clone()
        lam_min = math.log(1.0 / cfg.max_depth)
        lam_max = math.log(1.0 / cfg.min_depth)
        node_slot = (
            torch.tensor([trainable.get(int(node), -1) for node in node_ids], dtype=torch.long)
            if node_ids
            else torch.zeros(0, dtype=torch.long)
        )
        layout = self._point_layout(prepared, node_slot, problem.num_tracks)
        count = len(trainable_list)
        num_residuals = int(
            2 * int((~prepared["is_host"]).sum()) + int(prepared["has_prior"].sum())
        )
        for factor in pose_factors:
            if isinstance(factor, Sim3GraphEdge):
                num_residuals += 7
            elif isinstance(factor, CoincidentPanoramaFactor):
                num_residuals += 6
            elif isinstance(factor, DenseSphericalFactorBlock):
                num_residuals += int(factor.source_depth.numel()) * (3 if factor.use_depth else 2)
        solver_method = method or self.choose_method(count)
        snapshot = {node: graph.nodes[node].clone() for node in trainable_list}

        def result(
            accepted: bool,
            reason: str,
            iterations: int,
            initial: float,
            final: float,
            max_update: float,
            rejected: int,
            damping_value: float,
            solve_seconds: float,
            initial_median: float,
            final_median: float,
            depths: torch.Tensor,
        ) -> StructureBAResult:
            return StructureBAResult(
                accepted=accepted,
                reason=reason,
                iterations=iterations,
                initial_cost=initial,
                final_cost=final,
                optimized_node_ids=tuple(trainable_list),
                fixed_node_ids=fixed,
                num_tracks=problem.num_tracks,
                num_observations=problem.num_observations,
                num_residuals=num_residuals,
                num_pose_factors=len(pose_factors),
                linear_solver=solver_method,
                max_update_norm=max_update,
                rejected_trials=rejected,
                final_damping=damping_value,
                solve_ms=1000.0 * solve_seconds,
                total_ms=1000.0 * (time.perf_counter() - started),
                initial_median_bearing_deg=initial_median,
                final_median_bearing_deg=final_median,
                log_inv_depth=depths.to(dtype=problem.log_inv_depth.dtype),
            )

        damping = min(max(cfg.damping, cfg.damping_min), cfg.damping_max)
        if count == 0:
            cost = self._cost(graph, prepared, node_ids, {}, lam, pose_factors)
            return result(False, "no_trainable_nodes", 0, cost, cost, 0.0, 0, damping, 0.0, 0.0, 0.0, lam)
        with torch.inference_mode(False), torch.enable_grad():
            lin = self._linearize(
                graph, prepared, layout, node_ids, trainable, lam, pose_factors, lock_scale=lock_scale
            )
            initial = lin.cost
            initial_median = lin.median_bearing_deg
            if not math.isfinite(initial):
                return result(False, "non_finite_initial_cost", 0, initial, initial, 0.0, 0, damping, 0.0, initial_median, initial_median, lam)
            current = initial
            iterations = 0
            rejected = 0
            accepted_any = False
            max_update = 0.0
            solve_seconds = 0.0
            reason = "max_iterations"
            for iteration in range(cfg.max_iterations):
                gradient_norm = float(
                    torch.cat([lin.gradient_camera.reshape(-1), lin.gradient_point]).norm()
                )
                if gradient_norm < 1.0e-10:
                    reason = "converged_gradient"
                    break
                accepted = False
                for _ in range(cfg.lm_max_trials):
                    solve_start = time.perf_counter()
                    try:
                        camera_step, point_step = self.solve_step(
                            lin, count, damping, lock_scale=lock_scale, method=solver_method
                        )
                    except (RuntimeError, ValueError) as error:  # singular system
                        solve_seconds += time.perf_counter() - solve_start
                        damping = min(cfg.damping_max, damping * 10.0)
                        rejected += 1
                        reason = f"linear_solve_failed:{type(error).__name__}"
                        continue
                    solve_seconds += time.perf_counter() - solve_start
                    if not (bool(torch.isfinite(camera_step).all()) and bool(torch.isfinite(point_step).all())):
                        damping = min(cfg.damping_max, damping * 10.0)
                        rejected += 1
                        continue
                    if lock_scale:
                        camera_step[:, 6] = 0.0
                    proposal = {
                        node: canonicalize_sim3(
                            (
                                sim3_exp(camera_step[slot])
                                @ graph.nodes[node].to(device=self.device, dtype=self.dtype)
                            ).float()
                        ).to(device=graph.nodes[node].device)
                        for node, slot in trainable.items()
                    }
                    new_lam = (lam + point_step).clamp(lam_min, lam_max)
                    cost = self._cost(graph, prepared, node_ids, proposal, new_lam, pose_factors)
                    step = torch.cat([camera_step.reshape(-1), point_step])
                    gradient = torch.cat([lin.gradient_camera.reshape(-1), lin.gradient_point])
                    damping_diag = torch.cat(
                        [
                            self._camera_damping(lin, count, lock_scale).reshape(-1),
                            lin.hpp.clamp_min(cfg.diagonal_floor),
                        ]
                    )
                    predicted = 0.5 * float(
                        (-(gradient * step).sum() + damping * (damping_diag * step.square()).sum())
                    )
                    actual = current - cost
                    gain = actual / max(predicted, 1.0e-12)
                    if math.isfinite(cost) and actual > 0.0 and gain >= cfg.lm_acceptance_eta:
                        graph.nodes.update(proposal)
                        lam = new_lam
                        max_update = max(max_update, float(camera_step.norm(dim=-1).max()))
                        damping = max(
                            cfg.damping_min,
                            damping * max(1.0 / 3.0, 1.0 - (2.0 * min(gain, 1.0) - 1.0) ** 3),
                        )
                        relative = actual / max(current, 1.0e-12)
                        current = cost
                        accepted = True
                        accepted_any = True
                        iterations = iteration + 1
                        break
                    rejected += 1
                    damping = min(cfg.damping_max, damping * 10.0)
                if not accepted:
                    reason = "lm_no_acceptable_step" if not accepted_any else "converged_no_decrease"
                    break
                lin = self._linearize(
                    graph, prepared, layout, node_ids, trainable, lam, pose_factors, lock_scale=lock_scale
                )
                current = lin.cost
                if relative < cfg.relative_cost_tolerance:
                    reason = "converged_relative_cost"
                    break
            final_median = lin.median_bearing_deg
        if not math.isfinite(current):
            graph.nodes.update(snapshot)
            return result(False, "non_finite_cost", iterations, initial, initial, 0.0, rejected, damping, solve_seconds, initial_median, initial_median, problem.log_inv_depth.to(self.dtype))
        return result(
            accepted_any,
            "accepted" if accepted_any else reason,
            iterations,
            initial,
            current,
            max_update,
            rejected,
            damping,
            solve_seconds,
            initial_median,
            final_median,
            lam,
        )


# ---------------------------------------------------------------------------
# Keyframe graph
# ---------------------------------------------------------------------------


@dataclass
class KeyframeWindowSpec:
    """One window of the keyframe graph (camera poses in window-node coordinates)."""

    window_id: int
    node_id: int
    trainable: bool
    frame_ids: tuple[int, ...]
    local_poses: torch.Tensor  # V,4,4 c2w in node coordinates; view 0 must be identity
    keyframe_views: tuple[int, ...]
    relative_covariance: dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class SharedFrameLink:
    """Two copies of one overlap frame in consecutive windows."""

    source_window: int
    target_window: int
    frame_id: int
    source_view: int
    target_view: int
    scale_ratio: float  # median d_source / d_target  (= s_target / s_source)
    support: int = 0


@dataclass
class KeyframeGraphBuild:
    graph: GlobalSim3FactorGraph
    keyframe_node: dict[tuple[int, int], int]
    trainable_ids: list[int]
    windows: dict[int, KeyframeWindowSpec]
    window_of_node: dict[int, int]
    pose_factors: list[GraphFactor]
    diagnostics: dict[str, Any]


def keyframe_views_for(view_count: int, mode: str, shared_start: int) -> tuple[int, ...]:
    if mode == "all":
        return tuple(range(int(view_count)))
    views = {0}
    views.update(range(max(1, int(shared_start)), int(view_count)))
    return tuple(sorted(views))


def _covariance_sqrt_information(
    covariance: torch.Tensor, config: KeyframeGraphConfig
) -> torch.Tensor | None:
    value = torch.as_tensor(covariance, dtype=torch.float64).reshape(6, 6)
    if not bool(torch.isfinite(value).all()):
        return None
    value = 0.5 * (value + value.transpose(0, 1))
    eigenvalues, eigenvectors = torch.linalg.eigh(value)
    floor = max(config.covariance_min_eigenvalue, 1.0 / config.max_information)
    eigenvalues = eigenvalues.clamp_min(floor)
    scale = math.sqrt(max(config.covariance_information_scale, 0.0))
    return (scale / eigenvalues.sqrt())[:, None] * eigenvectors.transpose(0, 1)


def build_keyframe_graph(
    window_graph: GlobalSim3FactorGraph,
    windows: Sequence[KeyframeWindowSpec],
    links: Sequence[SharedFrameLink],
    window_factors: Sequence[GraphFactor],
    config: KeyframeGraphConfig,
) -> KeyframeGraphBuild:
    """Build the transient keyframe-level Sim(3) graph for one optimization."""

    graph = GlobalSim3FactorGraph(
        translation_whitening=window_graph.translation_whitening,
        translation_whitening_min_baseline=window_graph.translation_whitening_min_baseline,
        dense_linearization_chunk_size=window_graph.dense_linearization_chunk_size,
        analytic_dense_linearization=window_graph.analytic_dense_linearization,
    )
    keyframe_node: dict[tuple[int, int], int] = {}
    window_specs: dict[int, KeyframeWindowSpec] = {}
    window_of_node: dict[int, int] = {}
    trainable: list[int] = []
    intra_edges = 0
    covariance_edges = 0
    next_id = 0
    for spec in windows:
        if int(spec.window_id) in window_specs:
            raise ValueError(f"Duplicate keyframe window {spec.window_id}")
        local = spec.local_poses.detach().double()
        if not torch.allclose(local[0], torch.eye(4, dtype=torch.float64), atol=1.0e-4):
            raise ValueError(
                f"Keyframe window {spec.window_id} anchor view must have an identity local pose"
            )
        window_specs[int(spec.window_id)] = spec
        window_of_node[int(spec.node_id)] = int(spec.window_id)
        transform = window_graph.nodes[int(spec.node_id)].detach().double().cpu()
        views = sorted({0, *[int(view) for view in spec.keyframe_views]})
        for view in views:
            node = next_id
            next_id += 1
            keyframe_node[(int(spec.window_id), view)] = node
            graph.add_node(node, transform @ local[view])
            if spec.trainable:
                trainable.append(node)
        for first, second in zip(views[:-1], views[1:]):
            measurement = torch.linalg.inv(local[first]) @ local[second]
            covariance = spec.relative_covariance.get(f"{first}-{second}")
            sqrt_information = None
            if config.intra_edge_information == "ba_v2_covariance" and covariance is not None:
                sqrt_six = _covariance_sqrt_information(covariance, config)
                if sqrt_six is not None:
                    sqrt_information = torch.zeros(7, 7, dtype=torch.float64)
                    sqrt_information[:6, :6] = sqrt_six
                    sqrt_information[6, 6] = math.sqrt(config.intra_scale_information)
            information = torch.tensor(
                [*config.intra_fallback_information, config.intra_scale_information],
                dtype=torch.float32,
            )
            edge = Sim3GraphEdge(
                source=keyframe_node[(int(spec.window_id), first)],
                target=keyframe_node[(int(spec.window_id), second)],
                measurement_target_to_source=measurement.float(),
                information_diag=information,
                edge_type="keyframe_intra_window",
                robust_delta=float("inf"),
                sqrt_information=None if sqrt_information is None else sqrt_information.float(),
                metadata={"window_id": int(spec.window_id), "views": [first, second]},
            )
            graph.add_edge(edge)
            if sqrt_information is not None:
                # The covariance already carries metric translation units.
                edge.translation_residual_scale = 1.0
                covariance_edges += 1
            intra_edges += 1
    shared_edges = 0
    skipped_links = 0
    for link in links:
        source = keyframe_node.get((int(link.source_window), int(link.source_view)))
        target = keyframe_node.get((int(link.target_window), int(link.target_view)))
        ratio = float(link.scale_ratio)
        if source is None or target is None or not math.isfinite(ratio) or ratio <= 0.0:
            skipped_links += 1
            continue
        measurement = sim3_from_components(
            torch.tensor(ratio), torch.eye(3), torch.zeros(3)
        )
        edge = Sim3GraphEdge(
            source=source,
            target=target,
            measurement_target_to_source=measurement,
            information_diag=torch.tensor(
                [config.shared_frame_translation_information] * 3
                + [config.shared_frame_rotation_information] * 3
                + [1.0 / config.shared_frame_scale_sigma**2]
            ),
            edge_type="keyframe_shared_frame",
            robust_delta=float("inf"),
            metadata={
                "frame_id": int(link.frame_id),
                "scale_ratio": ratio,
                "support": int(link.support),
            },
        )
        graph.add_edge(edge)
        edge.translation_residual_scale = 1.0
        shared_edges += 1
    pose_factors: list[GraphFactor] = list(
        edge for edge in graph.edges
    )
    reattached = 0
    for factor in window_factors:
        source_window = window_of_node.get(int(factor.source))
        target_window = window_of_node.get(int(factor.target))
        if source_window is None or target_window is None:
            raise KeyError(
                f"Window factor {factor.edge_type} {factor.source}->{factor.target} "
                "references a node without a keyframe window"
            )
        moved = copy.copy(factor)
        moved.metadata = dict(factor.metadata)
        moved.source = keyframe_node[(source_window, 0)]
        moved.target = keyframe_node[(target_window, 0)]
        graph.add_edge(moved)
        if isinstance(moved, Sim3GraphEdge):
            moved.translation_residual_scale = float(factor.translation_residual_scale)
        pose_factors.append(moved)
        reattached += 1
    graph.fixed_node_id = None
    return KeyframeGraphBuild(
        graph=graph,
        keyframe_node=keyframe_node,
        trainable_ids=trainable,
        windows=window_specs,
        window_of_node=window_of_node,
        pose_factors=pose_factors,
        diagnostics={
            "keyframe_nodes": len(keyframe_node),
            "trainable_keyframe_nodes": len(trainable),
            "windows": len(window_specs),
            "intra_window_edges": intra_edges,
            "covariance_intra_edges": covariance_edges,
            "shared_frame_edges": shared_edges,
            "skipped_shared_links": skipped_links,
            "reattached_window_factors": reattached,
        },
    )


def project_keyframes_to_windows(
    build: KeyframeGraphBuild,
    *,
    iterations: int = 3,
) -> dict[int, torch.Tensor]:
    """Karcher-mean window Sim(3) from its keyframe nodes (trainable windows)."""

    output: dict[int, torch.Tensor] = {}
    for window_id, spec in build.windows.items():
        if not spec.trainable:
            continue
        local = spec.local_poses.detach().double()
        estimates = [
            build.graph.nodes[node].double() @ torch.linalg.inv(local[view])
            for (window, view), node in build.keyframe_node.items()
            if window == int(window_id)
        ]
        anchor = build.graph.nodes[build.keyframe_node[(int(window_id), 0)]].double()
        mean = anchor.clone()
        for _ in range(max(1, int(iterations))):
            delta = torch.stack(
                [sim3_log(estimate @ sim3_inverse(mean)) for estimate in estimates]
            ).mean(dim=0)
            mean = sim3_exp(delta) @ mean
            if float(delta.norm()) < 1.0e-12:
                break
        output[int(spec.node_id)] = canonicalize_sim3(mean.float())
    return output


# ---------------------------------------------------------------------------
# Localization and problem assembly helpers (shared by backend and tests)
# ---------------------------------------------------------------------------


def select_active_nodes(
    node_order: Sequence[int],
    active_count: int,
    factors: Iterable[GraphFactor],
    *,
    max_covisible: int,
    sequential_edge_types: Iterable[str] = (),
    fixed: Iterable[int] = (),
) -> tuple[list[int], list[int]]:
    """Return ``(trainable, fixed_boundary)`` node ids for one localized solve.

    ``trainable`` = the last ``active_count`` nodes of ``node_order`` except the
    oldest one (kept fixed as the gauge boundary, as the pose-only periodic
    step does) plus up to ``max_covisible`` older nodes linked to that window
    by non-sequential factors (covisibility / loop edges).  ``fixed`` ids are
    never trainable.
    """

    order = [int(node) for node in node_order]
    recent = order[-max(2, int(active_count)) :]
    if not recent:
        return [], []
    blocked = {int(node) for node in fixed}
    sequential = {str(value) for value in sequential_edge_types}
    recent_set = set(recent)
    position = {node: index for index, node in enumerate(order)}
    covisible: set[int] = set()
    for factor in factors:
        if str(getattr(factor, "edge_type", "")) in sequential:
            continue
        source, target = int(factor.source), int(factor.target)
        if source in recent_set and target not in recent_set:
            covisible.add(target)
        elif target in recent_set and source not in recent_set:
            covisible.add(source)
    covisible -= blocked
    ranked = sorted(covisible, key=lambda node: -position.get(node, -1))[: max(0, int(max_covisible))]
    trainable = [node for node in recent[1:] if node not in blocked]
    trainable += [node for node in ranked if node not in trainable]
    boundary = [recent[0]] + [node for node in recent[1:] if node in blocked]
    return trainable, boundary


@dataclass
class AssembledProblem:
    problem: StructureProblem
    block_slices: list[tuple[StructureTrackBlock, torch.Tensor]]  # (block, kept-track mask)


def assemble_structure_problem(
    blocks: Sequence[StructureTrackBlock],
    resolve: Any,
    trainable: Iterable[int],
) -> AssembledProblem:
    """Concatenate the track blocks that touch a trainable node.

    ``resolve(window, view, frame) -> (node_id, local_pose_4x4) | None``; an
    observation that cannot be resolved (e.g. its window left the graph) is
    dropped, and a track that loses its host observation is dropped.
    """

    trainable_set = {int(node) for node in trainable}
    obs_node: list[torch.Tensor] = []
    obs_pose: list[torch.Tensor] = []
    bearings: list[torch.Tensor] = []
    priors: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    obs_track: list[torch.Tensor] = []
    host_obs: list[torch.Tensor] = []
    depths: list[torch.Tensor] = []
    grids: list[torch.Tensor | None] = []
    localized: list[torch.Tensor] = []
    slices: list[tuple[StructureTrackBlock, torch.Tensor]] = []
    track_offset = 0
    obs_offset = 0
    cache: dict[tuple[int, int, int], Any] = {}
    for block in blocks:
        if block.num_tracks == 0:
            continue
        keys = torch.stack(
            [block.obs_window.long(), block.obs_view.long(), block.obs_frame.long()], dim=1
        ).cpu()
        unique_keys, inverse = torch.unique(keys, dim=0, return_inverse=True)
        unique_nodes = torch.full((int(unique_keys.shape[0]),), -1, dtype=torch.long)
        unique_poses = torch.eye(4, dtype=torch.float64).repeat(int(unique_keys.shape[0]), 1, 1)
        for row, key_value in enumerate(unique_keys.tolist()):
            key = (int(key_value[0]), int(key_value[1]), int(key_value[2]))
            if key not in cache:
                cache[key] = resolve(*key)
            value = cache[key]
            if value is None:
                continue
            unique_nodes[row] = int(value[0])
            unique_poses[row] = torch.as_tensor(value[1]).detach().double().cpu()
        node_tensor = unique_nodes[inverse]
        pose_tensor = unique_poses[inverse]
        valid = node_tensor >= 0
        if not bool((valid & torch.isin(node_tensor, torch.tensor(sorted(trainable_set), dtype=torch.long))).any()):
            continue
        track_keep = valid[block.track_host_obs].clone()
        obs_keep = valid & track_keep[block.obs_track]
        # A track needs at least one non-host observation.
        counts = torch.zeros(block.num_tracks, dtype=torch.long)
        counts.index_add_(0, block.obs_track[obs_keep], torch.ones(int(obs_keep.sum()), dtype=torch.long))
        track_keep &= counts >= 2
        obs_keep &= track_keep[block.obs_track]
        if not bool(track_keep.any()):
            continue
        track_index = torch.full((block.num_tracks,), -1, dtype=torch.long)
        track_index[track_keep] = torch.arange(int(track_keep.sum())) + track_offset
        obs_index = torch.full((block.num_observations,), -1, dtype=torch.long)
        obs_index[obs_keep] = torch.arange(int(obs_keep.sum())) + obs_offset
        keep_rows = torch.nonzero(obs_keep, as_tuple=False).flatten()
        obs_node.append(node_tensor[keep_rows])
        obs_pose.append(pose_tensor[keep_rows])
        bearings.append(block.obs_bearing[obs_keep].detach().double().cpu())
        priors.append(block.obs_prior_depth[obs_keep].detach().double().cpu())
        weights.append(block.obs_weight[obs_keep].detach().double().cpu())
        obs_track.append(track_index[block.obs_track[obs_keep]])
        host_obs.append(obs_index[block.track_host_obs[track_keep]])
        depths.append(block.log_inv_depth[track_keep].detach().double().cpu())
        grids.append(
            None if block.obs_grid_hw is None else block.obs_grid_hw[obs_keep].detach().double().cpu()
        )
        localized.append(
            torch.ones(int(obs_keep.sum()), dtype=torch.bool)
            if block.obs_localized is None
            else block.obs_localized[obs_keep].detach().bool().cpu()
        )
        slices.append((block, track_keep))
        track_offset += int(track_keep.sum())
        obs_offset += int(obs_keep.sum())
    if not slices:
        return AssembledProblem(StructureProblem.empty(), [])
    all_nodes = torch.cat(obs_node)
    unique_node_ids, node_inverse = torch.unique(all_nodes, return_inverse=True)
    return AssembledProblem(
        StructureProblem(
            node_ids=[int(node) for node in unique_node_ids.tolist()],
            obs_node=node_inverse,
            obs_local_pose=torch.cat(obs_pose),
            obs_bearing=torch.cat(bearings),
            obs_prior_depth=torch.cat(priors),
            obs_weight=torch.cat(weights),
            obs_track=torch.cat(obs_track),
            track_host_obs=torch.cat(host_obs),
            log_inv_depth=torch.cat(depths),
            obs_grid_hw=None if any(grid is None for grid in grids) else torch.cat(grids),
            obs_localized=torch.cat(localized),
        ),
        slices,
    )


def write_back_depths(assembled: AssembledProblem, log_inv_depth: torch.Tensor) -> None:
    offset = 0
    for block, keep in assembled.block_slices:
        count = int(keep.sum())
        updated = block.log_inv_depth.clone()
        updated[keep] = log_inv_depth[offset : offset + count].to(updated)
        block.log_inv_depth = updated
        offset += count
