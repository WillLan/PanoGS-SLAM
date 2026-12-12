"""Track-based spherical bundle adjustment v2 (upgrade plan P3).

Config-gated by ``SphericalSelfiRuntime.local_ba.solver: track_ba_v2``; the
default ``legacy`` solver (:class:`BlockSparseSphericalBA`) is untouched.

Variables (frame 0 is the gauge owner):

* ``T_i``  SE(3) camera-to-world pose of frame ``i >= 1`` with a right
  perturbation ``T_i Exp(xi_i)``, ``xi = [rho, omega]``;
* ``s_i``  per-frame log-scale of the prior depth of frame ``i >= 1``
  (``s_0 = 0`` fixes the metric scale to frame 0's prior depth);
* ``u_m = log(rho_m)``  log inverse depth of track ``m`` along the bearing of
  its reference keypoint (the observation in the lowest window frame).

Residuals:

* main residual, every non-reference observation ``k`` of track ``m`` in
  frame ``j``::

      P_j   = R_j^T (R_r exp(-u_m) b_ref + t_r - t_j)
      r_k   = Log_{b*_k}(P_j / |P_j|)  in R^2     (S^2 tangent residual)

  whitened by ``bearing_sigma_deg`` and robustified with an annealed
  Cauchy (or Huber) kernel.  ``residual_mode: erp_pixel`` (seam-wrapped) and
  ``erp_pixel_nowrap`` (OpenVSLAM-style, no seam handling) are ablations only;
* depth prior, per observation (``observations: all``) or only for the
  reference observation (``observations: reference``)::

      r_d = (log |P_j| - s_j - log d_prior_k) / sigma_k

  for the reference observation ``log |P_r| = -u_m``.  ``sigma_k`` comes
  from a per-pixel log-depth uncertainty when provided, else a constant;
* weak Gaussian prior on ``s_i`` and an optional weak prior on the
  feed-forward poses (always-on weight and a stronger weight for degenerate
  windows with few tracks).

The normal equations are solved with LM.  The per-track variables form a
diagonal block that is eliminated with a Schur complement; the reduced camera
system (6 + 1 per free frame) is solved densely.  All Jacobians are analytic.
The marginal covariance of the camera variables is the inverse of the
undamped reduced system at the solution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from frontend.pano_droid.spherical_ba import skew
from frontend.pano_droid.spherical_camera import tangent_basis
from geometry.bearing_noise import (
    BEARING_NOISE_DEFAULTS,
    bearing_noise_model_from_config,
    studentized_variance_factor,
    tangent_sqrt_information,
)
from models.spherical_selfi_stage3_ba import (
    BA_RESIDUAL_MODES,
    ERP_RESIDUAL_MODES,
    Stage3BAOutput,
    _erp_residual_and_jacobian,
    _mad_threshold,
    _right_pose_prior_residual_and_jacobian,
    _se3_exp_out_of_place,
    _spherical_log_residual_and_jacobian,
)


LOCAL_BA_SOLVERS = ("legacy", "track_ba_v2")

TRACK_BA_V2_DEFAULTS: dict[str, Any] = {
    "tracks": {
        # false: every undirected SphereGlue match is its own two-view track
        # (pairwise ablation); true: union-find multi-view tracks.
        "merge": True,
        "confidence": "mean",  # mean | min | max of the track's match scores
        "min_score": 0.0,
        "min_length": 2,
        "conflict_policy": "greedy",  # greedy | reject (drop inconsistent components)
    },
    "variables": {
        "frame_scale": True,  # per-frame log-scale s_i (frame 0 gauge)
        "track_depth": True,  # per-track inverse depth (false: depth = exp(s) * prior)
        # Refine the reference ray too (2 extra DOF per track, still a 3x3
        # Schur block); the reference observation then gets an S^2 residual.
        # false: reference keypoint bearing is held exactly fixed.
        "track_bearing": True,
    },
    "bearing_sigma_deg": 0.3,
    # adaptive: after stage 1, re-estimate the bearing noise from the median
    # residual (Rayleigh: median = 1.1774 sigma) and use it for whitening and
    # for the stage-2 robust width (max(robust.end_deg, ratio * sigma)).
    "bearing_sigma_mode": "adaptive",
    "bearing_sigma_min_deg": 0.02,
    "adaptive_width_ratio": 2.5,
    # Observation noise model (geometry/bearing_noise.py).  "isotropic" keeps
    # the bearing_sigma_deg / bearing_sigma_mode behaviour above unchanged.
    # "detection_domain" whitens every S^2 residual with the covariance of
    # isotropic pixel noise on the keypoint detection grid; robust widths and
    # outlier gates are then in sigma units (robust.*_sigma,
    # outlier_rejection.*_sigma) and bearing_sigma_mode=adaptive re-estimates a
    # variance factor instead of an angular sigma.
    "bearing_noise": dict(BEARING_NOISE_DEFAULTS),
    "residual_mode": "s2_tangent",
    "depth_prior": {
        "weight": 1.0,
        "sigma": 0.1,  # log-depth std when no per-pixel uncertainty is given
        "min_sigma": 0.02,
        "observations": "all",  # all | reference
        "robust_k": 3.0,  # Cauchy width in sigma units; <= 0 means quadratic
        "uncertainty_attribute": None,  # optional observation attribute (log-depth std map)
    },
    "scale_prior_sigma": 0.5,
    "robust": {
        "kernel": "cauchy",  # cauchy | huber | none
        "start_deg": 1.0,
        "end_deg": 0.3,
        "anneal_iterations": 4,
        # detection_domain only: Cauchy/Huber widths in whitened sigma units.
        "start_sigma": 3.0,
        "end_sigma": 2.0,
    },
    "solver": {
        "max_iterations": 20,
        "relative_cost_tolerance": 1.0e-5,
        "damping": 1.0e-4,
        "damping_min": 1.0e-10,
        "damping_max": 1.0e8,
        "lm_max_trials": 8,
        "lm_acceptance_eta": 1.0e-6,
        "diagonal_floor": 1.0e-9,
        "dtype": "float64",
    },
    "outlier_rejection": {
        "enabled": True,
        "mad_scale": 3.0,
        "min_deg": 0.5,
        "max_deg": 3.0,
        # detection_domain only: MAD gate bounds on whitened residual norms.
        "min_sigma": 2.5,
        "max_sigma": 6.0,
        "depth_max_sigma": 4.0,
        "min_inlier_ratio": 0.3,
        "second_stage_iterations": 10,
    },
    "pose_prior": {
        "weight": 0.0,
        "degenerate_weight": 1.0,
        "degenerate_min_tracks": 64,
        "rotation_sigma_deg": 1.0,
        "translation_sigma_ratio": 0.05,  # x median prior depth
    },
    "min_tracks": 16,
    "max_pose_update_deg": 30.0,
    "max_translation_update": 1.0,
    "max_log_scale": 0.7,
    "residual_worse_tolerance": 1.05,
    "apply_depth_scale": True,
    "min_depth": 0.05,
    "max_depth": 20.0,
    "covariance": True,
    # P5b: publish the window's multi-view tracks (bearings, inlier masks) in
    # the packet metadata ``local_ba_v2_tracks`` for the global structure BA.
    # Pure output; the local BA itself is unaffected.
    "publish_tracks": False,
}


def merge_track_ba_v2_config(
    overrides: Mapping[str, Any] | None,
    *,
    legacy_local_ba: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deep-merge user overrides into :data:`TRACK_BA_V2_DEFAULTS`.

    Trust-region and depth limits are inherited from the legacy ``local_ba``
    block unless ``track_ba_v2`` overrides them, so both solvers share one
    published-pose safety envelope.
    """

    def merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
        output = dict(base)
        for key, value in update.items():
            if key not in output:
                raise ValueError(f"Unknown track_ba_v2 config key: {key!r}")
            if isinstance(output[key], dict):
                if not isinstance(value, Mapping):
                    raise ValueError(f"track_ba_v2.{key} must be a mapping")
                output[key] = merge(output[key], value)
            else:
                output[key] = value
        return output

    config = merge(
        {key: (dict(value) if isinstance(value, dict) else value) for key, value in TRACK_BA_V2_DEFAULTS.items()},
        {},
    )
    legacy = dict(legacy_local_ba or {})
    for key in ("max_pose_update_deg", "max_translation_update", "min_depth", "max_depth"):
        if key in legacy:
            config[key] = legacy[key]
    return merge(config, dict(overrides or {}))


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------


@dataclass
class SphericalTrackSet:
    """Multi-view tracks of one window.

    Every track has exactly one reference observation (``obs_is_reference``).
    ``obs_prior_depth`` is NaN where no valid prior depth exists; the
    observation then only contributes its bearing.
    """

    num_views: int
    ref_frame: torch.Tensor  # T long
    ref_bearing: torch.Tensor  # T,3
    track_confidence: torch.Tensor  # T
    obs_track: torch.Tensor  # O long
    obs_frame: torch.Tensor  # O long
    obs_bearing: torch.Tensor  # O,3
    obs_is_reference: torch.Tensor  # O bool
    obs_prior_depth: torch.Tensor  # O
    obs_prior_sigma: torch.Tensor | None = None  # O log-depth std, optional
    obs_keypoint: torch.Tensor | None = None  # O long index into the frame's keypoints
    # O,2 (H, W) of the grid each observation was localized on (detection
    # image); required by the detection_domain bearing noise model.
    obs_grid_hw: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_tracks(self) -> int:
        return int(self.ref_frame.shape[0])

    @property
    def num_observations(self) -> int:
        return int(self.obs_track.shape[0])

    def select(self, track_keep: torch.Tensor, obs_keep: torch.Tensor | None = None) -> "SphericalTrackSet":
        """Keep a subset of tracks (and optionally observations); re-index."""

        track_keep = track_keep.to(device=self.ref_frame.device, dtype=torch.bool)
        keep_obs = track_keep[self.obs_track]
        if obs_keep is not None:
            keep_obs = keep_obs & obs_keep.to(device=keep_obs.device, dtype=torch.bool)
        # A track without its reference observation is meaningless.
        has_reference = torch.zeros_like(track_keep)
        has_reference[self.obs_track[keep_obs & self.obs_is_reference]] = True
        track_keep = track_keep & has_reference
        keep_obs = keep_obs & track_keep[self.obs_track]
        new_index = torch.cumsum(track_keep.long(), dim=0) - 1
        return SphericalTrackSet(
            num_views=self.num_views,
            ref_frame=self.ref_frame[track_keep],
            ref_bearing=self.ref_bearing[track_keep],
            track_confidence=self.track_confidence[track_keep],
            obs_track=new_index[self.obs_track[keep_obs]],
            obs_frame=self.obs_frame[keep_obs],
            obs_bearing=self.obs_bearing[keep_obs],
            obs_is_reference=self.obs_is_reference[keep_obs],
            obs_prior_depth=self.obs_prior_depth[keep_obs],
            obs_prior_sigma=None if self.obs_prior_sigma is None else self.obs_prior_sigma[keep_obs],
            obs_keypoint=None if self.obs_keypoint is None else self.obs_keypoint[keep_obs],
            obs_grid_hw=None if self.obs_grid_hw is None else self.obs_grid_hw[keep_obs],
            metadata=dict(self.metadata),
        )


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(int(size)))

    def find(self, value: int) -> int:
        parent = self.parent
        root = value
        while parent[root] != root:
            root = parent[root]
        while parent[value] != root:
            parent[value], value = root, parent[value]
        return root

    def union(self, first: int, second: int) -> None:
        a, b = self.find(first), self.find(second)
        if a != b:
            if a < b:
                self.parent[b] = a
            else:
                self.parent[a] = b


def build_tracks_from_pairwise_matches(
    keypoint_bearings: Sequence[torch.Tensor],
    keypoint_prior_depth: Sequence[torch.Tensor],
    pair_matches: Sequence[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    keypoint_prior_sigma: Sequence[torch.Tensor] | None = None,
    keypoint_grid_hw: Sequence[Sequence[int]] | None = None,
    merge: bool = True,
    confidence_mode: str = "mean",
    min_score: float = 0.0,
    min_length: int = 2,
    conflict_policy: str = "greedy",
) -> SphericalTrackSet:
    """Merge undirected pairwise matches into multi-view tracks.

    ``pair_matches`` entries are ``(view_a, view_b, index_a, index_b, score)``.
    With ``merge=True`` the matches are joined with union-find; a component
    that contains two keypoints of the same frame is inconsistent and dropped
    as a whole.  Track confidence aggregates the scores of the component's
    matches (``mean``/``min``/``max``).  The reference observation is the one
    in the lowest window frame that has a valid prior depth.

    ``conflict_policy='reject'`` runs plain union-find and drops every
    component that contains two keypoints of one frame.  ``'greedy'`` merges
    matches in descending score order and skips any union that would create
    such a conflict, so one wrong match no longer discards two good tracks.
    Either way, no emitted track has two keypoints in the same frame.

    ``keypoint_grid_hw`` optionally gives, per view, the ``(H, W)`` of the
    image the keypoints were detected in; it is stored per observation for
    the detection-domain bearing noise model.
    """

    conflict_policy = str(conflict_policy).lower()
    if conflict_policy not in {"greedy", "reject"}:
        raise ValueError("tracks.conflict_policy must be 'greedy' or 'reject'")

    views = len(keypoint_bearings)
    if len(keypoint_prior_depth) != views:
        raise ValueError("keypoint_prior_depth must have one entry per view")
    if keypoint_prior_sigma is not None and len(keypoint_prior_sigma) != views:
        raise ValueError("keypoint_prior_sigma must have one entry per view")
    if keypoint_grid_hw is not None:
        if len(keypoint_grid_hw) != views:
            raise ValueError("keypoint_grid_hw must have one (H, W) entry per view")
        grid_rows = [(int(value[0]), int(value[1])) for value in keypoint_grid_hw]
        if any(h <= 0 or w <= 0 for h, w in grid_rows):
            raise ValueError("keypoint_grid_hw entries must be positive")
    mode = str(confidence_mode).lower()
    if mode not in {"mean", "min", "max"}:
        raise ValueError("tracks.confidence must be 'mean', 'min', or 'max'")
    device = keypoint_bearings[0].device if views else torch.device("cpu")
    counts = [int(value.shape[0]) for value in keypoint_bearings]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    node_frame = np.concatenate(
        [np.full(count, view, dtype=np.int64) for view, count in enumerate(counts)]
    ) if views else np.zeros(0, dtype=np.int64)
    node_local = np.concatenate([np.arange(count, dtype=np.int64) for count in counts]) if views else np.zeros(0, dtype=np.int64)
    bearings = torch.cat([value.detach().float().reshape(-1, 3) for value in keypoint_bearings], dim=0).to(device)
    prior = torch.cat([value.detach().float().reshape(-1) for value in keypoint_prior_depth], dim=0).to(device)
    sigma = (
        None
        if keypoint_prior_sigma is None
        else torch.cat([value.detach().float().reshape(-1) for value in keypoint_prior_sigma], dim=0).to(device)
    )

    edge_a: list[np.ndarray] = []
    edge_b: list[np.ndarray] = []
    edge_score: list[np.ndarray] = []
    for view_a, view_b, index_a, index_b, score in pair_matches:
        if int(view_a) == int(view_b):
            raise ValueError("pair_matches must connect two different views")
        index_a_np = index_a.detach().long().cpu().numpy()
        index_b_np = index_b.detach().long().cpu().numpy()
        score_np = score.detach().float().cpu().numpy()
        keep = np.isfinite(score_np) & (score_np >= float(min_score))
        edge_a.append(offsets[int(view_a)] + index_a_np[keep])
        edge_b.append(offsets[int(view_b)] + index_b_np[keep])
        edge_score.append(score_np[keep])
    a = np.concatenate(edge_a) if edge_a else np.zeros(0, dtype=np.int64)
    b = np.concatenate(edge_b) if edge_b else np.zeros(0, dtype=np.int64)
    scores = np.concatenate(edge_score).astype(np.float64) if edge_score else np.zeros(0)
    total_nodes = int(offsets[-1])
    prior_np = prior.detach().cpu().numpy()
    prior_ok = np.isfinite(prior_np) & (prior_np > 0.0)

    diagnostics: dict[str, Any] = {
        "input_matches": int(a.shape[0]),
        "merge": bool(merge),
    }
    track_nodes: list[np.ndarray] = []
    track_scores: list[float] = []

    def aggregate(values: np.ndarray) -> float:
        if mode == "min":
            return float(values.min())
        if mode == "max":
            return float(values.max())
        return float(values.mean())

    rejected_inconsistent = 0
    rejected_short = 0
    rejected_no_prior = 0
    skipped_conflicts = 0
    if merge and a.shape[0]:
        finder = _UnionFind(total_nodes)
        if conflict_policy == "greedy":
            # Kruskal-style: strongest matches first; a union that would put
            # two keypoints of one frame into a track is skipped.
            frame_mask = [1 << int(value) for value in node_frame.tolist()]
            used = np.zeros(a.shape[0], dtype=bool)
            for edge in np.argsort(-scores, kind="stable").tolist():
                root_a, root_b = finder.find(int(a[edge])), finder.find(int(b[edge]))
                if root_a == root_b:
                    used[edge] = True
                    continue
                if frame_mask[root_a] & frame_mask[root_b]:
                    skipped_conflicts += 1
                    continue
                finder.union(root_a, root_b)
                merged = finder.find(root_a)
                frame_mask[merged] = frame_mask[root_a] | frame_mask[root_b]
                used[edge] = True
            a, b, scores = a[used], b[used], scores[used]
        else:
            for first, second in zip(a.tolist(), b.tolist()):
                finder.union(first, second)
        roots = np.fromiter((finder.find(index) for index in range(total_nodes)), dtype=np.int64, count=total_nodes)
        participating = np.zeros(total_nodes, dtype=bool)
        participating[a] = True
        participating[b] = True
        nodes = np.nonzero(participating)[0]
        unique_roots, component = np.unique(roots[nodes], return_inverse=True)
        component_count = int(unique_roots.shape[0])
        size = np.bincount(component, minlength=component_count)
        frame_key = component * max(1, views) + node_frame[nodes]
        unique_keys, key_counts = np.unique(frame_key, return_counts=True)
        duplicate_component = np.zeros(component_count, dtype=bool)
        duplicate_component[(unique_keys[key_counts > 1] // max(1, views))] = True
        root_to_component = {int(root): index for index, root in enumerate(unique_roots.tolist())}
        edge_component = np.array([root_to_component[int(roots[value])] for value in a.tolist()], dtype=np.int64)
        order = np.argsort(component, kind="stable")
        split = np.cumsum(size)[:-1]
        grouped_nodes = np.split(nodes[order], split)
        edge_order = np.argsort(edge_component, kind="stable")
        edge_split = np.cumsum(np.bincount(edge_component, minlength=component_count))[:-1]
        grouped_scores = np.split(scores[edge_order], edge_split)
        for index in range(component_count):
            if duplicate_component[index]:
                rejected_inconsistent += 1
                continue
            if int(size[index]) < max(2, int(min_length)):
                rejected_short += 1
                continue
            track_nodes.append(grouped_nodes[index])
            track_scores.append(aggregate(grouped_scores[index]))
    else:
        for first, second, score in zip(a.tolist(), b.tolist(), scores.tolist()):
            if max(2, int(min_length)) > 2:
                rejected_short += 1
                continue
            track_nodes.append(np.array([first, second], dtype=np.int64))
            track_scores.append(float(score))

    ref_frame: list[int] = []
    ref_node: list[int] = []
    confidence: list[float] = []
    obs_track: list[np.ndarray] = []
    obs_node: list[np.ndarray] = []
    obs_reference: list[np.ndarray] = []
    for nodes_value, score in zip(track_nodes, track_scores):
        order = np.argsort(node_frame[nodes_value], kind="stable")
        nodes_sorted = nodes_value[order]
        with_prior = nodes_sorted[prior_ok[nodes_sorted]]
        if with_prior.shape[0] == 0:
            rejected_no_prior += 1
            continue
        reference = int(with_prior[0])
        track_index = len(ref_frame)
        ref_frame.append(int(node_frame[reference]))
        ref_node.append(reference)
        confidence.append(score)
        obs_track.append(np.full(nodes_sorted.shape[0], track_index, dtype=np.int64))
        obs_node.append(nodes_sorted)
        obs_reference.append(nodes_sorted == reference)

    diagnostics.update(
        {
            "num_tracks": len(ref_frame),
            "rejected_inconsistent": int(rejected_inconsistent),
            "rejected_short": int(rejected_short),
            "rejected_no_prior": int(rejected_no_prior),
            "skipped_conflicting_matches": int(skipped_conflicts),
            "conflict_policy": conflict_policy,
        }
    )
    obs_node_np = np.concatenate(obs_node) if obs_node else np.zeros(0, dtype=np.int64)
    obs_node_t = torch.as_tensor(obs_node_np, device=device, dtype=torch.long)
    obs_track_t = torch.as_tensor(
        np.concatenate(obs_track) if obs_track else np.zeros(0, dtype=np.int64),
        device=device,
        dtype=torch.long,
    )
    lengths = np.bincount(obs_track_t.cpu().numpy(), minlength=len(ref_frame)) if ref_frame else np.zeros(0, dtype=np.int64)
    diagnostics["track_length_histogram"] = {
        str(length): int((lengths == length).sum()) for length in sorted(set(lengths.tolist()))
    }
    ref_node_t = torch.as_tensor(ref_node, device=device, dtype=torch.long)
    obs_prior = prior[obs_node_t].clone()
    obs_prior[~torch.as_tensor(prior_ok, device=device)[obs_node_t]] = float("nan")
    return SphericalTrackSet(
        num_views=views,
        ref_frame=torch.as_tensor(ref_frame, device=device, dtype=torch.long),
        ref_bearing=F.normalize(bearings[ref_node_t], dim=-1) if ref_node else bearings.new_zeros(0, 3),
        track_confidence=torch.as_tensor(confidence, device=device, dtype=torch.float32),
        obs_track=obs_track_t,
        obs_frame=torch.as_tensor(node_frame[obs_node_np], device=device, dtype=torch.long),
        obs_bearing=F.normalize(bearings[obs_node_t], dim=-1) if obs_node_np.shape[0] else bearings.new_zeros(0, 3),
        obs_is_reference=torch.as_tensor(
            np.concatenate(obs_reference) if obs_reference else np.zeros(0, dtype=bool),
            device=device,
            dtype=torch.bool,
        ),
        obs_prior_depth=obs_prior,
        obs_prior_sigma=None if sigma is None else sigma[obs_node_t],
        obs_keypoint=torch.as_tensor(node_local[obs_node_np], device=device, dtype=torch.long),
        obs_grid_hw=(
            None
            if keypoint_grid_hw is None
            else torch.as_tensor(grid_rows, device=device, dtype=torch.float32)[
                torch.as_tensor(node_frame[obs_node_np], device=device, dtype=torch.long)
            ].reshape(-1, 2)
        ),
        metadata=diagnostics,
    )


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@dataclass
class TrackBAResult:
    poses_c2w: torch.Tensor  # S,4,4
    log_scale: torch.Tensor  # S
    track_log_inv_depth: torch.Tensor  # T
    track_inlier: torch.Tensor  # T bool
    obs_inlier: torch.Tensor  # O bool
    accepted: bool
    initial_median_residual_deg: float
    final_median_residual_deg: float
    camera_covariance: torch.Tensor | None
    relative_pose_covariance: dict[str, torch.Tensor]
    diagnostics: dict[str, Any]


@dataclass
class _State:
    poses: torch.Tensor  # S,4,4
    log_scale: torch.Tensor  # S
    u: torch.Tensor  # T log inverse depth
    direction: torch.Tensor  # T,3 reference ray direction


@dataclass
class _Terms:
    cost: torch.Tensor
    bearing_angle: torch.Tensor  # O (0 for reference / inactive)
    depth_z: torch.Tensor  # O whitened depth residual
    # O whitened bearing residual norm (sigma units); detection_domain only.
    bearing_whitened: torch.Tensor | None = None
    # O geodesic angle between observed and predicted bearing (radians), for
    # every observation regardless of the residual mode (diagnostics).
    bearing_geodesic: torch.Tensor | None = None
    # Linearized per-row point Jacobians (O,3,P) and IRLS row weights (O,3);
    # used only for residual redundancy (leverage) estimates.
    point_jacobian: torch.Tensor | None = None
    row_weight: torch.Tensor | None = None
    hcc: torch.Tensor | None = None
    hcp: torch.Tensor | None = None
    hpp: torch.Tensor | None = None
    gc: torch.Tensor | None = None
    gp: torch.Tensor | None = None


def _latitude_band_residuals(
    bearing: torch.Tensor,
    geodesic: torch.Tensor | None,
    inlier: torch.Tensor,
    observed: torch.Tensor,
) -> dict[str, dict[str, float]]:
    """Final geodesic residual (deg) and inlier ratio per |latitude| band.

    Latitude follows the ERP convention of this module (``y`` is the
    north-south axis, see ``_erp_residual_and_jacobian``).
    """

    if geodesic is None:
        return {}
    latitude = torch.rad2deg(torch.asin(bearing[:, 1].abs().clamp(max=1.0)))
    bands: dict[str, dict[str, float]] = {}
    for low, high in ((0.0, 30.0), (30.0, 60.0), (60.0, 90.01)):
        mask = observed & (latitude >= low) & (latitude < high)
        count = int(mask.sum())
        values = torch.rad2deg(geodesic[mask & inlier])
        bands[f"{int(low)}-{int(min(high, 90))}"] = {
            "observations": float(count),
            "inlier_ratio": float((mask & inlier).sum()) / max(1, count),
            "median_inlier_residual_deg": float(values.median()) if int(values.numel()) else float("nan"),
        }
    return bands


def _se3_adjoint(transform: torch.Tensor) -> torch.Tensor:
    """Adjoint for the ``[rho, omega]`` tangent ordering."""

    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3]
    output = transform.new_zeros((*transform.shape[:-2], 6, 6))
    output[..., :3, :3] = rotation
    output[..., :3, 3:] = skew(translation) @ rotation
    output[..., 3:, 3:] = rotation
    return output


def _rotation_angle_deg(rotation: torch.Tensor) -> torch.Tensor:
    cosine = (rotation.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
    return torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))


class SphericalTrackBA:
    """LM solver for poses + per-frame log-scales + per-track inverse depths."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = merge_track_ba_v2_config(config)
        self.config = cfg
        tracks = cfg["tracks"]
        self.merge_tracks = bool(tracks["merge"])
        self.track_confidence_mode = str(tracks["confidence"]).lower()
        self.track_min_score = float(tracks["min_score"])
        self.track_min_length = int(tracks["min_length"])
        self.track_conflict_policy = str(tracks["conflict_policy"]).lower()
        variables = cfg["variables"]
        self.frame_scale = bool(variables["frame_scale"])
        self.track_depth = bool(variables["track_depth"])
        self.track_bearing = bool(variables["track_bearing"])
        self.bearing_sigma = math.radians(float(cfg["bearing_sigma_deg"]))
        if self.bearing_sigma <= 0.0:
            raise ValueError("track_ba_v2.bearing_sigma_deg must be positive")
        self.bearing_sigma_mode = str(cfg["bearing_sigma_mode"]).lower()
        if self.bearing_sigma_mode not in {"fixed", "adaptive"}:
            raise ValueError("track_ba_v2.bearing_sigma_mode must be 'fixed' or 'adaptive'")
        self.bearing_sigma_min = math.radians(float(cfg["bearing_sigma_min_deg"]))
        self.adaptive_width_ratio = float(cfg["adaptive_width_ratio"])
        self.residual_mode = str(cfg["residual_mode"]).strip().lower()
        if self.residual_mode not in BA_RESIDUAL_MODES:
            raise ValueError(f"track_ba_v2.residual_mode must be one of {BA_RESIDUAL_MODES}")
        self.bearing_noise = bearing_noise_model_from_config(cfg["bearing_noise"])
        self.whitened = self.bearing_noise.enabled
        if self.whitened and self.residual_mode != "s2_tangent":
            raise ValueError(
                "track_ba_v2.bearing_noise.mode='detection_domain' whitens the S^2 tangent "
                "residual; the erp_pixel ablation is defined only for the isotropic model"
            )
        depth_prior = cfg["depth_prior"]
        self.depth_prior_weight = max(0.0, float(depth_prior["weight"]))
        self.depth_prior_sigma = float(depth_prior["sigma"])
        self.depth_prior_min_sigma = float(depth_prior["min_sigma"])
        if self.depth_prior_sigma <= 0.0 or self.depth_prior_min_sigma <= 0.0:
            raise ValueError("track_ba_v2.depth_prior sigmas must be positive")
        self.depth_prior_observations = str(depth_prior["observations"]).lower()
        if self.depth_prior_observations not in {"all", "reference"}:
            raise ValueError("track_ba_v2.depth_prior.observations must be 'all' or 'reference'")
        self.depth_prior_robust_k = float(depth_prior["robust_k"])
        self.scale_prior_sigma = float(cfg["scale_prior_sigma"])
        robust = cfg["robust"]
        self.kernel = str(robust["kernel"]).lower()
        if self.kernel not in {"cauchy", "huber", "none"}:
            raise ValueError("track_ba_v2.robust.kernel must be 'cauchy', 'huber', or 'none'")
        self.robust_start = math.radians(float(robust["start_deg"]))
        self.robust_end = math.radians(float(robust["end_deg"]))
        if self.robust_start <= 0.0 or self.robust_end <= 0.0:
            raise ValueError("track_ba_v2.robust widths must be positive")
        self.anneal_iterations = max(0, int(robust["anneal_iterations"]))
        self.robust_start_sigma = float(robust["start_sigma"])
        self.robust_end_sigma = float(robust["end_sigma"])
        if self.robust_start_sigma <= 0.0 or self.robust_end_sigma <= 0.0:
            raise ValueError("track_ba_v2.robust sigma widths must be positive")
        solver = cfg["solver"]
        self.max_iterations = max(0, int(solver["max_iterations"]))
        self.relative_cost_tolerance = max(0.0, float(solver["relative_cost_tolerance"]))
        self.damping = float(solver["damping"])
        self.damping_min = float(solver["damping_min"])
        self.damping_max = float(solver["damping_max"])
        self.lm_max_trials = max(1, int(solver["lm_max_trials"]))
        self.lm_eta = float(solver["lm_acceptance_eta"])
        self.diagonal_floor = float(solver["diagonal_floor"])
        dtype_name = str(solver["dtype"]).lower()
        if dtype_name not in {"float32", "float64"}:
            raise ValueError("track_ba_v2.solver.dtype must be 'float32' or 'float64'")
        self.dtype = torch.float64 if dtype_name == "float64" else torch.float32
        outlier = cfg["outlier_rejection"]
        self.outlier_enabled = bool(outlier["enabled"])
        self.outlier_mad_scale = float(outlier["mad_scale"])
        self.outlier_min_deg = float(outlier["min_deg"])
        self.outlier_max_deg = float(outlier["max_deg"])
        self.outlier_min_sigma = float(outlier["min_sigma"])
        self.outlier_max_sigma = float(outlier["max_sigma"])
        self.outlier_depth_max_sigma = float(outlier["depth_max_sigma"])
        self.outlier_min_inlier_ratio = float(outlier["min_inlier_ratio"])
        self.second_stage_iterations = max(0, int(outlier["second_stage_iterations"]))
        pose_prior = cfg["pose_prior"]
        self.pose_prior_weight = max(0.0, float(pose_prior["weight"]))
        self.degenerate_pose_prior_weight = max(0.0, float(pose_prior["degenerate_weight"]))
        self.degenerate_min_tracks = max(0, int(pose_prior["degenerate_min_tracks"]))
        self.pose_prior_rotation_sigma = math.radians(float(pose_prior["rotation_sigma_deg"]))
        self.pose_prior_translation_ratio = float(pose_prior["translation_sigma_ratio"])
        self.min_tracks = max(1, int(cfg["min_tracks"]))
        self.max_pose_update = math.radians(float(cfg["max_pose_update_deg"]))
        self.max_translation_update = float(cfg["max_translation_update"])
        self.max_log_scale = float(cfg["max_log_scale"])
        self.residual_worse_tolerance = float(cfg["residual_worse_tolerance"])
        self.apply_depth_scale = bool(cfg["apply_depth_scale"])
        self.min_depth = float(cfg["min_depth"])
        self.max_depth = float(cfg["max_depth"])
        self.compute_covariance = bool(cfg["covariance"])

    # -- track construction helpers -------------------------------------------------

    def build_tracks(
        self,
        keypoint_bearings: Sequence[torch.Tensor],
        keypoint_prior_depth: Sequence[torch.Tensor],
        pair_matches: Sequence[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        keypoint_prior_sigma: Sequence[torch.Tensor] | None = None,
        keypoint_grid_hw: Sequence[Sequence[int]] | None = None,
    ) -> SphericalTrackSet:
        return build_tracks_from_pairwise_matches(
            keypoint_bearings,
            keypoint_prior_depth,
            pair_matches,
            keypoint_prior_sigma=keypoint_prior_sigma,
            keypoint_grid_hw=keypoint_grid_hw,
            merge=self.merge_tracks,
            confidence_mode=self.track_confidence_mode,
            min_score=self.track_min_score,
            min_length=self.track_min_length,
            conflict_policy=self.track_conflict_policy,
        )

    # -- layout ---------------------------------------------------------------------

    def _layout(self, views: int) -> tuple[int, int, int]:
        pose_dim = 6 * max(0, views - 1)
        scale_dim = max(0, views - 1) if self.frame_scale else 0
        return pose_dim, scale_dim, pose_dim + scale_dim

    def _robust_bearing(
        self, angle: torch.Tensor, width: float, sigma: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cost in sigma^2 units, IRLS weight) for unit base weight."""

        inv_var = 1.0 / (sigma**2)
        if self.kernel == "cauchy":
            ratio = angle.square() / (width**2)
            cost = 0.5 * (width**2) * torch.log1p(ratio)
            weight = 1.0 / (1.0 + ratio)
        elif self.kernel == "huber":
            inside = angle <= width
            cost = torch.where(inside, 0.5 * angle.square(), width * angle - 0.5 * width**2)
            weight = torch.where(inside, torch.ones_like(angle), width / angle.clamp_min(1.0e-15))
        else:
            cost = 0.5 * angle.square()
            weight = torch.ones_like(angle)
        return cost * inv_var, weight * inv_var

    def _robust_depth(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.depth_prior_robust_k
        if k > 0.0:
            ratio = z.square() / (k * k)
            return 0.5 * k * k * torch.log1p(ratio), 1.0 / (1.0 + ratio)
        return 0.5 * z.square(), torch.ones_like(z)

    # -- residual evaluation ----------------------------------------------------------

    @property
    def point_dim(self) -> int:
        """Per-track variables: [u] if track_depth, then [a1, a2] if track_bearing."""

        return (1 if self.track_depth else 0) + (2 if self.track_bearing else 0)

    def _terms(
        self,
        problem: dict[str, Any],
        state: _State,
        *,
        width: float,
        bearing_active: torch.Tensor,
        depth_active: torch.Tensor,
        pose_prior_weight: float,
        initial_poses: torch.Tensor,
        linearize: bool,
    ) -> _Terms:
        poses, log_scale, u, direction = state.poses, state.log_scale, state.u, state.direction
        views = int(poses.shape[0])
        dtype, device = poses.dtype, poses.device
        track = problem["obs_track"]
        frame = problem["obs_frame"]
        is_ref = problem["obs_is_reference"]
        ref = problem["ref_frame"][track]
        conf = problem["track_confidence"][track]
        log_prior = problem["obs_log_prior"]
        sigma = problem["obs_sigma"]
        count = int(track.shape[0])

        if self.track_depth:
            u_obs = u[track]
        else:
            u_obs = -(log_scale[ref] + problem["ref_log_prior"][track])
        ray_ref = direction[track]
        depth_ref = torch.exp(-u_obs)
        point_ref = depth_ref[:, None] * ray_ref
        rot_ref, t_ref = poses[ref, :3, :3], poses[ref, :3, 3]
        rot_obs, t_obs = poses[frame, :3, :3], poses[frame, :3, 3]
        eye = torch.eye(3, device=device, dtype=dtype).expand(count, 3, 3)
        relative = torch.where(is_ref[:, None, None], eye, rot_obs.transpose(1, 2) @ rot_ref)
        offset = torch.einsum("nji,nj->ni", rot_obs, t_ref - t_obs)
        offset = torch.where(is_ref[:, None], torch.zeros_like(offset), offset)
        # P_j = R_j^T (R_r P_r + t_r - t_j); exactly P_r for the reference.
        point_obs = torch.einsum("nij,nj->ni", relative, point_ref) + offset
        norm = point_obs.norm(dim=-1).clamp_min(1.0e-12)
        predicted = point_obs / norm[:, None]

        target = problem["obs_bearing"]
        if self.residual_mode in ERP_RESIDUAL_MODES:
            residual_b, dres_db = _erp_residual_and_jacobian(
                target, predicted, wrap_seam=self.residual_mode == "erp_pixel"
            )
        else:
            residual_b, dres_db = _spherical_log_residual_and_jacobian(target, predicted)
        residual_b = torch.where(bearing_active[:, None], residual_b, torch.zeros_like(residual_b))
        angle = residual_b.norm(dim=-1)
        whitened_norm = None
        if self.whitened:
            # r~ = L r with L^T L = Sigma^-1 in the tangent_basis(b*) frame of
            # the residual; the kernel then acts on |r~| in sigma units.
            sqrt_information = problem["obs_sqrt_info"]
            residual_b = torch.einsum("nij,nj->ni", sqrt_information, residual_b)
            dres_db = sqrt_information @ dres_db
            whitened_norm = residual_b.norm(dim=-1)
            cost_b, weight_b = self._robust_bearing(whitened_norm, width, 1.0)
            if problem["score_in_sigma"]:
                conf = torch.ones_like(conf)
        else:
            cost_b, weight_b = self._robust_bearing(angle, width, float(problem["bearing_sigma"]))
        cost_b = torch.where(bearing_active, conf * cost_b, torch.zeros_like(cost_b))
        weight_b = torch.where(bearing_active, conf * weight_b, torch.zeros_like(weight_b))

        log_range = torch.where(is_ref, -u_obs, torch.log(norm))
        z = (log_range - log_scale[frame] - log_prior) / sigma
        z = torch.where(depth_active, z, torch.zeros_like(z))
        cost_d, weight_d = self._robust_depth(z)
        cost_d = torch.where(depth_active, self.depth_prior_weight * cost_d, torch.zeros_like(cost_d))
        weight_d = torch.where(depth_active, self.depth_prior_weight * weight_d, torch.zeros_like(weight_d))

        cost = cost_b.sum() + cost_d.sum()
        pose_dim, _, camera_dim = self._layout(views)
        free_scale = log_scale[1:] if self.frame_scale else log_scale.new_zeros(0)
        if self.frame_scale and self.scale_prior_sigma > 0.0:
            cost = cost + 0.5 * (free_scale / self.scale_prior_sigma).square().sum()
        pose_prior_residual = None
        pose_prior_jacobian = None
        if pose_prior_weight > 0.0 and views > 1:
            pose_prior_residual, pose_prior_jacobian = _right_pose_prior_residual_and_jacobian(poses, initial_poses)
            whitening = problem["pose_prior_whitening"].repeat(views - 1)
            pose_prior_residual = pose_prior_residual * whitening
            pose_prior_jacobian = pose_prior_jacobian * whitening[:, None]
            cost = cost + 0.5 * pose_prior_weight * pose_prior_residual.square().sum()

        geodesic = torch.arccos((target * predicted).sum(dim=-1).clamp(-1.0, 1.0))
        terms = _Terms(
            cost=cost,
            bearing_angle=angle,
            depth_z=z,
            bearing_whitened=whitened_norm,
            bearing_geodesic=geodesic,
        )
        if not linearize:
            return terms

        nonref = (~is_ref).to(dtype)
        bearing_wrt_point = (eye - predicted[:, :, None] * predicted[:, None, :]) / norm[:, None, None]
        # Rows: two S^2 tangent rows and one log-range (depth prior) row.
        row_point = torch.cat(
            [dres_db @ bearing_wrt_point, (point_obs / norm.square()[:, None])[:, None, :]],
            dim=1,
        )  # n,3,3
        d_ref = relative @ torch.cat([eye, -skew(point_ref)], dim=-1)  # n,3,6
        d_obs = torch.cat([-eye, skew(point_obs)], dim=-1)  # n,3,6
        full_dim = 7 * views
        jac = torch.zeros(count, 3, full_dim, device=device, dtype=dtype)
        pose_cols = torch.arange(6, device=device)
        ref_cols = (ref[:, None] * 6 + pose_cols).unsqueeze(1).expand(count, 3, 6)
        obs_cols = (frame[:, None] * 6 + pose_cols).unsqueeze(1).expand(count, 3, 6)
        jac.scatter_add_(2, ref_cols, (row_point @ d_ref) * nonref[:, None, None])
        jac.scatter_add_(2, obs_cols, (row_point @ d_obs) * nonref[:, None, None])
        scale_value = torch.zeros(count, 3, 1, device=device, dtype=dtype)
        scale_value[:, 2, 0] = -1.0
        jac.scatter_add_(2, (6 * views + frame)[:, None, None].expand(count, 3, 1), scale_value)

        # Point variables of the observation's track.
        d_point_du = -torch.einsum("nij,nj->ni", relative, point_ref)  # n,3
        jp_u = torch.einsum("nrk,nk->nr", row_point, d_point_du)  # n,3
        jp_u[:, 2] = torch.where(is_ref, -torch.ones_like(jp_u[:, 2]), jp_u[:, 2])
        point_blocks: list[torch.Tensor] = []
        if self.track_depth:
            point_blocks.append(jp_u[:, :, None])
        else:
            # u = -(s_ref + log d_ref): chain the inverse-depth column onto s_ref.
            jac.scatter_add_(
                2,
                (6 * views + ref)[:, None, None].expand(count, 3, 1),
                (-jp_u)[:, :, None],
            )
        if self.track_bearing:
            basis = tangent_basis(ray_ref, eps=1.0e-12)  # n,3,2
            d_point_da = relative @ (depth_ref[:, None, None] * basis)  # n,3,2
            jp_a = row_point @ d_point_da  # n,3,2
            jp_a[:, 2, :] = torch.where(is_ref[:, None], torch.zeros_like(jp_a[:, 2, :]), jp_a[:, 2, :])
            point_blocks.append(jp_a)
        point_dim = self.point_dim
        jp = (
            torch.cat(point_blocks, dim=2)
            if point_blocks
            else torch.zeros(count, 3, 0, device=device, dtype=dtype)
        )
        # Whiten the depth row.
        jac[:, 2, :] = jac[:, 2, :] / sigma[:, None]
        jp[:, 2, :] = jp[:, 2, :] / sigma[:, None]

        residual = torch.cat([residual_b, z[:, None]], dim=-1)
        weight = torch.stack([weight_b, weight_b, weight_d], dim=-1)
        keep_cols = torch.cat(
            [
                torch.arange(6, 6 * views, device=device),
                (
                    torch.arange(6 * views + 1, 7 * views, device=device)
                    if self.frame_scale
                    else torch.zeros(0, device=device, dtype=torch.long)
                ),
            ]
        )
        jc = jac.index_select(2, keep_cols)
        weighted_jc = jc * weight[:, :, None]
        hcc = torch.einsum("nrc,nrd->cd", weighted_jc, jc)
        gc = torch.einsum("nrc,nr->c", weighted_jc, residual)
        tracks = int(problem["ref_frame"].shape[0])
        hcp = torch.zeros(tracks, camera_dim, point_dim, device=device, dtype=dtype)
        hpp = torch.zeros(tracks, point_dim, point_dim, device=device, dtype=dtype)
        gp = torch.zeros(tracks, point_dim, device=device, dtype=dtype)
        if point_dim:
            hcp.index_add_(0, track, torch.einsum("nrc,nrp->ncp", weighted_jc, jp))
            weighted_jp = jp * weight[:, :, None]
            hpp.index_add_(0, track, torch.einsum("nrp,nrq->npq", weighted_jp, jp))
            gp.index_add_(0, track, torch.einsum("nrp,nr->np", weighted_jp, residual))
        if self.frame_scale and self.scale_prior_sigma > 0.0 and views > 1:
            index = torch.arange(pose_dim, camera_dim, device=device)
            hcc[index, index] += 1.0 / self.scale_prior_sigma**2
            gc[pose_dim:] += free_scale / self.scale_prior_sigma**2
        if pose_prior_residual is not None and pose_prior_jacobian is not None:
            hcc[:pose_dim, :pose_dim] += pose_prior_weight * (pose_prior_jacobian.T @ pose_prior_jacobian)
            gc[:pose_dim] += pose_prior_weight * (pose_prior_jacobian.T @ pose_prior_residual)
        terms.hcc, terms.hcp, terms.hpp, terms.gc, terms.gp = hcc, hcp, hpp, gc, gp
        terms.point_jacobian, terms.row_weight = jp, weight
        return terms

    def _bearing_redundancy(self, problem: dict[str, Any], terms: _Terms) -> torch.Tensor:
        """Per-observation redundancy ``1 - h`` of the two bearing rows (O).

        Fitted residuals are smaller than the noise because every track's
        free variables absorb part of it (``E|r_i|^2 = (1 - h_ii) sigma^2``).
        The leverage is evaluated for the track variables exactly
        (``w j^T H_pp^-1 j``) and the camera block is shared uniformly over
        all rows, which is accurate because it has few unknowns.  Dividing a
        whitened residual by ``sqrt(1 - h)`` gives the studentized residual.
        """

        assert terms.point_jacobian is not None and terms.row_weight is not None and terms.hpp is not None
        track = problem["obs_track"]
        leverage = torch.zeros(int(track.shape[0]), device=track.device, dtype=terms.row_weight.dtype)
        if int(terms.hpp.shape[-1]):
            inverse = torch.linalg.pinv(terms.hpp)[track]  # O,P,P
            jp = terms.point_jacobian[:, :2, :]
            leverage = (terms.row_weight[:, :2] * torch.einsum("nrp,npq,nrq->nr", jp, inverse, jp)).sum(dim=-1)
        total_rows = float((terms.row_weight > 0.0).sum())
        camera_dim = int(terms.gc.numel()) if terms.gc is not None else 0
        camera_share = 2.0 * camera_dim / max(total_rows, 1.0)
        return ((2.0 - leverage - camera_share) / 2.0).clamp(0.05, 1.0)

    # -- linear algebra -------------------------------------------------------------

    def _point_inverse(self, hpp: torch.Tensor, damping: float) -> torch.Tensor | None:
        if int(hpp.shape[-1]) == 0:
            return hpp
        diagonal = hpp.diagonal(dim1=-2, dim2=-1)
        damped = hpp + torch.diag_embed(damping * diagonal.clamp_min(self.diagonal_floor) + self.diagonal_floor)
        try:
            inverse = torch.linalg.inv(damped)
        except RuntimeError:
            return None
        if not bool(torch.isfinite(inverse).all()):
            return None
        return inverse

    def _solve_schur(
        self,
        terms: _Terms,
        damping: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Damped LM step with the block-diagonal track variables eliminated."""

        hcc, hcp, hpp, gc, gp = terms.hcc, terms.hcp, terms.hpp, terms.gc, terms.gp
        assert hcc is not None and hcp is not None and hpp is not None and gc is not None and gp is not None
        inverse = self._point_inverse(hpp, damping)
        if inverse is None:
            return None
        camera_dim = int(gc.numel())
        if camera_dim:
            diagonal = hcc.diagonal().clamp_min(self.diagonal_floor)
            schur = hcc + torch.diag(damping * diagonal)
            rhs = gc.clone()
            if int(hpp.shape[-1]):
                schur = schur - torch.einsum("tcp,tpq,tdq->cd", hcp, inverse, hcp)
                rhs = rhs - torch.einsum("tcp,tpq,tq->c", hcp, inverse, gp)
            try:
                camera_step = -torch.linalg.solve(schur, rhs)
            except RuntimeError:
                return None
        else:
            camera_step = gc.new_zeros(0)
        if int(hpp.shape[-1]):
            point_step = -torch.einsum(
                "tpq,tq->tp", inverse, gp + torch.einsum("tcq,c->tq", hcp, camera_step)
            )
        else:
            point_step = gp.new_zeros(gp.shape)
        if not bool(torch.isfinite(camera_step).all()) or not bool(torch.isfinite(point_step).all()):
            return None
        return camera_step, point_step

    def schur_reduced_system(self, terms: _Terms) -> tuple[torch.Tensor, torch.Tensor]:
        """Undamped reduced camera system ``(S, rhs)``; exposed for tests."""

        assert terms.hcc is not None and terms.hcp is not None and terms.hpp is not None
        assert terms.gc is not None and terms.gp is not None
        schur, rhs = terms.hcc.clone(), terms.gc.clone()
        if int(terms.hpp.shape[-1]):
            inverse = torch.linalg.inv(
                terms.hpp
                + self.diagonal_floor
                * torch.eye(int(terms.hpp.shape[-1]), device=terms.hpp.device, dtype=terms.hpp.dtype)
            )
            schur = schur - torch.einsum("tcp,tpq,tdq->cd", terms.hcp, inverse, terms.hcp)
            rhs = rhs - torch.einsum("tcp,tpq,tq->c", terms.hcp, inverse, terms.gp)
        return schur, rhs

    @staticmethod
    def _predicted_reduction(terms: _Terms, camera_step: torch.Tensor, point_step: torch.Tensor) -> torch.Tensor:
        assert terms.hcc is not None and terms.hcp is not None and terms.hpp is not None
        assert terms.gc is not None and terms.gp is not None
        quadratic = (
            camera_step @ (terms.hcc @ camera_step)
            + 2.0 * torch.einsum("c,tcp,tp->", camera_step, terms.hcp, point_step)
            + torch.einsum("tp,tpq,tq->", point_step, terms.hpp, point_step)
        )
        return -(terms.gc @ camera_step + (terms.gp * point_step).sum() + 0.5 * quadratic)

    def _retract(self, state: _State, camera_step: torch.Tensor, point_step: torch.Tensor) -> _State:
        views = int(state.poses.shape[0])
        pose_dim, scale_dim, _ = self._layout(views)
        poses = state.poses.clone()
        if views > 1:
            steps = camera_step[:pose_dim].reshape(views - 1, 6)
            poses[1:] = state.poses[1:] @ _se3_exp_out_of_place(steps)
        log_scale = state.log_scale.clone()
        if self.frame_scale and views > 1:
            log_scale[1:] = state.log_scale[1:] + camera_step[pose_dim : pose_dim + scale_dim]
        u = state.u
        direction = state.direction
        column = 0
        if self.track_depth:
            u = state.u + point_step[:, 0]
            column = 1
        if self.track_bearing:
            basis = tangent_basis(state.direction, eps=1.0e-12)
            tangent = torch.einsum("tij,tj->ti", basis, point_step[:, column : column + 2])
            angle = tangent.norm(dim=-1, keepdim=True)
            unit = tangent / angle.clamp_min(1.0e-300)
            direction = F.normalize(torch.cos(angle) * state.direction + torch.sin(angle) * unit, dim=-1)
        return _State(poses=poses, log_scale=log_scale, u=u, direction=direction)

    def _within_bounds(self, state: _State, initial: torch.Tensor) -> bool:
        poses, log_scale = state.poses, state.log_scale
        finite = bool(torch.isfinite(poses).all()) and bool(torch.isfinite(log_scale).all())
        finite = finite and bool(torch.isfinite(state.u).all()) and bool(torch.isfinite(state.direction).all())
        if not finite:
            return False
        if int(poses.shape[0]) <= 1:
            return True
        relative = torch.linalg.inv(initial[1:]) @ poses[1:]
        rotation = torch.deg2rad(_rotation_angle_deg(relative[:, :3, :3]))
        translation = (poses[1:, :3, 3] - initial[1:, :3, 3]).norm(dim=-1)
        return bool(
            (rotation <= self.max_pose_update + 1.0e-9).all()
            and (translation <= self.max_translation_update + 1.0e-9).all()
            and (log_scale.abs() <= self.max_log_scale + 1.0e-9).all()
        )

    def _width_schedule(self, iteration: int, end: float, start: float | None = None) -> float:
        if self.kernel != "cauchy" or self.anneal_iterations <= 0:
            return end
        start = max(self.robust_start if start is None else float(start), end)
        fraction = min(1.0, float(iteration) / float(self.anneal_iterations))
        return start * (end / start) ** fraction

    def _run_lm(
        self,
        problem: dict[str, Any],
        state: _State,
        *,
        initial_poses: torch.Tensor,
        bearing_active: torch.Tensor,
        depth_active: torch.Tensor,
        pose_prior_weight: float,
        iterations: int,
        anneal: bool,
    ) -> tuple[_State, dict[str, Any]]:
        damping = self.damping
        nu = 2.0
        accepted_steps = 0
        iterations_run = 0
        termination = "max_iterations"
        costs: list[float] = []
        gain_ratios: list[float] = []
        widths: list[float] = []
        for iteration in range(iterations):
            end_width = float(problem["robust_end"])
            width = (
                self._width_schedule(iteration, end_width, problem.get("robust_start"))
                if anneal
                else end_width
            )
            annealing_done = (not anneal) or self.kernel != "cauchy" or iteration >= self.anneal_iterations
            terms = self._terms(
                problem,
                state,
                width=width,
                bearing_active=bearing_active,
                depth_active=depth_active,
                pose_prior_weight=pose_prior_weight,
                initial_poses=initial_poses,
                linearize=True,
            )
            iterations_run += 1
            widths.append(width if self.whitened else math.degrees(width))
            current_cost = float(terms.cost)
            costs.append(current_cost)
            if not math.isfinite(current_cost):
                termination = "non_finite_cost"
                break
            accepted = False
            relative_decrease = float("inf")
            for _trial in range(self.lm_max_trials):
                solved = self._solve_schur(terms, damping)
                if solved is None:
                    damping = min(self.damping_max, damping * nu)
                    nu *= 2.0
                    continue
                camera_step, point_step = solved
                trial = self._retract(state, camera_step, point_step)
                if not self._within_bounds(trial, initial_poses):
                    damping = min(self.damping_max, damping * nu)
                    nu *= 2.0
                    continue
                trial_cost = float(
                    self._terms(
                        problem,
                        trial,
                        width=width,
                        bearing_active=bearing_active,
                        depth_active=depth_active,
                        pose_prior_weight=pose_prior_weight,
                        initial_poses=initial_poses,
                        linearize=False,
                    ).cost
                )
                predicted = float(self._predicted_reduction(terms, camera_step, point_step))
                actual = current_cost - trial_cost
                rho = actual / max(predicted, 1.0e-300)
                if math.isfinite(trial_cost) and predicted > 0.0 and actual > 0.0 and rho > self.lm_eta:
                    state = trial
                    accepted = True
                    accepted_steps += 1
                    gain_ratios.append(rho)
                    damping = max(self.damping_min, damping * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3))
                    nu = 2.0
                    relative_decrease = actual / max(abs(current_cost), 1.0e-300)
                    break
                damping = min(self.damping_max, damping * nu)
                nu *= 2.0
            if not accepted:
                if annealing_done:
                    termination = "no_descent"
                    break
                continue
            if annealing_done and relative_decrease <= self.relative_cost_tolerance:
                termination = "converged_relative_cost"
                break
        return state, {
            "iterations": iterations_run,
            "accepted_steps": accepted_steps,
            "termination": termination,
            "costs": costs,
            "gain_ratios": gain_ratios,
            ("robust_widths_sigma" if self.whitened else "robust_widths_deg"): widths,
            "final_damping": damping,
        }

    # -- public entry ---------------------------------------------------------------

    def _prepare(self, tracks: SphericalTrackSet, device: torch.device, median_depth: float) -> dict[str, Any]:
        dtype = self.dtype
        prior = tracks.obs_prior_depth.to(device=device, dtype=dtype)
        prior_valid = torch.isfinite(prior) & (prior >= self.min_depth) & (prior <= self.max_depth)
        log_prior = torch.where(prior_valid, prior.clamp_min(1.0e-12).log(), torch.zeros_like(prior))
        if tracks.obs_prior_sigma is None:
            sigma = torch.full_like(prior, self.depth_prior_sigma)
        else:
            sigma = tracks.obs_prior_sigma.to(device=device, dtype=dtype)
            sigma = torch.where(torch.isfinite(sigma) & (sigma > 0.0), sigma, torch.full_like(sigma, self.depth_prior_sigma))
        sigma = sigma.clamp_min(self.depth_prior_min_sigma)
        ref_log_prior = torch.zeros(tracks.num_tracks, device=device, dtype=dtype)
        reference_index = torch.nonzero(tracks.obs_is_reference, as_tuple=False).flatten()
        ref_log_prior[tracks.obs_track[reference_index].to(device)] = log_prior[reference_index.to(device)]
        translation_sigma = max(1.0e-6, self.pose_prior_translation_ratio * median_depth)
        whitening = torch.tensor(
            [1.0 / translation_sigma] * 3 + [1.0 / max(1.0e-9, self.pose_prior_rotation_sigma)] * 3,
            device=device,
            dtype=dtype,
        )
        problem_extra: dict[str, Any] = {}
        if self.whitened:
            if tracks.obs_grid_hw is None:
                raise ValueError(
                    "track_ba_v2.bearing_noise.mode='detection_domain' requires the keypoint "
                    "detection grid of every observation (SphericalTrackSet.obs_grid_hw); pass "
                    "keypoint_grid_hw to build_tracks"
                )
            obs_bearing = F.normalize(tracks.obs_bearing.to(device=device, dtype=dtype), dim=-1)
            score = None
            if self.bearing_noise.score_sigma_table is not None:
                score = tracks.track_confidence.to(device=device, dtype=dtype)[tracks.obs_track.to(device)]
            sqrt_information = tangent_sqrt_information(
                self.bearing_noise,
                obs_bearing,
                tangent_basis(obs_bearing, eps=1.0e-12),
                tracks.obs_grid_hw.to(device=device, dtype=dtype),
                score=score,
            )
            problem_extra = {
                "obs_sqrt_info": sqrt_information,
                "obs_sqrt_info_base": sqrt_information.clone(),
                "score_in_sigma": score is not None,
                "bearing_variance_factor": 1.0,
            }
        robust_start = self.robust_start_sigma if self.whitened else self.robust_start
        robust_end = self.robust_end_sigma if self.whitened else self.robust_end
        return {
            **problem_extra,
            "robust_start": robust_start,
            "obs_track": tracks.obs_track.to(device),
            "obs_frame": tracks.obs_frame.to(device),
            "obs_is_reference": tracks.obs_is_reference.to(device),
            "obs_bearing": F.normalize(tracks.obs_bearing.to(device=device, dtype=dtype), dim=-1),
            "obs_log_prior": log_prior,
            "obs_prior_valid": prior_valid,
            "obs_sigma": sigma,
            "ref_frame": tracks.ref_frame.to(device),
            "ref_bearing": F.normalize(tracks.ref_bearing.to(device=device, dtype=dtype), dim=-1),
            "ref_log_prior": ref_log_prior,
            "track_confidence": tracks.track_confidence.to(device=device, dtype=dtype).clamp(0.0, 1.0),
            "pose_prior_whitening": whitening,
            "bearing_sigma": 1.0 if self.whitened else self.bearing_sigma,
            "robust_end": robust_end,
        }

    def _depth_active(self, problem: dict[str, Any]) -> torch.Tensor:
        active = problem["obs_prior_valid"].clone()
        if self.depth_prior_weight <= 0.0:
            return torch.zeros_like(active)
        if self.depth_prior_observations == "reference":
            active &= problem["obs_is_reference"]
        if not self.track_depth:
            # The reference prior is satisfied identically when u is tied to it.
            active &= ~problem["obs_is_reference"]
        return active

    def _bearing_active(self, problem: dict[str, Any]) -> torch.Tensor:
        if self.track_bearing:
            return torch.ones_like(problem["obs_is_reference"])
        return ~problem["obs_is_reference"]

    def _relative_covariances(
        self,
        poses: torch.Tensor,
        covariance: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        views = int(poses.shape[0])
        output: dict[str, torch.Tensor] = {}
        for first in range(views):
            for second in range(first + 1, views):
                relative = torch.linalg.inv(poses[first]) @ poses[second]
                second_slice = slice((second - 1) * 6, second * 6)
                if first == 0:
                    output[f"{first}-{second}"] = covariance[second_slice, second_slice].clone()
                    continue
                first_slice = slice((first - 1) * 6, first * 6)
                jacobian_first = -_se3_adjoint(torch.linalg.inv(relative))
                stacked = torch.cat(
                    [
                        torch.cat([covariance[first_slice, first_slice], covariance[first_slice, second_slice]], dim=1),
                        torch.cat([covariance[second_slice, first_slice], covariance[second_slice, second_slice]], dim=1),
                    ],
                    dim=0,
                )
                jacobian = torch.cat([jacobian_first, torch.eye(6, device=poses.device, dtype=poses.dtype)], dim=1)
                output[f"{first}-{second}"] = jacobian @ stacked @ jacobian.transpose(0, 1)
        return output

    def initial_state(self, poses_c2w: torch.Tensor, tracks: SphericalTrackSet) -> tuple[dict[str, Any], _State]:
        """Prepared problem and initial state (exposed for tests/diagnostics)."""

        device = poses_c2w.device
        prior = tracks.obs_prior_depth[tracks.obs_is_reference]
        prior = prior[torch.isfinite(prior) & (prior > 0.0)]
        median_depth = float(prior.median()) if int(prior.numel()) else 1.0
        problem = self._prepare(tracks, device, median_depth)
        u0 = torch.zeros(tracks.num_tracks, device=device, dtype=self.dtype)
        if self.track_depth:
            reference_index = torch.nonzero(problem["obs_is_reference"], as_tuple=False).flatten()
            u0[problem["obs_track"][reference_index]] = -problem["obs_log_prior"][reference_index]
        state = _State(
            poses=poses_c2w.detach().to(dtype=self.dtype).clone(),
            log_scale=torch.zeros(int(poses_c2w.shape[0]), device=device, dtype=self.dtype),
            u=u0,
            direction=problem["ref_bearing"].clone(),
        )
        return problem, state

    @torch.no_grad()
    def __call__(self, poses_c2w: torch.Tensor, tracks: SphericalTrackSet) -> TrackBAResult:
        start_time = time.perf_counter()
        if poses_c2w.ndim != 3 or tuple(poses_c2w.shape[-2:]) != (4, 4):
            raise ValueError("poses_c2w must have shape Sx4x4")
        views = int(poses_c2w.shape[0])
        if tracks.num_views != views:
            raise ValueError("track set and poses must share the number of views")
        device = poses_c2w.device

        def rejected(reason: str) -> TrackBAResult:
            diagnostics = {
                "solver": "track_ba_v2",
                "reason": reason,
                "accepted": False,
                "num_tracks": int(tracks.num_tracks),
                "num_observations": int(tracks.num_observations),
                "per_frame_scale": [1.0] * views,
                "published_pose_updated": False,
                "cumulative_pose_acceptable": True,
                "time_ms": 1000.0 * (time.perf_counter() - start_time),
                "track_metadata": dict(tracks.metadata),
            }
            return TrackBAResult(
                poses_c2w=poses_c2w.detach().clone(),
                log_scale=torch.zeros(views, device=device, dtype=poses_c2w.dtype),
                track_log_inv_depth=torch.zeros(tracks.num_tracks, device=device, dtype=poses_c2w.dtype),
                track_inlier=torch.zeros(tracks.num_tracks, device=device, dtype=torch.bool),
                obs_inlier=torch.zeros(tracks.num_observations, device=device, dtype=torch.bool),
                accepted=False,
                initial_median_residual_deg=float("nan"),
                final_median_residual_deg=float("nan"),
                camera_covariance=None,
                relative_pose_covariance={},
                diagnostics=diagnostics,
            )

        if views < 2:
            return rejected("single_view_window")
        if tracks.num_tracks < self.min_tracks:
            return rejected("insufficient_tracks")
        problem, initial_state = self.initial_state(poses_c2w, tracks)
        initial_poses = initial_state.poses
        is_ref = problem["obs_is_reference"]
        bearing_active = self._bearing_active(problem)
        depth_active = self._depth_active(problem)
        degenerate = tracks.num_tracks < self.degenerate_min_tracks
        pose_prior_weight = self.pose_prior_weight + (self.degenerate_pose_prior_weight if degenerate else 0.0)

        def evaluate(state: _State, linearize: bool = False) -> _Terms:
            return self._terms(
                problem,
                state,
                width=float(problem["robust_end"]),
                bearing_active=bearing_active,
                depth_active=depth_active,
                pose_prior_weight=pose_prior_weight,
                initial_poses=initial_poses,
                linearize=linearize,
            )

        def median_deg(terms: _Terms) -> float:
            values = torch.rad2deg(terms.bearing_angle[bearing_active & ~is_ref])
            return float(values.median()) if int(values.numel()) else float("nan")

        initial_median = median_deg(evaluate(initial_state))
        state, stage1 = self._run_lm(
            problem,
            initial_state,
            initial_poses=initial_poses,
            bearing_active=bearing_active,
            depth_active=depth_active,
            pose_prior_weight=pose_prior_weight,
            iterations=self.max_iterations,
            anneal=True,
        )
        stage2: dict[str, Any] = {"attempted": False}
        obs_inlier = bearing_active | is_ref
        adaptive = self.bearing_sigma_mode == "adaptive"
        if self.outlier_enabled or adaptive:
            terms = evaluate(state)
            angle_deg = torch.rad2deg(terms.bearing_angle)
            stage2_bearing = bearing_active
            stage2_depth = depth_active
            track_keep = torch.ones(tracks.num_tracks, device=device, dtype=torch.bool)
            nonref_active = bearing_active & ~is_ref
            gate_values = angle_deg
            gate_lower, gate_upper = self.outlier_min_deg, self.outlier_max_deg
            if self.whitened:
                assert terms.bearing_whitened is not None
                gate_values = terms.bearing_whitened.clone()
                gate_lower, gate_upper = self.outlier_min_sigma, self.outlier_max_sigma
            if self.whitened and adaptive and bool(nonref_active.any()):
                # Variance component of the whitened residuals (Rayleigh median
                # sqrt(2 ln 2) for a correctly scaled 2D residual); scales every
                # observation covariance, the sigma-unit widths stay fixed.
                # Leverage of the quadratic model (kernel weights would understate
                # it); a very wide kernel makes the IRLS weights ~1.
                linearized = self._terms(
                    problem,
                    state,
                    width=1.0e6,
                    bearing_active=bearing_active,
                    depth_active=depth_active,
                    pose_prior_weight=pose_prior_weight,
                    initial_poses=initial_poses,
                    linearize=True,
                )
                redundancy = self._bearing_redundancy(problem, linearized)
                # Studentized residuals |r~| / sqrt(1 - h) carry the noise
                # scale; a truncated mean of their squares gives the factor.
                factor = studentized_variance_factor(
                    gate_values[nonref_active], redundancy[nonref_active]
                )
                gate_values = gate_values / redundancy.sqrt()
                stage2["mean_bearing_redundancy"] = float(redundancy[nonref_active].mean())
                problem["obs_sqrt_info"] = problem["obs_sqrt_info_base"] / math.sqrt(factor)
                problem["bearing_variance_factor"] = factor
                gate_values = gate_values / math.sqrt(factor)
                stage2["estimated_bearing_variance_factor"] = factor
            elif adaptive and bool(nonref_active.any()):
                # Rayleigh median of a 2D isotropic residual is 1.1774 sigma.
                estimate = math.radians(float(angle_deg[nonref_active].median())) / 1.1774
                sigma = max(self.bearing_sigma_min, estimate)
                problem["bearing_sigma"] = sigma
                problem["robust_end"] = max(self.robust_end, self.adaptive_width_ratio * sigma)
                stage2["estimated_bearing_sigma_deg"] = math.degrees(sigma)
                stage2["robust_end_deg"] = math.degrees(float(problem["robust_end"]))
            if self.outlier_enabled:
                threshold = float(
                    _mad_threshold(
                        gate_values[nonref_active],
                        scale=self.outlier_mad_scale,
                        lower=gate_lower,
                        upper=gate_upper,
                    )
                )
                bearing_inlier = bearing_active & (gate_values <= threshold)
                depth_inlier = depth_active & (terms.depth_z.abs() <= self.outlier_depth_max_sigma)
                # A track survives with >= 1 inlier non-reference observation;
                # with free reference bearings the reference must be an inlier too.
                support = torch.zeros(tracks.num_tracks, device=device, dtype=torch.long)
                support.index_add_(0, problem["obs_track"], (bearing_inlier & ~is_ref).long())
                track_keep = support >= 1
                if self.track_bearing:
                    reference_ok = torch.zeros_like(track_keep)
                    reference_ok[problem["obs_track"][bearing_inlier & is_ref]] = True
                    track_keep &= reference_ok
                obs_track_keep = track_keep[problem["obs_track"]]
                stage2_bearing = bearing_inlier & obs_track_keep
                stage2_depth = depth_inlier & obs_track_keep
                stage2["threshold_sigma" if self.whitened else "threshold_deg"] = threshold
            inlier_ratio = float((stage2_bearing & ~is_ref).sum()) / max(1, int(nonref_active.sum()))
            stage2.update(
                {
                    "inlier_observations": int((stage2_bearing & ~is_ref).sum()),
                    "inlier_ratio": inlier_ratio,
                    "inlier_tracks": int(track_keep.sum()),
                    "depth_prior_inliers": int(stage2_depth.sum()),
                }
            )
            if int(track_keep.sum()) >= self.min_tracks and inlier_ratio >= self.outlier_min_inlier_ratio:
                stage2["attempted"] = True
                bearing_active = stage2_bearing
                depth_active = stage2_depth
                obs_inlier = stage2_bearing | (is_ref & track_keep[problem["obs_track"]])
                pose_prior_weight = self.pose_prior_weight + (
                    self.degenerate_pose_prior_weight if int(track_keep.sum()) < self.degenerate_min_tracks else 0.0
                )
                state, stage2_lm = self._run_lm(
                    problem,
                    state,
                    initial_poses=initial_poses,
                    bearing_active=bearing_active,
                    depth_active=depth_active,
                    pose_prior_weight=pose_prior_weight,
                    iterations=self.second_stage_iterations,
                    anneal=False,
                )
                stage2.update(stage2_lm)
            else:
                stage2["reason"] = "insufficient_inliers_stage1_retained"
                if self.whitened:
                    problem["obs_sqrt_info"] = problem["obs_sqrt_info_base"]
                    problem["bearing_variance_factor"] = 1.0
                else:
                    problem["bearing_sigma"] = self.bearing_sigma
                    problem["robust_end"] = self.robust_end
        track_inlier = torch.zeros(tracks.num_tracks, device=device, dtype=torch.bool)
        track_inlier[problem["obs_track"][obs_inlier & ~is_ref]] = True

        reference_terms = evaluate(initial_state)
        final_terms = evaluate(state, self.compute_covariance)
        inlier_initial_median = median_deg(reference_terms)
        final_median = median_deg(final_terms)
        initial_cost = float(reference_terms.cost)
        final_cost = float(final_terms.cost)
        within = self._within_bounds(state, initial_poses)
        improved = math.isfinite(final_cost) and final_cost < initial_cost
        residual_ok = math.isfinite(final_median) and final_median <= max(
            1.0e-9, inlier_initial_median * self.residual_worse_tolerance
        )
        steps = int(stage1["accepted_steps"]) + int(stage2.get("accepted_steps", 0))
        accepted = within and improved and residual_ok and steps > 0
        reason = "accepted"
        if not accepted:
            reason = (
                ("trust_region_or_non_finite" if not within else None)
                or ("objective_not_improved" if not improved else None)
                or ("residual_worse" if not residual_ok else None)
                or "no_accepted_step"
            )

        covariance = None
        relative_covariance: dict[str, torch.Tensor] = {}
        variance_factor = float("nan")
        if accepted and self.compute_covariance and final_terms.hcc is not None:
            schur, _ = self.schur_reduced_system(final_terms)
            camera_dim = int(schur.shape[0])
            ridge = 1.0e-12 * float(schur.diagonal().abs().max().clamp_min(1.0))
            try:
                covariance = torch.linalg.inv(
                    schur + ridge * torch.eye(camera_dim, device=device, dtype=schur.dtype)
                )
                if not bool(torch.isfinite(covariance).all()):
                    covariance = None
            except RuntimeError:
                covariance = None
            if covariance is not None:
                relative_covariance = self._relative_covariances(state.poses, covariance)
            rows = 2 * int(bearing_active.sum()) + int(depth_active.sum())
            unknowns = camera_dim + self.point_dim * int(track_inlier.sum())
            variance_factor = 2.0 * final_cost / max(1, rows - unknowns)

        if not accepted:
            state = initial_state
        scale = torch.exp(state.log_scale)
        relative_to_initial = torch.linalg.inv(initial_poses) @ state.poses
        published_rotation = _rotation_angle_deg(relative_to_initial[:, :3, :3])
        published_translation = (state.poses[:, :3, 3] - initial_poses[:, :3, 3]).norm(dim=-1)
        diagnostics = {
            "solver": "track_ba_v2",
            "latitude_bands": _latitude_band_residuals(
                problem["obs_bearing"], final_terms.bearing_geodesic, obs_inlier, ~is_ref
            ),
            "reason": reason,
            "accepted": bool(accepted),
            "num_tracks": int(tracks.num_tracks),
            "num_observations": int(tracks.num_observations),
            "num_bearing_factors": int((~is_ref).sum()),
            "num_inlier_tracks": int(track_inlier.sum()),
            "num_inlier_observations": int((bearing_active & ~is_ref).sum()),
            "num_depth_priors": int(depth_active.sum()),
            "degenerate_pose_prior": bool(degenerate),
            "initial_cost": initial_cost,
            "final_cost": final_cost,
            "initial_median_residual_deg": initial_median,
            "inlier_initial_median_residual_deg": inlier_initial_median,
            "final_median_residual_deg": final_median,
            "iterations": int(stage1["iterations"]) + int(stage2.get("iterations", 0)),
            "accepted_steps": steps,
            "stage1": stage1,
            "stage2": stage2,
            "per_frame_scale": scale.detach().cpu().tolist(),
            "per_frame_log_scale": state.log_scale.detach().cpu().tolist(),
            "variance_factor": variance_factor,
            "bearing_sigma_deg": (
                float("nan") if self.whitened else math.degrees(float(problem["bearing_sigma"]))
            ),
            "bearing_noise_mode": self.bearing_noise.mode,
            "bearing_variance_factor": float(problem.get("bearing_variance_factor", 1.0)),
            "published_rotation_update_deg": published_rotation.detach().cpu().tolist(),
            "published_translation_update_norms": published_translation.detach().cpu().tolist(),
            "published_pose_updated": bool(accepted)
            and bool((published_rotation[1:] > 1.0e-9).any() or (published_translation[1:] > 1.0e-12).any()),
            "cumulative_pose_acceptable": bool(within),
            "variables": {
                "frame_scale": self.frame_scale,
                "track_depth": self.track_depth,
                "track_bearing": self.track_bearing,
            },
            "residual_mode": self.residual_mode,
            "robust_kernel": self.kernel,
            "track_metadata": dict(tracks.metadata),
            "relative_pose_covariance": {
                key: value.detach().cpu().tolist() for key, value in relative_covariance.items()
            },
            "covariance_convention": (
                "right-perturbation tangent [rho, omega] of T_i^-1 T_j (c2w); window "
                "translation units and radians; "
                + (
                    "whitened by the detection-domain bearing covariance"
                    if self.whitened
                    else "whitened by bearing_sigma_deg"
                )
            ),
            "time_ms": 1000.0 * (time.perf_counter() - start_time),
        }
        return TrackBAResult(
            poses_c2w=state.poses.to(dtype=poses_c2w.dtype),
            log_scale=state.log_scale.to(dtype=poses_c2w.dtype),
            track_log_inv_depth=state.u.to(dtype=poses_c2w.dtype),
            track_inlier=track_inlier,
            obs_inlier=obs_inlier,
            accepted=bool(accepted),
            initial_median_residual_deg=initial_median,
            final_median_residual_deg=final_median if accepted else initial_median,
            camera_covariance=None if covariance is None else covariance.to(dtype=poses_c2w.dtype),
            relative_pose_covariance={key: value.to(dtype=poses_c2w.dtype) for key, value in relative_covariance.items()},
            diagnostics=diagnostics,
        )


def track_ba_result_to_stage3_output(
    result: TrackBAResult,
    poses_c2w: torch.Tensor,
    dense_depth: torch.Tensor,
    source_depth: torch.Tensor,
    *,
    apply_depth_scale: bool,
) -> Stage3BAOutput:
    """Wrap a single-window :class:`TrackBAResult` in the legacy output type.

    ``poses_c2w`` is ``1xSx4x4``, ``dense_depth`` ``1xSx1xHxW`` and
    ``source_depth`` the ``1xSxQ`` sparse cache depth.  When accepted, the
    per-frame scale ``exp(s_i)`` multiplies the dense prior depth (valid
    positive pixels only); no other dense correction is applied.
    """

    if poses_c2w.ndim != 4 or int(poses_c2w.shape[0]) != 1:
        raise ValueError("track BA v2 publishes exactly one window (batch size 1)")
    views = int(poses_c2w.shape[1])
    device, dtype = dense_depth.device, dense_depth.dtype
    accepted = bool(result.accepted)
    log_scale = result.log_scale.to(device=device, dtype=dtype).reshape(views)
    use_scale = accepted and bool(apply_depth_scale)
    scale = torch.exp(log_scale) if use_scale else torch.ones_like(log_scale)
    scaled_frames = (log_scale.abs() > 1.0e-9) & torch.full_like(log_scale, float(use_scale)).bool()
    valid = torch.isfinite(dense_depth) & (dense_depth > 0.0)
    output_depth = torch.where(valid, dense_depth * scale[None, :, None, None, None], dense_depth)
    poses = result.poses_c2w.to(device=poses_c2w.device, dtype=poses_c2w.dtype).reshape(1, views, 4, 4)
    diagnostics = dict(result.diagnostics)
    diagnostics["dense_depth_scale_applied"] = bool(use_scale)
    infinite = torch.full((1, views), float("inf"), device=device, dtype=dtype)
    return Stage3BAOutput(
        poses_c2w=poses.detach(),
        dense_depth=output_depth.detach(),
        sparse_depth=(source_depth.to(device=device, dtype=dtype) * scale[None, :, None]).detach(),
        depth_scale=scale[None].detach(),
        depth_shift=torch.zeros(1, views, device=device, dtype=dtype),
        depth_affine_accepted=scaled_frames[None].detach(),
        depth_affine_identity_error=infinite.clone(),
        depth_affine_fit_error=infinite.clone(),
        accepted=torch.tensor([accepted], device=device, dtype=torch.bool),
        initial_median_residual_deg=torch.tensor(
            [result.initial_median_residual_deg], device=device, dtype=dtype
        ),
        final_median_residual_deg=torch.tensor(
            [result.final_median_residual_deg], device=device, dtype=dtype
        ),
        diagnostics=[diagnostics],
    )
