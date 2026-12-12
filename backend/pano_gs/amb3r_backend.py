"""AMB3R-style hierarchical submap pose graph (``SphericalSelfiGlobalBackend.amb3r_backend``).

Default off.  When enabled (requires ``hierarchical_submaps``), the existing
submaps become AMB3R-SLAM submap nodes (Wang & Agapito, arXiv 2609.19518,
repo HengyiWang/amb3r-slam @5418465):

* inside a submap the dense S^2 graph / spherical BA is unchanged;
* between submaps only 7-dof Sim(3) relative edges ``log(Z^-1 T_i^-1 T_j)``:
  adjacent (chain, weight 1.0), span (gap 2, 0.7), long-context (gap >= 3,
  0.5) and loop (5.0) edges, each whitened by its own baseline
  ``1 / max(||t_ij||, floor * median ||t||)`` with the weight inside a Huber
  kernel (``weight_in_robust``), 25 LM iterations;
* long-context and loop measurements come from a joint PanoVGGT forward over
  frames of several submaps, aligned to each submap by AMB3R's
  ``align_overlap_poses`` (log-depth-ratio scale, averaged camera transforms);
* loops pass pre-fit gates (overlap, per-end residual, AMB3R drift chi /
  rotation drift on the un-optimized odometry chain) and are then kept unless
  the optimization is numerically unsafe.

This module holds the configuration and the pure geometric helpers; the
backend owns the state and the graph transaction.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch

from geometry.sim3 import (
    project_rotation_to_so3,
    sim3_components,
    sim3_from_components,
    sim3_inverse,
    weighted_umeyama,
)

from .sim3_graph import GlobalSim3FactorGraph, Sim3GraphEdge


AMB3R_EDGE_TYPES = (
    "amb3r_adjacent",
    "amb3r_span",
    "amb3r_long_context",
    "amb3r_loop",
)

AMB3R_BACKEND_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    # Edge weights (AMB3R base.yaml: adjacent 1, align.extra_weight 0.7,
    # long_context.weight 0.5, loop.weight 5).
    "adjacent_weight": 1.0,
    "span_weight": 0.7,
    "long_context_weight": 0.5,
    "loop_weight": 5.0,
    "rotation_weight": 1.0,
    "scale_weight": 1.0,
    # loop.pgo_huber, applied to the weighted whitened residual norm.
    "huber": 2.0,
    # loop.per_edge_trans / per_edge_floor.
    "whitening": True,
    "whitening_floor_ratio": 0.25,
    # loop.pgo_iters.
    "iterations": 25,
    # Closed-form batched Sim(3) Jacobians for the submap graph (identical
    # normal equations to the per-edge jacfwd path, ~10-50x faster).
    "analytic_jacobian": True,
    # Frontend keeps decoded keyframes (uint8, CPU) for the joint forward
    # instead of re-reading the image files (read by the frontend only).
    "joint_image_cache": True,
    # Online PGO (pgo_mode=online): optimize at every accepted loop and after
    # every long-context window; final_optimize runs one PGO at finalize.
    "online_loop_optimize": True,
    "final_optimize": True,
    "align": {
        # Total kept points over the shared frames (align.min_points 2000).
        "min_points": 2000,
        # Fewest shared frames between a submap and a joint forward.
        "min_shared_frames": 3,
        "ratio_trim": 0.1,
    },
    "long_context": {
        "enabled": True,
        "nodes_per_window": 8,
        "every_nodes": 4,
        # Views of one joint forward (AMB3R backend.views 24).
        "views": 24,
        "max_residual_rel": 0.15,
        # Median joint/local confidence ratio gate; PanoVGGT exposes no
        # confidence, so this gate is skipped (and recorded) when unavailable.
        "min_conf_ratio": 0.7,
        # Edges between submaps at least ``min_node_gap`` apart; gaps equal to
        # ``span_gap`` get the span weight, larger gaps the long-context weight.
        "min_node_gap": 2,
        "span_gap": 2,
        # Covisibility (AMB3R ALIKED + F-matrix RANSAC; here SphereGlue +
        # spherical essential RANSAC on the stored loop keypoints).
        "min_covis": 0.2,
        "covis_strong_at": 0.05,
        "covis_keypoint_sets_per_submap": 3,
        "covis_min_matches": 8,
        "covis_inlier_threshold_deg": 1.0,
        "covis_ransac_iterations": 256,
    },
    "loop": {
        # Joint forward over both loop ends (AMB3R _loop_constraint).
        "frames_per_end": 10,
        # Loops between submaps closer than this are rejected (AMB3R: span
        # edges already cover them).
        "min_submap_gap": 2,
        "min_overlap": 0.25,
        "voxel_rel": 0.02,
        "max_residual_rel": 0.08,
        "max_drift_chi": 10.0,
        "max_rot_drift_sqrt": 20.0,
        # Extra DCS on loop edges (AMB3R: Huber only).
        "dcs_phi": None,
        # Keep the existing innovation chi-square test as a pre-fit gate.
        "innovation_pre_gate": True,
    },
}


def _merge(defaults: dict[str, Any], payload: dict[str, Any], prefix: str) -> dict[str, Any]:
    unknown = sorted(set(payload) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown {prefix} keys: {unknown}")
    merged = copy.deepcopy(defaults)
    for key, value in payload.items():
        if isinstance(defaults[key], dict):
            merged[key] = _merge(defaults[key], dict(value or {}), f"{prefix}.{key}")
        else:
            merged[key] = value
    return merged


def amb3r_backend_config(config: Any) -> dict[str, Any]:
    """Validated ``amb3r_backend`` block merged over the defaults."""

    merged = _merge(AMB3R_BACKEND_DEFAULTS, dict(config or {}), "amb3r_backend")
    merged["enabled"] = bool(merged["enabled"])
    for key in ("adjacent_weight", "span_weight", "long_context_weight", "loop_weight"):
        value = float(merged[key])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"amb3r_backend.{key} must be positive")
        merged[key] = value
    if not float(merged["huber"]) > 0.0:
        raise ValueError("amb3r_backend.huber must be positive")
    if not float(merged["whitening_floor_ratio"]) > 0.0:
        raise ValueError("amb3r_backend.whitening_floor_ratio must be positive")
    if int(merged["iterations"]) < 1:
        raise ValueError("amb3r_backend.iterations must be >= 1")
    lc = merged["long_context"]
    if int(lc["nodes_per_window"]) < 2 or int(lc["every_nodes"]) < 1 or int(lc["views"]) < 2:
        raise ValueError("amb3r_backend.long_context needs nodes_per_window>=2, every_nodes>=1, views>=2")
    if int(lc["min_node_gap"]) < 1:
        raise ValueError("amb3r_backend.long_context.min_node_gap must be >= 1")
    loop = merged["loop"]
    if int(loop["frames_per_end"]) < 3:
        raise ValueError("amb3r_backend.loop.frames_per_end must be >= 3")
    if int(loop["min_submap_gap"]) < 1:
        raise ValueError("amb3r_backend.loop.min_submap_gap must be >= 1")
    return merged


def amb3r_edge(
    source: int,
    target: int,
    measurement_target_to_source: torch.Tensor,
    *,
    weight: float,
    config: dict[str, Any],
    edge_type: str,
    dcs_phi: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> Sim3GraphEdge:
    """Relative Sim(3) edge; ``weight`` sits inside the Huber kernel.

    The graph cost is ``huber(||sqrt(info) * r||)`` with
    ``info = weight * [1,1,1, w_rot x3, w_scale]`` and ``r`` the
    baseline-whitened log residual, i.e. AMB3R's ``weight_in_robust``.
    """

    if edge_type not in AMB3R_EDGE_TYPES:
        raise ValueError(f"Unknown AMB3R edge type {edge_type!r}")
    measurement = measurement_target_to_source.detach().float()
    if measurement.shape != (4, 4) or not bool(torch.isfinite(measurement).all()):
        raise ValueError("AMB3R edge measurement must be a finite 4x4 Sim(3)")
    rotation_weight = float(config["rotation_weight"])
    scale_weight = float(config["scale_weight"])
    information = measurement.new_tensor(
        [1.0, 1.0, 1.0, rotation_weight, rotation_weight, rotation_weight, scale_weight]
    ) * float(weight)
    payload = {"amb3r": True, "amb3r_weight": float(weight)}
    payload.update(metadata or {})
    return Sim3GraphEdge(
        source=int(source),
        target=int(target),
        measurement_target_to_source=measurement,
        information_diag=information,
        edge_type=edge_type,
        robust_delta=float(config["huber"]),
        dcs_phi=None if dcs_phi is None else float(dcs_phi),
        metadata=payload,
    )


def refresh_translation_whitening(
    graph: GlobalSim3FactorGraph, config: dict[str, Any]
) -> dict[str, float]:
    """Set every AMB3R edge's translation scale to ``1/max(||t||, r*median)``.

    The median runs over the AMB3R edges currently in ``graph`` (AMB3R
    ``_dim_weights``); disabled whitening sets every scale to 1.
    """

    edges = [
        edge
        for edge in graph.edges
        if isinstance(edge, Sim3GraphEdge) and bool(edge.metadata.get("amb3r", False))
    ]
    if not edges:
        return {"edges": 0.0, "median_translation": 0.0, "floor": 0.0}
    norms = torch.stack(
        [torch.linalg.norm(edge.measurement_target_to_source[:3, 3].double().cpu()) for edge in edges]
    )
    median = float(norms.median())
    floor = max(float(config["whitening_floor_ratio"]) * median, 1.0e-9)
    for edge, norm in zip(edges, norms.tolist()):
        scale = 1.0 / max(float(norm), floor) if bool(config["whitening"]) else 1.0
        edge.translation_residual_scale = float(scale)
        edge.metadata["translation_whitening_scale"] = float(scale)
    return {"edges": float(len(edges)), "median_translation": median, "floor": floor}


def rotation_angle_deg(rotation: torch.Tensor) -> float:
    cosine = ((torch.diagonal(rotation.double()).sum() - 1.0) * 0.5).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.arccos(cosine)))


def average_rigid_transforms(transforms: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean of Nx4x4 rigid transforms (linear t, chordal SO(3) mean)."""

    weights = weights.double().clamp_min(0.0)
    total = float(weights.sum())
    weights = weights / total if total > 0.0 else torch.full_like(weights, 1.0 / max(len(weights), 1))
    transforms = transforms.double()
    translation = (weights[:, None] * transforms[:, :3, 3]).sum(dim=0)
    rotation = project_rotation_to_so3((weights[:, None, None] * transforms[:, :3, :3]).sum(dim=0))
    output = torch.eye(4, dtype=torch.float64)
    output[:3, :3] = rotation
    output[:3, 3] = translation
    return output


def align_overlap_poses(
    points_a: torch.Tensor,
    poses_a: torch.Tensor,
    points_b: torch.Tensor,
    poses_b: torch.Tensor,
    keep: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    min_points: int = 2000,
    ratio_trim: float = 0.1,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Sim(3) ``g`` with ``x_a = g x_b`` from the same frames in two reconstructions.

    Port of AMB3R ``align_overlap_poses``: ``points_*`` are ``FxNx3`` per-pixel
    points of the same pixels, ``poses_*`` ``Fx4x4`` camera-to-frame poses and
    ``keep`` the ``FxN`` valid mask.  Scale is the trimmed mean log ratio of
    camera-centred depths, rotation/translation the weighted average of
    ``P_a inv(P_b^s)``; a weighted Umeyama on the points is the fallback.
    ``residual_rel`` is the median point residual over the target spread.
    """

    frames = int(points_a.shape[0])
    if frames < 1:
        return None, {"reason": "no shared frames"}
    pa = points_a.double()
    pb = points_b.double().to(pa.device)
    qa = poses_a.double().to(pa.device)
    qb = poses_b.double().to(pa.device)
    mask = keep.bool().to(pa.device) & torch.isfinite(pa).all(-1) & torch.isfinite(pb).all(-1)
    count = int(mask.sum())
    if count < int(min_points):
        return None, {"reason": "too few points", "points": count}
    depth_a = torch.linalg.norm(pa - qa[:, None, :3, 3], dim=-1)
    depth_b = torch.linalg.norm(pb - qb[:, None, :3, 3], dim=-1)
    ok = mask & (depth_a > 1.0e-6) & (depth_b > 1.0e-6)
    scale = None
    if int(ok.sum()) >= 64:
        ratio = torch.log(depth_a[ok] / depth_b[ok])
        if 0.0 < float(ratio_trim) < 0.5:
            low = torch.quantile(ratio, float(ratio_trim))
            high = torch.quantile(ratio, 1.0 - float(ratio_trim))
            ratio = ratio[(ratio >= low) & (ratio <= high)]
        if int(ratio.numel()) >= 32:
            value = float(torch.exp(ratio.mean()))
            if math.isfinite(value) and value > 0.0:
                scale = value
    method = "poses"
    if scale is not None:
        scaled_b = qb.clone()
        scaled_b[:, :3, 3] *= scale
        relative = qa @ torch.linalg.inv(scaled_b)
        frame_weights = (
            mask.double().mean(dim=1)
            if weights is None
            else (weights.double().to(pa.device) * mask.double()).mean(dim=1)
        )
        mean = average_rigid_transforms(relative.cpu(), frame_weights.cpu()).to(pa.device)
        transform = sim3_from_components(
            torch.tensor(scale, dtype=torch.float64, device=pa.device), mean[:3, :3], mean[:3, 3]
        )
    else:
        method = "umeyama"
        flat_weights = None if weights is None else weights.double().to(pa.device)[mask]
        try:
            transform = weighted_umeyama(pb[mask], pa[mask], flat_weights)
        except (RuntimeError, ValueError) as exc:
            return None, {"reason": f"umeyama failed: {exc}"}
    if not bool(torch.isfinite(transform).all()):
        return None, {"reason": "non-finite transform"}
    s, rotation, translation = sim3_components(transform)
    predicted = s * (pb[mask] @ rotation.T) + translation
    target = pa[mask]
    residual = torch.linalg.norm(predicted - target, dim=-1)
    spread = float(torch.linalg.norm(target.std(dim=0)).clamp_min(1.0e-8))
    return transform, {
        "residual_rel": float(residual.median()) / spread,
        "scale": float(s),
        "points": count,
        "method": method,
    }


def cloud_overlap(points_a: torch.Tensor, points_b: torch.Tensor, *, voxel_rel: float = 0.02) -> float:
    """AMB3R ``cloud_overlap``: min fraction of either cloud in the other's voxels."""

    a = points_a.reshape(-1, 3).double()
    b = points_b.reshape(-1, 3).double().to(a.device)
    a = a[torch.isfinite(a).all(-1)]
    b = b[torch.isfinite(b).all(-1)]
    if int(a.shape[0]) < 100 or int(b.shape[0]) < 100:
        return 0.0
    scale = torch.cat([torch.linalg.norm(a, dim=-1), torch.linalg.norm(b, dim=-1)]).median().clamp_min(1.0e-6)
    voxel = (float(voxel_rel) * scale).clamp_min(1.0e-9)

    def keys(points: torch.Tensor) -> torch.Tensor:
        cells = torch.floor(points / voxel).to(torch.int64)
        return cells[:, 0] * 73_856_093 + cells[:, 1] * 19_349_663 + cells[:, 2] * 83_492_791

    key_a, key_b = keys(a), keys(b)
    in_a = float(torch.isin(key_b, torch.unique(key_a)).double().mean())
    in_b = float(torch.isin(key_a, torch.unique(key_b)).double().mean())
    return min(in_a, in_b)


def drift_gate(
    odometry: list[torch.Tensor],
    source: int,
    target: int,
    measurement_target_to_source: torch.Tensor,
    *,
    max_drift_chi: float,
    max_rot_drift_sqrt: float,
) -> tuple[bool, dict[str, Any]]:
    """AMB3R ``_verify_loop`` drift gates on the un-optimized odometry chain.

    ``odometry[k]`` is submap ``k``'s chained Sim(3) from its adjacent edges.
    Rejects when ``(correction / path) / (sigma_s sqrt(N)) > max_drift_chi``
    or the rotation correction exceeds ``max_rot_drift_sqrt * sqrt(N)`` deg.
    """

    a, b = sorted((int(source), int(target)))
    if a < 0 or b >= len(odometry):
        return False, {"reason": "endpoint_without_odometry"}
    current = sim3_inverse(odometry[int(source)].double()) @ odometry[int(target)].double()
    measurement = measurement_target_to_source.double().to(current)
    _, rotation_current, translation_current = sim3_components(current)
    _, rotation_measured, translation_measured = sim3_components(measurement)
    rotation = rotation_angle_deg(rotation_current.T @ rotation_measured)
    correction = float(torch.linalg.norm(translation_current - translation_measured))
    path = float(
        sum(
            torch.linalg.norm(odometry[i + 1][:3, 3].double() - odometry[i][:3, 3].double())
            for i in range(a, b)
        )
    )
    steps = b - a
    log_scale = torch.stack(
        [sim3_components(odometry[i].double())[0].clamp_min(1.0e-9).log() for i in range(a, b + 1)]
    )
    sigma = float(log_scale.diff().abs().median()) if steps >= 1 else 0.0
    chi = (
        (correction / path) / (sigma * math.sqrt(steps))
        if path > 0.0 and sigma > 0.0 and steps >= 2
        else None
    )
    diagnostics = {
        "rotation_correction_deg": rotation,
        "translation_correction": correction,
        "path": path,
        "steps": steps,
        "sigma_log_scale": sigma,
        "drift_chi": chi,
    }
    if max_drift_chi > 0.0 and chi is not None and chi > max_drift_chi:
        return False, {**diagnostics, "reason": "drift"}
    if max_rot_drift_sqrt > 0.0 and steps >= 2 and rotation > max_rot_drift_sqrt * math.sqrt(steps):
        return False, {**diagnostics, "reason": "rotation drift"}
    return True, {**diagnostics, "reason": "accepted"}


def _essential_from_samples(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Linear 8-point essential matrix with ``target^T E source = 0``."""

    rows = (target[:, :, None] * source[:, None, :]).reshape(-1, 9)
    _, _, vh = torch.linalg.svd(rows)
    matrix = vh[-1].reshape(3, 3)
    u, _, vt = torch.linalg.svd(matrix)
    return u @ torch.diag(matrix.new_tensor([1.0, 1.0, 0.0])) @ vt


def spherical_essential_inliers(
    source_bearing: torch.Tensor,
    target_bearing: torch.Tensor,
    *,
    threshold_deg: float = 1.0,
    iterations: int = 256,
    seed: int = 0,
) -> torch.Tensor:
    """RANSAC inlier mask of a spherical essential matrix on unit bearings.

    The error is the angle between a target bearing and the epipolar plane of
    its source bearing, ``asin(|t^T E s| / ||E s||)``.
    """

    source = torch.nn.functional.normalize(source_bearing.double().cpu(), dim=-1)
    target = torch.nn.functional.normalize(target_bearing.double().cpu(), dim=-1)
    count = int(source.shape[0])
    best = torch.zeros(count, dtype=torch.bool)
    if count < 8:
        return best
    threshold = math.sin(math.radians(float(threshold_deg)))
    generator = torch.Generator().manual_seed(int(seed))
    for _ in range(max(1, int(iterations))):
        sample = torch.randperm(count, generator=generator)[:8]
        try:
            essential = _essential_from_samples(source[sample], target[sample])
        except RuntimeError:
            continue
        lines = source @ essential.T
        error = (target * lines).sum(-1).abs() / torch.linalg.norm(lines, dim=-1).clamp_min(1.0e-12)
        inliers = error <= threshold
        if int(inliers.sum()) > int(best.sum()):
            best = inliers
    return best
