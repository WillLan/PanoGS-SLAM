"""Keyframe gating for the spherical-Selfi window frontend.

Config-gated by ``SphericalSelfiRuntime.keyframes.mode`` (default ``all``:
every frame enters a window, the historical behaviour).

``parallax`` mode decides *before* the expensive window pipeline whether a
frame becomes a keyframe, from SuperPoint + SphereGlue matches against the
last keyframe:

* the relative rotation ``Q`` (``b_frame ~ Q b_keyframe``) is estimated with a
  2-point spherical RANSAC + weighted Kabsch;
* the rotation-compensated parallax ``angle(Q b_kf, b_f)`` is summarized by a
  solid-angle-weighted quantile.  A full panorama gains no new content from a
  pure rotation, so rotation alone never triggers a keyframe;
* the covisibility ratio (matched / keyframe keypoints) drops on occlusion or
  room changes.

A frame is a keyframe when it is the first frame, ``gap >= max_gap``, the
match count is too low to keep tracking, or ``gap >= min_gap`` and (parallax
``>= parallax_deg`` or covisibility ``< min_covisibility``).  Held-out
evaluation frames other than the first frame are never keyframes (the
decision is deferred to the next frame).  ``stride`` mode keeps every ``stride``-th frame (ablation).

Only keyframes enter windows.  A non-keyframe gets a pose from a spherical
pose-only BA against its host keyframe (host depth fixed, ``S^2`` tangent
residual, Cauchy IRLS) once the host's window has been processed; its final
global pose is ``G_host o [R_rel | s_W t_rel]`` with ``s_W`` the host window's
local-to-global scale, so graph/loop corrections of the host propagate.  When
the pose-only BA fails, the pose is interpolated between the neighbouring
keyframes.  Non-keyframes carry no depth and never enter the map.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping

import torch
from geometry import functorch_guard


KEYFRAME_MODES = ("all", "parallax", "stride")

KEYFRAME_DEFAULTS: dict[str, Any] = {
    "mode": "all",
    "stride": 2,
    # Rotation-compensated parallax (degrees) at ``parallax_quantile``.
    "parallax_deg": 2.0,
    "parallax_quantile": 0.5,
    "min_covisibility": 0.6,
    # Fewer confident matches than this forces a keyframe (tracking at risk).
    "min_matches": 64,
    "min_gap": 1,
    "max_gap": 6,
    "match_confidence": 0.2,
    "rotation_ransac_iterations": 128,
    "rotation_inlier_deg": 1.0,
    "seed": 0,
    # Non-keyframe pose: pose-only BA against the host keyframe.
    "pose": {
        "iterations": 10,
        "robust_width_deg": 0.5,
        "min_inliers": 32,
        "max_median_residual_deg": 2.0,
        "inlier_threshold_deg": 2.0,
    },
}


def merge_keyframe_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = {key: (dict(value) if isinstance(value, dict) else value) for key, value in KEYFRAME_DEFAULTS.items()}
    for key, value in dict(config or {}).items():
        if key not in merged:
            raise ValueError(f"Unknown SphericalSelfiRuntime.keyframes config key: {key!r}")
        if key == "pose":
            for pose_key, pose_value in dict(value or {}).items():
                if pose_key not in merged["pose"]:
                    raise ValueError(f"Unknown SphericalSelfiRuntime.keyframes.pose key: {pose_key!r}")
                merged["pose"][pose_key] = pose_value
        else:
            merged[key] = value
    merged["mode"] = str(merged["mode"]).strip().lower()
    if merged["mode"] not in KEYFRAME_MODES:
        raise ValueError(f"SphericalSelfiRuntime.keyframes.mode must be one of {KEYFRAME_MODES}")
    if int(merged["stride"]) < 1:
        raise ValueError("SphericalSelfiRuntime.keyframes.stride must be >= 1")
    if int(merged["min_gap"]) < 1 or int(merged["max_gap"]) < int(merged["min_gap"]):
        raise ValueError("SphericalSelfiRuntime.keyframes requires 1 <= min_gap <= max_gap")
    if not 0.0 < float(merged["parallax_quantile"]) < 1.0:
        raise ValueError("SphericalSelfiRuntime.keyframes.parallax_quantile must be in (0, 1)")
    return merged


# ---------------------------------------------------------------------------
# Spherical geometry helpers
# ---------------------------------------------------------------------------


def solid_angle_weights(bearing: torch.Tensor) -> torch.Tensor:
    """ERP detections oversample the poles by ``1 / cos(lat)``; weight by ``cos(lat)``."""

    b = torch.nn.functional.normalize(bearing.double(), dim=-1)
    return torch.sqrt(b[:, 0].square() + b[:, 2].square()).clamp_min(1.0e-3)


def weighted_quantile(values: torch.Tensor, weights: torch.Tensor, quantile: float) -> float:
    if int(values.numel()) == 0:
        return float("nan")
    order = torch.argsort(values)
    sorted_values = values[order].double()
    cumulative = torch.cumsum(weights[order].double(), dim=0)
    target = float(quantile) * float(cumulative[-1])
    index = int(torch.searchsorted(cumulative, cumulative.new_tensor([target]))[0].clamp(max=int(values.numel()) - 1))
    return float(sorted_values[index])


def weighted_kabsch(source: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Rotation ``Q`` minimizing ``sum w |target - Q source|^2`` for unit bearings."""

    h = torch.einsum("n,ni,nj->ij", weights.double(), source.double(), target.double())
    u, _, vh = torch.linalg.svd(h)
    v = vh.transpose(0, 1)
    d = torch.sign(torch.linalg.det(v @ u.transpose(0, 1)))
    correction = torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d]))
    return v @ correction @ u.transpose(0, 1)


def rotate_erp_map(values: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Resample an ``HxW`` / ``CxHxW`` ERP map so that ``out(b) = values(rotation @ b)``.

    With ``rotation = R_host^T R_frame`` (camera-to-world rotations) this
    carries a host keyframe's per-direction map (e.g. sky probability) into a
    non-keyframe's camera.  Exact for content at infinity such as the sky; the
    non-keyframe's residual parallax is below the keyframe threshold.
    """

    from frontend.pano_droid.spherical_camera import (
        bearing_to_erp_pixel,
        erp_pixel_to_bearing,
        pixel_grid,
    )
    from geometry.spherical_erp import sample_erp_with_wrap

    single = values.ndim == 2
    stack = values.unsqueeze(0) if single else values
    channels, height, width = (int(value) for value in stack.shape)
    grid = pixel_grid(height, width, dtype=torch.float32)
    bearing = erp_pixel_to_bearing(grid, height, width).reshape(-1, 3)
    source = bearing @ rotation.to(torch.float32).transpose(0, 1)
    pixel = bearing_to_erp_pixel(source, height, width).reshape(1, -1, 2)
    sampled = sample_erp_with_wrap(stack.float().reshape(1, channels, height, width), pixel)[0]
    output = sampled.transpose(0, 1).reshape(channels, height, width).to(values.dtype)
    return output[0] if single else output


def angle_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = torch.nn.functional.normalize(a.double(), dim=-1)
    b = torch.nn.functional.normalize(b.double(), dim=-1)
    return torch.atan2(torch.linalg.cross(a, b, dim=-1).norm(dim=-1), (a * b).sum(dim=-1).clamp(-1.0, 1.0))


def rotation_ransac(
    source: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    *,
    iterations: int,
    inlier_rad: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-point RANSAC for ``target ~ Q source`` followed by a weighted Kabsch refit."""

    count = int(source.shape[0])
    source = torch.nn.functional.normalize(source.double(), dim=-1)
    target = torch.nn.functional.normalize(target.double(), dim=-1)
    weights = weights.double()
    if count < 2:
        return torch.eye(3, dtype=torch.float64), torch.ones(count, dtype=torch.bool)
    best_score = -1.0
    best_inliers = torch.ones(count, dtype=torch.bool)
    for _ in range(max(1, int(iterations))):
        pick = torch.randperm(count, generator=generator)[:2]
        if float(angle_between(source[pick[0]], source[pick[1]])) < 1.0e-2:
            continue
        candidate = weighted_kabsch(source[pick], target[pick], torch.ones(2, dtype=torch.float64))
        inliers = angle_between(source @ candidate.T, target) <= inlier_rad
        score = float(weights[inliers].sum())
        if score > best_score:
            best_score, best_inliers = score, inliers
    if int(best_inliers.sum()) < 2:
        best_inliers = torch.ones(count, dtype=torch.bool)
    rotation = weighted_kabsch(source[best_inliers], target[best_inliers], weights[best_inliers])
    inliers = angle_between(source @ rotation.T, target) <= inlier_rad
    if int(inliers.sum()) >= 2:
        rotation = weighted_kabsch(source[inliers], target[inliers], weights[inliers])
    return rotation, inliers


def _skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [torch.stack([zero, -z, y]), torch.stack([z, zero, -x]), torch.stack([-y, x, zero])]
    )


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    theta = omega.norm()
    k = _skew(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    if float(theta) < 1.0e-8:
        return eye + k + 0.5 * (k @ k)
    return eye + torch.sin(theta) / theta * k + (1.0 - torch.cos(theta)) / theta.square() * (k @ k)


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    vee = 0.5 * torch.stack(
        [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
    )
    sine = vee.norm()
    angle = torch.atan2(sine, ((rotation.trace() - 1.0) * 0.5).clamp(-1.0, 1.0))
    if float(sine) < 1.0e-9:
        return vee
    return vee * (angle / sine)


def spherical_log(base: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    """``Log_base(point)`` as a 3-vector in the tangent plane (norm = geodesic angle)."""

    base = torch.nn.functional.normalize(base, dim=-1)
    point = torch.nn.functional.normalize(point, dim=-1)
    dot = (base * point).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    orthogonal = point - dot * base
    sine = orthogonal.norm(dim=-1, keepdim=True)
    angle = torch.atan2(sine, dot)
    ratio = torch.where(sine > 1.0e-9, angle / sine.clamp_min(1.0e-12), torch.ones_like(sine))
    return orthogonal * ratio


@dataclass
class PoseOnlyResult:
    accepted: bool
    relative_c2w: torch.Tensor  # 4x4, frame camera expressed in host camera (host local units)
    inliers: int
    median_residual_deg: float
    reason: str


def spherical_pose_only_ba(
    host_points: torch.Tensor,
    frame_bearings: torch.Tensor,
    initial_rotation: torch.Tensor,
    *,
    iterations: int,
    robust_width_deg: float,
    inlier_threshold_deg: float,
    min_inliers: int,
    max_median_residual_deg: float,
    initial_translation: torch.Tensor | None = None,
) -> PoseOnlyResult:
    """Relative pose ``T = [R | t]`` (frame -> host) from fixed host 3D points.

    Residual ``Log_{b_f}(R^T (X_h - t) / |.|)`` on ``S^2``; right rotation and
    additive translation updates; Cauchy IRLS with ``robust_width_deg``.
    """

    points = host_points.double()
    bearings = torch.nn.functional.normalize(frame_bearings.double(), dim=-1)
    rotation = initial_rotation.double().clone()
    translation = (
        torch.zeros(3, dtype=torch.float64) if initial_translation is None else initial_translation.double().clone()
    )
    width = math.radians(max(float(robust_width_deg), 1.0e-6))

    def residuals(rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
        local = (points - trans) @ rot
        return spherical_log(bearings, local)

    def cost(rot: torch.Tensor, trans: torch.Tensor) -> float:
        angle = residuals(rot, trans).norm(dim=-1)
        return float(torch.log1p((angle / width).square()).sum())

    damping = 1.0e-4
    current = cost(rotation, translation)
    for _ in range(max(1, int(iterations))):

        def stacked(delta: torch.Tensor) -> torch.Tensor:
            rot = rotation @ so3_exp(delta[3:])
            return residuals(rot, translation + delta[:3]).reshape(-1)

        zero = torch.zeros(6, dtype=torch.float64)
        value = stacked(zero)
        jacobian = functorch_guard.jacfwd(stacked)(zero)
        angle = value.reshape(-1, 3).norm(dim=-1)
        weight = (1.0 / (1.0 + (angle / width).square())).repeat_interleave(3)
        hessian = jacobian.T @ (weight[:, None] * jacobian)
        gradient = jacobian.T @ (weight * value)
        improved = False
        for _trial in range(6):
            step = -torch.linalg.solve(hessian + damping * torch.diag(hessian.diagonal().clamp_min(1.0e-12)), gradient)
            candidate_rotation = rotation @ so3_exp(step[3:])
            candidate_translation = translation + step[:3]
            candidate = cost(candidate_rotation, candidate_translation)
            if math.isfinite(candidate) and candidate < current:
                rotation, translation, current = candidate_rotation, candidate_translation, candidate
                damping = max(damping / 3.0, 1.0e-9)
                improved = True
                break
            damping *= 4.0
        if not improved or float(step.norm()) < 1.0e-10:
            break
    angles = residuals(rotation, translation).norm(dim=-1)
    inlier_mask = angles <= math.radians(float(inlier_threshold_deg))
    inliers = int(inlier_mask.sum())
    median = math.degrees(float(angles[inlier_mask].median())) if inliers else float("inf")
    pose = torch.eye(4, dtype=torch.float64)
    pose[:3, :3], pose[:3, 3] = rotation, translation
    accepted = inliers >= int(min_inliers) and median <= float(max_median_residual_deg)
    return PoseOnlyResult(
        accepted=bool(accepted),
        relative_c2w=pose,
        inliers=inliers,
        median_residual_deg=median,
        reason="accepted" if accepted else ("too_few_inliers" if inliers < int(min_inliers) else "residual_too_large"),
    )


def compose_relative_pose(host_global_c2w: torch.Tensor, relative_c2w: torch.Tensor, scale: float) -> torch.Tensor:
    """``G_host o [R_rel | s t_rel]`` (``t_rel`` in host-window local units)."""

    relative = relative_c2w.double().clone()
    relative[:3, 3] = relative[:3, 3] * float(scale)
    return (host_global_c2w.double() @ relative).to(host_global_c2w.dtype)


def interpolate_c2w(first: torch.Tensor, second: torch.Tensor, alpha: float) -> torch.Tensor:
    first_d, second_d = first.double(), second.double()
    delta = so3_log(first_d[:3, :3].T @ second_d[:3, :3])
    pose = torch.eye(4, dtype=torch.float64)
    pose[:3, :3] = first_d[:3, :3] @ so3_exp(float(alpha) * delta)
    pose[:3, 3] = (1.0 - float(alpha)) * first_d[:3, 3] + float(alpha) * second_d[:3, 3]
    return pose.to(first.dtype)


# ---------------------------------------------------------------------------
# Decision and scheduling
# ---------------------------------------------------------------------------


@dataclass
class GateFeatures:
    """Depth-free keypoints of one frame (bearings at detection resolution)."""

    keypoints_xy: torch.Tensor  # Nx2 detector pixels
    descriptors: torch.Tensor  # NxD
    scores: torch.Tensor  # N
    bearing: torch.Tensor  # Nx3
    keypoint_hw: tuple[int, int]

    @property
    def count(self) -> int:
        return int(self.bearing.shape[0])


@dataclass
class KeyframeDecision:
    frame_id: int
    is_keyframe: bool
    reason: str
    gap: int
    matches: int = 0
    covisibility: float = 1.0
    parallax_deg: float = float("nan")
    rotation_deg: float = float("nan")
    score: float = 1.0

    def diagnostics(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "is_keyframe": bool(self.is_keyframe),
            "reason": self.reason,
            "gap": int(self.gap),
            "matches": int(self.matches),
            "covisibility": float(self.covisibility),
            "parallax_deg": float(self.parallax_deg),
            "rotation_deg": float(self.rotation_deg),
        }


MatchFn = Callable[[GateFeatures, GateFeatures], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


@dataclass
class _PendingNonKeyframe:
    frame_id: int
    host_frame_id: int
    features: GateFeatures | None
    host_index: torch.Tensor
    frame_index: torch.Tensor
    rotation: torch.Tensor  # Q with b_f ~ Q b_host
    decision: KeyframeDecision
    timestamp: float = 0.0


@dataclass
class _HostKeyframe:
    frame_id: int
    features: GateFeatures | None
    window_id: int | None = None
    local_pose_c2w: torch.Tensor | None = None
    keypoint_depth: torch.Tensor | None = None  # N, NaN where invalid


@dataclass
class NonKeyframeRecord:
    frame_id: int
    host_frame_id: int
    mode: str  # pose_only | interpolate
    host_window_id: int | None = None
    relative_c2w: torch.Tensor | None = None
    previous_keyframe_id: int | None = None
    next_keyframe_id: int | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


class KeyframeScheduler:
    """Model-free keyframe bookkeeping used by the window frontend."""

    def __init__(self, config: Mapping[str, Any], *, is_heldout: Callable[[int], bool] | None = None) -> None:
        self.config = merge_keyframe_config(config)
        self.mode = self.config["mode"]
        self.enabled = self.mode != "all"
        self.is_heldout = is_heldout or (lambda frame_id: False)
        self.generator = torch.Generator().manual_seed(int(self.config["seed"]))
        self.reset()

    def reset(self) -> None:
        self.last_keyframe_id: int | None = None
        self.frames_since_keyframe = 0
        self.hosts: dict[int, _HostKeyframe] = {}
        self.pending: list[_PendingNonKeyframe] = []
        self.records: dict[int, NonKeyframeRecord] = {}
        self.decisions: dict[int, KeyframeDecision] = {}
        self._awaiting_next: list[int] = []
        self.keyframe_ids: list[int] = []
        self.dropped_frame_ids: list[int] = []

    # -- decision -----------------------------------------------------------

    def decide(self, frame_id: int, features: GateFeatures | None, match_fn: MatchFn | None) -> KeyframeDecision:
        cfg = self.config
        frame = int(frame_id)
        gap = self.frames_since_keyframe + 1 if self.last_keyframe_id is not None else 0
        heldout = bool(self.is_heldout(frame))
        if self.last_keyframe_id is None:
            # The first frame anchors the sequence even if it is a held-out
            # frame (the backend already excludes held-out views from map
            # optimization, as without keyframe gating).
            decision = KeyframeDecision(frame, True, "first_frame", gap)
        elif self.mode == "stride":
            selected = gap >= int(cfg["stride"]) and not heldout
            decision = KeyframeDecision(
                frame,
                selected,
                "stride" if selected else ("heldout_deferred" if heldout else "stride_skip"),
                gap,
            )
            if not selected:
                self._queue_pending(frame, decision, features, match_fn)
        else:
            decision = self._parallax_decision(frame, gap, features, match_fn, heldout)
        if decision.is_keyframe:
            self._accept_keyframe(frame, features)
        else:
            self.frames_since_keyframe = gap
        self.decisions[frame] = decision
        return decision

    def _queue_pending(
        self,
        frame: int,
        decision: KeyframeDecision,
        features: GateFeatures | None,
        match_fn: MatchFn | None,
        *,
        matched: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Queue a non-keyframe for pose-only tracking against the last keyframe."""

        assert self.last_keyframe_id is not None
        host = self.hosts.get(int(self.last_keyframe_id))
        if features is None or host is None or (match_fn is None and matched is None):
            # No matches: tracked as an interpolated frame once the host ran.
            self.pending.append(
                _PendingNonKeyframe(
                    frame_id=frame,
                    host_frame_id=int(self.last_keyframe_id),
                    features=None,
                    host_index=torch.zeros(0, dtype=torch.long),
                    frame_index=torch.zeros(0, dtype=torch.long),
                    rotation=torch.eye(3, dtype=torch.float64),
                    decision=decision,
                )
            )
            return
        if matched is None:
            host_index, frame_index, confidence = match_fn(host.features, features)  # type: ignore[misc]
            keep = confidence >= float(self.config["match_confidence"])
            host_index, frame_index = host_index[keep].cpu(), frame_index[keep].cpu()
            rotation = torch.eye(3, dtype=torch.float64)
            if int(host_index.numel()) >= 2:
                host_bearing = host.features.bearing[host_index].double().cpu()
                rotation, _ = rotation_ransac(
                    host_bearing,
                    features.bearing[frame_index].double().cpu(),
                    solid_angle_weights(host_bearing),
                    iterations=int(self.config["rotation_ransac_iterations"]),
                    inlier_rad=math.radians(float(self.config["rotation_inlier_deg"])),
                    generator=self.generator,
                )
        else:
            host_index, frame_index, rotation = matched
        self.pending.append(
            _PendingNonKeyframe(
                frame_id=frame,
                host_frame_id=int(self.last_keyframe_id),
                features=features,
                host_index=host_index,
                frame_index=frame_index,
                rotation=rotation,
                decision=decision,
            )
        )

    def _parallax_decision(
        self,
        frame: int,
        gap: int,
        features: GateFeatures | None,
        match_fn: MatchFn | None,
        heldout: bool,
    ) -> KeyframeDecision:
        cfg = self.config
        host = self.hosts.get(int(self.last_keyframe_id)) if self.last_keyframe_id is not None else None
        if features is None or host is None or match_fn is None:
            selected = gap >= int(cfg["max_gap"]) and not heldout
            decision = KeyframeDecision(frame, selected, "no_features_max_gap" if selected else "no_features", gap)
            if not selected:
                self._queue_pending(frame, decision, features, match_fn)
            return decision
        host_index, frame_index, confidence = match_fn(host.features, features)
        keep = confidence >= float(cfg["match_confidence"])
        host_index, frame_index = host_index[keep].cpu(), frame_index[keep].cpu()
        host_count = host.features.count
        if host.keypoint_depth is not None:
            # Once the host's window ran, sky / invalid / out-of-range keypoints
            # carry NaN depth: far points show no parallax and would bias the
            # decision towards "redundant", so they are left out.
            host_valid = torch.isfinite(host.keypoint_depth)
            keep_host = host_valid[host_index]
            host_index, frame_index = host_index[keep_host], frame_index[keep_host]
            host_count = int(host_valid.sum())
        matches = int(host_index.numel())
        # Fraction of the keyframe's keypoints still tracked (ORB-SLAM style).
        covisibility = matches / max(1, host_count)
        host_bearing = host.features.bearing[host_index].double().cpu()
        frame_bearing = features.bearing[frame_index].double().cpu()
        rotation = torch.eye(3, dtype=torch.float64)
        parallax = float("nan")
        rotation_deg = float("nan")
        if matches >= 2:
            weights = solid_angle_weights(host_bearing)
            rotation, _ = rotation_ransac(
                host_bearing,
                frame_bearing,
                weights,
                iterations=int(cfg["rotation_ransac_iterations"]),
                inlier_rad=math.radians(float(cfg["rotation_inlier_deg"])),
                generator=self.generator,
            )
            angles = angle_between(host_bearing @ rotation.T, frame_bearing)
            parallax = math.degrees(weighted_quantile(angles, weights, float(cfg["parallax_quantile"])))
            rotation_deg = math.degrees(float(so3_log(rotation).norm()))
        if heldout:
            selected, reason = False, "heldout_deferred"
        elif gap >= int(cfg["max_gap"]):
            selected, reason = True, "max_gap"
        elif matches < int(cfg["min_matches"]):
            selected, reason = True, "weak_tracking"
        elif gap >= int(cfg["min_gap"]) and math.isfinite(parallax) and parallax >= float(cfg["parallax_deg"]):
            selected, reason = True, "parallax"
        elif gap >= int(cfg["min_gap"]) and covisibility < float(cfg["min_covisibility"]):
            selected, reason = True, "covisibility"
        else:
            selected, reason = False, "redundant"
        score = max(
            (parallax / float(cfg["parallax_deg"])) if math.isfinite(parallax) else 0.0,
            (1.0 - covisibility) / max(1.0 - float(cfg["min_covisibility"]), 1.0e-6),
        )
        decision = KeyframeDecision(
            frame,
            selected,
            reason,
            gap,
            matches=matches,
            covisibility=float(covisibility),
            parallax_deg=float(parallax),
            rotation_deg=float(rotation_deg),
            score=float(score),
        )
        if not selected:
            self._queue_pending(frame, decision, features, match_fn, matched=(host_index, frame_index, rotation))
        return decision

    def _accept_keyframe(self, frame: int, features: GateFeatures | None) -> None:
        for frame_id in self._awaiting_next:
            self.records[frame_id].next_keyframe_id = frame
        self._awaiting_next.clear()
        self.hosts[frame] = _HostKeyframe(frame_id=frame, features=features)
        self.last_keyframe_id = frame
        self.frames_since_keyframe = 0
        self.keyframe_ids.append(frame)

    # -- host registration and non-keyframe tracking -------------------------

    def register_host(
        self,
        frame_id: int,
        *,
        window_id: int,
        local_pose_c2w: torch.Tensor,
        keypoint_depth: torch.Tensor | None,
    ) -> None:
        host = self.hosts.get(int(frame_id))
        if host is None or host.window_id is not None:
            return
        host.window_id = int(window_id)
        host.local_pose_c2w = local_pose_c2w.detach().double().cpu()
        host.keypoint_depth = None if keypoint_depth is None else keypoint_depth.detach().double().cpu()

    def host_awaiting_window(self, frame_id: int) -> _HostKeyframe | None:
        """The keyframe's host entry if its first window has not run yet."""

        host = self.hosts.get(int(frame_id))
        return None if host is None or host.window_id is not None else host

    def ready_nonkeyframes(self, *, force: bool = False) -> list[tuple[_PendingNonKeyframe, _HostKeyframe | None]]:
        ready: list[tuple[_PendingNonKeyframe, _HostKeyframe | None]] = []
        remaining: list[_PendingNonKeyframe] = []
        for item in self.pending:
            host = self.hosts.get(int(item.host_frame_id))
            if host is not None and host.window_id is not None:
                ready.append((item, host))
            elif force:
                ready.append((item, host))
            else:
                remaining.append(item)
        self.pending = remaining
        return ready

    def track_nonkeyframe(self, item: _PendingNonKeyframe, host: _HostKeyframe | None) -> NonKeyframeRecord:
        cfg = self.config["pose"]
        diagnostics = dict(item.decision.diagnostics())
        if item.features is None:
            return self._queue_interpolation(item.frame_id, item.host_frame_id, reason="no_features", diagnostics=diagnostics)
        if host is None or host.features is None or host.keypoint_depth is None or host.window_id is None:
            return self._queue_interpolation(item.frame_id, item.host_frame_id, reason="host_unregistered", diagnostics=diagnostics)
        depth = host.keypoint_depth[item.host_index]
        valid = torch.isfinite(depth) & (depth > 0.0)
        if int(valid.sum()) < int(cfg["min_inliers"]):
            return self._queue_interpolation(item.frame_id, item.host_frame_id, reason="too_few_depth_matches", diagnostics=diagnostics)
        points = host.features.bearing[item.host_index[valid]].double().cpu() * depth[valid][:, None]
        bearings = item.features.bearing[item.frame_index[valid]].double().cpu()
        result = spherical_pose_only_ba(
            points,
            bearings,
            item.rotation.T,
            iterations=int(cfg["iterations"]),
            robust_width_deg=float(cfg["robust_width_deg"]),
            inlier_threshold_deg=float(cfg["inlier_threshold_deg"]),
            min_inliers=int(cfg["min_inliers"]),
            max_median_residual_deg=float(cfg["max_median_residual_deg"]),
        )
        diagnostics.update(
            {
                "pose_only_inliers": int(result.inliers),
                "pose_only_median_residual_deg": float(result.median_residual_deg),
                "pose_only_reason": result.reason,
            }
        )
        if not result.accepted:
            return self._queue_interpolation(item.frame_id, item.host_frame_id, reason=result.reason, diagnostics=diagnostics)
        record = NonKeyframeRecord(
            frame_id=item.frame_id,
            host_frame_id=item.host_frame_id,
            mode="pose_only",
            host_window_id=int(host.window_id),
            relative_c2w=result.relative_c2w,
            diagnostics=diagnostics,
        )
        self.records[item.frame_id] = record
        return record

    def _queue_interpolation(
        self,
        frame_id: int,
        host_frame_id: int,
        *,
        reason: str,
        diagnostics: dict[str, Any] | None = None,
    ) -> NonKeyframeRecord:
        next_keyframe = next((value for value in self.keyframe_ids if value > int(frame_id)), None)
        record = NonKeyframeRecord(
            frame_id=int(frame_id),
            host_frame_id=int(host_frame_id),
            mode="interpolate",
            previous_keyframe_id=int(host_frame_id),
            next_keyframe_id=next_keyframe,
            diagnostics={**dict(diagnostics or {}), "interpolation_reason": reason},
        )
        self.records[int(frame_id)] = record
        if next_keyframe is None:
            self._awaiting_next.append(int(frame_id))
        return record

    def prune_hosts(self, keep_last: int = 3) -> None:
        needed = {int(item.host_frame_id) for item in self.pending}
        recent = set(self.keyframe_ids[-max(1, int(keep_last)) :])
        for frame_id in list(self.hosts):
            if frame_id not in needed and frame_id not in recent:
                del self.hosts[frame_id]

    def local_pose(self, record: NonKeyframeRecord) -> torch.Tensor | None:
        """Window-local pose of a tracked non-keyframe (host window units)."""

        host = self.hosts.get(int(record.host_frame_id))
        if record.mode != "pose_only" or host is None or host.local_pose_c2w is None or record.relative_c2w is None:
            return None
        return host.local_pose_c2w @ record.relative_c2w


def resolve_nonkeyframe_poses(
    records: Mapping[int, NonKeyframeRecord],
    base_pose: Callable[[int], torch.Tensor | None],
    window_scale: Callable[[int], float | None],
) -> dict[int, torch.Tensor]:
    """Final global c2w of non-keyframes from the final keyframe poses."""

    output: dict[int, torch.Tensor] = {}
    for frame_id, record in records.items():
        if record.mode == "pose_only" and record.relative_c2w is not None and record.host_window_id is not None:
            host = base_pose(int(record.host_frame_id))
            scale = window_scale(int(record.host_window_id))
            if host is not None and scale is not None and math.isfinite(float(scale)) and float(scale) > 0.0:
                output[int(frame_id)] = compose_relative_pose(host, record.relative_c2w, float(scale))
                continue
        previous_id = record.previous_keyframe_id if record.previous_keyframe_id is not None else record.host_frame_id
        previous = base_pose(int(previous_id))
        following = None if record.next_keyframe_id is None else base_pose(int(record.next_keyframe_id))
        if previous is None:
            continue
        if following is None:
            output[int(frame_id)] = previous.clone()
            continue
        alpha = (int(frame_id) - int(previous_id)) / max(1, int(record.next_keyframe_id) - int(previous_id))
        output[int(frame_id)] = interpolate_c2w(previous, following, alpha)
    return output
