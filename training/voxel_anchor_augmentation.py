"""Config-gated training augmentations for the Stage-3 voxel-anchor refiner.

Two optional additions to ``training/train_spherical_voxel_anchor_refiner.py``
(both default OFF; the legacy Omni360 path never imports their effects):

* **Pose noise** (``train.pose_noise``): the current window's input poses are
  perturbed by a small per-view rotation / translation and a per-window
  translation scale before voxelization, so anchors are built and the error
  encoder's feedback is rendered with poses carrying a BA-like residual.
* **Global map context** (``train.context_mode: map_composite``): anchors from
  earlier windows of the same sequence (same frozen backbone + head +
  voxelizer) are placed into the current window frame with the GT relative
  pose and per-window GT/prediction scale, plus a small Sim(3) noise that
  mimics alignment error.  The context is rendered once at the current
  views and composited under/over the window render exactly like the
  fusion-v2 runtime (``composite_render_layers``: RGB only, the per-anchor
  pooling keeps the window depth/alpha).

Everything here is geometry on :class:`VoxelAnchorObservation`; no module in
this file has trainable parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Mapping

import torch

from backend.pano_gs.fusion_v2 import composite_render_layers
from geometry.pose import relative_c2w
from geometry.sim3 import apply_sim3_to_c2w, sim3_components, sim3_exp, sim3_from_components
from losses.spherical_gaussian_render_loss import latitude_area_weights
from models.per_pixel_gaussian_observation import (
    matrix_to_quaternion,
    normalize_quaternion,
    quaternion_multiply,
)
from models.spherical_voxel_anchor_refiner import (
    VoxelAnchorObservation,
    VoxelAnchorRenderGroup,
    rotate_sh_coefficients,
)

PER_ANCHOR_FIELDS = (
    "base_xyz",
    "xyz",
    "voxel_center",
    "position_latent",
    "base_rotation",
    "rotation",
    "base_log_scales",
    "log_scales",
    "min_scales",
    "max_scales",
    "base_opacity_logit",
    "opacity_logit",
    "base_sh_coefficients",
    "sh_coefficients",
    "static_input",
    "quality",
    "level",
    "voxel_size",
    "grid_coord",
    "member_count",
    "batch_index",
)

CONTEXT_MODES = ("none", "map_composite")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoseNoiseConfig:
    """Input-pose perturbation of the current window (``train.pose_noise``).

    ``rotation_deg``: per-axis std of a right-multiplied rotation per view
    (views 1..S-1; view 0 is the window frame and stays exact).
    ``translation_ratio``: per-axis translation std as a fraction of the
    window's median predicted depth.  ``scale_log_sigma``: std of the log of
    one per-window factor applied to all view translations.
    ``loss_poses``: ``input`` renders the loss at the perturbed poses (what
    the runtime sees after BA); ``clean`` renders it at the unperturbed poses.
    """

    enabled: bool = False
    rotation_deg: float = 0.0
    translation_ratio: float = 0.0
    scale_log_sigma: float = 0.0
    loss_poses: str = "input"
    apply_in_validation: bool = False

    def __post_init__(self) -> None:
        for name in ("rotation_deg", "translation_ratio", "scale_log_sigma"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"train.pose_noise.{name} must be finite and non-negative.")
        if self.loss_poses not in {"input", "clean"}:
            raise ValueError("train.pose_noise.loss_poses must be 'input' or 'clean'.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "PoseNoiseConfig":
        raw = dict(value or {})
        return cls(
            enabled=bool(raw.get("enabled", False)),
            rotation_deg=float(raw.get("rotation_deg", 0.0)),
            translation_ratio=float(raw.get("translation_ratio", 0.0)),
            scale_log_sigma=float(raw.get("scale_log_sigma", 0.0)),
            loss_poses=str(raw.get("loss_poses", "input")).lower(),
            apply_in_validation=bool(raw.get("apply_in_validation", False)),
        )

    @property
    def active(self) -> bool:
        return bool(self.enabled) and (
            self.rotation_deg > 0.0 or self.translation_ratio > 0.0 or self.scale_log_sigma > 0.0
        )


@dataclass(frozen=True)
class ContextConfig:
    """Global-map context simulation (``train.context`` + ``train.context_mode``)."""

    mode: str = "none"
    rotation_noise_deg: float = 0.5
    translation_noise_ratio: float = 0.01
    scale_log_sigma: float = 0.02
    max_anchors: int = 400_000
    refine_with_model: bool = False
    loss_target: str = "composite"
    context_view_loss_weight: float = 0.0
    context_view_max_views: int = 2
    min_scale_pixels: int = 256

    def __post_init__(self) -> None:
        if self.mode not in CONTEXT_MODES:
            raise ValueError(f"train.context_mode must be one of {CONTEXT_MODES}, got {self.mode!r}.")
        if self.loss_target not in {"window", "composite"}:
            raise ValueError("train.context.loss_target must be 'window' or 'composite'.")
        for name in ("rotation_noise_deg", "translation_noise_ratio", "scale_log_sigma", "context_view_loss_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"train.context.{name} must be finite and non-negative.")
        if int(self.max_anchors) <= 0:
            raise ValueError("train.context.max_anchors must be positive.")

    @classmethod
    def from_train_config(cls, train_cfg: Mapping[str, Any] | None) -> "ContextConfig":
        train_cfg = dict(train_cfg or {})
        raw = dict(train_cfg.get("context", {}) or {})
        return cls(
            mode=str(train_cfg.get("context_mode", "none")).lower(),
            rotation_noise_deg=float(raw.get("rotation_noise_deg", 0.5)),
            translation_noise_ratio=float(raw.get("translation_noise_ratio", 0.01)),
            scale_log_sigma=float(raw.get("scale_log_sigma", 0.02)),
            max_anchors=int(raw.get("max_anchors", 400_000)),
            refine_with_model=bool(raw.get("refine_with_model", False)),
            loss_target=str(raw.get("loss_target", "composite")).lower(),
            context_view_loss_weight=float(raw.get("context_view_loss_weight", 0.0)),
            context_view_max_views=int(raw.get("context_view_max_views", 2)),
            min_scale_pixels=int(raw.get("min_scale_pixels", 256)),
        )

    @property
    def enabled(self) -> bool:
        return self.mode == "map_composite"


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------


def rotation_from_axis_angle(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation ``...x3 -> ...x3x3`` via the Sim(3) exponential."""

    zeros = omega.new_zeros(*omega.shape[:-1], 3)
    delta = torch.cat([zeros, omega, omega.new_zeros(*omega.shape[:-1], 1)], dim=-1)
    return sim3_exp(delta)[..., :3, :3]


def median_depth_ratio(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
    valid: torch.Tensor,
    *,
    min_pixels: int = 256,
) -> torch.Tensor:
    """Per-batch ``median(numerator / denominator)`` over valid pixels; 1 as fallback.

    Inputs are ``BxSx1xHxW`` (or any ``Bx...``).  Used for the detached
    GT-to-prediction scale of a window (``numerator`` = GT radial depth).
    """

    batch = int(numerator.shape[0])
    out = torch.ones(batch, device=numerator.device, dtype=torch.float32)
    num = numerator.float().reshape(batch, -1)
    den = denominator.float().reshape(batch, -1)
    mask = valid.bool().reshape(batch, -1) & torch.isfinite(num) & torch.isfinite(den) & (num > 0) & (den > 0)
    for index in range(batch):
        selected = mask[index]
        if int(selected.sum()) >= int(min_pixels):
            out[index] = torch.median(num[index][selected] / den[index][selected])
    return out.detach()


def median_valid_depth(depth: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-batch median of positive finite depth over ``valid``; 1 as fallback."""

    batch = int(depth.shape[0])
    flat = depth.float().reshape(batch, -1)
    mask = valid.bool().reshape(batch, -1) & torch.isfinite(flat) & (flat > 0)
    out = torch.ones(batch, device=depth.device, dtype=torch.float32)
    for index in range(batch):
        if bool(mask[index].any()):
            out[index] = torch.median(flat[index][mask[index]])
    return out.detach()


def _normal(shape: tuple[int, ...], generator: torch.Generator | None) -> torch.Tensor:
    return torch.randn(shape, generator=generator, dtype=torch.float64)


def perturb_window_poses(
    poses_c2w: torch.Tensor,
    config: PoseNoiseConfig,
    *,
    depth_scale: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return ``BxSx4x4`` poses with BA-like noise relative to view 0.

    The noise acts on poses expressed in the view-0 frame (the frame the
    voxelizer uses); view 0 itself is unchanged.  Random numbers are drawn
    on the CPU from ``generator`` so runs are reproducible on any device.
    """

    if poses_c2w.ndim != 4 or tuple(poses_c2w.shape[-2:]) != (4, 4):
        raise ValueError("poses_c2w must have shape BxSx4x4.")
    if not config.active:
        return poses_c2w
    batch, views = int(poses_c2w.shape[0]), int(poses_c2w.shape[1])
    work = poses_c2w.double()
    anchor = work[:, :1]
    local = relative_c2w(work, anchor.expand_as(work))
    omega = _normal((batch, views, 3), generator) * math.radians(float(config.rotation_deg))
    translation = _normal((batch, views, 3), generator) * float(config.translation_ratio)
    translation = translation * depth_scale.detach().double().cpu().view(batch, 1, 1)
    log_scale = _normal((batch, 1, 1), generator) * float(config.scale_log_sigma)
    omega[:, 0] = 0.0
    translation[:, 0] = 0.0
    rotation = rotation_from_axis_angle(omega.to(work.device))
    noisy = local.clone()
    noisy[..., :3, :3] = local[..., :3, :3] @ rotation
    noisy[..., :3, 3] = local[..., :3, 3] * torch.exp(log_scale.to(work.device)) + translation.to(work.device)
    noisy[:, 0] = local[:, 0]
    return (anchor @ noisy).to(poses_c2w.dtype)


def sample_sim3_noise(
    batch: int,
    *,
    rotation_deg: float,
    translation_std: torch.Tensor,
    scale_log_sigma: float,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``Bx4x4`` Sim(3) noise ``x -> s R x + t`` around the window origin."""

    omega = _normal((batch, 3), generator) * math.radians(float(rotation_deg))
    translation = _normal((batch, 3), generator) * translation_std.detach().double().cpu().view(batch, 1)
    scale = torch.exp(_normal((batch,), generator) * float(scale_log_sigma))
    rotation = rotation_from_axis_angle(omega)
    return sim3_from_components(scale, rotation, translation).to(device=device, dtype=dtype)


def context_to_current_sim3(
    context_view0_c2w_in_current: torch.Tensor,
    context_scale: torch.Tensor,
    current_scale: torch.Tensor,
) -> torch.Tensor:
    """Sim(3) mapping a context window's predicted frame into the current one.

    Both windows' predicted frames are their own view-0 camera frames, with
    metric scale ``s = median(GT depth / predicted depth)``.  With ``G`` the
    GT pose of the context view 0 in the current GT frame (current view 0 =
    identity): ``x_cur = (s_ctx / s_cur) R_G x_ctx + t_G / s_cur``.
    """

    pose = context_view0_c2w_in_current.float()
    rotation = pose[..., :3, :3]
    scale = context_scale.float().to(pose.device) / current_scale.float().to(pose.device).clamp_min(1.0e-8)
    translation = pose[..., :3, 3] / current_scale.float().to(pose.device).clamp_min(1.0e-8)[..., None]
    return sim3_from_components(scale, rotation, translation)


# ---------------------------------------------------------------------------
# Anchor-set operations
# ---------------------------------------------------------------------------


def select_anchors(observation: VoxelAnchorObservation, indices: torch.Tensor) -> VoxelAnchorObservation:
    """Keep the anchors at ``indices`` (provenance must already be dropped)."""

    if int(observation.membership.anchor_index.numel()) > 0:
        raise ValueError("select_anchors expects an observation without membership (detach_for_backend).")
    indices = indices.to(device=observation.xyz.device, dtype=torch.long)
    return replace(
        observation,
        **{name: getattr(observation, name).index_select(0, indices) for name in PER_ANCHOR_FIELDS},
    )


def concat_anchor_observations(observations: list[VoxelAnchorObservation]) -> VoxelAnchorObservation:
    """Concatenate provenance-free anchor sets of the same batch layout.

    ``local_poses_c2w`` / ``frame_ids`` of the result are the per-window
    poses concatenated along the view axis (used only to locate views).
    """

    if not observations:
        raise ValueError("Need at least one anchor observation to concatenate.")
    first = observations[0]
    for item in observations:
        if item.batch_size != first.batch_size or tuple(item.image_size) != tuple(first.image_size):
            raise ValueError("Context anchor sets must share batch size and image size.")
        if int(item.membership.anchor_index.numel()) > 0:
            raise ValueError("concat_anchor_observations expects provenance-free observations.")
    if len(observations) == 1:
        return first
    values = {
        name: torch.cat([getattr(item, name) for item in observations], dim=0) for name in PER_ANCHOR_FIELDS
    }
    return replace(
        first,
        **values,
        local_poses_c2w=torch.cat([item.local_poses_c2w for item in observations], dim=1),
        frame_ids=torch.cat([item.frame_ids for item in observations], dim=1),
    )


def cap_anchors_per_batch(observation: VoxelAnchorObservation, max_anchors: int) -> VoxelAnchorObservation:
    """Keep at most ``max_anchors`` anchors per batch item (highest opacity first)."""

    keep: list[torch.Tensor] = []
    capped = False
    for batch_index in range(observation.batch_size):
        indices = observation.indices_for_batch(batch_index)
        if int(indices.numel()) > int(max_anchors):
            order = torch.argsort(observation.opacity_logit[indices, 0], descending=True)
            indices = indices[order[: int(max_anchors)]]
            capped = True
        keep.append(indices)
    if not capped:
        return observation
    return select_anchors(observation, torch.cat(keep))


def transform_anchor_observation(
    observation: VoxelAnchorObservation,
    transform: torch.Tensor,
) -> VoxelAnchorObservation:
    """Apply one Sim(3) ``Bx4x4`` per batch item to a provenance-free anchor set.

    Positions/voxel centres map as ``s R x + t``; Gaussian rotations are
    left-multiplied by ``R``; scales, scale bounds and voxel sizes scale by
    ``s``; RGB SH coefficients are rotated into the new frame; and the
    per-view ``local_poses_c2w`` move with the anchors.  ``position_latent``
    and ``grid_coord`` keep their old meaning (context anchors are only
    rendered, never refined after the transform).
    """

    observation = observation.detach_for_backend()
    batch = observation.batch_size
    if tuple(transform.shape) != (batch, 4, 4):
        raise ValueError(f"transform must have shape {(batch, 4, 4)}, got {tuple(transform.shape)}.")
    dtype = observation.xyz.dtype
    transform = transform.to(device=observation.xyz.device, dtype=torch.float32)
    scale, rotation, translation = sim3_components(transform)
    poses = apply_sim3_to_c2w(transform[:, None], observation.local_poses_c2w.float()).to(
        observation.local_poses_c2w.dtype
    )
    if observation.num_anchors == 0:
        return replace(observation, local_poses_c2w=poses)
    index = observation.batch_index
    s = scale[index].to(dtype)[:, None]
    r = rotation[index].to(dtype)
    t = translation[index].to(dtype)

    def points(value: torch.Tensor) -> torch.Tensor:
        return s * torch.einsum("nij,nj->ni", r, value) + t

    q = matrix_to_quaternion(rotation).to(dtype)[index]
    base_sh = observation.base_sh_coefficients.clone()
    sh = observation.sh_coefficients.clone()
    for batch_index in range(batch):
        mask = index == batch_index
        if bool(mask.any()):
            base_sh[mask] = rotate_sh_coefficients(base_sh[mask], rotation[batch_index], degree=2)
            sh[mask] = rotate_sh_coefficients(sh[mask], rotation[batch_index], degree=2)
    log_s = torch.log(s.clamp_min(1.0e-12))
    return replace(
        observation,
        base_xyz=points(observation.base_xyz),
        xyz=points(observation.xyz),
        voxel_center=points(observation.voxel_center),
        base_rotation=normalize_quaternion(quaternion_multiply(q, observation.base_rotation)),
        rotation=normalize_quaternion(quaternion_multiply(q, observation.rotation)),
        base_log_scales=observation.base_log_scales + log_s,
        log_scales=observation.log_scales + log_s,
        min_scales=observation.min_scales * s,
        max_scales=observation.max_scales * s,
        voxel_size=observation.voxel_size * s,
        base_sh_coefficients=base_sh,
        sh_coefficients=sh,
        local_poses_c2w=poses,
    )


def with_render_poses(observation: VoxelAnchorObservation, poses_c2w: torch.Tensor) -> VoxelAnchorObservation:
    """Same anchors, rendered at other ``BxSx4x4`` cameras (window frame)."""

    batch, views = int(poses_c2w.shape[0]), int(poses_c2w.shape[1])
    if batch != observation.batch_size:
        raise ValueError("Render poses must match the anchor batch size.")
    frame_ids = torch.arange(views, device=poses_c2w.device, dtype=torch.long).view(1, views).expand(batch, views)
    return replace(
        observation,
        local_poses_c2w=poses_c2w.to(device=observation.xyz.device, dtype=observation.local_poses_c2w.dtype),
        frame_ids=frame_ids.to(observation.frame_ids.device).contiguous(),
    )


# ---------------------------------------------------------------------------
# Context map, compositing and losses
# ---------------------------------------------------------------------------


@dataclass
class ContextLayers:
    """Context map rendered at fixed cameras (no gradient)."""

    rgb: torch.Tensor
    depth: torch.Tensor
    alpha: torch.Tensor


@dataclass
class ContextMap:
    """Context anchors in the current window frame plus optional loss views."""

    anchors: VoxelAnchorObservation
    view_poses: torch.Tensor | None = None
    view_images: torch.Tensor | None = None
    view_valid: torch.Tensor | None = None
    metrics: dict[str, float] = field(default_factory=dict)


def layers_from_render(group: VoxelAnchorRenderGroup) -> ContextLayers:
    return ContextLayers(
        rgb=group.rendered.detach(),
        depth=group.depth.detach(),
        alpha=group.alpha.detach(),
    )


def composite_with_context(group: VoxelAnchorRenderGroup, context: ContextLayers) -> torch.Tensor:
    """Window render composited with the context layers (fusion-v2 runtime rule)."""

    return composite_render_layers(
        group.rendered,
        group.depth,
        group.alpha,
        context.rgb.to(group.rendered),
        context.depth.to(group.rendered),
        context.alpha.to(group.rendered),
    )


def rendered_depth_gt_loss(
    rendered_depth: torch.Tensor,
    rendered_alpha: torch.Tensor,
    gt_depth: torch.Tensor,
    gt_valid: torch.Tensor,
    gt_scale: torch.Tensor,
    *,
    alpha_threshold: float = 0.5,
    min_pixels: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Area-weighted ``|log D_render - log(D_gt / s)|`` and its AbsRel.

    ``gt_scale`` (``B``, detached) expresses GT radial depth in the
    prediction scale, so the term supervises shape and never fights the
    backbone scale the poses use.  Pixels need GT validity and rendered
    alpha above ``alpha_threshold``.
    """

    if tuple(rendered_depth.shape) != tuple(gt_depth.shape):
        raise ValueError("rendered_depth and gt_depth must both be BxSx1xHxW.")
    batch = int(rendered_depth.shape[0])
    depth = rendered_depth.float()
    target = gt_depth.float().to(depth.device) / gt_scale.float().to(depth.device).view(batch, 1, 1, 1, 1).clamp_min(1.0e-8)
    valid = (
        gt_valid.bool().to(depth.device)
        & (target > 0)
        & torch.isfinite(target)
        & torch.isfinite(depth)
        & (depth > 0)
        & (rendered_alpha.detach().float() > float(alpha_threshold))
    )
    zero = depth.sum() * 0.0
    if int(valid.sum()) < int(min_pixels):
        return zero, zero.detach()
    area = latitude_area_weights(depth.shape[-2], depth.shape[-1], device=depth.device, dtype=depth.dtype)
    weight = valid.to(depth.dtype) * area.view(1, 1, 1, *area.shape[-2:])
    denominator = weight.sum().clamp_min(1.0e-8)
    log_error = (torch.log(depth.clamp_min(1.0e-4)) - torch.log(target.clamp_min(1.0e-4))).abs()
    loss = (log_error * weight).sum() / denominator
    with torch.no_grad():
        absrel = ((depth - target).abs() / target.clamp_min(1.0e-4) * weight).sum() / denominator
    return loss, absrel
