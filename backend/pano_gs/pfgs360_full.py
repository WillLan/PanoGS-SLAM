"""Panoramic PFGS360 backend primitives.

This module is deliberately independent from the SLAM orchestrator.  It ports
the depth-inlier-aware (DIA) geometry used by PFGS360 to ray-depth panoramic
images while preserving horizontal wrap at the longitude seam.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

from frontend.pano_droid.spherical_camera import (
    bearing_to_erp_pixel,
    erp_pixel_to_bearing,
    pixel_grid,
)
from geometry.pose import invert_c2w
from backend.pano_gs.fusion_v2 import (
    ActiveSetConfig,
    FusionV2Config,
    FusionV2LifecycleConfig,
    MultiViewConsistencyConfig,
    WorldVoxelFusionConfig,
    capacity_score as world_voxel_capacity_score,
    erp_solid_angle_weight,
    free_space_carve_mask,
    high_error_mask,
    select_active_rows,
    select_extra_views,
    admission_maps as fusion_v2_admission_maps,
    lifecycle_prune_mask as fusion_v2_lifecycle_prune_mask,
    select_covisible_frames as fusion_v2_select_covisible_frames,
)


@dataclass(frozen=True)
class PFGS360DIAConfig:
    tangent_threshold: float = 0.008
    depth_relative_threshold: float = 0.05
    blur_threshold: float = 0.5
    min_depth: float = 0.1
    max_depth: float = 50.0
    gncc_radius: int = 2


def pfgs360_spherical_weight(
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    sine_weight: float = 0.8,
    floor: float = 0.2,
) -> torch.Tensor:
    rows = torch.arange(height, device=device, dtype=dtype) + 0.5
    weight = float(sine_weight) * torch.sin(rows * math.pi / float(height))
    weight = weight + float(floor)
    return weight.view(1, height, 1).expand(1, height, width)


def pfgs360_photometric_loss(
    render: torch.Tensor,
    target: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    l1_weight: float = 0.8,
    dssim_weight: float = 0.2,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """PFGS360 spherical 0.8 L1 + 0.2 DSSIM objective."""

    if render.shape != target.shape or render.ndim != 3:
        raise ValueError("PFGS360 photometric tensors must be matching CxHxW")
    _, height, width = render.shape
    weight = pfgs360_spherical_weight(
        height,
        width,
        device=render.device,
        dtype=render.dtype,
    )
    if mask is not None:
        valid = mask.to(device=render.device, dtype=render.dtype)
        if valid.ndim == 2:
            valid = valid.unsqueeze(0)
        weight = weight * valid
    denom = weight.sum().clamp_min(1.0e-8)
    l1 = ((render - target).abs().mean(dim=0, keepdim=True) * weight).sum() / denom

    radius = 1

    def padded(value: torch.Tensor) -> torch.Tensor:
        value = F.pad(value.unsqueeze(0), (radius, radius, 0, 0), mode="circular")
        return F.pad(value, (0, 0, radius, radius), mode="replicate")

    x, y = padded(render), padded(target)
    mu_x = F.avg_pool2d(x, 3, stride=1)
    mu_y = F.avg_pool2d(y, 3, stride=1)
    var_x = F.avg_pool2d(x.square(), 3, stride=1) - mu_x.square()
    var_y = F.avg_pool2d(y.square(), 3, stride=1) - mu_y.square()
    cov = F.avg_pool2d(x * y, 3, stride=1) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)
    ).clamp_min(1.0e-8)
    dssim_map = ((1.0 - ssim.clamp(-1.0, 1.0)) * 0.5).mean(
        dim=1, keepdim=True
    )[0]
    dssim = (dssim_map * weight).sum() / denom
    total = float(l1_weight) * l1 + float(dssim_weight) * dssim
    return total, {"l1": l1.detach(), "dssim": dssim.detach()}


def _as_depth(depth: torch.Tensor) -> torch.Tensor:
    value = depth
    if value.ndim == 4:
        value = value[0]
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.ndim != 3 or int(value.shape[0]) != 1:
        raise ValueError(f"Expected ray depth 1xHxW, got {tuple(depth.shape)}")
    return value


def sample_erp_with_wrap(
    image: torch.Tensor,
    pixels_xy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly sample an ERP tensor with longitude wrap and latitude clamp."""

    value = image
    if value.ndim == 4:
        value = value[0]
    if value.ndim == 2:
        value = value.unsqueeze(0)
    if value.ndim != 3 or pixels_xy.shape[-1] != 2:
        raise ValueError("ERP sampling expects CxHxW and ...x2 pixels")
    channels, height, width = value.shape
    x = torch.remainder(pixels_xy[..., 0], float(width))
    y_raw = pixels_xy[..., 1]
    valid = torch.isfinite(x) & torch.isfinite(y_raw) & (y_raw >= 0.0) & (
        y_raw <= float(height - 1)
    )
    y = y_raw.clamp(0.0, float(height - 1))
    x0 = torch.floor(x).long()
    x1 = torch.remainder(x0 + 1, width)
    y0 = torch.floor(y).long()
    y1 = (y0 + 1).clamp(max=height - 1)
    wx = (x - x0.to(x.dtype)).unsqueeze(0)
    wy = (y - y0.to(y.dtype)).unsqueeze(0)
    flat = value.reshape(channels, -1)

    def gather(ix: torch.Tensor, iy: torch.Tensor) -> torch.Tensor:
        index = (iy * width + ix).reshape(-1)
        return flat.index_select(1, index).reshape(channels, *ix.shape)

    v00 = gather(x0, y0)
    v10 = gather(x1, y0)
    v01 = gather(x0, y1)
    v11 = gather(x1, y1)
    sampled = (1.0 - wx) * (1.0 - wy) * v00
    sampled = sampled + wx * (1.0 - wy) * v10
    sampled = sampled + (1.0 - wx) * wy * v01 + wx * wy * v11
    sampled = torch.where(valid.unsqueeze(0), sampled, torch.zeros_like(sampled))
    return sampled, valid


def _world_points(depth: torch.Tensor, c2w: torch.Tensor) -> torch.Tensor:
    depth_1 = _as_depth(depth)
    height, width = int(depth_1.shape[-2]), int(depth_1.shape[-1])
    grid = pixel_grid(
        height,
        width,
        device=depth_1.device,
        dtype=depth_1.dtype,
    ).view(height, width, 2)
    bearing = erp_pixel_to_bearing(grid, height, width)
    points_cam = bearing * depth_1[0].unsqueeze(-1)
    rotation = c2w[:3, :3].to(points_cam)
    translation = c2w[:3, 3].to(points_cam)
    return torch.einsum("ij,hwj->hwi", rotation, points_cam) + translation


def warp_reference_to_current(
    current_depth: torch.Tensor,
    current_c2w: torch.Tensor,
    reference: torch.Tensor,
    reference_c2w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warp a reference ERP tensor into the current view using ray depth."""

    depth = _as_depth(current_depth)
    height, width = int(depth.shape[-2]), int(depth.shape[-1])
    world = _world_points(depth, current_c2w)
    ref_w2c = invert_c2w(reference_c2w.to(world))
    ref_cam = torch.einsum("ij,hwj->hwi", ref_w2c[:3, :3], world) + ref_w2c[:3, 3]
    ref_ray_depth = torch.linalg.norm(ref_cam, dim=-1).clamp_min(1.0e-8)
    ref_bearing = ref_cam / ref_ray_depth.unsqueeze(-1)
    pixels = bearing_to_erp_pixel(ref_bearing, height, width)
    warped, valid = sample_erp_with_wrap(reference.to(depth), pixels)
    valid = valid & torch.isfinite(ref_ray_depth)
    return warped, valid, ref_ray_depth.unsqueeze(0)


def panoramic_pair_consistency(
    current_depth: torch.Tensor,
    current_c2w: torch.Tensor,
    reference_depth: torch.Tensor,
    reference_c2w: torch.Tensor,
    *,
    config: PFGS360DIAConfig | None = None,
) -> torch.Tensor:
    """Official-style tangent/depth consistency for panoramic ray depth."""

    cfg = config or PFGS360DIAConfig()
    depth = _as_depth(current_depth)
    ref_depth, projection_valid, projected_ref_depth = warp_reference_to_current(
        depth, current_c2w, _as_depth(reference_depth), reference_c2w
    )
    height, width = int(depth.shape[-2]), int(depth.shape[-1])
    grid = pixel_grid(height, width, device=depth.device, dtype=depth.dtype).view(
        height, width, 2
    )
    current_bearing = erp_pixel_to_bearing(grid, height, width)

    current_world = _world_points(depth, current_c2w.to(depth))
    ref_w2c = invert_c2w(reference_c2w.to(depth))
    projected_ref_cam = (
        torch.einsum("ij,hwj->hwi", ref_w2c[:3, :3], current_world)
        + ref_w2c[:3, 3]
    )
    projected_ref_bearing = F.normalize(projected_ref_cam, dim=-1, eps=1.0e-8)
    reference_points_cam = projected_ref_bearing * ref_depth[0].unsqueeze(-1)
    reference_pose = reference_c2w.to(depth)
    world_from_reference = (
        torch.einsum(
            "ij,hwj->hwi", reference_pose[:3, :3], reference_points_cam
        )
        + reference_pose[:3, 3]
    )
    current_w2c = invert_c2w(current_c2w.to(depth))
    reproj_cam = (
        torch.einsum("ij,hwj->hwi", current_w2c[:3, :3], world_from_reference)
        + current_w2c[:3, 3]
    )
    reproj_depth = torch.linalg.norm(reproj_cam, dim=-1).clamp_min(1.0e-8)
    reproj_bearing = reproj_cam / reproj_depth.unsqueeze(-1)
    dot = (current_bearing * reproj_bearing).sum(dim=-1).clamp(-1.0, 1.0)
    tangent = 2.0 * torch.sqrt(
        ((1.0 - dot).clamp_min(0.0) / (1.0 + dot).clamp_min(1.0e-8))
    )
    current_rel = (reproj_depth - depth[0]).abs() / depth[0].clamp_min(1.0e-8)
    reference_rel = (ref_depth[0] - projected_ref_depth[0]).abs() / projected_ref_depth[
        0
    ].clamp_min(1.0e-8)
    valid = (
        projection_valid
        & torch.isfinite(depth[0])
        & torch.isfinite(ref_depth[0])
        & (depth[0] >= float(cfg.min_depth))
        & (depth[0] <= float(cfg.max_depth))
        & (ref_depth[0] >= float(cfg.min_depth))
        & (ref_depth[0] <= float(cfg.max_depth))
    )
    return (
        valid
        & (tangent < float(cfg.tangent_threshold))
        & (current_rel < float(cfg.depth_relative_threshold))
        & (reference_rel < float(cfg.depth_relative_threshold))
    ).unsqueeze(0)


def blur_panorama_mask(mask: torch.Tensor, *, threshold: float = 0.5) -> torch.Tensor:
    value = mask.float()
    if value.ndim == 2:
        value = value.unsqueeze(0)
    padded = F.pad(value.unsqueeze(0), (1, 1, 0, 0), mode="circular")
    padded = F.pad(padded, (0, 0, 1, 1), mode="replicate")
    blurred = F.avg_pool2d(padded, kernel_size=3, stride=1)[0]
    return blurred > float(threshold)


def multi_reference_consistency(
    current_depth: torch.Tensor,
    current_c2w: torch.Tensor,
    references: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    config: PFGS360DIAConfig | None = None,
) -> torch.Tensor:
    if len(references) < 2:
        raise ValueError("PFGS360 DIA requires two reference panoramic views")
    cfg = config or PFGS360DIAConfig()
    masks = [
        panoramic_pair_consistency(
            current_depth,
            current_c2w,
            depth,
            pose,
            config=cfg,
        )
        for depth, pose in references[:2]
    ]
    return blur_panorama_mask(masks[0] & masks[1], threshold=cfg.blur_threshold)


def affine_align_depth(
    predicted_depth: torch.Tensor,
    rendered_depth: torch.Tensor,
    mask: torch.Tensor,
    *,
    min_depth: float = 0.1,
    max_depth: float = 50.0,
) -> tuple[torch.Tensor, float, float, int]:
    predicted = _as_depth(predicted_depth).float()
    rendered = _as_depth(rendered_depth).to(predicted)
    valid = mask.bool().to(predicted.device)
    if valid.ndim == 2:
        valid = valid.unsqueeze(0)
    valid = (
        valid
        & torch.isfinite(predicted)
        & torch.isfinite(rendered)
        & (predicted >= float(min_depth))
        & (predicted <= float(max_depth))
        & (rendered >= float(min_depth))
        & (rendered <= float(max_depth))
    )
    count = int(valid.sum().item())
    if count < 2:
        return predicted.clone(), 1.0, 0.0, count
    x = predicted[valid]
    y = rendered[valid]
    x_mean = x.mean()
    y_mean = y.mean()
    variance = (x - x_mean).square().sum().clamp_min(1.0e-8)
    scale = ((x - x_mean) * (y - y_mean)).sum() / variance
    shift = y_mean - scale * x_mean
    if not bool(torch.isfinite(scale)) or float(scale) <= 0.0:
        scale = x.new_tensor(1.0)
        shift = x.new_tensor(0.0)
    aligned = (scale * predicted + shift).clamp(float(min_depth), float(max_depth))
    return aligned, float(scale.item()), float(shift.item()), count


def _local_gncc(a: torch.Tensor, b: torch.Tensor, radius: int) -> torch.Tensor:
    if a.ndim == 3:
        a = a.unsqueeze(0)
    if b.ndim == 3:
        b = b.unsqueeze(0)
    kernel = 2 * int(radius) + 1

    def pad(value: torch.Tensor) -> torch.Tensor:
        value = F.pad(value, (radius, radius, 0, 0), mode="circular")
        return F.pad(value, (0, 0, radius, radius), mode="replicate")

    pa, pb = pad(a), pad(b)
    mean_a = F.avg_pool2d(pa, kernel, stride=1)
    mean_b = F.avg_pool2d(pb, kernel, stride=1)
    mean_ab = F.avg_pool2d(pa * pb, kernel, stride=1)
    var_a = F.avg_pool2d(pa.square(), kernel, stride=1) - mean_a.square()
    var_b = F.avg_pool2d(pb.square(), kernel, stride=1) - mean_b.square()
    cov = mean_ab - mean_a * mean_b
    ncc = cov / torch.sqrt(var_a.clamp_min(1.0e-6) * var_b.clamp_min(1.0e-6))
    return ncc.mean(dim=1, keepdim=True)[0]


def panoramic_patch_better_mask(
    image: torch.Tensor,
    rendered_depth: torch.Tensor,
    aligned_depth: torch.Tensor,
    c2w: torch.Tensor,
    references: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    radius: int = 2,
) -> torch.Tensor:
    """Keep pixels whose aligned-depth warp has better local GNCC."""

    if len(references) < 2:
        raise ValueError("PFGS360 patch filtering requires two reference views")
    current = image if image.ndim == 3 else image[0]
    masks: list[torch.Tensor] = []
    for ref_image, ref_pose in references[:2]:
        rendered_warp, rendered_valid, _ = warp_reference_to_current(
            rendered_depth, c2w, ref_image, ref_pose
        )
        aligned_warp, aligned_valid, _ = warp_reference_to_current(
            aligned_depth, c2w, ref_image, ref_pose
        )
        rendered_score = _local_gncc(current, rendered_warp, radius)
        aligned_score = _local_gncc(current, aligned_warp, radius)
        masks.append(
            (aligned_score > rendered_score)
            & rendered_valid.unsqueeze(0)
            & aligned_valid.unsqueeze(0)
        )
    return masks[0] & masks[1]


def backproject_panorama_depth(
    depth: torch.Tensor,
    image: torch.Tensor,
    c2w: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    depth_1 = _as_depth(depth)
    world = _world_points(depth_1, c2w.to(depth_1))
    rgb = image if image.ndim == 3 else image[0]
    valid = mask.bool()
    if valid.ndim == 3:
        valid = valid[0]
    valid = valid & torch.isfinite(depth_1[0]) & (depth_1[0] > 0.0)
    return world[valid], rgb.permute(1, 2, 0).to(world)[valid]


def voxel_average_points(
    xyz: torch.Tensor,
    rgb: torch.Tensor,
    *,
    voxel_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if int(xyz.shape[0]) == 0:
        return xyz, rgb, torch.zeros(0, 3, device=xyz.device, dtype=torch.long)
    keys = torch.round(xyz / float(voxel_size)).long()
    unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
    count = torch.bincount(inverse, minlength=int(unique.shape[0])).to(xyz).unsqueeze(1)
    xyz_sum = torch.zeros(unique.shape[0], 3, device=xyz.device, dtype=xyz.dtype)
    rgb_sum = torch.zeros(unique.shape[0], 3, device=rgb.device, dtype=rgb.dtype)
    xyz_sum.index_add_(0, inverse, xyz)
    rgb_sum.index_add_(0, inverse, rgb)
    return xyz_sum / count, rgb_sum / count.to(rgb), unique


class PFGS360FullBackend:
    """Strict PFGS360 CAMERA -> DIA -> JOINT transaction."""

    PARAMETER_LRS = {
        "xyz": 1.6e-4,
        "features": 2.5e-3,
        "sh_rest": 1.25e-4,
        "opacity_logit": 5.0e-2,
        "scaling": 5.0e-3,
        "rotation": 1.0e-3,
    }

    def __init__(
        self,
        mapper,
        settings: dict | None = None,
        *,
        refined_anchor_update: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.mapper = mapper
        self.map = mapper.map
        self.settings = dict(settings or {})
        self.cfg = PFGS360DIAConfig(
            tangent_threshold=float(self.settings.get("tangent_threshold", 0.008)),
            depth_relative_threshold=float(
                self.settings.get("depth_relative_threshold", 0.05)
            ),
            blur_threshold=float(self.settings.get("blur_threshold", 0.5)),
            min_depth=float(self.settings.get("min_depth", 0.1)),
            max_depth=float(self.settings.get("max_depth", 50.0)),
            gncc_radius=int(self.settings.get("gncc_radius", 2)),
        )
        self.device = self.map.xyz.device
        self.dtype = self.map.xyz.dtype
        self.refined_anchor_update = refined_anchor_update
        self.gaussian_update_scope = str(
            self.settings.get("gaussian_update_scope", "all")
        ).strip().lower()
        if self.gaussian_update_scope == "official_full_tensor":
            self.gaussian_update_scope = "all"
        if self.gaussian_update_scope not in {
            "all",
            "sampled_view_visible",
            "all_render_contributors",
            "recent_owner_chunks",
        }:
            raise ValueError(
                "PFGS360 gaussian_update_scope must be 'all', "
                "'sampled_view_visible', 'all_render_contributors', or "
                "'recent_owner_chunks'"
            )
        self.active_owner_window_ids = tuple(
            dict.fromkeys(
                int(value)
                for value in self.settings.get(
                    "active_owner_window_ids", ()
                )
            )
        )
        if (
            self.gaussian_update_scope == "recent_owner_chunks"
            and not self.active_owner_window_ids
        ):
            raise ValueError(
                "recent_owner_chunks requires active_owner_window_ids"
            )
        self.visibility_threshold = float(
            self.settings.get("visibility_threshold", 0.0)
        )
        if not math.isfinite(self.visibility_threshold) or self.visibility_threshold < 0.0:
            raise ValueError("PFGS360 visibility_threshold must be finite and non-negative")
        # Upgrade-plan P4 fusion v2; an absent block is disabled.
        self.fusion_v2 = FusionV2Config.from_settings(self.settings)
        # Efficiency plan A' and world-voxel fusion; absent blocks are disabled.
        self.active_set = ActiveSetConfig.from_settings(self.settings)
        self.world_voxel_fusion = WorldVoxelFusionConfig.from_settings(self.settings)
        # FastGS-style multi-view consistency; held-out frames never vote.
        self.multiview = MultiViewConsistencyConfig.from_settings(self.settings)
        self.excluded_frame_ids = {
            int(value) for value in self.settings.get("heldout_frame_ids", ()) or ()
        }
        # world_voxel_fusion.max_owner_window_gap: owner windows this
        # transaction may carve (None: all); computed by the backend.
        # history_sampling (default off): JOINT also draws views from older
        # covisible keyframes (candidates chosen by the backend), weighted
        # towards rarely trained frames; their poses stay frozen.
        history = dict(self.settings.get("history_sampling", {}) or {})
        unknown = sorted(set(history) - {"enabled", "probability", "candidate_windows", "min_window_gap"})
        if unknown:
            raise ValueError(f"Unknown pfgs360.history_sampling keys: {unknown}")
        self.history_sampling_enabled = bool(history.get("enabled", False))
        self.history_probability = float(history.get("probability", 0.8))
        if not 0.0 <= self.history_probability <= 1.0:
            raise ValueError("pfgs360.history_sampling.probability must be in [0, 1]")
        self.history_frame_ids = tuple(
            int(value) for value in self.settings.get("history_frame_ids", ()) or ()
        )
        # frozen_views (default none): ``(observation, c2w)`` pairs of views
        # without a pose parameter (keyframe-gated non-keyframes, chosen by the
        # backend).  They join the uniform JOINT sampling pool and render at
        # the given fixed pose, so their photometric gradient reaches only the
        # Gaussians.  joint_freeze_poses (default false) also freezes every
        # keyframe pose of the JOINT stage.
        self.frozen_observations = []
        self.frozen_poses: dict[int, torch.Tensor] = {}
        for observation, pose in tuple(self.settings.get("frozen_views", ()) or ()):
            frame_id = int(observation.frame_id)
            if frame_id in self.frozen_poses:
                raise ValueError(f"pfgs360 frozen view {frame_id} given twice")
            if frame_id in self.mapper.pose_deltas:
                raise ValueError(f"pfgs360 frozen view {frame_id} is a registered keyframe")
            if frame_id in self.excluded_frame_ids:
                raise ValueError(f"pfgs360 frozen view {frame_id} is a held-out frame")
            self.frozen_observations.append(observation)
            self.frozen_poses[frame_id] = pose.detach()
        self.frozen_observations.sort(key=lambda value: int(value.frame_id))
        self.joint_freeze_poses = bool(self.settings.get("joint_freeze_poses", False))
        # joint_supervise_sky (default false): the INITIAL and JOINT
        # photometric losses also cover sky pixels (the render composites the
        # frozen sky sphere), so scene Gaussians floating in front of the sky
        # are penalized instead of never receiving a photometric signal.
        self.joint_supervise_sky = bool(self.settings.get("joint_supervise_sky", False))
        # opacity_regularizer_scope: "contributors" (default) regularizes every
        # render contributor; "photometric_dominant" only rows whose photometric
        # opacity-logit gradient is larger than the regularizer's own, so the
        # regularizer never sets the Adam direction of weakly observed rows.
        self.opacity_regularizer_scope = str(
            self.settings.get("opacity_regularizer_scope", "contributors")
        ).strip().lower()
        if self.opacity_regularizer_scope not in {"contributors", "photometric_dominant"}:
            raise ValueError(
                "pfgs360.opacity_regularizer_scope must be 'contributors' or 'photometric_dominant'"
            )
        if (
            self.opacity_regularizer_scope == "photometric_dominant"
            and self.gaussian_update_scope != "all_render_contributors"
        ):
            raise ValueError(
                "pfgs360.opacity_regularizer_scope 'photometric_dominant' needs "
                "gaussian_update_scope 'all_render_contributors' (separate photometric backward)"
            )
        # low_opacity_prune (default off): after each transaction delete every
        # Gaussian of the whole map below ``threshold``.
        low_opacity = dict(self.settings.get("low_opacity_prune", {}) or {})
        unknown = sorted(set(low_opacity) - {"enabled", "threshold"})
        if unknown:
            raise ValueError(f"Unknown pfgs360.low_opacity_prune keys: {unknown}")
        self.low_opacity_prune_enabled = bool(low_opacity.get("enabled", False))
        self.low_opacity_prune_threshold = float(low_opacity.get("threshold", 0.005))
        if not 0.0 < self.low_opacity_prune_threshold < 1.0:
            raise ValueError("pfgs360.low_opacity_prune.threshold must be in (0, 1)")
        allowed_owners = self.settings.get("world_voxel_allowed_owner_windows")
        self.allowed_owner_windows: set[int] | None = (
            None if allowed_owners is None else {int(value) for value in allowed_owners}
        )

    @property
    def uses_refined_anchor_growth(self) -> bool:
        return str(self.settings.get("growth_source", "raw_depth")).strip().lower() == (
            "refined_anchor"
        )

    @staticmethod
    def _clip_pose_gradients(
        pose_parameters: list[torch.Tensor],
        clip_value: float,
    ) -> None:
        parameters_with_grad = [
            parameter for parameter in pose_parameters if parameter.grad is not None
        ]
        if parameters_with_grad:
            torch.nn.utils.clip_grad_value_(
                parameters_with_grad,
                float(clip_value),
            )

    def _state_storage_device(self) -> torch.device:
        mode = str(self.settings.get("state_storage_device", "cpu")).strip().lower()
        if mode == "cpu":
            return torch.device("cpu")
        if mode in {"map", "cuda"}:
            if self.device.type != "cuda":
                return self.device
            return self.device
        raise ValueError(
            "PFGS360 state_storage_device must be 'cpu', 'map', or 'cuda'"
        )

    def _snapshot(self, *, stage: str | None = None) -> dict[str, object]:
        state_device = self._state_storage_device()
        state = {
            "map": self.map.pfgs360_topology_snapshot(
                parameter_device=state_device,
            ),
            "poses": {
                int(frame_id): {
                    "base": pose.base_c2w.detach().cpu().clone(),
                    "delta": pose.delta.detach().cpu().clone(),
                }
                for frame_id, pose in self.mapper.pose_deltas.items()
            },
            "moments": {
                key: {
                    field: value.detach().clone() if torch.is_tensor(value) else value
                    for field, value in state.items()
                }
                for key, state in dict(
                    getattr(self.mapper, "_pfgs360_gaussian_moments", {}) or {}
                ).items()
            },
            "joint_steps": int(getattr(self.mapper, "_pfgs360_joint_steps", 0)),
            "official_global_step": int(
                getattr(self.mapper, "_pfgs360_official_global_step", 0)
            ),
            "official_chunk_index": int(
                getattr(self.mapper, "_pfgs360_official_chunk_index", 0)
            ),
            "official_stage": str(
                stage
                if stage is not None
                else getattr(self.mapper, "_pfgs360_official_stage", "idle")
            ),
            "active_sh_degree": int(self.map.active_sh_degree),
            "densification": {
                key: (
                    value.detach().to(state_device).clone()
                    if torch.is_tensor(value)
                    else value
                )
                for key, value in dict(
                    getattr(
                        self.mapper,
                        "_pfgs360_densification_state",
                        {},
                    )
                    or {}
                ).items()
            },
            "torch_rng_state": torch.random.get_rng_state().clone(),
        }
        if torch.cuda.is_available():
            state["cuda_rng_state"] = [
                value.detach().cpu().clone()
                for value in torch.cuda.get_rng_state_all()
            ]
        return state

    def _restore(self, state: dict[str, object]) -> None:
        self.map.restore_pfgs360_topology_snapshot(dict(state["map"]))
        for frame_id, pose_state in dict(state["poses"]).items():
            pose = self.mapper.pose_deltas.get(int(frame_id))
            if pose is None:
                from backend.pano_gs.pose_param import PoseDelta

                pose = PoseDelta(pose_state["base"]).to(self.device)
                self.mapper.pose_deltas[int(frame_id)] = pose
            pose.rebase(pose_state["base"], preserve_delta=False)
            with torch.no_grad():
                pose.delta.copy_(pose_state["delta"].to(pose.delta))
        self.mapper._pfgs360_gaussian_moments = dict(state["moments"])
        self.mapper._pfgs360_joint_steps = int(state["joint_steps"])
        self.mapper._pfgs360_official_global_step = int(
            state.get("official_global_step", 0)
        )
        self.mapper._pfgs360_official_chunk_index = int(
            state.get("official_chunk_index", 0)
        )
        self.mapper._pfgs360_official_stage = str(
            state.get("official_stage", "idle")
        )
        self.map.active_sh_degree = int(
            state.get("active_sh_degree", self.map.active_sh_degree)
        )
        self.mapper._pfgs360_densification_state = dict(
            state.get("densification", {}) or {}
        )
        rng = state.get("torch_rng_state")
        if torch.is_tensor(rng):
            torch.random.set_rng_state(rng.detach().cpu())
        cuda_rng = state.get("cuda_rng_state")
        if isinstance(cuda_rng, list) and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [value.detach().cpu() for value in cuda_rng]
            )
        self.mapper._pending_pfgs360_anchor_admission = None
        self.mapper.optimizer = self.map.make_optimizer(
            lr=float(self.settings.get("fallback_lr", 2.0e-3))
        )

    def _observations(self, frame_ids: list[int] | tuple[int, ...]):
        observations = []
        for frame_id in dict.fromkeys(int(value) for value in frame_ids):
            observation = self.mapper.observations.get(frame_id)
            if observation is not None and frame_id in self.mapper.pose_deltas:
                observations.append(observation)
        observations.sort(key=lambda value: int(value.frame_id))
        return observations

    def _remap_moments(self) -> None:
        mapping = getattr(self.map, "_pfgs360_last_topology_mapping", None)
        moments = dict(getattr(self.mapper, "_pfgs360_gaussian_moments", {}) or {})
        if not torch.is_tensor(mapping) or not moments:
            return
        for name, state in moments.items():
            for field in ("exp_avg", "exp_avg_sq"):
                value = state.get(field)
                if not torch.is_tensor(value) or value.ndim == 0:
                    continue
                state_mapping = mapping.detach().to(
                    device=value.device,
                    dtype=torch.long,
                )
                valid = state_mapping >= 0
                output = value.new_zeros((int(state_mapping.numel()), *value.shape[1:]))
                if bool(valid.any()):
                    output[valid] = value.index_select(0, state_mapping[valid])
                state[field] = output
        self.mapper._pfgs360_gaussian_moments = moments

    def _load_moments(self, optimizer: torch.optim.Optimizer) -> None:
        saved = dict(getattr(self.mapper, "_pfgs360_gaussian_moments", {}) or {})
        for group in optimizer.param_groups:
            name = str(group.get("name", ""))
            if name == "poses" or name not in saved or len(group["params"]) != 1:
                continue
            parameter = group["params"][0]
            source = saved[name]
            if not all(
                not torch.is_tensor(source.get(field))
                or tuple(source[field].shape) == tuple(parameter.shape)
                for field in ("exp_avg", "exp_avg_sq")
            ):
                continue
            optimizer.state[parameter] = {
                field: (
                    value.detach().clone().cpu()
                    if field == "step" and torch.is_tensor(value)
                    else value.detach().clone().to(parameter)
                    if torch.is_tensor(value)
                    else value
                )
                for field, value in source.items()
            }

    def _store_moments(self, optimizer: torch.optim.Optimizer) -> None:
        output: dict[str, dict[str, object]] = {}
        state_device = self._state_storage_device()
        for group in optimizer.param_groups:
            name = str(group.get("name", ""))
            if name == "poses" or len(group["params"]) != 1:
                continue
            parameter = group["params"][0]
            state = optimizer.state.get(parameter)
            if not state:
                continue
            output[name] = {
                field: (
                    value.detach().cpu().clone()
                    if field == "step" and torch.is_tensor(value)
                    else value.detach().to(state_device).clone()
                    if torch.is_tensor(value)
                    else value
                )
                for field, value in state.items()
            }
        self.mapper._pfgs360_gaussian_moments = output

    def _clear_opacity_moments(self, rows: torch.Tensor) -> None:
        state = dict(
            getattr(self.mapper, "_pfgs360_gaussian_moments", {}) or {}
        ).get("opacity_logit")
        if not state:
            return
        for field in ("exp_avg", "exp_avg_sq"):
            value = state.get(field)
            if not torch.is_tensor(value):
                continue
            mask = rows.detach().to(device=value.device, dtype=torch.bool)
            if int(value.shape[0]) == int(mask.numel()):
                value[mask] = 0

    def _pose(self, observation) -> torch.Tensor:
        frozen = self.frozen_poses.get(int(observation.frame_id))
        if frozen is not None:
            return frozen.to(device=self.device, dtype=self.dtype)
        return self.mapper.pose_deltas[int(observation.frame_id)]().to(
            device=self.device, dtype=self.dtype
        )

    def _render(
        self,
        observation,
        *,
        query_values: torch.Tensor | None = None,
        background: torch.Tensor | None = None,
        active_view=None,
    ) -> dict:
        """Render the map, or only ``active_view`` rows (active-set mode).

        With an active view the per-Gaussian outputs (radii, visibility,
        query answers) are scattered back to full map rows so every caller
        keeps map-row semantics; ``viewspace_points`` stays per active row and
        ``active_rows`` records the mapping.
        """

        target = observation.image.to(device=self.device, dtype=self.dtype)
        from backend.pano_gs.adapter import PanoRenderCamera

        render_camera = PanoRenderCamera(
            image_height=int(target.shape[-2]),
            image_width=int(target.shape[-1]),
            c2w=self._pose(observation),
        )
        kwargs = {"query_values": query_values}
        if background is not None:
            kwargs["background"] = background
        package = self.mapper.renderer.render(
            render_camera,
            self.map if active_view is None else active_view,
            **kwargs,
        )
        if active_view is None:
            return package
        rows = active_view.rows
        count = self.map.anchor_count()
        output = dict(package)
        for key in ("radii", "accum_visible", "visibility_filter", "n_touched", "query_answers"):
            value = output.get(key)
            if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == int(rows.numel()):
                full = value.new_zeros((count, *value.shape[1:]))
                full[rows.to(value.device)] = value.detach()
                output[key] = full
        output["active_rows"] = rows
        return output

    def _active_view(self, observations) -> tuple[Any, dict[str, float]]:
        """Select the active visible set over ``observations`` (plan A').

        One no-grad full render per frame accumulates every Gaussian's
        footprint (``radii > 0``) or, with ``selection: dominant``, its
        per-pixel winner weight; the returned row view covers Gaussians whose
        multi-view total exceeds ``active_set.contribution_threshold``.
        """

        if not self.active_set.enabled or not observations:
            return None, {}
        if not hasattr(self.map, "row_view"):
            raise RuntimeError("pfgs360.active_set requires a map with row_view()")
        started = self._profile_clock()
        count = self.map.anchor_count()
        contribution = torch.zeros(count, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            for observation in observations:
                package = self._render(observation)
                key = "radii" if self.active_set.selection == "footprint" else "accum_visible"
                value = package.get(key)
                if not torch.is_tensor(value) or int(value.reshape(count, -1).shape[0]) != count:
                    raise RuntimeError(f"pfgs360.active_set requires per-Gaussian {key}")
                value = torch.nan_to_num(
                    value.detach().reshape(count, -1).float(), nan=0.0, posinf=0.0
                )
                if key == "radii":
                    contribution += (value > 0.0).any(dim=-1).float()
                else:
                    contribution += value.reshape(-1).clamp_min(0.0)
                del package
        rows = select_active_rows(contribution, self.active_set)
        view = self.map.row_view(rows)
        return view, {
            "active_set_gaussians": float(int(rows.numel())),
            "active_set_fraction": float(int(rows.numel()) / max(1, count)),
            "active_set_select_seconds": float(self._profile_clock() - started),
        }

    def _save_recovery_checkpoint(self, stage: str) -> str | None:
        if not bool(self.settings.get("save_recovery_checkpoints", True)):
            return None
        configured = self.settings.get("recovery_checkpoint_dir")
        if configured is None:
            results = (
                self.map.config.get("Results", {})
                if isinstance(self.map.config, dict)
                else {}
            )
            save_dir = str(dict(results or {}).get("save_dir", "")).strip()
            if not save_dir:
                return None
            configured = str(Path(save_dir) / "pfgs360_recovery")
        directory = Path(str(configured))
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "latest.pt"
        temporary = directory / "latest.pt.tmp"
        torch.save(self._snapshot(stage=stage), temporary)
        temporary.replace(path)
        return str(path)

    @staticmethod
    def _owner_state_equal(lhs: dict[str, object], rhs: dict[str, object]) -> bool:
        if bool(lhs.get("enabled", False)) != bool(rhs.get("enabled", False)):
            return False
        for key in ("reference", "current"):
            left = dict(lhs.get(key, {}) or {})
            right = dict(rhs.get(key, {}) or {})
            if set(left) != set(right):
                return False
            if any(not torch.equal(left[owner], right[owner]) for owner in left):
                return False
        return True

    def _profile_clock(self) -> float:
        """``perf_counter`` with an optional CUDA barrier for stage timing.

        ``Runtime.profile_sync_cuda`` (default false) synchronizes so stage
        seconds include queued kernels; it never changes numerical results.
        """

        config = getattr(getattr(self, "map", None), "config", None)
        runtime_cfg = (
            dict(config.get("Runtime", {}) or {})
            if isinstance(config, dict)
            else {}
        )
        device = getattr(self, "device", None)
        if (
            bool(runtime_cfg.get("profile_sync_cuda", False))
            and isinstance(device, torch.device)
            and device.type == "cuda"
        ):
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def _references(self, observations, current) -> list:
        candidates = [
            value
            for value in observations
            if int(value.frame_id) != int(current.frame_id)
        ]
        candidates.sort(
            key=lambda value: (
                abs(int(value.frame_id) - int(current.frame_id)),
                int(value.frame_id),
            )
        )
        return candidates[:2]

    def _invalid_region_mask(self, observation) -> torch.Tensor | None:
        """``Dataset.invalid_mask`` of one observation as 1xHxW bool (True=invalid).

        ``None`` when the observation carries no mask (the default), so every
        caller keeps its original behaviour on the disabled path.
        """

        value = getattr(observation, "invalid_mask", None)
        if value is None:
            return None
        mask = value.to(device=self.device, dtype=torch.bool)
        while mask.ndim > 3:
            mask = mask[0]
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        height, width = (int(item) for item in observation.image.shape[-2:])
        if tuple(mask.shape[-2:]) != (height, width):
            mask = (
                F.interpolate(
                    mask.float().view(1, 1, *mask.shape[-2:]),
                    size=(height, width),
                    mode="nearest",
                )[0]
                >= 0.5
            )
        return mask

    def _photometric_mask(
        self,
        observation,
        mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Remove camera-attached occluder pixels from a photometric mask."""

        invalid = self._invalid_region_mask(observation)
        if invalid is None:
            return mask
        if mask is None:
            return ~invalid
        return mask.to(device=self.device, dtype=torch.bool) & ~invalid

    def _dia_valid_mask(
        self,
        observation,
        aligned_depth: torch.Tensor,
        alpha: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return the DIA computation domain for the selected compatibility mode."""

        valid = (
            torch.isfinite(aligned_depth)
            & (aligned_depth >= self.cfg.min_depth)
            & (aligned_depth <= self.cfg.max_depth)
        )
        invalid_region = self._invalid_region_mask(observation)
        if invalid_region is not None:
            # Camera-attached occluders are never DIA evidence or growth.
            valid &= ~invalid_region
        validity_gate = str(
            self.settings.get("validity_gate", "legacy")
        ).strip().lower()
        official_sky_only = validity_gate == "pfgs360_official_sky_only"
        official_no_semantic_gate = (
            validity_gate == "pfgs360_official_no_semantic_gate"
        )
        sky_mask = observation.sky_mask
        if official_sky_only and sky_mask is None:
            raise RuntimeError(
                "pfgs360_official_sky_only requires a panoramic sky mask"
            )
        if official_sky_only:
            valid &= ~sky_mask.to(device=self.device, dtype=torch.bool)
            return valid
        if official_no_semantic_gate:
            return valid
        if sky_mask is not None:
            valid &= ~sky_mask.to(device=self.device, dtype=torch.bool)
        if observation.depth_confidence is not None:
            valid &= observation.depth_confidence.to(self.device) >= float(
                self.settings.get("min_depth_confidence", 0.05)
            )
        if torch.is_tensor(alpha):
            valid &= torch.isfinite(alpha) & (
                alpha >= float(self.settings.get("alpha_threshold", 0.05))
            )
        return valid

    def _reliable_sky_mask(self, observation) -> torch.Tensor | None:
        probability = observation.sky_probability
        if probability is None:
            return None
        target = observation.image
        height, width = int(target.shape[-2]), int(target.shape[-1])
        value = probability.detach().to(
            device=self.device, dtype=torch.float32
        )
        while value.ndim > 2:
            value = value[0]
        if value.ndim != 2:
            raise ValueError("Sky probability must resolve to HxW")
        if tuple(value.shape) != (height, width):
            value = F.interpolate(
                value.view(1, 1, *value.shape),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
        cfg = dict(self.settings.get("sky_occluder_cleanup", {}) or {})
        threshold = float(cfg.get("sky_threshold", 0.6))
        return (value >= threshold).unsqueeze(0)

    def _sky_occluder_cleanup(
        self,
        observations,
        new_frame_ids: tuple[int, ...],
        *,
        max_query_views: int | None = None,
    ) -> dict[str, float]:
        """Reset/delete scene Gaussians attributed to reliable sky pixels.

        ``max_query_views`` views of ``new_frame_ids`` are queried (2 per
        window transaction; the sequence-end cleanup queries every frame).
        """

        cfg = dict(self.settings.get("sky_occluder_cleanup", {}) or {})
        if (
            not bool(cfg.get("enabled", False))
            or self.map.anchor_count() <= 0
        ):
            return {}
        # sky_occluder_cleanup.query_frames: "new" (default, the transaction's
        # new frames) or "all" (every non-held-out frame of the transaction);
        # sky_occluder_cleanup.max_query_views (default 2) caps the queried
        # views of a window transaction.  The sequence-end call passes its own cap.
        query_frames = str(cfg.get("query_frames", "new")).strip().lower()
        if query_frames not in {"new", "all"}:
            raise ValueError("pfgs360.sky_occluder_cleanup.query_frames must be 'new' or 'all'")
        if query_frames == "all":
            new_frame_ids = tuple(
                int(value.frame_id)
                for value in observations
                if int(value.frame_id) not in self.excluded_frame_ids
            )
        if max_query_views is None:
            max_query_views = int(cfg.get("max_query_views", 2))
        selected_ids = {int(value) for value in new_frame_ids}
        selected = [
            observation
            for observation in observations
            if int(observation.frame_id) in selected_ids
        ]
        if len(selected) < 2:
            return {
                "sky_occluder_query_views": 0.0,
                "sky_occluder_reset": 0.0,
                "sky_occluder_deleted": 0.0,
            }
        hits = torch.zeros(
            self.map.anchor_count(),
            device=self.device,
            dtype=torch.int32,
        )
        query_views = 0
        sky_pixels = 0
        responsibility_threshold = float(
            cfg.get("responsibility_threshold", 0.8)
        )
        for observation in selected[: max(1, int(max_query_views))]:
            sky = self._reliable_sky_mask(observation)
            if sky is None or not bool(sky.any()):
                continue
            package = self._render(
                observation,
                query_values=sky[0].float().unsqueeze(-1),
            )
            answers = package.get("query_answers")
            accumulated = package.get("accum_visible")
            if not (
                torch.is_tensor(answers)
                and torch.is_tensor(accumulated)
                and tuple(answers.shape)
                == (self.map.anchor_count(), 1)
            ):
                raise RuntimeError(
                    "Sky occluder cleanup requires one-channel query attribution"
                )
            responsibility = (
                answers[:, 0]
                / accumulated.reshape(-1).clamp_min(1.0e-8)
            )
            finite = torch.isfinite(responsibility) & (
                accumulated.reshape(-1) > 0.0
            )
            hits += (
                finite
                & (responsibility >= responsibility_threshold)
            ).int()
            query_views += 1
            sky_pixels += int(sky.sum().item())
        if query_views < 2:
            return {
                "sky_occluder_query_views": float(query_views),
                "sky_occluder_sky_pixels": float(sky_pixels),
                "sky_occluder_reset": 0.0,
                "sky_occluder_deleted": 0.0,
            }
        delete = hits >= 2
        reset = hits == 1
        reset_count = int(reset.sum().item())
        if reset_count > 0:
            opacity = float(cfg.get("reset_opacity", 0.01))
            opacity = min(max(opacity, 1.0e-5), 1.0 - 1.0e-5)
            limit = math.log(opacity / (1.0 - opacity))
            with torch.no_grad():
                self.map.opacity_logit[reset] = torch.minimum(
                    self.map.opacity_logit[reset],
                    self.map.opacity_logit.new_tensor(limit),
                )
            self._clear_opacity_moments(reset)
        deleted = 0
        if bool(delete.any()):
            deleted = self.map.prune_anchors(delete)
            self._remap_moments()
        return {
            "sky_occluder_query_views": float(query_views),
            "sky_occluder_sky_pixels": float(sky_pixels),
            "sky_occluder_single_view_hits": float(reset_count),
            "sky_occluder_two_view_hits": float(delete.sum().item()),
            "sky_occluder_reset": float(reset_count),
            "sky_occluder_deleted": float(deleted),
        }

    def _bootstrap(self, observations, owner_window_id: int) -> dict[str, int]:
        if self.map.anchor_count() > 0 or not observations:
            return {"raw": 0, "unique": 0, "occupied": 0, "inserted": 0}
        if self.uses_refined_anchor_growth:
            if self.refined_anchor_update is None:
                raise RuntimeError(
                    "Refined-anchor PFGS360 bootstrap requires an anchor update handler"
                )
            output = self.refined_anchor_update(
                event="bootstrap",
                owner_window_id=int(owner_window_id),
                observations=tuple(observations),
                new_frame_ids=tuple(int(value.frame_id) for value in observations),
                mono_inlier_masks={},
                optimized_poses={
                    int(value.frame_id): self._pose(value).detach()
                    for value in observations
                },
                existing_anchor_visibility={},
            )
            self.mapper._pfgs360_gaussian_moments = {}
            return {
                "raw": int(output.get("candidate", 0)),
                "unique": int(output.get("selected", output.get("candidate", 0))),
                "occupied": 0,
                "inserted": int(output.get("inserted", 0)),
            }
        first = observations[0]
        if first.target_depth is None:
            raise RuntimeError("PFGS360 bootstrap requires refined panoramic ray depth")
        depth = first.target_depth.to(device=self.device, dtype=self.dtype)
        mask = torch.isfinite(depth) & (depth >= self.cfg.min_depth) & (
            depth <= self.cfg.max_depth
        )
        if first.sky_mask is not None:
            mask &= ~first.sky_mask.to(device=self.device, dtype=torch.bool)
        first_invalid = self._invalid_region_mask(first)
        if first_invalid is not None:
            mask &= ~first_invalid
        if first.depth_confidence is not None:
            mask &= first.depth_confidence.to(self.device) >= float(
                self.settings.get("min_depth_confidence", 0.05)
            )
        xyz, rgb = backproject_panorama_depth(
            depth,
            first.image.to(self.device),
            self._pose(first),
            mask,
        )
        output = self.map.append_pfgs360_points(
            xyz,
            rgb,
            owner_window_id=int(owner_window_id),
            frame_id=int(first.frame_id),
            voxel_size=float(self.settings.get("voxel_size", 0.01)),
            initial_opacity=float(self.settings.get("initial_opacity", 0.01)),
            min_raw_points=int(self.settings.get("min_raw_growth_points", 10)),
            min_unique_voxels=int(self.settings.get("min_unique_growth_voxels", 100)),
        )
        self._remap_moments()
        return output

    def _sampling_schedule(self, observations, steps: int, seed: int) -> list:
        if not observations:
            return []
        midpoint = max(1, len(observations) // 2)
        history = observations[:midpoint]
        recent = observations[midpoint:] or observations[-1:]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        schedule = []
        sampling_policy = str(
            self.settings.get("sampling_policy", "latter_half_biased")
        ).strip().lower()
        if sampling_policy == "pfgs360_latter_half_biased":
            sampling_policy = "latter_half_biased"
        if sampling_policy == "uniform":
            for _ in range(int(steps)):
                index = int(torch.randint(len(observations), (), generator=generator))
                schedule.append(observations[index])
            return schedule
        if sampling_policy != "latter_half_biased":
            raise ValueError(
                "PFGS360 sampling_policy must be 'uniform' or "
                "'latter_half_biased'"
            )
        probability = float(self.settings.get("latter_half_sample_probability", 0.7))
        for _ in range(int(steps)):
            pool = recent if float(torch.rand((), generator=generator)) < probability else history
            index = int(torch.randint(len(pool), (), generator=generator))
            schedule.append(pool[index])
        return schedule

    def _joint_sampling_pool(self, observations) -> list:
        """JOINT views: ``observations`` plus the frozen views (if any)."""

        if not self.frozen_observations:
            return list(observations)
        policy = str(self.settings.get("sampling_policy", "latter_half_biased")).strip().lower()
        if policy != "uniform":
            raise ValueError("pfgs360 frozen views require sampling_policy 'uniform'")
        return sorted(
            [*observations, *self.frozen_observations],
            key=lambda value: int(value.frame_id),
        )

    def _history_observations(self, observations) -> list:
        if not self.history_sampling_enabled or not self.history_frame_ids:
            return []
        current = {int(value.frame_id) for value in observations}
        return [
            value
            for value in self._observations(self.history_frame_ids)
            if int(value.frame_id) not in current
            and int(value.frame_id) not in self.excluded_frame_ids
        ]

    def _mix_history_into_schedule(self, schedule: list, history: list, seed: int) -> tuple[list, int]:
        """Replace each step with a history view with ``history_probability``.

        History views are drawn with weight ``1 / (1 + n)`` where ``n`` is the
        number of JOINT steps the frame has already received (all windows).
        """

        if not history or not schedule:
            return schedule, 0
        counts = self._view_train_counts()
        weights = torch.tensor(
            [1.0 / (1.0 + float(counts.get(int(value.frame_id), 0))) for value in history],
            dtype=torch.float64,
        )
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) + 7919)
        mixed = []
        drawn = 0
        for observation in schedule:
            if float(torch.rand((), generator=generator)) < self.history_probability:
                index = int(torch.multinomial(weights, 1, generator=generator))
                mixed.append(history[index])
                drawn += 1
            else:
                mixed.append(observation)
        return mixed, drawn

    def _view_train_counts(self) -> dict[int, int]:
        counts = getattr(self.mapper, "_pfgs360_view_train_counts", None)
        if counts is None:
            counts = {}
            self.mapper._pfgs360_view_train_counts = counts
        return counts

    def _gaussian_visibility_mask(self, package: dict[str, Any]) -> torch.Tensor:
        count = self.map.anchor_count()
        if self.gaussian_update_scope == "all":
            return torch.ones(count, device=self.device, dtype=torch.bool)
        if self.gaussian_update_scope == "recent_owner_chunks":
            owner = getattr(self.map, "_anchor_owner_window_id", None)
            if not torch.is_tensor(owner) or int(owner.numel()) != count:
                raise RuntimeError(
                    "recent_owner_chunks requires one owner id per Gaussian"
                )
            owner_rows = owner.to(device=self.device, dtype=torch.long)
            selected = torch.zeros(
                count, device=self.device, dtype=torch.bool
            )
            for owner_window_id in self.active_owner_window_ids:
                selected |= owner_rows == int(owner_window_id)
            return selected
        if self.gaussian_update_scope == "all_render_contributors":
            raise RuntimeError(
                "all_render_contributors must be determined from rendering "
                "gradients after backward"
            )
        accumulated = package.get("accum_visible")
        if not torch.is_tensor(accumulated) or int(accumulated.numel()) != count:
            raise RuntimeError(
                "sampled_view_visible Gaussian updates require per-Gaussian "
                "accum_visible from gsplat360"
            )
        accumulated = accumulated.detach().to(
            device=self.device, dtype=torch.float32
        ).reshape(-1)
        return torch.isfinite(accumulated) & (
            accumulated > float(self.visibility_threshold)
        )

    def _gaussian_gradient_contributor_mask(
        self,
        parameter_groups: list[dict[str, Any]],
    ) -> torch.Tensor:
        """Return rows that received a gradient through the sampled render."""

        count = self.map.anchor_count()
        contributors = torch.zeros(count, device=self.device, dtype=torch.bool)
        gaussian_group_count = 0
        for group in parameter_groups:
            if str(group.get("name", "")) == "poses":
                continue
            gaussian_group_count += 1
            if len(group["params"]) != 1:
                raise RuntimeError("PFGS360 Gaussian groups must contain one tensor")
            parameter = group["params"][0]
            if int(parameter.shape[0]) != count:
                raise RuntimeError(
                    "PFGS360 Gaussian gradient rows do not match the map"
                )
            gradient = parameter.grad
            if gradient is None:
                continue
            if int(gradient.shape[0]) != count:
                raise RuntimeError(
                    "PFGS360 Gaussian gradient rows do not match the map"
                )
            row_has_gradient = gradient.detach().reshape(count, -1).ne(0).any(dim=1)
            contributors |= row_has_gradient.to(
                device=self.device,
                dtype=torch.bool,
            )
        if gaussian_group_count != len(self.map._gaussian_parameter_names()):
            raise RuntimeError(
                "PFGS360 contributor detection did not inspect every Gaussian group"
            )
        return contributors

    def _low_opacity_prune(self) -> dict[str, float]:
        """Delete every Gaussian of the map below ``low_opacity_prune.threshold``.

        Unlike the lifecycle pruning this is not limited to the Gaussians seen
        by the transaction's views, so faded rows of old regions are removed too.
        """

        if self.map.anchor_count() == 0:
            return {"low_opacity_pruned": 0.0}
        with torch.no_grad():
            prune = torch.sigmoid(self.map.opacity_logit.detach()).reshape(-1) < float(
                self.low_opacity_prune_threshold
            )
        removed = 0
        if bool(prune.any()):
            removed = int(self.map.prune_anchors(prune))
            self._remap_moments()
        return {"low_opacity_pruned": float(removed)}

    def _photometric_dominant_opacity_rows(
        self,
        contributors: torch.Tensor,
        weight: float,
    ) -> torch.Tensor:
        """Contributor rows whose photometric opacity-logit gradient exceeds the regularizer's.

        Must run after the photometric backward and before the regularizer
        backward.  The regularizer ``weight * mean(sigmoid(l))`` over the
        contributors has the per-row logit gradient
        ``weight * s * (1 - s) / count``.
        """

        gradient = self.map.opacity_logit.grad
        if gradient is None:
            return torch.zeros_like(contributors)
        count = float(max(1, int(contributors.sum().item())))
        with torch.no_grad():
            opacity = torch.sigmoid(self.map.opacity_logit.detach()).reshape(-1)
            regularizer = float(weight) * opacity * (1.0 - opacity) / count
            photometric = gradient.detach().reshape(-1).abs()
        return contributors & (photometric > regularizer)

    @staticmethod
    def _mask_gaussian_gradients_and_moments(
        optimizer: torch.optim.Optimizer,
        visible: torch.Tensor,
    ) -> None:
        """Guarantee that invisible Gaussian rows receive no Adam update."""

        for group in optimizer.param_groups:
            if str(group.get("name", "")) == "poses":
                continue
            if len(group["params"]) != 1:
                raise RuntimeError("PFGS360 Gaussian groups must contain one tensor")
            parameter = group["params"][0]
            if int(parameter.shape[0]) != int(visible.numel()):
                raise RuntimeError("PFGS360 visibility mask does not match Gaussian rows")
            mask = visible.to(device=parameter.device, dtype=torch.bool)
            if parameter.grad is not None:
                parameter.grad[~mask] = 0
            state = optimizer.state.get(parameter, {})
            for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state.get(field)
                if torch.is_tensor(value) and value.ndim > 0:
                    if int(value.shape[0]) != int(mask.numel()):
                        raise RuntimeError(
                            f"PFGS360 Adam {field} does not match Gaussian rows"
                        )
                    value[~mask.to(value.device)] = 0

    def _render_consistency_masks(self, observations) -> dict[int, torch.Tensor]:
        with torch.no_grad():
            depths = {
                int(obs.frame_id): self._render(obs)["depth"].detach()
                for obs in observations
            }
        output: dict[int, torch.Tensor] = {}
        for observation in observations:
            references = self._references(observations, observation)
            depth = depths.get(int(observation.frame_id))
            if not torch.is_tensor(depth) or len(references) < 2:
                shape = observation.image.shape[-2:]
                output[int(observation.frame_id)] = torch.ones(
                    1, *shape, device=self.device, dtype=torch.bool
                )
                continue
            reference_values = [
                (
                    depths[int(ref.frame_id)],
                    self._pose(ref),
                )
                for ref in references
            ]
            output[int(observation.frame_id)] = multi_reference_consistency(
                depth,
                self._pose(observation),
                reference_values,
                config=self.cfg,
            )
        return output

    def _camera_stage(self, observations, steps: int, seed: int) -> dict[str, float]:
        if not observations or int(steps) <= 0:
            return {"camera_steps": 0.0, "camera_loss": 0.0}
        fixed_frame = min(int(value.frame_id) for value in observations)
        trainable_observations = [
            observation
            for observation in observations
            if int(observation.frame_id) != fixed_frame
        ]
        pose_params = [
            self.mapper.pose_deltas[int(obs.frame_id)].delta
            for obs in trainable_observations
        ]
        if not pose_params:
            return {"camera_steps": 0.0, "camera_loss": 0.0}
        optimizer = torch.optim.Adam(
            pose_params,
            lr=float(self.settings.get("pose_lr", 1.0e-3)),
            eps=float(self.settings.get("adam_eps", 1.0e-15)),
            weight_decay=0.0,
        )
        consistency = self._render_consistency_masks(observations)
        active_view, active_metrics = self._active_view(observations)
        schedule = self._sampling_schedule(
            trainable_observations,
            steps,
            seed,
        )
        background_generator = torch.Generator(device="cpu")
        background_generator.manual_seed(int(seed) + 997)
        last_loss = 0.0
        frozen_parameters = [
            *self.map.gaussian_parameters(),
            *self.map.skybox_parameters(),
            self.mapper.pose_deltas[fixed_frame].delta,
        ]
        requires_grad = [
            parameter.requires_grad for parameter in frozen_parameters
        ]
        try:
            for parameter in frozen_parameters:
                parameter.requires_grad_(False)
            for observation in schedule:
                optimizer.zero_grad(set_to_none=True)
                background = (
                    torch.rand(
                        3,
                        generator=background_generator,
                        dtype=torch.float32,
                    ).to(device=self.device, dtype=self.dtype)
                    if bool(
                        self.settings.get("random_background", False)
                    )
                    else None
                )
                package = self._render(
                    observation,
                    background=background,
                    active_view=active_view,
                )
                target = observation.image.to(device=self.device, dtype=self.dtype)
                mask = consistency[int(observation.frame_id)]
                if observation.sky_mask is not None:
                    mask &= ~observation.sky_mask.to(device=self.device, dtype=torch.bool)
                mask = self._photometric_mask(observation, mask)
                loss, _ = pfgs360_photometric_loss(package["render"], target, mask=mask)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite PFGS360 CAMERA loss")
                loss.backward()
                self._clip_pose_gradients(
                    pose_params,
                    float(self.settings.get("pose_grad_clip_value", 1.0e-2)),
                )
                if not all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                    for parameter in pose_params
                ):
                    raise FloatingPointError("Non-finite PFGS360 CAMERA pose gradient")
                optimizer.step()
                if not all(
                    bool(torch.isfinite(parameter).all())
                    for parameter in pose_params
                ):
                    raise FloatingPointError(
                        "Non-finite PFGS360 CAMERA pose parameter"
                    )
                last_loss = float(loss.detach().cpu())
        finally:
            for parameter, enabled in zip(
                frozen_parameters,
                requires_grad,
            ):
                parameter.requires_grad_(enabled)
        return {
            "camera_steps": float(len(schedule)),
            "camera_loss": last_loss,
            "camera_trainable_poses": float(len(pose_params)),
            **{f"camera_{key}": value for key, value in active_metrics.items()},
        }

    def _fusion_v2_dia_observations(self, observations, new_frame_ids) -> tuple[list, dict[str, float]]:
        """Restrict DIA to the new frames plus K covisible frames (fusion v2)."""

        fusion = self.fusion_v2
        if not fusion.enabled or int(fusion.dia_covisible_frames) < 0:
            return list(observations), {}
        by_frame = {int(value.frame_id): value for value in observations}
        centers = {
            frame_id: self._pose(value)[:3, 3].detach()
            for frame_id, value in by_frame.items()
        }
        selected = fusion_v2_select_covisible_frames(
            tuple(int(value) for value in new_frame_ids),
            centers,
            int(fusion.dia_covisible_frames),
        )
        restricted = [by_frame[frame_id] for frame_id in selected]
        return restricted, {
            "fusion_v2_dia_scope_frames": float(len(observations)),
            "fusion_v2_dia_frames": float(len(restricted)),
        }

    def _fusion_v2_frame_maps(
        self,
        observation,
        package: dict[str, Any],
        reference_depth: torch.Tensor | None,
    ) -> dict[str, torch.Tensor] | None:
        """Admission maps from a render the DIA performs anyway (no extra pass)."""

        if not self.fusion_v2.admission_active:
            return None
        rgb = package.get("render")
        depth = package.get("depth")
        alpha = package.get("alpha")
        if not (torch.is_tensor(rgb) and torch.is_tensor(depth) and torch.is_tensor(alpha)):
            raise RuntimeError("fusion_v2 admission requires render, depth and alpha")
        maps = fusion_v2_admission_maps(
            image=observation.image.to(self.device),
            rendered_rgb=rgb.detach(),
            rendered_depth=depth.detach(),
            rendered_alpha=alpha.detach(),
            reference_depth=(
                None if reference_depth is None else reference_depth.detach()
            ),
            config=self.fusion_v2,
        )
        invalid = self._invalid_region_mask(observation)
        if invalid is not None:
            # Occluder pixels give no admission evidence in this view.
            invalid = invalid.to(maps["admission"].device)
            maps["admission"] = maps["admission"] & ~invalid
            maps["missing"] = maps["missing"] & ~invalid
            maps["p_new"] = maps["p_new"] * (~invalid).to(maps["p_new"])
            maps["invalid"] = invalid
        return {key: value.detach() for key, value in maps.items()}

    @staticmethod
    def _fusion_v2_map_metrics(maps: dict[int, dict[str, torch.Tensor]]) -> dict[str, float]:
        if not maps:
            return {}
        pixels = sum(float(value["admission"].numel()) for value in maps.values())
        return {
            "fusion_v2_admission_pixel_fraction": float(
                sum(float(value["admission"].sum().item()) for value in maps.values())
                / max(1.0, pixels)
            ),
            "fusion_v2_missing_pixel_fraction": float(
                sum(float(value["missing"].sum().item()) for value in maps.values())
                / max(1.0, pixels)
            ),
            "fusion_v2_p_new_mean": float(
                sum(float(value["p_new"].sum().item()) for value in maps.values())
                / max(1.0, pixels)
            ),
        }

    def _multiview_views(self, observations) -> tuple[list, list[int]]:
        """Transaction frames plus the nearest older covisible training frames."""

        views = list(observations)
        if int(self.multiview.extra_views) <= 0 or not views:
            return views, []
        transaction_ids = {int(value.frame_id) for value in views}
        with torch.no_grad():
            transaction_centers = torch.stack(
                [self._pose(value)[:3, 3].detach().float().cpu() for value in views]
            )
            candidate_centers = {
                int(frame_id): self.mapper.pose_deltas[int(frame_id)]()[:3, 3].detach().float().cpu()
                for frame_id in self.mapper.observations
                if int(frame_id) not in transaction_ids
                and int(frame_id) in self.mapper.pose_deltas
                and int(frame_id) not in self.excluded_frame_ids
            }
        extra_ids = select_extra_views(
            candidate_centers,
            transaction_centers,
            transaction_min_frame=min(transaction_ids),
            count=int(self.multiview.extra_views),
            min_frame_gap=int(self.multiview.extra_view_min_frame_gap),
            excluded=self.excluded_frame_ids,
        )
        return views + [self.mapper.observations[int(value)] for value in extra_ids], extra_ids

    def _view_valid_mask(self, observation) -> torch.Tensor:
        height, width = (int(value) for value in observation.image.shape[-2:])
        valid = torch.ones(1, height, width, device=self.device, dtype=torch.bool)
        invalid = self._invalid_region_mask(observation)
        if invalid is not None:
            valid &= ~invalid
        if observation.sky_mask is not None:
            valid &= ~observation.sky_mask.to(device=self.device, dtype=torch.bool).reshape(valid.shape)
        return valid

    def _view_high_error(self, observation, render: torch.Tensor) -> torch.Tensor:
        target = observation.image.to(device=self.device, dtype=self.dtype)
        return high_error_mask(
            render.detach().reshape(target.shape),
            target,
            self._view_valid_mask(observation),
            quantile=float(self.multiview.high_error_quantile),
            min_abs_error=float(self.multiview.min_abs_error),
        )

    def _multiview_gaussian_stats(self, views) -> dict[str, torch.Tensor]:
        """Per-Gaussian multi-view high-error coverage (FastGS VCD/VCP scores).

        For every view: render, mark high-error pixels, then attribute the
        solid-angle weighted mask to Gaussians through their blend weights
        (one query render).  ``importance`` averages the coverage over views;
        ``pruning`` weights it by the view's photometric loss.
        """

        count = self.map.anchor_count()
        importance = torch.zeros(count, device=self.device, dtype=torch.float32)
        pruning = torch.zeros_like(importance)
        seen = torch.zeros(count, device=self.device, dtype=torch.int32)
        with torch.no_grad():
            for observation in views:
                target = observation.image.to(device=self.device, dtype=self.dtype)
                rendered = self._render(observation)["render"].detach().reshape(target.shape)
                valid = self._view_valid_mask(observation)
                mask = self._view_high_error(observation, rendered)
                loss, _ = pfgs360_photometric_loss(rendered, target, mask=valid)
                height, width = int(target.shape[-2]), int(target.shape[-1])
                weight = erp_solid_angle_weight(height, width, device=self.device, dtype=torch.float32)
                query = (mask.float() * weight)[0].unsqueeze(-1)
                package = self._render(observation, query_values=query)
                answers = package.get("query_answers")
                accum = package.get("accum_visible")
                if not (torch.is_tensor(answers) and torch.is_tensor(accum)):
                    raise RuntimeError(
                        "multiview_consistency requires query_answers and accum_visible"
                    )
                coverage = torch.nan_to_num(answers[:, 0].float(), nan=0.0, posinf=0.0).clamp_min(0.0)
                importance += coverage
                pruning += float(loss) * coverage
                seen += (torch.isfinite(accum) & (accum > 0.0)).reshape(-1).int()
                del package, answers, accum
        return {
            "importance": importance / float(max(1, len(views))),
            "pruning": pruning,
            "seen_views": seen,
        }

    def _multiview_admission_kwargs(self, observations, packages, new_set) -> dict[str, Any]:
        """(A) Per-view maps for multi-view consistent refined-anchor admission.

        Transaction frames reuse the DIA render pass; older covisible frames
        are rendered here.  Empty when admission is disabled.
        """

        if not self.multiview.admission.enabled:
            return {}
        views, _ = self._multiview_views(observations)
        maps: list[dict[str, torch.Tensor]] = []
        with torch.no_grad():
            for observation in views:
                frame_id = int(observation.frame_id)
                package = packages.get(frame_id)
                if package is None or "high_error" not in package:
                    rendered = self._render(observation)
                    package = {
                        "depth": rendered["depth"].detach(),
                        "alpha": rendered["alpha"].detach(),
                        "high_error": self._view_high_error(observation, rendered["render"]),
                    }
                alpha = package.get("alpha")
                if not torch.is_tensor(alpha):
                    alpha = torch.ones_like(package["depth"])
                maps.append(
                    {
                        "c2w": self._pose(observation).detach(),
                        "depth": package["depth"],
                        "alpha": alpha,
                        "high_error": package["high_error"],
                        "is_new": frame_id in new_set,
                    }
                )
        return {"multiview_maps": maps}

    def _multiview_densify(
        self,
        observations,
        mean_grad: torch.Tensor,
        trained_rows: torch.Tensor,
    ) -> dict[str, float]:
        """(B) FastGS VCD: split/clone rows with high absgrad AND multi-view error."""

        config = self.multiview.densify
        started = self._profile_clock()
        views, extra = self._multiview_views(observations)
        stats = self._multiview_gaussian_stats(views)
        importance = stats["importance"]
        candidate = (
            trained_rows.to(self.device)
            & torch.isfinite(mean_grad)
            & (mean_grad > float(config.absgrad_threshold))
            & (importance > float(config.importance_threshold))
        )
        limit = int(math.floor(float(config.max_new_fraction) * int(trained_rows.sum().item())))
        if int(candidate.sum().item()) > limit:
            rows = torch.nonzero(candidate, as_tuple=False).flatten()
            top = torch.topk(importance.index_select(0, rows), k=limit, largest=True).indices
            candidate = torch.zeros_like(candidate)
            candidate[rows.index_select(0, top)] = True
        voxel = self.map._anchor_voxel_size.to(device=self.device, dtype=torch.float32)
        scale = self.map._base_scaling().detach().amax(dim=-1).float()
        split = candidate & (scale > float(config.split_voxel_ratio) * voxel)
        duplicate = candidate & ~split
        result = {"split": 0, "split_children": 0, "duplicate": 0}
        if bool(candidate.any()):
            result = self.map.pfgs360_split_and_duplicate(
                split, duplicate, split_samples=int(config.split_samples)
            )
            self._remap_moments()
        return {
            "multiview_densify_ran": 1.0,
            "multiview_views": float(len(views)),
            "multiview_extra_views": float(len(extra)),
            "multiview_densify_candidates": float(int(candidate.sum().item())),
            "multiview_densify_split": float(result.get("split", 0)),
            "multiview_densify_split_children": float(result.get("split_children", 0)),
            "multiview_densify_duplicate": float(result.get("duplicate", 0)),
            "multiview_densify_seconds": float(self._profile_clock() - started),
        }

    def _multiview_prune(self, observations, owner_window_id: int) -> dict[str, float]:
        """(C) FastGS VCP on mature Gaussians (owners at least N windows old)."""

        config = self.multiview.prune
        if int(owner_window_id) % int(config.interval_windows) != 0 or self.map.anchor_count() == 0:
            return {"multiview_prune_ran": 0.0}
        started = self._profile_clock()
        views, extra = self._multiview_views(observations)
        stats = self._multiview_gaussian_stats(views)
        owner = self.map._anchor_owner_window_id.to(device=self.device, dtype=torch.long)
        mature = (owner >= 0) & (
            owner <= int(owner_window_id) - int(config.min_owner_age_windows)
        )
        scored = mature & (stats["seen_views"] > 0)
        prune = torch.zeros_like(scored)
        normalized = torch.zeros_like(stats["pruning"])
        if bool(scored.any()):
            reference = torch.quantile(
                stats["pruning"][scored], float(config.normalization_quantile)
            ).clamp_min(1.0e-12)
            normalized = stats["pruning"] / reference
            opacity = self.map.get_opacity.detach().reshape(-1).float()
            error_prune = (
                scored
                & (stats["importance"] >= float(config.min_importance))
                & (normalized > float(config.score_threshold))
            )
            opacity_prune = scored & (opacity < float(config.min_opacity))
            prune = error_prune | opacity_prune
            limit = int(math.floor(float(config.max_prune_fraction) * int(scored.sum().item())))
            if int(prune.sum().item()) > limit:
                rows = torch.nonzero(prune, as_tuple=False).flatten()
                # Invisible (low-opacity) rows first, then the worst scores.
                rank = normalized.index_select(0, rows) + 1.0e6 * opacity_prune.index_select(0, rows).float()
                top = torch.topk(rank, k=limit, largest=True).indices
                prune = torch.zeros_like(prune)
                prune[rows.index_select(0, top)] = True
        removed = 0
        if bool(prune.any()):
            removed = int(self.map.prune_anchors(prune))
            self._remap_moments()
        return {
            "multiview_prune_ran": 1.0,
            "multiview_prune_views": float(len(views)),
            "multiview_prune_extra_views": float(len(extra)),
            "multiview_prune_scored": float(int(scored.sum().item())),
            "multiview_prune_removed": float(removed),
            "multiview_prune_seconds": float(self._profile_clock() - started),
        }

    def _free_space_carve_hits(
        self,
        observation,
        observed_depth: torch.Tensor,
        reliable: torch.Tensor,
        accum: torch.Tensor,
    ) -> torch.Tensor:
        """Visible anchors lying in observed free space of one new frame."""

        count = self.map.anchor_count()
        hits = torch.zeros(count, device=self.device, dtype=torch.int32)
        visible = torch.isfinite(accum.reshape(-1)) & (accum.reshape(-1) > 0.0)
        if self.allowed_owner_windows is not None and int(
            self.map._anchor_owner_window_id.numel()
        ) == count:
            from backend.pano_gs.fusion_v2 import owner_window_mask

            visible = visible & owner_window_mask(
                self.map._anchor_owner_window_id, self.allowed_owner_windows
            ).to(visible.device)
        rows = torch.nonzero(visible, as_tuple=False).flatten().to(self.device)
        if int(rows.numel()) == 0:
            return hits
        mask = reliable.to(device=self.device, dtype=torch.bool)
        if observation.sky_mask is not None:
            mask = mask & ~observation.sky_mask.to(device=self.device, dtype=torch.bool)
        xyz, voxel = self.map.materialized_anchor_geometry_rows(rows)
        carve = free_space_carve_mask(
            xyz,
            voxel,
            self._pose(observation).detach(),
            observed_depth.detach(),
            mask,
            relative_margin=float(self.world_voxel_fusion.carve_relative_margin),
            min_voxels=float(self.world_voxel_fusion.carve_min_voxels),
            min_depth=float(self.cfg.min_depth),
        )
        hits[rows[carve.to(rows.device)]] = 1
        return hits

    def _apply_free_space_carving(
        self,
        carve_hits: torch.Tensor,
    ) -> tuple[dict[str, float], torch.Tensor]:
        """Decay the opacity of carved anchors once per window.

        Returns metrics and the carved rows that fell below
        ``carve_prune_opacity`` (deleted together with the DIA culls).
        """

        carved = carve_hits > 0
        prune = torch.zeros_like(carved)
        if not self.world_voxel_fusion.enabled or not self.world_voxel_fusion.carving:
            return {}, prune
        count = int(carved.sum().item())
        if count > 0:
            decay = float(self.world_voxel_fusion.carve_opacity_decay)
            with torch.no_grad():
                opacity = torch.sigmoid(self.map.opacity_logit[carved]) * decay
                self.map.opacity_logit[carved] = self.map._inv_sigmoid(opacity)
            self._clear_opacity_moments(carved)
            floor = float(self.world_voxel_fusion.carve_prune_opacity)
            if floor > 0.0:
                prune = carved & (
                    torch.sigmoid(self.map.opacity_logit.detach()).reshape(-1) < floor
                )
        return {
            "world_voxel_fusion_carved": float(count),
            "world_voxel_fusion_carve_pruned": float(int(prune.sum().item())),
        }, prune

    def _dia(self, observations, new_frame_ids, owner_window_id: int) -> dict[str, float]:
        if not observations:
            return {"dia_render_views": 0.0}
        fusion_v2_started = time.perf_counter()
        observations, fusion_v2_metrics = self._fusion_v2_dia_observations(
            observations, new_frame_ids
        )
        fusion_v2_maps: dict[int, dict[str, torch.Tensor]] = {}
        fusion_v2_map_seconds = 0.0
        if fusion_v2_metrics:
            fusion_v2_metrics["fusion_v2_dia_select_ms"] = 1000.0 * float(
                time.perf_counter() - fusion_v2_started
            )
        with torch.no_grad():
            packages = {}
            for observation in observations:
                rendered = self._render(observation)
                packages[int(observation.frame_id)] = {
                    "depth": rendered["depth"].detach(),
                    "alpha": (
                        None
                        if not torch.is_tensor(rendered.get("alpha"))
                        else rendered["alpha"].detach()
                    ),
                }
                if self.multiview.admission.enabled:
                    packages[int(observation.frame_id)]["high_error"] = (
                        self._view_high_error(observation, rendered["render"])
                    )
        render_consistency: dict[int, torch.Tensor] = {}
        aligned_depths: dict[int, torch.Tensor] = {}
        alignment_scales: list[float] = []
        for observation in observations:
            frame_id = int(observation.frame_id)
            references = self._references(observations, observation)
            rendered = packages[frame_id]["depth"]
            if len(references) >= 2:
                render_consistency[frame_id] = multi_reference_consistency(
                    rendered,
                    self._pose(observation),
                    [
                        (packages[int(ref.frame_id)]["depth"], self._pose(ref))
                        for ref in references
                    ],
                    config=self.cfg,
                )
            else:
                render_consistency[frame_id] = torch.ones_like(rendered, dtype=torch.bool)
            if observation.target_depth is None:
                aligned_depths[frame_id] = rendered.detach()
                alignment_scales.append(1.0)
            else:
                alignment_mask = render_consistency[frame_id]
                alignment_invalid = self._invalid_region_mask(observation)
                if alignment_invalid is not None:
                    alignment_mask = alignment_mask & ~alignment_invalid
                aligned, scale, _, _ = affine_align_depth(
                    observation.target_depth.to(self.device),
                    rendered,
                    alignment_mask,
                    min_depth=self.cfg.min_depth,
                    max_depth=self.cfg.max_depth,
                )
                aligned_depths[frame_id] = aligned
                alignment_scales.append(scale)

        inconsistent_hits = torch.zeros(self.map.anchor_count(), device=self.device, dtype=torch.int32)
        inlier_hits = torch.zeros_like(inconsistent_hits)
        carve_enabled = bool(
            self.world_voxel_fusion.enabled and self.world_voxel_fusion.carving
        )
        carve_hits = torch.zeros_like(inconsistent_hits)
        mono_inlier_masks: dict[int, torch.Tensor] = {}
        render_inconsistent_masks: dict[int, torch.Tensor] = {}
        growth_xyz: list[torch.Tensor] = []
        growth_rgb: list[torch.Tensor] = []
        mono_inlier_pixels = 0
        query_views = 0
        new_set = {int(value) for value in new_frame_ids}
        for observation in observations:
            frame_id = int(observation.frame_id)
            references = self._references(observations, observation)
            if len(references) < 2:
                continue
            aligned = aligned_depths[frame_id]
            mono_consistency = multi_reference_consistency(
                aligned,
                self._pose(observation),
                [(aligned_depths[int(ref.frame_id)], self._pose(ref)) for ref in references],
                config=self.cfg,
            )
            render_inconsistent = ~render_consistency[frame_id]
            alpha = packages[frame_id].get("alpha")
            valid = self._dia_valid_mask(observation, aligned, alpha)
            render_inconsistent &= valid
            patch_better = panoramic_patch_better_mask(
                observation.image.to(self.device),
                packages[frame_id]["depth"],
                aligned,
                self._pose(observation),
                [
                    (ref.image.to(self.device), self._pose(ref))
                    for ref in references
                ],
                radius=self.cfg.gncc_radius,
            )
            mono_inlier = render_inconsistent & mono_consistency & patch_better & valid
            mono_inlier_pixels += int(mono_inlier.sum().item())
            query = torch.stack(
                [render_inconsistent[0].float(), mono_inlier[0].float()], dim=-1
            )
            with torch.no_grad():
                package = self._render(observation, query_values=query)
            answers = package.get("query_answers")
            accum = package.get("accum_visible")
            if not (torch.is_tensor(answers) and torch.is_tensor(accum)):
                raise RuntimeError("PFGS360 DIA requires query_answers and accum_visible")
            if tuple(answers.shape) != (self.map.anchor_count(), 2):
                raise RuntimeError("PFGS360 DIA query answer shape mismatch")
            responsibility = answers / accum.view(-1, 1).clamp_min(1.0e-8)
            finite = torch.isfinite(responsibility).all(dim=-1) & (accum > 0.0)
            threshold = float(self.settings.get("query_responsibility_threshold", 0.8))
            delete_evidence_allowed = not (
                bool(
                    self.settings.get(
                        "exclude_new_frames_from_delete_evidence",
                        False,
                    )
                )
                and frame_id in new_set
            )
            if delete_evidence_allowed:
                inconsistent_hits += (
                    finite & (responsibility[:, 0] >= threshold)
                ).int()
                inlier_hits += (
                    finite & (responsibility[:, 1] >= threshold)
                ).int()
            query_views += 1
            if carve_enabled and frame_id in new_set:
                carve_hits += self._free_space_carve_hits(
                    observation, aligned, mono_consistency & valid, accum
                )
            if frame_id in new_set:
                mono_inlier_masks[frame_id] = mono_inlier.detach()
                render_inconsistent_masks[frame_id] = (
                    render_inconsistent.detach()
                )
            if (
                not self.uses_refined_anchor_growth
                and frame_id in new_set
                and bool(mono_inlier.any())
            ):
                xyz, rgb = backproject_panorama_depth(
                    aligned,
                    observation.image.to(self.device),
                    self._pose(observation),
                    mono_inlier,
                )
                growth_xyz.append(xyz)
                growth_rgb.append(rgb)
            del package, answers, accum, responsibility

        carve_metrics, carve_prune = self._apply_free_space_carving(carve_hits)
        provisional_cull = inlier_hits > 0
        provisional_reset = (inconsistent_hits > 0) & ~provisional_cull
        atomic_refined = (
            self.uses_refined_anchor_growth
            and bool(
                self.settings.get(
                    "atomic_refined_anchor_replacement", False
                )
            )
        )
        cull = provisional_cull
        reset = provisional_reset
        reset_count = int(reset.sum().item())
        cull_count = int(cull.sum().item())
        reset_applied = 0
        deleted = 0
        growth = {"raw": 0, "unique": 0, "occupied": 0, "inserted": 0}
        refined_stats: dict[str, Any] = {}
        if atomic_refined:
            if self.refined_anchor_update is None:
                raise RuntimeError(
                    "Refined-anchor PFGS360 growth requires an anchor update handler"
                )
            visibility: dict[int, torch.Tensor] = {}
            optimized_poses: dict[int, torch.Tensor] = {}
            with torch.no_grad():
                for observation in observations:
                    frame_id = int(observation.frame_id)
                    if frame_id not in new_set:
                        continue
                    package = self._render(observation)
                    accum = package.get("accum_visible")
                    radii = package.get("radii")
                    if torch.is_tensor(accum) and int(accum.numel()) == self.map.anchor_count():
                        visible = torch.isfinite(accum) & (accum > 0.0)
                    elif torch.is_tensor(radii) and int(radii.numel()) == self.map.anchor_count():
                        visible = torch.isfinite(radii) & (radii.reshape(-1) > 0.0)
                    else:
                        raise RuntimeError(
                            "Refined-anchor Hash requires per-Gaussian visibility"
                        )
                    visibility[frame_id] = visible.detach()
                    optimized_poses[frame_id] = self._pose(observation).detach()
                    map_started = time.perf_counter()
                    frame_maps = self._fusion_v2_frame_maps(
                        observation,
                        package,
                        aligned_depths.get(frame_id),
                    )
                    if frame_maps is not None:
                        fusion_v2_maps[frame_id] = frame_maps
                        fusion_v2_map_seconds += float(
                            time.perf_counter() - map_started
                        )
                    del package
            fusion_v2_kwargs = (
                {"fusion_v2_maps": fusion_v2_maps}
                if self.fusion_v2.admission_active
                else {}
            )
            fusion_v2_kwargs.update(
                self._multiview_admission_kwargs(observations, packages, new_set)
            )
            preparation = self.refined_anchor_update(
                event="atomic_prepare",
                owner_window_id=int(owner_window_id),
                observations=tuple(observations),
                new_frame_ids=tuple(sorted(new_set)),
                mono_inlier_masks=mono_inlier_masks,
                optimized_poses=optimized_poses,
                existing_anchor_visibility=visibility,
                provisional_delete_mask=provisional_cull.detach(),
                provisional_reset_mask=provisional_reset.detach(),
                **fusion_v2_kwargs,
            )
            atomic_plan = preparation.get("_atomic_plan")
            footprint_masks = preparation.get("_footprint_masks")
            if not isinstance(atomic_plan, dict) or not isinstance(
                footprint_masks, dict
            ):
                raise RuntimeError(
                    "Atomic refined-anchor preparation returned no plan"
                )
            if bool(
                self.settings.get(
                    "exclude_new_frames_from_delete_evidence",
                    False,
                )
            ):
                matched_old = torch.as_tensor(
                    atomic_plan.get("matched_old_by_incoming"),
                    device=self.device,
                    dtype=torch.long,
                ).reshape(-1)
                confirmed_old = torch.zeros_like(provisional_cull)
                valid_match = matched_old >= 0
                if bool(valid_match.any()):
                    confirmed_old[matched_old[valid_match]] = True
                confirmed_cull = provisional_cull & confirmed_old
                confirmed_reset = (
                    provisional_reset & confirmed_old & ~confirmed_cull
                )
                confirmed_query_views = 0
            else:
                confirmed_inconsistent_hits = torch.zeros_like(
                    inconsistent_hits
                )
                confirmed_inlier_hits = torch.zeros_like(inlier_hits)
                confirmed_query_views = 0
                for observation in observations:
                    frame_id = int(observation.frame_id)
                    if frame_id not in new_set:
                        continue
                    footprint = footprint_masks.get(frame_id)
                    mono_inlier = mono_inlier_masks.get(frame_id)
                    render_inconsistent = render_inconsistent_masks.get(
                        frame_id
                    )
                    if (
                        footprint is None
                        or mono_inlier is None
                        or render_inconsistent is None
                    ):
                        raise RuntimeError(
                            f"Atomic replacement lacks frame {frame_id} masks"
                        )
                    footprint = footprint.to(
                        device=self.device, dtype=torch.bool
                    )
                    query = torch.stack(
                        [
                            (render_inconsistent & footprint)[0].float(),
                            (mono_inlier & footprint)[0].float(),
                        ],
                        dim=-1,
                    )
                    with torch.no_grad():
                        package = self._render(
                            observation, query_values=query
                        )
                    answers = package.get("query_answers")
                    accum = package.get("accum_visible")
                    if not (
                        torch.is_tensor(answers)
                        and torch.is_tensor(accum)
                    ):
                        raise RuntimeError(
                            "Atomic DIA requires query_answers and accum_visible"
                        )
                    if tuple(answers.shape) != (
                        self.map.anchor_count(),
                        2,
                    ):
                        raise RuntimeError(
                            "Atomic DIA query answer shape mismatch"
                        )
                    responsibility = answers / accum.view(
                        -1, 1
                    ).clamp_min(1.0e-8)
                    finite = (
                        torch.isfinite(responsibility).all(dim=-1)
                        & (accum > 0.0)
                    )
                    threshold = float(
                        self.settings.get(
                            "query_responsibility_threshold", 0.8
                        )
                    )
                    confirmed_inconsistent_hits += (
                        finite
                        & (responsibility[:, 0] >= threshold)
                    ).int()
                    confirmed_inlier_hits += (
                        finite
                        & (responsibility[:, 1] >= threshold)
                    ).int()
                    confirmed_query_views += 1
                confirmed_cull = (
                    (confirmed_inlier_hits > 0) & provisional_cull
                )
                confirmed_reset = (
                    (confirmed_inconsistent_hits > 0)
                    & provisional_reset
                    & ~confirmed_cull
                )
            if int(confirmed_cull.sum().item()) < int(
                self.settings.get("min_delete_gaussians", 100)
            ):
                confirmed_cull.zero_()
            if int(confirmed_reset.sum().item()) < int(
                self.settings.get("min_reset_gaussians", 100)
            ):
                confirmed_reset.zero_()
            if bool(carve_prune.any()):
                # Carved below the opacity floor: delete with the DIA culls.
                confirmed_cull = confirmed_cull | carve_prune
                confirmed_reset = confirmed_reset & ~confirmed_cull
            finalized = self.refined_anchor_update(
                event="atomic_finalize",
                owner_window_id=int(owner_window_id),
                observations=tuple(observations),
                new_frame_ids=tuple(sorted(new_set)),
                mono_inlier_masks=mono_inlier_masks,
                optimized_poses=optimized_poses,
                existing_anchor_visibility=visibility,
                confirmed_delete_mask=confirmed_cull.detach(),
                confirmed_reset_mask=confirmed_reset.detach(),
                atomic_plan=atomic_plan,
            )
            atomic_plan = finalized.get("_atomic_plan")
            if not isinstance(atomic_plan, dict):
                raise RuntimeError(
                    "Atomic refined-anchor finalize returned no plan"
                )
            reset = confirmed_reset
            cull = confirmed_cull
            reset_count = int(reset.sum().item())
            cull_count = int(cull.sum().item())
            if reset_count > 0:
                limit = math.log(0.01 / 0.99)
                with torch.no_grad():
                    self.map.opacity_logit[reset] = torch.minimum(
                        self.map.opacity_logit[reset],
                        self.map.opacity_logit.new_tensor(limit),
                    )
                reset_applied = reset_count
                self._clear_opacity_moments(reset)
            old_count = self.map.anchor_count()
            old_to_new = torch.arange(old_count, dtype=torch.long)
            if cull_count > 0:
                deleted = self.map.prune_anchors(cull)
                topology_mapping = (
                    self.map._pfgs360_last_topology_mapping
                )
                old_to_new = torch.full(
                    (old_count,), -1, dtype=torch.long
                )
                old_to_new[topology_mapping.long()] = torch.arange(
                    int(topology_mapping.numel()), dtype=torch.long
                )
                self._remap_moments()
            refined_stats = self.refined_anchor_update(
                event="atomic_commit",
                owner_window_id=int(owner_window_id),
                observations=tuple(observations),
                new_frame_ids=tuple(sorted(new_set)),
                mono_inlier_masks=mono_inlier_masks,
                optimized_poses=optimized_poses,
                existing_anchor_visibility={},
                confirmed_delete_mask=cull.detach(),
                confirmed_reset_mask=reset.detach(),
                atomic_plan=atomic_plan,
                old_to_new=old_to_new,
            )
            self._remap_moments()
            growth = {
                "raw": int(refined_stats.get("candidate", 0)),
                "unique": int(refined_stats.get("selected", 0)),
                "occupied": 0,
                "inserted": int(refined_stats.get("inserted", 0)),
            }
            query_views += int(confirmed_query_views)
        else:
            if reset_count >= int(
                self.settings.get("min_reset_gaussians", 100)
            ):
                limit = math.log(0.01 / 0.99)
                with torch.no_grad():
                    self.map.opacity_logit[reset] = torch.minimum(
                        self.map.opacity_logit[reset],
                        self.map.opacity_logit.new_tensor(limit),
                    )
                reset_applied = reset_count
                self._clear_opacity_moments(reset)
            if cull_count < int(
                self.settings.get("min_delete_gaussians", 100)
            ):
                cull = torch.zeros_like(cull)
            cull = cull | carve_prune
            if bool(cull.any()):
                deleted = self.map.prune_anchors(cull)
                self._remap_moments()
        if self.uses_refined_anchor_growth and not atomic_refined:
            if self.refined_anchor_update is None:
                raise RuntimeError(
                    "Refined-anchor PFGS360 growth requires an anchor update handler"
                )
            visibility: dict[int, torch.Tensor] = {}
            optimized_poses: dict[int, torch.Tensor] = {}
            with torch.no_grad():
                for observation in observations:
                    frame_id = int(observation.frame_id)
                    if frame_id not in new_set:
                        continue
                    package = self._render(observation)
                    accum = package.get("accum_visible")
                    radii = package.get("radii")
                    if (
                        torch.is_tensor(accum)
                        and int(accum.numel()) == self.map.anchor_count()
                    ):
                        visible = torch.isfinite(accum) & (accum > 0.0)
                    elif (
                        torch.is_tensor(radii)
                        and int(radii.numel()) == self.map.anchor_count()
                    ):
                        visible = torch.isfinite(radii) & (
                            radii.reshape(-1) > 0.0
                        )
                    else:
                        raise RuntimeError(
                            "Refined-anchor Hash requires per-Gaussian visibility"
                        )
                    visibility[frame_id] = visible.detach()
                    optimized_poses[frame_id] = self._pose(
                        observation
                    ).detach()
                    map_started = time.perf_counter()
                    frame_maps = self._fusion_v2_frame_maps(
                        observation,
                        package,
                        aligned_depths.get(frame_id),
                    )
                    if frame_maps is not None:
                        fusion_v2_maps[frame_id] = frame_maps
                        fusion_v2_map_seconds += float(
                            time.perf_counter() - map_started
                        )
                    del package
            fusion_v2_kwargs = (
                {"fusion_v2_maps": fusion_v2_maps}
                if self.fusion_v2.admission_active
                else {}
            )
            fusion_v2_kwargs.update(
                self._multiview_admission_kwargs(observations, packages, new_set)
            )
            refined_stats = self.refined_anchor_update(
                event="growth",
                owner_window_id=int(owner_window_id),
                observations=tuple(observations),
                new_frame_ids=tuple(sorted(new_set)),
                mono_inlier_masks=mono_inlier_masks,
                optimized_poses=optimized_poses,
                existing_anchor_visibility=visibility,
                **fusion_v2_kwargs,
            )
            self.mapper._pfgs360_gaussian_moments = {}
            growth = {
                "raw": int(refined_stats.get("candidate", 0)),
                "unique": int(refined_stats.get("selected", 0)),
                "occupied": 0,
                "inserted": int(refined_stats.get("inserted", 0)),
            }
        elif growth_xyz:
            growth = self.map.append_pfgs360_points(
                torch.cat(growth_xyz, dim=0),
                torch.cat(growth_rgb, dim=0),
                owner_window_id=int(owner_window_id),
                frame_id=max(new_set) if new_set else int(observations[-1].frame_id),
                voxel_size=float(self.settings.get("voxel_size", 0.01)),
                initial_opacity=float(self.settings.get("initial_opacity", 0.01)),
                min_raw_points=int(self.settings.get("min_raw_growth_points", 10)),
                min_unique_voxels=int(self.settings.get("min_unique_growth_voxels", 100)),
            )
            self._remap_moments()
        metrics = {
            "dia_render_views": float(len(observations)),
            "dia_query_views": float(query_views),
            "dia_mono_inlier_pixels": float(mono_inlier_pixels),
            "dia_provisional_reset_candidates": float(
                provisional_reset.sum().item()
            ),
            "dia_provisional_delete_candidates": float(
                provisional_cull.sum().item()
            ),
            "dia_reset_candidates": float(reset_count),
            "dia_reset_applied": float(reset_applied),
            "dia_delete_candidates": float(cull_count),
            "dia_deleted": float(deleted),
            "dia_atomic_replacement": float(atomic_refined),
            "dia_growth_raw": float(growth["raw"]),
            "dia_growth_unique": float(growth["unique"]),
            "dia_growth_occupied": float(growth["occupied"]),
            "dia_growth_inserted": float(growth["inserted"]),
            "dia_alignment_scale_mean": float(sum(alignment_scales) / max(1, len(alignment_scales))),
        }
        metrics.update(
            {
                f"dia_anchor_{key}": float(value)
                for key, value in refined_stats.items()
                if isinstance(value, (int, float))
            }
        )
        metrics.update(carve_metrics)
        if self.fusion_v2.enabled:
            metrics.update(fusion_v2_metrics)
            metrics.update(self._fusion_v2_map_metrics(fusion_v2_maps))
            metrics["fusion_v2_enabled"] = 1.0
            metrics["fusion_v2_admission_map_ms"] = 1000.0 * fusion_v2_map_seconds
            metrics["fusion_v2_dia_total_ms"] = 1000.0 * float(
                time.perf_counter() - fusion_v2_started
            )
            # Promote the handler's per-window fusion counters.
            for key, value in refined_stats.items():
                if str(key).startswith("fusion_v2_") and isinstance(value, (int, float)):
                    metrics[str(key)] = float(value)
        return metrics

    def _joint_stage(
        self,
        observations,
        steps: int,
        seed: int,
        *,
        owner_window_id: int | None = None,
    ) -> dict[str, float]:
        fixed_frame = min(int(value.frame_id) for value in observations)
        pose_params = [
            self.mapper.pose_deltas[int(obs.frame_id)].delta
            for obs in observations
            if int(obs.frame_id) != fixed_frame and not self.joint_freeze_poses
        ]
        frozen_keyframe_pose_parameters = (
            [self.mapper.pose_deltas[int(obs.frame_id)].delta for obs in observations]
            if self.joint_freeze_poses
            else []
        )
        parameter_groups = []
        for name in self.map._gaussian_parameter_names():
            parameter = getattr(self.map, name)
            parameter_groups.append(
                {
                    "params": [parameter],
                    "lr": float(self.settings.get(f"{name}_lr", self.PARAMETER_LRS[name])),
                    "name": name,
                }
            )
        if pose_params:
            parameter_groups.append(
                {
                    "params": pose_params,
                    "lr": float(self.settings.get("joint_pose_lr", 1.0e-3)),
                    "name": "poses",
                }
            )
        optimizer = torch.optim.Adam(
            parameter_groups,
            eps=float(self.settings.get("adam_eps", 1.0e-15)),
            weight_decay=0.0,
        )
        self._load_moments(optimizer)
        active_view, active_metrics = self._active_view(observations)
        # Regularizers read the active rows directly unless the update scope
        # can select rows outside the active set (owner chunks).
        regularize_on_view = (
            active_view is not None
            and self.gaussian_update_scope != "recent_owner_chunks"
        )
        schedule = self._sampling_schedule(self._joint_sampling_pool(observations), steps, seed)
        frozen_steps = sum(1 for value in schedule if int(value.frame_id) in self.frozen_poses)
        history_observations = self._history_observations(observations)
        schedule, history_steps = self._mix_history_into_schedule(
            schedule, history_observations, seed
        )
        counts = self._view_train_counts()
        for observation in schedule:
            counts[int(observation.frame_id)] = counts.get(int(observation.frame_id), 0) + 1
        history_pose_parameters = [
            self.mapper.pose_deltas[int(value.frame_id)].delta
            for value in history_observations
            if int(value.frame_id) in self.mapper.pose_deltas
        ]
        topology_refine_enabled = bool(
            self.settings.get("topology_refine_enabled", True)
        )
        multiview_densify_due = bool(
            self.multiview.densify.enabled
            and owner_window_id is not None
            and int(owner_window_id) % int(self.multiview.densify.interval_windows) == 0
        )
        # Screen-space absgrad statistics feed conventional refinement and
        # the multi-view densification (which needs them even when the
        # conventional path is disabled for refined anchors).
        track_gradients = topology_refine_enabled or multiview_densify_due
        grad_sum = (
            torch.zeros(self.map.anchor_count(), device=self.device)
            if track_gradients
            else None
        )
        grad_count = None if grad_sum is None else torch.zeros_like(grad_sum)
        max_radii = None if grad_sum is None else torch.zeros_like(grad_sum)
        last_loss = 0.0
        visible_counts: list[int] = []
        opacity_regularized_fractions: list[float] = []
        owner_scope_mask = (
            self._gaussian_visibility_mask({})
            if self.gaussian_update_scope == "recent_owner_chunks"
            else None
        )
        # History-view poses belong to the pose graph: frozen like the sky.
        sky_parameters = [
            *self.map.skybox_parameters(),
            *history_pose_parameters,
            *frozen_keyframe_pose_parameters,
        ]
        sky_requires_grad = [parameter.requires_grad for parameter in sky_parameters]
        try:
            for parameter in sky_parameters:
                parameter.requires_grad_(False)
            for step_index, observation in enumerate(schedule):
                optimizer.zero_grad(set_to_none=True)
                package = self._render(observation, active_view=active_view)
                target = observation.image.to(device=self.device, dtype=self.dtype)
                mask = None
                if observation.sky_mask is not None and not self.joint_supervise_sky:
                    mask = ~observation.sky_mask.to(device=self.device, dtype=torch.bool)
                mask = self._photometric_mask(observation, mask)
                render_loss, _ = pfgs360_photometric_loss(
                    package["render"],
                    target,
                    mask=mask,
                )
                distortion = package.get("render_distort")
                if torch.is_tensor(distortion):
                    balance = pfgs360_spherical_weight(
                        int(target.shape[-2]),
                        int(target.shape[-1]),
                        device=target.device,
                        dtype=target.dtype,
                    )
                    depth = package["depth"].clamp_min(1.0e-3)
                    render_loss = render_loss + float(
                        self.settings.get("distortion_weight", 0.01)
                    ) * (balance * distortion / depth).mean().nan_to_num()
                if not bool(torch.isfinite(render_loss)):
                    raise FloatingPointError("Non-finite PFGS360 JOINT render loss")

                if self.gaussian_update_scope == "all_render_contributors":
                    render_loss.backward()
                    visible_gaussians = self._gaussian_gradient_contributor_mask(
                        parameter_groups
                    )
                    regularizer = render_loss.new_zeros(())
                elif self.gaussian_update_scope == "recent_owner_chunks":
                    assert owner_scope_mask is not None
                    visible_gaussians = owner_scope_mask
                    regularizer = render_loss.new_zeros(())
                else:
                    visible_gaussians = self._gaussian_visibility_mask(package)
                    regularizer = render_loss.new_zeros(())

                visible_counts.append(int(visible_gaussians.sum().item()))
                if regularize_on_view:
                    regularized = active_view
                    regularized_rows = visible_gaussians.index_select(
                        0, active_view.rows.to(visible_gaussians.device)
                    )
                else:
                    regularized = self.map
                    regularized_rows = visible_gaussians
                if (
                    bool(visible_gaussians.any())
                    and (step_index + 1)
                    % int(self.settings.get("phys_ratio_every", 10))
                    == 0
                ):
                    scale = regularized.get_scaling[regularized_rows]
                    ratio = scale.amax(dim=-1) / scale.amin(dim=-1).clamp_min(1.0e-8)
                    excessive = ratio - float(
                        self.settings.get("scale_ratio_threshold", 10.0)
                    )
                    positive = excessive[excessive > 0.0]
                    phys = (
                        positive.mean()
                        if int(positive.numel()) > 0
                        else excessive.new_zeros(())
                    )
                    regularizer = regularizer + float(
                        self.settings.get("phys_ratio_weight", 0.1)
                    ) * phys
                if bool(visible_gaussians.any()):
                    opacity_weight = float(
                        self.settings.get("opacity_regularizer_weight", 0.01)
                    )
                    if self.opacity_regularizer_scope == "photometric_dominant":
                        dominant = self._photometric_dominant_opacity_rows(
                            visible_gaussians,
                            opacity_weight,
                        )
                        if regularize_on_view:
                            dominant = dominant.index_select(
                                0, active_view.rows.to(dominant.device)
                            )
                        opacity_rows = regularized_rows & dominant
                        regularized_count = float(max(1, int(regularized_rows.sum().item())))
                        # Same per-row gradient as the contributor mean.
                        regularizer = regularizer + opacity_weight * (
                            regularized.get_opacity[opacity_rows].sum() / regularized_count
                        )
                        opacity_regularized_fractions.append(
                            float(opacity_rows.sum().item()) / regularized_count
                        )
                    else:
                        regularizer = regularizer + opacity_weight * (
                            regularized.get_opacity[regularized_rows].mean()
                        )
                    regularizer = regularizer + float(
                        self.settings.get("scale_regularizer_weight", 0.01)
                    ) * regularized.get_scaling[regularized_rows].mean()
                loss = render_loss + regularizer
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite PFGS360 JOINT loss")
                if self.gaussian_update_scope == "all_render_contributors":
                    if regularizer.requires_grad:
                        regularizer.backward()
                else:
                    loss.backward()
                if pose_params:
                    self._clip_pose_gradients(
                        pose_params,
                        float(self.settings.get("pose_grad_clip_value", 1.0e-2)),
                    )
                self._mask_gaussian_gradients_and_moments(
                    optimizer,
                    visible_gaussians,
                )
                all_parameters = [parameter for group in parameter_groups for parameter in group["params"]]
                if not all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                    for parameter in all_parameters
                ):
                    raise FloatingPointError("Non-finite PFGS360 JOINT gradient")
                viewspace = package.get("viewspace_points")
                radii = package.get("radii")
                if track_gradients and torch.is_tensor(viewspace):
                    gradient = getattr(viewspace, "absgrad", None)
                    if gradient is None and (
                        bool(viewspace.is_leaf) or bool(viewspace.retains_grad)
                    ):
                        gradient = viewspace.grad
                    if (
                        torch.is_tensor(gradient)
                        and active_view is not None
                        and int(gradient.shape[0]) == int(active_view.rows.numel())
                    ):
                        expanded = gradient.new_zeros(
                            (self.map.anchor_count(), *gradient.shape[1:])
                        )
                        expanded[active_view.rows.to(gradient.device)] = gradient.detach()
                        gradient = expanded
                    if torch.is_tensor(gradient) and int(gradient.shape[0]) == self.map.anchor_count():
                        magnitude = torch.linalg.norm(gradient.detach(), dim=-1)
                        visible = (magnitude > 0.0) & visible_gaussians
                        assert grad_sum is not None and grad_count is not None
                        grad_sum[visible] += magnitude[visible]
                        grad_count[visible] += 1.0
                if (
                    track_gradients
                    and torch.is_tensor(radii)
                    and int(radii.numel()) == self.map.anchor_count()
                ):
                    assert max_radii is not None
                    max_radii = torch.maximum(max_radii, radii.detach().reshape(-1).to(max_radii))
                optimizer.step()
                if not all(bool(torch.isfinite(value).all()) for value in self.map.gaussian_parameters()):
                    raise FloatingPointError("Non-finite PFGS360 Gaussian parameter")
                last_loss = float(loss.detach().cpu())
        finally:
            for parameter, enabled in zip(sky_parameters, sky_requires_grad):
                parameter.requires_grad_(enabled)
        self.mapper._pfgs360_joint_steps = int(
            getattr(self.mapper, "_pfgs360_joint_steps", 0)
        ) + len(schedule)
        refine_every = (
            int(self.settings.get("refine_every_joint_steps", 100))
            if topology_refine_enabled
            else 0
        )
        refine = {"split": 0, "duplicate": 0, "culled": 0, "after": self.map.anchor_count()}
        self._store_moments(optimizer)
        conventional_refine_due = (
            refine_every > 0 and self.mapper._pfgs360_joint_steps % refine_every == 0
        )
        multiview_metrics: dict[str, float] = {}
        if multiview_densify_due and not conventional_refine_due:
            assert grad_sum is not None and grad_count is not None
            multiview_metrics = self._multiview_densify(
                observations,
                grad_sum / grad_count.clamp_min(1.0),
                grad_count > 0,
            )
        if conventional_refine_due:
            assert grad_sum is not None and grad_count is not None and max_radii is not None
            mean_grad = grad_sum / grad_count.clamp_min(1.0)
            refine = self.map.pfgs360_refine_topology(
                mean_grad,
                max_radii,
                grad_threshold=float(self.settings.get("absgrad_threshold", 8.0e-5)),
                split_scale_threshold=float(self.settings.get("split_scale_threshold", 0.01)),
                split_samples=int(self.settings.get("split_samples", 2)),
                cull_opacity=float(self.settings.get("cull_opacity", 0.005)),
                ood_distance=float(self.settings.get("ood_distance", 1.0e5)),
            )
            self._remap_moments()
        metrics = {
            **{f"joint_{key}": value for key, value in active_metrics.items()},
            **multiview_metrics,
            "joint_steps": float(len(schedule)),
            "joint_history_steps": float(history_steps),
            "joint_history_candidates": float(len(history_observations)),
            "joint_frozen_view_steps": float(frozen_steps),
            "joint_frozen_view_candidates": float(len(self.frozen_observations)),
            "joint_opacity_regularized_fraction": (
                sum(opacity_regularized_fractions) / len(opacity_regularized_fractions)
                if opacity_regularized_fractions
                else 1.0
            ),
            "joint_loss": last_loss,
            "joint_trainable_poses": float(len(pose_params)),
            "joint_gaussian_scope_sampled_view_visible": float(
                self.gaussian_update_scope == "sampled_view_visible"
            ),
            "joint_gaussian_scope_all_render_contributors": float(
                self.gaussian_update_scope == "all_render_contributors"
            ),
            "joint_gaussian_scope_recent_owner_chunks": float(
                self.gaussian_update_scope == "recent_owner_chunks"
            ),
            "joint_gaussian_owner_window_count": float(
                len(self.active_owner_window_ids)
                if self.gaussian_update_scope == "recent_owner_chunks"
                else 0
            ),
            "joint_gaussian_owner_rows": float(
                int(owner_scope_mask.sum().item())
                if owner_scope_mask is not None
                else 0
            ),
            "joint_visible_gaussians_mean": float(
                sum(visible_counts) / max(1, len(visible_counts))
            ),
            "joint_visible_gaussians_min": float(
                min(visible_counts) if visible_counts else 0
            ),
            "joint_visible_gaussians_max": float(
                max(visible_counts) if visible_counts else 0
            ),
            "joint_contributing_gaussians_mean": float(
                sum(visible_counts) / max(1, len(visible_counts))
                if self.gaussian_update_scope == "all_render_contributors"
                else 0.0
            ),
            "joint_contributing_gaussians_min": float(
                min(visible_counts)
                if visible_counts
                and self.gaussian_update_scope == "all_render_contributors"
                else 0
            ),
            "joint_contributing_gaussians_max": float(
                max(visible_counts)
                if visible_counts
                and self.gaussian_update_scope == "all_render_contributors"
                else 0
            ),
            **self._map_opacity_quantiles(),
        }
        if topology_refine_enabled:
            metrics.update(
                {
                    "refine_split": float(refine.get("split", 0)),
                    "refine_split_children": float(refine.get("split_children", 0)),
                    "refine_duplicate": float(refine.get("duplicate", 0)),
                    "refine_culled": float(refine.get("culled", 0)),
                }
            )
        return metrics

    def _initial_stage(
        self,
        observations,
        steps: int,
        seed: int,
    ) -> dict[str, float]:
        """Official first-chunk appearance/covariance optimization."""

        if not observations or int(steps) <= 0:
            return {"initial_steps": 0.0, "initial_loss": 0.0}
        parameter_groups = []
        for name in self.map._gaussian_parameter_names():
            if name == "xyz":
                continue
            parameter = getattr(self.map, name)
            parameter_groups.append(
                {
                    "params": [parameter],
                    "lr": float(
                        self.settings.get(
                            f"{name}_lr",
                            self.PARAMETER_LRS[name],
                        )
                    ),
                    "name": name,
                }
            )
        optimizer = torch.optim.Adam(
            parameter_groups,
            eps=float(self.settings.get("adam_eps", 1.0e-15)),
            weight_decay=0.0,
        )
        self._load_moments(optimizer)
        schedule = self._sampling_schedule(observations, int(steps), int(seed))
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) + 1907)
        frozen = [
            self.map.xyz,
            *self.map.skybox_parameters(),
            *[
                self.mapper.pose_deltas[int(observation.frame_id)].delta
                for observation in observations
            ],
        ]
        requires_grad = [parameter.requires_grad for parameter in frozen]
        last_loss = 0.0
        last_depth = 0.0
        try:
            for parameter in frozen:
                parameter.requires_grad_(False)
            for observation in schedule:
                optimizer.zero_grad(set_to_none=True)
                background = torch.rand(
                    3,
                    generator=generator,
                    dtype=torch.float32,
                ).to(device=self.device, dtype=self.dtype)
                package = self._render(
                    observation,
                    background=background,
                )
                target = observation.image.to(
                    device=self.device,
                    dtype=self.dtype,
                )
                mask = None
                if observation.sky_mask is not None and not self.joint_supervise_sky:
                    mask = ~observation.sky_mask.to(
                        device=self.device,
                        dtype=torch.bool,
                    )
                mask = self._photometric_mask(observation, mask)
                photometric, _ = pfgs360_photometric_loss(
                    package["render"],
                    target,
                    mask=mask,
                )
                depth_loss = photometric.new_zeros(())
                if observation.target_depth is not None:
                    rendered_depth = package["depth"].clamp_min(1.0e-6)
                    target_depth = observation.target_depth.to(
                        device=self.device,
                        dtype=self.dtype,
                    ).clamp_min(1.0e-6)
                    valid = (
                        torch.isfinite(rendered_depth)
                        & torch.isfinite(target_depth)
                        & (target_depth >= self.cfg.min_depth)
                        & (target_depth <= self.cfg.max_depth)
                    )
                    if observation.depth_confidence is not None:
                        valid &= observation.depth_confidence.to(
                            device=self.device,
                            dtype=self.dtype,
                        ) >= float(
                            self.settings.get(
                                "min_depth_confidence",
                                0.05,
                            )
                        )
                    if mask is not None:
                        valid &= mask
                    if bool(valid.any()):
                        residual = torch.log(
                            rendered_depth[valid] / target_depth[valid]
                        )
                        delta = residual.new_tensor(0.2)
                        absolute = residual.abs()
                        depth_loss = torch.where(
                            absolute <= delta,
                            0.5 * residual.square(),
                            delta * (absolute - 0.5 * delta),
                        ).mean()
                loss = photometric + float(
                    self.settings.get("initial_depth_weight", 0.01)
                ) * depth_loss
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(
                        "Non-finite PFGS360 INITIAL loss"
                    )
                loss.backward()
                if not all(
                    parameter.grad is None
                    or bool(torch.isfinite(parameter.grad).all())
                    for group in parameter_groups
                    for parameter in group["params"]
                ):
                    raise FloatingPointError(
                        "Non-finite PFGS360 INITIAL gradient"
                    )
                optimizer.step()
                if not all(
                    bool(torch.isfinite(value).all())
                    for value in self.map.gaussian_parameters()
                ):
                    raise FloatingPointError(
                        "Non-finite PFGS360 INITIAL parameter"
                    )
                last_loss = float(loss.detach().cpu())
                last_depth = float(depth_loss.detach().cpu())
        finally:
            for parameter, enabled in zip(frozen, requires_grad):
                parameter.requires_grad_(enabled)
        self._store_moments(optimizer)
        return {
            "initial_steps": float(len(schedule)),
            "initial_loss": last_loss,
            "initial_depth_loss": last_depth,
            "initial_xyz_frozen": 1.0,
            "initial_pose_frozen": 1.0,
        }

    @staticmethod
    def _exponential_lr(
        initial: float,
        final: float,
        step: int,
        total_steps: int,
    ) -> float:
        if total_steps <= 1 or initial == final:
            return float(final if total_steps <= 1 else initial)
        fraction = float(step) / float(max(1, total_steps - 1))
        return float(
            math.exp(
                math.log(max(initial, 1.0e-20)) * (1.0 - fraction)
                + math.log(max(final, 1.0e-20)) * fraction
            )
        )

    def _official_joint_stage(
        self,
        observations,
        steps: int,
        seed: int,
        *,
        stage_name: str,
        topology_steps: int,
        xyz_lr_final: float | None = None,
        pose_lr_final: float | None = None,
    ) -> dict[str, float]:
        """Full-tensor PFGS360 joint optimization with in-stage topology."""

        if not observations or int(steps) <= 0:
            return {
                f"{stage_name}_steps": 0.0,
                f"{stage_name}_loss": 0.0,
            }
        fixed_frame = min(int(value.frame_id) for value in observations)
        pose_params = [
            self.mapper.pose_deltas[int(obs.frame_id)].delta
            for obs in observations
            if int(obs.frame_id) != fixed_frame
        ]
        xyz_lr = float(
            self.settings.get("xyz_lr", self.PARAMETER_LRS["xyz"])
        )
        pose_lr = float(self.settings.get("joint_pose_lr", 1.0e-3))
        xyz_final = xyz_lr if xyz_lr_final is None else float(xyz_lr_final)
        pose_final = pose_lr if pose_lr_final is None else float(pose_lr_final)
        pose_optimizer_state: dict[
            torch.nn.Parameter,
            dict[str, object],
        ] = {}

        def make_optimizer() -> torch.optim.Optimizer:
            groups = []
            for name in self.map._gaussian_parameter_names():
                parameter = getattr(self.map, name)
                groups.append(
                    {
                        "params": [parameter],
                        "lr": float(
                            self.settings.get(
                                f"{name}_lr",
                                self.PARAMETER_LRS[name],
                            )
                        ),
                        "name": name,
                    }
                )
            if pose_params:
                groups.append(
                    {
                        "params": pose_params,
                        "lr": pose_lr,
                        "name": "poses",
                    }
                )
            value = torch.optim.Adam(
                groups,
                eps=float(self.settings.get("adam_eps", 1.0e-15)),
                weight_decay=0.0,
            )
            self._load_moments(value)
            for parameter, state in pose_optimizer_state.items():
                value.state[parameter] = {
                    field: (
                        item.detach().clone().cpu()
                        if field == "step" and torch.is_tensor(item)
                        else item.detach().clone().to(parameter)
                        if torch.is_tensor(item)
                        else item
                    )
                    for field, item in state.items()
                }
            return value

        optimizer = make_optimizer()
        schedule = self._sampling_schedule(observations, int(steps), int(seed))
        background_generator = torch.Generator(device="cpu")
        background_generator.manual_seed(int(seed) + 2909)
        topology_enabled = int(topology_steps) > 0
        refine_every = max(
            1,
            int(self.settings.get("refine_every_joint_steps", 100)),
        )
        grad_sum = torch.zeros(self.map.anchor_count(), device=self.device)
        grad_count = torch.zeros_like(grad_sum)
        max_radii = torch.zeros_like(grad_sum)
        topology_totals = {
            "split": 0,
            "split_children": 0,
            "duplicate": 0,
            "culled": 0,
        }
        last_loss = 0.0
        sky_parameters = self.map.skybox_parameters()
        sky_requires_grad = [
            parameter.requires_grad for parameter in sky_parameters
        ]
        fixed_pose = self.mapper.pose_deltas[fixed_frame].delta
        fixed_pose_requires_grad = fixed_pose.requires_grad
        try:
            for parameter in sky_parameters:
                parameter.requires_grad_(False)
            fixed_pose.requires_grad_(False)
            for step_index, observation in enumerate(schedule):
                progress_step = step_index
                for group in optimizer.param_groups:
                    name = str(group.get("name", ""))
                    if name == "xyz":
                        group["lr"] = self._exponential_lr(
                            xyz_lr,
                            xyz_final,
                            progress_step,
                            len(schedule),
                        )
                    elif name == "poses":
                        group["lr"] = self._exponential_lr(
                            pose_lr,
                            pose_final,
                            progress_step,
                            len(schedule),
                        )
                optimizer.zero_grad(set_to_none=True)
                background = torch.rand(
                    3,
                    generator=background_generator,
                    dtype=torch.float32,
                ).to(device=self.device, dtype=self.dtype)
                package = self._render(
                    observation,
                    background=background,
                )
                target = observation.image.to(
                    device=self.device,
                    dtype=self.dtype,
                )
                mask = None
                if observation.sky_mask is not None:
                    mask = ~observation.sky_mask.to(
                        device=self.device,
                        dtype=torch.bool,
                    )
                mask = self._photometric_mask(observation, mask)
                render_loss, _ = pfgs360_photometric_loss(
                    package["render"],
                    target,
                    mask=mask,
                )
                distortion = package.get("render_distort")
                if torch.is_tensor(distortion):
                    balance = pfgs360_spherical_weight(
                        int(target.shape[-2]),
                        int(target.shape[-1]),
                        device=target.device,
                        dtype=target.dtype,
                    )
                    render_loss = render_loss + float(
                        self.settings.get("distortion_weight", 0.01)
                    ) * (
                        balance
                        * distortion
                        / package["depth"].clamp_min(1.0e-3)
                    ).mean().nan_to_num()
                regularizer = render_loss.new_zeros(())
                scaling = self.map.get_scaling
                opacity = self.map.get_opacity
                if int(self.map.anchor_count()) > 0:
                    regularizer = regularizer + float(
                        self.settings.get(
                            "opacity_regularizer_weight",
                            0.01,
                        )
                    ) * opacity.mean()
                    regularizer = regularizer + float(
                        self.settings.get(
                            "scale_regularizer_weight",
                            0.01,
                        )
                    ) * scaling.mean()
                    if (
                        (step_index + 1)
                        % int(self.settings.get("phys_ratio_every", 10))
                        == 0
                    ):
                        ratio = scaling.amax(dim=-1) / scaling.amin(
                            dim=-1
                        ).clamp_min(1.0e-8)
                        excessive = ratio - float(
                            self.settings.get(
                                "scale_ratio_threshold",
                                10.0,
                            )
                        )
                        positive = excessive[excessive > 0.0]
                        physical = (
                            positive.mean()
                            if int(positive.numel()) > 0
                            else excessive.new_zeros(())
                        )
                        regularizer = regularizer + float(
                            self.settings.get("phys_ratio_weight", 0.1)
                        ) * physical
                loss = render_loss + regularizer
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(
                        f"Non-finite PFGS360 {stage_name.upper()} loss"
                    )
                loss.backward()
                if pose_params:
                    self._clip_pose_gradients(
                        pose_params,
                        float(
                            self.settings.get(
                                "pose_grad_clip_value",
                                1.0e-2,
                            )
                        ),
                    )
                all_parameters = [
                    parameter
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                ]
                if not all(
                    parameter.grad is None
                    or bool(torch.isfinite(parameter.grad).all())
                    for parameter in all_parameters
                ):
                    raise FloatingPointError(
                        f"Non-finite PFGS360 {stage_name.upper()} gradient"
                    )
                viewspace = package.get("viewspace_points")
                radii = package.get("radii")
                if topology_enabled and torch.is_tensor(viewspace):
                    gradient = getattr(viewspace, "absgrad", None)
                    if gradient is None and (
                        bool(viewspace.is_leaf) or bool(viewspace.retains_grad)
                    ):
                        gradient = viewspace.grad
                    if (
                        torch.is_tensor(gradient)
                        and int(gradient.shape[0]) == self.map.anchor_count()
                    ):
                        magnitude = torch.linalg.norm(
                            gradient.detach(),
                            dim=-1,
                        )
                        visible = magnitude > 0.0
                        grad_sum[visible] += magnitude[visible]
                        grad_count[visible] += 1.0
                if (
                    topology_enabled
                    and torch.is_tensor(radii)
                    and int(radii.numel()) == self.map.anchor_count()
                ):
                    max_radii = torch.maximum(
                        max_radii,
                        radii.detach().reshape(-1).to(max_radii),
                    )
                optimizer.step()
                if not all(
                    bool(torch.isfinite(value).all())
                    for value in self.map.gaussian_parameters()
                ):
                    raise FloatingPointError(
                        f"Non-finite PFGS360 {stage_name.upper()} parameter"
                    )
                if not all(
                    bool(torch.isfinite(parameter).all())
                    for parameter in pose_params
                ):
                    raise FloatingPointError(
                        f"Non-finite PFGS360 {stage_name.upper()} pose parameter"
                    )
                last_loss = float(loss.detach().cpu())
                self.mapper._pfgs360_joint_steps = int(
                    getattr(self.mapper, "_pfgs360_joint_steps", 0)
                ) + 1
                self.mapper._pfgs360_official_global_step = int(
                    getattr(
                        self.mapper,
                        "_pfgs360_official_global_step",
                        0,
                    )
                ) + 1
                self.mapper._pfgs360_densification_state = {
                    "grad_sum": grad_sum.detach(),
                    "grad_count": grad_count.detach(),
                    "max_radii": max_radii.detach(),
                }
                stage_step = step_index + 1
                if (
                    topology_enabled
                    and stage_step <= int(topology_steps)
                    and stage_step % refine_every == 0
                ):
                    pose_optimizer_state.clear()
                    for parameter in pose_params:
                        state = optimizer.state.get(parameter)
                        if state:
                            pose_optimizer_state[parameter] = {
                                field: (
                                    item.detach().clone()
                                    if torch.is_tensor(item)
                                    else item
                                )
                                for field, item in state.items()
                            }
                    self._store_moments(optimizer)
                    mean_grad = grad_sum / grad_count.clamp_min(1.0)
                    camera_centers = torch.stack(
                        [
                            self._pose(observation)[:3, 3].detach()
                            for observation in observations
                        ],
                        dim=0,
                    )
                    refined = self.map.pfgs360_refine_topology(
                        mean_grad,
                        max_radii,
                        grad_threshold=float(
                            self.settings.get(
                                "absgrad_threshold",
                                8.0e-5,
                            )
                        ),
                        split_scale_threshold=float(
                            self.settings.get(
                                "split_scale_threshold",
                                0.01,
                            )
                        ),
                        split_samples=int(
                            self.settings.get("split_samples", 2)
                        ),
                        cull_opacity=float(
                            self.settings.get("cull_opacity", 0.005)
                        ),
                        ood_distance=float(
                            self.settings.get("ood_distance", 1.0e5)
                        ),
                        camera_centers=camera_centers,
                        ood_chunk_size=int(
                            self.settings.get("ood_chunk_size", 8192)
                        ),
                    )
                    for key in topology_totals:
                        topology_totals[key] += int(refined.get(key, 0))
                    self._remap_moments()
                    optimizer = make_optimizer()
                    grad_sum = torch.zeros(
                        self.map.anchor_count(),
                        device=self.device,
                    )
                    grad_count = torch.zeros_like(grad_sum)
                    max_radii = torch.zeros_like(grad_sum)
        finally:
            fixed_pose.requires_grad_(fixed_pose_requires_grad)
            for parameter, enabled in zip(
                sky_parameters,
                sky_requires_grad,
            ):
                parameter.requires_grad_(enabled)
        self._store_moments(optimizer)
        self.mapper._pfgs360_densification_state = {
            "grad_sum": grad_sum.detach(),
            "grad_count": grad_count.detach(),
            "max_radii": max_radii.detach(),
        }
        return {
            f"{stage_name}_steps": float(len(schedule)),
            f"{stage_name}_loss": last_loss,
            f"{stage_name}_trainable_poses": float(len(pose_params)),
            f"{stage_name}_full_tensor_gaussians": 1.0,
            f"{stage_name}_topology_split": float(
                topology_totals["split"]
            ),
            f"{stage_name}_topology_split_children": float(
                topology_totals["split_children"]
            ),
            f"{stage_name}_topology_duplicate": float(
                topology_totals["duplicate"]
            ),
            f"{stage_name}_topology_culled": float(
                topology_totals["culled"]
            ),
            f"{stage_name}_xyz_lr_final": self._exponential_lr(
                xyz_lr,
                xyz_final,
                max(0, len(schedule) - 1),
                len(schedule),
            ),
            f"{stage_name}_pose_lr_final": self._exponential_lr(
                pose_lr,
                pose_final,
                max(0, len(schedule) - 1),
                len(schedule),
            ),
        }

    def run(
        self,
        *,
        frame_ids: list[int] | tuple[int, ...],
        new_frame_ids: list[int] | tuple[int, ...],
        owner_window_id: int,
        camera_steps: int = 50,
        joint_steps: int = 50,
        seed: int = 123,
    ) -> dict[str, float]:
        snapshot_started = time.perf_counter()
        state = self._snapshot()
        snapshot_seconds = float(time.perf_counter() - snapshot_started)
        owner_before = self.map.lazy_owner_transform_state()
        try:
            observations = self._observations(frame_ids)
            if not observations:
                raise RuntimeError("PFGS360 full backend has no registered observations")
            metrics: dict[str, float] = {
                "strategy_pfgs360_full_50_50": 1.0,
                "visited_frames": float(len(observations)),
                "state_storage_on_map_device": float(
                    self._state_storage_device().type == self.device.type
                    and self._state_storage_device() == self.device
                ),
                "snapshot_seconds": snapshot_seconds,
            }
            bootstrap = self._bootstrap(observations, int(owner_window_id))
            metrics.update({f"bootstrap_{key}": float(value) for key, value in bootstrap.items()})
            refined_bootstrap = self.uses_refined_anchor_growth and int(
                bootstrap.get("inserted", 0)
            ) > 0
            if self.uses_refined_anchor_growth and self.map.anchor_count() == 0:
                raise RuntimeError("Refined-anchor bootstrap produced an empty map")
            started = self._profile_clock()
            metrics.update(self._camera_stage(observations, int(camera_steps), int(seed)))
            metrics["camera_seconds"] = float(self._profile_clock() - started)
            started = self._profile_clock()
            if refined_bootstrap:
                metrics.update(
                    {
                        "dia_render_views": 0.0,
                        "dia_query_views": 0.0,
                        "dia_first_window_passthrough": 1.0,
                    }
                )
            else:
                metrics.update(
                    self._dia(
                        observations,
                        tuple(int(value) for value in new_frame_ids),
                        int(owner_window_id),
                    )
                )
            metrics["dia_seconds"] = float(self._profile_clock() - started)
            if not refined_bootstrap:
                started = self._profile_clock()
                metrics.update(
                    self._sky_occluder_cleanup(
                        observations,
                        tuple(int(value) for value in new_frame_ids),
                    )
                )
                metrics["sky_occluder_seconds"] = float(
                    self._profile_clock() - started
                )
            started = self._profile_clock()
            metrics.update(
                self._joint_stage(
                    observations,
                    int(joint_steps),
                    int(seed) + 1,
                    owner_window_id=int(owner_window_id),
                )
            )
            metrics["joint_seconds"] = float(self._profile_clock() - started)
            if self.fusion_v2.enabled and self.fusion_v2.lifecycle.enabled:
                started = time.perf_counter()
                metrics.update(
                    self._fusion_v2_lifecycle(observations, int(owner_window_id))
                )
                metrics["fusion_v2_lifecycle_ms"] = 1000.0 * float(
                    time.perf_counter() - started
                )
            elif (
                self.world_voxel_fusion.enabled
                and self.world_voxel_fusion.lifecycle.enabled
            ):
                started = time.perf_counter()
                lifecycle = self._fusion_v2_lifecycle(
                    observations,
                    int(owner_window_id),
                    config=self.world_voxel_fusion.lifecycle,
                    update_statistics=True,
                )
                metrics.update(
                    {
                        key.replace("fusion_v2_", "world_voxel_fusion_", 1): value
                        for key, value in lifecycle.items()
                    }
                )
                metrics["world_voxel_fusion_lifecycle_ms"] = 1000.0 * float(
                    time.perf_counter() - started
                )
            if self.multiview.prune.enabled:
                metrics.update(
                    self._multiview_prune(observations, int(owner_window_id))
                )
            if self.low_opacity_prune_enabled:
                metrics.update(self._low_opacity_prune())
            backend_cfg = dict(
                self.map.config.get("SphericalSelfiGlobalBackend", {}) or {}
            )
            voxel_cfg = dict(backend_cfg.get("voxel_fusion", {}) or {})
            maximum = max(0, int(voxel_cfg.get("max_total_gaussians", 0)))
            capacity_removed = 0
            if maximum > 0 and self.map.anchor_count() > maximum:
                score = self._capacity_scores()
                retained = torch.topk(score, k=maximum, largest=True).indices
                keep = torch.zeros(self.map.anchor_count(), device=self.device, dtype=torch.bool)
                keep[retained] = True
                capacity_removed = self.map.prune_anchors(~keep)
                self._remap_moments()
            if not self._owner_state_equal(
                self.map.lazy_owner_transform_state(), owner_before
            ):
                raise RuntimeError("PFGS360 optimization modified an owner Sim3 transform")
            if not all(bool(torch.isfinite(value).all()) for value in self.map.gaussian_parameters()):
                raise FloatingPointError("PFGS360 transaction ended with non-finite map state")
            metrics["anchors_after"] = float(self.map.anchor_count())
            metrics["capacity_removed"] = float(capacity_removed)
            metrics["window_rollback"] = 0.0
            return metrics
        except Exception:
            self._restore(state)
            raise

    def _map_opacity_quantiles(self) -> dict[str, float]:
        """Diagnostics: map opacity / max-scale quantiles on a strided subsample."""

        count = self.map.anchor_count()
        if count == 0:
            return {}
        stride = max(1, count // 200_000)
        with torch.no_grad():
            opacity = self.map.opacity_logit.detach()[::stride].reshape(-1).float().sigmoid()
            scale = self.map.get_scaling.detach()[::stride].float().amax(dim=-1)
            levels = torch.tensor([0.1, 0.5, 0.9], device=opacity.device)
            opacity_q = torch.quantile(opacity, levels).tolist()
            scale_q = torch.quantile(scale, levels.to(scale.device)).tolist()
        return {
            "map_opacity_q10": float(opacity_q[0]),
            "map_opacity_q50": float(opacity_q[1]),
            "map_opacity_q90": float(opacity_q[2]),
            "map_max_scale_q50": float(scale_q[1]),
            "map_max_scale_q90": float(scale_q[2]),
        }

    def _capacity_scores(self) -> torch.Tensor:
        """Retention score of the global capacity limit (higher is kept).

        Default: refiner quality + opacity.  World-voxel fusion ranks by the
        persistent lifecycle statistics instead (opacity x multi-view support
        / attributed photometric error).
        """

        opacity = self.map.get_opacity.detach().view(-1)
        if not self.world_voxel_fusion.enabled:
            return self.map._anchor_quality.to(self.device) + opacity
        return world_voxel_capacity_score(
            opacity,
            self.map._anchor_visibility_count.to(self.device),
            self.map._anchor_render_error_ema.to(self.device),
            error_scale=float(self.world_voxel_fusion.capacity_error_scale),
        )

    def _fusion_v2_lifecycle(
        self,
        observations,
        owner_window_id: int,
        *,
        config: FusionV2LifecycleConfig | None = None,
        update_statistics: bool = False,
    ) -> dict[str, float]:
        """Chunked multi-view importance pruning every N windows (fusion v2).

        Every scoped view is rendered once for its photometric error and once
        with query attribution ``[1, |error|]``; per Gaussian this accumulates
        the multi-view blending weight (coverage) and the attributed error.
        Gaussians seen in the scope whose summed coverage stays below
        ``min_contribution`` are pruned (bounded by ``max_prune_fraction``).
        With ``update_statistics`` (world-voxel fusion) the per-Gaussian view
        count and an EMA of the attributed error are also persisted in the
        map metadata, which then ranks the capacity limit.
        """

        config = self.fusion_v2.lifecycle if config is None else config
        if int(owner_window_id) % int(config.interval_windows) != 0:
            return {"fusion_v2_lifecycle_ran": 0.0}
        count = self.map.anchor_count()
        if count == 0 or not observations:
            return {"fusion_v2_lifecycle_ran": 0.0}
        contribution = torch.zeros(count, device=self.device, dtype=torch.float32)
        attributed_error = torch.zeros_like(contribution)
        visible_views = torch.zeros(count, device=self.device, dtype=torch.int32)
        with torch.no_grad():
            for observation in observations:
                target = observation.image.to(device=self.device, dtype=self.dtype)
                rendered = self._render(observation)["render"].detach()
                error = (rendered.reshape(target.shape) - target).abs().mean(dim=0)
                query = torch.stack([torch.ones_like(error), error], dim=-1)
                lifecycle_invalid = self._invalid_region_mask(observation)
                if lifecycle_invalid is not None:
                    # Occluder pixels contribute neither coverage nor error.
                    query = query * (~lifecycle_invalid[0]).to(query).unsqueeze(-1)
                package = self._render(observation, query_values=query.float())
                answers = package.get("query_answers")
                accum = package.get("accum_visible")
                if not (torch.is_tensor(answers) and torch.is_tensor(accum)):
                    raise RuntimeError(
                        "fusion_v2 lifecycle requires query_answers and accum_visible"
                    )
                if tuple(answers.shape) != (count, 2):
                    raise RuntimeError("fusion_v2 lifecycle query answer shape mismatch")
                finite = torch.isfinite(answers).all(dim=-1)
                contribution += torch.where(
                    finite, answers[:, 0].float(), torch.zeros_like(contribution)
                )
                attributed_error += torch.where(
                    finite, answers[:, 1].float(), torch.zeros_like(contribution)
                )
                visible_views += (torch.isfinite(accum) & (accum > 0.0)).int().reshape(-1)
                del package, answers, accum
        prune = fusion_v2_lifecycle_prune_mask(contribution, visible_views, config)
        scored = visible_views > 0
        mean_error = attributed_error[scored] / contribution[scored].clamp_min(1.0e-8)
        if update_statistics and bool(scored.any()):
            rows = torch.nonzero(scored, as_tuple=False).flatten().cpu()
            previous_count = self.map._anchor_visibility_count.index_select(0, rows)
            previous_error = self.map._anchor_render_error_ema.index_select(0, rows)
            decay = float(self.world_voxel_fusion.error_ema_decay)
            current_error = mean_error.detach().cpu().float()
            self.map._anchor_render_error_ema[rows] = torch.where(
                previous_count > 0,
                decay * previous_error + (1.0 - decay) * current_error,
                current_error,
            )
            self.map._anchor_visibility_count[rows] = previous_count + visible_views[
                scored
            ].detach().cpu().to(previous_count.dtype)
        removed = 0
        if bool(prune.any()):
            removed = int(self.map.prune_anchors(prune))
            self._remap_moments()
        return {
            "fusion_v2_lifecycle_ran": 1.0,
            "fusion_v2_lifecycle_views": float(len(observations)),
            "fusion_v2_lifecycle_scored": float(scored.sum().item()),
            "fusion_v2_lifecycle_pruned": float(removed),
            "fusion_v2_lifecycle_mean_attributed_error": float(
                mean_error.mean().item() if int(mean_error.numel()) > 0 else 0.0
            ),
        }

    def _apply_capacity_limit(self) -> int:
        backend_cfg = dict(
            self.map.config.get("SphericalSelfiGlobalBackend", {}) or {}
        )
        voxel_cfg = dict(backend_cfg.get("voxel_fusion", {}) or {})
        maximum = max(0, int(voxel_cfg.get("max_total_gaussians", 0)))
        if maximum <= 0 or self.map.anchor_count() <= maximum:
            return 0
        score = self._capacity_scores()
        retained = torch.topk(score, k=maximum, largest=True).indices
        keep = torch.zeros(
            self.map.anchor_count(),
            device=self.device,
            dtype=torch.bool,
        )
        keep[retained] = True
        removed = self.map.prune_anchors(~keep)
        self._remap_moments()
        return int(removed)

    def run_official_chunkwise(
        self,
        *,
        frame_ids: list[int] | tuple[int, ...],
        new_frame_ids: list[int] | tuple[int, ...],
        owner_window_id: int,
        initial_steps: int,
        camera_steps: int,
        joint_steps: int,
        seed: int,
    ) -> dict[str, float]:
        """Execute INITIAL or CAMERA->DIA->JOINT without quality rollback."""

        observations = self._observations(frame_ids)
        if not observations:
            raise RuntimeError(
                "PFGS360 official backend has no registered observations"
            )
        owner_before = self.map.lazy_owner_transform_state()
        metrics: dict[str, float] = {
            "strategy_pfgs360_official_chunkwise": 1.0,
            "visited_frames": float(len(observations)),
            "rollback_policy_none": 1.0,
        }
        is_first_chunk = self.map.anchor_count() == 0
        chunk_index = int(
            getattr(self.mapper, "_pfgs360_official_chunk_index", 0)
        )
        self.map.active_sh_degree = min(
            int(self.map.max_sh_degree),
            max(0, chunk_index),
        )
        if is_first_chunk:
            self.mapper._pfgs360_official_stage = "initial"
            checkpoint = self._save_recovery_checkpoint("before_initial")
            bootstrap = self._bootstrap(
                observations,
                int(owner_window_id),
            )
            metrics.update(
                {
                    f"bootstrap_{key}": float(value)
                    for key, value in bootstrap.items()
                }
            )
            if self.map.anchor_count() == 0:
                raise RuntimeError(
                    "PFGS360 INITIAL bootstrap produced an empty map"
                )
            started = self._profile_clock()
            metrics.update(
                self._initial_stage(
                    observations,
                    int(initial_steps),
                    int(seed),
                )
            )
            metrics["initial_seconds"] = float(
                self._profile_clock() - started
            )
            metrics["recovery_checkpoint_saved"] = float(
                checkpoint is not None
            )
            metrics["dia_first_window_passthrough"] = 1.0
        else:
            self.mapper._pfgs360_official_stage = "camera"
            checkpoint = self._save_recovery_checkpoint("before_camera")
            started = self._profile_clock()
            metrics.update(
                self._camera_stage(
                    observations,
                    int(camera_steps),
                    int(seed),
                )
            )
            metrics["camera_seconds"] = float(
                self._profile_clock() - started
            )
            self.mapper._pfgs360_official_stage = "dia"
            started = self._profile_clock()
            metrics.update(
                self._dia(
                    observations,
                    tuple(int(value) for value in new_frame_ids),
                    int(owner_window_id),
                )
            )
            metrics["dia_seconds"] = float(self._profile_clock() - started)
            self.mapper._pfgs360_official_stage = "joint"
            started = self._profile_clock()
            metrics.update(
                self._official_joint_stage(
                    observations,
                    int(joint_steps),
                    int(seed) + 1,
                    stage_name="joint",
                    topology_steps=int(joint_steps),
                )
            )
            metrics["joint_seconds"] = float(
                self._profile_clock() - started
            )
            metrics["recovery_checkpoint_saved"] = float(
                checkpoint is not None
            )
        capacity_removed = self._apply_capacity_limit()
        if not self._owner_state_equal(
            self.map.lazy_owner_transform_state(),
            owner_before,
        ):
            raise RuntimeError(
                "PFGS360 stage modified an owner Sim(3) before graph writeback"
            )
        if not all(
            bool(torch.isfinite(value).all())
            for value in self.map.gaussian_parameters()
        ):
            raise FloatingPointError(
                "PFGS360 official stage ended with non-finite map state"
            )
        self.mapper._pfgs360_official_chunk_index = chunk_index + 1
        self.mapper._pfgs360_official_stage = "idle"
        metrics["active_sh_degree"] = float(self.map.active_sh_degree)
        metrics["anchors_after"] = float(self.map.anchor_count())
        metrics["capacity_removed"] = float(capacity_removed)
        metrics["window_rollback"] = 0.0
        return metrics

    def run_official_finetune(
        self,
        *,
        frame_ids: list[int] | tuple[int, ...],
        steps: int,
        topology_steps: int,
        seed: int,
    ) -> dict[str, float]:
        """Run the user-specified 10k-step final full-history polish."""

        observations = self._observations(frame_ids)
        if not observations:
            raise RuntimeError(
                "PFGS360 FINETUNE has no registered observations"
            )
        self.mapper._pfgs360_official_stage = "finetune"
        checkpoint = self._save_recovery_checkpoint("before_finetune")
        started = self._profile_clock()
        metrics = self._official_joint_stage(
            observations,
            int(steps),
            int(seed),
            stage_name="finetune",
            topology_steps=int(topology_steps),
            xyz_lr_final=float(
                self.settings.get("finetune_xyz_lr_final", 1.6e-6)
            ),
            pose_lr_final=float(
                self.settings.get("finetune_pose_lr_final", 5.0e-6)
            ),
        )
        metrics["finetune_seconds"] = float(
            self._profile_clock() - started
        )
        metrics["finetune_topology_steps"] = float(topology_steps)
        metrics["recovery_checkpoint_saved"] = float(
            checkpoint is not None
        )
        metrics["capacity_removed"] = float(self._apply_capacity_limit())
        metrics["anchors_after"] = float(self.map.anchor_count())
        metrics["window_rollback"] = 0.0
        self.mapper._pfgs360_official_stage = "idle"
        return metrics
