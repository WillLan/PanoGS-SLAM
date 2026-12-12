"""Held-out target views for the Stage 2 head / Stage 3 refiner v3 training.

A ``wid3r_pano`` window of ``V + T`` GT frames is split into ``V`` input views
(view 0 always stays an input, so the window frame is unchanged) and ``T``
held-out targets.  Only the inputs go through the frozen backbone; the targets
supervise novel-view rendering.  Poses come from GT (``pose_source=gt_scaled``):
the window's view-0-anchored GT poses with the translation divided by one
detached median depth ratio ``s = median(gt / predicted)``, i.e. expressed in
the backbone's depth scale.  The render loss of a target is restricted to
pixels with valid GT depth that are covisible with at least one input view
(:func:`geometry.gt_spherical_correspondence.dense_gt_covisibility`).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from geometry.gt_spherical_correspondence import dense_gt_covisibility
from losses.spherical_gaussian_render_loss import (
    _weighted_mean,
    latitude_area_weights,
    periodic_ssim_map,
    resize_gt_depth_to,
    spherical_psnr,
)

VIEW_KEYS = ("images", "depths", "valid", "poses_c2w", "frame_ids", "sky")


HELDOUT_SELECTIONS = ("random", "interior")


def split_window(
    views: int,
    targets: int,
    generator: torch.Generator | None = None,
    *,
    selection: str = "random",
) -> tuple[list[int], list[int]]:
    """Random ``(inputs, targets)`` view indices; view 0 is always an input.

    ``selection="interior"`` also keeps the last view an input, so the targets
    come from views ``1 .. views-2`` (between two inputs in a temporal window).
    """

    count, held = int(views), int(targets)
    if selection not in HELDOUT_SELECTIONS:
        raise ValueError(f"held-out selection must be one of {HELDOUT_SELECTIONS}, got {selection!r}.")
    if held <= 0:
        return list(range(count)), []
    if count - held < 2:
        raise ValueError(f"A window of {count} views cannot hold out {held} targets and keep 2 inputs.")
    if selection == "interior":
        if count - 2 < held:
            raise ValueError(f"A window of {count} views has fewer than {held} interior views.")
        order = torch.randperm(count - 2, generator=generator) + 1
        chosen = sorted(int(v) for v in order[:held])
        return [v for v in range(count) if v not in chosen], chosen
    order = torch.randperm(count - 1, generator=generator) + 1
    chosen = sorted(int(v) for v in order[:held])
    return [v for v in range(count) if v not in chosen], chosen


def subset_views(batch: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    """Batch restricted to ``indices`` along the view axis (other keys shared)."""

    out = dict(batch)
    index = torch.as_tensor(indices, dtype=torch.long)
    for key in VIEW_KEYS:
        value = batch.get(key)
        if torch.is_tensor(value) and value.ndim >= 2:
            out[key] = value.index_select(1, index.to(value.device))
    return out


def gt_depth_at(batch: dict[str, Any], size: tuple[int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """GT radial depth / validity ``BxVxhxw`` at ``size`` (explicit nearest resize)."""

    pairs = [resize_gt_depth_to(batch["depths"][b], batch["valid"][b], size) for b in range(int(batch["depths"].shape[0]))]
    return torch.stack([p[0] for p in pairs]).to(device), torch.stack([p[1] for p in pairs]).to(device)


def sky_at(batch: dict[str, Any], size: tuple[int, int], device: torch.device) -> torch.Tensor | None:
    """Dataset sky label ``BxVxhxw`` (``None`` when no source of the batch has one)."""

    sky = batch.get("sky")
    known = batch.get("sky_known")
    if sky is None or known is None:
        return None
    known_t = torch.as_tensor(known, dtype=torch.bool).reshape(-1)
    if not bool(known_t.any()):
        return None
    value = sky.float().reshape(-1, 1, *sky.shape[-2:])
    if tuple(value.shape[-2:]) != tuple(size):
        value = F.interpolate(value, size=tuple(int(v) for v in size), mode="nearest")
    value = (value > 0.5).reshape(*sky.shape[:2], *value.shape[-2:])
    return (value & known_t.view(-1, 1, 1, 1).to(value.device)).to(device)


def window_depth_scale(
    predicted: torch.Tensor,
    gt_depth: torch.Tensor,
    gt_valid: torch.Tensor,
    *,
    min_pixels: int = 256,
) -> torch.Tensor:
    """Per-window detached ``median(gt / predicted)`` over valid pixels (``B``)."""

    pred = predicted.reshape(gt_depth.shape).float()
    scales = []
    for b in range(int(gt_depth.shape[0])):
        ok = gt_valid[b].bool() & (gt_depth[b] > 0) & torch.isfinite(pred[b]) & (pred[b] > 1.0e-4)
        if int(ok.sum()) < int(min_pixels):
            scales.append(pred.new_tensor(1.0))
        else:
            scales.append(torch.median(gt_depth[b][ok] / pred[b][ok]))
    return torch.stack(scales).detach()


def gt_scaled_poses(gt_c2w: torch.Tensor, scale: torch.Tensor, anchor: torch.Tensor | None = None) -> torch.Tensor:
    """GT poses relative to ``anchor`` (default: view 0) in the backbone scale.

    ``gt_c2w`` is ``BxVx4x4``; ``scale`` is ``B`` (GT units per backbone unit).
    """

    poses = gt_c2w.float()
    base = poses[:, :1] if anchor is None else anchor.float().reshape(-1, 1, 4, 4)
    relative = torch.linalg.inv(base) @ poses
    relative = relative.clone()
    relative[..., :3, 3] = relative[..., :3, 3] / scale.float().clamp_min(1.0e-6).view(-1, 1, 1)
    return relative


def target_render_masks(
    gt_depth: torch.Tensor,
    gt_valid: torch.Tensor,
    gt_c2w: torch.Tensor,
    targets: list[int],
    inputs: list[int],
    *,
    sky: torch.Tensor | None = None,
    occlusion_rel_thresh: float = 0.05,
) -> torch.Tensor:
    """``BxTxhxw`` loss mask of the targets: valid GT, not sky, covisible with an input."""

    covisible, known = dense_gt_covisibility(
        gt_depth,
        gt_valid,
        gt_c2w,
        query_views=targets,
        against_views=inputs,
        occlusion_rel_thresh=occlusion_rel_thresh,
    )
    mask = covisible & known
    if sky is not None:
        mask = mask & ~sky[:, targets].to(mask.device)
    return mask


def masked_render_terms(
    rendered: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    dssim_weight: float = 0.0,
    lpips_weight: float = 0.0,
    lpips_model: torch.nn.Module | None = None,
) -> dict[str, torch.Tensor]:
    """Area-weighted masked L1 + DSSIM (+ LPIPS on the mask composite) of one ``3xHxW`` view."""

    target = target.to(device=rendered.device, dtype=rendered.dtype)
    height, width = int(rendered.shape[-2]), int(rendered.shape[-1])
    weight = latitude_area_weights(height, width, device=rendered.device, dtype=rendered.dtype)
    if mask is not None:
        weight = weight * mask.to(device=rendered.device, dtype=rendered.dtype).reshape(1, height, width)
    zero = rendered.sum() * 0.0
    l1 = _weighted_mean((rendered - target).abs(), weight)
    dssim = zero
    if float(dssim_weight) != 0.0:
        ssim = periodic_ssim_map(rendered.unsqueeze(0).float(), target.unsqueeze(0).float())[0].to(rendered.dtype)
        dssim = _weighted_mean((1.0 - ssim) * 0.5, weight)
    lpips_value = zero
    if float(lpips_weight) != 0.0:
        if lpips_model is None:
            raise ValueError("lpips_weight > 0 needs an LPIPS model.")
        composite = rendered if mask is None else torch.where(mask.reshape(1, height, width).to(rendered.device), rendered, target)
        lpips_value = lpips_model(composite.unsqueeze(0).float() * 2.0 - 1.0, target.unsqueeze(0).float() * 2.0 - 1.0).mean()
    with torch.no_grad():
        mse = _weighted_mean((rendered.detach() - target).square(), weight)
        psnr = -10.0 * torch.log10(mse.float().clamp_min(1.0e-10))
        coverage = weight.sum() / latitude_area_weights(height, width, device=rendered.device, dtype=rendered.dtype).sum()
    loss = l1 + float(dssim_weight) * dssim + float(lpips_weight) * lpips_value
    return {"loss": loss, "l1": l1.detach(), "dssim": dssim.detach(), "lpips": lpips_value.detach(), "psnr": psnr, "mask_coverage": coverage.detach()}


def masked_depth_terms(
    rendered_depth: torch.Tensor,
    alpha: torch.Tensor,
    target_depth: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha_min: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Area-weighted ``|log rendered - log target|`` of one view (``HxW`` maps).

    Only pixels inside ``mask`` with a positive target that the render covers
    (``alpha > alpha_min``) count: the expected depth of a mostly transparent
    pixel is not a surface depth, and holes are the photometric loss's job.
    """

    depth = rendered_depth.reshape(rendered_depth.shape[-2:]).float()
    cover = alpha.reshape(depth.shape).detach().float() > float(alpha_min)
    target = target_depth.to(device=depth.device, dtype=depth.dtype).reshape(depth.shape)
    valid = mask.to(depth.device).reshape(depth.shape).bool() & cover & (target > 0) & torch.isfinite(target)
    valid = valid & torch.isfinite(depth) & (depth > 0)
    weight = latitude_area_weights(depth.shape[-2], depth.shape[-1], device=depth.device, dtype=depth.dtype)
    weight = weight.reshape(depth.shape) * valid.to(depth.dtype)
    safe = torch.where(valid, depth, torch.ones_like(depth))
    safe_target = torch.where(valid, target, torch.ones_like(target))
    error = (torch.log(safe.clamp_min(1.0e-4)) - torch.log(safe_target.clamp_min(1.0e-4))).abs()
    loss = _weighted_mean(error, weight)
    return {"loss": loss, "coverage": (valid.float().mean()).detach()}


def anchor_free_space_terms(
    xyz: torch.Tensor,
    opacity: torch.Tensor,
    cameras_c2w: list[torch.Tensor],
    target_depths: list[torch.Tensor],
    masks: list[torch.Tensor],
    *,
    margin: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Opacity of Gaussians that sit in the GT free space of a supervised view.

    ``xyz`` (``Nx3``) and the poses share one frame; ``target_depths`` are GT
    ranges in that frame's scale.  Each Gaussian is projected into every view;
    where the view has valid GT at that pixel, the Gaussian is ``in front'' by
    ``relu((gt - range) / gt - margin)``.  The loss is the mean of
    ``opacity * in_front`` over the valid (Gaussian, view) pairs.  ``margin``
    is deliberately wide: the term targets floaters and flying pixels, not the
    backbone's ordinary depth error.
    """

    from geometry.spherical_erp import unit_ray_to_erp_pixel

    zero = opacity.sum() * 0.0
    if int(xyz.shape[0]) == 0 or not cameras_c2w:
        return {"loss": zero, "front_ratio": zero.detach()}
    centers = xyz.detach().float()
    weight = opacity.reshape(-1).float()
    total, count, front_count = zero, zero.detach(), zero.detach()
    for pose, target, mask in zip(cameras_c2w, target_depths, masks):
        height, width = int(target.shape[-2]), int(target.shape[-1])
        w2c = torch.linalg.inv(pose.float().to(centers.device))
        local = centers @ w2c[:3, :3].T + w2c[:3, 3]
        reach = torch.linalg.norm(local, dim=-1).clamp_min(1.0e-6)
        pixel = unit_ray_to_erp_pixel(local / reach[:, None], height, width)
        column = pixel[:, 0].floor().long().remainder(width)
        row = pixel[:, 1].floor().long().clamp(0, height - 1)
        gt = target.to(centers.device).float().reshape(height, width)[row, column]
        ok = mask.to(centers.device).reshape(height, width)[row, column].bool() & (gt > 0) & torch.isfinite(gt)
        front = torch.relu((gt - reach) / gt.clamp_min(1.0e-6) - float(margin)).clamp(max=1.0)
        front = torch.where(ok, front, torch.zeros_like(front))
        total = total + (weight * front).sum()
        count = count + ok.float().sum()
        front_count = front_count + (front > 0).float().sum()
    return {"loss": total / count.clamp_min(1.0), "front_ratio": (front_count / count.clamp_min(1.0)).detach()}


def full_psnr(rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return spherical_psnr(rendered.detach().float(), target.detach().float().to(rendered.device))
