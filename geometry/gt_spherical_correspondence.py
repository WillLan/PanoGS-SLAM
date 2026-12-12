"""Ground-truth ERP correspondences from GT radial depth, validity and c2w poses.

Used by the Stage 1 adapter v2 training (``correspondence.source: gt``) and by
``tools/compare_adapter_vs_sphereglue.py`` to score matches.  Every query is a
*pixel centre* of a valid source pixel, so its GT depth is read exactly (no
interpolation across invalid pixels or depth edges).  The query is lifted with
its radial depth, transformed with the GT relative pose and projected into the
target ERP.  The target pixel that contains the projection must be valid and
its GT depth must agree with the projected range (relative tolerance); this is
the occlusion / visibility test.  Target coordinates stay sub-pixel exact.

Conventions follow ``geometry.spherical_erp``: continuous pixel coordinates
with pixel ``i`` centred at ``i + 0.5``, +X right, +Y down, +Z forward,
Euclidean ray depth and camera-to-world poses.
"""

from __future__ import annotations

import math

import torch

from .spherical_erp import unit_ray_to_erp_pixel
from .spherical_projection import project_source_to_target_erp
from .spherical_pseudo_correspondence import SphericalCorrespondence


def all_ordered_pairs(num_views: int, *, device: torch.device | None = None) -> torch.Tensor:
    """All directed view pairs ``(i, j)``, ``i != j`` as an ``E x 2`` tensor."""

    pairs = [(i, j) for i in range(int(num_views)) for j in range(int(num_views)) if i != j]
    if not pairs:
        raise ValueError("At least two views are required for correspondences.")
    return torch.tensor(pairs, dtype=torch.long, device=device)


def view_pairs(num_views: int, mode: str = "all_ordered", *, device: torch.device | None = None) -> torch.Tensor:
    """View pairs for a window: ``all_ordered`` | ``all_unordered`` | ``adjacent``."""

    mode = str(mode).lower()
    if mode == "all_ordered":
        return all_ordered_pairs(num_views, device=device)
    if mode == "all_unordered":
        pairs = [(i, j) for i in range(num_views) for j in range(i + 1, num_views)]
    elif mode == "adjacent":
        pairs = [(i, i + 1) for i in range(num_views - 1)]
    else:
        raise ValueError(f"Unsupported pair mode {mode!r} (all_ordered|all_unordered|adjacent).")
    if not pairs:
        raise ValueError("At least two views are required for correspondences.")
    return torch.tensor(pairs, dtype=torch.long, device=device)


def _as_bvhw(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.ndim == 5 and int(value.shape[2]) == 1:
        value = value[:, :, 0]
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if value.ndim != 4:
        raise ValueError(f"{name} must be BxVxHxW, BxVx1xHxW or VxHxW, got {tuple(value.shape)}.")
    return value


def _fibonacci_pixel_indices(
    count: int,
    height: int,
    width: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Equal-area Fibonacci directions snapped to ERP pixel indices (flat)."""

    idx = torch.arange(int(count), device=device, dtype=torch.float64)
    phase = float(torch.rand((), generator=generator).item()) * 2.0 * math.pi
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (idx + 0.5) / float(count)
    lon = torch.remainder(idx * golden + phase, 2.0 * math.pi) - math.pi
    lat = torch.asin(y.clamp(-1.0, 1.0))
    col = torch.floor(width * (lon / (2.0 * math.pi) + 0.5)).long().remainder(width)
    row = torch.floor(height * (lat / math.pi + 0.5)).long().clamp(0, height - 1)
    return row * width + col


def _sample_query_indices(
    valid: torch.Tensor,
    count: int,
    sampling: str,
    *,
    generator: torch.Generator | None,
    oversample: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``count`` flat pixel indices of valid source pixels plus a keep mask."""

    height, width = int(valid.shape[-2]), int(valid.shape[-1])
    flat_valid = valid.reshape(-1)
    device = valid.device
    mode = str(sampling).lower()
    if mode == "fibonacci":
        candidates = _fibonacci_pixel_indices(
            max(count * max(1, oversample), count), height, width, device=device, generator=generator
        )
        candidates = candidates[flat_valid[candidates]]
        if int(candidates.numel()) > count:
            order = torch.randperm(int(candidates.numel()), generator=generator).to(device)
            candidates = candidates[order[:count]]
        chosen = candidates
    elif mode in {"cosine", "cosine_latitude_weighted", "uniform"}:
        if mode == "uniform":
            weights = flat_valid.float()
        else:
            rows = torch.arange(height, device=device, dtype=torch.float32) + 0.5
            lat = math.pi * (rows / float(height) - 0.5)
            weights = torch.cos(lat).clamp_min(0.0).view(height, 1).expand(height, width).reshape(-1)
            weights = weights * flat_valid.float()
        available = int((weights > 0).sum())
        if available == 0:
            chosen = torch.zeros(0, dtype=torch.long, device=device)
        else:
            chosen = torch.multinomial(
                weights.cpu(), min(count, available), replacement=False, generator=generator
            ).to(device)
    else:
        raise ValueError(f"Unsupported GT correspondence sampling {sampling!r} (fibonacci|cosine|uniform).")
    keep = torch.zeros(count, dtype=torch.bool, device=device)
    out = torch.zeros(count, dtype=torch.long, device=device)
    n = int(chosen.numel())
    out[:n] = chosen
    keep[:n] = True
    return out, keep


@torch.no_grad()
def generate_gt_spherical_correspondence(
    depth: torch.Tensor,
    valid: torch.Tensor,
    poses_c2w: torch.Tensor,
    pair_indices: torch.Tensor | None = None,
    *,
    num_query_per_pair: int = 1024,
    sampling: str = "cosine",
    min_depth: float = 0.05,
    max_depth: float | None = None,
    occlusion_rel_thresh: float = 0.03,
    occlusion_abs_thresh: float = 0.0,
    fibonacci_oversample_factor: int = 4,
    generator: torch.Generator | None = None,
) -> SphericalCorrespondence:
    """Sample GT correspondences for every (batch, pair) of a window.

    ``depth``/``valid`` are ``BxVxHxW`` (radial depth, bool validity) and
    ``poses_c2w`` is ``BxVx4x4``.  ``pair_indices`` is ``Ex2`` (default: all
    ordered pairs).  Returns a batched :class:`SphericalCorrespondence`
    (``BxExS``).  The correspondence ``weight`` is ``cos(latitude)`` for
    ``sampling='uniform'`` (pixel-uniform) and 1 otherwise, because
    ``fibonacci``/``cosine`` sampling is already uniform over solid angle.

    A query is valid when its target projection lands in a valid target pixel
    whose depth agrees with the projected range within
    ``max(occlusion_rel_thresh * depth, occlusion_abs_thresh)``.
    """

    depth = _as_bvhw(depth, "depth").float()
    valid = _as_bvhw(valid, "valid").bool()
    if depth.shape != valid.shape:
        raise ValueError(f"depth {tuple(depth.shape)} and valid {tuple(valid.shape)} must match.")
    batch, views, height, width = (int(v) for v in depth.shape)
    poses = poses_c2w.to(device=depth.device, dtype=torch.float32)
    if poses.ndim == 3:
        poses = poses.unsqueeze(0)
    if tuple(poses.shape) != (batch, views, 4, 4):
        raise ValueError(f"poses_c2w must be BxVx4x4 = {(batch, views, 4, 4)}, got {tuple(poses.shape)}.")
    if pair_indices is None:
        pairs = all_ordered_pairs(views, device=depth.device)
    else:
        pairs = torch.as_tensor(pair_indices, dtype=torch.long, device=depth.device)
        if pairs.ndim == 3:
            if int(pairs.shape[0]) != batch or not bool((pairs == pairs[:1]).all()):
                raise ValueError("Per-batch pair_indices must be identical across the batch.")
            pairs = pairs[0]
    if pairs.ndim != 2 or int(pairs.shape[1]) != 2:
        raise ValueError(f"pair_indices must be Ex2, got {tuple(pairs.shape)}.")
    if int(pairs.min()) < 0 or int(pairs.max()) >= views or bool((pairs[:, 0] == pairs[:, 1]).any()):
        raise ValueError("pair_indices must reference distinct views inside the window.")
    edges = int(pairs.shape[0])
    count = max(1, int(num_query_per_pair))
    depth_ok = valid & torch.isfinite(depth) & (depth > float(min_depth))
    if max_depth is not None:
        depth_ok = depth_ok & (depth < float(max_depth))

    src_uv = torch.zeros(batch, edges, count, 2, device=depth.device)
    keep = torch.zeros(batch, edges, count, dtype=torch.bool, device=depth.device)
    src_depth = torch.ones(batch, edges, count, device=depth.device)
    for b in range(batch):
        for e in range(edges):
            s = int(pairs[e, 0])
            flat_idx, flat_keep = _sample_query_indices(
                depth_ok[b, s],
                count,
                sampling,
                generator=generator,
                oversample=int(fibonacci_oversample_factor),
            )
            rows = torch.div(flat_idx, width, rounding_mode="floor")
            cols = flat_idx.remainder(width)
            src_uv[b, e, :, 0] = cols.float() + 0.5
            src_uv[b, e, :, 1] = rows.float() + 0.5
            src_depth[b, e] = depth[b, s].reshape(-1)[flat_idx]
            keep[b, e] = flat_keep

    src_pose = poses[:, pairs[:, 0]].reshape(batch * edges, 4, 4)
    tgt_pose = poses[:, pairs[:, 1]].reshape(batch * edges, 4, 4)
    projection = project_source_to_target_erp(
        src_uv.reshape(batch * edges, count, 2),
        src_depth.reshape(batch * edges, count),
        src_pose,
        tgt_pose,
        height=height,
        width=width,
    )
    tgt_uv = projection.target_uv.reshape(batch, edges, count, 2)
    tgt_ray = projection.target_ray.reshape(batch, edges, count, 3)
    target_range = projection.target_range.reshape(batch, edges, count)
    col = torch.floor(tgt_uv[..., 0]).long().remainder(width)
    row = torch.floor(tgt_uv[..., 1]).long().clamp(0, height - 1)
    flat = (row * width + col).reshape(batch, edges, count)
    tgt_views = pairs[:, 1].view(1, edges, 1).expand(batch, edges, count)
    b_index = torch.arange(batch, device=depth.device).view(batch, 1, 1).expand(batch, edges, count)
    depth_flat = depth.reshape(batch, views, -1)
    ok_flat = depth_ok.reshape(batch, views, -1)
    target_depth = depth_flat[b_index, tgt_views, flat]
    target_ok = ok_flat[b_index, tgt_views, flat]
    tolerance = torch.clamp(target_depth * float(occlusion_rel_thresh), min=float(occlusion_abs_thresh))
    visible = target_ok & torch.isfinite(target_range) & ((target_range - target_depth).abs() <= tolerance)
    finite = torch.isfinite(tgt_uv).all(dim=-1) & torch.isfinite(tgt_ray).all(dim=-1)
    valid_out = keep & visible & finite
    if str(sampling).lower() == "uniform":
        latitude = math.pi * (src_uv[..., 1] / float(height) - 0.5)
        weight = torch.cos(latitude).clamp_min(0.0)
    else:
        weight = torch.ones_like(src_depth)
    weight = weight * valid_out.float()
    src_views = pairs[:, 0].view(1, edges, 1).expand(batch, edges, count)
    return SphericalCorrespondence(
        src_view=src_views.clone(),
        tgt_view=tgt_views.clone(),
        src_uv=src_uv,
        tgt_uv=tgt_uv,
        src_ray=projection.source_ray.reshape(batch, edges, count, 3),
        tgt_ray=tgt_ray,
        valid_mask=valid_out,
        visibility=visible,
        weight=weight,
    )


@torch.no_grad()
def gt_reprojection(
    src_uv: torch.Tensor,
    src_depth_map: torch.Tensor,
    src_valid_map: torch.Tensor,
    tgt_depth_map: torch.Tensor,
    tgt_valid_map: torch.Tensor,
    src_c2w: torch.Tensor,
    tgt_c2w: torch.Tensor,
    *,
    occlusion_rel_thresh: float = 0.03,
    min_depth: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GT target bearing of arbitrary source pixels (for match scoring).

    ``src_uv`` is ``Nx2`` (any sub-pixel location); its GT depth is read from
    the containing pixel (nearest).  Returns ``(target_ray Nx3, verifiable N)``
    where ``verifiable`` requires a valid source pixel, a visible target
    projection and depth agreement (occlusion test) as in
    :func:`generate_gt_spherical_correspondence`.
    """

    height, width = int(src_depth_map.shape[-2]), int(src_depth_map.shape[-1])
    src_depth_map = src_depth_map.reshape(height, width).float()
    tgt_depth_map = tgt_depth_map.reshape(height, width).float()
    src_valid_map = src_valid_map.reshape(height, width).bool() & (src_depth_map > float(min_depth))
    tgt_valid_map = tgt_valid_map.reshape(height, width).bool() & (tgt_depth_map > float(min_depth))
    uv = src_uv.to(src_depth_map.device).float().reshape(-1, 2)
    col = torch.floor(uv[:, 0]).long().remainder(width)
    row = torch.floor(uv[:, 1]).long().clamp(0, height - 1)
    depth = src_depth_map[row, col]
    ok = src_valid_map[row, col]
    projection = project_source_to_target_erp(
        uv,
        depth.clamp_min(float(min_depth)),
        src_c2w.to(uv.device).float(),
        tgt_c2w.to(uv.device).float(),
        height=height,
        width=width,
    )
    tgt_uv = unit_ray_to_erp_pixel(projection.target_ray, height, width)
    tcol = torch.floor(tgt_uv[:, 0]).long().remainder(width)
    trow = torch.floor(tgt_uv[:, 1]).long().clamp(0, height - 1)
    target_depth = tgt_depth_map[trow, tcol]
    visible = tgt_valid_map[trow, tcol] & (
        (projection.target_range - target_depth).abs() <= float(occlusion_rel_thresh) * target_depth
    )
    return projection.target_ray, ok & visible


@torch.no_grad()
def dense_gt_covisibility(
    depth: torch.Tensor,
    valid: torch.Tensor,
    poses_c2w: torch.Tensor,
    *,
    query_views: list[int] | None = None,
    against_views: list[int] | None = None,
    stride: int = 1,
    min_depth: float = 0.05,
    occlusion_rel_thresh: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel GT covisibility of ``query_views`` against ``against_views``.

    A query pixel is covisible when its GT point (pixel-centre ray times GT
    radial depth) projects into a valid pixel of at least one *other* view of
    ``against_views`` whose GT depth agrees with the projected range (the
    occlusion test of :func:`generate_gt_spherical_correspondence`).  Queries
    are the pixel centres of a ``stride`` grid (``(i * stride + stride // 2)``),
    so the outputs are ``B x Q x ceil(H / stride) x ceil(W / stride)``:
    ``(covisible, known)`` where ``known`` marks query pixels with valid GT
    depth (the label is undefined elsewhere).
    """

    depth = _as_bvhw(depth, "depth").float()
    valid = _as_bvhw(valid, "valid").bool()
    batch, views, height, width = (int(v) for v in depth.shape)
    poses = poses_c2w.to(device=depth.device, dtype=torch.float32)
    if poses.ndim == 3:
        poses = poses.unsqueeze(0)
    queries = list(range(views)) if query_views is None else [int(v) for v in query_views]
    against = list(range(views)) if against_views is None else [int(v) for v in against_views]
    step = max(1, int(stride))
    rows = torch.arange(step // 2, height, step, device=depth.device)
    cols = torch.arange(step // 2, width, step, device=depth.device)
    grid_rows, grid_cols = torch.meshgrid(rows, cols, indexing="ij")
    uv = torch.stack([grid_cols.float() + 0.5, grid_rows.float() + 0.5], dim=-1).reshape(-1, 2)
    low_shape = (int(rows.numel()), int(cols.numel()))
    depth_ok = valid & torch.isfinite(depth) & (depth > float(min_depth))
    covisible = torch.zeros(batch, len(queries), *low_shape, dtype=torch.bool, device=depth.device)
    known = torch.zeros_like(covisible)
    for b in range(batch):
        for slot, q in enumerate(queries):
            query_depth = depth[b, q, grid_rows, grid_cols].reshape(-1)
            query_ok = depth_ok[b, q, grid_rows, grid_cols].reshape(-1)
            known[b, slot] = query_ok.view(low_shape)
            hit = torch.zeros_like(query_ok)
            for t in against:
                if t == q:
                    continue
                projection = project_source_to_target_erp(
                    uv,
                    query_depth.clamp_min(float(min_depth)),
                    poses[b, q],
                    poses[b, t],
                    height=height,
                    width=width,
                )
                target_uv = unit_ray_to_erp_pixel(projection.target_ray, height, width)
                tcol = torch.floor(target_uv[:, 0]).long().remainder(width)
                trow = torch.floor(target_uv[:, 1]).long().clamp(0, height - 1)
                target_depth = depth[b, t, trow, tcol]
                agree = (projection.target_range - target_depth).abs() <= float(occlusion_rel_thresh) * target_depth
                hit = hit | (depth_ok[b, t, trow, tcol] & agree & torch.isfinite(projection.target_range))
            covisible[b, slot] = (hit & query_ok).view(low_shape)
    return covisible, known
