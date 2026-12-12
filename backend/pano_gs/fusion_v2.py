"""Gaussian fusion v2 primitives (upgrade plan P4), all config-gated.

The functions in this module are renderer-free tensor operations so that the
admission / visibility-fusion decision logic and the two-stage Sim(3)
selection can be unit tested with tiny synthetic maps.  The PFGS360 backend
and the global backend call them only when
``SphericalSelfiGlobalBackend.map_optimization.pfgs360.fusion_v2.enabled`` is
true; the default configuration never reaches this module.

Conventions: ERP images are ``CxHxW`` with pixel centres at ``+0.5``; ERP depth
is the radial ray distance (the ``RGB+ED`` expected depth of gsplat360);
latitude of row ``i`` is ``pi * ((i + 0.5) / H - 0.5)``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F


# Candidate decision codes.  Codes in ``ADMIT_CODES`` are inserted.
CODE_UNSUPPORTED = 0
CODE_DIA = 1
CODE_MISSING = 2
CODE_RESIDUAL = 3
CODE_OCCLUDER = 4
CODE_MERGED = 5
CODE_OCCLUDED = 6
CODE_FRONT_LOW_CONFIDENCE = 7
CODE_NMS_SUPPRESSED = 8
CODE_GATE_REJECTED = 9

ADMIT_CODES = (CODE_DIA, CODE_MISSING, CODE_RESIDUAL, CODE_OCCLUDER)
CODE_NAMES = {
    CODE_UNSUPPORTED: "unsupported",
    CODE_DIA: "admitted_dia",
    CODE_MISSING: "admitted_missing",
    CODE_RESIDUAL: "admitted_residual",
    CODE_OCCLUDER: "admitted_occluder",
    CODE_MERGED: "merged",
    CODE_OCCLUDED: "rejected_occluded",
    CODE_FRONT_LOW_CONFIDENCE: "rejected_front_low_confidence",
    CODE_NMS_SUPPRESSED: "nms_suppressed",
    CODE_GATE_REJECTED: "rejected_low_residual",
}
# When several views disagree the admitted view wins; among admitted (or
# rejected) codes the first entry of these tuples is reported.
_ADMIT_PRIORITY = (CODE_DIA, CODE_OCCLUDER, CODE_MISSING, CODE_RESIDUAL)
_REJECT_PRIORITY = (
    CODE_OCCLUDED,
    CODE_MERGED,
    CODE_FRONT_LOW_CONFIDENCE,
    CODE_NMS_SUPPRESSED,
    CODE_GATE_REJECTED,
    CODE_UNSUPPORTED,
)


@dataclass(frozen=True)
class FusionV2LifecycleConfig:
    enabled: bool = False
    interval_windows: int = 4
    min_contribution: float = 0.5
    max_prune_fraction: float = 0.2

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "FusionV2LifecycleConfig":
        payload = dict(value or {})
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"Unknown fusion_v2.lifecycle keys: {unknown}")
        config = cls(**payload)
        if int(config.interval_windows) <= 0:
            raise ValueError("fusion_v2.lifecycle.interval_windows must be positive")
        if not 0.0 <= float(config.max_prune_fraction) <= 1.0:
            raise ValueError("fusion_v2.lifecycle.max_prune_fraction must be in [0, 1]")
        return config


@dataclass(frozen=True)
class FusionV2Config:
    """Configuration of ``map_optimization.pfgs360.fusion_v2`` (default off)."""

    enabled: bool = False
    # (1) residual-guided admission.
    residual_admission: bool = True
    dia_mask_policy: str = "union"
    dog_sigma_fine: float = 1.0
    dog_sigma_coarse: float = 2.0
    dog_weight: float = 1.0
    depth_gradient_weight: float = 0.5
    saliency_quantile: float = 0.95
    latitude_power: float = 1.0
    photometric_sigma: float = 0.1
    depth_sigma: float = 0.1
    admission_threshold: float = 0.15
    missing_alpha: float = 0.3
    nms_cell_pixels: int = 2
    nms_max_per_cell: int = 1
    nms_apply_to_missing: bool = False
    # (2) visibility-consistent fusion.
    visibility_fusion: bool = True
    merge_relative_depth: float = 0.05
    occlusion_relative_depth: float = 0.1
    occluder_min_opacity: float = 0.3
    merge_mode: str = "drop"
    merge_blend_weight: float = 0.5
    hash_dedup: bool = True
    # (3) Refiner after the coarse Sim(3), with global-map context.
    refiner_post_alignment: bool = False
    refiner_global_context: bool = True
    two_stage_sim3: bool = True
    two_stage_alpha_threshold: float = 0.5
    two_stage_min_improvement: float = 0.0
    two_stage_max_scale_change: float = 0.1
    two_stage_max_rotation_deg: float = 2.0
    # (3b) align_refined_anchors (default off): with the Refiner finalized
    # before cross-window alignment (refiner_post_alignment=false), the single
    # global-map Sim(3) fit uses the rendered depth of the refined window
    # anchors (alpha-gated by two_stage_alpha_threshold) instead of the
    # per-pixel local-BA depth.
    align_refined_anchors: bool = False
    # (4) cheaper DIA: new frames + K covisible frames; negative keeps all.
    dia_covisible_frames: int = 2
    # (5) chunked multi-view importance pruning.
    lifecycle: FusionV2LifecycleConfig = FusionV2LifecycleConfig()

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> "FusionV2Config":
        """Parse ``pfgs360`` settings; an absent block yields a disabled config."""

        block = dict((settings or {}).get("fusion_v2", {}) or {})
        return cls.from_mapping(block)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "FusionV2Config":
        payload = dict(value or {})
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"Unknown pfgs360.fusion_v2 keys: {unknown}")
        lifecycle = FusionV2LifecycleConfig.from_mapping(payload.pop("lifecycle", None))
        config = cls(**payload, lifecycle=lifecycle)
        config.validate()
        return config

    def validate(self) -> None:
        if str(self.dia_mask_policy) not in {"union", "replace"}:
            raise ValueError("fusion_v2.dia_mask_policy must be 'union' or 'replace'")
        if str(self.merge_mode) not in {"drop", "blend"}:
            raise ValueError("fusion_v2.merge_mode must be 'drop' or 'blend'")
        if not 0.0 < float(self.saliency_quantile) <= 1.0:
            raise ValueError("fusion_v2.saliency_quantile must be in (0, 1]")
        if float(self.dog_sigma_fine) <= 0.0 or float(self.dog_sigma_coarse) <= float(
            self.dog_sigma_fine
        ):
            raise ValueError("fusion_v2 DoG requires 0 < sigma_fine < sigma_coarse")
        for name in (
            "photometric_sigma",
            "depth_sigma",
            "merge_relative_depth",
            "occlusion_relative_depth",
        ):
            if not float(getattr(self, name)) > 0.0:
                raise ValueError(f"fusion_v2.{name} must be positive")
        if float(self.occlusion_relative_depth) < float(self.merge_relative_depth):
            raise ValueError(
                "fusion_v2.occlusion_relative_depth must be >= merge_relative_depth"
            )
        if int(self.nms_cell_pixels) < 1 or int(self.nms_max_per_cell) < 1:
            raise ValueError("fusion_v2 NMS cell and per-cell budget must be >= 1")
        if not 0.0 <= float(self.merge_blend_weight) <= 1.0:
            raise ValueError("fusion_v2.merge_blend_weight must be in [0, 1]")
        if bool(self.align_refined_anchors) and bool(self.refiner_post_alignment):
            raise ValueError(
                "fusion_v2.align_refined_anchors needs refiner_post_alignment=false "
                "(the Refiner must run before the alignment)"
            )

    @property
    def admission_active(self) -> bool:
        return bool(self.enabled) and (
            bool(self.residual_admission) or bool(self.visibility_fusion)
        )


# ---------------------------------------------------------------------------
# Pixel-level admission probability.
# ---------------------------------------------------------------------------


def _as_chw(value: torch.Tensor) -> torch.Tensor:
    out = value
    while out.ndim > 3 and int(out.shape[0]) == 1:
        out = out[0]
    if out.ndim == 2:
        out = out.unsqueeze(0)
    if out.ndim != 3:
        raise ValueError(f"Expected a CxHxW ERP tensor, got {tuple(value.shape)}")
    return out


def erp_latitude_weight(
    height: int,
    width: int,
    *,
    power: float = 1.0,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the ERP solid-angle weight ``cos(latitude) ** power`` as 1xHxW."""

    rows = torch.arange(int(height), device=device, dtype=dtype) + 0.5
    latitude = math.pi * (rows / float(height) - 0.5)
    weight = torch.cos(latitude).clamp_min(0.0)
    if float(power) != 1.0:
        weight = weight.pow(float(power))
    return weight.view(1, int(height), 1).expand(1, int(height), int(width))


def _gaussian_kernel(sigma: float, *, device, dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    axis = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (axis / float(sigma)).square())
    return kernel / kernel.sum()


def erp_gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur with longitude wrap and latitude replication."""

    value = _as_chw(image)
    channels = int(value.shape[0])
    kernel = _gaussian_kernel(sigma, device=value.device, dtype=value.dtype)
    radius = (int(kernel.numel()) - 1) // 2
    x = value.unsqueeze(0)
    x = F.pad(x, (radius, radius, 0, 0), mode="circular")
    x = F.conv2d(
        x,
        kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1),
        groups=channels,
    )
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    x = F.conv2d(
        x,
        kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1),
        groups=channels,
    )
    return x[0]


def erp_gradient_magnitude(value: torch.Tensor) -> torch.Tensor:
    """Central-difference gradient magnitude with longitude wrap (1xHxW)."""

    x = _as_chw(value)
    dx = 0.5 * (torch.roll(x, shifts=-1, dims=-1) - torch.roll(x, shifts=1, dims=-1))
    padded = torch.cat([x[:, :1], x, x[:, -1:]], dim=-2)
    dy = 0.5 * (padded[:, 2:] - padded[:, :-2])
    return torch.sqrt(dx.square() + dy.square()).sum(dim=0, keepdim=True)


def _robust_unit_normalize(
    value: torch.Tensor,
    latitude_weight: torch.Tensor,
    quantile: float,
) -> torch.Tensor:
    finite = torch.isfinite(value)
    domain = finite & (latitude_weight >= 0.5)
    samples = value[domain]
    if int(samples.numel()) == 0:
        samples = value[finite]
    if int(samples.numel()) == 0:
        return torch.zeros_like(value)
    if int(samples.numel()) > 1_000_000:
        stride = int(math.ceil(samples.numel() / 1_000_000))
        samples = samples[::stride]
    scale = torch.quantile(samples.float(), float(quantile)).to(value.dtype)
    scale = scale.clamp_min(1.0e-6)
    return torch.where(finite, (value / scale).clamp(0.0, 1.0), torch.zeros_like(value))


def image_saliency(
    image: torch.Tensor,
    depth: torch.Tensor | None,
    config: FusionV2Config,
) -> torch.Tensor:
    """``P_img``: latitude-weighted DoG + log-depth-gradient saliency in [0, 1]."""

    rgb = _as_chw(image).float()
    gray = rgb.mean(dim=0, keepdim=True)
    height, width = int(gray.shape[-2]), int(gray.shape[-1])
    latitude = erp_latitude_weight(
        height, width, power=1.0, device=gray.device, dtype=gray.dtype
    )
    dog = (
        erp_gaussian_blur(gray, config.dog_sigma_fine)
        - erp_gaussian_blur(gray, config.dog_sigma_coarse)
    ).abs()
    score = float(config.dog_weight) * _robust_unit_normalize(
        dog, latitude, config.saliency_quantile
    )
    if depth is not None and float(config.depth_gradient_weight) > 0.0:
        depth_1 = _as_chw(depth).float()
        valid = torch.isfinite(depth_1) & (depth_1 > 1.0e-6)
        log_depth = torch.where(valid, depth_1.clamp_min(1.0e-6).log(), torch.zeros_like(depth_1))
        gradient = erp_gradient_magnitude(log_depth)
        gradient = torch.where(valid, gradient, torch.zeros_like(gradient))
        score = score + float(config.depth_gradient_weight) * _robust_unit_normalize(
            gradient, latitude, config.saliency_quantile
        )
    solid_angle = erp_latitude_weight(
        height,
        width,
        power=float(config.latitude_power),
        device=gray.device,
        dtype=gray.dtype,
    )
    return (score.clamp(0.0, 1.0) * solid_angle).clamp(0.0, 1.0)


def explained_probability(
    image: torch.Tensor,
    rendered_rgb: torch.Tensor,
    rendered_alpha: torch.Tensor,
    rendered_depth: torch.Tensor | None,
    reference_depth: torch.Tensor | None,
    config: FusionV2Config,
) -> torch.Tensor:
    """``P_hat``: how well the current map already explains every pixel."""

    target = _as_chw(image).float()
    render = _as_chw(rendered_rgb).float().to(target.device)
    alpha = _as_chw(rendered_alpha).float().to(target.device)
    alpha = torch.where(torch.isfinite(alpha), alpha.clamp(0.0, 1.0), torch.zeros_like(alpha))
    photometric = (render - target).abs().mean(dim=0, keepdim=True)
    photometric = torch.where(torch.isfinite(photometric), photometric, torch.ones_like(photometric))
    explained = alpha * torch.exp(-photometric / float(config.photometric_sigma))
    if rendered_depth is not None and reference_depth is not None:
        map_depth = _as_chw(rendered_depth).float().to(target.device)
        ref = _as_chw(reference_depth).float().to(target.device)
        valid = (
            torch.isfinite(map_depth)
            & torch.isfinite(ref)
            & (ref > 1.0e-6)
            & (map_depth > 1.0e-6)
        )
        relative = (map_depth - ref).abs() / ref.clamp_min(1.0e-6)
        agreement = torch.exp(-relative / float(config.depth_sigma))
        # Pixels without a usable reference depth keep the photometric term.
        explained = explained * torch.where(valid, agreement, torch.ones_like(agreement))
    return explained.clamp(0.0, 1.0)


def admission_maps(
    *,
    image: torch.Tensor,
    rendered_rgb: torch.Tensor,
    rendered_depth: torch.Tensor,
    rendered_alpha: torch.Tensor,
    reference_depth: torch.Tensor | None,
    config: FusionV2Config,
) -> dict[str, torch.Tensor]:
    """Return ``P_img``, ``P_hat``, ``P_new = max(P_img - P_hat, 0)`` and masks."""

    p_img = image_saliency(image, reference_depth, config)
    p_hat = explained_probability(
        image,
        rendered_rgb,
        rendered_alpha,
        rendered_depth,
        reference_depth,
        config,
    ).to(p_img.device)
    p_new = (p_img - p_hat).clamp_min(0.0)
    alpha = _as_chw(rendered_alpha).float().to(p_img.device)
    missing = ~(torch.isfinite(alpha) & (alpha >= float(config.missing_alpha)))
    admission = missing | (p_new >= float(config.admission_threshold))
    return {
        "p_img": p_img,
        "p_hat": p_hat,
        "p_new": p_new,
        "missing": missing,
        "admission": admission,
        "depth": _as_chw(rendered_depth).float().to(p_img.device),
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# Candidate-level visibility-consistent fusion.
# ---------------------------------------------------------------------------


def sample_erp_nearest(image: torch.Tensor, pixel: torch.Tensor) -> torch.Tensor:
    """Nearest-pixel ERP lookup (centres at +0.5, wrapped longitude) -> NxC."""

    value = _as_chw(image)
    height, width = int(value.shape[-2]), int(value.shape[-1])
    if int(pixel.numel()) == 0:
        return value.new_zeros(0, int(value.shape[0]))
    px = pixel.to(device=value.device)
    finite = torch.isfinite(px).all(dim=-1)
    u = torch.where(finite, px[:, 0], torch.zeros_like(px[:, 0]))
    v = torch.where(finite, px[:, 1], torch.zeros_like(px[:, 1]))
    col = torch.remainder(torch.floor(u).long(), width)
    row = torch.floor(v).long().clamp(0, height - 1)
    return value[:, row, col].transpose(0, 1)


def pixel_cell_nms(
    pixel: torch.Tensor,
    score: torch.Tensor,
    eligible: torch.Tensor,
    *,
    cell_pixels: int,
    max_per_cell: int,
    width: int,
) -> torch.Tensor:
    """Keep the ``max_per_cell`` best eligible candidates of every pixel cell."""

    keep = torch.zeros_like(eligible, dtype=torch.bool)
    rows = torch.nonzero(eligible, as_tuple=False).flatten()
    if int(rows.numel()) == 0:
        return keep
    cell = max(1, int(cell_pixels))
    px = pixel.index_select(0, rows)
    cells_x = int(math.ceil(float(width) / float(cell)))
    cx = torch.remainder(torch.floor(px[:, 0]).long(), int(width)) // cell
    cy = torch.floor(px[:, 1]).long().clamp_min(0) // cell
    key = cy * cells_x + cx
    local_score = score.index_select(0, rows).float()
    # Sort by (cell, -score); ties keep the original order (stable).
    order = torch.argsort(-local_score, stable=True)
    order = order[torch.argsort(key.index_select(0, order), stable=True)]
    sorted_key = key.index_select(0, order)
    start = torch.ones_like(sorted_key, dtype=torch.bool)
    if int(sorted_key.numel()) > 1:
        start[1:] = sorted_key[1:] != sorted_key[:-1]
    position = torch.arange(int(sorted_key.numel()), device=sorted_key.device)
    first = torch.cummax(torch.where(start, position, torch.zeros_like(position)), dim=0).values
    rank = position - first
    kept_local = order[rank < int(max_per_cell)]
    keep[rows.index_select(0, kept_local)] = True
    return keep


def classify_candidates(
    *,
    candidate_depth: torch.Tensor,
    pixel: torch.Tensor,
    supported: torch.Tensor,
    candidate_opacity: torch.Tensor,
    maps: Mapping[str, torch.Tensor],
    dia_selected: torch.Tensor | None,
    config: FusionV2Config,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Classify candidates of one view; returns ``(codes, nms_score)``.

    ``maps`` holds ``depth``/``alpha``/``p_new`` (1xHxW) of the current map
    rendered at the candidate view.  ``dia_selected`` marks candidates already
    selected by the PFGS360 DIA mono-inlier rule; they bypass the visibility
    tests unless ``dia_mask_policy='replace'``.
    """

    count = int(candidate_depth.numel())
    device = candidate_depth.device
    codes = torch.full((count,), CODE_UNSUPPORTED, device=device, dtype=torch.long)
    score = torch.zeros(count, device=device, dtype=torch.float32)
    if count == 0:
        return codes, score
    supported = supported.to(device=device, dtype=torch.bool).reshape(-1)
    supported = supported & torch.isfinite(candidate_depth) & (candidate_depth > 0.0)
    supported = supported & torch.isfinite(pixel.to(device)).all(dim=-1)
    invalid_map = maps.get("invalid")
    if invalid_map is not None:
        # Dataset.invalid_mask: a camera-attached occluder pixel is no
        # evidence for this view, so the candidate stays unsupported here.
        supported = supported & ~(
            sample_erp_nearest(invalid_map.float(), pixel)[:, 0].to(device) > 0.5
        )
    map_depth = sample_erp_nearest(maps["depth"], pixel)[:, 0].to(device).float()
    map_alpha = sample_erp_nearest(maps["alpha"], pixel)[:, 0].to(device).float()
    p_new = sample_erp_nearest(maps["p_new"], pixel)[:, 0].to(device).float()
    opacity = candidate_opacity.to(device=device).reshape(-1).float()
    depth = candidate_depth.float()

    use_dia = dia_selected is not None and str(config.dia_mask_policy) == "union"
    dia = (
        dia_selected.to(device=device, dtype=torch.bool).reshape(-1)
        if use_dia
        else torch.zeros(count, device=device, dtype=torch.bool)
    )
    if bool(config.residual_admission):
        residual_ok = p_new >= float(config.admission_threshold)
    else:
        residual_ok = torch.zeros_like(dia)
    missing = ~(torch.isfinite(map_alpha) & (map_alpha >= float(config.missing_alpha)))
    surface = ~missing & torch.isfinite(map_depth) & (map_depth > 1.0e-6)
    relative = torch.where(
        surface,
        (depth - map_depth) / map_depth.clamp_min(1.0e-6),
        torch.zeros_like(depth),
    )

    remaining = supported.clone()
    # 1. DIA-selected candidates keep the PFGS360 replacement semantics.
    take = remaining & dia
    codes[take] = CODE_DIA
    remaining &= ~take
    # 2. The map does not cover this pixel.
    take = remaining & missing
    codes[take] = CODE_MISSING
    score[take] = (1.0 - map_alpha[take].clamp(0.0, 1.0))
    remaining &= ~take
    if bool(config.visibility_fusion):
        # Surfaces without a valid depth behave like missing coverage.
        take = remaining & ~surface
        codes[take] = CODE_MISSING
        score[take] = 1.0
        remaining &= ~take
        behind = relative > float(config.occlusion_relative_depth)
        front = relative < -float(config.merge_relative_depth)
        take = remaining & behind
        codes[take] = CODE_OCCLUDED
        remaining &= ~take
        confident = opacity >= float(config.occluder_min_opacity)
        take = remaining & front & confident
        codes[take] = CODE_OCCLUDER
        score[take] = opacity[take].clamp(0.0, 1.0)
        remaining &= ~take
        take = remaining & front
        codes[take] = CODE_FRONT_LOW_CONFIDENCE
        remaining &= ~take
        take = remaining & residual_ok
        codes[take] = CODE_RESIDUAL
        score[take] = p_new[take]
        remaining &= ~take
        codes[remaining] = CODE_MERGED
    else:
        take = remaining & residual_ok
        codes[take] = CODE_RESIDUAL
        score[take] = p_new[take]
        remaining &= ~take
        codes[remaining] = CODE_GATE_REJECTED
    return codes, score


def apply_candidate_nms(
    codes: torch.Tensor,
    score: torch.Tensor,
    pixel: torch.Tensor,
    *,
    width: int,
    config: FusionV2Config,
) -> torch.Tensor:
    """Suppress dense residual / occluder (optionally missing) admissions."""

    nms_codes = [CODE_RESIDUAL, CODE_OCCLUDER]
    if bool(config.nms_apply_to_missing):
        nms_codes.append(CODE_MISSING)
    eligible = torch.zeros_like(codes, dtype=torch.bool)
    for code in nms_codes:
        eligible |= codes == int(code)
    if not bool(eligible.any()):
        return codes
    keep = pixel_cell_nms(
        pixel,
        score,
        eligible,
        cell_pixels=int(config.nms_cell_pixels),
        max_per_cell=int(config.nms_max_per_cell),
        width=int(width),
    )
    output = codes.clone()
    output[eligible & ~keep] = CODE_NMS_SUPPRESSED
    return output


def combine_view_codes(view_codes: list[torch.Tensor]) -> torch.Tensor:
    """Merge per-view codes: any admitting view admits the candidate."""

    if not view_codes:
        raise ValueError("combine_view_codes requires at least one view")
    stacked = torch.stack([value.long() for value in view_codes], dim=0)
    output = torch.full_like(stacked[0], CODE_UNSUPPORTED)
    decided = torch.zeros_like(output, dtype=torch.bool)
    for code in (*_ADMIT_PRIORITY, *_REJECT_PRIORITY):
        hit = (stacked == int(code)).any(dim=0) & ~decided
        output[hit] = int(code)
        decided |= hit
    return output


def admitted(codes: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(codes, dtype=torch.bool)
    for code in ADMIT_CODES:
        mask |= codes == int(code)
    return mask


def code_statistics(codes: torch.Tensor, *, prefix: str = "fusion_v2_") -> dict[str, float]:
    stats = {
        f"{prefix}candidates": float((codes != CODE_UNSUPPORTED).sum().item()),
        f"{prefix}admitted": float(admitted(codes).sum().item()),
    }
    for code, name in CODE_NAMES.items():
        if code == CODE_UNSUPPORTED:
            continue
        stats[f"{prefix}{name}"] = float((codes == int(code)).sum().item())
    return stats


def opacity_weighted_dc_blend(
    old_dc: torch.Tensor,
    old_opacity: torch.Tensor,
    new_dc: torch.Tensor,
    new_opacity: torch.Tensor,
    target_rows: torch.Tensor,
    *,
    weight: float,
) -> torch.Tensor:
    """Blend matched incoming SH-DC colours into ``old_dc`` (rows x 3).

    ``target_rows[i]`` is the old row matched by incoming row ``i``.  Several
    incoming rows may hit the same old row; their opacity-weighted colours are
    accumulated first.  Returns the updated DC tensor (only matched rows change).
    """

    result = old_dc.clone()
    if int(target_rows.numel()) == 0 or float(weight) <= 0.0:
        return result
    rows = target_rows.long()
    w_new = float(weight) * new_opacity.reshape(-1, 1).to(old_dc).clamp(0.0, 1.0)
    numerator = torch.zeros_like(old_dc).index_add_(0, rows, w_new * new_dc.to(old_dc))
    denominator = torch.zeros(
        int(old_dc.shape[0]), 1, device=old_dc.device, dtype=old_dc.dtype
    ).index_add_(0, rows, w_new)
    touched = torch.unique(rows)
    w_old = old_opacity.reshape(-1, 1).to(old_dc).clamp(0.0, 1.0)
    total = w_old[touched] + denominator[touched]
    blended = (
        w_old[touched] * old_dc[touched] + numerator[touched]
    ) / total.clamp_min(1.0e-8)
    result[touched] = torch.where(total > 1.0e-8, blended, old_dc[touched])
    return result


# ---------------------------------------------------------------------------
# Cheaper DIA frame selection.
# ---------------------------------------------------------------------------


def select_covisible_frames(
    new_frame_ids: list[int] | tuple[int, ...],
    camera_centers: Mapping[int, torch.Tensor],
    count: int,
) -> tuple[int, ...]:
    """Return new frames + the ``count`` old frames closest to the new centres.

    A negative ``count`` keeps every frame.  Ties are broken by temporal
    distance to the newest frame and then by frame id, deterministically.
    """

    all_ids = sorted(int(value) for value in camera_centers)
    new_ids = [int(value) for value in new_frame_ids if int(value) in camera_centers]
    if int(count) < 0:
        return tuple(all_ids)
    old_ids = [value for value in all_ids if value not in set(new_ids)]
    if not new_ids:
        return tuple(sorted(old_ids[-int(count):] if int(count) > 0 else []))
    centres = torch.stack(
        [camera_centers[value].detach().float().cpu().reshape(3) for value in new_ids]
    )
    newest = max(new_ids)
    ranked = []
    for frame_id in old_ids:
        centre = camera_centers[frame_id].detach().float().cpu().reshape(1, 3)
        distance = float(torch.linalg.norm(centres - centre, dim=-1).min())
        ranked.append((distance, abs(newest - frame_id), frame_id))
    ranked.sort()
    chosen = [frame_id for _, _, frame_id in ranked[: max(0, int(count))]]
    return tuple(sorted(new_ids + chosen))


# ---------------------------------------------------------------------------
# Two-stage Sim(3) (coarse feed-forward depth -> Refiner -> refined G_k).
# ---------------------------------------------------------------------------


def relative_alignment_residual(
    transform: torch.Tensor,
    current_points: torch.Tensor,
    global_points: torch.Tensor,
    global_centers: torch.Tensor,
) -> float:
    """Median ``|T p - q| / |q - c|`` over overlap correspondences."""

    rotation_scale = transform[:3, :3].to(current_points)
    moved = current_points @ rotation_scale.transpose(0, 1) + transform[:3, 3].to(current_points)
    error = torch.linalg.norm(moved - global_points.to(moved), dim=-1)
    radius = torch.linalg.norm(global_points.to(moved) - global_centers.to(moved), dim=-1)
    relative = error / radius.clamp_min(1.0e-6)
    finite = torch.isfinite(relative)
    if not bool(finite.any()):
        return float("inf")
    return float(relative[finite].median().detach().cpu())


def sim3_scale_and_rotation(transform: torch.Tensor) -> tuple[float, torch.Tensor]:
    linear = transform[:3, :3].double()
    scale = float(torch.det(linear).abs().pow(1.0 / 3.0))
    return scale, linear / max(scale, 1.0e-12)


def select_two_stage_sim3(
    *,
    coarse_transform: torch.Tensor,
    refined_transform: torch.Tensor | None,
    coarse_residual: float,
    refined_residual: float,
    config: FusionV2Config,
) -> tuple[bool, dict[str, Any]]:
    """Decide whether the refined-submap Sim(3) replaces the coarse estimate.

    Both residuals must be evaluated on the same correspondences (refined
    submap depth vs global render).  The refined estimate is used only when it
    is finite, lowers the residual by ``two_stage_min_improvement`` (relative)
    and stays within the configured scale / rotation change of the coarse one.
    """

    diagnostics: dict[str, Any] = {
        "two_stage_coarse_residual": float(coarse_residual),
        "two_stage_refined_residual": float(refined_residual),
    }
    if refined_transform is None or not bool(torch.isfinite(refined_transform).all()):
        diagnostics["two_stage_reason"] = "refined_estimate_unavailable"
        return False, diagnostics
    coarse_scale, coarse_rotation = sim3_scale_and_rotation(coarse_transform)
    refined_scale, refined_rotation = sim3_scale_and_rotation(refined_transform)
    scale_change = abs(refined_scale / max(coarse_scale, 1.0e-12) - 1.0)
    relative_rotation = coarse_rotation.transpose(0, 1) @ refined_rotation.to(coarse_rotation)
    cosine = ((torch.trace(relative_rotation) - 1.0) * 0.5).clamp(-1.0, 1.0)
    rotation_deg = float(torch.rad2deg(torch.arccos(cosine)))
    diagnostics.update(
        {
            "two_stage_scale_change": float(scale_change),
            "two_stage_rotation_change_deg": rotation_deg,
        }
    )
    if not (math.isfinite(refined_residual) and math.isfinite(coarse_residual)):
        diagnostics["two_stage_reason"] = "non_finite_residual"
        return False, diagnostics
    if scale_change > float(config.two_stage_max_scale_change):
        diagnostics["two_stage_reason"] = "scale_change_exceeds_limit"
        return False, diagnostics
    if rotation_deg > float(config.two_stage_max_rotation_deg):
        diagnostics["two_stage_reason"] = "rotation_change_exceeds_limit"
        return False, diagnostics
    required = float(coarse_residual) * (1.0 - float(config.two_stage_min_improvement))
    if not float(refined_residual) < required:
        diagnostics["two_stage_reason"] = "refined_residual_not_better"
        return False, diagnostics
    diagnostics["two_stage_reason"] = "refined_residual_better"
    return True, diagnostics


# ---------------------------------------------------------------------------
# Refiner composite feedback (window anchors over the existing global map).
# ---------------------------------------------------------------------------


def composite_render_layers(
    window_rgb: torch.Tensor,
    window_depth: torch.Tensor,
    window_alpha: torch.Tensor,
    context_rgb: torch.Tensor,
    context_depth: torch.Tensor,
    context_alpha: torch.Tensor,
    *,
    alpha_epsilon: float = 1.0e-3,
) -> torch.Tensor:
    """Depth-ordered two-layer "over" composite of premultiplied renders.

    Shapes broadcast as ``...x3xHxW`` for RGB and ``...x1xHxW`` for depth and
    alpha.  The nearer layer (per pixel) is composited over the farther one;
    a layer with ``alpha <= alpha_epsilon`` never occludes.  Returns RGB.
    """

    rgb_w = window_rgb
    rgb_c = context_rgb.to(rgb_w)
    alpha_w = window_alpha.to(rgb_w).clamp(0.0, 1.0)
    alpha_c = context_alpha.to(rgb_w).clamp(0.0, 1.0)
    depth_w = window_depth.to(rgb_w)
    depth_c = context_depth.to(rgb_w)
    valid_w = alpha_w > float(alpha_epsilon)
    valid_c = alpha_c > float(alpha_epsilon)
    window_front = valid_w & (~valid_c | (depth_w <= depth_c))
    front_rgb = torch.where(window_front, rgb_w, rgb_c)
    back_rgb = torch.where(window_front, rgb_c, rgb_w)
    front_alpha = torch.where(window_front, alpha_w, alpha_c)
    return front_rgb + (1.0 - front_alpha) * back_rgb


# ---------------------------------------------------------------------------
# Chunked multi-view importance pruning (lifecycle).
# ---------------------------------------------------------------------------


def lifecycle_prune_mask(
    contribution: torch.Tensor,
    visible_views: torch.Tensor,
    config: FusionV2LifecycleConfig,
) -> torch.Tensor:
    """Prune Gaussians seen in the scoped views whose summed blend weight is tiny.

    ``contribution[i]`` is the multi-view sum of the alpha-blending weights of
    Gaussian ``i``; Gaussians not visible in any scored view are never pruned.
    At most ``max_prune_fraction`` of the scored Gaussians are removed (lowest
    contribution first).
    """

    visible = visible_views.reshape(-1) > 0
    candidate = visible & (contribution.reshape(-1) < float(config.min_contribution))
    limit = int(math.floor(float(config.max_prune_fraction) * int(visible.sum().item())))
    count = int(candidate.sum().item())
    if count <= limit:
        return candidate
    rows = torch.nonzero(candidate, as_tuple=False).flatten()
    order = torch.argsort(contribution.reshape(-1).index_select(0, rows), stable=True)
    keep_rows = rows.index_select(0, order[:limit])
    mask = torch.zeros_like(candidate)
    mask[keep_rows] = True
    return mask


# ---------------------------------------------------------------------------
# Active visible set for photometric optimization (efficiency plan A').
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActiveSetConfig:
    """``map_optimization.pfgs360.active_set`` (default off).

    CAMERA and JOINT rasterize and update only the selected Gaussians of the
    transaction's frames (the recent windows); the rest of the map is frozen
    and skipped by the rasterizer.

    ``selection``:

    * ``footprint`` (default): Gaussians with a projected footprint
      (``radii > 0``) in any frame, occluded ones included.  Gaussians without
      a footprint cannot touch any pixel, so the selected set reproduces the
      full-map render (and its gradients) of those frames at the selection
      poses.
    * ``dominant``: gsplat360's ``accum_visible``, which credits each pixel's
      weight only to that pixel's single max-weight Gaussian.  It keeps just
      the per-pixel winners and freezes every Gaussian behind them, which
      drives the map towards few large opaque splats (the 2026-10-27 v4 runs);
      kept only to reproduce them.

    ``contribution_threshold`` applies to the per-Gaussian sum over frames
    (frame count for ``footprint``).
    """

    enabled: bool = False
    selection: str = "footprint"
    contribution_threshold: float = 0.0
    # Optional cap: keep the ``max_gaussians`` largest contributors (0 = off).
    max_gaussians: int = 0

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> "ActiveSetConfig":
        payload = dict((settings or {}).get("active_set", {}) or {})
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"Unknown pfgs360.active_set keys: {unknown}")
        config = cls(**payload)
        if not math.isfinite(float(config.contribution_threshold)) or float(
            config.contribution_threshold
        ) < 0.0:
            raise ValueError("pfgs360.active_set.contribution_threshold must be >= 0")
        if int(config.max_gaussians) < 0:
            raise ValueError("pfgs360.active_set.max_gaussians must be >= 0")
        if str(config.selection) not in {"footprint", "dominant"}:
            raise ValueError("pfgs360.active_set.selection must be 'footprint' or 'dominant'")
        return config


def select_active_rows(
    contribution: torch.Tensor,
    config: ActiveSetConfig,
) -> torch.Tensor:
    """Sorted row ids whose multi-view contribution exceeds the threshold."""

    value = torch.nan_to_num(contribution.reshape(-1).float(), nan=0.0, posinf=0.0)
    rows = torch.nonzero(value > float(config.contribution_threshold), as_tuple=False).flatten()
    limit = int(config.max_gaussians)
    if limit > 0 and int(rows.numel()) > limit:
        top = torch.topk(value.index_select(0, rows), k=limit, largest=True).indices
        rows = torch.sort(rows.index_select(0, top)).values
    return rows


# ---------------------------------------------------------------------------
# World-coordinate voxel hash with per-voxel fusion and free-space carving.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorldVoxelFusionConfig:
    """``map_optimization.pfgs360.world_voxel_fusion`` (default off).

    (1) Candidates are matched to visible map anchors by a multi-level hash of
        current world coordinates (owner Sim(3) applied at match time, so the
        hash is re-keyed lazily after every graph update).
    (2) A matched candidate whose range from its observing camera agrees with
        the anchor within ``merge_relative_depth`` is fused into the anchor by
        a confidence-weighted running average of position, SH DC colour and
        scale; an inconsistent but more confident candidate replaces the
        anchor; otherwise the candidate is dropped.  Matched candidates are
        never appended.
    (3) Free-space carving: an existing anchor lying in front of a reliable
        observed surface of a new frame has its opacity decayed and is pruned
        below ``carve_prune_opacity``.
    (4) Periodic multi-view lifecycle pruning, with persistent coverage/error
        statistics that also rank Gaussians for the capacity limit.
    """

    enabled: bool = False
    match_radius_voxels: float = 1.0
    merge_relative_depth: float = 0.05
    max_old_weight: float = 20.0
    fuse_color: bool = True
    fuse_scale: bool = True
    replace_min_quality_ratio: float = 1.0
    carving: bool = True
    carve_relative_margin: float = 0.1
    carve_min_voxels: float = 1.0
    carve_opacity_decay: float = 0.5
    carve_prune_opacity: float = 0.005
    lifecycle: FusionV2LifecycleConfig = FusionV2LifecycleConfig(enabled=True)
    error_ema_decay: float = 0.7
    capacity_error_scale: float = 0.1
    # Long-sequence protection (0 = off): fuse / replace / carve only touch
    # anchors whose owner window is within this many windows of the current
    # one, or linked to the current neighbourhood by a committed loop.
    # Revisits of drifted history then add anchors instead of overwriting
    # (loop-seam deduplication merges them once the loop is committed).
    max_owner_window_gap: int = 0

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> "WorldVoxelFusionConfig":
        payload = dict((settings or {}).get("world_voxel_fusion", {}) or {})
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"Unknown pfgs360.world_voxel_fusion keys: {unknown}")
        lifecycle_payload = payload.pop("lifecycle", None)
        lifecycle = (
            cls.lifecycle
            if lifecycle_payload is None
            else FusionV2LifecycleConfig.from_mapping(
                {"enabled": True, **dict(lifecycle_payload)}
            )
        )
        config = cls(**payload, lifecycle=lifecycle)
        for name in (
            "match_radius_voxels",
            "merge_relative_depth",
            "max_old_weight",
            "capacity_error_scale",
        ):
            if not float(getattr(config, name)) > 0.0:
                raise ValueError(f"pfgs360.world_voxel_fusion.{name} must be positive")
        if not 0.0 < float(config.carve_opacity_decay) < 1.0:
            raise ValueError("pfgs360.world_voxel_fusion.carve_opacity_decay must be in (0, 1)")
        if not 0.0 <= float(config.error_ema_decay) < 1.0:
            raise ValueError("pfgs360.world_voxel_fusion.error_ema_decay must be in [0, 1)")
        for name in ("carve_relative_margin", "carve_min_voxels", "carve_prune_opacity"):
            if float(getattr(config, name)) < 0.0:
                raise ValueError(f"pfgs360.world_voxel_fusion.{name} must be >= 0")
        if float(config.replace_min_quality_ratio) < 0.0:
            raise ValueError("pfgs360.world_voxel_fusion.replace_min_quality_ratio must be >= 0")
        if int(config.max_owner_window_gap) < 0:
            raise ValueError("pfgs360.world_voxel_fusion.max_owner_window_gap must be >= 0")
        return config


def allowed_owner_windows(
    current_window: int,
    gap: int,
    loop_pairs,
) -> set[int]:
    """Owner windows a transaction of ``current_window`` may fuse/replace/carve.

    Windows within ``gap`` of the current one, plus the ``gap`` neighbourhood
    of every window linked to that neighbourhood by a committed loop pair.
    """

    current = int(current_window)
    span = int(gap)
    allowed = set(range(current - span, current + span + 1))
    for first, second in loop_pairs:
        for near, far in ((int(first), int(second)), (int(second), int(first))):
            if abs(near - current) <= span:
                allowed.update(range(far - span, far + span + 1))
    return allowed


def owner_window_mask(owner_window_ids: torch.Tensor, allowed: set[int]) -> torch.Tensor:
    """Rows whose owner is unowned (< 0) or in ``allowed``."""

    owners = owner_window_ids.to(torch.long).reshape(-1)
    if not allowed:
        return owners < 0
    lookup = torch.tensor(sorted(int(value) for value in allowed), dtype=torch.long, device=owners.device)
    return (owners < 0) | torch.isin(owners, lookup)


# Per-candidate world-voxel decisions.
VOXEL_UNMATCHED = 0
VOXEL_FUSED = 1
VOXEL_REPLACED = 2
VOXEL_REJECTED = 3


def classify_voxel_matches(
    new_xyz: torch.Tensor,
    old_xyz: torch.Tensor,
    camera_center: torch.Tensor,
    new_quality: torch.Tensor,
    old_quality: torch.Tensor,
    *,
    merge_relative_depth: float,
    replace_min_quality_ratio: float,
) -> torch.Tensor:
    """Decide fuse / replace / reject for matched (candidate, anchor) pairs.

    Consistency is measured along the candidate's observing ray: the ranges of
    the candidate and of the anchor from ``camera_center`` must agree within
    ``merge_relative_depth`` of the candidate range.  Inconsistent pairs are
    replaced when the newer candidate is at least ``replace_min_quality_ratio``
    times as confident as the anchor, and rejected otherwise.
    """

    center = camera_center.to(new_xyz)
    new_range = torch.linalg.norm(new_xyz - center, dim=-1)
    old_range = torch.linalg.norm(old_xyz.to(new_xyz) - center, dim=-1)
    consistent = (new_range - old_range).abs() <= float(merge_relative_depth) * new_range
    better = new_quality.to(new_xyz) >= float(replace_min_quality_ratio) * old_quality.to(new_xyz)
    codes = torch.full_like(new_range, VOXEL_REJECTED, dtype=torch.long)
    codes[consistent] = VOXEL_FUSED
    codes[~consistent & better] = VOXEL_REPLACED
    return codes


def fusion_share(
    new_weight: torch.Tensor,
    old_weight: torch.Tensor,
    *,
    max_old_weight: float,
) -> torch.Tensor:
    """New observation's share ``w_new / (min(w_old, cap) + w_new)``.

    Capping the accumulated anchor weight keeps the running average adaptive
    (as the maximum weight of TSDF fusion) instead of freezing old anchors.
    """

    new = new_weight.float().clamp_min(0.0)
    old = old_weight.to(new).clamp(min=0.0, max=float(max_old_weight))
    return new / (old + new).clamp_min(1.0e-8)


def free_space_carve_mask(
    anchor_xyz: torch.Tensor,
    anchor_voxel: torch.Tensor,
    c2w: torch.Tensor,
    observed_depth: torch.Tensor,
    reliable: torch.Tensor,
    *,
    relative_margin: float,
    min_voxels: float,
    min_depth: float = 1.0e-3,
) -> torch.Tensor:
    """Anchors strictly in front of a reliable observed ERP surface.

    An anchor at ray distance ``r`` projecting to a pixel with observed ray
    depth ``D`` lies in observed free space when
    ``r < D * (1 - relative_margin) - min_voxels * voxel``.  ``observed_depth``
    and ``reliable`` are ``1xHxW`` (or ``HxW``); pixels outside ``reliable``
    never carve.  Sampling is nearest-pixel with longitude wrap.
    """

    from frontend.pano_droid.spherical_camera import bearing_to_erp_pixel

    depth = observed_depth.reshape(observed_depth.shape[-2:])
    mask = reliable.reshape(reliable.shape[-2:]).to(device=depth.device, dtype=torch.bool)
    height, width = int(depth.shape[-2]), int(depth.shape[-1])
    pose = c2w.to(device=anchor_xyz.device, dtype=anchor_xyz.dtype)
    camera = (anchor_xyz - pose[:3, 3]) @ pose[:3, :3]
    ray = torch.linalg.norm(camera, dim=-1)
    valid = torch.isfinite(camera).all(dim=-1) & (ray > float(min_depth))
    pixel = bearing_to_erp_pixel(camera / ray.clamp_min(1.0e-8).unsqueeze(-1), height, width)
    column = torch.remainder(torch.floor(pixel[:, 0]), float(width)).long().clamp(0, width - 1)
    row = torch.floor(pixel[:, 1]).long().clamp(0, height - 1)
    flat = (row * width + column).to(depth.device)
    sampled_depth = depth.reshape(-1).index_select(0, flat).to(ray)
    sampled_reliable = mask.reshape(-1).index_select(0, flat).to(ray.device)
    threshold = sampled_depth * (1.0 - float(relative_margin)) - float(min_voxels) * anchor_voxel.reshape(-1).to(ray)
    return (
        valid
        & sampled_reliable
        & torch.isfinite(sampled_depth)
        & (sampled_depth > float(min_depth))
        & (ray < threshold)
    )


def capacity_score(
    opacity: torch.Tensor,
    visibility_count: torch.Tensor,
    render_error_ema: torch.Tensor,
    *,
    error_scale: float,
) -> torch.Tensor:
    """Lifecycle-informed retention score (higher is kept).

    Opacity times a slowly growing multi-view support term, discounted by the
    persistent attributed photometric error.
    """

    support = torch.log1p(visibility_count.float().clamp_min(0.0)) + 1.0
    error = render_error_ema.float().clamp_min(0.0) / float(error_scale)
    return opacity.reshape(-1).float() * support.to(opacity.device) / (1.0 + error.to(opacity.device))


# ---------------------------------------------------------------------------
# Multi-view consistent admission / densification / pruning (FastGS-style).
# ---------------------------------------------------------------------------


def _strict_block(cls, payload: Mapping[str, Any] | None, name: str):
    values = dict(payload or {})
    known = {item.name for item in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown pfgs360.multiview_consistency.{name} keys: {unknown}")
    return cls(**values)


@dataclass(frozen=True)
class MultiViewAdmissionConfig:
    """(A) Admit a refined anchor only when >= ``min_votes`` views agree."""

    enabled: bool = False
    min_votes: int = 2
    # A view votes when the candidate is visible there (range within
    # ``visibility_relative_depth`` of the rendered surface, or the map is
    # empty along that ray) and projects onto a high-error pixel.
    visibility_relative_depth: float = 0.1
    # Candidates over a coverage hole of a new frame are always admitted.
    hole_alpha: float = 0.5


@dataclass(frozen=True)
class MultiViewDensifyConfig:
    """(B) Split/clone Gaussians with high gradient AND multi-view error."""

    enabled: bool = False
    interval_windows: int = 2
    importance_threshold: float = 2.0
    absgrad_threshold: float = 8.0e-5
    # Split when the largest scale exceeds ``split_voxel_ratio`` x voxel size.
    split_voxel_ratio: float = 1.0
    split_samples: int = 2
    max_new_fraction: float = 0.05


@dataclass(frozen=True)
class MultiViewPruneConfig:
    """(C) Prune mature Gaussians persistently covering high-error pixels."""

    enabled: bool = False
    interval_windows: int = 4
    min_owner_age_windows: int = 3
    min_importance: float = 2.0
    # Score normalised by its ``normalization_quantile`` over mature Gaussians.
    normalization_quantile: float = 0.99
    score_threshold: float = 0.9
    min_opacity: float = 0.02
    max_prune_fraction: float = 0.05


@dataclass(frozen=True)
class MultiViewConsistencyConfig:
    """``map_optimization.pfgs360.multiview_consistency`` (all parts default off).

    Statistics are computed over the transaction frames plus up to
    ``extra_views`` older covisible training frames (held-out frames are
    excluded).  A pixel is high-error when its colour L1 exceeds both the
    ``high_error_quantile`` of the view's solid-angle weighted error
    distribution (invalid and sky pixels excluded) and ``min_abs_error``.
    Per-Gaussian importance is the blend-weighted, cos(latitude) weighted
    high-error coverage averaged over the views.
    """

    extra_views: int = 4
    extra_view_min_frame_gap: int = 10
    high_error_quantile: float = 0.9
    min_abs_error: float = 0.03
    admission: MultiViewAdmissionConfig = MultiViewAdmissionConfig()
    densify: MultiViewDensifyConfig = MultiViewDensifyConfig()
    prune: MultiViewPruneConfig = MultiViewPruneConfig()

    @property
    def any_enabled(self) -> bool:
        return bool(self.admission.enabled or self.densify.enabled or self.prune.enabled)

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> "MultiViewConsistencyConfig":
        payload = dict((settings or {}).get("multiview_consistency", {}) or {})
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"Unknown pfgs360.multiview_consistency keys: {unknown}")
        admission = _strict_block(MultiViewAdmissionConfig, payload.pop("admission", None), "admission")
        densify = _strict_block(MultiViewDensifyConfig, payload.pop("densify", None), "densify")
        prune = _strict_block(MultiViewPruneConfig, payload.pop("prune", None), "prune")
        config = cls(**payload, admission=admission, densify=densify, prune=prune)
        if int(config.extra_views) < 0 or int(config.extra_view_min_frame_gap) < 0:
            raise ValueError("multiview_consistency extra-view settings must be >= 0")
        if not 0.0 < float(config.high_error_quantile) < 1.0:
            raise ValueError("multiview_consistency.high_error_quantile must be in (0, 1)")
        if int(admission.min_votes) < 1:
            raise ValueError("multiview_consistency.admission.min_votes must be >= 1")
        for block in (densify, prune):
            if int(block.interval_windows) < 1:
                raise ValueError("multiview_consistency interval_windows must be >= 1")
        if int(densify.split_samples) < 1 or not 0.0 <= float(densify.max_new_fraction) <= 1.0:
            raise ValueError("multiview_consistency.densify split_samples/max_new_fraction invalid")
        if not 0.0 < float(prune.normalization_quantile) <= 1.0:
            raise ValueError("multiview_consistency.prune.normalization_quantile must be in (0, 1]")
        if not 0.0 <= float(prune.max_prune_fraction) <= 1.0:
            raise ValueError("multiview_consistency.prune.max_prune_fraction must be in [0, 1]")
        return config


def erp_solid_angle_weight(height: int, width: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """``1xHxW`` ERP pixel solid-angle weight ``cos(latitude)`` (1 at the equator)."""

    rows = (torch.arange(int(height), device=device, dtype=dtype) + 0.5) / float(height)
    return torch.sin(math.pi * rows).view(1, -1, 1).expand(1, int(height), int(width))


def weighted_quantile(values: torch.Tensor, weights: torch.Tensor, quantile: float) -> torch.Tensor:
    """Quantile of ``values`` under non-negative ``weights`` (lower interpolation)."""

    flat = values.reshape(-1).float()
    weight = weights.reshape(-1).to(flat).clamp_min(0.0)
    if int(flat.numel()) == 0 or float(weight.sum()) <= 0.0:
        return flat.new_tensor(float("inf"))
    order = torch.argsort(flat)
    cumulative = torch.cumsum(weight.index_select(0, order), dim=0)
    target = float(quantile) * cumulative[-1]
    index = int(torch.searchsorted(cumulative, target.reshape(1)).clamp(max=int(flat.numel()) - 1))
    return flat.index_select(0, order)[index]


def high_error_mask(
    render: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None,
    *,
    quantile: float,
    min_abs_error: float,
) -> torch.Tensor:
    """``1xHxW`` high-error pixels of one ERP view (robust, solid-angle aware)."""

    error = (render.reshape(target.shape) - target).abs().mean(dim=0, keepdim=True)
    height, width = int(error.shape[-2]), int(error.shape[-1])
    domain = torch.isfinite(error)
    if valid is not None:
        domain &= valid.reshape(1, height, width).to(device=error.device, dtype=torch.bool)
    weight = erp_solid_angle_weight(height, width, device=error.device, dtype=error.dtype)
    threshold = weighted_quantile(error[domain], weight[domain], quantile)
    threshold = torch.maximum(threshold, error.new_tensor(float(min_abs_error)))
    return domain & (error > threshold)


def multiview_admission_votes(
    xyz: torch.Tensor,
    views: list[dict[str, torch.Tensor]],
    *,
    visibility_relative_depth: float,
    hole_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-candidate high-error votes and new-frame coverage-hole flags.

    Each view provides ``c2w`` (4x4), ``high_error`` / ``depth`` / ``alpha``
    (``1xHxW``) and ``is_new``.  A view votes for a candidate when the
    candidate is visible there — its ray distance is at most
    ``depth * (1 + visibility_relative_depth)`` or the rendered alpha is
    below ``hole_alpha`` — and it lands on a high-error pixel.  ``hole`` marks
    candidates projecting onto a coverage hole of any new frame.
    """

    from frontend.pano_droid.spherical_camera import bearing_to_erp_pixel

    votes = torch.zeros(int(xyz.shape[0]), device=xyz.device, dtype=torch.long)
    hole = torch.zeros(int(xyz.shape[0]), device=xyz.device, dtype=torch.bool)
    for view in views:
        depth = view["depth"].reshape(view["depth"].shape[-2:])
        height, width = int(depth.shape[-2]), int(depth.shape[-1])
        pose = view["c2w"].to(device=xyz.device, dtype=xyz.dtype)
        camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
        ray = torch.linalg.norm(camera, dim=-1)
        finite = torch.isfinite(camera).all(dim=-1) & (ray > 1.0e-6)
        pixel = bearing_to_erp_pixel(camera / ray.clamp_min(1.0e-8).unsqueeze(-1), height, width)
        column = torch.remainder(torch.floor(pixel[:, 0]), float(width)).long().clamp(0, width - 1)
        row = torch.floor(pixel[:, 1]).long().clamp(0, height - 1)
        flat = (row * width + column).to(depth.device)
        sampled_depth = depth.reshape(-1).index_select(0, flat).to(ray)
        sampled_alpha = view["alpha"].reshape(-1).index_select(0, flat).to(ray)
        sampled_error = view["high_error"].reshape(-1).index_select(0, flat).to(ray.device).bool()
        empty = sampled_alpha < float(hole_alpha)
        visible = finite & (
            empty | (ray <= sampled_depth * (1.0 + float(visibility_relative_depth)))
        )
        votes += (visible & sampled_error).long()
        if bool(view.get("is_new", False)):
            hole |= finite & empty
    return votes, hole


def select_extra_views(
    candidate_centers: dict[int, torch.Tensor],
    transaction_centers: torch.Tensor,
    *,
    transaction_min_frame: int,
    count: int,
    min_frame_gap: int,
    excluded: set[int],
) -> list[int]:
    """Nearest older frames (by camera centre) for multi-view statistics."""

    if int(count) <= 0 or int(transaction_centers.numel()) == 0:
        return []
    limit = int(transaction_min_frame) - int(min_frame_gap)
    eligible = sorted(
        int(frame_id)
        for frame_id in candidate_centers
        if int(frame_id) <= limit and int(frame_id) not in excluded
    )
    if not eligible:
        return []
    centers = torch.stack([candidate_centers[frame_id].reshape(3).float() for frame_id in eligible])
    distance = torch.cdist(centers, transaction_centers.reshape(-1, 3).float()).amin(dim=1)
    order = torch.argsort(distance, stable=True)[: int(count)]
    return [eligible[int(index)] for index in order.tolist()]
