"""Coarse-to-fine spherical matching loss for the Stage 1 adapter v2.

Selected with ``matching.mode: v2_coarse_fine`` in the Stage 1 trainer; the
original :class:`losses.spherical_selfi_alignment_loss.SphericalSelfiAlignmentLoss`
(global full-resolution CE, sigma 2 deg) stays available unchanged.

For every correspondence ``(source pixel p in view i) -> (GT bearing b* in view j)``:

* **coarse** — global spherical cross-entropy of the source descriptor against
  an average-pooled target descriptor grid (stride ``coarse_stride``), with a
  Gaussian geodesic soft label of width ``coarse_sigma_deg`` and the ERP cell
  solid angle (``cos latitude``) as log prior on both logits and labels.
  Optional ``dual_softmax`` multiplies the row softmax with a column softmax
  over the queries of the same view pair; optional ``bidirectional`` adds the
  same term for the reverse direction (descriptor at the GT target location
  against the source grid).
* **fine** — local window of ``(2r+1)^2`` full-resolution candidates around
  the GT target (plus a random jitter so the window centre carries no label
  information), cross-entropy against a geodesic Gaussian of
  ``fine_sigma_px`` pixels, and optionally an expected-bearing regression
  (soft-argmax on the sphere, error in pixel units, Charbonnier).

Correspondence ``weight`` (solid-angle weight from the sampler) weights every
term.  The descriptor tensor is never resized here; the only resolution
change is the explicit coarse average pooling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from geometry.spherical_erp import (
    erp_pixel_to_unit_ray,
    sample_erp_with_wrap,
    spherical_geodesic_distance,
    unit_ray_to_erp_pixel,
    wrap_longitude_pixel,
)
from geometry.spherical_pseudo_correspondence import SphericalCorrespondence
from losses.spherical_selfi_alignment_loss import _flatten_valid, _sample_features_by_flat_index


@dataclass(frozen=True)
class SphericalMatchingLossV2Config:
    coarse_stride: int = 4
    coarse_sigma_deg: float = 0.75
    coarse_temperature: float = 0.05
    coarse_weight: float = 1.0
    dual_softmax: bool = False
    bidirectional: bool = False
    use_spherical_area_correction: bool = True
    fine_radius: int = 5
    fine_jitter_px: float = 3.0
    fine_sigma_px: float = 1.0
    fine_temperature: float = 0.05
    fine_weight: float = 1.0
    fine_expected_weight: float = 0.1
    max_queries: int | None = 6144
    max_queries_per_pair: int | None = 512
    query_chunk_size: int = 64
    gradient_checkpointing: bool = True
    eps: float = 1.0e-6

    @classmethod
    def from_mapping(cls, raw: dict | None) -> "SphericalMatchingLossV2Config":
        raw = dict(raw or {})
        known = {name for name in cls.__dataclass_fields__}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown matching.v2 keys: {unknown}")
        return cls(**raw)


def _cell_centers(height: int, width: int, image_hw: tuple[int, int], *, device) -> torch.Tensor:
    image_h, image_w = int(image_hw[0]), int(image_hw[1])
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * (image_h / float(height))
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * (image_w / float(width))
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)


def _log_area(uv: torch.Tensor, image_height: int, eps: float) -> torch.Tensor:
    latitude = math.pi * (uv[..., 1] / float(image_height) - 0.5)
    return torch.cos(latitude).clamp_min(eps).log()


def _coarse_ce(
    query: torch.Tensor,
    grid: torch.Tensor,
    log_prior: torch.Tensor,
    label: torch.Tensor,
    temperature: float,
    dual_softmax: bool,
) -> torch.Tensor:
    """Per-query soft-label CE; ``query`` QxC, ``grid`` CxN, ``label`` QxN."""

    logits = (query @ grid) / temperature + log_prior
    log_prob = F.log_softmax(logits, dim=-1)
    if dual_softmax and int(query.shape[0]) > 1:
        log_prob = log_prob + F.log_softmax(logits, dim=0)
    return -(label * log_prob).sum(dim=-1)


class SphericalMatchingLossV2(nn.Module):
    """Coarse global + fine local spherical matching loss (see module docstring)."""

    def __init__(self, config: SphericalMatchingLossV2Config | None = None, **kwargs) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise ValueError("Pass either config or keyword overrides, not both.")
        self.config = config or SphericalMatchingLossV2Config(**kwargs)
        if int(self.config.coarse_stride) < 1:
            raise ValueError("coarse_stride must be >= 1.")
        if float(self.config.coarse_sigma_deg) <= 0.0 or float(self.config.fine_sigma_px) <= 0.0:
            raise ValueError("Label widths must be positive.")

    # ------------------------------------------------------------------
    def _cap_per_pair(self, entries: dict[str, torch.Tensor], num_flat: int) -> dict[str, torch.Tensor]:
        cap = self.config.max_queries_per_pair
        if cap is None or entries["flat_src"].numel() == 0:
            return entries
        pair_id = entries["flat_src"] * num_flat + entries["flat_tgt"]
        keep = torch.zeros_like(pair_id, dtype=torch.bool)
        for pid in torch.unique(pair_id):
            idx = torch.nonzero(pair_id == pid, as_tuple=False).flatten()
            if int(idx.numel()) > int(cap):
                sel = torch.linspace(0, int(idx.numel()) - 1, steps=int(cap), device=idx.device).round().long()
                idx = idx[sel]
            keep[idx] = True
        return {key: value[keep] for key, value in entries.items()}

    def _coarse_direction(
        self,
        flat: torch.Tensor,
        query_values: torch.Tensor,
        query_target_view: torch.Tensor,
        target_ray: torch.Tensor,
        pair_id: torch.Tensor,
        weight: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (weighted CE sum, argmax uv Qx2, argmax angular error rad Q)."""

        cfg = self.config
        image_h, image_w = image_hw
        stride = int(cfg.coarse_stride)
        grid_h = max(1, int(math.ceil(image_h / stride)))
        grid_w = max(1, int(math.ceil(image_w / stride)))
        device = flat.device
        centers = _cell_centers(grid_h, grid_w, image_hw, device=device)
        rays = erp_pixel_to_unit_ray(centers, image_h, image_w).float()
        if cfg.use_spherical_area_correction:
            log_prior = _log_area(centers, image_h, cfg.eps).view(1, -1)
        else:
            log_prior = torch.zeros(1, centers.shape[0], device=device)
        sigma = math.radians(float(cfg.coarse_sigma_deg))
        temperature = max(float(cfg.coarse_temperature), cfg.eps)
        total = query_values.sum() * 0.0
        pred_uv = torch.zeros(query_values.shape[0], 2, device=device)
        pred_err = torch.zeros(query_values.shape[0], device=device)
        pooled_cache: dict[int, torch.Tensor] = {}
        for pid in torch.unique(pair_id):
            idx = torch.nonzero(pair_id == pid, as_tuple=False).flatten()
            view = int(query_target_view[idx[0]])
            if view not in pooled_cache:
                pooled = F.adaptive_avg_pool2d(flat[view : view + 1].float(), (grid_h, grid_w))[0]
                pooled_cache[view] = F.normalize(pooled.flatten(1), dim=0, eps=cfg.eps)
            grid = pooled_cache[view]
            with torch.no_grad():
                dist = spherical_geodesic_distance(rays.view(1, -1, 3), target_ray[idx].float().view(-1, 1, 3))
                label = F.softmax(-0.5 * (dist / sigma).square() + log_prior, dim=-1)
            query = F.normalize(query_values[idx].float(), dim=-1, eps=cfg.eps)
            if cfg.dual_softmax:
                # Column softmax couples all queries of the pair: no chunking.
                ce = _coarse_ce(query, grid, log_prior, label, temperature, True)
            else:
                pieces = []
                for start in range(0, int(idx.numel()), max(1, int(cfg.query_chunk_size))):
                    sl = slice(start, start + max(1, int(cfg.query_chunk_size)))
                    if cfg.gradient_checkpointing and query.requires_grad:
                        pieces.append(
                            checkpoint(
                                _coarse_ce, query[sl], grid, log_prior, label[sl], temperature, False,
                                use_reentrant=False,
                            )
                        )
                    else:
                        pieces.append(_coarse_ce(query[sl], grid, log_prior, label[sl], temperature, False))
                ce = torch.cat(pieces)
            total = total + (ce * weight[idx]).sum()
            with torch.no_grad():
                best = (query.detach() @ grid.detach() + log_prior * temperature).argmax(dim=-1)
                pred_uv[idx] = centers[best]
                pred_err[idx] = dist[torch.arange(int(idx.numel()), device=device), best]
        return total, pred_uv, pred_err

    def _fine_window(
        self,
        flat: torch.Tensor,
        query_values: torch.Tensor,
        target_view: torch.Tensor,
        center_uv: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits QxK, candidate rays QxKx3) for windows around ``center_uv``."""

        cfg = self.config
        image_h, image_w = image_hw
        radius = max(0, int(cfg.fine_radius))
        offsets = torch.arange(-radius, radius + 1, device=flat.device, dtype=torch.float32)
        oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
        offset = torch.stack([ox, oy], dim=-1).reshape(1, -1, 2)
        candidates = center_uv.float().unsqueeze(1) + offset
        candidates = torch.stack(
            [
                wrap_longitude_pixel(candidates[..., 0], image_w),
                candidates[..., 1].clamp(0.5, float(image_h) - 0.5),
            ],
            dim=-1,
        )
        rays = erp_pixel_to_unit_ray(candidates, image_h, image_w).float()
        sampled = _sample_features_by_flat_index(
            flat,
            target_view.repeat_interleave(int(candidates.shape[1])),
            candidates.reshape(-1, 2),
        ).reshape(int(candidates.shape[0]), int(candidates.shape[1]), -1)
        sampled = F.normalize(sampled.float(), dim=-1, eps=cfg.eps)
        query = F.normalize(query_values.float(), dim=-1, eps=cfg.eps)
        logits = torch.einsum("qkc,qc->qk", sampled, query) / max(float(cfg.fine_temperature), cfg.eps)
        return logits, rays

    def forward(
        self,
        adapter_features: torch.Tensor,
        correspondences: SphericalCorrespondence,
        *,
        return_matches: bool = False,
    ):
        # Pixel coordinates and logits need fp32: bf16 cannot address 1008-px
        # ERP columns and a 0.05 temperature amplifies bf16 cosine noise.
        device_type = "cuda" if adapter_features.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            return self._forward(adapter_features.float(), correspondences, return_matches=return_matches)

    def _forward(
        self,
        adapter_features: torch.Tensor,
        correspondences: SphericalCorrespondence,
        *,
        return_matches: bool = False,
    ):
        cfg = self.config
        if adapter_features.ndim != 5:
            raise ValueError(f"adapter_features must be BxVxCxHxW, got {tuple(adapter_features.shape)}.")
        batch, views = int(adapter_features.shape[0]), int(adapter_features.shape[1])
        height, width = int(adapter_features.shape[-2]), int(adapter_features.shape[-1])
        image_hw = (height, width)
        flat = F.normalize(adapter_features, dim=2, eps=cfg.eps).reshape(
            batch * views, int(adapter_features.shape[2]), height, width
        )
        entries = _flatten_valid(adapter_features.detach()[..., :1, :1], correspondences, None)
        entries = self._cap_per_pair(entries, batch * views)
        if cfg.max_queries is not None and entries["flat_src"].numel() > int(cfg.max_queries):
            keep = torch.linspace(
                0, entries["flat_src"].numel() - 1, steps=int(cfg.max_queries), device=flat.device
            ).round().long()
            entries = {key: value[keep] for key, value in entries.items()}
        device = flat.device
        count = int(entries["flat_src"].numel())
        zero = flat.sum() * 0.0
        if count == 0:
            metrics = {key: torch.zeros((), device=device) for key in self.metric_keys()}
            if return_matches:
                empty = torch.empty(0, 2, device=device)
                return zero, metrics, {
                    "src_uv": empty, "tgt_uv": empty, "pred_uv": empty,
                    "angular_deg": torch.empty(0, device=device),
                    "flat_src": torch.empty(0, dtype=torch.long, device=device),
                    "flat_tgt": torch.empty(0, dtype=torch.long, device=device),
                }
            return zero, metrics

        weight = entries["weight"].float().clamp_min(0.0)
        denom = weight.sum().clamp_min(cfg.eps)
        src_values = _sample_features_by_flat_index(flat, entries["flat_src"], entries["src_uv"])
        tgt_ray = F.normalize(entries["tgt_ray"].float(), dim=-1)
        pair_id = entries["flat_src"] * (batch * views) + entries["flat_tgt"]

        # ---------------- coarse ----------------
        coarse_sum, coarse_uv, coarse_err = self._coarse_direction(
            flat, src_values, entries["flat_tgt"], tgt_ray, pair_id, weight, image_hw
        )
        coarse = coarse_sum / denom
        if cfg.bidirectional:
            tgt_values = _sample_features_by_flat_index(flat, entries["flat_tgt"], entries["tgt_uv"])
            src_ray = erp_pixel_to_unit_ray(entries["src_uv"].float(), height, width)
            reverse_pair = entries["flat_tgt"] * (batch * views) + entries["flat_src"]
            reverse_sum, _, _ = self._coarse_direction(
                flat, tgt_values, entries["flat_src"], src_ray, reverse_pair, weight, image_hw
            )
            coarse = 0.5 * (coarse + reverse_sum / denom)

        # ---------------- fine (training window around GT) ----------------
        gt_uv = entries["tgt_uv"].float()
        jitter = float(cfg.fine_jitter_px)
        if jitter > 0.0:
            # Always jitter the GT-centred window: without it a flat softmax
            # would score the window centre (= GT) as a perfect match.  Eval
            # uses a fixed generator so validation metrics are reproducible.
            if self.training:
                noise = torch.rand_like(gt_uv)
            else:
                noise = torch.rand(gt_uv.shape, generator=torch.Generator().manual_seed(0)).to(gt_uv.device)
            center = gt_uv + (noise * 2.0 - 1.0) * jitter
        else:
            center = gt_uv
        logits, cand_rays = self._fine_window(flat, src_values, entries["flat_tgt"], center, image_hw)
        pixel_angle = 2.0 * math.pi / float(width)
        sigma_f = float(cfg.fine_sigma_px) * pixel_angle
        with torch.no_grad():
            dist_f = spherical_geodesic_distance(cand_rays, tgt_ray.unsqueeze(1))
            label_f = F.softmax(-0.5 * (dist_f / sigma_f).square(), dim=-1)
        log_prob_f = F.log_softmax(logits, dim=-1)
        fine_ce = (-(label_f * log_prob_f).sum(dim=-1) * weight).sum() / denom
        prob_f = log_prob_f.exp()
        expected_ray = F.normalize((prob_f.unsqueeze(-1) * cand_rays).sum(dim=1), dim=-1, eps=cfg.eps)
        expected_err = spherical_geodesic_distance(expected_ray, tgt_ray)
        err_px = expected_err / pixel_angle
        charbonnier = torch.sqrt(err_px.square() + 1.0) - 1.0
        fine_expected = (charbonnier * weight).sum() / denom

        loss = (
            float(cfg.coarse_weight) * coarse
            + float(cfg.fine_weight) * fine_ce
            + float(cfg.fine_expected_weight) * fine_expected
        )

        # ---------------- inference-style two-stage prediction (metrics) ----------------
        with torch.no_grad():
            e2e_logits, e2e_rays = self._fine_window(
                flat.detach(), src_values.detach(), entries["flat_tgt"], coarse_uv, image_hw
            )
            e2e_prob = F.softmax(e2e_logits, dim=-1)
            e2e_ray = F.normalize((e2e_prob.unsqueeze(-1) * e2e_rays).sum(dim=1), dim=-1, eps=cfg.eps)
            e2e_err = torch.rad2deg(spherical_geodesic_distance(e2e_ray, tgt_ray))
            coarse_deg = torch.rad2deg(coarse_err)
            fine_deg = torch.rad2deg(expected_err.detach())
            entropy = -(prob_f * log_prob_f).sum(dim=-1).mean()
        metrics = {
            "loss": loss.detach(),
            "coarse_ce": coarse.detach(),
            "fine_ce": fine_ce.detach(),
            "fine_expected_px": fine_expected.detach(),
            "fine_entropy": entropy.detach(),
            "num_queries": torch.tensor(float(count), device=device),
            "coarse_median_deg": coarse_deg.median(),
            "fine_median_deg": fine_deg.median(),
            "mean_angular_deg": e2e_err.mean(),
            "median_angular_deg": e2e_err.median(),
            "pck_0p1deg": (e2e_err <= 0.1).float().mean(),
            "pck_0p3deg": (e2e_err <= 0.3).float().mean(),
            "pck_1deg": (e2e_err <= 1.0).float().mean(),
            "pck_3deg": (e2e_err <= 3.0).float().mean(),
        }
        if return_matches:
            pred_uv = unit_ray_to_erp_pixel(e2e_ray, height, width)
            return loss, metrics, {
                "src_uv": entries["src_uv"].detach(),
                "tgt_uv": entries["tgt_uv"].detach(),
                "pred_uv": pred_uv.detach(),
                "angular_deg": e2e_err.detach(),
                "flat_src": entries["flat_src"].detach(),
                "flat_tgt": entries["flat_tgt"].detach(),
            }
        return loss, metrics

    @staticmethod
    def metric_keys() -> tuple[str, ...]:
        return (
            "loss", "coarse_ce", "fine_ce", "fine_expected_px", "fine_entropy", "num_queries",
            "coarse_median_deg", "fine_median_deg", "mean_angular_deg", "median_angular_deg",
            "pck_0p1deg", "pck_0p3deg", "pck_1deg", "pck_3deg",
        )


@torch.no_grad()
def coarse_to_fine_match(
    source_descriptors: torch.Tensor,
    target_descriptor_map: torch.Tensor,
    *,
    coarse_stride: int = 4,
    fine_radius: int = 5,
    fine_temperature: float = 0.05,
    use_spherical_area_correction: bool = True,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inference matcher with the v2 training geometry.

    ``source_descriptors`` Nx C (any norm), ``target_descriptor_map`` CxHxW.
    Returns (target uv Nx2 sub-pixel, coarse cosine score N, fine peak
    probability N).  Coarse argmax on the pooled grid, then a soft-argmax on
    the sphere over the full-resolution window around it.
    """

    channels, height, width = (int(v) for v in target_descriptor_map.shape)
    device = target_descriptor_map.device
    target = F.normalize(target_descriptor_map.float(), dim=0)
    grid_h = max(1, int(math.ceil(height / int(coarse_stride))))
    grid_w = max(1, int(math.ceil(width / int(coarse_stride))))
    pooled = F.normalize(F.adaptive_avg_pool2d(target[None], (grid_h, grid_w))[0].flatten(1), dim=0)
    centers = _cell_centers(grid_h, grid_w, (height, width), device=device)
    prior = _log_area(centers, height, 1.0e-6) if use_spherical_area_correction else torch.zeros(centers.shape[0], device=device)
    query = F.normalize(source_descriptors.to(device).float(), dim=-1)
    out_uv, out_score, out_peak = [], [], []
    radius = int(fine_radius)
    offsets = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    oy, ox = torch.meshgrid(offsets, offsets, indexing="ij")
    offset = torch.stack([ox, oy], dim=-1).reshape(1, -1, 2)
    for start in range(0, int(query.shape[0]), int(chunk_size)):
        q = query[start : start + int(chunk_size)]
        sim = q @ pooled
        best = (sim + prior.view(1, -1) * float(fine_temperature)).argmax(dim=-1)
        out_score.append(sim.gather(1, best[:, None])[:, 0])
        cand = centers[best].unsqueeze(1) + offset
        cand = torch.stack(
            [wrap_longitude_pixel(cand[..., 0], width), cand[..., 1].clamp(0.5, float(height) - 0.5)], dim=-1
        )
        sampled = sample_erp_with_wrap(target, cand.reshape(-1, 2)).reshape(cand.shape[0], cand.shape[1], channels)
        sampled = F.normalize(sampled, dim=-1)
        logits = torch.einsum("qkc,qc->qk", sampled, q) / float(fine_temperature)
        prob = F.softmax(logits, dim=-1)
        rays = erp_pixel_to_unit_ray(cand, height, width)
        ray = F.normalize((prob.unsqueeze(-1) * rays).sum(dim=1), dim=-1)
        out_uv.append(unit_ray_to_erp_pixel(ray, height, width))
        out_peak.append(prob.max(dim=-1).values)
    return torch.cat(out_uv), torch.cat(out_score), torch.cat(out_peak)
