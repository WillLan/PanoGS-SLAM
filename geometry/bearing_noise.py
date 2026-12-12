"""Bearing noise models for whitened spherical residuals.

A correspondence is localized on an ERP grid (a SuperPoint detection image, or
the descriptor map used by dense matching).  If the localization error is
isotropic with standard deviation ``sigma_px`` pixels on that grid, the
induced error on the viewing sphere is anisotropic.  With the project ERP
convention ``u = W (lon / 2 pi + 0.5)``, ``v = H (lat / pi + 0.5)`` and the
unit vectors ``e_east = d b / d lon / |.|`` and ``e_north = d b / d lat``::

    sigma_east  = sigma_px * (2 pi / W) * cos(lat)
    sigma_north = sigma_px * (pi / H)

Whitening the ``S^2`` tangent residual ``Log_{b*}(b_hat)`` with this
covariance gives the maximum-likelihood residual under isotropic pixel noise;
away from the poles it equals the ERP pixel residual ``(du, dv) / sigma_px``,
while staying finite at the poles and continuous across the seam.  The
``cos(lat)`` factor is floored (``min_cos_latitude``): detections close to a
pole are distorted by the ERP resampling and their east noise is not truly
vanishing.

A matcher term ``sigma_match`` (constant, or a piecewise-linear function of
the match score calibrated offline against ground-truth correspondences) is
added isotropically.  ``variance_factor`` multiplies the whole covariance; it
is the variance component that an adaptive solver re-estimates from whitened
residuals.

Correlated errors.  Points of one correspondence block (one window pair) share
systematic errors of the feed-forward depth and pose.  Under an
equicorrelation model with intra-block correlation ``rho`` the information of
the block's common mode is ``n / (sigma^2 (1 + (n - 1) rho))``, i.e. every
point weight is divided by the design effect ``1 + (n - 1) rho``.  For
``n >> 1 / rho`` the block carries at most ``1 / (rho sigma^2)``, which is the
principled form of a fixed per-edge information budget; unlike a fixed
budget it never inflates the information of a weak block.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch


BEARING_NOISE_MODES = ("isotropic", "detection_domain")

BEARING_NOISE_DEFAULTS: dict[str, Any] = {
    "mode": "isotropic",
    # isotropic mode: one angular sigma for every observation.
    "isotropic_sigma_deg": 0.3,
    # detection_domain mode: localization std on the detection/descriptor grid.
    "pixel_sigma": 1.0,
    # Extra isotropic matcher noise (degrees); replaced by the table when set.
    "match_sigma_deg": 0.0,
    # Optional [[score, sigma_deg], ...] (increasing score), piecewise linear.
    "score_sigma_table": None,
    "min_cos_latitude": 0.1,
    "variance_factor": 1.0,
}


@dataclass(frozen=True)
class BearingNoiseModel:
    mode: str = "isotropic"
    isotropic_sigma_deg: float = 0.3
    pixel_sigma: float = 1.0
    match_sigma_deg: float = 0.0
    score_sigma_table: tuple[tuple[float, float], ...] | None = None
    min_cos_latitude: float = 0.1
    variance_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in BEARING_NOISE_MODES:
            raise ValueError(f"bearing noise mode must be one of {BEARING_NOISE_MODES}, got {self.mode!r}")
        if not self.isotropic_sigma_deg > 0.0:
            raise ValueError("bearing noise isotropic_sigma_deg must be positive")
        if not self.pixel_sigma > 0.0:
            raise ValueError("bearing noise pixel_sigma must be positive")
        if self.match_sigma_deg < 0.0:
            raise ValueError("bearing noise match_sigma_deg must be non-negative")
        if not 0.0 < self.min_cos_latitude <= 1.0:
            raise ValueError("bearing noise min_cos_latitude must be in (0, 1]")
        if not self.variance_factor > 0.0:
            raise ValueError("bearing noise variance_factor must be positive")
        if self.score_sigma_table is not None:
            table = self.score_sigma_table
            if len(table) < 1:
                raise ValueError("bearing noise score_sigma_table must not be empty")
            scores = [float(row[0]) for row in table]
            if any(later <= earlier for earlier, later in zip(scores, scores[1:])):
                raise ValueError("bearing noise score_sigma_table scores must be strictly increasing")
            if any(float(row[1]) < 0.0 for row in table):
                raise ValueError("bearing noise score_sigma_table sigmas must be non-negative")

    @property
    def enabled(self) -> bool:
        return self.mode == "detection_domain"

    def with_variance_factor(self, factor: float) -> "BearingNoiseModel":
        return BearingNoiseModel(
            mode=self.mode,
            isotropic_sigma_deg=self.isotropic_sigma_deg,
            pixel_sigma=self.pixel_sigma,
            match_sigma_deg=self.match_sigma_deg,
            score_sigma_table=self.score_sigma_table,
            min_cos_latitude=self.min_cos_latitude,
            variance_factor=float(factor),
        )


def bearing_noise_model_from_config(config: Mapping[str, Any] | None) -> BearingNoiseModel:
    merged = dict(BEARING_NOISE_DEFAULTS)
    for key, value in dict(config or {}).items():
        if key not in merged:
            raise ValueError(f"Unknown bearing_noise config key: {key!r}")
        merged[key] = value
    table = merged["score_sigma_table"]
    if table is not None:
        table = tuple((float(row[0]), float(row[1])) for row in table)
    return BearingNoiseModel(
        mode=str(merged["mode"]).strip().lower(),
        isotropic_sigma_deg=float(merged["isotropic_sigma_deg"]),
        pixel_sigma=float(merged["pixel_sigma"]),
        match_sigma_deg=float(merged["match_sigma_deg"]),
        score_sigma_table=table,
        min_cos_latitude=float(merged["min_cos_latitude"]),
        variance_factor=float(merged["variance_factor"]),
    )


def east_north_basis(bearing: torch.Tensor, *, eps: float = 1.0e-9) -> torch.Tensor:
    """Unit ``[e_east, e_north]`` tangent vectors, shape ``[..., 3, 2]``.

    ``e_east`` points to increasing longitude and ``e_north`` to increasing
    latitude.  At the poles ``e_east`` is undefined; the +x axis projected to
    the tangent plane is used there (the covariance is near isotropic once the
    ``cos(lat)`` floor is active, so the choice does not matter).
    """

    b = bearing / torch.linalg.norm(bearing, dim=-1, keepdim=True).clamp_min(1.0e-12)
    x, y, z = b.unbind(dim=-1)
    rho = torch.sqrt(x.square() + z.square())
    east = torch.stack([z, torch.zeros_like(z), -x], dim=-1)
    fallback = torch.zeros_like(b)
    fallback[..., 0] = 1.0
    fallback = fallback - (fallback * b).sum(dim=-1, keepdim=True) * b
    near_pole = (rho <= eps)[..., None]
    east = torch.where(near_pole, fallback, east)
    east = east / torch.linalg.norm(east, dim=-1, keepdim=True).clamp_min(1.0e-12)
    north = torch.cross(b, east, dim=-1)
    # b x e_east points to +lat for the project convention (y = sin(lat)).
    north = north / torch.linalg.norm(north, dim=-1, keepdim=True).clamp_min(1.0e-12)
    return torch.stack([east, north], dim=-1)


def match_sigma_rad(
    model: BearingNoiseModel,
    score: torch.Tensor | None,
    *,
    like: torch.Tensor,
) -> torch.Tensor:
    """Matcher noise per observation (radians)."""

    shape = like.shape[:-1]
    if model.score_sigma_table is None or score is None:
        return like.new_full(shape, math.radians(model.match_sigma_deg))
    table = torch.tensor(model.score_sigma_table, device=like.device, dtype=like.dtype)
    s = score.to(device=like.device, dtype=like.dtype).reshape(shape)
    scores, sigmas = table[:, 0], table[:, 1]
    if int(table.shape[0]) == 1:
        return torch.full_like(s, math.radians(float(sigmas[0])))
    clamped = s.clamp(float(scores[0]), float(scores[-1]))
    index = torch.searchsorted(scores.contiguous(), clamped.contiguous(), right=True).clamp(1, int(scores.numel()) - 1)
    low_s, high_s = scores[index - 1], scores[index]
    low_v, high_v = sigmas[index - 1], sigmas[index]
    t = ((clamped - low_s) / (high_s - low_s).clamp_min(1.0e-12)).clamp(0.0, 1.0)
    return torch.deg2rad(low_v + t * (high_v - low_v))


def observation_sigmas(
    model: BearingNoiseModel,
    bearing: torch.Tensor,
    grid_hw: tuple[int, int] | Sequence[int] | torch.Tensor | None,
    *,
    score: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """East/north standard deviations (radians) of observed bearings.

    ``grid_hw`` is ``(H, W)`` of the grid on which each correspondence was
    localized: a single pair, or a ``[..., 2]`` tensor for per-observation
    grids.  It is required in ``detection_domain`` mode and never inferred
    from a default image size.
    """

    b = bearing / torch.linalg.norm(bearing, dim=-1, keepdim=True).clamp_min(1.0e-12)
    shape = b.shape[:-1]
    variance_scale = math.sqrt(model.variance_factor)
    if model.mode == "isotropic":
        sigma = b.new_full(shape, math.radians(model.isotropic_sigma_deg) * variance_scale)
        return sigma, sigma.clone()
    if grid_hw is None:
        raise ValueError("detection_domain bearing noise requires the localization grid size (H, W)")
    if isinstance(grid_hw, torch.Tensor):
        grid = grid_hw.to(device=b.device, dtype=b.dtype)
        if grid.shape[-1] != 2:
            raise ValueError("grid_hw tensor must end with dimension 2 (H, W)")
        height = grid[..., 0].expand(shape) if grid.ndim > 1 else grid[0].expand(shape)
        width = grid[..., 1].expand(shape) if grid.ndim > 1 else grid[1].expand(shape)
    else:
        h_value, w_value = (float(value) for value in grid_hw)
        if not (h_value > 0.0 and w_value > 0.0):
            raise ValueError(f"grid_hw must be positive, got {tuple(grid_hw)}")
        height = b.new_full(shape, h_value)
        width = b.new_full(shape, w_value)
    cos_lat = torch.sqrt(b[..., 0].square() + b[..., 2].square()).clamp(min=model.min_cos_latitude, max=1.0)
    east = model.pixel_sigma * (2.0 * math.pi / width) * cos_lat
    north = model.pixel_sigma * (math.pi / height)
    matcher = match_sigma_rad(model, score, like=b)
    sigma_east = torch.sqrt(east.square() + matcher.square()) * variance_scale
    sigma_north = torch.sqrt(north.square() + matcher.square()) * variance_scale
    return sigma_east, sigma_north


def tangent_covariance(
    bearing: torch.Tensor,
    basis: torch.Tensor,
    sigma_east: torch.Tensor,
    sigma_north: torch.Tensor,
    *,
    extra_isotropic_variance: torch.Tensor | None = None,
) -> torch.Tensor:
    """``2x2`` covariance of a tangent residual expressed in ``basis`` (``[...,3,2]``)."""

    en = east_north_basis(bearing)
    projection = basis.transpose(-1, -2) @ en  # [...,2,2]: residual-basis coords of e_east/e_north
    diagonal = torch.diag_embed(torch.stack([sigma_east.square(), sigma_north.square()], dim=-1))
    covariance = projection @ diagonal @ projection.transpose(-1, -2)
    if extra_isotropic_variance is not None:
        eye = torch.eye(2, device=bearing.device, dtype=bearing.dtype)
        covariance = covariance + extra_isotropic_variance[..., None, None] * eye
    return covariance


def sqrt_information_from_covariance(covariance: torch.Tensor) -> torch.Tensor:
    """Return ``L`` with ``L^T L = covariance^-1`` (``L = K^-1``, ``K K^T = C``)."""

    eye = torch.eye(int(covariance.shape[-1]), device=covariance.device, dtype=covariance.dtype)
    symmetric = 0.5 * (covariance + covariance.transpose(-1, -2))
    scale = symmetric.diagonal(dim1=-2, dim2=-1).mean(dim=-1).abs().clamp_min(1.0e-30)
    jitter = 1.0e-12 * scale[..., None, None] * eye
    cholesky = torch.linalg.cholesky(symmetric + jitter)
    return torch.linalg.solve_triangular(cholesky, eye.expand_as(cholesky), upper=False)


def tangent_sqrt_information(
    model: BearingNoiseModel,
    bearing: torch.Tensor,
    basis: torch.Tensor,
    grid_hw: tuple[int, int] | Sequence[int] | torch.Tensor | None,
    *,
    score: torch.Tensor | None = None,
    extra_isotropic_variance: torch.Tensor | None = None,
) -> torch.Tensor:
    """Square-root information ``[...,2,2]`` of a residual expressed in ``basis``."""

    sigma_east, sigma_north = observation_sigmas(model, bearing, grid_hw, score=score)
    covariance = tangent_covariance(
        bearing,
        basis,
        sigma_east,
        sigma_north,
        extra_isotropic_variance=extra_isotropic_variance,
    )
    return sqrt_information_from_covariance(covariance)


def isotropic_variance(
    model: BearingNoiseModel,
    bearing: torch.Tensor,
    grid_hw: tuple[int, int] | Sequence[int] | torch.Tensor | None,
    *,
    score: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-axis variance; used to propagate source-side noise approximately."""

    sigma_east, sigma_north = observation_sigmas(model, bearing, grid_hw, score=score)
    return 0.5 * (sigma_east.square() + sigma_north.square())


def effective_count(weight: torch.Tensor) -> torch.Tensor:
    """Kish effective sample size ``(sum w)^2 / sum w^2``."""

    w = weight.reshape(-1).clamp_min(0.0)
    return w.sum().square() / w.square().sum().clamp_min(1.0e-30)


def design_effect_scale(count: torch.Tensor | float, correlation: float) -> torch.Tensor | float:
    """Per-observation information multiplier ``1 / (1 + (n - 1) rho)``."""

    rho = float(correlation)
    if rho < 0.0 or rho > 1.0:
        raise ValueError("intra-block correlation must be in [0, 1]")
    if isinstance(count, torch.Tensor):
        return 1.0 / (1.0 + (count.clamp_min(1.0) - 1.0) * rho)
    return 1.0 / (1.0 + (max(float(count), 1.0) - 1.0) * rho)


RAYLEIGH_MEDIAN = math.sqrt(2.0 * math.log(2.0))


def adaptive_variance_factor(
    whitened_norm: torch.Tensor,
    *,
    previous: float = 1.0,
    minimum: float = 1.0e-4,
    maximum: float = 1.0e4,
) -> float:
    """Variance component from whitened 2D residual norms (robust, Rayleigh).

    For a correctly scaled 2D standard normal residual the median norm is
    ``sqrt(2 ln 2)``.  The returned factor multiplies the current covariance.
    """

    values = whitened_norm.reshape(-1)
    values = values[torch.isfinite(values)]
    if int(values.numel()) == 0:
        return float(previous)
    ratio = float(values.median().detach().cpu()) / RAYLEIGH_MEDIAN
    factor = float(previous) * ratio * ratio
    return float(min(max(factor, minimum), maximum))


def studentized_variance_factor(
    whitened_norm: torch.Tensor,
    redundancy: torch.Tensor,
    *,
    truncation_sigma: float = 3.0,
    iterations: int = 3,
    minimum: float = 1.0e-4,
    maximum: float = 1.0e4,
) -> float:
    """Robust variance component from fitted 2D residuals.

    ``redundancy`` is the per-observation mean redundancy ``1 - h`` of its two
    rows, so ``q = |r~|^2 / (2 (1 - h))`` has expectation equal to the variance
    factor whatever the (anisotropic) shape of the fitted residual.  The mean
    is taken over ``q <= t kappa^2`` with ``t = truncation_sigma^2 / 2`` and
    divided by the truncated mean of a unit exponential,
    ``1 - t e^-t / (1 - e^-t)`` (``|r|^2 / 2`` of a 2D standard normal is
    Exp(1)), which removes outliers without biasing the estimate.
    """

    q = whitened_norm.reshape(-1).square() / (2.0 * redundancy.reshape(-1).clamp_min(1.0e-6))
    q = q[torch.isfinite(q)]
    if int(q.numel()) == 0:
        return 1.0
    factor = float(q.median().detach().cpu()) / math.log(2.0)
    t = 0.5 * float(truncation_sigma) ** 2
    correction = 1.0 - t * math.exp(-t) / (1.0 - math.exp(-t))
    for _ in range(max(1, int(iterations))):
        keep = q <= t * factor
        if not bool(keep.any()):
            break
        factor = float(q[keep].mean().detach().cpu()) / correction
    return float(min(max(factor, minimum), maximum))
