"""Held-out novel-view evaluation split (``Results.heldout_eval``).

A frame is held out when ``(index - offset) % every_n == 0`` where ``index``
is the 0-based order in which the system fed the frame to the frontend.  For
formal campaigns (``Dataset.begin=0`` and ``frame_stride=1``) this equals the
frame id.  Held-out frames are still tracked by the frontend and kept in the
pose graph, but they are excluded from photometric optimization sampling
(CAMERA/DIA/JOINT and sky stages) and from Gaussian creation, and they are
evaluated at the end with their final graph pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class HeldoutFrameSelector:
    enabled: bool = False
    every_n: int = 8
    offset: int = 4
    _index_by_frame: dict[int, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.every_n = int(self.every_n)
        self.offset = int(self.offset)
        if self.enabled:
            if self.every_n < 2:
                raise ValueError("Results.heldout_eval.every_n must be at least 2")
            if not 0 <= self.offset < self.every_n:
                raise ValueError(
                    "Results.heldout_eval.offset must be in [0, every_n)"
                )

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> "HeldoutFrameSelector":
        results_cfg = dict((config or {}).get("Results", {}) or {})
        heldout_cfg = results_cfg.get("heldout_eval", {}) or {}
        if not isinstance(heldout_cfg, dict):
            raise ValueError("Results.heldout_eval must be a mapping")
        return cls(
            enabled=bool(heldout_cfg.get("enabled", False)),
            every_n=int(heldout_cfg.get("every_n", 8)),
            offset=int(heldout_cfg.get("offset", 4)),
        )

    def register(self, frame_id: int) -> int:
        """Record the processing index of ``frame_id`` (idempotent)."""

        frame = int(frame_id)
        if frame not in self._index_by_frame:
            self._index_by_frame[frame] = len(self._index_by_frame)
        return self._index_by_frame[frame]

    def index_of(self, frame_id: int) -> int:
        # Frames that never passed through ``register`` (unit tests that drive
        # components directly) fall back to their frame id.
        return self._index_by_frame.get(int(frame_id), int(frame_id))

    def is_heldout(self, frame_id: int) -> bool:
        if not self.enabled:
            return False
        return (self.index_of(frame_id) - self.offset) % self.every_n == 0

    def filter_train(self, frame_ids: Iterable[int]) -> tuple[int, ...]:
        return tuple(
            int(frame_id) for frame_id in frame_ids if not self.is_heldout(frame_id)
        )

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "every_n": self.every_n,
            "offset": self.offset,
            "rule": "(processing_index - offset) % every_n == 0",
        }


def _mean(values: list[float]) -> float | None:
    finite = [float(value) for value in values if value is not None]
    return float(np.mean(finite)) if finite else None


def split_image_metrics(
    per_frame: list[dict[str, Any]],
    selector: HeldoutFrameSelector,
) -> dict[str, Any]:
    """Summarize final per-frame image metrics into held-out and train views."""

    groups: dict[str, list[dict[str, Any]]] = {"heldout": [], "train": []}
    for record in per_frame:
        key = "heldout" if selector.is_heldout(int(record["frame_id"])) else "train"
        groups[key].append(record)
    payload: dict[str, Any] = {
        **selector.describe(),
        "pose_source": "final_graph_pose_without_test_time_optimization",
        "image_metric_note": (
            "Same renderer and PSNR/SSIM/LPIPS code as final_all_frames; "
            "held-out frames never entered photometric optimization or "
            "Gaussian creation."
        ),
    }
    masked = any("masked_psnr" in record for record in per_frame)
    if masked:
        payload["masked_metric_protocol"] = MASKED_METRIC_PROTOCOL
    for name, records in groups.items():
        payload[name] = {
            "count": len(records),
            "frame_ids": [int(record["frame_id"]) for record in records],
            "mean_psnr": _mean([record.get("psnr") for record in records]),
            "mean_ssim": _mean([record.get("ssim") for record in records]),
            "mean_lpips": _mean([record.get("lpips") for record in records]),
        }
        if masked:
            payload[name].update(
                {
                    "mean_masked_psnr": _mean(
                        [record.get("masked_psnr") for record in records]
                    ),
                    "mean_masked_ssim": _mean(
                        [record.get("masked_ssim") for record in records]
                    ),
                    "mean_masked_lpips": _mean(
                        [record.get("masked_lpips") for record in records]
                    ),
                    "mean_invalid_pixel_ratio": _mean(
                        [record.get("invalid_pixel_ratio") for record in records]
                    ),
                }
            )
    return payload


# ---------------------------------------------------------------------------
# Valid-pixel image metrics for ``Dataset.invalid_mask`` (camera-attached
# occluders).  The unmasked metrics keep their meaning; these are reported
# under separate ``masked_*`` keys.
# ---------------------------------------------------------------------------

MASKED_METRIC_PROTOCOL = (
    "invalid_region_excluded: psnr=mse over valid pixels; "
    "ssim=gaussian11(sigma1.5) ssim map averaged over valid window centres; "
    "lpips=render and target zeroed at invalid pixels"
)


def _valid_hw(valid: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    mask = torch.as_tensor(valid).to(device=reference.device)
    while mask.ndim > 2:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError("valid mask must reduce to HxW")
    if tuple(mask.shape) != tuple(reference.shape[-2:]):
        mask = (
            F.interpolate(
                mask.float().view(1, 1, *mask.shape),
                size=tuple(int(value) for value in reference.shape[-2:]),
                mode="nearest",
            )[0, 0]
            >= 0.5
        )
    return mask.bool()


def masked_psnr(
    render: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> float | None:
    """PSNR of ``CxHxW`` images in [0, 1] over valid pixels only."""

    mask = _valid_hw(valid, target)
    count = int(mask.sum().item())
    if count == 0:
        return None
    squared = (render.float() - target.float()).square()
    mse = (squared * mask.to(squared)).sum() / (float(squared.shape[0]) * count)
    return float((-10.0 * torch.log10(mse.clamp_min(1.0e-12))).item())


def _gaussian_window(size: int, sigma: float, *, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2.0
    kernel = torch.exp(-(coords.square()) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def masked_ssim(
    render: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    *,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> float | None:
    """SSIM averaged over valid window centres.

    Uses the separable 11x11 Gaussian window (sigma 1.5) without padding, the
    same statistics as ``pytorch_msssim.ssim``; with an all-valid mask the
    result equals the unmasked mean SSIM.
    """

    mask = _valid_hw(valid, target)
    x = render.float().unsqueeze(0)
    y = target.float().unsqueeze(0)
    channels = int(x.shape[1])
    height, width = int(x.shape[-2]), int(x.shape[-1])
    if height < window_size or width < window_size:
        return None
    kernel = _gaussian_window(window_size, sigma, device=x.device, dtype=x.dtype)
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)

    def blur(value: torch.Tensor) -> torch.Tensor:
        value = F.conv2d(value, horizontal, groups=channels)
        return F.conv2d(value, vertical, groups=channels)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x, mu_y = blur(x), blur(y)
    sigma_x = blur(x * x) - mu_x.square()
    sigma_y = blur(y * y) - mu_y.square()
    sigma_xy = blur(x * y) - mu_x * mu_y
    cs_map = (2.0 * sigma_xy + c2) / (sigma_x + sigma_y + c2)
    ssim_map = ((2.0 * mu_x * mu_y + c1) / (mu_x.square() + mu_y.square() + c1)) * cs_map
    radius = window_size // 2
    centre = mask[radius : height - radius, radius : width - radius]
    count = int(centre.sum().item())
    if count == 0:
        return None
    value = (ssim_map.mean(dim=1)[0] * centre.to(ssim_map)).sum() / float(count)
    result = float(value.item())
    return result if math.isfinite(result) else None


def zero_invalid_pixels(image: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """``CxHxW`` image with invalid pixels set to zero (LPIPS protocol)."""

    mask = _valid_hw(valid, image)
    return image * mask.to(image).unsqueeze(0)
