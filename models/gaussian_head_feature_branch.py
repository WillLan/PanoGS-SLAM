"""Inputs of the config-gated v5 Gaussian head that do not come from the matching adapter.

``BackboneDPTFeatureBranch`` is a small trainable DPT fusion of the four frozen
backbone stages.  It belongs to the Gaussian head (its weights are saved with
the head), so the appearance path no longer depends on the 24-d matching
descriptors or on the adapter's hidden map, which are trained for matching.

``depth_reliability_inputs`` builds per-pixel geometric reliability cues from
the depth and poses the head already receives (no extra backbone output):
the per-view normalised log depth and the multi-view depth consistency.

All sizes are inferred from the tensors.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from geometry.spherical_erp import build_erp_ray_grid, sample_erp_with_wrap, unit_ray_to_erp_pixel

RELIABILITY_CHANNELS: dict[str, int] = {"log_depth": 2, "depth_consistency": 1}
BACKBONE_DPT_DEFAULTS: dict[str, Any] = {
    "in_channels": [1024, 1024, 1024, 1024],
    "hidden_dim": 96,
    "out_dim": 48,
    # Size of each fused level relative to its own stage grid (fine to coarse).
    "level_scales": [4.0, 2.0, 1.0, 0.5],
}


def _num_groups(channels: int) -> int:
    groups = min(8, int(channels))
    while groups > 1 and int(channels) % groups != 0:
        groups -= 1
    return groups


class _ERPConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(int(in_channels), int(out_channels), kernel_size=3, padding=0, bias=False)
        self.norm = nn.GroupNorm(_num_groups(out_channels), int(out_channels))
        self.act = nn.GELU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = F.pad(value, (1, 1, 0, 0), mode="circular")
        value = F.pad(value, (0, 0, 1, 1), mode="replicate")
        return self.act(self.norm(self.conv(value)))


class _FusionBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(_ERPConvNormAct(channels, channels), _ERPConvNormAct(channels, channels))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


def backbone_dpt_config(value: dict[str, Any] | None) -> dict[str, Any]:
    """Validated constructor settings of :class:`BackboneDPTFeatureBranch`."""

    config = dict(BACKBONE_DPT_DEFAULTS)
    unknown = set(value or {}) - set(config)
    if unknown:
        raise ValueError(f"Unknown head.backbone_dpt keys: {sorted(unknown)}.")
    config.update(dict(value or {}))
    config["in_channels"] = [int(v) for v in config["in_channels"]]
    config["level_scales"] = [float(v) for v in config["level_scales"]]
    config["hidden_dim"] = int(config["hidden_dim"])
    config["out_dim"] = int(config["out_dim"])
    if len(config["in_channels"]) != 4 or any(v <= 0 for v in config["in_channels"]):
        raise ValueError("head.backbone_dpt.in_channels must contain four positive values.")
    if len(config["level_scales"]) != 4 or any(not math.isfinite(v) or v <= 0.0 for v in config["level_scales"]):
        raise ValueError("head.backbone_dpt.level_scales must contain four positive finite values.")
    if config["hidden_dim"] <= 0 or config["out_dim"] <= 0:
        raise ValueError("head.backbone_dpt hidden_dim and out_dim must be positive.")
    return config


class BackboneDPTFeatureBranch(nn.Module):
    """Fuse four ``BxSxCxhxw`` backbone stage maps into one ``BxSxout_dimxHfxWf`` map.

    The output grid is ``level_scales[0]`` times the first stage grid; the head
    resizes it explicitly to its own working size.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.config = backbone_dpt_config(config)
        hidden = self.config["hidden_dim"]
        self.out_dim = self.config["out_dim"]
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, hidden, kernel_size=1),
                    nn.GroupNorm(_num_groups(hidden), hidden),
                    nn.GELU(),
                )
                for channels in self.config["in_channels"]
            ]
        )
        self.fusion_blocks = nn.ModuleList([_FusionBlock(hidden) for _ in range(4)])
        self.output = _ERPConvNormAct(hidden, self.out_dim)

    def _level(self, index: int, feature: torch.Tensor) -> torch.Tensor:
        value = self.projections[index](feature)
        scale = self.config["level_scales"][index]
        size = (max(1, int(round(feature.shape[-2] * scale))), max(1, int(round(feature.shape[-1] * scale))))
        if tuple(value.shape[-2:]) != size:
            value = F.interpolate(value, size=size, mode="bilinear", align_corners=False)
        return value

    def forward(self, stage_features: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(stage_features) != 4:
            raise ValueError(f"The backbone DPT branch needs four stage maps, got {len(stage_features)}.")
        first = stage_features[0]
        if first.ndim != 5:
            raise ValueError("Backbone stage features must have shape BxSxCxhxw.")
        batch, views = int(first.shape[0]), int(first.shape[1])
        dtype = self.output.conv.weight.dtype
        flat = []
        for index, feature in enumerate(stage_features):
            if feature.ndim != 5 or tuple(feature.shape[:2]) != (batch, views):
                raise ValueError("All backbone stage features must share B and S.")
            if int(feature.shape[2]) != self.config["in_channels"][index]:
                raise ValueError(
                    f"Backbone stage {index} has {int(feature.shape[2])} channels, "
                    f"expected {self.config['in_channels'][index]}."
                )
            value = torch.nan_to_num(feature.to(dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0)
            flat.append(value.reshape(batch * views, *value.shape[2:]))
        fused = self.fusion_blocks[3](self._level(3, flat[3]))
        for index in (2, 1, 0):
            level = self._level(index, flat[index])
            fused = F.interpolate(fused, size=level.shape[-2:], mode="bilinear", align_corners=False)
            fused = self.fusion_blocks[index](fused + level)
        out = self.output(fused)
        return out.reshape(batch, views, self.out_dim, *out.shape[-2:])


def reliability_channel_count(names: Sequence[str] | None) -> int:
    count = 0
    for name in names or ():
        if name not in RELIABILITY_CHANNELS:
            raise ValueError(f"Unknown head.reliability_inputs entry {name!r} ({sorted(RELIABILITY_CHANNELS)}).")
        count += RELIABILITY_CHANNELS[name]
    return count


@torch.no_grad()
def depth_reliability_inputs(
    names: Sequence[str],
    depth: torch.Tensor,
    poses_c2w: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Geometric reliability cues ``BxSxKxHxW`` from depth ``BxSx1xHxW`` and c2w poses.

    ``log_depth`` (2 channels): ``log(depth / median of the view)`` clamped to
    ``[-4, 4]`` and divided by 4, and the validity flag.
    ``depth_consistency`` (1 channel): each pixel's point is projected into
    every other view of the window; the channel is the smallest relative
    difference between that view's depth at the projection and the point's
    range there, clamped to ``[0, 1]`` (``1`` when no other view supports it).
    """

    batch, views, _, height, width = (int(v) for v in depth.shape)
    work = depth.float()
    ok = valid.bool() & torch.isfinite(work) & (work > 0.0)
    channels: list[torch.Tensor] = []
    for name in names:
        if name == "log_depth":
            safe = torch.where(ok, work, torch.ones_like(work))
            flat = torch.where(ok, work, torch.full_like(work, float("nan"))).reshape(batch, views, -1)
            median = torch.nanmedian(flat, dim=-1).values
            median = torch.where(torch.isfinite(median) & (median > 0.0), median, torch.ones_like(median))
            log_depth = (torch.log(safe) - torch.log(median).view(batch, views, 1, 1, 1)).clamp(-4.0, 4.0) / 4.0
            channels.append(torch.where(ok, log_depth, torch.zeros_like(log_depth)))
            channels.append(ok.to(work.dtype))
        elif name == "depth_consistency":
            best = torch.ones_like(work)
            if views > 1:
                ray = build_erp_ray_grid(height, width, device=work.device, dtype=work.dtype)
                poses = poses_c2w.float()
                camera = work.squeeze(2).unsqueeze(-1) * ray.view(1, 1, height, width, 3)
                world = torch.einsum("bsij,bshwj->bshwi", poses[..., :3, :3], camera)
                world = world + poses[..., :3, 3][:, :, None, None, :]
                w2c = torch.linalg.inv(poses)
                for other in range(views):
                    rotation = w2c[:, other, :3, :3]
                    translation = w2c[:, other, :3, 3]
                    local = torch.einsum("bij,bshwj->bshwi", rotation, world) + translation[:, None, None, None, :]
                    reach = torch.linalg.norm(local, dim=-1).clamp_min(1.0e-6)
                    pixel = unit_ray_to_erp_pixel(local / reach.unsqueeze(-1), height, width)
                    for item in range(batch):
                        maps = torch.cat([work[item, other], ok[item, other].to(work.dtype)], dim=0)
                        sampled = sample_erp_with_wrap(maps, pixel[item].reshape(-1, 2))
                        sampled = sampled.reshape(views, height, width, 2)
                        other_depth, support = sampled[..., 0], sampled[..., 1]
                        relative = (other_depth - reach[item]).abs() / reach[item]
                        relative = torch.where(support > 0.999, relative, torch.ones_like(relative)).clamp(0.0, 1.0)
                        relative[other] = 1.0
                        best[item, :, 0] = torch.minimum(best[item, :, 0], relative)
            channels.append(torch.where(ok, best, torch.ones_like(best)))
        else:
            raise ValueError(f"Unknown head.reliability_inputs entry {name!r}.")
    if not channels:
        return work.new_zeros(batch, views, 0, height, width)
    return torch.cat(channels, dim=2)
