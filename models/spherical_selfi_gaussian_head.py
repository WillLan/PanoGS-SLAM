"""Selfi-style spherical U-Net for dense per-pixel Gaussian prediction."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as gradient_checkpoint

from geometry.spherical_erp import build_erp_ray_grid
from .gaussian_head_feature_branch import (
    BackboneDPTFeatureBranch,
    depth_reliability_inputs,
    reliability_channel_count,
)
from .per_pixel_gaussian_observation import (
    PerPixelGaussianObservation,
    normalize_quaternion,
    real_sh_basis,
)


SH_C0 = 0.28209479177387814


def _num_groups(channels: int) -> int:
    groups = min(8, int(channels))
    while groups > 1 and int(channels) % groups != 0:
        groups -= 1
    return groups


class ERPConv2d(nn.Module):
    """Conv2d with circular longitude and replicated latitude padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv2d(
            int(in_channels),
            int(out_channels),
            kernel_size=self.kernel_size,
            stride=int(stride),
            padding=0,
            bias=bool(bias),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        pad = self.kernel_size // 2
        if pad > 0:
            value = F.pad(value, (pad, pad, 0, 0), mode="circular")
            value = F.pad(value, (0, 0, pad, pad), mode="replicate")
        return self.conv(value)


def erp_bilinear_resize(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinearly resize BCHW data with periodic horizontal interpolation."""

    if value.ndim != 4:
        raise ValueError("erp_bilinear_resize expects a BCHW tensor.")
    target_height, target_width = int(size[0]), int(size[1])
    if target_height <= 0 or target_width <= 0:
        raise ValueError("ERP resize dimensions must be positive.")
    source_height, source_width = int(value.shape[-2]), int(value.shape[-1])
    if (source_height, source_width) == (target_height, target_width):
        return value
    # Keeping the width unchanged makes this interpolation purely vertical.
    vertical = F.interpolate(
        value,
        size=(target_height, source_width),
        mode="bilinear",
        align_corners=False,
    )
    if source_width == target_width:
        return vertical
    position = (
        (torch.arange(target_width, device=value.device, dtype=torch.float32) + 0.5)
        * (float(source_width) / float(target_width))
        - 0.5
    )
    left_float = torch.floor(position)
    blend = (position - left_float).to(dtype=value.dtype).view(1, 1, 1, target_width)
    left = left_float.long().remainder(source_width)
    right = (left + 1).remainder(source_width)
    return vertical.index_select(-1, left) * (1.0 - blend) + vertical.index_select(-1, right) * blend


class _ERPConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.conv = ERPConv2d(in_channels, out_channels, stride=stride, bias=False)
        self.norm = nn.GroupNorm(_num_groups(out_channels), int(out_channels))
        self.act = nn.GELU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(value)))


class _ERPDoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _ERPConvNormAct(in_channels, out_channels),
            _ERPConvNormAct(out_channels, out_channels),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.block(value)


class _EncoderLevel(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = _ERPConvNormAct(in_channels, out_channels, stride=2)
        self.refine = _ERPDoubleConv(out_channels, out_channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.refine(self.down(value))


class _DecoderLevel(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up_project = _ERPConvNormAct(in_channels, out_channels)
        self.fuse = _ERPDoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, value: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        value = erp_bilinear_resize(value, (int(skip.shape[-2]), int(skip.shape[-1])))
        value = self.up_project(value)
        return self.fuse(torch.cat([value, skip], dim=1))


class SphericalSelfiGaussianHead(nn.Module):
    """Decode dense aligned descriptors and RGB into one Gaussian per ERP pixel."""

    def __init__(
        self,
        *,
        feature_dim: int = 24,
        channels: tuple[int, int, int, int] | list[int] = (32, 64, 128, 256),
        mlp_hidden_dim: int = 64,
        rgb_sh_degree: int = 2,
        density_sh_degree: int = 1,
        depth_residual_ratio: float = 0.25,
        initial_opacity: float = 0.10,
        min_depth: float = 1.0e-4,
        min_scale: float = 1.0e-5,
        max_scale_ratio: float = 0.25,
        latitude_cos_min: float = 1.0e-3,
        log_scale_clamp: float = 5.0,
        render_prune_fraction: float = 0.30,
        gradient_checkpointing: bool = False,
        context_dim: int = 0,
        context_proj_dim: int = 32,
        bearing_input: bool = False,
        feature_source: str = "adapter",
        backbone_dpt: dict[str, Any] | None = None,
        reliability_inputs: list[str] | tuple[str, ...] | None = None,
        color_mode: str = "sh",
        color_residual_range: float = 0.5,
        depth_residual_mode: str = "tanh",
        fusion_logit: bool = False,
        fusion_logit_range: float = 4.0,
        scale_multiplier_range: float | list[float] | tuple[float, float] | None = None,
        scale_floor_pixels: float = 0.0,
        renderer_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if int(feature_dim) <= 0:
            raise ValueError("feature_dim must be positive.")
        if len(channels) != 4 or any(int(value) <= 0 for value in channels):
            raise ValueError("channels must contain four positive values.")
        if int(rgb_sh_degree) not in {0, 1, 2} or int(density_sh_degree) not in {0, 1, 2}:
            raise ValueError("RGB and density SH degrees must be 0, 1, or 2.")
        if not 0.0 < float(depth_residual_ratio) < 1.0:
            raise ValueError("depth_residual_ratio must be in (0, 1).")
        if not 0.0 < float(initial_opacity) < 1.0:
            raise ValueError("initial_opacity must be in (0, 1).")
        self.feature_dim = int(feature_dim)
        self.channels = tuple(int(value) for value in channels)
        self.mlp_hidden_dim = int(mlp_hidden_dim)
        self.rgb_sh_degree = int(rgb_sh_degree)
        self.density_sh_degree = int(density_sh_degree)
        self.rgb_sh_count = (self.rgb_sh_degree + 1) ** 2
        self.density_sh_count = (self.density_sh_degree + 1) ** 2
        self.depth_residual_ratio = float(depth_residual_ratio)
        self.initial_opacity = float(initial_opacity)
        self.min_depth = float(min_depth)
        self.min_scale = float(min_scale)
        self.max_scale_ratio = float(max_scale_ratio)
        self.latitude_cos_min = float(latitude_cos_min)
        self.log_scale_clamp = float(log_scale_clamp)
        self.render_prune_fraction = float(render_prune_fraction)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.renderer_config = renderer_config
        # Config-gated v3 inputs (default off = the original head): the
        # adapter's full-resolution hidden map through a learned 1x1
        # projection (removes the 24-d descriptor bottleneck) and the unit
        # ERP bearing of every pixel.
        self.context_dim = int(context_dim)
        self.context_proj_dim = int(context_proj_dim) if self.context_dim > 0 else 0
        self.bearing_input = bool(bearing_input)
        if self.context_dim < 0 or (self.context_dim > 0 and self.context_proj_dim <= 0):
            raise ValueError("context_dim must be >= 0 and context_proj_dim positive when context is used.")
        self.context_proj = (
            nn.Sequential(
                nn.Conv2d(self.context_dim, self.context_proj_dim, kernel_size=1, bias=False),
                nn.GroupNorm(_num_groups(self.context_proj_dim), self.context_proj_dim),
                nn.GELU(),
            )
            if self.context_dim > 0
            else None
        )

        # Config-gated v5 options.  Every default reproduces the original head:
        # no parameter is added or removed and the forward pass is unchanged.
        self.feature_source = str(feature_source).lower()
        if self.feature_source not in {"adapter", "backbone_dpt"}:
            raise ValueError("feature_source must be adapter|backbone_dpt.")
        if self.feature_source == "backbone_dpt" and self.context_dim > 0:
            raise ValueError("feature_source=backbone_dpt replaces the adapter inputs; set context_dim=0.")
        if self.feature_source == "adapter" and backbone_dpt:
            raise ValueError("backbone_dpt settings need feature_source=backbone_dpt.")
        self.feature_branch = BackboneDPTFeatureBranch(backbone_dpt) if self.feature_source == "backbone_dpt" else None
        self.reliability_inputs = tuple(str(name) for name in (reliability_inputs or ()))
        self.reliability_channels = reliability_channel_count(self.reliability_inputs)
        self.color_mode = str(color_mode).lower()
        if self.color_mode not in {"sh", "pixel_dc_residual"}:
            raise ValueError("color_mode must be sh|pixel_dc_residual.")
        self.color_residual_range = float(color_residual_range)
        if self.color_residual_range <= 0.0:
            raise ValueError("color_residual_range must be positive.")
        self.depth_residual_mode = str(depth_residual_mode).lower()
        if self.depth_residual_mode not in {"tanh", "fixed"}:
            raise ValueError("depth_residual_mode must be tanh|fixed.")
        self.fusion_logit = bool(fusion_logit)
        self.fusion_logit_range = float(fusion_logit_range)
        if self.fusion_logit_range <= 0.0:
            raise ValueError("fusion_logit_range must be positive.")
        # ``r`` -> multiplier in [1/r, r]; ``[low, high]`` -> multiplier in
        # [low, high] with low < 1 < high.  A zero network output is always a
        # multiplier of 1 (the pixel footprint).
        if scale_multiplier_range is None:
            self.scale_multiplier_range = None
        else:
            if isinstance(scale_multiplier_range, (list, tuple)):
                if len(scale_multiplier_range) != 2:
                    raise ValueError("scale_multiplier_range must be a number or a [low, high] pair.")
                low, high = (float(value) for value in scale_multiplier_range)
            else:
                high = float(scale_multiplier_range)
                low = 1.0 / high if high > 0.0 else 0.0
            if not (0.0 < low < 1.0 < high and math.isfinite(high)):
                raise ValueError("scale_multiplier_range needs 0 < low < 1 < high (a number r means [1/r, r]).")
            self.scale_multiplier_range = (low, high)
        self.scale_floor_pixels = float(scale_floor_pixels)
        if self.scale_floor_pixels < 0.0:
            raise ValueError("scale_floor_pixels must be non-negative.")

        c0, c1, c2, c3 = self.channels
        if self.feature_branch is not None:
            feature_channels = self.feature_branch.out_dim
        else:
            feature_channels = self.feature_dim + self.context_proj_dim
        stem_channels = feature_channels + 3 + (3 if self.bearing_input else 0) + self.reliability_channels
        self.stem = _ERPDoubleConv(stem_channels, c0)
        self.encoder = nn.ModuleList(
            [_EncoderLevel(c0, c1), _EncoderLevel(c1, c2), _EncoderLevel(c2, c3)]
        )
        self.decoder = nn.ModuleList(
            [_DecoderLevel(c3, c2, c2), _DecoderLevel(c2, c1, c1), _DecoderLevel(c1, c0, c0)]
        )
        self.quaternion_head = ERPConv2d(c0, 4)
        self.depth_head = ERPConv2d(c0, 1) if self.depth_residual_mode == "tanh" else None
        self.parameter_mlp = nn.Sequential(nn.Conv2d(c0, self.mlp_hidden_dim, kernel_size=1), nn.GELU())
        self.scale_head = nn.Conv2d(self.mlp_hidden_dim, 3, kernel_size=1)
        self.rgb_sh_head = nn.Conv2d(self.mlp_hidden_dim, self.rgb_sh_count * 3, kernel_size=1)
        self.density_sh_head = nn.Conv2d(self.mlp_hidden_dim, self.density_sh_count, kernel_size=1)
        self.fusion_head = nn.Conv2d(self.mlp_hidden_dim, 1, kernel_size=1) if self.fusion_logit else None
        self._initialize_prediction_heads()

    @property
    def raw_output_channels(self) -> int:
        depth_channels = 1 if self.depth_head is not None else 0
        fusion_channels = 1 if self.fusion_head is not None else 0
        return 4 + depth_channels + 3 + self.rgb_sh_count * 3 + self.density_sh_count + fusion_channels

    def head_config(self) -> dict[str, Any]:
        return {
            "feature_dim": self.feature_dim,
            "channels": list(self.channels),
            "mlp_hidden_dim": self.mlp_hidden_dim,
            "rgb_sh_degree": self.rgb_sh_degree,
            "density_sh_degree": self.density_sh_degree,
            "depth_residual_ratio": self.depth_residual_ratio,
            "initial_opacity": self.initial_opacity,
            "min_depth": self.min_depth,
            "min_scale": self.min_scale,
            "max_scale_ratio": self.max_scale_ratio,
            "latitude_cos_min": self.latitude_cos_min,
            "log_scale_clamp": self.log_scale_clamp,
            "render_prune_fraction": self.render_prune_fraction,
            "gradient_checkpointing": self.gradient_checkpointing,
            "context_dim": self.context_dim,
            "context_proj_dim": self.context_proj_dim,
            "bearing_input": self.bearing_input,
            "feature_source": self.feature_source,
            "backbone_dpt": None if self.feature_branch is None else dict(self.feature_branch.config),
            "reliability_inputs": list(self.reliability_inputs),
            "color_mode": self.color_mode,
            "color_residual_range": self.color_residual_range,
            "depth_residual_mode": self.depth_residual_mode,
            "fusion_logit": self.fusion_logit,
            "fusion_logit_range": self.fusion_logit_range,
            "scale_multiplier_range": None if self.scale_multiplier_range is None else list(self.scale_multiplier_range),
            "scale_floor_pixels": self.scale_floor_pixels,
        }

    @property
    def context_kind(self) -> str:
        """What ``context_features`` must carry: none | adapter_hidden | backbone_stages."""

        if self.feature_branch is not None:
            return "backbone_stages"
        return "adapter_hidden" if self.context_dim > 0 else "none"

    def _initialize_prediction_heads(self) -> None:
        with torch.no_grad():
            self.quaternion_head.conv.weight.zero_()
            self.quaternion_head.conv.bias.zero_()
            self.quaternion_head.conv.bias[0] = 1.0
            if self.depth_head is not None:
                self.depth_head.conv.weight.zero_()
                self.depth_head.conv.bias.zero_()
            if self.fusion_head is not None:
                self.fusion_head.weight.zero_()
                self.fusion_head.bias.zero_()
            self.scale_head.weight.zero_()
            self.scale_head.bias.zero_()
            self.rgb_sh_head.weight.zero_()
            self.rgb_sh_head.bias.zero_()
            self.density_sh_head.weight.zero_()
            self.density_sh_head.bias.zero_()
            density_logit = math.log(self.initial_opacity / (1.0 - self.initial_opacity))
            self.density_sh_head.bias[0] = density_logit / 0.28209479177387814

    def _run(self, module: nn.Module, value: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return gradient_checkpoint(module, value, use_reentrant=False)
        return module(value)

    def _run_decoder(self, module: nn.Module, value: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return gradient_checkpoint(module, value, skip, use_reentrant=False)
        return module(value, skip)

    def _decode_flat(self, flat_input: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Decode an independent flattened B*V batch into raw Gaussian fields.

        Returns ``(quaternion, depth, scale, rgb_sh, density_sh, fusion)``; the
        depth / fusion entries are empty ``Nx0xHxW`` tensors when the head has
        no such output (``depth_residual_mode='fixed'`` / ``fusion_logit=False``).
        """

        skips = [self._run(self.stem, flat_input)]
        for level in self.encoder:
            skips.append(self._run(level, skips[-1]))
        decoded = skips[-1]
        for level, skip in zip(self.decoder, reversed(skips[:-1])):
            decoded = self._run_decoder(level, decoded, skip)
        parameters = self.parameter_mlp(decoded)
        empty = decoded[:, :0]
        return (
            self.quaternion_head(decoded),
            empty if self.depth_head is None else self.depth_head(decoded),
            self.scale_head(parameters),
            self.rgb_sh_head(parameters),
            self.density_sh_head(parameters),
            empty if self.fusion_head is None else self.fusion_head(parameters),
        )

    @staticmethod
    def _normalize_depth(depth: torch.Tensor, *, batch: int, views: int) -> torch.Tensor:
        value = depth
        if value.ndim == 5 and int(value.shape[-1]) == 1:
            value = value.permute(0, 1, 4, 2, 3)
        elif value.ndim == 4 and int(value.shape[0]) == batch and int(value.shape[1]) == views:
            value = value.unsqueeze(2)
        if value.ndim != 5 or tuple(value.shape[:3]) != (batch, views, 1):
            raise ValueError(f"initial_depth must normalize to BxSx1xHxW, got {tuple(depth.shape)}.")
        return value

    def forward(
        self,
        adapter_features: torch.Tensor,
        images: torch.Tensor,
        initial_depth: torch.Tensor,
        poses_c2w: torch.Tensor,
        *,
        frame_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        flat_batch_chunk_size: int | None = None,
        context_features: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    ) -> PerPixelGaussianObservation:
        if adapter_features.ndim != 5:
            raise ValueError("adapter_features must have shape BxSxCxHxW.")
        if images.ndim != 5 or int(images.shape[2]) != 3:
            raise ValueError("images must have shape BxSx3xHxW.")
        batch, views, channels, height, width = (int(value) for value in adapter_features.shape)
        if self.feature_branch is None and channels != self.feature_dim:
            raise ValueError(f"Expected feature_dim={self.feature_dim}, got {channels}.")
        if tuple(images.shape) != (batch, views, 3, height, width):
            raise ValueError("images and adapter_features must share B/S/H/W dimensions.")
        if tuple(poses_c2w.shape) != (batch, views, 4, 4):
            raise ValueError(f"poses_c2w must have shape {(batch, views, 4, 4)}.")
        depth = self._normalize_depth(initial_depth, batch=batch, views=views).to(
            device=adapter_features.device,
            dtype=adapter_features.dtype,
        )
        if tuple(depth.shape[-2:]) != (height, width):
            depth = erp_bilinear_resize(
                depth.reshape(batch * views, 1, *depth.shape[-2:]),
                (height, width),
            ).reshape(batch, views, 1, height, width)
        images = images.to(device=adapter_features.device, dtype=adapter_features.dtype).clamp(0.0, 1.0)
        features = torch.nan_to_num(adapter_features, nan=0.0, posinf=0.0, neginf=0.0)
        if self.feature_branch is not None:
            # The head's own DPT branch on the frozen backbone stages replaces
            # the matching adapter's descriptors and hidden map; the fused map
            # is resized explicitly to the head's working size.
            if not isinstance(context_features, (list, tuple)):
                raise ValueError(
                    "feature_source=backbone_dpt needs context_features = the four backbone stage maps."
                )
            branch = self.feature_branch(
                [stage.to(device=features.device) for stage in context_features]
            ).to(dtype=features.dtype)
            branch = erp_bilinear_resize(
                branch.reshape(batch * views, int(branch.shape[2]), *branch.shape[-2:]), (height, width)
            )
            inputs = [branch, images.reshape(batch * views, 3, height, width)]
        else:
            inputs = [
                features.reshape(batch * views, channels, height, width),
                images.reshape(batch * views, 3, height, width),
            ]
        if self.feature_branch is None and self.context_proj is not None:
            if context_features is None:
                raise ValueError("This head was built with context_dim > 0 and needs context_features.")
            if tuple(context_features.shape) != (batch, views, self.context_dim, height, width):
                raise ValueError(
                    f"context_features must have shape {(batch, views, self.context_dim, height, width)}, "
                    f"got {tuple(context_features.shape)}."
                )
            context = torch.nan_to_num(
                context_features.to(device=features.device, dtype=features.dtype), nan=0.0, posinf=0.0, neginf=0.0
            )
            inputs.append(self.context_proj(context.reshape(batch * views, self.context_dim, height, width)))
        elif self.feature_branch is None and context_features is not None:
            raise ValueError("context_features were given but the head has context_dim=0.")
        if self.bearing_input:
            bearing = build_erp_ray_grid(height, width, device=features.device, dtype=features.dtype)
            inputs.append(bearing.permute(2, 0, 1).unsqueeze(0).expand(batch * views, -1, -1, -1))
        if self.reliability_channels > 0:
            reliability = depth_reliability_inputs(
                self.reliability_inputs,
                depth,
                poses_c2w.to(device=features.device),
                torch.isfinite(depth) & (depth > self.min_depth),
            )
            inputs.append(
                reliability.to(dtype=features.dtype).reshape(batch * views, self.reliability_channels, height, width)
            )
        flat_input = torch.cat(inputs, dim=1)
        flat_count = int(flat_input.shape[0])
        chunk_size = flat_count if flat_batch_chunk_size is None else int(flat_batch_chunk_size)
        if chunk_size <= 0:
            chunk_size = flat_count
        decoded_chunks = [
            self._decode_flat(flat_input[start : start + chunk_size])
            for start in range(0, flat_count, chunk_size)
        ]
        quaternion_raw, depth_raw, log_scale_raw, rgb_sh_raw, density_sh_raw, fusion_raw = (
            torch.cat([chunk[index] for chunk in decoded_chunks], dim=0)
            for index in range(6)
        )
        log_scale = log_scale_raw.reshape(batch, views, 3, height, width)
        if self.scale_multiplier_range is not None:
            # Bounded multiplier of the pixel footprint; raw 0 -> multiplier 1.
            log_low, log_high = (math.log(value) for value in self.scale_multiplier_range)
            offset = math.log(-log_low / log_high)  # logit of the position of log 1 in [log_low, log_high]
            log_scale = log_low + (log_high - log_low) * torch.sigmoid(log_scale + offset)
        rgb_sh = rgb_sh_raw.reshape(batch, views, self.rgb_sh_count, 3, height, width)
        if self.color_mode == "pixel_dc_residual":
            # DC colour = the source pixel plus a bounded, zero-initialised
            # residual, so the head starts from a copy of the image.
            dc_colour = (images - 0.5) + self.color_residual_range * torch.tanh(rgb_sh[:, :, 0])
            rgb_sh = torch.cat([(dc_colour / SH_C0).unsqueeze(2), rgb_sh[:, :, 1:]], dim=2)
        fusion = None
        if self.fusion_head is not None:
            fusion = self.fusion_logit_range * torch.tanh(fusion_raw.reshape(batch, views, 1, height, width))
        density_sh = density_sh_raw.reshape(batch, views, self.density_sh_count, height, width)
        quaternion = normalize_quaternion(
            quaternion_raw.reshape(batch, views, 4, height, width).permute(0, 1, 3, 4, 2)
        ).permute(0, 1, 4, 2, 3)

        safe_initial = torch.where(
            torch.isfinite(depth) & (depth > self.min_depth),
            depth,
            torch.ones_like(depth),
        )
        if self.depth_head is None:
            # Fixed centres: the Gaussian stays on the backbone depth.
            depth_residual = torch.zeros_like(safe_initial)
        else:
            depth_residual = safe_initial * self.depth_residual_ratio * torch.tanh(
                depth_raw.reshape(batch, views, 1, height, width)
            )
        refined_depth = safe_initial + depth_residual
        pose_valid = torch.isfinite(poses_c2w).all(dim=-1).all(dim=-1).view(batch, views, 1, 1, 1)
        finite_valid = torch.isfinite(depth) & (depth > self.min_depth) & pose_valid
        if valid_mask is not None:
            mask = valid_mask
            if mask.ndim == 4:
                mask = mask.unsqueeze(2)
            if mask.ndim != 5 or tuple(mask.shape[:3]) != (batch, views, 1):
                raise ValueError("valid_mask must have shape BxSx1xHxW or BxSxHxW.")
            if tuple(mask.shape[-2:]) != (height, width):
                mask = F.interpolate(
                    mask.float().reshape(batch * views, 1, *mask.shape[-2:]),
                    size=(height, width),
                    mode="nearest",
                ).reshape(batch, views, 1, height, width) > 0.5
            finite_valid = finite_valid & mask.bool().to(device=finite_valid.device)

        ray = build_erp_ray_grid(height, width, device=features.device, dtype=features.dtype)
        ys = torch.arange(height, device=features.device, dtype=features.dtype) + 0.5
        xs = torch.arange(width, device=features.device, dtype=features.dtype) + 0.5
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        uv = torch.stack([xx, yy], dim=-1)
        source_basis = real_sh_basis(self.density_sh_degree, ray)
        density_values = density_sh.permute(0, 1, 3, 4, 2)
        confidence = torch.sigmoid((density_values * source_basis.view(1, 1, height, width, -1)).sum(dim=-1))
        confidence = confidence.unsqueeze(2)
        confidence = torch.where(finite_valid, confidence, torch.zeros_like(confidence))
        if frame_ids is None:
            frame_ids = torch.arange(views, device=features.device, dtype=torch.long).view(1, views).expand(batch, -1)
        else:
            frame_ids = frame_ids.to(device=features.device, dtype=torch.long)

        return PerPixelGaussianObservation(
            initial_depth=safe_initial,
            depth_residual=depth_residual,
            refined_depth=refined_depth,
            poses_c2w=poses_c2w.to(device=features.device, dtype=torch.float32),
            local_quaternion=quaternion,
            log_scale_multiplier=log_scale,
            rgb_sh=rgb_sh,
            density_sh=density_sh,
            confidence=confidence,
            valid_mask=finite_valid,
            source_uv=uv,
            source_ray=ray,
            frame_ids=frame_ids,
            rgb_sh_degree=self.rgb_sh_degree,
            density_sh_degree=self.density_sh_degree,
            min_scale=self.min_scale,
            max_scale_ratio=self.max_scale_ratio,
            latitude_cos_min=self.latitude_cos_min,
            log_scale_clamp=self.log_scale_clamp,
            render_prune_fraction=self.render_prune_fraction,
            config=self.renderer_config,
            fusion_logit=fusion,
            scale_floor_ratio=self.scale_floor_pixels,
        )
