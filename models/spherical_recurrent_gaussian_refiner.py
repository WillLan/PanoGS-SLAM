"""ERP error encoding, rotations and visibility for voxel refinement."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .per_pixel_gaussian_observation import (
    BatchedExplicitPerPixelGaussianSet,
    ExplicitPerPixelGaussianSet,
    normalize_quaternion,
)
from .spherical_selfi_gaussian_head import ERPConv2d

def _groups(channels: int) -> int:
    count = min(8, int(channels))
    while count > 1 and int(channels) % count:
        count -= 1
    return count


def _channel_last_quaternion(value: torch.Tensor) -> torch.Tensor:
    return value.permute(0, 1, 3, 4, 2)


def _channel_first_quaternion(value: torch.Tensor) -> torch.Tensor:
    return value.permute(0, 1, 4, 2, 3)


def quaternion_inverse(value: torch.Tensor) -> torch.Tensor:
    normalized = normalize_quaternion(value)
    out = normalized.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quaternion_log_map(value: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    quaternion = normalize_quaternion(value)
    quaternion = torch.where(quaternion[..., :1] < 0.0, -quaternion, quaternion)
    vector = quaternion[..., 1:]
    norm = vector.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm, quaternion[..., :1].clamp_min(eps))
    scale = torch.where(norm > eps, angle / norm.clamp_min(eps), torch.full_like(norm, 2.0))
    return vector * scale


def quaternion_exp_map(rotation: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    angle = rotation.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(angle > eps, torch.sin(half) / angle.clamp_min(eps), 0.5 - angle.square() / 48.0)
    return normalize_quaternion(torch.cat([torch.cos(half), scale * rotation], dim=-1))


class ERPDepthwiseConv2d(nn.Module):
    def __init__(self, channels: int, *, dilation: int = 1) -> None:
        super().__init__()
        self.dilation = max(1, int(dilation))
        self.conv = nn.Conv2d(
            int(channels),
            int(channels),
            kernel_size=3,
            padding=0,
            dilation=self.dilation,
            groups=int(channels),
            bias=False,
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        pad = self.dilation
        value = F.pad(value, (pad, pad, 0, 0), mode="circular")
        value = F.pad(value, (0, 0, pad, pad), mode="replicate")
        return self.conv(value)


class SphericalContextBlock(nn.Module):
    """Lightweight ERP-aware residual context at full image resolution."""

    def __init__(self, channels: int = 64, *, dilation: int = 1) -> None:
        super().__init__()
        channels = int(channels)
        self.norm1 = nn.GroupNorm(_groups(channels), channels)
        self.depthwise = ERPDepthwiseConv2d(channels, dilation=dilation)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(channels), channels)
        self.output = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.norm1(value))
        hidden = self.pointwise(self.depthwise(hidden))
        hidden = self.output(F.gelu(self.norm2(hidden)))
        return value + hidden


class SphericalConvGRUCell(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 32) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        combined = int(input_dim) + self.hidden_dim
        self.gates = ERPConv2d(combined, 2 * self.hidden_dim, kernel_size=3)
        self.candidate = ERPConv2d(combined, self.hidden_dim, kernel_size=3)

    def forward(self, value: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        reset, update = torch.sigmoid(self.gates(torch.cat([value, hidden], dim=1))).chunk(2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat([value, reset * hidden], dim=1)))
        return (1.0 - update) * hidden + update * candidate


class _ERPWrappedConv(nn.Module):
    """Wrap a pretrained Conv2d with circular/replicated ERP padding."""

    def __init__(self, conv: nn.Conv2d) -> None:
        super().__init__()
        conv.padding = (0, 0)
        self.conv = conv

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv.kernel_size
        dilation_h, dilation_w = self.conv.dilation
        pad_h = ((kernel_h - 1) * dilation_h) // 2
        pad_w = ((kernel_w - 1) * dilation_w) // 2
        if pad_w:
            value = F.pad(value, (pad_w, pad_w, 0, 0), mode="circular")
        if pad_h:
            value = F.pad(value, (0, 0, pad_h, pad_h), mode="replicate")
        return self.conv(value)


class _ERPWrappedMaxPool(nn.Module):
    def __init__(self, pool: nn.MaxPool2d) -> None:
        super().__init__()
        pool.padding = 0
        self.pool = pool

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        kernel = self.pool.kernel_size if isinstance(self.pool.kernel_size, int) else self.pool.kernel_size[0]
        pad = (int(kernel) - 1) // 2
        if pad:
            value = F.pad(value, (pad, pad, 0, 0), mode="circular")
            value = F.pad(value, (0, 0, pad, pad), mode="replicate")
        return self.pool(value)


def _replace_resnet_convs(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            setattr(module, name, _ERPWrappedConv(child))
        else:
            _replace_resnet_convs(child)


class FrozenERPResNet18(nn.Module):
    """Frozen ImageNet ResNet18 feature taps with ERP padding."""

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except ImportError as exc:  # pragma: no cover - real training dependency
            raise RuntimeError("Stage 3 ResNet error features require torchvision.") from exc
        weights = ResNet18_Weights.DEFAULT if bool(pretrained) else None
        backbone = resnet18(weights=weights)
        _replace_resnet_convs(backbone)
        backbone.maxpool = _ERPWrappedMaxPool(backbone.maxpool)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        stem = self.relu(self.bn1(self.conv1(image)))
        level1 = self.layer1(self.maxpool(stem))
        level2 = self.layer2(level1)
        return stem, level1, level2


@dataclass
class EncodedTargetReference:
    image: torch.Tensor
    features: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None


class ReSplatErrorEncoder(nn.Module):
    """Encode detached rendered-vs-target residuals at quarter resolution."""

    def __init__(self, *, use_resnet: bool = True, pretrained_resnet: bool = True) -> None:
        super().__init__()
        self.use_resnet = bool(use_resnet)
        self.backbone = FrozenERPResNet18(pretrained=pretrained_resnet) if self.use_resnet else None
        self.pixel_projection = nn.Sequential(
            nn.Conv2d(48, 256, kernel_size=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.GELU(),
        )
        self.feature_projection = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.GELU(),
        )
        self.bottleneck = nn.Conv2d(256, 32, kernel_size=1)

    @torch.no_grad()
    def encode_reference(self, target: torch.Tensor) -> EncodedTargetReference:
        features = self.backbone(target.float()) if self.backbone is not None else None
        return EncodedTargetReference(image=target.detach(), features=features)

    def forward(self, rendered: torch.Tensor, reference: EncodedTargetReference) -> torch.Tensor:
        render = rendered.detach().float()
        target = reference.image.to(device=render.device, dtype=render.dtype)
        height, width = int(render.shape[-2]), int(render.shape[-1])
        quarter = (max(1, height // 4), max(1, width // 4))
        resize_shape = (quarter[0] * 4, quarter[1] * 4)
        residual = render - target
        if tuple(residual.shape[-2:]) != resize_shape:
            residual = F.interpolate(residual, size=resize_shape, mode="bilinear", align_corners=False)
        pixel = self.pixel_projection(F.pixel_unshuffle(residual, 4))
        if self.backbone is None:
            feature_error = torch.zeros_like(pixel)
        else:
            render_features = self.backbone(render)
            assert reference.features is not None
            resized = [
                F.interpolate(current - base.to(device=current.device), size=quarter, mode="bilinear", align_corners=False)
                for current, base in zip(render_features, reference.features)
            ]
            feature_error = self.feature_projection(torch.cat(resized, dim=1))
        return self.bottleneck(pixel + feature_error)


def scatter_materialized_visibility(
    materialized: ExplicitPerPixelGaussianSet,
    visibility_filter: torch.Tensor,
    *,
    frame_ids: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Scatter target-render visibility back to canonical source pixels."""

    device = materialized.xyz.device
    out = torch.zeros(int(frame_ids.numel()), 1, int(height), int(width), device=device, dtype=torch.bool)
    visible = visibility_filter.to(device=device).bool().reshape(-1)
    if int(visible.numel()) != int(materialized.source_frame_index.numel()):
        raise ValueError("visibility_filter must align with the materialized Gaussian set.")
    if not visible.any():
        return out
    ids = materialized.source_frame_index[visible]
    uv = materialized.source_pixel_uv[visible]
    x = torch.floor(uv[:, 0]).long().remainder(int(width))
    y = torch.floor(uv[:, 1]).long().clamp(0, int(height) - 1)
    for local, frame_id in enumerate(frame_ids.tolist()):
        mask = ids == int(frame_id)
        if mask.any():
            out[local, 0, y[mask], x[mask]] = True
    return out


def scatter_batched_materialized_visibility(
    materialized: BatchedExplicitPerPixelGaussianSet,
    visibility_filter: torch.Tensor,
    *,
    frame_ids: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Scatter ``CxN`` visibility to ``CxSx1xHxW`` source pixels."""

    device = materialized.xyz.device
    camera_count = materialized.num_cameras
    visible = visibility_filter.to(device=device).bool()
    expected = (camera_count, int(materialized.source_frame_index.numel()))
    if tuple(visible.shape) != expected:
        raise ValueError(f"visibility_filter must have shape {expected}.")
    output = torch.zeros(
        camera_count,
        int(frame_ids.numel()),
        1,
        int(height),
        int(width),
        device=device,
        dtype=torch.bool,
    )
    if not visible.any():
        return output
    ids = materialized.source_frame_index
    uv = materialized.source_pixel_uv
    x = torch.floor(uv[:, 0]).long().remainder(int(width))
    y = torch.floor(uv[:, 1]).long().clamp(0, int(height) - 1)
    for camera in range(camera_count):
        camera_visible = visible[camera]
        if not camera_visible.any():
            continue
        for local, frame_id in enumerate(frame_ids.tolist()):
            mask = camera_visible & (ids == int(frame_id))
            if mask.any():
                output[camera, local, 0, y[mask], x[mask]] = True
    return output
