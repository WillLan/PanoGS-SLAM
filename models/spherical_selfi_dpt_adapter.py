"""Spherical Selfi DPT-style adapter for Stage 1B."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from geometry.spherical_erp import DEFAULT_ERP_HEIGHT, DEFAULT_ERP_WIDTH
from .panovggt_feature_wrapper import normalize_stage_feature


@dataclass(frozen=True)
class LoadedSphericalSelfiAdapter:
    """A frozen adapter together with verified checkpoint provenance."""

    module: "SphericalSelfiDPTAdapter"
    checkpoint_path: str
    sha256: str
    metadata: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _num_groups(channels: int) -> int:
    groups = min(8, int(channels))
    while int(channels) % groups != 0 and groups > 1:
        groups -= 1
    return groups


def _normalize_size_list(
    value: list[tuple[int, int] | list[int] | None] | tuple[tuple[int, int] | list[int] | None, ...] | None,
    *,
    expected_len: int,
    name: str,
) -> list[tuple[int, int] | None]:
    if value is None:
        return [None] * expected_len
    if len(value) != expected_len:
        raise ValueError(f"{name} must contain {expected_len} entries when provided.")
    normalized: list[tuple[int, int] | None] = []
    for item in value:
        if item is None:
            normalized.append(None)
            continue
        if len(item) != 2:
            raise ValueError(f"{name} entries must be (height, width), got {item!r}.")
        height, width = int(item[0]), int(item[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"{name} entries must be positive, got {(height, width)!r}.")
        normalized.append((height, width))
    return normalized


def _normalize_optional_size(value: tuple[int, int] | list[int] | None, *, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"{name} must be (height, width), got {value!r}.")
    height, width = int(value[0]), int(value[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"{name} must be positive, got {(height, width)!r}.")
    return height, width


class _ERPConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        use_circular_padding: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.use_circular_padding = bool(use_circular_padding)
        padding = 0 if self.kernel_size > 1 and self.use_circular_padding else self.kernel_size // 2
        self.conv = nn.Conv2d(int(in_channels), int(out_channels), kernel_size=self.kernel_size, padding=padding)
        groups = _num_groups(int(out_channels))
        self.norm = nn.GroupNorm(groups, int(out_channels))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size > 1 and self.use_circular_padding:
            pad = self.kernel_size // 2
            x = F.pad(x, (pad, pad, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, pad, pad), mode="replicate")
        return self.act(self.norm(self.conv(x)))


class _FusionBlock(nn.Module):
    def __init__(self, channels: int, *, use_circular_padding: bool) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _ERPConvNormAct(channels, channels, use_circular_padding=use_circular_padding),
            _ERPConvNormAct(channels, channels, use_circular_padding=use_circular_padding),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


CROSS_VIEW_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    # DPT level whose fused map is refined: 2 = the 36x72 token grid (fused
    # decoder.24 + decoder.34 features for the default hooks).
    "level": 2,
    "dim": 256,
    "layers": 2,
    "heads": 4,
    "mlp_ratio": 2.0,
}


def cross_view_config(value: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validated cross-view settings, or ``None`` when disabled."""

    merged = {**CROSS_VIEW_DEFAULTS, **dict(value or {})}
    unknown = sorted(set(merged) - set(CROSS_VIEW_DEFAULTS))
    if unknown:
        raise ValueError(f"Unsupported adapter.cross_view keys: {unknown}")
    if not bool(merged["enabled"]):
        return None
    merged["level"] = int(merged["level"])
    merged["dim"] = int(merged["dim"])
    merged["layers"] = int(merged["layers"])
    merged["heads"] = int(merged["heads"])
    merged["mlp_ratio"] = float(merged["mlp_ratio"])
    if merged["level"] not in {0, 1, 2}:
        raise ValueError("adapter.cross_view.level must be 0, 1 or 2.")
    if merged["layers"] <= 0 or merged["heads"] <= 0:
        raise ValueError("adapter.cross_view.layers and heads must be positive.")
    if merged["dim"] % (4 * merged["heads"]) != 0:
        raise ValueError("adapter.cross_view.dim must be divisible by 4 * heads (2D RoPE).")
    return merged


def erp_rope_tables(
    height: int,
    width: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cos, sin)`` of a 2D RoPE on the ERP token grid, each ``HW x head_dim``.

    Half of the rotary pairs rotate with longitude at integer frequencies
    1..n, so the encoding is exactly periodic across the ERP seam; the other
    half rotate with latitude in radians.
    """

    pairs = int(head_dim) // 4
    frequency = torch.arange(1, pairs + 1, device=device, dtype=torch.float32)
    lon = ((torch.arange(width, device=device, dtype=torch.float32) + 0.5) / float(width) * 2.0 - 1.0) * math.pi
    lat = ((torch.arange(height, device=device, dtype=torch.float32) + 0.5) / float(height) - 0.5) * math.pi
    lon_angle = (lon[None, :, None] * frequency).expand(height, width, pairs)
    lat_angle = (lat[:, None, None] * frequency).expand(height, width, pairs)
    angle = torch.cat([lon_angle, lat_angle], dim=-1).reshape(height * width, 2 * pairs)
    angle = torch.cat([angle, angle], dim=-1)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def _apply_rope(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = int(value.shape[-1]) // 2
    rotated = torch.cat([-value[..., half:], value[..., :half]], dim=-1)
    return value * cos + rotated * sin


class _CrossViewBlock(nn.Module):
    """Pre-norm global attention over the tokens of all views of a window."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads = int(heads)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = max(1, int(round(dim * float(mlp_ratio))))
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, tokens: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, count, dim = (int(value) for value in tokens.shape)
        head_dim = dim // self.heads
        qkv = self.qkv(self.norm1(tokens)).view(batch, count, 3, self.heads, head_dim).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        query = _apply_rope(query, cos.to(query.dtype), sin.to(query.dtype))
        key = _apply_rope(key, cos.to(key.dtype), sin.to(key.dtype))
        attended = F.scaled_dot_product_attention(query, key, value)
        tokens = tokens + self.proj(attended.transpose(1, 2).reshape(batch, count, dim))
        return tokens + self.mlp(self.norm2(tokens))


class SphericalCrossViewTransformer(nn.Module):
    """Light cross-view attention on one DPT level (RoMa-style matching decoder).

    The residual output projection is zero-initialized, so a freshly built
    module is the identity and the adapter starts from the plain DPT output.
    """

    def __init__(self, channels: int, *, dim: int, layers: int, heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.heads = int(heads)
        self.dim = int(dim)
        self.input_proj = nn.Linear(int(channels), self.dim)
        self.blocks = nn.ModuleList([_CrossViewBlock(self.dim, self.heads, mlp_ratio) for _ in range(int(layers))])
        self.output_norm = nn.LayerNorm(self.dim)
        self.output_proj = nn.Linear(self.dim, int(channels))
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, feature: torch.Tensor, *, batch: int, views: int) -> torch.Tensor:
        flat, channels, height, width = int(feature.shape[0]), *(int(value) for value in feature.shape[1:])
        if flat != int(batch) * int(views):
            raise ValueError("Cross-view features must hold every view of each window.")
        tokens = feature.view(batch, views, channels, height * width).permute(0, 1, 3, 2)
        tokens = self.input_proj(tokens.reshape(batch, views * height * width, channels))
        cos, sin = erp_rope_tables(
            height, width, self.dim // self.heads, device=feature.device, dtype=tokens.dtype
        )
        cos, sin = cos.repeat(views, 1), sin.repeat(views, 1)
        for block in self.blocks:
            tokens = block(tokens, cos, sin)
        delta = self.output_proj(self.output_norm(tokens))
        delta = delta.view(batch, views, height * width, channels).permute(0, 1, 3, 2)
        return feature + delta.reshape(flat, channels, height, width).to(feature.dtype)


@dataclass
class AdapterOutput:
    """Adapter outputs for ``forward(..., return_aux=True)`` (all ``B x V x C x H x W``)."""

    descriptors: torch.Tensor
    hidden: torch.Tensor
    confidence_logits: torch.Tensor | None


class SphericalSelfiDPTAdapter(nn.Module):
    """Fuse 4-stage PanoVGGT features into full-resolution ERP descriptors."""

    def __init__(
        self,
        in_channels: list[int] | tuple[int, ...],
        *,
        hidden_dim: int = 128,
        out_dim: int = 24,
        image_height: int = DEFAULT_ERP_HEIGHT,
        image_width: int = DEFAULT_ERP_WIDTH,
        use_circular_padding: bool = True,
        norm_output: bool = True,
        token_hw: list[tuple[int, int] | None] | tuple[tuple[int, int] | None, ...] | None = None,
        reassemble_sizes: list[tuple[int, int] | list[int] | None] | tuple[tuple[int, int] | list[int] | None, ...] | None = None,
        fusion_output_size: tuple[int, int] | list[int] | None = None,
        cross_view: dict[str, Any] | None = None,
        confidence_head: bool = False,
    ) -> None:
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError(f"SphericalSelfiDPTAdapter requires 4 input stages, got {len(in_channels)}.")
        if int(out_dim) <= 0:
            raise ValueError("out_dim must be positive.")
        if int(image_height) <= 0 or int(image_width) <= 0:
            raise ValueError("image_height and image_width must be positive.")
        self.in_channels = [int(value) for value in in_channels]
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.use_circular_padding = bool(use_circular_padding)
        self.norm_output = bool(norm_output)
        self.token_hw = list(token_hw) if token_hw is not None else [None] * 4
        if len(self.token_hw) != 4:
            raise ValueError("token_hw must contain 4 entries when provided.")
        self.reassemble_sizes = _normalize_size_list(
            reassemble_sizes,
            expected_len=4,
            name="reassemble_sizes",
        )
        self.fusion_output_size = _normalize_optional_size(fusion_output_size, name="fusion_output_size")

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, self.hidden_dim, kernel_size=1),
                    nn.GroupNorm(_num_groups(self.hidden_dim), self.hidden_dim),
                    nn.GELU(),
                )
                for channels in self.in_channels
            ]
        )
        self.fusion_blocks = nn.ModuleList(
            [_FusionBlock(self.hidden_dim, use_circular_padding=self.use_circular_padding) for _ in range(4)]
        )
        self.output_refine = _FusionBlock(self.hidden_dim, use_circular_padding=self.use_circular_padding)
        self.output_proj = nn.Conv2d(self.hidden_dim, self.out_dim, kernel_size=1)
        # Config-gated additions (default off: the module and its state_dict
        # are exactly the original DPT adapter).
        self.cross_view_config = cross_view_config(cross_view)
        self.cross_view = (
            None
            if self.cross_view_config is None
            else SphericalCrossViewTransformer(
                self.hidden_dim,
                dim=self.cross_view_config["dim"],
                layers=self.cross_view_config["layers"],
                heads=self.cross_view_config["heads"],
                mlp_ratio=self.cross_view_config["mlp_ratio"],
            )
        )
        self.confidence_head = bool(confidence_head)
        self.confidence_proj = nn.Conv2d(self.hidden_dim, 1, kernel_size=1) if self.confidence_head else None

    def adapter_config(self) -> dict[str, Any]:
        """Constructor settings stored in checkpoints."""

        return {
            "in_channels": self.in_channels,
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "image_height": self.image_height,
            "image_width": self.image_width,
            "use_circular_padding": self.use_circular_padding,
            "norm_output": self.norm_output,
            "reassemble_sizes": self.reassemble_sizes,
            "fusion_output_size": self.fusion_output_size,
            "cross_view": None if self.cross_view_config is None else dict(self.cross_view_config),
            "confidence_head": self.confidence_head,
        }

    def _infer_batch_views(self, stage_features: list[Any], batch_size: int | None, num_views: int | None) -> tuple[int, int]:
        first_tensor = None
        for value in stage_features:
            if torch.is_tensor(value):
                first_tensor = value
                break
            if isinstance(value, (list, tuple)):
                tensors = [item for item in value if torch.is_tensor(item)]
                if tensors:
                    first_tensor = tensors[-1]
                    break
            if isinstance(value, dict):
                tensors = [item for item in value.values() if torch.is_tensor(item)]
                if tensors:
                    first_tensor = tensors[-1]
                    break
        if first_tensor is None:
            raise ValueError("Could not infer batch/view dimensions because no tensor feature was provided.")
        if first_tensor.ndim == 5:
            return int(first_tensor.shape[0]), int(first_tensor.shape[1])
        if first_tensor.ndim == 4 and int(first_tensor.shape[-1]) == self.in_channels[0]:
            return int(first_tensor.shape[0]), int(first_tensor.shape[1])
        if first_tensor.ndim == 4 and batch_size is None and num_views is None:
            return 1, int(first_tensor.shape[0])
        if batch_size is None or num_views is None:
            raise ValueError("batch_size and num_views are required for flattened B*V features or B*V tokens.")
        if int(batch_size) * int(num_views) != int(first_tensor.shape[0]):
            raise ValueError(
                f"batch_size*num_views={int(batch_size) * int(num_views)} does not match feature leading dimension "
                f"{int(first_tensor.shape[0])}."
            )
        return int(batch_size), int(num_views)

    def _normalize_inputs(
        self,
        stage_features: list[Any] | tuple[Any, ...],
        *,
        batch_size: int | None,
        num_views: int | None,
    ) -> list[torch.Tensor]:
        if len(stage_features) != 4:
            raise ValueError(f"Expected 4 stage features, got {len(stage_features)}.")
        b, v = self._infer_batch_views(list(stage_features), batch_size, num_views)
        normalized = [
            normalize_stage_feature(
                feature,
                batch_size=b,
                num_views=v,
                image_hw=(self.image_height, self.image_width),
                token_hw=self.token_hw[idx],
            )
            for idx, feature in enumerate(stage_features)
        ]
        for idx, (feature, channels) in enumerate(zip(normalized, self.in_channels)):
            if int(feature.shape[2]) != int(channels):
                raise ValueError(
                    f"Stage {idx} expected {channels} channels, got {int(feature.shape[2])} "
                    f"from shape {tuple(feature.shape)}."
                )
        return normalized

    @staticmethod
    def _flatten_bv(feature: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        b, v, c, h, w = (int(dim) for dim in feature.shape)
        return feature.reshape(b * v, c, h, w), (b, v)

    @staticmethod
    def _restore_bv(feature: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        b, v = shape
        return feature.view(b, v, int(feature.shape[1]), int(feature.shape[2]), int(feature.shape[3]))

    def _project(self, level: int, feature: torch.Tensor) -> torch.Tensor:
        value = self.projections[level](feature)
        target_size = self.reassemble_sizes[level]
        if target_size is not None and tuple(value.shape[-2:]) != target_size:
            value = F.interpolate(value, size=target_size, mode="bilinear", align_corners=False)
        return value

    def _fuse(self, fused: torch.Tensor, projected: torch.Tensor, level: int) -> torch.Tensor:
        fused = F.interpolate(fused, size=projected.shape[-2:], mode="bilinear", align_corners=False)
        return self.fusion_blocks[level](fused + projected)

    def _finish(self, fused: torch.Tensor, *, aux: bool) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        refine_size = self.fusion_output_size or (self.image_height, self.image_width)
        if tuple(fused.shape[-2:]) != refine_size:
            fused = F.interpolate(fused, size=refine_size, mode="bilinear", align_corners=False)
        fused = self.output_refine(fused)
        if tuple(fused.shape[-2:]) != (self.image_height, self.image_width):
            fused = F.interpolate(
                fused,
                size=(self.image_height, self.image_width),
                mode="bilinear",
                align_corners=False,
            )
        dense = self.output_proj(fused)
        if self.norm_output:
            dense = F.normalize(dense, dim=1, eps=1.0e-6)
        if not aux:
            return dense, None, None
        confidence = None if self.confidence_proj is None else self.confidence_proj(fused)
        return dense, fused, confidence

    def _forward_flat(self, features: list[torch.Tensor]) -> torch.Tensor:
        """Run the adapter for an already flattened B*V feature batch."""

        projected = [self._project(level, feature) for level, feature in enumerate(features)]
        fused = self.fusion_blocks[-1](projected[-1])
        for idx in range(2, -1, -1):
            fused = self._fuse(fused, projected[idx], idx)
        return self._finish(fused, aux=False)[0]

    def forward(
        self,
        stage_features: list[Any] | tuple[Any, ...],
        *,
        batch_size: int | None = None,
        num_views: int | None = None,
        flat_batch_chunk_size: int | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | AdapterOutput:
        """Return dense spherical features with shape ``B x V x out_dim x H x W``.

        With ``return_aux=True`` an :class:`AdapterOutput` also carries the
        full-resolution hidden map (the input of ``output_proj``) and, when
        ``confidence_head`` is enabled, the per-pixel covisibility logits.
        """

        normalized = self._normalize_inputs(stage_features, batch_size=batch_size, num_views=num_views)
        flattened = [self._flatten_bv(feature)[0] for feature in normalized]
        restore_shape = (int(normalized[0].shape[0]), int(normalized[0].shape[1]))
        flat_count = int(flattened[0].shape[0])
        chunk_size = flat_count if flat_batch_chunk_size is None else int(flat_batch_chunk_size)
        if chunk_size <= 0:
            chunk_size = flat_count
        if self.cross_view is None and not return_aux:
            chunks = [
                self._forward_flat([feature[start : start + chunk_size] for feature in flattened])
                for start in range(0, flat_count, chunk_size)
            ]
            return self._restore_bv(torch.cat(chunks, dim=0), restore_shape)

        # Coarse levels run on all views at once (cheap token-grid maps); the
        # cross-view block needs every view of a window.  Full-resolution
        # levels keep the per-chunk memory bound.
        start_level = 3 if self.cross_view_config is None else int(self.cross_view_config["level"])
        fused = self.fusion_blocks[-1](self._project(3, flattened[3]))
        for idx in range(2, start_level - 1, -1):
            fused = self._fuse(fused, self._project(idx, flattened[idx]), idx)
        if self.cross_view is not None:
            fused = self.cross_view(fused, batch=restore_shape[0], views=restore_shape[1])
        outputs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
        for start in range(0, flat_count, chunk_size):
            chunk = fused[start : start + chunk_size]
            for idx in range(min(start_level, 3) - 1, -1, -1):
                chunk = self._fuse(chunk, self._project(idx, flattened[idx][start : start + chunk_size]), idx)
            outputs.append(self._finish(chunk, aux=return_aux))
        dense = self._restore_bv(torch.cat([item[0] for item in outputs], dim=0), restore_shape)
        if not return_aux:
            return dense
        hidden = self._restore_bv(torch.cat([item[1] for item in outputs], dim=0), restore_shape)
        confidence = None
        if self.confidence_proj is not None:
            confidence = self._restore_bv(torch.cat([item[2] for item in outputs], dim=0), restore_shape)
        return AdapterOutput(descriptors=dense, hidden=hidden, confidence_logits=confidence)


def load_spherical_selfi_adapter_checkpoint(
    checkpoint: str | Path,
    *,
    device: torch.device | str = "cpu",
    expected_sha256: str | None = None,
    expected_out_dim: int = 24,
    expected_normalized: bool = True,
    expected_image_size: tuple[int, int] | None = None,
    expected_stage_hooks: list[str] | tuple[str, ...] | None = None,
    expected_token_hw: list[list[int] | tuple[int, int] | None] | tuple[list[int] | tuple[int, int] | None, ...] | None = None,
    expected_token_start_idx: list[int | None] | tuple[int | None, ...] | None = None,
    expected_pose_convention: str | None = None,
    expected_depth_convention: str | None = None,
) -> LoadedSphericalSelfiAdapter:
    """Load, validate, and freeze a ``spherical_selfi_adapter_v1`` checkpoint."""

    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Spherical Selfi adapter checkpoint does not exist: {path}")
    digest = _sha256_file(path)
    if expected_sha256 is not None and digest.lower() != str(expected_sha256).lower():
        raise ValueError(
            "Spherical Selfi adapter checkpoint SHA256 mismatch: "
            f"expected {expected_sha256}, got {digest}."
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != "spherical_selfi_adapter_v1":
        actual = payload.get("format") if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"Unsupported Stage 1 adapter checkpoint format: {actual!r}.")
    state = payload.get("adapter")
    config = payload.get("adapter_config")
    if not isinstance(state, dict) or not isinstance(config, dict):
        raise ValueError("Stage 1 adapter checkpoint must contain adapter and adapter_config mappings.")
    required = ("in_channels", "hidden_dim", "out_dim", "image_height", "image_width")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Stage 1 adapter checkpoint is missing config keys: {missing}.")
    if int(config["out_dim"]) != int(expected_out_dim):
        raise ValueError(
            f"Stage 1 adapter descriptor dimension must be {expected_out_dim}, got {config['out_dim']}."
        )
    if bool(config.get("norm_output", True)) != bool(expected_normalized):
        raise ValueError(
            "Stage 1 adapter normalization mismatch: "
            f"expected norm_output={bool(expected_normalized)}, got {config.get('norm_output')!r}."
        )
    image_size = (int(config["image_height"]), int(config["image_width"]))
    if expected_image_size is not None and image_size != tuple(int(value) for value in expected_image_size):
        raise ValueError(
            f"Stage 1 adapter image size mismatch: expected {expected_image_size}, got {image_size}."
        )
    training_config = payload.get("training_config")
    training_panovggt = training_config.get("panovggt", {}) if isinstance(training_config, dict) else {}
    if expected_stage_hooks is not None:
        saved_hooks = training_panovggt.get("stage_hooks")
        if saved_hooks is None or [str(value) for value in saved_hooks] != [str(value) for value in expected_stage_hooks]:
            raise ValueError(
                "Stage 1 adapter hook metadata mismatch: "
                f"expected {list(expected_stage_hooks)!r}, got {saved_hooks!r}."
            )
    if expected_token_hw is not None:
        def normalize_grids(values):
            return [None if value is None else [int(value[0]), int(value[1])] for value in values]

        saved_grids = training_panovggt.get("token_hw")
        if saved_grids is None or normalize_grids(saved_grids) != normalize_grids(expected_token_hw):
            raise ValueError(
                "Stage 1 adapter token-grid metadata mismatch: "
                f"expected {normalize_grids(expected_token_hw)!r}, got {saved_grids!r}."
            )
    if expected_token_start_idx is not None:
        saved_start = training_panovggt.get("token_start_idx")
        normalized_expected_start = [None if value is None else int(value) for value in expected_token_start_idx]
        normalized_saved_start = None if saved_start is None else [None if value is None else int(value) for value in saved_start]
        if normalized_saved_start != normalized_expected_start:
            raise ValueError(
                "Stage 1 adapter token-start metadata mismatch: "
                f"expected {normalized_expected_start!r}, got {saved_start!r}."
            )
    saved_pose = str(training_panovggt.get("pose_convention", "c2w"))
    saved_depth = str(training_panovggt.get("depth_convention", "euclidean_ray_depth"))
    if expected_pose_convention is not None and saved_pose != str(expected_pose_convention):
        raise ValueError(
            f"Stage 1 adapter pose convention mismatch: expected {expected_pose_convention!r}, got {saved_pose!r}."
        )
    if expected_depth_convention is not None and saved_depth != str(expected_depth_convention):
        raise ValueError(
            "Stage 1 adapter depth convention mismatch: "
            f"expected {expected_depth_convention!r}, got {saved_depth!r}."
        )
    adapter = SphericalSelfiDPTAdapter(
        [int(value) for value in config["in_channels"]],
        hidden_dim=int(config["hidden_dim"]),
        out_dim=int(config["out_dim"]),
        image_height=image_size[0],
        image_width=image_size[1],
        use_circular_padding=bool(config.get("use_circular_padding", True)),
        norm_output=bool(config.get("norm_output", True)),
        reassemble_sizes=config.get("reassemble_sizes"),
        fusion_output_size=config.get("fusion_output_size"),
        cross_view=config.get("cross_view"),
        confidence_head=bool(config.get("confidence_head", False)),
    )
    adapter.load_state_dict(state, strict=True)
    adapter.to(device)
    adapter.eval()
    for parameter in adapter.parameters():
        parameter.requires_grad_(False)
    metadata = {
        "format": payload["format"],
        "adapter_config": dict(config),
        "training_config": training_config,
        "stage_hooks": training_panovggt.get("stage_hooks"),
        "token_hw": training_panovggt.get("token_hw"),
        "pose_convention": saved_pose,
        "depth_convention": saved_depth,
        "global_step": int(payload.get("global_step", 0)),
        "metrics": dict(payload.get("metrics", {})),
        "best_val_angular_error": payload.get("best_val_angular_error"),
    }
    return LoadedSphericalSelfiAdapter(
        module=adapter,
        checkpoint_path=str(path),
        sha256=digest,
        metadata=metadata,
    )
