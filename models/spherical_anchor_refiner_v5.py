"""Config-gated v5 voxel-anchor refiner (docs/system_plan_v5_2026-12-08.md, section 6).

Selected by ``VoxelAnchorRefiner.architecture: neighbour_attention``; the
default ``gru_mlp`` keeps :class:`SimplifiedVoxelAnchorRefiner` untouched.

R1 feedback   detached photometric gradients of the input views with respect
              to the anchor *update coordinates* (ray-aligned position, rotation
              vector, log-scale, opacity logit, SH), Adam-normalised over the
              iterations of a window, next to the existing pooled error features.
R2 network    a wider per-anchor recurrent state and attention over the voxel
              neighbourhood (the six face neighbours of the same tier and the
              parent-tier cell), looked up once per window.
R3 update     unit direction x non-negative magnitude x a trust radius relative
              to the voxel size / current scale; appearance before shape.
R4 training   any number of iterations (sampled per window by the trainer) and
              a per-anchor low-visibility update energy for the loss.

The refiner acts on the anchors of one window; the map format is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace
import math
from typing import Any, Callable

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .per_pixel_gaussian_observation import normalize_quaternion, quaternion_multiply
from .spherical_recurrent_gaussian_refiner import (
    EncodedTargetReference,
    ReSplatErrorEncoder,
    quaternion_exp_map,
    quaternion_inverse,
    quaternion_log_map,
)
from .spherical_voxel_anchor_refiner import (
    AnchorErrorPoolOutput,
    BinaryAnchorErrorPooler,
    VoxelAnchorConfig,
    VoxelAnchorObservation,
    VoxelAnchorRefinerOutput,
    VoxelAnchorRenderGroup,
    VoxelAnchorStage3Model,
)

# Update coordinates of one anchor, in this order (37 values).
UPDATE_GROUPS: tuple[tuple[str, int], ...] = (
    ("position", 3),  # voxel units along (tangent 1, tangent 2, ray)
    ("rotation", 3),  # rotation vector, left-multiplied
    ("log_scale", 3),
    ("opacity", 1),  # logit
    ("sh", 27),  # 9 coefficients x RGB
)
UPDATE_DIM = sum(size for _, size in UPDATE_GROUPS)
GRADIENT_FEATURE_DIM = 2 * UPDATE_DIM + len(UPDATE_GROUPS) + 1
NEIGHBOUR_SLOTS = 7  # six face neighbours of the same tier + the parent-tier cell
STATE_DIM = 38

TRUST_DEFAULTS: dict[str, float] = {
    "position_tangent": 0.10,  # voxels per iteration
    "position_radial": 0.25,  # voxels per iteration
    "rotation_deg": 5.0,
    "log_scale": 0.15,
    "sh_dc": 0.15,
    "sh_ac": 0.075,
    "opacity": 1.0,  # logit
}


@dataclass(frozen=True)
class AnchorRefinerV5Config:
    latent_dim: int = 64
    attention_blocks: int = 2
    attention_heads: int = 4
    feedback: str = "error_and_gradient"  # error | gradient | error_and_gradient
    update_schedule: str = "appearance_first"  # appearance_first | joint
    max_iterations: int = 8
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    initial_magnitude: float = 0.1
    trust: dict[str, float] = field(default_factory=lambda: dict(TRUST_DEFAULTS))

    def __post_init__(self) -> None:
        if int(self.latent_dim) <= 0 or int(self.latent_dim) % int(self.attention_heads) != 0:
            raise ValueError("latent_dim must be positive and divisible by attention_heads.")
        if int(self.attention_blocks) < 0:
            raise ValueError("attention_blocks must be >= 0.")
        if self.feedback not in {"error", "gradient", "error_and_gradient"}:
            raise ValueError("feedback must be error|gradient|error_and_gradient.")
        if self.update_schedule not in {"appearance_first", "joint"}:
            raise ValueError("update_schedule must be appearance_first|joint.")
        if int(self.max_iterations) < 1:
            raise ValueError("max_iterations must be >= 1.")
        if not 0.0 < float(self.initial_magnitude) < 1.0:
            raise ValueError("initial_magnitude must be in (0, 1).")
        unknown = set(self.trust) - set(TRUST_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown trust radii: {sorted(unknown)}.")
        if any(float(value) <= 0.0 for value in self.trust.values()):
            raise ValueError("Trust radii must be positive.")

    @property
    def uses_gradient(self) -> bool:
        return self.feedback in {"gradient", "error_and_gradient"}

    @property
    def uses_error(self) -> bool:
        return self.feedback in {"error", "error_and_gradient"}

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "AnchorRefinerV5Config":
        raw = dict(value or {})
        known = {
            "latent_dim", "attention_blocks", "attention_heads", "feedback", "update_schedule",
            "max_iterations", "adam_beta1", "adam_beta2", "initial_magnitude", "trust",
        }
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown VoxelAnchorRefiner.v5 keys: {sorted(unknown)}.")
        trust = dict(TRUST_DEFAULTS)
        trust.update({str(key): float(item) for key, item in dict(raw.get("trust", {}) or {}).items()})
        return cls(
            latent_dim=int(raw.get("latent_dim", 64)),
            attention_blocks=int(raw.get("attention_blocks", 2)),
            attention_heads=int(raw.get("attention_heads", 4)),
            feedback=str(raw.get("feedback", "error_and_gradient")),
            update_schedule=str(raw.get("update_schedule", "appearance_first")),
            max_iterations=int(raw.get("max_iterations", 8)),
            adam_beta1=float(raw.get("adam_beta1", 0.9)),
            adam_beta2=float(raw.get("adam_beta2", 0.999)),
            initial_magnitude=float(raw.get("initial_magnitude", 0.1)),
            trust=trust,
        )


# --------------------------------------------------------------------------- #
# Update coordinates
# --------------------------------------------------------------------------- #


def ray_aligned_basis(xyz: torch.Tensor) -> torch.Tensor:
    """``Nx3x3`` rows ``(tangent 1, tangent 2, ray)`` of each anchor seen from the window origin."""

    ray = F.normalize(xyz, dim=-1, eps=1.0e-8)
    helper = torch.zeros_like(ray)
    helper[:, 1] = 1.0
    polar = ray[:, 1].abs() > 0.99
    helper[polar] = helper.new_tensor([1.0, 0.0, 0.0])
    tangent1 = F.normalize(torch.cross(helper, ray, dim=-1), dim=-1, eps=1.0e-8)
    tangent2 = torch.cross(ray, tangent1, dim=-1)
    return torch.stack([tangent1, tangent2, ray], dim=1)


def split_update(update: torch.Tensor) -> dict[str, torch.Tensor]:
    if int(update.shape[-1]) != UPDATE_DIM:
        raise ValueError(f"An anchor update has {UPDATE_DIM} values, got {int(update.shape[-1])}.")
    parts, start = {}, 0
    for name, size in UPDATE_GROUPS:
        parts[name] = update[:, start : start + size]
        start += size
    return parts


def apply_anchor_update(
    observation: VoxelAnchorObservation,
    update: torch.Tensor,
    *,
    active: torch.Tensor | None = None,
    constrain: bool = True,
) -> VoxelAnchorObservation:
    """Apply an ``Nx37`` update in update coordinates.

    ``constrain=True`` keeps every centre inside its voxel and the scales
    inside ``[min_scales, max_scales]`` (the anchor invariants of the original
    refiner); ``constrain=False`` is the plain first-order map used to take
    gradients at a zero update.
    """

    parts = split_update(update)
    if active is not None:
        gate = active.to(update.dtype).unsqueeze(-1)
        parts = {name: value * gate for name, value in parts.items()}
    basis = ray_aligned_basis(observation.xyz.detach())
    offset = torch.einsum("nk,nkd->nd", parts["position"], basis.to(update.dtype)) * observation.voxel_size
    xyz = observation.xyz + offset
    position_latent = observation.position_latent
    if constrain:
        normalized = (2.0 * (xyz - observation.voxel_center) / observation.voxel_size).clamp(-0.999, 0.999)
        position_latent = torch.atanh(normalized)
        xyz = observation.voxel_center + 0.5 * observation.voxel_size * torch.tanh(position_latent)
    rotation = normalize_quaternion(quaternion_multiply(quaternion_exp_map(parts["rotation"]), observation.rotation))
    log_scales = observation.log_scales + parts["log_scale"]
    if constrain:
        log_scales = log_scales.clamp(observation.min_scales.log(), observation.max_scales.log())
    return observation.with_updates(
        xyz=xyz,
        position_latent=position_latent,
        rotation=rotation,
        log_scales=log_scales,
        opacity_logit=observation.opacity_logit + parts["opacity"],
        sh_coefficients=observation.sh_coefficients + parts["sh"].reshape(-1, 9, 3),
    )


def anchor_photometric_gradients(
    observation: VoxelAnchorObservation,
    render_fn: Callable[[VoxelAnchorObservation], VoxelAnchorRenderGroup],
    loss_fn: Callable[[VoxelAnchorRenderGroup], torch.Tensor],
) -> tuple[torch.Tensor, VoxelAnchorRenderGroup]:
    """Gradient of ``loss_fn(render)`` with respect to a zero update of every anchor.

    Returns the detached ``Nx37`` gradient and the detached render it was
    taken from (which doubles as the feedback render of the iteration).  The
    refiner never backpropagates through this pass.
    """

    base = observation.detach_parameters()
    with torch.enable_grad():
        update = torch.zeros(base.num_anchors, UPDATE_DIM, device=base.xyz.device, dtype=base.xyz.dtype, requires_grad=True)
        group = render_fn(apply_anchor_update(base, update, constrain=False))
        loss = loss_fn(group)
        if loss.requires_grad and base.num_anchors > 0:
            (gradient,) = torch.autograd.grad(loss, update, allow_unused=True)
        else:
            gradient = None
    if gradient is None:
        gradient = torch.zeros_like(update)
    gradient = torch.nan_to_num(gradient.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    detached = VoxelAnchorRenderGroup(
        rendered=group.rendered.detach(),
        depth=group.depth.detach(),
        alpha=group.alpha.detach(),
        anchor_visibility=group.anchor_visibility.detach(),
        profiles=group.profiles,
    )
    return gradient, detached


@dataclass
class GradientMoments:
    """Per-anchor Adam moments of the update-coordinate gradients of one window."""

    first: torch.Tensor
    second: torch.Tensor
    steps: int = 0

    @classmethod
    def zeros(cls, count: int, *, device: torch.device, dtype: torch.dtype) -> "GradientMoments":
        return cls(torch.zeros(count, UPDATE_DIM, device=device, dtype=dtype), torch.zeros(count, UPDATE_DIM, device=device, dtype=dtype))

    def updated(self, gradient: torch.Tensor, *, beta1: float, beta2: float) -> "GradientMoments":
        gradient = gradient.detach().to(self.first.dtype)
        return GradientMoments(
            first=beta1 * self.first + (1.0 - beta1) * gradient,
            second=beta2 * self.second + (1.0 - beta2) * gradient.square(),
            steps=self.steps + 1,
        )

    def corrected(self, *, beta1: float, beta2: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Bias-corrected ``(first, second)`` moments."""

        steps = max(1, int(self.steps))
        return self.first / (1.0 - beta1**steps), self.second / (1.0 - beta2**steps)


def _group_scale(magnitude: torch.Tensor) -> torch.Tensor:
    """Median of the positive entries (1 when there is none): a window-level gradient scale."""

    positive = magnitude[magnitude > 0]
    if int(positive.numel()) == 0:
        return magnitude.new_tensor(1.0)
    return positive.median().clamp_min(1.0e-20)


def gradient_features(
    gradient: torch.Tensor,
    moments: GradientMoments,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """``Nx80`` scale-free description of the gradients of one iteration.

    Per update coordinate: the Adam-normalised step ``m / sqrt(v)`` (in
    ``[-1, 1]`` up to bias correction) and ``log1p`` of the second-moment root
    relative to the window median of its group.  Per group: ``log1p`` of the
    current gradient norm relative to the window median.  Plus a flag for
    anchors that received any gradient.  Rescaling the loss leaves the
    features unchanged.
    """

    first, second = moments.corrected(beta1=beta1, beta2=beta2)
    root = second.clamp_min(0.0).sqrt()
    normalized = (first / (root + eps)).clamp(-3.0, 3.0)
    relative_root, norms, start = [], [], 0
    for _, size in UPDATE_GROUPS:
        group_root = root[:, start : start + size]
        relative_root.append(torch.log1p(group_root / _group_scale(group_root)))
        norm = gradient[:, start : start + size].norm(dim=-1, keepdim=True)
        norms.append(torch.log1p(norm / _group_scale(norm)))
        start += size
    has_gradient = (gradient.abs().sum(dim=-1, keepdim=True) > 0).to(gradient.dtype)
    return torch.cat([normalized, *relative_root, *norms, has_gradient], dim=-1)


# --------------------------------------------------------------------------- #
# Voxel neighbourhood
# --------------------------------------------------------------------------- #

_FACE_OFFSETS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def anchor_neighbour_slots(observation: VoxelAnchorObservation) -> torch.Tensor:
    """``Nx7`` anchor indices (``-1`` = empty): six face neighbours, then the parent-tier cell.

    Every anchor is one voxel ``(batch, level, grid)``, so a neighbour is an
    exact key lookup.  The parent of a level-``l`` voxel is the level-``l+1``
    voxel containing it (voxel sizes double per level); it exists only where
    the coarser tier also holds an anchor, i.e. near a tier boundary.
    """

    count = observation.num_anchors
    device = observation.xyz.device
    slots = torch.full((count, NEIGHBOUR_SLOTS), -1, device=device, dtype=torch.long)
    if count == 0:
        return slots
    grid = observation.grid_coord.long()
    level = observation.level.long()
    batch = observation.batch_index.long()
    # Parent coordinates lie inside [floor(min / 2), floor(max / 2)], a subset of the padded range.
    low = grid.min(dim=0).values - 2
    span = (grid.max(dim=0).values - low + 3).clamp_min(1)
    levels = int(level.max().item()) + 2

    def key(b: torch.Tensor, l: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        shifted = g - low
        inside = ((shifted >= 0) & (shifted < span)).all(dim=-1)
        value = ((b * levels + l) * span[0] + shifted[:, 0]) * span[1] + shifted[:, 1]
        value = value * span[2] + shifted[:, 2]
        return torch.where(inside, value, torch.full_like(value, -1))

    own = key(batch, level, grid)
    order = torch.argsort(own)
    sorted_keys = own[order]

    def lookup(query: torch.Tensor) -> torch.Tensor:
        position = torch.searchsorted(sorted_keys, query).clamp(max=count - 1)
        found = (sorted_keys[position] == query) & (query >= 0)
        return torch.where(found, order[position], torch.full_like(position, -1))

    for slot, offset in enumerate(_FACE_OFFSETS):
        slots[:, slot] = lookup(key(batch, level, grid + grid.new_tensor(offset)))
    parent_grid = torch.div(grid, 2, rounding_mode="floor")
    slots[:, 6] = lookup(key(batch, level + 1, parent_grid))
    return slots


class NeighbourAttentionBlock(nn.Module):
    """Pre-norm attention of each anchor over itself and its neighbour slots, then an MLP."""

    def __init__(self, dim: int, heads: int, position_dim: int) -> None:
        super().__init__()
        self.heads = int(heads)
        self.norm_attention = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.position = nn.Linear(position_dim, dim)
        self.project = nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    # Anchors per attention chunk.  The N x S x D neighbour activations dominate the
    # memory of a block; in training every chunk is checkpointed, so only one
    # chunk's activations are alive at a time (same values and gradients).
    chunk_size = 131072

    def _attend(
        self, normed: torch.Tensor, own: torch.Tensor, slots: torch.Tensor, relative: torch.Tensor
    ) -> torch.Tensor:
        """Attention output of the anchors ``own`` (C x D) over themselves and ``slots`` (C x S) into ``normed``."""

        count, dim = own.shape
        present = slots >= 0
        # index_select, not normed[slots]: empty slots all point at anchor 0, and the
        # backward of advanced indexing is very slow for that many repeated indices.
        members = normed.index_select(0, slots.clamp_min(0).reshape(-1)).view(count, -1, dim)  # C x S x D
        members = torch.cat([own.unsqueeze(1), members], dim=1) + self.position(relative)
        mask = torch.cat([torch.ones_like(present[:, :1]), present], dim=1)
        head_dim = dim // self.heads
        query = self.query(own).view(count, 1, self.heads, head_dim).transpose(1, 2)
        key = self.key(members).view(count, -1, self.heads, head_dim).transpose(1, 2)
        value = self.value(members).view(count, -1, self.heads, head_dim).transpose(1, 2)
        scores = (query @ key.transpose(-1, -2)) / math.sqrt(head_dim)  # C x H x 1 x (S + 1)
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        return (torch.softmax(scores, dim=-1) @ value).transpose(1, 2).reshape(count, dim)

    def forward(self, latent: torch.Tensor, slots: torch.Tensor, relative: torch.Tensor) -> torch.Tensor:
        count = int(latent.shape[0])
        normed = self.norm_attention(latent)
        training_graph = normed.requires_grad and torch.is_grad_enabled()
        parts = []
        for start in range(0, count, int(self.chunk_size)):
            stop = min(count, start + int(self.chunk_size))
            inputs = (normed, normed[start:stop], slots[start:stop], relative[start:stop])
            if training_graph:
                parts.append(checkpoint(self._attend, *inputs, use_reentrant=False))
            else:
                parts.append(self._attend(*inputs))
        attended = torch.cat(parts, dim=0) if len(parts) != 1 else parts[0]
        latent = latent + self.project(attended)
        return latent + self.mlp(self.norm_mlp(latent))


def neighbour_relative_features(observation: VoxelAnchorObservation, slots: torch.Tensor) -> torch.Tensor:
    """``N x (S + 1) x 5``: offset in own-voxel units, level difference, self flag (slot 0 = self)."""

    index = slots.clamp_min(0)
    offset = (observation.xyz.detach()[index] - observation.xyz.detach()[:, None]) / observation.voxel_size[:, None]
    level = (observation.level[index] - observation.level[:, None]).to(offset.dtype).unsqueeze(-1)
    present = (slots >= 0).to(offset.dtype).unsqueeze(-1)
    neighbours = torch.cat([offset.clamp(-4.0, 4.0), level, torch.zeros_like(level)], dim=-1) * present
    own = offset.new_zeros(observation.num_anchors, 1, 5)
    own[..., 4] = 1.0
    return torch.cat([own, neighbours], dim=1)


# --------------------------------------------------------------------------- #
# Refiner
# --------------------------------------------------------------------------- #


def _unit_direction(value: torch.Tensor, eps: float = 1.0e-4) -> torch.Tensor:
    """Smooth unit direction: zero stays zero (with a finite gradient)."""

    return value / torch.sqrt(value.square().sum(dim=-1, keepdim=True) + eps * eps)


class NeighbourAttentionAnchorRefiner(nn.Module):
    """Recurrent per-anchor state, voxel-neighbourhood attention, direction x magnitude x trust updates."""

    MAGNITUDES = ("position_tangent", "position_radial", "rotation", "log_scale", "sh_dc", "sh_ac", "opacity")

    def __init__(self, adapter_dim: int, config: AnchorRefinerV5Config, *, error_dim: int = 32) -> None:
        super().__init__()
        self.config = config
        dim = int(config.latent_dim)
        self.error_dim = int(error_dim)
        self.static_encoder = nn.Sequential(nn.Linear(int(adapter_dim) + 3, 32), nn.GELU())
        self.state_encoder = nn.Sequential(nn.Linear(STATE_DIM, 64), nn.GELU(), nn.Linear(64, 32))
        self.gradient_encoder = (
            nn.Sequential(nn.Linear(GRADIENT_FEATURE_DIM, 64), nn.GELU(), nn.Linear(64, 32))
            if config.uses_gradient
            else None
        )
        self.iteration_embedding = nn.Embedding(int(config.max_iterations), 16)
        feedback_dim = (self.error_dim if config.uses_error else 0) + (32 if config.uses_gradient else 0)
        self.feedback_dim = feedback_dim
        self.fusion = nn.Sequential(nn.Linear(32 + 32 + feedback_dim + 16, dim), nn.GELU(), nn.Linear(dim, dim))
        self.hidden_initializer = nn.Linear(64, dim)
        self.gru = nn.GRUCell(dim, dim)
        self.blocks = nn.ModuleList(
            [NeighbourAttentionBlock(dim, int(config.attention_heads), 5) for _ in range(int(config.attention_blocks))]
        )
        head_input = dim + 32 + feedback_dim
        self.direction_head = nn.Sequential(nn.Linear(head_input, dim), nn.GELU(), nn.Linear(dim, UPDATE_DIM))
        self.magnitude_head = nn.Sequential(nn.Linear(head_input, dim), nn.GELU(), nn.Linear(dim, len(self.MAGNITUDES)))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.magnitude_head[-1].weight)
        nn.init.constant_(
            self.magnitude_head[-1].bias,
            math.log(float(config.initial_magnitude) / (1.0 - float(config.initial_magnitude))),
        )

    @staticmethod
    def _state_tensor(observation: VoxelAnchorObservation) -> torch.Tensor:
        position = (observation.xyz - observation.base_xyz) / observation.voxel_size.clamp_min(1.0e-8)
        relative_q = quaternion_multiply(observation.rotation, quaternion_inverse(observation.base_rotation))
        rotation = quaternion_log_map(relative_q)
        log_scale = observation.log_scales - observation.base_log_scales
        sh = (observation.sh_coefficients - observation.base_sh_coefficients).reshape(-1, 27)
        opacity = observation.opacity_logit - observation.base_opacity_logit
        return torch.cat([position, rotation, log_scale, sh, opacity, observation.quality], dim=-1)

    def _bounded_update(self, direction: torch.Tensor, magnitude: torch.Tensor, iteration: int) -> torch.Tensor:
        """``Nx37`` update = unit direction x magnitude in [0, 1] x trust radius, per group."""

        trust = self.config.trust
        raw = split_update(direction)
        scale = dict(zip(self.MAGNITUDES, torch.sigmoid(magnitude).unbind(dim=-1)))
        scale = {name: value.unsqueeze(-1) for name, value in scale.items()}
        position = torch.cat(
            [
                trust["position_tangent"] * scale["position_tangent"] * _unit_direction(raw["position"][:, :2]),
                trust["position_radial"] * scale["position_radial"] * torch.tanh(raw["position"][:, 2:3]),
            ],
            dim=-1,
        )
        rotation = math.radians(trust["rotation_deg"]) * scale["rotation"] * _unit_direction(raw["rotation"])
        log_scale = trust["log_scale"] * scale["log_scale"] * torch.tanh(raw["log_scale"])
        opacity = trust["opacity"] * scale["opacity"] * torch.tanh(raw["opacity"])
        sh = raw["sh"].reshape(-1, 9, 3)
        sh = torch.cat(
            [
                trust["sh_dc"] * scale["sh_dc"].unsqueeze(-1) * torch.tanh(sh[:, :1]),
                trust["sh_ac"] * scale["sh_ac"].unsqueeze(-1) * torch.tanh(sh[:, 1:]),
            ],
            dim=1,
        ).reshape(-1, 27)
        if self.config.update_schedule == "appearance_first" and int(iteration) == 0:
            # The first iteration fixes colour and opacity before any shape change.
            position, rotation, log_scale = (torch.zeros_like(v) for v in (position, rotation, log_scale))
        return torch.cat([position, rotation, log_scale, opacity, sh], dim=-1)

    def normalized_update(self, update: torch.Tensor) -> torch.Tensor:
        """Update divided by the trust radii (every entry in about ``[-1, 1]``)."""

        trust = self.config.trust
        radii = update.new_tensor(
            [trust["position_tangent"]] * 2
            + [trust["position_radial"]]
            + [math.radians(trust["rotation_deg"])] * 3
            + [trust["log_scale"]] * 3
            + [trust["opacity"]]
            + [trust["sh_dc"]] * 3
            + [trust["sh_ac"]] * 24
        )
        return update / radii

    def forward(
        self,
        observation: VoxelAnchorObservation,
        error: AnchorErrorPoolOutput,
        *,
        iteration_index: int,
        hidden: torch.Tensor | None = None,
        gradient_feature: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
    ) -> VoxelAnchorRefinerOutput:
        index = int(iteration_index)
        if index < 0 or index >= int(self.config.max_iterations):
            raise ValueError(f"iteration_index must be in [0, {int(self.config.max_iterations)}).")
        count = observation.num_anchors
        static = self.static_encoder(observation.static_input)
        state = self.state_encoder(self._state_tensor(observation))
        feedback, active = [], torch.zeros(count, dtype=torch.bool, device=observation.xyz.device)
        if self.config.uses_error:
            if tuple(error.feature.shape) != (count, self.error_dim):
                raise ValueError(f"Anchor error feature must have shape Nx{self.error_dim}.")
            feedback.append(error.feature.to(static.dtype))
            active = active | error.has_feedback
        if self.gradient_encoder is not None:
            if gradient_feature is None or tuple(gradient_feature.shape) != (count, GRADIENT_FEATURE_DIM):
                raise ValueError(f"feedback={self.config.feedback} needs gradient_feature of shape Nx{GRADIENT_FEATURE_DIM}.")
            feedback.append(self.gradient_encoder(gradient_feature.to(static.dtype)))
            active = active | (gradient_feature[:, -1] > 0)
        feedback_tensor = torch.cat(feedback, dim=-1)
        step = self.iteration_embedding.weight[index].to(static.dtype).expand(count, -1)
        fused = self.fusion(torch.cat([static, state, feedback_tensor, step], dim=-1))
        initialized = torch.tanh(self.hidden_initializer(torch.cat([static, state], dim=-1)))
        hidden = initialized if hidden is None else hidden + initialized * 0.0
        next_hidden = self.gru(fused, hidden)
        latent = next_hidden
        if len(self.blocks) > 0 and count > 0:
            if slots is None:
                slots = anchor_neighbour_slots(observation)
            relative = neighbour_relative_features(observation, slots).to(latent.dtype)
            for block in self.blocks:
                latent = block(latent, slots, relative)
        head_input = torch.cat([latent, state, feedback_tensor], dim=-1)
        direction = self.direction_head(head_input)
        magnitude = self.magnitude_head(head_input)
        update = self._bounded_update(direction.float(), magnitude.float(), index) * active.unsqueeze(-1)
        updated = apply_anchor_update(observation, update.to(observation.xyz.dtype))
        normalized = self.normalized_update(update)
        if count == 0:
            energy = low_visibility = observation.xyz.sum() * 0.0
        else:
            per_anchor = normalized.square().mean(dim=-1)
            energy = per_anchor.mean()
            # Anchors seen (depth-consistently) by few views should move least.
            unseen = (1.0 - error.coverage[:, 0].to(per_anchor.dtype)).clamp(0.0, 1.0)
            low_visibility = (unseen * per_anchor).mean()
        return VoxelAnchorRefinerOutput(
            observation=updated,
            hidden=next_hidden,
            raw_geometry=direction[:, :9],
            raw_appearance=direction[:, 9:],
            normalized_update_energy=energy,
            aux={"low_visibility_energy": low_visibility, "active_ratio": active.float().mean() if count else energy},
        )


class VoxelAnchorStage3ModelV5(nn.Module):
    """ReSplat error encoder + binary pooler + the neighbour-attention refiner."""

    def __init__(self, config: VoxelAnchorConfig) -> None:
        super().__init__()
        if config.architecture != "neighbour_attention":
            raise ValueError("VoxelAnchorStage3ModelV5 needs architecture=neighbour_attention.")
        self.config = config
        self.v5 = AnchorRefinerV5Config.from_mapping(config.v5)
        if int(config.iterations) > int(self.v5.max_iterations):
            raise ValueError("VoxelAnchorRefiner.iterations must not exceed v5.max_iterations.")
        self.error_encoder = ReSplatErrorEncoder(
            use_resnet=bool(config.use_resnet_error),
            pretrained_resnet=bool(config.pretrained_resnet),
        )
        self.error_pooler = BinaryAnchorErrorPooler(geometry_cues=bool(config.geometry_cues))
        self.refiner = NeighbourAttentionAnchorRefiner(int(config.adapter_dim), self.v5)

    @torch.no_grad()
    def encode_references(self, images: torch.Tensor) -> EncodedTargetReference:
        batch, views, channels, height, width = images.shape
        return self.error_encoder.encode_reference(images.reshape(batch * views, channels, height, width))

    def forward_step(
        self,
        observation: VoxelAnchorObservation,
        render_group: VoxelAnchorRenderGroup,
        reference: EncodedTargetReference,
        target_valid: torch.Tensor,
        *,
        iteration_index: int,
        hidden: torch.Tensor | None,
        gradient_feature: torch.Tensor | None = None,
        slots: torch.Tensor | None = None,
    ) -> VoxelAnchorRefinerOutput:
        batch, views = observation.batch_size, observation.num_views
        error_maps = self.error_encoder(
            render_group.rendered.reshape(batch * views, 3, *observation.image_size),
            reference,
        )
        error_maps = error_maps.reshape(batch, views, 32, *error_maps.shape[-2:])
        pooled = self.error_pooler(observation, error_maps, render_group, target_valid)
        return self.refiner(
            observation,
            pooled,
            iteration_index=iteration_index,
            hidden=hidden,
            gradient_feature=gradient_feature,
            slots=slots,
        )


class RefinerFeedbackV5:
    """Per-window state of the v5 refiner feedback (neighbour slots, gradient moments).

    For the original refiner ``step`` only returns the plain feedback render
    and no extra model inputs.
    """

    def __init__(self, module: nn.Module, observation: VoxelAnchorObservation) -> None:
        self.enabled = isinstance(module, VoxelAnchorStage3ModelV5)
        self.settings = module.v5 if self.enabled else None
        self.slots = anchor_neighbour_slots(observation) if self.enabled else None
        self.moments = (
            GradientMoments.zeros(observation.num_anchors, device=observation.xyz.device, dtype=observation.xyz.dtype)
            if self.enabled and self.settings.uses_gradient
            else None
        )

    def step(
        self,
        current: VoxelAnchorObservation,
        render_fn,
        loss_fn,
        *,
        cached: VoxelAnchorRenderGroup | None = None,
    ) -> tuple[VoxelAnchorRenderGroup, dict[str, Any]]:
        """Feedback render of ``current`` and the extra keyword inputs of the model."""

        if not self.enabled:
            return (cached if cached is not None else render_fn(current)), {}
        if self.moments is None:
            return (cached if cached is not None else render_fn(current)), {"slots": self.slots}
        gradient, feedback = anchor_photometric_gradients(current, render_fn, loss_fn)
        beta1, beta2 = float(self.settings.adam_beta1), float(self.settings.adam_beta2)
        self.moments = self.moments.updated(gradient, beta1=beta1, beta2=beta2)
        features = gradient_features(gradient, self.moments, beta1=beta1, beta2=beta2)
        return feedback, {"slots": self.slots, "gradient_feature": features}


def as_normal_tensors(value: Any) -> Any:
    """Copy of ``value`` (tensor / dataclass / list / tuple / dict) without inference-mode tensors.

    The gradient feedback differentiates the render with autograd, which
    cannot record tensors created under ``torch.inference_mode``; a runtime
    that builds its anchors there converts them once with this helper (called
    outside inference mode).  Normal tensors are returned as they are.
    """

    if torch.is_tensor(value):
        return value.clone() if value.is_inference() else value
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{item.name: as_normal_tensors(getattr(value, item.name)) for item in fields(value)})
    if isinstance(value, dict):
        return {key: as_normal_tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(as_normal_tensors(item) for item in value)
    return value


def build_voxel_anchor_stage3_model(config: VoxelAnchorConfig) -> nn.Module:
    """The Stage 3 model selected by ``VoxelAnchorRefiner.architecture``."""

    if config.architecture == "neighbour_attention":
        return VoxelAnchorStage3ModelV5(config)
    return VoxelAnchorStage3Model(config)
