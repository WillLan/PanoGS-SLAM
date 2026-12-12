"""Synthetic spherical windows for the track BA v2 tests and oracle tool.

Synthetic test mode only: GT poses, GT 3D points, GT bearings with optional
tangent noise, a biased/noisy prior depth, and optional wrong associations.
Nothing here is used by real inference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
import torch.nn.functional as F

from frontend.pano_droid.spherical_ba import se3_exp
from frontend.pano_droid.spherical_camera import tangent_basis
from geometry.spherical_erp import erp_pixel_to_unit_ray, unit_ray_to_erp_pixel
from models.spherical_selfi_stage3_ba import Stage3MatchCache, all_directed_pairs
from models.spherical_track_ba import SphericalTrackSet, build_tracks_from_pairwise_matches


@dataclass
class SyntheticSphereWindow:
    gt_poses_c2w: torch.Tensor  # S,4,4
    init_poses_c2w: torch.Tensor  # S,4,4 (frame 0 equals GT: gauge)
    keypoint_bearings: list[torch.Tensor]
    keypoint_prior_depth: list[torch.Tensor]
    keypoint_true_depth: list[torch.Tensor]
    keypoint_point: list[torch.Tensor]  # index of the GT 3D point
    pair_matches: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]
    prior_scale: torch.Tensor  # S, multiplicative bias of the prior depth
    gt_points: torch.Tensor  # N,3 world points
    # (H, W) of the ERP grid on which pixel-space keypoint noise was drawn, or
    # None when the noise was drawn isotropically on the sphere.
    grid_hw: tuple[int, int] | None = None

    @property
    def num_views(self) -> int:
        return int(self.gt_poses_c2w.shape[0])

    def tracks(
        self,
        *,
        merge: bool = True,
        conflict_policy: str = "greedy",
        with_grid: bool = False,
    ) -> SphericalTrackSet:
        grid = None
        if with_grid:
            if self.grid_hw is None:
                raise ValueError("this synthetic window has no detection grid")
            grid = [self.grid_hw] * self.num_views
        return build_tracks_from_pairwise_matches(
            self.keypoint_bearings,
            self.keypoint_prior_depth,
            self.pair_matches,
            keypoint_grid_hw=grid,
            merge=merge,
            conflict_policy=conflict_policy,
        )

    def true_bearings(self, frame: torch.Tensor, keypoint: torch.Tensor) -> torch.Tensor:
        """Noise-free bearings of observations ``(frame, keypoint index)``."""

        output = []
        for view, index in zip(frame.tolist(), keypoint.tolist()):
            point = self.gt_points[self.keypoint_point[view][index]]
            rotation, translation = self.gt_poses_c2w[view, :3, :3], self.gt_poses_c2w[view, :3, 3]
            output.append(F.normalize((point - translation) @ rotation, dim=0))
        return torch.stack(output) if output else self.gt_points.new_zeros(0, 3)

    def legacy_cache(self) -> Stage3MatchCache:
        """Directed pairwise cache for the legacy pose-only BA."""

        views = self.num_views
        device = self.gt_poses_c2w.device
        queries = max(int(value.shape[0]) for value in self.keypoint_bearings)
        source_ray = torch.zeros(1, views, queries, 3, device=device)
        source_depth = torch.ones(1, views, queries, device=device)
        source_valid = torch.zeros(1, views, queries, dtype=torch.bool, device=device)
        for view in range(views):
            count = int(self.keypoint_bearings[view].shape[0])
            source_ray[0, view, :count] = self.keypoint_bearings[view].float()
            source_depth[0, view, :count] = self.keypoint_prior_depth[view].float()
            source_valid[0, view, :count] = True
        edges = all_directed_pairs(views, device=device)
        lookup = {tuple(pair): index for index, pair in enumerate(edges.tolist())}
        edge_count = int(edges.shape[0])
        target_ray = torch.zeros(1, edge_count, queries, 3, device=device)
        valid = torch.zeros(1, edge_count, queries, dtype=torch.bool, device=device)
        weight = torch.zeros(1, edge_count, queries, device=device)
        for first, second, index_a, index_b, score in self.pair_matches:
            for src, tgt, src_index, tgt_index in (
                (first, second, index_a, index_b),
                (second, first, index_b, index_a),
            ):
                edge = lookup[(src, tgt)]
                target_ray[0, edge, src_index] = self.keypoint_bearings[tgt][tgt_index].float()
                valid[0, edge, src_index] = True
                weight[0, edge, src_index] = score.float()
        return Stage3MatchCache(
            source_uv=torch.zeros(1, views, queries, 2, device=device),
            source_ray=source_ray,
            source_depth=source_depth,
            source_valid=source_valid,
            edges=edges,
            target_uv=torch.zeros(1, edge_count, queries, 2, device=device),
            target_ray=target_ray,
            top1_cosine=weight.clone(),
            top2_margin=torch.zeros_like(weight),
            entropy=torch.zeros_like(weight),
            valid_mask=valid,
            factor_weight=weight,
            mutual_mask=valid.clone(),
            target_valid=valid.clone(),
            metadata={"matcher": "synthetic_oracle"},
        )


def _perturb_bearing_in_pixels(
    bearing: torch.Tensor,
    sigma_px: float,
    grid_hw: tuple[int, int],
    generator: torch.Generator,
) -> torch.Tensor:
    """Isotropic Gaussian keypoint noise on an ERP grid (anisotropic on S^2)."""

    height, width = int(grid_hw[0]), int(grid_hw[1])
    pixel = unit_ray_to_erp_pixel(bearing, height, width, wrap_horizontal=False, clamp_vertical=False)
    noise = torch.randn(bearing.shape[0], 2, generator=generator, dtype=bearing.dtype) * float(sigma_px)
    return erp_pixel_to_unit_ray(pixel + noise, height, width, clamp_vertical=False).to(bearing.dtype)


def _perturb_bearing(bearing: torch.Tensor, sigma_rad: float, generator: torch.Generator) -> torch.Tensor:
    if sigma_rad <= 0.0:
        return bearing
    basis = tangent_basis(bearing, eps=1.0e-12)  # n,3,2
    noise = torch.randn(bearing.shape[0], 2, generator=generator, dtype=bearing.dtype) * sigma_rad
    tangent = torch.einsum("nij,nj->ni", basis, noise)
    angle = tangent.norm(dim=-1, keepdim=True)
    direction = tangent / angle.clamp_min(1.0e-15)
    return F.normalize(torch.cos(angle) * bearing + torch.sin(angle) * direction, dim=-1)


def make_synthetic_sphere_window(
    *,
    views: int = 4,
    num_points: int = 800,
    seed: int = 0,
    step_translation: float = 0.25,
    step_rotation_deg: float = 8.0,
    depth_range: tuple[float, float] = (1.5, 8.0),
    observation_probability: float = 0.85,
    bearing_noise_deg: float = 0.0,
    prior_scale: Sequence[float] | None = None,
    prior_log_noise: float = 0.0,
    outlier_ratio: float = 0.0,
    init_rotation_noise_deg: float = 0.5,
    init_translation_noise: float = 0.02,
    pixel_noise_sigma: float = 0.0,
    pixel_noise_grid_hw: tuple[int, int] | None = None,
    polar_point_fraction: float = 0.0,
    dtype: torch.dtype = torch.float64,
) -> SyntheticSphereWindow:
    """Random small-baseline window observing points scattered around it.

    ``pixel_noise_sigma`` > 0 draws the keypoint noise isotropically in pixels
    of an ERP grid of size ``pixel_noise_grid_hw`` (instead of
    ``bearing_noise_deg`` on the sphere).  ``polar_point_fraction`` places that
    fraction of the points at |latitude| in [60, 85] degrees as seen from the
    window centre.
    """

    if pixel_noise_sigma > 0.0 and pixel_noise_grid_hw is None:
        raise ValueError("pixel_noise_sigma requires pixel_noise_grid_hw")

    generator = torch.Generator().manual_seed(int(seed))
    poses = [torch.eye(4, dtype=dtype)]
    for _ in range(1, views):
        direction = F.normalize(torch.randn(3, generator=generator, dtype=dtype), dim=0)
        axis = F.normalize(torch.randn(3, generator=generator, dtype=dtype), dim=0)
        step = torch.cat(
            [direction * step_translation, axis * math.radians(step_rotation_deg)]
        )
        poses.append(poses[-1] @ se3_exp(step))
    gt = torch.stack(poses)
    center = gt[:, :3, 3].mean(dim=0)
    directions = F.normalize(torch.randn(num_points, 3, generator=generator, dtype=dtype), dim=-1)
    polar_count = int(round(float(polar_point_fraction) * num_points))
    if polar_count > 0:
        latitude = torch.deg2rad(60.0 + 25.0 * torch.rand(polar_count, generator=generator, dtype=dtype))
        latitude = latitude * torch.where(
            torch.rand(polar_count, generator=generator, dtype=dtype) < 0.5, -1.0, 1.0
        )
        longitude = (torch.rand(polar_count, generator=generator, dtype=dtype) * 2.0 - 1.0) * math.pi
        directions[:polar_count] = torch.stack(
            [
                torch.cos(latitude) * torch.sin(longitude),
                torch.sin(latitude),
                torch.cos(latitude) * torch.cos(longitude),
            ],
            dim=-1,
        )
    radius = depth_range[0] + (depth_range[1] - depth_range[0]) * torch.rand(
        num_points, generator=generator, dtype=dtype
    )
    points = center + directions * radius[:, None]
    observed = torch.rand(views, num_points, generator=generator, dtype=dtype) < observation_probability
    two_or_more = observed.sum(dim=0) >= 2
    observed &= two_or_more[None, :]
    scales = torch.ones(views, dtype=dtype) if prior_scale is None else torch.as_tensor(prior_scale, dtype=dtype)
    if int(scales.numel()) != views:
        raise ValueError("prior_scale must have one value per view")

    bearings: list[torch.Tensor] = []
    priors: list[torch.Tensor] = []
    truths: list[torch.Tensor] = []
    point_index: list[torch.Tensor] = []
    sigma = math.radians(float(bearing_noise_deg))
    for view in range(views):
        index = torch.nonzero(observed[view], as_tuple=False).flatten()
        permutation = torch.randperm(int(index.numel()), generator=generator)
        index = index[permutation]
        rotation, translation = gt[view, :3, :3], gt[view, :3, 3]
        local = (points[index] - translation) @ rotation
        true_depth = local.norm(dim=-1)
        if pixel_noise_sigma > 0.0:
            assert pixel_noise_grid_hw is not None
            bearing = _perturb_bearing_in_pixels(
                local / true_depth[:, None], pixel_noise_sigma, pixel_noise_grid_hw, generator
            )
        else:
            bearing = _perturb_bearing(local / true_depth[:, None], sigma, generator)
        noise = torch.exp(prior_log_noise * torch.randn(int(index.numel()), generator=generator, dtype=dtype))
        bearings.append(bearing)
        truths.append(true_depth)
        priors.append(true_depth * scales[view] * noise)
        point_index.append(index)

    pairs: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for first in range(views):
        lookup_first = {int(value): position for position, value in enumerate(point_index[first].tolist())}
        for second in range(first + 1, views):
            index_a: list[int] = []
            index_b: list[int] = []
            for position, value in enumerate(point_index[second].tolist()):
                match = lookup_first.get(int(value))
                if match is not None:
                    index_a.append(match)
                    index_b.append(position)
            a = torch.tensor(index_a, dtype=torch.long)
            b = torch.tensor(index_b, dtype=torch.long)
            if outlier_ratio > 0.0 and int(a.numel()):
                wrong = torch.rand(int(a.numel()), generator=generator) < outlier_ratio
                count_second = int(point_index[second].numel())
                b = torch.where(
                    wrong,
                    torch.randint(0, count_second, (int(a.numel()),), generator=generator),
                    b,
                )
                # Keep the pairwise assignment one-to-one like a mutual matcher.
                keep = torch.zeros_like(b, dtype=torch.bool)
                seen: set[int] = set()
                for position, value in enumerate(b.tolist()):
                    if value not in seen:
                        seen.add(value)
                        keep[position] = True
                a, b = a[keep], b[keep]
            pairs.append((first, second, a, b, torch.ones(int(a.numel()), dtype=torch.float32)))

    init = gt.clone()
    for view in range(1, views):
        noise = torch.cat(
            [
                torch.randn(3, generator=generator, dtype=dtype) * init_translation_noise,
                torch.randn(3, generator=generator, dtype=dtype) * math.radians(init_rotation_noise_deg),
            ]
        )
        init[view] = gt[view] @ se3_exp(noise)
    return SyntheticSphereWindow(
        gt_poses_c2w=gt,
        init_poses_c2w=init,
        keypoint_bearings=bearings,
        keypoint_prior_depth=priors,
        keypoint_true_depth=truths,
        keypoint_point=point_index,
        pair_matches=pairs,
        prior_scale=scales,
        gt_points=points,
        grid_hw=None if pixel_noise_grid_hw is None else (int(pixel_noise_grid_hw[0]), int(pixel_noise_grid_hw[1])),
    )


def relative_pose_errors(predicted: torch.Tensor, ground_truth: torch.Tensor) -> dict[str, torch.Tensor]:
    """All-pair relative rotation error and translation-direction error (deg)."""

    views = int(predicted.shape[0])
    rotation_errors = []
    translation_errors = []
    for first in range(views):
        for second in range(first + 1, views):
            pred = torch.linalg.inv(predicted[first]) @ predicted[second]
            true = torch.linalg.inv(ground_truth[first]) @ ground_truth[second]
            delta = true[:3, :3].transpose(0, 1) @ pred[:3, :3]
            cosine = ((delta.diagonal().sum() - 1.0) * 0.5).clamp(-1.0, 1.0)
            rotation_errors.append(torch.rad2deg(torch.acos(cosine)))
            pred_t = F.normalize(pred[:3, 3], dim=0)
            true_t = F.normalize(true[:3, 3], dim=0)
            translation_errors.append(torch.rad2deg(torch.acos((pred_t * true_t).sum().clamp(-1.0, 1.0))))
    return {
        "rotation_deg": torch.stack(rotation_errors),
        "translation_dir_deg": torch.stack(translation_errors),
    }
