"""Lie group operations used by the spherical optimizers."""

import torch


def skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    x, y, zz = v[..., 0], v[..., 1], v[..., 2]
    return torch.stack(
        [
            torch.stack([z, -zz, y], dim=-1),
            torch.stack([zz, z, -x], dim=-1),
            torch.stack([-y, x, z], dim=-1),
        ],
        dim=-2,
    )


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """SO(3) exponential map for ``[..., 3]`` rotation vectors."""
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True)
    K = skew(omega)
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype)
    eye = eye.expand(*omega.shape[:-1], 3, 3)
    theta2 = theta * theta
    small = theta < 1e-4
    a = torch.where(
        small,
        1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0,
        torch.sin(theta) / theta.clamp_min(1e-8),
    )
    b = torch.where(
        small,
        0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
        (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-8),
    )
    return eye + a[..., None] * K + b[..., None] * (K @ K)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    """SE(3) exponential map for ``[..., 6]`` vectors ``[tx, ty, tz, rx, ry, rz]``."""
    rho = xi[..., :3]
    omega = xi[..., 3:]
    R = so3_exp(omega)
    theta = torch.linalg.norm(omega, dim=-1, keepdim=True)
    theta2 = theta * theta
    K = skew(omega)
    eye = torch.eye(3, device=xi.device, dtype=xi.dtype)
    eye = eye.expand(*xi.shape[:-1], 3, 3)
    small = theta < 1e-4
    a = torch.where(
        small,
        0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
        (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-8),
    )
    b = torch.where(
        small,
        1.0 / 6.0 - theta2 / 120.0 + theta2 * theta2 / 5040.0,
        (theta - torch.sin(theta)) / (theta2 * theta).clamp_min(1e-8),
    )
    V = eye + a[..., None] * K + b[..., None] * (K @ K)
    trans = torch.einsum("...ij,...j->...i", V, rho)
    T = torch.zeros(*xi.shape[:-1], 4, 4, device=xi.device, dtype=xi.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = trans
    T[..., 3, 3] = 1.0
    return T
