"""Whole-input terminal proposals for two-by-two decomposition."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _responses(x: Tensor, covariance: Tensor, identity: Tensor) -> Tensor | None:
    values, vectors = torch.linalg.eigh(covariance)
    eps = torch.finfo(x.dtype).eps
    if not bool(values[0] > 4 * eps * values[-1]):
        return None

    whitening = (vectors * values.rsqrt()) @ vectors.mT
    i, j = torch.triu_indices(4, 4, offset=1, device=x.device)
    rays = torch.cat((identity, (identity[i] + identity[j]) * math.sqrt(0.5)))
    arguments = (x @ whitening) @ rays.mT
    phases = torch.exp(1j * arguments)
    phi = phases.mean(dim=0)
    first = (phases.mT @ x.to(phases.dtype)) / len(x)
    products = (x[:, :, None] * x[:, None, :]).flatten(1)
    second = (phases.mT @ products.to(phases.dtype)).reshape(-1, 4, 4) / len(x)
    # The log characteristic Hessian is complex symmetric, not Hermitian.
    phi = phi[:, None, None]
    curvature = (second / phi - (first[:, :, None] * first[:, None, :]) / phi.square()).real
    return 0.5 * (curvature + curvature.mT) - covariance


def _solve_direction(responses: Tensor, off_diagonal: Tensor, i: Tensor, j: Tensor) -> Tensor | None:
    """Solve for the trace-zero matrix that makes every product symmetric."""
    diagonal = responses.new_tensor(((1, -1, 0, 0), (1, 1, -2, 0), (1, 1, 1, -3)))
    basis = torch.cat((off_diagonal, torch.diag_embed(diagonal / diagonal.norm(dim=1, keepdim=True))))
    products = basis[None] @ responses[:, None]
    system = (products - products.mT)[:, :, i, j].transpose(1, 2).reshape(-1, len(basis))
    _, singular, right = torch.linalg.svd(system, full_matrices=False)
    tol = torch.finfo(system.dtype).eps * max(system.shape) * singular[0]
    if not bool(singular[-2] - singular[-1] > tol):
        return None
    return (right[-1, :, None, None] * basis).sum(dim=0)


def _common_direction(responses: Tensor) -> Tensor | None:
    eye = torch.eye(16, dtype=responses.dtype, device=responses.device).reshape(16, 4, 4)
    off_diagonal = eye[torch.arange(16, device=responses.device) % 5 != 0]
    i, j = torch.triu_indices(4, 4, offset=1, device=responses.device)
    return _solve_direction(responses, off_diagonal, i, j)


def _symmetric_direction(responses: Tensor, identity: Tensor) -> Tensor | None:
    i, j = torch.triu_indices(4, 4, offset=1, device=identity.device)
    upper = identity[i, :, None] * identity[j, None, :]
    return _solve_direction(responses, (upper + upper.mT) / math.sqrt(2), i, j)


def _closed_bisector(row: Tensor, identity: Tensor, max_tilt: float) -> tuple[Tensor, Tensor] | None:
    """Decode a normalized row direction while preserving its bisector."""
    values, axes = torch.linalg.eigh((row + row.mT) * 0.5)
    tol = torch.finfo(values.dtype).eps * len(values) * values.abs().max()
    if not bool(values[2] - values[1] > tol):
        return None
    u, n = axes[:, 2:], axes[:, :2]
    if max_tilt == 0:
        return u @ u.mT, u

    coupling = n.mT @ ((row - row.mT) * 0.5) @ u
    coupling = coupling * (max_tilt / coupling.norm().clamp_min(max_tilt))
    energy = coupling.square().sum()
    determinant = coupling[0, 0] * coupling[1, 1] - coupling[0, 1] * coupling[1, 0]
    root_det = (1 + energy + determinant.square()).sqrt()
    denominator = (2 + energy + 2 * root_det).sqrt()
    eye2 = identity[:2, :2]
    # The two positive definite blocks have the same trace and determinant.
    root_u = (coupling.mT @ coupling + (1 + root_det) * eye2) / denominator
    root_n = (coupling @ coupling.mT + (1 + root_det) * eye2) / denominator
    positive_block = eye2 + root_u
    blocks = torch.cat((
        torch.cat((eye2 - root_n, coupling), dim=1),
        torch.cat((-coupling.mT, positive_block), dim=1),
    ))
    projector = (axes @ (0.5 * blocks)) @ axes.mT
    row_span = u @ positive_block - n @ coupling
    return projector, row_span


def _metric_candidate(
    responses: Tensor, covariance: Tensor, identity: Tensor, max_tilt: float
) -> tuple[Tensor, Tensor] | None:
    lower = torch.linalg.cholesky(covariance)
    whiten = torch.linalg.solve_triangular(lower, identity, upper=False)
    whitened = whiten @ responses @ whiten.mT
    if not bool(whitened.isfinite().all()):
        return None
    direction = _symmetric_direction(whitened, identity)
    if direction is None:
        return None
    values, axes = torch.linalg.eigh(direction)
    tol = torch.finfo(values.dtype).eps * len(values) * values.abs().max()
    if not bool(values[2] - values[1] > tol):
        return None
    upper = axes[:, 2:]
    row_span = lower @ upper
    projector = (whiten.mT @ upper) @ row_span.mT
    tilt = float((projector - projector.mT).norm()) / math.sqrt(2)
    if tilt + 1e-12 < max_tilt:
        return projector, row_span

    direction = 2 * projector.mT - identity
    scale_squared = (direction * direction.mT).sum() / 4
    if not bool(scale_squared.isfinite() & (scale_squared > 0)):
        return None
    row = direction.mT / scale_squared.sqrt()
    return _closed_bisector(row, identity, max_tilt)


@torch.no_grad()
def fit_candidate(
    centered: Tensor, gram: Tensor, identity: Tensor, max_tilt: float
) -> tuple[Tensor, Tensor] | None:
    """Construct an ordered projector and a spanning pair for its row space."""
    if centered.ndim != 2 or centered.shape[1] != 4 or len(centered) < 2:
        return None
    if not bool(centered.isfinite().all()) or not bool(gram.isfinite().all()):
        return None
    try:
        covariance = gram / len(centered)
        responses = _responses(centered, covariance, identity)
        if responses is None or not bool(responses.isfinite().all()):
            return None
        direction = _common_direction(responses)
        if direction is None:
            return None
        scale_squared = (direction * direction.mT).sum() / 4
        if not bool(scale_squared.isfinite()):
            return None
        if bool(scale_squared > 0):
            row = direction.mT / scale_squared.sqrt()
            candidate = _closed_bisector(row, identity, max_tilt)
        else:
            candidate = _metric_candidate(responses, covariance, identity, max_tilt)
    except torch.linalg.LinAlgError:
        return None
    if candidate is None:
        return None
    projector, row_span = candidate
    tol = 1e-12
    valid = (
        projector.isfinite().all()
        & row_span.isfinite().all()
        & ((projector @ projector - projector).norm() < tol)
        & ((projector.trace() - 2).abs() < tol)
        & ((projector - projector.mT).norm() <= math.sqrt(2) * (max_tilt + tol))
    )
    return candidate if bool(valid) else None
