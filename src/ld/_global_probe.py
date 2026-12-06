"""Whole-input terminal proposals for two-by-two decomposition."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch import Tensor

from ._geometry import _clip_tilt


def _whitened_responses(
    x: Tensor, covariance: Tensor, identity: Tensor,
) -> tuple[Tensor, Tensor, Tensor] | None:
    values, vectors = torch.linalg.eigh(covariance)
    if not bool(values[0] > 4 * torch.finfo(x.dtype).eps * values[-1]):
        return None

    whitening = (vectors * values.rsqrt()) @ vectors.mT
    unwhitening = (vectors * values.sqrt()) @ vectors.mT
    z = x @ whitening
    i, j = torch.triu_indices(4, 4, offset=1, device=x.device)
    rays = torch.cat((identity, (identity[i] + identity[j]) * math.sqrt(0.5)))
    phases = torch.exp(1j * (z @ rays.mT))
    phi = phases.mean(dim=0)[:, None, None]
    first = (phases.mT @ z.to(phases.dtype)) / len(z)
    products = (z[:, :, None] * z[:, None, :]).flatten(1)
    second = (phases.mT @ products.to(phases.dtype)).reshape(-1, 4, 4) / len(z)
    # The log characteristic Hessian is complex symmetric, not Hermitian.
    curvature = (second / phi - (first[:, :, None] * first[:, None, :]) / phi.square()).real
    return 0.5 * (curvature + curvature.mT), whitening, unwhitening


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

    coupling = _clip_tilt(n.mT @ ((row - row.mT) * 0.5) @ u, max_tilt)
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


def _symmetric_candidate(
    responses: Tensor, whitening: Tensor, unwhitening: Tensor, identity: Tensor, max_tilt: float,
) -> tuple[Tensor, Tensor] | None:
    direction = _symmetric_direction(responses, identity)
    if direction is None:
        return None
    values, axes = torch.linalg.eigh(direction)
    tol = torch.finfo(values.dtype).eps * len(values) * values.abs().max()
    if not bool(values[2] - values[1] > tol):
        return None
    upper = axes[:, 2:]
    projector = (whitening @ upper) @ (unwhitening @ upper).mT
    return _closed_bisector(2 * projector - identity, identity, max_tilt)


@torch.no_grad()
def fit_candidates(
    centered: Tensor, gram: Tensor, identity: Tensor, max_tilt: float
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield a symmetric proposal, then the original unconstrained proposal on demand."""
    if centered.ndim != 2 or centered.shape[1] != 4 or len(centered) < 2:
        return
    if not bool(centered.isfinite().all()) or not bool(gram.isfinite().all()):
        return
    try:
        spectral = _whitened_responses(centered, gram / len(centered), identity)
        if spectral is None:
            return
        responses, whitening, unwhitening = spectral
        if not bool(responses.isfinite().all()):
            return
        candidate = _symmetric_candidate(responses, whitening, unwhitening, identity, max_tilt)
        if _valid(candidate, max_tilt):
            yield candidate

        # Pull the centered curvatures back for the original unconstrained system.
        raw = unwhitening @ (responses - identity) @ unwhitening
        if not bool(raw.isfinite().all()):
            return
        direction = _common_direction((raw + raw.mT) * 0.5)
        if direction is None:
            return
        scale_squared = (direction * direction.mT).sum() / 4
        if bool(scale_squared.isfinite() & (scale_squared > 0)):
            row = direction.mT / scale_squared.sqrt()
            candidate = _closed_bisector(row, identity, max_tilt)
            if _valid(candidate, max_tilt):
                yield candidate
    except torch.linalg.LinAlgError:
        return


def _valid(candidate: tuple[Tensor, Tensor] | None, max_tilt: float) -> bool:
    if candidate is None:
        return False
    projector, row_span = candidate
    tol = max(1e-12, 16 * torch.finfo(projector.dtype).eps)
    return bool(
        projector.isfinite().all()
        & row_span.isfinite().all()
        & ((projector @ projector - projector).norm() < tol)
        & ((projector.trace() - 2).abs() < tol)
        & ((projector - projector.mT).norm() <= math.sqrt(2) * (max_tilt + tol))
    )


def fit_candidate(
    centered: Tensor, gram: Tensor, identity: Tensor, max_tilt: float,
) -> tuple[Tensor, Tensor] | None:
    """Return the first feasible whole-input proposal and a basis of its row space."""
    return next(fit_candidates(centered, gram, identity, max_tilt), None)
