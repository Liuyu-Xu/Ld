"""Data-induced curvature modes and a single bounded BB refinement."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor, nn

from ._geometry import _clip_tilt, _init_oblique_state, _projector, _qr_pos, _split, _validated_step_size
from ._isa_objectives import hsic, radial
from .ldes import _better, _relax, _score


class LdE(nn.Module):
    """Split the last axis using characteristic-function curvature and a scalar loss."""

    def __init__(self, basis: Tensor, max_tilt: float = 0.0) -> None:
        super().__init__()
        state, self.max_tilt = _init_oblique_state(basis, max_tilt)
        self.theta = nn.Parameter(state)
        self.register_buffer("last_step", torch.zeros_like(state))

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Return the differentiable split (A, B) with A + B = H."""
        return _split(h, self.theta)

    @torch.no_grad()
    def fit_(
        self,
        h: Tensor,
        objective: Callable[[Tensor, Tensor], Tensor],
        step_size: float,
        *,
        probe: bool = True,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Choose one start, refine it for up to 25 BB steps and return the committed loss.

        Set probe=False to refine only the current state. The spectral directions
        come from the observations, so generator is accepted but never advanced.
        """
        step_size = _validated_step_size(step_size, probe)
        h = h.detach()
        start = self.theta.detach()
        d, rank = start.shape[-2:]

        def original(theta):
            return objective(*_split(h, theta))

        if not bool(h.isfinite().all()):
            return _score(original, start).detach()

        loss = original
        if ((objective is hsic or objective is radial) and d == 2 * rank
                and h.ndim == 2 and h.shape[1] == d and len(h) >= 2
                and h.dtype == start.dtype == torch.float64
                and h.device == start.device and h.device.type == "cpu"):
            prepared = objective.prepare(h)

            def loss(theta):
                return prepared(_projector(theta))

        initial = _score(loss, start).detach()
        seed, lowest = start, initial
        if probe:
            for candidate in _curvature_candidates(h, rank, self.max_tilt):
                score = _score(loss, candidate).detach()
                if _better(score, lowest):
                    seed, lowest = candidate, score
        if not bool(lowest.isfinite()):
            return initial if loss is original else _score(original, start).detach()

        history = self.last_step.detach() if seed is start else torch.zeros_like(seed)
        best, impulse, value, _ = _relax(seed, history, loss, step_size, self.max_tilt, steps=25)
        if loss is not original:
            initial = _score(original, start).detach()
            if best is not start:
                value = _score(original, best).detach()
        if best is start or not _better(value, initial):
            return initial
        self.theta.copy_(best)
        self.last_step.copy_(impulse)
        return value


@torch.no_grad()
def _curvature_candidates(h: Tensor, rank: int, max_tilt: float) -> list[Tensor]:
    """Whiten the pooled observations and lift two low-energy modes to feasible states."""
    if h.ndim < 2 or h.shape[-1] > 12:
        return []
    x = h.reshape(-1, h.shape[-1]).to(torch.float64)
    n, d = x.shape
    if n <= d:
        return []
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.mT @ x) / n
    if not bool(cov.isfinite().all()):
        return []
    try:
        vals, vecs = torch.linalg.eigh(cov)
        if not bool(vals[0] > 4 * torch.finfo(x.dtype).eps * vals[-1]):
            return []
        w = (vecs * vals.rsqrt()) @ vecs.mT
        winv = (vecs * vals.sqrt()) @ vecs.mT
        modes = _curvature_modes(x @ w)
        subspaces = list(modes[:, :, -rank:])
        if 2 * rank != d:
            subspaces.extend(modes[:, :, :rank])

        states = []
        for v in subspaces:
            p = (w @ v) @ (winv @ v).mT
            state = _bounded_state(p, rank, max_tilt).to(h.dtype)
            if bool(state.isfinite().all()):
                states.append(state)
        return states
    except torch.linalg.LinAlgError:
        # The current state remains a valid starting point if a factorization fails.
        return []


def _curvature_modes(z: Tensor) -> Tensor:
    """Return the ordered eigenbases of the two lowest commutator modes."""
    n, d = z.shape
    norms = z.norm(dim=1)
    valid = norms > 1e-12
    points, lengths = z[valid], norms[valid]
    if not len(points):
        return z.new_empty((0, d, d))
    m = min(len(points), max(64, 65536 // len(points)))
    if len(points) > m:
        indices = torch.linspace(0, len(points) - 1, m, device=z.device).long()
        selected = lengths.argsort()[indices]
        points, lengths = points[selected], lengths[selected]
    rays = math.sqrt(2.0) * (points / lengths[:, None])

    # All observations contribute to each moment. The complex product is bilinear.
    phases = torch.exp(1j * (z @ rays.mT))
    phi = phases.mean(dim=0)
    mu = (phases.mT @ z.to(phases.dtype)) / n
    outer = (z[:, :, None] * z[:, None, :]).flatten(1)
    second = (phases.mT @ outer.to(phases.dtype)).reshape(m, d, d) / n
    c = phi[:, None, None] * second - mu[:, :, None] * mu[:, None, :]
    blocks = torch.cat((c.real, c.imag))
    blocks = (blocks + blocks.mT) * 0.5 / math.sqrt(m)

    # Orthonormal basis of traceless symmetric matrices, with Helmert diagonals.
    eye = torch.eye(d, dtype=z.dtype, device=z.device)
    i, j = torch.triu_indices(d, d, offset=1, device=z.device)
    pairs = eye[i, :, None] * eye[j, None, :]
    diagonal = z.new_zeros(d - 1, d)
    for k in range(1, d):
        diagonal[k - 1, :k] = 1
        diagonal[k - 1, k] = -k
    diagonal = diagonal / diagonal.norm(dim=1, keepdim=True)
    basis = torch.cat(((pairs + pairs.mT) / math.sqrt(2.0), torch.diag_embed(diagonal)))

    # The lower triangle contributes the same squared norm as the upper one.
    products = basis[None] @ blocks[:, None]
    comm = (products - products.mT)[:, :, i, j].transpose(1, 2).reshape(-1, len(basis))
    vectors = torch.linalg.eigh(2.0 * (comm.mT @ comm)).eigenvectors
    modes = (vectors[:, :2].mT @ basis.flatten(1)).reshape(-1, d, d)
    return torch.linalg.eigh(0.5 * (modes + modes.mT)).eigenvectors


def _bounded_state(p: Tensor, rank: int, cap: float) -> Tensor:
    """Clip the involution 2P - I symmetrically under P <-> I - P, then recover U, T."""
    skew = p - p.mT
    tilt = float(skew.norm()) / math.sqrt(2.0)
    if tilt > cap:
        scale = cap / tilt
        eye = torch.eye(len(p), dtype=p.dtype, device=p.device)
        sym = p + p.mT - eye
        s, v = torch.linalg.eigh(0.5 * (sym + sym.mT))
        clipped = s.sign() * (1.0 + scale**2 * (s.square() - 1.0)).clamp_min(0.0).sqrt()
        p = 0.5 * (eye + (v * clipped) @ v.mT + scale * skew)
    u, _ = _qr_pos(torch.linalg.svd(p).Vh[:rank].mT)
    if cap == 0.0:
        return u.unsqueeze(0)
    t = p @ u - u
    return torch.stack((u, _clip_tilt(t - u @ (u.mT @ t), cap)))
