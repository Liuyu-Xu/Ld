"""Frozen bounded oblique splits selected from supplied candidates."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import torch
from torch import Tensor, nn

from ._geometry import _center


class NoFeasibleAnchor(ValueError):
    """No candidate was both geometrically feasible and finite under the objective."""

    def __init__(self, candidate_count: int, feasible_count: int, clipped_count: int) -> None:
        self.candidate_count = candidate_count
        self.feasible_count = feasible_count
        self.clipped_count = clipped_count
        super().__init__(f"No finite-scoring anchor among {feasible_count}/{candidate_count} feasible candidates")


def _projector_tilt(p: Tensor, rank: int) -> float | None:
    # For an idempotent matrix, trace is rank and ||P-P.T||_F = sqrt(2) ||T||_F.
    # The skew part remains accurate near zero tilt, unlike ||P||_F^2 - rank.
    tol = min(1e-4, 32 * p.shape[0] * torch.finfo(p.dtype).eps)
    x = p.to(torch.float64)
    tilt = float((x - x.mT).norm()) / math.sqrt(2)
    if not math.isfinite(tilt):
        return None
    if abs(float(x.trace()) - rank) > tol:
        return None
    residual = float((x @ x - x).norm())
    if not math.isfinite(residual) or residual > tol * max(1.0, float(x.norm())):
        return None
    return tilt


def _tilt_coordinates(p: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    u = torch.linalg.svd(p).Vh[:rank].mT
    t = p @ u - u
    # Remove the roundoff component along the basis.
    return u, t - u @ (u.mT @ t)


def _clip_tilt(t: Tensor, cap: float) -> Tensor:
    length = float(torch.linalg.vector_norm(t, dtype=torch.float64))
    return t * (cap / length) if length > cap else t


class OneShotLd(nn.Module):
    """Select a bounded projector by the original loss and freeze it."""

    def __init__(self, projector: Tensor) -> None:
        super().__init__()
        self.register_buffer("projector", projector.detach().clone().contiguous())

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        a = h @ self.projector
        return a, h - a

    @classmethod
    def fit(
        cls,
        h: Tensor,
        candidates: Iterable[Tensor],
        objective: Callable[[Tensor, Tensor], Tensor],
        *,
        rank: int,
        max_tilt: float,
    ) -> OneShotLd:
        """Bound the candidates and select by the original loss without backpropagation."""
        return cls._fit(h, candidates, objective, rank=rank, max_tilt=max_tilt, energy_inputs=None)

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def _fit(
        cls,
        h: Tensor,
        candidates: Iterable[Tensor],
        objective: Callable[[Tensor, Tensor], Tensor],
        *,
        rank: int,
        max_tilt: float,
        energy_inputs: Callable[[Tensor], tuple[Tensor, ...]] | None,
    ) -> OneShotLd:
        if h.ndim < 2 or h.numel() == 0 or h.dtype not in (torch.float32, torch.float64):
            raise ValueError("h must contain nonempty float32/float64 observations")
        if not torch.isfinite(h).all():
            raise ValueError("observations must be finite")
        d = h.shape[-1]
        if type(rank) is not int or not 0 < rank < d:
            raise ValueError("rank must be an integer strictly between zero and the input dimension")
        if not math.isfinite(max_tilt) or max_tilt < 0:
            raise ValueError("max_tilt must be finite and nonnegative")
        h = h.detach()

        def score(x: Tensor, a: Tensor) -> Tensor:
            value = objective(a, x - a)
            if not isinstance(value, Tensor) or value.ndim != 0 or not value.is_floating_point():
                raise ValueError("objective must return a real scalar tensor")
            return value

        count = feasible = clipped = 0
        best_index = -1
        anchor = None
        anchor_coords = None
        best_loss = math.inf
        for index, candidate in enumerate(candidates):
            count += 1
            p = torch.as_tensor(candidate, device=h.device)
            if p.shape != (d, d) or p.is_complex():
                continue
            p = p.detach().to(dtype=h.dtype)
            tilt = _projector_tilt(p, rank)
            if tilt is None:
                continue
            coords = None
            if tilt > max_tilt:
                u, t = _tilt_coordinates(p, rank)
                t = _clip_tilt(t, max_tilt)
                p = (u + t) @ u.mT
                coords = (u, t)
                clipped += 1
            feasible += 1
            loss = float(score(h, h @ p))
            if math.isfinite(loss) and loss < best_loss:
                anchor, best_index, best_loss = p.clone(), index, loss
                anchor_coords = coords
        if anchor is None:
            raise NoFeasibleAnchor(count, feasible, clipped)

        chosen, final_loss = anchor, best_loss
        if energy_inputs is not None and max_tilt > 0:
            if h.is_inference():
                h = h.clone()
            u, t = anchor_coords if anchor_coords is not None else _tilt_coordinates(anchor, rank)
            inputs = energy_inputs(h)
            with torch.enable_grad():
                param = t.detach().requires_grad_()
                values = [score(x, (x @ (u + param)) @ u.mT) for x in inputs]
                energy = sum(value / len(inputs) for value in values)
                g = None
                if energy.requires_grad and torch.isfinite(energy):
                    g, = torch.autograd.grad(energy, param, allow_unused=True)
            if g is not None:
                direction = u @ (u.mT @ g) - g
                length = direction.norm()
                if torch.isfinite(length) and length > 0:
                    n = h.numel() // d
                    tilt = _clip_tilt(t + (direction / length) / math.sqrt(n), max_tilt)
                    proposal = (u + tilt) @ u.mT
                    loss = float(score(h, h @ proposal))
                    if math.isfinite(loss) and loss < best_loss:
                        chosen, final_loss = proposal, loss

        model = cls(chosen)
        model.anchor_index, model.anchor_loss = best_index, best_loss
        model.candidate_count, model.feasible_count = count, feasible
        model.clipped_count = clipped
        model.train_loss, model.accepted = final_loss, final_loss < best_loss
        return model


class OneShotLdEs(OneShotLd):
    """Generate the sole tilt proposal from an antithetic input-perturbation energy."""

    @classmethod
    def fit(
        cls,
        h: Tensor,
        candidates: Iterable[Tensor],
        objective: Callable[[Tensor, Tensor], Tensor],
        *,
        rank: int,
        max_tilt: float,
        generator: torch.Generator | None = None,
    ) -> OneShotLdEs:
        """Select a bounded projector and propose one perturbation-energy correction."""
        return cls._fit(h, candidates, objective, rank=rank, max_tilt=max_tilt,
                        energy_inputs=lambda x: cls._energy_inputs(x, generator))

    @staticmethod
    def _energy_inputs(h: Tensor, generator: torch.Generator | None) -> tuple[Tensor, ...]:
        flat = h.reshape(-1, h.shape[-1])
        n, d = flat.shape
        signal = _center(flat).norm()
        if n < 2 or not (torch.isfinite(signal) and signal > 0):
            return (h,)
        z = _center(torch.randn(flat.shape, dtype=h.dtype, device=h.device, generator=generator))
        length = z.norm()
        if not (torch.isfinite(length) and length > 0):
            return (h,)
        eps = (min(1.0, math.sqrt(d / n)) * signal * (z / length)).reshape_as(h)
        plus, minus = h + eps, h - eps
        if not (torch.isfinite(plus).all() and torch.isfinite(minus).all()):
            return (h,)
        return plus, minus
