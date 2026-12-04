"""Bounded oblique decomposition with scheduled zero-tilt rank-one orthogonal exchanges."""

from __future__ import annotations

from functools import partial
from typing import Callable

import torch
from torch import Tensor

from ._geometry import _ObliqueModule, _clip_tilt, _qr_pos, _split, _validated_step_size
from ._global_probe import fit_candidate
from ._isa_objectives import _PreparedISA, hsic, radial

DEFAULT_PROBE_INTERVAL = 8
DEFAULT_PROBE_CANDIDATES = 8
MAX_PROBE_DELAY_FACTOR = 8
_FIT_STEPS = 80


def _exchange_basis(u: Tensor, a: Tensor, b: Tensor) -> Tensor:
    return u + torch.outer(b - a, u.mT @ a)


def _rotate_exchange(a: Tensor, b: Tensor, z: Tensor) -> Tensor:
    """Apply the quarter turn a -> b, b -> -a without forming its matrix."""
    return z + torch.outer(b - a, a @ z) - torch.outer(a + b, b @ z)


def _projector(theta: Tensor) -> Tensor:
    u = theta[0]
    return (u if len(theta) == 1 else u + theta[1]) @ u.mT


class _OriginalLd(_ObliqueModule):
    """Original v6 Ld retained as an experimental control."""

    _refine_rejected_swap = None

    def __init__(self, basis: Tensor, max_tilt: float = 0.0) -> None:
        super().__init__(basis, max_tilt)
        self._reset_probe_clock()

    def _reset_probe_clock(self) -> None:
        self._probe_delay = DEFAULT_PROBE_INTERVAL
        self._probe_wait = self._probe_delay - 1

    def _on_weights_loaded(self) -> None:
        self._reset_probe_clock()

    @torch.no_grad()
    def step_(
        self,
        h: Tensor,
        objective: Callable[[Tensor, Tensor], Tensor],
        *,
        step_size: float,
        probe: bool,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Update in place and return the entry loss for a single step.

        Ordinary steps validate finiteness and manifold feasibility of the proposed tensor without
        re-evaluating ``objective`` (`1F/1B`), so domain-restricted objectives that turn non-finite at
        a finite next state surface on the subsequent step's entry check (`1F/0B`). When ``probe=True``
        and the schedule is due, the original sweep scores ``cand_loc`` plus 1 (`d=2, r=1`) or 8
        zero-tilt rank-one replacements (`3F/1B` or at most `10F/1B`). Public ``Ld`` may refine one
        finite rejected candidate when the sweep misses, adding at most `2F/1B` (`5F/2B` or
        `12F/2B` total). A non-finite local baseline is returned without committing (`2F/1B`).

        Complete external backward passes depending on prior ``forward(h)`` outputs before
        calling ``step_``.
        """
        step_size = _validated_step_size(step_size, probe)
        h = h.detach()

        def loss_fn(theta: Tensor) -> Tensor:
            return objective(*_split(h, theta))

        return _step_with_loss(self, loss_fn, step_size, probe, generator)


def _step_with_loss(
    model: _OriginalLd,
    loss_fn: Callable[[Tensor], Tensor],
    step_size: float,
    probe: bool,
    generator: torch.Generator | None,
) -> Tensor:
    cur, cand_loc = model._propose(loss_fn, step_size)
    if cand_loc is None:
        return cur

    if model._probe_wait > 0:
        model._probe_wait -= 1
        due = False
    else:
        due = probe

    won, best = False, cand_loc
    if due:
        base_val = loss_fn(cand_loc).detach()
        if not bool(base_val.isfinite().item()):
            return base_val
        best_v = base_val
        u_loc = cand_loc[0]
        zero_tilt = None if len(cand_loc) == 1 else torch.zeros_like(u_loc)
        d, r = u_loc.shape
        count = 1 if (d == 2 and r == 1) else DEFAULT_PROBE_CANDIDATES
        eps = torch.finfo(u_loc.dtype).eps
        refine = model._refine_rejected_swap
        rejected, rejected_v = None, None
        for _ in range(count):
            xi = torch.randn(d, dtype=u_loc.dtype, device=u_loc.device, generator=generator)
            zeta = torch.randn(d, dtype=u_loc.dtype, device=u_loc.device, generator=generator)
            a = u_loc @ (u_loc.mT @ xi)
            b = zeta - u_loc @ (u_loc.mT @ zeta)
            na, nb = a.norm(), b.norm()
            if not (bool(na.isfinite().item()) and bool(nb.isfinite().item())):
                continue
            if na <= eps * xi.norm() or nb <= eps * zeta.norm():
                continue
            a, b = a / na, b / nb
            u_c, _ = _qr_pos(_exchange_basis(u_loc, a, b))
            if not bool(u_c.isfinite().all().item()):
                continue
            c_th = u_c.unsqueeze(0) if zero_tilt is None else torch.stack((u_c, zero_tilt))
            tv = loss_fn(c_th).detach()
            if not bool(tv.isfinite().item()):
                continue
            if tv < best_v:
                best, best_v, won = c_th, tv, True
            elif refine is not None and not won and (rejected_v is None or tv < rejected_v):
                rejected, rejected_v = (a, b), tv
        if refine is not None and not won and rejected is not None:
            joint = refine(loss_fn, u_loc, *rejected, step_size)
            if joint is not None:
                tv = loss_fn(joint).detach()
                if bool(tv.isfinite().item()) and tv < base_val:
                    best, won = joint, True
        model._probe_delay = (
            DEFAULT_PROBE_INTERVAL
            if won
            else min(2 * model._probe_delay, MAX_PROBE_DELAY_FACTOR * DEFAULT_PROBE_INTERVAL)
        )
        model._probe_wait = model._probe_delay - 1

    model._commit(best, zero_vel=won)
    return cur


def _finish_fit(
    model: _OriginalLd,
    h: Tensor,
    objective: Callable[[Tensor, Tensor], Tensor],
    prepared: _PreparedISA,
) -> Tensor:
    incumbent = _projector(model.theta)
    proposal = fit_candidate(prepared.centered, prepared.gram, prepared.identity, model.max_tilt)
    if proposal is None:
        return prepared(incumbent).detach()
    projection, row_span = proposal
    u, _ = _qr_pos(row_span)
    if len(model.theta) == 1:
        candidate = u.unsqueeze(0)
    else:
        t = projection @ u - u
        t = _clip_tilt(t - u @ (u.mT @ t), model.max_tilt)
        candidate = torch.stack((u, t))
    candidate_projector = _projector(candidate)
    if not torch.allclose(candidate_projector, projection, atol=1e-12, rtol=0):
        return prepared(incumbent).detach()

    a = h @ candidate_projector
    candidate_loss = objective(a, h - a)
    if not bool(candidate_loss.isfinite()):
        return prepared(incumbent).detach()
    a = h @ incumbent
    incumbent_loss = objective(a, h - a)
    if bool(incumbent_loss.isfinite() & (candidate_loss < incumbent_loss)):
        model._commit(candidate, zero_vel=True)
        return candidate_loss.detach()
    return incumbent_loss.detach()


class _JointLd(_OriginalLd):
    """Experimental Ld with one direction-and-tilt correction after a missed probe."""

    @torch.no_grad()
    def _refine_rejected_swap(self, loss_fn, u, a, b, step_size):
        d, r = u.shape
        if d == 2 and r == 1 and self.max_tilt == 0:
            return None

        ta = a.detach().requires_grad_()
        tb = b.detach().requires_grad_()
        tilt = torch.zeros_like(u, requires_grad=True) if self.max_tilt > 0 else None
        coordinates = (ta, tb) if tilt is None else (ta, tb, tilt)
        with torch.enable_grad():
            w = _exchange_basis(u, ta, tb)
            seed = w.unsqueeze(0) if tilt is None else torch.stack((w, _rotate_exchange(ta, tb, tilt)))
            seed_loss = loss_fn(seed)
        if not seed_loss.requires_grad or not bool(seed_loss.isfinite().item()):
            return None
        raw = torch.autograd.grad(seed_loss, coordinates, allow_unused=True)
        gradients = tuple(torch.zeros_like(x) if g is None else g for x, g in zip(coordinates, raw))
        if not all(bool(g.isfinite().all().item()) for g in gradients):
            return None

        ga, gb = gradients[:2]
        ga = u @ (u.mT @ ga) - a * (a @ ga) if r > 1 else torch.zeros_like(a)
        gb = gb - u @ (u.mT @ gb) - b * (b @ gb) if d - r > 1 else torch.zeros_like(b)
        next_tilt = None
        if tilt is not None:
            gt = gradients[2]
            next_tilt = -step_size * (gt - u @ (u.mT @ gt))
            norm = next_tilt.norm()
            if not bool(norm.isfinite().item()):
                return None
            next_tilt = next_tilt * (self.max_tilt / norm.clamp_min(self.max_tilt))
        if not (bool(ga.any()) or bool(gb.any()) or (next_tilt is not None and bool(next_tilt.any()))):
            return None

        return self._retract_exchange(u, a - step_size * ga, b - step_size * gb, next_tilt)

    def _retract_exchange(self, u, a, b, tilt):
        na, nb = a.norm(), b.norm()
        if not bool(na.isfinite() & nb.isfinite() & (na > 0) & (nb > 0)):
            return None
        a, b = a / na, b / nb
        new_u = _exchange_basis(u, a, b)
        q, _ = _qr_pos(new_u)
        if tilt is None:
            candidate = q.unsqueeze(0)
        else:
            # QR changes the basis of the same row space. Transfer the tilt to that basis.
            t = _rotate_exchange(a, b, tilt) @ (new_u.mT @ q)
            t = t - q @ (q.mT @ t)
            norm = t.norm()
            if not bool(norm.isfinite().item()):
                return None
            candidate = torch.stack((q, t * (self.max_tilt / norm.clamp_min(self.max_tilt))))
        return candidate if bool(candidate.isfinite().all().item()) else None


class Ld(_JointLd):
    """Bounded oblique decomposition with rank-one probes and one joint correction after a miss."""

    @torch.no_grad()
    def _refine_rejected_swap(self, loss_fn, u, a, b, step_size):
        # At zero tilt, Y = X, so the old restricted step already solves the same problem.
        if self.max_tilt == 0:
            return super()._refine_rejected_swap(loss_fn, u, a, b, step_size)

        w = _exchange_basis(u, a, b)
        seed = torch.stack((w, torch.zeros_like(w))).requires_grad_()
        with torch.enable_grad():
            seed_loss = loss_fn(seed)
        if not seed_loss.requires_grad or not bool(seed_loss.isfinite().item()):
            return None
        (raw,) = torch.autograd.grad(seed_loss, (seed,), allow_unused=True)
        if raw is None or not bool(raw.isfinite().all().item()):
            return None

        g_w, g_t = step_size * raw
        g_t = g_t - w @ (w.mT @ g_t)
        p = u.mT @ a

        def axis_components(matrix):
            # The two allowed horizontal modes are a × kept rows and kept complement × b.
            outgoing = matrix.mT @ a
            incoming = matrix @ p
            return outgoing - p * (p @ outgoing), incoming - u @ (u.mT @ incoming) - b * (b @ incoming)

        old_out, old_in = axis_components(g_w)
        old_x = torch.outer(a, old_out) + torch.outer(old_in, p)
        out, inc = axis_components(g_w - g_t)
        x = torch.outer(a, out) + torch.outer(inc, p)
        radius = torch.stack((old_x, old_x + g_t)).norm()
        direction_norm = torch.stack((x, g_t)).norm()
        if not bool(radius.isfinite() & direction_norm.isfinite() & (radius > 0) & (direction_norm > 0)):
            return None

        scale = radius / direction_norm
        next_tilt = _rotate_exchange(b, a, scale * (x - g_t))
        norm = next_tilt.norm()
        if not bool(norm.isfinite().item()):
            return None
        next_tilt = next_tilt * (self.max_tilt / norm.clamp_min(self.max_tilt))
        return self._retract_exchange(u, a + scale * (w @ out), b - scale * inc, next_tilt)


@torch.no_grad()
def fit_(
    model: Ld,
    h: Tensor,
    objective: Callable[[Tensor, Tensor], Tensor],
    *,
    step_size: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Run up to 80 updates on fixed observations and return the detached endpoint loss.

    Direct use of HSIC or radial loss with CPU float64 four-column inputs and
    rank two lets ``Ld`` prepare the analytic score once and compare one feasible
    whole-input candidate after the updates.
    """
    step_size = _validated_step_size(step_size, True)
    h = h.detach()
    prepared = None
    if (
        type(model) is Ld
        and (objective is hsic or objective is radial)
        and h.ndim == 2 and h.shape[1] == 4 and len(h) >= 2
        and model.theta.shape[-2:] == (4, 2)
        and h.dtype == model.theta.dtype == torch.float64
        and h.device == model.theta.device and h.device.type == "cpu"
    ):
        prepared = objective.prepare(h)

        def loss_fn(theta: Tensor) -> Tensor:
            return prepared(_projector(theta))

        update = partial(_step_with_loss, model, loss_fn, step_size, True, generator)
    else:
        update = partial(model.step_, h, objective, step_size=step_size, probe=True, generator=generator)

    for _ in range(_FIT_STEPS):
        if not bool(update().isfinite()):
            break
    else:
        if prepared is not None:
            return _finish_fit(model, h, objective, prepared)

    if prepared is not None:
        return prepared(_projector(model.theta)).detach()
    return objective(*_split(h, model.theta)).detach()


_DisplacementLd = Ld
