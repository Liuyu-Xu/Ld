"""Bounded oblique decomposition with scheduled zero-tilt rank-one orthogonal exchanges."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

import torch
from torch import Tensor, nn

from ._geometry import (
    _center,
    _clip_tilt,
    _commit_step,
    _init_oblique_state,
    _load_oblique_state_dict,
    _propose_step,
    _qr_pos,
    _split,
    _validated_step_size,
)
from ._global_probe import fit_candidates
from ._isa_objectives import _PreparedISA, hsic, radial

DEFAULT_PROBE_INTERVAL = 8
DEFAULT_PROBE_CANDIDATES = 8
MAX_PROBE_DELAY_FACTOR = 8
_FIT_STEPS = 80
_FIT_STOP_FIRST_STEP = 12
_FIT_STOP_DISPLACEMENT = 2e-4


def _exchange_basis(u: Tensor, a: Tensor, b: Tensor) -> Tensor:
    return u + torch.outer(b - a, u.mT @ a)


def _rotate_exchange(a: Tensor, b: Tensor, z: Tensor) -> Tensor:
    """Apply the quarter turn a -> b, b -> -a without forming its matrix."""
    return z + torch.outer(b - a, a @ z) - torch.outer(a + b, b @ z)


def _projector(theta: Tensor) -> Tensor:
    u = theta[0]
    return (u if len(theta) == 1 else u + theta[1]) @ u.mT


class Ld(nn.Module):
    """Bounded decomposition with scheduled exchanges and one correction after a miss."""

    def __init__(self, basis: Tensor, max_tilt: float = 0.0) -> None:
        super().__init__()
        state, self.max_tilt = _init_oblique_state(basis, max_tilt)
        self.theta = nn.Parameter(state)
        self.register_buffer("last_step", torch.zeros_like(state))
        self._probe_delay = DEFAULT_PROBE_INTERVAL
        self._probe_wait = DEFAULT_PROBE_INTERVAL - 1

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Return the differentiable bounded split (A, B) with A + B = H."""
        return _split(h, self.theta)

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False):
        previous = getattr(self, "_strict_load", None)
        self._strict_load = bool(strict)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        finally:
            if previous is None:
                del self._strict_load
            else:
                self._strict_load = previous

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        if _load_oblique_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        ):
            self._probe_delay = DEFAULT_PROBE_INTERVAL
            self._probe_wait = DEFAULT_PROBE_INTERVAL - 1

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
        """Fit in place for up to 80 updates and return the detached endpoint loss.

        CPU float64 four-column rank-two fits can cache analytic HSIC or radial loss.
        Probes enable scheduled exchanges and ordered whole-input proposals scored
        by the original objective. Prepared fits with probes enabled may stop
        after two small committed steps.

        Complete external backward passes depending on prior ``forward(h)`` outputs before
        calling ``fit_``.
        """
        step_size = _validated_step_size(step_size, probe)
        h = h.detach()

        four_columns = h.ndim == 2 and h.shape[1] == 4 and len(h) >= 2 and self.theta.shape[-2:] == (4, 2)
        prepared = None
        if (
            four_columns and (objective is hsic or objective is radial)
            and h.dtype == self.theta.dtype == torch.float64
            and h.device == self.theta.device and h.device.type == "cpu"
        ):
            prepared = objective.prepare(h)

            def loss_fn(theta: Tensor) -> Tensor:
                return prepared(_projector(theta))
        else:
            def loss_fn(theta: Tensor) -> Tensor:
                return objective(*_split(h, theta))

        check_displacement = prepared is not None and probe
        small_steps = 0
        for step in range(1, _FIT_STEPS + 1):
            before = self.theta.clone() if check_displacement and step >= _FIT_STOP_FIRST_STEP else None
            value = _step_with_loss(self, loss_fn, step_size, probe, generator)
            if not bool(value.isfinite()):
                break
            if before is not None:
                small = bool((self.theta - before).norm() < _FIT_STOP_DISPLACEMENT)
                small_steps = small_steps + 1 if small else 0
                if small_steps == 2:
                    break
        if four_columns and probe:
            return _finish_fit(self, h, objective, prepared)
        return objective(*_split(h, self.theta)).detach()


@torch.no_grad()
def _refine_rejected_swap(loss_fn, u, a, b, step_size, max_tilt):
    if u.shape == (2, 1) and max_tilt == 0:
        return None

    w = _exchange_basis(u, a, b)
    seed = w.unsqueeze(0) if max_tilt == 0 else torch.stack((w, torch.zeros_like(w)))
    seed.requires_grad_()
    with torch.enable_grad():
        seed_loss = loss_fn(seed)
    if not seed_loss.requires_grad or not bool(seed_loss.isfinite()):
        return None
    (raw,) = torch.autograd.grad(seed_loss, seed, allow_unused=True)
    if raw is None or not bool(raw.isfinite().all()):
        return None

    g_w = step_size * raw[0]
    p = u.mT @ a

    def axis_components(matrix):
        outgoing = matrix.mT @ a
        incoming = matrix @ p
        return outgoing - p * (p @ outgoing), incoming - u @ (u.mT @ incoming) - b * (b @ incoming)

    if max_tilt == 0:
        out, inc = axis_components(g_w)
        if not (bool(out.any()) or bool(inc.any())):
            return None
        return _retract_exchange(u, a + u @ out, b - inc, None, max_tilt)

    g_t = step_size * raw[1]
    g_t = g_t - w @ (w.mT @ g_t)
    old_out, old_in = axis_components(g_w)
    old_x = torch.outer(a, old_out) + torch.outer(old_in, p)
    out, inc = axis_components(g_w - g_t)
    x = torch.outer(a, out) + torch.outer(inc, p)
    radius = torch.stack((old_x, old_x + g_t)).norm(dtype=torch.float64)
    norm = torch.stack((x, g_t)).norm(dtype=torch.float64)
    if not bool(radius.isfinite() & norm.isfinite() & (radius > 0) & (norm > 0)):
        return None
    scale = radius / norm
    next_tilt = _rotate_exchange(b, a, scale * (x - g_t))
    return _retract_exchange(u, a + scale * (u @ out), b - scale * inc, next_tilt, max_tilt)


def _step_with_loss(
    model,
    loss_fn: Callable[[Tensor], Tensor],
    step_size: float,
    probe: bool,
    generator: torch.Generator | None,
    *,
    refine: bool = True,
) -> Tensor:
    cur, cand_loc = _propose_step(model.theta, model.last_step, model.max_tilt, loss_fn, step_size)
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
            elif refine and not won and (rejected_v is None or tv < rejected_v):
                rejected, rejected_v = (a, b), tv
        if refine and not won and rejected is not None:
            joint = _refine_rejected_swap(loss_fn, u_loc, *rejected, step_size, model.max_tilt)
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

    _commit_step(model.theta, model.last_step, best, zero_vel=won)
    return cur


def _finish_fit(
    model: Ld,
    h: Tensor,
    objective: Callable[[Tensor, Tensor], Tensor],
    prepared: _PreparedISA | None,
) -> Tensor:
    incumbent_loss = objective(*_split(h, model.theta)).detach()
    if prepared is None:
        centered = _center(h.to(device="cpu", dtype=torch.float64))
        gram = centered.mT @ centered
        identity = torch.eye(4, dtype=centered.dtype, device=centered.device)
    else:
        centered, gram, identity = prepared.centered, prepared.gram, prepared.identity

    precision = 16 * torch.finfo(model.theta.dtype).eps
    for projection, row_span in fit_candidates(centered, gram, identity, model.max_tilt):
        projection = projection.to(model.theta)
        row_span = row_span.to(model.theta)
        magnitude = projection.abs().amax()
        if not bool(magnitude.isfinite() & row_span.isfinite().all()):
            continue
        atol = max(1e-12, precision * max(1.0, float(magnitude)))
        u, _ = _qr_pos(row_span)
        if len(model.theta) == 1:
            candidate = u.unsqueeze(0)
        else:
            t = projection @ u - u
            t = _clip_tilt(t - u @ (u.mT @ t), model.max_tilt)
            candidate = torch.stack((u, t))
        if not torch.allclose(_projector(candidate), projection, atol=atol, rtol=0):
            continue
        loss = objective(*_split(h, candidate)).detach()
        if bool(loss.isfinite() & (~incumbent_loss.isfinite() | (loss < incumbent_loss))):
            _commit_step(model.theta, model.last_step, candidate, zero_vel=True)
            return loss
    return incumbent_loss


def _retract_exchange(u, a, b, tilt, cap):
    a64, b64 = a.to(torch.float64), b.to(torch.float64)
    na, nb = a64.norm(), b64.norm()
    if not bool(na.isfinite() & nb.isfinite() & (na > 0) & (nb > 0)):
        return None
    a, b = (a64 / na).to(a.dtype), (b64 / nb).to(b.dtype)
    new_u = _exchange_basis(u, a, b)
    q, _ = _qr_pos(new_u)
    if tilt is None:
        candidate = q.unsqueeze(0)
    else:
        # Transfer the tilt through the exchange and its QR basis change.
        t = _rotate_exchange(a, b, tilt) @ (new_u.mT @ q)
        t = t - q @ (q.mT @ t)
        if not bool(t.isfinite().all()):
            return None
        candidate = torch.stack((q, _clip_tilt(t, cap)))
    return candidate if bool(candidate.isfinite().all()) else None
