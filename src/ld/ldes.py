"""Bounded oblique decomposition with safeguarded BB relaxation and rank-one exchanges."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Callable

import torch
from torch import Tensor, nn

from ._geometry import (
    _clip_tilt,
    _commit_step,
    _init_oblique_state,
    _load_oblique_state_dict,
    _project_tangent,
    _propose_step,
    _qr_pos,
    _split,
    _validated_step_size,
)
from ._isa_objectives import hsic, radial
from .decomposition import _FIT_STEPS, _exchange_basis, _projector


_INITIAL_STEPS, _EXCITED_STEPS, _FINAL_STEPS = 40, 12, 16
_STEP_RADIUS = 0.6
_MIN_GROUP_DISTANCE = 0.7


def _score(loss, theta):
    value = loss(theta)
    if not isinstance(value, Tensor) or value.ndim != 0 or not value.is_floating_point():
        raise ValueError("objective must return a real scalar tensor")
    return value


def _better(new, old):
    return bool(new.isfinite() & (~old.isfinite() | (new < old)))


def _effective_grad(theta, raw, cap):
    u = theta[0].to(torch.float64)
    raw = raw.to(torch.float64)
    g = _project_tangent(u, raw)
    if len(theta) == 1:
        return g
    t = theta[1].to(torch.float64)
    g[0] -= t @ (raw[1].mT @ u)
    length = float(t.norm())
    if length > 0 and length >= cap * (1.0 - 1e-6):
        normal = t / length
        outward = float((normal * g[1]).sum())
        if outward < 0:
            g[1] -= outward * normal
    return g


def _bb_step(s, y, step, base, previous):
    s_norm, y_norm = float(s.norm()), float(y.norm())
    if s_norm == 0 or y_norm == 0 or not math.isfinite(s_norm + y_norm):
        return previous
    cosine = float(((s / s_norm) * (y / y_norm)).sum())
    if cosine <= 1e-12:
        return min(16 * base, max(1.6 * previous, 2 * base))
    scale = s_norm / y_norm
    proposed = scale / cosine if step % 2 else scale * cosine
    return max(0.1 * base, min(16 * base, proposed))


def _retract(theta, displacement, cap):
    raw = (theta.to(displacement) + displacement).to(theta)
    if not bool(raw.isfinite().all()):
        return None
    u, _ = _qr_pos(raw[0])
    if len(theta) == 1:
        return u.unsqueeze(0)
    t = raw[1] - u @ (u.mT @ raw[1])
    return torch.stack((u, _clip_tilt(t, cap)))


def _relax(theta, impulse, loss, step_size, cap, steps, *, incumbent=None):
    best_theta, best_impulse = theta, impulse
    best_value = None
    best_history = []
    prev_theta, prev_grad = None, None
    step_length = step_size
    plateaus = 0
    stopped = False
    for step in range(1, steps + 1):
        at = theta.detach().requires_grad_(True)
        with torch.enable_grad():
            value = _score(loss, at)
        if best_value is None or _better(value, best_value):
            best_theta, best_impulse, best_value = theta, impulse, value.detach()
        if not bool(value.isfinite()):
            break
        best = float(best_value)
        best_history.append(best)
        if incumbent is not None and step >= 4 and best > incumbent:
            rate = (best_history[-3] - best) * 0.5
            if best - 2.5 * rate * (steps - step) > incumbent:
                break

        if step >= 8:
            plateau = best_history[-5] - best <= 2e-4 * max(abs(best), best_history[0] - best)
            plateaus = plateaus + 1 if plateau else 0
        if plateaus == 2:
            stopped = True
            break
        (raw,) = torch.autograd.grad(value, (at,))
        g = _effective_grad(theta, raw, cap)
        magnitude = float(g.norm())
        if not math.isfinite(magnitude):
            break
        if magnitude == 0 or (step >= 6 and step_size * magnitude < 5e-4):
            stopped = True
            break

        if prev_theta is not None:
            u = theta[0].to(g)
            s = _project_tangent(u, theta.to(g) - prev_theta.to(g))
            y = g - _project_tangent(u, prev_grad)
            step_length = _bb_step(s, y, step, step_size, step_length)
        distance = min(_STEP_RADIUS, step_length * magnitude)
        candidate = _retract(theta, -distance * (g / magnitude), cap)
        if candidate is None or not bool(candidate.isfinite().all()):
            break
        prev_theta, prev_grad = theta, g
        impulse = _project_tangent(candidate[0], candidate - theta)
        if not bool(impulse.norm().isfinite()):
            break
        theta = candidate
    else:
        # The step at the cap produced a state that has yet to be scored.
        value = _score(loss, theta).detach()
        if _better(value, best_value):
            best_theta, best_impulse, best_value = theta, impulse, value

    return best_theta, best_impulse, best_value, stopped


def _mix_45(frame):
    left, right = frame[:, :-1:2], frame[:, 1::2]
    rotated = frame.clone()
    rotated[:, :-1:2] = (left + right) * math.sqrt(0.5)
    rotated[:, 1::2] = (right - left) * math.sqrt(0.5)
    return rotated


def _random_frame(frame, generator):
    n = frame.size(1)
    draw = torch.randn(n, n, dtype=frame.dtype, device=frame.device, generator=generator)
    basis, _ = _qr_pos(draw)
    return frame @ basis


def _projector_distance(p, q, complement_equivalent):
    distance = float((p - q).norm())
    if complement_equivalent:
        complement = p + q
        complement.diagonal().sub_(1.)
        distance = min(distance, float(complement.norm()))
    return distance


def _excite(theta: Tensor, a: Tensor, b: Tensor) -> Tensor:
    u, _ = _qr_pos(_exchange_basis(theta[0], a, b))
    return u.unsqueeze(0) if len(theta) == 1 else torch.stack((u, torch.zeros_like(u)))


def _select_excitations(theta, loss, prepared, generator, complement_equivalent):
    u = theta[0]
    _, r = u.shape
    n = torch.linalg.qr(u, mode="complete").Q[:, r:]
    aligned_u, aligned_n = u, n
    if len(theta) == 2 and float(theta[1].norm(dtype=torch.float64)) > 1e-8:
        left, _, right_t = torch.linalg.svd(n.mT @ theta[1], full_matrices=True)
        aligned_u, aligned_n = u @ right_t.mT, n @ left
    u_45, n_45 = _mix_45(aligned_u), _mix_45(aligned_n)
    frames = [(aligned_u, aligned_n)]
    if min(r, n.size(1)) <= 2:
        frames.extend(((u_45, aligned_n), (aligned_u, n_45)))
    frames.extend(((u_45, n_45), (_random_frame(aligned_u, generator), _random_frame(aligned_n, generator))))
    base = u @ u.mT
    duplicate_tol = 32 * torch.finfo(u.dtype).eps * u.size(0)
    seen = []
    scored = []
    for inside, outside in frames:
        for a in inside.mT:
            removed = base - torch.outer(a, a)
            for b in outside.mT:
                p = removed + torch.outer(b, b)
                if any(_projector_distance(p, q, complement_equivalent) <= duplicate_tol for q in seen):
                    continue
                seen.append(p)
                candidate = None if prepared is not None else _excite(theta, a, b)
                value = _score(prepared, p) if prepared is not None else _score(loss, candidate)
                if bool(value.isfinite()):
                    scored.append((float(value), p, a, b, candidate))

    selected = []
    for _, p, a, b, candidate in sorted(scored, key=lambda row: row[0]):
        if not selected or _projector_distance(p, selected[0][0], complement_equivalent) > _MIN_GROUP_DISTANCE:
            selected.append((p, _excite(theta, a, b) if candidate is None else candidate))
            if len(selected) == 2:
                break
    return [seed for _, seed in selected]


class LdEs(nn.Module):
    """Use BB local steps and accept exchanges on the fixed original objective."""

    def __init__(self, basis: Tensor, max_tilt: float = 0.0) -> None:
        super().__init__()
        state, self.max_tilt = _init_oblique_state(basis, max_tilt)
        self.theta = nn.Parameter(state)
        self.register_buffer("last_step", torch.zeros_like(state))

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
        _load_oblique_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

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
        """Fit in place and return the detached loss of the committed split.

        With probes enabled, relax locally, try zero-tilt exchanges and polish
        an accepted or unfinished endpoint. With probes disabled, use the same
        local fit as Ld. Complete external backward passes before fitting.
        """
        step_size = _validated_step_size(step_size, probe)
        h = h.detach()
        d, r = self.theta.shape[-2:]

        def original(theta):
            return objective(*_split(h, theta))

        balanced = (objective is hsic or objective is radial) and d == 2 * r
        loss = original
        prepared = None
        if (balanced and (probe or d == 4) and h.ndim == 2 and h.shape[1] == d and len(h) >= 2
                and h.dtype == self.theta.dtype == torch.float64
                and h.device == self.theta.device and h.device.type == "cpu"):
            prepared = objective.prepare(h)

            def loss(theta):
                return prepared(_projector(theta))

        start = self.theta.detach()
        cap = self.max_tilt
        if not probe:
            theta, impulse = start.clone(), self.last_step.clone()
            updated = False
            for _ in range(_FIT_STEPS):
                _, candidate = _propose_step(theta, impulse, cap, loss, step_size)
                if candidate is None:
                    break
                _commit_step(theta, impulse, candidate)
                updated = True
            value = _score(original, theta).detach()
            if updated:
                self.theta.copy_(theta)
                self.last_step.copy_(impulse)
            return value

        best, impulse, value, stopped = _relax(start, self.last_step.detach(), loss, step_size, cap, _INITIAL_STEPS)
        local = best
        rank = min(r, d - r)
        for _ in range(rank if rank >= 3 else 1):
            winner, winning_impulse, winning_value = best, impulse, value
            reference = float(value) if bool(value.isfinite()) else None
            for seed in _select_excitations(best, loss, prepared, generator, balanced):
                trial, trial_impulse, trial_value, _ = _relax(
                    seed, torch.zeros_like(seed), loss, step_size, cap, _EXCITED_STEPS, incumbent=reference,
                )
                if _better(trial_value, winning_value):
                    winner, winning_impulse, winning_value = trial, trial_impulse, trial_value
            if winner is best:
                break
            best, impulse, value = winner, winning_impulse, winning_value

        if best is not local or not stopped:
            polished, polish_impulse, polish_value, _ = _relax(best, impulse, loss, step_size, cap, _FINAL_STEPS)
            if _better(polish_value, value):
                best, impulse, value = polished, polish_impulse, polish_value
        if prepared is not None:
            original_start = _score(original, start).detach()
            if best is start:
                return original_start
            value = _score(original, best).detach()
            if not _better(value, original_start):
                return original_start
        if best is not start:
            self.theta.copy_(best)
            self.last_step.copy_(impulse)
        return value
