"""Bounded oblique decomposition driven by symmetric perturbation energy and shared impulse."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor

from ._geometry import _ObliqueModule, _center, _split, _validated_step_size

_FIT_STEPS = 40


class LdEs(_ObliqueModule):
    """Bounded oblique decomposition descending symmetric perturbation energy in one joint pass."""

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
        """Fit in place for up to 40 updates and return the original endpoint loss.

        When ``probe=True`` and the flattened input has ``n >= 2`` samples with positive finite
        centered Frobenius norm, ``LdEs`` forms bounded relative symmetric perturbations
        ``H +/- E_t`` with ``rho = min(1, sqrt(d / n))`` and differentiates the symmetric energy
        ``S_t = 0.5 * L(H + E_t) + 0.5 * L(H - E_t)`` in one joint pass (`2F/2B`); otherwise it
        differentiates ``L(H)`` directly (`1F/1B`). Proposed tensors are validated for finiteness
        and feasibility without re-scoring ``objective`` at the committed endpoint.

        The returned endpoint loss is detached and uses the unperturbed input.
        """
        step_size = _validated_step_size(step_size, probe)
        h = h.detach()
        flat = h.reshape(-1, h.shape[-1])
        target_norm = _target_norm(flat, probe)
        for _ in range(_FIT_STEPS):
            cur = _step_once(self, h, objective, step_size, flat.shape, target_norm, generator)
            if not bool(cur.isfinite()):
                break
        return objective(*_split(h, self.theta)).detach()


def _target_norm(flat: Tensor, probe: bool) -> Tensor | None:
    n, d = flat.shape
    if probe and n >= 2:
        rho = min(1.0, math.sqrt(d / n))
        hc_n = _center(flat).norm()
        if bool(hc_n.isfinite().item()) and hc_n > 0:
            return rho * hc_n
    return None


def _step_once(model, h, objective, step_size, flat_shape, target_norm, generator):
    eps_probe = None
    if target_norm is not None:
        raw_z = torch.randn(flat_shape, dtype=h.dtype, device=h.device, generator=generator)
        zc = _center(raw_z)
        zc_n = zc.norm()
        if bool(zc_n.isfinite().item()) and zc_n > 0:
            cand_eps = ((target_norm / zc_n) * zc).reshape_as(h)
            if bool(cand_eps.isfinite().all().item()):
                eps_probe = cand_eps

    if eps_probe is None:
        def loss_fn(th: Tensor) -> Tensor:
            return objective(*_split(h, th))
    else:
        hp, hm = h + eps_probe, h - eps_probe

        def loss_fn(th: Tensor) -> Tensor:
            return 0.5 * objective(*_split(hp, th)) + 0.5 * objective(*_split(hm, th))

    cur, cand = model._propose(loss_fn, step_size)
    if cand is not None:
        model._commit(cand, zero_vel=False)
    return cur
