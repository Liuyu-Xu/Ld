"""Bounded oblique decomposition driven by symmetric perturbation energy and shared impulse."""

from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor

from ._geometry import _ObliqueModule, _center, _split


class LdEs(_ObliqueModule):
    """Bounded oblique decomposition descending symmetric perturbation energy in one joint pass."""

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
        """Advance parameters in place and return the entry energy differentiated on this step.

        When ``probe=True`` and the flattened input has ``n >= 2`` samples with positive finite
        centered Frobenius norm, ``LdEs`` forms bounded relative symmetric perturbations
        ``H +/- E_t`` with ``rho = min(1, sqrt(d / n))`` and differentiates the symmetric energy
        ``S_t = 0.5 * L(H + E_t) + 0.5 * L(H - E_t)`` in one joint pass (`2F/2B`); otherwise it
        differentiates ``L(H)`` directly (`1F/1B`). Proposed tensors are validated for finiteness
        and feasibility without re-scoring ``objective`` at the committed endpoint.
        """
        if not isinstance(probe, bool):
            raise TypeError("probe must be an explicit bool")
        if not math.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        h = h.detach()
        flat = h.reshape(-1, h.shape[-1])
        n, d = flat.shape
        eps_probe = None
        if probe and n >= 2:
            rho = min(1.0, math.sqrt(d / n))
            hc = _center(flat)
            hc_n = hc.norm()
            if bool(hc_n.isfinite().item()) and hc_n > 0:
                raw_z = torch.randn(flat.shape, dtype=h.dtype, device=h.device, generator=generator)
                zc = _center(raw_z)
                zc_n = zc.norm()
                if bool(zc_n.isfinite().item()) and zc_n > 0:
                    cand_eps = ((rho * hc_n / zc_n) * zc).reshape_as(h)
                    if bool(cand_eps.isfinite().all().item()):
                        eps_probe = cand_eps

        if eps_probe is None:
            def loss_fn(th: Tensor) -> Tensor:
                return objective(*_split(h, th))
        else:
            hp, hm = h + eps_probe, h - eps_probe

            def loss_fn(th: Tensor) -> Tensor:
                return 0.5 * objective(*_split(hp, th)) + 0.5 * objective(*_split(hm, th))

        cur, cand = self._propose(loss_fn, float(step_size))
        if cand is not None:
            self._commit(cand, zero_vel=False)
        return cur
