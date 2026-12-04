"""Shared bounded oblique parameterization, compensated tangent impulse, and checkpoint validation."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Callable

import torch
from torch import Tensor, nn


def _validated_step_size(step_size: float, probe: bool) -> float:
    if not isinstance(probe, bool):
        raise TypeError("probe must be an explicit bool")
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    return float(step_size)


def _qr_pos(x: Tensor) -> tuple[Tensor, Tensor]:
    q, r = torch.linalg.qr(x)
    signs = torch.where(r.diagonal() < 0, -1.0, 1.0).to(dtype=x.dtype)
    return q * signs, r


def _center(x: Tensor) -> Tensor:
    shifted = x - x[:1]
    return shifted - shifted.mean(dim=0, keepdim=True)


def _split(h: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
    u = theta[0]
    v = u if len(theta) == 1 else (u + theta[1])
    a = (h @ v) @ u.mT
    return a, h - a


def _clip_tilt(t: Tensor, cap: float) -> Tensor:
    length = float(torch.linalg.vector_norm(t, dtype=torch.float64))
    return t * (cap / length) if length > cap else t


def _project_tangent(u: Tensor, raw: Tensor) -> Tensor:
    gram = u.mT @ raw[0]
    gu = raw[0] - u @ ((gram + gram.mT) * 0.5)
    if len(raw) == 1:
        return gu.unsqueeze(0)
    return torch.stack((gu, raw[1] - u @ (u.mT @ raw[1])))


def _validate_feasible_state(
    theta: Tensor,
    last_step: Tensor,
    *,
    expected_shape: torch.Size,
    expected_dtype: torch.dtype,
    max_tilt: float,
) -> None:
    if not torch.is_tensor(theta) or not torch.is_tensor(last_step):
        raise ValueError("theta and last_step must be tensors")
    if theta.dtype != expected_dtype or last_step.dtype != expected_dtype:
        raise ValueError("checkpoint tensor dtype must match module dtype; cast explicitly before loading")
    if theta.shape != expected_shape or last_step.shape != expected_shape:
        raise ValueError("checkpoint tensor shapes must match module parameter layout")
    if not bool(theta.isfinite().all().item()) or not bool(last_step.isfinite().all().item()):
        raise ValueError("checkpoint tensors must be finite")
    if last_step.device != theta.device:
        last_step = last_step.to(device=theta.device)
    if not bool(torch.linalg.vector_norm(last_step).isfinite().item()):
        raise ValueError("last_step norm overflows module dtype")

    _, d, r = expected_shape
    eps = torch.finfo(expected_dtype).eps
    tau_max = 1e-9 if eps < 1e-8 else 1e-4
    # Tall native-precision QR can accumulate more error than a rank-only bound.
    tau = min(tau_max, max(64.0 * math.sqrt(r), 8.0 * math.sqrt(d)) * eps)

    u = theta[0]
    u_amax = float(u.abs().amax().item())
    if not 0.0 < u_amax <= 2.0:
        raise ValueError("theta[0] violates orthonormal entry bounds")
    u64 = u.to(dtype=torch.float64)
    eye = torch.eye(r, dtype=torch.float64, device=u.device)
    gu = u64.mT @ u64
    orth_err = float(torch.linalg.matrix_norm(gu - eye, ord="fro").item())
    if not (math.isfinite(orth_err) and orth_err <= tau):
        raise ValueError("theta[0] violates U^T U = I_r")

    if expected_shape[0] == 2:
        t = theta[1]
        t_amax = float(t.abs().amax().item())
        if t_amax > max_tilt + 1.0:
            raise ValueError("theta[1] exceeds max_tilt")
        t64 = t.to(dtype=torch.float64)
        ut = u64.mT @ t64
        ut_err = float(torch.linalg.matrix_norm(ut, ord="fro").item())
        t_norm = float(torch.linalg.matrix_norm(t64, ord="fro").item())
        scale = max(1.0, max_tilt)
        if not (math.isfinite(ut_err) and ut_err <= tau * scale):
            raise ValueError("theta[1] violates U^T T = 0")
        if not (math.isfinite(t_norm) and t_norm <= max_tilt + tau * scale):
            raise ValueError("theta[1] exceeds max_tilt")
        v64 = u64 + t64
        m64 = (gu - eye) + ut
    else:
        v64 = u64
        m64 = gu - eye

    # Exact O(d r^2) Frobenius check of P^2 - P = (U + T)(U^T U + U^T T - I_r) U^T
    gv = v64.mT @ v64
    idem_sq = float(((m64.mT @ gv @ m64) * gu).sum().item())
    if not math.isfinite(idem_sq):
        raise ValueError("projector idempotence residual is non-finite")
    idem_err = math.sqrt(max(0.0, idem_sq))
    if not (math.isfinite(idem_err) and idem_err <= tau * (1.0 + max_tilt)):
        raise ValueError("checkpoint projector violates idempotence P^2 = P")

    ls_amax = float(last_step.abs().amax().item())
    if ls_amax > 0.0:
        # A near-zero stored displacement can have roundoff-dominated relative error.
        # Bound its absolute residual while keeping the relative test for larger steps.
        step_floor = math.sqrt(eps)
        step_scale = max(ls_amax, step_floor)
        ls_hat = last_step.to(dtype=torch.float64) / step_scale
        ls_hat_norm = float(torch.linalg.vector_norm(ls_hat).item())
        res_hat = ls_hat - _project_tangent(u64, ls_hat)
        res_hat_norm = float(torch.linalg.vector_norm(res_hat).item())
        if not (
            math.isfinite(ls_hat_norm)
            and math.isfinite(res_hat_norm)
            and res_hat_norm <= tau * max(ls_hat_norm, step_floor / step_scale)
        ):
            raise ValueError("last_step violates tangent-space constraints at U")


class _ObliqueModule(nn.Module):
    """Shared differentiable bounded oblique split and scale-invariant impulse proposer."""

    def __init__(self, basis: Tensor, max_tilt: float = 0.0) -> None:
        super().__init__()
        if not torch.is_tensor(basis) or basis.ndim != 2 or not 0 < basis.shape[1] < basis.shape[0]:
            raise ValueError("basis must have shape (d, r) with 0 < r < d")
        if not basis.is_floating_point() or not bool(basis.isfinite().all().item()):
            raise ValueError("basis must be finite and real floating point")
        if not math.isfinite(max_tilt) or max_tilt < 0:
            raise ValueError("max_tilt must be finite and nonnegative")
        d, r = basis.shape
        u0, r_fac = _qr_pos(basis.detach())
        sv = torch.linalg.svdvals(r_fac)
        tol = sv[0] * max(d, r) * torch.finfo(basis.dtype).eps
        if int((sv > tol).sum().item()) != r:
            raise ValueError("basis must have full numerical column rank")
        self.max_tilt = float(max_tilt)
        state = u0.unsqueeze(0) if self.max_tilt == 0.0 else torch.stack((u0, torch.zeros_like(u0)))
        self.theta = nn.Parameter(state)
        self.register_buffer("last_step", torch.zeros_like(state))

    def _on_weights_loaded(self) -> None:
        pass

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ):
        prev = getattr(self, "_strict_load", True)
        self._strict_load = bool(strict)
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        finally:
            self._strict_load = prev

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        expected = (prefix + "theta", prefix + "last_step")
        missing_local = [k for k in expected if k not in state_dict]
        unexpected_local = [k for k in state_dict if k.startswith(prefix) and k not in expected]
        effective_strict = getattr(self, "_strict_load", True) and bool(strict)
        if effective_strict and (missing_local or unexpected_local):
            missing_keys.extend(missing_local)
            unexpected_keys.extend(unexpected_local)
            return
        if unexpected_local:
            unexpected_keys.extend(unexpected_local)
        if missing_local:
            missing_keys.extend(missing_local)
        if len(missing_local) == len(expected):
            return
        if missing_local:
            raise ValueError("theta and last_step must be loaded together")
        th = state_dict[prefix + "theta"]
        ls = state_dict[prefix + "last_step"]
        _validate_feasible_state(
            th,
            ls,
            expected_shape=self.theta.shape,
            expected_dtype=self.theta.dtype,
            max_tilt=self.max_tilt,
        )
        assign = local_metadata.get("assign_to_params_buffers", False)
        if assign and th.device != ls.device:
            raise ValueError("assigned checkpoint tensors must be on the same device")
        device = th.device if assign else self.theta.device
        # Stage both sources before writing. A state_dict may contain views of
        # this module's live parameters and buffers.
        next_theta = th.detach().to(device=device, copy=True)
        next_step = ls.detach().to(device=device, copy=True)
        if assign:
            self.theta = nn.Parameter(next_theta, requires_grad=self.theta.requires_grad)
            self.register_buffer("last_step", next_step)
        else:
            with torch.no_grad():
                self.theta.copy_(next_theta)
                self.last_step.copy_(next_step)
        self._on_weights_loaded()

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """Differentiable bounded oblique split (A, B) with A + B = H on feasible theta."""
        return _split(h, self.theta)

    def _propose(
        self, loss_fn: Callable[[Tensor], Tensor], lr: float
    ) -> tuple[Tensor, Tensor | None]:
        theta_req = self.theta.detach().requires_grad_(True)
        with torch.enable_grad():
            val = loss_fn(theta_req)
        if not torch.is_tensor(val) or val.ndim != 0 or not val.is_floating_point():
            raise ValueError("objective must return a real scalar tensor")
        cur = val.detach()
        if not bool(cur.isfinite().item()):
            return cur, None
        (raw_g,) = torch.autograd.grad(val, (theta_req,))
        if not bool(raw_g.isfinite().all().item()):
            return torch.full_like(cur, float("nan")), None

        u = self.theta[0]
        gram = u.mT @ raw_g[0]
        gu = raw_g[0] - u @ ((gram + gram.mT) * 0.5)
        if len(self.theta) == 1:
            g = gu.unsqueeze(0)
        else:
            t = self.theta[1]
            gu = gu - t @ (raw_g[1].mT @ u)
            gt = raw_g[1] - u @ (u.mT @ raw_g[1])
            g = torch.stack((gu, gt))

        v = (-lr) * g
        if not bool(v.isfinite().all().item()):
            return torch.full_like(cur, float("nan")), None
        v64 = v.to(dtype=torch.float64)
        p = self.last_step
        p64 = p.to(dtype=torch.float64)
        v_norm = float(torch.linalg.vector_norm(v64).item())
        p_norm = float(torch.linalg.vector_norm(p64).item())
        if not (math.isfinite(v_norm) and math.isfinite(p_norm)):
            return torch.full_like(cur, float("nan")), None
        denom = v_norm * p_norm
        cos_t = max(-1.0, min(1.0, float((v64 * p64).sum().item()) / denom)) if denom > 0.0 else 0.0
        scale_v = 1.0 + 0.5 * min(0.0, cos_t)
        s_t = (max(0.0, cos_t) * min(1.0, (scale_v * v_norm) / p_norm)) if p_norm > 0.0 else 0.0

        raw_next = self.theta + scale_v * v + s_t * p
        if not bool(raw_next.isfinite().all().item()):
            return torch.full_like(cur, float("nan")), None
        u_next, _ = _qr_pos(raw_next[0])
        if not bool(u_next.isfinite().all().item()):
            return torch.full_like(cur, float("nan")), None
        if len(self.theta) == 1:
            return cur, u_next.unsqueeze(0)
        tp = raw_next[1] - u_next @ (u_next.mT @ raw_next[1])
        t_next = tp * (self.max_tilt / tp.norm().clamp_min(self.max_tilt))
        if not bool(t_next.isfinite().all().item()):
            return torch.full_like(cur, float("nan")), None
        return cur, torch.stack((u_next, t_next))

    @torch.no_grad()
    def _commit(self, cand: Tensor, *, zero_vel: bool = False) -> None:
        if zero_vel:
            self.last_step.zero_()
        else:
            self.last_step.copy_(_project_tangent(cand[0], cand - self.theta))
        self.theta.copy_(cand)
