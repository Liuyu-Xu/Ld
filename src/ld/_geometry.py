"""Shared bounded oblique parameterization and compensated tangent impulse."""

import torch


_FIT_STEPS = 80


def _validated_step_size(step_size: float, probe: bool) -> float:
    if not isinstance(probe, bool):
        raise TypeError("probe must be an explicit bool")
    if not 0 < step_size < float("inf"):
        raise ValueError("step_size must be finite and positive")
    return float(step_size)


def _qr_pos(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q, r = torch.linalg.qr(x)
    signs = torch.where(r.diagonal() < 0, -1.0, 1.0).to(dtype=x.dtype)
    return q * signs, r


def _center(x: torch.Tensor) -> torch.Tensor:
    shifted = x - x[:1]
    return shifted - shifted.mean(dim=0, keepdim=True)


def _split(h: torch.Tensor, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    u = theta[0]
    v = u if len(theta) == 1 else (u + theta[1])
    a = (h @ v) @ u.mT
    return a, h - a


def _projector(theta: torch.Tensor) -> torch.Tensor:
    u = theta[0]
    return (u if len(theta) == 1 else u + theta[1]) @ u.mT


def _exchange_basis(u: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return u + torch.outer(b - a, u.mT @ a)


def _clip_tilt(t: torch.Tensor, cap: float) -> torch.Tensor:
    length = float(torch.linalg.vector_norm(t, dtype=torch.float64))
    return t * (cap / length) if length > cap else t


def _project_tangent(u: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
    gram = u.mT @ raw[0]
    gu = raw[0] - u @ ((gram + gram.mT) * 0.5)
    if len(raw) == 1:
        return gu.unsqueeze(0)
    return torch.stack((gu, raw[1] - u @ (u.mT @ raw[1])))


def _init_oblique_state(basis: torch.Tensor, max_tilt: float) -> tuple[torch.Tensor, float]:
    """Validate the basis and initialize its bounded oblique coordinates."""
    if not torch.is_tensor(basis) or basis.ndim != 2 or not 0 < basis.shape[1] < basis.shape[0]:
        raise ValueError("basis must have shape (d, r) with 0 < r < d")
    if not basis.is_floating_point() or not bool(basis.isfinite().all().item()):
        raise ValueError("basis must be finite and real floating point")
    if not 0 <= max_tilt < float("inf"):
        raise ValueError("max_tilt must be finite and nonnegative")
    d, r = basis.shape
    u0, r_fac = _qr_pos(basis.detach())
    sv = torch.linalg.svdvals(r_fac)
    tol = sv[0] * max(d, r) * torch.finfo(basis.dtype).eps
    if int((sv > tol).sum().item()) != r:
        raise ValueError("basis must have full numerical column rank")
    cap = float(max_tilt)
    state = u0.unsqueeze(0) if cap == 0.0 else torch.stack((u0, torch.zeros_like(u0)))
    return state, cap


def _propose_step(
    theta: torch.Tensor,
    last_step: torch.Tensor,
    max_tilt: float,
    loss_fn,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build one local impulse update without mutating the stored state."""
    theta_req = theta.detach().requires_grad_(True)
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

    u = theta[0]
    g = _project_tangent(u, raw_g)
    if len(theta) > 1:
        g[0].sub_(theta[1] @ (raw_g[1].mT @ u))

    v = (-lr) * g
    if not bool(v.isfinite().all().item()):
        return torch.full_like(cur, float("nan")), None
    v64 = v.to(dtype=torch.float64)
    p = last_step
    p64 = p.to(dtype=torch.float64)
    v_norm = float(torch.linalg.vector_norm(v64).item())
    p_norm = float(torch.linalg.vector_norm(p64).item())
    if not (v_norm < float("inf") and p_norm < float("inf")):
        return torch.full_like(cur, float("nan")), None
    denom = v_norm * p_norm
    cos_t = max(-1.0, min(1.0, float((v64 * p64).sum().item()) / denom)) if denom > 0.0 else 0.0
    scale_v = 1.0 + 0.5 * min(0.0, cos_t)
    s_t = (max(0.0, cos_t) * min(1.0, (scale_v * v_norm) / p_norm)) if p_norm > 0.0 else 0.0

    raw_next = theta + scale_v * v + s_t * p
    if not bool(raw_next.isfinite().all().item()):
        return torch.full_like(cur, float("nan")), None
    u_next, _ = _qr_pos(raw_next[0])
    if not bool(u_next.isfinite().all().item()):
        return torch.full_like(cur, float("nan")), None
    if len(theta) == 1:
        return cur, u_next.unsqueeze(0)
    tp = raw_next[1] - u_next @ (u_next.mT @ raw_next[1])
    t_next = _clip_tilt(tp, max_tilt)
    if not bool(t_next.isfinite().all().item()):
        return torch.full_like(cur, float("nan")), None
    return cur, torch.stack((u_next, t_next))


@torch.no_grad()
def _commit_step(theta: torch.Tensor, last_step: torch.Tensor, cand: torch.Tensor, *, zero_vel: bool = False) -> None:
    if zero_vel:
        last_step.zero_()
    else:
        last_step.copy_(_project_tangent(cand[0], cand - theta))
    theta.copy_(cand)
