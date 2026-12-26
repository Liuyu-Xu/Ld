"""LdE: single volume-mode, unit-response bounded oblique decomposition layer.

BatchNorm-style ``__init__`` / ``forward`` module using only ``torch``:
- ``train()`` mode: ``forward(h)`` estimates the bounded oblique projector from
  ``h``, atomically updates the buffer ``theta``, and returns ``(A, B)`` with
  ``A + B = h``.
- ``eval()`` mode: ``forward(h)`` freezes ``theta`` and applies the cached
  linear split to any batch size (including a single sample).
- ``groups > 1`` solves ``groups`` independent mixtures ``(groups, ..., dim)``
  in parallel using PyTorch's native batched linear algebra.
- ``theta`` is registered as a buffer (no ``nn.Parameter``), so external
  optimizers cannot break the projection manifold when embedded in a network.
"""

import torch


def _white(x: torch.Tensor) -> torch.Tensor:
    """Symmetric whitening Cov^{-1/2} for zero-mean observations (..., n, k)."""
    e, u = torch.linalg.eigh(x.mT @ x / x.size(-2))
    if not (e[..., 0] > x.size(-1) * torch.finfo(x.dtype).eps * e[..., -1]).all():
        raise ValueError("Singular block")
    return (u * e.rsqrt().unsqueeze(-2)) @ u.mT


def _response(
    v: torch.Tensor,
    y: torch.Tensor,
    table: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PSD stiffness K and coupling force F from the unit feature tensor."""
    n, k = v.shape[-2:]
    if table is None:
        idx = torch.combinations(torch.arange(k + 1, device=v.device), r=3, with_replacement=True)[1:].T
        i, j, l = idx[0], idx[1], idx[2]
        deg = (i.sign() + j.sign() + l.sign()).to(v)
        mul = (2 * deg / (1 + (i == j).long() + (j == l).long() + 3 * (i == l).long())).sqrt()
        e = torch.eye(k + 1, device=v.device, dtype=v.dtype)[:, 1:]
        ei, ej, el = e[i], e[j], e[l]
    else:
        i, j, l, mul, ei, ej, el = table

    # Freeze the exponentially tilted center and share rho = 1 / (k * sqrt(n))
    # between origin smoothing and Riesz regularization.
    wt = (-v.square().mean(-1) / 2).softmax(-1)
    x = v - (wt.unsqueeze(-2) @ v)
    rho = 1.0 / (k * n**0.5)
    r2 = x.square().sum(-1, keepdim=True)
    t = (r2 + rho).reciprocal()
    a = t.sqrt() / (1.0 + r2 / k)
    q = torch.cat((v.new_ones(*v.shape[:-1], 1), x / k**0.5), -1)

    # Exact isometric compression of f(v) = (x / sqrt(||x||^2 + rho)) (x) (q q^T / q^T q)
    # over non-decreasing index triples, preserving inner products with ||f|| < 1.
    f = (k**0.5) * a * q[..., i] * q[..., j] * q[..., l] * mul

    # Analytic E[D_v f], then strip linear dependence on whitened coordinates v.
    m = (q.mT * a.mT) @ q / n
    jac = (m[..., j, l, None] * ei + m[..., i, l, None] * ej + m[..., i, j, None] * el) * mul.unsqueeze(-1)
    b = f.mT @ v / n
    h = f - f.mean(-2, keepdim=True) - v @ b.mT
    d = jac - f.mT @ ((t + 2.0 / (k + r2)) * x) / n - b

    # Strictly SPD Riesz metric g = H^T H + D D^T + n*rho*I yields K >= 0 and F in one solve.
    g = h.mT @ h + d @ d.mT
    g.diagonal(dim1=-2, dim2=-1).add_(n * rho)
    sol = torch.linalg.solve_triangular(torch.linalg.cholesky(g), torch.cat((d, h.mT @ y), -1), upper=False)
    j_, u_ = sol[..., :k], sol[..., k:]
    return n * (j_.mT @ j_), j_.mT @ u_


class LdE(torch.nn.Module):
    """BatchNorm-style two-block bounded oblique decomposition layer."""

    def __init__(
        self,
        dim: int,
        rank: int,
        max_tilt: float = 0.0,
        *,
        groups: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not (0 < rank < dim and 0 <= max_tilt < float("inf") and isinstance(groups, int) and groups >= 1):
            raise ValueError("Expected 0 < rank < dim, finite nonnegative max_tilt, and integer groups >= 1")
        self.dim = dim
        self.rank = rank
        self.max_tilt = float(max_tilt)
        self.groups = groups
        # Non-persistent per-device float64 cache for static basis & combination tables;
        # kept outside buffers so .float()/.half() never downgrades internal float64 tables.
        self._cache: dict[torch.device, tuple] = {}

        # Initialize theta buffer to leading orthonormal columns:
        # shape (1|2, d, r) for groups == 1, or (groups, 1|2, d, r) for groups > 1.
        u0 = torch.eye(dim, rank, dtype=dtype, device=device)
        state = u0.unsqueeze(0) if self.max_tilt == 0.0 else torch.stack((u0, torch.zeros_like(u0)))
        if groups > 1:
            state = state.unsqueeze(0).expand(groups, -1, -1, -1).contiguous()
        self.register_buffer("theta", state)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split h into (A, B) with A + B = h; refit theta in train() mode."""
        d, r, cap, g = self.dim, self.rank, self.max_tilt, self.groups
        if g > 1 and h.size(0) != g:
            raise ValueError(f"Expected leading group dimension {g}, got {h.size(0)}")

        if self.training:
            if h.size(-1) != d or not h.is_floating_point() or (g > 1 and h.ndim < 3):
                raise ValueError("Expected floating-point tensor of shape (..., dim) or (groups, ..., dim)")
            with torch.no_grad():
                dev = h.device
                s = d - r
                # Lazily build and cache static float64 basis, identities, and triple tables per device.
                cached = self._cache.get(dev)
                if cached is None:
                    dt = torch.float64
                    eye_d = torch.eye(d, dtype=dt, device=dev)
                    ii, jj = torch.triu_indices(d, d, 1, device=dev)
                    off = eye_d[ii, :, None] * eye_d[jj, None, :]
                    diag = eye_d.cumsum(0)[:-1] - torch.arange(1, d, device=dev)[:, None] * eye_d[1:]
                    basis = torch.cat(((off + off.mT) / 2**0.5, torch.diag_embed(diag / diag.norm(dim=1, keepdim=True))))
                    u_bas = basis.flatten(1)
                    tables = {}
                    for k in (r, s):
                        if k not in tables:
                            idx = torch.combinations(torch.arange(k + 1, device=dev), r=3, with_replacement=True)[1:].T
                            a_, b_, c_ = idx[0], idx[1], idx[2]
                            deg = (a_.sign() + b_.sign() + c_.sign()).to(dt)
                            mul = (2 * deg / (1 + (a_ == b_).long() + (b_ == c_).long() + 3 * (a_ == c_).long())).sqrt()
                            ek = torch.eye(k + 1, device=dev, dtype=dt)[:, 1:]
                            tables[k] = (a_, b_, c_, mul, ek[a_], ek[b_], ek[c_])
                    cached = (
                        eye_d, basis.unsqueeze(0), u_bas, u_bas.T.contiguous(),
                        torch.eye(r, dtype=dt, device=dev), torch.eye(s, dtype=dt, device=dev),
                        torch.eye(r * s, dtype=dt, device=dev), tables[r], tables[s],
                    )
                    self._cache[dev] = cached
                eye_d, basis0, u_bas, u_bas_t, ir, is_, eye_rs, tab_x, tab_y = cached

                # Stage 1: center, symmetrically whiten in float64, and solve
                # for the unique maximum generalized-Rayleigh volume mode.
                z = h.reshape(g, -1, d).double()
                n = z.size(1)
                eps = torch.finfo(z.dtype).eps
                z = z - z.mean(1, keepdim=True)
                w = _white(z)
                z = z @ w

                # Factorizable exponential tilt w_i propto exp(-||z_i||^2 / (2d))
                # preserves independence while bounding 3rd/4th cumulant slices.
                wt = (-z.square().mean(2) / 2).softmax(1)
                x = z - (wt.unsqueeze(1) @ z)
                xx = (x[:, :, :, None] * x[:, :, None, :]).flatten(2)
                c0 = (wt.unsqueeze(1) @ xx).reshape(g, d, d)
                cc = c0[:, :, :, None, None] * c0[:, None, None, :, :]
                t4 = ((xx.mT * wt.unsqueeze(1)) @ xx).reshape(g, d, d, d, d)
                t4 = t4 - cc - cc.transpose(2, 3) - cc.transpose(2, 4)
                b = torch.cat(((2 / d) ** 0.5 * ((x.mT * wt.unsqueeze(1)) @ xx), t4.reshape(g, d * d, d * d)), dim=1)

                # Contract the shared Gram P = B^T B for tr(MB)^2, ||[M, B]||^2, and ||MB||^2.
                gram = b.mT @ b
                rot = gram.reshape(g, d, d, d, d).transpose(2, 3)
                t_diag = rot.diagonal(dim1=1, dim2=2).sum(-1)
                den = (basis0 @ t_diag.unsqueeze(1)).flatten(2) @ u_bas_t
                num = (u_bas @ (rot.reshape(g, d * d, d * d) + (2 / d) * gram)) @ u_bas_t - den
                den.diagonal(dim1=-2, dim2=-1).add_(1.0)
                chol = torch.linalg.cholesky(den)
                half = torch.linalg.solve_triangular(chol, num, upper=False)
                e, vec = torch.linalg.eigh(torch.linalg.solve_triangular(chol, half.mT, upper=False))
                if not (e[:, -1] - e[:, -2] > e.size(1) * eps * e.abs().amax(1).clamp_min(1)).all():
                    raise ValueError("Unresolved volume mode")
                m = torch.linalg.solve_triangular(chol.mT, vec[:, :, -1:], upper=True)
                m = m / m.norm(dim=1, keepdim=True)
                levels, axes = torch.linalg.eigh((m.mT @ u_bas).reshape(g, d, d))
                if 2 * r != d:
                    gap = levels[:, :r].sum(1) + levels[:, -r:].sum(1)
                    if not (gap.abs() > d * eps).all():
                        raise ValueError("Ambiguous unequal-rank sign")
                    flip = gap < 0
                    axes = torch.where(flip[:, None, None], axes.flip(2), axes)
                    levels = torch.where(flip[:, None], -levels.flip(1), levels)
                if not (levels[:, -r] - levels[:, -r - 1] > d * eps).all():
                    raise ValueError("Unresolved rank boundary")
                v = axes.roll(r, dims=2).mT

                # Stage 2: three serial coupled balance updates with block re-whitening.
                eye_rs_b = eye_rs.unsqueeze(0).expand(g, -1, -1)
                base_blk = (1.0 + 1.0 / n) * eye_rs_b
                for turn in range(3):
                    x_b, y_b = (z @ v.mT).split((r, s), 2)
                    if turn:
                        v = torch.cat((_white(x_b) @ v[:, :r], _white(y_b) @ v[:, r:]), dim=1)
                        x_b, y_b = (z @ v.mT).split((r, s), 2)
                    kx, fx = _response(x_b, y_b, tab_x)
                    ky, fy = _response(y_b, x_b, tab_y)
                    c = x_b.mT @ y_b / n
                    if g == 1:
                        a_blk = base_blk + torch.kron(kx[0], is_).unsqueeze(0)
                        b_blk = base_blk + torch.kron(ir, ky[0]).unsqueeze(0)
                    else:
                        a_blk = base_blk + (kx[:, :, None, :, None] * is_[None, None, :, None, :]).reshape(g, r * s, r * s)
                        b_blk = base_blk + (ir[None, :, None, :, None] * ky[:, None, :, None, :]).reshape(g, r * s, r * s)
                    sys_g = torch.cat((torch.cat((a_blk, eye_rs_b), 2), torch.cat((eye_rs_b, b_blk), 2)), dim=1)
                    rhs = torch.stack((c + fx, c + fy.mT), dim=1).reshape(g, -1, 1)
                    xy = torch.cholesky_solve(-rhs, torch.linalg.cholesky(sys_g)).reshape(g, 2, r, s)
                    step = torch.zeros_like(w)
                    step[:, :r, r:], step[:, r:, :r] = xy[:, 0], xy[:, 1].mT
                    if not (step.norm(dim=(-2, -1)) <= 4).all():
                        raise ValueError("Unreliable update")
                    v = torch.matrix_exp(step) @ v

                # Stage 3: lift back to observation space, clip the involution
                # 2P - I symmetrically without host-device sync, and extract (U, T).
                v = v @ w
                masked = v.clone()
                masked[:, r:] = 0
                p = torch.linalg.solve(v, masked).mT
                skew = p - p.mT
                tilt = skew.norm(dim=(-2, -1)) / 2**0.5
                need = tilt > cap
                scale = torch.where(need, cap / tilt.clamp_min(1e-30), tilt.new_ones(g))
                sym = p + p.mT - eye_d
                sv, q = torch.linalg.eigh(0.5 * (sym + sym.mT))
                clipped = sv.sign() * (1.0 + scale[:, None].square() * (sv.square() - 1.0)).clamp_min(0.0).sqrt()
                p_clip = 0.5 * (eye_d + (q * clipped.unsqueeze(-2)) @ q.mT + scale[:, None, None] * skew)
                p = torch.where(need[:, None, None], p_clip, p)
                u, rf = torch.linalg.qr(torch.linalg.svd(p).Vh[:, :r].mT)
                u = u * torch.where(rf.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0).to(u).unsqueeze(-2)
                if cap == 0.0:
                    state = u.unsqueeze(1)
                else:
                    t = p @ u - u
                    t = t - u @ (u.mT @ t)
                    t_norm = t.norm(dim=(-2, -1))
                    t = torch.where((t_norm > cap)[:, None, None], t * (cap / t_norm.clamp_min(1e-30))[:, None, None], t)
                    state = torch.stack((u, t), dim=1)

                if g == 1:
                    state = state.squeeze(0)
                state = state.to(self.theta).contiguous()
                if not torch.isfinite(state).all():
                    raise ValueError("Nonfinite state")

            # Compute output with the immutable state first (preserving autograd
            # across repeated forwards and validating device/dtype before mutation).
            if g == 1:
                u = state[0]
                a = (h @ (u if len(state) == 1 else u + state[1])) @ u.mT
            else:
                u = state[:, 0]
                v_mat = u if state.size(1) == 1 else u + state[:, 1]
                a = ((h.reshape(g, -1, d) @ v_mat) @ u.mT).reshape_as(h)
            with torch.no_grad():
                self.theta.copy_(state)
            return a, h - a

        # eval() mode: apply the frozen projector directly.
        if g == 1:
            u = self.theta[0]
            a = (h @ (u if len(self.theta) == 1 else u + self.theta[1])) @ u.mT
        else:
            u = self.theta[:, 0]
            v_mat = u if self.theta.size(1) == 1 else u + self.theta[:, 1]
            a = ((h.reshape(g, -1, d) @ v_mat) @ u.mT).reshape_as(h)
        return a, h - a
