"""LdE: single volume-mode, unit-response bounded oblique decomposition layer.

BatchNorm-style ``__init__`` / ``forward`` module using only ``torch``:
- ``train()`` mode: ``forward(h)`` estimates the bounded oblique projector from
  ``h``, atomically updates the buffer ``theta``, and returns ``(A, B)`` with
  ``A + B = h``.
- ``eval()`` mode: ``forward(h)`` freezes ``theta`` and applies the cached
  linear split to any batch size (including a single sample).
- ``theta`` is registered as a buffer (no ``nn.Parameter``), so external
  optimizers cannot break the projection manifold when embedded in a network.
"""

import torch


def _white(x: torch.Tensor) -> torch.Tensor:
    """Symmetric whitening Cov^{-1/2} for zero-mean observations."""
    e, u = torch.linalg.eigh(x.T @ x / len(x))
    if not (e[0] > x.size(1) * torch.finfo(x.dtype).eps * e[-1]):
        raise ValueError("Singular block")
    return (u * e.rsqrt()) @ u.T


def _response(v: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PSD stiffness K and coupling force F from the unit feature tensor."""
    n, k = v.shape
    # Freeze the exponentially tilted center and share rho = 1 / (k * sqrt(n))
    # between origin smoothing and Riesz regularization.
    x = v - (-v.square().mean(1) / 2).softmax(0) @ v
    rho = 1 / (k * n**0.5)
    r2 = x.square().sum(1, keepdim=True)
    t = (r2 + rho).reciprocal()
    a = t.sqrt() / (1 + r2 / k)
    q = torch.cat((v.new_ones(n, 1), x / k**0.5), 1)

    # Exact isometric compression of f(v) = (x / sqrt(||x||^2 + rho)) (x) (q q^T / q^T q)
    # over non-decreasing index triples, preserving inner products with ||f|| < 1.
    e = torch.eye(k + 1, device=v.device, dtype=v.dtype)[:, 1:]
    i, j, l = torch.combinations(torch.arange(k + 1, device=v.device), r=3, with_replacement=True)[1:].T
    deg = (i.sign() + j.sign() + l.sign()).to(v)
    mul = (2 * deg / (1 + (i == j).long() + (j == l).long() + 3 * (i == l).long())).sqrt()
    f = (k**0.5) * a * q[:, i] * q[:, j] * q[:, l] * mul

    # Analytic E[D_v f], then strip linear dependence on whitened coordinates v.
    m = (q.T * a.T) @ q / n
    jac = (m[j, l, None] * e[i] + m[i, l, None] * e[j] + m[i, j, None] * e[l]) * mul[:, None]
    b = f.T @ v / n
    h = f - f.mean(0) - v @ b.T
    d = jac - f.T @ ((t + 2 / (k + r2)) * x) / n - b

    # Strictly SPD Riesz metric g = H^T H + D D^T + n*rho*I yields K >= 0 and F in one solve.
    g = h.T @ h + d @ d.T
    g.diagonal().add_(n * rho)
    sol = torch.linalg.solve_triangular(torch.linalg.cholesky(g), torch.cat((d, h.T @ y), 1), upper=False)
    j, u = sol[:, :k], sol[:, k:]
    return n * (j.T @ j), j.T @ u


class LdE(torch.nn.Module):
    """BatchNorm-style two-block bounded oblique decomposition layer."""

    def __init__(
        self,
        dim: int,
        rank: int,
        max_tilt: float = 0.0,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not (0 < rank < dim and 0 <= max_tilt < float("inf")):
            raise ValueError("Expected 0 < rank < dim and finite nonnegative max_tilt")
        self.dim = dim
        self.rank = rank
        self.max_tilt = float(max_tilt)
        # Initialize theta buffer to the leading orthonormal columns: (U,) if
        # max_tilt == 0, else (U, T) with zero tilt.
        u0 = torch.eye(dim, rank, dtype=dtype, device=device)
        state = u0.unsqueeze(0) if self.max_tilt == 0.0 else torch.stack((u0, torch.zeros_like(u0)))
        self.register_buffer("theta", state)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split h into (A, B) with A + B = h; refit theta in train() mode."""
        if self.training:
            d, r, cap = self.dim, self.rank, self.max_tilt
            if h.size(-1) != d or not h.is_floating_point():
                raise ValueError("Expected floating-point tensor of shape (..., dim)")
            with torch.no_grad():
                # Stage 1: center, symmetrically whiten in float64, and solve
                # for the unique maximum generalized-Rayleigh volume mode.
                z = h.reshape(-1, d).double()
                n, s = len(z), d - r
                eps = torch.finfo(z.dtype).eps
                eye_d = torch.eye(d, dtype=z.dtype, device=z.device)
                z = z - z.mean(0)
                w = _white(z)
                z = z @ w

                # Factorizable exponential tilt w_i propto exp(-||z_i||^2 / (2d))
                # preserves independence while bounding 3rd/4th cumulant slices.
                wt = (-z.square().mean(1) / 2).softmax(0)
                x = z - wt @ z
                xx = (x[:, :, None] * x[:, None, :]).flatten(1)
                c0 = (wt @ xx).reshape(d, d)
                cc = c0[:, :, None, None] * c0
                t4 = ((xx.T * wt) @ xx).reshape(d, d, d, d)
                t4 = t4 - cc - cc.transpose(1, 2) - cc.transpose(1, 3)
                b = torch.cat(((2 / d) ** 0.5 * ((x.T * wt) @ xx), t4.reshape(d * d, -1)))

                # Orthonormal traceless symmetric basis; contract the shared Gram
                # P = B^T B for tr(MB)^2, ||[M, B]||^2, and ||MB||^2.
                i, j = torch.triu_indices(d, d, 1, device=z.device)
                off = eye_d[i, :, None] * eye_d[j, None, :]
                diag = eye_d.cumsum(0)[:-1] - torch.arange(1, d, device=z.device)[:, None] * eye_d[1:]
                basis = torch.cat(((off + off.mT) / 2**0.5, torch.diag_embed(diag / diag.norm(dim=1, keepdim=True))))
                u_bas = basis.flatten(1)
                gram = b.T @ b
                rot = gram.reshape(d, d, d, d).transpose(1, 2)
                den = (basis @ rot.diagonal(dim1=0, dim2=1).sum(-1)).flatten(1) @ u_bas.T
                num = u_bas @ (rot.reshape_as(gram) + (2 / d) * gram) @ u_bas.T - den
                den.diagonal().add_(1)
                chol = torch.linalg.cholesky(den)
                half = torch.linalg.solve_triangular(chol, num, upper=False)
                e, vec = torch.linalg.eigh(torch.linalg.solve_triangular(chol, half.T, upper=False))
                if not (e[-1] - e[-2] > len(e) * eps * e.abs().max().clamp_min(1)):
                    raise ValueError("Unresolved volume mode")
                m = torch.linalg.solve_triangular(chol.T, vec[:, -1:], upper=True)
                levels, axes = torch.linalg.eigh(((m.T / m.norm()) @ u_bas).reshape(d, d))
                if 2 * r != d:
                    gap = levels[:r].sum() + levels[-r:].sum()
                    if not (gap.abs() > d * eps):
                        raise ValueError("Ambiguous unequal-rank sign")
                    if gap < 0:
                        axes, levels = axes.flip(1), -levels.flip(0)
                if not (levels[-r] - levels[-r - 1] > d * eps):
                    raise ValueError("Unresolved rank boundary")
                v = axes.roll(r, dims=1).T

                # Stage 2: three serial coupled balance updates with block re-whitening.
                ir = torch.eye(r, dtype=z.dtype, device=z.device)
                is_ = torch.eye(s, dtype=z.dtype, device=z.device)
                eye_rs = torch.eye(r * s, dtype=z.dtype, device=z.device)
                for turn in range(3):
                    x, y = (z @ v.T).split((r, s), 1)
                    if turn:
                        v = torch.cat((_white(x) @ v[:r], _white(y) @ v[r:]))
                        x, y = (z @ v.T).split((r, s), 1)
                    kx, fx = _response(x, y)
                    ky, fy = _response(y, x)
                    c = x.T @ y / n
                    a_blk = (1 + 1 / n) * eye_rs + torch.kron(kx, is_)
                    b_blk = (1 + 1 / n) * eye_rs + torch.kron(ir, ky)
                    sys_g = torch.cat((torch.cat((a_blk, eye_rs), 1), torch.cat((eye_rs, b_blk), 1)))
                    rhs = torch.stack((c + fx, c + fy.T)).reshape(-1, 1)
                    X, Y = torch.cholesky_solve(-rhs, torch.linalg.cholesky(sys_g)).reshape(2, r, s)
                    step = torch.zeros_like(w)
                    step[:r, r:], step[r:, :r] = X, Y.T
                    if not (step.norm() <= 4):
                        raise ValueError("Unreliable update")
                    v = torch.matrix_exp(step) @ v

                # Stage 3: lift back to observation space, clip the involution
                # 2P - I symmetrically under P <-> I - P, and extract (U, T).
                v = v @ w
                masked = v.clone()
                masked[r:] = 0
                p = torch.linalg.solve(v, masked).T
                skew = p - p.mT
                tilt = float(skew.norm()) / 2**0.5
                if tilt > cap:
                    scale = cap / tilt
                    sym = p + p.mT - eye_d
                    sv, q = torch.linalg.eigh(0.5 * (sym + sym.mT))
                    clipped = sv.sign() * (1.0 + scale**2 * (sv.square() - 1.0)).clamp_min(0.0).sqrt()
                    p = 0.5 * (eye_d + (q * clipped) @ q.mT + scale * skew)
                u, rf = torch.linalg.qr(torch.linalg.svd(p).Vh[:r].mT)
                u = u * torch.where(rf.diagonal() < 0, -1.0, 1.0).to(u)
                if cap == 0.0:
                    state = u.unsqueeze(0)
                else:
                    t = p @ u - u
                    t = t - u @ (u.mT @ t)
                    t_norm = float(t.norm())
                    state = torch.stack((u, t * (cap / t_norm) if t_norm > cap else t))

                # Cast to buffer dtype/device in contiguous layout before committing.
                state = state.to(self.theta).contiguous()
                if not torch.isfinite(state).all():
                    raise ValueError("Nonfinite state")

            # Compute output with the immutable state first (preserving autograd
            # across repeated forwards and checking device/dtype before mutation).
            u = state[0]
            a = (h @ (u if len(state) == 1 else u + state[1])) @ u.mT
            with torch.no_grad():
                self.theta.copy_(state)
            return a, h - a

        # eval() mode: apply the frozen projector directly.
        u = self.theta[0]
        a = (h @ (u if len(self.theta) == 1 else u + self.theta[1])) @ u.mT
        return a, h - a
