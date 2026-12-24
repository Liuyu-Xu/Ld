"""Original and fixed-input analytic objectives for balanced ISA."""

from typing import Callable, NamedTuple

import torch

from ._geometry import _center


def _whiten(a, b):
    a = a - a.mean(dim=0)
    b = b - b.mean(dim=0)
    covariance = (a.mT @ a + b.mT @ b) / (len(a) - 1)
    chol, info = torch.linalg.cholesky_ex(covariance, check_errors=False)
    if info != 0 or not chol.isfinite().all():
        return None
    return tuple(torch.linalg.solve_triangular(chol, branch.mT, upper=False).mT for branch in (a, b))


def _rbf(x):
    sqnorm = x.square().sum(dim=-1, keepdim=True)
    distance_squared = (sqnorm + sqnorm.mT).baddbmm(x, x.mT, alpha=-2.0)
    return (-0.5 * distance_squared.clamp_min(0)).exp()


def _hsic(a, b):
    ka, kb = _rbf(a), _rbf(b)
    ma, mb = ka.mean(dim=-1), kb.mean(dim=-1)
    joint_mean = (ka * kb).mean(dim=(-2, -1))
    row_product = (ma * mb).mean(dim=-1)
    grand_product = ma.mean(dim=-1) * mb.mean(dim=-1)
    return (joint_mean - 2 * row_product + grand_product).mean()


def _flat_branches(a, b):
    if a.ndim < 2 or a.shape != b.shape:
        raise ValueError("both branches must have the same shape with sample and feature axes")
    return a.flatten(end_dim=-2), b.flatten(end_dim=-2)


def _full_hsic(a, b):
    a, b = _flat_branches(a, b)
    n, d = a.shape
    if n < 2:
        return a.new_full((), float("nan"))
    whitened = _whiten(a, b)
    if whitened is None:
        return a.new_full((), float("nan"))
    a, b = whitened
    return _hsic(a.reshape(-1, n, d), b.reshape(-1, n, d))


def _check_radial_width(width):
    if width < 2 or width % 2:
        raise ValueError("radial requires a positive even feature dimension")


def radial_objective(a, b):
    a, b = _flat_branches(a, b)
    _check_radial_width(a.shape[-1])
    if len(a) < 2:
        return a.new_full((), float("nan"))
    a = a - a.mean(dim=0)
    b = b - b.mean(dim=0)
    covariance = (a.mT @ a + b.mT @ b) / (len(a) - 1)
    return _radial_from_covariance(a, b, covariance)


def _radial_from_covariance(a, b, covariance):
    if not covariance.isfinite().all():
        return a.new_full((), float("nan"))
    chol, info = torch.linalg.cholesky_ex(covariance, check_errors=False)
    if info != 0:
        return a.new_full((), float("nan"))
    radius_a = torch.linalg.solve_triangular(chol, a.mT, upper=False).norm(dim=0).mean()
    radius_b = torch.linalg.solve_triangular(chol, b.mT, upper=False).norm(dim=0).mean()
    rank = a.shape[-1] // 2
    value = chol.diagonal().log().sum() + rank * ((radius_a / rank).log() + (radius_b / rank).log()) + 2 * rank
    return value if value.isfinite() else a.new_full((), float("nan"))


def _kernel(y):
    norms = y.square().sum(dim=1, keepdim=True)
    distances = (norms + norms.mT).addmm_(y, y.mT, alpha=-2.0)
    return distances.clamp_min_(0).mul_(-0.5).exp_()


def _hsic_metric_grad(x, kernel, other, means):
    weights = other.clone().sub_(means[:, None]).sub_(means[None, :]).add_(means.mean()).mul_(kernel)
    laplacian_x = weights.sum(dim=1, keepdim=True) * x - weights @ x
    gradient = (-1 / len(x)**2) * (x.mT @ laplacian_x)
    return (gradient + gradient.mT) * 0.5


def _radial_metric_grad(x, radii, rank):
    # A zero sample norm has the zero subgradient in the original PyTorch loss.
    inverse = torch.where(radii > 0, radii.reciprocal(), 0.)
    return (rank / (2 * radii.sum())) * (x.mT @ (inverse[:, None] * x))


class _OriginalISAScore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, x, scatter, identity, kind):
        ctx.valid = False
        ctx.projector_shape = p.shape
        if len(x) < 2:
            return p.new_full((), float("nan"))
        complement = identity - p
        contrast = p - complement
        cov = (scatter + contrast.mT @ scatter @ contrast) * 0.5
        if not bool(cov.isfinite().all()):
            return p.new_full((), float("nan"))
        chol, info = torch.linalg.cholesky_ex(cov, check_errors=False)
        if int(info) or not bool(chol.isfinite().all()):
            return p.new_full((), float("nan"))

        factors = torch.linalg.solve_triangular(chol, torch.cat((p.mT, complement.mT), dim=1), upper=False)
        fa, fb = factors.split(p.size(0), dim=1)
        a, b = x @ fa.mT, x @ fb.mT
        if kind == "hsic":
            ka, kb = _kernel(a), _kernel(b)
            ma, mb = ka.mean(dim=1), kb.mean(dim=1)
            value = (ka * kb).mean() - 2 * (ma * mb).mean() + ma.mean() * mb.mean()
            intermediates = ka, kb, ma, mb
        else:
            ra, rb = a.norm(dim=1), b.norm(dim=1)
            rank = p.size(0) // 2
            value = chol.diagonal().log().sum() + rank * ((ra.mean() / rank).log() + (rb.mean() / rank).log()) + 2 * rank
            intermediates = ra, rb

        ctx.kind = kind
        ctx.valid = bool(value.isfinite())
        ctx.save_for_backward(p, complement, x, scatter, chol, *intermediates)
        return value if ctx.valid else p.new_full((), float("nan"))

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.valid:
            return grad_output.new_full(ctx.projector_shape, float("nan")), None, None, None, None
        p, complement, x, scatter, chol, *intermediates = ctx.saved_tensors
        inverse = torch.cholesky_inverse(chol)
        if ctx.kind == "hsic":
            ka, kb, ma, mb = intermediates
            ga, gb = _hsic_metric_grad(x, ka, kb, mb), _hsic_metric_grad(x, kb, ka, ma)
        else:
            ra, rb = intermediates
            rank = p.size(0) // 2
            ga, gb = _radial_metric_grad(x, ra, rank), _radial_metric_grad(x, rb, rank)

        gp, gr = ga @ p, gb @ complement
        cov_grad = -inverse @ (p.mT @ gp + complement.mT @ gr) @ inverse
        if ctx.kind == "radial":
            cov_grad = cov_grad + 0.5 * inverse
        gradient = 2 * ((gp - gr) @ inverse + scatter @ (p - complement) @ cov_grad)
        return grad_output * gradient, None, None, None, None


class _PreparedISA(NamedTuple):
    centered: torch.Tensor
    gram: torch.Tensor
    scatter: torch.Tensor
    identity: torch.Tensor
    kind: str

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        return _OriginalISAScore.apply(p, self.centered, self.scatter, self.identity, self.kind)


class _ISAObjective(NamedTuple):
    kind: str
    evaluate: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.evaluate(a, b)

    def prepare(self, h: torch.Tensor) -> _PreparedISA:
        """Prepare the analytic score of a projector for fixed observations."""
        if h.ndim != 2:
            raise ValueError("prepare requires a 2D observation matrix")
        if self.kind == "radial":
            _check_radial_width(h.shape[-1])
        x = _center(h.detach()) if len(h) else h.detach()
        gram = x.mT @ x
        scatter = gram / max(1, len(x) - 1)
        identity = torch.eye(h.shape[-1], dtype=h.dtype, device=h.device)
        return _PreparedISA(x, gram, scatter, identity, self.kind)


hsic = _ISAObjective("hsic", _full_hsic)
radial = _ISAObjective("radial", radial_objective)
