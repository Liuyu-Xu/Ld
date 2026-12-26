<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

# Ld / LdEs / LdE

Three PyTorch modules that linearly decompose observations along the last dimension into two complementary branches ($A + B = H$). **LdE** estimates a bounded oblique projector directly from observations with no external loss or step size. **Ld** and **LdEs** optimize a caller-supplied scalar objective and step size using scheduled rank-one exchanges with projected displacement correction (`Ld`) or safeguarded BB relaxation with zero-tilt exchanges (`LdEs`).

| Module | Constructor | State Update | Return Value | `state_dict` |
|---|---|---|---|---|
| [LdE](src/ld/lde.py) | `LdE(dim, rank, max_tilt=0.0, *, groups=1, device=None, dtype=None)` | `model(H)` in `train()` mode updates buffer; frozen in `eval()` | `(A, B)` | `theta` (buffer) |
| [Ld](src/ld/decomposition.py) | `Ld(basis, max_tilt=0.0)` | `model.fit_(H, objective, step_size, *, probe=True, generator=None)` | Terminal scalar loss | `theta`, `last_step` |
| [LdEs](src/ld/ldes.py) | `LdEs(basis, max_tilt=0.0)` | Same as `Ld` | Terminal scalar loss | `theta`, `last_step` |

All three classes inherit directly from `nn.Module`. Calling `model(H)` returns two complementary tensors matching `H.shape`, differentiable with respect to `H`. **LdE** is a self-contained single-file module (`import torch` only) with a `BatchNorm`-style `__init__` / `forward` interface: `theta` is registered as a buffer (no `fit_` and no trainable `nn.Parameter`), so it can be embedded inside neural networks without external optimizers violating projection manifold constraints. See the [migration and formula guide](docs/lde.md) for mathematical details and legacy checkpoint conversion.

```python
import torch
from ld import Ld, LdE, LdEs, hsic

g = torch.Generator().manual_seed(17)
H = torch.randn(256, 4, dtype=torch.float64, generator=g).pow(3)
basis = torch.eye(4, dtype=H.dtype)[:, :2]

# LdE: train() forward estimates and caches theta; eval() freezes theta for arbitrary batch sizes
model = LdE(4, 2, max_tilt=0.3, dtype=H.dtype)
a, b = model(H)                  # default train() mode: estimates projector & updates buffer theta
torch.testing.assert_close(a + b, H)
model.eval()
a_eval, b_eval = model(H[:8])    # eval() mode: frozen theta, supports small batches or single rows
torch.testing.assert_close(a_eval + b_eval, H[:8])

# Grouped parallel LdE: solve G independent mixtures (G, N, d) in one batched pass
H_grp = torch.randn(8, 256, 4, dtype=torch.float64, generator=g).pow(3)
grouped = LdE(4, 2, max_tilt=0.3, groups=8, dtype=H_grp.dtype)
a_grp, b_grp = grouped(H_grp)
torch.testing.assert_close(a_grp + b_grp, H_grp)

# Ld and LdEs: caller-supplied scalar objective and step size
for solver in (Ld, LdEs):
    model = solver(basis, max_tilt=0.3)
    loss = model.fit_(H, hsic, 16.0, generator=torch.Generator().manual_seed(23))
    assert torch.isfinite(loss)
    a, b = model(H)
    torch.testing.assert_close(a + b, H)
```

## Shared Decomposition Geometry

For $H \in \mathbb{R}^{n \times d}$, a full-column-rank basis yields an orthonormal frame $U \in \mathbb{R}^{d \times r}$ via positive-diagonal thin QR, with tilt $T = 0$. The tilt cap $c$ corresponds to `max_tilt`:

$$
U^\top U = I,\quad U^\top T = 0,\quad \Vert T \Vert_F \le c,
\qquad P = (U + T)U^\top,\quad A = HP,\quad B = H - A.
$$

Because $U^\top(U + T) = I$, the projector is strictly idempotent ($P^2 = P$) with $\mathrm{rank}(P) = r$, and both $P$ and $I - P$ have operator norm bounded by $\sqrt{1 + c^2}$. When $c = 0$, $T$ is omitted and $P = UU^\top$ is orthogonal.

## LdE · Single Volume Mode & Unit Response

1. **Global Volume Mode.** Flatten sample dimensions and center/symmetrically whiten in `float64`. Form exponentially tilted third- and fourth-order cumulant slices, then solve a single generalized Rayleigh problem on the traceless symmetric space to identify the initial rank-$r$ partition.
2. **Three Coupled Local Balances.** Within each block, freeze the tilted center and compress a unit-norm feature tensor ($\Vert f(v) \Vert < 1$) isometrically to obtain a strictly positive semidefinite Riesz stiffness $K \succeq 0$ and cross-block coupling force $F$ via analytic Jacobians. Solve the joint SPD balance system for oblique updates $(X, Y)$ and advance with $`\exp\left(\begin{smallmatrix} 0 & X \\ Y^\top & 0 \end{smallmatrix}\right)`$ for three fixed serial turns.
3. **Bounded Lift & Atomic Commit.** Lift back to observation space, clip the involution $2P - I$ symmetrically under $P \leftrightarrow I - P$ using pure sync-free tensor ops, extract $(U, T)$, and atomically write the buffer `theta` after validating finiteness.

`LdE` exposes only `__init__` and `forward`, requires no external objective, step size, random probes, second-mode selection, or BB refinement, and caches static `float64` basis and triple tables lazily per device outside `state_dict`. Setting `groups > 1` runs `groups` independent mixtures `(groups, ..., dim)` in parallel via batched `torch.linalg`. Singular covariances, unresolved spectral boundaries, or unreliable updates raise an exception while leaving the previous `theta` intact. High-dimensional small-sample weak-signal blocks can still misgroup; see [docs/lde.md](docs/lde.md) for formulas, limits, and legacy checkpoint migration.

## Shared Local Update for Ld and LdEs

Let $J_H(U, T) = L(A, B)$ be the scalar objective with initial tangent history $m = 0$.

**Compensated Tangent Gradient.** Given raw gradients $G_U, G_T$, moving $U$ requires projecting $T$ back onto the new orthogonal complement. Differentiating the retraction yields $dT = (I - UU^\top)\Delta_T - U\Delta_U^\top T$, giving the compensated Riemannian gradient:

$$
g_U = G_U - U\mathrm{sym}(U^\top G_U) - T G_T^\top U,
\qquad g_T = (I - UU^\top)G_T,
\qquad \mathrm{sym}(M) = \frac{1}{2}(M + M^\top).
$$

**Impulse & Retraction.** Scale the negative gradient to $v = -\eta g$ and use its cosine $q$ with the prior tangent displacement $m$ to damp opposing history or add bounded aligned history (zero when either norm vanishes):

$$
\alpha = 1 + \frac{1}{2}\min(0, q),\quad
\beta = \max(0, q)\min\left(1, \frac{\alpha \Vert v \Vert}{\Vert m \Vert}\right),\quad
\Delta = \alpha v + \beta m,
\qquad U_+ = \mathrm{qr_+}(U + \Delta_U),\quad
T_+ = \mathrm{clip_c}\left[(I - U_+ U_+^\top)(T + \Delta_T)\right].
$$

`clip` bounds the Frobenius norm by $c$. Before retraction, $\langle g, \Delta \rangle \le 0$ holds because only history aligned with $-g$ is added. After each ordinary step, the realized tangent displacement is stored in `last_step`.

## Ld · Original Objective, Rank-One Exchanges & Projected Displacement Correction

1. Propose an ordinary local step using the gradient of $J_H$. When `probe=True`, the first exchange round triggers at valid step 8.
2. Sample unit directions $a \in \mathrm{col}(U)$ and $b \in \mathrm{col}(U)^\perp$ via projected Gaussian draws. The zero-tilt exchange candidate $W$ satisfies

   $$
   p = U^\top a,\qquad W = U + (b - a)p^\top,\qquad WW^\top = UU^\top - aa^\top + bb^\top,
   $$

   swapping out $a$ for $b$. Candidates are QR-corrected and scored (up to 8 per round, or 1 for 2D rank-1). If any strictly beats the ordinary proposal, the lowest-loss candidate is committed.
3. If all zero-tilt exchange candidates lose, only the lowest-loss finite candidate is refined along the two active axes. Let $X = \delta W$, $Y = X + \delta T$, $G_W, G_T$ be the step-scaled gradients (with $G_T$ projected onto $W^\perp$), and $\Pi$ be the orthogonal projection onto allowed row-space motions $-a\xi^\top U + \zeta p^\top$ ($\xi \in \mathrm{col}(U)\cap a^\perp$, $\zeta \in \mathrm{col}(U)^\perp \cap b^\perp$):

   $$
   \delta P = YW^\top + WX^\top,\qquad \Vert \delta P \Vert_F^2 = \Vert X \Vert_F^2 + \Vert Y \Vert_F^2,
   $$

   $$
   X_0 = \Pi G_W,\qquad \rho^2 = \Vert X_0 \Vert_F^2 + \Vert X_0 + G_T \Vert_F^2,\qquad K = \Pi(G_W - G_T),
   $$

   $$
   (X, Y) = -\rho \frac{(K, G_T)}{\sqrt{\Vert K \Vert_F^2 + \Vert G_T \Vert_F^2}},\qquad \delta T = Y - X.
   $$

   By Cauchy–Schwarz, this achieves maximal first-order descent within the projection displacement budget $\rho$ (orthogonal mode restricts $Y = X$). Tilt is transported to the new row span, followed by QR and clipping.
4. Only a candidate with strictly lower original loss than the ordinary proposal is committed, resetting `last_step` and restoring the 8-step probe interval; otherwise the ordinary proposal is committed and the probe delay doubles up to 64.

### Full-Batch Fitting (`fit_`)

`model.fit_(H, objective, step_size, *, probe=True, generator=None)` fits in place on fixed observations and returns the detached terminal training loss (`Ld` runs up to 80 steps; `LdEs` budgets are listed below).

For `(n, 4)` rank-2 CPU `float64` fits with built-in `hsic` or `radial`, `Ld` caches sample statistics and uses analytic gradients. With `probe=True`, the terminal proposal also supports `float32` and custom objectives and can rescue nonfinite early breaks. Analytic probed fits monitor committed parameter Frobenius displacement from step 12 onward and stop early after two consecutive steps below `2e-4` with zero extra objective evaluations.

At termination on 4D rank-2 inputs, `Ld` computes symmetric whitening $W = (X^\top X / n)^{-1/2}$, evaluates real frequency-domain curvatures $R_m$ along 10 rays, minimizes $\sum_m \Vert [D, R_m] \Vert_F^2$ over unit traceless symmetric matrices, maps the top-2 eigenspace back via $P_0 = (WQ_+)(W^{-1}Q_+)^\top$ with closed-form bisector clipping, and falls back to an ambient-coordinate proposal if needed—accepting the first geometrically valid finite strict improvement (at most 3 terminal forward evaluations).

## LdEs · Safeguarded BB Relaxation & Zero-Tilt Exchanges

1. Relax on fixed $J_H$ for up to 40 steps, removing the outward radial component of $g_T$ whenever $\Vert T \Vert_F$ hits the cap within relative tolerance `1e-6` and $\langle T, g_T \rangle < 0$.
2. Project consecutive step and gradient differences $(s, y)$ onto the current tangent space and alternate Barzilai–Borwein step estimates $\langle s, s \rangle / \langle s, y \rangle$ and $\langle s, y \rangle / \langle y, y \rangle$, clamped to `[0.1, 16]` times the base step size with pre-retraction radius `0.6`. Plateau, rate-extrapolation, and small-gradient early stopping are checked before differentiation.
3. Align frames via SVD of the tilt and test zero-tilt quarter-turns across aligned, 45°-rotated, and random frames ($k = \min(r, d - r)$), selecting up to two distinct groups per round and relaxing each for up to 12 steps.
4. For balanced even-dimensional CPU `float64` 2D inputs with built-in `hsic` or `radial`, cached analytic scoring evaluates $UU^\top - aa^\top + bb^\top$ directly and only retracts selected seeds.
5. Polish for up to 16 steps when an exchange succeeds or initial relaxation finishes finitely without early stop (up to 1 round for $k \le 2$, or up to $k$ rounds for $k \ge 3$). Cached paths verify the proposed endpoint against the initial state using at most two original-objective calls and commit only on a strict improvement (or nonfinite rescue).

With `probe=False`, `Ld` and `LdEs` share the same 80-step local update path.

## Unified PyTorch Comparison

Two registered 4D `2+2` development benchmarks are evaluated: `ITE-2geom` and spherical ISA. Per-branch holdout MSE is normalized by true branch energy and minimized over the two branch matchings. Strict pass thresholds (`<`) are `0.1` (ITE), `0.001` (spherical clean), and `0.05` (spherical noisy). Invalid outputs count as failures; valid out-of-threshold scores enter error aggregates.

Timings are measured on single-threaded CPU (`float64`) after warmup with rotated and reversed paired runs (taking the median of two independent fits per case), covering initialization, fitting, and selection while excluding I/O, input generation, and holdout scoring. The archive panel times all 121 cases; the replay panel covers 150 cases per condition (600 total), timing the first 30 seeds per condition (120 timed cases). MISA-GP runs on the archive panel only (10 starts summed as one fit).

| Method | Archive Fails | Mean NMSE | Median NMSE | Median ms | Replay Fails | Mean NMSE | Median NMSE | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ld | 0/121 | 0.009669 | 0.007688 | 222.08 | 1/600 | 0.010309 | 0.006703 | 219.18 |
| LdEs | 0/121 | 0.008629 | 0.007244 | 162.51 | 0/600 | 0.007669 | 0.006251 | 162.13 |
| **LdE** | **0/121** | **0.004574** | **0.003007** | **14.50** | 1/600 | **0.005107** | **0.002659** | **15.48** |
| RP1–RADICAL | 1/121 | 0.022236 | 0.011977 | 62.70 | 21/600 | 0.017168 | 0.009169 | 21.20 |
| FastICA + Original Loss | 0/121 | 0.015170 | 0.011977 | 67.67 | 17/600 | 0.011188 | 0.009169 | 16.06 |
| MISA-GP (10 starts) | 100/121 | 0.834724 | 0.998238 | 8,179.97 | — | — | — | — |

Relative to the pre-volume `LdE`, mean NMSE dropped by **47.29%** on the archive panel and **32.90%** on the replay panel. The sole replay exceedance occurs on noisy 256-row spherical data (seed `9178`: `0.060590` vs threshold `0.05`). On replay, `LdE` achieves median NMSE `0.001179` (ITE clean) and `0.005458` (ITE noisy) vs `LdEs`'s `0.005275` and `0.009957`, while `LdEs` has slightly lower median NMSE on spherical data. Pairwise, `LdE` is faster than both `Ld` and `LdEs` on all 241 timed inputs, and faster than FastICA + Original Loss on `56/60` ITE replay inputs and `1/60` spherical replay inputs.

All three external baselines are PyTorch ports whose core operators passed fixed-input numerical verification against native MATLAB (`< 1e-9`), though none matches native MATLAB end-to-end across all projections within `1e-6` modulo branch swap. These timings and rankings apply strictly to the PyTorch implementations on the fixed 4D development panels.

## Running & Reproducing

The `ld` package depends only on PyTorch (`src/ld/lde.py` is standalone and only imports `torch`). Full tests and benchmark scripts additionally require NumPy, SciPy, and the local experiment datasets. Run from the repository root:

```powershell
$env:PYTHONPATH = 'src;.'
python -B -m unittest discover -s tests
```

Local benchmark archives are stored separately. The 2026-12-14 [detailed breakdown](results/torch_six_volume/report.md), [interactive report](results/torch_six_volume/report.html), and [reproduction steps](results/torch_six_volume/reproduce.md) record the unified six-method comparison for the volume-mode + unit-response `LdE` core; subsequent updates wrapped `LdE` into a standalone `BatchNorm`-style `__init__` / `forward` layer with lazy per-device `float64` caches, sync-free clipping, and optional `groups > 1` batched execution while preserving numerical equivalence. To re-validate existing benchmark outputs, run:

```powershell
python -B -m experiments.static_isa.report_torch_six
```

Earlier archives—including the 2026-12-13 [unified PyTorch comparison](results/torch_six/report.md) and [native baseline comparison](results/lde_six/report.md) (with 6D/8D fixed mixtures), plus the [LdEs ablation](results/ldes_exchange_turn/report.md) and [experiment log](experiment-plan.md)—retain their original protocols.
