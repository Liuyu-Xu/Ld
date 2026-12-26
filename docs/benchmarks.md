# Benchmarks · 2026-12-26

[English README](../README.md) · [简体中文 README](../README.zh-CN.md) · [LdE 原理与迁移](lde.md) · [LdE Source](../src/ld/lde.py)

Environment: Intel Core Ultra 7 356H · NVIDIA GeForce RTX 5060 Laptop GPU · PyTorch `2.10.0+cu128`.
All 4D and 6D/8D comparison timings run on **single-threaded CPU (`float64`)** after warmup with rotated and counter-ordered paired runs (taking the median of two independent fits per case). Timings cover initialization, fitting, and selection while excluding I/O, input generation, and holdout scoring.

---

## 1. Unified 4D PyTorch Comparison (6 Methods)

Two registered 4D `2+2` development benchmarks are evaluated: `ITE-2geom` and spherical ISA. Strict pass thresholds (`<`) are `0.1` (ITE), `0.001` (spherical clean 4096), and `0.05` (spherical noisy 256).

### 1.1 Archive Panel (121 Cases, All Timed)

| Method | Fails / Total | Mean NMSE | Median NMSE | Worst NMSE | Median ms | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ld | 0 / 121 | 0.009669 | 0.007688 | 0.054664 | 139.732 | 193.008 | 480.433 |
| LdEs | 0 / 121 | 0.008629 | 0.007244 | 0.025908 | 93.775 | 128.664 | 332.865 |
| **LdE** | **0 / 121** | **0.004574** | **0.003007** | **0.021777** | **7.094** | **9.823** | **16.478** |
| RP1–RADICAL | 1 / 121 | 0.022236 | 0.011977 | 0.871986 | 29.840 | 87.631 | 336.600 |
| FastICA + Original Loss | 0 / 121 | 0.015170 | 0.011977 | 0.085665 | 32.928 | 90.588 | 333.936 |
| MISA-GP (10 starts) | 100 / 121 | 0.834724 | 0.998238 | 1.109326 | 4,639.091 | 5,700.156 | 10,068.150 |

- Pairwise vs `LdEs`: `LdE` is faster on `121/121` inputs (**91.36%** median time reduction) with lower NMSE on `103/121`.
- Pairwise vs `FastICA + Original Loss`: `LdE` is faster on `92/121` inputs with lower NMSE on `109/121`.

### 1.2 Replay Panel (600 Cases, 120 Timed)

| Method | Fails / Total | Mean NMSE | Median NMSE | Worst NMSE | Median ms | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ld | 1 / 600 | 0.010309 | 0.006703 | 1.010003 | 70.404 | 75.340 | 127.906 |
| LdEs | 0 / 600 | 0.007669 | 0.006251 | 0.046332 | 50.000 | 50.773 | 82.069 |
| **LdE** | 1 / 600 | **0.005107** | **0.002659** | 0.060590 | 5.015 | **6.320** | **10.548** |
| RP1–RADICAL | 21 / 600 | 0.017168 | 0.009169 | 0.961493 | 6.643 | 38.400 | 302.371 |
| FastICA + Original Loss | 17 / 600 | 0.011188 | 0.009169 | 0.068260 | **4.959** | 38.259 | 300.660 |

- Pairwise vs `LdEs`: `LdE` is faster on `120/120` timed inputs (**88.63%** median time reduction) with lower NMSE on `398/600`.
- Pairwise vs `FastICA + Original Loss`: `LdE` achieves lower NMSE on `546/600`, is faster on `56/60` ITE inputs and `0/60` spherical inputs, and cuts mean time by **6.1×** and P95 latency by **28.5×**.
- Sole exceedance for `LdE`: spherical noisy 256, seed `9178` (`0.060590` vs threshold `0.05`).
- Numerical equivalence vs the frozen 2026-12-14 volume solver: `721/721` cases agree within `1e-15` (max absolute difference `9.71e-17`, `0` invalid outputs).

### 1.3 Replay Per-Condition Breakdown (Median NMSE / Median ms)

| Condition (150 cases, 30 timed) | Ld | LdEs | **LdE** | RP1–RADICAL | FastICA + Original Loss |
|---|---|---|---|---|---|
| ITE Clean 256 | 0.005971 / 95.63 | 0.005275 / 53.22 | **0.001179 / 4.96** | 0.007938 / 36.93 | 0.007938 / 40.26 |
| ITE Noisy 256 | 0.010087 / 65.48 | 0.009957 / 54.52 | **0.005458 / 4.93** | 0.016988 / 29.24 | 0.016988 / 29.45 |
| Spherical Clean 4096 | **0.0000664** / 49.75 | 0.0000668 / 50.73 | 0.0000843 / 10.22 | 0.000566 / 5.61 | 0.000566 / **3.00** |
| Spherical Noisy 256 | 0.012541 / 76.12 | **0.011063** / 44.12 | 0.011212 / 4.93 | 0.013784 / **2.14** | 0.013784 / 2.32 |

### 1.4 Native MATLAB Consistency Notes

All three external baselines are PyTorch ports whose core operators passed fixed-input numerical verification against native MATLAB (`< 1e-9`). End-to-end independent solves match native MATLAB within `1e-6` modulo branch swap on `352/721` (`RP1–RADICAL`), `352/721` (`FastICA + Original Loss`), and `0/121` (`MISA-GP`, whose native MATLAB `fmincon` interior-point internals are not fully public; see [MathWorks Interior-Point Algorithm](https://www.mathworks.com/help/optim/ug/constrained-nonlinear-optimization-algorithms.html)). Pass/fail agreement with native MATLAB is `719/721`, `720/721`, and `121/121` respectively.

---

## 2. 6D & 8D Fixed Spherical ISA Mixtures (20 Starts Each)

Single-threaded CPU `float64`, 4,096 training rows, 4,096 holdout rows, `max_tilt = 0.8`, pass threshold `< 0.05`. Each dimension uses one fixed mixing matrix with 20 random initial bases (measuring initialization sensitivity and speed; `Ld` and `LdEs` NMSE match archived records within `< 1e-12`).

| Dimension | Method | Fails / Total | Mean NMSE | Median NMSE | Worst NMSE | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 6D (`3+3`) | Ld | 8 / 20 | 0.261842 | **0.0000877** | 0.683816 | 170.475 | 179.761 |
| 6D (`3+3`) | LdEs | 1 / 20 | 0.034439 | 0.0000878 | 0.687116 | 108.522 | 120.783 |
| 6D (`3+3`) | **LdE** | **0 / 20** | **0.0001167** | 0.0001167 | **0.0001167** | **13.350** | **13.999** |
| 8D (`4+4`) | Ld | 4 / 20 | 0.075675 | 0.0001452 | 0.497107 | 153.533 | 163.331 |
| 8D (`4+4`) | LdEs | 0 / 20 | 0.0001462 | 0.0001453 | 0.0001565 | 118.828 | 207.573 |
| 8D (`4+4`) | **LdE** | **0 / 20** | **0.0001205** | **0.0001205** | **0.0001205** | **17.723** | **18.707** |

- 6D paired time reduction: **92.22%** vs `Ld` (`20/20` faster), **87.56%** vs `LdEs` (`20/20` faster).
- 8D paired time reduction: **88.43%** vs `Ld` (`20/20` faster), **84.42%** vs `LdEs` (`20/20` faster), with lower NMSE than both `Ld` and `LdEs`.

---

## 3. Grouped Parallel Scaling: `LdE(..., groups=G)`

Steady-state `train()` forward comparing `G` sequential `groups=1` calls against one batched `groups=G` call (`n = 256`, `max_tilt = 0.3`, reused cached modules, median of 7 runs; GPU: `NVIDIA GeForce RTX 5060 Laptop GPU`).

| Device | Dtype | Dim | Groups `G` | Sequential ms | Grouped ms | Amortized ms / mix | Speedup | Max Abs Diff |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CPU (1 thread) | `float64` | 4D | 1 | 4.29 | 4.25 | 4.247 | 1.01× | 0.00e+00 |
| CPU (1 thread) | `float64` | 4D | 4 | 18.48 | 6.51 | 1.628 | 2.84× | 6.17e-10 |
| CPU (1 thread) | `float64` | 4D | 8 | 36.77 | 7.78 | 0.972 | 4.73× | 4.87e-10 |
| CPU (1 thread) | `float64` | 4D | 16 | 73.31 | 11.81 | 0.738 | 6.21× | 2.92e-09 |
| CPU (1 thread) | `float64` | 4D | 32 | 139.49 | 18.66 | 0.583 | **7.48×** | 8.72e-10 |
| CPU (1 thread) | `float64` | 8D | 16 | 86.57 | 23.42 | 1.464 | **3.70×** | 1.11e-10 |
| CUDA (RTX 5060) | `float64` | 4D | 8 | 175.38 | 22.44 | 2.805 | 7.81× | 4.87e-10 |
| CUDA (RTX 5060) | `float64` | 4D | 32 | 702.11 | 27.30 | 0.853 | 25.72× | 8.68e-10 |
| CUDA (RTX 5060) | `float64` | 4D | 128 | 3,006.78 | 48.34 | **0.378** | **62.20×** | 1.30e-09 |
| CUDA (RTX 5060) | `float32` | 4D | 128 | 2,826.92 | 53.89 | 0.421 | **52.45×** | 3.81e-06 |
| CUDA (RTX 5060) | `float64` | 8D | 64 | 1,430.41 | 161.53 | 2.524 | **8.86×** | 1.47e-10 |

---

## 4. Local Reproduction Commands

In a full local workspace containing the datasets and benchmark scripts:

```powershell
$env:PYTHONPATH = 'src;.'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'

# Core unit tests
python -B -m unittest discover -s tests

# 6D/8D fixed mixtures and grouped parallel scaling
python -B -m experiments.static_isa.bench_highdim_and_grouped

# Full 4D six-method PyTorch benchmark + report regeneration
python -B -m experiments.static_isa.bench_torch_six --stage paired --panel replay
python -B -m experiments.static_isa.bench_torch_six --stage single
python -B -m experiments.static_isa.bench_torch_six --stage paired --panel archive_panel
python -B -m experiments.static_isa.bench_torch_six --stage score
python -B -m experiments.static_isa.report_torch_six
```
