# LdE 单次体积模态与单位响应

[正式实现](../src/ld/lde.py) · [旧权重转换](../tools/migrate_lde.py) · [试验基准](benchmarks.md) · [README (中)](../README.zh-CN.md#统一-pytorch-对比) · [README (EN)](../README.md#unified-pytorch-comparison)

2026 年 12 月 14 日迁移自 `lde-unit-design/lde_volume.py`（冻结文件 SHA-256 为 `7d899f1e731fd8006736f757608a5b2dbf79c055433090daafe47e4ede4d81c7`）。2026 年 12 月 24–26 日将 [lde.py](../src/ld/lde.py) 重构为**仅导入 `torch` 的单文件独立组件**：采用标准 PyTorch `BatchNorm` 风格的纯 `__init__` / `forward` 接口（移除 `fit_`，将 `theta` 由 `nn.Parameter` 改为 `register_buffer`，仅保留多次复用的 `_white` 与 `_response` 两个子函数），并合入按设备懒加载的 `float64` 静态几何/组合表缓存、无同步纯张量斜度裁剪与可选 `groups > 1` 3D 批量并行求解；721 例四维开发面板留出 NMSE 与冻结版最大绝对差为 `9.71e-17`（双精度舍入容差内一致）。

## 调用与权重

```python
import torch
from ld import LdE

rng = torch.Generator().manual_seed(53)
h = torch.randn(253, 4, dtype=torch.float64, generator=rng).exp()

# 1. train() 模式（默认）：前向自动从 h 估计投影并更新缓冲区 theta，返回互补分解
model = LdE(dim=4, rank=2, max_tilt=0.3, dtype=h.dtype)
a, b = model(h)
torch.testing.assert_close(a + b, h)

# 2. eval() 模式：冻结已估计的 theta，对新数据或单样本执行线性分解
model.eval()
a_test, b_test = model(h[:1])
torch.testing.assert_close(a_test + b_test, h[:1])

# 3. 权重保存与严格加载（state_dict 仅含缓冲区 theta）
restored = LdE(dim=4, rank=2, max_tilt=0.3, dtype=h.dtype).eval()
restored.load_state_dict(model.state_dict(), strict=True)
torch.testing.assert_close(restored(h), (a, b))
```

- 构造签名为 `LdE(dim, rank, max_tilt=0.0, *, groups=1, device=None, dtype=None)`，要求整数 `0 < rank < dim`、有限非负 `max_tilt`、正整数 `groups >= 1` 与实浮点 `dtype`（默认跟随 PyTorch 默认浮点类型）。未经历训练前向时，`theta` 初始化为标准正交前 `rank` 列。
- 当 `groups == 1`（默认）时，`train()` 模式下要求输入为至少二维的实浮点张量 `(..., dim)`（合并前导维，样本数 $n > d$），`eval()` 模式下支持任意 `(..., dim)`（含 1D 单样本 `(dim,)`），`theta` 形状为 `(1|2, d, r)`。当 `groups > 1` 时，输入须以 `groups` 为第 0 维（`train()` 态 `(groups, ..., dim)`，`eval()` 态支持 `(groups, ..., dim)` 含 `(groups, dim)`），通过 PyTorch 原生批处理线性代数一次性并行求解 `groups` 组独立混合，`theta` 形状为 `(groups, 1|2, d, r)`。
- 类定义严格仅包含 `__init__` 与 `forward`，不再提供 `fit_`。静态盲源分离场景请在训练数据上以 `model.train(); model(h_train)` 完成估计，随后切换 `model.eval()` 再对测试集调用 `model(h_test)`，避免在测试集上误触发重拟合。若需要记录外部标量目标，可在分解后另算 `objective(a, b)`。
- 投影求解在双精度无梯度上下文中执行，不消耗随机数，不读取旧投影作热启动，且仅在全部数值检查通过后原子写入 `theta`。调用方应在训练前向时处理 `ValueError` 与 `torch.linalg.LinAlgError`，拒绝样本不会污染原有 `theta`。前向分解对输入 `h` 可微，且同一计算图内连续多次训练前向不会触发原地版本冲突。
- `theta` 注册为 `buffer`（无 `nn.Parameter`），可直接将 `LdE` 嵌入神经网络并与 `Adam` 等外部优化器联用而不破坏流形约束。`state_dict` 仍只有单个键 `theta`：正交时形状为 $(1,d,r)$，有斜度时为 $(2,d,r)$。构造配置需另存。旧版独立权重含 `theta`、`last_step` 两项，可使用下面的命令显式转换；示例中 `0.3` 要与原构造值相同。

```powershell
$env:PYTHONPATH = 'src;.'
python -B tools/migrate_lde.py old.pt converted.pt --max-tilt 0.3
```

工具校验键集、形状、类型、有限性、基底正交性、斜度切空间与上限。校验通过后只复制 `theta`，严格加载到缓冲区并写入新文件，输出转换记录，拒绝覆盖已有文件。包含优化器或上层模型的复合检查点应先提取 LdE 子模块的独立字典。加载后在 `eval()` 模式下可复现旧前向分解，在 `train()` 模式下前向将执行新版算法更新 `theta`。

## 从体积模态到联合校正

以下按行存储观测，单个坐标按列向量书写。令 $s=d-r$，$H_c$ 为中心化观测，$W=(H_c^\top H_c/n)^{-1/2}$，$Z=H_cW$。在任意 $m$ 维白化坐标下使用同一权重律 $w(v) \propto \exp[-\Vert v \Vert^2/(2m)]$。全局取 $m=d$，局部取所在块的维数。有限样本平滑项随块维数和样本数确定。

### 1. 一次全局模态求解

记 $x=z-E_w z$，$C=E_wxx^\top$，$b=(d^{-1/2},x^\top)^\top$，$\ell_u=E_w[b_ux]$。从一个测量公式得到响应矩阵

$$
B_{uv}=E_w[b_ub_v(xx^\top-C)]-\ell_u\ell_v^\top-\ell_v\ell_u^\top .
$$

两下标中一个为常数项时产生三阶中心矩，两个有序副本合并后系数为 $\sqrt{2/d}$。其余项给出减去三种配对的四阶累积量。记切片为 $B_j$，对非零对称零迹变形 $M$ 求

$$
\max_M \frac{(2/d)\sum_j \mathrm{tr}(MB_j)^2 - \frac{1}{2}\sum_j \Vert MB_j - B_j M \Vert_F^2}
{\Vert M \Vert_F^2 + \sum_j \Vert MB_j \Vert_F^2}.
$$

分母正定。在正交归一的对称零迹基上用 Cholesky 化为普通特征问题，只解码最大广义特征向量。等秩时两组可互换，不等秩时用该模态矩阵两端各 $r$ 个特征值的和确定符号。取最高 $r$ 维子空间作为第一组，形成行基 $V_0$。重根、符号或秩边界无法数值区分时拒绝拟合。

### 2. 单位响应产生刚度与耦合力

设 $v$ 是一个 $k$ 维块的白化坐标，$y$ 是另一块的白化坐标。令 $x=v-E_w v$，$q=(1,x^\top/\sqrt{k})^\top$。定义

$$
\rho = \frac{1}{k\sqrt{n}},\qquad f(v) = \frac{x}{\sqrt{\Vert x \Vert^2 + \rho}} \otimes \frac{qq^\top}{q^\top q}.
$$

$\Vert f \Vert^2 = \Vert x \Vert^2 / (\Vert x \Vert^2 + \rho) < 1$。`_response` 按非降三元组合并重复项，以排列重数的平方根保留内积，长度为 $\binom{k+3}{3}-1$。冻结本步中心和白化坐标，以 $E$ 表示普通样本平均，令

$$
B=E[fv^\top],\quad h=f-Ef-Bv,\quad A=E[D_vf]-B,\quad
G=E[hh^\top]+\rho I+AA^\top/n .
$$

对位移 $u$，最大化 $c^\top Au-c^\top Gc/2$ 得到 $c=G^{-1}Au$。由同一次三角求解得到

$$
K=A^\top G^{-1}A\succeq0,\qquad F=A^\top G^{-1}E[hy^\top].
$$

正定性来自 $\rho>0$，刚度无需负谱裁剪。单位范数限制单个样本的幅度，高维有限样本下的模态误判仍可能发生。

### 3. 三次串行平衡与输出

用 $x,y$ 表示当前两块，$C=E[xy^\top]$。在固定响应场的局部近似中，两侧交叉位移 $\delta x=Xy$、$\delta y=Y^\top x$ 由同一个正定方程确定

$$
(1 + 1/n)X + K_x X + Y = -(C + F_x),\qquad
X + (1 + 1/n)Y + Y K_y = -(C + F_y^\top).
$$

该线性算子的二次型至少为 $(\Vert X \Vert_F^2 + \Vert Y \Vert_F^2)/n$。每次用 $`V_{t+1} = \exp\left(\begin{smallmatrix} 0 & X \\ Y^\top & 0 \end{smallmatrix}\right) V_t`$ 更新，在第二、三步开始时分别重新白化两个块。步矩阵范数大于 4 或非有限时拒绝。固定三步和数值拒绝上限均来自冻结设计。每次只求一个更新，算法没有根据损失选择阶段或备用解。

令 $L=V_3W$，$J_r=\mathrm{diag}(I_r,0)$。解线性方程得到 $P=(L^{-1}J_rL)^\top$。通过互补对称的斜度限制恢复参数。最终前向使用参数对应的投影 $P_c=(U+T)U^\top$，输出 $HP_c$ 和 $H-HP_c$，不会在前向重复执行白化。

## 验证与适用范围

本地组件测试（`tests/test_lde.py`）覆盖有序矩张量与压缩谱的一致性、未压缩特征自动微分、局部刚度恒等式、首步驻点、两环乘积精确恢复、坐标等变性、接口、旧权重与异常回滚。等秩以 $P$ 或 $I-P$ 取较小差异，不等秩固定方向。

物理解释对应整体变形、局部内力与刚度。局部正定只保证冻结二次模型有唯一解，没有全局非线性目标单调下降或留出误差逐步下降的保证。弱信号、高维小样本和近高斯块可能导致初始错组，也可能使校正损伤原本较好的结果。四维固定开发面板的重跑用于迁移回归与方法对比。
