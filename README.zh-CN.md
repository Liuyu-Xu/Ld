<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

# Ld / LdEs / LdE

三个 PyTorch 组件均沿最后一维将观测线性分解为两路互补分量（$A + B = H$）。**LdE** 仅从观测直接估计有界斜投影，无需外部损失或步长；**Ld** 和 **LdEs** 由调用方指定标量目标和步长，分别使用秩一换组与投影位移修正、刚度松弛与零斜度换组。

| 组件 | 构造方式 | 状态更新方式 | 返回值 | `state_dict` |
|---|---|---|---|---|
| [LdE](src/ld/lde.py) | `LdE(dim, rank, max_tilt=0.0, *, groups=1, device=None, dtype=None)` | `train()` 下执行 `model(H)` 更新缓冲区；`eval()` 下冻结 | `(A, B)` | `theta`（buffer） |
| [Ld](src/ld/decomposition.py) | `Ld(basis, max_tilt=0.0)` | `model.fit_(H, objective, step_size, *, probe=True, generator=None)` | 末态标量损失 | `theta`、`last_step` |
| [LdEs](src/ld/ldes.py) | `LdEs(basis, max_tilt=0.0)` | 同 Ld | 末态标量损失 | `theta`、`last_step` |

三个类直接继承 `nn.Module`。调用 `model(H)` 得到与原输入同形状的两路互补分量，对输入 `H` 支持自动微分。**LdE** 为单文件独立实现（仅 `import torch`），采用类似 `BatchNorm` 的纯 `__init__` / `forward` 接口，仅将投影状态 `theta` 注册为 `buffer`（无 `fit_` 与可训练 `Parameter`），可直接嵌入神经网络而不被外部优化器破坏投影流形。旧调用和旧权重的处理见[迁移说明](docs/lde.md)。

```python
import torch
from ld import Ld, LdE, LdEs, hsic

g = torch.Generator().manual_seed(17)
H = torch.randn(256, 4, dtype=torch.float64, generator=g).pow(3)
basis = torch.eye(4, dtype=H.dtype)[:, :2]

# LdE：train() 态前向即根据当前输入估计并缓存投影，eval() 态冻结复用
model = LdE(4, 2, max_tilt=0.3, dtype=H.dtype)
a, b = model(H)                  # 默认 train() 模式：估计投影并更新 buffer theta
torch.testing.assert_close(a + b, H)
model.eval()
a_eval, b_eval = model(H[:8])    # eval() 模式：冻结 theta，支持任意小批或单样本
torch.testing.assert_close(a_eval + b_eval, H[:8])

# 分组并行 LdE：单次批处理同时求解 G 组独立混合 (G, N, d)
H_grp = torch.randn(8, 256, 4, dtype=torch.float64, generator=g).pow(3)
grouped = LdE(4, 2, max_tilt=0.3, groups=8, dtype=H_grp.dtype)
a_grp, b_grp = grouped(H_grp)
torch.testing.assert_close(a_grp + b_grp, H_grp)

# Ld 与 LdEs：由调用方传入标量目标与步长
for solver in (Ld, LdEs):
    model = solver(basis, max_tilt=0.3)
    loss = model.fit_(H, hsic, 16.0, generator=torch.Generator().manual_seed(23))
    assert torch.isfinite(loss)
    a, b = model(H)
    torch.testing.assert_close(a + b, H)
```

## 共享分解几何

对 $H\in\mathbb R^{n\times d}$，将满列秩初始基底做正对角薄 QR 得到 $U\in\mathbb R^{d\times r}$，令斜度 $T=0$。斜度上限 $c$ 对应 `max_tilt`。

$$
U^\top U = I,\quad U^\top T = 0,\quad \Vert T \Vert_F \le c,
\qquad P = (U + T)U^\top,\quad A = HP,\quad B = H - A.
$$

因 $U^\top(U+T)=I$，有 $P^2=P$ 且 $\mathrm{rank}(P)=r$，两路投影的谱范数均不超过 $\sqrt{1+c^2}$。$c=0$ 时省去 $T$，退化为正交投影。

## LdE · 单次体积模态与单位响应

1. **全局体积模态。** 合并样本维并在 `float64` 下中心化、对称白化。对指数加权中心矩构造三阶和四阶累积量切片，在对称零迹空间求最大广义 Rayleigh 体积模态，按已知秩确定初始两块。
2. **三次局部耦合平衡。** 每块用同一指数权重确定中心，将单位范数投影张量（$\Vert f(v) \Vert < 1$）等距压缩并以解析雅可比求半正定刚度 $K \succeq 0$ 与跨块耦合力 $F$。两块在同一个正定方程中联立求斜向校正量 $(X, Y)$，用矩阵指数 $`\exp\left(\begin{smallmatrix} 0 & X \\ Y^\top & 0 \end{smallmatrix}\right)`$ 沿同一轨迹固定更新三次。
3. **有界回映与原子提交。** 将分组映回观测空间，用无主机同步的纯张量运算执行互补对称对合斜度限制，提取 $(U, T)$ 并校验全有限后原子写入缓冲区 `theta`，返回原观测的两路分解 `(A, B)`。

`LdE` 仅暴露 `__init__` 与 `forward`，不依赖外部损失、步长、随机探针、第二模态择优或 BB 精修，并在 `state_dict` 之外按设备懒缓存静态 `float64` 零迹基与组合表。设置 `groups > 1` 可通过 PyTorch 原生批处理线性代数一次性并行求解 `(groups, ..., dim)` 形式的 `groups` 组独立混合。奇异协方差、无法分辨的模态或不可靠的更新会报错并保持原有 `theta` 不变。高维小样本和低信息块仍可能导致错组。详见[公式、限制和权重转换](docs/lde.md)。

## Ld 与 LdEs 的共同更新

设标量目标为 $J_H(U,T)=L(A,B)$，初始历史位移为 $m=0$。

**梯度补偿。** 记原始梯度为 $G_U,G_T$。基底变化后，斜度须重新投到新基底的正交补。对回缩求一阶变化得到 $dT=(I-UU^\top)\Delta_T-U\Delta_U^\top T$。将它代入损失微分，便得到斜度对基底更新的补偿项。

$$
g_U = G_U - U\mathrm{sym}(U^\top G_U) - T G_T^\top U,
\qquad g_T = (I - UU^\top)G_T,
\qquad \mathrm{sym}(M) = \frac{1}{2}(M + M^\top).
$$

**冲量与回缩。** 将梯度缩放成位移 $v=-\eta g$，用它与历史位移 $m$ 的余弦 $q$ 决定是否加回历史冲量。历史位移反向时缩小本步，同向时才加回一段受限位移。零范数时余弦及历史贡献取零。

$$
\alpha = 1 + \frac{1}{2}\min(0, q),\quad
\beta = \max(0, q)\min\left(1, \frac{\alpha \Vert v \Vert}{\Vert m \Vert}\right),\quad
\Delta = \alpha v + \beta m,
\qquad U_+ = \mathrm{qr_+}(U + \Delta_U),\quad
T_+ = \mathrm{clip_c}\left[(I - U_+ U_+^\top)(T + \Delta_T)\right].
$$

`clip` 将 Frobenius 范数限制在 $c$。回缩前的一阶方向满足 $\langle g,\Delta\rangle\le0$，因为只加回与负梯度同向的历史位移。有限步和斜度截幅会影响实际损失。普通提交后记录投到新基底切空间的实际位移。

## Ld · 原损失、秩一换组、投影位移修正

1. 用 $J_H$ 的梯度做一次普通提议。允许探针时，第 8 个有效步首次尝试换组。
2. 在普通提议的行空间内取单位方向 $a$，在其正交补内取单位方向 $b$。两者由高斯向量投影并归一化得到。设该步的普通基底为 $U$，则零斜度候选的基底 $W$ 满足

   $$
   p=U^\top a,\qquad W=U+(b-a)p^\top,\qquad
   WW^\top=UU^\top-aa^\top+bb^\top.
   $$

   这一步只移出 $a$、换入 $b$。对候选做 QR 数值校正并评分。一般最多试 8 个，二维秩一只需试 1 个。存在胜者时，提交原损失最低的候选。
3. 所有换组候选落选时，只修原损失最低的有限候选。$X=\delta W$ 表示两条轴允许的行空间移动，$Y=X+\delta T$。两块都在 $W$ 的正交补内，因此投影微分中的两个块正交。记 $G_W,G_T$ 为候选上乘过步长的梯度，其中 $G_T$ 已投到 $W$ 的正交补。用 $\Pi$ 表示对允许行空间方向的正交投影。这些方向形如 $-a\xi^\top U+\zeta p^\top$，其中 $\xi\in\mathrm{col}(U)\cap a^\perp$，$\zeta\in\mathrm{col}(U)^\perp\cap b^\perp$。

   $$
   \delta P = YW^\top + WX^\top,\qquad \Vert \delta P \Vert_F^2 = \Vert X \Vert_F^2 + \Vert Y \Vert_F^2,
   $$

   $$
   X_0 = \Pi G_W,\qquad \rho^2 = \Vert X_0 \Vert_F^2 + \Vert X_0 + G_T \Vert_F^2,\qquad K = \Pi(G_W - G_T),
   $$

   $$
   (X, Y) = -\rho \frac{(K, G_T)}{\sqrt{\Vert K \Vert_F^2 + \Vert G_T \Vert_F^2}},\qquad \delta T = Y - X.
   $$

   $\rho$ 是原联合步限幅前的一阶投影位移预算。损失的一阶变化为 $\langle K,X\rangle+\langle G_T,Y\rangle$，上式由柯西–施瓦茨不等式给出同预算下的最大一阶下降。纯正交模式使用 $Y=X$ 的受限轴向更新。更新两条轴后，把斜度搬到新行空间对应的坐标，再做 QR 与限幅。
4. 只有实际候选的原损失严格低于普通提议才提交，胜出清零历史位移并恢复 8 步间隔，落选则提交普通提议并将探针间隔翻倍至多 64。这个验收只比较当步候选和普通提议。

### 完整拟合

`model.fit_(H, objective, step_size, *, probe=True, generator=None)` 是 Ld 和 LdEs 的更新入口。它在固定输入上原地拟合，返回已提交分解在原输入上的末态训练损失。Ld 最多运行 80 个主循环更新，LdEs 的预算见各自小节。

Ld 在 `(n, 4)`、秩二的 CPU `float64` 完整拟合中可为内置 `hsic` 和 `radial` 缓存输入统计量、计算解析梯度。以 `probe=True` 运行四列秩二拟合时，末态探针也适用于单精度和自定义目标。即使局部更新因非有限损失提前停止，末态探针仍可尝试恢复。

开启探针的解析完整拟合从第 12 次更新开始检查提交前后的参数 Frobenius 位移。连续两步低于 `2e-4` 时，结束局部更新并进入同一个末态验收。该检查直接使用实际参数位移，额外目标调用为零。

设 $X$ 为中心化观测，用一次协方差特征分解得到 $W=(X^\top X/n)^{-1/2}$ 及 $W^{-1}$。在 $Z=XW$ 上沿十条单位射线计算实部频域曲率 $R_m$。在单位 Frobenius 范数的对称零迹矩阵中最小化 $\sum_m \Vert [D, R_m] \Vert_F^2$，取 $D$ 的上二阶特征子空间 $Q_+$，映回秩二投影 $P_0=(WQ_+)(W^{-1}Q_+)^\top$。用闭式平分线回缩将斜度限制在可行范围内。首候选落选时，将相同曲率通过 $W^{-1}(R_m-I)W^{-1}$ 映回原坐标，按原方法求一个正对合尺度的后备候选。用实际待提交分解的原目标评分，接受第一个几何有效且评分有限的严格降损候选。现行解的评分非有限时，可接受有限候选。末态评分至多三次前向。

## LdEs · 刚度松弛与零斜度换组

1. 先在固定的 $J_H$ 上松弛至多 40 步。斜度到达上限且 $\langle T,g_T\rangle<0$ 时，从有效梯度中去掉 $g_T$ 的径向分量。实现用 `1e-6` 的相对容差判定活跃边界。
2. 将连续状态的位移 $s$ 和梯度差 $y$ 投影到当前的独立坐标。割线曲率为正时，交替使用 $\langle s,s\rangle/\langle s,y\rangle$ 与 $\langle s,y\rangle/\langle y,y\rangle$ 估计 BB 步长。近零或负曲率采用增步规则，割线长度为零时沿用上一步长。步长限制在基准值的 `[0.1, 16]` 倍，回缩前的位移范数截到 `0.6`。近期损失平台和激发段降速外推在求导前检查。小恢复力也可触发提前停止。
3. 对当前斜度做 SVD 对齐，在对齐帧、45° 旋转帧与随机帧中尝试零斜度的四分之一转。令 $k=\min(r,d-r)$。$k\le2$ 时枚举两侧各自旋转或保持对齐的四种组合，以及一组随机帧。$k\ge3$ 时只取对齐、双侧旋转和随机三帧。每轮最多选两个不同分组，各松弛至多 12 步。平衡的内置对称目标允许候选互补去重。
4. 平衡偶维的 CPU `float64` 二维输入上，内置 `hsic` 和 `radial` 使用固定观测的解析缓存。此时直接评分 $UU^\top-aa^\top+bb^\top$，只对入选候选构造 QR 回缩后的状态。候选松弛和分段验收使用缓存目标。通用路径使用原目标评分。
5. 若换组成功，或初段未触发早停且当前损失有限，则精修至多 16 步。$k\le2$ 时只试一轮。$k\ge3$ 时可在成功后继续，至多 $k$ 轮。缓存路径用至多两次原目标评分比较拟提交末态与初态。有限末态严格降损或接管非有限初态时才提交，返回已提交分解的原目标损失。

`Ld` 与 `LdEs` 在 `probe=False` 时共用至多 80 步的局部更新，包括适用时的 4D 解析缓存。

`Ld` 加载权重时保留当前探针时钟。确定性续训需要另存并恢复时钟和随机生成器状态。普通局部步最多调用目标一次前向和一次反向。Ld 到期交换一般最多 12 次前向与 2 次反向，末态评分至多 3 次前向。LdEs 在平衡 4D 内置目标上的完整预算至多 96 次前向与 80 次反向。

## 统一 PyTorch 对比

两组固定的四维 2+2 开发基准为 ITE-2geom 和球对称 ISA。按目标能量分别归一化每路留出误差，在两种分组匹配中取平均 NMSE 较小的一项。ITE、球对称干净和球对称含噪的达标线依次为 0.1、0.001 和 0.05，均用严格小于判定。无效输出计为失败。有效的超限值进入误差统计。

单线程 CPU、`float64`，预热后逐例轮换顺序并反序复测。各取两次独立拟合的中位数再汇总，包含模型初始化、拟合和选解，排除输入准备、读写及留出评分。主对比有 121 个计时输入。重放四个条件各 150 例，每个条件预先选定前 30 例计时。MISA-GP 按原协议只在主对比运行，十起点合计为一次拟合。

| 方法 | 主对比失败 | 平均 NMSE | 中位 NMSE | 中位耗时 ms | 重放失败 | 平均 NMSE | 中位 NMSE | 中位耗时 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ld | 0/121 | 0.009669 | 0.007688 | 222.08 | 1/600 | 0.010309 | 0.006703 | 219.18 |
| LdEs | 0/121 | 0.008629 | 0.007244 | 162.51 | 0/600 | 0.007669 | 0.006251 | 162.13 |
| **LdE** | **0/121** | **0.004574** | **0.003007** | **14.50** | 1/600 | **0.005107** | **0.002659** | **15.48** |
| RP1–RADICAL | 1/121 | 0.022236 | 0.011977 | 62.70 | 21/600 | 0.017168 | 0.009169 | 21.20 |
| FastICA＋原损失配对 | 0/121 | 0.015170 | 0.011977 | 67.67 | 17/600 | 0.011188 | 0.009169 | 16.06 |
| MISA-GP 十起点 | 100/121 | 0.834724 | 0.998238 | 8,179.97 | — | — | — | — |

迁移后，LdE 在 721/721 例上的留出 NMSE 与冻结记录完全相同。相对迁移前的 LdE，主对比和重放的平均 NMSE 分别下降 47.29% 和 32.90%。唯一超限来自重放中的球对称含噪 256 行样本，种子 9178，新版 NMSE 为 0.060590，旧版为 0.033400，达标线为 0.05。

重放中，LdE 在 ITE 干净和含噪条件下的中位 NMSE 分别为 0.001179 和 0.005458，低于 LdEs 的 0.005275 和 0.009957。球对称干净和含噪条件下，LdEs 的中位 NMSE 均略低。逐例看耗时，LdE 在全部 241 个配对输入上均快于 Ld 和 LdEs。重放中与 FastICA＋原损失配对相比，LdE 在 ITE 上快 56/60 例，在球对称上快 1/60 例。以上结论限于固定四维开发面板。

三个外部基线均为 PyTorch 移植实现。历史固定输入的核心算子核验已通过，三者均未达到全量最终投影与 MATLAB 原生结果一致。原生对照的投影差允许整块互换，容差为 `1e-6`。本轮计时和排名仅适用于这些 PyTorch 实现。

## 运行和复现

组件仅依赖 PyTorch（[lde.py](src/ld/lde.py) 为零包内依赖单文件，仅 `import torch`）。实验和完整测试还需要本地实验文件、NumPy 与 SciPy。仓库根目录下可运行以下命令：

```powershell
$env:PYTHONPATH = 'src;.'
python -B -m unittest discover -s tests
```

本地归档单独保管。2026 年 12 月 14 日的[分组明细](results/torch_six_volume/report.md)、[交互报告](results/torch_six_volume/report.html)和[复跑步骤](results/torch_six_volume/reproduce.md)记录了本版核心数学求解器（单次体积模态与单位响应）的统一对比结果；后续仅将 `LdE` 封装为独立 `BatchNorm` 风格纯 `__init__`/`forward` 接口，并合入按设备懒缓存、无同步裁剪与可选 `groups > 1` 批量并行，核心数学逻辑与单混合结果保持等价。复核已有输出可运行：

```powershell
python -B -m experiments.static_isa.report_torch_six
```

2026 年 12 月 13 日的[统一 PyTorch 对比](results/torch_six/report.md)与[原生基线对照](results/lde_six/report.md)使用旧版 LdE，后者含 6D 和 8D 固定混合。更早的 [LdEs 消融](results/ldes_exchange_turn/report.md)与[实验日志](experiment-plan.md)保留原口径。
