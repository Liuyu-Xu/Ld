# Ld / LdEs / LdE

三个 PyTorch 有界斜投影组件沿输入的最后一维分解信号。**Ld** 用原损失优化分解，通过秩一换组和投影位移修正应对错误分组。**LdEs** 在原始观测上交替估计 BB 步长，并在斜度主轴附近尝试零斜度的秩一换组。**LdE** 从观测的特征函数曲率提取候选分组，选定一个起点做一次 BB 精修。调用方提供要最小化的标量目标，决定两路分量如何分解。

组件源码可独立运行。下文汇总已核验的本地实验，原始数据、逐试次结果和原生基线材料单独保管。

## 共享分解与更新

对 $H\in\mathbb R^{n\times d}$，将满列秩初始基底做薄 QR 得到 $U\in\mathbb R^{d\times r}$，令斜度 $T=0$、历史位移 $m=0$。斜度上限 $c$ 对应 `max_tilt`。

$$
U^\top U=I,\quad U^\top T=0,\quad \|T\|_F\le c,
\qquad P=(U+T)U^\top,\quad A=HP,\quad B=H-A,\quad J_H(U,T)=L(A,B).
$$

因 $U^\top(U+T)=I$，有 $P^2=P$ 且 $\operatorname{rank}P=r$。$c=0$ 时省去 $T$，退化为正交投影。

**梯度补偿。** 记原始梯度为 $G_U,G_T$。基底变化后，斜度须重新投到新基底的正交补。对回缩求一阶变化得到 $dT=(I-UU^\top)\Delta_T-U\Delta_U^\top T$。将它代入损失微分，便得到斜度对基底更新的补偿项。

$$
g_U=G_U-U\operatorname{sym}(U^\top G_U)-T G_T^\top U,
\qquad g_T=(I-UU^\top)G_T,
\qquad \operatorname{sym}(M)=\tfrac12(M+M^\top).
$$

**冲量与回缩。** 将梯度缩放成位移 $v=-\eta g$，用它与历史位移 $m$ 的余弦 $q$ 决定是否加回历史冲量。历史位移反向时缩小本步，同向时才加回一段受限位移。零范数时余弦及历史贡献取零。

$$
\alpha=1+\tfrac12\min(0,q),\quad
\beta=\max(0,q)\min\left(1,\frac{\alpha\|v\|}{\|m\|}\right),\quad
\Delta=\alpha v+\beta m,
\qquad U_+=\operatorname{qr}_+(U+\Delta_U),\quad
T_+=\operatorname{clip}_c\!\left[(I-U_+U_+^\top)(T+\Delta_T)\right].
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
3. 所有换组候选落选时，只修原损失最低的有限候选。$X=\delta W$ 表示两条轴允许的行空间移动，$Y=X+\delta T$。两块都在 $W$ 的正交补内，因此投影微分中的两个块正交。记 $G_W,G_T$ 为候选上乘过步长的梯度，其中 $G_T$ 已投到 $W$ 的正交补。用 $\Pi$ 表示对允许行空间方向的正交投影。这些方向形如 $-a\xi^\top U+\zeta p^\top$，其中 $\xi\in\operatorname{col}(U)\cap a^\perp$，$\zeta\in\operatorname{col}(U)^\perp\cap b^\perp$。

   $$
   \begin{gathered}
   \delta P=YW^\top+WX^\top,\qquad \|\delta P\|_F^2=\|X\|_F^2+\|Y\|_F^2,\\
   X_0=\Pi G_W,\qquad \rho^2=\|X_0\|_F^2+\|X_0+G_T\|_F^2,\qquad K=\Pi(G_W-G_T),\\
   (X,Y)=-\rho\,\frac{(K,G_T)}{\sqrt{\|K\|_F^2+\|G_T\|_F^2}},\qquad \delta T=Y-X.
   \end{gathered}
   $$

   $\rho$ 是原联合步限幅前的一阶投影位移预算。损失的一阶变化为 $\langle K,X\rangle+\langle G_T,Y\rangle$，上式由柯西–施瓦茨不等式给出同预算下的最大一阶下降。纯正交模式使用 $Y=X$ 的受限轴向更新。更新两条轴后，把斜度搬到新行空间对应的坐标，再做 QR 与限幅。
4. 只有实际候选的原损失严格低于普通提议才提交，胜出清零历史位移并恢复 8 步间隔，落选则提交普通提议并将探针间隔翻倍至多 64。这个验收只比较当步候选和普通提议。

### 完整拟合

`model.fit_(H, objective, step_size, *, probe=True, generator=None)` 是三个组件的更新入口。它在固定输入上原地拟合，返回已提交分解在原输入上的末态训练损失。Ld 最多运行 80 个主循环更新，LdEs 和 LdE 的预算见各自小节。

Ld 在 `(n, 4)`、秩二的 CPU `float64` 完整拟合中可为内置 `hsic` 和 `radial` 缓存输入统计量、计算解析梯度。以 `probe=True` 运行四列秩二拟合时，末态探针也适用于单精度和自定义目标。即使局部更新因非有限损失提前停止，末态探针仍可尝试恢复。

开启探针的解析完整拟合从第 12 次更新开始检查提交前后的参数 Frobenius 位移。连续两步低于 `2e-4` 时，结束局部更新并进入同一个末态验收。该检查直接使用实际参数位移，额外目标调用为零。

设 $X$ 为中心化观测，用一次协方差特征分解得到 $W=(X^\top X/n)^{-1/2}$ 及 $W^{-1}$。在 $Z=XW$ 上沿十条单位射线计算实部频域曲率 $R_m$。在单位 Frobenius 范数的对称零迹矩阵中最小化 $\sum_m\|[D,R_m]\|_F^2$，取 $D$ 的上二阶特征子空间 $Q_+$，映回秩二投影 $P_0=(WQ_+)(W^{-1}Q_+)^\top$。用闭式平分线回缩将斜度限制在可行范围内。首候选落选时，将相同曲率通过 $W^{-1}(R_m-I)W^{-1}$ 映回原坐标，按原方法求一个正对合尺度的后备候选。用实际待提交分解的原目标评分，接受第一个几何有效且评分有限的严格降损候选。现行解的评分非有限时，可接受有限候选。末态评分至多三次前向。

## LdEs · 刚度松弛与零斜度换组

1. 先在固定的 $J_H$ 上松弛至多 40 步。斜度到达上限且 $\langle T,g_T\rangle<0$ 时，从有效梯度中去掉 $g_T$ 的径向分量。实现用 `1e-6` 的相对容差判定活跃边界。
2. 将连续状态的位移 $s$ 和梯度差 $y$ 投影到当前的独立坐标。割线曲率为正时，交替使用 $\langle s,s\rangle/\langle s,y\rangle$ 与 $\langle s,y\rangle/\langle y,y\rangle$ 估计 BB 步长。近零或负曲率采用增步规则，割线长度为零时沿用上一步长。步长限制在基准值的 `[0.1, 16]` 倍，回缩前的位移范数截到 `0.6`。近期损失平台和激发段降速外推在求导前检查。小恢复力也可触发提前停止。
3. 对当前斜度做 SVD 对齐，在对齐帧、45° 旋转帧与随机帧中尝试零斜度的四分之一转。令 $k=\min(r,d-r)$。$k\le2$ 时枚举两侧各自旋转或保持对齐的四种组合，以及一组随机帧。$k\ge3$ 时只取对齐、双侧旋转和随机三帧。每轮最多选两个不同分组，各松弛至多 12 步。平衡的内置对称目标允许候选互补去重。
4. 平衡偶维的 CPU `float64` 二维输入上，内置 `hsic` 和 `radial` 使用固定观测的解析缓存。此时直接评分 $UU^\top-aa^\top+bb^\top$，只对入选候选构造 QR 回缩后的状态。候选松弛和分段验收使用缓存目标。通用路径使用原目标评分。
5. 若换组成功，或初段未触发早停且当前损失有限，则精修至多 16 步。$k\le2$ 时只试一轮。$k\ge3$ 时可在成功后继续，至多 $k$ 轮。缓存路径用至多两次原目标评分比较拟提交末态与初态。有限末态严格降损或接管非有限初态时才提交，返回已提交分解的原目标损失。

`Ld` 与 `LdEs` 在 `probe=False` 时共用至多 80 步的局部更新，包括适用时的 4D 解析缓存。

## LdE · 数据曲率与单次 BB 精修

1. 将输入的前导维合并为样本轴，在 `float64` 下中心化并对称白化。用白化样本的方向计算复特征函数的一、二阶矩，构造无除法曲率矩阵。
2. 在对称零迹矩阵空间中求交换子能量最低的两个谱模态。每个模态取最高的 $r$ 维特征子空间，秩不相等时再取最低的 $r$ 维。映回原坐标并对称裁剪斜度，得到两个或四个候选。
3. 将当前状态与候选按调用方的目标统一评分。仅对最佳有限起点做一次至多 25 步的 BB 精修。末态原损失有限且严格优于入口时才更新参数和历史位移，有限末态也可接管非有限初态。

`probe=False` 跳过谱初始化，直接从当前状态做同一轮 BB 精修。样本数不超过特征数、协方差数值秩不足或特征数超过 12 时也走这条路径。`generator` 用于兼容已有调用，LdE 不消耗随机数。自定义目标和 `forward` 始终接收原始形状的输入或分量。

## 接口与权重

三个组件均直接继承 `nn.Module`，各自只定义 `__init__`、`forward` 和 `fit_`，签名一致。

权重使用 PyTorch 原生 `state_dict` 和 `load_state_dict`，包含 `theta` 与 `last_step`。调用方需保证权重有限且满足构造时的秩、斜度和切空间约束。`Ld` 加载权重时保留当前探针时钟。确定性续训需要另存并恢复时钟和随机生成器状态。

## 分解精度与完整拟合耗时

两套四维开发基准为 **ITE-2geom**（256 行，HSIC）和 **球对称 ISA**（干净 4096 行、含噪 256 行，radial），均为四维 2+2 分解。每路留出误差按目标能量归一化，在两种分组匹配中取平均 NMSE 较小的一项。达标线为 ITE `0.1`、球对称干净 `0.001`、球对称含噪及高维 `0.05`，均按严格小于判定。非有限计失败，所有有效超阈结果均进入误差统计。

本地三个组件在单线程 CPU `float64`（PyTorch `2.10.0+cu128`）下按例轮换、正反序各拟合两次，单试次取中位数再汇总；计时含模型初始化、完整拟合与选解，不含读写、输入准备和留出评分。

### 与三条原生 MATLAB 基线的完整对照

本组数据来自 [results/lde_six/report.md](results/lde_six/report.md)（2026-12-13）。本地三方法重新拟合 121 例同输入、600 例重放（每条件前 30 例计时，共 120 例）以及 6D/8D 各 20 个固定混合初值；外部三方法复用 2026-12-12 同输入的 MATLAB R2026a 原生投影与原生计时并在当前留出集重评分。跨语言计时仅作量级参考。

#### 四维 121 例同输入与 600 例重放

| 方法 | 121 例失败 | 121 例中位 NMSE | 121 例中位耗时 (F/B) | 600 例失败 | 600 例中位 NMSE | 600 例中位耗时 (F/B) |
|---|---:|---:|---:|---:|---:|---:|
| Ld | 0 / 121 | 0.007688 | 109.8 ms (`94/59`) | 1 / 600 | 0.006703 | 95.5 ms (`87/55.5`) |
| LdEs | 0 / 121 | 0.007244 | 74.1 ms (`51/37`) | 0 / 600 | 0.006251 | 68.4 ms (`54/39`) |
| **LdE** | **0 / 121** | **0.007483** | **27.9 ms (`16/11`)** | **0 / 600** | **0.006172** | **26.6 ms (`15/10`)** |
| RP1–RADICAL（MATLAB 原生） | 0 / 121 | 0.010559 | 16.9 ms | 22 / 600 | 0.009556 | 5.64 ms |
| FastICA＋原损失配对（MATLAB 原生） | 0 / 121 | 0.010559 | 25.1 ms | 18 / 600 | 0.009556 | 8.46 ms |
| MISA-GP 十起点（MATLAB 原生） | 100 / 121 | 0.998232 | 48,159 ms | — | — | — |

#### 六维与八维固定混合（各 20 个初值）

| 方法 | 6D 失败 | 6D 中位 NMSE | 6D 中位耗时 (F/B) | 8D 失败 | 8D 中位 NMSE | 8D 中位耗时 (F/B) |
|---|---:|---:|---:|---:|---:|---:|
| Ld | 8 / 20 | 8.775e-5 | 220.0 ms (`123/83`) | 4 / 20 | 1.452e-4 | 196.7 ms (`123/83`) |
| LdEs | 1 / 20 | 8.775e-5 | 143.4 ms (`132/72.5`) | 0 / 20 | 1.453e-4 | 153.1 ms (`142.5/64`) |
| **LdE** | **0 / 20** | **8.823e-5** | **29.9 ms (`14/9`)** | **0 / 20** | **1.496e-4** | **31.6 ms (`14/8`)** |

在全部 281 个配对计时输入上，LdE 均快于 Ld 和 LdEs：相对 LdEs，四维两面板、6D 和 8D 的逐例配对耗时降幅中位数分别为 **63.97%**、**61.46%**、**78.89%** 和 **78.39%**；相对 Ld 分别为 **77.49%**、**76.98%**、**86.47%** 和 **83.62%**。6D/8D 各自仅用单一固定混合，LdE 从 20 个初值出发均收敛到同一个投影。MISA-GP 的 100 次失败全部位于 ITE（100/100），球对称 21 例全部通过（0/21）。

### 统一 PyTorch 单线程对比

本组数据来自 [results/torch_six/report.md](results/torch_six/report.md)（2026-12-13），将三条外部基线独立移植至 PyTorch 后与本地三方法在同一 CPU `float64` 单线程环境配对计时（禁用计数插桩，两条 FastICA 路线各自独立运行完整 ICA，MISA-GP 保留 10 起点、3 段外层优化和 2 轮贪婪重排）。

> **一致性与解释边界**：三条外部移植版均通过了固定输入上的核心算子核验（容差 `1e-9`），但均未通过全量端到端最终投影一致性（允许两路互换、容差 `1e-6`：FastICA 两条路线球对称 `321/321`、ITE `31/400`；MISA-GP `0/121`，但达标判定 `121/121` 一致）。下表描述的是本次 PyTorch 实现的性能，不能直接替代原生实现排名。

#### 四维 121 例同输入（全部 121 例计时）

| 方法 | 失败 / 总数 | 平均 NMSE | 中位 NMSE | 中位耗时 | 平均耗时 | P95 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| Ld | 0 / 121 | 0.009669 | 0.007688 | 115.88 ms | 128.35 ms | 203.73 ms |
| LdEs | 0 / 121 | 0.008629 | 0.007244 | 73.82 ms | 88.23 ms | 193.26 ms |
| **LdE** | **0 / 121** | **0.008678** | **0.007483** | **29.15 ms** | **30.78 ms** | **56.41 ms** |
| RP1–RADICAL（PyTorch 移植） | 1 / 121 | 0.022236 | 0.011977 | 25.31 ms | 76.79 ms | 399.45 ms |
| FastICA＋原损失配对（PyTorch 移植） | 0 / 121 | 0.015170 | 0.011977 | 26.52 ms | 79.34 ms | 416.54 ms |
| MISA-GP 移植版（PyTorch 批处理） | 100 / 121 | 0.834724 | 0.998238 | 3,463.10 ms | 3,819.17 ms | 6,679.04 ms |

#### 四维 600 例重放（每条件前 30 例计时，共 120 例）

| 方法 | 失败 / 总数 | 平均 NMSE | 中位 NMSE | 中位耗时 | 平均耗时 | P95 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| Ld | 1 / 600 | 0.010309 | 0.006703 | 96.83 ms | 102.56 ms | 175.78 ms |
| LdEs | 0 / 600 | 0.007669 | 0.006251 | 68.76 ms | 68.92 ms | 108.68 ms |
| **LdE** | **0 / 600** | **0.007610** | **0.006172** | **26.15 ms** | **25.68 ms** | **35.28 ms** |
| RP1–RADICAL（PyTorch 移植） | 21 / 600 | 0.017168 | 0.009169 | 8.64 ms | 53.57 ms | 421.34 ms |
| FastICA＋原损失配对（PyTorch 移植） | 17 / 600 | 0.011188 | 0.009169 | 6.48 ms | 53.71 ms | 425.93 ms |

- **对比本地组件**：`Ld`、`LdEs`、`LdE` 全部 `2,163` 个拟合结果与上一轮归档逐位一致。在全部 241 个计时输入上，LdE 均快于 Ld 和 LdEs；相对 LdEs 的配对耗时降幅中位数为 **61.82%**（121 例）和 **62.86%**（600 例），相对 Ld 为 **77.02%** 和 **77.18%**。
- **对比 FastICA 移植路线**：LdE 在 `88/121` 和 `480/600` 例上留出 NMSE 更低，且两面板保持零失败；速度呈明显分布分化——121 例中 LdE 在 `57/121` 输入上更快，600 例重放中在 `40/120` 输入上更快（ITE `40/60`，球对称 `0/60`，球对称上 FastICA 中位耗时仅 `3.05–7.23 ms`）。
- **实现开销说明**：PyTorch 下 FastICA 在 ITE 上的较长耗时与 `~421–426 ms` P95 长尾，受 eager PyTorch 在 300–3,000 步 Python 循环内对小张量的调度开销显著放大（同批 120 例原生 MATLAB 的 FastICA P95 为 `49.38–53.96 ms`，平均 `13.63–16.84 ms`）；不过即便对照原生 MATLAB，LdE 的 P95（`35.28 ms`、`P95 / 中位数 = 1.35`）仍保持更低的尾部波动。

## 使用与复现

公开接口为 `from ld import Ld, LdE, LdEs, hsic, radial`。构造时传入 `basis` 与可选 `max_tilt`，通过 `model.fit_(H, objective, step_size)` 拟合，`model(H)` 返回两路分量。表中的拟合均使用默认开启的探针。

F/B 分别为目标前向与反向。普通局部步最多 `1F/1B`。Ld 到期交换一般最多 `12F/2B`，二维秩一最多 `5F/2B`，末态评分至多 `3F`。LdEs 在平衡 4D 内置目标上的完整预算至多 `96F/80B`，通过 $k\ge 3$ 的级联最多使用 $56+24k$ 次反向。**LdE** 在平衡内置目标的缓存路径上完整预算至多 `31F/25B`（一般未缓存路径上，平衡秩至多 `29F/25B`、不等秩至多 `31F/25B`；四维面板实测中位为 `15F/10B`–`16F/11B`）。

组件只依赖 PyTorch。在仓库根目录设置源码路径后，可运行全部 119 项单元测试或用合成输入检查内置损失和自定义损失的完整拟合。

```powershell
$env:PYTHONPATH = 'src;.'
python -m unittest discover -s tests
```

```python
import torch
from ld import Ld, LdE, LdEs, hsic

H = torch.randn(64, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(17))
basis = torch.eye(4, dtype=H.dtype)[:, :2]

model = LdE(basis, max_tilt=0.3)
loss = model.fit_(H, hsic, 16.0)
assert torch.isfinite(loss)
a, b = model(H)
torch.testing.assert_close(a + b, H)

def objective(a, b):
    a = a - a.mean(dim=0)
    b = b - b.mean(dim=0)
    return ((a.mT @ b) / len(a)).square().mean()

for solver in (Ld, LdE, LdEs):
    model = solver(basis, max_tilt=0.3)
    generator = torch.Generator().manual_seed(23)
    loss = model.fit_(H, objective, 0.05, generator=generator)
    assert torch.isfinite(loss)
    a, b = model(H)
    torch.testing.assert_close(a + b, H)
```

## 本地实验归档与复跑

- **统一 PyTorch 六方法对比（2026-12-13）**：见 [results/torch_six/report.md](results/torch_six/report.md)、交互报告 [results/torch_six/report.html](results/torch_six/report.html)、复现步骤 [results/torch_six/reproduce.md](results/torch_six/reproduce.md) 及外部移植模块 [torch_fastica.py](experiments/static_isa/torch_fastica.py)、[torch_misa.py](experiments/static_isa/torch_misa.py)。
- **Ld / LdEs / LdE 与原生基线对照（2026-12-13）**：见 [results/lde_six/report.md](results/lde_six/report.md)（含 4D、6D、8D 逐例数据与 F/B 统计）。
- **LdEs 换组消融与原生基线复跑（2026-12-12）**：见 [results/ldes_exchange_turn/report.md](results/ldes_exchange_turn/report.md) 与 [results/ldes_exchange_turn/reproduce.md](results/ldes_exchange_turn/reproduce.md)。
- **早期历史归档**：Ld 早停与入口迁移见 `results/ld_early_stop/`、`results/ld_fit_api/`、`results/ld_stability/`；LdEs 清理与直接继承核验见 `results/ldes_clean/`、`results/ld_direct/`；实验设计日志见 [experiment-plan.md](experiment-plan.md)，更早对照见 [archive/experiment_reports/README.md](archive/experiment_reports/README.md)。旧版 40 步对称扰动由实验目录的 `LegacyLdEs` 保留。

```powershell
# 核验统一 PyTorch 六方法归档（重新生成报告与 CSV，不重跑耗时拟合）
$env:PYTHONPATH = 'src;.'
python -B -m experiments.static_isa.report_torch_six

# 复核历史两个公开入口（Ld / LdEs）与接口兼容记录
python -m experiments.static_isa.verify_fit_api --output-dir results/ld_fit_api_rerun
python -m experiments.static_isa.verify_ld_direct
python -m experiments.static_isa.bench_ldes_clean --full --output-dir results/ldes_clean_rerun
```

从头重跑统一 PyTorch 计时拟合的完整分阶段命令见 [results/torch_six/reproduce.md](results/torch_six/reproduce.md)；复跑 `LdE` 与原生基线对照见 [results/lde_six/report.md](results/lde_six/report.md)。外部原生拟合的单独复跑需要 MATLAB 和对应参考实现。
