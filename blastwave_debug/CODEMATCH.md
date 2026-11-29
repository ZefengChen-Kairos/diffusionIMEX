# 论文 ↔ 代码 逐条核对表

核对对象：`blastwave_debug/patch/Final_emb_omp_patched.cpp`（= 原始
`Final_emb_omp.cpp` + 修复 A–H）。**我的修复 A/C/D 不在论文里，不参与比对**；
凡用到它们的行会标注。论文行号指
`scratchpad/paper/paper.tex`（即 `cas-sc-template.tex`）。

状态记号：✓ 一致 · ✗ 不一致 · ⚠ 一致但措辞需要补强 · ○ 未核

---

## 1. 分裂参数 $\varepsilon_M,\varepsilon_B$

| 项 | 论文 | 代码 | |
|---|---|---|---|
| $M_0$ | $0.15$ (1153) | `M0 = 0.15` (112) | ✓ |
| $M_1$ | $0.4$ (1153) | `M1 = 0.4` (112) | ✓ |
| $\alpha$ | $14$ (1153) | `alpha = 14` (112) | ✓ |
| 形式 | $\varepsilon=1-s(M)$，含 $(1-M_0^\alpha)$ | 同 (112) | ✓ |
| 面值 | 取相邻单元最大 | `face value = max of neighbours` (112) | ✓ |
| 物理地板 | 通量不设地板 | `eps_M_min = 0` (176) | ✓ |
| 重构地板 | 「基底远离零」 | `g_eps_basis_min = 1e-2` (fix 3) | ⚠ 论文未给数值 |

**数值验证**：field loop ($A_0=1$, 128×64) 的输出场给出
$\varepsilon_M\equiv0$、$\varepsilon_B\equiv1$。解析核对：$M=|u|/c_s=2.236/408=0.0055$
→ $M^{14}\approx10^{-31.6}$ 下溢为 0；$M_A=|u|/c_B=2.236/0.282=7.93>M_1$ → $\varepsilon_B=1$。
**这个算例同时实现 $\varepsilon_M=0$ 与 $\varepsilon_B=1$**，正是导言所说单参数无法表示
的混合区（$\beta=2.5\times10^6$ 高、$M$ 低、超 Alfvén）。

## 2. CFL 条件

| 项 | 论文 | 代码 | |
|---|---|---|---|
| 只用分裂谱 | `eq:cfl` (1112) | `caldt` 用 $\tilde\lambda^c$ | ✓ |
| 两约束可独立解除 | 1118–1123 | $\varepsilon_M,\varepsilon_B$ 独立进入 | ✓ |

## 3. HLLEM 反扩散

| 项 | 论文 | 代码 | |
|---|---|---|---|
| $\delta_k=1-\tilde\lambda_k^-/s_L-\tilde\lambda_k^+/s_R$ | `eq:deltak` | 1468–1470 | ✓ 逐字 |
| clamp 到 $[0,1]$ | 「restricted to $[0,1]$」 | `HLLEM_clamp01` (1229) | ✓ |
| $\lambda^\pm$ 定义 | 正/负部 | `0.5(lam∓fabs(lam))` (1227–1228) | ✓ |
| 波族 $k\in\{\rm ent,A^\pm\}$ | `eq:hllem` (1315) | `delta_C, delta_Ap, delta_Am` | ✓ |

## 4. 激波激活稳定化

| 项 | 论文 | 代码 | |
|---|---|---|---|
| $\kappa_1$ | $0.4$ (`eq:chi` 后) | `shock_kappa1 = 0.4` (fix H) | ✓ 修复后 |
| | | 原始码为 `0.05` | ✗ **原始码与论文差 8 倍** |
| $3\times3$ 取最大 | `eq:chi` | `max_{|k|,|l|<=1}` | ✓ |
| $c^{\min}$ 为 $3\times3$ 最小 | ✓ | ✓ | ✓ |

## 5. 磁子系统

| 项 | 论文 | 代码 | |
|---|---|---|---|
| 动量代入感应 | `eq:mag_mom` | `PreMagSubsystem_Pressure_HF` | ✓ |
| 磁压切线线性化 | `eq:mag_mom` | 同 | ✓ |
| 一次 GMRES | 「solved once with GMRES」 | 头注 104「one GMRES solve」 | ✓ |
| $\tilde B$ 只用于 Lorentz 力 | `eq:mag_inter` | ✓ | ✓ |
| 稳定化 Laplacian | `eq:mag_stab` | `Magnetic_Sweep_FV` 内 | ✓ |

## 6. 约束输运 (CT)

| 项 | 论文 | 代码 | |
|---|---|---|---|
| $\partial_tA+u\cdot\nabla A=0$ | `eq:Aadvect` | 4168–4171 | ✓ |
| HJ-WENO5-Z 上风 | `eq:Aupdate` | ✓ | ✓ |
| 四阶 curl | `eq:curl4` | 4304–4305 逐字 | ✓ |
| $B_\perp$ **替换**显式更新 | 「replaces the in-plane components」 | 赋值，非累加 | ✓ |
| 不加 $\varepsilon_B$ 权 | 「no weighting by $\epsB$」 | 面内感应被 `if(!g_use_ct)` 守卫 (6023, 6031) | ✓ |
| 初场由 `eq:curl4` 定义 | ✓ | 6828–6838 | ✓ |
| **为什么这是对的** | 原本缺 → 已补（一致性论证） | — | ⚠→✓ |

见 `STORY.md` 第 10 节：势函数方程特征速度只有 $|u|$，不含 Alfvén 刚性，
故无需分裂；刚性全在 Lorentz 力里，而那一项**是**被 $(1-\varepsilon_B)$ 送进隐式的。

## 7. 压力子系统

| 项 | 论文 | 代码 | |
|---|---|---|---|
| `eq:p_mom`,`eq:Bz`,`eq:Umag` | ✓ | ✓ | ✓ |
| `eq:klin` 动能/磁能线性化 | ✓ | `kemb_lin` | ✓ |
| $\Phi$ 对 $m$ **仿射** | 1786–1790 | 头注 6136「Phi is AFFINE in m」 | ✓ |
| 单一线性压力方程 | `eq:pwave` | 「is LINEAR in p: one GMRES solve」 | ✓ |
| **每 stage 一次压力解** | 「without a second pressure solve」 | `ipic < (emb_on ? 1 : g_npicard)` (6393)，`emb_on` 恒真 | ✓ |
| | | `g_npicard = 3` 在默认配置下是**死代码** | ✓ 不影响 |
| 左端每次求值算无散场 | 1795–1798 | `emb_eval` 调 `Unstaggered_CT` | ✓ |
| 算子非对称 | ✓ | ✓ | ✓ |

## 8. 压力保正（嵌套 Newton）

| 项 | 论文 | 代码 | |
|---|---|---|---|
| $p_\varepsilon$ | $10^{-7}$ | `p_floor = 1e-7` (221) | ✓ |
| $\theta$ | $0.9$ | `theta_floor = 0.9` (223) | ✓ |
| 二阶 M 矩阵 $T_2$ | 紧致五点 + 对流上风 | ✓ | ✓ |
| CT/$B_z$/磁能**不在** $T_2$ 内，只进 defect | 1864–1867 | 头注 105–106 逐字 | ✓ |
| defect correction `eq:defect` | ✓ | ✓ | ✓ |
| $M$ 大斜率取值 | 未给（只说 steep） | `Mbig_fac=1e9` + Cor.1 下界 | ✓ 无冲突 |

> §sec:pressure 里「左端每次求值都算无散场」与「CT 由 defect 承担而非由被求逆的
> 算子承担」**不矛盾**：被求逆的是预条件子 $T_2$，整个左端（含 CT）是被求解的算子。
> `eq:defect` 把这件事写清楚了，前向引用有效。

## 9. 时间离散 SA-DIRK(3,4,3)

论文给公式，代码给硬编码数值，两边 round-trip 一致，阶条件全部满足。

| 量 | 论文 | 实算 / 代码 | |
|---|---|---|---|
| $\delta$（中间根） | $0.4358665215$ | $0.4358665215084597$ | ✓ |
| $c_3=(1+\delta)/2$ | ✓ | $0.7179332607542298$ | ✓ |
| $b_2=-(6\delta^2-16\delta+1)/4$ | ✓ | $1.2084966491760119$ | ✓ |
| $b_3=(6\delta^2-20\delta+5)/4$ | ✓ | $-0.6443631706844715$ | ✓ |
| $\tilde a_{32}=c_3-\tilde a_{31}$ | $\tilde a_{31}=1.4377449738$ | 代码 `-0.71981171300978564`，反推 $\tilde a_{31}=1.4377449737640$ | ✓ |
| $\tilde a_{43}=\tfrac12-\tilde a_{41}$ | $\tilde a_{41}=0.9169932984$ | 代码 `-0.41699329835202015`，反推 $\tilde a_{41}=0.9169932983520$ | ✓ |

阶条件（共享 $b$）：

| | 实算 | 应为 |
|---|---|---|
| $\sum b_i$ | $1.0000000000000000$ | $1$ ✓ |
| $\sum b_ic_i$ | $0.5000000000000003$ | $1/2$ ✓ |
| $\sum b_ic_i^2$ | $0.3333333333333335$ | $1/3$ ✓ |
| $\sum b_i\tilde a_{ij}c_j$ | $0.1666666666617603$ | $1/6$ ✓（残差 $5\times10^{-12}$ 来自论文把 $\tilde a_{31}$ 截到 10 位） |
| $\sum b_ia_{ij}c^I_j$ | $0.1666666666666667$ | $1/6$ ✓ |
| 两表行和 $=c$ | ✓ | ✓ |
| stiffly accurate（$A_I$ 末行 $=b$） | True | ✓ |

两个负元是论文公式的**直接后果**，不是笔误：$c_3-\tilde a_{31}<0$ 且
$\tfrac12-\tilde a_{41}<0$。显式表带负元不影响相容性与三阶，但它意味着
显式部分不是 SSP——任何基于「显式系数非负」的保正论证在这里都不能用。
（这正是 fix G 的 IDP 构造必须把低阶通量从 **stage 的 cell averages** 重算、
而不能依赖凸组合系数的原因。）

## 10. E1 / E2：两个决定性实验（2026-11-27）

Field loop，$A_0=1$，$128\times64$，CFL 0.2，senv=2，跑满一个周期 $t_f=1$。
精确解 = 初值（周期域、$u=(2,1)$、域 $2\times1$，正好一周期）。
脚本 `blastwave_debug/e2cmp.py`，驱动 `blastwave_debug/loop2.sh`。

实测 $\varepsilon_M\equiv0$、$\varepsilon_B\equiv1$（VTK 输出场），
与论文 §Field loop advection 所述一致（$M\approx5.5\times10^{-3}$、$M_A\approx7.9$）。

| | base ($\varepsilon_B=1$，$\delta_k$ 开) | noad ($\delta_k$ 全关) | epsB0 ($\varepsilon_B\equiv0$) |
|---|---|---|---|
| 步数 | 1155 | 1155 | **976** |
| $\Delta t/\Delta t_{\rm expl}$ 中位 | 229.69 | 229.69 | **272.75** |
| 墙钟 | 10.4 min | 10.4 min | **8.9 min** |
| $E_{\rm mag}(1)/E_{\rm mag}(0)$ | 0.922029 | 0.922029 | 0.922105 |
| $\max\lvert B_\perp\rvert$ 保留 | 0.960036 | 0.960036 | 0.960384 |
| $L_1$ 误差 $B_x$ | 8.8176e-03 | 8.8176e-03 | 8.8215e-03 |
| $L_1$ 误差 $B_y$ | 9.4006e-03 | 9.4006e-03 | 9.3868e-03 |

逐点差（舍入量级为 $10^{-14}$）：

| | $\max\lvert\Delta\rvert/\max\lvert{\rm base}\rvert$ $B_x$ | $B_y$ | $u$ | $v$ |
|---|---|---|---|---|
| noad vs base | 1.21e-06 | 1.43e-06 | 1.31e-07 | 2.48e-07 |
| epsB0 vs base | 2.67e-03 | 2.53e-03 | 4.36e-04 | 9.96e-04 |

### E2 判定（HLLEM 反扩散到不到得了 2D 面内场）

**到得了，但 $10^{-6}$，比离散误差低四个数量级。** 不是舍入（$10^{-6}\gg10^{-14}$），
所以间接通路 $\delta_k\to$ 动量 $\to u\to A\to B_\perp$ 真实存在；但质量指标逐位相同。
→ **改措辞，不改设计。** 论文不能声称 Alfvén 反扩散锐化 2D 面内场的旋转结构；
该声称 1D（$B_y,B_z$ 本身是有限体积行，RP7 即孤立旋转间断）、2D 的 $B_z$、动量/能量行。
已写入 §sec:CT。

限制：这个 field loop 是纯输运，**本来没有旋转间断**，所以它测的是"到不到得了"，
不是"真有旋转间断时能锐化多少"。后者由结构论证封死（面内通量被丢弃，唯一通路是 $u$）。

### E1 判定（单参数 vs 双参数）

**单参数（安全选择）在这里步长大 19%、墙钟快 14%、精度不可区分**
（四个误差指标里两个单参数更好，差异都在第四位）。
所以论文原来那句「the admissible time step is the same ... what the second
parameter buys there is *resolution*」**不成立**。

原因是定义的后果，不是偶然：

$$\varepsilon_M\to0\Rightarrow\lvert u\rvert\ll a,\qquad
\varepsilon_B\to1\Rightarrow c_B\lesssim\lvert u\rvert
\;\Longrightarrow\; c_B\ll a\;\Longrightarrow\;\beta\gg1.$$

**只要分裂把磁通量设显式而声学设隐式，磁场必然是高 $\beta$ 弱扰动**
（此例 $\beta=2.5\times10^6$，$\lvert B\rvert^2/2=0.04$ 对 $p=10^5$）。
再加上 2D 面内场不走有限体积通量，$\varepsilon_B$ 对 $B_\perp$ 的影响只能经由 $u$，
而 $u$ 在高 $\beta$ 下由声学主导。

反向区 $\varepsilon_M\to1,\varepsilon_B\to0$ 必然 $\beta\ll1$，磁通量主导——
**这才是 $\varepsilon_B$ 值钱的地方**，而且 blast wave 里这个环带占 41% 的网格
（$\varepsilon_M\approx1$、$\varepsilon_B\approx0$，$r\in[0.139,0.463]$，
快激波在 $r=0.288$）。

→ 导言已改成**不对称**的故事：$\varepsilon_B$ 的收益在强磁化区（步长，数量级），
在高 $\beta$ 区反而要付约 19% 的步长，上界为因子 2。

## 11. blast wave 的 $\varepsilon$ 分布（256², $\kappa_1=0.4$, $t=0.01$）

| | $\varepsilon_M$ | $\varepsilon_B$ |
|---|---|---|
| 恰为 0 | 45.95% | 77.66% |
| 恰为 1 | 38.45% | 2.56% |
| 均值 | 0.4603 | 0.0450 |
| 两者相等 | 47.60% | |
| $\lvert\varepsilon_M-\varepsilon_B\rvert>0.5$ | **41.26%**（该处 $\varepsilon_M$ 均值 0.988、$\varepsilon_B$ 均值 0.013） | |

已写入 §Ideal MHD blast wave（替掉 `% CHECK: describe eps_M and eps_B`），
并在 .tex 里留了注释说明这些数来自 256²，投稿前需用 1000² 生产运行刷新。

## 12. 特征结构（§Eigenstructure）

| 断言 | 论文 | 验证 | |
|---|---|---|---|
| 把 $F^p+F^B$ 全给隐式 → 显式部分只弱双曲 | 导言 304–307 | `jordan_check.txt`：$F^c$ 的特征值 $u$ 代数重数 4、几何重数 3 → **defective** | ✓ |
| | | $F^B$ 单独：特征值 0 代数 4、几何 3 → defective | ✓ |
| 分裂系统谱为实 | `eq:ms_eig` 四次方程 | `hyperbolicity_check.py`：**0 / 200000** 随机态有复根（相对虚部 > 1e-8），含 $\varepsilon_M\ne\varepsilon_B$ 与 $\varepsilon_M=0$ | ✓ |
| 基底在 $\varepsilon_M\to0$ 退化 | 「the closed-form basis degenerates as $\epsM\to0$」 | 扫描在 $\varepsilon_M=\varepsilon_B=0$ 处仍为实根（实但 defective），与之一致 | ✓ |

## 13. 实测 $\Delta t/\Delta t_{\rm explicit}$（中位数）

直接回答 .tex 里结论段那条 `% CHECK: quote the measured ratio to the explicit step`。

| 算例 | 网格 | 中位 | 最大 | 说明 |
|---|---|---|---|---|
| field loop $A_0=1$ | 128×64 | **229.69** | 229.74 | 真低 Mach，$M=5.5\times10^{-3}$ |
| field loop $\varepsilon_B\equiv0$ | 128×64 | 272.75 | 273.02 | 单参数代理，比双参数**大 19%** |
| blast wave | 256² | **1.084** | 4.409 | 激波主导 |
| rotor | 256² | **1.000** | — | 盘内超声速超 Alfvén → $\varepsilon_M=\varepsilon_B=1$，全域最大值取到完整 MHD 谱 |
| RP5 | 800×1 | **1.000** | 1.0005 | 1D 激波管 |

**格局很清楚：所有激波主导的算例收益基本为零，收益只在真正的低 Mach 算例。**
这是「resolution not time step」改写的直接数值依据。

## 14. $\nabla\!\cdot\!B$：必须除以 $\lvert B\rvert/h$ 才能读

原始范数差几个数量级，只是因为自然尺度差几个数量级。

| 算例 | 边界 | $\max_t\lvert{\rm div}B\rvert_\infty$ | $\max\lvert B\rvert/h$ | 相对 |
|---|---|---|---|---|
| field loop 128×64 | 周期 | 4.674e-14 | 18.1 | **2.5e-15** |
| blast 256² | 透射 | 1.099e-10 | 8969 | **1.15e-14** |
| rotor 256² | 透射 | 1.737e-12 | 180 | **9.6e-15** |
| RP5 800×1 | 透射 | 0（1D 无 CT） | — | 0 |

VTK 独立复算（四阶中心 ${\rm div}_4$）确认：

| | 离边界 $\ge2$ 格 | 恰在第 2 圈 | 第 3 圈 | 第 4 圈 |
|---|---|---|---|---|
| blast | 1.028e-10 | 9.34e-11 | 8.32e-11 | 8.56e-11 |
| field loop | 2.831e-14 | 3.5e-19 | 4.2e-19 | 1.4e-18 |

**最大值落在磁结构处（激波 / 环边缘），不在边界。** 代码头注 100–101 说明范数
对非周期方向排除边界两格（因为 ${\rm div}_4\circ{\rm curl}_4\equiv0$ 需要完整模板），
而上表说明这个排除没有掩盖任何东西。已写入结论段，替掉
`% CHECK: non-periodic tests, interior stencil`。

## 15. ✗ 可复现性缺口：$\varepsilon\equiv0$ + Rusanov 基线不在代码里

`Final_emb_omp.cpp`（原始与补丁版本都一样）里 Rusanov 的全部出现：

| 行 | 内容 |
|---|---|
| 528–533 | 六个**前向声明**（`RusanovK_x/y`、`RusanovK_Update`、`RusanovK_Pressure_x/y`、`RusanovK_Update_Pressure`），全部以 `;` 结尾 |
| 1034/1036/1038 | `// [removed: RusanovC_x/y/Update]` |
| 1505/1509 | 注释：`HLLEM_Update` **replaces** `RusanovC_Update` in the main loop |
| 3537 | `(eps==0 remains a valid configuration ONLY with the Rusanov flux path...)` |

**六个 `RusanovK_*` 无一处定义、无一处调用**（未使用的声明不需定义，所以照样链接），
`RusanovC_*` 已整段删除，主循环里只有 `HLLEM_Update`（7036 行），
`ARGS` 列表里也没有 `flux=` 开关。

`epsMmax=0 epsBmax=0` 可以运行时设，但通量仍是 HLLEM，而 3528–3537 的注释明说
$\varepsilon=0$ 时 HLLEM 的特征分解不适用——所以这也不是论文要的基线。

**受影响的论文 claim（只有两句，其余 302/310/609/613/1254–1259 是叙述性引用，无碍）：**

- L3138–3141「the standard IMEX scheme obtained with the fixed choice
  $\epsM=\epsB\equiv0$ ... closed with the Rusanov flux」
- L3149–3150「Compared with the standard IMEX scheme, the contact and rotational
  discontinuities are resolved over fewer cells」

→ **需要作者确认那条基线曲线是哪个版本跑的**，否则 `% CHECK: order and
reconstruction of the baseline` 和 `% CHECK (after the baseline runs)` 无法回答。
未擅自改动这两句。

附注：`blastwave_debug/ref_mhd/ref_mhd.cpp` 是独立参考解算器，但它用 $\gamma=1.4$、
$B_x=70/\sqrt{4\pi}$（旧参数），**与当前 $B_0=100$、$\gamma=5/3$ 的设置不可直接比较**。

## 16. 待核

- ○ §Eigenstructure of the explicit sub-system（已在 `REVIEW_IMEX_MHD-3.md` 逐式推过）
- ○ §Time discretisation（`eq:88` 表已核；其余未核）
- ○ §Finite volume operators / WENO3-Z 重构
- ○ 各算例初值与论文表格

---

# 复审 2026-11-29（干净版 `Final_emb_omp_clean.cpp` vs 论文）

上面的核对表写于 11-27 12:54，早于 fix H–L、递减阶梯与干净版。本节是对
**干净版**（= 论文要发布的算法）重新核对的结果。状态记号同上。

## ✗ A1. Table 1 是用论文明确否认的配置跑的

`patched` 默认 `hllemcap=0.25`，即 $\delta_k\le0.75$ **无条件**封顶。论文 L1306
写 $\delta_k$ “restricted to $[0,1]$”，并写 `eq:flattener` 是 “the **only** further
modification they receive”。这个 cap 既不是传感器，也不在论文里。

隔离实验（`vortex_32`，`OMP_NUM_THREADS=1`）：

| 配置 | $\rho_0=10^{-5}$ 的 $L^2$ |
|---|---|
| `flat=2 cap=0.25`（默认，= 已提交的表） | rho=5.32361e-06 u=0.523667 p=0.00619461 |
| `flat=2 cap=0`（$\chi$ 仍在） | rho=5.47326e-06 u=0.536908 p=0.00586489 |
| `flat=3 cap=0`（论文） | rho=5.47326e-06 u=0.536908 p=0.00586489 |

后两行**逐位相同** → $\chi$ 在光滑涡里零贡献，**唯一原因是 cap**。
EOC 日志旁证：四个 256² 算例的 `entropy anti-diffusion limited`、
`envelope widened`、`density point-value guard` 三个计数器**全为 0**，
即 J-guard、包络加宽、密度 guard 在涡里都不触发。

影响范围（N=32 逐 $\rho_0$ 比对）：$10^{0}$ 与 $10^{-2}$ 逐位相同；
$10^{-1}$、$10^{-3}$、$10^{-4}$、$10^{-5}$ **四行变**，$\rho$ 差 0.8–2.8%，
$p$ 最大 5.3%。

**干净版无此 cap，与论文一致 → 是表错了，不是论文错了。**
已用 `--extra "hllemcap=0 hllemflat=3"` 重跑整张表到 `eoc_run_v3/`。

## ✗ A2. blast 初值不是论文写的间断

`eq:blast_ic1` 写 sharp（$p_0=1000$ / $0.1$，$R=0.1$）。代码默认
`g_blast_smooth=1`，实际为

```
p = 0.5(pR+pL) + 0.5(pR-pL) * erf((r-R)/eps),   eps = sqrt(dx^2+dy^2)
```

一个对角网格宽的 erf 抹平。blast 是论文的保正招牌，抹平初始压力跳使该测试
变容易，且抹平宽度随网格变化。**必须写进论文。**

## ✗ A3. 特征基有论文未提的 component-wise 回退，且会触发

每个界面用固定探针向量做 $\mathbf L\to\mathbf R$ 往返完备性自检，误差超过
`g_char_fallback_tol = 1e-6` 即把整个基替换为单位基（分量式重构）。
代码注释自承：未解决的退化（**法向场**$\to0$、横向场大）完备性误差
“at most ~2e-6” —— **超过阈值**。OT 与 rotor 均有磁中性点，该回退在那里是活的。

论文 L1481 只说 block 分解 “removes the $B_\perp\to0$ degeneracy”。
**法向场退化、自检、回退三者均未写。**

> 附带代码 bug：注释称该 tolerance 触发已移除（“NEVER drop to component-wise”），
> 但 2064 行仍为 `bad = !isfinite(err) || (err > g_char_fallback_tol)`，
> 且注释提到的开关 `g_weno3_no_fallback` **在代码中不存在**。

## ⚠ B. 论文未写、代码在做（不矛盾，仅缺）

| | 代码 | 论文 |
|---|---|---|
| 时间步增长封顶 | $\Delta t\le1.5\,\Delta t_{\rm prev}$，每步无条件 | 无 |
| 首步谱 | `full_step=1`：第一步用完整 MHD 谱，之后才用分裂谱（3450 行） | `eq:cfl` 只写分裂谱 |
| GMRES | rtol $10^{-12}$、restart 30、outer 50 | 仅 “solved once with GMRES” |
| Newton | tol $10^{-10}$、最多 60 次 | 未给 |
| $M_{\rm big}$ | $10^{9}$ | 只说 “steep” |
| defect correction 停机 | 最多 12 次（嵌入路径 40）；$<10^{-12}$ 停；不收缩 break；$>10^{-10}$ 警告 | `eq:defect` 只写 “$k=0,1,\dots$” |

首步那条解释了 KH 的 $\Delta t/\Delta t_{\rm MHD}$ 统计为何必须剔掉第一步
（此前记为“保守启动”，实为代码写死）。

## ✗ C. $\varepsilon\equiv0$ + Rusanov 基线仍不在代码里（§15 的老问题）

干净版中 Rusanov 仅剩 4 处注释，无 `flux=` 开关，ARGS 只有
`epsMmin/max`、`epsBmin/max`；设为 0 走的仍是 HLLEM。

正文 L3170–3177 仍写 “Two numerical solutions are reported … closed with the
Rusanov flux”，L3183 据此下结论。**而两张 RP 图的 caption 都只写了一个格式**
（“The black symbols indicate results obtained by proposed IMEX scheme”）
—— 正文与图注自相矛盾。需作者确认那条基线曲线的来源。

## ✓ D. 本次复核通过

- **五个算例初值逐项一致**：涡（$\varphi$、$\delta v_\theta$、$\delta B_\theta$、
  $\delta A_z$、$\delta p$、$p_0=1$、$u_0=(1,1)$）、rotor（sharp，与 `eq:rotor_ic` 同）、
  OT（$\rho=\gamma^2$、$p=\gamma$）、field loop（$A_z=A_0(R-r)/\sqrt{4\pi}$）、
  KH（$\eta$ 分段、$B_x=0.1M_x$）
- `eq:flattener` + `eq:sp`：干净版即 $\sigma=\max(s^p_{i},s^p_{i+1})$、$\varsigma=1/2$
- `eq:einfeldt` 面局部下界一致（step 4e）
- $\varepsilon_M$ 基底下界 $10^{-2}$ 论文已写（L921、L1480）→ 原 ⚠ 解除
- 摘要 “without an outer iteration”：`g_npicard` 在 `emb_on` 下确为死循环，一致
- MP3 限制器、WENO3-Z 权、`eq:chi`（$\kappa_1=0.4$）：一致

## 代码卫生（发布前）

`J0_FLAT`/`J1_FLAT`、`shock_threshold=0.9`、`g_npicard=3` 声明未用；
$\delta_k$ 段注释仍描述已删除的 $\Theta(J)$ 机制，末句
“with the envelope widened by above.” 为断句。
