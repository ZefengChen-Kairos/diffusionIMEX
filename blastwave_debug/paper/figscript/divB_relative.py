#!/usr/bin/env python3
"""相对离散散度 vs 时间.

画的是   ||div_4 B||_inf / (max||B||/h)   而不是裸的 ||div_4 B||_inf.
裸值同时正比于 ||B|| 和 1/h, 换分辨率或换场强就没法比; 分母 max||B||/h 是
差商里单项的量级, 除过之后才是"相对舍入误差". 实测: rotor 1024^2 与
blast 1000^2 的裸值差 31 倍 (场强差 30 倍), 相对值只差 14%.

steplog 每步一行, 几千个点连成线是一条毛毛虫, 所以等距抽 NPTS 个离散点,
纵轴线性、以 10^k 为单位 —— 数据只占一个十进位, log 轴会浪费掉大半张图.

用法:  python3 divB_relative.py out.png "标签=steplog.csv=h" ...
"""
import sys, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

# 真 LaTeX 排版 (和论文一致); 装不上就退回 matplotlib 自带的 mathtext
try:
    plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                         "text.latex.preamble": r"\usepackage{amsmath}"})
    plt.figure(); plt.xlabel(r"$\Delta x$"); plt.savefig("/tmp/_probe.png"); plt.close()
except Exception:
    plt.rcParams.update({"text.usetex": False})

NPTS  = 28                                  # 每条曲线画多少个点
STYLE = [dict(marker="s", mfc="k"),         # 实心方
         dict(marker="s", mfc="none"),      # 空心方
         dict(marker="o", mfc="k"),         # 实心圆
         dict(marker="o", mfc="none"),      # 空心圆
         dict(marker="^", mfc="k"),         # 实心三角
         dict(marker="^", mfc="none"),      # 空心三角
         dict(marker="D", mfc="k", ms=4),
         dict(marker="D", mfc="none", ms=4)]

out, specs = sys.argv[1], sys.argv[2:]
curves = []
for spec in specs:
    lab, path, dx = spec.rsplit("=", 2); dx = float(dx)
    r  = list(csv.DictReader(open(path)))
    t  = np.array([float(d["t"]) for d in r])
    mb = np.array([float(d["maxB"]) for d in r])
    li = np.array([float(d["divB_Linf"]) for d in r])
    ok = mb > 0
    curves.append((lab, t[ok] / t[-1], li[ok] / (mb[ok] / dx)))
    print(f"{lab}: max {curves[-1][2].max():.3e}, final {curves[-1][2][-1]:.3e}")

vmax = max(c[2].max() for c in curves)
k = int(np.floor(np.log10(vmax)))                              # 共同的量级
# 纵轴上界取 >= HEAD * 数据最大值 的下一个 "好数" (1/2/5 x 10^n). 留出余量,
# 曲线落在下半部显得平缓 —— 这里的起伏全是舍入, 本来就不该抢视觉重心.
HEAD = 2.0
cand = [m * 10.0**e for e in (k, k + 1) for m in (1, 2, 5)]
top  = min(c for c in sorted(cand) if c >= HEAD * vmax)
fig, ax = plt.subplots(figsize=(6.6, 4.3))
for i, (lab, x, y) in enumerate(curves):
    j = np.linspace(0, len(x) - 1, NPTS).astype(int)
    st = dict(ms=5, mew=1.0); st.update(STYLE[i % len(STYLE)])
    ax.plot(x[j], y[j], color="k", ls="-", lw=0.9, label=lab, **st)

# 每个刻度自己带上 10^k, 不把它提到轴标签里
ax.yaxis.set_major_locator(ticker.MultipleLocator(top / 5.0))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda v, _: "0" if v == 0 else rf"${v/10.0**k:.0f}\times10^{{{k}}}$"))
ax.set_xlabel(r"$t\,/\,t_f$", fontsize=13)
ax.set_ylabel(r"$\|\nabla_4\!\cdot\!\mathbf{B}\|_\infty\,/\,"
              r"\left(\max\|\mathbf{B}\|/\Delta x\right)$", fontsize=13)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, top)
ax.grid(alpha=.35, lw=.5)
ax.tick_params(labelsize=11)
ax.legend(loc="upper left", fontsize=10, framealpha=1.0, edgecolor="k",
          ncol=1 if len(curves) <= 3 else 2)
fig.tight_layout()
fig.savefig(out, dpi=200)
fig.savefig(out.rsplit(".", 1)[0] + ".pdf")
print("wrote", out)
