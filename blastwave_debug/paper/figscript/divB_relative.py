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

NPTS = 40                                   # 每条曲线画多少个点
MK   = ["o", "s", "^", "D", "v", "<"]

out, specs = sys.argv[1], sys.argv[2:]
curves = []
for spec in specs:
    lab, path, h = spec.rsplit("=", 2); h = float(h)
    r  = list(csv.DictReader(open(path)))
    t  = np.array([float(d["t"]) for d in r])
    mb = np.array([float(d["maxB"]) for d in r])
    li = np.array([float(d["divB_Linf"]) for d in r])
    ok = mb > 0
    curves.append((lab, t[ok] / t[-1], li[ok] / (mb[ok] / h)))
    print(f"{lab}: max {curves[-1][2].max():.3e}, final {curves[-1][2][-1]:.3e}")

k = int(np.floor(np.log10(max(c[2].max() for c in curves))))   # 共同的量级
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, (lab, x, y) in enumerate(curves):
    j = np.linspace(0, len(x) - 1, NPTS).astype(int)
    ax.plot(x[j], y[j] / 10.0**k, marker=MK[i % len(MK)], ls="-", lw=0.9,
            ms=4.5, mfc="none", mew=1.1, label=lab)
ax.set_xlabel(r"$t/t_f$"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(bottom=0)
ax.set_ylabel(r"$\|\nabla_4\!\cdot\!\mathbf{B}\|_\infty\,/\,(\max\|\mathbf{B}\|/h)$"
              rf"$\;\;[10^{{{k}}}]$")
ax.legend(frameon=False, loc="lower right", fontsize=9)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(out, dpi=160); print("wrote", out)
