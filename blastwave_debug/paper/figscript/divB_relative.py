#!/usr/bin/env python3
"""相对离散散度 vs 时间.

画的是   ||div_4 B||_inf / (max||B||/h)   而不是裸的 ||div_4 B||_inf.
裸值同时正比于 ||B|| 和 1/h, 换分辨率或换场强就没法比; 分母 max||B||/h 是
差商里单项的量级, 除过之后才是"相对舍入误差".

用法:  python3 divB_relative.py  out.png  "标签=steplog.csv=h"  ...
例:    python3 divB_relative.py divB.png \
         "Rotor, \$1024^2\$=steplog_Rotor_1024x1024_CFL0.4.csv=0.0009765625" \
         "Blast wave, \$1000^2\$=steplog_blast_wave_1000x1000_CFL0.2.csv=0.001"
"""
import sys, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, specs = sys.argv[1], sys.argv[2:]
ST = ["-", "--", "-.", ":"]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for i, spec in enumerate(specs):
    lab, path, h = spec.rsplit("=", 2); h = float(h)
    r = list(csv.DictReader(open(path)))
    t  = np.array([float(d["t"]) for d in r])
    mb = np.array([float(d["maxB"]) for d in r])
    li = np.array([float(d["divB_Linf"]) for d in r])
    ok = mb > 0
    rel = li[ok] / (mb[ok] / h)
    ax.semilogy(t[ok] / t[-1], rel, ST[i % 4], lw=1.1, label=lab)
    print(f"{lab}: max {rel.max():.3e}, final {rel[-1]:.3e}")
ax.axhline(np.finfo(float).eps, color="k", lw=0.8, ls=":")
ax.text(0.015, np.finfo(float).eps * 1.25, r"machine $\epsilon$", fontsize=9)
ax.set_xlabel(r"$t/t_f$"); ax.set_xlim(0, 1)
ax.set_ylabel(r"$\|\nabla_4\!\cdot\!\mathbf{B}\|_\infty \;/\; (\max\|\mathbf{B}\|/h)$")
ax.set_ylim(1e-16, 1e-12); ax.grid(alpha=.3, which="both", lw=.4)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(out, dpi=160); print("wrote", out)
