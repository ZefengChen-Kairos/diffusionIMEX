"""1D comparison suite for the learned-dissipation-operator prototype.

Builds host1d/main_ldo1d.cpp, runs every (test, method) pair, compares with exact or fine-grid references,
and writes results/suite_1d.json and results/suite_1d.md.

    python learned_dissipation/experiments/run_suite.py            # full suite
    python learned_dissipation/experiments/run_suite.py --quick    # Riemann problems only
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "upstream"))
import config as ucfg            # noqa: E402  (upstream reference tools, MEC repository)
import euler as ueuler           # noqa: E402
import exact_riemann             # noqa: E402
import reference as uref         # noqa: E402

BUILD = os.path.join(ROOT, "build")
BIN = os.path.join(BUILD, "main_ldo1d")
RUNS = os.path.join(BUILD, "runs")
CACHE = os.path.join(HERE, "cache")
RESULTS = os.path.join(HERE, "results")
G = 1.4

RIEMANN = {   # name: (test id, left, right, x0, T)
    "Sod": ("sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.5, 0.25),
    "Lax": ("lax", (0.445, 0.698, 3.528), (0.5, 0.0, 0.571), 0.5, 0.14),
    "Toro3": ("toro3", (1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.5, 0.012),
    "Toro4": ("toro4", (1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 0.5, 0.035),
    "Toro5": ("toro5", (5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950), 0.5, 0.035),
    "MovingSod": ("toromod", (1.0, 0.75, 1.0), (0.125, 0.0, 0.1), 0.3, 0.2),
    "RP0": ("rpcontact", (1000.0, 1.0, 1e5), (0.01, 1.0, 1e5), 0.25, 0.5),
    "CollidingStreams": ("rptwoshocks", (1.0, 2.0, 0.1), (1.0, -2.0, 0.1), 0.5, 0.8),
    "DoubleRare123": ("dblrare", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.5, 0.15),
    "TwoRare": ("rptworare", (1.0, -1.0, 0.4), (1.0, 1.0, 0.4), 0.5, 0.15),
}

FIX = ["ce=1", "jacobi=1", "warm=1", "picard=3"]   # host fix: conservative energy, converged pressure solve, 3 Picard
FIX2 = FIX + ["pos=1", "prelax=1"]   # round-2 host: the host fix with pressure positivity and the floor relaxation
                                     # (learned/SPEC.md, section 11); FIX and METHODS stay the round-1 host, so that
                                     # the stored results remain reproducible
FIX2_PAPER = FIX + ["pos=1"]         # the paper's positivity method alone (no floor relaxation), for comparison
METHODS = {   # label: (method, options)
    "HLLC1": ("hllc1", []),
    "host": ("host", []),
    "MEC": ("mec", []),
    "host+fix": ("ldo", ["dose=host"] + FIX),
    "LW-FCT": ("ldo", ["dose=lw"] + FIX),
    "EV-FCT": ("ldo", ["dose=ev", "cev=1"] + FIX),
}
EV_SWEEP = [0.25, 0.5, 1.0, 2.0, 4.0]


def build():
    os.makedirs(RUNS, exist_ok=True)
    src = os.path.join(ROOT, "host1d", "main_ldo1d.cpp")
    deps = [src, os.path.join(ROOT, "host1d", "ldo1d.hpp"), os.path.join(ROOT, "host1d", "ldo_net.hpp"),
            os.path.join(ROOT, "bands", "bands_first_order.hpp")]
    if (not os.path.exists(BIN)) or os.path.getmtime(BIN) < max(os.path.getmtime(d) for d in deps):
        subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-o", BIN, src], check=True)


def run(test, N, method, opts, tag):
    out = os.path.join(RUNS, f"{test}_N{N}_{tag}.bin")
    subprocess.run([BIN, test, str(N), method, *opts, f"out={out}"], check=True, capture_output=True)
    raw = np.fromfile(out)
    h = raw[:20]
    n = int(h[0])
    a = raw[20:]
    x = h[1] + (np.arange(n) + 0.5) * (h[2] - h[1]) / n
    return dict(x=x, rho=a[:n], u=a[n:2 * n], p=a[2 * n:3 * n], steps=int(h[4]),
                tot0=h[5:8], tot1=h[8:11], limited=h[11], viol_lo=h[12], viol_hi=h[13], mean_a=h[14],
                clip_p=h[15], fct_viol=h[16], below=h[17], mean_s2=h[18], viol_joint=h[19])


def muscl_reference(name, init, xlo, xhi, NF, T, eps, bc, cfl=0.4):
    """Fine-grid MUSCL-HLLC (van Leer) reference with the upstream numpy code; cached."""
    os.makedirs(CACHE, exist_ok=True)
    fn = os.path.join(CACHE, f"{name}_ref{NF}.npz")
    if os.path.exists(fn):
        d = np.load(fn)
        return d["r"], d["u"], d["p"]
    ucfg.EPS = eps
    dx = (xhi - xlo) / NF
    xf = xlo + (np.arange(NF) + 0.5) * dx
    r, q, E = ueuler.prim_to_cons(*init(xf))
    t = 0.0
    while t < T - 1e-12:
        rs = np.maximum(r, 1e-12)
        c = np.sqrt(G * ueuler.pressure(r, q, E) / (eps * rs))
        dt = min(cfl * dx / np.max(np.abs(q / rs) + c), T - t)
        r, q, E = uref.muscl_step(r, q, E, dt, dx, NF, "vanleer", bc)
        t += dt
    rr, uu, pp = ueuler.cons_to_prim(r, q, E)
    np.savez(fn, r=rr, u=uu, p=pp)
    return rr, uu, pp


def block_mean(a, n):
    return a.reshape(n, -1).mean(1)


def cases(quick):
    out = []
    for name, (tid, L, R, x0, T) in RIEMANN.items():
        N = 400
        x = (np.arange(N) + 0.5) / N
        ucfg.EPS = 1.0
        rex, uex, pex = exact_riemann.solve(x, T, x0, L, R)
        out.append(dict(name=name, test=tid, N=N, ref=rex, ref_u=uex, closed=False))
    if quick:
        return out
    # smooth advection (exact = initial), CFL 0.95 (paper) and 0.4
    for cfl in (0.95, 0.4):
        for N in (100, 200, 400):
            x = -1 + (np.arange(N) + 0.5) * 2 / N
            out.append(dict(name=f"Smooth_cfl{cfl}_N{N}", test="smooth", N=N, ref=2 + np.sin(np.pi * x) ** 4,
                            extra=[f"cfl={cfl}"], closed=True))
    # contact at three background pressures
    for tid, p0 in (("contact", 1), ("contact1e3", 1e3), ("contact1e5", 1e5)):
        x = (np.arange(400) + 0.5) / 400
        out.append(dict(name=f"Contact_p{p0:g}", test=tid, N=400, ref=np.where(x < 0.9, 1.0, 0.1), closed=False))
    # colliding pulses (periodic, eps = 1.4/121), MUSCL N=4000 reference
    M, U0B = 1 / 11, 2 * np.sqrt(G)
    PREF = 0.955 * U0B ** 2

    def cp_init(xg):
        ct = 1 - np.cos(2 * np.pi * xg / 22)
        return 0.955 + M * ct, -0.5 * U0B * np.sign(xg) * ct, PREF * (1 + 1.4 * M * ct)
    rr, _, _ = muscl_reference("colliding", cp_init, -22, 22, 4000, 0.378, 1.4 * M * M, "periodic")
    out.append(dict(name="CollidingPulses", test="colliding", N=2000, ref=block_mean(rr, 2000), closed=True))
    # Woodward-Colella blast on the mirrored periodic domain, N=800 (1600 cells), MUSCL reference 12800 cells

    def wc_init(xg):
        xf = np.where(xg < 1, xg, 2 - xg)
        p = np.where(xf < 0.1, 1000.0, np.where(xf > 0.9, 100.0, 0.01))
        return np.ones_like(xg), np.zeros_like(xg), p
    rr, _, _ = muscl_reference("blast", wc_init, 0, 2, 12800, 0.038, 1.0, "periodic")
    out.append(dict(name="Blast", test="blast", N=800, ref=block_mean(rr, 1600)[:800], half=True, closed=True))
    return out


def overshoot(rho, ref):
    """Largest excursion above the reference max or below its min, relative to the reference range."""
    rng = ref.max() - ref.min() + 1e-300
    return max(rho.max() - ref.max(), ref.min() - rho.min(), 0.0) / rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    build()
    os.makedirs(RESULTS, exist_ok=True)
    res = {}
    for c in cases(args.quick):
        row = {}
        for label, (meth, opts) in METHODS.items():
            d = run(c["test"], c["N"], meth, opts + c.get("extra", []), label)
            rho = d["rho"][: c["N"]] if c.get("half") else d["rho"]
            row[label] = dict(L1=float(np.mean(np.abs(rho - c["ref"]))), over=float(overshoot(rho, c["ref"])),
                              steps=d["steps"], dE=float((d["tot1"][2] - d["tot0"][2]) / d["tot0"][2]) if c["closed"] else None,
                              limited=float(d["limited"]), mean_a=float(d["mean_a"]),
                              viol=float(max(d["viol_lo"], d["viol_hi"])), fct_viol=float(d["fct_viol"]))
        ev = {}
        for ce in EV_SWEEP:
            d = run(c["test"], c["N"], "ldo", ["dose=ev", f"cev={ce}"] + FIX + c.get("extra", []), f"ev{ce}")
            rho = d["rho"][: c["N"]] if c.get("half") else d["rho"]
            ev[ce] = float(np.mean(np.abs(rho - c["ref"])))
        row["EV_sweep"] = ev
        res[c["name"]] = row
        h = row["host"]["L1"]
        print(f"{c['name']:22s} " + " ".join(f"{k}={v['L1']:.3e}({100 * (1 - v['L1'] / h):+.0f}%)"
                                             for k, v in row.items() if k != "EV_sweep"), flush=True)
    with open(os.path.join(RESULTS, "suite_1d.json"), "w") as f:
        json.dump(res, f, indent=1)
    write_md(res)


def write_md(res):
    labels = list(METHODS)
    lines = ["# 1D suite: L1(rho), gain vs the uncorrected host", "",
             "| test | " + " | ".join(labels) + " | best EV c_E |", "|" + "---|" * (len(labels) + 2)]
    for name, row in res.items():
        h = row["host"]["L1"]
        cells = [f"{row[k]['L1']:.3e} ({100 * (1 - row[k]['L1'] / h):+.0f}%)" for k in labels]
        best = min(row["EV_sweep"], key=row["EV_sweep"].get)
        cells.append(f"{best:g}: {100 * (1 - row['EV_sweep'][best] / h):+.0f}%")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Overshoot (fraction of the reference range) and energy drift", "",
              "| test | " + " | ".join(f"{k} over / dE" for k in labels) + " |", "|" + "---|" * (len(labels) + 1)]
    for name, row in res.items():
        cells = []
        for k in labels:
            v = row[k]
            de = "-" if v["dE"] is None else f"{v['dE']:+.1e}"
            cells.append(f"{v['over']:.3f} / {de}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Operator diagnostics (LDO methods): limited fraction of faces below host, mean level a, max band violation", ""]
    for name, row in res.items():
        d = "; ".join(f"{k}: lim {row[k]['limited']:.3f}, a {row[k]['mean_a']:+.2f}, viol {row[k]['viol']:.1e}, "
                      f"fct {row[k]['fct_viol']:.1e}"
                      for k in labels if k in ("host+fix", "LW-FCT", "EV-FCT"))
        lines.append(f"- {name}: {d}")
    with open(os.path.join(RESULTS, "suite_1d.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
