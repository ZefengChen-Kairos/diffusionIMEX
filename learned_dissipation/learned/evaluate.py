"""Evaluate trained weights with the C++ operator (host1d/main_ldo1d, dose=net) on the 1D suite.

    python learned/evaluate.py <weights.txt> [--label NET] [--out results.json] [--md table.md] [--extra-N 100,200,800]

Runs every case of experiments/run_suite.py (the same references: exact Riemann solutions, the exact smooth and
contact solutions, the MUSCL references of the colliding pulses and the blast) with the host fix and the Mach guard
(production GMRES settings), and compares L1(rho) with host, MEC, LW-FCT and EV-FCT run by the same binary. For the
Riemann problems also L1(u), L1(p) and the overshoot, and the Riemann problems again at the extra resolutions.
Checks per run: finite state, viol_joint < 1e-14, FCT bound violation < 1e-12, no face outside the validated
stability domain (stdout line of main_ldo1d).
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import run_suite as RS     # noqa: E402
import exact_riemann       # noqa: E402  (experiments/upstream, put on the path by run_suite)
import config as ucfg      # noqa: E402

BASE = {"host": ("host", []), "MEC": ("mec", []), "LW-FCT": ("ldo", ["dose=lw"] + RS.FIX),
        "EV-FCT": ("ldo", ["dose=ev", "cev=1"] + RS.FIX),
        # non-learned control for the dispersion channel: LW-FCT with s2 = s2_hi = 0.75 (1 - nu^2) at every face
        "LW-FCT+s2max": ("ldo", ["dose=lw", "s2=0.75"] + RS.FIX)}
DOM = re.compile(r"faces outside (\d+)")


def run(test, N, method, opts, tag):
    out = os.path.join(RS.RUNS, f"eval_{test}_N{N}_{tag}.bin")
    p = subprocess.run([RS.BIN, test, str(N), method, *opts, f"out={out}"], check=True, capture_output=True, text=True)
    raw = np.fromfile(out)
    h, a = raw[:20], raw[20:]
    n = int(h[0])
    m = DOM.search(p.stdout)
    return dict(rho=a[:n], u=a[n:2 * n], p=a[2 * n:3 * n], steps=int(h[4]), mean_a=float(h[14]), mean_s2=float(h[18]),
                viol_joint=float(h[19]), fct_viol=float(h[16]), outside=int(m.group(1)) if m else 0,
                finite=bool(np.all(np.isfinite(a[:3 * n]))))


def check(d, method):
    if method != "ldo":
        return d["finite"]
    return d["finite"] and d["viol_joint"] < 1e-14 and d["fct_viol"] < 1e-12 and d["outside"] == 0


def riemann_cases(N):
    out = []
    for name, (tid, L, R, x0, T) in RS.RIEMANN.items():
        x = (np.arange(N) + 0.5) / N
        ucfg.EPS = 1.0
        r, u, p = exact_riemann.solve(x, T, x0, L, R)
        out.append(dict(name=name, test=tid, N=N, ref=r, ref_u=u, ref_p=p, closed=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--label", default="NET")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--extra-N", default="100,200,800")
    args = ap.parse_args()
    RS.build()
    os.makedirs(RS.RUNS, exist_ok=True)
    W = os.path.abspath(args.weights)
    methods = dict(BASE)
    methods[args.label] = ("ldo", ["dose=net", f"weights={W}"] + RS.FIX)
    tag_net = re.sub(r"[^A-Za-z0-9_.-]", "_", args.label)

    cases = RS.cases(False)
    for c in cases:                       # the suite's Riemann cases with u, p references
        if c["test"] in {v[0] for v in RS.RIEMANN.values()}:
            name = c["name"]
            tid, L, R, x0, T = RS.RIEMANN[name]
            x = (np.arange(c["N"]) + 0.5) / c["N"]
            ucfg.EPS = 1.0
            _, c["ref_u"], c["ref_p"] = exact_riemann.solve(x, T, x0, L, R)
    for N in [int(v) for v in args.extra_N.split(",") if v]:
        for c in riemann_cases(N):
            c["name"] = f"{c['name']}_N{N}"
            c["skip_base"] = ("host", "MEC", "EV-FCT")   # LW-FCT, LW-FCT+s2max and the network only
            c["extra_case"] = True
            cases.append(c)

    res, ok_all = {}, True
    for c in cases:
        row = {}
        for label, (meth, opts) in methods.items():
            if label in c.get("skip_base", ()):
                continue
            tag = tag_net if label == args.label else label
            d = run(c["test"], c["N"], meth, opts + c.get("extra", []), tag)
            ok = check(d, meth)
            ok_all &= ok
            rho = d["rho"][: c["N"]] if c.get("half") else d["rho"]
            r = dict(L1=float(np.mean(np.abs(rho - c["ref"]))), over=float(RS.overshoot(rho, c["ref"])),
                     steps=d["steps"], ok=ok)
            if "ref_u" in c:
                r["L1u"] = float(np.mean(np.abs(d["u"] - c["ref_u"])))
                r["L1p"] = float(np.mean(np.abs(d["p"] - c["ref_p"])))
            if meth == "ldo":
                r.update(mean_a=d["mean_a"], mean_s2=d["mean_s2"], viol_joint=d["viol_joint"], outside=d["outside"])
            row[label] = r
        row["_extra"] = bool(c.get("extra_case"))
        res[c["name"]] = row
        lw, net, s2m = row["LW-FCT"]["L1"], row[args.label]["L1"], row["LW-FCT+s2max"]["L1"]
        print(f"{c['name']:26s} LW-FCT {lw:.4e}  +s2max {s2m:.4e} ({100 * (1 - s2m / lw):+.1f}%)  {args.label} {net:.4e}  "
              f"({100 * (1 - net / lw):+.1f}% vs LW-FCT)"
              + ("" if row[args.label]["ok"] else "  CHECK FAILED"), flush=True)

    gains = {k: 1 - v[args.label]["L1"] / v["LW-FCT"]["L1"] for k, v in res.items()}
    suite = [k for k, v in res.items() if not v["_extra"]]   # the 21 cases of run_suite.py
    geo = float(np.exp(np.mean([np.log(res[k][args.label]["L1"] / res[k]["LW-FCT"]["L1"]) for k in suite])))
    geo_s2 = float(np.exp(np.mean([np.log(res[k]["LW-FCT+s2max"]["L1"] / res[k]["LW-FCT"]["L1"]) for k in suite])))
    summary = dict(weights=W, label=args.label, all_checks_ok=bool(ok_all), geo_mean_ratio_vs_lw_suite=geo,
                   geo_mean_ratio_s2max_vs_lw_suite=geo_s2,
                   wins_vs_lw=int(sum(gains[k] > 0 for k in suite)), n_suite=len(suite),
                   wins_vs_s2max=int(sum(res[k][args.label]["L1"] < res[k]["LW-FCT+s2max"]["L1"] for k in suite)))
    print(json.dumps(summary))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(summary=summary, results=res), f, indent=1)
    if args.md:
        write_md(res, args.label, summary, args.md)
    return 0 if ok_all else 1


def write_md(res, label, summary, path):
    labels = ["host", "MEC", "LW-FCT", "EV-FCT", "LW-FCT+s2max", label]
    lines = [f"# 1D suite: L1(rho) of the learned dose `{label}` (host fix, Mach guard)", "",
             f"weights: `{os.path.relpath(summary['weights'], ROOT)}`; geometric mean of L1 / L1(LW-FCT) over the "
             f"suite: {summary['geo_mean_ratio_vs_lw_suite']:.3f} (LW-FCT+s2max, the non-learned control with s2 = "
             f"0.75 (1 - nu^2) at every face: {summary['geo_mean_ratio_s2max_vs_lw_suite']:.3f}); better than LW-FCT "
             f"on {summary['wins_vs_lw']} and than LW-FCT+s2max on {summary['wins_vs_s2max']} of {summary['n_suite']} "
             f"cases; all run checks passed: {summary['all_checks_ok']}", "",
             "| test | " + " | ".join(labels) + f" | {label} vs LW-FCT |", "|" + "---|" * (len(labels) + 2)]
    for name, row in res.items():
        if row["_extra"] and name == next(k for k, v in res.items() if v["_extra"]):
            lines.append("| *Riemann problems at other resolutions* |" + " |" * (len(labels) + 1))
        cells = [f"{row[k]['L1']:.3e}" if k in row else "-" for k in labels]
        cells.append(f"{100 * (1 - row[label]['L1'] / row['LW-FCT']['L1']):+.1f}%")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"## Riemann problems: L1(u), L1(p), overshoot (LW-FCT / {label})", "",
              "| test | L1(u) | L1(p) | overshoot | mean a | mean s2_eff |", "|---|---|---|---|---|---|"]
    for name, row in res.items():
        if "L1u" not in row.get("LW-FCT", {}):
            continue
        a, b = row["LW-FCT"], row[label]
        lines.append(f"| {name} | {a['L1u']:.3e} / {b['L1u']:.3e} | {a['L1p']:.3e} / {b['L1p']:.3e} | "
                     f"{a['over']:.3f} / {b['over']:.3f} | {a['mean_a']:+.3f} / {b['mean_a']:+.3f} | "
                     f"{a['mean_s2']:+.3f} / {b['mean_s2']:+.3f} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
