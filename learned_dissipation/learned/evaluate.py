"""Evaluate trained weights with the C++ operator (host1d/main_ldo1d, dose=net) on the 1D suite.

    python learned/evaluate.py <weights.txt> --round 1|2|3 [--label NET] [--out results.json] [--md table.md]
                               [--extra-N 100,200,800] [--extra-cfl 0.2,0.8]
    python learned/evaluate.py --from-json results.json [--label NET] [--out ...] [--md ...]

--round 1: the round-1 host (run_suite.FIX) and mapping; --round 2: the round-2 host (run_suite.FIX2: pressure
positivity with the floor relaxation, learned/SPEC.md section 11) for every method of the operator, the network with
the round-2 mapping (map2=1, section 12), and the further control LW+s2f0.85 (the best constant on the exact joint
set); --round 3 is --round 2 (round 3 changed only the training).  The round must match the weights: the two
mappings read the network outputs differently.

Runs every case of experiments/run_suite.py (the same references: exact Riemann solutions, the exact smooth and
contact solutions, the MUSCL references of the colliding pulses and the blast) with the host fix and the Mach guard
(production GMRES settings), and compares L1(rho) with host, MEC, LW-FCT, EV-FCT and the non-learned control
LW-FCT+s2max (LW-FCT with s2 = s2_hi = 0.75 (1 - nu^2) at every face), run by the same binary.  For the Riemann
problems also L1(u), L1(p), the density overshoot, TV(rho) and TV(p) relative to the exact solution's and min p,
and the Riemann problems again at the extra resolutions.  --from-json recomputes the summary and the table from
stored per-case results without running anything.

Checks per run (ok): finite state, viol_joint < 1e-14, FCT bound violation < 1e-12, no face outside the validated
stability domain (stdout line of main_ldo1d).  Pressure-floor clips (header slot 15) and capped pressure solves are
counted and reported per method but do not fail the check: LW-FCT itself clips on DoubleRare123 at the suite
settings.  The summary gives the geometric mean of L1 / L1(LW-FCT) over the 21 suite cases, per case group (smooth,
contacts, Riemann, other) and with the three near-identical contact cases counted once.
"""
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import run_suite as RS     # noqa: E402
import exact_riemann       # noqa: E402  (experiments/upstream, put on the path by run_suite)
import config as ucfg      # noqa: E402

S2MAX = "LW-FCT+s2max"
FRONT = "LW+s2f0.85"   # round 2: LW-FCT on the exact joint set with s2 = 0.85 (1 - nu^2), mu raised to mu_min


def base_methods(rnd):
    """The non-learned methods of a round (round 2: the round-2 host for every method of the operator)."""
    fix = RS.FIX if rnd == 1 else RS.FIX2
    b = {"host": ("host", []), "MEC": ("mec", []), "LW-FCT": ("ldo", ["dose=lw"] + fix),
         "EV-FCT": ("ldo", ["dose=ev", "cev=1"] + fix),
         # non-learned control for the dispersion channel: LW-FCT with s2 = s2_hi = 0.75 (1 - nu^2) at every face
         S2MAX: ("ldo", ["dose=lw", "s2=0.75"] + fix)}
    if rnd >= 2:
        b[FRONT] = ("ldo", ["dose=lw", "s2f=0.85"] + fix)
    return b


BASE = base_methods(1)
RESERVED = set(BASE) | {FRONT}
DOM = re.compile(r"faces outside (\d+)")
POS = re.compile(r"pos_floored_final=(\d+).*pos_relax_cells=(\d+)")
SOLVES = re.compile(r"pressure solves: (\d+), capped (\d+), worst relative residual (\S+?),")
GROUPS = ("smooth", "contacts", "riemann", "other")


def run(test, N, method, opts, outdir, name, binary=None):
    """One main_ldo1d run; the output file lives in this process's own directory and is removed after reading.
    binary: this evaluation's copy of main_ldo1d (a concurrent RS.build() cannot swap it mid-run)."""
    out = os.path.join(outdir, re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".bin")
    p = subprocess.run([binary or RS.BIN, test, str(N), method, *opts, f"out={out}"], check=True, capture_output=True,
                       text=True)
    raw = np.fromfile(out)
    os.remove(out)
    h, a = raw[:20], raw[20:]
    n = int(h[0])
    m, s = DOM.search(p.stdout), SOLVES.search(p.stdout)
    if method == "ldo" and (m is None or s is None):
        raise RuntimeError(f"{name}: no stability-domain or pressure-solve line in the output of main_ldo1d:\n{p.stdout}")
    ps = POS.search(p.stdout)
    return dict(rho=a[:n], u=a[n:2 * n], p=a[2 * n:3 * n], steps=int(h[4]), mean_a=float(h[14]), clips=int(h[15]),
                mean_s2=float(h[18]), viol_joint=float(h[19]), fct_viol=float(h[16]),
                outside=int(m.group(1)) if m else 0, finite=bool(np.all(np.isfinite(a[:3 * n]))),
                solves=int(s.group(1)) if s else 0, capped=int(s.group(2)) if s else 0,
                relres=float(s.group(3)) if s else 0.0,
                floored=int(ps.group(1)) if ps else 0, relaxed=int(ps.group(2)) if ps else 0)


def check(d, method):
    if method != "ldo":
        return d["finite"]
    return d["finite"] and d["viol_joint"] < 1e-14 and d["fct_viol"] < 1e-12 and d["outside"] == 0


def tv(v):
    return float(np.sum(np.abs(np.diff(v))))


def tv_ratio(v, ref):
    """TV(v) / TV(ref); None when the reference is constant (the pressure of the pure contact RP0)."""
    t = tv(ref)
    return tv(v) / t if t > 1e-12 * float(np.max(np.abs(ref))) else None


def riemann_cases(N):
    out = []
    for name, (tid, L, R, x0, T) in RS.RIEMANN.items():
        x = (np.arange(N) + 0.5) / N
        ucfg.EPS = 1.0
        r, u, p = exact_riemann.solve(x, T, x0, L, R)
        out.append(dict(name=name, test=tid, N=N, ref=r, ref_u=u, ref_p=p, closed=False))
    return out


def suite_names():
    """Names of RS.cases(False) without computing its references (the MUSCL cache is gitignored)."""
    return ([*RS.RIEMANN] + [f"Smooth_cfl{c}_N{N}" for c in (0.95, 0.4) for N in (100, 200, 400)]
            + [f"Contact_p{p:g}" for p in (1, 1e3, 1e5)] + ["CollidingPulses", "Blast"])


def group_of(name):
    if name.startswith("Smooth_"):
        return "smooth"
    if name.startswith("Contact_"):
        return "contacts"
    if name in RS.RIEMANN:
        return "riemann"
    return "other"


def geo(res, keys, num, den, dedup_contacts=False):
    """Geometric mean of L1(num) / L1(den) over keys; with dedup_contacts the contact cases count as one case."""
    logs = {k: float(np.log(res[k][num]["L1"] / res[k][den]["L1"])) for k in keys}
    vals = [v for k, v in logs.items() if not (dedup_contacts and group_of(k) == "contacts")]
    if dedup_contacts:
        c = [logs[k] for k in keys if group_of(k) == "contacts"]
        vals += [float(np.mean(c))] if c else []
    return float(np.exp(np.mean(vals))) if vals else float("nan")


def summarize(res, label, weights, ok_all, n_expected):
    suite = [k for k, v in res.items() if not v["_extra"]]   # the 21 cases of run_suite.py
    if len(suite) != n_expected:
        raise RuntimeError(f"{len(suite)} suite cases found, run_suite.py has {n_expected}")
    lw = "LW-FCT"
    groups = {}
    for g in GROUPS:
        keys = [k for k in suite if group_of(k) == g]
        groups[g] = dict(n=len(keys), s2max_vs_lw=geo(res, keys, S2MAX, lw), net_vs_lw=geo(res, keys, label, lw),
                         net_vs_s2max=geo(res, keys, label, S2MAX))
    clips = {}
    for k, row in res.items():
        for m, r in row.items():
            if m.startswith("_") or not r.get("clips"):
                continue
            c = clips.setdefault(m, dict(runs=0, total=0, cases=[]))
            c["runs"] += 1
            c["total"] += r["clips"]
            c["cases"].append(k)
    capped = {}
    for k, row in res.items():
        for m, r in row.items():
            if m.startswith("_") or not r.get("capped"):
                continue
            c = capped.setdefault(m, dict(runs=0, capped=0, solves=0, worst_relres=0.0, cases=[]))
            c["runs"] += 1
            c["capped"] += r["capped"]
            c["solves"] += r["solves"]
            c["worst_relres"] = max(c["worst_relres"], r["relres"])
            c["cases"].append(f"{k} {r['capped']}/{r['solves']}")
    front = {}
    if all(FRONT in res[k] for k in suite):
        front = dict(geo_mean_ratio_vs_front_suite=geo(res, suite, label, FRONT),
                     geo_mean_ratio_front_vs_s2max_suite=geo(res, suite, FRONT, S2MAX),
                     wins_vs_front=int(sum(res[k][label]["L1"] < res[k][FRONT]["L1"] for k in suite)))
    return dict(weights=weights, label=label, all_checks_ok=bool(ok_all), n_suite=len(suite), **front,
                geo_mean_ratio_vs_lw_suite=geo(res, suite, label, lw),
                geo_mean_ratio_s2max_vs_lw_suite=geo(res, suite, S2MAX, lw),
                geo_mean_ratio_vs_s2max_suite=geo(res, suite, label, S2MAX),
                geo_mean_contacts_once=dict(net_vs_lw=geo(res, suite, label, lw, True),
                                            s2max_vs_lw=geo(res, suite, S2MAX, lw, True),
                                            net_vs_s2max=geo(res, suite, label, S2MAX, True)),
                groups=groups,
                wins_vs_lw=int(sum(res[k][label]["L1"] < res[k][lw]["L1"] for k in suite)),
                wins_vs_s2max=int(sum(res[k][label]["L1"] < res[k][S2MAX]["L1"] for k in suite)),
                s2max_wins_vs_lw=int(sum(res[k][S2MAX]["L1"] < res[k][lw]["L1"] for k in suite)),
                pressure_floor_clips=clips, capped_pressure_solves=capped)


def evaluate(args):
    RS.build()
    os.makedirs(RS.RUNS, exist_ok=True)
    W = os.path.abspath(args.weights)
    methods = base_methods(args.round)
    methods[args.label] = ("ldo", ["dose=net", f"weights={W}"] + (RS.FIX if args.round == 1 else ["map2=1"] + RS.FIX2))
    if args.fct_relax:   # SPEC section 13: every method of the operator on the host with the relaxed FCT bounds
        rk = [f"fctrelax={args.fct_relax!r}", f"fctratio={args.fct_ratio!r}"]
        methods = {k: (m, o + rk if m == "ldo" else o) for k, (m, o) in methods.items()}
    cases = RS.cases(False)
    n_expected = len(cases)
    if [c["name"] for c in cases] != suite_names():
        raise RuntimeError("suite_names() is out of date with run_suite.cases()")
    riemann_ids = {v[0] for v in RS.RIEMANN.values()}
    for c in cases:                       # the suite's Riemann cases with u, p references
        if c["test"] in riemann_ids:
            tid, L, R, x0, T = RS.RIEMANN[c["name"]]
            x = (np.arange(c["N"]) + 0.5) / c["N"]
            ucfg.EPS = 1.0
            _, c["ref_u"], c["ref_p"] = exact_riemann.solve(x, T, x0, L, R)
    for N in [int(v) for v in args.extra_N.split(",") if v]:
        for c in riemann_cases(N):
            c["name"] = f"{c['name']}_N{N}"
            c["skip_base"] = ("host", "MEC", "EV-FCT")   # LW-FCT, the controls and the network only
            c["extra_case"] = True
            cases.append(c)
    for cfl in [float(v) for v in args.extra_cfl.split(",") if v]:   # the Riemann problems at N = 400, other cfl
        for c in riemann_cases(400):
            c["name"] = f"{c['name']}_cfl{cfl:g}"
            c["skip_base"] = ("host", "MEC", "EV-FCT")
            c["extra"] = [f"cfl={cfl!r}"]
            c["extra_case"] = True
            cases.append(c)

    outdir = tempfile.mkdtemp(prefix="eval_", dir=RS.RUNS)   # per process: concurrent evaluations do not collide
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(128 + signal.SIGTERM))   # so that the finally below runs
    res, ok_all = {}, True
    try:
        binary = os.path.join(outdir, "main_ldo1d")
        shutil.copy2(RS.BIN, binary)
        for c in cases:
            row = {}
            for label, (meth, opts) in methods.items():
                if label in c.get("skip_base", ()):
                    continue
                d = run(c["test"], c["N"], meth, opts + c.get("extra", []), outdir, f"{c['name']}_{label}", binary)
                ok = check(d, meth)
                ok_all &= ok
                rho = d["rho"][: c["N"]] if c.get("half") else d["rho"]
                r = dict(L1=float(np.mean(np.abs(rho - c["ref"]))), over=float(RS.overshoot(rho, c["ref"])),
                         steps=d["steps"], ok=ok)
                if "ref_p" in c:
                    r.update(L1u=float(np.mean(np.abs(d["u"] - c["ref_u"]))),
                             L1p=float(np.mean(np.abs(d["p"] - c["ref_p"]))),
                             tv_rho=tv_ratio(rho, c["ref"]), tv_p=tv_ratio(d["p"], c["ref_p"]),
                             minp=float(d["p"].min()), minp_exact=float(c["ref_p"].min()))
                if meth == "ldo":
                    r.update(mean_a=d["mean_a"], mean_s2=d["mean_s2"], viol_joint=d["viol_joint"],
                             outside=d["outside"], clips=d["clips"], capped=d["capped"], solves=d["solves"],
                             relres=d["relres"], floored=d["floored"], relaxed=d["relaxed"])
                row[label] = r
            row["_extra"] = bool(c.get("extra_case"))
            res[c["name"]] = row
            lw, net, s2m = row["LW-FCT"]["L1"], row[args.label]["L1"], row[S2MAX]["L1"]
            clip = {m: v["clips"] for m, v in row.items() if not m.startswith("_") and v.get("clips")}
            print(f"{c['name']:26s} LW-FCT {lw:.4e}  +s2max {s2m:.4e} ({100 * (1 - s2m / lw):+.1f}%)  {args.label} "
                  f"{net:.4e} ({100 * (1 - net / lw):+.1f}% vs LW-FCT, {100 * (1 - net / s2m):+.1f}% vs +s2max)"
                  + ("" if row[args.label]["ok"] else "  CHECK FAILED")
                  + (f"  p-floor clips {clip}" if clip else ""), flush=True)
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
    return res, ok_all, n_expected, W


def from_json(args):
    with open(args.from_json) as f:
        stored = json.load(f)
    res = stored["results"]
    names = set(suite_names())
    for k, row in res.items():
        row.setdefault("_extra", k not in names)   # outputs of the first version have no _extra flag
        for m, r in row.items():                         # TV(p) / max(0, 1e-300) of RP0 in results written before the fix
            if not m.startswith("_") and r.get("tv_p") is not None and r["tv_p"] > 1e100:
                r["tv_p"] = None
    first = next(iter(res.values()))
    missing = [m for m in ("LW-FCT", S2MAX) if m not in first]
    if missing:
        sys.exit(f"{args.from_json}: no {' and '.join(missing)} results (written before the control was added)")
    labels = [m for m in first if not m.startswith("_") and m not in RESERVED]
    if args.label not in labels:
        if len(labels) != 1:
            sys.exit(f"{args.from_json}: pick the network with --label from {labels}")
        if args.label is not None:
            print(f"--label {args.label} is not in {args.from_json}; using {labels[0]}", file=sys.stderr)
        args.label = labels[0]
    ok_all = all(r["ok"] for row in res.values() for m, r in row.items() if not m.startswith("_"))
    W = stored.get("summary", {}).get("weights", "?")
    args.stored_relax = stored.get("summary", {}).get("fct_relax")   # SPEC section 13: kept with the recomputed summary
    return res, ok_all, len(names), W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="?")
    ap.add_argument("--label", default=None, help="name of the network column (default NET)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--round", type=int, choices=(1, 2, 3), default=None,
                    help="host and mapping of the weights (required unless --from-json): 1 = round 1, 2 = round 2, "
                         "3 = round 3 (the operator of round 2: round 3 changed only the training)")
    ap.add_argument("--extra-N", default="100,200,800")
    ap.add_argument("--extra-cfl", default="", help="the Riemann problems again at N = 400 with these cfl numbers")
    ap.add_argument("--from-json", default=None, help="recompute summary and table from stored results")
    ap.add_argument("--fct-relax", type=float, default=0.0,
                    help="rounds 2-3: every method of the operator (LW-FCT, EV-FCT, S2MAX, the control, the network) "
                         "with the FCT bounds relaxed at smooth extrema by this kappa (SPEC section 13); host and MEC "
                         "unchanged")
    ap.add_argument("--fct-ratio", type=float, default=0.5, help="with --fct-relax: the curvature ratio sigma")
    args = ap.parse_args()
    if (args.weights is None) == (args.from_json is None):
        ap.error("give either the weights or --from-json")
    if args.from_json is None and args.round is None:
        ap.error("--round 1|2|3 is required: rounds 1 and 2-3 map the network outputs differently")
    if args.from_json is None and args.label is None:
        args.label = "NET"
    if args.fct_relax and (args.from_json or args.round == 1):
        ap.error("--fct-relax evaluates rounds 2-3 (not with --from-json)")
    if not (args.fct_relax >= 0.0 and math.isfinite(args.fct_relax)) or not (0.0 <= args.fct_ratio <= 1.0):
        ap.error("--fct-relax must be finite and >= 0, --fct-ratio in [0, 1]")
    if not args.fct_relax and args.fct_ratio != 0.5:
        ap.error("--fct-ratio needs --fct-relax")
    if args.label is not None and (args.label in RESERVED or args.label.startswith("_")):
        ap.error(f"--label {args.label}: the baseline names and names starting with '_' are reserved")
    res, ok_all, n_expected, W = from_json(args) if args.from_json else evaluate(args)
    summary = summarize(res, args.label, W, ok_all, n_expected)
    if args.fct_relax:
        summary["fct_relax"] = dict(kappa=args.fct_relax, sigma=args.fct_ratio)
    elif getattr(args, "stored_relax", None):   # --from-json of a relaxed evaluation
        summary["fct_relax"] = args.stored_relax
    print(json.dumps(summary))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(summary=summary, results=res), f, indent=1)
    if args.md:
        write_md(res, args.label, summary, args.md)
    return 0 if ok_all else 1


def write_md(res, label, summary, path):
    has_front = "geo_mean_ratio_vs_front_suite" in summary
    labels = ["host", "MEC", "LW-FCT", "EV-FCT", S2MAX] + ([FRONT] if has_front else []) + [label]
    g = summary["groups"]
    c1 = summary["geo_mean_contacts_once"]
    host = ("round-2 host: host fix with pressure positivity and the floor relaxation, Mach guard; map2"
            if has_front else "host fix, Mach guard")   # only round 2 has the control LW+s2f0.85
    if summary.get("fct_relax"):
        host += (f"; FCT bounds relaxed at smooth extrema, kappa {summary['fct_relax']['kappa']:g}, sigma "
                 f"{summary['fct_relax']['sigma']:g}")
    lines = [f"# 1D suite: L1(rho) of the learned dose `{label}` ({host})", "",
             f"weights: `{os.path.relpath(summary['weights'], ROOT) if os.path.isabs(summary['weights']) else summary['weights']}`; "
             f"all run checks passed: {summary['all_checks_ok']}", "",
             f"Geometric mean of L1 / L1(LW-FCT) over the {summary['n_suite']} suite cases: {label} "
             f"{summary['geo_mean_ratio_vs_lw_suite']:.4f}, {S2MAX} (the non-learned control, s2 = 0.75 (1 - nu^2) at "
             f"every face) {summary['geo_mean_ratio_s2max_vs_lw_suite']:.4f}; {label} / {S2MAX} "
             f"{summary['geo_mean_ratio_vs_s2max_suite']:.4f}.  {label} is better than LW-FCT on "
             f"{summary['wins_vs_lw']} and than {S2MAX} on {summary['wins_vs_s2max']} of {summary['n_suite']} cases "
             f"({S2MAX} better than LW-FCT on {summary['s2max_wins_vs_lw']}).  With the {g['contacts']['n']} contact cases "
             f"counted once: {label} / LW-FCT {c1['net_vs_lw']:.4f}, {S2MAX} / LW-FCT {c1['s2max_vs_lw']:.4f}, {label} / "
             f"{S2MAX} {c1['net_vs_s2max']:.4f}.", ""]
    if has_front:
        lines += [f"Against the best constant on the exact joint set, {FRONT} (whose ratio to {S2MAX} is "
                  f"{summary['geo_mean_ratio_front_vs_s2max_suite']:.4f}): {label} / {FRONT} "
                  f"{summary['geo_mean_ratio_vs_front_suite']:.4f}, better on {summary['wins_vs_front']} of "
                  f"{summary['n_suite']} cases.", ""]
    lines += [f"| group | cases | {S2MAX} / LW-FCT | {label} / LW-FCT | {label} / {S2MAX} |", "|---|---|---|---|---|"]
    for name in GROUPS:
        v = g[name]
        lines.append(f"| {name} | {v['n']} | {v['s2max_vs_lw']:.4f} | {v['net_vs_lw']:.4f} | {v['net_vs_s2max']:.4f} |")
    clips = summary["pressure_floor_clips"]
    recorded = any("clips" in r for row in res.values() for m, r in row.items() if not m.startswith("_"))
    lines += ["", "Pressure-floor clips (counted, not a failing check): "
              + ("; ".join(f"{m}: {v['total']} in {v['runs']} runs ({', '.join(v['cases'])})" for m, v in clips.items())
                 if clips else "none" if recorded else "not recorded in these results") + ".", "",
              "Pressure solves stopped at the GMRES iteration cap (counted, not a failing check): "
              + ("; ".join(f"{m}: {v['capped']} of {v['solves']} solves in {v['runs']} runs, worst relative residual "
                           f"{v['worst_relres']:.1e} ({', '.join(v['cases'])})"
                           for m, v in summary.get("capped_pressure_solves", {}).items())
                 if summary.get("capped_pressure_solves") else "none" if recorded else "not recorded in these results")
              + ".", "",
              "| test | " + " | ".join(labels) + f" | {label} vs LW-FCT | {label} vs {S2MAX} |",
              "|" + "---|" * (len(labels) + 3)]
    first_extra = next((k for k, v in res.items() if v["_extra"]), None)
    for name, row in res.items():
        if name == first_extra:
            lines.append("| *Riemann problems at other resolutions* |" + " |" * (len(labels) + 2))
        cells = [f"{row[k]['L1']:.3e}" if k in row else "-" for k in labels]
        cells.append(f"{100 * (1 - row[label]['L1'] / row['LW-FCT']['L1']):+.1f}%")
        cells.append(f"{100 * (1 - row[label]['L1'] / row[S2MAX]['L1']):+.1f}%")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"## Riemann problems (LW-FCT / {S2MAX} / {label})", "",
              "TV ratios are TV(numerical) / TV(exact); min p with the exact minimum in brackets; clips = "
              "pressure-floor clips.", "",
              "| test | L1(u) | L1(p) | overshoot | TV(rho) | TV(p) | min p | clips | mean a | mean s2_eff |",
              "|---|---|---|---|---|---|---|---|---|---|"]

    def trip(row, key, fmt):
        return " / ".join(fmt.format(row[m][key]) if row.get(m, {}).get(key) is not None else "-"
                          for m in ("LW-FCT", S2MAX, label))
    for name, row in res.items():
        if "L1u" not in row.get("LW-FCT", {}):
            continue
        minp = trip(row, "minp", "{:.3g}")
        ex = row["LW-FCT"].get("minp_exact")
        lines.append(f"| {name} | {trip(row, 'L1u', '{:.3e}')} | {trip(row, 'L1p', '{:.3e}')} | "
                     f"{trip(row, 'over', '{:.3f}')} | {trip(row, 'tv_rho', '{:.3f}')} | {trip(row, 'tv_p', '{:.3f}')} | "
                     f"{minp}{f' ({ex:.3g})' if ex is not None else ''} | {trip(row, 'clips', '{:d}')} | "
                     f"{trip(row, 'mean_a', '{:+.3f}')} | {trip(row, 'mean_s2', '{:+.3f}')} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
