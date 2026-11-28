"""Cross-check of the linearised coupled models against the unmodified 1D host code of the MEC repository.

    python learned_dissipation/bands/tests/production/check_production.py

The hosts are the byte-for-byte copies in learned_dissipation/host1d/upstream/1d (imex1.hpp, imex2.hpp). Only
compile-time switches that already exist in that code are used:
  -DMEC_LFFLOOR=m  Rusanov speed max(|uL|, |uR|, m max|u|), i.e. a dissipation multiplier m on a uniform flow;
  -DMEC_NOLIM      centred (unlimited) MUSCL slopes in the second-order step.
The LSDIRK2 host is imex2.hpp with its SSP2(3,3,2) double tableau replaced by the LSDIRK2 one (generated into
learned_dissipation/build/production; the rest of the file is unchanged).

1. One-step Fourier matrix (tests/production/mode_growth.cpp, steps = 0): the 3x3 matrix G(k) of (rho, q, E) is measured
   from the code by central differences at amplitudes 1e-6 and 1e-7 and extrapolated linearly to amplitude 0.  (The
   Rusanov speed max(|uL|, |uR|) and max|u| have kinks, so the central difference has an error proportional to the
   amplitude.)  It is compared entry by entry, and through its eigenvalue moduli, with the linear model:
     first order : first_order.coupled_cons_1d (lagged Picard exactly as in imex1.hpp: picard = 2 or 3);
     second order: coupled_second_order.G_minus_I (Picard-converged; the code runs 40 Picard iterations).
2. Long runs of the nonlinear code (one Fourier mode, small amplitude): the growth factor per step over the last quarter
   of the run must be on the same side of 1 as the model's spectral radius and within 5% of its distance from 1.
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BANDS = os.path.dirname(os.path.dirname(HERE))
LDO = os.path.dirname(BANDS)
UP = os.path.join(LDO, "host1d", "upstream", "1d")
BUILD = os.path.join(LDO, "build", "production")
sys.path.insert(0, BANDS)
import coupled_second_order as C2   # noqa: E402
import first_order as F1            # noqa: E402

SSP_BLOCK = """constexpr int RK_S = 3;
constexpr double RK_AE[RK_S][RK_S] = {{0.0, 0.0, 0.0},
                                      {0.5, 0.0, 0.0},
                                      {0.5, 0.5, 0.0}};
constexpr double RK_AI[RK_S][RK_S] = {{0.25,      0.0,       0.0},
                                      {0.0,       0.25,      0.0},
                                      {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}};
"""
LSDIRK2_BLOCK = """constexpr int RK_S = 2;
constexpr double RK_G = 1.0 - 0.70710678118654752440;
constexpr double RK_AE[RK_S][RK_S] = {{0.0, 0.0},
                                      {1.0 / (2.0 * RK_G), 0.0}};
constexpr double RK_AI[RK_S][RK_S] = {{RK_G, 0.0},
                                      {1.0 - RK_G, RK_G}};
"""
AMPS = (1e-6, 1e-7)
TOL_MATRIX = 1e-6      # max |G_code - G_model| / max(1, max |G_model|) after extrapolation to amplitude 0
TOL_RADIUS = 1e-6      # |rho(G_code) - rho(G_model)|


def make_lsdirk2_variant():
    src = open(os.path.join(UP, "imex2.hpp")).read()
    assert src.count(SSP_BLOCK) == 1 and src.count('#include "imex1.hpp"') == 1, "unexpected imex2.hpp"
    out = src.replace(SSP_BLOCK, LSDIRK2_BLOCK).replace('#include "imex1.hpp"',
                                                         '#include "%s"' % os.path.join(UP, "imex1.hpp"))
    path = os.path.join(BUILD, "imex2_lsdirk2.hpp")
    with open(path, "w") as f:
        f.write(out)
    return path


def build():
    os.makedirs(BUILD, exist_ok=True)
    ls2 = make_lsdirk2_variant()
    ssp = os.path.join(UP, "imex2.hpp")
    variants = {
        "fo_lf1.11": (ssp, ["-DMEC_LFFLOOR=1.11"]),
        "ssp_nolim": (ssp, ["-DMEC_NOLIM"]),
        "ssp_nolim_lf5.3": (ssp, ["-DMEC_NOLIM", "-DMEC_LFFLOOR=5.3"]),
        "ls2_nolim": (ls2, ["-DMEC_NOLIM"]),
    }
    bins = {}
    for tag, (hdr, flags) in variants.items():
        exe = os.path.join(BUILD, f"mode_growth_{tag}")
        subprocess.run(["g++", "-O2", "-std=c++17", f'-DIMEX2_HEADER="{hdr}"', *flags, "-o", exe,
                        os.path.join(HERE, "mode_growth.cpp")], check=True)
        bins[tag] = exe
    return bins


def model_matrix(c):
    phi = 2 * np.pi * c["k"] / c["N"]
    if c["order"] == 1:
        return F1.coupled_cons_1d(phi, c["nu"], c["M"], c["m"] * c["nu"], 0.0, picard=c["picard"])
    return C2.G_minus_I(np.array([phi]), c["nu"], c["M"], c["m"], 0.0, 0.0, "c", c["integ"])[0] + np.eye(3)


def radius(G):
    return float(np.abs(np.linalg.eigvals(G)).max())


def run(bins, c, steps, amp):
    return subprocess.run([bins[c["bin"]], str(c["order"]), str(c["nu"]), str(c["M"]), str(c["N"]), str(c["k"]),
                           str(steps), str(c["picard"]), str(amp)],
                          check=True, capture_output=True, text=True).stdout.split()


def code_matrix(bins, c):
    Gs = []
    for amp in AMPS:
        v = np.array(run(bins, c, 0, amp), float).reshape(9, 2)
        Gs.append((v[:, 0] + 1j * v[:, 1]).reshape(3, 3))
    a1, a2 = AMPS
    return Gs[1] - a2 * (Gs[0] - Gs[1]) / (a1 - a2)   # linear extrapolation to amplitude 0


CASES = [   # m: dissipation multiplier (MEC_LFFLOOR, 1 = host), mu = m nu for the first-order host
    dict(label="1st order, picard 2, nu 0.9, mu 0.999, M 1", bin="fo_lf1.11", order=1, nu=0.9, m=1.11, M=1.0,
         N=32, k=15, picard=2, steps=3000, amp=1e-8),
    dict(label="1st order, picard 3, nu 0.9, mu 0.999, M 1", bin="fo_lf1.11", order=1, nu=0.9, m=1.11, M=1.0,
         N=32, k=15, picard=3, steps=1000, amp=1e-8),
    dict(label="SSP2(3,3,2) host, nu 0.4, M 0.5", bin="ssp_nolim", order=2, integ="ssp332", nu=0.4, m=1.0, M=0.5,
         N=50, k=1, picard=40, steps=0),
    dict(label="LSDIRK2 host, nu 0.8, M 0.5 (E3)", bin="ls2_nolim", order=2, integ="lsdirk2", nu=0.8, m=1.0, M=0.5,
         N=50, k=3, picard=40, steps=12000, amp=1e-6),
    dict(label="SSP2(3,3,2), m_h 5.3, nu 0.4, M 0.01 (E1)", bin="ssp_nolim_lf5.3", order=2, integ="ssp332", nu=0.4,
         m=5.3, M=0.01, N=64, k=31, picard=40, steps=0),
]


def main():
    bins = build()
    ok = True
    print("1. one-step Fourier matrix, code (extrapolated to amplitude 0) vs linear model")
    print(f"   {'case':46s} {'rel. matrix diff':>16s} {'rho(code)':>14s} {'rho(model)':>14s}")
    for c in CASES:
        Gc, Gm = code_matrix(bins, c), model_matrix(c)
        dm = float(np.abs(Gc - Gm).max() / max(1.0, np.abs(Gm).max()))
        rc, rm = radius(Gc), radius(Gm)
        good = dm <= TOL_MATRIX and abs(rc - rm) <= TOL_RADIUS
        ok &= good
        print(f"   {c['label']:46s} {dm:16.1e} {rc:14.9f} {rm:14.9f}  {'PASS' if good else 'FAIL'}")
    print("2. long runs of the nonlinear code: growth factor per step (last quarter of the run)")
    print(f"   {'case':46s} {'steps':>6s} {'code':>14s} {'model':>14s}")
    for c in CASES:
        if not c["steps"]:
            continue
        rate, rm = float(run(bins, c, c["steps"], c["amp"])[0]), radius(model_matrix(c))
        good = (rate > 1) == (rm > 1) and abs(rate - rm) <= 0.05 * abs(rm - 1)
        ok &= good
        print(f"   {c['label']:46s} {c['steps']:6d} {rate:14.9f} {rm:14.9f}  {'PASS' if good else 'FAIL'}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
