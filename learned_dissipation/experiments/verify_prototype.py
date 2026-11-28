"""Regression checks for the 1D learned-dissipation-operator prototype.

    python learned_dissipation/experiments/verify_prototype.py

1. The LDO path with the host dose (no host fix) is bit-identical to the upstream host.
2. Every face's effective level stays inside the exact band [nu^2, 1] (round-off tolerance).
3. After FCT limiting, every cell's density stays inside its local bounds (round-off tolerance).
4. With the host fix (conservative energy, preconditioned warm-started GMRES, 3 Picard iterations), mass, momentum and energy
   are conserved to round-off on periodic problems, for every dose.
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_suite as S   # noqa: E402

FIX = ["ce=1", "jacobi=1", "warm=1", "picard=3"]


def main():
    S.build()
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name:60s} {detail}")

    # 1. bit-exact host reproduction
    for test, N in (("sod", 200), ("smooth", 100), ("colliding", 1000), ("blast", 200), ("rpcontact", 200)):
        a = os.path.join(S.RUNS, "v_host.bin")
        b = os.path.join(S.RUNS, "v_ldo.bin")
        subprocess.run([S.BIN, test, str(N), "host", f"out={a}"], check=True, capture_output=True)
        subprocess.run([S.BIN, test, str(N), "ldo", "dose=host", f"out={b}"], check=True, capture_output=True)
        A, B = np.fromfile(a)[20:], np.fromfile(b)[20:]
        check(f"bit-identical host: {test} N={N}", np.array_equal(A, B), f"max|diff|={np.max(np.abs(A - B)):.1e}")

    # 2-3. band and FCT bounds, 4. conservation (periodic tests)
    doses = (["dose=host"], ["dose=lw"], ["dose=lxf"], ["dose=ev", "cev=1"], ["dose=const", "a=-0.5"], ["dose=const", "a=0.5"])
    for test, N, periodic in (("sod", 400, False), ("toro3", 400, False), ("rpcontact", 400, False),
                              ("smooth", 200, True), ("colliding", 2000, True), ("blast", 400, True)):
        for dose in doses:
            d = S.run(test, N, "ldo", dose + FIX, "v")
            tag = f"{test} {' '.join(dose)}"
            check(f"band [nu^2,1]: {tag}", max(d["viol_lo"], d["viol_hi"]) < 1e-14,
                  f"viol={max(d['viol_lo'], d['viol_hi']):.1e}")
            check(f"FCT bounds: {tag}", d["fct_viol"] < 1e-12, f"viol={d['fct_viol']:.1e}")
            if periodic:
                rel = np.abs(d["tot1"] - d["tot0"]) / np.maximum(np.abs(d["tot0"]), 1.0)
                check(f"conservation (mass, momentum, energy): {tag}", rel.max() < 1e-12,
                      f"rel drift={rel[0]:.1e} {rel[1]:.1e} {rel[2]:.1e}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
