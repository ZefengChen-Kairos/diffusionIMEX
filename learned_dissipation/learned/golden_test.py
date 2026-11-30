"""Golden test of the learned dose (learned/SPEC.md, sections 10 and 11): the C++ operator against the JAX twin.

    python learned_dissipation/learned/golden_test.py               # everything (about 10 min on 4 cores)
    python learned_dissipation/learned/golden_test.py --skip bench,grad --only sod,blast
        --only <s,...>   run only the cases whose label contains one of the substrings (the LeBlanc check of part 7:
                         label 'leblanc cfl=0.9 N=400 host pos')
        --skip <part,..> skip parts: cases, upstream, pos (part 7, LeBlanc included), fourier, matrix, grad, bench
        --json <file>    where to write every number (default build/golden/golden_results.json)
        --workers <n>    parallel C++ runs (default 3)

Builds learned_dissipation/build/main_ldo1d (experiments/run_suite.build()), prints a table per part and exits with
status 0 iff every check passes.

1. Initial data: twin.init_test equals main_ldo1d (T=0 output) bit for bit, for every test used below.
2. Cases (SPEC section 10): every dose on sod; lw and net on toro3, rpcontact, contact1e5, dblrare, smooth (cfl 0.95 and
   0.4), colliding (N = 400) and blast; net = the two random networks netio.init_random(seed=1, 2). N = 200 otherwise
   (blast: 400 cells). The C++ runs use the host fix plus gtol=1e-14 grestart=N+8 gmaxit=100000 (gtol 3e-10 for
   rpcontact and 2e-11 for contact1e5: their relative residuals cannot be evaluated below about 1e-10 and 5e-12, so a
   smaller gtol never converges). Per case:
   a. final rho, u, p (max |twin - C++| / max |C++| per field) <= max(1e-9, 10 spread); equal step counts are required
      only where the run is not chaotic (spread <= 1e-9: a round-off difference can change the number of steps by one
      without any defect). The operator is discontinuous at round-off level (one FCT factor per face from the density
      only, the Zalesak branch chosen by the sign of the density jump, ratios of round-off-level inflows) and the
      smoothness features amplify round-off by up to 1/(1e-6 ref), so on many runs a round-off perturbation grows to
      1e-7..1e-1. The spread of a run is the largest final-state change of the C++ under cfl + 1 ulp, cfl + 2 ulp and a
      10x looser gtol (the twin solves the pressure systems exactly, the C++ to gtol), and of the twin under cfl + 1 ulp.
      On chaotic runs this check carries little information; (b) is the precise one. Four perturbations are a small
      sample of a sensitivity driven by rare discrete events (FCT factors flipping at round-off-level faces), so where
      (a) fails while the dt rule and every teacher-forced step pass, the spread is re-estimated with the C++ under
      cfl + 3 .. 16 ulp and a 2x and 5x looser gtol (a fixed set) and the same target applies (reported as spread_ext;
      not in SPEC section 10: on rptwoshocks cfl 0.25 lw pos prelax=0 (part 7, the paper's method alone) the four
      perturbations of the spread moved the runs by at most 4.3e-7, while 6 of 29 perturbations of the C++ (cfl + 1
      .. 24 ulp, five gtol values) moved it by 5.4e-6 .. 6.0e-6, and the twin differs from the C++ by 5.5e-6);
   b. teacher forcing (main_ldo1d trace=): from the C++ state before every step, the twin's dt rule (with the Mach
      guard) and one twin step against the C++'s next state, per field relative to max |field|: dt <= 1e-14,
      rho <= 1e-14 (the density update does not involve the pressure solve), q, E, p <= max(1e-11, 1e3 gtol) (the C++
      solves to gtol, the twin exactly; measured up to 2.6e-13 at gtol 1e-14 and up to 270 gtol at the loose gtol).
      A step that fails under jit is evaluated once more op by op with the C++ arithmetic (no FMA contraction, and the
      network as ldo1d::Net::eval: bias first, then the products in input order, libm tanh, also in the output mapping
      a = tanh(z0), t = tanh(z1); mlp_cpp, cpp_arithmetic): at a face whose
      anti-diffusive density flux is at round-off level while its momentum and energy parts are O(1) (the symmetry
      plane of rptwoshocks), an FMA-contracted round-off difference, or the twin's network round-off (jnp.dot, XLA's
      tanh: SPEC section 3), flips the face's FCT factor between 0 and 1 and changes q and E by O(1); such
      FMA-degenerate steps are listed, and the op-by-op error is checked.
      This is the precise check that both implement the same map; (a) bounds the divergence of the trajectories;
   c. the per-face dump of the last step (main_ldo1d dump=: x0..x7, a, s2, alpha, mu_eff, s2_eff, nu) against the
      twin's dump of the same step from the same C++ state, jitted and op by op with the C++ arithmetic: max abs
      difference <= 1e-10;
   d. no capped pressure solve; the trace's final state is the output state; viol_joint < 1e-14 and FCT bound
      violation < 1e-12 in both implementations; with the host fix no face outside the validated (M, nu) domain in
      either implementation (SPEC section 4.1; the Mach guard is on).
   Extra cases (SPEC section 10): two constant networks at corners of the (a, s2) product set (a = -1, s2 = s2_hi and
   a = +1, s2 = s2_lo) on sod and smooth; smooth at cfl 0.99; rptwoshocks at cfl 0.9 (far field M = 5.35: the Mach
   guard binds at every step) and toro3 at cfl 0.9 (the guard's ramp, M ~ 1.87).
3. Upstream path (no host fix: picard=2 with the 2-Picard cap, upstream energy reassembly, unpreconditioned GMRES from
   0), doses host and lw on sod, toro3, rpcontact, contact1e5, dblrare, smooth, colliding and blast, and the network
   dose (s2 range [-2, 0]) on sod and smooth, same checks (the Mach guard is off there by default), with
   grestart=N+8 and a looser gtol where this GMRES needs one: rpcontact 1e-9 (no gtol <= 1e-10 converges; the
   upstream default GMRES(30) does not converge at all) and contact1e5 1e-10.
4. Fourier test of the dispersion channel on both implementations: main_ldo1d test 'wave' (rho = 1 + amp cos(2 pi k x),
   u = p = 1, periodic) and twin.init_test('wave'), one step at nu = cfl (startup=0, T = cfl dx), dose const (a, s2),
   FCT off, host fix. The measured amplification of mode k, fft(rho^1 - 1)[k] / fft(rho^0 - 1)[k], against
   G = 1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S], S = sin^2(phi/2), with mu = lam s_of_level(a) and s2 clamped
   into [-3, 3/4 (1 - nu^2)] (SPEC sections 4-5): |G_meas - G| <= 1e-12; u and p stay 1 to 1e-12.
4b. One-step Fourier matrix of (rho, q, E) on both implementations against the linear model of
   experiments/verify_prototype.py (coupled_matrix): test 'wave' with the wave in rho, u or p (var=), M = 0.01 .. 2
   (M=), each primitive perturbed separately (+-amp, central differences extrapolated to amplitude 0), one step,
   dose const with s2 in {-3, -1.5, 0.1425, 0.5}, FCT off, for picard 3 with ce 1 and 0 and picard 2 (cap) with ce 0:
   max |G - G_model| / max(1, |G|) <= 1e-6 for M >= 0.1 (measured about 1e-8), 5e-5 at M = 0.01 (round-off of the
   low-Mach pressure coupling: 1.4e-5 at best, for every amplitude). Unlike the entropy wave of part 4 (u = 1, so q u = q and k u = k), this
   detects errors in the momentum and energy components of the B2 term and of the pressure subsystem.
5. Gradient check (twin): sod and smooth, N = 50, 30 steps of the training rollout, dose net from netio.init_lw(seed=0),
   host fix with fct_grad_delta = 1e-10 (the AD machinery; the default pad 1e-6 changes these derivatives by up to 3e-2
   relative, on the direction with the smallest derivative, and is reported), loss = mean((rho_final - rho_initial)^2).
   With floored cells (SPEC section 11): the round-2 host (HOST_FIX2) on the asymmetric flooring problem rp rL=1
   uL=-2.8 pL=0.4 rR=0.8 uR=3.1 pR=0.3 (mirror-symmetric ones are unsuitable: round-off FCT jumps at the symmetry plane
   dominate their finite differences), N = 50, full T (the steps of run() plus 2 masked ones), the same network and pad,
   loss = mean((rho - rho0)^2) + mean((p - p0)^2) + mean((q - q0)^2); checked: the run floors (pos_floored_solve > 0;
   reported: the relaxed cells and the floored final pressures) and the rollout reaches T in the steps of run(). In
   addition (not in SPEC section 11), the same problem with the paper's method alone (HOST_FIX2_PAPER, prelax=0: 620
   floored final pressures, so this one differentiates through the floored branch of V_mod^{-1}). For every problem:
   jax.jvp along 5 random unit directions in parameter space
   against central differences (h = 1e-3 ... 1e-6) with the dt sequence of the unperturbed rollout frozen (dt is under
   stop_gradient). Relative error <= 1e-5 at the best h; an outlier passes only if the central differences with
   h <= 1e-4 disagree among themselves by more than 1e-5 (the loss is not smooth on that scale: FCT switching), and it
   is reported. The reverse mode (jax.grad, used for training) must give grad . v = jvp to 1e-10. Informational: the
   jvp with plain AD through the Zalesak ratios (fct_grad='exact') instead of the default regularised derivative.
   Projected gradient on FCT-active runs (where the derivative pad matters): lax and toro3, N = 200, full T, grad
   along 20 random unit directions against central differences (frozen dt) taken as the median over 7 step sizes
   1e-3 .. 1e-6 (the loss jumps at round-off-level FCT decisions, so a single step size is unreliable):
   |AD - FD| / |FD| <= 0.25 and cosine >= 0.99 with the default fct_grad_delta = 1e-6; the old pad 1e-10 is reported
   (toro3: cosine -0.73).
6. Benchmark (twin): jit compile time and wall time of the training rollout (200 steps, dose net, host fix), forward
   and forward+backward (remat on and off), N = 100 and 200, batch 1 and 8 (vmap); checked: finite values and gradients.
7. Pressure positivity, round 2 (SPEC section 11; run after part 3). Every case runs with the round-2 host (C++ host fix
   + pos=1 prelax=1 = run_suite.FIX2 with the GMRES settings of part 2; twin HOST_FIX2; labels '... pos'), and the lw
   cases also with the paper's method alone (prelax=0: run_suite.FIX2_PAPER, twin HOST_FIX2_PAPER; labels
   '... pos prelax=0'). Cases: rptwoshocks at cfl 0.25 and 0.1, dblrare, test rp with rho = 1, p = 0.4, u = -3 | +3
   (near vacuum) and test rp bc=periodic with rho = 1, p = 0.1, u = +2 | -2 (a collision at x0 and an expansion into
   vacuum at x = 0), with the doses lw and net (netio.init_random(seed=1)) on each and lw with s2 = 0.75 on rptwoshocks
   at cfl 0.25; the near-vacuum rp at cfl 0.1 with lw and s2 = 0.75, with the round-2 host only (with prelax=0 its
   internal-energy debt grows without bound and the run ends in NaN, so there is nothing to compare: the C++ prelax=0
   run is reported, at the default GMRES settings, 2 s; with the golden settings it takes 84 s to reach the NaN);
   N = 200, the tests' default T. Plus sod and smooth (cfl 0.95) with lw, which floor and relax nothing (round-2 host
   only: prelax=0 is then the same run). Every check of part 2 (final state with the spread logic, teacher forcing over
   every step, floored and relaxing steps included, last-step dump, solver, bounds, domain), and:
   a. no p-floor clip (header slot 15, twin clip_p) and no non-converged Newton solve (pos_nonconv = 0), in both;
   b. Theorem 1 / Corollary 1: pos_min_p >= theta p_eps (1 - 1e-12) and pos_margin >= -1e-12 p_eps, in both;
   c. periodic tests: mass and energy conserved to 1e-13 relative, momentum to 1e-13 relative to sum |q(0)| dx (the
      scale of each is sum |U(0)| dx), in both;
   d. teacher forcing on the floored cells (C++ next pressure < p_eps): |p_twin - p_C++| <= 1e-10 p_eps (the per-field
      check of part 2b compares relative to max |p| = O(1)) and identical floored sets of the two next states; the
      twin's per-step counts (floored cells of the solves and of the final pressure, Newton iterations, relaxed cells)
      summed over the teacher-forced steps equal the C++ run's totals up to max(2, 1e-3 count) (a cell at p_eps, or an
      internal energy at 0, within the linear-solve error can shift a count by one), the largest per solve up to 1, no
      non-converged teacher-forced solve; reported: whether every count is equal, the relaxed energy (relative
      difference to the C++ total), the steps with relaxed cells and their largest one-step errors;
   e. where a run floors nothing and relaxes nothing (pos_floored_solve = pos_floored_final = pos_relax_cells = 0; the
      relaxation can lift every cell above V(p_eps) before the final pressure, so the floored counts alone do not
      show it) it is identical to pos=0 bit for bit: the C++ output file (rho, u, p and header; the pos=0 run drops
      prelax=1, which needs pos=1), and the twin's state (rho, q, E, p), step count and Stats (positivity and pos_relax
      off);
   f. the positivity parameters the C++ prints (p_eps, theta, M0, pnewton) are the twin's Opts defaults, and its prelax
      is the case's host (1 for FIX2, 0 for FIX2_PAPER), as the twin's pos_relax;
   g. the near-vacuum rp at cfl 0.1 completes in both implementations (reaches T with a finite state) with
      max|u| <= 2 max|u_0| over the whole run (every state of the C++ trace; every state of the twin's own run, from the
      training rollout, which replays run()): at T = 0.2 the fast outer flow has left the domain, so the final state
      alone would not show a transient (round 1, pos=0, reaches max|u| = 66 at t = 0.014 and ends at 2.0);
   h. the LeBlanc tube (test rp, rho 1 | 1e-3, p 0.04 | 4e-11, x0 = 0.25, T = 0.9; N = 400, cfl 0.9, host dose), C++
      with the round-2 host and the golden GMRES settings: L1(rho) <= 6e-3 against the exact solution
      (experiments/upstream/exact_riemann.py), relaxed cells > 0, reaches T with a finite state, no clip, no
      non-converged solve, the Theorem 1 bounds; reported: L1(rho) of prelax=0 and of pos=0. In addition (not in SPEC
      section 11, which has LeBlanc C++ only): the twin teacher-forced along that C++ run with the tolerances of 2b and
      7d (dt, rho, q, E, p, floored cells, floored sets, counts).
"""
import argparse
import concurrent.futures as cf
import contextlib
import dataclasses
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import run_suite as RS   # noqa: E402  (build() and the binary path)
import netio             # noqa: E402
import twin as T         # noqa: E402  (enables jax_enable_x64)
import jax               # noqa: E402
import jax.numpy as jnp  # noqa: E402

BIN = RS.BIN
OUT = os.path.join(ROOT, "build", "golden")
FIX = ["ce=1", "jacobi=1", "warm=1", "picard=3"]
FIX2 = list(RS.FIX2)              # the round-2 host, FIX + pos=1 prelax=1 (SPEC section 11; twin HOST_FIX2)
FIX2_PAPER = list(RS.FIX2_PAPER)  # the paper's method alone, FIX + pos=1 (prelax=0; twin HOST_FIX2_PAPER)
assert RS.FIX == FIX and FIX2 == FIX + ["pos=1", "prelax=1"] and FIX2_PAPER == FIX + ["pos=1"]
GTOL_FIX = {"rpcontact": 3e-10, "contact1e5": 2e-11}   # smallest attainable (else 1e-14)
GTOL_UP = {"contact1e5": 1e-10, "rpcontact": 1e-9}   # upstream GMRES (from 0, no preconditioner)
TOL_FINAL = 1e-9
CHAOS_FACTOR = 10.0
TOL_DT = 1e-14
TOL_STEP_RHO = 1e-14
TOL_STEP_QEP_FLOOR, TOL_STEP_QEP_GTOL = 1e-11, 1e3     # q, E, p per step: max(1e-11, 1e3 gtol)
TOL_DUMP = 1e-10
TOL_FOURIER = 1e-12
TOL_GRAD = 1e-5
TOL_THM1 = 1e-12           # SPEC section 11: pos_min_p >= theta p_eps (1 - 1e-12), pos_margin >= -1e-12 p_eps
TOL_CONS = 1e-13           # SPEC section 11: periodic conservation, relative
TOL_FLOOR_P = 1e-10        # SPEC section 11: teacher forcing on the floored cells, |p_twin - p_C++| <= 1e-10 p_eps
LEBLANC_L1 = 6e-3          # SPEC section 11: LeBlanc tube with prelax=1, L1(rho) against the exact solution
UMAX_FACTOR = 2.0          # SPEC section 11: the rp cfl 0.1 near-vacuum case completes with max|u| <= 2 max|u_0|
POS_KEYS = ("pos_floored_solve", "pos_floored_final", "pos_newton", "pos_newton_max", "pos_nonconv", "pos_min_p",
            "pos_margin", "pos_M_max", "pos_relax_cells", "pos_relax_energy")
POS_COUNTS = ("pos_floored_solve", "pos_floored_final", "pos_newton", "pos_relax_cells")   # summed per-step counts
FIELDS = ("rho", "u", "p")
STATE_FIELDS = ("rho", "q", "E", "p")


def ulp_up(x, n=1):
    for _ in range(n):
        x = math.nextafter(x, math.inf)
    return x


def relmax(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


# ------------------------------------------------------------------------------------------------------------------
# C++ runs
# ------------------------------------------------------------------------------------------------------------------
def cpp_run(test, N, keys, tag, trace=False, dump=False, timeout=600):
    out = os.path.join(OUT, f"{tag}.bin")
    args = [BIN, test, str(N), "ldo", *keys, f"out={out}"]
    if trace:
        args.append(f"trace={os.path.join(OUT, tag + '.trace')}")
    if dump:
        args.append(f"dump={os.path.join(OUT, tag + '.dump')}")
    t0 = time.time()
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed ({r.returncode}): {r.stderr.strip()}")
    d = T.load_cpp_output(out)
    d["time"] = time.time() - t0
    d["solver"] = ""
    for line in r.stdout.splitlines():
        if line.startswith("pressure solves"):
            d["solver"] = line.strip()
            parts = line.replace(",", " ").split()
            d["capped"] = int(parts[parts.index("capped") + 1])
            d["relres"] = float(parts[parts.index("residual") + 1])
        if line.startswith("stability domain") and "faces outside" in line:
            d["dom_faces"] = int(line.split("faces outside ")[1].split(",")[0])
            d["guard_steps"] = int(line.split("guarded steps ")[1].split()[0])
        if line.startswith("positivity:"):   # SPEC section 11: key=value pairs, doubles in %.17g
            d["pos"] = {k: float(v) for k, v in (tok.split("=", 1) for tok in line.split()[1:])}
    with open(out, "rb") as f:
        d["bytes"] = f.read()
    n = d["N"]
    if trace:
        R = np.fromfile(os.path.join(OUT, tag + ".trace")).reshape(-1, 3 + 4 * n)
        d["trace"] = dict(steps=R[:, 0].astype(np.int64), t=R[:, 1], dt=R[:, 2], S=R[:, 3:].reshape(-1, 4, n))
    if dump:
        d["dump"] = np.fromfile(os.path.join(OUT, tag + ".dump")).reshape(-1, len(T.DUMP_FIELDS))
    return d


# ------------------------------------------------------------------------------------------------------------------
# cases
# ------------------------------------------------------------------------------------------------------------------
CORNERS = {"LWhi": (-20.0, 20.0), "LFlo": (20.0, -20.0)}   # output biases: tanh(+-20) = +-1 exactly in float64


def corner_net(z0, z1):
    """Constant network (all weights 0): a = tanh(z0), t = tanh(z1) at every face."""
    layers = [(0.0 * W, 0.0 * b) for W, b in netio.init_lw(seed=0)]
    layers[-1] = (layers[-1][0], np.array([z0, z1]))
    return layers


def net_files():
    files = {}
    for seed in (1, 2):
        fn = os.path.join(OUT, f"net_random{seed}.txt")
        netio.save(fn, netio.init_random(seed=seed))
        files[seed] = fn
    for name, (z0, z1) in CORNERS.items():
        fn = os.path.join(OUT, f"net_{name}.txt")
        netio.save(fn, corner_net(z0, z1))
        files[name] = fn
    return files


POS_HOSTS = {"fix2": (FIX2, " pos"), "paper": (FIX2_PAPER, " pos prelax=0")}   # SPEC section 11: keys, label suffix


def make_case(test, N, dose, fix, cfl=None, net=None, nets=None, extra=(), name=None, pos=None):
    """A golden case. extra: test keys (e.g. the states of test rp); name: the label's test name (default: test);
    pos: None (the host fix, or the upstream path without it), 'fix2' (the round-2 host FIX2 = host fix + pos=1
    prelax=1, SPEC section 11) or 'paper' (the paper's method alone, FIX2_PAPER = host fix + pos=1)."""
    ncell = 2 * N if test == "blast" else N
    gtol = (GTOL_FIX if fix else GTOL_UP).get(test, 1e-14)
    host = (POS_HOSTS[pos][0] if pos else FIX) if fix else []
    phys = list(extra) + list(dose) + host + ([f"cfl={cfl!r}"] if cfl is not None else [])
    solver = [f"gtol={gtol:g}", f"grestart={ncell + 8}", "gmaxit=100000"]
    dlab = " ".join(dose).replace("dose=", "")
    if net is not None:
        dlab += f"{net}"
    label = (f"{name or test}{'' if cfl is None else f' cfl={cfl}'} N={N} {dlab}{'' if fix else ' upstream'}"
             f"{POS_HOSTS[pos][1] if pos else ''}")
    tag = label.replace(" ", "_").replace("=", "").replace(".", "p")
    weights = [f"weights={nets[net]}"] if net is not None else []
    return dict(label=label, tag=tag, test=test, N=N, ncell=ncell, fix=fix, gtol=gtol, net=net,
                phys=phys, keys=phys + weights + solver, cfl=cfl, pos=pos)


def case_list(nets):
    cases = []
    for dose in (["dose=host"], ["dose=lw"], ["dose=lxf"], ["dose=const", "a=-0.5", "s2=0.5"],
                 ["dose=const", "a=0.3", "s2=-1.5"]):
        cases.append(make_case("sod", 200, dose, True, nets=nets))
    for seed in (1, 2):
        cases.append(make_case("sod", 200, ["dose=net"], True, net=seed, nets=nets))
    for test, N, cfl in (("toro3", 200, None), ("rpcontact", 200, None), ("contact1e5", 200, None),
                         ("dblrare", 200, None), ("smooth", 200, 0.95), ("smooth", 200, 0.4), ("colliding", 400, None),
                         ("blast", 200, None)):
        cases.append(make_case(test, N, ["dose=lw"], True, cfl=cfl, nets=nets))
        for seed in (1, 2):
            cases.append(make_case(test, N, ["dose=net"], True, cfl=cfl, net=seed, nets=nets))
    # corners of the (a, s2) product set, high cfl, and the Mach guard (SPEC section 10)
    for test, cfl in (("sod", None), ("smooth", 0.95)):
        for name in CORNERS:
            cases.append(make_case(test, 200, ["dose=net"], True, cfl=cfl, net=name, nets=nets))
    cases.append(make_case("smooth", 200, ["dose=lw"], True, cfl=0.99, nets=nets))
    cases.append(make_case("smooth", 200, ["dose=net"], True, cfl=0.99, net=1, nets=nets))
    for dose, net in ((["dose=host"], None), (["dose=lw"], None), (["dose=net"], 1)):
        cases.append(make_case("rptwoshocks", 200, dose, True, cfl=0.9, net=net, nets=nets))
    cases.append(make_case("toro3", 200, ["dose=lw"], True, cfl=0.9, nets=nets))
    return cases


def upstream_list(nets):
    cases = []
    for test, N in (("sod", 200), ("toro3", 200), ("rpcontact", 200), ("contact1e5", 200), ("dblrare", 200),
                    ("smooth", 200), ("colliding", 400), ("blast", 200)):
        for dose in ("host", "lw"):
            cases.append(make_case(test, N, [f"dose={dose}"], False, nets=nets))
    for test in ("sod", "smooth"):   # the network dose on the 2-Picard path: s2 in [-2, 0]
        cases.append(make_case(test, 200, ["dose=net"], False, net=1, nets=nets))
    return cases


# SPEC section 11, golden test: (label name, test, test keys, cfl, doses (keys, network seed or None)); N = 200, the
# tests' default T (rp: 0.2); every case with the round-2 host FIX2 (prelax=1), the lw cases also with the paper's
# method alone FIX2_PAPER (prelax=0)
LW, NET1, LW_S2 = (["dose=lw"], None), (["dose=net"], 1), (["dose=lw", "s2=0.75"], None)
RP_VACUUM = ("rL=1", "uL=-3", "pL=0.4", "rR=1", "uR=3", "pR=0.4")
POS_TESTS = (
    ("rptwoshocks", "rptwoshocks", (), 0.25, (LW, NET1, LW_S2)),
    ("rptwoshocks", "rptwoshocks", (), 0.1, (LW, NET1)),
    ("dblrare", "dblrare", (), None, (LW, NET1)),
    ("rp vacuum", "rp", RP_VACUUM, None, (LW, NET1)),
    ("rp periodic", "rp", ("bc=periodic", "rL=1", "uL=2", "pL=0.1", "rR=1", "uR=-2", "pR=0.1"), None, (LW, NET1)),
    # near vacuum at cfl 0.1 with lw and s2 = 0.75: with prelax=0 the internal-energy debt grows without bound and the
    # run ends in NaN (C++ with the golden GMRES settings: 4544 steps, 84 s), so it runs with FIX2 only (check: it
    # completes with max|u| <= 2 max|u_0|), and the prelax=0 C++ run is reported (default GMRES settings, 2 s)
    ("rp vacuum", "rp", RP_VACUUM, 0.1, (LW_S2,)),
)
POS_NOFLOOR = (("sod", "sod", (), None), ("smooth", "smooth", (), 0.95))   # floor nothing: pos=1 == pos=0 (check e)
# (with nothing floored and nothing relaxed, prelax=0 is the same run, so these run with FIX2 only)
LEBLANC = ("rL=1", "uL=0", "pL=0.04", "rR=1e-3", "uR=0", "pR=4e-11", "x0=0.25", "T=0.9")   # SPEC section 11 (rp)
LEBLANC_EXACT = ((1.0, 0.0, 0.04), (1e-3, 0.0, 4e-11), 0.25, 0.9)                        # left, right, x0, T


def pos_list(nets):
    cases = []
    for name, test, extra, cfl, doses in POS_TESTS:
        near_vacuum = cfl == 0.1 and extra == RP_VACUUM
        for dose, net in doses:
            for pos in (("fix2", "paper") if (dose[0] == "dose=lw" and not near_vacuum) else ("fix2",)):
                c = make_case(test, 200, dose, True, cfl=cfl, net=net, nets=nets, extra=extra, name=name, pos=pos)
                if near_vacuum:
                    c["umax_check"] = True     # completes with max|u| <= 2 max|u_0|
                    c["paper_report"] = True   # the C++ with prelax=0 (ends in NaN), reported
                cases.append(c)
    for name, test, extra, cfl in POS_NOFLOOR:
        cases.append(make_case(test, 200, ["dose=lw"], True, cfl=cfl, nets=nets, extra=extra, name=name, pos="fix2"))
    return cases


PERTURBED = ("ulp1", "ulp2", "gtol10")


def round1_keys(keys):
    """The keys of the same run with the round-1 host (pos=0; prelax=1 needs pos=1, so it is dropped)."""
    return [k for k in keys if k not in ("pos=1", "prelax=1")] + ["pos=0"]


def cpp_jobs(c, S_setup_cfl):
    """The C++ runs of a case: base (trace + dump), cfl + 1 and + 2 ulp, and a 10x looser GMRES tolerance; for a
    positivity case (SPEC section 11) also the same run with pos=0 (round 1: identical where nothing floors and nothing
    is relaxed) and, where reported, with prelax=0 at the default GMRES settings ('paper')."""
    c0 = S_setup_cfl if c["cfl"] is None else c["cfl"]
    jobs = [("base", c["keys"], True)]
    for n in (1, 2):
        keys = [k for k in c["keys"] if not k.startswith("cfl=")] + [f"cfl={ulp_up(c0, n)!r}"]
        jobs.append((f"ulp{n}", keys, False))
    keys = [k for k in c["keys"] if not k.startswith("gtol=")] + [f"gtol={10 * c['gtol']:g}"]
    jobs.append(("gtol10", keys, False))
    if c.get("pos"):
        jobs.append(("pos0", round1_keys(c["keys"]), False))
    if c.get("paper_report"):
        jobs.append(("paper", [k for k in c["phys"] if k != "prelax=1"], False))
    return jobs


def twin_setup(c):
    opts, over = T.parse_keys(c["phys"])
    S0, su = T.init_test(c["test"], c["N"], **over)
    if c["net"] is None:
        params = None
    elif c["net"] in CORNERS:
        params = T.load_net(os.path.join(OUT, f"net_{c['net']}.txt"))
    else:
        params = T.load_net(os.path.join(OUT, f"net_random{c['net']}.txt"))
    return S0, su, opts, params


def mlp_cpp(x, layers):
    """The network with the arithmetic of ldo1d::Net::eval (SPEC section 3): acc = b[k], then acc += h[m] W[m][k] for
    m = 0, 1, ... (one rounding per product and per sum: g++ -O2 on x86-64 contracts nothing), tanh from libm (math.tanh,
    the C library's, as std::tanh). The twin's mlp (jnp.dot, XLA's tanh) differs at round-off: XLA's tanh differs from
    libm's on about 60% of arguments (up to 5.6e-16 relative). Concrete values only (op-by-op evaluation)."""
    h = np.asarray(x, dtype=np.float64)
    tanh = np.vectorize(math.tanh, otypes=[np.float64])
    for l, (W, b) in enumerate(layers):
        W, b = np.asarray(W, dtype=np.float64), np.asarray(b, dtype=np.float64)
        acc = np.broadcast_to(b, h.shape[:-1] + b.shape).copy()
        for m in range(W.shape[0]):
            acc = acc + h[..., m:m + 1] * W[m]
        h = acc if l == len(layers) - 1 else tanh(acc)
    return jnp.asarray(h)


class _JnpLibmTanh:
    """jax.numpy with tanh from libm (as std::tanh in ldo1d's output mapping a = tanh(z0), t = tanh(z1)), on concrete
    values; every other attribute is jax.numpy's. Counts its tanh calls."""

    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        return getattr(jnp, name)

    def tanh(self, x):
        self.calls += 1
        return jnp.asarray(np.vectorize(math.tanh, otypes=[np.float64])(np.asarray(x, dtype=np.float64)))


@contextlib.contextmanager
def cpp_arithmetic():
    """Op-by-op evaluation of the twin with the C++ arithmetic (SPEC section 10): no jit (XLA cannot contract a*b + c
    into an FMA, as g++ -O2 does not either), the network evaluated as ldo1d::Net::eval (mlp_cpp in place of twin.mlp,
    which advective_flux calls by its module name) and the output mapping's tanh from libm (twin.jnp, the name the twin
    calls jax.numpy by, is a proxy whose tanh is libm's). Yields a call counter of the replaced network."""
    calls = [0]
    orig_mlp, orig_jnp = T.mlp, T.jnp
    proxy = _JnpLibmTanh()

    def mlp(x, layers):
        calls[0] += 1
        return mlp_cpp(x, layers)
    T.mlp, T.jnp = mlp, proxy
    try:
        with jax.disable_jit():
            yield calls
    finally:
        T.mlp, T.jnp = orig_mlp, orig_jnp
    if calls[0] and not proxy.calls:
        raise RuntimeError("the op-by-op evaluation did not use libm's tanh in the output mapping (twin.jnp.tanh)")


def teacher_forcing(su, opts, params, tr, tol_rho=None, tol_qep=None, max_op=40):
    """Every C++ step from the C++ state: the twin's dt rule and step; returns per-step errors and the twin's dump of
    the last step. A step whose jit error exceeds the tolerances is evaluated once more op by op (no FMA contraction,
    the C++ arithmetic): where the anti-diffusive density flux of a face is at round-off level while its momentum and
    energy parts are O(1) (e.g. the symmetry plane of rptwoshocks), an FMA-contracted round-off difference flips that
    face's FCT factor between 0 and 1 and changes q and E by O(1) (the operator discontinuity of SPEC section 9); the
    op-by-op error is then the measure of the map, and the step is counted as FMA-degenerate."""
    K = len(tr["dt"]) - 1
    S_in, S_out = tr["S"][:K], tr["S"][1:]
    key = dataclasses.replace(opts, a_const=0.0, s2_const=0.0)
    dv = (jnp.float64(opts.a_const), jnp.float64(opts.s2_const))
    grid = su.grid

    def pos_vec(info):   # the per-step positivity diagnostics of SPEC section 11 (empty without positivity)
        if not key.positivity:
            return jnp.zeros((0,))
        return jnp.stack([jnp.asarray(info[k], dtype=jnp.float64) for k in POS_KEYS])

    def one(Sv, t, dt, k, c, p, dv):
        S = T.State(Sv[0], Sv[1], Sv[2], Sv[3])
        dt_rule = jnp.minimum(T._dt_cfl(S, c, k, key, grid), c.T - t)
        S1, info = T._step(S, dt, c, p, dv, k, grid, key, "diag")
        return jnp.stack(list(S1)), dt_rule, T._dump(info, grid.N), pos_vec(info)

    f = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, None, None, None)))
    S1, dt_rule, dumps, pinfo = f(jnp.asarray(S_in), jnp.asarray(tr["t"][:K]), jnp.asarray(tr["dt"][:K]),
                                  jnp.asarray(tr["steps"][:K]), su.consts, params, dv)
    S1, dt_rule, dumps, pinfo = np.array(S1), np.asarray(dt_rule), np.asarray(dumps), np.array(pinfo)
    err = np.abs(S1 - S_out).max(axis=2) / np.maximum(np.abs(S_out).max(axis=2), 1e-300)   # (K, 4)
    err_jit = err.copy()
    fma_steps = []
    net_calls = 0
    if tol_rho is not None:
        bad = np.nonzero((err[:, 0] > tol_rho) | (err[:, 1:].max(axis=1) > tol_qep))[0]
        for i in bad[:max_op]:
            with cpp_arithmetic() as calls:
                S_i = T.State(*[jnp.asarray(v) for v in S_in[i]])
                S_o, info_o = T._step(S_i, jnp.float64(tr["dt"][i]), su.consts, params, dv, int(tr["steps"][i]), grid,
                                      key, "stats")
                pinfo[i] = np.asarray(pos_vec(info_o))
            net_calls += calls[0]
            S_o = np.stack([np.asarray(v) for v in S_o])
            S1[i] = S_o
            err[i] = np.abs(S_o - S_out[i]).max(axis=1) / np.maximum(np.abs(S_out[i]).max(axis=1), 1e-300)
            fma_steps.append(int(i))
    dt_err = float(np.max(np.abs(dt_rule - tr["dt"][:K]) / tr["dt"][:K]))
    pos = None
    if key.positivity:
        # SPEC section 11: the floored cells of the C++ next state (p < p_eps), where the stored pressure is the
        # surrogate p_eps + (e - V(p_eps)) / M_f, compared relative to p_eps (the per-field check above compares
        # relative to max |p| = O(1)): |p_twin - p_C++| <= 1e-10 p_eps; the floored sets of the two next states (must
        # be identical); the twin's per-step counts (floored cells of the solves and of the final pressure, Newton
        # iterations, relaxed cells) and the relaxed energy, summed over the teacher-forced steps
        pe = key.p_eps
        fl_c, fl_t = S_out[:, 3, :] < pe, S1[:, 3, :] < pe
        dpf = np.abs(S1[:, 3, :] - S_out[:, 3, :])[fl_c] / pe
        mism = fl_c != fl_t
        sums = {k: float(np.sum(pinfo[:, POS_KEYS.index(k)])) for k in POS_COUNTS + ("pos_nonconv", "pos_relax_energy")}
        sums["pos_newton_max"] = float(np.max(pinfo[:, POS_KEYS.index("pos_newton_max")]))
        sums["pos_min_p"] = float(np.min(pinfo[:, POS_KEYS.index("pos_min_p")]))
        sums["pos_margin"] = float(np.min(pinfo[:, POS_KEYS.index("pos_margin")]))
        sums["pos_M_max"] = float(np.max(pinfo[:, POS_KEYS.index("pos_M_max")]))
        relaxing = pinfo[:, POS_KEYS.index("pos_relax_cells")] > 0
        pos = dict(floored_cells=int(fl_c.sum()), floored_steps=int(fl_c.any(axis=1).sum()),
                   floor_err=float(dpf.max()) if dpf.size else 0.0, set_mismatch=int(mism.sum()),
                   set_mismatch_dev=float(np.max(np.abs(S_out[:, 3, :][mism] / pe - 1.0))) if mism.any() else 0.0,
                   relax_steps=int(relaxing.sum()),
                   relax_step_err=err[relaxing].max(axis=0).tolist() if relaxing.any() else [0.0] * 4,
                   twin_sums=sums)
    # the last step once more op by op with the C++ arithmetic (no jit: XLA cannot contract a*b + c into an FMA, as g++
    # -O2 does not either; the network as ldo1d::Net::eval); under jit the FMA can leave a round-off-level anti-diffusive
    # flux where the C++ has an exact 0, and the FCT factor of such a face jumps between 1 and 0 (no effect on the
    # state: alpha A stays at round-off level)
    with cpp_arithmetic() as calls:
        S_last = T.State(*[jnp.asarray(v) for v in S_in[-1]])
        _, info_e = T._step(S_last, jnp.float64(tr["dt"][K - 1]), su.consts, params, dv, int(tr["steps"][K - 1]), grid,
                            key, "diag")
        dump_op = np.asarray(T._dump(info_e, grid.N))
    net_calls += calls[0]
    if key.dose == "net" and net_calls == 0:
        raise RuntimeError("the op-by-op evaluation did not use mlp_cpp (twin.advective_flux no longer calls twin.mlp)")
    return dict(K=K, step_err=err.max(axis=0), step_err_median=float(np.median(err.max(axis=1))),
                worst_step=int(np.argmax(err.max(axis=1))), dt_err=dt_err, dump_last=dumps[-1], dump_op=dump_op,
                dt_bitwise=int(np.sum(dt_rule == tr["dt"][:K])), fma_steps=fma_steps,
                step_err_jit=err_jit.max(axis=0), pos=pos)


def totals(rho, q, E, dx):
    """Mass, momentum and energy (sum U dx, exactly rounded) and the scales sum |U| dx."""
    U = [np.asarray(v, dtype=np.float64) for v in (rho, q, E)]
    return (np.array([math.fsum(v * dx) for v in U]), np.array([math.fsum(np.abs(v) * dx) for v in U]))


def positivity_checks(c, cpp, S0, su, opts, params, S, n, info, tf):
    """SPEC section 11 checks of a positivity case (part 7 a-g) from the C++ base run, the same C++ run with pos=0, the
    twin run (S, n, info) and the teacher forcing tf. Returns (results, ok dict)."""
    base, pc = cpp["base"], cpp["base"].get("pos")
    pe, th = opts.p_eps, opts.pos_theta
    res, ok = dict(), dict()
    if pc is None:
        return dict(error="no positivity line in the C++ output"), dict(pos_line=False)
    # f. the parameters of the C++ run are the twin's (and the host is the case's: prelax=1 for FIX2, 0 for FIX2_PAPER)
    ok["pos_params"] = (pc["p_eps"] == pe and pc["theta"] == th and pc["M0"] == opts.pos_M0
                        and int(pc["pnewton"]) == opts.pos_newton and int(pc["pos_relax"]) == int(opts.pos_relax)
                        and opts.positivity and opts.pos_relax == (c["pos"] == "fix2"))
    # a., b. clips, Newton convergence and the Theorem 1 bounds, in both implementations
    rows = {}
    for who, d, clips in (("cpp", pc, float(base["clip_p"])), ("twin", info, float(info["clip_p"]))):
        rows[who] = dict(clips=clips, nonconv=int(d["pos_nonconv"]), floored_solve=int(d["pos_floored_solve"]),
                         floored_final=int(d["pos_floored_final"]), newton=int(d["pos_newton"]),
                         newton_max=int(d["pos_newton_max"]), M_max=float(d["pos_M_max"]),
                         min_p_rel=float(d["pos_min_p"]) / (th * pe) - 1.0, margin_rel=float(d["pos_margin"]) / pe,
                         relax_cells=int(d["pos_relax_cells"]), relax_energy=float(d["pos_relax_energy"]))
    res.update(rows)
    ok["pos_clips"] = all(r["clips"] == 0 for r in rows.values())
    ok["pos_nonconv"] = all(r["nonconv"] == 0 for r in rows.values())
    ok["pos_min_p"] = all(r["min_p_rel"] >= -TOL_THM1 for r in rows.values())
    ok["pos_margin"] = all(r["margin_rel"] >= -TOL_THM1 for r in rows.values())
    # c. periodic: mass, momentum and energy conserved to 1e-13 relative to sum |U(0)| dx (mass and energy: relative
    # to the totals; momentum: relative to sum |q(0)| dx, since the total momentum can be 0)
    if su.grid.bc == "periodic":
        tot0, scale = totals(S0.rho, S0.q, S0.E, su.dx)
        tw1, _ = totals(S.rho, S.q, S.E, su.dx)
        dr_c = np.abs(np.asarray(base["tot1"]) - np.asarray(base["tot0"])) / scale
        dr_t = np.abs(tw1 - tot0) / scale
        res["drift_cpp"], res["drift_twin"] = dr_c.tolist(), dr_t.tolist()
        ok["pos_conservation"] = bool(max(dr_c.max(), dr_t.max()) <= TOL_CONS)
    # d. teacher forcing on the floored cells (|p_twin - p_C++| <= 1e-10 p_eps, identical floored sets); the twin's
    # per-step counts summed over the teacher-forced steps against the C++ run's totals (the same steps from the same
    # states: equal up to a cell at p_eps, or an internal energy at 0, within the linear-solve error, which can shift
    # a count by one; slack max(2, 1e-3 count), the per-solve maximum by one)
    tp = tf["pos"]
    res["tf"] = tp
    ok["pos_floored_step"] = tp["floor_err"] <= TOL_FLOOR_P
    ok["pos_floored_set"] = tp["set_mismatch"] == 0
    s = tp["twin_sums"]
    ok["pos_counts"] = (all(abs(s[k] - pc[k]) <= max(2.0, 1e-3 * pc[k]) for k in POS_COUNTS)
                        and abs(s["pos_newton_max"] - pc["pos_newton_max"]) <= 1 and s["pos_nonconv"] == 0)
    res["counts_equal"] = bool(all(s[k] == pc[k] for k in POS_COUNTS + ("pos_newton_max",)))
    res["relax_energy_rel"] = abs(s["pos_relax_energy"] - pc["pos_relax_energy"]) / max(pc["pos_relax_energy"], 1e-300)
    # e. a run that floors nothing and relaxes nothing is the round-1 run bit for bit (C++: output file; twin: state,
    # steps, Stats). The relaxation can lift every cell above V(p_eps) before the final pressure, so that no floored
    # cell is counted while the run differs from pos=0: pos_relax_cells = 0 is part of the condition
    p0 = cpp.get("pos0")
    if p0 is not None:
        res["cpp_pos0_clips"] = float(p0["clip_p"])
        res["cpp_pos0_steps"] = p0["steps"]

    def untouched(r):
        return r["floored_solve"] == 0 and r["floored_final"] == 0 and r["relax_cells"] == 0
    if untouched(rows["cpp"]):
        res["cpp_ident"] = bool(p0 is not None and p0["bytes"] == base["bytes"])
        ok["pos_ident_cpp"] = res["cpp_ident"]
    if untouched(rows["twin"]):
        o0 = dataclasses.replace(opts, positivity=False, pos_relax=False)
        S_0, n_0, info_0 = T.run(S0, su, o0, params)
        same_state = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(S_0, S))
        same_stats = n_0 == n and all(info_0[k] == info[k] or (info_0[k] != info_0[k] and info[k] != info[k])
                                      for k in info_0 if k != "domain_ok")
        res["twin_ident"] = bool(same_state and same_stats)
        ok["pos_ident_twin"] = res["twin_ident"]
    # g. the near-vacuum case at cfl 0.1: both runs complete (reach T with a finite state) with max|u| <= 2 max|u_0|
    # over the whole run (at T = 0.2 the fast outer flow has left the domain: the final state alone (max|u| 1.95)
    # would not show a transient, e.g. round 1 (pos=0) reaches max|u| = 66 at t = 0.014 and ends at 2.0)
    if c.get("umax_check"):
        u0 = float(np.max(np.abs(np.asarray(T.primitives(S0)[1]))))
        tr = base["trace"]
        R = tr["S"]   # every state of the C++ run: before every step and the final one
        u_c = np.abs(R[:, 1, :] / np.maximum(R[:, 0, :], 1e-12))
        # every state of the twin's own run: the rollout replays run() (same dt rule, steps and values)
        _, t_r, k_r, traj = T.rollout(params, S0, su.consts, su.grid, opts, n + 2, return_traj=True)
        u_t = np.abs(np.asarray(traj.q) / np.maximum(np.asarray(traj.rho), 1e-12))
        um = dict(cpp=float(u_c.max()), twin=float(max(u0, u_t.max())))
        done = dict(cpp=bool(tr["t"][-1] >= su.T - T.T_TOL and np.all(np.isfinite(R))),
                    twin=bool(info["t"] >= su.T - T.T_TOL and all(np.all(np.isfinite(np.asarray(v))) for v in S)
                              and int(k_r) == n and bool(T.reached(t_r, su.consts)) and np.all(np.isfinite(u_t))))
        res["umax"] = dict(u0=u0, cpp=um["cpp"], twin=um["twin"], cpp_final=float(u_c[-1].max()),
                           twin_final=float(np.max(np.abs(np.asarray(T.primitives(S)[1])))), completed=done)
        ok["pos_completes_umax"] = all(done.values()) and max(um.values()) <= UMAX_FACTOR * u0
    pp = cpp.get("paper")
    if pp is not None:   # the same case with prelax=0 (default GMRES settings), reported
        res["paper"] = dict(steps=pp["steps"], finite=bool(all(np.all(np.isfinite(pp[f])) for f in FIELDS)))
    return res, ok


EXT_ULPS = tuple(range(3, 17))   # extended spread: the C++ under cfl + 3 .. 16 ulp
EXT_GTOL = (2.0, 5.0)            # and under a 2x and a 5x looser gtol


def extended_spread(c, base, setup_cfl, workers):
    """The largest final-state change of the C++ under the extended perturbations (EXT_ULPS, EXT_GTOL), per job."""
    c0 = setup_cfl if c["cfl"] is None else c["cfl"]
    jobs = {f"ulp{n}": [k for k in c["keys"] if not k.startswith("cfl=")] + [f"cfl={ulp_up(c0, n)!r}"]
            for n in EXT_ULPS}
    for fac in EXT_GTOL:
        jobs[f"gtol{fac:g}x"] = [k for k in c["keys"] if not k.startswith("gtol=")] + [f"gtol={fac * c['gtol']:g}"]
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {j: ex.submit(cpp_run, c["test"], c["N"], keys, f"{c['tag']}_ext_{j}") for j, keys in jobs.items()}
        out = {j: f.result() for j, f in futs.items()}
    return {j: max(relmax(d[f], base[f]) for f in FIELDS) for j, d in out.items()}


def run_case(c, cpp, workers=3):
    """Twin side of a case, given the finished C++ runs (dict job -> result)."""
    t0 = time.time()
    S0, su, opts, params = twin_setup(c)
    base = cpp["base"]
    S, n, info = T.run(S0, su, opts, params)
    r, u, p = (np.asarray(v) for v in T.primitives(S))
    fin = [relmax(r, base["rho"]), relmax(u, base["u"]), relmax(p, base["p"])]
    # spread: the C++ under cfl + 1, + 2 ulp and under a 10x looser gtol (the twin solves the pressure systems exactly,
    # the C++ to gtol), and the twin under cfl + 1 ulp
    spreads = {j: max(relmax(cpp[j][f], base[f]) for f in FIELDS) for j in PERTURBED}
    consts1 = su.consts._replace(cfl=jnp.float64(ulp_up(su.cfl)))
    S1, n1, _ = T.run(S0, (consts1, su.grid), opts, params)
    r1, u1, p1 = (np.asarray(v) for v in T.primitives(S1))
    spreads["twin_ulp1"] = max(relmax(r1, r), relmax(u1, u), relmax(p1, p))
    spread_cpp = max(spreads[j] for j in PERTURBED)
    spread_twin = spreads["twin_ulp1"]
    spread = max(spread_cpp, spread_twin)
    tol_qep = max(TOL_STEP_QEP_FLOOR, TOL_STEP_QEP_GTOL * c["gtol"])
    tf = teacher_forcing(su, opts, params, base["trace"], TOL_STEP_RHO, tol_qep)
    D_cpp = base["dump"]
    D_tw, D_op = tf["dump_last"], tf["dump_op"]
    # jit dump: every field on every face, except the alpha-dependent fields on FMA-degenerate faces (jit and op-by-op
    # alpha differ); op-by-op dump: every field on every face
    ialpha = [T.DUMP_FIELDS.index(k) for k in ("alpha", "mu_eff", "s2_eff")]
    degen = np.abs(D_tw[:, ialpha[0]] - D_op[:, ialpha[0]]) > TOL_DUMP
    diff = np.abs(D_tw - D_cpp)
    diff[np.ix_(degen, ialpha)] = 0.0
    dump_err = diff.max(axis=0)
    dump_err_op = np.abs(D_op - D_cpp).max(axis=0)
    # checks
    dfin = max(fin)
    tol_fin = max(TOL_FINAL, CHAOS_FACTOR * spread)
    chaotic = tol_fin > TOL_FINAL
    se = tf["step_err"]
    dom_cpp, dom_twin = base.get("dom_faces", 0), info["dom_faces"]
    ok = dict(steps=(n == base["steps"]) or chaotic, final=dfin <= tol_fin, dt=tf["dt_err"] <= TOL_DT,
              step_rho=se[0] <= TOL_STEP_RHO, step_qEp=max(se[1:]) <= tol_qep,
              dump=float(dump_err.max()) <= TOL_DUMP and float(dump_err_op.max()) <= TOL_DUMP,
              solver=(base.get("capped", 0) == 0),
              trace_final=bool(np.array_equal(base["trace"]["S"][-1][0], base["rho"])),
              bounds=(max(float(base["viol_joint"]), info["viol_joint"]) < 1e-14
                      and max(float(base["fct_viol"]), info["fct_viol"]) < 1e-12),
              domain=(not c["fix"]) or (dom_cpp == 0 and dom_twin == 0))
    # escalation of (a): the spread of SPEC section 10 is the largest of four round-off-level perturbations, a small
    # sample of a sensitivity that is driven by rare discrete events (FCT factors flipping at faces whose anti-diffusive
    # density flux is at round-off level). If (a) fails although the dt rule and every teacher-forced step pass, the
    # spread is re-estimated with the C++ under cfl + 3 .. 16 ulp and a 2x and 5x looser gtol (a fixed set), and the
    # same target applies to it (reported as spread_ext; rptwoshocks cfl 0.25 lw pos prelax=0: the four perturbations
    # of the spread moved the runs by at most 4.3e-7, 6 of 29 perturbations of the C++ moved it by 5.4e-6 .. 6.0e-6)
    spread_ext, ext = None, None
    if not (ok["final"] and ok["steps"]) and ok["dt"] and ok["step_rho"] and ok["step_qEp"]:
        ext = extended_spread(c, base, su.cfl, workers)
        spread_ext = max([spread] + list(ext.values()))
        tol_fin = max(TOL_FINAL, CHAOS_FACTOR * spread_ext)
        chaotic = tol_fin > TOL_FINAL
        ok["steps"] = (n == base["steps"]) or chaotic
        ok["final"] = dfin <= tol_fin
    pos_res = None
    if c.get("pos"):   # SPEC section 11 (part 7)
        pos_res, pos_ok = positivity_checks(c, cpp, S0, su, opts, params, S, n, info, tf)
        ok.update(pos_ok)
    res = dict(label=c["label"], test=c["test"], N=c["N"], fix=c["fix"], gtol=c["gtol"], keys=" ".join(c["keys"]),
               steps_cpp=base["steps"], steps_twin=n, steps_twin_ulp=n1,
               steps_cpp_perturbed={j: cpp[j]["steps"] for j in PERTURBED}, spreads=spreads,
               final=dict(zip(FIELDS, fin)), final_max=dfin, spread_cpp=spread_cpp, spread_twin=spread_twin,
               spread=spread, chaotic=chaotic, tol_final=tol_fin, spread_ext=spread_ext, spreads_ext=ext,
               ratio=(dfin / spread if spread > 0 else None),
               step_err=dict(zip(STATE_FIELDS, map(float, se))), step_err_median=tf["step_err_median"],
               worst_step=tf["worst_step"], dt_err=tf["dt_err"], dt_bitwise=tf["dt_bitwise"], tol_qEp=tol_qep,
               fma_steps=tf["fma_steps"], step_err_jit=dict(zip(STATE_FIELDS, map(float, tf["step_err_jit"]))),
               dump_err=dict(zip(T.DUMP_FIELDS, map(float, dump_err))), dump_max=float(dump_err.max()),
               dump_field=T.DUMP_FIELDS[int(np.argmax(dump_err))],
               dump_err_op=dict(zip(T.DUMP_FIELDS, map(float, dump_err_op))), dump_max_op=float(dump_err_op.max()),
               dump_bitwise_op=bool(np.array_equal(D_op, D_cpp)), dump_fma_faces=int(degen.sum()),
               solver=base.get("solver", ""), capped=base.get("capped", 0), relres=base.get("relres", 0.0),
               dom_faces_cpp=dom_cpp, dom_faces_twin=dom_twin, guard_steps_cpp=base.get("guard_steps", 0),
               guard_steps_twin=info["guard_steps"], max_mach=info["max_mach"],
               cpp_time=base["time"], twin_time=time.time() - t0,
               diag_cpp=dict(mean_a=float(base["mean_a"]), mean_s2=float(base["mean_s2"]), below=float(base["below"]),
                             limited=float(base["limited"]), viol_joint=float(base["viol_joint"]),
                             fct_viol=float(base["fct_viol"]), clip_p=float(base["clip_p"])),
               diag_twin=dict(mean_a=info["mean_a"], mean_s2=info["mean_s2"], below=info["below_frac"],
                              limited=info["limited_frac"], viol_joint=info["viol_joint"], fct_viol=info["fct_viol"],
                              clip_p=info["clip_p"]),
               pos=pos_res, ok=ok, passed=all(ok.values()))
    return res


def fma_note(r):
    note = ""
    if r.get("spread_ext") is not None:
        note += (f"  (final {r['final_max']:.1e} > 10 x spread {r['spread']:.1e}: extended spread {r['spread_ext']:.1e}, "
                 f"tol {r['tol_final']:.0e})")
    if r["fma_steps"]:
        note += (f"  (FMA-degenerate steps {r['fma_steps']}: jit error q {r['step_err_jit']['q']:.1e}, E "
                 f"{r['step_err_jit']['E']:.1e}; op by op q {r['step_err']['q']:.1e})")
    return note


def print_case_table(rows, title):
    print(f"\n== {title} ==")
    print("  final: twin vs C++ per field (tol = max(1e-9, 10 spread)); step: teacher-forced one-step error per field; "
          "dump: jit twin (field of the largest error) / op-by-op twin ('=' bitwise equal), FMA-degenerate faces")
    w = max([38] + [len(r["label"]) for r in rows])
    print(f"{'case':{w}s} {'steps':>9s} | {'final rho':>9s} {'u':>8s} {'p':>8s} {'spread':>8s} {'tol':>7s} | "
          f"{'step rho':>8s} {'q':>8s} {'E':>8s} {'p':>8s} {'dt':>7s} | {'dump jit':>8s} {'(field)':7s} {'op':>8s} fma | ok")
    for r in rows:
        f, s = r["final"], r["step_err"]
        bad = [k for k, v in r["ok"].items() if not v]
        op = "=" if r["dump_bitwise_op"] else f"{r['dump_max_op']:.1e}"
        print(f"{r['label']:{w}s} {r['steps_cpp']:4d}/{r['steps_twin']:<4d} | "
              f"{f['rho']:9.1e} {f['u']:8.1e} {f['p']:8.1e} {r['spread']:8.1e} {r['tol_final']:7.0e} | "
              f"{s['rho']:8.1e} {s['q']:8.1e} {s['E']:8.1e} {s['p']:8.1e} "
              f"{r['dt_err']:7.0e} | {r['dump_max']:8.1e} {r['dump_field']:7s} {op:>8s} {r['dump_fma_faces']:3d} | "
              f"{'PASS' if r['passed'] else 'FAIL ' + ','.join(bad)}{fma_note(r)}", flush=True)


def print_diag_table(rows):
    print("  header diagnostics of the free runs, C++ / twin (informational: the limited fraction counts faces whose "
          "anti-diffusive flux is at round-off level, so it depends on round-off; mean s2_eff is |A_rho|-weighted; "
          "checked: viol_joint < 1e-14 and FCT bound violation < 1e-12 in both; with the host fix no face outside the "
          "validated (M, nu) domain); guard: steps whose dt the Mach guard reduced, C++ / twin")
    w = max([38] + [len(r["label"]) for r in rows])
    print(f"  {'case':{w}s} {'mean a':>23s} {'mean s2_eff':>23s} {'limited':>13s} {'viol_joint':>17s} "
          f"{'fct_viol':>17s} {'max M':>6s} {'outside':>9s} {'guard':>9s}")
    for r in rows:
        a, b = r["diag_cpp"], r["diag_twin"]
        print(f"  {r['label']:{w}s} {a['mean_a']:+11.7f} {b['mean_a']:+11.7f} {a['mean_s2']:+11.7f} "
              f"{b['mean_s2']:+11.7f} {a['limited']:6.3f} {b['limited']:6.3f} {a['viol_joint']:8.1e} "
              f"{b['viol_joint']:8.1e} "
              f"{a['fct_viol']:8.1e} {b['fct_viol']:8.1e} {r['max_mach']:6.2f} {r['dom_faces_cpp']:4d}/{r['dom_faces_twin']:<4d} "
              f"{r['guard_steps_cpp']:4d}/{r['guard_steps_twin']:<4d}")


def run_cases(cases, title, workers):
    if not cases:
        return []
    # C++ first (independent processes, in parallel), then the twin case by case
    setups = {c["tag"]: T.init_test(c["test"], c["N"], **T.parse_keys(c["phys"])[1])[1].cfl for c in cases}
    jobs = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for c in cases:
            for name, keys, base in cpp_jobs(c, setups[c["tag"]]):
                jobs[(c["tag"], name)] = ex.submit(cpp_run, c["test"], c["N"], keys, f"{c['tag']}_{name}",
                                                   trace=base, dump=base)
        cpp = {k: v.result() for k, v in jobs.items()}
    print(f"[{title}: {len(jobs)} C++ runs in {time.time() - t0:.0f} s]", flush=True)
    rows = []
    for c in cases:
        r = run_case(c, {name: res for (tag, name), res in cpp.items() if tag == c["tag"]}, workers)
        rows.append(r)
        print(f"  {r['label']:38s} done ({r['twin_time']:.1f} s): final {r['final_max']:.1e} spread {r['spread']:.1e} "
              f"step {max(r['step_err'].values()):.1e} dump {r['dump_max']:.1e} {'PASS' if r['passed'] else 'FAIL'}",
              flush=True)
    print_case_table(rows, title)
    print_diag_table(rows)
    if any(r["pos"] is not None for r in rows):
        print_pos_table(rows)
    return rows


def print_pos_table(rows):
    """Part 7 (SPEC section 11): the positivity diagnostics of the free runs, C++ / twin, and the teacher forcing."""
    w = max([38] + [len(r["label"]) for r in rows])
    print("  positivity (SPEC section 11), free runs C++ / twin: floored cells of the solves and of the final pressures, "
          "Newton iterations (sum, max per solve), non-converged solves, p-floor clips, min p / (theta p_eps) - 1 and "
          "Theorem 1 margin / p_eps (checked >= -1e-12), largest slope M, relaxed cells and the kinetic energy they "
          "turned into internal energy (sum R dx)")
    print(f"  {'case':{w}s} {'floored solve':>15s} {'final':>13s} {'Newton':>13s} {'max':>5s} {'nc':>5s} {'clip':>5s} "
          f"{'min p/(th pe)-1':>19s} {'margin/pe':>19s} {'M_max':>17s} {'relaxed':>11s} {'energy':>17s}")
    for r in rows:
        p = r["pos"]
        if p is None or "cpp" not in p:
            continue
        a, b = p["cpp"], p["twin"]
        print(f"  {r['label']:{w}s} {a['floored_solve']:7d}/{b['floored_solve']:<7d} {a['floored_final']:6d}/"
              f"{b['floored_final']:<6d} {a['newton']:6d}/{b['newton']:<6d} {a['newton_max']:2d}/{b['newton_max']:<2d} "
              f"{a['nonconv']:2d}/{b['nonconv']:<2d} {int(a['clips']):2d}/{int(b['clips']):<2d} "
              f"{a['min_p_rel']:+9.1e}/{b['min_p_rel']:+9.1e} {a['margin_rel']:+9.1e}/{b['margin_rel']:+9.1e} "
              f"{a['M_max']:8.2e}/{b['M_max']:8.2e} {a['relax_cells']:5d}/{b['relax_cells']:<5d} "
              f"{a['relax_energy']:8.2e}/{b['relax_energy']:8.2e}")
    print(f"  teacher forcing on the floored cells of the C++ next states: cells (steps), max |p_twin - p_C++| / p_eps "
          f"(checked <= {TOL_FLOOR_P:.0e}); floored-set mismatches (checked 0; max |p_C++/p_eps - 1| there); steps "
          f"with relaxed cells and the largest per-field (rho, q, E, p) one-step error on them; the twin's per-step "
          f"counts summed over the teacher-forced steps vs the C++ run (floored solve, final, Newton, relaxed cells, "
          f"max Newton per solve: '=' if all equal; checked up to max(2, 1e-3 count)) and the relaxed energy (relative "
          f"difference); conservation drift (mass, momentum, energy) C++ / twin (periodic, checked <= {TOL_CONS:.0e}); "
          f"pos=0 run: p-floor clips, identical bit for bit where nothing floors and nothing is relaxed (C++ / twin)")
    for r in rows:
        p = r["pos"]
        if p is None or "tf" not in p:
            continue
        t = p["tf"]
        s = t["twin_sums"]
        cnt = "=" if p["counts_equal"] else "/".join(str(int(s[k])) for k in POS_COUNTS + ("pos_newton_max",))
        cons = ""
        if "drift_cpp" in p:
            cons = (" drift " + " ".join(f"{v:.1e}" for v in p["drift_cpp"]) + " / "
                    + " ".join(f"{v:.1e}" for v in p["drift_twin"]) + " |")
        ident = f"{p.get('cpp_ident', '-')}/{p.get('twin_ident', '-')}"
        print(f"  {r['label']:{w}s} {t['floored_cells']:6d} ({t['floored_steps']:4d}) {t['floor_err']:8.1e} | mismatch "
              f"{t['set_mismatch']:3d} ({t['set_mismatch_dev']:.1e}) | relaxing steps {t['relax_steps']:4d}, error "
              + " ".join(f"{v:.1e}" for v in t["relax_step_err"]) +
              f" | counts {cnt}, energy {p['relax_energy_rel']:.1e} |{cons} pos=0 clips "
              f"{int(p.get('cpp_pos0_clips', -1))}, identical {ident}")
    for r in rows:
        p = r["pos"]
        if p is None:
            continue
        if "umax" in p:
            m = p["umax"]
            print(f"  {r['label']}: completes (C++ / twin) {m['completed']['cpp']}/{m['completed']['twin']}, "
                  f"max|u| over the run {m['cpp']:.4f}/{m['twin']:.4f} (checked <= {UMAX_FACTOR:g} max|u_0| = "
                  f"{UMAX_FACTOR * m['u0']:g}; at T {m['cpp_final']:.4f}/{m['twin_final']:.4f})")
        if "paper" in p:
            q = p["paper"]
            print(f"  {r['label']}: the same case with prelax=0 (C++, default GMRES settings): "
                  f"{'finite' if q['finite'] else 'NON-FINITE'} after {q['steps']} steps (reported)")


def leblanc_case():
    """The LeBlanc tube of SPEC section 11 as a case dict (test rp, N = 400, cfl 0.9, host dose, round-2 host)."""
    return make_case("rp", 400, ["dose=host"], True, cfl=0.9, extra=LEBLANC, name="leblanc", pos="fix2")


def leblanc_check(workers):
    """SPEC section 11 (part 7h): the LeBlanc tube (test rp, rho 1 | 1e-3, p 0.04 | 4e-11, x0 = 0.25, T = 0.9; N = 400,
    cfl 0.9, host dose) with the round-2 host and the golden GMRES settings, C++ only: L1(rho) <= 6e-3 against the exact
    solution, relaxed cells > 0, it reaches T with a finite state, no p-floor clip, no non-converged Newton solve, the
    Theorem 1 bounds; reported: L1(rho) of the paper's method alone (prelax=0) and of round 1 (pos=0). In addition (not
    in SPEC section 11): the twin teacher-forced along the C++ run with the tolerances of parts 2b and 7d."""
    c = leblanc_case()
    left, right, x0, t_end = LEBLANC_EXACT
    jobs = {"fix2": (c["keys"], True), "paper": ([k for k in c["keys"] if k != "prelax=1"], False),
            "pos0": (round1_keys(c["keys"]), False)}
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {j: ex.submit(cpp_run, c["test"], c["N"], keys, f"{c['tag']}_{j}", trace=tr) for j, (keys, tr) in
                jobs.items()}
        out = {j: f.result() for j, f in futs.items()}
    t_cpp = time.time() - t0
    RS.ucfg.EPS = 1.0
    xr = (np.arange(c["N"]) + 0.5) / c["N"]
    rex = RS.exact_riemann.solve(xr, t_end, x0, left, right)[0]
    L1 = {j: float(np.mean(np.abs(d["rho"] - rex))) for j, d in out.items()}
    d, pc = out["fix2"], out["fix2"]["pos"]
    S0, su, opts, params = twin_setup(c)
    pe, th = opts.p_eps, opts.pos_theta
    finite = bool(all(np.all(np.isfinite(d[f])) for f in FIELDS))
    reached = bool(d["trace"]["t"][-1] >= su.T - T.T_TOL)
    ok = dict(L1=L1["fix2"] <= LEBLANC_L1, relaxed=pc["pos_relax_cells"] > 0, completes=finite and reached,
              clips=float(d["clip_p"]) == 0.0, nonconv=pc["pos_nonconv"] == 0,
              min_p=pc["pos_min_p"] / (th * pe) - 1.0 >= -TOL_THM1, margin=pc["pos_margin"] / pe >= -TOL_THM1,
              host=int(pc["pos_relax"]) == 1 and opts.positivity and opts.pos_relax)
    # the twin along the C++ run (teacher forcing: from every C++ state the twin's dt rule and one step)
    tol_qep = max(TOL_STEP_QEP_FLOOR, TOL_STEP_QEP_GTOL * c["gtol"])
    t1 = time.time()
    tf = teacher_forcing(su, opts, params, d["trace"], TOL_STEP_RHO, tol_qep)
    tp, se = tf["pos"], tf["step_err"]
    s = tp["twin_sums"]
    counts_ok = (all(abs(s[k] - pc[k]) <= max(2.0, 1e-3 * pc[k]) for k in POS_COUNTS)
                 and abs(s["pos_newton_max"] - pc["pos_newton_max"]) <= 1 and s["pos_nonconv"] == 0)
    ok.update(tf_dt=tf["dt_err"] <= TOL_DT, tf_rho=se[0] <= TOL_STEP_RHO, tf_qEp=max(se[1:]) <= tol_qep,
              tf_floored=tp["floor_err"] <= TOL_FLOOR_P, tf_floored_set=tp["set_mismatch"] == 0, tf_counts=counts_ok)
    res = dict(label=c["label"], keys=" ".join(c["keys"]), steps=d["steps"], L1=L1, L1_tol=LEBLANC_L1,
               steps_paper=out["paper"]["steps"], steps_pos0=out["pos0"]["steps"],
               clips_pos0=float(out["pos0"]["clip_p"]), cpp=pc, finite=finite, reached=reached,
               tf=dict(K=tf["K"], dt_err=tf["dt_err"], step_err=dict(zip(STATE_FIELDS, map(float, se))),
                       fma_steps=tf["fma_steps"], tol_qEp=tol_qep, pos=tp),
               cpp_time=t_cpp, twin_time=time.time() - t1, ok=ok, passed=bool(all(ok.values())))
    bad = [k for k, v in ok.items() if not v]
    print(f"\n== 7h. LeBlanc tube (SPEC section 11; C++, round-2 host, golden GMRES settings): {c['label']} ==")
    print(f"  L1(rho) vs exact: prelax=1 {L1['fix2']:.3e} (checked <= {LEBLANC_L1:.0e}; {d['steps']} steps, relaxed "
          f"cells {int(pc['pos_relax_cells'])}, energy {pc['pos_relax_energy']:.3e}), prelax=0 {L1['paper']:.3e} "
          f"({out['paper']['steps']} steps), pos=0 {L1['pos0']:.3e} ({out['pos0']['steps']} steps, "
          f"{int(out['pos0']['clip_p'])} p-floor clips); reaches T {reached}, finite {finite}, clips "
          f"{int(d['clip_p'])}, nonconv {int(pc['pos_nonconv'])}, min p/(th pe)-1 "
          f"{pc['pos_min_p'] / (th * pe) - 1.0:+.1e}, margin/pe {pc['pos_margin'] / pe:+.1e}, M_max "
          f"{pc['pos_M_max']:.2e}")
    print(f"  twin teacher-forced along the C++ run ({tf['K']} steps; not in SPEC section 11): dt {tf['dt_err']:.0e}, "
          f"rho {se[0]:.1e}, q {se[1]:.1e}, E {se[2]:.1e}, p {se[3]:.1e} (tol {tol_qep:.0e}); floored cells "
          f"{tp['floored_cells']} ({tp['floored_steps']} steps), max |p_twin - p_C++| / p_eps {tp['floor_err']:.1e}, "
          f"mismatches {tp['set_mismatch']}; counts (floored solve/final/Newton/relaxed) twin "
          + "/".join(str(int(s[k])) for k in POS_COUNTS) + " vs C++ "
          + "/".join(str(int(pc[k])) for k in POS_COUNTS)
          + f"; {t_cpp:.1f} s C++, {res['twin_time']:.1f} s twin: "
          + ("PASS" if res["passed"] else "FAIL " + ",".join(bad)), flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------
# 1. initial data
# ------------------------------------------------------------------------------------------------------------------
def initial_data(tests):
    rows = []
    for test, N, over in tests:
        keys = [f"{k}={v if isinstance(v, str) else repr(v)}" for k, v in over.items()]
        tag = f"init_{test}_{N}_" + "_".join(k.replace("=", "") for k in keys)   # T=0 last: main_ldo1d keeps the last
        d = cpp_run(test, N, ["dose=host", *keys, "T=0"], tag.replace(".", "p").replace("-", "m"))
        S0, su = T.init_test(test, N, **over)
        r, u, p = (np.asarray(v) for v in T.primitives(S0))
        same = all(np.array_equal(a, b) for a, b in ((r, d["rho"]), (u, d["u"]), (p, d["p"])))
        hdr = (d["N"] == su.N and d["xlo"] == su.xlo and d["xhi"] == su.xhi and d["eps"] == su.eps)
        rows.append(dict(test=test, N=N, over=over, bitwise=bool(same), header=bool(hdr), passed=bool(same and hdr)))
    print("\n== 1. initial data: twin.init_test vs main_ldo1d T=0 (bit for bit) ==")
    for r in rows:
        print(f"  {r['test']:11s} N={r['N']:<4d} {r['over'] or ''} rho,u,p bitwise {r['bitwise']}, header {r['header']}: "
              f"{'PASS' if r['passed'] else 'FAIL'}")
    return rows


# ------------------------------------------------------------------------------------------------------------------
# 4. Fourier test of the s2 term
# ------------------------------------------------------------------------------------------------------------------
def s_of_level_np(a, smax, lam, mu_hi=1.0):
    a = min(1.0, max(-1.0, a))
    if a == 0.0:
        return smax
    if a > 0.0:
        return smax + a * max(0.0, mu_hi / lam - smax)
    return smax + a * (smax - lam * smax * smax)


def fourier_test(workers, N=64, amp=0.1):
    ks, levels, s2s, nus = (1, 3, 8, 16, 24, 31), (-1.0, -0.5, 0.0, 0.5, 1.0), (-3.0, -1.5, 0.0, 0.3, 0.6), (0.3, 0.9)
    combos = [(k, a, s2, nu) for nu in nus for k in ks for a in levels for s2 in s2s]
    dx = 1.0 / N
    base_keys = ["dose=const", "fct=0", "startup=0"] + FIX + ["gtol=1e-14", f"grestart={N + 8}", "gmaxit=100000"]

    def keys_of(k, a, s2, nu):
        return base_keys + [f"a={a!r}", f"s2={s2!r}", f"cfl={nu!r}", f"T={nu * dx!r}", f"k={k!r}", f"amp={amp!r}"]

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(cpp_run, "wave", N, keys_of(*cmb), f"wave_{i}") for i, cmb in enumerate(combos)]
        cpp = [f.result() for f in futs]
    t_cpp = time.time() - t0
    # twin: the same states and keys (init_test / parse_keys), one vmapped step
    states, consts, dvs, dts = [], [], [], []
    opts = None
    for (k, a, s2, nu) in combos:
        o, over = T.parse_keys(keys_of(k, a, s2, nu))
        S0, su = T.init_test("wave", N, **over)
        opts = dataclasses.replace(o, a_const=0.0, s2_const=0.0)
        states.append(S0)
        consts.append(su.consts)
        dvs.append((jnp.float64(a), jnp.float64(s2)))
        dts.append(min(su.cfl * su.dx / 1.0, su.T))   # the run() rule: spd = max |u| = 1 (startup=0), one step
    grid = T.Grid(N, "periodic")
    Sb, cb = T.stack_states(states), T.stack_consts(consts)
    dvb = (jnp.stack([d[0] for d in dvs]), jnp.stack([d[1] for d in dvs]))

    def one(S, c, dv, dt):
        return T._step(S, dt, c, None, dv, 0, grid, opts, None)[0]

    t0 = time.time()
    S1 = jax.jit(jax.vmap(one))(Sb, cb, dvb, jnp.asarray(dts))
    r1, u1, p1 = (np.asarray(v) for v in T.primitives(S1))
    t_twin = time.time() - t0
    rows = []
    for i, (k, a, s2, nu) in enumerate(combos):
        c = cpp[i]
        rho0 = np.asarray(states[i].rho)
        lam = dts[i] / dx
        nu_e = lam * 1.0
        mu = lam * s_of_level_np(a, 1.0, lam, 1.0)
        s2c = min(0.75 * (1.0 - min(nu_e, 1.0) ** 2), max(-3.0, s2))
        phi = 2.0 * math.pi * k / N
        S = math.sin(0.5 * phi) ** 2
        G = 1.0 - 2.0 * mu * S - 1j * nu_e * math.sin(phi) * (1.0 + (2.0 / 3.0) * s2c * S)
        c0 = np.fft.fft(rho0 - 1.0)[k]
        Gc = np.fft.fft(c["rho"] - 1.0)[k] / c0
        Gt = np.fft.fft(r1[i] - 1.0)[k] / c0
        unif = max(np.abs(c["u"] - 1).max(), np.abs(c["p"] - 1).max(), np.abs(u1[i] - 1).max(), np.abs(p1[i] - 1).max())
        rows.append(dict(k=k, a=a, s2=s2, s2_clamped=s2c, nu=nu_e, mu=mu, G=[G.real, G.imag], err_cpp=abs(Gc - G),
                         err_twin=abs(Gt - G), cpp_vs_twin=relmax(r1[i], c["rho"]), uniform=float(unif), steps=c["steps"]))
    e_c = max(r["err_cpp"] for r in rows)
    e_t = max(r["err_twin"] for r in rows)
    e_ct = max(r["cpp_vs_twin"] for r in rows)
    e_u = max(r["uniform"] for r in rows)
    one_step = all(r["steps"] == 1 for r in rows)
    passed = e_c <= TOL_FOURIER and e_t <= TOL_FOURIER and e_u <= 1e-12 and one_step
    # the dispersion term must matter: the same test without the s2 term would be off by |dG| = nu sin(phi) (2/3)|s2| S
    sens = max(r["nu"] * math.sin(2 * math.pi * r["k"] / N) * (2.0 / 3.0) * abs(r["s2_clamped"])
               * math.sin(math.pi * r["k"] / N) ** 2 for r in rows)
    print(f"\n== 4. Fourier test of the s2 term (wave, N={N}, amp={amp}, {len(rows)} cases: k {ks}, a {levels}, "
          f"s2 {s2s} (clamped), nu {nus}; FCT off, one step) ==")
    print(f"  max |G_meas - G|: C++ {e_c:.1e}, twin {e_t:.1e} (tolerance {TOL_FOURIER:.0e}); largest s2 contribution "
          f"|(2/3) nu sin(phi) s2 S| = {sens:.2f}; C++ vs twin rho^1 {e_ct:.1e}; max |u-1|, |p-1| {e_u:.1e}; "
          f"one step each {one_step}; C++ {t_cpp:.1f} s, twin {t_twin:.1f} s: {'PASS' if passed else 'FAIL'}")
    worst = max(rows, key=lambda r: max(r["err_cpp"], r["err_twin"]))
    print(f"  worst case k={worst['k']} a={worst['a']} s2={worst['s2']} nu={worst['nu']}: C++ {worst['err_cpp']:.1e}, "
          f"twin {worst['err_twin']:.1e}")
    return dict(rows=rows, err_cpp=e_c, err_twin=e_t, cpp_vs_twin=e_ct, uniform=e_u, one_step=one_step,
                s2_contribution=sens, passed=bool(passed))


# ------------------------------------------------------------------------------------------------------------------
# 4b. one-step Fourier matrix of (rho, q, E) against the linear model
# ------------------------------------------------------------------------------------------------------------------
def twin_matrix(nu, M, a, s2, picard, ce, p2cap, N, k, amps=(1e-6, 1e-7)):
    """The twin's one-step Fourier matrix, measured exactly like verify_prototype.cpp_matrix (one step of dt = nu dx)."""
    opts = T.Opts(dose="const", fct=False, startup=0, picard=picard, cons_energy=bool(ce), picard2_cap=bool(p2cap),
                  mach_guard=False)
    grid = T.Grid(N, "periodic")
    states, consts = [], []
    for amp in amps:
        for var in ("rho", "u", "p"):
            for sgn in (1.0, -1.0):
                S0, su = T.init_test("wave", N, k=float(k), amp=sgn * amp, var=var, M=M)
                states.append(S0)
                consts.append(su.consts)
    Sb, cb = T.stack_states(states), T.stack_consts(consts)
    dt = nu / N

    def one(S, c):
        return T._step(S, jnp.float64(dt), c, None, (jnp.float64(a), jnp.float64(s2)), 0, grid, opts, None)[0]
    S1 = jax.jit(jax.vmap(one))(Sb, cb)
    R0 = np.stack([np.asarray(v) for v in Sb])      # (4, B, N)
    R1 = np.stack([np.asarray(v) for v in S1])
    Bs, i = [], 0
    for amp in amps:
        B = np.zeros((3, 3), dtype=complex)
        for j in range(3):
            prim = [(R0[0, i + s], R0[1, i + s] / R0[0, i + s], R0[3, i + s])[j] for s in (0, 1)]
            dU = 0.5 * (R1[:3, i] - R1[:3, i + 1])
            d_in = 0.5 * (prim[0] - prim[1])
            B[:, j] = np.fft.fft(dU, axis=1)[:, k] / np.fft.fft(d_in)[k]
            i += 2
        Bs.append(B)
    B = Bs[1] - amps[1] * (Bs[0] - Bs[1]) / (amps[0] - amps[1])
    eps = 1.4 * M * M
    Jp = np.array([[1, 0, 0], [1, 1, 0], [0.5 * eps, eps, 1 / 0.4]])
    return B @ np.linalg.inv(Jp)


def matrix_test(N=32):
    import verify_prototype as VP
    rows = []
    t0 = time.time()
    for picard, ce, cap in ((3, 1, 1), (3, 0, 1), (2, 0, 1)):
        for M in (0.01, 0.3, 1.0, 2.0):
            for nu in (0.3, 0.9):
                for a, s2 in ((-1.0, -3.0), (0.0, -1.5), (0.5, 0.1425), (1.0, 0.5)):
                    k = 15 if nu == 0.9 else 7
                    mu, s2c = VP.model_point(nu, a, s2, picard, cap)
                    Gm = VP.coupled_matrix([2 * np.pi * k / N], nu, M, mu, s2c, picard, ce)[0]
                    Gc = VP.cpp_matrix(nu, M, a, s2, picard, ce, cap, N=N, k=k, tag="golden_mode", binary=BIN)
                    Gt = twin_matrix(nu, M, a, s2, picard, ce, cap, N, k)
                    sc = max(1.0, float(np.abs(Gm).max()))
                    rows.append(dict(picard=picard, ce=ce, M=M, nu=nu, a=a, s2=s2, s2_clamped=s2c, mu=mu, k=k,
                                     tol=VP.matrix_tol(M),
                                     err_cpp=float(np.abs(Gc - Gm).max() / sc), err_twin=float(np.abs(Gt - Gm).max() / sc),
                                     B2_part=float(nu * (2 / 3) * abs(s2c) * np.sin(2 * np.pi * k / N) *
                                                   np.sin(np.pi * k / N) ** 2 * np.abs(Gm).max())))
    e_c, e_t = max(r["err_cpp"] for r in rows), max(r["err_twin"] for r in rows)
    passed = all(r["err_cpp"] <= r["tol"] and r["err_twin"] <= r["tol"] for r in rows)
    hi = [r for r in rows if r["M"] >= 0.1]
    print(f"\n== 4b. one-step Fourier matrix of (rho, q, E) vs the linear model ({len(rows)} cases: picard 3 ce 1, picard 3 "
          f"ce 0, picard 2 cap; M 0.01 .. 2; nu 0.3, 0.9; (a, s2) in {{(-1, -3), (0, -1.5), (0.5, 0.1425), (1, 0.5)}}; "
          f"rho, u and p perturbed separately) ==")
    for (pic, ce) in ((3, 1), (3, 0), (2, 0)):
        rr = [r for r in rows if r["picard"] == pic and r["ce"] == ce]
        print(f"  picard={pic} ce={ce}: max |G - G_model| / max(1, |G|): C++ {max(r['err_cpp'] for r in rr):.1e}, "
              f"twin {max(r['err_twin'] for r in rr):.1e}")
    print(f"  overall C++ {e_c:.1e}, twin {e_t:.1e}; for M >= 0.1: C++ {max(r['err_cpp'] for r in hi):.1e}, twin "
          f"{max(r['err_twin'] for r in hi):.1e} (tolerance 1e-6 for M >= 0.1, 5e-5 at M = 0.01, where the round-off of "
          f"the low-Mach pressure coupling limits the measurement); largest B2 contribution to |G| "
          f"{max(r['B2_part'] for r in rows):.2f}; {time.time() - t0:.1f} s: {'PASS' if passed else 'FAIL'}")
    return dict(rows=rows, err_cpp=e_c, err_twin=e_t, passed=bool(passed))


# ------------------------------------------------------------------------------------------------------------------
# 5. gradient check
# ------------------------------------------------------------------------------------------------------------------
GRAD_RP = dict(rL=1.0, uL=-2.8, pL=0.4, rR=0.8, uR=3.1, pR=0.3)   # SPEC section 11: asymmetric flooring problem
# (label, test, test keys, host, steps (None: full T), loss): SPEC section 10 (sod, smooth: 30 steps, host fix, loss of
# rho) and section 11 (the round-2 host on the asymmetric flooring problem, full T, loss of rho, p and q; the paper's
# method alone on the same problem in addition: with prelax=1 no final pressure is on the floored branch, so only this
# run differentiates through V_mod^{-1})
GRAD_PROBLEMS = (("sod", "sod", {}, "HOST_FIX", 30, "rho"), ("smooth", "smooth", {}, "HOST_FIX", 30, "rho"),
                 ("rp asym", "rp", GRAD_RP, "HOST_FIX2", None, "rho,p,q"),
                 ("rp asym prelax=0", "rp", GRAD_RP, "HOST_FIX2_PAPER", None, "rho,p,q"))


def gradient_check(n_dir=5, N=50, hs=(1e-3, 1e-4, 1e-5, 1e-6)):
    out, probs = [], []
    for label, test, over, host, n_steps, loss_vars in GRAD_PROBLEMS:
        S0, su = T.init_test(test, N, **over)
        # the AD machinery is checked with the pad 1e-10 (where the derivative of the Zalesak ratios is exact on these
        # runs); the default pad 1e-6 trades a bias of up to 3e-2 relative here for correct gradients on FCT-active runs
        # (projected check below), reported per direction
        hostd = getattr(T, host)
        opts = T.Opts(dose="net", fct_grad_delta=1e-10, **hostd)
        opts_d = T.Opts(dose="net", **hostd)
        p0 = T.as_params(netio.init_lw(seed=0))
        prob = dict(label=label, test=test, over=over, host=host, N=N, loss_vars=loss_vars, checks={})
        if n_steps is None:   # full T (SPEC section 11): the steps of run(), a margin of 2 (masked steps)
            _, n_run, rinfo = T.run(S0, su, opts, p0)
            n_steps = n_run + 2
            prob.update({k: rinfo[k] for k in ("pos_floored_solve", "pos_floored_final", "pos_relax_cells",
                                               "pos_relax_energy")}, run_steps=n_run)
            prob["checks"]["floors"] = rinfo["pos_floored_solve"] > 0      # SPEC section 11: the problem floors
        _, t_end, k_end, dts = T.rollout(p0, S0, su.consts, su.grid, opts, n_steps, return_dts=True)
        if "run_steps" in prob:   # the rollout replays run(): it reaches T in the same number of steps
            prob["checks"]["full_T"] = bool(T.reached(t_end, su.consts)) and int(k_end) == prob["run_steps"]
        prob.update(steps=int(k_end), t=float(t_end))
        probs.append(prob)

        def loss_of(S):
            L = jnp.mean((S.rho - S0.rho) ** 2)
            if loss_vars == "rho,p,q":
                L = L + jnp.mean((S.p - S0.p) ** 2) + jnp.mean((S.q - S0.q) ** 2)
            return L

        def mkloss(o):
            def loss(params):
                S, _, _ = T.rollout(params, S0, su.consts, su.grid, o, n_steps, dt_seq=dts)
                return loss_of(S)
            return loss
        loss = mkloss(opts)
        loss_j = jax.jit(loss)
        jvp_j = jax.jit(lambda p, v: jax.jvp(loss, (p,), (v,)))
        grad = jax.jit(jax.grad(loss))(p0)            # reverse mode (what training uses)
        gnorm = math.sqrt(sum(float(jnp.sum(gW * gW) + jnp.sum(gb * gb)) for gW, gb in grad))
        # plain AD through the Zalesak ratios (fct_grad='exact', informational) and the default pad 1e-6 (reported)
        loss_x = mkloss(dataclasses.replace(opts, fct_grad="exact"))
        jvp_x = jax.jit(lambda p, v: jax.jvp(loss_x, (p,), (v,)))
        loss_d = mkloss(opts_d)
        jvp_d = jax.jit(lambda p, v: jax.jvp(loss_d, (p,), (v,)))
        L0 = float(loss_j(p0))
        rng = np.random.default_rng(12345)
        for d in range(n_dir):
            v = [(rng.normal(size=W.shape), rng.normal(size=b.shape)) for W, b in p0]
            nrm = math.sqrt(sum(float(np.sum(W * W) + np.sum(b * b)) for W, b in v))
            v = [(jnp.asarray(W / nrm), jnp.asarray(b / nrm)) for W, b in v]
            dL = float(jvp_j(p0, v)[1])
            gv = sum(float(jnp.sum(gW * vW) + jnp.sum(gb * vb)) for (gW, gb), (vW, vb) in zip(grad, v))
            dLx = float(jvp_x(p0, v)[1])
            dLd = float(jvp_d(p0, v)[1])

            def shifted(h):
                return [(W + h * vW, b + h * vb) for (W, b), (vW, vb) in zip(p0, v)]
            fd = {h: (float(loss_j(shifted(h))) - float(loss_j(shifted(-h)))) / (2.0 * h) for h in hs}
            rel = {h: abs(fd[h] - dL) / max(abs(dL), 1e-300) for h in hs}
            best = min(hs, key=lambda h: rel[h])
            small = hs[1:]   # the FD values below h = 1e-3 must agree with each other if the loss is smooth there
            fd_spread = max(abs(fd[a] - fd[b]) for a in small for b in small) / max(abs(dL), 1e-300)
            ok = rel[best] <= TOL_GRAD
            outlier_ok = (not ok) and fd_spread > TOL_GRAD
            rev = abs(gv - dL) / max(abs(dL), 1e-300)
            out.append(dict(test=label, N=N, host=host, loss_vars=loss_vars, steps=int(k_end), t=float(t_end), loss=L0,
                            direction=d, jvp=dL, fd={f"{h:g}": fd[h] for h in hs}, rel={f"{h:g}": rel[h] for h in hs},
                            best_h=best, rel_best=rel[best], fd_spread=fd_spread, grad_dot_v=gv, rel_reverse=rev,
                            grad_norm=gnorm, jvp_exact_ad=dLx, rel_exact_ad=abs(dLx - dL) / max(abs(dL), 1e-300),
                            jvp_default_pad=dLd, rel_default_pad=min(abs(fd[h] - dLd) for h in hs) / max(abs(dL), 1e-300),
                            passed=bool((ok or outlier_ok) and rev <= 1e-10), outlier=bool(outlier_ok)))
    proj = projected_gradient_check()
    print(f"\n== 5. gradient check: jvp vs central differences (frozen dt), dose net init_lw, N={N}, 5 random unit "
          f"directions; AD machinery with fct_grad_delta = 1e-10, the default pad 1e-6 reported (its bias of up to "
          f"~1e-3 here is the price of correct gradients on FCT-active runs, projected check). sod, smooth: host fix, "
          f"30 steps, loss mean((rho - rho0)^2); rp asym (SPEC section 11: rp rL=1 uL=-2.8 pL=0.4 rR=0.8 uR=3.1 "
          f"pR=0.3, full T, loss mean((rho - rho0)^2) + mean((p - p0)^2) + mean((q - q0)^2)): round-2 host, and the "
          f"paper's method alone (prelax=0) ==")
    for p in probs:
        if "run_steps" in p:
            print(f"  {p['label']} ({p['host']}, {p['steps']} steps, t = {p['t']:.6f}): floored cells of the solves "
                  f"{p['pos_floored_solve']} (checked > 0), of the final pressures {p['pos_floored_final']}, relaxed "
                  f"cells {p['pos_relax_cells']} (energy {p['pos_relax_energy']:.3e}); the rollout reaches T in the "
                  f"steps of run(): {p['checks']['full_T']}")
    w = max(len(r["test"]) for r in out)
    for r in out:
        print(f"  {r['test']:{w}s} dir {r['direction']}: jvp {r['jvp']:+.6e}  rel err " +
              " ".join(f"h={h}: {e:.1e}" for h, e in r["rel"].items()) +
              f"  best {r['rel_best']:.1e} (FD spread h<=1e-4 {r['fd_spread']:.1e}); grad.v vs jvp {r['rel_reverse']:.0e};"
              f" plain-AD jvp {r['rel_exact_ad']:.0e}; default pad 1e-6 vs FD {r['rel_default_pad']:.0e}"
              f"{'  OUTLIER (FD not smooth: FCT switching)' if r['outlier'] else ''}  {'PASS' if r['passed'] else 'FAIL'}")
    worst = max(r["rel_best"] for r in out)
    for r in proj["rows"]:
        print(f"  projected gradient {r['test']} N={r['N']} ({r['steps']} steps, full T), {r['n_dir']} directions, "
              f"robust FD: fct_grad_delta={r['delta']:g}: |AD - FD| / |FD| = {r['rel']:.3f}, cos = {r['cos']:.5f}, "
              f"|g| = {r['gnorm']:.2e}{'' if r['checked'] else ' (informational)'}"
              f"{'' if not r['checked'] else ('  PASS' if r['passed'] else '  FAIL')}")
    return dict(rows=out, problems=probs, worst_rel=worst, worst_rev=max(r["rel_reverse"] for r in out),
                projected=proj["rows"], n_outliers=sum(r["outlier"] for r in out),
                passed=(all(r["passed"] for r in out) and all(all(p["checks"].values()) for p in probs)
                        and all(r["passed"] for r in proj["rows"] if r["checked"])))


def projected_gradient_check(n_dir=20, N=200, hs=(1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6)):
    """grad . v_i for 20 random unit directions against central differences at frozen dt (median over 7 step sizes:
    the loss jumps at round-off-level FCT decisions), on FCT-active runs: |AD - FD| / |FD| and the cosine."""
    rows = []
    p0 = T.as_params(netio.init_lw(seed=0))
    for test in ("lax", "toro3"):
        S0, su = T.init_test(test, N)
        base = T.Opts(dose="net", **T.HOST_FIX)
        n = T.steps_needed(S0, su, base, p0) + 2
        _, _, k_end, dts = T.rollout(p0, S0, su.consts, su.grid, base, n, return_dts=True)

        def mkloss(o):
            def loss(prm):
                S, _, _ = T.rollout(prm, S0, su.consts, su.grid, o, n, dt_seq=dts)
                return jnp.mean((S.rho - S0.rho) ** 2)
            return loss
        loss_j = jax.jit(mkloss(base))
        rng = np.random.default_rng(7)
        V = []
        for _ in range(n_dir):
            v = [(rng.normal(size=W.shape), rng.normal(size=b.shape)) for W, b in p0]
            nrm = math.sqrt(sum(float(np.sum(W * W) + np.sum(b * b)) for W, b in v))
            V.append([(jnp.asarray(W / nrm), jnp.asarray(b / nrm)) for W, b in v])
        fd = []
        for v in V:
            def sh(s, v=v):
                return [(W + s * vW, b + s * vb) for (W, b), (vW, vb) in zip(p0, v)]
            fd.append(float(np.median([(float(loss_j(sh(h))) - float(loss_j(sh(-h)))) / (2 * h) for h in hs])))
        fd = np.array(fd)
        for delta in (1e-6, 1e-10):
            o = dataclasses.replace(base, fct_grad_delta=delta)
            g = jax.jit(jax.grad(mkloss(o)))(p0)
            ad = np.array([sum(float(jnp.sum(gW * vW) + jnp.sum(gb * vb)) for (gW, gb), (vW, vb) in zip(g, v)) for v in V])
            rel = float(np.linalg.norm(ad - fd) / np.linalg.norm(fd))
            cos = float(ad @ fd / (np.linalg.norm(ad) * np.linalg.norm(fd)))
            checked = delta == base.fct_grad_delta
            rows.append(dict(test=test, N=N, steps=int(k_end), n_dir=n_dir, delta=delta, rel=rel, cos=cos,
                             gnorm=float(T.global_norm(g)), checked=checked,
                             passed=bool(rel <= 0.25 and cos >= 0.99) if checked else None))
    return dict(rows=rows)


# ------------------------------------------------------------------------------------------------------------------
# 6. benchmark
# ------------------------------------------------------------------------------------------------------------------
BENCH_TESTS = ("sod", "lax", "toro3", "toro4", "toro5", "toromod", "dblrare", "rptworare")


def _timeit(f, *args, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.time()
        jax.block_until_ready(f(*args))
        ts.append(time.time() - t0)
    return float(np.median(ts))


def benchmark(n_steps=200):
    rows = []
    opts = T.Opts(dose="net", **T.HOST_FIX)
    params = T.as_params(netio.init_lw(seed=0))
    for N in (100, 200):
        for B in (1, 8):
            setups = [T.init_test(t, N) for t in BENCH_TESTS[:B]]
            grid = setups[0][1].grid
            if B == 1:
                S0, c0 = setups[0][0], setups[0][1].consts
            else:
                S0 = T.stack_states([s for s, _ in setups])
                c0 = T.stack_consts([su.consts for _, su in setups])
            row = dict(N=N, batch=B, steps=n_steps)
            fwd = T.make_rollout(grid, opts, n_steps, remat=False, batched=(B > 1), check=False)
            t0 = time.time()
            fc = fwd.jitted.lower(params, S0, c0).compile()
            row["fwd_compile"] = time.time() - t0
            row["fwd"] = _timeit(fc, params, S0, c0)
            for remat in (False, True):
                g = T.make_rollout(grid, opts, n_steps, remat=remat, batched=(B > 1), check=False)

                def loss(p, S0=S0, c0=c0, g=g):
                    S, _, _ = g(p, S0, c0)
                    return jnp.mean((S.rho - S0.rho) ** 2)
                vg = jax.jit(jax.value_and_grad(loss))
                t0 = time.time()
                vgc = vg.lower(params).compile()
                row[f"bwd_compile_remat{int(remat)}"] = time.time() - t0
                row[f"fwd_bwd_remat{int(remat)}"] = _timeit(vgc, params)
                val, grad = vgc(params)
                row[f"finite_remat{int(remat)}"] = bool(np.isfinite(float(val)) and all(
                    bool(np.all(np.isfinite(np.asarray(x)))) for x in jax.tree_util.tree_leaves(grad)))
            rows.append(row)
            print(f"  N={N:3d} batch={B}: compile fwd {row['fwd_compile']:.2f} s, fwd+bwd {row['bwd_compile_remat0']:.2f} s "
                  f"(remat {row['bwd_compile_remat1']:.2f} s) | run fwd {1e3 * row['fwd']:.1f} ms, fwd+bwd "
                  f"{1e3 * row['fwd_bwd_remat0']:.1f} ms (remat {1e3 * row['fwd_bwd_remat1']:.1f} ms) | finite grads "
                  f"{row['finite_remat0'] and row['finite_remat1']}", flush=True)
    return dict(rows=rows, passed=all(r["finite_remat0"] and r["finite_remat1"] for r in rows))


# ------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--json", default=os.path.join(OUT, "golden_results.json"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    skip = set(s for s in args.skip.split(",") if s)
    only = [s for s in args.only.split(",") if s]
    os.makedirs(OUT, exist_ok=True)
    RS.build()
    t_start = time.time()
    print(f"golden test: {BIN}; jax {jax.__version__} ({jax.devices()[0].platform}); XLA_FLAGS="
          f"{os.environ.get('XLA_FLAGS', '')!r}", flush=True)
    nets = net_files()
    res = dict(binary=BIN)
    ok = True

    def sel(cases):
        return [c for c in cases if not only or any(s in c["label"] for s in only)]

    cases = sel(case_list(nets)) if "cases" not in skip else []
    ups = sel(upstream_list(nets)) if "upstream" not in skip else []
    poss = sel(pos_list(nets)) if "pos" not in skip else []
    leblanc = sel([leblanc_case()]) if "pos" not in skip else []
    tests = sorted({(c["test"], c["N"], tuple(sorted(T.parse_keys(c["phys"])[1].items())))
                    for c in cases + ups + poss + leblanc})
    init_rows = initial_data([(t, N, dict(over)) for t, N, over in tests] + [
        ("wave", 64, dict(k=3.0, amp=0.1)), ("wave", 32, dict(k=15.0, amp=1e-6, var="u", M=2.0)),
        ("wave", 32, dict(k=7.0, amp=-1e-7, var="p", M=0.01))])
    res["initial_data"] = init_rows
    ok &= all(r["passed"] for r in init_rows)
    if cases:
        res["cases"] = run_cases(cases, "2. cases with the host fix", args.workers)
        ok &= all(r["passed"] for r in res["cases"])
    if ups:
        res["upstream"] = run_cases(ups, "3. upstream path (no host fix)", args.workers)
        ok &= all(r["passed"] for r in res["upstream"])
    if poss:
        res["positivity"] = run_cases(poss, "7. pressure positivity (SPEC section 11): round-2 host (host fix + pos=1 "
                                            "prelax=1) and, on the lw cases, the paper's method alone (prelax=0)",
                                      args.workers)
        ok &= all(r["passed"] for r in res["positivity"])
    if leblanc:
        res["leblanc"] = leblanc_check(args.workers)
        ok &= res["leblanc"]["passed"]
    if "fourier" not in skip:
        res["fourier"] = fourier_test(args.workers)
        ok &= res["fourier"]["passed"]
    if "matrix" not in skip:
        res["matrix"] = matrix_test()
        ok &= res["matrix"]["passed"]
    if "grad" not in skip:
        res["gradient"] = gradient_check()
        ok &= res["gradient"]["passed"]
    if "bench" not in skip:
        print("\n== 6. benchmark: training rollout, dose net (8-32-32-2), host fix, FCT on, 200 steps ==")
        res["benchmark"] = benchmark()
        ok &= res["benchmark"]["passed"]
    res["passed"] = bool(ok)
    res["time"] = time.time() - t_start
    with open(args.json, "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"\n{'ALL PASS' if ok else 'SOME CHECKS FAILED'} ({res['time']:.0f} s; numbers in {args.json})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
