"""Regression checks for the 1D learned-dissipation-operator prototype.

    python learned_dissipation/experiments/verify_prototype.py      # about 11 min (check 9: about 2.5 min)

1. The LDO path with the host dose (no host fix) is bit-identical to the upstream host; so is it with the new keys
   s2=0 and dump= (no dispersion term; writing the dump changes nothing).
2. Every face's effective level stays inside the exact band [nu^2, 1] (round-off tolerance), and the effective pair
   (mu_eff, s2_eff) inside the exact joint admissible set (bands1::band_1d, header slot 19 viol_joint < 1e-14).
3. After FCT limiting, every cell's density stays inside its local bounds (round-off tolerance).
4. With the host fix (conservative energy, preconditioned warm-started GMRES, 3 Picard iterations), mass, momentum and energy
   are conserved to round-off on periodic problems, for every dose.
5. Upstream default of 2 lagged Picard iterations: at nu = 0.9, M = 1 the Lax-Friedrichs end of the band (mu = 1) is
   unstable in the coupled step (bands/FIRST_ORDER.md). Noise on a uniform M = 1 flow grows without the cap
   mu <= mu_cap_picard2_1d(nu) and decays with it (and with 3 Picard iterations).
6. Learned dose, round 1 (learned/SPEC.md, section 8):
   a. the doses without dispersion reproduce the stored experiments/results/suite_1d.json exactly (L1 of LW-FCT,
      EV-FCT and host+fix on Sod, Toro 3 and RP0, taken from the runs of checks 2-4);
   b. checks 2-4 for the dispersion channel and the network dose: constant s2 = +0.5 and -1.5 with dose=lw and with
      dose=const a=0.3, and dose=net with two random networks (learned/netio.py init_random, seeds 1 and 2, weights
      written to build/), on Sod, Toro 3 and RP0 (band, joint set, FCT bounds) and on the periodic smooth, colliding
      and blast tests (also conservation);
   c. the per-face dump of the last step (dump=): the features of an initial state (a single step of length 1e-7)
      agree with an independent numpy implementation of SPEC section 2; the dumped (a, s2) of the network dose agree
      with netio.forward and the output mapping of SPEC section 4 (also with the 2-Picard s2 range [-2, 0]); the
      constant s2 is the clamp of SPEC section 4; s2_eff = alpha s2 and alpha in [0, 1]; the level is recorded clamped;
   d. the features are mirror symmetric at stagnation (a stationary wave: face f against face N - f).
7. Coupled-step stability (SPEC section 4.1): the linearised one-step model (coupled_matrix) at the product-set corners
   inside the validated domain of every configuration with one (spectral radius <= 1 + 1e-9); the C++ one-step Fourier
   matrix (cpp_matrix: test wave with var=rho|u|p, M=) against the model and its spectral radius on the guard curve;
   outside the domain the C++ is unstable (so the domain is needed); rptwoshocks N=200 at cfl 0.9 with the host fix is
   stable with the Mach guard and unstable without it; the refused configurations exit with status 2.
8. Pressure positivity, round 2 (learned/SPEC.md, section 11; round-2 host run_suite.FIX2 = FIX + pos=1 prelax=1, the
   paper's method alone run_suite.FIX2_PAPER = FIX + pos=1):
   a. pos=0 and FIX2 write identical output files wherever the FIX2 run floors and relaxes nothing (pos_floored_solve =
      pos_floored_final = pos_relax_cells = 0; the relaxation can remove a negative internal energy before any cell
      counts as floored): host fix, LW-FCT, LW-FCT with s2 = 0.75 and dose=net (random network, seed 1) on the 10
      Riemann problems of run_suite.RIEMANN (N = 400) and smooth (N = 100, cfl 0.4); the runs that floor are listed
      (no p-floor clips, converged Newton solves, finite state);
   b. positivity cases (LW-FCT, S2MAX = LW-FCT with s2 = 0.75, net; N = 400): rptwoshocks at cfl 0.25 and 0.1, dblrare,
      rp with rho = 1, p = 0.4, u = -+3 (T = 0.15), periodic rp with rho = 1, p = 0.1, u = +-2 (T = 0.5): no p-floor clips
      (slot 15), no non-converged Newton solve, finite state, viol_joint < 1e-14, FCT bounds < 1e-12, on the periodic
      rp mass, momentum and energy conserved to 1e-13 relative (and pos=0 there: its clips create energy); the Theorem 1
      bounds pos_min_p >= theta p_eps (1 - 1e-12) and pos_margin >= -1e-12 p_eps on converged solves (gtol 1e-14,
      grestart N+8: they hold up to the linear-solve error divided by the slope M, so the run at the default gtol 1e-10
      is reported, not checked); the number of floored cells, Newton iterations (mean, max) and L1(rho) against the
      exact solution for pos=0 and pos=1; the same checks for the paper's method alone (FIX2_PAPER, default gtol);
   c. the refused configurations (pos=1 with ce=0 or closure=mk, prelax=1 without pos=1, p_eps not finite or <= 0,
      theta outside (0, 1), M0 not finite or <= 1/(gamma - 1), pnewton < 1, an unknown key, a key of test rp on another
      test) exit with status 2;
   d. the floor relaxation (FIX2) on the cases that fail without it: rp rho = 1, p = 0.4, u = -+3 at cfl 0.1 with
      S2MAX (N = 200, T = 0.11; NaN with FIX2_PAPER) completes with a finite state and max|u| <= 6 over the whole run
      (every state of a trace= file; round 1 reaches 66 at t = 0.014 and ends at 3); the periodic rp
      rho = 1, p = 0.1, u = +-5 at cfl 0.1 with LW-FCT (N = 200, T = 0.2) completes and conserves mass, momentum and
      energy to 1e-13; the LeBlanc tube (rho 1 | 1e-3, p 0.04 | 4e-11, x0 = 0.25, T = 0.9; N = 400, cfl 0.9, host dose)
      has L1(rho) <= 6e-3 against the exact solution (pos=0 and FIX2_PAPER reported); relaxed cells > 0 in each.
9. Output mapping on the exact joint set, round 2 (learned/SPEC.md, section 12; C++ only, round-2 host run_suite.FIX2):
   a. map2=1 with the random networks of 6b (seeds 1 and 2), and dose=lw s2f=c for c in {0.85, 1, 1.25, 1.45, 3}, on the
      cases of run_suite (the 10 Riemann problems at N = 400, smooth at N = 100 with cfl 0.4 and 0.95) and smooth at
      cfl = 1 (x0 within a few 1e-15 of 1 at the fastest face, where bands1::band_1d declared the band empty below the
      cap: NaN with seed 2, viol_joint = inf with s2f = 1.25, 1.45 and 3; ldo1d::band_capped is not empty): viol_joint <
      1e-14, band [nu^2, 1] < 1e-14, FCT bounds < 1e-12, finite state, no face outside the validated domain; s2f=3 is
      clamped to the cap 1.45 (1 - x0^2), so its output files are those of s2f=1.45 byte for byte;
   b. S2MAX (dose=lw s2=0.75) reproduced by dose=lw s2f=0.75 and by the corner network (map2=1, netio.init_lw with zero
      output weights and output biases (-1, 0)): on sod and smooth the final states agree to 1e-12 relative (max over
      rho, u, p of max |diff| / max |S2MAX|) with the same number of steps, on converged pressure solves (gtol 1e-14; at
      the default gtol the solver error lets the round-off difference grow to 3e-12 on smooth); the default-gtol
      differences on all 13 cases are reported (elsewhere FCT decisions at round-off can flip, e.g. on dblrare at the
      symmetry plane);
   c. frontier points, dose=lw s2f=c for c in {1, 1.45}, M in {0.1, 1, 5}, nu in {1, 0.9, 0.6, 0.3} x nu_limit(M) (at
      most 0.9999): the C++ pair (the dump of one step of the uniform state) has s2 = c (1 - x0^2) clamped to the cap,
      beyond the corner, and mu = mu_min(x0, s2) to 1e-9 (Psi(mu) = 0 and Psi(mu - 1e-9) > 0, with Psi of
      bands_first_order.hpp on a grid of S); the C++ one-step Fourier matrix (cpp_matrix at mode 15 of 32 and at the
      model's least damped mode) agrees with coupled_matrix at that pair (the tolerance of check 7), and the spectral
      radius is <= 1 + 1e-9 (the C++ matrices, and the model over 721 phi);
   d. the refused configurations exit with status 2 with the message of their rule, and run without the refused key:
      map2=1 with picard=2 (and ce=0, so that the ce=1/picard rule does not fire first); s2f with picard=2, with dose=net
      (map2=0 and 1), with dose=ev and with s2=; s2f = +-inf, nan and malformed values; map2 (dose=net and dose=lw) and
      s2f with closure=mk; map2 with dose=lw and dose=host (map2 is the network dose's mapping).
10. FCT bounds relaxed at smooth extrema, round 3 (learned/SPEC.md, section 13; fctrelax=0.25, sigma 1/2, round-2
   host): on the suite cases of check 9 (10 Riemann problems N = 400, smooth N = 100 at cfl 0.4, 0.95 and 1) and the
   periodic smooth, colliding and blast tests, with LW-FCT, S2MAX and a random map2 network: the relaxed FCT bounds
   (header slot 16), the band and the joint set, the validated domain, finite states, and conservation on the
   periodic tests; the relaxation changes the result on smooth at cfl 0.4 (LW-FCT and S2MAX: final density more than
   1e-6 from the plain run's) and gains there (S2MAX, cfl 0.4: L1 at most 0.95 of the plain bounds' run); fctrelax=0 writes the same output file as no key; with kappa = 1e-300 (cells selected, no
   bound moved) the output file is the plain run's bit for bit (sod, lax, smooth, blast; each dose); the refused
   configurations exit with status 2.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_suite as S   # noqa: E402
sys.path.insert(0, os.path.join(S.ROOT, "learned"))
import netio            # noqa: E402

FIX = ["ce=1", "jacobi=1", "warm=1", "picard=3"]
G, RHO_MIN, P_MIN, SMALL = 1.4, 1e-12, 1e-12, 1e-14   # imex1.hpp constants
NREC = 15                                              # dump record: f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu


def spec_features(rho, q, E, eps, lam, periodic):
    """Face features x0..x7 and nu of learned/SPEC.md sections 1-2, from the stored conserved values (numpy)."""
    N = len(rho)
    rc = np.maximum(rho, RHO_MIN)
    uc = q / rc
    pc = np.maximum((G - 1.0) * (E - eps * 0.5 * q * q / rc), P_MIN)
    f = np.arange(N + 1)

    def at(v, k):   # stencil cell c_k = f-2+k through the boundary condition
        i = f - 2 + k
        return v[i % N] if periodic else v[np.clip(i, 0, N - 1)]
    r0, r1, r2, r3 = (at(rc, k) for k in range(4))
    p0, p1, p2, p3 = (at(pc, k) for k in range(4))
    u1, u2 = at(uc, 1), at(uc, 2)
    nu = lam * np.maximum(np.maximum(np.abs(u1), np.abs(u2)), SMALL)
    x = np.empty((N + 1, 8))
    x[:, 0] = np.minimum(nu, 1.0)
    x[:, 1] = np.clip(lam * (u2 - u1), -1.0, 1.0)
    x[:, 2] = np.abs(r2 - r1) / (r2 + r1)
    x[:, 3] = np.abs(p2 - p1) / (p2 + p1)
    r = 0.5 * (u1 + u2) / np.maximum(np.maximum(np.abs(u1), np.abs(u2)), SMALL)
    wu, wd = 0.5 + 0.5 * r, 0.5 - 0.5 * r

    def phi(a, b, ref):
        return 2 * a * b / (a ** 2 + b ** 2 + (1e-6 * ref) ** 2)
    for j, (v0, v1, v2, v3) in ((4, (r0, r1, r2, r3)), (6, (p0, p1, p2, p3))):
        DL, DC, DR, ref = v1 - v0, v2 - v1, v3 - v2, 0.5 * (v1 + v2)
        sl, sr = phi(DL, DC, ref), phi(DR, DC, ref)
        x[:, j] = wu * sl + wd * sr
        x[:, j + 1] = wu * sr + wd * sl
    return x, nu


# ------------------------------------------------------------------------------------------------------------------
# coupled-step stability (learned/SPEC.md, section 4.1)
# ------------------------------------------------------------------------------------------------------------------
DOMAINS = {   # (picard, ce, p2cap): (nu_a, M_a, M_b, nu_b) of ldo1d::stability_domain
    (3, 1, 1): (1.0, 1.5, 2.0, 0.7), (3, 0, 1): (1.0, 2.0, 3.0, 0.8), (2, 0, 1): (0.99, 1.0, 1.0, 0.45)}


def nu_limit(D, M):
    nu_a, M_a, M_b, nu_b = D
    if M <= M_a:
        return nu_a
    if M < M_b:
        return nu_a + (nu_b - nu_a) * ((M - M_a) / (M_b - M_a))
    return nu_b


def coupled_matrix(phis, nu, M, mu, s2, picard, ce):
    """Linearised one-step matrix of ldo1d::step in (rho, q, E) (DK closure, constant dose, FCT off) about
    rho0 = u0 = p0 = 1, eps = gamma M^2, dt = nu dx, vectorised over the wave numbers phis; written from ldo1d.hpp:
    explicit Rusanov advective step with diffusion number mu and the dispersion term -(1/6) s2 B2 on
    g = (q, q^2/rho, eps q^3/(2 rho^2)), then `picard` lagged Picard iterations (h, k from the previous iterate,
    p^(0) = pres(U^n)) and the reassembly (ce=0) or the conservative energy update with the last h (ce=1)."""
    phis = np.atleast_1d(np.asarray(phis, dtype=float))
    eps, lam, h0, gm1 = G * M * M, nu, G / (G - 1.0), G - 1.0
    s, S = np.sin(phis), np.sin(0.5 * phis) ** 2
    J = np.array([[0, 1, 0], [-1, 2, 0], [-eps, 1.5 * eps, 0]], dtype=complex)
    Mex = (1 - 2 * mu * S)[:, None, None] * np.eye(3)[None] - (1j * lam * s * (1 + (2 / 3) * s2 * S))[:, None, None] * J[None]
    lhs, ils = 1 / gm1 + lam ** 2 * s ** 2 * h0 / eps, 1j * lam * s
    out = np.zeros((len(phis), 3, 3), dtype=complex)
    for j in range(3):
        U = np.eye(3)[j].astype(complex)
        p = gm1 * (U[2] - eps * (U[1] - 0.5 * U[0])) * np.ones(len(phis), dtype=complex)
        Us = Mex @ U
        rs, qs, Es = Us[:, 0], Us[:, 1], Us[:, 2]
        qp, hl = qs, None
        for _ in range(picard):
            hl = h0 * (p - rs)
            p = (Es - eps * (qp - 0.5 * rs) - ils * (h0 * qs + hl)) / lhs
            qp = qs - ils / eps * p
        En = Es - ils * (h0 * qp + hl) if ce else p / gm1 + eps * (qp - 0.5 * rs)
        out[:, 0, j], out[:, 1, j], out[:, 2, j] = rs, qp, En
    return out


def cpp_matrix(nu, M, a, s2, picard, ce, p2cap=1, N=32, k=15, amps=(1e-6, 1e-7), tag="m", binary=None, dose=None):
    """One-step Fourier matrix of (rho, q, E) of main_ldo1d at mode k: test 'wave' with the wave in rho, u or p (+-amp,
    central differences, extrapolated linearly to amplitude 0 from two amplitudes: max(|u_L|, |u_R|) makes the
    response to a velocity wave non-smooth at O(amp)), one step of dt = nu dx (cfl=1, T = nu dx, startup=0, Mach guard
    off), dose const (a, s2), FCT off; converted to conserved inputs with d(rho, q, E)/d(rho, u, p) of the base state.
    dose: keys that replace the constant dose (a, s2 then unused), e.g. ["dose=lw", "s2f=1.0", "pos=1", "prelax=1"]."""
    dx = 1.0 / N
    keys = (dose if dose is not None else ["dose=const", f"a={a!r}", f"s2={s2!r}"]) + [
        "fct=0", "startup=0", "mguard=0", f"picard={picard}", f"ce={ce}", f"p2cap={p2cap}", "cfl=1", f"T={nu * dx!r}",
        f"k={k}", f"M={M!r}", "gtol=1e-13", f"grestart={N + 8}", "gmaxit=4000"] + (["jacobi=1", "warm=1"] if ce else [])
    tr = os.path.join(S.RUNS, f"{tag}.trace")
    out = os.path.join(S.RUNS, f"{tag}.bin")
    Bs = []
    for amp in amps:
        B = np.zeros((3, 3), dtype=complex)
        for j, var in enumerate(("rho", "u", "p")):
            fin, init = [], []
            for sgn in (1.0, -1.0):
                subprocess.run([binary or S.BIN, "wave", str(N), "ldo", *keys, f"var={var}", f"amp={sgn * amp!r}",
                                f"trace={tr}", f"out={out}"], check=True, capture_output=True)
                R = np.fromfile(tr).reshape(-1, 3 + 4 * N)
                assert len(R) == 2, "one step expected"
                R0, R1 = R[0, 3:].reshape(4, N), R[1, 3:].reshape(4, N)
                init.append((R0[0], R0[1] / R0[0], R0[3])[j])     # the perturbed primitive variable (rho, u, p)
                fin.append(R1[:3])                                # rho, q, E after the step
            dU, d_in = 0.5 * (fin[0] - fin[1]), 0.5 * (init[0] - init[1])
            B[:, j] = np.fft.fft(dU, axis=1)[:, k] / np.fft.fft(d_in)[k]
        Bs.append(B)
    a1, a2 = amps
    B = Bs[1] - a2 * (Bs[0] - Bs[1]) / (a1 - a2)
    eps = G * M * M
    Jp = np.array([[1, 0, 0], [1, 1, 0], [0.5 * eps, eps, 1 / (G - 1.0)]])
    return B @ np.linalg.inv(Jp)


def matrix_tol(M):
    """Attainable agreement of a measured one-step matrix with the model (relative to max(1, |G|)): about 1e-8 for
    M >= 0.1; at M = 0.01 the round-off of the low-Mach pressure coupling limits it to about 1.4e-5."""
    return 1e-6 if M >= 0.1 else 5e-5


def model_point(nu, a, s2, picard, p2cap=1):
    """(mu, s2) of the constant dose (a, s2) at face Courant number nu (s_of_level and the s2 clamp of SPEC section 4)."""
    cap2 = p2cap and picard == 2
    mu_hi = (1.0 if nu <= 0.77 else 0.994) if cap2 else 1.0
    a = min(1.0, max(-1.0, a))
    mu = nu if a == 0 else (nu + a * max(0.0, mu_hi - nu) if a > 0 else nu + a * (nu - nu * nu))
    lo, hi = (-2.0, 0.0) if cap2 else (-3.0, 0.75 * (1.0 - min(nu, 1.0) ** 2))
    return mu, min(hi, max(lo, s2))


def spec_mapping(x, layers, picard2_cap):
    """(a, s2) of SPEC section 4 from the features x (numpy forward pass of learned/netio.py)."""
    z = netio.forward(x, layers)
    a, t = np.tanh(z[:, 0]), np.tanh(z[:, 1])
    lo, hi = (-2.0, np.zeros(len(x))) if picard2_cap else (-3.0, 0.75 * (1.0 - x[:, 0] * x[:, 0]))
    return a, np.where(t >= 0, t * hi, -t * lo)


def run_dump(test, N, opts, tag):
    fn = os.path.join(S.RUNS, f"{test}_N{N}_{tag}.dump")
    d = S.run(test, N, "ldo", opts + [f"dump={fn}"], tag)
    d["dump"] = np.fromfile(fn).reshape(-1, NREC)
    return d


# ------------------------------------------------------------------------------------------------------------------
# pressure positivity (learned/SPEC.md, section 11)
# ------------------------------------------------------------------------------------------------------------------
P_EPS, THETA = 1e-7, 0.9                               # defaults of ldo1d::Params (peps=, ptheta=)
CONVERGED = ["gtol=1e-14", "gmaxit=100000"]           # with grestart=N+8: converged pressure solves (as the golden test)
POS_CASES = (   # label, test, keys, exact Riemann data (left, right, x0, T) or None (periodic: the waves interact)
    ("rptwoshocks cfl 0.25", "rptwoshocks", ["cfl=0.25"], ((1.0, 2.0, 0.1), (1.0, -2.0, 0.1), 0.5, 0.8)),
    ("rptwoshocks cfl 0.1", "rptwoshocks", ["cfl=0.1"], ((1.0, 2.0, 0.1), (1.0, -2.0, 0.1), 0.5, 0.8)),
    ("dblrare", "dblrare", [], ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.5, 0.15)),
    ("rp u=-+3 p=0.4", "rp", ["rL=1", "rR=1", "pL=0.4", "pR=0.4", "uL=-3", "uR=3", "T=0.15"],
     ((1.0, -3.0, 0.4), (1.0, 3.0, 0.4), 0.5, 0.15)),
    ("rp periodic u=+-2 p=0.1", "rp", ["bc=periodic", "rL=1", "rR=1", "pL=0.1", "pR=0.1", "uL=2", "uR=-2", "T=0.5"], None),
)


def run_pos(test, N, opts, tag, relax=False):
    """main_ldo1d, method ldo: output file (bytes, header, rho, u, p), the 'positivity:' line (dict; None if absent) and
    the number of faces outside the validated stability domain (the 'stability domain:' line; None if not validated);
    with relax=True also the 'fct relaxation:' line (SPEC section 13; dict, None if absent)."""
    out = os.path.join(S.RUNS, f"{tag}.bin")
    r = subprocess.run([S.BIN, test, str(N), "ldo", *opts, f"out={out}"], capture_output=True, text=True, check=True)
    with open(out, "rb") as f:
        data = f.read()
    raw = np.frombuffer(data, dtype=np.float64)
    n = int(raw[0])
    pos, outside, rel = None, None, None
    for ln in r.stdout.splitlines():
        if ln.startswith("positivity:"):
            pos = {k: float(v) for k, v in (t.split("=") for t in ln.split()[1:])}
        if ln.startswith("stability domain:") and "faces outside " in ln:
            outside = int(ln.split("faces outside ")[1].split(",")[0])
        if ln.startswith("fct relaxation:"):
            rel = {k: float(v) for k, v in (t.split("=") for t in ln.split()[2:])}
    d = dict(bytes=data, h=raw[:20], rho=raw[20:20 + n], state=raw[20:], steps=int(raw[4]), pos=pos, outside=outside)
    if relax:
        d["relax"] = rel
    return d


def pos_summary(d):
    """Floored cells and Newton iterations (mean per solve, max) of a pos=1 run (picard = 3 solves per step)."""
    ps = d["pos"]
    return (f"floored {int(ps['pos_floored_solve'])}/{int(ps['pos_floored_final'])} (solves/final), Newton "
            f"{ps['pos_newton'] / max(3 * d['steps'], 1):.3f}/{int(ps['pos_newton_max'])} (mean/max)")


# ------------------------------------------------------------------------------------------------------------------
# output mapping on the exact joint set (learned/SPEC.md, section 12)
# ------------------------------------------------------------------------------------------------------------------
S2_CAP = 1.45   # ldo1d::kS2CapFactor: the round-2 s2 range is [-3, 1.45 (1 - x0^2)]
CASES9 = ([(c[0], 400, []) for c in S.RIEMANN.values()]           # the cases of run_suite: 10 Riemann problems, smooth
          + [("smooth", 100, ["cfl=0.4"]), ("smooth", 100, ["cfl=0.95"]),
             ("smooth", 100, ["cfl=1"])])   # x0 within a few 1e-15 of 1 at the fastest face: band_capped, not band_1d


def corner_net():
    """netio.init_lw with output biases (-1, 0) and zero output weights: z = (-1, 0) at every face, so under map2 a = -1,
    s2 = s2_c = 0.75 (1 - x0^2) and mu = x0^2: S2MAX (dose=lw s2=0.75) up to the rounding of mu / lam (SPEC section 12)."""
    layers = netio.init_lw(out_bias=(-1.0, 0.0))
    layers[-1] = (np.zeros_like(layers[-1][0]), layers[-1][1])
    return layers


def psi_grid(mu, nu, s2, n=200001):
    """Psi(mu; nu, s2) = max over S in [0, 1] of Phi(S) = S mu^2 - mu + nu^2 (1 - S)(1 + (2/3) s2 S)^2 on a uniform grid
    of S (bands_first_order.hpp: |G|^2 - 1 = 4 S Phi(S) for the explicit amplification factor, stable iff Psi <= 0;
    Psi is convex in mu, so the admissible mu form the band [mu_min, mu_max]). The grid misses the maximum by < 1e-11."""
    S = np.linspace(0.0, 1.0, n)
    return float(np.max(S * mu * mu - mu + nu * nu * (1.0 - S) * (1.0 + (2.0 / 3.0) * s2 * S) ** 2))


def frontier_point(nu, M, c, N=32):
    """(x0, s2, mu) of dose=lw s2f=c on the round-2 host at the face Courant number nu: the pair the C++ computes with
    ldo1d::band_capped, read from the dump of one step of the uniform state (test wave with amp=0, the keys of cpp_matrix;
    every face alike)."""
    fn = os.path.join(S.RUNS, "v9_front.dump")
    subprocess.run([S.BIN, "wave", str(N), "ldo", "dose=lw", f"s2f={c!r}", *S.FIX2, "fct=0", "startup=0", "mguard=0",
                    "cfl=1", f"T={nu * (1.0 / N)!r}", f"M={M!r}", "amp=0", f"dump={fn}",
                    f"out={os.path.join(S.RUNS, 'v9_front.bin')}"], check=True, capture_output=True)
    D = np.fromfile(fn).reshape(-1, NREC)
    assert len(D) == N + 1 and all(np.ptp(D[:, j]) == 0.0 for j in (1, 10, 11, 12)), "uniform faces expected"
    return D[0, 1], D[0, 10], D[0, 12]


def check_map2(check, nets):
    """Check 9 (learned/SPEC.md, section 12) on the round-2 host S.FIX2; nets: the random networks of check 6."""
    # 9a. joint set, band and FCT bounds, validated domain: map2 with random networks, dose=lw s2f=c, the suite cases
    corner = os.path.join(S.BUILD, "net_corner_map2.txt")
    netio.save(corner, corner_net())
    configs = ([(f"map2=1 dose=net {os.path.basename(fn)}", ["dose=net", f"weights={fn}", "map2=1"]) for fn in nets]
               + [(f"dose=lw s2f={c}", ["dose=lw", f"s2f={c}"]) for c in (0.85, 1.0, 1.25, 1.45, 3.0)])
    names = [" ".join([test] + extra) for test, _, extra in CASES9]
    cap_bytes = {}
    for label, dose in configs:
        rows = []   # viol_joint, band violation, FCT violation, faces outside, finite, mean s2_eff, same as s2f=1.45
        for name, (test, N, extra) in zip(names, CASES9):
            d = run_pos(test, N, dose + S.FIX2 + extra, "v9_a")
            h = d["h"]
            if label == "dose=lw s2f=1.45":
                cap_bytes[name] = d["bytes"]
            rows.append((h[19], max(h[12], h[13]), h[16], d["outside"],
                         bool(np.all(np.isfinite(d["state"])) and np.all(np.isfinite(h))), h[18],
                         d["bytes"] == cap_bytes.get(name)))
        vj, vb, vf, s2m = (np.array([r[j] for r in rows], dtype=float) for j in (0, 1, 2, 5))
        outside = [r[3] for r in rows]
        good = (bool(np.all(vj < 1e-14) and np.all(vb < 1e-14) and np.all(vf < 1e-12))
                and all(o == 0 for o in outside) and all(r[4] for r in rows))
        info = (f"{len(rows)} cases: max viol_joint {vj.max():.1e} ({names[int(np.argmax(vj))]}), band {vb.max():.1e}, "
                f"FCT {vf.max():.1e} ({names[int(np.argmax(vf))]}), faces outside {sum(o or 0 for o in outside)}"
                f"{'' if all(o is not None for o in outside) else ' (domain not reported)'}, "
                f"{'finite' if all(r[4] for r in rows) else 'NON-FINITE'}, mean s2_eff {s2m.min():+.3f} .. {s2m.max():+.3f}")
        if label == "dose=lw s2f=3.0":   # clamped to the cap 1.45 (1 - x0^2): the runs of s2f=1.45, bit for bit
            same = all(r[6] for r in rows)
            good &= same
            info += f"; output files {'identical' if same else 'NOT identical'} to s2f=1.45 (the cap)"
        check(f"map2/s2f joint set, FCT bounds, domain (FIX2): {label}", good, info)
    # 9b. S2MAX reproduced: dose=lw s2f=0.75 and the corner network under map2 against dose=lw s2=0.75 (their mu differ
    # from S2MAX's at round-off). At the default gtol the pressure solves are accurate to the GMRES tolerance only, and
    # their error responds to round-off differences of the input at that level, so the difference grows (smooth cfl 0.4:
    # from one ulp at the first step with s2 to 3.3e-12 at T; 6e-14 with gtol 1e-14). So sod and smooth are checked on
    # converged solves (gtol 1e-14, as check 8b), and the default-gtol differences are reported for every case.
    def s2max_diff(test, N, keys, tag):
        """(max over rho, u, p of max |diff| / max |S2MAX|, steps - S2MAX steps) for s2f=0.75 and the corner network."""
        ref = run_pos(test, N, ["dose=lw", "s2=0.75"] + keys, f"{tag}_s2max")
        out = []
        for dose in (["dose=lw", "s2f=0.75"], ["dose=net", f"weights={corner}", "map2=1"]):
            d = run_pos(test, N, dose + keys, tag)
            A, B = d["state"].reshape(3, -1), ref["state"].reshape(3, -1)
            out.append((float(np.max([np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300) for a, b in zip(A, B)])),
                        d["steps"] - ref["steps"]))
        return out

    def fmt(n, rel):
        (r1, s1), (r2, s2_) = rel[n]
        return f"{n} {r1:.1e} / {r2:.1e}" + ("" if s1 == s2_ == 0 else f" (steps {s1:+d} / {s2_:+d})")
    rel = {n: s2max_diff(test, N, S.FIX2 + extra, "v9_b") for n, (test, N, extra) in zip(names, CASES9)}
    strict = [(n, case) for n, case in zip(names, CASES9) if case[0] in ("sod", "smooth")]   # no chaotic FCT flips there
    relc = {n: s2max_diff(test, N, S.FIX2 + extra + CONVERGED + [f"grestart={N + 8}"], "v9_bc")
            for n, (test, N, extra) in strict}
    check("S2MAX reproduced by s2f=0.75 and the map2 corner network: sod, smooth (converged solves)",
          all(r <= 1e-12 and ds == 0 for n in relc for r, ds in relc[n]),
          "max over rho, u, p of max |state - S2MAX| / max |S2MAX| (s2f=0.75 / corner network), gtol 1e-14: "
          + "; ".join(fmt(n, relc) for n in relc) + " (tolerance 1e-12, same steps)")
    print("      S2MAX vs s2f=0.75 / corner network, default gtol (FCT decisions at round-off can flip, except on sod and "
          "smooth): " + "; ".join(fmt(n, rel) for n in names))
    # 9c. frontier points: the C++ pair (mu_min, s2), the C++ one-step Fourier matrix against the model, spectral radii
    D3 = DOMAINS[(3, 1, 1)]
    phis = np.linspace(1e-3, np.pi, 721)
    N32 = 32
    psi_at, psi_below, s2_exact, worst_mat, worst_cpp, worst_mod, nmat, modes = 0.0, np.inf, True, 0.0, -1.0, -1.0, 0, set()
    for c in (1.0, 1.45):
        for M in (0.1, 1.0, 5.0):
            for frac in (1.0, 0.9, 0.6, 0.3):
                nu = min(frac * nu_limit(D3, M), 0.9999)   # (a velocity wave needs nu (1 + amp) < 1 for one step)
                x0, s2, mu = frontier_point(nu, M, c, N=N32)
                n = 1.0 - x0 * x0
                s2_exact &= bool(s2 == min(S2_CAP * n, max(-3.0, c * n)) and s2 > 0.75 * n)   # beyond the corner
                psi_at = max(psi_at, abs(psi_grid(mu, x0, s2)))        # mu admissible (Psi = 0: on the frontier) ...
                psi_below = min(psi_below, psi_grid(mu - 1e-9, x0, s2))   # ... and mu - 1e-9 not: mu = mu_min to 1e-9
                worst_mod = max(worst_mod, np.abs(np.linalg.eigvals(coupled_matrix(phis, nu, M, mu, s2, 3, 1))).max() - 1.0)
                rk = [np.abs(np.linalg.eigvals(coupled_matrix([2 * np.pi * k / N32], nu, M, mu, s2, 3, 1)[0])).max()
                      for k in range(1, N32 // 2 + 1)]
                for k in sorted({15, 1 + int(np.argmax(rk))}):   # check 7's mode and the least damped one
                    Gc = cpp_matrix(nu, M, None, None, 3, 1, 1, N=N32, k=k, tag="v9_mode",
                                    dose=["dose=lw", f"s2f={c!r}", "pos=1", "prelax=1"])
                    Gm = coupled_matrix([2 * np.pi * k / N32], nu, M, mu, s2, 3, 1)[0]
                    worst_mat = max(worst_mat, float(np.abs(Gc - Gm).max() / max(1.0, np.abs(Gm).max())) / matrix_tol(M))
                    worst_cpp = max(worst_cpp, np.abs(np.linalg.eigvals(Gc)).max() - 1.0)
                    nmat += 1
                    modes.add(k)
    check("frontier points (dose=lw s2f=1, 1.45): C++ (mu, s2) = (mu_min(x0, s2), c (1 - x0^2)) clamped",
          s2_exact and psi_at <= 1e-10 and psi_below > 0.0,
          f"24 points (M = 0.1, 1, 5; nu = 1, 0.9, 0.6, 0.3 x nu_limit(M), at most 0.9999): s2 exact, max |Psi(mu)| = "
          f"{psi_at:.1e}, min Psi(mu - 1e-9) = {psi_below:+.1e} (Psi of bands_first_order on a grid of 200001 S)")
    check("frontier points: C++ one-step matrix = linear model inside the validated domain", worst_mat <= 1.0,
          f"max |G_cpp - G_model| / max(1, |G|) / tol = {worst_mat:.2f} (tol 1e-6; {nmat} matrices, modes k = "
          f"{', '.join(str(k) for k in sorted(modes))} of 32: 15 and the least damped mode of the model)")
    check("frontier points: spectral radius <= 1 + 1e-9 (C++ matrix; model over 721 phi)",
          worst_cpp <= 1e-9 and worst_mod <= 1e-9, f"max(rho - 1): C++ {worst_cpp:.1e}, model {worst_mod:.1e}")
    # 9d. refused configurations: exit status 2 with the message of their rule; without the refused key they run
    w = f"weights={nets[0]}"
    lw2 = ["dose=lw"] + S.FIX2
    refused9 = (   # keys, the key whose removal makes the configuration valid, expected message (stderr)
        (["dose=net", w, "map2=1", "ce=0", "picard=2"], "map2=1", "map2 needs picard = 3"),
        (["dose=lw", "s2f=1", "ce=0", "picard=2"], "s2f=1", "s2f needs picard = 3"),
        (["dose=net", w, "map2=1", "s2f=1"] + S.FIX2, "s2f=1", "s2f is a constant control"),
        (["dose=net", w, "s2f=1"] + S.FIX2, "s2f=1", "s2f is a constant control"),
        (["dose=ev", "cev=1", "s2f=1"] + S.FIX2, "s2f=1", "s2f is a constant control"),
        (lw2 + ["s2f=1", "s2=0.5"], "s2=0.5", "s2f and s2 exclude each other"),
        (lw2 + ["s2f=inf"], "s2f=inf", "s2f must be finite"),
        (lw2 + ["s2f=-inf"], "s2f=-inf", "s2f must be finite"),
        (lw2 + ["s2f=nan"], "s2f=nan", "s2f must be finite"),
        (lw2 + ["s2f=0.85x"], "s2f=0.85x", "bad value s2f=0.85x"),
        (lw2 + ["s2f="], "s2f=", "bad value s2f="),
        (["dose=net", w, "map2=1", "closure=mk", "picard=3"], "closure=mk", "need the DK closure"),
        (["dose=lw", "map2=1", "closure=mk", "picard=3"], "map2=1", "map2 and s2f need the DK closure"),
        (["dose=lw", "s2f=1", "closure=mk", "picard=3"], "s2f=1", "map2 and s2f need the DK closure"),
        (lw2 + ["map2=1"], "map2=1", "map2 is the output mapping of the network dose"),
        (["dose=host", "map2=1"] + S.FIX2, "map2=1", "map2 is the output mapping of the network dose"))
    res, good = [], True
    for keys, drop, msg in refused9:
        args = [S.BIN, "sod", "50", "ldo"]
        out = f"out={os.path.join(S.RUNS, 'v9_ref.bin')}"
        r = subprocess.run(args + keys + [out], capture_output=True, text=True)
        r0 = subprocess.run(args + [k for k in keys if k != drop] + [out], capture_output=True, text=True)
        ok_ = r.returncode == 2 and msg in r.stderr and r0.returncode == 0
        good &= ok_
        shown = " ".join([k for k in keys if not k.startswith("weights=") and k not in S.FIX2]
                         + (["FIX2"] if all(k in keys for k in S.FIX2) else [k for k in keys if k in S.FIX2]))
        res.append(f"[{shown}]:{r.returncode}{'' if ok_ else ' (' + r.stderr.strip() + f'; without {drop}: {r0.returncode})'}")
    check("map2/s2f: refused configurations exit with status 2 (their rule's message; without the key they run)", good,
          " ".join(res))


RELAX = ["fctrelax=0.25"]


def run_relax(test, N, opts, tag):
    """run_pos plus the 'fct relaxation:' line (dict; None if absent)."""
    return run_pos(test, N, opts, tag, relax=True)


def check_relax(check, nets):
    """Check 10 (learned/SPEC.md, section 13) on the round-2 host S.FIX2."""
    doses = [("LW-FCT", ["dose=lw"]), ("S2MAX", ["dose=lw", "s2=0.75"]),
             (f"map2 {os.path.basename(nets[0])}", ["dose=net", f"weights={nets[0]}", "map2=1"])]
    cases = list(CASES9) + [("smooth", 200, []), ("colliding", 1000, []), ("blast", 200, [])]
    periodic = {"smooth", "colliding", "blast"}
    for label, dose in doses:
        rows, fails = [], []
        for test, N, extra in cases:
            name = " ".join([test, str(N)] + extra)
            d = run_relax(test, N, dose + S.FIX2 + extra + RELAX, "v10")
            h = d["h"]
            good = (h[16] < 1e-12 and max(h[12], h[13]) < 1e-14 and h[19] < 1e-14 and d["outside"] == 0
                    and bool(np.all(np.isfinite(d["state"]))) and d["relax"] is not None)
            if test in periodic:   # mass, momentum, energy at t = 0 and t = T (header slots 5-10)
                rel = np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)
                good &= bool(rel.max() < 1e-12)
            if test == "smooth" and "cfl=0.4" in extra and label in ("LW-FCT", "S2MAX"):
                # the relaxation reaches the limiter there (at cfl = 1 LW-FCT and S2MAX translate exactly, and there is
                # nothing to limit)
                d0 = run_pos(test, N, dose + S.FIX2 + extra, "v10_0")
                good &= float(np.max(np.abs(d["rho"] - d0["rho"]))) > 1e-6
            if not good:
                fails.append(name)
            rows.append((name, h[16], d["relax"]["relax_cells"] if d["relax"] else -1,
                         d["relax"]["relax_excess"] if d["relax"] else -1.0))
        vf = max(r[1] for r in rows)
        info = (f"{len(rows)} cases: max FCT violation {vf:.1e}, relaxed cells {sum(int(r[2]) for r in rows)} (smooth: "
                f"{sum(int(r[2]) for r in rows if r[0].startswith('smooth'))}), max excess over the plain bounds "
                f"{max(r[3] for r in rows):.1e}" + (f"; FAILED: {fails}" if fails else ""))
        check(f"FCT relaxation (FIX2 fctrelax=0.25): bounds, joint set, domain, conservation: {label}", not fails, info)
    # gain on smooth flow at cfl 0.4 (S2MAX, N = 100, 200, 400; exact solution = initial data)
    gains, good = [], True
    for N in (100, 200, 400):
        x = -1 + (np.arange(N) + 0.5) * 2 / N
        ref = 2 + np.sin(np.pi * x) ** 4
        e = [float(np.mean(np.abs(run_pos("smooth", N, ["dose=lw", "s2=0.75"] + S.FIX2 + ["cfl=0.4"] + k, "v10g")["rho"]
                                  - ref))) for k in ([], RELAX)]
        gains.append(e[1] / e[0])
        good &= e[1] <= 0.95 * e[0]
    check("FCT relaxation: S2MAX smooth cfl 0.4, L1(relaxed) / L1(plain) <= 0.95 (N = 100, 200, 400)", good,
          " ".join(f"{g:.3f}" for g in gains))
    # kappa = 1e-300: the relaxation selects cells but moves no bound (kappa |c| far below the bounds' round-off), so the
    # output file must be the plain run's bit for bit: the relaxation changes nothing but the bounds
    res, good = [], True
    for label, dose in doses:
        for test, N, extra in (("sod", 200, []), ("lax", 200, []), ("smooth", 100, ["cfl=0.4"]), ("blast", 200, [])):
            dt = run_relax(test, N, dose + S.FIX2 + extra + ["fctrelax=1e-300"], "v10t")
            d0 = run_pos(test, N, dose + S.FIX2 + extra, "v10p")
            ok_ = dt["bytes"] == d0["bytes"] and dt["relax"]["relax_cells"] > 0
            good &= ok_
            res.append(f"{label} {test}: {int(dt['relax']['relax_cells'])} cells {'same' if ok_ else 'DIFFERENT'}")
    check("FCT relaxation: kappa = 1e-300 relaxes cells and writes the plain run's output file", good, "; ".join(res))
    # fctrelax=0 is the plain run (same output file as without the key)
    same = all(run_pos(t, N, ["dose=lw", "s2=0.75"] + S.FIX2 + e + ["fctrelax=0"], "v10z")["bytes"]
               == run_pos(t, N, ["dose=lw", "s2=0.75"] + S.FIX2 + e, "v10y")["bytes"]
               for t, N, e in (("sod", 200, []), ("smooth", 100, ["cfl=0.4"])))
    check("FCT relaxation: fctrelax=0 writes the output file of the run without the key", same, "sod, smooth cfl 0.4")
    # refusals
    lw2 = ["dose=lw"] + S.FIX2
    refused = ((lw2 + ["fctrelax=-0.1"], "fctrelax=-0.1", "fct_relax must be finite and >= 0"),
               (lw2 + ["fctrelax=inf"], "fctrelax=inf", "fct_relax must be finite and >= 0"),
               (lw2 + ["fctrelax=nan"], "fctrelax=nan", "fct_relax must be finite and >= 0"),
               (lw2 + ["fctrelax=0.25x"], "fctrelax=0.25x", "bad value fctrelax=0.25x"),
               (lw2 + ["fctrelax=0.25", "fct=0"], "fct=0", "it needs fct=1"),
               (lw2 + ["fctrelax=0.25", "fctratio=1.5"], "fctratio=1.5", "fct_relax_ratio must be in [0, 1]"),
               (lw2 + ["fctrelax=0.25", "fctratio=-0.5"], "fctratio=-0.5", "fct_relax_ratio must be in [0, 1]"))
    res, good = [], True
    for keys, drop, msg in refused:
        args = [S.BIN, "sod", "50", "ldo"]
        out = f"out={os.path.join(S.RUNS, 'v10_ref.bin')}"
        r = subprocess.run(args + keys + [out], capture_output=True, text=True)
        r0 = subprocess.run(args + [k for k in keys if k != drop] + [out], capture_output=True, text=True)
        ok_ = r.returncode == 2 and msg in r.stderr and r0.returncode == 0
        good &= ok_
        note = '' if ok_ else ' (' + r.stderr.strip() + f'; without it: {r0.returncode})'
        res.append(f"[{drop}]:{r.returncode}{note}")
    check("FCT relaxation: refused configurations exit with status 2 (their rule's message; without the key they run)",
          good, " ".join(res))


def main():
    S.build()
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name:60s} {detail}")

    # 1. bit-exact host reproduction (and no change from s2=0 and dump=)
    for test, N in (("sod", 200), ("smooth", 100), ("colliding", 1000), ("blast", 200), ("rpcontact", 200)):
        a = os.path.join(S.RUNS, "v_host.bin")
        b = os.path.join(S.RUNS, "v_ldo.bin")
        subprocess.run([S.BIN, test, str(N), "host", f"out={a}"], check=True, capture_output=True)
        subprocess.run([S.BIN, test, str(N), "ldo", "dose=host", f"out={b}"], check=True, capture_output=True)
        A, B = np.fromfile(a)[20:], np.fromfile(b)[20:]
        check(f"bit-identical host: {test} N={N}", np.array_equal(A, B), f"max|diff|={np.max(np.abs(A - B)):.1e}")
        if test != "rpcontact":   # (14 s per run without the host fix)
            c = os.path.join(S.RUNS, "v_ldo_s2.bin")
            subprocess.run([S.BIN, test, str(N), "ldo", "dose=host", "s2=0", f"dump={os.path.join(S.RUNS, 'v.dump')}",
                            f"out={c}"], check=True, capture_output=True)
            C = np.fromfile(c)
            check(f"bit-identical host with s2=0 dump=: {test} N={N}", C[20:].tobytes() == A.tobytes(),
                  f"max|diff|={np.max(np.abs(C[20:] - A)):.1e}")

    # 2-3. band and FCT bounds, 4. conservation (periodic tests); 6a. stored suite values; 6b. dispersion and network
    nets = []
    for seed in (1, 2):
        fn = os.path.join(S.BUILD, f"net_random{seed}.txt")
        netio.save(fn, netio.init_random(seed=seed))
        nets.append(fn)
    doses = (["dose=host"], ["dose=lw"], ["dose=lxf"], ["dose=ev", "cev=1"], ["dose=const", "a=-0.5"], ["dose=const", "a=0.5"])
    doses_s2 = (["dose=lw", "s2=0.5"], ["dose=lw", "s2=-1.5"], ["dose=const", "a=0.3", "s2=0.5"],
                ["dose=const", "a=0.3", "s2=-1.5"]) + tuple(["dose=net", f"weights={fn}"] for fn in nets)
    stored = json.load(open(os.path.join(S.RESULTS, "suite_1d.json")))
    refs = {c["test"]: c for c in S.cases(quick=True) if c["name"] in ("Sod", "Toro3", "RP0")}
    suite_label = {tuple(opts): label for label, (meth, opts) in S.METHODS.items() if label in ("LW-FCT", "EV-FCT", "host+fix")}
    for test, N, periodic in (("sod", 400, False), ("toro3", 400, False), ("rpcontact", 400, False),
                              ("smooth", 200, True), ("colliding", 2000, True), ("blast", 400, True)):
        for dose in doses + doses_s2:
            d = S.run(test, N, "ldo", dose + FIX, "v")
            tag = f"{test} {' '.join(o if not o.startswith('weights=') else os.path.basename(o) for o in dose)}"
            check(f"band [nu^2,1]: {tag}", max(d["viol_lo"], d["viol_hi"]) < 1e-14,
                  f"viol={max(d['viol_lo'], d['viol_hi']):.1e}")
            check(f"joint (mu,s2) set: {tag}", d["viol_joint"] < 1e-14,
                  f"viol_joint={d['viol_joint']:.1e} mean_s2={d['mean_s2']:+.3f} mean_a={d['mean_a']:+.3f}")
            check(f"FCT bounds: {tag}", d["fct_viol"] < 1e-12, f"viol={d['fct_viol']:.1e}")
            if periodic:
                rel = np.abs(d["tot1"] - d["tot0"]) / np.maximum(np.abs(d["tot0"]), 1.0)
                check(f"conservation (mass, momentum, energy): {tag}", rel.max() < 1e-12,
                      f"rel drift={rel[0]:.1e} {rel[1]:.1e} {rel[2]:.1e}")
            label = suite_label.get(tuple(dose + FIX))
            if label and test in refs and N == refs[test]["N"]:
                c = refs[test]
                L1 = float(np.mean(np.abs(d["rho"] - c["ref"])))
                want = stored[c["name"]][label]["L1"]
                check(f"stored suite value reproduced: {c['name']} {label}", L1 == want, f"L1={L1!r} stored={want!r}")

    # 5. Picard-2 cap: uniform M = 1 flow with 1e-6 noise, nu = 0.9, Lax-Friedrichs dose, about 4270 steps
    def noise(opts):
        d = S.run("noise", 64, "ldo", ["dose=lxf"] + opts, "v_noise")
        return float(np.max(np.abs(d["rho"] - d["rho"].mean()))), max(d["viol_lo"], d["viol_hi"])
    amp, viol = noise([])
    check("Picard-2 cap: LxF dose, picard 2, capped: noise decays", amp < 1e-6 and viol < 1e-14,
          f"max|rho-mean|={amp:.1e} (initial ~1e-6), band viol={viol:.1e}")
    amp, _ = noise(["p2cap=0"])
    check("Picard-2 cap: LxF dose, picard 2, uncapped: noise grows", amp > 1e-5, f"max|rho-mean|={amp:.1e}")
    amp, _ = noise(["p2cap=0", "picard=3"])
    check("Picard-2 cap: LxF dose, picard 3, uncapped: noise decays", amp < 1e-6, f"max|rho-mean|={amp:.1e}")

    # 6c. dump: features of an initial state (one step of length T1, shorter than the acoustic time step)
    T1 = 1e-7
    for test, N, periodic in (("colliding", 400, True), ("blast", 100, True), ("toromod", 200, False), ("rpcontact", 100, False)):
        d0 = S.run(test, N, "ldo", ["dose=host", "T=0"], "v_f0")      # the initial state (rho, u, p), no step
        h = np.fromfile(os.path.join(S.RUNS, f"{test}_N{N}_v_f0.bin"))[:20]
        n, eps, dx = int(h[0]), h[3], (h[2] - h[1]) / int(h[0])
        r0, u0, p0 = d0["rho"], d0["u"], d0["p"]
        q0 = r0 * u0
        x, nu = spec_features(r0, q0, p0 / (G - 1.0) + 0.5 * eps * r0 * u0 * u0, eps, T1 / dx, periodic)
        D = run_dump(test, N, ["dose=host", f"T={T1}"], "v_f1")["dump"]
        err = np.max(np.abs(D[:, 1:9] - x), axis=0)
        check(f"dump features = numpy SPEC section 2: {test} N={N}",
              D.shape == (n + 1, NREC) and np.array_equal(D[:, 0], np.arange(n + 1)) and err.max() < 1e-12
              and np.max(np.abs(D[:, 14] - nu) / nu) < 1e-12,
              "max|dx_k|=" + " ".join(f"{e:.0e}" for e in err) + "; max|x_k| " + " ".join(f"{v:.1g}" for v in np.abs(x).max(0)))
    # 6c. dump: network output mapping on the last step of full runs
    for fn in nets:
        layers = netio.load(fn)
        for test, N, opts in (("smooth", 200, FIX), ("colliding", 1000, FIX), ("sod", 400, FIX), ("sod", 200, [])):
            d = run_dump(test, N, ["dose=net", f"weights={fn}"] + opts, "v_net")
            D = d["dump"]
            cap2 = "picard=3" not in opts
            a, s2 = spec_mapping(D[:, 1:9], layers, cap2)
            ea, es = np.max(np.abs(D[:, 9] - a)), np.max(np.abs(D[:, 10] - s2))
            al = D[:, 11]
            check(f"dump (a, s2) = netio.forward + mapping: {test} {os.path.basename(fn)}{'' if opts else ' picard=2'}",
                  ea < 1e-13 and es < 1e-13 and al.min() >= 0.0 and al.max() <= 1.0 and np.array_equal(D[:, 13], al * D[:, 10]),
                  f"max|da|={ea:.1e} max|ds2|={es:.1e} s2 in [{D[:, 10].min():+.2f}, {D[:, 10].max():+.2f}] "
                  f"min alpha={al.min():.2f} viol_joint={d['viol_joint']:.1e}")
    # 6c. dump: constant s2 is clamped into [-3, 0.75 (1 - x0^2)], a is the dose level
    for s2c in (0.5, -1.5, 2.0, -5.0):
        for test, N, opts, lvl in (("smooth", 200, ["dose=lw"], -1.0), ("sod", 200, ["dose=const", "a=0.3"], 0.3)):
            d = run_dump(test, N, opts + [f"s2={s2c}"] + FIX, "v_s2")
            D = d["dump"]
            want = np.minimum(0.75 * (1.0 - D[:, 1] * D[:, 1]), max(-3.0, s2c))
            check(f"dump s2 = clamp(s2={s2c}), a = {lvl}: {test}", np.array_equal(D[:, 10], want) and np.all(D[:, 9] == lvl),
                  f"s2 in [{D[:, 10].min():+.3f}, {D[:, 10].max():+.3f}] mean_s2={d['mean_s2']:+.3f} viol_joint={d['viol_joint']:.1e}")
    # 6c. dump: the level is recorded clamped (dose=const a=-3 runs as a=-1, bit for bit)
    d3, d1 = run_dump("sod", 200, ["dose=const", "a=-3"] + FIX, "v_a3"), run_dump("sod", 200, ["dose=lw"] + FIX, "v_a1")
    check("dump/mean_a record the clamped level: sod dose=const a=-3 == dose=lw",
          np.all(d3["dump"][:, 9] == -1.0) and d3["mean_a"] == d1["mean_a"] and np.array_equal(d3["rho"], d1["rho"]),
          f"dump a in [{d3['dump'][:, 9].min():+.1f}, {d3['dump'][:, 9].max():+.1f}], mean_a {d3['mean_a']:+.4f} / {d1['mean_a']:+.4f}")
    # 6d. mirror symmetry of the features (SPEC section 2) at stagnation: a stationary wave (u = 0 everywhere, so every
    # face is a stagnation point; rho = 1 + 0.5 cos(2 pi 12 x), periodic, N = 64), mirror x -> 1 - x: face f and face
    # N - f. The rule before round 1's fix (u_f >= 0 takes the c_0 side) gives |phi_L - phi_R| there.
    d = run_dump("wave", 64, ["dose=host", "T=1e-7", "u0=0", "k=12", "amp=0.5"], "v_mir")
    D = d["dump"]
    mirror = D[(len(D) - 1) - np.arange(len(D)), 1:9]
    mir = float(np.max(np.abs(D[:, 1:9] - mirror)))
    r_ = np.maximum(d["rho"], RHO_MIN)
    f_ = np.arange(65)
    v0, v1, v2, v3 = (r_[(f_ - 2 + kk) % 64] for kk in range(4))
    ph = lambda a_, b_, ref: 2 * a_ * b_ / (a_ ** 2 + b_ ** 2 + (1e-6 * ref) ** 2)
    old_rule = float(np.max(np.abs(ph(v1 - v0, v2 - v1, 0.5 * (v1 + v2)) - ph(v3 - v2, v2 - v1, 0.5 * (v1 + v2)))))
    check("features mirror symmetric at stagnation: stationary wave N=64, face f vs N-f", mir < 1e-12 and old_rule > 0.5,
          f"max |x(f) - x(N-f)| = {mir:.1e} (the u_f >= 0 rule: {old_rule:.2f}); x4 range [{D[:, 5].min():+.2f}, {D[:, 5].max():+.2f}]")

    # 7. coupled-step stability (SPEC section 4.1)
    phis = np.linspace(1e-3, np.pi, 721)
    N32, k15 = 32, 15
    worst_in, worst_cpp, worst_mat = -1.0, -1.0, 0.0
    for (pic, ce, cap), D in DOMAINS.items():
        for M in (0.01, 0.5, 1.0, 1.5, 1.75, 2.0, 3.0, 5.35, 10.0):
            for frac in (1.0, 0.6):
                nu = min(frac * nu_limit(D, M), 0.9999)   # (a velocity wave needs nu (1 + amp) < 1 for one step)
                for a in (-1.0, 0.0, 1.0):
                    for s2 in (-3.0, 0.0, 3.0):        # clamped to the s2 range: s2_lo, 0, s2_hi
                        mu, s2c = model_point(nu, a, s2, pic, cap)
                        r = np.abs(np.linalg.eigvals(coupled_matrix(phis, nu, M, mu, s2c, pic, ce))).max()
                        worst_in = max(worst_in, r - 1.0)
                        if frac == 1.0:
                            Gc = cpp_matrix(nu, M, a, s2, pic, ce, cap, N=N32, k=k15, tag="v_mode")
                            Gm = coupled_matrix([2 * np.pi * k15 / N32], nu, M, mu, s2c, pic, ce)[0]
                            err = float(np.abs(Gc - Gm).max() / max(1.0, np.abs(Gm).max()))
                            worst_mat = max(worst_mat, err / matrix_tol(M))
                            worst_cpp = max(worst_cpp, np.abs(np.linalg.eigvals(Gc)).max() - 1.0)
    check("stability: product-set corners inside the validated domains (model, 721 phi)", worst_in <= 1e-9,
          f"3 configurations x 9 Mach numbers in [0.01, 10] x nu in {{nu_limit, 0.6 nu_limit}} x 9 corners: "
          f"max(rho-1) = {worst_in:.1e}")
    check("stability: C++ one-step matrix = linear model at the corners on the guard curve", worst_mat <= 1.0,
          f"max |G_cpp - G_model| / max(1, |G|) / tol = {worst_mat:.2f} (tol 1e-6 for M >= 0.1, 5e-5 below: round-off "
          f"of the low-Mach pressure coupling; k = 15 of 32, 243 matrices)")
    check("stability: C++ spectral radius at the corners on the guard curve", worst_cpp <= 1e-9,
          f"max(rho-1) = {worst_cpp:.1e}")
    for (pic, ce, cap), nu, M, a, s2, label in (((3, 1, 1), 0.95, 2.0, 0.0, 0.0, "host fix, host dose"),
                                                ((3, 1, 1), 0.85, 5.35, 1.0, 3.0, "host fix, rptwoshocks far field"),
                                                ((3, 0, 1), 0.95, 5.0, 1.0, 3.0, "ce=0 picard=3"),
                                                ((2, 0, 1), 0.95, 1.2, 1.0, 0.0, "upstream picard=2 cap")):
        mu, s2c = model_point(nu, a, s2, pic, cap)
        rk = [np.abs(np.linalg.eigvals(coupled_matrix([2 * np.pi * k / N32], nu, M, mu, s2c, pic, ce)[0])).max()
              for k in range(1, N32 // 2 + 1)]
        kw = 1 + int(np.argmax(rk))
        Gc = cpp_matrix(nu, M, a, s2, pic, ce, cap, N=N32, k=kw, tag="v_mode")
        rc = np.abs(np.linalg.eigvals(Gc)).max()
        check(f"stability: outside the domain unstable ({label}: nu={nu}, M={M})", rc > 1.0 + 1e-4 and abs(rc - rk[kw - 1]) < 1e-6,
              f"nu_limit = {nu_limit(DOMAINS[(pic, ce, cap)], M):.3f}; spectral radius at k={kw}: C++ {rc:.6f}, model {rk[kw - 1]:.6f}")
    # Mach guard end to end: rptwoshocks (far field M = 5.35) with the host fix at cfl 0.9
    import exact_riemann
    S.ucfg.EPS = 1.0
    xr = (np.arange(200) + 0.5) / 200
    rex = exact_riemann.solve(xr, 0.8, 0.5, (1.0, 2.0, 0.1), (1.0, -2.0, 0.1))[0]
    for mg in ("1", "0"):
        args = [S.BIN, "rptwoshocks", "200", "ldo", "dose=host", *FIX, "cfl=0.9", f"mguard={mg}",
                f"out={os.path.join(S.RUNS, 'v_guard.bin')}"]
        r = subprocess.run(args, capture_output=True, text=True, check=True)
        raw = np.fromfile(os.path.join(S.RUNS, "v_guard.bin"))
        L1 = float(np.mean(np.abs(raw[20:220] - rex)))
        dom = [ln for ln in r.stdout.splitlines() if ln.startswith("stability domain")][0]
        outside = int(dom.split("faces outside ")[1].split(",")[0])
        if mg == "1":
            check("Mach guard: rptwoshocks N=200 host fix cfl 0.9 (guard on) stable", L1 < 0.1 and raw[15] == 0 and outside == 0,
                  f"L1(rho)={L1:.4f} (0.0638 at cfl 0.4) p-floor clips={int(raw[15])} faces outside={outside}")
        else:
            check("Mach guard: rptwoshocks N=200 host fix cfl 0.9 (guard off) unstable", L1 > 0.5 and outside > 0,
                  f"L1(rho)={L1:.4f} p-floor clips={int(raw[15])} faces outside={outside} viol_joint={raw[19]:.1e}")
    # refused configurations (SPEC section 4.1): exit status 2
    refused = (["ce=1", "picard=2"], ["ce=1", "picard=4"], ["picard=0"], ["closure=mk", "dose=lw", "s2=0.5"],
               ["closure=mk", "dose=net", f"weights={nets[0]}"], ["mguard=1", "picard=4"], ["mguard=1", "p2cap=0"],
               ["cfl=1.1"], ["cfl=0"])
    codes = [subprocess.run([S.BIN, "sod", "50", "ldo", *keys, f"out={os.path.join(S.RUNS, 'v_ref.bin')}"],
                            capture_output=True).returncode for keys in refused]
    check("refused configurations exit with status 2", all(c == 2 for c in codes),
          " ".join(f"[{' '.join(k for k in keys if not k.startswith('weights='))}]:{c}" for keys, c in zip(refused, codes)))

    # 8. pressure positivity, round 2 (learned/SPEC.md, section 11)
    # 8a. pos=0 and pos=1 identical wherever the pos=1 run floors nothing
    doses8 = (("host fix", ["dose=host"]), ("LW-FCT", ["dose=lw"]), ("LW-FCT+s2=0.75", ["dose=lw", "s2=0.75"]),
              ("net", ["dose=net", f"weights={nets[0]}"]))
    floored = []
    for test, N, extra in [(c[0], 400, []) for c in S.RIEMANN.values()] + [("smooth", 100, ["cfl=0.4"])]:
        same, notes = True, []
        for label, dose in doses8:
            d0 = run_pos(test, N, dose + S.FIX + extra, "v_pos0")
            d1 = run_pos(test, N, dose + S.FIX2 + extra, "v_pos1")
            if (d1["pos"]["pos_floored_solve"] == 0 and d1["pos"]["pos_floored_final"] == 0
                    and d1["pos"]["pos_relax_cells"] == 0):
                ident = d0["bytes"] == d1["bytes"]
                same &= ident
                notes.append(f"{label} {'identical' if ident else 'DIFFERENT'}")
            else:
                floored.append((test, N, label, d0, d1))
                notes.append(f"{label} floors or relaxes")
        check(f"pos=0 vs FIX2 output files where nothing floors or relaxes: {test} N={N}", same, "; ".join(notes))
    okf = all(d1["h"][15] == 0 and d1["pos"]["pos_nonconv"] == 0 and np.all(np.isfinite(d1["state"]))
              for _, _, _, _, d1 in floored)
    check("pos=1 runs of 8a that floor: no p-floor clips, converged Newton solves, finite", okf,
          "; ".join(f"{t} N={n} {lab}: {pos_summary(d1)}, steps {d1['steps']} (pos=0: {d0['steps']}, "
                    f"{int(d0['h'][15])} clips)" for t, n, lab, d0, d1 in floored) or "no run floors")
    # 8b. positivity cases with the round-2 host
    doses8b = (("LW-FCT", ["dose=lw"]), ("S2MAX", ["dose=lw", "s2=0.75"]), ("net", ["dose=net", f"weights={nets[0]}"]))
    N = 400
    xr = (np.arange(N) + 0.5) / N
    S.ucfg.EPS = 1.0
    for label, test, keys, ex in POS_CASES:
        rex = exact_riemann.solve(xr, ex[3], ex[2], ex[0], ex[1])[0] if ex else None
        periodic = "bc=periodic" in keys
        for dl, dose in doses8b:
            d1 = run_pos(test, N, keys + dose + S.FIX2, "v_pos1")                                   # default gtol
            dc = run_pos(test, N, keys + dose + S.FIX2 + CONVERGED + [f"grestart={N + 8}"], "v_pos1c")   # converged
            dp = run_pos(test, N, keys + dose + S.FIX2_PAPER, "v_pos1p")                            # paper alone
            d0 = run_pos(test, N, keys + dose + S.FIX, "v_pos0")                                    # round 1
            fails, drift = [], {}
            for d, how in ((d1, "default gtol"), (dc, "gtol 1e-14"), (dp, "prelax=0")):
                h, ps = d["h"], d["pos"]
                if h[15] != 0:
                    fails.append(f"{how}: {int(h[15])} p-floor clips")
                if ps["pos_nonconv"] != 0:
                    fails.append(f"{how}: {int(ps['pos_nonconv'])} non-converged Newton solves")
                if not (np.all(np.isfinite(d["state"])) and np.all(np.isfinite(h))):
                    fails.append(f"{how}: non-finite state")
                if not h[19] < 1e-14:
                    fails.append(f"{how}: viol_joint {h[19]:.1e}")
                if not h[16] < 1e-12:
                    fails.append(f"{how}: FCT bound violation {h[16]:.1e}")
                if periodic:
                    drift[how] = np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)
                    if not drift[how].max() < 1e-13:
                        fails.append(f"{how}: conservation drift {drift[how].max():.1e}")
            # Theorem 1 / Corollary 1 hold up to the linear-solve error divided by M: checked on converged solves
            pc, pd = dc["pos"], d1["pos"]
            rmin, rmar = pc["pos_min_p"] / (THETA * P_EPS) - 1.0, pc["pos_margin"] / P_EPS
            if not rmin >= -1e-12:
                fails.append(f"gtol 1e-14: min p / (theta p_eps) - 1 = {rmin:.1e}")
            if not rmar >= -1e-12:
                fails.append(f"gtol 1e-14: Theorem 1 margin {rmar:.1e} p_eps")
            info = (f"clips 0, nonconv 0, viol_joint {max(d1['h'][19], dc['h'][19]):.1e}, fct "
                    f"{max(d1['h'][16], dc['h'][16]):.1e}; gtol 1e-14: min p/(theta p_eps) - 1 = {rmin:+.1e}, margin "
                    f"{rmar:+.1e} p_eps (default gtol: {pd['pos_min_p'] / (THETA * P_EPS) - 1.0:+.1e}, "
                    f"{pd['pos_margin'] / P_EPS:+.1e} p_eps)")
            if periodic:
                info += "; drift (mass, momentum, energy) " + " ".join(f"{v:.1e}" for v in drift["default gtol"])
            check(f"positivity (FIX2): {label}, {dl}", not fails, "; ".join(fails) if fails else info)
            L1 = [f"{np.mean(np.abs(d['rho'] - rex)):.4e}" if rex is not None else "-" for d in (d0, dp, d1)]
            print(f"      {label}, {dl}: FIX2 {pos_summary(d1)}, relaxed cells {int(d1['pos']['pos_relax_cells'])}, "
                  f"steps {d1['steps']} (pos=0 {d0['steps']}, {int(d0['h'][15])} p-floor clips); L1(rho) vs exact: "
                  f"pos=0 {L1[0]}, prelax=0 {L1[1]}, FIX2 {L1[2]}")
            if periodic:   # round 1 on the same case: its clips create energy
                h0 = d0["h"]
                dE0 = abs(h0[10] - h0[7]) / max(abs(h0[7]), 1.0)
                check(f"pos=0 (round 1) clips break energy conservation: {label}, {dl}", h0[15] == 0 or dE0 > 1e-13,
                      f"pos=0: {int(h0[15])} p-floor clips, energy drift {dE0:.1e}; pos=1: 0 clips, energy drift "
                      f"{drift['default gtol'][2]:.1e}")
    # 8c. refused positivity configurations: exit status 2
    refused8 = (["pos=1"], ["pos=1", "ce=0", "picard=3"], ["pos=1", *S.FIX, "closure=mk"], ["prelax=1", *S.FIX],
                ["pos=1", *S.FIX, "unknownkey=1"], ["pos=1", *S.FIX, "bc=periodic"], ["pos=1", *S.FIX, "x0=0.3"]) \
        + tuple(["pos=1", *S.FIX, k] for k in ("peps=0", "peps=-1e-7", "peps=nan", "peps=inf", "ptheta=0", "ptheta=1",
                                                "ptheta=1.5", "pm0=2.5", "pm0=1", "pm0=inf", "pnewton=0"))
    codes = [subprocess.run([S.BIN, "sod", "50", "ldo", *keys, f"out={os.path.join(S.RUNS, 'v_ref.bin')}"],
                            capture_output=True).returncode for keys in refused8]
    ok_run = subprocess.run([S.BIN, "sod", "50", "ldo", *S.FIX2, f"out={os.path.join(S.RUNS, 'v_ref.bin')}"],
                            capture_output=True).returncode
    check("positivity: refused configurations exit with status 2 (FIX2 itself runs)",
          all(c == 2 for c in codes) and ok_run == 0,
          " ".join(f"[{' '.join(k for k in keys if k not in S.FIX)}]:{c}" for keys, c in zip(refused8, codes))
          + f"; FIX2: {ok_run}")
    # 8d. the floor relaxation on the cases that fail without it
    near = ["rL=1", "rR=1", "pL=0.4", "pR=0.4", "uL=-3", "uR=3", "T=0.11", "cfl=0.1", "dose=lw", "s2=0.75"]
    trc = os.path.join(S.RUNS, "v_relax.trace")
    d2 = run_pos("rp", 200, near + S.FIX2 + [f"trace={trc}"], "v_relax")
    rec = np.fromfile(trc).reshape(-1, 3 + 4 * 200)          # steps t dt | rho q E p of every state of the run
    os.remove(trc)
    u2 = np.abs(rec[:, 3 + 200:3 + 400] / np.maximum(rec[:, 3:3 + 200], 1e-12))
    dpp = run_pos("rp", 200, near + S.FIX2_PAPER, "v_relaxp")
    good = (np.all(np.isfinite(d2["state"])) and np.all(np.isfinite(d2["h"])) and u2.max() <= 6.0
            and d2["pos"]["pos_relax_cells"] > 0 and d2["h"][15] == 0)
    check("floor relaxation: near-vacuum rp u=-+3 p=0.4, cfl 0.1, S2MAX, N=200 completes", good,
          f"max|u| over the run {u2.max():.3f} ({len(rec)} states), relaxed cells {int(d2['pos']['pos_relax_cells'])}, {pos_summary(d2)}; prelax=0: "
          f"{'finite' if np.all(np.isfinite(dpp['state'])) else 'non-finite'}, steps {dpp['steps']}")
    per = ["bc=periodic", "rL=1", "rR=1", "pL=0.1", "pR=0.1", "uL=5", "uR=-5", "T=0.2", "cfl=0.1", "dose=lw"]
    d2 = run_pos("rp", 200, per + S.FIX2, "v_relax")
    h = d2["h"]
    drift = np.abs(h[8:11] - h[5:8]) / np.maximum(np.abs(h[5:8]), 1.0)
    good = (np.all(np.isfinite(d2["state"])) and drift.max() < 1e-13 and d2["pos"]["pos_relax_cells"] > 0
            and h[15] == 0)
    check("floor relaxation: periodic rp u=+-5 p=0.1, cfl 0.1, LW-FCT, N=200 completes, conservative", good,
          f"drift (mass, momentum, energy) {' '.join(f'{v:.1e}' for v in drift)}, relaxed cells "
          f"{int(d2['pos']['pos_relax_cells'])}, converted energy {d2['pos']['pos_relax_energy']:.3e}")
    lb = ["rL=1", "uL=0", "pL=0.04", "rR=1e-3", "uR=0", "pR=4e-11", "x0=0.25", "T=0.9", "cfl=0.9", "dose=host"]
    xr = (np.arange(400) + 0.5) / 400
    rex = exact_riemann.solve(xr, 0.9, 0.25, (1.0, 0.0, 0.04), (1e-3, 0.0, 4e-11))[0]
    L1 = {}
    for how, opts in (("FIX2", S.FIX2), ("prelax=0", S.FIX2_PAPER), ("pos=0", S.FIX)):
        d = run_pos("rp", 400, lb + opts, "v_relax")
        L1[how] = float(np.mean(np.abs(d["rho"] - rex)))
        if how == "FIX2":
            nrel = d["pos"]["pos_relax_cells"]
    check("floor relaxation: LeBlanc tube, N=400, cfl 0.9, host dose: L1(rho) <= 6e-3", L1["FIX2"] <= 6e-3 and nrel > 0,
          f"L1(rho): FIX2 {L1['FIX2']:.3e} (relaxed cells {int(nrel)}), prelax=0 {L1['prelax=0']:.3e}, "
          f"pos=0 {L1['pos=0']:.3e}")

    # 9. output mapping on the exact joint set, round 2 (learned/SPEC.md, section 12)
    check_map2(check, nets)
    # 10. FCT bounds relaxed at smooth extrema, round 3 (learned/SPEC.md, section 13)
    check_relax(check, nets)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
