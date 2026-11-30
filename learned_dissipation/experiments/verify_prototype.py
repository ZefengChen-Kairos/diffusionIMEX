"""Regression checks for the 1D learned-dissipation-operator prototype.

    python learned_dissipation/experiments/verify_prototype.py      # about 3.5 min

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


def cpp_matrix(nu, M, a, s2, picard, ce, p2cap=1, N=32, k=15, amps=(1e-6, 1e-7), tag="m", binary=None):
    """One-step Fourier matrix of (rho, q, E) of main_ldo1d at mode k: test 'wave' with the wave in rho, u or p (+-amp,
    central differences, extrapolated linearly to amplitude 0 from two amplitudes: max(|u_L|, |u_R|) makes the
    response to a velocity wave non-smooth at O(amp)), one step of dt = nu dx (cfl=1, T = nu dx, startup=0, Mach guard
    off), dose const (a, s2), FCT off; converted to conserved inputs with d(rho, q, E)/d(rho, u, p) of the base state."""
    dx = 1.0 / N
    keys = ["dose=const", f"a={a!r}", f"s2={s2!r}", "fct=0", "startup=0", "mguard=0", f"picard={picard}", f"ce={ce}",
            f"p2cap={p2cap}", "cfl=1", f"T={nu * dx!r}", f"k={k}", f"M={M!r}", "gtol=1e-13", f"grestart={N + 8}",
            "gmaxit=4000"] + (["jacobi=1", "warm=1"] if ce else [])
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
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
