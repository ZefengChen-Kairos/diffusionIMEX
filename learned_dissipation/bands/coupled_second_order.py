#!/usr/bin/env python3
"""Linearised COUPLED second-order all-Mach IMEX step: does the explicit admissible set stay stable?

Model (validated against the original host code, see SECOND_ORDER.md section 6):
  rescaled Euler, U = (rho, q, E), eps = gamma M^2 (rho0 = u0 = p0 = 1), nu = u0 dt/dx, lam = dt/dx.
  Explicit advective operator (Toro-Vazquez-Cendon split, Jacobian A of (q, q^2/rho, eps q^3/(2 rho^2))):
     Z(phi) = dt * symbol = -lam [adv(phi)] A - [dis(phi)] I,
     centred slopes: adv = i s (1+S) - i (s2/3) s S,  dis = 2 nu m_h S^2 + 2 mu_l S
     zero slopes   : adv = i s       - i (s2/3) s S,  dis = 2 nu m_h S   + 2 mu_l S
  Implicit pressure stage Imp(tau) (time step tau dt, collocated 2dx central differences, Picard converged):
     q' = q* - (tau lam/eps) i s p',  E' = E* - tau lam i s (h0 q' + q0 h'),  E' = p'/(g-1) + eps(u0 q' - u0^2 rho*/2),
     rho' = rho*  -> solved in closed form (no ill-conditioning as eps -> 0).
  Semi-implicit double-tableau stages (stiffly accurate):
     Q_E = U^n + dt sum_{j<m} At_mj H_j,  Q_I = U^n + dt sum_{j<m} A_mj H_j,
     U^(m) = Imp_m(Q_I - A_mm dt D(Q_E)),  H_m = (U^(m) - Q_I)/(A_mm dt),  U^{n+1} = U^(s).
  G - I is assembled directly (no cancellation near phi = 0); eigenvalues by a shifted Cardano solver
  (validated against LAPACK); criterion: max |lambda|^2 - 1 <= 1e-12 (von Neumann).

Sections: A validation, B host map, C check of the explicit box, D coupled versus explicit edges,
          E coupled-safe box (construction + verification), F stagnation limit, G header and test vectors.
Outputs: tables/second_order_coupled.json, tables/second_order_box_coupled.json,
         tables/second_order_lookup_checks.json, bands_second_order.hpp, figures/second_order_coupled.png.
Needs tables/second_order_box_explicit.json (run second_order.py first).
Run from the repository root:  python learned_dissipation/bands/coupled_second_order.py   (about 20-40 min on 4 cores)
  --header-only : only regenerate the lookup test vectors and bands_second_order.hpp from the stored tables (< 1 s)
"""
import json, os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, 'tables')
GAMMA_GAS = 1.4
GAM_DIRK = 1 - 1/np.sqrt(2)
TABLEAUX = {
    'ssp332': (np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]]),
               np.array([[0.25, 0, 0], [0, 0.25, 0], [1/3, 1/3, 1/3]])),
    'lsdirk2': (np.array([[0, 0], [1/(2*GAM_DIRK), 0]]),
                np.array([[GAM_DIRK, 0], [1 - GAM_DIRK, GAM_DIRK]])),
    'fe_be': (np.array([[0.0]]), np.array([[1.0]])),       # first-order host (forward/backward Euler), for validation
}
INTEGRATORS = ('ssp332', 'lsdirk2')
TOL = 1e-12
_g0 = np.geomspace(1e-9, 0.05, 160)
PH = np.unique(np.concatenate([_g0, np.linspace(0.05, np.pi - 0.05, 600), np.pi - _g0[::-1]]))      # working grid
_g1 = np.geomspace(1e-10, 0.05, 400)
PH_FINE = np.unique(np.concatenate([_g1, np.linspace(0.05, np.pi - 0.05, 2400), np.pi - _g1[::-1], [np.pi]]))
MS = np.unique(np.concatenate([np.geomspace(1e-6, 0.1, 16), np.round(np.arange(0.1, 1.0001, 0.05), 10)]))
MS_STAG = np.geomspace(1e-10, 1.0, 41)
MARGIN_C = 0.05          # relative margin of the coupled box
M_CAP = 4.0
DNU = 0.01
RNG = np.random.default_rng(424242)


def say(*a):
    print(*a, flush=True)


# =============================================================================================== model
def build(phi, nu, M, mh, ml, s2, slope, gas_gamma=GAMMA_GAS):
    g = gas_gamma
    eps = g*M*M                 # rho0 = u0 = p0 = 1
    u0 = 1.0; lam = nu/u0
    s = np.sin(phi); S = np.sin(phi/2)**2
    A = np.array([[0, 1, 0], [-u0**2, 2*u0, 0], [-eps*u0**3, 1.5*eps*u0**2, 0]], complex)
    if slope == 'c':
        adv = 1j*s*(1 + S) - 1j*(s2/3)*s*S; dis = 2*nu*mh*S**2 + 2*ml*S
    else:
        adv = 1j*s - 1j*(s2/3)*s*S; dis = 2*nu*mh*S + 2*ml*S
    Z = -lam*adv[:, None, None]*A[None] - dis[:, None, None]*np.eye(3)[None]
    h0 = g/(g - 1)

    def imp_minus_I(tau):
        lt = tau*lam; sig = 1j*lt*s; n = len(phi)
        D = eps*(1 + u0*sig)/(g - 1) + lt**2*s**2*h0
        Nr = np.stack([sig*u0*h0 + eps*u0**2/2, -(sig*h0 + eps*u0), np.ones(n)], axis=1)
        pp = (eps/D)[:, None]*Nr
        dq = -(sig/D)[:, None]*Nr
        qp = dq.copy(); qp[:, 1] += 1
        rho_row = np.zeros((n, 3), complex); rho_row[:, 0] = 1
        dE = -sig[:, None]*(h0*qp + u0*(g/(g - 1))*pp - u0*h0*rho_row)
        out = np.zeros((n, 3, 3), complex); out[:, 1, :] = dq; out[:, 2, :] = dE
        return out
    return Z, imp_minus_I


def G_minus_I(phi, nu, M, mh, ml, s2, slope, integ, explicit_only=False, gas_gamma=GAMMA_GAS):
    Ae, Ai = TABLEAUX[integ]
    Z, impI = build(phi, nu, M, mh, ml, s2, slope, gas_gamma)
    n = Z.shape[0]; ns = len(Ae)
    I3 = np.broadcast_to(np.eye(3, dtype=complex), (n, 3, 3))
    K = []
    for m in range(ns):
        QE = I3 + sum(Ae[m, j]*K[j] for j in range(m)) if m else I3
        QI = I3 + sum(Ai[m, j]*K[j] for j in range(m)) if m else I3
        amm = Ai[m, m]
        X = QI + amm*(Z @ QE)
        K.append(Z @ QE if explicit_only else Z @ QE + (impI(amm) @ X)/amm)
    return sum(Ai[ns-1, j]*K[j] for j in range(ns))


def eig3(B):
    """eigenvalues of a batch of complex 3x3 matrices: trace shift at matrix level, Cardano, Newton polish."""
    m = (B[:, 0, 0] + B[:, 1, 1] + B[:, 2, 2])/3
    c00, c11, c22 = B[:, 0, 0] - m, B[:, 1, 1] - m, B[:, 2, 2] - m
    c01, c02, c10, c12, c20, c21 = B[:, 0, 1], B[:, 0, 2], B[:, 1, 0], B[:, 1, 2], B[:, 2, 0], B[:, 2, 1]
    p = (c00*c11 - c01*c10) + (c00*c22 - c02*c20) + (c11*c22 - c12*c21)
    q = -(c00*(c11*c22 - c12*c21) - c01*(c10*c22 - c12*c20) + c02*(c10*c21 - c11*c20))
    D = np.sqrt((q/2)**2 + (p/3)**3)
    w1 = -q/2 + D; w2 = -q/2 - D
    w = np.where(np.abs(w1) >= np.abs(w2), w1, w2)
    zero = w == 0
    C = np.where(zero, 0, np.exp(np.log(np.where(zero, 1, w))/3))
    om = np.exp(2j*np.pi/3); roots = []
    for k in range(3):
        Ck = C*om**k
        t = np.where(Ck == 0, 0, Ck - p/(3*np.where(Ck == 0, 1, Ck)))
        for _ in range(2):
            f = (t*t + p)*t + q; fp = 3*t*t + p; ok = fp != 0
            step = np.where(ok, f/np.where(ok, fp, 1), 0)
            t = np.where(np.abs(step) <= 0.25*np.abs(t), t - step, t)
        roots.append(t + m)
    return np.stack(roots, axis=1)


def excess(phi, nu, M, mh, ml, s2, slope, integ, lapack=False, **kw):
    """max over eigenvalues of |lambda|^2 - 1, per phi."""
    B = G_minus_I(phi, nu, M, mh, ml, s2, slope, integ, **kw)
    mu = np.linalg.eigvals(B) if lapack else eig3(B)
    return (2*mu.real + np.abs(mu)**2).max(axis=1)


def worst(integ, nu, mh, ml, s2_list=(0.0,), slopes=('c', '0'), Ms=MS, phi=PH, early=True, lapack=False):
    """max excess over M, slopes, s2 and phi -> (value, (M, slope, s2, phi)). early: stop at the first violation."""
    best = (-np.inf, None)
    for M in Ms:
        for sl in slopes:
            for s2 in s2_list:
                ex = excess(phi, nu, M, mh, ml, s2, sl, integ, lapack=lapack)
                k = int(np.argmax(ex))
                if ex[k] > best[0]:
                    best = (float(ex[k]), (float(M), sl, float(s2), float(phi[k])))
                if early and best[0] > TOL:
                    return best
    return best


# =============================================================================================== A. validation
def section_A():
    say("\n=== A. validation of the coupled model ===")
    res = {}
    # A1 explicit-only limit: eigenvalues are P(z_adv) (double, Jordan block of A) and P(z_0)
    phis = np.linspace(0.05, np.pi - 0.05, 40)
    worst_d = 0
    for integ, P in (('ssp332', lambda z: 1 + z + z**2/2 + z**3/12), ('lsdirk2', lambda z: 1 + z + z**2/2)):
        for sl in ('c', '0'):
            nu, mh, ml, s2 = 0.45, 0.7, 0.13, 0.6
            ev = np.linalg.eigvals(np.eye(3) + G_minus_I(phis, nu, 0.3, mh, ml, s2, sl, integ, explicit_only=True))
            S = np.sin(phis/2)**2; s = np.sin(phis)
            if sl == 'c':
                za = -1j*nu*s*(1 + S) - 2*nu*mh*S**2 - 2*ml*S + 1j*nu/3*s2*s*S; z0 = -(2*nu*mh*S**2 + 2*ml*S)
            else:
                za = -1j*nu*s - 2*(nu*mh + ml)*S + 1j*nu/3*s2*s*S; z0 = -(2*nu*mh + 2*ml)*S
            for k in range(len(phis)):
                d = max(np.abs(ev[k] - P(za[k])).min(), np.abs(ev[k] - P(z0[k])).min())
                worst_d = max(worst_d, d)
    say(f"  A1 explicit-only limit: eigenvalues = {{P(z_adv), P(z_adv), P(z_0)}} to {worst_d:.1e} "
        f"(1e-8 level = Jordan block of the advective Jacobian)")
    res['explicit_only_limit_max_dev'] = worst_d
    # A2 closed-form implicit map versus the linear-solve formulation of the reference first-order model
    g = GAMMA_GAS; worst_imp = 0
    for trial in range(30):
        nu = RNG.uniform(0.05, 1); M = 10**RNG.uniform(-4, 0); tau = RNG.choice([1.0, 0.25, 1/3, GAM_DIRK])
        ph = RNG.uniform(0.01, np.pi - 0.01)
        eps = g*M*M; lam = nu*tau; s = np.sin(ph); q0, h0, u0, p0, rho0 = 1.0, g/(g - 1), 1.0, 1.0, 1.0
        L = np.zeros((3, 3), complex); R = np.zeros((3, 3), complex)
        L[0] = [1, 0, lam/eps*1j*s]; R[0] = [0, 1, 0]
        L[1] = [lam*1j*s*h0, 1, lam*1j*s*q0*g/((g - 1)*rho0)]; R[1] = [lam*1j*s*q0*g/(g - 1)*p0/rho0**2, 0, 1]
        L[2] = [-eps*u0, 1, -1/(g - 1)]; R[2] = [-0.5*eps*u0**2, 0, 0]
        X = np.linalg.solve(L, R); Mim = np.zeros((3, 3), complex); Mim[0, 0] = 1; Mim[1] = X[0]; Mim[2] = X[1]
        _, impI = build(np.array([ph]), nu, M, 1.0, 0.0, 0.0, 'c')
        worst_imp = max(worst_imp, np.abs(np.eye(3) + impI(tau)[0] - Mim).max()/np.abs(Mim).max())
    say(f"  A2 closed-form implicit pressure stage vs linear solve of the reference model: max rel. diff {worst_imp:.1e}")
    res['implicit_closed_form_vs_solve'] = worst_imp
    # A3 first-order host (forward Euler / backward Euler, zero slopes = piecewise constant): band [nu, 1/nu] in m
    rows = []
    for nu in (0.2, 0.4, 0.6):
        for M in (1.0, 1e-2, 1e-4):
            vals = {m: excess(PH, nu, M, m, 0.0, 0.0, '0', 'fe_be', lapack=True).max() for m in (0.97*nu, nu, 1/nu, 1.03/nu)}
            rows.append(dict(nu=nu, M=M, **{f"m={m:.4f}": v for m, v in vals.items()}))
            ok = vals[nu] <= TOL and vals[1/nu] <= TOL and vals[0.97*nu] > TOL and vals[1.03/nu] > TOL
            say(f"  A3 first-order host nu={nu} M={M:7.0e}: excess at m = 0.97nu, nu, 1/nu, 1.03/nu: "
                + " ".join(f"{v:+.1e}" for v in vals.values()) + ("  band [nu,1/nu] OK" if ok else "  CHANGED"))
    res['first_order_band_check'] = rows
    # A4 gas gamma: the linearised step depends on (nu, M) only
    dmax = 0
    for trial in range(20):
        integ = INTEGRATORS[trial % 2]; nu = RNG.uniform(0.05, 1); M = 10**RNG.uniform(-5, 0)
        mh = RNG.uniform(0, 3); ml = RNG.uniform(0, 0.5); sl = ('c', '0')[trial % 2]
        e = [np.sort(np.abs(np.linalg.eigvals(np.eye(3) + G_minus_I(PH[::7], nu, M, mh, ml, 0.3, sl, integ, gas_gamma=gg))), axis=1)
             for gg in (1.1, 1.4, 5/3, 3.0)]
        dmax = max(dmax, max(np.abs(x - e[1]).max() for x in e))
    say(f"  A4 spectra for gas gamma in {{1.1, 1.4, 5/3, 3}} at equal M: max |difference| {dmax:.1e} (gamma drops out)")
    res['gas_gamma_independence_max_diff'] = dmax
    # A5 Cardano versus LAPACK
    d2 = 0; flips = 0
    for trial in range(60):
        integ = INTEGRATORS[trial % 2]; sl = ('c', '0')[(trial//2) % 2]
        args = (RNG.uniform(0.01, 1), 10**RNG.uniform(-6, 0), RNG.uniform(0, 6), RNG.uniform(0, 1.5), RNG.uniform(0, 1))
        x1 = excess(PH, *args, sl, integ, lapack=True); x2 = excess(PH, *args, sl, integ)
        d2 = max(d2, np.abs(x1 - x2).max()); flips += int(((x1 > TOL) != (x2 > TOL)).sum())
    say(f"  A5 shifted-Cardano eigenvalues vs LAPACK: max |excess difference| {d2:.1e}, tolerance sign flips {flips}")
    res['cardano_vs_lapack'] = dict(max_diff=d2, sign_flips=flips)
    say("  (the one-step 3x3 symbol also matches the ORIGINAL C++ host step2 of imex2.hpp, with the tableau swapped")
    say("   for LSDIRK2 and the m_h / mu_l channels added, to <= 5e-6 relative; see SECOND_ORDER.md section 6)")
    return res


# =============================================================================================== B. host map
def _host_job(args):
    integ, sl, nu = args
    return [worst(integ, nu, 1.0, 0.0, slopes=(sl,), Ms=[M], early=False)[0] for M in MS]


def section_B(pool):
    say("\n=== B. host (m_h = 1, mu_l = 0, s2 = 0) in the coupled step: max |lambda|^2 - 1 over phi ===")
    nus = np.round(np.arange(0.05, 1.0001, 0.05), 10)
    out = {}
    for integ in INTEGRATORS:
        for sl in ('c', '0'):
            vals = list(pool.map(_host_job, [(integ, sl, float(nu)) for nu in nus]))
            out[f"{integ}/{sl}"] = dict(nu=nus.tolist(), M=MS.tolist(), excess=vals)
            bad = [(float(nu), float(M), v) for nu, row in zip(nus, vals) for M, v in zip(MS, row) if v > TOL]
            if not bad:
                say(f"  {integ:8s} slope={sl}: stable for all nu in [0.05,1], M in [1e-6,1]")
            else:
                nmin = min(b[0] for b in bad)
                say(f"  {integ:8s} slope={sl}: UNSTABLE at {len(bad)} (nu,M) grid points, first at nu = {nmin:.2f}; "
                    f"worst {max(b[2] for b in bad):.2e}")
                for nu in sorted(set(b[0] for b in bad)):
                    Ms_bad = [b[1] for b in bad if b[0] == nu]
                    say(f"      nu={nu:.2f}: M in [{min(Ms_bad):.3g}, {max(Ms_bad):.3g}] "
                        f"(max excess {max(b[2] for b in bad if b[0] == nu):.1e})")
    return out


# =============================================================================================== C. explicit box
def _box_points(bx, dense=False):
    lo, hi, mu = bx['m_lo'], bx['m_hi'], bx['mu_hi']
    pts = [('lower-left', lo, 0.0), ('lower-right', hi, 0.0), ('upper-left', lo, mu), ('upper-right', hi, mu),
           ('centre', 0.5*(lo + hi), 0.5*mu)]
    if dense:
        for f in (1/3, 2/3):
            pts += [('bottom', lo + f*(hi - lo), 0.0), ('top', lo + f*(hi - lo), mu),
                    ('left', lo, f*mu), ('right', hi, f*mu)]
    return pts


def _check_box_job(args):
    integ, nu, bx, dense, s2_list, Ms = args
    if nu == 0.0:
        nu = 1e-4                                   # stagnation proxy (section F covers acoustic CFL up to 5e7)
    out = []
    for name, m, mu in _box_points(bx, dense):
        w = worst(integ, nu, m, mu, s2_list=s2_list, Ms=Ms, early=False)
        out.append((name, m, mu, w[0], w[1]))
    return out


def lookup(nodes, nu):
    nus = nodes['nu']; n = len(nus)
    if not (0.0 <= nu <= nus[-1]):
        return None
    k = min(max(int(np.floor(nu/DNU + 1e-12)), 0), n - 2)
    while k > 0 and nu < nus[k]:
        k -= 1
    while k < n - 2 and nu >= nus[k+1]:
        k += 1                                   # canonical bracket: left node = largest node <= nu
    if k > 0 and nu == nus[k] and not nodes['valid'][k+1]:
        k -= 1                                   # exact node whose right neighbour is invalid: use the left interval
    if not (nodes['valid'][k] and nodes['valid'][k+1]):
        return None
    return dict(m_lo=max(nodes['m_lo'][k], nodes['m_lo'][k+1]), m_hi=min(nodes['m_hi'][k], nodes['m_hi'][k+1]),
                mu_hi=min(nodes['mu_hi'][k], nodes['mu_hi'][k+1]))


def section_C(pool, expl):
    say("\n=== C. the EXPLICIT box in the coupled step (corners + centre, s2 in {0,1}, both slopes, %d M in [1e-6,1]) ===" % len(MS))
    out = {}
    for integ in INTEGRATORS:
        nodes = expl[integ]
        jobs = [(integ, nu, dict(m_lo=lo, m_hi=hi, mu_hi=mu), False, (0.0, 1.0), MS)
                for nu, lo, hi, mu, v in zip(nodes['nu'], nodes['m_lo'], nodes['m_hi'], nodes['mu_hi'], nodes['valid']) if v]
        res = list(pool.map(_check_box_job, jobs, chunksize=2))
        exc = []
        for job, r in zip(jobs, res):
            for name, m, mu, w, arg in r:
                if w > TOL:
                    exc.append(dict(nu=job[1], point=name, m_h=m, mu_l=mu, excess=w, M=arg[0], slope=arg[1], s2=arg[2], phi=arg[3]))
        out[integ] = dict(n_nodes=len(jobs), exceptions=exc)
        say(f"  {integ}: {len(exc)} failing (node, point) pairs out of {5*len(jobs)}")
        for name in ('lower-left', 'lower-right', 'upper-left', 'upper-right', 'centre'):
            e = [x for x in exc if x['point'] == name]
            if e:
                nus_ = sorted(set(x['nu'] for x in e))
                w = max(e, key=lambda x: x['excess'])
                say(f"     {name:11s}: fails at {len(nus_)} nodes, nu in [{min(nus_):.2f}, {max(nus_):.2f}];"
                    f" worst excess {w['excess']:.2e} at nu={w['nu']:.2f}, M={w['M']:.3g}, slope={w['slope']}, phi={w['phi']:.4f}")
    return out


# =============================================================================================== D. coupled vs explicit edges
def _edge_job(args):
    """coupled lower ('lo') or upper ('hi') edge of the stable m_h set at mu_l = 0 for one M, searched inside the
       explicit band [lo_e, hi_e]; nan if no coupled-stable m_h exists there."""
    integ, nu, M, which, lo_e, hi_e = args
    f = lambda m: worst(integ, nu, m, 0.0, Ms=[M], slopes=('c', '0'))[0] <= TOL
    cand = np.geomspace(lo_e*1.001, hi_e*0.999, 24)
    ok = [f(m) for m in cand]
    if not any(ok):
        return float('nan')
    if which == 'lo':
        j = ok.index(True)
        a, b = cand[j], (cand[j-1] if j > 0 else 0.98*lo_e)
    else:
        j = len(ok) - 1 - ok[::-1].index(True)
        a, b = cand[j], (cand[j+1] if j < len(cand) - 1 else 1.02*hi_e)
    for _ in range(26):
        c = 0.5*(a + b)
        a, b = (c, b) if f(c) else (a, c)
    return a


def section_D(pool, regions_expl):
    say("\n=== D. coupled versus explicit m_h band at mu_l = 0 (both slopes, s2 = 0), per M ===")
    Ms = (1e-6, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 0.5, 0.7, 1.0)
    out = {}
    for integ in INTEGRATORS:
        rows = []
        for nu in (0.2, 0.4, 0.6, 0.8):
            rec = next(r for r in regions_expl[integ] if abs(r['nu'] - nu) < 1e-12)
            lo_e, hi_e = rec['I_m_min_mu0'], rec['I_m_max_mu0']
            jobs = [(integ, nu, M, w, lo_e, hi_e) for w in ('lo', 'hi') for M in Ms]
            vals = list(pool.map(_edge_job, jobs))
            lo_c = vals[:len(Ms)]; hi_c = vals[len(Ms):]
            rows.append(dict(nu=nu, explicit=[lo_e, hi_e], M=list(Ms), coupled_lo=lo_c, coupled_hi=hi_c))
            say(f"  {integ} nu={nu}: explicit [{lo_e:.5f}, {hi_e:.5f}]")
            say("      coupled lower: " + "  ".join(f"M={M:g}:{v:.5f}" for M, v in zip(Ms, lo_c)))
            say("      coupled upper: " + "  ".join(f"M={M:g}:{v:.5f}" for M, v in zip(Ms, hi_c)))
        out[integ] = rows
    return out


# =============================================================================================== E. coupled-safe box
def _stable_c(integ, nu, m, mu, s2_list=(0.0,)):
    return worst(integ, nu, m, mu, s2_list=s2_list)[0] <= TOL


def _coupled_node_job(args):
    """coupled-safe box at one node, inside the explicit node box."""
    integ, nu, ebox = args
    if ebox is None:
        return None
    nuc = nu if nu > 0 else 1e-4
    lo_e, hi_e, mu_e = ebox['m_lo'], ebox['m_hi'], ebox['mu_hi']
    # 1) lower edge at mu_l = 0: smallest m in [lo_e, hi_e] from which (m,0) is coupled stable
    #    (nu = 0: m_h has no effect, keep the explicit node value 0)
    if nu == 0.0:
        m_edge, m_lo = lo_e, lo_e
    else:
        grid = np.unique(np.concatenate([np.geomspace(lo_e, hi_e, 28), [1.0] if lo_e < 1 < hi_e else []]))
        stab = [_stable_c(integ, nuc, m, 0.0) for m in grid]
        if not any(stab):
            return dict(valid=False, reason='no coupled-stable m_h at mu_l = 0')
        runs = [i for i, s_ in enumerate(stab) if s_ and all(stab[i:i+3])]
        j = runs[0] if runs else stab.index(True)
        if j == 0:
            m_edge = lo_e
        else:
            a, b = grid[j], grid[j-1]
            for _ in range(18):
                c = 0.5*(a + b)
                a, b = (c, b) if _stable_c(integ, nuc, c, 0.0) else (a, c)
            m_edge = a
        m_lo = max(lo_e, (1 + MARGIN_C)*m_edge) if j > 0 else lo_e
    if m_lo >= hi_e:
        return dict(valid=False, reason='coupled lower edge above explicit m_hi')
    # 2) top-right corner on the path (min(b + t/nu, explicit m_hi), t), b = max(1, m_lo), inside the explicit box
    b0 = max(1.0, m_lo)
    if b0 >= hi_e:
        b0 = m_lo
    tmax_e = mu_e                       # path: along the ray until m_h = explicit m_hi, then straight up

    def corner(t):
        return (hi_e, t) if nu == 0.0 else (min(b0 + t/nu, hi_e), t)
    ts = np.linspace(0, tmax_e, 13)[1:]
    ok = [_stable_c(integ, nuc, *corner(t)) for t in ts]
    if all(ok):
        t = tmax_e
    else:
        k = ok.index(False)
        a, b = (ts[k-1] if k > 0 else 0.0), ts[k]
        for _ in range(18):
            c = 0.5*(a + b)
            a, b = (c, b) if _stable_c(integ, nuc, *corner(c)) else (a, c)
        t = (1 - MARGIN_C)*a
    m_hi, mu_hi = corner(t)
    if nu == 0.0:
        m_hi = hi_e
    m_hi, mu_hi = min(m_hi, hi_e), min(mu_hi, mu_e)
    # rounding to 6 significant figures, conservative (lower bound up, upper bounds down)
    from math import floor, ceil, log10
    def rup(x, sig=6):
        if x <= 0: return 0.0
        e = int(floor(log10(x))) - sig + 1; return float(ceil(x/10.0**e - 1e-9)*10.0**e)
    def rdn(x, sig=6):
        if x <= 0: return 0.0
        e = int(floor(log10(x))) - sig + 1; return float(floor(x/10.0**e + 1e-9)*10.0**e)
    bx = dict(m_lo=rup(m_lo), m_hi=rdn(m_hi), mu_hi=rdn(mu_hi))
    if not (bx['m_lo'] < bx['m_hi'] and bx['mu_hi'] > 0):
        return dict(valid=False, reason='degenerate')
    # 3) verify at the node: dense boundary points, s2 in {0, 1}, both slopes, all M; shrink if needed
    for attempt in range(4):
        bad = [p for p in _check_box_job((integ, nu, bx, True, (0.0, 1.0), MS)) if p[3] > TOL]
        if not bad:
            bx.update(valid=True, m_edge=float(m_edge), t_ray=float(t), attempts=attempt)
            return bx
        names = set(p[0] for p in bad)
        if names & {'lower-left', 'left', 'bottom', 'lower-right', 'centre'}:
            bx['m_lo'] = rup(min(bx['m_lo']*1.05, 0.5*(bx['m_lo'] + bx['m_hi'])))
        if names & {'upper-right', 'upper-left', 'top', 'right', 'centre'}:
            bx['mu_hi'] = rdn(0.95*bx['mu_hi']); bx['m_hi'] = rdn(bx['m_lo'] + 0.95*(bx['m_hi'] - bx['m_lo']))
    return dict(valid=False, reason='verification failed after shrinking')


def _interval_job(args):
    integ, nu_mid, bx = args
    return [p for p in _check_box_job((integ, nu_mid, bx, True, (0.0, 1.0), MS)) if p[3] > TOL]


def section_E(pool, expl):
    say("\n=== E. coupled-safe box (subset of the explicit box; margin %.0f%%; verified for M in [1e-6,1]) ===" % (100*MARGIN_C))
    out = {}
    for integ in INTEGRATORS:
        en = expl[integ]
        jobs = [(integ, float(nu), (dict(m_lo=lo, m_hi=hi, mu_hi=mu) if v else None))
                for nu, lo, hi, mu, v in zip(en['nu'], en['m_lo'], en['m_hi'], en['mu_hi'], en['valid'])]
        res = list(pool.map(_coupled_node_job, jobs, chunksize=1))
        nodes = dict(nu=[], m_lo=[], m_hi=[], mu_hi=[], valid=[], host_in_box=[], note=[])
        for (integ_, nu, eb), r in zip(jobs, res):
            v = bool(r and r.get('valid'))
            nodes['nu'].append(nu)
            nodes['m_lo'].append(r['m_lo'] if v else float('nan')); nodes['m_hi'].append(r['m_hi'] if v else float('nan'))
            nodes['mu_hi'].append(r['mu_hi'] if v else float('nan')); nodes['valid'].append(v)
            nodes['host_in_box'].append(bool(v and r['m_lo'] <= 1 <= r['m_hi']))
            nodes['note'].append('' if v else (r or {}).get('reason', 'explicit node invalid'))
        # verify the interpolated box at every interval midpoint; shrink both nodes on failure
        for rnd in range(3):
            ints = [(integ, nodes['nu'][k] + f*DNU, lookup(nodes, nodes['nu'][k] + f*DNU))
                    for k in range(len(nodes['nu']) - 1) for f in (0.5,)
                    if nodes['valid'][k] and nodes['valid'][k+1]]
            bads = list(pool.map(_interval_job, ints, chunksize=2))
            failed = sorted(set(int(round((nu - 0.5*DNU)/DNU)) for (i_, nu, bx), b in zip(ints, bads) if b))
            say(f"   {integ}: interval check round {rnd}: {len(ints)} interpolated boxes, {len(failed)} intervals failing")
            if not failed:
                break
            for k in failed:
                for kk in (k, k + 1):
                    nodes['m_lo'][kk] = float(np.ceil(nodes['m_lo'][kk]*1.05*1e6)/1e6)
                    nodes['m_hi'][kk] = float(np.floor((nodes['m_lo'][kk] + 0.95*(nodes['m_hi'][kk] - nodes['m_lo'][kk]))*1e6)/1e6)
                    nodes['mu_hi'][kk] = float(np.floor(0.95*nodes['mu_hi'][kk]*1e6)/1e6)
                    if not nodes['m_lo'][kk] < nodes['m_hi'][kk]:
                        nodes['valid'][kk] = False
        k = 0
        while k + 1 < len(nodes['nu']) and nodes['valid'][k+1]:
            k += 1
        nodes['nu_max'] = nodes['nu'][k]
        out[integ] = nodes
        hosts = [nu for nu, h, v in zip(nodes['nu'], nodes['host_in_box'], nodes['valid']) if v and not h and nu > 0]
        say(f"  {integ}: valid (contiguous from 0) up to nu = {nodes['nu_max']:.2f};"
            f" host outside the coupled box at nodes {hosts if hosts else 'none'}")
        say("     nu     m_lo        m_hi       mu_hi     | explicit box m_lo  m_hi  mu_hi")
        for i, nu in enumerate(nodes['nu']):
            if abs(nu*10 - round(nu*10)) < 1e-9 or nu in (0.01, 0.05, 0.75, 0.85, 0.95, 0.99):
                say(f"    {nu:4.2f}  {nodes['m_lo'][i]:<10.6g}  {nodes['m_hi'][i]:<9.6g}  {nodes['mu_hi'][i]:<9.6g} |"
                    f" {expl[integ]['m_lo'][i]:<10.6g} {expl[integ]['m_hi'][i]:<8.6g} {expl[integ]['mu_hi'][i]:<8.6g}"
                    f" {nodes['note'][i]}")
    return out


def _random_job(args):
    integ, seed, n, nodes, nu_max = args
    rng = np.random.default_rng(seed)
    worst_v, worst_arg = -np.inf, None; cnt = 0
    for _ in range(n):
        nu = rng.uniform(0, nu_max)
        bx = lookup(nodes, nu)
        if bx is None:
            continue
        nuc = max(nu, 1e-4)
        c = rng.integers(0, 5)
        m = [bx['m_lo'], bx['m_hi'], bx['m_lo'], bx['m_hi'], rng.uniform(bx['m_lo'], bx['m_hi'])][c]
        mu = [0.0, 0.0, bx['mu_hi'], bx['mu_hi'], rng.uniform(0, bx['mu_hi'])][c]
        M = 10**rng.uniform(-6, 0); s2 = rng.choice([0.0, 1.0, rng.uniform(0, 1)])
        for sl in ('c', '0'):
            v = excess(PH_FINE, nuc, M, m, mu, s2, sl, integ, lapack=True).max()
            cnt += 1
            if v > worst_v:
                worst_v, worst_arg = float(v), (float(nu), float(m), float(mu), float(M), float(s2), sl)
    return worst_v, worst_arg, cnt


def section_E_random(pool, cnodes, n_per_job=200, jobs_per_integ=16):
    say("  brute force: random nu, random corner/interior point of the interpolated coupled box, random M log-uniform")
    say("  in [1e-6,1], random s2 in [0,1], both slopes, LAPACK eigenvalues on %d phi points:" % len(PH_FINE))
    res = {}
    for integ in INTEGRATORS:
        nodes = cnodes[integ]
        out = list(pool.map(_random_job, [(integ, 1000 + 17*i + (0 if integ == 'ssp332' else 7), n_per_job, nodes,
                                          nodes['nu_max']) for i in range(jobs_per_integ)]))
        wv = max(o[0] for o in out); wa = max(out, key=lambda o: o[0])[1]; cnt = sum(o[2] for o in out)
        res[integ] = dict(samples=cnt, max_excess=wv, at=wa)
        say(f"    {integ}: {cnt} samples, max |lambda|^2-1 = {wv:+.2e} ({'PASS' if wv <= TOL else 'FAIL'}) at {wa}")
    return res


# =============================================================================================== F. stagnation
def _stag_job(args):
    integ, nu, m, mu, sl = args
    return worst(integ, nu, m, mu, slopes=(sl,), Ms=MS_STAG, early=False)


def section_F(pool, cnodes, expl):
    say("\n=== F. stagnation limit (nu -> 0 at fixed dt: nu in {1e-4, 1e-3, 5e-3}, M in [1e-10, 1], acoustic CFL nu/M up to 5e7) ===")
    out = {}
    for name, tabs in (('explicit box', expl), ('coupled box', cnodes)):
        for integ in INTEGRATORS:
            nodes = tabs[integ]
            jobs = []
            for nu in (1e-4, 1e-3, 5e-3):
                bx = lookup(nodes, nu)
                for m, mu in ((bx['m_lo'], bx['mu_hi']), (bx['m_hi'], bx['mu_hi']), (bx['m_lo'], 0.5*bx['mu_hi'])):
                    for sl in ('c', '0'):
                        jobs.append((integ, nu, m, mu, sl))
            res = list(pool.map(_stag_job, jobs))
            w = max(res, key=lambda r: r[0])
            out[f"{name}/{integ}"] = dict(max_excess=w[0], at=w[1])
            say(f"  {name:12s} {integ:8s}: max |lambda|^2-1 over nu in {{1e-4,1e-3,5e-3}}, mu_l up to mu_hi: "
                f"{w[0]:+.2e} ({'stable' if w[0] <= TOL else 'UNSTABLE'}) at (M, slope, s2, phi) = {w[1]}")
    return out



# =============================================================================================== figure
def write_figure(expl, cnodes, host_map, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(24, 5))
    for integ, col in zip(INTEGRATORS, ('#1f77b4', '#d62728')):
        for tabs, ls, lab in ((expl, ':', 'explicit'), (cnodes, '-', 'coupled')):
            nd = tabs[integ]; nu = np.array(nd['nu']); ok = np.array(nd['valid'])
            axs[0].semilogy(nu[ok], np.array(nd['m_lo'])[ok], ls, color=col, label=f'{integ} {lab}')
            axs[1].plot(nu[ok], np.array(nd['m_hi'])[ok], ls, color=col, label=f'{integ} {lab}')
            axs[2].plot(nu[ok], np.array(nd['mu_hi'])[ok], ls, color=col, label=f'{integ} {lab}')
    axs[0].set_title('m_lo (box lower bound of m_h)'); axs[1].set_title('m_hi'); axs[2].set_title('mu_hi')
    for ax in axs[:3]:
        ax.set_xlabel('nu'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    hm = host_map['lsdirk2/c']
    E = np.array(hm['excess']); nus = np.array(hm['nu']); Ms = np.array(hm['M'])
    im = axs[3].pcolormesh(np.log10(Ms), nus, np.log10(np.maximum(E, 1e-16)), shading='nearest', cmap='magma', vmin=-16, vmax=-1)
    axs[3].contour(np.log10(Ms), nus, (E > TOL).astype(float), levels=[0.5], colors='c')
    axs[3].set_xlabel('log10 M'); axs[3].set_ylabel('nu')
    axs[3].set_title('LSDIRK2 host, centred slopes: log10 max(|lambda|^2-1) (cyan: unstable)')
    plt.colorbar(im, ax=axs[3])
    plt.tight_layout(); plt.savefig(path, dpi=80); plt.close()

# =============================================================================================== G. header
def write_header(expl, coup, path):
    def arr(name, vals, fmt='%.17g'):
        body = ', '.join((fmt % v) if np.isfinite(v) else '0.0' for v in vals)
        return f"inline constexpr double {name}[N_NODES] = {{{body}}};\n"
    def barr(name, vals):
        return f"inline constexpr bool {name}[N_NODES] = {{{', '.join('true' if v else 'false' for v in vals)}}};\n"
    n = len(expl['ssp332']['nu'])
    s = []
    s.append("// bands_second_order.hpp -- GENERATED by learned_dissipation/bands/coupled_second_order.py; do not edit.\n")
    s.append("// Admissible boxes for the learned dissipation operator on the SECOND-ORDER (MUSCL) all-Mach IMEX host.\n")
    s.append("// Channels: m_h = multiplier of the reconstructed-jump (high-order) Rusanov dissipation (host 1),\n")
    s.append("//           mu_l = added cell-jump (low-order) diffusion number (host 0). The dispersion channel s2 in [0,1] is\n")
    s.append("//           admissible on every box: proved for Model::Explicit (s2 only shrinks |Im z|), verified numerically for\n")
    s.append("//           Model::Coupled (s2 = 0 and 1 at all box checks, random s2 in the brute-force check).\n")
    s.append("// Face flux F = 1/2(f(qL)+f(qR)) - 1/2 (dx/dt)[nu m_h (qR-qL) + mu_l (q_{i+1}-q_i)] + (1/12) s2 B2,\n")
    s.append("// nu = |u| dt/dx (full step dt). A box [m_lo, m_hi] x [0, mu_hi] is returned per (integrator, model, nu).\n")
    s.append("// Model::Explicit : exact admissible set of the explicit subsystem (centred AND zero slopes), node corners\n")
    s.append("//                   certified in exact arithmetic; interpolation conservative by convexity (proved).\n")
    s.append("// Model::Coupled  : subset additionally verified (numerically) for the linearised coupled IMEX step\n")
    s.append("//                   (implicit pressure stages, Picard converged) for local Mach number M in [1e-6, 1].\n")
    s.append("// Interpolation: on [nu_k, nu_k+1] lower bound = max, upper bounds = min of the two nodes (margins are\n")
    s.append("// built into the node values). valid == false outside the tabulated CFL range.\n")
    s.append("#ifndef LDO_BANDS_SECOND_ORDER_HPP\n#define LDO_BANDS_SECOND_ORDER_HPP\n\n#include <cmath>\n\n")
    s.append("namespace ldo {\nnamespace bands2 {\n\n")
    s.append("enum class Integrator : int { SSP332 = 0, LSDIRK2 = 1 };\nenum class Model : int { Explicit = 0, Coupled = 1 };\n\n")
    s.append("struct Box {\n    double m_lo = 1.0, m_hi = 1.0, mu_hi = 0.0;\n    bool valid = false;\n};\n\n")
    s.append("namespace detail {\n")
    s.append(f"inline constexpr int N_NODES = {n};\ninline constexpr double DNU = {DNU!r};\n")
    s.append(arr("NU", expl['ssp332']['nu']))
    for integ, tag in (('ssp332', 'SSP'), ('lsdirk2', 'LS2')):
        for model, tabs in (('EXP', expl), ('CPL', coup)):
            nd = tabs[integ]
            s.append(arr(f"{tag}_{model}_MLO", nd['m_lo']))
            s.append(arr(f"{tag}_{model}_MHI", nd['m_hi']))
            s.append(arr(f"{tag}_{model}_MUHI", nd['mu_hi']))
            s.append(barr(f"{tag}_{model}_VALID", nd['valid']))
    s.append("""
struct Table { const double* mlo; const double* mhi; const double* muhi; const bool* valid; };

inline Table table(Integrator in, Model mo) {
    if (in == Integrator::SSP332)
        return mo == Model::Explicit ? Table{SSP_EXP_MLO, SSP_EXP_MHI, SSP_EXP_MUHI, SSP_EXP_VALID}
                                     : Table{SSP_CPL_MLO, SSP_CPL_MHI, SSP_CPL_MUHI, SSP_CPL_VALID};
    return mo == Model::Explicit ? Table{LS2_EXP_MLO, LS2_EXP_MHI, LS2_EXP_MUHI, LS2_EXP_VALID}
                                 : Table{LS2_CPL_MLO, LS2_CPL_MHI, LS2_CPL_MUHI, LS2_CPL_VALID};
}
}  // namespace detail

// Node value (exact tabulated box at nu = NU[k] = k/100).
inline Box node_box(Integrator in, Model mo, int k) {
    Box b;
    if (k < 0 || k >= detail::N_NODES) return b;
    const detail::Table t = detail::table(in, mo);
    if (!t.valid[k]) return b;
    b.m_lo = t.mlo[k]; b.m_hi = t.mhi[k]; b.mu_hi = t.muhi[k]; b.valid = true;
    return b;
}

// Conservative interpolation in nu (nu = |u| dt/dx >= 0).
inline Box box(Integrator in, Model mo, double nu) {
    Box b;
    if (!(nu >= 0.0) || nu > detail::NU[detail::N_NODES - 1]) return b;
    int k = static_cast<int>(std::floor(nu / detail::DNU + 1e-12));
    if (k < 0) k = 0;
    if (k > detail::N_NODES - 2) k = detail::N_NODES - 2;
    while (k > 0 && nu < detail::NU[k]) --k;
    while (k < detail::N_NODES - 2 && nu >= detail::NU[k + 1]) ++k;   // bracket: left node = largest node <= nu
    const detail::Table t = detail::table(in, mo);
    if (k > 0 && nu == detail::NU[k] && !t.valid[k + 1]) --k;   // exact node, invalid right neighbour: left interval
    if (!t.valid[k] || !t.valid[k + 1]) return b;
    b.m_lo = std::fmax(t.mlo[k], t.mlo[k + 1]);
    b.m_hi = std::fmin(t.mhi[k], t.mhi[k + 1]);
    b.mu_hi = std::fmin(t.muhi[k], t.muhi[k + 1]);
    b.valid = b.m_lo < b.m_hi && b.mu_hi > 0.0;
    return b;
}

// Largest tabulated nu up to which the box is valid without gaps (contiguous from nu = 0); box() is valid on [0, nu_max].
inline double nu_max(Integrator in, Model mo) {
    const detail::Table t = detail::table(in, mo);
    int k = 0;
    while (k + 1 < detail::N_NODES && t.valid[k + 1]) ++k;
    return detail::NU[k];
}

// Smooth bijection R^2 -> open box (logistic in each coordinate).
inline void map_to_box(const Box& b, double o1, double o2, double& m_h, double& mu_l) {
    const double s1 = 1.0 / (1.0 + std::exp(-o1)), s2 = 1.0 / (1.0 + std::exp(-o2));
    m_h = b.m_lo + (b.m_hi - b.m_lo) * s1;
    mu_l = b.mu_hi * s2;
}

}  // namespace bands2
}  // namespace ldo

#endif  // LDO_BANDS_SECOND_ORDER_HPP
""")
    with open(path, 'w') as f:
        f.write(''.join(s))


def lookup_checks(expl, coup, n=400):
    rng = np.random.default_rng(77)
    nus = np.concatenate([rng.uniform(0, 1, n), np.round(np.arange(0, 101)*DNU, 10), [1e-9, 0.005, 0.999, 1.0, 1.0000001, -0.1]])
    out = []
    for integ in INTEGRATORS:
        for model, tabs in (('explicit', expl), ('coupled', coup)):
            for nu in nus:
                bx = lookup(tabs[integ], float(nu)) if nu >= 0 else None
                out.append(dict(integrator=integ, model=model, nu=float(nu), valid=bx is not None,
                                m_lo=bx['m_lo'] if bx else 0.0, m_hi=bx['m_hi'] if bx else 0.0, mu_hi=bx['mu_hi'] if bx else 0.0))
    return out


def write_lookup_and_header(expl, cnodes):
    with open(os.path.join(TAB, 'second_order_lookup_checks.json'), 'w') as f:
        json.dump(dict(note="Python reference of the conservative lookup (coupled_second_order.lookup)",
                       checks=lookup_checks(expl, cnodes)), f, indent=0)
    write_header(expl, cnodes, os.path.join(HERE, 'bands_second_order.hpp'))


def main():
    t0 = time.time()
    path = os.path.join(TAB, 'second_order_box_explicit.json')
    if not os.path.exists(path):
        sys.exit("run second_order.py first (needs tables/second_order_box_explicit.json)")
    expl = json.load(open(path))['nodes']
    if '--header-only' in sys.argv[1:]:
        # regenerate tables/second_order_lookup_checks.json and bands_second_order.hpp from the stored node tables
        cnodes = json.load(open(os.path.join(TAB, 'second_order_box_coupled.json')))['nodes']
        write_lookup_and_header(expl, cnodes)
        say("wrote tables/second_order_lookup_checks.json, bands_second_order.hpp from the stored tables")
        return
    regions_expl = json.load(open(os.path.join(TAB, 'second_order_regions.json')))['regions_s2_0']
    say("coupled_second_order.py: linearised coupled second-order IMEX step")
    resA = section_A()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        resB = section_B(pool)
        resC = section_C(pool, expl)
        resD = section_D(pool, regions_expl)
        cnodes = section_E(pool, expl)
        resR = section_E_random(pool, cnodes)
        resF = section_F(pool, cnodes, expl)
    meta = dict(model=__doc__.split('Sections:')[0].strip(), M_grid=MS.tolist(), phi_grid_points=len(PH),
                phi_fine_points=len(PH_FINE), tolerance=TOL, margin=MARGIN_C, gas_gamma=GAMMA_GAS)
    with open(os.path.join(TAB, 'second_order_coupled.json'), 'w') as f:
        json.dump(dict(meta=meta, validation=resA, host_map=resB, explicit_box_check=resC,
                       coupled_vs_explicit_edges=resD, stagnation=resF, random_check_coupled_box=resR), f, indent=1)
    with open(os.path.join(TAB, 'second_order_box_coupled.json'), 'w') as f:
        json.dump(dict(meta=dict(meta, rule=("inside the explicit node box; m_lo = max(explicit m_lo, (1+margin) x coupled "
                                              "lower edge at mu_l = 0); top-right corner on the path (min(b + t/nu, explicit m_hi), t), "
                                              "b = max(1, m_lo), t = (1-margin) x coupled limit; verified at nodes and at "
                                              "the midpoint of every interval (dense boundary points, s2 in {0,1}, both "
                                              "slopes, M grid); shrunk 5% where a check failed"),
                                  interpolation="same as the explicit table (max of lower, min of upper bounds)"),
                       nodes=cnodes, random_check=resR), f, indent=1)
    write_lookup_and_header(expl, cnodes)
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    write_figure(expl, cnodes, resB, os.path.join(HERE, 'figures', 'second_order_coupled.png'))
    say(f"\nwrote tables/second_order_coupled.json, tables/second_order_box_coupled.json, "
        f"tables/second_order_lookup_checks.json, bands_second_order.hpp  ({time.time()-t0:.0f} s)")


if __name__ == '__main__':
    main()
