#!/usr/bin/env python3
"""
first_order.py -- exact linear-stability (von Neumann) admissible sets for the learned
dissipation operator (LDO) on the FIRST-ORDER all-Mach IMEX host (Toro-Vazquez-Cendon
splitting: explicit Rusanov-type advective subsystem, implicit pressure subsystem).

Conventions (shared with bands_first_order.hpp; see FIRST_ORDER.md):
  nu  = a dt/dx  (a = material speed, frozen),  mu = s_eff dt/dx (dimensionless diffusion
  number, the network's channel; Rusanov host mu = nu),  s2 = dispersion channel with
  c1 = -1/6,  phi = k dx in [0, pi],  S = sin^2(phi/2),  a = (2/3) s2.
  1D first-order host:   G = 1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S]
  2D first-order host:   G = 1 - 2 mu_x S_x - 2 mu_y S_y - i (nu_x sin phi_x + nu_y sin phi_y)

Main results (proofs in symbolic_proofs(), brute-force checks in verify_*()):
  1D, s2 = 0 :  stable  <=>  nu^2 <= mu <= 1.
  1D, joint  :  admissible set A(nu) = {(mu, s2)} is convex; exact edges mu_min(nu,s2),
                mu_max(nu,s2) via band_1d(); full band [nu^2, 1] for
                s2 in [max(-3(1+sqrt(1-nu^2)), -3/2(1+1/nu)), 3/4 (1-nu^2)]  (contains [-3, 3/4(1-nu^2)]);
                feasible <=> s2_lo(nu) <= s2 <= s2_hi(nu) (closed-form parametric fold curve).
  2D, s2 = 0 :  K(nu_x,nu_y) = {mu >= 0 : mu_x + mu_y <= 1,  nu_x^2/mu_x + nu_y^2/mu_y <= 1}  (exact);
                a box is admissible  <=>  hi_x + hi_y <= 1  and  nu_x^2/lo_x + nu_y^2/lo_y <= 1.
  Coupled IMEX (linearised, Picard-converged, collocated 2dx implicit fluxes): spectrum =
                {g} U spec(acoustic block), rho(acoustic) <= max(|g|, |1-D|); hence the coupled band
                equals the explicit band EXACTLY, for every Mach number, in 1D and 2D.
                With the production setting of 2 Picard iterations (lagged h, k; p^(0) = p^n) the
                band is exact except a thin sliver below mu = 1 for nu > 0.7709 at near-sonic M
                (>~ 0.85); in 2D the box corner sum needs a cap ~0.995 at M ~ 1 (numerical).

Usage (from the repository root):
  python learned_dissipation/bands/first_order.py              # proofs, tables, figures, verification
  python learned_dissipation/bands/first_order.py --quick      # fewer random samples
  python learned_dissipation/bands/first_order.py --no-sympy --no-figures
Only numpy / scipy / sympy / matplotlib are used.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_DIR = os.path.join(HERE, "tables")
FIG_DIR = os.path.join(HERE, "figures")

GAMMA = 1.4                      # ratio of specific heats used in the coupled model
TOL = 1e-12                      # stability tolerance of the brute-force checks: max|G| <= 1 + TOL
SQRT3 = math.sqrt(3.0)
MU_A = (math.sqrt(5.0) - 1.0) / 2.0   # 0.6180..: collapse value where the s2<0 edge changes type
NU_A = math.sqrt(MU_A)                # 0.7861..
T_A = 2.0 - 3.0 * MU_A                # 0.1459.. (parameter of the lower fold branch at NU_A)
NU_PICARD2 = 0.770867                 # R_p = 2: mu = 1 unstable for nu above this (numerical, see verify_picard)

# --------------------------------------------------------------------------------------------
# frequency grids (brute force).  Include phi -> 0 and phi -> pi explicitly.
# --------------------------------------------------------------------------------------------
PHI_1D = np.unique(np.concatenate([
    [0.0, np.pi], np.geomspace(1e-9, 1e-2, 400), np.linspace(1e-2, np.pi - 1e-2, 20001),
    np.pi - np.geomspace(1e-9, 1e-2, 400)]))

_P1 = np.unique(np.concatenate([[0.0, np.pi], np.geomspace(1e-6, 0.05, 25),
                                np.linspace(0.05, np.pi - 0.05, 181), np.pi - np.geomspace(1e-6, 0.05, 25)]))
_PX, _PY = np.meshgrid(_P1, np.concatenate([-_P1[::-1], _P1[1:]]))
_t, _b = np.meshgrid(np.geomspace(1e-5, 0.3, 40), np.linspace(-np.pi, np.pi, 721))
PHI_2D_X = np.concatenate([_PX.ravel(), (_t * np.cos(_b)).ravel()])
PHI_2D_Y = np.concatenate([_PY.ravel(), (_t * np.sin(_b)).ravel()])


# ============================================================================================
# 1D first-order host
# ============================================================================================
def amp_1d(phi, nu, mu, s2=0.0):
    """Amplification factor of the 1D first-order host (forward Euler, piecewise constant)."""
    S = np.sin(0.5 * phi) ** 2
    return 1.0 - 2.0 * mu * S - 1j * nu * np.sin(phi) * (1.0 + (2.0 / 3.0) * s2 * S)


def f_1d(S, nu, mu, s2=0.0):
    """f(S) = (|G|^2 - 1) / (4 S) = S mu^2 - mu + nu^2 (1-S) (1 + (2/3) s2 S)^2."""
    a = 2.0 * s2 / 3.0
    return S * mu * mu - mu + nu * nu * (1.0 - S) * (1.0 + a * S) ** 2


def max_amp_1d(nu, mu, s2=0.0, phi=PHI_1D):
    """Brute force: max over the phi grid of |G|."""
    return float(np.max(np.abs(amp_1d(phi, nu, mu, s2))))


def max_growth_1d(nu, mu, s2=0.0, phi=PHI_1D):
    """Brute force: max over phi of |G|^2 - 1, evaluated as 4 S f(S) (no cancellation near phi=0)."""
    S = np.sin(0.5 * phi) ** 2
    return float(np.max(4.0 * S * f_1d(S, nu, mu, s2)))


def psi_1d(mu, nu, s2=0.0):
    """Psi(mu) = max_{S in [0,1]} f(S) (exact: f is a cubic in S, its critical points solve a
    quadratic).  Returns (Psi, S*).  Psi is convex in mu and dPsi/dmu = 2 S* mu - 1."""
    a = 2.0 * s2 / 3.0
    n2 = nu * nu

    def Phi(S):
        return S * mu * mu - mu + n2 * (1.0 - S) * (1.0 + a * S) ** 2

    best_v, best_S = Phi(0.0), 0.0
    v = Phi(1.0)
    if v > best_v:
        best_v, best_S = v, 1.0
    if a != 0.0 and n2 > 0.0:
        A = 3.0 * a * a                       # f'(S)/nu^2 = -(A S^2 + B S + C)
        B = 4.0 * a - 2.0 * a * a
        C = -(mu * mu / n2 + 2.0 * a - 1.0)
        disc = B * B - 4.0 * A * C
        if disc >= 0.0:
            q = -0.5 * (B + math.copysign(math.sqrt(disc), B))
            for r in ((q / A) if A != 0.0 else None, (C / q) if q != 0.0 else None):
                if r is not None and 0.0 < r < 1.0:
                    v = Phi(r)
                    if v > best_v:
                        best_v, best_S = v, r
    return best_v, best_S


def s2_lw_range(nu):
    """mu_min(nu, s2) = nu^2 (the Lax-Wendroff point is admissible)  <=>  s2 in this interval."""
    nu = abs(nu)
    r = math.sqrt(max(0.0, 1.0 - nu * nu))
    return -3.0 * (1.0 + r), 0.75 * (1.0 - nu * nu)


def s2_lf_range(nu):
    """mu_max(nu, s2) = 1 (the Lax-Friedrichs point is admissible)  <=>  s2 in this interval."""
    nu = abs(nu)
    if nu == 0.0:
        return -math.inf, math.inf
    return -1.5 * (1.0 + 1.0 / nu), 1.5 * (1.0 / nu - 1.0)


def s2_full_band_range(nu):
    """The whole band [nu^2, 1] is admissible  <=>  s2 in this interval (contains [-3, 3/4(1-nu^2)])."""
    a, b = s2_lw_range(nu)
    c, d = s2_lf_range(nu)
    return max(a, c), min(b, d)


def fold_upper(t):
    """s2 > 0 edge of the feasibility domain, parametrised by t = 3 mu* - 2 in (0, 1];
    mu* = collapse value of the mu-band.  Returns (nu, s2_hi, mu*)."""
    mu = (2.0 + t) / 3.0
    return SQRT3 * (2.0 + t) * t / (1.0 + 2.0 * t) ** 1.5, (2.0 + t) * (1.0 - t) / (3.0 * t), mu


def fold_lower(t):
    """s2 < 0 fold edge (nu < NU_A), parametrised by t = 2 - 3 mu* in (0, T_A].  Returns (nu, s2_lo, mu*)."""
    mu = (2.0 - t) / 3.0
    return SQRT3 * (2.0 - t) * t / (1.0 - 2.0 * t) ** 1.5, -(2.0 - t) * (1.0 + t) / (3.0 * t), mu


def _invert_increasing(fun, target, lo, hi, iters=300):
    """Bisection for an increasing scalar function on [lo, hi]."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if fun(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def s2_range_1d(nu):
    """Exact feasibility range in s2 for given nu: returns (s2_lo, s2_hi, mu*_lo, mu*_hi), where
    mu*_lo, mu*_hi are the collapse values of the mu-band at the two ends.  None if |nu| > 1."""
    nu = abs(nu)
    if not (nu <= 1.0):
        return None
    if nu == 0.0:
        return -math.inf, math.inf, math.nan, math.nan
    if nu == 1.0:
        return -3.0, 0.0, 1.0, 1.0
    t = _invert_increasing(lambda x: SQRT3 * (2.0 + x) * x / (1.0 + 2.0 * x) ** 1.5, nu, 0.0, 1.0)
    _, s2_hi, mu_hi = fold_upper(t)
    if nu >= NU_A:                                   # lower edge = Lax-Wendroff collapse
        s2_lo, mu_lo = s2_lw_range(nu)[0], nu * nu
    else:                                            # lower edge = fold
        t2 = _invert_increasing(lambda x: SQRT3 * (2.0 - x) * x / (1.0 - 2.0 * x) ** 1.5, nu, 0.0, T_A)
        _, s2_lo, mu_lo = fold_lower(t2)
    return s2_lo, s2_hi, mu_lo, mu_hi


def _convex_edge(F, x_out, x_in, maxit=100):
    """Edge of the sublevel set {F <= 0} of a convex function F(x) -> (value, slope) between
    x_out (F > 0) and x_in (F <= 0).  Newton from the infeasible side (monotone for convex F),
    then geometric probing + bisection.  Returns a point with F <= 0 (in floating point) within a
    few ulps of the true edge."""
    a, b = float(x_out), float(x_in)
    x = a
    for _ in range(maxit):
        v, d = F(x)
        if v <= 0.0:
            b = x
            break
        a = x
        xn = x - v / d if (d != 0.0 and math.isfinite(d)) else 0.5 * (a + b)
        if (xn - a) * (b - a) <= 0.0 or (xn - b) * (b - a) > 0.0:
            xn = 0.5 * (a + b)
        if abs(xn - x) <= 1e-16 * max(1.0, abs(x)):
            break
        x = xn
    sgn = 1.0 if b > a else -1.0
    h = 4e-16 * max(1.0, abs(a))
    while abs(b - a) > h:
        c = a + sgn * h
        if F(c)[0] <= 0.0:
            b = c
            break
        a = c
        h *= 4.0
    for _ in range(200):
        m = 0.5 * (a + b)
        if m == a or m == b:
            break
        if F(m)[0] <= 0.0:
            b = m
        else:
            a = m
    return b


def band_1d(nu, s2=0.0):
    """Exact admissible mu-interval [mu_min, mu_max] of the 1D first-order host for given (nu, s2)
    = intersection over S in (0,1] of the root intervals of S mu^2 - mu + c(S) <= 0.
    Returns (nan, nan) if empty.  Edges satisfy Psi <= 0 in floating point (max|G| <= 1 + O(1e-16))."""
    nu = abs(float(nu))
    s2 = float(s2)
    if not (nu <= 1.0):
        return math.nan, math.nan
    if nu == 0.0:
        return 0.0, 1.0                 # no advection: pure diffusion, s2 acts on f = 0
    lo_s2, hi_s2, mu_lo_c, mu_hi_c = s2_range_1d(nu)
    if s2 < lo_s2 or s2 > hi_s2:
        return math.nan, math.nan
    n2 = nu * nu
    lw = s2_lw_range(nu)
    lf = s2_lf_range(nu)
    need_lo = not (lw[0] <= s2 <= lw[1])
    need_hi = not (lf[0] <= s2 <= lf[1])
    if not need_lo and not need_hi:
        return n2, 1.0
    mu_c = mu_hi_c if s2 >= 0.0 else mu_lo_c   # admissible for every s2 between 0 and the edge (convexity)

    def F(m):
        v, Sst = psi_1d(m, nu, s2)
        return v, 2.0 * Sst * m - 1.0

    if F(mu_c)[0] > 0.0:                         # only by rounding, at the very edge of feasibility
        return mu_c, mu_c
    lo = _convex_edge(F, n2, mu_c) if need_lo else n2
    hi = _convex_edge(F, 1.0, mu_c) if need_hi else 1.0
    return lo, hi


def host_q(S):
    """Host threshold parametrisation: Q(S) = (1-nu)/nu,  s2 = 3(1-2S)/(S(3S-2))."""
    return 4.0 * (1.0 - S) ** 2 * (2.0 * S - 1.0) / (3.0 * S - 2.0) ** 2, 3.0 * (1.0 - 2.0 * S) / (S * (3.0 * S - 2.0))


def s2_host_range(nu):
    """The Rusanov host mu = nu is admissible  <=>  s2 in [lo, hi] (exact, parametric inversion)."""
    nu = abs(nu)
    if nu == 0.0:
        return -math.inf, math.inf
    if nu >= 1.0:
        return -3.0, 0.0
    Q = (1.0 - nu) / nu
    Su = _invert_increasing(lambda S: host_q(S)[0], Q, 0.5, 2.0 / 3.0)        # Q increasing on (1/2, 2/3)
    Sl = _invert_increasing(lambda S: -host_q(S)[0], -Q, 2.0 / 3.0, 1.0)      # Q decreasing on (2/3, 1)
    return host_q(Sl)[1], host_q(Su)[1]


# ============================================================================================
# 2D first-order host (s2 = 0)
# ============================================================================================
def amp_2d(phx, phy, nux, nuy, mux, muy):
    Sx, Sy = np.sin(0.5 * phx) ** 2, np.sin(0.5 * phy) ** 2
    return 1.0 - 2.0 * mux * Sx - 2.0 * muy * Sy - 1j * (nux * np.sin(phx) + nuy * np.sin(phy))


def k2_lw(mux, muy, nux, nuy):
    """Long-wave functional nu_x^2/mu_x + nu_y^2/mu_y (inf if some mu_d = 0 < |nu_d|)."""
    t = 0.0
    for m, n in ((mux, nux), (muy, nuy)):
        if n != 0.0:
            t += math.inf if m <= 0.0 else n * n / m
    return t


def in_K2(mux, muy, nux, nuy, tol=0.0):
    """Exact 2D stable set: mu_x, mu_y >= 0, mu_x + mu_y <= 1, nu_x^2/mu_x + nu_y^2/mu_y <= 1."""
    return (mux >= -tol and muy >= -tol and mux + muy <= 1.0 + tol and k2_lw(mux, muy, nux, nuy) <= 1.0 + tol)


def box_2d(nux, nuy, wx=0.5, sum_cap=1.0):
    """Recommended per-direction intervals (exactly inside K for sum_cap = 1):
    lo_d = |nu_d| (|nu_x| + |nu_y|)   (min-sum point of the long-wave curve; = nu_d^2 if the other nu is 0)
    hi_d = lo_d + w_d (sum_cap - nt^2),  w_x = wx, w_y = 1 - wx  (upper corner on mu_x + mu_y = sum_cap).
    sum_cap < 1 only for the production 2-Picard host (sum_cap_picard2_2d).
    Returns (lo_x, hi_x, lo_y, hi_y) or None if |nu_x| + |nu_y| > 1 (or nt^2 > sum_cap)."""
    ax, ay = abs(nux), abs(nuy)
    nt = ax + ay
    if nt > 1.0 or nt * nt > sum_cap:
        return None
    room = sum_cap - nt * nt
    lox, loy = ax * nt, ay * nt
    return lox, lox + wx * room, loy, loy + (1.0 - wx) * room


def box_2d_half(nux, nuy):
    """Previously verified box [nu_d nt, 1/2] (the special case of box_2d with a particular wx);
    None if empty (max_d |nu_d| nt > 1/2)."""
    ax, ay = abs(nux), abs(nuy)
    nt = ax + ay
    if max(ax, ay) * nt > 0.5:
        return None
    return ax * nt, 0.5, ay * nt, 0.5


def k2_boundary(nux, nuy, n=400):
    """Closed polygon tracing the boundary of K(nu_x, nu_y) (closed form)."""
    nx, ny = abs(nux), abs(nuy)
    nt = nx + ny
    if nt > 1.0:
        return np.zeros((0, 2))
    if nx == 0.0 and ny == 0.0:
        return np.array([[0, 0], [1, 0], [0, 1], [0, 0]], float)
    if nx == 0.0:
        return np.array([[0, ny * ny], [1 - ny * ny, ny * ny], [0, 1], [0, ny * ny]])
    if ny == 0.0:
        return np.array([[nx * nx, 0], [1, 0], [nx * nx, 1 - nx * nx], [nx * nx, 0]])
    bq = 1.0 + nx * nx - ny * ny
    disc = max(0.0, (1 - nx - ny) * (1 - nx + ny) * (1 + nx - ny) * (1 + nx + ny))
    mp, mm = 0.5 * (bq + math.sqrt(disc)), 0.5 * (bq - math.sqrt(disc))     # mu_x at the two corners
    tau = np.linspace(nx * nx / mp, nx * nx / mm, n)
    arc = np.stack([nx * nx / tau, ny * ny / (1.0 - tau)], 1)
    return np.concatenate([arc, arc[:1]])


def max_amp_2d(nux, nuy, mux, muy, refine=False):
    """Brute force: max |G| over a 2D phi grid (tensor grid with log clustering at 0 and pi, both
    signs of phi_y, plus a polar fan at the origin); optional Nelder-Mead refinement."""
    G = np.abs(amp_2d(PHI_2D_X, PHI_2D_Y, nux, nuy, mux, muy))
    k = int(np.argmax(G))
    best = float(G[k])
    if refine:
        from scipy.optimize import minimize
        for kk in np.argsort(G)[-6:]:
            fun = lambda p: -abs(amp_2d(p[0], p[1], nux, nuy, mux, muy))
            r = minimize(fun, [PHI_2D_X[kk], PHI_2D_Y[kk]], method="Nelder-Mead",
                         options={"xatol": 1e-13, "fatol": 1e-17, "maxiter": 4000})
            best = max(best, -float(r.fun))
    return best


def ray_exit_2d(c, d, nux, nuy, nr=120, nb=181, nu_grid=241):
    """Independent numerical boundary of K: sup{t : c + t d stable} using the exact per-frequency
    slabs (1-sqrt(1-J^2))/2 <= mu_x X + mu_y Y <= (1+sqrt(1-J^2))/2 on a dense frequency set,
    plus the phi->0 limit (long-wave quadratic form) handled exactly by bisection."""
    p = np.linspace(0.0, np.pi, nu_grid)
    PXg, PYg = np.meshgrid(p, p)
    X = [np.sin(PXg / 2).ravel() ** 2]
    Y = [np.sin(PYg / 2).ravel() ** 2]
    r, b = np.meshgrid(np.geomspace(1e-8, 1.0, nr), np.linspace(0.0, np.pi / 2, nb))
    for cx, sx in ((0.0, 1.0), (1.0, -1.0)):
        for cy, sy in ((0.0, 1.0), (1.0, -1.0)):
            X.append(np.clip(cx + sx * (r * np.cos(b)).ravel(), 0, 1))
            Y.append(np.clip(cy + sy * (r * np.sin(b)).ravel(), 0, 1))
    X, Y = np.concatenate(X), np.concatenate(Y)
    J = 2.0 * abs(nux) * np.sqrt(X * (1 - X)) + 2.0 * abs(nuy) * np.sqrt(Y * (1 - Y))
    sq = np.sqrt(np.maximum(1.0 - J * J, 0.0))
    lo = J * J / (2.0 * (1.0 + sq))                 # = (1 - sq)/2 without cancellation
    hi = 1.0 - lo
    Lc = c[0] * X + c[1] * Y
    Ld = d[0] * X + d[1] * Y
    scale = X + Y
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(Ld > 1e-13 * scale, (hi - Lc) / Ld, np.where(Ld < -1e-13 * scale, (lo - Lc) / Ld, np.inf))
    tmin = float(np.min(t))

    def lw_bad(tt):
        m = (c[0] + tt * d[0], c[1] + tt * d[1])
        return m[0] < 0 or m[1] < 0 or k2_lw(m[0], m[1], nux, nuy) > 1.0

    if lw_bad(tmin):
        a_, b_ = 0.0, tmin
        for _ in range(200):
            mm = 0.5 * (a_ + b_)
            if lw_bad(mm):
                b_ = mm
            else:
                a_ = mm
        tmin = a_
    return tmin


# ============================================================================================
# Coupled first-order IMEX step (linearised about a uniform state, Fourier symbol)
# ============================================================================================
def acoustic_block(a, s_adv, g, omd, picard=None):
    """Acoustic 2x2 block of the coupled step in the symmetrising variables (w_n, p'/(eps c)):
       A = (I + i [[0, a],[a, s_adv]])^{-1} diag(g, 1-D)          (Picard-converged)
    a = c |sigma| (acoustic Courant number times |sin|), s_adv = u.sigma, sigma_d = lam_d sin(phi_d),
    g = advective amplification factor, omd = 1 - D.  With picard = K (lagged h and k, p^(0) = p^n):
       p^{n+1} = (1 - kap^K) p_inf + kap^(K-1) gamma kap p^n,   kap = -i s_adv / (1 + a^2).
    Returns the four entries (a11, a12, a21, a22)."""
    det = 1.0 + 1j * s_adv + a * a
    if picard is None:
        fac, extra = 1.0, 0.0
    else:
        kap = -1j * s_adv / (1.0 + a * a)
        fac, extra = 1.0 - kap ** picard, kap ** (picard - 1) * GAMMA * kap
    cw = fac * (-1j * a * g) / det
    cP = fac * omd / det + extra
    return g - 1j * a * cw, -1j * a * cP, cw, cP


def eig2(a11, a12, a21, a22):
    """Eigenvalues of a 2x2 matrix, cancellation-free discriminant (a11-a22)^2/4 + a12 a21."""
    m = 0.5 * (a11 + a22)
    d = np.sqrt(0.25 * (a11 - a22) ** 2 + a12 * a21)
    return m + d, m - d


def coupled_radius_1d(nu, mu, s2=0.0, M=None, acfl=None, picard=None, phi=PHI_1D, return_parts=False):
    """Max over phi of the spectral radius of the linearised coupled 1D step (u0 > 0 with Mach M:
    acoustic Courant number c dt/dx = nu/M;  or u0 = 0 with given acfl = c dt/dx)."""
    s = np.sin(phi)
    S = np.sin(0.5 * phi) ** 2
    D = 2.0 * mu * S
    g = 1.0 - D - 1j * nu * s * (1.0 + (2.0 / 3.0) * s2 * S)
    ca = (nu / M) if M is not None else acfl
    e1, e2 = eig2(*acoustic_block(ca * np.abs(s), nu * s, g, 1.0 - D, picard))
    ra = np.maximum(np.abs(e1), np.abs(e2))
    re = np.abs(g)
    if return_parts:
        return float(np.max(re)), float(np.max(ra))
    return float(max(np.max(re), np.max(ra)))


def coupled_cons_1d(phi, nu, M, mu, s2=0.0, picard=None, gamma=GAMMA):
    """Direct conservative-variable (rho, q, E) amplification matrix of the linearised coupled step,
    built like my_checks/coupled.py (+ dispersion channel, + optional lagged Picard as in imex1.hpp).
    Background rho0 = u0 = p0 = 1, eps = gamma M^2.  Ill-conditioned for M << 1e-3 (use the block form)."""
    rho0 = u0 = p0 = 1.0
    eps = gamma * p0 * M * M / (rho0 * u0 * u0)
    lam = nu / u0
    s, S = np.sin(phi), np.sin(phi / 2) ** 2
    A = np.array([[0, 1, 0], [-u0 ** 2, 2 * u0, 0], [-eps * u0 ** 3, 1.5 * eps * u0 ** 2, 0]], complex)
    Mex = (1 - 2 * mu * S) * np.eye(3) - 1j * lam * s * (1 + 2 / 3 * s2 * S) * A
    q0, h0 = rho0 * u0, gamma * p0 / ((gamma - 1) * rho0)
    if picard is None:
        L = np.array([[1, 0, lam / eps * 1j * s],
                      [lam * 1j * s * h0, 1, lam * 1j * s * q0 * gamma / ((gamma - 1) * rho0)],
                      [-eps * u0, 1, -1 / (gamma - 1)]], complex)
        R = np.array([[0, 1, 0], [lam * 1j * s * q0 * gamma / (gamma - 1) * p0 / rho0 ** 2, 0, 1],
                      [-0.5 * eps * u0 ** 2, 0, 0]], complex)
        X = np.linalg.solve(L, R)
        Mim = np.zeros((3, 3), complex)
        Mim[0, 0] = 1
        Mim[1] = X[0]
        Mim[2] = X[1]
        return Mim @ Mex
    lhs = 1 / (gamma - 1) + lam ** 2 * s ** 2 * h0 / eps
    G = np.zeros((3, 3), complex)
    for j in range(3):
        Un = np.zeros(3, complex)
        Un[j] = 1
        pn = (gamma - 1) * (Un[2] - eps * (u0 * Un[1] - u0 ** 2 * Un[0] / 2))
        rs, qs, Es = Mex @ Un
        p, qp = pn, qs
        for _ in range(picard):
            hpr = gamma / (gamma - 1) * (p / rho0 - p0 * rs / rho0 ** 2)
            kc = eps * (u0 * qp - u0 ** 2 * rs / 2)
            p = (Es - kc - 1j * lam * s * (h0 * qs + q0 * hpr)) / lhs
            qp = qs - lam / eps * 1j * s * p
        G[:, j] = [rs, qp, p / (gamma - 1) + eps * (u0 * qp - u0 ** 2 * rs / 2)]
    return G


def coupled_eigs_2d(phx, phy, lam, theta, M, mux, muy, picard=None):
    """Eigenvalues (entropy g, shear g, acoustic pair) of the linearised coupled 2D step, square
    cells (lam = dt/dx = dt/dy), |u| = 1 at angle theta, nu_x = lam cos(theta), nu_y = lam sin(theta)."""
    nux, nuy = lam * math.cos(theta), lam * math.sin(theta)
    sx, sy = np.sin(phx), np.sin(phy)
    D = 2.0 * mux * np.sin(phx / 2) ** 2 + 2.0 * muy * np.sin(phy / 2) ** 2
    g = 1.0 - D - 1j * (nux * sx + nuy * sy)
    a = (lam / M) * np.sqrt(sx * sx + sy * sy)
    e1, e2 = eig2(*acoustic_block(a, nux * sx + nuy * sy, g, 1.0 - D, picard))
    return g, e1, e2


def coupled_cons_2d(phx, phy, lam, theta, M, mux, muy, picard=None, gamma=GAMMA):
    """Direct conservative-variable (rho, qx, qy, E) 4x4 amplification matrix of the linearised 2D
    coupled first-order step (src/2d/imex1.hpp structure), background rho0 = p0 = 1, |u| = 1."""
    ux, uy = math.cos(theta), math.sin(theta)
    eps = gamma * M * M
    u2 = ux * ux + uy * uy
    Ax = np.array([[0, 1, 0, 0], [-ux * ux, 2 * ux, 0, 0], [-ux * uy, uy, ux, 0],
                   [-eps * u2 * ux, eps / 2 * (3 * ux * ux + uy * uy), eps * ux * uy, 0]], complex)
    Ay = np.array([[0, 0, 1, 0], [-ux * uy, uy, ux, 0], [-uy * uy, 0, 2 * uy, 0],
                   [-eps * u2 * uy, eps * ux * uy, eps / 2 * (ux * ux + 3 * uy * uy), 0]], complex)
    sx, sy = math.sin(phx), math.sin(phy)
    D = 2 * mux * math.sin(phx / 2) ** 2 + 2 * muy * math.sin(phy / 2) ** 2
    dx_, dy_ = 1j * lam * sx, 1j * lam * sy
    Mex = (1 - D) * np.eye(4) - dx_ * Ax - dy_ * Ay
    h0 = gamma / (gamma - 1)
    G = np.zeros((4, 4), complex)
    for j in range(4):
        Un = np.zeros(4, complex)
        Un[j] = 1
        pn = (gamma - 1) * (Un[3] - eps * (ux * Un[1] + uy * Un[2] - u2 * Un[0] / 2))
        rs, qxs, qys, Es = Mex @ Un
        if picard is None:
            # converged: unknowns (qx, qy, E, p)
            L = np.array([[1, 0, 0, dx_ / eps], [0, 1, 0, dy_ / eps],
                          [dx_ * h0, dy_ * h0, 1, (dx_ * ux + dy_ * uy) * h0],
                          [-eps * ux, -eps * uy, 1, -1 / (gamma - 1)]], complex)
            r = np.array([qxs, qys, Es + (dx_ * ux + dy_ * uy) * h0 * rs, -eps * u2 * rs / 2], complex)
            qx, qy, E, p = np.linalg.solve(L, r)
            G[:, j] = [rs, qx, qy, E]
        else:
            lhs = 1 / (gamma - 1) + (lam * lam * (sx * sx + sy * sy)) * h0 / eps
            p, qx, qy = pn, qxs, qys
            for _ in range(picard):
                hpr = h0 * (p - rs)
                kc = eps * (ux * qx + uy * qy - u2 * rs / 2)
                p = (Es - kc - dx_ * (h0 * qxs + ux * hpr) - dy_ * (h0 * qys + uy * hpr)) / lhs
                qx, qy = qxs - dx_ / eps * p, qys - dy_ / eps * p
            G[:, j] = [rs, qx, qy, p / (gamma - 1) + eps * (ux * qx + uy * qy - u2 * rs / 2)]
    return G


# ============================================================================================
# symbolic proofs (sympy)
# ============================================================================================
def symbolic_proofs(log):
    import sympy as sp
    res = []

    def check(name, expr):
        if isinstance(expr, sp.MatrixBase):
            ok = all(sp.simplify(e) == 0 for e in expr)
        else:
            ok = sp.simplify(expr) == 0
        res.append({"name": name, "passed": bool(ok)})
        log(f"  [{'ok' if ok else 'FAIL'}] {name}")
        return ok

    mu, nu, s2, S, a = sp.symbols("mu nu s2 S a", real=True)
    th = sp.symbols("theta", real=True)             # theta = phi/2
    A = sp.Rational(2, 3) * s2
    # (1) |G|^2 - 1 = 4 S f(S) with sin(phi) = 2 sin(th) cos(th), S = sin^2 th, cos^2 th = 1 - S
    G = 1 - 2 * mu * sp.sin(th) ** 2 - sp.I * nu * 2 * sp.sin(th) * sp.cos(th) * (1 + A * sp.sin(th) ** 2)
    G2 = sp.expand(G * sp.conjugate(G))
    fS = S * mu ** 2 - mu + nu ** 2 * (1 - S) * (1 + A * S) ** 2
    G2S = sp.expand(G2.subs(sp.cos(th) ** 2, 1 - sp.sin(th) ** 2)).subs(sp.sin(th), sp.sqrt(S))
    check("1D identity |G|^2 - 1 = 4 S f(S)", sp.expand(G2S - 1 - 4 * S * fS))
    # (1b) B2 flux-difference symbol = -4 i sin(phi) S  (c1 s2 B2, c1 = -1/6, gives the (2/3) s2 S term)
    ph = sp.symbols("phi", real=True)
    E = lambda k: sp.exp(sp.I * k * ph)
    dB = sp.Rational(1, 2) * (E(2) - E(1) - 1 + E(-1)) * (1 - E(-1))
    check("B2 flux-difference symbol = -4 i sin(phi) sin^2(phi/2)",
          sp.expand((dB - (-4 * sp.I * sp.sin(ph) * sp.sin(ph / 2) ** 2)).rewrite(sp.exp)))
    # (2) s2 = 0: f linear in S, f(0) = nu^2 - mu, f(1) = mu(mu - 1)
    f0 = sp.expand(fS.subs(s2, 0))
    check("s2=0: f(S) = (1-S)(nu^2-mu) + S mu(mu-1)  [linear => stable iff nu^2<=mu<=1]",
          f0 - ((1 - S) * (nu ** 2 - mu) + S * mu * (mu - 1)))
    # (3) decomposition with a = 2 s2/3
    fa = S * mu ** 2 - mu + nu ** 2 * (1 - S) * (1 + a * S) ** 2
    check("f = -(1-S)(mu-nu^2) - S mu(1-mu) + nu^2 a S(1-S)(2+aS)  [s2 in [-3,0] keeps [nu^2,1]]",
          sp.expand(fa - (-(1 - S) * (mu - nu ** 2) - S * mu * (1 - mu) + nu ** 2 * a * S * (1 - S) * (2 + a * S))))
    # (4) Lax-Wendroff point mu = nu^2
    h = nu ** 2 + 2 * a - 1 + (a ** 2 - 2 * a) * S - a ** 2 * S ** 2
    check("mu=nu^2: f = nu^2 S h(S), h = nu^2+2a-1+(a^2-2a)S-a^2 S^2", sp.expand(fa.subs(mu, nu ** 2) - nu ** 2 * S * h))
    check("h'(S) = a^2-2a-2a^2 S  (<0 on [0,1] for 0<a<2 => max at S=0 => s2 <= 3/4(1-nu^2))",
          sp.diff(h, S) - (a ** 2 - 2 * a - 2 * a ** 2 * S))
    Sst = (a - 2) / (2 * a)
    check("a<-2: vertex S*=1/2-1/a, h(S*) = nu^2-1+(1+a/2)^2  (=> s2 >= -3(1+sqrt(1-nu^2)))",
          sp.simplify(h.subs(S, Sst) - (nu ** 2 - 1 + (1 + a / 2) ** 2)))
    # (5) Lax-Friedrichs point mu = 1
    check("mu=1: f = (1-S)(nu^2(1+aS)^2-1)  (=> |nu(1+a)|<=1)", sp.expand(fa.subs(mu, 1) - (1 - S) * (nu ** 2 * (1 + a * S) ** 2 - 1)))
    # (6) host mu = nu
    check("mu=nu: f = nu(nu(1+aS(1-S)(2+aS)) - 1)", sp.expand(fa.subs(mu, nu) - nu * (nu * (1 + a * S * (1 - S) * (2 + a * S)) - 1)))
    q = a * S * (1 - S) * (2 + a * S)
    ah = 2 * (1 - 2 * S) / (S * (3 * S - 2))
    check("host: q_S = 0 at a = 2(1-2S)/(S(3S-2))", sp.simplify(sp.diff(q, S).subs(a, ah)))
    check("host: q(a(S), S) = 4(1-S)^2(2S-1)/(3S-2)^2", sp.simplify(q.subs(a, ah) - 4 * (1 - S) ** 2 * (2 * S - 1) / (3 * S - 2) ** 2))
    # (7) tangency (envelope) of the root intervals: Phi = Phi_S = 0
    N2 = (1 - 2 * a + 3 * a * S) / ((1 + a * S) * (1 - a * S + 2 * a * S ** 2) ** 2)
    Mt = (1 - 2 * a + 3 * a * S) / (1 - a * S + 2 * a * S ** 2)
    n2s = sp.Symbol("n2")
    Phi = S * mu ** 2 - mu + n2s * (1 - S) * (1 + a * S) ** 2
    check("tangency: Phi(S; mu=M(a,S), nu^2=N2(a,S)) = 0", sp.simplify(Phi.subs({mu: Mt, n2s: N2})))
    check("tangency: Phi_S = 0 on the same curve", sp.simplify(sp.diff(Phi, S).subs({mu: Mt, n2s: N2})))
    check("fold (2 S mu = 1) <=> 4aS^2 - (3a-2)S - 1 = 0", sp.simplify(sp.numer(sp.together(2 * S * Mt - 1)) - (4 * a * S ** 2 - 3 * a * S + 2 * S - 1)))
    check("d N2/dS ~ -2a(3aS-a+2)(4aS^2-3aS+2S-1): N2 extremal exactly at the fold",
          sp.simplify(sp.numer(sp.together(sp.diff(N2, S))) - (-2 * a * (3 * S * a - a + 2) * (4 * S ** 2 * a - 3 * S * a + 2 * S - 1))))
    af = (1 - 2 * S) / (S * (4 * S - 3))
    m_ = sp.Symbol("m", positive=True)
    nuf2 = sp.simplify(N2.subs(a, af))
    check("fold curve: nu^2 = (3-4S)^2/(16 S (1-S)^3)", sp.simplify(nuf2 - (3 - 4 * S) ** 2 / (16 * S * (1 - S) ** 3)))
    check("fold curve in mu*=1/(2S): nu^2 = mu*^2 (3mu*-2)^2/(2mu*-1)^3", sp.simplify(nuf2.subs(S, 1 / (2 * m_)) - m_ ** 2 * (3 * m_ - 2) ** 2 / (2 * m_ - 1) ** 3))
    check("fold curve in mu*: s2 = (3/2) a = 3 mu*(1-mu*)/(3mu*-2)", sp.simplify(sp.Rational(3, 2) * af.subs(S, 1 / (2 * m_)) - 3 * m_ * (1 - m_) / (3 * m_ - 2)))
    SA = (sp.sqrt(5) + 1) / 4
    check("type change of the s2<0 edge: a_fold(S_A) = -(1+sqrt5), N2 = (sqrt5-1)/2 = mu*",
          sp.simplify(af.subs(S, SA) + 1 + sp.sqrt(5)) + sp.simplify(N2.subs(a, af).subs(S, SA) - (sp.sqrt(5) - 1) / 2) + sp.simplify(1 / (2 * SA) - (sp.sqrt(5) - 1) / 2))
    # ---------------- 2D (s2 = 0): exact sum-of-nonnegative-terms identity
    mx, my, nx, ny, X, Y, sxs, sys_ = sp.symbols("mu_x mu_y nu_x nu_y X Y sigma_x sigma_y", real=True)
    L = mx * X + my * Y
    J = nx * sxs + ny * sys_                  # = (nu_x sin phi_x + nu_y sin phi_y)/2 with sigma = sin(phi)/2
    LW = nx ** 2 / mx + ny ** 2 / my
    Q = mx * sxs ** 2 + my * sys_ ** 2
    R = (nx * my * sys_ - ny * mx * sxs) ** 2 / (mx * my)
    rhs = -((1 - LW) * Q + (1 - mx - my) * (mx * X ** 2 + my * Y ** 2) + mx * my * (X - Y) ** 2 + R)
    lhs = L ** 2 - L + J ** 2
    resid = sp.expand(sp.simplify(lhs - rhs) - (mx * (sxs ** 2 - X * (1 - X)) + my * (sys_ ** 2 - Y * (1 - Y))))
    check("2D: (|G|^2-1)/4 = -[(1-LW)Q + (1-mu_x-mu_y)(mu_x X^2+mu_y Y^2) + mu_x mu_y (X-Y)^2 + R]  (sigma^2 = X(1-X))", resid)
    # ---------------- coupled step: block factorisation (1D)
    g_, eps, u0, r0, p0, lam, sn = sp.symbols("gamma epsilon u0 rho0 p0 lambda s")
    I = sp.I
    Aj = sp.Matrix([[0, 1, 0], [-u0 ** 2, 2 * u0, 0], [-eps * u0 ** 3, sp.Rational(3, 2) * eps * u0 ** 2, 0]])
    D = 2 * mu * S
    dl = I * lam * sn * (1 + a * S)
    Mex = (1 - D) * sp.eye(3) - dl * Aj
    q0, h0 = r0 * u0, g_ * p0 / ((g_ - 1) * r0)
    Lm = sp.Matrix([[1, 0, lam / eps * I * sn], [lam * I * sn * h0, 1, lam * I * sn * q0 * g_ / ((g_ - 1) * r0)], [-eps * u0, 1, -1 / (g_ - 1)]])
    Rm = sp.Matrix([[0, 1, 0], [lam * I * sn * q0 * g_ / (g_ - 1) * p0 / r0 ** 2, 0, 1], [-sp.Rational(1, 2) * eps * u0 ** 2, 0, 0]])
    Xs = sp.simplify(Lm.LUsolve(Rm))
    Mim = sp.Matrix([[1, 0, 0], list(Xs.row(0)), list(Xs.row(1))])
    T = sp.Matrix([[1, 0, 0], [u0, 1, 0], [eps * u0 ** 2 / 2, eps * u0, 1 / (g_ - 1)]])
    Gb = sp.simplify(T.inv() * Mim * Mex * T)
    gsc = 1 - D - u0 * dl
    B = sp.Matrix([[0, 1 / eps], [g_ * p0 / r0, u0]])
    A2 = (sp.eye(2) + I * lam * sn * B).inv() * sp.diag(gsc, 1 - D)
    Gexp = sp.Matrix([[gsc, -dl, 0], [0, A2[0, 0], A2[0, 1]], [0, A2[1, 0], A2[1, 1]]])
    check("1D coupled: T^-1 G_cons T = [[g, -delta, 0], [0, (I + i sigma B)^-1 diag(g, 1-D)]]", sp.simplify(Gb - Gexp))
    cc = sp.Symbol("c", positive=True)
    W = sp.diag(1, 1 / (eps * cc))
    BW = sp.simplify((W * B * W.inv()).subs(g_ * p0 / r0, eps * cc ** 2))
    check("1D coupled: W B W^-1 = [[0, c],[c, u0]] (symmetric) with W = diag(1, 1/(eps c)), c^2 = gamma p0/(eps rho0)",
          sp.simplify(BW - sp.Matrix([[0, cc], [cc, u0]])))
    # ---------------- coupled step: block factorisation (2D)
    ux, uy, lx, ly, sx, sy, Sx, Sy, mux, muy, ax_, ay_ = sp.symbols("u_x u_y lambda_x lambda_y s_x s_y S_x S_y mux muy a_x a_y")
    rho, qx, qy, Ev = sp.symbols("rho q_x q_y E")
    k = eps * (qx ** 2 + qy ** 2) / (2 * rho)
    Fx = sp.Matrix([qx, qx ** 2 / rho, qx * qy / rho, k * qx / rho])
    Fy = sp.Matrix([qy, qx * qy / rho, qy ** 2 / rho, k * qy / rho])
    U = [rho, qx, qy, Ev]
    bg = {rho: r0, qx: r0 * ux, qy: r0 * uy}
    Ax = Fx.jacobian(U).subs(bg)
    Ay = Fy.jacobian(U).subs(bg)
    D2 = 2 * mux * Sx + 2 * muy * Sy
    dxe, dye = I * lx * sx * (1 + ax_ * Sx), I * ly * sy * (1 + ay_ * Sy)
    dx_, dy_ = I * lx * sx, I * ly * sy
    Mex2 = (1 - D2) * sp.eye(4) - dxe * Ax - dye * Ay
    h0 = g_ * p0 / ((g_ - 1) * r0)
    dhdp, dhdr = g_ / ((g_ - 1) * r0), -g_ * p0 / ((g_ - 1) * r0 ** 2)
    Lm2 = sp.zeros(4, 4)
    Rm2 = sp.zeros(4, 4)
    Lm2[0, :] = sp.Matrix([[1, 0, 0, lx / eps * I * sx]])
    Rm2[0, 1] = 1
    Lm2[1, :] = sp.Matrix([[0, 1, 0, ly / eps * I * sy]])
    Rm2[1, 2] = 1
    Lm2[2, :] = sp.Matrix([[dx_ * h0, dy_ * h0, 1, (dx_ * r0 * ux + dy_ * r0 * uy) * dhdp]])
    Rm2[2, :] = sp.Matrix([[-(dx_ * r0 * ux + dy_ * r0 * uy) * dhdr, 0, 0, 1]])
    Lm2[3, :] = sp.Matrix([[-eps * ux, -eps * uy, 1, -1 / (g_ - 1)]])
    Rm2[3, 0] = -eps * (ux ** 2 + uy ** 2) / 2
    Xs2 = Lm2.LUsolve(Rm2)
    Mim2 = sp.zeros(4, 4)
    Mim2[0, 0] = 1
    for i in range(3):
        Mim2[i + 1, :] = Xs2.row(i)
    T2 = sp.Matrix([[1, 0, 0, 0], [ux, 1, 0, 0], [uy, 0, 1, 0], [eps * (ux ** 2 + uy ** 2) / 2, eps * ux, eps * uy, 1 / (g_ - 1)]])
    Gb2 = sp.simplify(T2.inv() * Mim2 * Mex2 * T2)
    g2 = 1 - D2 - ux * dxe - uy * dye
    B3 = sp.Matrix([[0, 0, lx * sx / eps], [0, 0, ly * sy / eps], [g_ * p0 / r0 * lx * sx, g_ * p0 / r0 * ly * sy, ux * lx * sx + uy * ly * sy]])
    A3 = (sp.eye(3) + I * B3).inv() * sp.diag(g2, g2, 1 - D2)
    Gexp2 = sp.zeros(4, 4)
    Gexp2[0, 0], Gexp2[0, 1], Gexp2[0, 2] = g2, -dxe, -dye
    for i in range(3):
        for j in range(3):
            Gexp2[i + 1, j + 1] = A3[i, j]
    check("2D coupled (with per-direction dispersion): T^-1 G_cons T = [[g, -delta^T, 0],[0, (I + i B)^-1 diag(g, g, 1-D)]]",
          sp.simplify(Gb2 - Gexp2))
    return res


# ============================================================================================
# brute-force verification
# ============================================================================================
def _rand_feasible_1d(rng, n, nu_max=0.999, s2_span=None):
    out = []
    while len(out) < n:
        nu = rng.uniform(0.0, nu_max) if rng.random() > 0.05 else rng.choice([1e-3, 0.5, 0.95, 0.999])
        lo_s2, hi_s2, _, _ = s2_range_1d(nu)
        kind = rng.random()
        if kind < 0.35:                                   # the practical region
            s2 = rng.uniform(-3.0, 3.0)
        elif kind < 0.55:
            s2 = 0.0
        else:
            s2 = rng.uniform(max(lo_s2, -60.0), min(hi_s2, 60.0))
        if not (lo_s2 <= s2 <= hi_s2):
            continue
        out.append((nu, s2))
    return out


def verify_1d(rng, n_in=3000, n_out=1500, log=print):
    log("1D first-order host: brute force on %d phi points (log-clustered at 0 and pi)" % PHI_1D.size)
    worst_in = -1.0
    worst_in_where = None
    for nu, s2 in _rand_feasible_1d(rng, n_in):
        lo, hi = band_1d(nu, s2)
        for mu in (lo, hi, rng.uniform(lo, hi)):
            r = max_amp_1d(nu, mu, s2) - 1.0
            if r > worst_in:
                worst_in, worst_in_where = r, (nu, s2, mu)
    log(f"  inside  ({3*n_in} points, incl. both exact edges): max(max|G| - 1) = {worst_in:+.3e}  at (nu,s2,mu)={worst_in_where}")
    # outside: mu below mu_min / above mu_max by relative offsets; s2 beyond the feasibility edges
    stats = {}
    for rel in (1e-3, 1e-4):
        mins = []
        for nu, s2 in _rand_feasible_1d(rng, n_out, nu_max=0.99):
            lo, hi = band_1d(nu, s2)
            mins.append(max_amp_1d(nu, lo - rel * max(lo, 1e-2), s2) - 1.0)
            mins.append(max_amp_1d(nu, hi + rel * max(hi, 1e-2), s2) - 1.0)
        stats[rel] = (float(np.min(mins)), float(np.median(mins)), len(mins))
        log(f"  outside (mu_min - {rel:g} max(mu_min,0.01), mu_max + {rel:g} mu_max; {len(mins)} points): "
            f"min(max|G|-1) = {stats[rel][0]:+.3e}, median {stats[rel][1]:+.3e}")
    # s2 beyond the feasibility edges: no mu works
    mins = []
    for nu in np.linspace(0.02, 0.99, 98):
        lo_s2, hi_s2, mlo, mhi = s2_range_1d(nu)
        for s2x, mus in ((hi_s2 + 1e-3 * max(1, abs(hi_s2)), np.linspace(nu * nu, 1, 801)),
                         (lo_s2 - 1e-3 * max(1, abs(lo_s2)), np.linspace(nu * nu, 1, 801))):
            mins.append(min(max_growth_1d(nu, m, s2x) for m in mus))
    log(f"  infeasible s2 (edge +- 1e-3 rel., 801 mu values each): min over (nu, edge) of min_mu max(|G|^2-1) = {min(mins):+.3e}")
    return {"inside_max_resid": worst_in, "inside_where": worst_in_where,
            "outside": {str(k): {"min": v[0], "median": v[1], "n": v[2]} for k, v in stats.items()},
            "infeasible_s2_min_growth": float(min(mins))}


def verify_thresholds(log=print):
    """Closed-form thresholds against brute-force bisection on the grid criterion."""
    def stable(nu, mu, s2):      # |G|^2 - 1 <= 2 TOL  <=>  |G| <= 1 + TOL (to first order)
        return max_growth_1d(nu, mu, s2) <= 2.0 * TOL

    def bis(f, a, b, n=60):       # f(a) True, f(b) False
        for _ in range(n):
            m = 0.5 * (a + b)
            if f(m):
                a = m
            else:
                b = m
        return a

    rows = []
    worst = 0.0
    for nu in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9):
        lw_lo, lw_hi = s2_lw_range(nu)
        lf_lo, lf_hi = s2_lf_range(nu)
        h_lo, h_hi = s2_host_range(nu)
        lo_s2, hi_s2, _, _ = s2_range_1d(nu)
        bf = {
            "lw_hi": bis(lambda s: stable(nu, nu * nu, s), 0.0, 10.0),
            "lw_lo": -bis(lambda s: stable(nu, nu * nu, -s), 0.0, 20.0),
            "lf_hi": bis(lambda s: stable(nu, 1.0, s), 0.0, 40.0),
            "lf_lo": -bis(lambda s: stable(nu, 1.0, -s), 0.0, 40.0),
            "host_hi": bis(lambda s: stable(nu, nu, s), 0.0, 60.0),
            "host_lo": -bis(lambda s: stable(nu, nu, -s), 0.0, 60.0),
        }
        ex = {"lw_hi": lw_hi, "lw_lo": lw_lo, "lf_hi": lf_hi, "lf_lo": lf_lo, "host_hi": h_hi, "host_lo": h_lo}
        d = {k: abs(bf[k] - ex[k]) for k in ex}
        rel = {k: d[k] / max(1.0, abs(ex[k])) for k in ex}
        ok = all(rel[k] <= THRESH_RES[k] for k in ex)
        worst = max(worst, max(rel[k] / THRESH_RES[k] for k in ex))
        rows.append({"nu": nu, "exact": ex, "brute_force": bf, "abs_diff": d, "within_resolution": ok})
        log(f"  nu={nu}: " + "  ".join(f"{k}={ex[k]:+.6f}(bf {bf[k]:+.6f})" for k in ex))
    log("  brute-force resolution is set by the order of contact at the threshold (growth ~ delta^p): "
        "lw_hi p=3 (contact at S->0), lf_* p=2 (contact at S->1), host_*, lw_lo p=1 (interior tangency)")
    log(f"  max (relative diff / expected resolution) = {worst:.2f}  (<= 1 required)")
    return {"rows": rows, "expected_resolution": THRESH_RES, "max_diff_over_resolution": worst, "passed": worst <= 1.0}


# relative resolution of the brute-force threshold search at tolerance 1e-12 (see verify_thresholds)
THRESH_RES = {"lw_hi": 2e-3, "lw_lo": 1e-7, "lf_hi": 1e-4, "lf_lo": 1e-4, "host_hi": 1e-7, "host_lo": 1e-7}


def _rand_in_K2(rng, nux, nuy, n):
    out = []
    nt = abs(nux) + abs(nuy)
    tries = 0
    while len(out) < n and tries < 200 * n:
        tries += 1
        r = rng.random()
        if r < 0.3:            # random point on the long-wave curve inside K
            tau = rng.uniform(0, 1)
            m = (nux * nux / tau if nux else rng.uniform(0, 1), nuy * nuy / (1 - tau) if nuy else rng.uniform(0, 1))
        elif r < 0.5:          # on the sum line
            x = rng.uniform(0, 1)
            m = (x, 1 - x)
        else:
            m = (rng.uniform(0, 1), rng.uniform(0, 1))
        if in_K2(m[0], m[1], nux, nuy):
            out.append(m)
    return out


def verify_2d(rng, n_nu=120, n_pts=8, log=print):
    log("2D first-order host: brute force on %d (phi_x, phi_y) points" % PHI_2D_X.size)
    worst_in, where_in = -1.0, None
    worst_box, where_box = -1.0, None
    worst_half = -1.0
    out_lw, out_sum = [], []
    for _ in range(n_nu):
        if rng.random() < 0.15:
            nux, nuy = rng.choice([0.0, rng.uniform(0, 0.99)]), 0.0
        else:
            nt = rng.uniform(0.0, 0.995)
            th = rng.uniform(0, np.pi / 2)
            w = math.cos(th) / (math.cos(th) + math.sin(th))
            nux, nuy = nt * w, nt * (1 - w)
        if rng.random() < 0.5:
            nux, nuy = nuy, nux
        for m in _rand_in_K2(rng, nux, nuy, n_pts):
            r = max_amp_2d(nux, nuy, m[0], m[1]) - 1
            if r > worst_in:
                worst_in, where_in = r, (nux, nuy, m)
        bx = box_2d(nux, nuy, wx=rng.uniform(0, 1))
        for m in ((bx[0], bx[2]), (bx[0], bx[3]), (bx[1], bx[2]), (bx[1], bx[3])):
            r = max_amp_2d(nux, nuy, m[0], m[1]) - 1
            if r > worst_box:
                worst_box, where_box = r, (nux, nuy, m)
        bh = box_2d_half(nux, nuy)
        if bh is not None:
            for m in ((bh[0], bh[2]), (bh[0], bh[3]), (bh[1], bh[2]), (bh[1], bh[3])):
                worst_half = max(worst_half, max_amp_2d(nux, nuy, m[0], m[1]) - 1)
        # outside: shrink a point of the long-wave curve by 1e-3 (towards 0), push a sum-line point out by 1e-3
        if nux > 0.02 and nuy > 0.02 and nux + nuy < 0.98:
            tau = rng.uniform(0.2, 0.8)
            m = (nux * nux / tau, nuy * nuy / (1 - tau))
            if m[0] + m[1] < 1:
                out_lw.append(max_amp_2d(nux, nuy, m[0] * (1 - 1e-3), m[1] * (1 - 1e-3), refine=True) - 1)
        x = rng.uniform(0.0, 1.0)
        m = (x, 1 - x)
        if in_K2(m[0], m[1], nux, nuy):
            out_sum.append(max_amp_2d(nux, nuy, m[0] * (1 + 1e-3), m[1] * (1 + 1e-3)) - 1)
    log(f"  random points in K (incl. both boundary pieces): max(max|G|-1) = {worst_in:+.3e} at {where_in}")
    log(f"  corners of box_2d (random split w):               max(max|G|-1) = {worst_box:+.3e} at {where_box}")
    log(f"  corners of the [nu_d nt, 1/2] box (when nonempty): max(max|G|-1) = {worst_half:+.3e}")
    log(f"  outside, long-wave curve scaled by (1-1e-3): min(max|G|-1) = {min(out_lw):+.3e} over {len(out_lw)} points")
    log(f"  outside, sum line scaled by (1+1e-3):        min(max|G|-1) = {min(out_sum):+.3e} over {len(out_sum)} points")
    # previously established facts
    per_dir = max(max_amp_2d(n, n, n * n, n * n) - 1 for n in (0.1, 0.2, 0.3, 0.4, 0.45))
    log(f"  per-direction 1D bound mu_d = nu_d^2 at nu_x = nu_y: max|G|-1 up to {per_dir:+.3e} (unstable, LW functional = 2)")
    # independent numerical boundary by ray casting against the closed form
    dev = 0.0
    for nux, nuy in ((0.2, 0.2), (0.4, 0.1), (0.6, 0.2), (0.3, 0.0), (0.05, 0.7), (0.45, 0.45)):
        lo = box_2d(nux, nuy)
        c = (0.5 * (lo[0] + lo[1]), 0.5 * (lo[2] + lo[3]))
        for p in np.linspace(0, 2 * np.pi, 90, endpoint=False):
            d = (math.cos(p), math.sin(p))
            t_num = ray_exit_2d(c, d, nux, nuy)
            a_, b_ = 0.0, 4.0
            for _ in range(100):
                mm = 0.5 * (a_ + b_)
                if in_K2(c[0] + mm * d[0], c[1] + mm * d[1], nux, nuy):
                    a_ = mm
                else:
                    b_ = mm
            dev = max(dev, abs(t_num - a_))
    log(f"  ray-cast numerical boundary vs closed form (6 cases x 90 rays): max |distance| = {dev:.2e}")
    return {"inside_max_resid": worst_in, "box_max_resid": worst_box, "half_box_max_resid": worst_half,
            "outside_lw_min": float(min(out_lw)), "outside_sum_min": float(min(out_sum)),
            "per_direction_1d_bound_growth": per_dir, "raycast_boundary_max_distance": dev}


def verify_3d_spotcheck(rng, n=40, log=print):
    """K_d = {mu >= 0: sum mu_d <= 1, sum nu_d^2/mu_d <= 1} for d = 3 (same proof); coarse spot check."""
    p = np.concatenate([np.geomspace(1e-4, 0.1, 6), np.linspace(0.1, np.pi - 0.1, 22), np.pi - np.geomspace(1e-4, 0.1, 6), [np.pi]])
    P = np.concatenate([-p[::-1], [0.0], p])
    PX, PY, PZ = np.meshgrid(P, P, P, indexing="ij")
    worst = -1.0
    for _ in range(n):
        nu = rng.dirichlet([1, 1, 1]) * rng.uniform(0, 0.99)
        lo = nu * nu.sum()
        w = rng.dirichlet([1, 1, 1])
        hi = lo + w * (1 - nu.sum() ** 2)
        for corner in ((lo, lo), (hi, hi), (lo, hi)):
            m = np.where(rng.random(3) < 0.5, corner[0], corner[1])
            G = 1 - 2 * (m[0] * np.sin(PX / 2) ** 2 + m[1] * np.sin(PY / 2) ** 2 + m[2] * np.sin(PZ / 2) ** 2) \
                - 1j * (nu[0] * np.sin(PX) + nu[1] * np.sin(PY) + nu[2] * np.sin(PZ))
            worst = max(worst, float(np.abs(G).max()) - 1)
    log(f"  3D spot check of the d-dimensional box (corners, {n} random nu): max(max|G|-1) = {worst:+.3e}")
    return worst


def verify_coupled_1d(rng, n=1500, log=print):
    log("coupled first-order IMEX, 1D (Picard-converged), spectral radius on the phi grid")
    worst_in, where = -1.0, None
    for nu, s2 in _rand_feasible_1d(rng, n):
        lo, hi = band_1d(nu, s2)
        M = 10.0 ** rng.uniform(-6.0, 0.0)
        for mu in (lo, hi, rng.uniform(lo, hi)):
            r = coupled_radius_1d(nu, mu, s2, M=M) - 1.0
            if r > worst_in:
                worst_in, where = r, (nu, s2, mu, M)
    log(f"  inside the explicit band ({3*n} points, M log-uniform in [1e-6, 1], s2 over the feasible range): max(rho-1) = {worst_in:+.3e} at {where}")
    # stagnation u0 = 0 (nu = 0) with acoustic Courant number up to 1e6
    worst_stag = max(coupled_radius_1d(0.0, mu, 0.0, acfl=ca) - 1 for mu in (0.0, 0.3, 1.0) for ca in (1e-2, 1.0, 1e2, 1e6))
    log(f"  stagnation nu=0, mu in {{0, 0.3, 1}}, c dt/dx in [1e-2, 1e6]: max(rho-1) = {worst_stag:+.3e}")
    # outside: entropy eigenvalue g is an exact eigenvalue -> growth for every M
    mins = []
    for nu, s2 in _rand_feasible_1d(rng, n // 3, nu_max=0.99):
        lo, hi = band_1d(nu, s2)
        M = 10.0 ** rng.uniform(-6.0, 0.0)
        mins.append(coupled_radius_1d(nu, lo - 1e-3 * max(lo, 1e-2), s2, M=M) - 1)
        mins.append(coupled_radius_1d(nu, hi + 1e-3 * hi, s2, M=M) - 1)
    log(f"  outside (mu_min - 1e-3 max(mu_min, 0.01), mu_max (1 + 1e-3)): min(rho-1) = {min(mins):+.3e} over {len(mins)} points")
    # independent cross-check: direct conservative 3x3 eigenvalues vs block formula (moderate M)
    dev = 0.0
    for _ in range(300):
        nu = rng.uniform(0.05, 0.98)
        s2 = rng.uniform(-3, 0.75 * (1 - nu * nu))
        mu = rng.uniform(nu * nu, 1)
        M = 10 ** rng.uniform(-3, 0)
        ph = rng.uniform(0.01, np.pi - 0.01)
        ev = np.sort_complex(np.linalg.eigvals(coupled_cons_1d(ph, nu, M, mu, s2)))
        s, S = math.sin(ph), math.sin(ph / 2) ** 2
        g = 1 - 2 * mu * S - 1j * nu * s * (1 + 2 / 3 * s2 * S)
        e1, e2 = eig2(*acoustic_block(nu / M * s, nu * s, g, 1 - 2 * mu * S))
        evb = np.sort_complex(np.array([g, e1, e2]))
        dev = max(dev, float(np.max(np.abs(ev - evb))))
    log(f"  direct conservative 3x3 eigenvalues vs block formula (300 samples, M in [1e-3,1]): max |diff| = {dev:.2e}")
    # Mach-uniformity table on a grid
    table = []
    Ms = [1.0, 0.3, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    for nu in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        for s2 in (0.0, s2_full_band_range(nu)[1], -3.0):
            lo, hi = band_1d(nu, s2)
            row = {"nu": nu, "s2": s2, "mu_min": lo, "mu_max": hi}
            for M in Ms:
                row[f"M={M:g}"] = max(coupled_radius_1d(nu, m, s2, M=M) for m in np.linspace(lo, hi, 7)) - 1
            table.append(row)
    worst_tab = max(max(v for k, v in r.items() if k.startswith("M=")) for r in table)
    log(f"  Mach table (6 nu x 3 s2 x 8 M x 7 mu): max(rho-1) = {worst_tab:+.3e}")
    return {"inside_max_resid": worst_in, "inside_where": where, "stagnation_max_resid": worst_stag,
            "outside_min_growth": float(min(mins)), "cons_vs_block_max_diff": dev, "mach_table": table}


def verify_picard(rng, log=print):
    """Production setting: R_p lagged Picard iterations (imex1.hpp: picard = 2)."""
    log("coupled 1D step with R_p lagged Picard iterations (h, k lagged; p^(0) = p^n)")
    dev = 0.0
    for _ in range(200):
        nu = rng.uniform(0.05, 0.98)
        mu = rng.uniform(nu * nu, 1)
        M = 10 ** rng.uniform(-3, 0)
        ph = rng.uniform(0.01, np.pi - 0.01)
        K = int(rng.integers(1, 5))
        ev = np.sort_complex(np.linalg.eigvals(coupled_cons_1d(ph, nu, M, mu, 0.0, picard=K)))
        s, S = math.sin(ph), math.sin(ph / 2) ** 2
        g = 1 - 2 * mu * S - 1j * nu * s
        e1, e2 = eig2(*acoustic_block(nu / M * s, nu * s, g, 1 - 2 * mu * S, picard=K))
        dev = max(dev, float(np.max(np.abs(ev - np.sort_complex(np.array([g, e1, e2]))))))
    log(f"  closed-form lagged-Picard block vs direct conservative iteration (200 samples): max |eig diff| = {dev:.2e}")
    Ms = np.geomspace(1e-6, 1.0, 37)
    out = {"cons_vs_block_max_diff": dev}
    phi = PHI_1D[::4]
    for K in (1, 2, 3, 4):
        worst, where = -1.0, None
        for nu in np.linspace(0.02, 0.99, 34):
            for mu in np.linspace(nu * nu, 1.0, 9):
                for M in Ms[::2]:
                    r = coupled_radius_1d(nu, mu, 0.0, M=M, picard=K, phi=phi) - 1
                    if r > worst:
                        worst, where = r, (float(nu), float(mu), float(M))
        out[f"R_p={K}"] = {"max_resid": worst, "where": where}
        log(f"  R_p={K}: max(rho-1) over nu in [0.02,0.99], mu in [nu^2,1], M in [1e-6,1] = {worst:+.3e} at (nu,mu,M)={where}")
    # R_p = 2: largest stable mu (over M in [1e-6, 1]) where it is below 1
    cap = []
    for nu in (0.75, 0.77, 0.78, 0.8, 0.85, 0.9, 0.95, 0.99):
        def ok(m):
            return all(coupled_radius_1d(nu, m, 0.0, M=M, picard=2) <= 1 + TOL for M in Ms)
        if ok(1.0):
            cap.append({"nu": nu, "mu_max_Rp2": 1.0})
            continue
        lo, hi = nu, 1.0
        for _ in range(45):
            mm = 0.5 * (lo + hi)
            lo, hi = (mm, hi) if ok(mm) else (lo, mm)
        worst = max(coupled_radius_1d(nu, 1.0, 0.0, M=M, picard=2) for M in Ms) - 1
        cap.append({"nu": nu, "mu_max_Rp2": lo, "growth_at_mu_1": worst})
    for c in cap:
        log(f"  R_p=2, nu={c['nu']}: largest stable mu = {c['mu_max_Rp2']:.6f}" + (f"  (growth at mu=1: {c['growth_at_mu_1']:+.2e}/step, at M=1)" if 'growth_at_mu_1' in c else ""))
    out["Rp2_mu_cap"] = cap
    return out


def coupled_matrix_1d(phi, nu, M, mu, s2=0.0):
    """Full 3x3 amplification matrix of the coupled 1D step in the (rho, w, p/(eps c)) basis (u0 = 1)."""
    s, S = math.sin(phi), math.sin(phi / 2) ** 2
    D = 2 * mu * S
    dl = 1j * nu * s * (1 + 2 / 3 * s2 * S)
    g = 1 - D - dl
    a11, a12, a21, a22 = acoustic_block(nu / M * abs(s), nu * s, g, 1 - D)
    return np.array([[g, -dl, 0], [0, a11, a12], [0, a21, a22]], complex)


def verify_transient(log=print):
    """Transient growth sup_n ||G^n||_2 of the (non-normal) coupled 1D step: matrix powers by repeated
    squaring at log-spaced n up to 40/eps^2 steps, phi = eps and pi - eps (band edges included)."""
    worst, where = 0.0, None
    rows = []
    for nu in (0.5, 0.9):
        for M in (1.0, 1e-2, 1e-4):
            for mu in (nu * nu, nu, 1.0):
                for eps in (1e-1, 1e-2, 1e-3):
                    for phi in (eps, math.pi - eps, 1.0, 2.0):
                        G = coupled_matrix_1d(phi, nu, M, mu)
                        N = int(min(4e7, 40.0 / eps ** 2))
                        ns = np.unique(np.geomspace(1, N, 160).astype(np.int64))
                        mx = max(float(np.linalg.norm(np.linalg.matrix_power(G, int(n)), 2)) for n in ns)
                        rows.append([nu, M, mu, phi, mx])
                        if mx > worst:
                            worst, where = mx, (nu, M, mu, phi)
    log(f"  sup_n ||G^n||_2 (rho, w, p/(eps c) basis; n up to 40/eps^2, eps down to 1e-3, band edges incl.): "
        f"max = {worst:.3f} at (nu, M, mu, phi) = {where}")
    return {"max_sup_norm": worst, "where": where, "rows": rows}


def mu_cap_picard2_1d(nu):
    """Conservative mu cap for the production 2-Picard host, 1D (mirrors bands_first_order.hpp)."""
    return 1.0 if abs(nu) <= 0.77 else 0.994


def sum_cap_picard2_2d(nt):
    """Conservative cap on mu_x + mu_y for the production 2-Picard host, 2D (mirrors bands_first_order.hpp)."""
    return 1.0 - min(0.006, 0.0125 * abs(nt))


_P2D_COARSE = np.concatenate([[0.0], np.geomspace(1e-5, 0.05, 10), np.linspace(0.05, np.pi - 0.05, 60),
                              np.pi - np.geomspace(1e-5, 0.05, 14), [np.pi]])
_P2X, _P2Y = np.meshgrid(_P2D_COARSE, np.concatenate([-_P2D_COARSE[::-1], _P2D_COARSE[1:]]))


def _rad2_coarse(lam, th, M, mx, my, picard):
    g, e1, e2 = coupled_eigs_2d(_P2X, _P2Y, lam, th, M, mx, my, picard=picard)
    return float(max(np.abs(g).max(), np.abs(e1).max(), np.abs(e2).max()))


def measure_picard2_caps(quick=False, log=print):
    """Largest stable mu (1D) and largest stable box-corner sum (2D, worst over angle and split) of the
    linearised coupled step with 2 lagged Picard iterations, over M in [1e-6, 1] (numerical)."""
    t0 = time.time()
    Ms = np.geomspace(1e-6, 1.0, 19 if quick else 37)
    phi = PHI_1D[::2]

    def ok1(nu, m):
        return all(coupled_radius_1d(nu, m, 0.0, M=M, picard=2, phi=phi) <= 1 + TOL for M in Ms[::-1])

    rows1 = []
    nus = [0.76, 0.77, 0.78, 0.8, 0.85, 0.9, 0.95, 0.99, 0.993, 0.996] if quick else \
        list(np.round(np.arange(0.76, 0.99001, 0.01), 4)) + [0.993, 0.996]
    for nu in nus:
        if not ok1(nu, nu * nu):
            rows1.append([float(nu), None])
            continue
        if ok1(nu, 1.0):
            rows1.append([float(nu), 1.0])
            continue
        lo, hi = nu * nu, 1.0
        for _ in range(36):
            mm = 0.5 * (lo + hi)
            lo, hi = (mm, hi) if ok1(nu, mm) else (lo, mm)
        rows1.append([float(nu), lo])
    host_bad = [nu for nu in (0.994, 0.995, 0.996, 0.997, 0.998, 0.999) if not ok1(nu, nu)]
    M2 = [1.0, 0.85, 0.7, 0.5, 0.3, 0.1, 1e-2, 1e-4]
    rows2 = []
    nts = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95] if quick else [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    for nt in nts:
        worst, arg = 1.0, None
        for th_deg in ((0, 45) if quick else (0, 10, 20, 30, 45)):
            th = math.radians(th_deg)
            lam = nt / (math.cos(th) + math.sin(th))
            nx, ny = lam * math.cos(th), lam * math.sin(th)
            for w in ((0.0, 0.5, 1.0) if quick else (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)):
                def ok(s):
                    mx, my = nx * nt + w * (s - nt * nt), ny * nt + (1 - w) * (s - nt * nt)
                    return all(_rad2_coarse(lam, th, M, mx, my, 2) <= 1 + TOL for M in M2)
                if ok(1.0):
                    continue
                lo, hi = nt * nt, 1.0
                for _ in range(26):
                    mm = 0.5 * (lo + hi)
                    lo, hi = (mm, hi) if ok(mm) else (lo, mm)
                if lo < worst:
                    worst, arg = lo, (th_deg, w)
        rows2.append([float(nt), worst, arg[0] if arg else None, arg[1] if arg else None])
    for r in rows1:
        log(f"  1D R_p=2: nu={r[0]:.3f}: largest stable mu = {r[1] if r[1] is None else round(r[1], 6)}")
    log(f"  1D R_p=2: host mu = nu itself unstable (M = 1) for nu in {host_bad}")
    for r in rows2:
        log(f"  2D R_p=2: nt={r[0]:.2f}: largest stable corner sum = {r[1]:.6f} (worst theta, w = {r[2]}, {r[3]})")
    log(f"  ({time.time()-t0:.0f} s)")
    return {"rows_1d": rows1, "rows_2d": rows2, "host_unstable_nu": host_bad}


def verify_picard2_caps(rng, quick=False, log=print):
    """The conservative caps (mu_cap_picard2_1d, sum_cap_picard2_2d) are stable with 2 Picard iterations."""
    Ms = np.geomspace(1e-6, 1.0, 13 if quick else 25)
    phi = PHI_1D[::2]
    worst1 = -1.0
    for nu in np.linspace(0.0, 0.997, 120 if quick else 400):
        cap = mu_cap_picard2_1d(nu)
        if nu * nu > cap:
            continue
        for mu in (nu * nu, 0.5 * (nu * nu + cap), cap):
            worst1 = max(worst1, max(coupled_radius_1d(nu, mu, 0.0, M=M, picard=2, phi=phi) for M in Ms) - 1)
    log(f"  1D: mu in [nu^2, mu_cap_picard2_1d(nu)], nu in [0, 0.997], M in [1e-6,1]: max(rho-1) = {worst1:+.3e}")
    M2 = [1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 1e-2, 1e-4, 1e-6]
    worst2 = -1.0
    for nt in ((0.05, 0.3, 0.6, 0.9, 0.99) if quick else (0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 0.99)):
        for th_deg in ((0, 30, 90) if quick else (0, 10, 30, 45, 70, 90)):
            th = math.radians(th_deg)
            lam = nt / (math.cos(th) + math.sin(th))
            nx, ny = lam * math.cos(th), lam * math.sin(th)
            for w in ((0.0, 0.5, 1.0) if quick else (0.0, 0.25, 0.5, 0.75, 1.0)):
                b = box_2d(nx, ny, w, sum_cap_picard2_2d(nt))
                pts = [(b[0], b[2]), (b[0], b[3]), (b[1], b[2]), (b[1], b[3]),
                       (rng.uniform(b[0], b[1]), rng.uniform(b[2], b[3]))]
                for (mx, my) in pts:
                    worst2 = max(worst2, max(_rad2_coarse(lam, th, M, mx, my, 2) for M in M2) - 1)
    log(f"  2D: box_2d(.., sum_cap_picard2_2d(nt)) corners + interior, angles 0..90, splits 0..1, M in [1e-6,1]: max(rho-1) = {worst2:+.3e}")
    return {"max_resid_1d": worst1, "max_resid_2d": worst2}


def verify_coupled_2d(rng, log=print):
    log("coupled first-order IMEX, 2D (square cells, |u|=1 at angle theta), spectral radius on a 2D phi grid")
    p = np.concatenate([[0.0], np.geomspace(1e-5, 0.05, 12), np.linspace(0.05, np.pi - 0.05, 90), np.pi - np.geomspace(1e-5, 0.05, 12), [np.pi]])
    PX, PY = np.meshgrid(p, np.concatenate([-p[::-1], p[1:]]))
    worst_in, where = -1.0, None
    worst_box = -1.0
    mins = []
    rows = []
    for th_deg in (0.0, 15.0, 30.0, 45.0, 60.0, 90.0):
        th = math.radians(th_deg)
        for lam in (0.3, 0.6, 1.0 / (math.cos(th) + math.sin(th)) * 0.98):
            nux, nuy = lam * math.cos(th), lam * math.sin(th)
            bx = box_2d(nux, nuy)
            pts = [(bx[0], bx[2]), (bx[0], bx[3]), (bx[1], bx[2]), (bx[1], bx[3])] + _rand_in_K2(rng, nux, nuy, 4)
            for M in (1.0, 1e-2, 1e-4, 1e-6):
                wr = -1.0
                for (mx, my) in pts:
                    g, e1, e2 = coupled_eigs_2d(PX, PY, lam, th, M, mx, my)
                    r = float(max(np.abs(g).max(), np.abs(e1).max(), np.abs(e2).max())) - 1
                    wr = max(wr, r)
                    if r > worst_in:
                        worst_in, where = r, (th_deg, lam, M, mx, my)
                rows.append({"theta_deg": th_deg, "lam": lam, "nu_x": nux, "nu_y": nuy, "M": M, "max_resid": wr})
                # outside: below the long-wave curve
                if nux > 1e-9 and nuy > 1e-9:
                    mo = (bx[0] * (1 - 1e-3), bx[2] * (1 - 1e-3))
                    g, e1, e2 = coupled_eigs_2d(PX, PY, lam, th, M, *mo)
                    mins.append(float(max(np.abs(g).max(), np.abs(e1).max(), np.abs(e2).max())) - 1)
                mo = (bx[1] * (1 + 1e-3), bx[3] * (1 + 1e-3))
                g, e1, e2 = coupled_eigs_2d(PX, PY, lam, th, M, *mo)
                mins.append(float(max(np.abs(g).max(), np.abs(e1).max(), np.abs(e2).max())) - 1)
    log(f"  box corners + random points of K, 6 angles x 3 CFL x 4 Mach: max(rho-1) = {worst_in:+.3e} at {where}")
    log(f"  outside (box corners scaled by 1 -+ 1e-3): min(rho-1) = {min(mins):+.3e} over {len(mins)} points")
    dev = 0.0
    for _ in range(150):
        th = rng.uniform(0, np.pi / 2)
        lam = rng.uniform(0.05, 0.95) / (math.cos(th) + math.sin(th))
        nux, nuy = lam * math.cos(th), lam * math.sin(th)
        bx = box_2d(nux, nuy, rng.uniform(0, 1))
        mx, my = rng.uniform(bx[0], bx[1]), rng.uniform(bx[2], bx[3])
        M = 10 ** rng.uniform(-2.5, 0)
        phx, phy = rng.uniform(-np.pi, np.pi, 2)
        K = None if rng.random() < 0.5 else int(rng.integers(1, 4))
        ev = np.sort_complex(np.linalg.eigvals(coupled_cons_2d(phx, phy, lam, th, M, mx, my, picard=K)))
        g, e1, e2 = coupled_eigs_2d(np.array(phx), np.array(phy), lam, th, M, mx, my, picard=K)
        evb = np.sort_complex(np.array([complex(g), complex(g), complex(e1), complex(e2)]))
        dev = max(dev, float(np.max(np.abs(ev - evb))))
    log(f"  direct conservative 4x4 eigenvalues (converged and lagged Picard) vs block formula: max |diff| = {dev:.2e}")
    worst2 = -1.0
    for th_deg in (0.0, 30.0, 45.0):
        th = math.radians(th_deg)
        for nt in (0.4, 0.75, 0.95):
            lam = nt / (math.cos(th) + math.sin(th))
            nux, nuy = lam * math.cos(th), lam * math.sin(th)
            bx = box_2d(nux, nuy)
            for (mx, my) in ((bx[0], bx[2]), (bx[1], bx[3]), (bx[0], bx[3]), (bx[1], bx[2])):
                for M in (1.0, 0.3, 1e-2):
                    g, e1, e2 = coupled_eigs_2d(PX, PY, lam, th, M, mx, my, picard=2)
                    worst2 = max(worst2, float(max(np.abs(g).max(), np.abs(e1).max(), np.abs(e2).max())) - 1)
    log(f"  2D with R_p=2 at the box corners (3 angles x 3 CFL x 3 Mach): max(rho-1) = {worst2:+.3e}")
    return {"inside_max_resid": worst_in, "inside_where": where, "outside_min_growth": float(min(mins)),
            "cons_vs_block_max_diff": dev, "Rp2_box_corners_max_resid": worst2, "rows": rows}


# ============================================================================================
# tables
# ============================================================================================
def _num(x):
    return None if (x is None or not math.isfinite(x)) else float(x)


def write_json(name, obj):
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = os.path.join(TABLE_DIR, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)
    return path


CONVENTIONS = {
    "nu": "a dt/dx (frozen material-speed Courant number, |nu| is used)",
    "mu": "s_eff dt/dx: face diffusion number; flux F = (f_L+f_R)/2 - (dx/dt) mu (q_R-q_L)/2 + c1 s2 B2",
    "s2": "dispersion channel, c1 = -1/6, B2 = (f_{i+2}-f_{i+1}-f_i+f_{i-1})/2",
    "G_1d": "1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S],  S = sin^2(phi/2)",
    "G_2d": "1 - 2 mu_x S_x - 2 mu_y S_y - i (nu_x sin phi_x + nu_y sin phi_y)",
    "stability": "max over phi of |G| <= 1 (von Neumann, frozen coefficients)",
}


def make_tables(log=print):
    t0 = time.time()
    # 1D band on a regular (nu, s2) grid
    rows = []
    for nu in np.round(np.linspace(0.0, 1.0, 51), 12):
        for s2 in np.round(np.linspace(-8.0, 8.0, 65), 12):
            lo, hi = band_1d(nu, s2)
            rows.append([float(nu), float(s2), _num(lo), _num(hi)])
    # 1D band on a feasibility-adapted grid: s2 = s2_lo + t (s2_hi - s2_lo)
    rows2 = []
    for nu in np.round(np.linspace(0.01, 0.99, 99), 12):
        lo_s2, hi_s2, _, _ = s2_range_1d(nu)
        for t in [0.001] + list(np.linspace(0.05, 0.95, 19)) + [0.999]:
            s2 = lo_s2 + t * (hi_s2 - lo_s2)
            lo, hi = band_1d(nu, s2)
            rows2.append([float(nu), float(s2), _num(lo), _num(hi)])
    p1 = write_json("first_order_1d_band.json", {
        "description": "Exact admissible diffusion-number interval [mu_min, mu_max] of the 1D first-order host "
                       "for given (nu, s2); null = empty (infeasible).  'rows': regular grid; 'rows_adapted': "
                       "s2 = s2_lo(nu) + t (s2_hi(nu) - s2_lo(nu)), t = 0.001, 0.05, 0.10, ..., 0.95, 0.999 "
                       "(the exact edges t = 0, 1, where the band collapses to the point mu*, are in "
                       "first_order_1d_thresholds.json; there the edge values have square-root sensitivity).",
        "generated_by": "learned_dissipation/bands/first_order.py (band_1d)",
        "conventions": CONVENTIONS, "columns": ["nu", "s2", "mu_min", "mu_max"],
        "rows": rows, "rows_adapted": rows2})
    # thresholds
    th = []
    for nu in np.round(np.linspace(0.0, 1.0, 101), 12):
        r = s2_range_1d(nu)
        lw, lf, fb, hs = s2_lw_range(nu), s2_lf_range(nu), s2_full_band_range(nu), s2_host_range(nu)
        th.append([float(nu), _num(r[0]), _num(r[1]), _num(r[2]), _num(r[3]), _num(lw[0]), _num(lw[1]),
                   _num(lf[0]), _num(lf[1]), _num(fb[0]), _num(fb[1]), _num(hs[0]), _num(hs[1])])
    p2 = write_json("first_order_1d_thresholds.json", {
        "description": "Per-nu thresholds of the 1D first-order host (exact): feasible s2-range [s2_lo, s2_hi] and the "
                       "collapse values mu* of the band at its ends; s2-ranges where mu_min = nu^2 (lw), mu_max = 1 (lf), "
                       "the full band [nu^2,1] is admissible (full), and the host mu = nu is admissible (host). "
                       "null = unbounded.",
        "generated_by": "learned_dissipation/bands/first_order.py",
        "formulas": {
            "lw": "[-3(1+sqrt(1-nu^2)), 3/4 (1-nu^2)]",
            "lf": "[-3/2 (1+1/nu), 3/2 (1/nu-1)]",
            "s2_hi": "fold: nu = mu*(3mu*-2)/(2mu*-1)^(3/2), s2_hi = 3 mu*(1-mu*)/(3mu*-2), mu* in (2/3,1)",
            "s2_lo": "nu >= nu_A = sqrt((sqrt5-1)/2): -3(1+sqrt(1-nu^2)) (mu* = nu^2); nu < nu_A: fold "
                     "nu = mu*(2-3mu*)/(2mu*-1)^(3/2), s2_lo = 3 mu*(1-mu*)/(3mu*-2), mu* in [(sqrt5-1)/2, 2/3)",
            "host": "parametric in S: nu = 1/(1+Q), Q = 4(1-S)^2(2S-1)/(3S-2)^2, s2 = 3(1-2S)/(S(3S-2)); "
                    "S in (1/2,2/3) upper, (2/3,1) lower"},
        "conventions": CONVENTIONS,
        "columns": ["nu", "s2_lo", "s2_hi", "mu_star_at_s2_lo", "mu_star_at_s2_hi", "s2_lw_lo", "s2_lw_hi",
                    "s2_lf_lo", "s2_lf_hi", "s2_full_lo", "s2_full_hi", "s2_host_lo", "s2_host_hi"],
        "rows": th})
    # 2D boxes
    rows3 = []
    grid = np.round(np.linspace(0.0, 1.0, 21), 12)
    for nux in grid:
        for nuy in grid:
            if nux + nuy > 1.0 + 1e-12:
                continue
            b = box_2d(nux, nuy)
            bh = box_2d_half(nux, nuy)
            rows3.append([float(nux), float(nuy)] + [float(v) for v in b] + ([float(v) for v in bh] if bh else [None] * 4))
    p3 = write_json("first_order_2d_box.json", {
        "description": "2D first-order host (s2 = 0). Exact stable set K = {mu_x,mu_y >= 0, mu_x+mu_y <= 1, "
                       "nu_x^2/mu_x + nu_y^2/mu_y <= 1}. box_2d (w_x = 1/2): lo_d = |nu_d|(|nu_x|+|nu_y|), "
                       "hi_d = lo_d + (1-(|nu_x|+|nu_y|)^2)/2.  half box: [nu_d nt, 1/2] (null if empty).",
        "generated_by": "learned_dissipation/bands/first_order.py (box_2d, box_2d_half)",
        "conventions": CONVENTIONS,
        "columns": ["nu_x", "nu_y", "lo_x", "hi_x", "lo_y", "hi_y", "half_lo_x", "half_hi_x", "half_lo_y", "half_hi_y"],
        "rows": rows3})
    log(f"  wrote {os.path.relpath(p1)}, {os.path.relpath(p2)}, {os.path.relpath(p3)}  ({time.time()-t0:.1f} s)")


# ============================================================================================
# figures
# ============================================================================================
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for sp_ in ("top", "right"):
        ax.spines[sp_].set_visible(False)
    for sp_ in ("left", "bottom"):
        ax.spines[sp_].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def make_figures(log=print, caps=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIG_DIR, exist_ok=True)
    # --- 1D admissible sets in (s2, mu)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for k, nu in enumerate((0.2, 0.4, 0.6, 0.8, 0.95)):
        lo_s2, hi_s2, _, _ = s2_range_1d(nu)
        s = np.linspace(lo_s2, hi_s2, 900)
        b = np.array([band_1d(nu, x) for x in s])
        ok = np.isfinite(b[:, 0])
        s, b = np.concatenate([[lo_s2], s[ok], [hi_s2]]), np.concatenate([[b[ok][0]], b[ok], [b[ok][-1]]])
        ax.fill_between(s, b[:, 0], b[:, 1], color=PAL[k], alpha=0.18, lw=0)
        ax.plot(np.concatenate([s, s[::-1], s[:1]]), np.concatenate([b[:, 0], b[::-1, 1], b[:1, 0]]),
                color=PAL[k], lw=1.6, label=f"nu = {nu}")
        ax.plot([0], [nu], marker="o", ms=4, color=PAL[k])
    ax.axvspan(-3, 0, color="#efefef", zorder=0)
    ax.text(-1.5, 1.008, "s2 in [-3, 0]: band [nu^2, 1]", ha="center", fontsize=7, color=INK2)
    ax.set_xlabel("dispersion channel s2")
    ax.set_ylabel("diffusion number mu")
    ax.set_title("1D first-order host: exact admissible set A(nu) (dots: Rusanov host mu = nu)", fontsize=9)
    ax.set_xlim(-14.5, 10.5)
    ax.set_ylim(0, 1.04)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "first_order_1d_sets.png"), dpi=140)
    plt.close(fig)
    # --- feasibility domain in (nu, s2)
    nus = np.linspace(0.005, 1.0, 400)
    R = np.array([s2_range_1d(n)[:2] for n in nus])
    LW = np.array([s2_lw_range(n) for n in nus])
    LF = np.array([s2_lf_range(n) for n in nus])
    HS = np.array([s2_host_range(n) for n in nus])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.fill_between(nus, R[:, 0], R[:, 1], color=PAL[0], alpha=0.10, lw=0, label="feasible (some mu works)")
    ax.fill_between(nus, np.maximum(LW[:, 0], LF[:, 0]), LW[:, 1], color=PAL[0], alpha=0.25, lw=0, label="full band [nu^2, 1]")
    ax.plot(nus, R[:, 0], color=PAL[0], lw=1.8)
    ax.plot(nus, R[:, 1], color=PAL[0], lw=1.8)
    ax.plot(nus, LW[:, 1], color=PAL[1], lw=1.2, ls="--", label="LW point admissible up to 3/4(1-nu^2)")
    ax.plot(nus, LW[:, 0], color=PAL[1], lw=1.2, ls="--")
    ax.plot(nus, LF[:, 1], color=PAL[2], lw=1.2, ls=":", label="LF point mu=1 admissible")
    ax.plot(nus, LF[:, 0], color=PAL[2], lw=1.2, ls=":")
    ax.plot(nus, HS[:, 1], color=PAL[6], lw=1.2, ls="-.", label="host mu=nu admissible")
    ax.plot(nus, HS[:, 0], color=PAL[6], lw=1.2, ls="-.")
    ax.axvline(NU_A, color=INK2, lw=0.6)
    ax.text(NU_A + 0.01, -11.3, "nu_A", fontsize=7, color=INK2)
    ax.set_ylim(-12, 12)
    ax.set_xlim(0, 1)
    ax.set_xlabel("nu")
    ax.set_ylabel("s2")
    ax.set_title("1D first-order host: feasibility domain in (nu, s2)", fontsize=9)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "first_order_1d_feasibility.png"), dpi=140)
    plt.close(fig)
    # --- 2D stable sets
    cases = [(0.2, 0.2), (0.4, 0.1), (0.6, 0.2), (0.7, 0.0), (0.05, 0.6), (0.45, 0.45)]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.2))
    for ax, (nx, ny) in zip(axs.ravel(), cases):
        Bd = k2_boundary(nx, ny)
        ax.fill(Bd[:, 0], Bd[:, 1], color=PAL[0], alpha=0.12, lw=0)
        ax.plot(Bd[:, 0], Bd[:, 1], color=PAL[0], lw=1.8, label="exact K (closed form)")
        bx = box_2d(nx, ny)
        c = (0.5 * (bx[0] + bx[1]), 0.5 * (bx[2] + bx[3]))
        pts = []
        for p in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            d = (math.cos(p), math.sin(p))
            t = ray_exit_2d(c, d, nx, ny, nr=60, nb=91, nu_grid=121)
            pts.append((c[0] + t * d[0], c[1] + t * d[1]))
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], ls="none", marker="o", ms=3, mfc="none", mec=INK2, label="ray-cast boundary (numerical)")
        ax.plot([bx[0], bx[1], bx[1], bx[0], bx[0]], [bx[2], bx[2], bx[3], bx[3], bx[2]], color=PAL[1], lw=1.4, label="box_2d (w = 1/2)")
        bh = box_2d_half(nx, ny)
        if bh:
            ax.plot([bh[0], bh[1], bh[1], bh[0], bh[0]], [bh[2], bh[2], bh[3], bh[3], bh[2]], color=PAL[2], lw=1.2, ls="--", label="[nu_d nt, 1/2]")
        ax.plot([nx * nx, nx * nx], [0, 1], color=PAL[7], lw=0.8, ls=":")
        ax.plot([0, 1], [ny * ny, ny * ny], color=PAL[7], lw=0.8, ls=":", label="per-direction 1D bounds")
        ax.plot(nx, ny, marker="*", ms=9, color=INK, ls="none", label="host (nu_x, nu_y)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.set_title(f"nu = ({nx}, {ny})", fontsize=9)
        ax.set_xlabel("mu_x")
        ax.set_ylabel("mu_y")
        _style(ax)
    axs[0, 0].legend(fontsize=6, frameon=False, loc="upper right")
    fig.suptitle("2D first-order host: exact stable set K and per-direction box", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "first_order_2d_K.png"), dpi=140)
    plt.close(fig)
    # --- coupled: (a) growth at the band edge mu = 1 vs Mach, (b) 2-Picard caps
    Ms = np.linspace(0.7, 1.0, 61)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for k, nu in enumerate((0.8, 0.9, 0.99)):
        r = np.array([coupled_radius_1d(nu, 1.0, 0.0, M=M, picard=2, phi=PHI_1D[::4]) - 1 for M in Ms])
        ax.plot(Ms, np.where(r > 1e-14, r, np.nan), color=PAL[k], lw=1.6, label=f"1D, nu = {nu}, mu = 1")
    for k, nt in enumerate((0.2, 0.5, 0.9)):
        b = box_2d(nt, 0.0, 0.0)
        r = np.array([_rad2_coarse(nt, 0.0, M, b[0], b[3], 2) - 1 for M in Ms])
        ax.plot(Ms, np.where(r > 1e-14, r, np.nan), color=PAL[3 + k], lw=1.4, ls="--",
                label=f"2D, grid-aligned nt = {nt}, corner sum = 1")
    worst_conv = max(coupled_radius_1d(nu, 1.0, 0.0, M=M, picard=K, phi=PHI_1D[::4]) - 1
                     for nu in (0.8, 0.9, 0.99) for M in np.geomspace(1e-6, 1, 7) for K in (None, 1, 3))
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 3e-2)
    ax.set_xlim(0.7, 1.0)
    ax.text(0.705, 1.6e-6, f"Picard converged, R_p = 1, R_p = 3 (M in [1e-6, 1]): max(rho - 1) = {worst_conv:.1e}", fontsize=7, color=INK2)
    ax.text(0.705, 4e-6, "R_p = 2: no growth for M < 0.8 (round-off)", fontsize=7, color=INK2)
    ax.set_xlabel("Mach number M (linear axis)")
    ax.set_ylabel("max_phi spectral radius - 1")
    ax.set_title("(a) 2 lagged Picard iterations at the explicit band edge", fontsize=9)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    if caps is not None:
        r1 = np.array([[r[0], r[1]] for r in caps["rows_1d"] if r[1] is not None])
        r2 = np.array([[r[0], r[1]] for r in caps["rows_2d"]])
        bx.plot(r1[:, 0], r1[:, 1], color=PAL[0], lw=1.6, marker="o", ms=4, label="1D: measured largest stable mu")
        bx.plot(r2[:, 0], r2[:, 1], color=PAL[1], lw=1.6, marker="s", ms=4, label="2D: measured largest stable mu_x + mu_y")
        xs = np.linspace(0.0, 0.997, 400)
        bx.plot(xs, [mu_cap_picard2_1d(x) for x in xs], color=PAL[0], lw=1.0, ls="--", label="1D rule mu_cap_picard2_1d")
        bx.plot(xs, [sum_cap_picard2_2d(x) for x in xs], color=PAL[1], lw=1.0, ls="--", label="2D rule sum_cap_picard2_2d")
        bx.axhline(1.0, color=INK2, lw=0.8, ls=":", label="explicit band edge = converged-Picard edge (1)")
        bx.set_ylim(0.9925, 1.0006)
        bx.set_xlim(0, 1)
        bx.set_xlabel("nu (1D) or nt = |nu_x| + |nu_y| (2D)")
        bx.set_ylabel("upper cap")
        bx.set_title("(b) 2 lagged Picard iterations (imex1.hpp default), M in [1e-6, 1]", fontsize=9)
        _style(bx)
        bx.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "first_order_coupled.png"), dpi=140)
    plt.close(fig)
    log(f"  wrote figures to {os.path.relpath(FIG_DIR)}")


# ============================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fewer random samples")
    ap.add_argument("--no-sympy", action="store_true", help="skip the symbolic proofs")
    ap.add_argument("--no-figures", action="store_true", help="skip the figures")
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    report = {"generated_by": "learned_dissipation/bands/first_order.py", "seed": args.seed, "tolerance": TOL}
    if not args.no_sympy:
        log("== symbolic proofs (sympy)")
        report["symbolic"] = symbolic_proofs(log)
    log("== tables")
    make_tables(log)
    q = args.quick
    log("== verification: 1D")
    report["1d"] = verify_1d(rng, n_in=600 if q else 3000, n_out=300 if q else 1500, log=log)
    log("== verification: closed-form thresholds")
    report["thresholds"] = verify_thresholds(log)
    log("== verification: 2D")
    report["2d"] = verify_2d(rng, n_nu=30 if q else 120, log=log)
    report["3d_spotcheck_max_resid"] = verify_3d_spotcheck(rng, n=10 if q else 40, log=log)
    log("== verification: coupled IMEX")
    report["coupled_1d"] = verify_coupled_1d(rng, n=300 if q else 1500, log=log)
    report["transient"] = verify_transient(log=log)
    report["picard"] = verify_picard(rng, log=log)
    report["coupled_2d"] = verify_coupled_2d(rng, log=log)
    log("== production setting: 2 lagged Picard iterations, measured caps and conservative rules")
    caps = measure_picard2_caps(quick=q, log=log)
    report["picard2_caps_verification"] = verify_picard2_caps(rng, quick=q, log=log)
    write_json("first_order_picard2_caps.json", {
        "description": "Linearised coupled first-order IMEX step with TWO lagged Picard iterations (imex1.hpp default: "
                       "h and k lagged, p^(0) = p^n), M in [1e-6, 1], gamma = 1.4 (numerical).  rows_1d: [nu, largest "
                       "stable mu] (null: not even mu = nu^2 stable); rows_2d: [nt = |nu_x|+|nu_y|, largest stable "
                       "corner sum mu_x+mu_y of box_2d, worst angle (deg), worst split w_x].  The header uses the "
                       "conservative rules mu <= mu_cap_picard2_1d(nu) = (nu <= 0.77 ? 1 : 0.994) and "
                       "hi_x + hi_y <= sum_cap_picard2_2d(nt) = 1 - min(0.006, 0.0125 nt).",
        "generated_by": "learned_dissipation/bands/first_order.py (measure_picard2_caps)",
        "columns_1d": ["nu", "mu_cap"], "columns_2d": ["nt", "sum_cap", "theta_deg", "w_x"],
        "host_unstable_nu_at_M1": caps["host_unstable_nu"],
        "rows_1d": caps["rows_1d"], "rows_2d": caps["rows_2d"]})
    report["picard2_caps"] = caps
    if not args.no_figures:
        log("== figures")
        make_figures(log, caps)
    # pass/fail summary
    checks = {
        "symbolic proofs": all(r["passed"] for r in report.get("symbolic", [{"passed": True}])),
        "1D inside <= 1+1e-12": report["1d"]["inside_max_resid"] <= TOL,
        "1D outside detected": min(v["min"] for v in report["1d"]["outside"].values()) > TOL,
        "1D infeasible s2 detected": report["1d"]["infeasible_s2_min_growth"] > TOL,
        "1D closed-form thresholds = brute force (within resolution)": report["thresholds"]["passed"],
        "2D inside K <= 1+1e-12": report["2d"]["inside_max_resid"] <= TOL,
        "2D box corners <= 1+1e-12": report["2d"]["box_max_resid"] <= TOL,
        "2D outside detected": min(report["2d"]["outside_lw_min"], report["2d"]["outside_sum_min"]) > TOL,
        "3D spot check": report["3d_spotcheck_max_resid"] <= TOL,
        "coupled 1D inside": report["coupled_1d"]["inside_max_resid"] <= TOL,
        "coupled 1D outside detected": report["coupled_1d"]["outside_min_growth"] > TOL,
        "coupled 2D inside": report["coupled_2d"]["inside_max_resid"] <= TOL,
        "coupled 2D outside detected": report["coupled_2d"]["outside_min_growth"] > TOL,
        "R_p=2 conservative caps stable (1D, 2D)": max(report["picard2_caps_verification"].values()) <= TOL,
        "R_p=2 caps below every measured cap": all(
            r[1] is None or mu_cap_picard2_1d(r[0]) <= r[1] for r in caps["rows_1d"] if mu_cap_picard2_1d(r[0]) >= r[0] ** 2)
        and all(sum_cap_picard2_2d(r[0]) <= r[1] for r in caps["rows_2d"]),
    }
    report["checks"] = checks
    write_json("first_order_verification.json", report)
    log("== summary")
    for k, v in checks.items():
        log(f"  [{'PASS' if v else 'FAIL'}] {k}")
    log(f"total time {time.time()-t0:.1f} s")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
