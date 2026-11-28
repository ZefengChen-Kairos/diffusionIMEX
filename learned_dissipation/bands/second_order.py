#!/usr/bin/env python3
"""Exact admissible dissipation sets of the second-order (MUSCL) all-Mach IMEX host, explicit subsystem.

Conventions (shared with the C++ prototype):
  nu = a dt/dx, phi = k dx, S = sin^2(phi/2).
  Face flux  F = 1/2 (f(q^L) + f(q^R)) - 1/2 (dx/dt) [ nu m_h (q^R - q^L) + mu_l (q_{i+1} - q_i) ] + c2 s2 B2,
             B2 = 1/2 (f_{i+2} - f_{i+1} - f_i + f_{i-1}),  c2 = +1/12.
  Host (MUSCL-Rusanov): m_h = 1, mu_l = 0, s2 = 0.
  Slopes: 'c' = centred unlimited 1/2 (q_{i+1} - q_{i-1});  '0' = zero slope (what a limiter does at extrema/shocks).
  Explicit stability polynomials of the IMEX tableaux:
     ssp332  : SSP2(3,3,2)  P(z) = 1 + z + z^2/2 + z^3/12   (MEC host, multiphase RKs=3)
     lsdirk2 : LSDIRK2      P(z) = 1 + z + z^2/2            (multiphase default RKs=2)

What this script does (sections A-F are printed):
  A  sympy: Fourier symbols from the flux formulas, P(z) from the tableaux, convexity proof of K = {|P| <= 1}.
  B  exact admissible regions in (m_h, mu_l) for s2 = 0 (centred, zero slope, intersection) on nu = 0, 0.01, ..., 1.
  C  explicit inner box [m_lo, m_hi] x [0, mu_hi] per node; exact certification (rational arithmetic, Sturm
     root counting) of the four corners; conservative interpolation; brute-force verification.
  D  dispersion channel s2 in [0, 1] (proof that the region only grows) with tables.
  E  brute-force verification of the exact regions (inside stable, slightly outside unstable).
  F  figures.
Outputs: tables/second_order_regions.json, tables/second_order_box_explicit.json, tables/second_order_s2.json,
         figures/second_order_*.png.
Run from the repository root:  python learned_dissipation/bands/second_order.py
"""
import json, os, sys, time
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, 'tables')
FIG = os.path.join(HERE, 'figures')

INTEGRATORS = ('ssp332', 'lsdirk2')
TABLEAU_NAMES = {'ssp332': 'SSP2(3,3,2)', 'lsdirk2': 'LSDIRK2 (gamma = 1 - 1/sqrt 2)'}
PCOEF = {'ssp332': [1.0, 1.0, 0.5, 1.0/12.0], 'lsdirk2': [1.0, 1.0, 0.5]}
REAL_EXT = {'ssp332': 2.0 + 16.0**(1.0/3.0), 'lsdirk2': 2.0}      # K meets the real axis in [-r, 0]
DNU = 0.01
NU_GRID = np.round(np.arange(0, 101)*DNU, 10)                      # 0, 0.01, ..., 1.00
M_CAP = 4.0          # cap on m_hi (the m_h channel matters only through nu m_h; caps the range at small nu)
MARGIN = 0.02        # relative safety margin of the explicit box (lower bounds x(1+M), upper bounds x(1-M))
S2_LIST = (0.0, 0.25, 0.5, 0.75, 1.0)
RNG = np.random.default_rng(20261128)


def say(*a):
    print(*a, flush=True)


# =============================================================================================== A. symbolic
def section_A():
    say("\n=== A. symbolic verification (sympy) ===")
    phi, nu, mh, ml, s2, a, dx, dt = sp.symbols('phi nu m_h mu_l s2 a dx dt', real=True)
    E = sp.exp(sp.I*phi); S = sp.sin(phi/2)**2; s = sp.sin(phi)
    lam = nu/a

    def zsym(slope):
        sl = (lambda j: sp.Rational(1, 2)*(E**(j+1) - E**(j-1))) if slope == 'c' else (lambda j: 0)
        qL = 1 + sp.Rational(1, 2)*sl(0); qR = E - sp.Rational(1, 2)*sl(1)
        F = (sp.Rational(1, 2)*a*(qL + qR) - sp.Rational(1, 2)*(dx/dt)*(nu*mh*(qR - qL) + ml*(E - 1))
             + sp.Rational(1, 12)*s2*sp.Rational(1, 2)*a*(E**2 - E - 1 + 1/E))
        return (-(dt/dx)*(1 - 1/E)*F).subs(dt, lam*dx)
    claims = {'c': -sp.I*nu*s*(1 + S) - 2*nu*mh*S**2 - 2*ml*S + sp.I*nu/3*s2*s*S,
              '0': -sp.I*nu*s - 2*(nu*mh + ml)*S + sp.I*nu/3*s2*s*S}
    for sl in ('c', '0'):
        d = sp.simplify(sp.expand(sp.expand_trig((zsym(sl) - claims[sl]).rewrite(sp.exp))))
        say(f"  z symbol ({'centred' if sl == 'c' else 'zero'} slope) from the flux minus the stated formula: {d}")
        assert d == 0
    z = sp.symbols('z')

    def stabpoly(Ae, b):
        n = len(b); A = sp.Matrix(Ae); bb = sp.Matrix(b)
        return sp.expand(sp.simplify(1 + z*(bb.T*(sp.eye(n) - z*A).inv()*sp.ones(n, 1))[0]))
    g = 1 - 1/sp.sqrt(2)
    P3 = stabpoly([[0, 0, 0], [sp.Rational(1, 2), 0, 0], [sp.Rational(1, 2), sp.Rational(1, 2), 0]], [sp.Rational(1, 3)]*3)
    P2 = sp.nsimplify(sp.simplify(stabpoly([[0, 0], [1/(2*g), 0]], [1 - g, g])))
    say(f"  P(z) from the explicit tableau of SSP2(3,3,2): {P3};   of LSDIRK2: {P2}")
    assert sp.expand(P3 - (1 + z + z**2/2 + z**3/12)) == 0 and sp.expand(P2 - (1 + z + z**2/2)) == 0
    # convexity of K = {|P| <= 1}
    assert sp.expand(P3 - (sp.Rational(1, 3) + sp.Rational(2, 3)*(1 + z/2)**3)) == 0
    assert sp.expand(P2 - (1 + (1 + z)**2)/2) == 0
    th = sp.symbols('theta', real=True)
    c = sp.cos(th)
    W = (-1 + 3*sp.exp(sp.I*th))/2                     # SSP: w^3 on the boundary, w = 1 + z/2
    r3 = sp.simplify(P3*sp.diff(P3, z, 2)/sp.diff(P3, z)**2 - (sp.Rational(2, 3) + 1/(3*((z + 2)/2)**3)))
    V = -1 + 2*sp.exp(sp.I*th)                         # LSDIRK2: (1+z)^2 on the boundary
    r2 = sp.simplify(P2*sp.diff(P2, z, 2)/sp.diff(P2, z)**2 - (sp.Rational(1, 2) + 1/(2*(1 + z)**2)))
    k3 = sp.simplify(1 - sp.re(sp.expand_complex(sp.Rational(2, 3) + 1/(3*W))) - 2*(1 - c)/(5 - 3*c))
    k2 = sp.simplify(1 - sp.re(sp.expand_complex(sp.Rational(1, 2) + 1/(2*V))) - 3*(1 - c)/(5 - 4*c))
    say("  SSP2(3,3,2): P = 1/3 + (2/3)(1+z/2)^3, P P''/P'^2 = 2/3 + 1/(3 w^3)  (check: %s)" % r3)
    say("     on |P| = 1: 1 - Re(P P''/P'^2) = 2(1-cos t)/(5-3cos t) >= 0   (sympy residual %s)" % k3)
    say("  LSDIRK2:     P = (1+(1+z)^2)/2,  P P''/P'^2 = 1/2 + 1/(2 (1+z)^2)  (check: %s)" % r2)
    say("     on |P| = 1: 1 - Re(P P''/P'^2) = 3(1-cos t)/(5-4cos t) >= 0   (sympy residual %s)" % k2)
    assert r3 == 0 and r2 == 0 and k3 == 0 and k2 == 0
    say("  => the boundary curvature kappa = -|g'| Re(g''/g'^2), g = log P, is >= 0 everywhere; the only critical")
    say("     points (z=-2, P=1/3; z=-1, P=1/2) lie inside K, and K is the preimage of a disc containing 0 under")
    say("     w -> w^3 (w -> w^2), hence star-shaped and simply connected.  K is CONVEX for both tableaux (proved).")
    # long-wave expansions
    ph = sp.symbols('ph', positive=True)
    for name, P in (('ssp332', P3), ('lsdirk2', P2)):
        Sx = sp.sin(ph/2)**2
        zz = -sp.I*nu*sp.sin(ph)*(1 + Sx) - 2*nu*mh*Sx**2
        G2 = sp.expand(P.subs(z, zz)*sp.conjugate(P.subs(z, zz)))
        ser = sp.series(sp.simplify(G2), ph, 0, 6).removeO()
        c4 = sp.factor(sp.simplify(ser.coeff(ph, 4)))
        say(f"  {name}: centred, mu_l = 0: |P|^2 - 1 = ({c4}) phi^4 + O(phi^6)  -> long-wave bound "
            f"m_h >= {sp.solve(c4, mh)[0]}")
    return dict(P3=str(P3), P2=str(P2))


# =============================================================================================== exact geometry
_X, _Y = sp.symbols('X Y', real=True)


def _hpoly(integ):
    c = [sp.Rational(1), sp.Rational(1), sp.Rational(1, 2)] + ([sp.Rational(1, 12)] if integ == 'ssp332' else [])
    zz = _X + sp.I*_Y
    P = sum(ck*zz**k for k, ck in enumerate(c))
    return sp.Poly(sp.expand(sp.expand(P*sp.conjugate(P)) - 1), _X, _Y)


HPOLY = {k: _hpoly(k) for k in INTEGRATORS}
# numeric coefficients a_k(Y) of h(X;Y) = |P(X+iY)|^2 - 1 = sum_k a_k(Y) X^k  (a_0 = |P(iY)|^2 - 1 exactly)
HCOEF = {}
for _k in INTEGRATORS:
    _p = sp.Poly(HPOLY[_k].as_expr(), _X)
    HCOEF[_k] = [np.array([float(v) for v in sp.Poly(sp.expand(_p.coeff_monomial(_X**j)), _Y).all_coeffs()])
                 for j in range(_p.degree() + 1)]


def _h(acoef, X):
    val = np.zeros(np.broadcast(X, acoef[0]).shape); der = np.zeros_like(val)
    for k in reversed(range(len(acoef))):
        der = der*X + val
        val = val*X + acoef[k]
    return val, der


def sections(integ, Y):
    """Horizontal section [X_lo(Y), X_hi(Y)] of the convex set K = {|P(X+iY)| <= 1}; nan if empty."""
    Y = np.asarray(Y, float)
    if integ == 'lsdirk2':                     # closed form: |w^2+1| <= 2, w = 1+z = a+ib
        b2 = Y**2; sq = np.sqrt(1 + b2); ok = b2 <= 3
        rA = np.sqrt(np.where(ok, 2*sq - 1 - b2, 0.0))
        Xhi = -b2**2/((sq + 1)**2*(1 + rA))  # = -1 + rA without cancellation
        return np.where(ok, -1 - rA, np.nan), np.where(ok, Xhi, np.nan)
    acoef = [np.polyval(c, Y) for c in HCOEF[integ]]
    ok = np.abs(Y) < 2.2                       # X = -2 is interior for |Y| < 2.24 (used as bracket)

    def bis(a0, b0, sgn_a):
        a = np.full(Y.shape, a0); b = np.full(Y.shape, b0)
        for _ in range(64):
            m = 0.5*(a + b); v, _ = _h(acoef, m)
            left = np.sign(v) == sgn_a
            a = np.where(left, m, a); b = np.where(left, b, m)
        x = 0.5*(a + b)
        for _ in range(3):                     # Newton polish: full relative accuracy of X_hi ~ -Y^4/24
            v, d = _h(acoef, x)
            xn = x - v/np.where(d == 0, 1, d)
            x = np.where(np.isfinite(xn) & (np.abs(xn - x) <= np.abs(b - a) + 1e-300), xn, x)
        return x
    Xhi = bis(-2.0, 0.0, -1.0)
    Xlo = bis(-REAL_EXT[integ] - 0.5, -2.0, 1.0)
    return np.where(ok, Xlo, np.nan), np.where(ok, Xhi, np.nan)


def Pz(integ, z):
    out = np.zeros_like(z, dtype=complex)
    for ck in reversed(PCOEF[integ]):
        out = out*z + ck
    return out


def zsym(slope, nu, mh, ml, s2, phi):
    S = np.sin(phi/2)**2; s = np.sin(phi)
    if slope == 'c':
        return -1j*nu*s*(1 + S) - 2*nu*mh*S**2 - 2*ml*S + 1j*nu/3*s2*s*S
    return -1j*nu*s - 2*(nu*mh + ml)*S + 1j*nu/3*s2*s*S


def Yof(slope, nu, s2, S):
    s = 2*np.sqrt(S*(1 - S))
    return -nu*s*(1 + (1 - s2/3)*S) if slope == 'c' else -nu*s*(1 - s2/3*S)


PHI = np.unique(np.concatenate([np.geomspace(1e-7, 1e-2, 400), np.linspace(1e-2, np.pi, 40001)]))
SG = np.sin(PHI/2)**2
_g = np.geomspace(1e-6, 0.05, 200)
PHI_BF = np.unique(np.concatenate([_g, np.linspace(0.05, np.pi - 0.05, 4000), np.pi - _g[::-1], [np.pi]]))


def max_abs_G(integ, slope, nu, mh, ml, s2=0.0, phi=PHI_BF):
    return np.abs(Pz(integ, zsym(slope, nu, mh, ml, s2, phi))).max()


def _ext(arr, sense):
    """extremum over the PHI grid (sense=+1 max, -1 min) with parabolic refinement -> (value, phi)."""
    f = sense*arr; k = int(np.nanargmax(f))
    if 0 < k < len(f) - 1 and np.all(np.isfinite(f[k-1:k+2])):
        x0, x1, x2 = PHI[k-1:k+2]; f0, f1, f2 = f[k-1:k+2]
        d1 = (f1 - f0)/(x1 - x0); d2 = (f2 - f1)/(x2 - x1); c2 = (d2 - d1)/(x2 - x0)
        if c2 < 0:
            b = d1 + c2*(x1 - x0); xv = x1 - b/(2*c2)
            if x0 <= xv <= x2:
                return sense*(f1 - b*b/(4*c2)), float(xv)
    return sense*f[k], float(PHI[k])


class Region:
    """Exact admissible set at fixed (integrator, nu > 0, s2).  For every phi the stability condition is a strip
       L(S) <= nu S m_h + mu_l <= U(S)  (centred)   and   L0(S) <= nu m_h + mu_l <= U0(S)  (zero slope),
       with L = -X_hi(Y(S))/(2S), U = -X_lo(Y(S))/(2S) from the horizontal sections of the convex set K."""

    def __init__(self, integ, nu, s2=0.0):
        self.integ, self.nu, self.s2 = integ, nu, s2
        lo, hi = sections(integ, Yof('c', nu, s2, SG))
        self.Lc, self.Uc = -hi/(2*SG), -lo/(2*SG)
        lo0, hi0 = sections(integ, Yof('0', nu, s2, SG))
        L0, U0 = -hi0/(2*SG), -lo0/(2*SG)
        self.empty_c = not np.all(np.isfinite(self.Lc))
        self.empty_0 = not np.all(np.isfinite(L0))
        self.mt_lo, self.phi_mt_lo = _ext(L0, +1) if not self.empty_0 else (np.nan, np.nan)
        self.mt_hi, self.phi_mt_hi = _ext(U0, -1) if not self.empty_0 else (np.nan, np.nan)

    def m_min_c(self, ml):
        return _ext((self.Lc - ml)/(self.nu*SG), +1)

    def m_max_c(self, ml):
        return _ext((self.Uc - ml)/(self.nu*SG), -1)

    def m_range(self, ml):
        """m_h interval of the intersection (centred AND zero slope) at mu_l."""
        if self.empty_c or self.empty_0:
            return np.nan, np.nan
        return (max(self.m_min_c(ml)[0], (self.mt_lo - ml)/self.nu),
                min(self.m_max_c(ml)[0], (self.mt_hi - ml)/self.nu))

    def t_max_ray(self, b):
        """largest t with (b + t/nu, t) in the intersection region (ray of equal increments of nu m_h and mu_l)."""
        tc, phic = _ext((self.Uc - self.nu*SG*b)/(1 + SG), -1)
        return min(tc, (self.mt_hi - self.nu*b)/2)

    def mu_max_at(self, m):
        """largest mu_l with (m, mu_l) in the intersection (upper constraints only)."""
        return min(_ext(self.Uc - self.nu*SG*m, -1)[0], self.mt_hi - self.nu*m)

    def mu_top(self):
        """largest mu_l >= 0 for which the m_h interval of the intersection is non-empty."""
        a, b = 0.0, max(self.mt_hi, 1e-9)
        if self.m_range(0.0)[0] > self.m_range(0.0)[1]:
            return np.nan
        for _ in range(50):
            m = 0.5*(a + b); lo, hi = self.m_range(m)
            a, b = (m, b) if lo <= hi else (a, m)
        return a


# =============================================================================================== exact rational test
_Ssym = sp.symbols('S')


def exact_check(integ, slope, nu, mh, ml, s2=0):
    """Certify  |P(z(S))|^2 - 1 < 0  for all S in (0, 1]  in exact rational arithmetic (Sturm root count).
       Returns (ok, info). Inputs are converted with sp.Rational (exact binary value of a float, or a decimal str)."""
    nu, mh, ml, s2 = [sp.Rational(v) for v in (nu, mh, ml, s2)]
    S = _Ssym
    if slope == 'c':
        X = -2*nu*mh*S**2 - 2*ml*S; c = 1 - s2/3
    else:
        X = -2*(nu*mh + ml)*S; c = -s2/3
    Y2 = 4*nu**2*S*(1 - S)*(1 + c*S)**2
    F = sum(co*X**i*Y2**(j//2) for (i, j), co in HPOLY[integ].terms())
    F = sp.Poly(sp.expand(F), S, domain='QQ')
    if F.is_zero:
        return False, 'identically zero'
    k = min(m[0] for m in F.monoms())
    Fr = sp.Poly(sp.expand(F.as_expr()/S**k), S, domain='QQ')
    nroots = Fr.count_roots(0, 1)
    ok = (nroots == 0) and (Fr.eval(sp.Rational(1, 2)) < 0)
    return ok, dict(order_at_0=k, roots_in_0_1=nroots, degree=Fr.degree())


# =============================================================================================== B. exact regions
def region_record(integ, nu, s2=0.0, polygon=True):
    R = Region(integ, nu, s2)
    rec = dict(nu=nu, s2=s2, empty_centred=R.empty_c, empty_zero=R.empty_0)
    if R.empty_c or R.empty_0:
        return rec, R
    mlo, phlo = R.m_min_c(0.0); mhi, phhi = R.m_max_c(0.0)
    lo_I, hi_I = R.m_range(0.0)
    rec.update(mt_lo=R.mt_lo, phi_mt_lo=R.phi_mt_lo, mt_hi=R.mt_hi, phi_mt_hi=R.phi_mt_hi,
               centred_m_min_mu0=mlo, centred_phi_min=phlo, centred_m_max_mu0=mhi, centred_phi_max=phhi,
               I_m_min_mu0=lo_I, I_m_max_mu0=hi_I,
               host_in_centred=bool(mlo <= 1 <= mhi), host_in_zero=bool(R.mt_lo <= nu <= R.mt_hi),
               host_in_I=bool(lo_I <= 1 <= hi_I))
    if polygon and lo_I <= hi_I:
        top = R.mu_top()
        mls = np.linspace(0, top, 41)
        rng_ = np.array([R.m_range(m) for m in mls])
        rec.update(mu_top=top, poly_mu_l=mls.tolist(), poly_m_lo=rng_[:, 0].tolist(), poly_m_hi=rng_[:, 1].tolist())
    return rec, R


def section_B():
    say("\n=== B. exact admissible regions, s2 = 0 (nu grid 0:0.01:1) ===")
    out = {}
    for integ in INTEGRATORS:
        recs = []
        for nu in NU_GRID:
            if nu == 0:
                r = REAL_EXT[integ]
                recs.append(dict(nu=0.0, s2=0.0, stagnation=True, mt_lo=0.0, mt_hi=r/2, mu_top=r/2,
                                 note="nu = 0: z = -2 mu_l S, stable iff 0 <= mu_l <= r/2; m_h has no effect"))
                continue
            rec, R = region_record(integ, float(nu))
            recs.append(rec)
        out[integ] = recs
        say(f"  {TABLEAU_NAMES[integ]}:")
        say("     nu   | centred band at mu_l=0      | zero-slope band of nu m_h+mu_l | intersection at mu_l=0 | host in | mu_top")
        for rec in recs:
            if rec.get('stagnation') or abs(rec['nu']*10 - round(rec['nu']*10)) > 1e-9:
                continue
            if rec.get('empty_centred') or 'I_m_min_mu0' not in rec:
                say(f"    {rec['nu']:5.2f}  empty"); continue
            say(f"    {rec['nu']:5.2f}  [{rec['centred_m_min_mu0']:.6g}, {rec['centred_m_max_mu0']:.6g}]"
                f"  [{rec['mt_lo']:.4g}, {rec['mt_hi']:.6g}]  [{rec['I_m_min_mu0']:.6g}, {rec['I_m_max_mu0']:.6g}]"
                f"  {'yes' if rec['host_in_I'] else 'NO '}  {rec.get('mu_top', float('nan')):.4f}")
        hosts = [rec['nu'] for rec in recs if rec.get('host_in_I') is False]
        say(f"     host (1,0) outside the exact intersection for nu in: {hosts if hosts else 'none'}")
    return out


# =============================================================================================== C. explicit box
def _round_up(x, sig=6):
    if x <= 0: return 0.0
    e = int(np.floor(np.log10(x))) - sig + 1
    return float(np.ceil(x/10.0**e - 1e-9)*10.0**e)


def _round_down(x, sig=6):
    if x <= 0: return 0.0
    e = int(np.floor(np.log10(x))) - sig + 1
    return float(np.floor(x/10.0**e + 1e-9)*10.0**e)


def box_from_region(R, margin=MARGIN, mcap=M_CAP, m_lo_req=None):
    """Explicit box rule at one node:
       m_lo   = (1+margin) * lower m_h bound of the intersection at mu_l = 0 (or m_lo_req if larger);
       corner = top-right corner on the ray (b + t/nu, t), b = max(1, m_lo): equal increments of the dissipation
                numbers nu m_h and mu_l above the host; t = (1-margin) t_max;  if the ray leaves the cap
                m_h <= mcap first, the corner is (mcap, (1-margin) mu_max(mcap))."""
    nu = R.nu
    lo_I, hi_I = R.m_range(0.0)
    if not (lo_I < hi_I):
        return None
    m_lo = (1 + margin)*lo_I
    if m_lo_req is not None:
        m_lo = max(m_lo, m_lo_req)
    b = max(1.0, m_lo)
    if b >= hi_I:
        return None
    tmax = R.t_max_ray(b)
    if b + tmax/nu <= mcap:
        t = (1 - margin)*tmax
        m_hi, mu_hi = b + t/nu, t
    else:
        m_hi = mcap
        mu_hi = (1 - margin)*R.mu_max_at(mcap)
    m_lo, m_hi, mu_hi = _round_up(m_lo), _round_down(m_hi), _round_down(mu_hi)
    if not (m_lo < m_hi and mu_hi > 0):
        return None
    return dict(m_lo=m_lo, m_hi=m_hi, mu_hi=mu_hi)


def box_lookup(nodes, nu):
    """Conservative interpolation: on [nu_k, nu_k+1] lower bound = max, upper bounds = min of the two nodes.
       nodes: dict with arrays nu, m_lo, m_hi, mu_hi, valid."""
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


def section_C(regions):
    say("\n=== C. explicit inner box [m_lo, m_hi] x [0, mu_hi] (margin %.0f%%, m_hi <= %g) ===" % (100*MARGIN, M_CAP))
    say("  corners certified exactly (rational arithmetic on the exact binary doubles stored in the tables, nu node = k/100;")
    say("  Sturm root count of |P|^2-1 on S in (0,1]) for both slopes")
    say("  and for s2 = 0 and s2 = 1 (s2 in [0,1] then follows from Proposition D).")
    out = {}
    t0 = time.time()
    for integ in INTEGRATORS:
        nodes = dict(nu=[], m_lo=[], m_hi=[], mu_hi=[], valid=[], host_in_box=[], exact_certified=[])
        for nu in NU_GRID:
            nu = float(nu)
            if nu == 0.0:
                bx = dict(m_lo=0.0, m_hi=M_CAP, mu_hi=_round_down((1 - MARGIN)*REAL_EXT[integ]/2))
            else:
                bx = box_from_region(Region(integ, nu))
            ok = bx is not None
            cert = False
            if ok:
                corners = [(bx['m_lo'], 0.0), (bx['m_hi'], 0.0), (bx['m_lo'], bx['mu_hi']), (bx['m_hi'], bx['mu_hi'])]
                cert = True
                for (m, mu) in corners:
                    for sl in ('c', '0'):
                        for s2 in (0, 1):
                            if nu == 0.0 and mu == 0.0:
                                continue          # z = 0: |P| = 1 exactly (no dynamics at nu = 0, mu_l = 0)
                            c_ok, info = exact_check(integ, sl, repr(nu) if nu else '0', m, mu, s2)   # corners: exact binary doubles
                            if not c_ok:
                                cert = False
                                say(f"   !! certification failed {integ} nu={nu} corner=({m},{mu}) slope={sl} s2={s2}: {info}")
                ok = cert
            nodes['nu'].append(nu)
            nodes['m_lo'].append(bx['m_lo'] if bx else float('nan'))
            nodes['m_hi'].append(bx['m_hi'] if bx else float('nan'))
            nodes['mu_hi'].append(bx['mu_hi'] if bx else float('nan'))
            nodes['valid'].append(bool(ok))
            nodes['host_in_box'].append(bool(ok and bx['m_lo'] <= 1.0 <= bx['m_hi']))
            nodes['exact_certified'].append(bool(cert))
        nvalid = [nu for nu, v in zip(nodes['nu'], nodes['valid']) if v]
        last = max(nvalid)
        # contiguous validity from 0
        k = 0
        while k + 1 < len(nodes['nu']) and nodes['valid'][k+1]:
            k += 1
        nodes['nu_max'] = nodes['nu'][k]
        hosts = [nu for nu, h, v in zip(nodes['nu'], nodes['host_in_box'], nodes['valid']) if v and not h and nu > 0]
        say(f"  {TABLEAU_NAMES[integ]}: valid nodes 0 .. {nodes['nu_max']:.2f} (all corners certified);"
            f" host outside box at nodes {hosts if hosts else 'none'}")
        say("     nu    m_lo        m_hi      mu_hi")
        for i, nu in enumerate(nodes['nu']):
            if abs(nu*10 - round(nu*10)) < 1e-9 or nu in (0.01, 0.05, 0.95, 0.99):
                say(f"    {nu:4.2f}  {nodes['m_lo'][i]:<10.6g}  {nodes['m_hi'][i]:<8.6g}  {nodes['mu_hi'][i]:<8.6g}"
                    f"  {'' if nodes['valid'][i] else 'INVALID'}")
        out[integ] = nodes
    say(f"  (exact certification of {sum(len(v['nu']) for v in out.values())} node boxes: {time.time()-t0:.0f} s)")
    # brute-force verification of the interpolated boxes at random nu
    say("  brute force: random nu, random points of the INTERPOLATED box, max|P(z(phi))| on %d phi points" % len(PHI_BF))
    bf = {}
    for integ in INTEGRATORS:
        nodes = out[integ]
        worst_in = -1.0; nsamp = 0; worst_rec = None
        for _ in range(3000):
            nu = RNG.uniform(0, nodes['nu_max'])
            bx = box_lookup(nodes, nu)
            if bx is None:
                continue
            pts = [(bx['m_lo'], 0.0), (bx['m_hi'], 0.0), (bx['m_lo'], bx['mu_hi']), (bx['m_hi'], bx['mu_hi']),
                   (RNG.uniform(bx['m_lo'], bx['m_hi']), RNG.uniform(0, bx['mu_hi']))]
            s2 = RNG.choice([0.0, 1.0, RNG.uniform(0, 1)])
            for (m, mu) in pts:
                for sl in ('c', '0'):
                    v = max_abs_G(integ, sl, nu, m, mu, s2) - 1
                    nsamp += 1
                    if v > worst_in:
                        worst_in, worst_rec = v, (nu, m, mu, s2, sl)
        bf[integ] = dict(samples=nsamp, max_absG_minus_1=worst_in, at=worst_rec)
        say(f"    {integ}: {nsamp} (point, slope) samples, max over samples of max|G|-1 = {worst_in:+.3e}"
            f"  ({'PASS' if worst_in <= 1e-12 else 'FAIL'})")
    return out, bf


# =============================================================================================== D. s2 channel
def section_D(box_nodes):
    say("\n=== D. dispersion channel s2 ===")
    say("  Proposition: s2 enters only Im z: Y(s2) = t(S) Y(0) with t = (1+(1-s2/3)S)/(1+S) (centred) or 1-s2 S/3 (zero),")
    say("  |t| <= 1 for s2 in [0, 6].  K is convex and symmetric about the real axis, so (X,Y) in K => (X,tY) in K.")
    say("  Hence R(nu, s2) contains R(nu, 0) for all s2 in [0, 6]: the second-order region never SHRINKS (c2 = +1/12")
    say("  reduces |Im z|; contrast the first-order host, c1 = -1/6, where s2 increases |Im z| and the band shrinks).")
    out = dict(proposition="R(nu,s2) contains R(nu,0) for s2 in [0,6], both slopes, both tableaux (proved)", bands={})
    for integ in INTEGRATORS:
        rows = []
        for nu in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            row = dict(nu=nu)
            for s2 in S2_LIST:
                R = Region(integ, nu, s2)
                if R.empty_c or R.empty_0:
                    row[f"s2={s2}"] = None; continue
                lo, hi = R.m_range(0.0)
                row[f"s2={s2}"] = dict(I_m_min_mu0=lo, I_m_max_mu0=hi, centred_m_min_mu0=R.m_min_c(0.0)[0],
                                      mt_lo=R.mt_lo, mt_hi=R.mt_hi)
            rows.append(row)
        out['bands'][integ] = rows
        say(f"  {integ}: lower m_h bound of the intersection at mu_l = 0 versus s2 (upper bound unchanged = r/(2nu)"
            f" where the phi = pi constraint binds)")
        say("     nu   " + "  ".join(f"s2={s2:<4}" for s2 in S2_LIST) + "   | mt_lo(s2=0) mt_lo(s2=1)")
        for row in rows:
            if row['s2=0.0'] is None:
                continue
            say(f"    {row['nu']:4.2f}  " + "  ".join(f"{row[f's2={s2}']['I_m_min_mu0']:.5f}" for s2 in S2_LIST)
                + f"   | {row['s2=0.0']['mt_lo']:.3e} {row['s2=1.0']['mt_lo']:.3e}")
    # max admissible s2 at the box corners (search up to 12), numerically on the fine phi grid
    say("  max admissible s2 (searched in [0, 12]) at the four corners of the explicit box, both slopes:")
    corner_s2 = {}
    for integ in INTEGRATORS:
        nodes = box_nodes[integ]; rows = []
        for nu in (0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0):
            i = int(round(nu/DNU))
            if i >= len(nodes['nu']) or not nodes['valid'][i]:
                continue
            res = []
            for (m, mu) in [(nodes['m_lo'][i], 0.0), (nodes['m_hi'][i], 0.0), (nodes['m_lo'][i], nodes['mu_hi'][i]),
                            (nodes['m_hi'][i], nodes['mu_hi'][i])]:
                def ok(s2):
                    return all(max_abs_G(integ, sl, nu, m, mu, s2) <= 1 + 1e-12 for sl in ('c', '0'))
                grid = np.linspace(0, 12, 121)
                first_bad = next((s for s in grid if not ok(s)), None)
                if first_bad is None:
                    res.append(12.0); continue
                a, b = first_bad - 0.1, first_bad
                for _ in range(30):
                    c = 0.5*(a + b); a, b = (c, b) if ok(c) else (a, c)
                res.append(a)
            rows.append(dict(nu=nu, s2max_corners=res))
            say(f"    {integ} nu={nu:4.2f}: (m_lo,0) {res[0]:.3f}  (m_hi,0) {res[1]:.3f}  (m_lo,mu_hi) {res[2]:.3f}"
                f"  (m_hi,mu_hi) {res[3]:.3f}")
        corner_s2[integ] = rows
    out['max_s2_at_box_corners'] = corner_s2
    say("  => the explicit box is admissible for every s2 in [0, 1] (proved; >= 6 by the proposition).")
    return out


# =============================================================================================== E. brute force
def section_E(regions):
    say("\n=== E. brute-force verification of the exact regions (s2 = 0) ===")
    say("  inside: random nu, random mu_l in [0, mu_top], m_h uniform in the exact interval;")
    say("  outside: m_h = (1-1e-3) m_min and (1+1e-3) m_max of the intersection, and mu_l = 1.001 mu_top")
    res = {}
    for integ in INTEGRATORS:
        worst_in = -1.0; min_out = np.inf; n_in = n_out = 0; arg_out = None
        for trial in range(400):
            nu = float(RNG.uniform(0.02, 1.0))
            R = Region(integ, nu)
            lo0, hi0 = R.m_range(0.0)
            if not (lo0 < hi0):
                continue
            top = R.mu_top()
            ml = float(RNG.uniform(0, top)) if trial % 3 else 0.0
            lo, hi = R.m_range(ml)
            if not (lo < hi):
                continue
            for m in RNG.uniform(lo, hi, 3):
                v = max(max_abs_G(integ, sl, nu, m, ml) for sl in ('c', '0')) - 1
                worst_in = max(worst_in, v); n_in += 1
            for m in ((1 - 1e-3)*lo if lo > 0 else lo - 1e-3, (1 + 1e-3)*hi):
                v = max(max_abs_G(integ, sl, nu, m, ml) for sl in ('c', '0')) - 1
                n_out += 1
                if v < min_out:
                    min_out, arg_out = v, (nu, m, ml)
        res[integ] = dict(inside_samples=n_in, inside_max_absG_minus_1=worst_in,
                          outside_samples=n_out, outside_min_of_max_absG_minus_1=min_out, outside_weakest=arg_out)
        say(f"  {integ}: inside {n_in} pts: max(max|G|-1) = {worst_in:+.2e} ({'PASS' if worst_in <= 1e-12 else 'FAIL'});"
            f"  outside {n_out} pts: min(max|G|-1) = {min_out:+.2e} ({'PASS' if min_out > 1e-12 else 'FAIL'})")
    return res


# =============================================================================================== F. figures
def section_F(regions, box_nodes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(FIG, exist_ok=True)
    fig, axs = plt.subplots(2, 5, figsize=(24, 9.5))
    for r, integ in enumerate(INTEGRATORS):
        for c, nu in enumerate((0.1, 0.3, 0.5, 0.7, 0.9)):
            ax = axs[r, c]
            R = Region(integ, nu)
            top = R.mu_top() if not R.empty_c else 0
            mls = np.linspace(-0.05*top, top*1.0, 200)
            lo_c = np.array([R.m_min_c(m)[0] for m in mls]); hi_c = np.array([R.m_max_c(m)[0] for m in mls])
            ax.plot(lo_c, mls, color='#1f77b4', lw=1.5, label='centred: lower')
            ax.plot(hi_c, mls, color='#d62728', lw=1.5, label='centred: upper')
            mm = np.linspace(-1, 2*M_CAP + 10, 3)
            ax.plot(mm, R.mt_lo - nu*mm, '--', color='#2ca02c', lw=1, label='zero slope: lower')
            ax.plot(mm, R.mt_hi - nu*mm, '--', color='#9467bd', lw=1, label='zero slope: upper')
            I = np.array([R.m_range(m) for m in np.linspace(0, top, 120)])
            ax.fill_betweenx(np.linspace(0, top, 120), I[:, 0], I[:, 1], color='#bbbbbb', alpha=0.5, label='intersection')
            i = int(round(nu/DNU)); nd = box_nodes[integ]
            if nd['valid'][i]:
                ax.add_patch(plt.Rectangle((nd['m_lo'][i], 0), nd['m_hi'][i] - nd['m_lo'][i], nd['mu_hi'][i],
                                           fill=False, ec='k', lw=1.5, label='explicit box'))
            ax.plot([1], [0], 'k*', ms=12, label='host (1,0)')
            xmax = min(np.nanmax(I[:, 1])*1.05, 2*M_CAP + 2) if np.isfinite(np.nanmax(I[:, 1])) else 3
            ax.set_xlim(min(-0.2, np.nanmin(I[:, 0]) - 0.1), xmax); ax.set_ylim(-0.03*top, top*1.05)
            ax.set_xlabel('m_h'); ax.set_ylabel('mu_l'); ax.set_title(f"{TABLEAU_NAMES[integ]}, nu = {nu}")
            if r == 0 and c == 0:
                ax.legend(fontsize=8, loc='upper right')
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'second_order_regions.png'), dpi=80); plt.close()
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for integ, col in zip(INTEGRATORS, ('#1f77b4', '#d62728')):
        nd = box_nodes[integ]; nu = np.array(nd['nu']); ok = np.array(nd['valid'])
        recs = regions[integ]
        ex_lo = np.array([rr.get('I_m_min_mu0', np.nan) for rr in recs]); ex_hi = np.array([rr.get('I_m_max_mu0', np.nan) for rr in recs])
        axs[0].semilogy(nu[ok], np.array(nd['m_lo'])[ok], color=col, label=f'{integ} box m_lo')
        axs[0].semilogy(nu, ex_lo, ':', color=col, label=f'{integ} exact lower (mu_l=0)')
        axs[0].semilogy(nu[1:], nu[1:]**3/(3 if integ == 'ssp332' else 1), '--', color=col, lw=0.8, label=f'{integ} long-wave estimate')
        axs[1].plot(nu[ok], np.array(nd['m_hi'])[ok], color=col, label=f'{integ} box m_hi')
        axs[1].plot(nu, np.minimum(ex_hi, 12), ':', color=col, label=f'{integ} exact upper (mu_l=0)')
        axs[2].plot(nu[ok], np.array(nd['mu_hi'])[ok], color=col, label=f'{integ} box mu_hi')
    axs[0].set_title('lower bound of m_h'); axs[1].set_title('upper bound of m_h'); axs[2].set_title('upper bound of mu_l')
    for ax in axs:
        ax.set_xlabel('nu'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, 'second_order_box_explicit.png'), dpi=80); plt.close()
    say(f"\n=== F. figures written to {os.path.relpath(FIG)} ===")


def main():
    t0 = time.time()
    os.makedirs(TAB, exist_ok=True)
    say("second_order.py: exact admissible sets of the second-order IMEX host (explicit subsystem)")
    symb = section_A()
    regions = section_B()
    box_nodes, box_bf = section_C(regions)
    s2res = section_D(box_nodes)
    bfres = section_E(regions)
    section_F(regions, box_nodes)
    meta = dict(conventions=__doc__.split('What this script does')[0].strip(), integrators=TABLEAU_NAMES,
                stability_polynomials={'ssp332': '1 + z + z^2/2 + z^3/12', 'lsdirk2': '1 + z + z^2/2'},
                real_axis_extent={k: REAL_EXT[k] for k in INTEGRATORS}, nu_grid_step=DNU)
    with open(os.path.join(TAB, 'second_order_regions.json'), 'w') as f:
        json.dump(dict(meta=meta, regions_s2_0=regions, brute_force=bfres), f, indent=1)
    with open(os.path.join(TAB, 'second_order_box_explicit.json'), 'w') as f:
        json.dump(dict(meta=dict(meta, rule=("m_lo = (1+margin) x lower bound at mu_l = 0, rounded up (6 s.f.); top-right "
                                              "corner on the ray (b + t/nu, t), b = max(1, m_lo), t = (1-margin) t_max, "
                                              "capped at m_h = m_cap; m_hi, mu_hi rounded down (6 s.f.)"),
                                  margin=MARGIN, m_cap=M_CAP,
                                  interpolation=("on [nu_k, nu_k+1]: m_lo = max, m_hi = min, mu_hi = min of the two nodes; "
                                                 "valid only if both nodes are valid"),
                                  guarantee=("explicit subsystem, both slopes (centred, zero), every s2 in [0,1]: node corners "
                                             "certified in exact arithmetic; between nodes by convexity in (nu, nu m_h, mu_l)")),
                       nodes=box_nodes, brute_force=box_bf), f, indent=1)
    with open(os.path.join(TAB, 'second_order_s2.json'), 'w') as f:
        json.dump(s2res, f, indent=1)
    say(f"\nwrote tables/second_order_regions.json, tables/second_order_box_explicit.json, tables/second_order_s2.json"
        f"  ({time.time()-t0:.0f} s)")


if __name__ == '__main__':
    main()
