#ifndef LDO1D_HPP
#define LDO1D_HPP
// Learned-dissipation operator (LDO) prototype on the first-order all-Mach IMEX host (1D).
//
// Host: upstream/1d/imex1.hpp, copied unchanged from the MEC repository. This file adds:
//   * a per-face dissipation level a in [-1, 1], mapped into the exact fully discrete band of the
//     forward-Euler host, mu = s_eff*dt/dx in [nu^2, 1] with nu = max(|u_L|,|u_R|)*dt/dx:
//        a = -1 -> mu = nu^2 (Lax-Wendroff, least stable dissipation)
//        a =  0 -> mu = nu   (the Rusanov host, reproduced bit for bit)
//        a = +1 -> mu = 1    (Lax-Friedrichs, most stable dissipation)
//     Any a in [-1, 1] gives a linearly stable frozen-coefficient scheme (see bands/FIRST_ORDER.md);
//   * Zalesak FCT on density: the part of the flux with less dissipation than the host is limited by one
//     factor alpha_f in [0, 1] per face, shared by all components, so mu_eff stays inside [mu_target, mu_host];
//   * dose policies: host, Lax-Wendroff (a = -1), Lax-Friedrichs (a = +1), constant a, entropy viscosity;
//   * an optional conservative energy update after the Picard loop (host fix; see digests/host.md);
//   * with the upstream default of 2 lagged Picard iterations the coupled step has a thin unstable sliver just
//     below mu = 1 for nu > 0.7709 at near-sonic Mach numbers (bands/FIRST_ORDER.md); the upper edge of the
//     band is then capped at bands1::mu_cap_picard2_1d(nu) (Params::picard2_cap). That cap was derived for the
//     reassembly update (ce=0), s2 in [-2, 0] and local Mach numbers M <= 1 only;
//   * the learned dose, round 1 (learned/SPEC.md): a dispersion channel s2 per face (the term -(1/6) s2 B2 of the
//     band analysis, added to the anti-diffusive part, so the FCT limits it as well) and the dose Dose::net, a
//     small network (ldo_net.hpp) that maps 8 dimensionless face features to (a, s2) inside the product set
//     [nu^2, mu_upper] x [s2_lo, s2_hi] of the exact joint admissible set. With s2 = 0 the operator performs
//     exactly the floating-point operations it performed before the dispersion channel existed;
//   * the validated stability domain of the coupled step (learned/SPEC.md, section 4). The band analysis is exact for
//     converged Picard; with a fixed number of lagged Picard iterations the product set is linearly stable only for
//     face Courant numbers nu <= nu_limit(M) at the local Mach number M (measured with the linearised step, confirmed
//     on this code): the host fix (ce=1, picard=3) for nu <= 1 up to M = 1.5 but only for nu < 0.742 as M -> inf
//     (e.g. nu = 0.95 at M = 2 grows by 11% per step, even at the host dose). run() therefore limits dt so that
//     nu_f <= nu_limit(M_f) at every face (the Mach guard: on by default with the host fix, Params::mach_guard),
//     and advective_flux() counts the faces outside the domain (Stats::dom_faces). The guard binds only where the
//     local Mach number exceeds 1.5 and nu exceeds 0.7, so every result outside that regime is unchanged. ce=1
//     requires picard = 3 (with 2 lagged iterations it is unstable even at s2 = 0 on the capped band, at M ~ 0.6-1).
#include <cmath>
#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>
#include "upstream/1d/imex1.hpp"
#include "../bands/bands_first_order.hpp"
#include "ldo_net.hpp"

namespace ldo1d {

using imex1d::Vec;
using imex1d::State;
using imex1d::BC;
using imex1d::Closure;
using imex1d::Ext;
using imex1d::GAMMA;
using imex1d::RHO_MIN;
using imex1d::P_MIN;
using imex1d::SMALL;

enum class Dose { host, lw, lxf, constant, ev, net };

constexpr int kFeatures = 8;     // face features x0..x7 (learned/SPEC.md, section 2), the input of Dose::net
constexpr int kDumpFields = 15;  // per-face dump record: f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu

struct Params {
    imex1d::Params host;        // dx, eps, cfl, bc, closure, picard, gmres settings (host.mec must stay false)
    Dose dose = Dose::host;
    double a_const = 0.0;       // Dose::constant
    double c_ev = 1.0;          // Dose::ev: entropy-viscosity constant
    double ev_amax = 0.0;       // Dose::ev: upper level (0 = never above the host, as in classical EV)
    bool fct = true;            // limit the anti-diffusive part (only active where a < 0)
    bool cons_energy = false;   // conservative energy update after the Picard loop
    bool jacobi = false;        // Jacobi (diagonal) right preconditioner for the pressure GMRES
    bool warm = false;          // warm-start GMRES from the current pressure iterate (upstream starts from 0)
    int startup = 5;            // first steps: acoustic CFL and host dose (as in the upstream run())
    bool picard2_cap = true;    // host.picard == 2: cap the upper band edge at mu_cap_picard2_1d(nu) (s2 = 0)
    const Net* net = nullptr;   // Dose::net: the network (8 inputs, 2 outputs; not owned)
    double s2_const = 0.0;      // s2 of the non-network doses, clamped into [s2_lo, s2_hi] per face (0: no dispersion term)
    int mach_guard = -1;        // run(): limit dt to the validated (M, nu) domain; -1: on iff cons_energy, 0: off, 1: on
};

// Upper edge of the admissible band for the coupled step: 1, or the 2-Picard cap (derived for ce=0, s2 in [-2, 0],
// local Mach numbers M <= 1).
inline double mu_upper(const Params& P, double nu) {
    return (P.picard2_cap && P.host.picard == 2) ? ldo::bands1::mu_cap_picard2_1d(nu) : 1.0;
}

// Validated stability domain of the coupled step (learned/SPEC.md, section 4): at a face with local Mach number M the
// whole product set [nu^2, mu_upper] x [s2_lo, s2_hi] is linearly stable for nu <= nu_limit(M), a conservative
// piecewise-linear lower bound of the measured boundary nu*(M) (linearised step, 7 x 7 grid of the product set plus
// the host point, 721 wave numbers; spot checks in 50-digit arithmetic; one-step Fourier matrices of this code agree
// with the model to 9e-9 for M >= 0.1, experiments/verify_prototype.py):
//     nu_limit(M) = nu_a for M <= M_a,  linear from nu_a to nu_b on [M_a, M_b],  nu_b for M >= M_b (also NaN).
//   ce=1 picard=3 (host fix):  1    up to 1.5, 0.7  from 2   (nu* = 1 up to M = 1.55, 0.991 at 1.57, 0.952 at 1.65,
//                                                             0.862 at 2, 0.787 at 3, 0.746 at 10, 0.7425 at 1000)
//   ce=0 picard=3:             1    up to 2,   0.8  from 3   (nu* = 1 up to 2.3, 0.977 at 2.5, 0.931 at 3, 0.853 at 20)
//   ce=0 picard=2, cap on:     0.99 up to 1,   0.45 above 1  (nu* = 0.994 up to M = 1.01, 0.708 at 1.1, 0.603 at 1.5,
//                                                             0.561 at 2, decreasing to about 0.5)
// Every other configuration (MK closure, picard = 1 or >= 4 with ce=0, p2cap=0) has no validated domain (ok = false):
// picard = 1 is unstable at M = 1.5 already at nu = 0.5. ce=1 with picard != 3 is rejected by check_config().
struct Domain {
    bool ok = false;
    double nu_a = 1.0, M_a = 0.0, M_b = 0.0, nu_b = 1.0;
};

inline Domain stability_domain(const Params& P) {
    const imex1d::Params& H = P.host;
    Domain D;
    if (H.closure != Closure::dk) return D;
    if (P.cons_energy) {
        if (H.picard == 3) { D.ok = true; D.nu_a = 1.0; D.M_a = 1.5; D.M_b = 2.0; D.nu_b = 0.7; }
    } else if (H.picard == 3) {
        D.ok = true; D.nu_a = 1.0; D.M_a = 2.0; D.M_b = 3.0; D.nu_b = 0.8;
    } else if (H.picard == 2 && P.picard2_cap) {
        D.ok = true; D.nu_a = 0.99; D.M_a = 1.0; D.M_b = 1.0; D.nu_b = 0.45;
    }
    return D;
}

inline double nu_limit(const Domain& D, double M) {
    if (M <= D.M_a) return D.nu_a;
    if (M < D.M_b) return D.nu_a + (D.nu_b - D.nu_a) * ((M - D.M_a) / (D.M_b - D.M_a));
    return D.nu_b;
}

// Is the Mach guard of run() on? (Params::mach_guard; -1: on iff the host fix's conservative energy update is on.)
inline bool guard_on(const Params& P) { return P.mach_guard < 0 ? P.cons_energy : P.mach_guard != 0; }

// Configurations the operator refuses (std::invalid_argument): fewer than 1 Picard iteration; the conservative energy
// update with picard != 3 (picard = 2 is unstable even at s2 = 0 on the capped band, e.g. +2.8e-3 per step at nu = 0.6,
// M = 1, mu = 1; other counts are not validated); the network dose or a dispersion term with the MK closure (the band
// analysis with s2 covers the DK closure only); the Mach guard on a configuration without a validated domain.
inline void check_config(const Params& P) {
    const imex1d::Params& H = P.host;
    if (H.picard < 1) throw std::invalid_argument("ldo1d: picard must be >= 1");
    if (P.cons_energy && H.picard != 3)
        throw std::invalid_argument("ldo1d: the conservative energy update (ce=1) is validated with picard = 3 only "
                                    "(learned/SPEC.md, section 4)");
    if (H.closure == Closure::mk && (P.dose == Dose::net || P.s2_const != 0.0))
        throw std::invalid_argument("ldo1d: the network dose and the dispersion term need the DK closure");
    if (P.mach_guard > 0 && !stability_domain(P).ok)
        throw std::invalid_argument("ldo1d: no validated stability domain for this configuration (Mach guard)");
}

struct Stats {
    long faces = 0, limited = 0, below_host = 0;
    double viol_lo = 0.0, viol_hi = 0.0;   // max violation of mu_eff >= nu^2 and mu_eff <= mu_upper (should stay 0)
    double sum_a = 0.0;                    // sum of the level a (clamped to [-1, 1]) over faces
    long clip_p = 0;                       // cells where the pressure floor was hit
    double fct_viol = 0.0;                 // max violation of the FCT density bounds after limiting (should be ~0)
    long solves = 0, capped = 0;           // pressure solves, and solves that stopped at the iteration cap
    double max_relres = 0.0;               // worst final relative residual of a pressure solve
    double sum_s2 = 0.0;                   // sum of s2_eff = alpha s2 over faces
    double sum_s2w = 0.0, sum_absA = 0.0;  // sum of |A_rho| s2_eff and of |A_rho| (mean s2_eff, header slot 18)
    double viol_joint = 0.0;               // max violation of the explicit joint set: band_1d(x0, s2_eff), capped at
                                           // mu_upper, and the 2-Picard s2 range [-2, 0] (not a stability certificate)
    long dom_faces = 0;                    // faces with nu > nu_limit(M_f) + 1e-12 (validated domain; 0 if !ok)
    double dom_excess = 0.0;               // max over faces of nu - nu_limit(M_f) (0 if every face is inside)
    double max_mach = 0.0;                 // largest face Mach number M_f = max(M_L, M_R)
    long guard_steps = 0;                  // steps whose dt the Mach guard reduced
};

// s2 range of the output mapping (learned/SPEC.md, section 4). [nu^2, mu_upper] x [s2_lo, s2_hi] lies inside the
// exact joint admissible set of the first-order host (bands/FIRST_ORDER.md: the full band [nu^2, 1] holds for s2 in
// [-3, 3/4 (1 - nu^2)]); with 2 Picard iterations the cap mu_upper is valid for s2 in [-2, 0] only.
inline void s2_range(const Params& P, double x0, double& s2_lo, double& s2_hi) {
    if (P.picard2_cap && P.host.picard == 2) { s2_lo = -2.0; s2_hi = 0.0; }
    else { s2_lo = -3.0; s2_hi = 0.75 * (1.0 - x0 * x0); }
}

// Smoothness of two consecutive differences, in [-1, 1]: 1 for a linear profile, 0 next to a jump or a flat side,
// < 0 at an extremum.
inline double smooth_phi(double a, double b, double ref) {
    const double e = 1e-6 * ref;
    return 2.0 * a * b / (a * a + b * b + e * e);
}

// Face features x[0..7] of face f (learned/SPEC.md, section 2) from the per-cell primitive values
// rho_c = max(rho, RHO_MIN), u_c = q / rho_c, p_c = pres(rho, q, E, eps), read through Ext on the stencil
// c_k = f-2+k, k = 0..3. nu = lam * max(|u_1|, |u_2|, SMALL).
inline void face_features(const Ext& rc, const Ext& uc, const Ext& pc, int f, double lam, double nu,
                          double x[kFeatures])
{
    const double r0 = rc(f - 2), r1 = rc(f - 1), r2 = rc(f), r3 = rc(f + 1);
    const double p0 = pc(f - 2), p1 = pc(f - 1), p2 = pc(f), p3 = pc(f + 1);
    const double u1 = uc(f - 1), u2 = uc(f);
    x[0] = std::min(nu, 1.0);
    x[1] = std::min(1.0, std::max(-1.0, lam * (u2 - u1)));
    x[2] = std::fabs(r2 - r1) / (r2 + r1);
    x[3] = std::fabs(p2 - p1) / (p2 + p1);
    // upwind weight of the c_0 side: wu = (1 + r)/2, r = u_f / smax in [-1, 1] (u_f = (u_1 + u_2)/2): 1 in uniform
    // flow to the right, 0 to the left, 1/2 at a symmetric stagnation point. Continuous in the state and mirror
    // symmetric bit for bit (x -> -x, u -> -u gives r -> -r, which swaps wu and wd exactly).
    const double smax = std::max({std::fabs(u1), std::fabs(u2), SMALL});
    const double r = (0.5 * (u1 + u2)) / smax;
    const double wu = 0.5 + 0.5 * r, wd = 0.5 - 0.5 * r;
    auto up_dn = [wu, wd](double v0, double v1, double v2, double v3, double& up, double& dn) {
        const double DL = v1 - v0, DC = v2 - v1, DR = v3 - v2, ref = 0.5 * (v1 + v2);
        const double sl = smooth_phi(DL, DC, ref), sr = smooth_phi(DR, DC, ref);
        up = wu * sl + wd * sr;
        dn = wu * sr + wd * sl;
    };
    up_dn(r0, r1, r2, r3, x[4], x[5]);
    up_dn(p0, p1, p2, p3, x[6], x[7]);
}

// Violation of the explicit joint admissible set at one face: max(lo - mu_eff, mu_eff - min(hi, mu_upper), 0) with
// [lo, hi] = bands1::band_1d(min(nu, 1), s2_eff), and with the 2-Picard cap also max(s2_eff, -2 - s2_eff) (the cap
// holds for s2 in [-2, 0] only); infinity if the band is empty or mu_eff is NaN. Membership in this set is necessary,
// not sufficient, for stability: the coupled step also needs nu inside the validated domain (Stats::dom_faces).
inline double joint_violation(const Params& P, double nu, double mu_eff, double s2_eff) {
    const ldo::bands1::Band b = ldo::bands1::band_1d(std::min(nu, 1.0), s2_eff);
    if (!b.ok || std::isnan(mu_eff)) return std::numeric_limits<double>::infinity();
    double v = std::max({b.lo - mu_eff, mu_eff - std::min(b.hi, mu_upper(P, nu)), 0.0});
    if (P.picard2_cap && P.host.picard == 2) v = std::max({v, s2_eff, -2.0 - s2_eff});
    return v;
}

// GMRES(m) with an optional diagonal right preconditioner and optional warm start. Same Arnoldi/Givens
// structure as imex1d::gmres; returns the final relative residual ||b - A x|| / ||b||.
inline double gmres_pc(const std::function<void(const Vec&, Vec&)>& Amul, const Vec& b, Vec& x,
                       const Vec* minv, bool warm, double tol, int maxit, int m, bool& capped)
{
    const int N = (int)b.size();
    if (!warm || (int)x.size() != N) x.assign(N, 0.0);
    Vec Ax(N), rvec(N), w(N), z(N);
    auto dot = [&](const Vec& a, const Vec& c) { double s = 0; for (int i = 0; i < N; ++i) s += a[i] * c[i]; return s; };
    auto prec = [&](const Vec& v, Vec& out) { for (int i = 0; i < N; ++i) out[i] = minv ? (*minv)[i] * v[i] : v[i]; };
    const double bnrm = std::sqrt(std::max(dot(b, b), 1e-300));
    int iters = 0;
    capped = false;
    while (true) {
        Amul(x, Ax);
        for (int i = 0; i < N; ++i) rvec[i] = b[i] - Ax[i];
        const double beta = std::sqrt(dot(rvec, rvec));
        if (beta / bnrm < tol) return beta / bnrm;
        if (iters >= maxit) { capped = true; return beta / bnrm; }
        const int mm = std::min(m, maxit - iters);
        std::vector<Vec> V(mm + 1, Vec(N));
        std::vector<Vec> Hh(mm + 1, Vec(mm, 0.0));
        Vec cs(mm, 0.0), sn(mm, 0.0), g(mm + 1, 0.0);
        for (int i = 0; i < N; ++i) V[0][i] = rvec[i] / beta;
        g[0] = beta;
        int j = 0;
        for (; j < mm; ++j) {
            prec(V[j], z);
            Amul(z, w);
            for (int l = 0; l <= j; ++l) {
                Hh[l][j] = dot(w, V[l]);
                for (int i = 0; i < N; ++i) w[i] -= Hh[l][j] * V[l][i];
            }
            Hh[j + 1][j] = std::sqrt(dot(w, w));
            if (Hh[j + 1][j] > 1e-300)
                for (int i = 0; i < N; ++i) V[j + 1][i] = w[i] / Hh[j + 1][j];
            for (int l = 0; l < j; ++l) {
                const double t = cs[l] * Hh[l][j] + sn[l] * Hh[l + 1][j];
                Hh[l + 1][j] = -sn[l] * Hh[l][j] + cs[l] * Hh[l + 1][j];
                Hh[l][j] = t;
            }
            const double d = std::hypot(Hh[j][j], Hh[j + 1][j]);
            cs[j] = Hh[j][j] / d; sn[j] = Hh[j + 1][j] / d;
            Hh[j][j] = d; Hh[j + 1][j] = 0.0;
            g[j + 1] = -sn[j] * g[j]; g[j] = cs[j] * g[j];
            ++iters;
            if (std::fabs(g[j + 1]) / bnrm < tol) { ++j; break; }
        }
        Vec y(j, 0.0);
        for (int l = j - 1; l >= 0; --l) {
            double s = g[l];
            for (int c = l + 1; c < j; ++c) s -= Hh[l][c] * y[c];
            y[l] = s / Hh[l][l];
        }
        Vec dxv(N, 0.0);
        for (int l = 0; l < j; ++l)
            for (int i = 0; i < N; ++i) dxv[i] += y[l] * V[l][i];
        prec(dxv, z);
        for (int i = 0; i < N; ++i) x[i] += z[i];
    }
}

struct Ctx {
    Vec eta_prev;
    double dt_prev = 0.0;
    bool have_prev = false;
    int steps = 0;
    Stats st;
    bool want_dump = false;   // keep the per-face records of the latest step in `dump`
    Vec dump;                 // (N+1) records of kDumpFields doubles: f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu
    // optional observer (main_ldo1d trace=): run() calls it with the state, t and dt before every step, and once
    // with dt = 0 after the last step; it only reads the state, so it changes no result
    std::function<void(const State&, double t, double dt)> on_step;
};

// Mathematical entropy of the (rescaled) Euler equations and its flux.
inline double entropy(double r, double p) {
    r = std::max(r, RHO_MIN); p = std::max(p, P_MIN);
    return -r * std::log(p / std::pow(r, GAMMA)) / (GAMMA - 1.0);
}

// Map a level a in [-1,1] to the effective dissipation speed s_eff, given the host speed smax and lam = dt/dx.
//   mu = lam*s_eff;  mu(a=-1) = nu^2, mu(0) = nu, mu(+1) = mu_hi (1, or the 2-Picard cap)  (nu = lam*smax)
inline double s_of_level(double a, double smax, double lam, double mu_hi = 1.0) {
    a = std::min(1.0, std::max(-1.0, a));
    if (a == 0.0) return smax;
    if (a > 0.0) return smax + a * std::max(0.0, mu_hi / lam - smax);
    return smax + a * (smax - lam * smax * smax);
}

inline void advective_flux(const State& S, const Params& P, double dt, Ctx& cx,
                           Vec& Fr, Vec& Fm, Vec& FE)
{
    const imex1d::Params& H = P.host;
    const int N = (int)S.rho.size();
    const double lam = dt / H.dx;
    Ext r{S.rho, N, H.bc}, q{S.q, N, H.bc}, E{S.E, N, H.bc};
    Fr.assign(N + 1, 0.0); Fm.assign(N + 1, 0.0); FE.assign(N + 1, 0.0);
    Vec Ar(N + 1, 0.0), Am(N + 1, 0.0), AE(N + 1, 0.0), sL(N + 1, 0.0), sE(N + 1, 0.0), s2f(N + 1, 0.0);

    const bool startup = cx.steps < P.startup;
    const bool use_net = (P.dose == Dose::net);
    if (use_net && (!P.net || P.net->n_in != kFeatures || P.net->n_out != 2))
        throw std::invalid_argument("ldo1d: Dose::net needs a network with 8 inputs and 2 outputs");

    // local Mach number per cell, M_c = |u_c| / c_c with c_c = sqrt(gamma p_c / (eps rho_c)) (as in run()), for the
    // stability-domain diagnostic (Stats::dom_faces, max_mach); a separate computation, so it changes no result
    const Domain dom = stability_domain(P);
    Vec Mc(N);
    for (int i = 0; i < N; ++i) {
        const double rr = std::max(S.rho[i], RHO_MIN);
        const double cc = std::sqrt(GAMMA * imex1d::pres(S.rho[i], S.q[i], S.E[i], H.eps) / (H.eps * rr));
        Mc[i] = std::fabs(S.q[i] / rr) / cc;
    }
    const Ext mce{Mc, N, H.bc};

    // per-cell primitive values (learned/SPEC.md, section 1) and advective fluxes g = (q, q u, k u), only where they
    // are used: the features (Dose::net, dump) and the dispersion term (s2 != 0 after the startup steps)
    const bool feats = use_net || cx.want_dump;
    const bool disp = !startup && (use_net || P.s2_const != 0.0);
    Vec rc, uc, pc, gm, ge;
    if (feats || disp) {
        rc.resize(N); uc.resize(N); pc.resize(N); gm.resize(N); ge.resize(N);
        for (int i = 0; i < N; ++i) {
            rc[i] = std::max(S.rho[i], RHO_MIN);
            uc[i] = S.q[i] / rc[i];
            pc[i] = imex1d::pres(S.rho[i], S.q[i], S.E[i], H.eps);
            const double kc = 0.5 * H.eps * S.q[i] * S.q[i] / rc[i];
            gm[i] = S.q[i] * uc[i];
            ge[i] = kc * uc[i];
        }
    }
    const Ext rce{rc, N, H.bc}, uce{uc, N, H.bc}, pce{pc, N, H.bc}, gme{gm, N, H.bc}, gee{ge, N, H.bc};
    if (cx.want_dump) cx.dump.assign((size_t)(N + 1) * kDumpFields, 0.0);

    // entropy-viscosity residual per cell (needs the previous step)
    Vec nuE;
    if (P.dose == Dose::ev && !startup && cx.have_prev) {
        nuE.assign(N, 0.0);
        Vec eta(N), psi(N);
        double mean = 0.0;
        for (int i = 0; i < N; ++i) {
            const double rr = std::max(S.rho[i], RHO_MIN);
            const double pp = imex1d::pres(S.rho[i], S.q[i], S.E[i], H.eps);
            eta[i] = entropy(rr, pp); psi[i] = eta[i] * S.q[i] / rr; mean += eta[i];
        }
        mean /= N;
        double norm = 0.0;
        for (int i = 0; i < N; ++i) norm = std::max(norm, std::fabs(eta[i] - mean));
        norm = std::max(norm, 1e-12 * (std::fabs(mean) + 1.0));
        Ext pe{psi, N, H.bc};
        for (int i = 0; i < N; ++i) {
            const double R = (eta[i] - cx.eta_prev[i]) / cx.dt_prev + (pe(i + 1) - pe(i - 1)) / (2.0 * H.dx);
            nuE[i] = P.c_ev * H.dx * H.dx * std::fabs(R) / norm;      // [length^2 / time]
        }
    }

    for (int f = 0; f <= N; ++f) {
        const double rL = std::max(r(f - 1), RHO_MIN), rR = std::max(r(f), RHO_MIN);
        const double qL = q(f - 1), qR = q(f);
        const double EL = E(f - 1), ER = E(f);
        const double uL = qL / rL, uR = qR / rR;
        const double kL = 0.5 * H.eps * qL * qL / rL, kR = 0.5 * H.eps * qR * qR / rR;
        const double smax = std::max({std::fabs(uL), std::fabs(uR), SMALL});
        const double nu = lam * smax;
        const double mu_hi = mu_upper(P, nu);

        // --- features and s2 range ---
        double x[kFeatures] = {std::min(nu, 1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (feats) face_features(rce, uce, pce, f, lam, nu, x);
        double s2_lo = 0.0, s2_hi = 0.0;
        s2_range(P, x[0], s2_lo, s2_hi);

        // --- dose: level a in [-1, 1] and dispersion coefficient s2 in [s2_lo, s2_hi] (host during startup) ---
        double a = 0.0, s2 = 0.0;
        if (!startup) {
            switch (P.dose) {
                case Dose::host: a = 0.0; break;
                case Dose::lw: a = -1.0; break;
                case Dose::lxf: a = 1.0; break;
                case Dose::constant: a = P.a_const; break;
                case Dose::net: {
                    double z[2];
                    P.net->eval(x, z);
                    a = std::tanh(z[0]);
                    const double t = std::tanh(z[1]);
                    s2 = (t >= 0.0) ? t * s2_hi : -t * s2_lo;
                    break;
                }
                case Dose::ev: {
                    if (!nuE.empty()) {
                        const double Ef = std::max(nuE[(f - 1 + N) % N], nuE[f % N]);
                        const double fl = (H.bc == BC::periodic) ? Ef
                                        : std::max(nuE[std::min(std::max(f - 1, 0), N - 1)], nuE[std::min(f, N - 1)]);
                        const double mu_ev = 2.0 * dt * fl / (H.dx * H.dx);
                        if (mu_ev <= nu) a = (nu > nu * nu) ? (mu_ev - nu) / (nu - nu * nu) : 0.0;
                        else a = (mu_hi > nu) ? (mu_ev - nu) / (mu_hi - nu) : 0.0;
                        a = std::min(P.ev_amax, std::max(-1.0, a));
                    }
                    break;
                }
            }
            // constant s2 of the other doses; s2_const = 0 leaves s2 = 0 whatever the state (also NaN: the clamp
            // would return NaN there), so the operator without the dispersion term is reproduced exactly
            if (!use_net && P.s2_const != 0.0) s2 = std::min(s2_hi, std::max(s2_lo, P.s2_const));
            // the level actually used (s_of_level clamps it the same way, so no result changes): the dump and
            // Stats::sum_a record it, also for dose=const with |a| > 1
            a = std::min(1.0, std::max(-1.0, a));
        }
        const double s_eff = s_of_level(a, smax, lam, mu_hi);
        const double s_low = std::max(s_eff, smax);   // monotone low-order speed (>= host)

        // low-order flux: identical expression to the upstream host when s_low == smax
        Fr[f] = 0.5 * (qL + qR)           - 0.5 * s_low * (rR - rL);
        Fm[f] = 0.5 * (qL * uL + qR * uR) - 0.5 * s_low * (qR - qL);
        FE[f] = 0.5 * (kL * uL + kR * uR) - 0.5 * s_low * (ER - EL);
        // anti-diffusive part (non-zero only where s_eff < smax, i.e. a < 0, or s2 != 0)
        const double ds = 0.5 * (s_low - s_eff);
        Ar[f] = ds * (rR - rL); Am[f] = ds * (qR - qL); AE[f] = ds * (ER - EL);
        if (s2 != 0.0) {
            // dispersion term c1 s2 B2 (c1 = -1/6, Fourier symbol (2/3) s2 S of the band analysis), with
            // B2 = (g_3 - g_2 - g_1 + g_0)/2 from the advective fluxes of the stencil cells c_k = f-2+k (as in the
            // MEC path of imex1.hpp); part of the anti-diffusive flux, so the FCT below limits it as well
            const double B2r = 0.5 * (q(f + 1) - q(f) - q(f - 1) + q(f - 2));
            const double B2m = 0.5 * (gme(f + 1) - gme(f) - gme(f - 1) + gme(f - 2));
            const double B2e = 0.5 * (gee(f + 1) - gee(f) - gee(f - 1) + gee(f - 2));
            Ar[f] += -(1.0 / 6.0) * s2 * B2r;
            Am[f] += -(1.0 / 6.0) * s2 * B2m;
            AE[f] += -(1.0 / 6.0) * s2 * B2e;
        }
        sL[f] = s_low; sE[f] = s_eff; s2f[f] = s2;
        cx.st.sum_a += a;
        if (cx.want_dump) {
            double* D = &cx.dump[(size_t)f * kDumpFields];
            D[0] = f;
            for (int k = 0; k < kFeatures; ++k) D[1 + k] = x[k];
            D[9] = a; D[10] = s2;
        }
    }

    // --- Zalesak FCT on density (bounds from rho^n and the low-order rho^L over {i-1,i,i+1}) ---
    Vec alpha(N + 1, 1.0);
    Vec bmax, bmin;
    if (P.fct) {
        Vec rhoL(N), Pp(N), Pm(N), Rp(N, 1.0), Rm(N, 1.0);
        bmax.assign(N, 0.0); bmin.assign(N, 0.0);
        for (int i = 0; i < N; ++i) rhoL[i] = S.rho[i] - lam * (Fr[i + 1] - Fr[i]);
        Ext rl{rhoL, N, H.bc};
        for (int i = 0; i < N; ++i) {
            double mx = std::max({r(i - 1), r(i), r(i + 1), rl(i - 1), rl(i), rl(i + 1)});
            double mn = std::min({r(i - 1), r(i), r(i + 1), rl(i - 1), rl(i), rl(i + 1)});
            mn = std::max(mn, RHO_MIN);
            bmax[i] = mx; bmin[i] = mn;
            const double inL = lam * Ar[i], inR = -lam * Ar[i + 1];          // anti-diffusive inflow into cell i
            const double pp = std::max(0.0, inL) + std::max(0.0, inR);
            const double pm = std::min(0.0, inL) + std::min(0.0, inR);
            const double qp = mx - rhoL[i], qm = mn - rhoL[i];
            Rp[i] = (pp > 0.0) ? std::min(1.0, std::max(0.0, qp) / pp) : 1.0;
            Rm[i] = (pm < 0.0) ? std::min(1.0, std::min(0.0, qm) / pm) : 1.0;
        }
        Ext rp{Rp, N, H.bc}, rm{Rm, N, H.bc};
        for (int f = 0; f <= N; ++f) {
            if (Ar[f] == 0.0 && Am[f] == 0.0 && AE[f] == 0.0) continue;
            alpha[f] = (Ar[f] >= 0.0) ? std::min(rp(f), rm(f - 1)) : std::min(rp(f - 1), rm(f));
        }
    }
    for (int f = 0; f <= N; ++f) {
        const double al = alpha[f];
        Fr[f] += al * Ar[f]; Fm[f] += al * Am[f]; FE[f] += al * AE[f];
        // diagnostics: the effective level must stay inside [nu^2, mu_upper], and the effective pair
        // (mu_eff, s2_eff), a convex combination of (lam s_low, 0) and (lam s_eff, s2), inside the joint set
        const double rL = std::max(r(f - 1), RHO_MIN), rR = std::max(r(f), RHO_MIN);
        const double smax = std::max({std::fabs(q(f - 1) / rL), std::fabs(q(f) / rR), SMALL});
        const double nu = lam * smax;
        const double mu_eff = lam * (sL[f] - al * (sL[f] - sE[f]));
        const double s2_eff = al * s2f[f];
        cx.st.viol_lo = std::max(cx.st.viol_lo, nu * nu - mu_eff);
        cx.st.viol_hi = std::max(cx.st.viol_hi, mu_eff - mu_upper(P, nu));
        cx.st.sum_s2 += s2_eff;
        // |A_rho|-weighted mean of s2_eff (header slot 18): faces whose anti-diffusive flux is at round-off level, where
        // alpha is arbitrary, carry no weight
        const double wA = std::fabs(Ar[f]);
        cx.st.sum_absA += wA;
        cx.st.sum_s2w += wA * s2_eff;
        cx.st.viol_joint = std::max(cx.st.viol_joint, joint_violation(P, nu, mu_eff, s2_eff));
        // validated stability domain: nu <= nu_limit(M_f), M_f = max(M_L, M_R)
        const double Mf = std::max(mce(f - 1), mce(f));
        cx.st.max_mach = std::max(cx.st.max_mach, Mf);
        if (dom.ok) {
            const double ex = nu - nu_limit(dom, Mf);
            if (ex > 1e-12) cx.st.dom_faces++;
            cx.st.dom_excess = std::max(cx.st.dom_excess, ex);
        }
        cx.st.faces++;
        if (sE[f] < sL[f]) { cx.st.below_host++; if (al < 1.0) cx.st.limited++; }
        if (cx.want_dump) {
            double* D = &cx.dump[(size_t)f * kDumpFields];
            D[11] = al; D[12] = mu_eff; D[13] = s2_eff; D[14] = nu;
        }
    }
    if (P.fct) {   // the limited density update must respect the local bounds (up to round-off)
        for (int i = 0; i < N; ++i) {
            const double rn = S.rho[i] - lam * (Fr[i + 1] - Fr[i]);
            const double sc = std::max(1.0, std::fabs(bmax[i]));
            cx.st.fct_viol = std::max(cx.st.fct_viol, std::max(rn - bmax[i], bmin[i] - rn) / sc);
        }
    }
}

// One first-order IMEX step: explicit LDO advective flux + implicit pressure subsystem (upstream algorithm).
inline void step(State& S, const Params& P, double dt, Ctx& cx)
{
    check_config(P);
    const imex1d::Params& H = P.host;
    const int N = (int)S.rho.size();
    const double dtdx = dt / H.dx, hdtdx = 0.5 * dtdx;
    const double sig_c = hdtdx * hdtdx / H.eps, gm1 = GAMMA - 1.0;

    Vec eta_now;
    if (P.dose == Dose::ev) {
        eta_now.resize(N);
        for (int i = 0; i < N; ++i)
            eta_now[i] = entropy(S.rho[i], imex1d::pres(S.rho[i], S.q[i], S.E[i], H.eps));
    }

    Vec Fr, Fm, FE;
    advective_flux(S, P, dt, cx, Fr, Fm, FE);
    Vec rho_new(N), fq(N), fE(N), inv_rho(N);
    for (int i = 0; i < N; ++i) {
        rho_new[i] = std::max(S.rho[i] - dtdx * (Fr[i + 1] - Fr[i]), RHO_MIN);
        fq[i] = S.q[i] - dtdx * (Fm[i + 1] - Fm[i]);
        fE[i] = S.E[i] - dtdx * (FE[i + 1] - FE[i]);
        inv_rho[i] = 1.0 / rho_new[i];
    }

    Vec q_pic = fq, p(N), b(N), h(N);
    for (int i = 0; i < N; ++i) p[i] = std::max(S.p[i], P_MIN);
    Ext fqe{fq, N, H.bc};
    Vec h_last(N);

    for (int it = 0; it < H.picard; ++it) {
        for (int i = 0; i < N; ++i)
            h[i] = std::max(GAMMA * p[i] / (gm1 * rho_new[i]), 0.0);
        h_last = h;
        Ext he{h, N, H.bc};
        Vec hp(N), hm(N), beta_mk;
        for (int i = 0; i < N; ++i) { hp[i] = he(i + 1); hm[i] = he(i - 1); }
        if (H.closure == Closure::mk) {
            beta_mk.resize(N);
            for (int i = 0; i < N; ++i) beta_mk[i] = 0.5 * hdtdx * q_pic[i] * inv_rho[i];
        }
        for (int i = 0; i < N; ++i) {
            const double k_const = (H.closure == Closure::mk)
                ? 0.5 * H.eps * q_pic[i] * fq[i] * inv_rho[i]
                : 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            b[i] = fE[i] - k_const - hdtdx * (hp[i] * fqe(i + 1) - hm[i] * fqe(i - 1));
        }
        auto Amul = [&](const Vec& pin, Vec& out) {
            Ext pe{pin, N, H.bc};
            for (int i = 0; i < N; ++i) {
                out[i] = (1.0 / gm1 + sig_c * (hp[i] + hm[i])) * pe(i)
                       - sig_c * hp[i] * pe(i + 2) - sig_c * hm[i] * pe(i - 2);
                if (!beta_mk.empty()) out[i] -= beta_mk[i] * (pe(i + 1) - pe(i - 1));
            }
        };
        if (!P.jacobi && !P.warm) {
            imex1d::gmres(Amul, b, p, H.gmres_tol, H.gmres_maxit, H.gmres_restart);   // upstream path
        } else {
            Vec minv;
            if (P.jacobi) {   // diagonal of the operator (the MK terms have zero diagonal)
                minv.resize(N);
                for (int i = 0; i < N; ++i) minv[i] = 1.0 / (1.0 / gm1 + sig_c * (hp[i] + hm[i]));
            }
            bool capped = false;
            const double rr = gmres_pc(Amul, b, p, P.jacobi ? &minv : nullptr, P.warm,
                                       H.gmres_tol, H.gmres_maxit, H.gmres_restart, capped);
            cx.st.solves++; if (capped) cx.st.capped++;
            cx.st.max_relres = std::max(cx.st.max_relres, rr);
        }
        for (int i = 0; i < N; ++i) p[i] = std::max(p[i], P_MIN);
        Ext pe{p, N, H.bc};
        for (int i = 0; i < N; ++i)
            q_pic[i] = fq[i] - hdtdx / H.eps * (pe(i + 1) - pe(i - 1));
    }

    if (!P.cons_energy) {
        for (int i = 0; i < N; ++i) {                      // upstream reassembly (not energy conservative)
            const double k_pic = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            S.rho[i] = rho_new[i];
            S.q[i] = q_pic[i];
            S.E[i] = std::max(p[i] / gm1 + k_pic, k_pic + P_MIN / gm1);
            S.p[i] = std::max(gm1 * (S.E[i] - k_pic), P_MIN);
        }
    } else {
        // conservative energy update with the final momentum and the enthalpy of the last linear solve:
        // E^{n+1} = E* - dt/(2dx) [(h q)_{i+1} - (h q)_{i-1}]  (telescopes), then p from the EOS.
        Ext hl{h_last, N, H.bc}, qn{q_pic, N, H.bc};
        for (int i = 0; i < N; ++i) {
            const double k_new = 0.5 * H.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            double En = fE[i] - hdtdx * (hl(i + 1) * qn(i + 1) - hl(i - 1) * qn(i - 1));
            double pn = gm1 * (En - k_new);
            if (pn < P_MIN) { pn = P_MIN; En = k_new + P_MIN / gm1; cx.st.clip_p++; }
            S.rho[i] = rho_new[i];
            S.q[i] = q_pic[i];
            S.E[i] = En;
            S.p[i] = pn;
        }
    }

    if (P.dose == Dose::ev) { cx.eta_prev = eta_now; cx.dt_prev = dt; cx.have_prev = true; }
}

// Mach guard (learned/SPEC.md, section 4): the largest dt with nu_f = dt smax_f / dx <= nu_limit(M_f) at every face,
// M_f = max(M_L, M_R), smax_f = max(|u_L|, |u_R|, SMALL), from the per-cell |u| and Mach numbers (faces 0..N through
// Ext, as advective_flux reads them).
inline double guard_dt(const Domain& D, const Vec& uabs, const Vec& Mc, BC bc, double dx) {
    const int N = (int)uabs.size();
    const Ext ue{uabs, N, bc}, me{Mc, N, bc};
    double dtg = std::numeric_limits<double>::infinity();
    for (int f = 0; f <= N; ++f) {
        const double smax = std::max({ue(f - 1), ue(f), SMALL});
        dtg = std::min(dtg, nu_limit(D, std::max(me(f - 1), me(f))) * dx / smax);
    }
    return dtg;
}

// Time loop with the upstream time-step rule (acoustic CFL for the first `startup` steps, convective after), limited by
// the Mach guard where it is on (guard_on(P)): dt = min(cfl dx / spd, T - t, guard_dt). Where the guard does not bind,
// dt is the upstream value bit for bit.
inline int run(State& S, const Params& P, double T, Ctx& cx)
{
    check_config(P);
    const imex1d::Params& H = P.host;
    if (!(H.cfl > 0.0 && H.cfl <= 1.0))
        throw std::invalid_argument("ldo1d: cfl must be in (0, 1] (the band [nu^2, 1] is empty for nu > 1)");
    const int N = (int)S.rho.size();
    const bool guard = guard_on(P);
    const Domain dom = stability_domain(P);
    Vec uabs(N), Mc(N);
    double t = 0.0;
    while (t < T - 1e-13) {
        double spd = SMALL;
        for (int i = 0; i < N; ++i) {
            const double rr = std::max(S.rho[i], RHO_MIN);
            const double uu = std::fabs(S.q[i] / rr);
            const double cc = std::sqrt(GAMMA * imex1d::pres(S.rho[i], S.q[i], S.E[i], H.eps) / (H.eps * rr));
            spd = std::max(spd, (H.acoustic_dt || cx.steps < P.startup) ? uu + cc : uu);
            uabs[i] = uu; Mc[i] = uu / cc;
        }
        double dt = std::min(H.cfl * H.dx / spd, T - t);
        if (guard) {
            const double dtg = guard_dt(dom, uabs, Mc, H.bc, H.dx);
            if (dtg < dt) { dt = dtg; ++cx.st.guard_steps; }
        }
        if (cx.on_step) cx.on_step(S, t, dt);
        step(S, P, dt, cx);
        t += dt; ++cx.steps;
    }
    if (cx.on_step) cx.on_step(S, t, 0.0);
    return cx.steps;
}

}  // namespace ldo1d
#endif
