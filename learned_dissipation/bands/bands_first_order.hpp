// bands_first_order.hpp -- exact linear-stability (von Neumann) admissible sets for the learned
// dissipation operator (LDO) on the FIRST-ORDER all-Mach IMEX host.  Header-only C++17, no
// dependencies.  Mirrors learned_dissipation/bands/first_order.py (derivations: FIRST_ORDER.md).
//
// Conventions (per interface, frozen coefficients):
//   nu = a dt/dx  (material-speed Courant number; |nu| is used),
//   mu = s_eff dt/dx (dimensionless diffusion number; Rusanov host: mu = nu),
//   s2 = dispersion channel, face flux  F = (f_L+f_R)/2 - (dx/dt) mu (q_R-q_L)/2 + c1 s2 B2,
//        c1 = -1/6, B2 = (f_{i+2} - f_{i+1} - f_i + f_{i-1})/2.
//   1D amplification: G = 1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S],  S = sin^2(phi/2).
//   2D (s2 = 0):      G = 1 - 2 mu_x S_x - 2 mu_y S_y - i (nu_x sin phi_x + nu_y sin phi_y).
//
// Guarantees (proved in FIRST_ORDER.md, brute-force verified by first_order.py and the test):
//   * band_1d(nu, s2) returns the EXACT admissible interval [mu_min, mu_max] (empty -> ok = false);
//     its edges satisfy max_phi |G| <= 1 + O(1e-16).  For s2 in [s2_full_min(nu), s2_full_max(nu)]
//     (which contains [-3, 3/4 (1-nu^2)]) the interval is [nu^2, 1] (closed form, no iteration).
//   * box_2d(nu_x, nu_y, w_x) returns per-direction intervals whose product lies inside the exact
//     2D stable set K = {mu >= 0 : mu_x + mu_y <= 1, nu_x^2/mu_x + nu_y^2/mu_y <= 1}; any choice
//     (mu_x, mu_y) in the box is stable.  The host (|nu_x|, |nu_y|) is inside the box for the default
//     split w_x = 1/2; for a general split (sum_cap = 1) it is inside iff
//     |nu_x|/(1+nt) <= w_x <= 1 - |nu_y|/(1+nt), nt = |nu_x| + |nu_y| (e.g. w_x = 1 with nu_y != 0 excludes it).
//   * The same sets are exact for the linearised coupled first-order IMEX step (implicit pressure
//     subsystem, Picard-converged), for every Mach number.  With the production setting of TWO
//     lagged Picard iterations, stay below mu_cap_picard2_1d(nu) (only binds for nu > 0.7709); that rule
//     holds for s2 in [-2, 0] only (see the validity note at mu_cap_picard2_1d).
#ifndef LDO_BANDS_FIRST_ORDER_HPP
#define LDO_BANDS_FIRST_ORDER_HPP

#include <algorithm>
#include <cmath>
#include <limits>

namespace ldo {
namespace bands1 {

constexpr double kSqrt3 = 1.7320508075688772935;
constexpr double kMuA = 0.61803398874989484820;  // (sqrt5-1)/2: type change of the s2 < 0 edge
constexpr double kNuA = 0.78615137775742328607;  // sqrt(kMuA)
constexpr double kTA = 2.0 - 3.0 * kMuA;          // fold parameter at kNuA
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Band {
    double lo, hi;  // admissible mu-interval (NaN if !ok)
    bool ok;
};

struct S2Range {
    double lo, hi;        // feasible s2-interval for this nu (+-inf for nu = 0)
    double mu_lo, mu_hi;  // collapse values of the mu-band at s2 = lo and s2 = hi
    bool ok;              // false iff |nu| > 1
};

struct Box2D {
    double lo_x, hi_x, lo_y, hi_y;
    bool ok;  // false iff |nu_x| + |nu_y| > 1
};

// ---------------------------------------------------------------------------------------------
// closed-form thresholds (1D)
// ---------------------------------------------------------------------------------------------
// mu_min(nu, s2) = nu^2 (Lax-Wendroff point admissible) <=> s2 in [s2_lw_min, s2_lw_max]
inline double s2_lw_max(double nu) { nu = std::fabs(nu); return 0.75 * (1.0 - nu * nu); }
inline double s2_lw_min(double nu) {
    nu = std::fabs(nu);
    return -3.0 * (1.0 + std::sqrt(std::max(0.0, 1.0 - nu * nu)));
}
// mu_max(nu, s2) = 1 (Lax-Friedrichs point admissible) <=> s2 in [s2_lf_min, s2_lf_max]
inline double s2_lf_max(double nu) { nu = std::fabs(nu); return nu == 0.0 ? kInf : 1.5 * (1.0 / nu - 1.0); }
inline double s2_lf_min(double nu) { nu = std::fabs(nu); return nu == 0.0 ? -kInf : -1.5 * (1.0 + 1.0 / nu); }
// whole band [nu^2, 1] admissible <=> s2 in [s2_full_min, s2_full_max]  (contains [-3, 3/4(1-nu^2)])
inline double s2_full_min(double nu) { return std::max(s2_lw_min(nu), s2_lf_min(nu)); }
inline double s2_full_max(double nu) { return std::min(s2_lw_max(nu), s2_lf_max(nu)); }

namespace detail {

// increasing scalar function on [lo, hi]: bisection to the last representable midpoint
template <class F>
inline double invert_increasing(F&& fun, double target, double lo, double hi) {
    for (int it = 0; it < 300; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (mid <= lo || mid >= hi) break;
        if (fun(mid) < target) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

inline double fold_upper_nu(double t) { const double u = 1.0 + 2.0 * t; return kSqrt3 * (2.0 + t) * t / (u * std::sqrt(u)); }
inline double fold_lower_nu(double t) { const double u = 1.0 - 2.0 * t; return kSqrt3 * (2.0 - t) * t / (u * std::sqrt(u)); }

// edge of the sublevel set {F <= 0} of a convex F between x_out (F > 0) and x_in (F <= 0);
// F(x, value, slope).  Newton from the infeasible side, then probing + bisection.
template <class F>
inline double convex_edge(F&& f, double x_out, double x_in) {
    double a = x_out, b = x_in, x = a;
    for (int it = 0; it < 100; ++it) {
        double v = 0.0, d = 0.0;
        f(x, v, d);
        if (v <= 0.0) { b = x; break; }
        a = x;
        double xn = (d != 0.0 && std::isfinite(d)) ? x - v / d : 0.5 * (a + b);
        if ((xn - a) * (b - a) <= 0.0 || (xn - b) * (b - a) > 0.0) xn = 0.5 * (a + b);
        if (std::fabs(xn - x) <= 1e-16 * std::max(1.0, std::fabs(x))) break;
        x = xn;
    }
    const double sgn = (b > a) ? 1.0 : -1.0;
    double h = 4e-16 * std::max(1.0, std::fabs(a));
    while (std::fabs(b - a) > h) {
        const double c = a + sgn * h;
        double v = 0.0, d = 0.0;
        f(c, v, d);
        if (v <= 0.0) { b = c; break; }
        a = c;
        h *= 4.0;
    }
    for (int it = 0; it < 200; ++it) {
        const double m = 0.5 * (a + b);
        if (m == a || m == b) break;
        double v = 0.0, d = 0.0;
        f(m, v, d);
        if (v <= 0.0) b = m; else a = m;
    }
    return b;
}

}  // namespace detail

// Psi(mu) = max_{S in [0,1]} [S mu^2 - mu + nu^2 (1-S)(1+(2/3)s2 S)^2]  (exact; convex in mu),
// S* = argmax;  dPsi/dmu = 2 S* mu - 1.  The scheme is stable  <=>  Psi(mu) <= 0.
inline void psi_1d(double mu, double nu, double s2, double& val, double& Sstar) {
    const double a = 2.0 * s2 / 3.0, n2 = nu * nu;
    auto Phi = [&](double S) { const double t = 1.0 + a * S; return S * mu * mu - mu + n2 * (1.0 - S) * t * t; };
    val = Phi(0.0);
    Sstar = 0.0;
    double v = Phi(1.0);
    if (v > val) { val = v; Sstar = 1.0; }
    if (a != 0.0 && n2 > 0.0) {
        const double A = 3.0 * a * a, B = 4.0 * a - 2.0 * a * a, C = -(mu * mu / n2 + 2.0 * a - 1.0);
        const double disc = B * B - 4.0 * A * C;
        if (disc >= 0.0) {
            const double q = -0.5 * (B + std::copysign(std::sqrt(disc), B));
            const double r[2] = {A != 0.0 ? q / A : -1.0, q != 0.0 ? C / q : -1.0};
            for (double S : r)
                if (S > 0.0 && S < 1.0) {
                    v = Phi(S);
                    if (v > val) { val = v; Sstar = S; }
                }
        }
    }
}

namespace detail {
// s2 > 0 edge (fold): nu = mu*(3mu*-2)/(2mu*-1)^{3/2}, s2_hi = 3mu*(1-mu*)/(3mu*-2); t = 3mu*-2 in (0,1]
inline void upper_edge(double nu, double& s2_hi, double& mu_hi) {
    const double t = invert_increasing(fold_upper_nu, nu, 0.0, 1.0);
    mu_hi = (2.0 + t) / 3.0;
    s2_hi = (2.0 + t) * (1.0 - t) / (3.0 * t);
}
// s2 < 0 edge: Lax-Wendroff collapse for nu >= nu_A, fold (t = 2-3mu* in (0, kTA]) below
inline void lower_edge(double nu, double& s2_lo, double& mu_lo) {
    if (nu >= kNuA) {
        s2_lo = s2_lw_min(nu);
        mu_lo = nu * nu;
        return;
    }
    const double t2 = invert_increasing(fold_lower_nu, nu, 0.0, kTA);
    mu_lo = (2.0 - t2) / 3.0;
    s2_lo = -(2.0 - t2) * (1.0 + t2) / (3.0 * t2);
}
}  // namespace detail

// exact feasibility range in s2 (closed-form parametric fold curves, inverted by bisection)
inline S2Range s2_range_1d(double nu) {
    nu = std::fabs(nu);
    if (!(nu <= 1.0)) return {kNaN, kNaN, kNaN, kNaN, false};
    if (nu == 0.0) return {-kInf, kInf, kNaN, kNaN, true};
    if (nu == 1.0) return {-3.0, 0.0, 1.0, 1.0, true};
    S2Range r{};
    r.ok = true;
    detail::upper_edge(nu, r.hi, r.mu_hi);
    detail::lower_edge(nu, r.lo, r.mu_lo);
    return r;
}

// largest / smallest feasible s2 for this nu (some mu works)
inline double s2_max_1d(double nu) { return s2_range_1d(nu).hi; }
inline double s2_min_1d(double nu) { return s2_range_1d(nu).lo; }

inline bool feasible_1d(double nu, double s2 = 0.0) {
    nu = std::fabs(nu);
    if (!(nu <= 1.0) || !std::isfinite(s2)) return false;
    if (nu == 0.0) return true;
    if (s2 >= s2_full_min(nu) && s2 <= s2_full_max(nu)) return true;
    if (nu == 1.0) return false;  // outside [-3, 0]
    double edge = 0.0, mu_c = 0.0;
    if (s2 >= 0.0) {
        detail::upper_edge(nu, edge, mu_c);
        return s2 <= edge;
    }
    detail::lower_edge(nu, edge, mu_c);
    return s2 >= edge;
}

// EXACT admissible diffusion-number interval of the 1D first-order host for given (nu, s2)
inline Band band_1d(double nu, double s2 = 0.0) {
    nu = std::fabs(nu);
    if (!(nu <= 1.0) || !std::isfinite(s2)) return {kNaN, kNaN, false};
    if (nu == 0.0) return {0.0, 1.0, true};
    const double n2 = nu * nu;
    const bool lw = (s2 >= s2_lw_min(nu) && s2 <= s2_lw_max(nu));
    const bool lf = (s2 >= s2_lf_min(nu) && s2 <= s2_lf_max(nu));
    if (lw && lf) return {n2, 1.0, true};  // closed form
    if (nu == 1.0) return {kNaN, kNaN, false};  // feasible only for s2 in [-3, 0]
    double edge = 0.0, mu_c = 0.0;  // mu_c: collapse value, admissible between s2 = 0 and the edge
    if (s2 >= 0.0) {
        detail::upper_edge(nu, edge, mu_c);
        if (s2 > edge) return {kNaN, kNaN, false};
    } else {
        detail::lower_edge(nu, edge, mu_c);
        if (s2 < edge) return {kNaN, kNaN, false};
    }
    auto F = [&](double m, double& v, double& d) {
        double Sst = 0.0;
        psi_1d(m, nu, s2, v, Sst);
        d = 2.0 * Sst * m - 1.0;
    };
    double v0 = 0.0, d0 = 0.0;
    F(mu_c, v0, d0);
    if (v0 > 0.0) return {mu_c, mu_c, true};  // only by rounding, at the edge of feasibility
    const double lo = lw ? n2 : detail::convex_edge(F, n2, mu_c);
    const double hi = lf ? 1.0 : detail::convex_edge(F, 1.0, mu_c);
    return {lo, hi, true};
}

inline double mu_min_1d(double nu, double s2 = 0.0) { const Band b = band_1d(nu, s2); return b.ok ? b.lo : kNaN; }
inline double mu_max_1d(double nu, double s2 = 0.0) { const Band b = band_1d(nu, s2); return b.ok ? b.hi : kNaN; }

// map a network output t in [0,1] (clamped) into [lo, hi]
inline double map_unit(double t, double lo, double hi) {
    t = std::min(1.0, std::max(0.0, t));
    return lo + t * (hi - lo);
}

// Production host with TWO lagged Picard iterations (imex1.hpp default: h and k lagged, p^(0) = p^n).
// The Picard-converged band is exact; with 2 iterations a thin sliver below mu = 1 is unstable at
// near-sonic M (>~ 0.85, worst at M = 1; nothing for M <= 0.8) for nu > 0.7709 (measured largest
// stable mu: 0.999986 at nu = 0.78 ... 0.994919 at 0.99; for nu >= ~0.995 even the host mu = nu is
// unstable at M = 1).  Conservative rule, verified for nu in [0, 0.997] and M in [1e-6, 1]
// (tables/first_order_picard2_caps.json):
//     mu <= mu_cap_picard2_1d(nu)   (empty band if nu^2 > cap, i.e. nu > 0.99700)
// VALIDITY (independent review): this rule was derived for s2 = 0.  It remains valid for s2 in [-2, 0]
// (checked: nu in [0.05, 0.997], mu in [nu^2, cap], M in [1e-6, 1]).  Near the ends of the full-band s2 range
// the 2-Picard sliver is larger.  s2 = -3 makes mu = 1 unstable for nu > 0.6455 and needs mu <= 0.9915 at
// nu = 0.78 (0.963 at nu = 0.97), e.g. |lambda|^2 - 1 = 2.8e-2 at nu = 0.77, s2 = -3, mu = 1, M = 1.
// s2 = +0.3 makes mu = 1 unstable for nu > 0.741.  So with picard = 2 keep s2 in [-2, 0], or run 1, 3 or
// converged Picard iterations; those are stable on the whole (mu, s2) product set for M <= 1.
// MACH LIMIT (round-1 review, learned/SPEC.md section 4.1): all of this is for the reassembly energy update and
// M <= 1.  At supersonic M the capped 2-Picard band needs nu <= 0.708 (M = 1.1), 0.603 (1.5), ~0.51 (M >= 5);
// 3 Picard iterations need nu <= 0.931 at M = 3 (0.742 as M -> inf with the conservative energy update); only the
// converged iteration is stable at every M.  host1d/ldo1d.hpp limits dt accordingly (the Mach guard).
inline double mu_cap_picard2_1d(double nu) { return std::fabs(nu) <= 0.77 ? 1.0 : 0.994; }

// ---------------------------------------------------------------------------------------------
// 2D first-order host (s2 = 0)
// ---------------------------------------------------------------------------------------------
// exact stable set K(nu_x, nu_y)
inline bool in_K2(double mu_x, double mu_y, double nu_x, double nu_y, double tol = 0.0) {
    if (mu_x < -tol || mu_y < -tol || mu_x + mu_y > 1.0 + tol) return false;
    double lwf = 0.0;
    if (nu_x != 0.0) { if (mu_x <= 0.0) return false; lwf += nu_x * nu_x / mu_x; }
    if (nu_y != 0.0) { if (mu_y <= 0.0) return false; lwf += nu_y * nu_y / mu_y; }
    return lwf <= 1.0 + tol;
}

// per-direction intervals inside K:  lo_d = |nu_d| (|nu_x|+|nu_y|),  hi_d = lo_d + w_d (sum_cap - nt^2),
// w_x = w_x (clamped to [0,1]), w_y = 1 - w_x.  nu_d = 0 still allows adding dissipation (hi_d > 0).
// sum_cap = 1 (default) is exact for the explicit step and the Picard-converged coupled step;
// pass sum_cap_picard2_2d(nt) for the production 2-Picard host.  w_x = 1 recovers the 1D band.
inline Box2D box_2d(double nu_x, double nu_y, double w_x = 0.5, double sum_cap = 1.0) {
    const double ax = std::fabs(nu_x), ay = std::fabs(nu_y), nt = ax + ay;
    if (!(nt <= 1.0) || !(nt * nt <= sum_cap)) return {kNaN, kNaN, kNaN, kNaN, false};
    w_x = std::min(1.0, std::max(0.0, w_x));
    const double room = sum_cap - nt * nt, lox = ax * nt, loy = ay * nt;
    return {lox, lox + w_x * room, loy, loy + (1.0 - w_x) * room, true};
}

// Production 2-Picard host, 2D: conservative cap on mu_x + mu_y (measured worst case over angles and
// splits: grid-aligned flow with all extra dissipation transverse), verified for M in [1e-6, 1].
inline double sum_cap_picard2_2d(double nt) { return 1.0 - std::min(0.006, 0.0125 * std::fabs(nt)); }

// ---------------------------------------------------------------------------------------------
// brute-force helpers (used by the tests)
// ---------------------------------------------------------------------------------------------
inline double amp_abs_1d(double phi, double nu, double mu, double s2) {
    const double S = std::sin(0.5 * phi) * std::sin(0.5 * phi);
    const double re = 1.0 - 2.0 * mu * S, im = nu * std::sin(phi) * (1.0 + (2.0 / 3.0) * s2 * S);
    return std::hypot(re, im);
}

}  // namespace bands1
}  // namespace ldo

#endif  // LDO_BANDS_FIRST_ORDER_HPP
