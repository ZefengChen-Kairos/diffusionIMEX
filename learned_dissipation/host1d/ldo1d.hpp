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
//     band is then capped at bands1::mu_cap_picard2_1d(nu) (Params::picard2_cap). 1, 3 or more Picard
//     iterations are stable on the whole band and are not capped.
#include <cmath>
#include <algorithm>
#include <functional>
#include <vector>
#include "upstream/1d/imex1.hpp"
#include "../bands/bands_first_order.hpp"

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

enum class Dose { host, lw, lxf, constant, ev };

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
};

// Upper edge of the admissible band for the coupled step: 1, or the 2-Picard cap (valid for s2 in [-2, 0]).
inline double mu_upper(const Params& P, double nu) {
    return (P.picard2_cap && P.host.picard == 2) ? ldo::bands1::mu_cap_picard2_1d(nu) : 1.0;
}

struct Stats {
    long faces = 0, limited = 0, below_host = 0;
    double viol_lo = 0.0, viol_hi = 0.0;   // max violation of mu_eff >= nu^2 and mu_eff <= mu_upper (should stay 0)
    double sum_a = 0.0;
    long clip_p = 0;                       // cells where the pressure floor was hit
    double fct_viol = 0.0;                 // max violation of the FCT density bounds after limiting (should be ~0)
    long solves = 0, capped = 0;           // pressure solves, and solves that stopped at the iteration cap
    double max_relres = 0.0;               // worst final relative residual of a pressure solve
};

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
    Vec Ar(N + 1, 0.0), Am(N + 1, 0.0), AE(N + 1, 0.0), sL(N + 1, 0.0), sE(N + 1, 0.0);

    const bool startup = cx.steps < P.startup;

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
        const double mu_hi = mu_upper(P, lam * smax);

        // --- dose: level a in [-1, 1] ---
        double a = 0.0;
        if (!startup) {
            switch (P.dose) {
                case Dose::host: a = 0.0; break;
                case Dose::lw: a = -1.0; break;
                case Dose::lxf: a = 1.0; break;
                case Dose::constant: a = P.a_const; break;
                case Dose::ev: {
                    if (!nuE.empty()) {
                        const double nu = lam * smax;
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
        }
        const double s_eff = s_of_level(a, smax, lam, mu_hi);
        const double s_low = std::max(s_eff, smax);   // monotone low-order speed (>= host)

        // low-order flux: identical expression to the upstream host when s_low == smax
        Fr[f] = 0.5 * (qL + qR)           - 0.5 * s_low * (rR - rL);
        Fm[f] = 0.5 * (qL * uL + qR * uR) - 0.5 * s_low * (qR - qL);
        FE[f] = 0.5 * (kL * uL + kR * uR) - 0.5 * s_low * (ER - EL);
        // anti-diffusive part (non-zero only where s_eff < smax, i.e. a < 0)
        const double ds = 0.5 * (s_low - s_eff);
        Ar[f] = ds * (rR - rL); Am[f] = ds * (qR - qL); AE[f] = ds * (ER - EL);
        sL[f] = s_low; sE[f] = s_eff;
        cx.st.sum_a += a;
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
        // diagnostics: the effective level must stay inside [nu^2, mu_upper]
        const double rL = std::max(r(f - 1), RHO_MIN), rR = std::max(r(f), RHO_MIN);
        const double smax = std::max({std::fabs(q(f - 1) / rL), std::fabs(q(f) / rR), SMALL});
        const double nu = lam * smax;
        const double mu_eff = lam * (sL[f] - al * (sL[f] - sE[f]));
        cx.st.viol_lo = std::max(cx.st.viol_lo, nu * nu - mu_eff);
        cx.st.viol_hi = std::max(cx.st.viol_hi, mu_eff - mu_upper(P, nu));
        cx.st.faces++;
        if (sE[f] < sL[f]) { cx.st.below_host++; if (al < 1.0) cx.st.limited++; }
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

// Time loop with the upstream time-step rule (acoustic CFL for the first `startup` steps, convective after).
inline int run(State& S, const Params& P, double T, Ctx& cx)
{
    const imex1d::Params& H = P.host;
    const int N = (int)S.rho.size();
    double t = 0.0;
    while (t < T - 1e-13) {
        double spd = SMALL;
        for (int i = 0; i < N; ++i) {
            const double rr = std::max(S.rho[i], RHO_MIN);
            const double uu = std::fabs(S.q[i] / rr);
            const double cc = std::sqrt(GAMMA * imex1d::pres(S.rho[i], S.q[i], S.E[i], H.eps) / (H.eps * rr));
            spd = std::max(spd, (H.acoustic_dt || cx.steps < P.startup) ? uu + cc : uu);
        }
        const double dt = std::min(H.cfl * H.dx / spd, T - t);
        step(S, P, dt, cx);
        t += dt; ++cx.steps;
    }
    return cx.steps;
}

}  // namespace ldo1d
#endif
