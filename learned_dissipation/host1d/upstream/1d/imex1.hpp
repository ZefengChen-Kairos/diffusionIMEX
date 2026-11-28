#ifndef IMEX1D_HPP
#define IMEX1D_HPP

#include <vector>
#include <cmath>
#include <algorithm>
#include <functional>
#include "../mec/mec_correction.hpp"

namespace imex1d {

constexpr double GAMMA = 1.4, RHO_MIN = 1e-12, P_MIN = 1e-12, SMALL = 1e-14;
using Vec = std::vector<double>;

enum class BC { transmissive, periodic };
enum class Closure { dk, mk };

struct Params {
    double dx;
    double eps      = 1.0;
    double cfl      = 0.4;
    BC bc           = BC::transmissive;
    Closure closure = Closure::dk;
    bool mec        = false;
    bool acoustic_dt = false;
    int picard      = 2;
    double gmres_tol = 1e-10;
    int gmres_maxit = 4000, gmres_restart = 30;
};

struct State { Vec rho, q, E, p; };

inline double pres(double r, double q, double E, double eps) {
    return std::max((GAMMA - 1.0) * (E - eps * 0.5 * q * q / std::max(r, RHO_MIN)), P_MIN);
}

inline State init(const Vec& rho, const Vec& u, const Vec& p, double eps) {
    const int N = (int)rho.size();
    State S; S.rho = rho; S.q.resize(N); S.E.resize(N); S.p = p;
    for (int i = 0; i < N; ++i) {
        S.q[i] = rho[i] * u[i];
        S.E[i] = p[i] / (GAMMA - 1.0) + 0.5 * eps * rho[i] * u[i] * u[i];
    }
    return S;
}

struct Ext {
    const Vec& a; int N; BC bc;
    double operator()(int j) const {
        if (bc == BC::periodic) return a[((j % N) + N) % N];
        return a[std::min(std::max(j, 0), N - 1)];
    }
};

inline void advective_flux(const State& S, const Params& P, double dt,
                           Vec& Fr, Vec& Fm, Vec& FE)
{
    const int N = (int)S.rho.size();
    Ext r{S.rho, N, P.bc}, q{S.q, N, P.bc}, E{S.E, N, P.bc};
    Fr.assign(N + 1, 0.0); Fm.assign(N + 1, 0.0); FE.assign(N + 1, 0.0);

    double rsc = 0.0, usc = 0.0;
    if (P.mec) {
        for (int i = 0; i < N; ++i) {
            rsc = std::max(rsc, std::fabs(S.rho[i]));
            usc = std::max(usc, std::fabs(S.q[i] / std::max(S.rho[i], RHO_MIN)));
        }
    }
#if defined(MEC_GLF) || defined(MEC_LFFLOOR)
    double gmax = SMALL;
    for (int i = 0; i < N; ++i)
        gmax = std::max(gmax, std::fabs(S.q[i] / std::max(S.rho[i], RHO_MIN)));
#endif

    for (int f = 0; f <= N; ++f) {
        const double rL = std::max(r(f - 1), RHO_MIN), rR = std::max(r(f), RHO_MIN);
        const double qL = q(f - 1), qR = q(f);
        const double EL = E(f - 1), ER = E(f);
        const double uL = qL / rL, uR = qR / rR;
        const double kL = 0.5 * P.eps * qL * qL / rL, kR = 0.5 * P.eps * qR * qR / rR;
#ifdef MEC_GLF
        double smax = gmax;
#elif defined(MEC_LFFLOOR)
        double smax = std::max({std::fabs(uL), std::fabs(uR), MEC_LFFLOOR * gmax, SMALL});
#else
        double smax = std::max({std::fabs(uL), std::fabs(uR), SMALL});
#endif
        Fr[f] = 0.5 * (qL + qR)           - 0.5 * smax * (rR - rL);
        Fm[f] = 0.5 * (qL * uL + qR * uR) - 0.5 * smax * (qR - qL);
        FE[f] = 0.5 * (kL * uL + kR * uR) - 0.5 * smax * (ER - EL);

        if (P.mec) {
            double rs[4], us[4], ps[4], gr[4], gm[4], ge[4];
            for (int o = 0; o < 4; ++o) {
                const int c = f - 2 + o;
                const double rc = std::max(r(c), RHO_MIN), qc = q(c), Ec = E(c);
                rs[o] = r(c); us[o] = qc / rc;
                ps[o] = pres(rc, qc, Ec, P.eps);
                const double kc = 0.5 * P.eps * qc * qc / rc;
                gr[o] = qc; gm[o] = qc * (qc / rc); ge[o] = kc * (qc / rc);
            }
            double s1, s2;
            mec::sigma_face(rs, us, ps[1], ps[2], dt / P.dx, P.eps, rsc, usc, s1, s2);
            const double B2r = 0.5 * (gr[3] - gr[2] - gr[1] + gr[0]);
            const double B2m = 0.5 * (gm[3] - gm[2] - gm[1] + gm[0]);
            const double B2e = 0.5 * (ge[3] - ge[2] - ge[1] + ge[0]);
            const double dFr = 0.5 * smax * s1 * (rR - rL) - (1.0 / 6.0) * s2 * B2r;
            const double dFm = 0.5 * smax * s1 * (qR - qL) - (1.0 / 6.0) * s2 * B2m;
            const double dFe = 0.5 * smax * s1 * (ER - EL) - (1.0 / 6.0) * s2 * B2e;
            const double cap = 0.9 * std::min(rL, rR) / (2.0 * dt / P.dx);
            const double th = std::min(1.0, cap / std::max(std::fabs(dFr), 1e-300));
            Fr[f] += th * dFr;
            Fm[f] += th * dFm;
            FE[f] += th * dFe;
        }
    }
}

inline void gmres(const std::function<void(const Vec&, Vec&)>& Amul, const Vec& b, Vec& x,
                  double tol, int maxit, int m)
{
    const int N = (int)b.size();
    x.assign(N, 0.0);
    Vec Ax(N), rvec(N), w(N);
    auto dot = [&](const Vec& a, const Vec& c) {
        double s = 0; for (int i = 0; i < N; ++i) s += a[i] * c[i]; return s; };
    const double bnrm = std::sqrt(std::max(dot(b, b), 1e-300));
    int iters = 0;
    while (iters < maxit) {
        Amul(x, Ax);
        for (int i = 0; i < N; ++i) rvec[i] = b[i] - Ax[i];
        double beta = std::sqrt(dot(rvec, rvec));
        if (beta / bnrm < tol) return;
        const int mm = std::min(m, maxit - iters);
        std::vector<Vec> V(mm + 1, Vec(N));
        std::vector<Vec> H(mm + 1, Vec(mm, 0.0));
        Vec cs(mm, 0.0), sn(mm, 0.0), g(mm + 1, 0.0);
        for (int i = 0; i < N; ++i) V[0][i] = rvec[i] / beta;
        g[0] = beta;
        int j = 0;
        for (; j < mm; ++j) {
            Amul(V[j], w);
            for (int l = 0; l <= j; ++l) {
                H[l][j] = dot(w, V[l]);
                for (int i = 0; i < N; ++i) w[i] -= H[l][j] * V[l][i];
            }
            H[j + 1][j] = std::sqrt(dot(w, w));
            if (H[j + 1][j] > 1e-300)
                for (int i = 0; i < N; ++i) V[j + 1][i] = w[i] / H[j + 1][j];
            for (int l = 0; l < j; ++l) {
                const double t = cs[l] * H[l][j] + sn[l] * H[l + 1][j];
                H[l + 1][j] = -sn[l] * H[l][j] + cs[l] * H[l + 1][j];
                H[l][j] = t;
            }
            const double d = std::hypot(H[j][j], H[j + 1][j]);
            cs[j] = H[j][j] / d; sn[j] = H[j + 1][j] / d;
            H[j][j] = d; H[j + 1][j] = 0.0;
            g[j + 1] = -sn[j] * g[j]; g[j] = cs[j] * g[j];
            ++iters;
            if (std::fabs(g[j + 1]) / bnrm < tol) { ++j; break; }
        }
        Vec y(j, 0.0);
        for (int l = j - 1; l >= 0; --l) {
            double s = g[l];
            for (int c = l + 1; c < j; ++c) s -= H[l][c] * y[c];
            y[l] = s / H[l][l];
        }
        for (int l = 0; l < j; ++l)
            for (int i = 0; i < N; ++i) x[i] += y[l] * V[l][i];
    }
}

inline void step(State& S, const Params& P, double dt)
{
    const int N = (int)S.rho.size();
    const double dtdx = dt / P.dx, hdtdx = 0.5 * dtdx;
    const double sig_c = hdtdx * hdtdx / P.eps, gm1 = GAMMA - 1.0;

    Vec Fr, Fm, FE;
    advective_flux(S, P, dt, Fr, Fm, FE);
    Vec rho_new(N), fq(N), fE(N), inv_rho(N);
    for (int i = 0; i < N; ++i) {
        rho_new[i] = std::max(S.rho[i] - dtdx * (Fr[i + 1] - Fr[i]), RHO_MIN);
        fq[i] = S.q[i] - dtdx * (Fm[i + 1] - Fm[i]);
        fE[i] = S.E[i] - dtdx * (FE[i + 1] - FE[i]);
        inv_rho[i] = 1.0 / rho_new[i];
    }

    Vec q_pic = fq, p(N), b(N), h(N);
    for (int i = 0; i < N; ++i) p[i] = std::max(S.p[i], P_MIN);
    Ext fqe{fq, N, P.bc};

    for (int it = 0; it < P.picard; ++it) {
        for (int i = 0; i < N; ++i)
            h[i] = std::max(GAMMA * p[i] / (gm1 * rho_new[i]), 0.0);
        Ext he{h, N, P.bc};
        Vec hp(N), hm(N), beta_mk;
        for (int i = 0; i < N; ++i) { hp[i] = he(i + 1); hm[i] = he(i - 1); }
        if (P.closure == Closure::mk) {
            beta_mk.resize(N);
            for (int i = 0; i < N; ++i) beta_mk[i] = 0.5 * hdtdx * q_pic[i] * inv_rho[i];
        }
        for (int i = 0; i < N; ++i) {
            const double k_const = (P.closure == Closure::mk)
                ? 0.5 * P.eps * q_pic[i] * fq[i] * inv_rho[i]
                : 0.5 * P.eps * q_pic[i] * q_pic[i] * inv_rho[i];
            b[i] = fE[i] - k_const - hdtdx * (hp[i] * fqe(i + 1) - hm[i] * fqe(i - 1));
        }
        auto Amul = [&](const Vec& pin, Vec& out) {
            Ext pe{pin, N, P.bc};
            for (int i = 0; i < N; ++i) {
                out[i] = (1.0 / gm1 + sig_c * (hp[i] + hm[i])) * pe(i)
                       - sig_c * hp[i] * pe(i + 2) - sig_c * hm[i] * pe(i - 2);
                if (!beta_mk.empty()) out[i] -= beta_mk[i] * (pe(i + 1) - pe(i - 1));
            }
        };
        gmres(Amul, b, p, P.gmres_tol, P.gmres_maxit, P.gmres_restart);
        for (int i = 0; i < N; ++i) p[i] = std::max(p[i], P_MIN);
        Ext pe{p, N, P.bc};
        for (int i = 0; i < N; ++i)
            q_pic[i] = fq[i] - hdtdx / P.eps * (pe(i + 1) - pe(i - 1));
    }

    for (int i = 0; i < N; ++i) {
        const double k_pic = 0.5 * P.eps * q_pic[i] * q_pic[i] * inv_rho[i];
        S.rho[i] = rho_new[i];
        S.q[i] = q_pic[i];
        S.E[i] = std::max(p[i] / gm1 + k_pic, k_pic + P_MIN / gm1);
        S.p[i] = std::max(gm1 * (S.E[i] - k_pic), P_MIN);
    }
}

inline int run(State& S, const Params& P, double T)
{
    const int N = (int)S.rho.size();
    double t = 0.0; int steps = 0;
    while (t < T - 1e-13) {
        double spd = SMALL;
        for (int i = 0; i < N; ++i) {
            const double rr = std::max(S.rho[i], RHO_MIN);
            const double uu = std::fabs(S.q[i] / rr);
            const double cc = std::sqrt(GAMMA * pres(S.rho[i], S.q[i], S.E[i], P.eps) / (P.eps * rr));
            spd = std::max(spd, (P.acoustic_dt || steps < 5) ? uu + cc : uu);
        }
        const double dt = std::min(P.cfl * P.dx / spd, T - t);
        step(S, P, dt);
        t += dt; ++steps;
    }
    return steps;
}

}
#endif
