#ifndef IMEX2_1D_HPP
#define IMEX2_1D_HPP

#include "imex1.hpp"

namespace imex1d {

constexpr int RK_S = 3;
constexpr double RK_AE[RK_S][RK_S] = {{0.0, 0.0, 0.0},
                                      {0.5, 0.0, 0.0},
                                      {0.5, 0.5, 0.0}};
constexpr double RK_AI[RK_S][RK_S] = {{0.25,      0.0,       0.0},
                                      {0.0,       0.25,      0.0},
                                      {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}};

inline double mm2(double a, double b) {
    return (a * b <= 0.0) ? 0.0 : (std::fabs(a) < std::fabs(b) ? a : b);
}

inline void advective_div2(const Vec& rho, const Vec& q, const Vec& E,
                           const Params& P, double adt, double dt_full,
                           Vec& Dr, Vec& Dq, Vec& DE)
{
    const int N = (int)rho.size();
    Ext r{rho, N, P.bc}, qe{q, N, P.bc}, Ee{E, N, P.bc};
    const double dtd = adt / P.dx;
    const double dtd_sig = dt_full / P.dx;
    Dr.assign(N, 0.0); Dq.assign(N, 0.0); DE.assign(N, 0.0);

    double rsc = 0.0, usc = 0.0;
    if (P.mec) {
        for (int i = 0; i < N; ++i) {
            rsc = std::max(rsc, std::fabs(rho[i]));
            usc = std::max(usc, std::fabs(q[i] / std::max(rho[i], RHO_MIN)));
        }
    }

    Vec sl(N + 4);
#ifdef MEC_NOLIM


    auto slope = [&](const Ext& a, int c) { return 0.5 * (a(c + 1) - a(c - 1)); };
#else
    auto slope = [&](const Ext& a, int c) { return mm2(a(c) - a(c - 1), a(c + 1) - a(c)); };
#endif
    Vec Fr(N + 1), Fm(N + 1), FE(N + 1);
#if defined(MEC_GLF) || defined(MEC_LFFLOOR)
    double gmax = SMALL;
    for (int i = 0; i < N; ++i)
        gmax = std::max(gmax, std::fabs(q[i] / std::max(rho[i], RHO_MIN)));
#endif
    for (int f = 0; f <= N; ++f) {
        const double rL = r(f - 1) + 0.5 * slope(r, f - 1);
        const double rR = r(f) - 0.5 * slope(r, f);
        const double qL = qe(f - 1) + 0.5 * slope(qe, f - 1);
        const double qR = qe(f) - 0.5 * slope(qe, f);
        const double EL = Ee(f - 1) + 0.5 * slope(Ee, f - 1);
        const double ER = Ee(f) - 0.5 * slope(Ee, f);
        const double rLs = std::max(rL, RHO_MIN), rRs = std::max(rR, RHO_MIN);
        const double uL = qL / rLs, uR = qR / rRs;
        const double kL = 0.5 * P.eps * qL * qL / rLs;
        const double kR = 0.5 * P.eps * qR * qR / rRs;
#if defined(MEC_GLF)
        const double smax = gmax;
#elif defined(MEC_LFFLOOR)
        const double smax = std::max({std::fabs(uL), std::fabs(uR), MEC_LFFLOOR * gmax, SMALL});
#else
        const double smax = std::max({std::fabs(uL), std::fabs(uR), SMALL});
#endif
        Fr[f] = 0.5 * (qL + qR)           - 0.5 * smax * (rR - rL);
        Fm[f] = 0.5 * (qL * uL + qR * uR) - 0.5 * smax * (qR - qL);
        FE[f] = 0.5 * (kL * uL + kR * uR) - 0.5 * smax * (ER - EL);

        if (P.mec) {
            double rs[4], us[4], ps[4], gr[4], gm[4], ge[4];
            for (int o = 0; o < 4; ++o) {
                const int c = f - 2 + o;
                const double rc = std::max(r(c), RHO_MIN), qc = qe(c), Ec = Ee(c);
                rs[o] = r(c); us[o] = qc / rc;
                ps[o] = pres(rc, qc, Ec, P.eps);
                const double kc = 0.5 * P.eps * qc * qc / rc;
                gr[o] = qc; gm[o] = qc * (qc / rc); ge[o] = kc * (qc / rc);
            }
            double s1, s2;
            mec::sigma_face(rs, us, ps[1], ps[2], dtd_sig, P.eps, rsc, usc, s1, s2, true);
            const double B2r = 0.5 * (gr[3] - gr[2] - gr[1] + gr[0]);
            const double B2m = 0.5 * (gm[3] - gm[2] - gm[1] + gm[0]);
            const double B2e = 0.5 * (ge[3] - ge[2] - ge[1] + ge[0]);
            const double dFr = 0.5 * smax * s1 * (rR - rL) + (1.0 / 12.0) * s2 * B2r;
            const double dFm = 0.5 * smax * s1 * (qR - qL) + (1.0 / 12.0) * s2 * B2m;
            const double dFe = 0.5 * smax * s1 * (ER - EL) + (1.0 / 12.0) * s2 * B2e;
            const double cap = 0.9 * std::min(rLs, rRs) / (2.0 * dtd);
            const double th = std::min(1.0, cap / std::max(std::fabs(dFr), 1e-300));
            Fr[f] += th * dFr;
            Fm[f] += th * dFm;
            FE[f] += th * dFe;
        }
    }
    for (int i = 0; i < N; ++i) {
        Dr[i] = (Fr[i + 1] - Fr[i]) / P.dx;
        Dq[i] = (Fm[i + 1] - Fm[i]) / P.dx;
        DE[i] = (FE[i + 1] - FE[i]) / P.dx;
    }
}

inline void pressure_stage(const Vec& rho, const Vec& q, const Vec& E,
                           const Vec& p_in, double dt_eff, const Params& P,
                           Vec& q_o, Vec& k_o, Vec& p_o)
{
    const int N = (int)rho.size();
    const double hdtdx = 0.5 * dt_eff / P.dx;
    const double sig_c = hdtdx * hdtdx / P.eps, gm1 = GAMMA - 1.0;
    Vec inv_rho(N), b(N), h(N);
    for (int i = 0; i < N; ++i) inv_rho[i] = 1.0 / std::max(rho[i], RHO_MIN);
    q_o = q;
    p_o.resize(N);
    for (int i = 0; i < N; ++i) p_o[i] = std::max(p_in[i], P_MIN);
    Ext qb{q, N, P.bc};

    Vec beta_mk;
    for (int it = 0; it < P.picard; ++it) {
        for (int i = 0; i < N; ++i)
            h[i] = std::max(GAMMA * p_o[i] * inv_rho[i] / gm1, 0.0);
        Ext he{h, N, P.bc};
        const bool mk = (P.closure == Closure::mk);
        if (mk) beta_mk.resize(N);
        for (int i = 0; i < N; ++i) {
            const double k_const = mk
                ? 0.5 * P.eps * q_o[i] * q[i] * inv_rho[i]
                : 0.5 * P.eps * q_o[i] * q_o[i] * inv_rho[i];
            if (mk) beta_mk[i] = 0.5 * hdtdx * q_o[i] * inv_rho[i];
            b[i] = E[i] - k_const - hdtdx * (he(i + 1) * qb(i + 1) - he(i - 1) * qb(i - 1));
        }
        auto Amul = [&](const Vec& pin, Vec& out) {
            Ext pe{pin, N, P.bc};
            Ext hh{h, N, P.bc};
            for (int i = 0; i < N; ++i) {
                out[i] = (1.0 / gm1 + sig_c * (hh(i + 1) + hh(i - 1))) * pe(i)
                       - sig_c * hh(i + 1) * pe(i + 2) - sig_c * hh(i - 1) * pe(i - 2);
                if (!beta_mk.empty()) out[i] -= beta_mk[i] * (pe(i + 1) - pe(i - 1));
            }
        };
        gmres(Amul, b, p_o, P.gmres_tol, P.gmres_maxit, P.gmres_restart);
        for (int i = 0; i < N; ++i) p_o[i] = std::max(p_o[i], P_MIN);
        Ext pe{p_o, N, P.bc};
        for (int i = 0; i < N; ++i)
            q_o[i] = q[i] - hdtdx / P.eps * (pe(i + 1) - pe(i - 1));
    }
    k_o.resize(N);
    for (int i = 0; i < N; ++i)
        k_o[i] = 0.5 * P.eps * q_o[i] * q_o[i] * inv_rho[i];
}

inline void step2(State& S, const Params& P, double dt)
{
    const int N = (int)S.rho.size();
    const double gm1 = GAMMA - 1.0;
    std::vector<Vec> Hr(RK_S, Vec(N, 0.0)), Hq(RK_S, Vec(N, 0.0)), HE(RK_S, Vec(N, 0.0));
    Vec Qer(N), Qeq(N), QeE(N), Qsr(N), Qsq(N), QsE(N);
    Vec p_guess = S.p;

    for (int s = 0; s < RK_S; ++s) {
        for (int i = 0; i < N; ++i) {
            double er = S.rho[i], eq = S.q[i], eE = S.E[i];
            double ir = S.rho[i], iq = S.q[i], iE = S.E[i];
            for (int j = 0; j < s; ++j) {
                er += RK_AE[s][j] * dt * Hr[j][i];
                eq += RK_AE[s][j] * dt * Hq[j][i];
                eE += RK_AE[s][j] * dt * HE[j][i];
                ir += RK_AI[s][j] * dt * Hr[j][i];
                iq += RK_AI[s][j] * dt * Hq[j][i];
                iE += RK_AI[s][j] * dt * HE[j][i];
            }
            Qer[i] = std::max(er, RHO_MIN); Qeq[i] = eq; QeE[i] = eE;
            Qsr[i] = std::max(ir, RHO_MIN); Qsq[i] = iq; QsE[i] = iE;
        }
        const double adt = RK_AI[s][s] * dt;
        Vec Dr, Dq, DE;
        advective_div2(Qer, Qeq, QeE, P, adt, dt, Dr, Dq, DE);
        Vec rho_s(N), fq(N), fE(N);
        for (int i = 0; i < N; ++i) {
            rho_s[i] = std::max(Qsr[i] - adt * Dr[i], RHO_MIN);
            fq[i] = Qsq[i] - adt * Dq[i];
            fE[i] = QsE[i] - adt * DE[i];
        }
        Vec qs, ks, ps;
        pressure_stage(rho_s, fq, fE, p_guess, adt, P, qs, ks, ps);
        for (int i = 0; i < N; ++i) {
            const double Es = std::max(ps[i] / gm1 + ks[i], ks[i] + P_MIN / gm1);
            Hr[s][i] = (rho_s[i] - Qsr[i]) / adt;
            Hq[s][i] = (qs[i] - Qsq[i]) / adt;
            HE[s][i] = (Es - QsE[i]) / adt;
            if (s == RK_S - 1) {
                S.rho[i] = rho_s[i];
                S.q[i] = qs[i];
                S.E[i] = Es;
                S.p[i] = ps[i];
            }
        }
        p_guess = ps;
    }
}

inline int run2(State& S, const Params& P, double T)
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
        step2(S, P, dt);
        t += dt; ++steps;
    }
    return steps;
}

}
#endif
