#ifndef GODUNOV_HLLC_HPP
#define GODUNOV_HLLC_HPP

#include <vector>
#include <cmath>
#include <algorithm>

namespace godunov_hllc {

constexpr double GAMMA = 1.4, RHO_MIN = 1e-12, P_MIN = 1e-12, SMALL = 1e-14;
using Vec = std::vector<double>;

enum class BC { transmissive, periodic };

inline double pres(double r, double q, double E, double eps) {
    return std::max((GAMMA - 1.0) * (E - eps * 0.5 * q * q / std::max(r, RHO_MIN)), P_MIN);
}

inline void phys_flux(double r, double q, double E, double eps,
                      double& Fr, double& Fm, double& FE)
{
    const double rs = std::max(r, RHO_MIN);
    const double u = q / rs;
    const double p = pres(rs, q, E, eps);
    Fr = q;
    Fm = q * u + p / eps;
    FE = (E + p) * u;
}

inline void hllc(double rL, double qL, double EL, double rR, double qR, double ER,
                 double eps, double& Fr, double& Fm, double& FE)
{
    rL = std::max(rL, RHO_MIN); rR = std::max(rR, RHO_MIN);
    const double uL = qL / rL, uR = qR / rR;
    const double pL = pres(rL, qL, EL, eps), pR = pres(rR, qR, ER, eps);
    double FLr, FLm, FLE, FRr, FRm, FRE;
    phys_flux(rL, qL, EL, eps, FLr, FLm, FLE);
    phys_flux(rR, qR, ER, eps, FRr, FRm, FRE);
    const double cL = std::sqrt(GAMMA * pL / (eps * rL));
    const double cR = std::sqrt(GAMMA * pR / (eps * rR));
    const double SL = std::min(uL - cL, uR - cR);
    const double SR = std::max(uL + cL, uR + cR);
    const double num = (pR - pL) / eps + rL * uL * (SL - uL) - rR * uR * (SR - uR);
    double den = rL * (SL - uL) - rR * (SR - uR);
    if (std::fabs(den) < SMALL) den = den >= 0 ? SMALL : -SMALL;
    const double SM = num / den;

    const double rsL = rL * (SL - uL) / (SL - SM);
    const double UsL_r = rsL, UsL_m = rsL * SM;
    const double UsL_E = rsL * (EL / rL + (SM - uL) * (eps * SM + pL / (rL * (SL - uL))));
    const double rsR = rR * (SR - uR) / (SR - SM);
    const double UsR_r = rsR, UsR_m = rsR * SM;
    const double UsR_E = rsR * (ER / rR + (SM - uR) * (eps * SM + pR / (rR * (SR - uR))));

    auto pick = [&](double FLx, double FRx, double FsL, double FsR) {
        double f = SM >= 0.0 ? FsL : FsR;
        if (SL >= 0.0) f = FLx;
        if (SR <= 0.0) f = FRx;
        return f;
    };
    Fr = pick(FLr, FRr, FLr + SL * (UsL_r - rL), FRr + SR * (UsR_r - rR));
    Fm = pick(FLm, FRm, FLm + SL * (UsL_m - qL), FRm + SR * (UsR_m - qR));
    FE = pick(FLE, FRE, FLE + SL * (UsL_E - EL), FRE + SR * (UsR_E - ER));
}

struct Ext {
    const Vec& a; int N; BC bc;
    double operator()(int j) const {
        if (bc == BC::periodic) return a[((j % N) + N) % N];
        return a[std::min(std::max(j, 0), N - 1)];
    }
};

inline void step(Vec& rho, Vec& q, Vec& E, double dt, double dx, double eps, BC bc)
{
    const int N = (int)rho.size();
    Ext r{rho, N, bc}, qe{q, N, bc}, Ee{E, N, bc};
    Vec Fr(N + 1), Fm(N + 1), FE(N + 1);
    for (int f = 0; f <= N; ++f)
        hllc(r(f - 1), qe(f - 1), Ee(f - 1), r(f), qe(f), Ee(f), eps,
             Fr[f], Fm[f], FE[f]);
    const double dtdx = dt / dx;
    for (int i = 0; i < N; ++i) {
        rho[i] = std::max(rho[i] - dtdx * (Fr[i + 1] - Fr[i]), RHO_MIN);
        q[i] -= dtdx * (Fm[i + 1] - Fm[i]);
        E[i] -= dtdx * (FE[i + 1] - FE[i]);
        const double ke = 0.5 * eps * q[i] * q[i] / std::max(rho[i], RHO_MIN);
        E[i] = std::max(E[i], ke + P_MIN / (GAMMA - 1.0));
    }
}

inline int run(Vec& rho, Vec& q, Vec& E, double T, double dx, double eps,
               double cfl, BC bc)
{
    const int N = (int)rho.size();
    double t = 0.0; int steps = 0;
    while (t < T - 1e-12) {
        double spd = SMALL;
        for (int i = 0; i < N; ++i) {
            const double rs = std::max(rho[i], RHO_MIN);
            const double c = std::sqrt(GAMMA * pres(rho[i], q[i], E[i], eps) / (eps * rs));
            spd = std::max(spd, std::fabs(q[i] / rs) + c);
        }
        const double dt = std::min(cfl * dx / spd, T - t);
        step(rho, q, E, dt, dx, eps, bc);
        t += dt; ++steps;
    }
    return steps;
}

}
#endif
