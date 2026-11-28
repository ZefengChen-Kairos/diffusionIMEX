// Fourier-mode growth of the unmodified 1D hosts of the MEC repository (copies in host1d/upstream/1d):
//   order 1: imex1d::step  (first-order IMEX, Rusanov, Picard + GMRES pressure solve)
//   order 2: imex1d::step2 (MUSCL-Rusanov, semi-implicit double tableau, Picard + GMRES pressure stages)
// Periodic grid, uniform base state rho0 = u0 = p0 = 1 with eps = gamma M^2 (so the Mach number is M), one Fourier mode
// k of all three conserved variables with amplitude amp, fixed dt = nu dx / u0.  Prints the growth factor per step of
// the modal amplitude over the last quarter of the run and the final amplitude.
//
// Build (see check_production.py, which also generates the LSDIRK2 variant of imex2.hpp):
//   g++ -O2 -std=c++17 -DIMEX2_HEADER='"<path>/imex2.hpp"' [-DMEC_NOLIM] [-DMEC_LFFLOOR=<m>] mode_growth.cpp
//   -DMEC_NOLIM   : centred (unlimited) MUSCL slopes in step2
//   -DMEC_LFFLOOR : Rusanov speed max(|uL|, |uR|, MEC_LFFLOOR max|u|), i.e. a dissipation multiplier m = MEC_LFFLOOR
// Usage: mode_growth <order 1|2> <nu> <M> <N> <k> <steps> <picard> [amp]
//   steps > 0: growth factor per step over the last quarter of a run of that many steps, and final amplitude
//   steps = 0: one-step 3x3 Fourier matrix G(k) of (rho, q, E) by central differences (+-amp, amp*cos(k x));
//              prints the 9 entries row by row as 're im' pairs
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include IMEX2_HEADER

using namespace imex1d;

int main(int argc, char** argv)
{
    if (argc < 8) {
        std::fprintf(stderr, "usage: %s <order 1|2> <nu> <M> <N> <k> <steps> <picard> [amp]\n", argv[0]);
        return 2;
    }
    const int order = std::atoi(argv[1]);
    const double nu = std::atof(argv[2]), M = std::atof(argv[3]);
    const int N = std::atoi(argv[4]), k = std::atoi(argv[5]), nsteps = std::atoi(argv[6]), picard = std::atoi(argv[7]);
    const double amp = argc > 8 ? std::atof(argv[8]) : 1e-6;
    const double rho0 = 1.0, u0 = 1.0, p0 = 1.0;
    Params P;
    P.dx = 1.0 / N;
    P.eps = GAMMA * p0 * M * M / (rho0 * u0 * u0);
    P.bc = BC::periodic;
    P.mec = false;
    P.picard = picard;
    P.gmres_tol = 1e-13;
    P.gmres_maxit = 400;
    P.gmres_restart = N + 8;
    Vec rho(N, rho0), u(N, u0), p(N, p0);
    State S = init(rho, u, p, P.eps);
    const State B = S;
    const double kx = 2.0 * M_PI * k / N;
    const double dt = nu * P.dx / u0;
    auto advance = [&](State& X) {
        if (order == 1) step(X, P, dt);
        else step2(X, P, dt);
    };
    auto coef = [&](const Vec& v, const Vec& b) {   // (1/N) sum (v - b) e^{-i k x}
        std::complex<double> a(0.0, 0.0);
        for (int i = 0; i < N; ++i) a += (v[i] - b[i]) * std::exp(std::complex<double>(0.0, -kx * i));
        return a / double(N);
    };
    if (nsteps == 0) {
        std::complex<double> G[3][3];
        for (int c = 0; c < 3; ++c) {
            State Xp = B, Xm = B;
            Vec* vp[3] = {&Xp.rho, &Xp.q, &Xp.E};
            Vec* vm[3] = {&Xm.rho, &Xm.q, &Xm.E};
            for (int i = 0; i < N; ++i) {
                (*vp[c])[i] += amp * std::cos(kx * i);
                (*vm[c])[i] -= amp * std::cos(kx * i);
            }
            for (int i = 0; i < N; ++i) {
                Xp.p[i] = pres(Xp.rho[i], Xp.q[i], Xp.E[i], P.eps);
                Xm.p[i] = pres(Xm.rho[i], Xm.q[i], Xm.E[i], P.eps);
            }
            advance(Xp);
            advance(Xm);
            const Vec* rp[3] = {&Xp.rho, &Xp.q, &Xp.E};
            const Vec* rm[3] = {&Xm.rho, &Xm.q, &Xm.E};
            for (int r = 0; r < 3; ++r) G[r][c] = coef(*rp[r], *rm[r]) / amp;   // cos -> coefficient amp/2 per sign
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) std::printf("%.15e %.15e\n", G[r][c].real(), G[r][c].imag());
        return 0;
    }
    for (int i = 0; i < N; ++i) {   // generic mix of all three conserved variables
        S.rho[i] += amp * std::cos(kx * i + 0.3);
        S.q[i] += amp * 0.7 * std::cos(kx * i + 1.1);
        S.E[i] += amp * 1.3 * std::cos(kx * i - 0.4);
    }
    for (int i = 0; i < N; ++i) S.p[i] = pres(S.rho[i], S.q[i], S.E[i], P.eps);
    auto modenorm = [&](const State& X) {
        return std::sqrt(std::norm(coef(X.rho, B.rho)) + std::norm(coef(X.q, B.q)) + std::norm(coef(X.E, B.E)));
    };
    std::vector<double> nr(nsteps + 1);
    nr[0] = modenorm(S);
    for (int n = 1; n <= nsteps; ++n) {
        advance(S);
        nr[n] = modenorm(S);
    }
    const int m = nsteps / 4;
    const double rate = std::pow(nr[nsteps] / nr[nsteps - m], 1.0 / m);
    std::printf("%.12f %.3e\n", rate, nr[nsteps]);
    return 0;
}
