#ifndef MEC_CORRECTION_HPP
#define MEC_CORRECTION_HPP

#include <cmath>
#include <algorithm>
#include "mec_weights.hpp"

namespace mec {

constexpr double GAMMA_ = 1.4;

inline void sigma_face(const double r[4], const double un[4], double p1, double p2,
                       double dtdx, double eps, double rscale, double uscale,
                       double& s1, double& s2, bool second_order = false)
{
    auto scell = [](double vm, double v0, double vp, double scale) {
        const double d1 = vp - v0, d0 = v0 - vm;
        return std::fabs(d1 - d0) /
               (std::fabs(d1) + std::fabs(d0) + 1e-3 * (scale + 1e-12));
    };
    const double sr = std::max(scell(r[0],  r[1],  r[2],  rscale),
                               scell(r[1],  r[2],  r[3],  rscale));
    const double su = std::max(scell(un[0], un[1], un[2], uscale),
                               scell(un[1], un[2], un[3], uscale));
    const double rf = 0.5 * (r[1] + r[2]);
    const double uf = 0.5 * (un[1] + un[2]);
    const double pf = 0.5 * (p1 + p2);
    const double nu_true = std::fabs(uf) * dtdx;

    double feat[5];
    feat[0] = sr;
    feat[1] = su;
    feat[2] = std::fabs(r[2] - r[1]) / std::max(rf, 1e-12);
    feat[3] = std::min(nu_true, 0.6);
    feat[4] = std::min(std::fabs(uf) * std::sqrt(eps * rf / (GAMMA_ * std::max(pf, 1e-12))), 1.2);

    double h1[32], h2[32];
    for (int k = 0; k < 32; ++k) {
        double a = MEC_b0[k];
        for (int m = 0; m < 5; ++m) a += feat[m] * MEC_W0[m][k];
        h1[k] = std::tanh(a);
    }
    for (int k = 0; k < 32; ++k) {
        double a = MEC_b1[k];
        for (int m = 0; m < 32; ++m) a += h1[m] * MEC_W1[m][k];
        h2[k] = std::tanh(a);
    }
    double o[2];
    for (int k = 0; k < 2; ++k) {
        double a = MEC_b2[k];
        for (int m = 0; m < 32; ++m) a += h2[m] * MEC_W2[m][k];
        o[k] = 1.0 / (1.0 + std::exp(-a));
    }

    const double du = (un[2] - un[1]) * dtdx;
    const double ge = 1.0 / (1.0 + std::pow(std::max(du,  0.0) / 0.02, 2));
    const double gc = 1.0 / (1.0 + std::pow(std::max(-du, 0.0) / 0.04, 2));


    const double jenv = std::max(feat[2], std::fabs(r[3] - r[0]) / std::max(rf, 1e-12));
    const double genv = 1.0 / (1.0 + std::pow(std::max(jenv - 1.7, 0.0) / 0.05, 2));


    const double aamp = jenv + std::fabs(un[2] - un[1]) / std::max(uscale, 1e-12);
    const double gamp = aamp * aamp / (aamp * aamp + 5e-4 * 5e-4);


    const double gmach = feat[4] * feat[4] / (feat[4] * feat[4] + 1e-2 * 1e-2);
    const double geff = gamp + (1.0 - gamp) * gmach;
    const double gate = ge * gc * genv * geff;
    const double cap1 = second_order
        ? 1.0 - nu_true * nu_true * nu_true / 3.0
        : 1.0 - nu_true;
    s1 = std::min(0.95 * o[0] * gate,
                  std::min(std::max(cap1, 0.0), 0.95));
    s2 = o[1] * gate * std::min(std::max((1.0 - nu_true) / 0.5, 0.0), 1.0);
#ifdef MEC_ABLATE_SIGMA2
    s2 = 0.0;
#endif
}

}
#endif
