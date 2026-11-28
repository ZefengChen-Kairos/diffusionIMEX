// Driver for the 1D learned-dissipation-operator prototype.
//   main_ldo1d <test> <N> <method> [key=value ...]
// methods: hllc1 (explicit Godunov-HLLC), host (upstream first-order IMEX), mec (upstream + MEC correction),
//          ldo (this prototype).
// keys: closure=dk|mk  dose=host|lw|lxf|const|ev  a=<level>  cev=<c_E>  evmax=<level>  fct=0|1  ce=0|1
//       jacobi=0|1  warm=0|1  p2cap=0|1  picard=<n>  cfl=<C>  T=<t_end>  gtol=  grestart=  gmaxit=  out=<file>
// test "noise": periodic uniform flow at M = 1 (rho = u = 1, p = 1/gamma, eps = 1) with 1e-6 random noise.
// Test set and initial data follow experiments/1d/main1d.cpp of the MEC repository.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "ldo1d.hpp"
#include "upstream/1d/Godunov-HLLC.hpp"

using std::vector;

int main(int argc, char** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <test> <N> <method> [key=value ...]\n", argv[0]);
        return 2;
    }
    const std::string test = argv[1];
    const int Nphys = std::atoi(argv[2]);
    const std::string method = argv[3];
    std::map<std::string, std::string> kv;
    for (int k = 4; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (!eq) { std::fprintf(stderr, "bad option %s\n", argv[k]); return 2; }
        kv[std::string(argv[k], eq - argv[k])] = std::string(eq + 1);
    }
    auto get = [&](const char* key, const std::string& dflt) {
        auto it = kv.find(key); return it == kv.end() ? dflt : it->second; };

    imex1d::Params H;
    double T = 0.0, xlo = 0.0, xhi = 1.0, cfl = 0.4;
    int N = Nphys;
    vector<double> rho, u, p;
    auto grid = [&](int i) { return xlo + (i + 0.5) * (xhi - xlo) / N; };
    auto riemann = [&](double rL, double uL, double pL, double rR, double uR, double pR, double x0) {
        rho.resize(N); u.resize(N); p.resize(N);
        for (int i = 0; i < N; ++i) {
            const bool L = grid(i) < x0;
            rho[i] = L ? rL : rR; u[i] = L ? uL : uR; p[i] = L ? pL : pR;
        }
    };
    H.eps = 1.0; H.bc = imex1d::BC::transmissive;
    if (test == "sod")              { riemann(1, 0, 1, 0.125, 0, 0.1, 0.5); T = 0.25; }
    else if (test == "lax")         { riemann(0.445, 0.698, 3.528, 0.5, 0, 0.571, 0.5); T = 0.14; }
    else if (test == "toro3")       { riemann(1, 0, 1000, 1, 0, 0.01, 0.5); T = 0.012; }
    else if (test == "toro4")       { riemann(1, 0, 0.01, 1, 0, 100, 0.5); T = 0.035; }
    else if (test == "toro5")       { riemann(5.99924, 19.5975, 460.894, 5.99242, -6.19633, 46.0950, 0.5); T = 0.035; }
    else if (test == "toromod")     { riemann(1, 0.75, 1, 0.125, 0, 0.1, 0.3); T = 0.2; }
    else if (test == "dblrare")     { riemann(1, -2, 0.4, 1, 2, 0.4, 0.5); T = 0.15; }
    else if (test == "rptworare")   { riemann(1, -1, 0.4, 1, 1, 0.4, 0.5); T = 0.15; }
    else if (test == "rptwoshocks") { riemann(1, 2, 0.1, 1, -2, 0.1, 0.5); T = 0.8; }
    else if (test == "rpcontact")   { riemann(1000, 1, 1e5, 0.01, 1, 1e5, 0.25); T = 0.5; }
    else if (test == "smooth") {
        xlo = -1; xhi = 1; T = 2.0; H.bc = imex1d::BC::periodic; cfl = 0.95;
        rho.resize(N); u.assign(N, 1.0); p.assign(N, 1.0);
        for (int i = 0; i < N; ++i) { const double s = std::sin(M_PI * grid(i)); rho[i] = 2.0 + s * s * s * s; }
    }
    else if (test.rfind("contact", 0) == 0) {
        double p0 = 1.0;
        if (test == "contact1e3") p0 = 1e3; else if (test == "contact1e5") p0 = 1e5;
        riemann(1, 1, p0, 0.1, 1, p0, 0.5); T = 0.4;
    }
    else if (test == "colliding") {
        const double M = 1.0 / 11.0, u0b = 2.0 * std::sqrt(1.4), PREF = 0.955 * u0b * u0b;
        xlo = -22; xhi = 22; T = 0.378; H.eps = 1.4 * M * M; H.bc = imex1d::BC::periodic;
        rho.resize(N); u.resize(N); p.resize(N);
        for (int i = 0; i < N; ++i) {
            const double x = grid(i), ct = 1.0 - std::cos(2.0 * M_PI * x / 22.0);
            const double sg = (x > 0) - (x < 0);
            rho[i] = 0.955 + 0.5 * M * 2.0 * ct; u[i] = -0.5 * u0b * sg * ct; p[i] = PREF + 0.5 * M * PREF * 2.8 * ct;
        }
    }
    else if (test == "noise") {
        H.bc = imex1d::BC::periodic; T = 60.0; cfl = 0.9;
        rho.resize(N); u.resize(N); p.resize(N);
        std::mt19937 gen(7);
        std::uniform_real_distribution<double> U(-1.0, 1.0);
        for (int i = 0; i < N; ++i) { rho[i] = 1.0 + 1e-6 * U(gen); u[i] = 1.0 + 1e-6 * U(gen); p[i] = 1.0 / 1.4 + 1e-6 * U(gen); }
    }
    else if (test == "blast") {
        N = 2 * Nphys; xlo = 0; xhi = 2; T = 0.038; H.bc = imex1d::BC::periodic;
        rho.assign(N, 1.0); u.assign(N, 0.0); p.resize(N);
        for (int i = 0; i < N; ++i) {
            double x = grid(i);
            if (x >= 1.0) x = 2.0 - x;
            p[i] = x < 0.1 ? 1000.0 : (x > 0.9 ? 100.0 : 0.01);
        }
    }
    else { std::fprintf(stderr, "unknown test %s\n", test.c_str()); return 1; }

    if (kv.count("T")) T = std::atof(kv["T"].c_str());
    if (kv.count("cfl")) cfl = std::atof(kv["cfl"].c_str());
    H.dx = (xhi - xlo) / N;
    H.cfl = cfl;
    H.closure = (get("closure", "dk") == "mk") ? imex1d::Closure::mk : imex1d::Closure::dk;
    if (kv.count("picard")) H.picard = std::atoi(kv["picard"].c_str());
    if (kv.count("gtol")) H.gmres_tol = std::atof(kv["gtol"].c_str());
    if (kv.count("grestart")) H.gmres_restart = std::atoi(kv["grestart"].c_str());
    if (kv.count("gmaxit")) H.gmres_maxit = std::atoi(kv["gmaxit"].c_str());

    // conserved totals
    const double dx = H.dx, eps = H.eps;
    auto totals = [&](const vector<double>& r, const vector<double>& q, const vector<double>& E, double out[3]) {
        out[0] = out[1] = out[2] = 0.0;
        for (int i = 0; i < N; ++i) { out[0] += r[i] * dx; out[1] += q[i] * dx; out[2] += E[i] * dx; }
    };
    vector<double> q0(N), E0(N);
    for (int i = 0; i < N; ++i) { q0[i] = rho[i] * u[i]; E0[i] = p[i] / (imex1d::GAMMA - 1.0) + 0.5 * eps * rho[i] * u[i] * u[i]; }
    double tot0[3], tot1[3];
    totals(rho, q0, E0, tot0);

    int steps = 0;
    vector<double> ro(N), uo(N), po(N), qo(N), Eo(N);
    double diag[7] = {0, 0, 0, 0, 0, 0, 0};   // limited frac, viol_lo, viol_hi, mean a, p clips, fct viol, below-host frac
    if (method == "hllc1") {
        vector<double> r = rho, q = q0, E = E0;
        auto bc = H.bc == imex1d::BC::periodic ? godunov_hllc::BC::periodic : godunov_hllc::BC::transmissive;
        steps = godunov_hllc::run(r, q, E, T, dx, eps, cfl, bc);
        for (int i = 0; i < N; ++i) {
            ro[i] = r[i]; qo[i] = q[i]; Eo[i] = E[i];
            uo[i] = q[i] / std::max(r[i], 1e-12); po[i] = godunov_hllc::pres(r[i], q[i], E[i], eps);
        }
    } else if (method == "host" || method == "mec") {
        H.mec = (method == "mec");
        imex1d::State S = imex1d::init(rho, u, p, eps);
        steps = imex1d::run(S, H, T);
        for (int i = 0; i < N; ++i) {
            ro[i] = S.rho[i]; qo[i] = S.q[i]; Eo[i] = S.E[i];
            uo[i] = S.q[i] / std::max(S.rho[i], 1e-12); po[i] = S.p[i];
        }
    } else if (method == "ldo") {
        ldo1d::Params P; P.host = H; P.host.mec = false;
        const std::string d = get("dose", "host");
        if (d == "host") P.dose = ldo1d::Dose::host;
        else if (d == "lw") P.dose = ldo1d::Dose::lw;
        else if (d == "lxf") P.dose = ldo1d::Dose::lxf;
        else if (d == "const") P.dose = ldo1d::Dose::constant;
        else if (d == "ev") P.dose = ldo1d::Dose::ev;
        else { std::fprintf(stderr, "unknown dose %s\n", d.c_str()); return 1; }
        P.a_const = std::atof(get("a", "0").c_str());
        P.c_ev = std::atof(get("cev", "1").c_str());
        P.ev_amax = std::atof(get("evmax", "0").c_str());
        P.fct = get("fct", "1") != "0";
        P.cons_energy = get("ce", "0") != "0";
        P.jacobi = get("jacobi", "0") != "0";
        P.warm = get("warm", "0") != "0";
        P.picard2_cap = get("p2cap", "1") != "0";
        imex1d::State S = imex1d::init(rho, u, p, eps);
        ldo1d::Ctx cx;
        steps = ldo1d::run(S, P, T, cx);
        for (int i = 0; i < N; ++i) {
            ro[i] = S.rho[i]; qo[i] = S.q[i]; Eo[i] = S.E[i];
            uo[i] = S.q[i] / std::max(S.rho[i], 1e-12); po[i] = S.p[i];
        }
        diag[0] = cx.st.below_host ? double(cx.st.limited) / cx.st.below_host : 0.0;
        diag[1] = cx.st.viol_lo; diag[2] = cx.st.viol_hi;
        diag[3] = cx.st.faces ? cx.st.sum_a / cx.st.faces : 0.0;
        diag[4] = double(cx.st.clip_p);
        diag[5] = cx.st.fct_viol;
        diag[6] = cx.st.faces ? double(cx.st.below_host) / cx.st.faces : 0.0;
        if (cx.st.solves)
            std::printf("pressure solves: %ld, capped %ld, worst relative residual %.1e, p-floor clips %ld\n",
                        cx.st.solves, cx.st.capped, cx.st.max_relres, cx.st.clip_p);
    } else { std::fprintf(stderr, "unknown method %s\n", method.c_str()); return 1; }
    totals(ro, qo, Eo, tot1);

    const std::string out = get("out", "ldo1d_" + test + "_" + method + "_N" + std::to_string(Nphys) + ".bin");
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", out.c_str()); return 1; }
    // header (20 doubles): N xlo xhi eps steps | mass mom energy at t=0 | at t=T |
    //   limited-fraction viol_lo viol_hi mean_a p_clips fct_viol below_host_fraction 0 0
    const double hdr[20] = {(double)N, xlo, xhi, eps, (double)steps, tot0[0], tot0[1], tot0[2],
                            tot1[0], tot1[1], tot1[2], diag[0], diag[1], diag[2], diag[3], diag[4],
                            diag[5], diag[6], 0.0, 0.0};
    std::fwrite(hdr, sizeof(double), 20, f);
    std::fwrite(ro.data(), sizeof(double), N, f);
    std::fwrite(uo.data(), sizeof(double), N, f);
    std::fwrite(po.data(), sizeof(double), N, f);
    std::fclose(f);
    std::printf("%s N=%d %s: steps=%d limited=%.3f viol_lo=%.2e viol_hi=%.2e mean_a=%+.3f dE/E=%+.2e -> %s\n",
                test.c_str(), Nphys, method.c_str(), steps, diag[0], diag[1], diag[2], diag[3],
                (tot1[2] - tot0[2]) / tot0[2], out.c_str());
    return 0;
}
