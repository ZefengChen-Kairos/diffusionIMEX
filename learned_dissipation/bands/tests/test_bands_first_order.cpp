// test_bands_first_order.cpp -- checks bands_first_order.hpp against the Python tables
// (learned_dissipation/bands/tables/first_order_*.json, written by first_order.py) and, independently,
// by brute force on fine frequency grids.
//
// Build and run from the repository root (one line each):
//   g++ -std=c++17 -O2 -Wall -Wextra -I learned_dissipation/bands learned_dissipation/bands/tests/test_bands_first_order.cpp -o /tmp/test_bands_first_order
//   /tmp/test_bands_first_order learned_dissipation/bands/tables
// Exit code 0 iff all checks pass.
#include "bands_first_order.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace ldo::bands1;

namespace {

int g_fail = 0;

void check(bool ok, const char* what, double a = 0.0, double b = 0.0, double c = 0.0) {
    if (!ok) {
        ++g_fail;
        if (g_fail <= 20) std::printf("  FAIL: %s  (%.17g, %.17g, %.17g)\n", what, a, b, c);
    }
}

std::string slurp(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::printf("cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Minimal reader for  "key": [[num|null, ...], ...]  as written by json.dump (null -> NaN).
std::vector<std::vector<double>> read_rows(const std::string& txt, const std::string& key) {
    std::vector<std::vector<double>> out;
    const std::string pat = "\"" + key + "\":";
    size_t p = txt.find(pat);
    if (p == std::string::npos) {
        std::printf("key %s not found\n", key.c_str());
        std::exit(2);
    }
    p = txt.find('[', p + pat.size()) + 1;
    auto ws = [&]() { while (p < txt.size() && (txt[p] == ' ' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == '\t')) ++p; };
    for (;;) {
        ws();
        if (p >= txt.size() || txt[p] == ']') break;
        if (txt[p] == ',') { ++p; continue; }
        if (txt[p] != '[') { std::printf("parse error at %zu\n", p); std::exit(2); }
        ++p;
        std::vector<double> row;
        for (;;) {
            ws();
            if (txt[p] == ']') { ++p; break; }
            if (txt[p] == ',') { ++p; continue; }
            if (txt.compare(p, 4, "null") == 0) { row.push_back(kNaN); p += 4; continue; }
            char* end = nullptr;
            const double v = std::strtod(txt.c_str() + p, &end);
            if (end == txt.c_str() + p) { std::printf("parse error (number) at %zu\n", p); std::exit(2); }
            row.push_back(v);
            p = static_cast<size_t>(end - txt.c_str());
        }
        out.push_back(row);
    }
    return out;
}

// frequency grid as in first_order.py (log-clustered at 0 and pi)
struct Grid1 {
    std::vector<double> S, s;  // sin^2(phi/2), sin(phi)
};
Grid1 grid_1d() {
    std::vector<double> phi = {0.0, M_PI};
    for (int i = 0; i < 400; ++i) {
        const double v = std::pow(10.0, -9.0 + 7.0 * i / 399.0);
        phi.push_back(v);
        phi.push_back(M_PI - v);
    }
    for (int i = 0; i <= 20000; ++i) phi.push_back(1e-2 + (M_PI - 2e-2) * i / 20000.0);
    Grid1 g;
    for (double f : phi) {
        g.S.push_back(std::sin(0.5 * f) * std::sin(0.5 * f));
        g.s.push_back(std::sin(f));
    }
    return g;
}

double max_amp_1d(const Grid1& g, double nu, double mu, double s2) {
    double m = 0.0;
    for (size_t k = 0; k < g.S.size(); ++k) {
        const double re = 1.0 - 2.0 * mu * g.S[k], im = nu * g.s[k] * (1.0 + (2.0 / 3.0) * s2 * g.S[k]);
        m = std::max(m, std::hypot(re, im));
    }
    return m;
}

struct Grid2 {
    std::vector<double> Sx, Sy, sx, sy;
};
Grid2 grid_2d() {
    std::vector<double> p = {0.0, M_PI};
    for (int i = 0; i < 20; ++i) {
        const double v = std::pow(10.0, -6.0 + (6.0 + std::log10(0.05)) * i / 19.0);
        p.push_back(v);
        p.push_back(M_PI - v);
    }
    for (int i = 0; i <= 120; ++i) p.push_back(0.05 + (M_PI - 0.1) * i / 120.0);
    Grid2 g;
    for (double x : p)
        for (double y : p)
            for (int sg = -1; sg <= 1; sg += 2) {
                g.Sx.push_back(std::sin(0.5 * x) * std::sin(0.5 * x));
                g.Sy.push_back(std::sin(0.5 * y) * std::sin(0.5 * y));
                g.sx.push_back(std::sin(x));
                g.sy.push_back(sg * std::sin(y));
            }
    // polar fan at the origin (long-wave directions)
    for (int i = 0; i < 30; ++i)
        for (int j = 0; j < 360; ++j) {
            const double t = std::pow(10.0, -5.0 + 4.5 * i / 29.0), b = 2.0 * M_PI * j / 360.0;
            const double x = t * std::cos(b), y = t * std::sin(b);
            g.Sx.push_back(std::sin(0.5 * x) * std::sin(0.5 * x));
            g.Sy.push_back(std::sin(0.5 * y) * std::sin(0.5 * y));
            g.sx.push_back(std::sin(x));
            g.sy.push_back(std::sin(y));
        }
    return g;
}

double max_amp_2d(const Grid2& g, double nux, double nuy, double mux, double muy) {
    double m = 0.0;
    for (size_t k = 0; k < g.Sx.size(); ++k) {
        const double re = 1.0 - 2.0 * mux * g.Sx[k] - 2.0 * muy * g.Sy[k];
        const double im = nux * g.sx[k] + nuy * g.sy[k];
        m = std::max(m, std::hypot(re, im));
    }
    return m;
}

bool same(double a, double b, double tol) {
    if (std::isnan(b)) return std::isnan(a) || std::isinf(a);
    return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "learned_dissipation/bands/tables";
    const double TOL = 1e-12;

    // ---------------------------------------------------------------- 1. band table
    {
        const std::string txt = slurp(dir + "/first_order_1d_band.json");
        for (const char* key : {"rows", "rows_adapted"}) {
            const auto rows = read_rows(txt, key);
            double maxdiff = 0.0;
            int n = 0, nfeas = 0;
            for (const auto& r : rows) {
                const Band b = band_1d(r[0], r[1]);
                ++n;
                if (std::isnan(r[2])) {
                    check(!b.ok, "table says infeasible, header feasible", r[0], r[1]);
                    check(!feasible_1d(r[0], r[1]), "feasible_1d disagrees (infeasible)", r[0], r[1]);
                } else {
                    ++nfeas;
                    check(b.ok, "table says feasible, header infeasible", r[0], r[1]);
                    check(feasible_1d(r[0], r[1]), "feasible_1d disagrees (feasible)", r[0], r[1]);
                    maxdiff = std::max({maxdiff, std::fabs(b.lo - r[2]), std::fabs(b.hi - r[3])});
                    check(std::fabs(mu_min_1d(r[0], r[1]) - b.lo) == 0.0 && std::fabs(mu_max_1d(r[0], r[1]) - b.hi) == 0.0,
                          "mu_min_1d/mu_max_1d differ from band_1d", r[0], r[1]);
                }
            }
            check(maxdiff <= 1e-12, "band table max diff", maxdiff);
            std::printf("[1] %-13s %5d rows (%d feasible): max |C++ - Python| = %.2e\n", key, n, nfeas, maxdiff);
        }
    }
    // ---------------------------------------------------------------- 2. thresholds table
    {
        const auto rows = read_rows(slurp(dir + "/first_order_1d_thresholds.json"), "rows");
        double maxdiff = 0.0;
        for (const auto& r : rows) {
            const double nu = r[0];
            const S2Range R = s2_range_1d(nu);
            const double vals[10] = {R.lo, R.hi, R.mu_lo, R.mu_hi, s2_lw_min(nu), s2_lw_max(nu),
                                     s2_lf_min(nu), s2_lf_max(nu), s2_full_min(nu), s2_full_max(nu)};
            for (int k = 0; k < 10; ++k) {
                const bool ok = same(vals[k], r[1 + k], 1e-12);
                check(ok, "threshold mismatch (nu, column, value)", nu, k + 1, vals[k]);
                if (!std::isnan(r[1 + k])) maxdiff = std::max(maxdiff, std::fabs(vals[k] - r[1 + k]) / std::max(1.0, std::fabs(r[1 + k])));
            }
        }
        std::printf("[2] thresholds    %5zu rows: max relative |C++ - Python| = %.2e\n", rows.size(), maxdiff);
    }
    // ---------------------------------------------------------------- 3. 2D box table
    {
        const auto rows = read_rows(slurp(dir + "/first_order_2d_box.json"), "rows");
        double maxdiff = 0.0;
        for (const auto& r : rows) {
            const Box2D b = box_2d(r[0], r[1]);
            check(b.ok, "box_2d not ok", r[0], r[1]);
            maxdiff = std::max({maxdiff, std::fabs(b.lo_x - r[2]), std::fabs(b.hi_x - r[3]), std::fabs(b.lo_y - r[4]), std::fabs(b.hi_y - r[5])});
            check(in_K2(b.lo_x, b.lo_y, r[0], r[1], 1e-14) && in_K2(b.hi_x, b.hi_y, r[0], r[1], 1e-14) &&
                  in_K2(b.lo_x, b.hi_y, r[0], r[1], 1e-14) && in_K2(b.hi_x, b.lo_y, r[0], r[1], 1e-14),
                  "box corner not in K", r[0], r[1]);
        }
        check(maxdiff <= 1e-15, "box table max diff", maxdiff);
        std::printf("[3] 2D boxes      %5zu rows: max |C++ - Python| = %.2e\n", rows.size(), maxdiff);
    }
    // ---------------------------------------------------------------- 4. Picard-2 cap table
    {
        const auto rows = read_rows(slurp(dir + "/first_order_picard2_caps.json"), "rows_1d");
        double worst = -1.0;
        for (const auto& r : rows) worst = std::max(worst, mu_cap_picard2_1d(r[0]) - r[1]);
        check(worst <= 0.0, "mu_cap_picard2_1d above the measured cap", worst);
        const auto rows2 = read_rows(slurp(dir + "/first_order_picard2_caps.json"), "rows_2d");
        double worst2 = -1.0;
        for (const auto& r : rows2) worst2 = std::max(worst2, sum_cap_picard2_2d(r[0]) - r[1]);
        check(worst2 <= 0.0, "sum_cap_picard2_2d above the measured cap", worst2);
        std::printf("[4] Picard-2 caps: max(header cap - measured cap) = %.2e (1D), %.2e (2D)  (<= 0 required)\n", worst, worst2);
    }
    // ---------------------------------------------------------------- 5. brute force, 1D
    {
        const Grid1 g = grid_1d();
        std::mt19937_64 gen(12345);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        double worst_in = -1.0, min_out = 1e300;
        int n = 0;
        while (n < 1500) {
            const double nu = (U(gen) < 0.05) ? 0.999 : 0.999 * U(gen);
            const S2Range R = s2_range_1d(nu);
            const double r = U(gen);
            const double s2 = r < 0.3 ? -3.0 + 6.0 * U(gen)
                            : r < 0.45 ? 0.0
                            : std::max(R.lo, -60.0) + (std::min(R.hi, 60.0) - std::max(R.lo, -60.0)) * U(gen);
            const Band b = band_1d(nu, s2);
            if (!b.ok) { check(s2 < R.lo || s2 > R.hi, "infeasible inside s2 range", nu, s2); continue; }
            ++n;
            for (double mu : {b.lo, b.hi, b.lo + (b.hi - b.lo) * U(gen)}) worst_in = std::max(worst_in, max_amp_1d(g, nu, mu, s2) - 1.0);
            min_out = std::min(min_out, max_amp_1d(g, nu, b.lo - 1e-3 * std::max(b.lo, 1e-2), s2) - 1.0);
            min_out = std::min(min_out, max_amp_1d(g, nu, b.hi + 1e-3 * b.hi, s2) - 1.0);
        }
        check(worst_in <= TOL, "1D inside", worst_in);
        check(min_out > TOL, "1D outside not detected", min_out);
        std::printf("[5] 1D brute force (%d (nu,s2), %zu phi): inside max(max|G|-1) = %+.2e; outside min(max|G|-1) = %+.2e\n",
                    n, g.S.size(), worst_in, min_out);
    }
    // ---------------------------------------------------------------- 6. brute force, 2D
    {
        const Grid2 g = grid_2d();
        std::mt19937_64 gen(777);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        double worst_in = -1.0, min_out = 1e300;
        for (int n = 0; n < 200; ++n) {
            const double nt = 0.995 * U(gen), w = U(gen);
            double nux = nt * w, nuy = nt * (1.0 - w);
            if (n % 10 == 0) nuy = 0.0;
            const Box2D b = box_2d(nux, nuy, U(gen));
            for (double mx : {b.lo_x, b.hi_x})
                for (double my : {b.lo_y, b.hi_y}) worst_in = std::max(worst_in, max_amp_2d(g, nux, nuy, mx, my) - 1.0);
            // outside: upper corner pushed beyond mu_x + mu_y = 1
            min_out = std::min(min_out, max_amp_2d(g, nux, nuy, b.hi_x * 1.001, b.hi_y * 1.001) - 1.0);
            // outside: lower corner pulled below the long-wave curve (both nu > 0)
            if (nux > 0.02 && nuy > 0.02) min_out = std::min(min_out, max_amp_2d(g, nux, nuy, b.lo_x * 0.99, b.lo_y * 0.99) - 1.0);
        }
        check(worst_in <= TOL, "2D box corners", worst_in);
        check(min_out > TOL, "2D outside not detected", min_out);
        std::printf("[6] 2D brute force (200 boxes, %zu phi points): corners max(max|G|-1) = %+.2e; outside min = %+.2e\n",
                    g.Sx.size(), worst_in, min_out);
    }
    // ---------------------------------------------------------------- 7. misc
    {
        check(map_unit(-1.0, 0.2, 0.8) == 0.2 && map_unit(2.0, 0.2, 0.8) == 0.8 && std::fabs(map_unit(0.5, 0.2, 0.8) - 0.5) < 1e-15, "map_unit");
        const Band b0 = band_1d(0.0, 123.0);
        check(b0.ok && b0.lo == 0.0 && b0.hi == 1.0, "nu = 0 band");
        check(!band_1d(1.01, 0.0).ok && !feasible_1d(1.01), "nu > 1 must be infeasible");
        const Band b1 = band_1d(1.0, -1.0);
        check(b1.ok && b1.lo == 1.0 && b1.hi == 1.0, "nu = 1 band");
        const Box2D bs = box_2d(0.0, 0.0);
        check(bs.ok && bs.lo_x == 0.0 && bs.hi_x == 0.5 && bs.hi_y == 0.5, "stagnation box");
        const Box2D bt = box_2d(0.0, 0.6);
        check(bt.ok && bt.lo_x == 0.0 && bt.hi_x > 0.3, "nu_x = 0 must allow adding dissipation in x");
        check(!box_2d(0.7, 0.4).ok, "nt > 1 must be infeasible");
        for (double nu : {0.1, 0.5, 0.9}) {
            const Box2D b = box_2d(nu, 0.0, 1.0);  // w_x = 1 recovers the 1D band
            check(std::fabs(b.lo_x - nu * nu) < 1e-15 && std::fabs(b.hi_x - 1.0) < 1e-15, "box_2d(w=1) recovers [nu^2,1]");
        }
        std::printf("[7] edge cases checked\n");
    }
    // ---------------------------------------------------------------- 8. timing
    {
        volatile double sink = 0.0;
        const int N1 = 2000000, N2 = 200000;
        auto t0 = std::chrono::steady_clock::now();
        // closed-form path: s2 in the full-band range (here s2 = 0 and s2 = -1)
        for (int i = 0; i < N1; ++i) { const Band b = band_1d(0.99 * (i % 1000) / 1000.0, -1.0 * ((i / 1000) % 2)); sink = sink + b.hi; }
        auto t1 = std::chrono::steady_clock::now();
        // iterative path: s2 = 1.0 / 1.1 > 3/4 (1-nu^2), all feasible for nu in [0.2, 0.65]
        for (int i = 0; i < N2; ++i) { const Band b = band_1d(0.2 + 0.45 * (i % 1000) / 1000.0, 1.0 + 0.1 * ((i / 1000) % 2)); sink = sink + b.hi; }
        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < N1; ++i) { const Box2D b = box_2d(0.4 * (i % 1000) / 1000.0, 0.3); sink = sink + b.hi_x; }
        auto t3 = std::chrono::steady_clock::now();
        const double c1 = std::chrono::duration<double, std::nano>(t1 - t0).count() / N1;
        const double c2 = std::chrono::duration<double, std::nano>(t2 - t1).count() / N2;
        const double c3 = std::chrono::duration<double, std::nano>(t3 - t2).count() / N1;
        std::printf("[8] cost per call: band_1d full-band region %.1f ns, band_1d iterative region %.0f ns, box_2d %.1f ns\n", c1, c2, c3);
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "ALL CHECKS PASSED", g_fail);
    return g_fail ? 1 : 0;
}
