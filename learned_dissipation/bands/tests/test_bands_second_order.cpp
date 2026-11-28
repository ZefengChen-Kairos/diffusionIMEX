// Test of bands_second_order.hpp against the Python tables (learned_dissipation/bands/tables/second_order_*.json).
//
// Build and run from the repository root:
//   g++ -std=c++17 -O2 -Wall -Wextra learned_dissipation/bands/tests/test_bands_second_order.cpp -o /tmp/test_b2
//   /tmp/test_b2 learned_dissipation/bands
//
// Checks
//   1. every tabulated node (nu and box) of both models and both tableaux equals the Python value bit for bit;
//   2. box(integrator, model, nu) equals the Python reference lookup (tables/second_order_lookup_checks.json);
//   3. nu_max equals the Python value;
//   4. independent brute force in C++: random nu and random points of the interpolated EXPLICIT box (corners and
//      interior) satisfy max_phi |P(z(phi))| <= 1 + 1e-12 for centred and zero slopes and s2 in [0,1]
//      (both tableaux), and the coupled box lies inside the explicit box at every nu;
//   5. map_to_box is a bijection onto the open box (round trip through the logit).
#include "../bands_second_order.hpp"

#include <cctype>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------------------------------ minimal JSON reader
struct J {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    double num = 0.0;
    bool b = false;
    std::string s;
    std::vector<J> a;
    std::map<std::string, J> o;
    const J& operator[](const std::string& key) const {
        auto it = o.find(key);
        if (it == o.end()) { std::fprintf(stderr, "missing key %s\n", key.c_str()); std::exit(2); }
        return it->second;
    }
    const J& operator[](size_t i) const { return a.at(i); }
};

struct Parser {
    const std::string& t;
    size_t p = 0;
    explicit Parser(const std::string& text) : t(text) {}
    void ws() { while (p < t.size() && std::isspace(static_cast<unsigned char>(t[p]))) ++p; }
    bool lit(const char* w) {
        const size_t n = std::char_traits<char>::length(w);
        if (t.compare(p, n, w) == 0) { p += n; return true; }
        return false;
    }
    J value() {
        ws();
        J v;
        if (p >= t.size()) { std::fprintf(stderr, "unexpected end of JSON\n"); std::exit(2); }
        const char c = t[p];
        if (c == '{') {
            v.k = J::Obj; ++p; ws();
            if (t[p] == '}') { ++p; return v; }
            for (;;) {
                ws(); J key = value(); ws();
                if (t[p] != ':') { std::fprintf(stderr, "bad JSON object\n"); std::exit(2); }
                ++p; v.o[key.s] = value(); ws();
                if (t[p] == ',') { ++p; continue; }
                if (t[p] == '}') { ++p; return v; }
                std::fprintf(stderr, "bad JSON object\n"); std::exit(2);
            }
        }
        if (c == '[') {
            v.k = J::Arr; ++p; ws();
            if (t[p] == ']') { ++p; return v; }
            for (;;) {
                v.a.push_back(value()); ws();
                if (t[p] == ',') { ++p; continue; }
                if (t[p] == ']') { ++p; return v; }
                std::fprintf(stderr, "bad JSON array\n"); std::exit(2);
            }
        }
        if (c == '"') {
            v.k = J::Str; ++p;
            while (t[p] != '"') {
                if (t[p] == '\\') { ++p; v.s += (t[p] == 'n' ? '\n' : t[p]); ++p; continue; }
                v.s += t[p++];
            }
            ++p; return v;
        }
        if (lit("true")) { v.k = J::Bool; v.b = true; return v; }
        if (lit("false")) { v.k = J::Bool; v.b = false; return v; }
        if (lit("null")) { v.k = J::Null; return v; }
        if (lit("NaN")) { v.k = J::Num; v.num = std::nan(""); return v; }
        if (lit("Infinity")) { v.k = J::Num; v.num = HUGE_VAL; return v; }
        if (lit("-Infinity")) { v.k = J::Num; v.num = -HUGE_VAL; return v; }
        const char* begin = t.c_str() + p;
        char* end = nullptr;
        v.k = J::Num; v.num = std::strtod(begin, &end);
        if (end == begin) { std::fprintf(stderr, "bad JSON token near %zu\n", p); std::exit(2); }
        p += static_cast<size_t>(end - begin);
        return v;
    }
};

J load(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::stringstream ss; ss << f.rdbuf();
    const std::string text = ss.str();
    Parser P(text);
    return P.value();
}

// ------------------------------------------------------------------------------------ explicit stability (independent)
using cd = std::complex<double>;
cd Pz(int integ, cd z) {
    return integ == 0 ? 1.0 + z + 0.5 * z * z + z * z * z / 12.0 : 1.0 + z + 0.5 * z * z;
}
double max_abs_G(int integ, bool centred, double nu, double mh, double ml, double s2, const std::vector<double>& phis) {
    double w = 0.0;
    for (double ph : phis) {
        const double S = std::sin(0.5 * ph) * std::sin(0.5 * ph), s = std::sin(ph);
        cd z;
        if (centred) z = cd(-2.0 * nu * mh * S * S - 2.0 * ml * S, -nu * s * (1.0 + S) + nu / 3.0 * s2 * s * S);
        else         z = cd(-2.0 * (nu * mh + ml) * S, -nu * s + nu / 3.0 * s2 * s * S);
        w = std::fmax(w, std::abs(Pz(integ, z)));
    }
    return w;
}

const double kPi = 3.14159265358979323846;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { ++failures; std::printf("  FAIL: %s\n", what); }
}

}  // namespace

int main(int argc, char** argv) {
    using namespace ldo::bands2;
    const std::string dir = argc > 1 ? argv[1] : "learned_dissipation/bands";
    const J ex = load(dir + "/tables/second_order_box_explicit.json");
    const J cp = load(dir + "/tables/second_order_box_coupled.json");
    const J lk = load(dir + "/tables/second_order_lookup_checks.json");
    const char* names[2] = {"ssp332", "lsdirk2"};
    const Integrator ints[2] = {Integrator::SSP332, Integrator::LSDIRK2};

    // 1. node values, 3. nu_max
    int nodes_checked = 0;
    for (int ii = 0; ii < 2; ++ii) {
        for (int mm = 0; mm < 2; ++mm) {
            const J& nd = (mm == 0 ? ex : cp)["nodes"][names[ii]];
            const Model mo = mm == 0 ? Model::Explicit : Model::Coupled;
            const size_t n = nd["nu"].a.size();
            check(static_cast<int>(n) == detail::N_NODES, "node count");
            for (size_t k = 0; k < n; ++k) {
                check(detail::NU[k] == nd["nu"][k].num, "node nu (bitwise)");
                const Box b = node_box(ints[ii], mo, static_cast<int>(k));
                const bool v = nd["valid"][k].b;
                check(b.valid == v, "node validity");
                if (v) {
                    check(b.m_lo == nd["m_lo"][k].num && b.m_hi == nd["m_hi"][k].num && b.mu_hi == nd["mu_hi"][k].num,
                          "node value (bitwise)");
                }
                ++nodes_checked;
            }
            check(std::fabs(nu_max(ints[ii], mo) - nd["nu_max"].num) < 1e-12, "nu_max");
            std::printf("  %-8s %-8s nu_max = %.2f\n", names[ii], mm == 0 ? "explicit" : "coupled", nu_max(ints[ii], mo));
        }
    }
    std::printf("1/3. %d node values and nu_max compared with the Python tables\n", nodes_checked);

    // 2. lookups
    int nl = 0, nbad = 0;
    for (const J& c : lk["checks"].a) {
        const int ii = c["integrator"].s == "ssp332" ? 0 : 1;
        const Model mo = c["model"].s == "explicit" ? Model::Explicit : Model::Coupled;
        const Box b = box(ints[ii], mo, c["nu"].num);
        bool ok = (b.valid == c["valid"].b);
        if (ok && b.valid) ok = b.m_lo == c["m_lo"].num && b.m_hi == c["m_hi"].num && b.mu_hi == c["mu_hi"].num;
        if (!ok) {
            ++nbad;
            if (nbad < 10) std::printf("    lookup mismatch %s %s nu=%.17g: C++ (%d %.17g %.17g %.17g)\n", c["integrator"].s.c_str(),
                                       c["model"].s.c_str(), c["nu"].num, b.valid, b.m_lo, b.m_hi, b.mu_hi);
        }
        ++nl;
    }
    check(nbad == 0, "lookups equal to the Python reference");
    std::printf("2.   %d lookups compared with the Python reference: %d mismatches\n", nl, nbad);

    // 4. brute force (explicit stability), coupled box inside explicit box
    std::vector<double> phis;
    for (int i = 0; i < 200; ++i) phis.push_back(1e-6 * std::pow(0.05 / 1e-6, i / 199.0));
    for (int i = 1; i < 3000; ++i) phis.push_back(0.05 + (kPi - 0.1) * i / 3000.0);
    for (int i = 0; i < 200; ++i) phis.push_back(kPi - 1e-6 * std::pow(0.05 / 1e-6, i / 199.0));
    phis.push_back(kPi);
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int ii = 0; ii < 2; ++ii) {
        double worst = -1.0; int ns = 0, nested_bad = 0;
        const double numax = nu_max(ints[ii], Model::Explicit);
        for (int trial = 0; trial < 1500; ++trial) {
            const double nu = numax * U(rng);
            const Box b = box(ints[ii], Model::Explicit, nu);
            if (!b.valid) continue;
            const Box c = box(ints[ii], Model::Coupled, nu);
            if (c.valid && !(c.m_lo >= b.m_lo && c.m_hi <= b.m_hi && c.mu_hi <= b.mu_hi)) ++nested_bad;
            const double pts[5][2] = {{b.m_lo, 0.0}, {b.m_hi, 0.0}, {b.m_lo, b.mu_hi}, {b.m_hi, b.mu_hi},
                                      {b.m_lo + (b.m_hi - b.m_lo) * U(rng), b.mu_hi * U(rng)}};
            const double s2 = trial % 3 == 0 ? 0.0 : (trial % 3 == 1 ? 1.0 : U(rng));
            for (const auto& pt : pts) {
                for (int sl = 0; sl < 2; ++sl) {
                    worst = std::fmax(worst, max_abs_G(ii, sl == 0, nu, pt[0], pt[1], s2, phis) - 1.0);
                    ++ns;
                }
            }
        }
        check(worst <= 1e-12, "explicit box stable (C++ brute force)");
        check(nested_bad == 0, "coupled box inside explicit box");
        std::printf("4.   %-8s: %d (point, slope) samples of the interpolated explicit box: max max|G|-1 = %+.3e; "
                    "coupled-in-explicit violations: %d\n", names[ii], ns, worst, nested_bad);
    }

    // 5. parametrisation
    {
        const Box b = box(Integrator::SSP332, Model::Coupled, 0.437);
        double worst = 0.0; bool inside = true;
        for (double o1 = -30.0; o1 <= 30.0; o1 += 0.37) {
            for (double o2 = -30.0; o2 <= 30.0; o2 += 0.53) {
                double mh, ml;
                map_to_box(b, o1, o2, mh, ml);
                inside = inside && mh >= b.m_lo && mh <= b.m_hi && ml >= 0.0 && ml <= b.mu_hi;
                if (std::fabs(o1) < 15 && std::fabs(o2) < 15) {
                    const double r1 = (mh - b.m_lo) / (b.m_hi - b.m_lo), r2 = ml / b.mu_hi;
                    worst = std::fmax(worst, std::fmax(std::fabs(std::log(r1 / (1 - r1)) - o1), std::fabs(std::log(r2 / (1 - r2)) - o2)));
                }
            }
        }
        check(inside, "map_to_box stays in the closed box");
        check(worst < 1e-6, "map_to_box invertible");
        std::printf("5.   map_to_box: inside box = %s, logit round trip max error %.2e\n", inside ? "yes" : "NO", worst);
    }
    std::printf("%s (%d failures)\n", failures == 0 ? "ALL TESTS PASSED" : "TESTS FAILED", failures);
    return failures == 0 ? 0 : 1;
}
