#ifndef LDO_NET_HPP
#define LDO_NET_HPP
// Network of the learned dose (learned/SPEC.md, sections 3 and 7): a small fully connected network with tanh hidden
// layers and a linear output layer,
//     h_0 = x,   h_{l+1}[k] = tanh(b_l[k] + sum_m h_l[m] W_l[m][k])   (l < L-1),   z = b_{L-1} + h_{L-1} W_{L-1}.
// Every sum starts from b_l[k] and adds the terms m = 0, 1, ... in order (as in upstream/mec/mec_correction.hpp),
// so the result does not depend on the compiler (no reassociation without -ffast-math).
//
// Weights file (written by learned/netio.py; numbers in %.17g, so they are read back exactly):
//     line 1: LDONET v1
//     line 2: number of layers L
//     per layer: a line "n_in n_out", then n_in lines of n_out numbers (the rows of W), then one line of n_out
//     numbers (b).
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ldo1d {

struct Net {
    static constexpr int kMaxWidth = 1024;   // widest layer accepted by load() (eval keeps two such buffers on the stack)

    struct Layer {
        int n_in = 0, n_out = 0;
        std::vector<double> Wt;   // transposed weights: Wt[k * n_in + m] = W[m][k] (contiguous inner sums)
        std::vector<double> b;    // n_out biases
    };

    std::vector<Layer> layers;
    int n_in = 0, n_out = 0;      // network input and output sizes (0 before load)

    // Read a weights file; throws std::runtime_error (with the file name and line) if it is malformed,
    // has inconsistent layer sizes or non-finite numbers.
    void load(const std::string& path);

    // z[0..n_out) = network(x[0..n_in)). z must not overlap x.
    void eval(const double* x, double* z) const {
        double buf[2][kMaxWidth];
        const double* h = x;
        const int L = (int)layers.size();
        for (int l = 0; l < L; ++l) {
            const Layer& ly = layers[l];
            const bool last = (l == L - 1);
            double* out = last ? z : buf[l & 1];
            for (int k = 0; k < ly.n_out; ++k) {
                const double* w = &ly.Wt[(size_t)k * ly.n_in];
                double acc = ly.b[k];
                for (int m = 0; m < ly.n_in; ++m) acc += h[m] * w[m];
                out[k] = last ? acc : std::tanh(acc);
            }
            h = out;
        }
    }

    long n_params() const {
        long n = 0;
        for (const Layer& ly : layers) n += (long)ly.n_in * ly.n_out + ly.n_out;
        return n;
    }
};

inline void Net::load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open weights file " + path);
    int lineno = 0;
    std::string line;
    auto fail = [&](const std::string& what) {
        throw std::runtime_error(path + ":" + std::to_string(lineno) + ": " + what);
    };
    auto next = [&]() -> const std::string& {
        if (!std::getline(in, line)) { ++lineno; fail("unexpected end of file"); }
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return line;
    };
    // exactly `count` numbers on the next line
    auto numbers = [&](int count, std::vector<double>& out) {
        const char* s = next().c_str();
        out.clear();
        while (true) {
            while (*s == ' ' || *s == '\t') ++s;
            if (*s == '\0') break;
            char* end = nullptr;
            const double v = std::strtod(s, &end);
            if (end == s) fail("not a number: '" + std::string(s, std::strcspn(s, " \t")) + "'");
            if (!std::isfinite(v)) fail("non-finite number");
            out.push_back(v);
            s = end;
        }
        if ((int)out.size() != count)
            fail("expected " + std::to_string(count) + " numbers, found " + std::to_string(out.size()));
    };
    auto integers = [&](int count, std::vector<long>& out) {
        const char* s = next().c_str();
        out.clear();
        while (true) {
            while (*s == ' ' || *s == '\t') ++s;
            if (*s == '\0') break;
            char* end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s || (*end != '\0' && *end != ' ' && *end != '\t')) fail("not an integer");
            out.push_back(v);
            s = end;
        }
        if ((int)out.size() != count)
            fail("expected " + std::to_string(count) + " integers, found " + std::to_string(out.size()));
    };

    std::string magic = next();
    while (!magic.empty() && (magic.back() == ' ' || magic.back() == '\t')) magic.pop_back();
    if (magic != "LDONET v1") fail("not an LDONET v1 weights file");
    std::vector<long> iv;
    integers(1, iv);
    const long L = iv[0];
    if (L < 1 || L > 64) fail("bad number of layers " + std::to_string(L));

    std::vector<Layer> ls((size_t)L);
    std::vector<double> row;
    for (long l = 0; l < L; ++l) {
        integers(2, iv);
        if (iv[0] < 1 || iv[0] > kMaxWidth || iv[1] < 1 || iv[1] > kMaxWidth) fail("bad layer size");
        Layer& ly = ls[(size_t)l];
        ly.n_in = (int)iv[0]; ly.n_out = (int)iv[1];
        if (l > 0 && ly.n_in != ls[(size_t)l - 1].n_out) fail("layer input size does not match the previous output size");
        ly.Wt.assign((size_t)ly.n_in * ly.n_out, 0.0);
        for (int m = 0; m < ly.n_in; ++m) {
            numbers(ly.n_out, row);
            for (int k = 0; k < ly.n_out; ++k) ly.Wt[(size_t)k * ly.n_in + m] = row[k];
        }
        numbers(ly.n_out, ly.b);
    }
    while (std::getline(in, line)) {   // only blank lines may follow
        ++lineno;
        if (line.find_first_not_of(" \t\r") != std::string::npos) fail("unexpected content after the last layer");
    }
    layers = std::move(ls);
    n_in = layers.front().n_in;
    n_out = layers.back().n_out;
}

}  // namespace ldo1d
#endif
