"""Weights I/O and initialisation for the learned dose network (format: learned/SPEC.md, section 7).

A network is a list of layers [(W, b), ...] with W of shape (n_in, n_out) and b of shape (n_out,).
Hidden layers use tanh, the last layer is linear: h_{l+1} = tanh(h_l @ W_l + b_l), z = h_{L-1} @ W_{L-1} + b_{L-1}.

    save(path, layers)            write the text format read by host1d/ldo_net.hpp
    load(path) -> layers          read it back (numpy float64), with the checks of ldo_net.hpp
    init_lw(sizes, seed)          small random weights, output biases (-2.5, 0): a ~ -0.99, s2 ~ 0 (close to LW-FCT)
    init_random(sizes, seed, ...) larger random weights for tests (outputs spread over their whole range)
    forward(x, layers)            numpy reference forward pass, x of shape (..., n_in)
"""
import math
import re

import numpy as np

MAGIC = "LDONET v1"
SIZES = (8, 32, 32, 2)


def save(path, layers):
    with open(path, "w") as f:
        f.write(MAGIC + "\n")
        f.write(f"{len(layers)}\n")
        for W, b in layers:
            W = np.asarray(W, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            n_in, n_out = W.shape
            assert b.shape == (n_out,)
            f.write(f"{n_in} {n_out}\n")
            for row in W:
                f.write(" ".join(f"{v:.17g}" for v in row) + "\n")
            f.write(" ".join(f"{v:.17g}" for v in b) + "\n")


MAX_LAYERS, MAX_WIDTH = 64, 1024   # the limits of ldo_net.hpp
_NUM = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")


def _long(t):   # strtol: saturated at the range of a 64-bit long
    return max(-2 ** 63, min(2 ** 63 - 1, int(t))) if len(t) < 30 else (-2 ** 63 if t[0] == "-" else 2 ** 63 - 1)


def load(path):
    """Read a weights file with the checks of host1d/ldo_net.hpp (Net::load): ValueError naming the file and line if
    it is malformed (a number missing or too many, a number Python reads but C++ does not, e.g. 1_0), has a bad or
    inconsistent layer size, a non-finite number, or anything but blank lines after the last layer. It also refuses
    two spellings that Net::load reads and save never writes: hexadecimal numbers and numbers run together (1.02.0)."""
    with open(path, encoding="latin-1", newline="") as f:
        lines = f.read().split("\n")
    if lines[-1] == "":   # a final newline ends the last line (std::getline)
        lines.pop()
    pos = 0

    def fail(what):
        raise ValueError(f"{path}:{pos}: {what}")

    def fields(count, pat, conv, kind):   # exactly `count` numbers on the next line
        nonlocal pos
        pos += 1
        if pos > len(lines):
            fail("unexpected end of file")
        line = lines[pos - 1].removesuffix("\r").strip(" \t")
        out = []
        for t in re.split(r"[ \t]+", line) if line else []:
            if not pat.fullmatch(t):
                fail(f"not {'a number' if kind == 'numbers' else 'an integer'}: '{t}'")
            out.append(conv(t))
            if kind == "numbers" and not math.isfinite(out[-1]):
                fail("non-finite number")
        if len(out) != count:
            fail(f"expected {count} {kind}, found {len(out)}")
        return out

    pos += 1
    if not lines or lines[0].removesuffix("\r").rstrip(" \t") != MAGIC:
        fail("unexpected end of file" if not lines else f"not an {MAGIC} weights file")
    L, = fields(1, _INT, _long, "integers")
    if not 1 <= L <= MAX_LAYERS:
        fail(f"bad number of layers {L}")
    layers = []
    for _ in range(L):
        n_in, n_out = fields(2, _INT, _long, "integers")
        if not (1 <= n_in <= MAX_WIDTH and 1 <= n_out <= MAX_WIDTH):
            fail("bad layer size")
        if layers and n_in != layers[-1][0].shape[1]:
            fail("layer input size does not match the previous output size")
        W = np.array([fields(n_out, _NUM, float, "numbers") for _ in range(n_in)], dtype=np.float64)
        b = np.array(fields(n_out, _NUM, float, "numbers"), dtype=np.float64)
        layers.append((W, b))
    for line in lines[pos:]:   # only blank lines may follow
        pos += 1
        if line.strip(" \t\r"):
            fail("unexpected content after the last layer")
    return layers


def _glorot(rng, n_in, n_out, gain):
    return rng.normal(0.0, gain / np.sqrt(n_in), size=(n_in, n_out))


def init_lw(sizes=SIZES, seed=0, gain=0.5, out_bias=(-2.5, 0.0), out_gain=0.05):
    """Close to LW-FCT: a = tanh(z0) ~ tanh(-2.5) = -0.987, s2 ~ 0; small output weights so training starts there."""
    rng = np.random.default_rng(seed)
    layers = []
    for l, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = l == len(sizes) - 2
        W = _glorot(rng, n_in, n_out, out_gain if last else gain)
        b = np.array(out_bias, dtype=np.float64) if last else np.zeros(n_out)
        layers.append((W, b))
    return layers


def init_random(sizes=SIZES, seed=0, gain=2.0, out_bias_scale=0.5):
    """Test network whose outputs a = tanh(z0) and t = tanh(z1) cover most of [-1, 1] over typical features."""
    rng = np.random.default_rng(seed)
    layers = []
    for l, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = l == len(sizes) - 2
        W = _glorot(rng, n_in, n_out, gain)
        b = rng.normal(0.0, out_bias_scale if last else 0.5, size=n_out)
        layers.append((W, b))
    return layers


def forward(x, layers):
    h = np.asarray(x, dtype=np.float64)
    for l, (W, b) in enumerate(layers):
        h = h @ W + b
        if l < len(layers) - 1:
            h = np.tanh(h)
    return h


if __name__ == "__main__":   # round-trip self-test
    import os
    import tempfile
    net = init_random(seed=3)
    fn = os.path.join(tempfile.mkdtemp(), "net.txt")
    save(fn, net)
    back = load(fn)
    assert all(np.array_equal(W, W2) and np.array_equal(b, b2) for (W, b), (W2, b2) in zip(net, back))
    x = np.random.default_rng(1).uniform(-1, 1, size=(5, SIZES[0]))
    print("round trip exact; forward(x)[0] =", forward(x, back)[0])
