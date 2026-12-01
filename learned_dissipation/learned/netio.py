"""Weights I/O and initialisation for the learned dose network (format: learned/SPEC.md, section 7).

A network is a list of layers [(W, b), ...] with W of shape (n_in, n_out) and b of shape (n_out,).
Hidden layers use tanh, the last layer is linear: h_{l+1} = tanh(h_l @ W_l + b_l), z = h_{L-1} @ W_{L-1} + b_{L-1}.

    save(path, layers)            write the text format read by host1d/ldo_net.hpp
    load(path) -> layers          read it back (numpy float64), as host1d/ldo_net.hpp reads it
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
    """Write the text format; ValueError for a non-finite number, which load and ldo_net.hpp refuse."""
    layers = [(np.asarray(W, dtype=np.float64), np.asarray(b, dtype=np.float64)) for W, b in layers]
    for l, (W, b) in enumerate(layers):
        if W.ndim != 2 or b.shape != (W.shape[1],):
            raise ValueError(f"{path}: layer {l}: W {W.shape} and b {b.shape} do not form a dense layer")
        if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
            raise ValueError(f"{path}: layer {l}: non-finite weights, which the readers refuse")
    with open(path, "w") as f:
        f.write(MAGIC + "\n")
        f.write(f"{len(layers)}\n")
        for W, b in layers:
            f.write(f"{W.shape[0]} {W.shape[1]}\n")
            for row in W:
                f.write(" ".join(f"{v:.17g}" for v in row) + "\n")
            f.write(" ".join(f"{v:.17g}" for v in b) + "\n")


MAX_LAYERS, MAX_WIDTH = 64, 1024   # the limits of ldo_net.hpp
_SPACE = " \t\n\v\f\r"   # isspace in the C locale: what strtod and strtol skip before a number
_DEC = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_HEX = re.compile(r"[+-]?0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?\d+)?", re.ASCII)
_NONFINITE = re.compile(r"[+-]?(?:inf|nan)", re.IGNORECASE)   # the start of what strtod reads as inf or nan
_INT = re.compile(r"[+-]?\d+", re.ASCII)
_TOKEN = re.compile(r"[^ \t]*")   # (for the messages)


def _long(t):   # strtol: the value, saturated at the range of a 64-bit long
    d = t.lstrip("+-").lstrip("0")
    v = int(d) if 0 < len(d) < 30 else (2 ** 63 if d else 0)
    return max(-2 ** 63, min(2 ** 63 - 1, -v if t[0] == "-" else v))


def _fields(s, count, integers):
    """The numbers of a line as Net::load reads them: after spaces and tabs, each number as strtod (strtol) reads it,
    from any white space before it; an integer must end at a space, a tab or the end of the line, which a NUL ends
    (c_str()). Returns (values, None) or (None, the error)."""
    s = s.split("\0", 1)[0]
    out, i = [], 0
    while True:
        while i < len(s) and s[i] in " \t":
            i += 1
        if i == len(s):
            break
        j = i
        while j < len(s) and s[j] in _SPACE:
            j += 1
        if integers:
            m = _INT.match(s, j)
            if m is None or (m.end() < len(s) and s[m.end()] not in " \t"):
                return None, f"not an integer: {_TOKEN.match(s, i).group()!r}"
            out.append(_long(m.group()))
        else:
            m = _HEX.match(s, j) or _DEC.match(s, j)
            if m is None:
                return None, ("non-finite number" if _NONFINITE.match(s, j)
                              else f"not a number: {_TOKEN.match(s, i).group()!r}")
            try:
                v = float.fromhex(m.group()) if m.re is _HEX else float(m.group())
            except OverflowError:   # (a hexadecimal number beyond the double range: strtod gives HUGE_VAL)
                v = math.inf
            if not math.isfinite(v):
                return None, "non-finite number"
            out.append(v)
        i = m.end()
    if len(out) != count:
        return None, f"expected {count} {'integers' if integers else 'numbers'}, found {len(out)}"
    return out, None


def load(path):
    """Read a weights file as host1d/ldo_net.hpp (Net::load) reads it: the same files are accepted, with the same
    values, and the others refused with a ValueError naming the file and line (a number missing, one too many, or one
    C++ does not read, e.g. 1_0; a non-finite number; 0 or more than 64 layers; a layer size outside 1-1024 or unequal
    to the previous layer's output size; anything but blank lines after the last layer)."""
    with open(path, encoding="latin-1", newline="") as f:   # the bytes as they are, lines split at \n only
        lines = f.read().split("\n")
    if lines[-1] == "":   # a final newline ends the last line (std::getline)
        lines.pop()
    pos = 0

    def fail(what):
        raise ValueError(f"{path}:{pos}: {what}")

    def fields(count, integers=False):   # exactly `count` numbers on the next line
        nonlocal pos
        pos += 1
        if pos > len(lines):
            fail("unexpected end of file")
        out, err = _fields(lines[pos - 1].removesuffix("\r"), count, integers)
        if err:
            fail(err)
        return out

    pos += 1
    if not lines:
        fail("unexpected end of file")
    if lines[0].removesuffix("\r").rstrip(" \t") != MAGIC:
        fail(f"not an {MAGIC} weights file")
    L, = fields(1, integers=True)
    if not 1 <= L <= MAX_LAYERS:
        fail(f"bad number of layers {L}")
    layers = []
    for _ in range(L):
        n_in, n_out = fields(2, integers=True)
        if not (1 <= n_in <= MAX_WIDTH and 1 <= n_out <= MAX_WIDTH):
            fail("bad layer size")
        if layers and n_in != layers[-1][0].shape[1]:
            fail("layer input size does not match the previous output size")
        W = np.array([fields(n_out) for _ in range(n_in)], dtype=np.float64)
        b = np.array(fields(n_out), dtype=np.float64)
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
