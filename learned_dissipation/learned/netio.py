"""Weights I/O and initialisation for the learned dose network (format: learned/SPEC.md, section 7).

A network is a list of layers [(W, b), ...] with W of shape (n_in, n_out) and b of shape (n_out,).
Hidden layers use tanh, the last layer is linear: h_{l+1} = tanh(h_l @ W_l + b_l), z = h_{L-1} @ W_{L-1} + b_{L-1}.

    save(path, layers)            write the text format read by host1d/ldo_net.hpp
    load(path) -> layers          read it back (numpy float64), as host1d/ldo_net.hpp reads it
    init_lw(sizes, seed)          small random weights, output biases (-2.5, 0): a ~ -0.99, s2 ~ 0 (close to LW-FCT)
    init_random(sizes, seed, ...) larger random weights for tests (outputs spread over their whole range)
    forward(x, layers)            numpy reference forward pass, x of shape (..., n_in)
"""
import ctypes
import locale
import math

import numpy as np

MAGIC = "LDONET v1"
SIZES = (8, 32, 32, 2)


MAX_LAYERS, MAX_WIDTH = 64, 1024   # the limits of ldo_net.hpp


def save(path, layers):
    """Write the text format; ValueError, before anything is written, for a network that the readers refuse (no layer
    or more than MAX_LAYERS, a size outside 1 to MAX_WIDTH, layers that do not chain, a non-finite number)."""
    layers = [(np.asarray(W, dtype=np.float64), np.asarray(b, dtype=np.float64)) for W, b in layers]
    if not 1 <= len(layers) <= MAX_LAYERS:
        raise ValueError(f"{path}: {len(layers)} layers, the readers take 1 to {MAX_LAYERS}")
    for l, (W, b) in enumerate(layers):
        if W.ndim != 2 or b.shape != (W.shape[1],):
            raise ValueError(f"{path}: layer {l}: W {W.shape} and b {b.shape} do not form a dense layer")
        if not (1 <= W.shape[0] <= MAX_WIDTH and 1 <= W.shape[1] <= MAX_WIDTH):
            raise ValueError(f"{path}: layer {l}: W {W.shape}, the readers take sizes 1 to {MAX_WIDTH}")
        if l and W.shape[0] != layers[l - 1][0].shape[1]:
            raise ValueError(f"{path}: layer {l}: {W.shape[0]} inputs after {layers[l - 1][0].shape[1]} outputs")
        if not (np.all(np.isfinite(W)) and np.all(np.isfinite(b))):
            raise ValueError(f"{path}: layer {l}: non-finite weights")
    with open(path, "w") as f:
        f.write(MAGIC + "\n")
        f.write(f"{len(layers)}\n")
        for W, b in layers:
            f.write(f"{W.shape[0]} {W.shape[1]}\n")
            for row in W:
                f.write(" ".join(f"{v:.17g}" for v in row) + "\n")
            f.write(" ".join(f"{v:.17g}" for v in b) + "\n")


# load follows the loop of Net::load and reads the numbers with the C library's strtod and strtol, which Net::load
# calls: the two readers accept the same files and read the same values (glibc's strtod rounds some subnormal inputs
# differently from Python's float())
_libc = ctypes.CDLL(None)
_strtod, _strtol = _libc.strtod, _libc.strtol
_strtod.restype, _strtod.argtypes = ctypes.c_double, (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
_strtol.restype, _strtol.argtypes = ctypes.c_long, (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)


def _token(line, i, n):   # the text from i to the next space or tab, for the messages (as Net::load prints it)
    j = i
    while j < n and line[j] not in b" \t":
        j += 1
    return line[i:j].decode("latin-1")


def _fields(line, count, integers):
    """The numbers of a line (bytes) as Net::load reads them: after spaces and tabs, each one as strtod (strtol, which
    must stop at a space, a tab or the end) reads it; a NUL ends the line (c_str()). (values, None) or (None, error)."""
    buf = ctypes.create_string_buffer(line)
    base, end = ctypes.addressof(buf), ctypes.c_void_p()
    n = line.find(b"\0")
    n = len(line) if n < 0 else n
    out, i = [], 0
    while True:
        while i < n and line[i] in b" \t":
            i += 1
        if i == n:
            break
        if integers:
            v = _strtol(base + i, ctypes.byref(end), 10)
            k = end.value - base
            if k == i or (k < n and line[k] not in b" \t"):
                return None, f"not an integer: {_token(line, i, n)!r}"
        else:
            v = _strtod(base + i, ctypes.byref(end))
            k = end.value - base
            if k == i:
                return None, f"not a number: {_token(line, i, n)!r}"
            if not math.isfinite(v):
                return None, "non-finite number"
        out.append(v)
        i = k
    if len(out) != count:
        return None, f"expected {count} {'integers' if integers else 'numbers'}, found {len(out)}"
    return out, None


def load(path):
    """Read a weights file as host1d/ldo_net.hpp (Net::load) reads it: the same files are accepted, with the same
    values, and the others refused with a ValueError naming the file and line (a number missing, one too many, or one
    C++ does not read, e.g. 1_0; a non-finite number; 0 or more than 64 layers; a layer size outside 1-1024 or unequal
    to the previous layer's output size; anything but blank lines after the last layer)."""
    if locale.localeconv()["decimal_point"] != ".":   # strtod's numbers are those of the C locale only there
        raise RuntimeError("netio.load needs a numeric locale with '.' as its decimal point (LC_NUMERIC=C)")
    with open(path, "rb") as f:   # line by line, split at \n only (std::getline)
        lineno = 0

        def fail(what):
            raise ValueError(f"{path}:{lineno}: {what}")

        def nxt():
            nonlocal lineno
            lineno += 1
            line = f.readline()
            if not line:
                fail("unexpected end of file")
            return line.removesuffix(b"\n").removesuffix(b"\r")

        def fields(count, integers=False):   # exactly `count` numbers on the next line
            out, err = _fields(nxt(), count, integers)
            if err:
                fail(err)
            return out

        if nxt().rstrip(b" \t") != MAGIC.encode():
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
        for line in f:   # only blank lines may follow
            lineno += 1
            if line.removesuffix(b"\n").strip(b" \t\r"):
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
