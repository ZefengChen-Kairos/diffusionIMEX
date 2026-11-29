"""Weights I/O and initialisation for the learned dose network (format: learned/SPEC.md, section 7).

A network is a list of layers [(W, b), ...] with W of shape (n_in, n_out) and b of shape (n_out,).
Hidden layers use tanh, the last layer is linear: h_{l+1} = tanh(h_l @ W_l + b_l), z = h_{L-1} @ W_{L-1} + b_{L-1}.

    save(path, layers)            write the text format read by host1d/ldo_net.hpp
    load(path) -> layers          read it back (numpy float64)
    init_lw(sizes, seed)          small random weights, output biases (-2.5, 0): a ~ -0.99, s2 ~ 0 (close to LW-FCT)
    init_random(sizes, seed, ...) larger random weights for tests (outputs spread over their whole range)
    forward(x, layers)            numpy reference forward pass, x of shape (..., n_in)
"""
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


def load(path):
    with open(path) as f:
        tok = f.read().split("\n")
    assert tok[0].strip() == MAGIC, f"{path}: not an {MAGIC} file"
    L = int(tok[1])
    layers, k = [], 2
    for _ in range(L):
        n_in, n_out = map(int, tok[k].split())
        k += 1
        W = np.array([[float(v) for v in tok[k + i].split()] for i in range(n_in)], dtype=np.float64)
        k += n_in
        b = np.array([float(v) for v in tok[k].split()], dtype=np.float64)
        k += 1
        assert W.shape == (n_in, n_out) and b.shape == (n_out,)
        layers.append((W, b))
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
