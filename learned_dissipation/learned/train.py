"""Round-1 training of the learned dose (learned/SPEC.md) on the differentiable twin (learned/twin.py).

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --out <dir> [--iters 2000]

Every problem runs the host fix (ce=1 picard=3, Mach guard on) with the network dose for a fixed number of steps S
(no masked steps); its reference is the exact solution at the time t reached (dt is under stop_gradient, so t is a
constant for the gradient).  Four buckets (static grid and S):

    periodic N=100 S=80, periodic N=200 S=120  entropy waves: u, p uniform (|u| in [0.3, 2], p in [0.05, 1e5]; the
                                               per-problem max Mach number of the training pools is 6e-4 to 11,
                                               median 0.11), rho a random mix of Fourier modes, boxes
                                               (contact pairs) and Gaussian pulses, density ratios 1.01..10;
                                               cfl in [0.3, 0.99]
    transmissive N=100 S=40, N=200 S=80        random Riemann problems: shock tubes, general states, colliding
                                               (two shocks) and expanding (two rarefactions) flows, pure contacts
                                               with p up to 1e5; cfl in [0.25, 0.95] and below the bound that keeps
                                               every wave inside the domain (checked again after the run)

Loss of a problem: the error e summed over the ends of the S/K truncation windows, divided by the same sum for
LW-FCT (dose=lw, computed once per problem), so 1 means "as good as LW-FCT":

    e = mean|rho - rho_ex| / D_rho + 0.5 (mean|u - u_ex| / D_u + mean|p - p_ex| / D_p),   D_v = range of v_ex

The batch loss is the mean over the valid problems of each bucket, averaged over the buckets.  Truncated
backpropagation: the state entering each window of K steps is under stop_gradient, and each window end carries
its own loss term.  Adam (written out below), warm-up and cosine decay, global-norm clipping at 5x the running
median norm.  Initialisation netio.init_lw with output biases (-4, 0): a = tanh(-4) = -0.99933, s2 ~ 0, i.e. LW-FCT
up to 7e-4 nu (1 - nu) of extra dissipation.  Outputs in <out>: config.json, log.jsonl, best.txt / last.txt
(netio format, read by host1d/ldo_net.hpp), pools.npz (the LW baselines of the pools).
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin as T      # noqa: E402  (enables float64)
import netio          # noqa: E402
import exact as X     # noqa: E402
import jax            # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax   # noqa: E402
from jax.sharding import Mesh, PartitionSpec as Pspec  # noqa: E402

G = 1.4


@dataclasses.dataclass(frozen=True)
class Bucket:
    name: str
    kind: str      # 'periodic' | 'riemann'
    N: int
    S: int         # steps
    K: int         # truncation window

    @property
    def n_seg(self):
        return self.S // self.K

    @property
    def grid(self):
        return T.Grid(self.N, "periodic" if self.kind == "periodic" else "transmissive")


BUCKETS = (Bucket("per100", "periodic", 100, 80, 20), Bucket("per200", "periodic", 200, 120, 20),
           Bucket("rp100", "riemann", 100, 40, 20), Bucket("rp200", "riemann", 200, 80, 20))
NPROB = {"periodic": X.NPP + 3, "riemann": len(X.RP_FIELDS) + 5}   # packed problem + (s_min, s_max | -) + D_rho, D_u, D_p

OPTS_NET = T.Opts(dose="net", **T.HOST_FIX)
OPTS_LW = T.Opts(dose="lw", **T.HOST_FIX)
# non-learned control: LW-FCT with s2 = 0.75 clamped per face to s2_hi = 0.75 (1 - nu^2), the corner (nu^2, s2_hi) of
# the product set (learned/SPEC.md, section 4) at every face
OPTS_S2MAX = T.Opts(dose="lw", s2_const=0.75, **T.HOST_FIX)
BASELINES = {"lw": OPTS_LW, "s2max": OPTS_S2MAX}


# ------------------------------------------------------------------------------------------------------------
# problem generators (numpy)
# ------------------------------------------------------------------------------------------------------------
def _cells(N):
    return (np.arange(N) + 0.5) / N


def gen_periodic(rng, N):
    """Entropy wave on [0, 1): returns (rho0, u0, p0 arrays, cfl, packed problem)."""
    pp = np.zeros(X.NPP)
    rmax = 10 ** rng.uniform(-0.5, 0.5)
    rmin = rmax * 10 ** rng.uniform(-1.0, -0.005)
    u0 = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 2.0)
    p0 = 10 ** rng.uniform(np.log10(0.05), 5.0)
    pp[:4] = rmin, rmax, u0, p0
    kind = rng.choice(["fourier", "box", "pulse", "fourier+box", "fourier+pulse"], p=[0.35, 0.2, 0.15, 0.15, 0.15])
    o = 6
    if "fourier" in kind:
        kmax = int(rng.integers(1, X.KMAX + 1))
        alpha = rng.uniform(0.5, 2.0)
        for k in range(1, kmax + 1):
            pp[o + k - 1] = rng.normal() * k ** -alpha
            pp[o + X.KMAX + k - 1] = rng.normal() * k ** -alpha
    o += 2 * X.KMAX
    if "box" in kind:
        for j in range(int(rng.integers(1, X.NBOX + 1))):
            pp[o + 3 * j:o + 3 * j + 3] = rng.uniform(0, 1), rng.uniform(0.05, 0.5), rng.choice([-1, 1]) * rng.uniform(0.3, 1)
    o += 3 * X.NBOX
    for j in range(X.NPULSE):
        pp[o + 3 * j + 1] = 1.0                      # disabled pulse: s = 1, d = 0
    if "pulse" in kind:
        for j in range(int(rng.integers(1, X.NPULSE + 1))):
            pp[o + 3 * j:o + 3 * j + 3] = rng.uniform(0, 1), rng.uniform(1.5, 8.0) / N, rng.choice([-1, 1]) * rng.uniform(0.3, 1)
    Fmin, Fmax = X.shape_range(pp)
    if not Fmax - Fmin > 1e-6:
        return None
    pp[4], pp[5] = Fmin, Fmax
    x = _cells(N)
    rho = X.profile_np(x, pp)
    cfl = rng.uniform(0.3, 0.99)
    D = (rmax - rmin, 1e-3 * abs(u0), 1e-3 * p0)
    return rho, np.full(N, u0), np.full(N, p0), cfl, np.concatenate([pp, D])


def gen_riemann(rng, N, S):
    """Riemann problem on [0, 1] (transmissive): returns (rho0, u0, p0 arrays, cfl, packed problem) or None."""
    fam = rng.choice(["tube", "general", "collide", "expand", "contact"], p=[0.3, 0.3, 0.1, 0.1, 0.2])
    rL, rR = 10 ** rng.uniform(-1, 1, size=2)
    pL, pR = 10 ** rng.uniform(-2, 2, size=2)
    am = 0.5 * (np.sqrt(G * pL / rL) + np.sqrt(G * pR / rR))
    uL = uR = 0.0
    if fam == "general":
        uL, uR = am * rng.uniform(-1.5, 1.5, size=2)
    elif fam == "collide":
        uL, uR = am * rng.uniform(0.2, 3.0), -am * rng.uniform(0.2, 3.0)
    elif fam == "expand":
        lim = 0.8 * 2.0 * (np.sqrt(G * pL / rL) + np.sqrt(G * pR / rR)) / (G - 1.0)
        tot = lim * rng.uniform(0.05, 1.0)
        w = rng.uniform(0.2, 0.8)
        uL, uR = -w * tot, (1 - w) * tot
    elif fam == "contact":
        rL, rR = 10 ** rng.uniform(-2, 1, size=2)
        pL = pR = 10 ** rng.uniform(-1, 5)
        uL = uR = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 2.0)
    L, R = (rL, uL, pL), (rR, uR, pR)
    if X.vacuum(L, R):
        return None
    ps, us = X.star_state(L, R)
    s_min, s_max, umax = X.wave_extent(L, R, ps, us)
    if ps < 1e-3 * min(pL, pR) or umax < 1e-8:
        return None
    rsL = rL * ((ps / pL + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pL + 1) if ps > pL else (ps / pL) ** (1 / G))
    rsR = rR * ((ps / pR + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * ps / pR + 1) if ps > pR else (ps / pR) ** (1 / G))
    if min(rsL, rsR) < 1e-2 * min(rL, rR):
        return None
    # time reached ~ S cfl dx / umax (convective steps); keep [x0 + s_min t, x0 + s_max t] inside [0.1, 0.9]
    ds = s_max - s_min
    cfl_max = 0.95 if ds <= 0 else min(0.95, 0.8 * N * umax / (S * ds))
    if fam == "contact":
        cfl_max = min(cfl_max, 0.8 * N / S)
    if cfl_max < 0.25:
        return None
    cfl = rng.uniform(0.25, cfl_max)
    t_est = S * cfl / (N * umax)
    x0 = float(np.clip(0.5 - 0.5 * (s_min + s_max) * t_est, 0.1, 0.9)) + rng.uniform(-0.02, 0.02)
    if x0 + s_min * t_est < 0.05 or x0 + s_max * t_est > 0.95:
        return None
    x = _cells(N)
    left = x < x0
    rho, u, p = np.where(left, rL, rR), np.where(left, uL, uR), np.where(left, pL, pR)
    rv, uv, pv = [rL, rR, rsL, rsR], [uL, uR, us], [pL, pR, ps]
    D = [max(max(v) - min(v), 1e-3 * max(abs(a) for a in v), 1e-12) for v in (rv, uv, pv)]
    return rho, u, p, cfl, np.concatenate([X.pack_rp(L, R, ps, us, x0), [s_min, s_max], D])


def make_pool(bucket, n, seed):
    rng = np.random.default_rng(seed)
    rows, probs, cfls = [], [], []
    while len(rows) < n:
        out = gen_periodic(rng, bucket.N) if bucket.kind == "periodic" else gen_riemann(rng, bucket.N, bucket.S)
        if out is None:
            continue
        rho, u, p, cfl, prob = out
        q = rho * u
        E = p / (G - 1.0) + 0.5 * rho * u * u
        rows.append(np.stack([rho, q, E, p]))
        probs.append(prob)
        cfls.append(cfl)
    return dict(state=np.array(rows), prob=np.array(probs), cfl=np.array(cfls))


# ------------------------------------------------------------------------------------------------------------
# rollout with window losses (jax)
# ------------------------------------------------------------------------------------------------------------
def _exact(bucket, prob, t, x):
    if bucket.kind == "riemann":
        rp = prob[:len(X.RP_FIELDS)]
        return X.riemann_sample((x - rp[8]) / t, rp)
    pp = prob[:X.NPP]
    re = X.profile(jnp.mod(x - pp[2] * t, 1.0)[None, :], pp[None, :])[0]
    return re, pp[2], pp[3]


def _error(bucket, S, t, prob, x):
    re, ue, pe = _exact(bucket, prob, t, x)
    rho, u, p = T.primitives(S)
    Dr, Du, Dp = prob[-3], prob[-2], prob[-1]
    return (jnp.mean(jnp.abs(rho - re)) / Dr
            + 0.5 * (jnp.mean(jnp.abs(u - ue)) / Du + jnp.mean(jnp.abs(p - pe)) / Dp))


def _valid(bucket, prob, t):
    if bucket.kind != "riemann":
        return jnp.bool_(True)
    x0, s_min, s_max = prob[8], prob[len(X.RP_FIELDS)], prob[len(X.RP_FIELDS) + 1]
    return (x0 + s_min * t >= 0.02) & (x0 + s_max * t <= 0.98)


def rollout_errors(params, state, cfl, prob, bucket, opts, remat=True):
    """Window-end errors (n_seg,), window-end times (n_seg,) and validity of one problem."""
    grid = bucket.grid
    N = bucket.N
    x = (jnp.arange(N, dtype=jnp.float64) + 0.5) / N
    consts = T.Consts(jnp.float64(1.0), jnp.float64(1.0 / N), jnp.float64(1e30), cfl)
    S0 = T.State(state[0], state[1], state[2], state[3])
    dv = (opts.a_const, opts.s2_const)   # (as twin.step: the level of dose=const, the constant s2 of the non-net doses)

    def core(S, dt, k, params):
        return T._step(S, dt, consts, params, dv, k, grid, opts, None)[0]

    if remat:
        core = jax.checkpoint(core)

    def inner(c, _):
        S, t, k = c
        dt = lax.stop_gradient(T._dt_cfl(S, consts, k, opts, grid))
        return (core(S, dt, k, params), t + dt, k + 1), None

    def seg(c, _):
        S, t, k = c
        S = jax.tree_util.tree_map(lax.stop_gradient, S)      # truncated backpropagation
        (S, t, k), _ = lax.scan(inner, (S, t, k), None, length=bucket.K)
        return (S, t, k), (_error(bucket, S, t, prob, x), t)

    (S, t, k), (es, ts) = lax.scan(seg, (S0, jnp.float64(0.0), jnp.int64(0)), None, length=bucket.n_seg)
    return es, ts, _valid(bucket, prob, t)


def _mesh(n_dev):
    return Mesh(np.array(jax.devices()[:n_dev]), ("b",))


def make_forward(bucket, opts, n_dev):
    """jit: (params, state, cfl, prob) batched -> (es, ts, valid) per problem (no gradient)."""
    f = jax.vmap(lambda p, s, c, q: rollout_errors(p, s, c, q, bucket, opts, remat=False), in_axes=(None, 0, 0, 0))
    g = jax.shard_map(f, mesh=_mesh(n_dev), in_specs=(Pspec(), Pspec("b"), Pspec("b"), Pspec("b")),
                      out_specs=(Pspec("b"), Pspec("b"), Pspec("b")), check_vma=False)
    return jax.jit(g)


def make_train_step(bucket, n_dev):
    """jit: (params, state, cfl, prob, es_base) -> (sum of valid losses, number valid, gradient of the sum, losses,
    valid, es); the loss of a problem is sum(es) / sum(es_base); the gradient is summed over the devices inside the
    shard_map."""
    def local(params, state, cfl, prob, es_lw):
        def lsum(params):
            es, ts, valid = jax.vmap(lambda s, c, q: rollout_errors(params, s, c, q, bucket, OPTS_NET))(state, cfl, prob)
            L = jnp.sum(es, axis=1) / jnp.sum(es_lw, axis=1)
            ok = valid & jnp.isfinite(L)
            return jnp.sum(jnp.where(ok, L, 0.0)), (L, ok, es)
        (s, (L, ok, es)), g = jax.value_and_grad(lsum, has_aux=True)(params)
        return (lax.psum(s, "b"), lax.psum(jnp.sum(ok), "b"), jax.tree_util.tree_map(lambda a: lax.psum(a, "b"), g),
                L, ok, es)
    sm = jax.shard_map(local, mesh=_mesh(n_dev),
                       in_specs=(Pspec(), Pspec("b"), Pspec("b"), Pspec("b"), Pspec("b")),
                       out_specs=(Pspec(), Pspec(), Pspec(), Pspec("b"), Pspec("b"), Pspec("b")), check_vma=False)
    return jax.jit(sm)


def lw_baseline(bucket, pool, n_dev, chunk=64, opts=OPTS_LW, key="es_lw"):
    """Window-end errors of a baseline dose for every problem of the pool (key 'es_lw': LW-FCT); problems whose
    baseline run is invalid or not finite are dropped."""
    fwd = make_forward(bucket, opts, n_dev)
    es, valid = [], []
    n = len(pool["cfl"])
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        e, t, v = fwd(None, jnp.asarray(pool["state"][sl]), jnp.asarray(pool["cfl"][sl]), jnp.asarray(pool["prob"][sl]))
        es.append(np.asarray(e))
        valid.append(np.asarray(v))
    es, valid = np.concatenate(es), np.concatenate(valid)
    keep = valid & np.all(np.isfinite(es), axis=1) & (es.sum(1) > 1e-10)
    return {k: v[keep] for k, v in pool.items()} | {key: es[keep]}, int((~keep).sum())


def evaluate(fwd, params, pool, chunk=64, key="es_lw"):
    """Mean and geometric mean of sum(es) / sum(pool[key]) over the valid problems, and the number of invalid ones."""
    L, V = [], []
    n = len(pool["cfl"])
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        e, t, v = fwd(params, jnp.asarray(pool["state"][sl]), jnp.asarray(pool["cfl"][sl]), jnp.asarray(pool["prob"][sl]))
        L.append(np.asarray(e).sum(1) / pool[key][sl].sum(1))
        V.append(np.asarray(v))
    L, V = np.concatenate(L), np.concatenate(V)
    ok = V & np.isfinite(L)
    return float(L[ok].mean()), float(np.exp(np.log(L[ok]).mean())), int((~ok).sum())


# ------------------------------------------------------------------------------------------------------------
# Adam
# ------------------------------------------------------------------------------------------------------------
def adam_init(params):
    z = jax.tree_util.tree_map(jnp.zeros_like, params)
    return dict(m=z, v=z, t=0)


def adam_update(params, grads, st, lr, b1=0.9, b2=0.999, eps=1e-8):
    t = st["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, st["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, st["v"], grads)
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    params = jax.tree_util.tree_map(lambda p, m, v: p - lr * (m / c1) / (jnp.sqrt(v / c2) + eps), params, m, v)
    return params, dict(m=m, v=v, t=t)


def lr_at(it, iters, lr, warm=30, final=0.05):
    if it < warm:
        return lr * (0.1 + 0.9 * it / warm)
    s = (it - warm) / max(1, iters - warm)
    return lr * (final + (1 - final) * 0.5 * (1 + np.cos(np.pi * s)))


def to_numpy(params):
    return [(np.asarray(W), np.asarray(b)) for W, b in params]


# ------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pool", type=int, default=2048)
    ap.add_argument("--val", type=int, default=128)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-bias", type=float, default=-4.0, help="output bias of the level channel (a = tanh)")
    ap.add_argument("--init-bias-s2", type=float, default=0.0, help="output bias of the s2 channel (t = tanh)")
    ap.add_argument("--baseline", choices=sorted(BASELINES), default="lw",
                    help="normalisation of the loss: lw (LW-FCT) or s2max (LW-FCT with s2 = s2_hi at every face)")
    ap.add_argument("--buckets", default=",".join(b.name for b in BUCKETS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    n_dev = len(jax.devices())
    buckets = [b for b in BUCKETS if b.name in args.buckets.split(",")]
    assert args.batch % n_dev == 0 and args.val % n_dev == 0
    cfg = dict(vars(args), n_dev=n_dev, buckets=[dataclasses.asdict(b) for b in buckets],
               opts_net=dataclasses.asdict(OPTS_NET), sizes=netio.SIZES)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    # pools and LW-FCT baselines
    t0 = time.time()
    pools, vals, steps, fwds = {}, {}, {}, {}
    for i, b in enumerate(buckets):
        pools[b.name], dropped = lw_baseline(b, make_pool(b, args.pool, 1000 * args.seed + 10 * i + 1), n_dev)
        vals[b.name], dropped_v = lw_baseline(b, make_pool(b, args.val, 1000 * args.seed + 10 * i + 2), n_dev)
        for P_, nm in ((pools, "pool"), (vals, "val")):   # the training baseline (= LW-FCT unless --baseline s2max)
            P_[b.name], d_ = lw_baseline(b, P_[b.name], n_dev, opts=BASELINES[args.baseline], key="es_base")
            if nm == "pool":
                dropped += d_
            else:
                dropped_v += d_
        steps[b.name] = make_train_step(b, n_dev)
        fwds[b.name] = make_forward(b, OPTS_NET, n_dev)
        emit(dict(event="pool", bucket=b.name, n=len(pools[b.name]["cfl"]), dropped=dropped, n_val=len(vals[b.name]["cfl"]),
                  dropped_val=dropped_v, time=round(time.time() - t0, 1)))
    np.savez_compressed(os.path.join(args.out, "pools.npz"),
                        **{f"{b}_{k}": v for b, p in pools.items() for k, v in p.items()},
                        **{f"val_{b}_{k}": v for b, p in vals.items() for k, v in p.items()})

    params = T.as_params(netio.init_lw(seed=args.seed, out_bias=(args.init_bias, args.init_bias_s2)))
    st = adam_init(params)
    rng = np.random.default_rng(12345 + args.seed)

    def validate(it):
        rec = dict(event="val", it=it)
        tot = []
        for b in buckets:
            m, gm, bad = evaluate(fwds[b.name], params, vals[b.name], key="es_base")
            rec[b.name] = round(m, 5)
            rec[b.name + "_geo"] = round(gm, 5)
            rec[b.name + "_bad"] = bad
            if args.baseline != "lw":
                rec[b.name + "_vs_lw"] = round(evaluate(fwds[b.name], params, vals[b.name], key="es_lw")[0], 5)
            tot.append(m)
        rec["val"] = float(np.mean(tot))
        rec["time"] = round(time.time() - t0, 1)
        emit(rec)
        return rec["val"]

    best = validate(0)
    netio.save(os.path.join(args.out, "best.txt"), to_numpy(params))
    norms = []
    for it in range(1, args.iters + 1):
        lr = lr_at(it - 1, args.iters, args.lr)
        g_tot, rec = None, dict(event="it", it=it, lr=float(lr))
        losses = []
        for b in buckets:
            P = pools[b.name]
            idx = rng.choice(len(P["cfl"]), size=args.batch, replace=False)
            s, nv, g, L, ok, es = steps[b.name](params, jnp.asarray(P["state"][idx]), jnp.asarray(P["cfl"][idx]),
                                                jnp.asarray(P["prob"][idx]), jnp.asarray(P["es_base"][idx]))
            nv = max(int(nv), 1)
            gb = jax.tree_util.tree_map(lambda a: a / nv / len(buckets), g)
            g_tot = gb if g_tot is None else jax.tree_util.tree_map(jnp.add, g_tot, gb)
            losses.append(float(s) / nv)
            rec[b.name] = round(float(s) / nv, 5)
        gn = float(T.global_norm(g_tot))
        rec["loss"] = float(np.mean(losses))
        rec["gnorm"] = gn
        if not np.isfinite(gn):
            rec["skipped"] = True
            emit(rec)
            continue
        if len(norms) >= 20:
            cap = 5.0 * float(np.median(norms[-100:]))
            if gn > cap:
                g_tot = T.clip_by_global_norm(g_tot, cap)
                rec["clipped"] = round(gn / cap, 2)
        norms.append(gn)
        params, st = adam_update(params, g_tot, st, lr)
        rec["time"] = round(time.time() - t0, 1)
        emit(rec)
        if it % args.val_every == 0 or it == args.iters:
            v = validate(it)
            netio.save(os.path.join(args.out, "last.txt"), to_numpy(params))
            if v < best:
                best = v
                netio.save(os.path.join(args.out, "best.txt"), to_numpy(params))
                emit(dict(event="best", it=it, val=v))
    emit(dict(event="done", best=best, time=round(time.time() - t0, 1)))


if __name__ == "__main__":
    main()
