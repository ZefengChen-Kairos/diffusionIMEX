"""Exact solutions for the training problems of learned/train.py (gamma = 1.4, eps = 1).

Riemann problems (transmissive grid; the self-similar solution of the Euler equations, Toro ch. 4):
    star_state(L, R) -> (p*, u*)          numpy, Newton on the pressure function to ~1e-15 (bisection fallback)
    wave_extent(L, R, ps, us) -> (s_min, s_max, umax)
                                          leftmost / rightmost signal speed and max |u| over the solution
    riemann_sample(xi, rp)                jnp, (rho, u, p) at xi = (x - x0) / t; rp = RP_FIELDS packed as an array
    riemann_sample_np(xi, rp)             numpy version of the same (for tests)

Periodic advection of an entropy wave on [0, 1) (u, p uniform; rho(x, t) = rho0(x - u t)):
    profile(y, pp)                        jnp, rho0 at y (pp = PROFILE_FIELDS packed); smooth Fourier modes, boxes
                                          (two contact discontinuities each) and Gaussian pulses, rescaled to
                                          [rho_min, rho_max]
    profile_np(y, pp)                     numpy version

The rescaled Euler equations of the host with eps = 1 are the standard ones, so these are exact for the twin's
problems (u = q / rho, p the stored pressure).
"""
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)   # also when run on its own (the self-test); twin.py does the same
import jax.numpy as jnp  # noqa: E402

G = 1.4
GM1 = G - 1.0
GP1 = G + 1.0

# ------------------------------------------------------------------------------------------------------------
# Riemann problem
# ------------------------------------------------------------------------------------------------------------
RP_FIELDS = ("rL", "uL", "pL", "rR", "uR", "pR", "ps", "us", "x0")


def _f_k(p, r, pk, a):
    """Pressure function f_K(p) and its derivative (Toro 4.6, 4.7)."""
    if p > pk:   # shock
        A = 2.0 / (GP1 * r)
        B = GM1 / GP1 * pk
        s = np.sqrt(A / (p + B))
        return (p - pk) * s, s * (1.0 - 0.5 * (p - pk) / (p + B))
    pr = p / pk   # rarefaction
    return (2.0 * a / GM1) * (pr ** (GM1 / (2.0 * G)) - 1.0), (1.0 / (r * a)) * pr ** (-GP1 / (2.0 * G))


def vacuum(L, R):
    """True if the data generate vacuum (pressure positivity condition violated)."""
    (rL, uL, pL), (rR, uR, pR) = L, R
    aL, aR = np.sqrt(G * pL / rL), np.sqrt(G * pR / rR)
    return 2.0 * (aL + aR) / GM1 <= uR - uL


def star_state(L, R, tol=1e-15, maxit=200):
    """(p*, u*) of the Riemann problem with primitive states L = (rho, u, p), R = (rho, u, p)."""
    (rL, uL, pL), (rR, uR, pR) = L, R
    if vacuum(L, R):
        raise ValueError("vacuum")
    aL, aR = np.sqrt(G * pL / rL), np.sqrt(G * pR / rR)
    du = uR - uL

    def F(p):
        fL, dL = _f_k(p, rL, pL, aL)
        fR, dR = _f_k(p, rR, pR, aR)
        return fL + fR + du, dL + dR

    # two-rarefaction guess (exact if both waves are rarefactions), then Newton safeguarded by a bracket
    z = GM1 / (2.0 * G)
    p = ((aL + aR - 0.5 * GM1 * du) / (aL / pL ** z + aR / pR ** z)) ** (1.0 / z)
    p = max(p, 1e-14 * min(pL, pR))
    lo, hi = 0.0, max(p, pL, pR)
    while F(hi)[0] < 0.0:
        hi *= 2.0
    for _ in range(maxit):
        f, d = F(p)
        if f > 0.0:
            hi = min(hi, p)
        else:
            lo = max(lo, p)
        pn = p - f / d
        if not (lo < pn < hi):
            pn = 0.5 * (lo + hi)
        if abs(pn - p) <= tol * pn:
            p = pn
            break
        p = pn
    fL, _ = _f_k(p, rL, pL, aL)
    fR, _ = _f_k(p, rR, pR, aR)
    return p, 0.5 * (uL + uR) + 0.5 * (fR - fL)


def wave_extent(L, R, ps, us):
    """(s_min, s_max, umax): leftmost and rightmost signal speeds and max |u| of the self-similar solution."""
    (rL, uL, pL), (rR, uR, pR) = L, R
    aL, aR = np.sqrt(G * pL / rL), np.sqrt(G * pR / rR)
    if ps > pL:
        s_min = uL - aL * np.sqrt(GP1 / (2.0 * G) * ps / pL + GM1 / (2.0 * G))
    else:
        s_min = uL - aL
    if ps > pR:
        s_max = uR + aR * np.sqrt(GP1 / (2.0 * G) * ps / pR + GM1 / (2.0 * G))
    else:
        s_max = uR + aR
    if abs(pL - pR) <= 1e-14 * max(pL, pR) and abs(uL - uR) <= 1e-14 * max(abs(uL), abs(uR), 1e-300):
        s_min = s_max = uL   # a pure contact: no acoustic waves
    return s_min, s_max, max(abs(uL), abs(uR), abs(us))


def pack_rp(L, R, ps, us, x0):
    return np.array([*L, *R, ps, us, x0], dtype=np.float64)


def _riemann_sample(xi, rp, xp):
    rL, uL, pL, rR, uR, pR, ps, us = (rp[..., i] for i in range(8))
    aL, aR = xp.sqrt(G * pL / rL), xp.sqrt(G * pR / rR)
    left = xi <= us
    # left side
    shockL = ps > pL
    prL = ps / pL
    rsL_sh = rL * (prL + GM1 / GP1) / (GM1 / GP1 * prL + 1.0)
    SL = uL - aL * xp.sqrt(GP1 / (2.0 * G) * prL + GM1 / (2.0 * G))
    rsL_ra = rL * prL ** (1.0 / G)
    asL = aL * prL ** (GM1 / (2.0 * G))
    SHL, STL = uL - aL, us - asL
    cfL = xp.maximum(2.0 / GP1 * (aL + 0.5 * GM1 * (uL - xi)), 0.0)
    fanL = (rL * (cfL / aL) ** (2.0 / GM1), 2.0 / GP1 * (aL + 0.5 * GM1 * uL + xi), pL * (cfL / aL) ** (2.0 * G / GM1))
    # right side
    shockR = ps > pR
    prR = ps / pR
    rsR_sh = rR * (prR + GM1 / GP1) / (GM1 / GP1 * prR + 1.0)
    SR = uR + aR * xp.sqrt(GP1 / (2.0 * G) * prR + GM1 / (2.0 * G))
    rsR_ra = rR * prR ** (1.0 / G)
    asR = aR * prR ** (GM1 / (2.0 * G))
    SHR, STR = uR + aR, us + asR
    cfR = xp.maximum(2.0 / GP1 * (aR - 0.5 * GM1 * (uR - xi)), 0.0)
    fanR = (rR * (cfR / aR) ** (2.0 / GM1), 2.0 / GP1 * (-aR + 0.5 * GM1 * uR + xi), pR * (cfR / aR) ** (2.0 * G / GM1))

    def pick(c, a, b):
        return xp.where(c, a, b)

    out = []
    for k, (vL, vR, vsL_sh, vsL_ra, vsR_sh, vsR_ra) in enumerate((
            (rL, rR, rsL_sh, rsL_ra, rsR_sh, rsR_ra),
            (uL, uR, us, us, us, us),
            (pL, pR, ps, ps, ps, ps))):
        left_sh = pick(xi <= SL, vL, vsL_sh)
        left_ra = pick(xi <= SHL, vL, pick(xi > STL, vsL_ra, fanL[k]))
        right_sh = pick(xi >= SR, vR, vsR_sh)
        right_ra = pick(xi >= SHR, vR, pick(xi <= STR, vsR_ra, fanR[k]))
        out.append(pick(left, pick(shockL, left_sh, left_ra), pick(shockR, right_sh, right_ra)))
    return tuple(out)


def riemann_sample(xi, rp):
    """jnp: (rho, u, p) at xi for the packed problem rp (RP_FIELDS; x0 unused here)."""
    return _riemann_sample(xi, rp, jnp)


def riemann_sample_np(xi, rp):
    with np.errstate(invalid="ignore", divide="ignore"):
        return _riemann_sample(np.asarray(xi, dtype=np.float64), np.asarray(rp, dtype=np.float64), np)


# ------------------------------------------------------------------------------------------------------------
# periodic entropy wave
# ------------------------------------------------------------------------------------------------------------
KMAX = 8          # Fourier modes 1..KMAX
NBOX = 2          # boxes (l, w, c): c on the arc [l, l + w) mod 1
NPULSE = 2        # Gaussian pulses (m, s, d): d exp(-dist(y, m)^2 / (2 s^2)), periodic distance
PROFILE_FIELDS = (["rmin", "rmax", "u0", "p0", "Fmin", "Fmax"] + [f"A{k}" for k in range(1, KMAX + 1)]
                  + [f"B{k}" for k in range(1, KMAX + 1)] + [f"box{j}_{c}" for j in range(NBOX) for c in "lwc"]
                  + [f"pulse{j}_{c}" for j in range(NPULSE) for c in "msd"])
NPP = len(PROFILE_FIELDS)


def _shape(y, pp, xp):
    o = 6
    A, B = pp[..., o:o + KMAX], pp[..., o + KMAX:o + 2 * KMAX]
    o += 2 * KMAX
    k = xp.arange(1, KMAX + 1, dtype=np.float64)
    arg = 2.0 * np.pi * y[..., None] * k
    F = xp.sum(A[..., None, :] * xp.cos(arg) + B[..., None, :] * xp.sin(arg), axis=-1)
    for j in range(NBOX):
        l, w, c = pp[..., o], pp[..., o + 1], pp[..., o + 2]
        o += 3
        F = F + c[..., None] * (xp.mod(y - l[..., None], 1.0) < w[..., None])
    for j in range(NPULSE):
        m, s, d = pp[..., o], pp[..., o + 1], pp[..., o + 2]
        o += 3
        s = xp.where(s > 0.0, s, 1.0)   # a disabled pulse (d = 0) may carry s = 0
        dist = xp.mod(y - m[..., None] + 0.5, 1.0) - 0.5
        F = F + d[..., None] * xp.exp(-0.5 * (dist / s[..., None]) ** 2)
    return F


def _profile(y, pp, xp):
    F = _shape(y, pp, xp)
    rmin, rmax, Fmin, Fmax = pp[..., 0], pp[..., 1], pp[..., 4], pp[..., 5]
    return rmin[..., None] + (rmax - rmin)[..., None] * (F - Fmin[..., None]) / (Fmax - Fmin)[..., None]


def profile(y, pp):
    """jnp: rho0(y) for packed profile parameters pp (shape (..., NPP)); y of shape (..., n)."""
    return _profile(y, pp, jnp)


def profile_np(y, pp):
    return _profile(np.asarray(y, dtype=np.float64), np.asarray(pp, dtype=np.float64), np)


def shape_range(pp, n=1 << 14):
    """(min, max) of the unscaled shape on a fine grid plus the box edges (numpy)."""
    y = (np.arange(n) + 0.5) / n
    o = 6 + 2 * KMAX
    edges = []
    for j in range(NBOX):
        l, w = pp[o + 3 * j], pp[o + 3 * j + 1]
        edges += [np.mod(l, 1.0), np.mod(l + w, 1.0)]
    y = np.concatenate([y, np.mod(np.array(edges) + 1e-12, 1.0), np.mod(np.array(edges) - 1e-12, 1.0)]) if edges else y
    F = _shape(y, np.asarray(pp, dtype=np.float64), np)
    return float(F.min()), float(F.max())


if __name__ == "__main__":   # self-test against the upstream exact solver (experiments/upstream/exact_riemann.py)
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments",
                                    "upstream"))
    import exact_riemann
    rng = np.random.default_rng(0)
    x = (np.arange(400) + 0.5) / 400
    worst, n = 0.0, 0
    cases = [((1, 0, 1), (0.125, 0, 0.1)), ((1, 0, 1000), (1, 0, 0.01)), ((1, 0, 0.01), (1, 0, 100)),
             ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095)), ((1, -2, 0.4), (1, 2, 0.4)),
             ((1, 2, 0.1), (1, -2, 0.1)), ((1000, 1, 1e5), (0.01, 1, 1e5))]
    while len(cases) < 300:
        L = (10 ** rng.uniform(-1, 1), rng.uniform(-2, 2), 10 ** rng.uniform(-2, 2))
        R = (10 ** rng.uniform(-1, 1), rng.uniform(-2, 2), 10 ** rng.uniform(-2, 2))
        if not vacuum(L, R):
            cases.append((L, R))
    for L, R in cases:
        ps, us = star_state(L, R)
        t = 0.1
        ref = exact_riemann.solve(x, t, 0.5, L, R)
        got = riemann_sample_np((x - 0.5) / t, pack_rp(L, R, ps, us, 0.5))
        sc = [max(np.abs(v).max(), 1e-300) for v in ref]
        d = max(float(np.abs(g - r).max() / s) for g, r, s in zip(got, ref, sc))
        worst = max(worst, d)
        jx = [np.asarray(v) for v in riemann_sample(jnp.asarray((x - 0.5) / t), jnp.asarray(pack_rp(L, R, ps, us, 0.5)))]
        dj = max(float(np.abs(g - r).max() / s) for g, r, s in zip(jx, got, sc))
        worst = max(worst, dj)
        n += 1
    print(f"riemann: {n} problems, worst relative difference to the upstream solver / jnp vs numpy: {worst:.2e}")
    pp = np.zeros(NPP)
    pp[:4] = (0.2, 1.0, 1.0, 1.0)
    pp[6] = 1.0
    pp[6 + 2 * KMAX + 2] = 0.5
    pp[6 + 2 * KMAX + 1] = 0.3
    pp[4], pp[5] = shape_range(pp)
    y = (np.arange(1000) + 0.5) / 1000
    r = profile_np(y, pp)
    print(f"profile: range [{r.min():.6f}, {r.max():.6f}] (expect within [0.2, 1.0])")
