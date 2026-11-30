"""Exact 1D admissible band of the first-order host in JAX (float64, differentiable), for the round-2 output mapping.

Port of bands/bands_first_order.hpp (namespace ldo::bands1): the explicit Rusanov/LDO step with diffusion number mu and
dispersion coefficient s2 has the amplification factor G = 1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S], S = sin^2(phi/2),
and is stable iff

    Psi(mu; nu, s2) = max_{S in [0, 1]} [S mu^2 - mu + nu^2 (1 - S)(1 + (2/3) s2 S)^2] <= 0.

Psi is convex in mu, so the admissible mu form an interval [mu_min(nu, s2), mu_max(nu, s2)].

    psi(mu, nu, s2)                 Psi and its maximiser S* (closed form, as bands1::psi_1d)
    s2_lw_max(nu), s2_lw_min(nu)    the s2 range where mu_min = nu^2 (Lax-Wendroff admissible)
    s2_lf_max(nu), s2_lf_min(nu)    the s2 range where mu_max = 1
    s2_max_1d(nu)                   largest feasible s2 (upper fold; bisection), and the collapse value mu_c there
    mu_min_1d(nu, s2), mu_max_1d(nu, s2)
    band_capped(nu, s2)             (mu_min, mu_max) for s2 in [-3, 1.45 (1 - nu^2)], the s2 range of the round-2 output
                                    mapping (learned/SPEC.md, section 12): there mu = nu is admissible, so it brackets
                                    both edges and the fold is not needed (about half the cost)

The edges are found by bisection under stop_gradient and refined by one differentiable Newton step on Psi, whose
derivative is the exact implicit derivative -(dPsi/dtheta) / (dPsi/dmu) at the edge (the envelope theorem gives
dPsi/dtheta at S*). Inputs are arrays of any (broadcastable) shape; nu in [0, 1].
"""
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

SQRT3 = 3.0 ** 0.5
N_BISECT = 64


def s2_lw_max(nu):
    return 0.75 * (1.0 - nu * nu)


def s2_lw_min(nu):
    return -3.0 * (1.0 + jnp.sqrt(jnp.maximum(0.0, 1.0 - nu * nu)))


def s2_lf_max(nu):
    return jnp.where(nu == 0.0, jnp.inf, 1.5 * (1.0 / jnp.where(nu == 0.0, 1.0, nu) - 1.0))


def s2_lf_min(nu):
    return jnp.where(nu == 0.0, -jnp.inf, -1.5 * (1.0 + 1.0 / jnp.where(nu == 0.0, 1.0, nu)))


def psi(mu, nu, s2):
    """bands1::psi_1d: (Psi, S*) with Psi = max over S in {0, 1, interior stationary points} of
    Phi(S) = S mu^2 - mu + nu^2 (1 - S)(1 + a S)^2, a = 2 s2 / 3."""
    a = 2.0 * s2 / 3.0
    n2 = nu * nu

    def Phi(S):
        t = 1.0 + a * S
        return S * mu * mu - mu + n2 * (1.0 - S) * t * t

    cands = [jnp.zeros_like(mu + a + n2), jnp.ones_like(mu + a + n2)]
    # dPhi/dS = 0  <=>  A S^2 + B S + C = 0 (divided by nu^2), the stable quadratic-root formulas of the header
    A = 3.0 * a * a
    B = 4.0 * a - 2.0 * a * a
    C = -(mu * mu / jnp.where(n2 > 0.0, n2, 1.0) + 2.0 * a - 1.0)
    disc = B * B - 4.0 * A * C
    # sqrt(max(disc, 0)) with a NaN-free derivative: where disc <= 0 the root is 0 and its derivative is taken as 0
    # (sqrt'(0) is infinite, and inf * 0 = NaN would reach the gradient through branches that jnp.where discards)
    pos_disc = disc > 0.0
    sq = jnp.where(pos_disc, jnp.sqrt(jnp.where(pos_disc, disc, 1.0)), 0.0)
    q = -0.5 * (B + jnp.where(B >= 0.0, sq, -sq))
    r1 = jnp.where(A != 0.0, q / jnp.where(A != 0.0, A, 1.0), -1.0)
    r2 = jnp.where(q != 0.0, C / jnp.where(q != 0.0, q, 1.0), -1.0)
    use = (a != 0.0) & (n2 > 0.0) & (disc >= 0.0)
    for r in (r1, r2):
        inside = use & (r > 0.0) & (r < 1.0)
        cands.append(jnp.where(inside, r, 0.0))          # an invalid root is replaced by S = 0 (already a candidate)
    S = jnp.stack(cands, axis=0)
    vals = Phi(S)
    k = jnp.argmax(vals, axis=0)
    Sstar = jnp.take_along_axis(S, k[None], axis=0)[0]
    return jnp.max(vals, axis=0), Sstar


def _fold_upper_nu(t):
    u = 1.0 + 2.0 * t
    return SQRT3 * (2.0 + t) * t / (u * jnp.sqrt(u))


def _invert_increasing(fun, target, lo, hi, n=N_BISECT + 40):
    def body(_, lohi):
        lo, hi = lohi
        mid = 0.5 * (lo + hi)
        below = fun(mid) < target
        return jnp.where(below, mid, lo), jnp.where(below, hi, mid)
    lo, hi = jax.lax.fori_loop(0, n, body, (lo, hi))
    return 0.5 * (lo + hi)


def upper_fold(nu):
    """bands1::detail::upper_edge: (s2_max, mu_c) at the s2 > 0 fold; t = 3 mu* - 2 in (0, 1]. Not differentiated."""
    nu = jax.lax.stop_gradient(nu)
    t = _invert_increasing(_fold_upper_nu, nu, jnp.zeros_like(nu), jnp.ones_like(nu))
    t = jnp.maximum(t, 1e-300)
    mu_c = (2.0 + t) / 3.0
    s2_max = (2.0 + t) * (1.0 - t) / (3.0 * t)
    s2_max = jnp.where(nu == 0.0, jnp.inf, jnp.where(nu >= 1.0, 0.0, s2_max))
    mu_c = jnp.where(nu >= 1.0, 1.0, mu_c)
    return s2_max, mu_c


def s2_max_1d(nu):
    return upper_fold(nu)[0]


def _edge(nu, s2, x_out, x_in):
    """Edge of {Psi <= 0} between x_out (Psi > 0) and x_in (Psi <= 0): bisection under stop_gradient, then one
    differentiable Newton step (exact implicit derivative at the edge)."""
    nu_s, s2_s = jax.lax.stop_gradient(nu), jax.lax.stop_gradient(s2)
    a0, b0 = jax.lax.stop_gradient(x_out), jax.lax.stop_gradient(x_in)

    def body(_, ab):
        a, b = ab
        m = 0.5 * (a + b)
        feas = psi(m, nu_s, s2_s)[0] <= 0.0
        return jnp.where(feas, a, m), jnp.where(feas, m, b)
    _, b = jax.lax.fori_loop(0, N_BISECT, body, (a0, b0))
    mu0 = jax.lax.stop_gradient(b)
    val, Sst = psi(mu0, nu, s2)
    slope = 2.0 * Sst * mu0 - 1.0
    slope = jnp.where(jnp.abs(slope) > 1e-300, slope, 1e-300)
    step = val / slope
    # at a regular edge the correction is at round-off level (val ~ 1e-16, |slope| = O(1)); it is large only at the
    # fold itself (the band collapses to mu_c, Psi' = 0) or if rounding left no feasible bracket point: no correction
    # there (callers keep s2 <= 0.99 s2_max_1d)
    ok = jnp.abs(step) <= 1e-8 * jnp.maximum(jnp.abs(b0 - a0), 1e-300)
    return mu0 - jnp.where(ok, step, 0.0)


def mu_min_1d(nu, s2):
    """Exact smallest admissible diffusion number for (nu, s2), s2 in [s2_lw_min(nu), s2_max_1d(nu)] (NaN outside
    the feasible range). nu^2 inside the Lax-Wendroff range, else the left edge of {Psi <= 0} in [nu^2, mu_c]."""
    nu = jnp.asarray(nu, dtype=jnp.float64)
    s2 = jnp.asarray(s2, dtype=jnp.float64)
    nu, s2 = jnp.broadcast_arrays(nu, s2)
    n2 = nu * nu
    lw = (s2 >= s2_lw_min(nu)) & (s2 <= s2_lw_max(nu))
    s2max, mu_c = upper_fold(nu)
    feas = (s2 >= 0.0) & (s2 <= s2max)
    s2_safe = jnp.where(lw | ~feas, jnp.zeros_like(s2), s2)        # the root search only where it is needed
    root = _edge(nu, s2_safe, n2, jnp.where(lw | ~feas, n2, mu_c))
    out = jnp.where(lw, n2, root)
    return jnp.where(lw | feas, out, jnp.nan)


def mu_max_1d(nu, s2):
    """Exact largest admissible diffusion number for s2 >= 0 (1 inside the Lax-Friedrichs range, else the right edge
    of {Psi <= 0} in [mu_c, 1]); NaN for s2 > s2_max_1d(nu). Negative s2 outside the LF range is not supported."""
    nu = jnp.asarray(nu, dtype=jnp.float64)
    s2 = jnp.asarray(s2, dtype=jnp.float64)
    nu, s2 = jnp.broadcast_arrays(nu, s2)
    lf = (s2 >= s2_lf_min(nu)) & (s2 <= s2_lf_max(nu))
    s2max, mu_c = upper_fold(nu)
    feas = (s2 >= 0.0) & (s2 <= s2max)
    s2_safe = jnp.where(lf | ~feas, jnp.zeros_like(s2), s2)
    root = _edge(nu, s2_safe, jnp.ones_like(nu), jnp.where(lf | ~feas, jnp.ones_like(nu), mu_c))
    out = jnp.where(lf, 1.0, root)
    return jnp.where(lf | feas, out, jnp.nan)


S2_CAP_FACTOR = 1.45   # ldo1d kS2CapFactor: the round-2 mapping keeps s2 <= 1.45 (1 - nu^2)


def band_capped(nu, s2):
    """(mu_min, mu_max) of {Psi <= 0} for nu in (0, 1] and s2 in [-3, S2_CAP_FACTOR (1 - nu^2)] (the round-2 mapping,
    SPEC section 12).  There mu = nu is admissible (checked on a grid of nu and s2 / (1 - nu^2) in [0.75, 1.45]: nu lies
    inside the band), so the lower edge is bracketed by [nu^2, nu] and the upper one by [nu, 1]; closed forms in the
    Lax-Wendroff and Lax-Friedrichs ranges, as bands1::band_1d.  Same edge solver as mu_min_1d / mu_max_1d."""
    nu = jnp.asarray(nu, dtype=jnp.float64)
    s2 = jnp.asarray(s2, dtype=jnp.float64)
    nu, s2 = jnp.broadcast_arrays(nu, s2)
    n2 = nu * nu
    lw = (s2 >= s2_lw_min(nu)) & (s2 <= s2_lw_max(nu))
    lf = (s2 >= s2_lf_min(nu)) & (s2 <= s2_lf_max(nu))
    s2_lo_safe = jnp.where(lw, jnp.zeros_like(s2), s2)
    s2_hi_safe = jnp.where(lf, jnp.zeros_like(s2), s2)
    lo = _edge(nu, s2_lo_safe, n2, nu)
    hi = _edge(nu, s2_hi_safe, jnp.ones_like(nu), nu)
    return jnp.where(lw, n2, lo), jnp.where(lf, 1.0, hi)


if __name__ == "__main__":
    import sys
    import numpy as np
    if len(sys.argv) < 2:
        sys.exit("usage: bands_jax.py <band_table.txt>  (nu s2 mu_lo mu_hi ok ...; from the C++ header)")
    tab = np.loadtxt(sys.argv[1])
    sel = (tab[:, 4] == 1) & (tab[:, 1] >= 0.0)
    nu, s2, lo, hi = tab[sel, 0], tab[sel, 1], tab[sel, 2], tab[sel, 3]
    lo_j = np.asarray(jax.jit(mu_min_1d)(nu, s2))
    hi_j = np.asarray(jax.jit(mu_max_1d)(nu, s2))
    away = s2 <= 0.999 * tab[sel, 6]
    print(f"{sel.sum()} points (s2 >= 0): max |mu_min - C++| = {np.max(np.abs(lo_j - lo)):.2e}, "
          f"max |mu_max - C++| = {np.nanmax(np.abs(hi_j - hi)):.2e}; for s2 <= 0.999 s2_max (the fold, where the band "
          f"collapses, is ill-conditioned): {np.max(np.abs(lo_j - lo)[away]):.2e}, {np.nanmax(np.abs(hi_j - hi)[away]):.2e}")
    # derivative of mu_min along s2 vs central differences, beyond the Lax-Wendroff range
    beyond = (s2 > 0.75 * (1 - nu * nu) + 1e-3) & (s2 <= 0.99 * tab[sel, 6])   # away from the fold (degenerate)
    idx = np.where(beyond)[0][::97][:40]
    g = jax.vmap(jax.grad(lambda n, s: mu_min_1d(n, s), argnums=1))(jnp.asarray(nu[idx]), jnp.asarray(s2[idx]))
    h = 1e-6
    fd = (np.asarray(mu_min_1d(nu[idx], s2[idx] + h)) - np.asarray(mu_min_1d(nu[idx], s2[idx] - h))) / (2 * h)
    rel = np.abs(np.asarray(g) - fd) / np.maximum(np.abs(fd), 1e-12)
    print(f"d mu_min / d s2 vs central differences on {len(idx)} points: max rel. error {rel.max():.2e}")
    gn = jax.vmap(jax.grad(lambda n, s: mu_min_1d(n, s), argnums=0))(jnp.asarray(nu[idx]), jnp.asarray(s2[idx]))
    fdn = (np.asarray(mu_min_1d(nu[idx] + h, s2[idx])) - np.asarray(mu_min_1d(nu[idx] - h, s2[idx]))) / (2 * h)
    reln = np.abs(np.asarray(gn) - fdn) / np.maximum(np.abs(fdn), 1e-12)
    print(f"d mu_min / d nu vs central differences: max rel. error {reln.max():.2e}")
    # band_capped on the round-2 s2 range against the C++ band (the table rows with s2 <= 1.45 (1 - nu^2))
    cap = (s2 <= S2_CAP_FACTOR * (1 - nu * nu)) & (nu > 0.0) & (nu < 1.0)
    lo_c, hi_c = (np.asarray(v) for v in jax.jit(band_capped)(nu[cap], s2[cap]))
    print(f"band_capped on {cap.sum()} points with s2 <= {S2_CAP_FACTOR} (1 - nu^2): max |mu_min - C++| = "
          f"{np.max(np.abs(lo_c - lo[cap])):.2e}, max |mu_max - C++| = {np.max(np.abs(hi_c - hi[cap])):.2e}")
