# Learned dose, round 1: specification

This file is the contract between the C++ operator (`host1d/ldo1d.hpp`, `host1d/ldo_net.hpp`, `host1d/main_ldo1d.cpp`)
and the differentiable JAX twin (`learned/twin.py`). Both must implement exactly what is written here; the golden test
(`learned/golden_test.py`) checks that they agree.

Round 1 learns two channels per face: the dissipation level `a` and the dispersion coefficient `s2` (sigma_2).
FCT bound relaxation is round 2. Everything learned runs on the first-order host with the host fix
(`ce=1 jacobi=1 warm=1 picard=3`).

## 1. Face stencil and primitive values

Face `f` in `{0, ..., N}` lies between cells `L = f-1` and `R = f`. The four stencil cells are `c_k = f-2+k`,
`k = 0..3` (so `c_1 = L`, `c_2 = R`), read through `imex1d::Ext` (periodic: wrap; transmissive: clamp to `[0, N-1]`).

For each stencil cell, with `r, q, E` the stored conserved values:

    rho_c = max(r(c), RHO_MIN)            (as rL, rR in advective_flux)
    u_c   = q(c) / rho_c
    p_c   = imex1d::pres(r(c), q(c), E(c), eps)     (recomputed from the conserved values, floored at P_MIN)
    k_c   = 0.5 * eps * q(c)^2 / rho_c

Face quantities (identical to the existing operator):

    smax = max(|u_1|, |u_2|, SMALL),   lam = dt/dx,   nu = lam * smax

## 2. Features `x[0..7]`

    x0 = min(nu, 1)
    x1 = clamp(lam * (u_2 - u_1), -1, 1)                 compression (< 0) / expansion (> 0) per step
    x2 = |rho_2 - rho_1| / (rho_2 + rho_1)
    x3 = |p_2 - p_1| / (p_2 + p_1)

Smoothness function (bounded in [-1, 1]; 1 for a linear profile, 0 next to a jump or a flat side, < 0 at an extremum):

    phi(a, b, ref) = 2 a b / (a^2 + b^2 + (1e-6 * ref)^2)

For `v` in `{rho, p}` (using `rho_c`, `p_c` above): `D_L = v_1 - v_0`, `D_C = v_2 - v_1`, `D_R = v_3 - v_2`,
`ref = 0.5 (v_1 + v_2)`. With `u_f = 0.5 (u_1 + u_2)`:

    if u_f >= 0:  up = phi(D_L, D_C, ref),  dn = phi(D_R, D_C, ref)
    else:         up = phi(D_R, D_C, ref),  dn = phi(D_L, D_C, ref)

    x4 = up(rho), x5 = dn(rho), x6 = up(p), x7 = dn(p)

All features are dimensionless, invariant under rho -> c rho, p -> c p, independent of eps (no sound speed: the dose
stays asymptotic-preserving) and mirror symmetric (x -> -x, u -> -u maps the features of a face to those of the
mirrored face).

## 3. Network

Layers `(W_l, b_l)`, `l = 0..L-1`, `W_l` of shape `(n_in, n_out)`:

    h_0 = x,   h_{l+1}[k] = tanh(b_l[k] + sum_m h_l[m] W_l[m][k])  (l < L-1),   z = b_{L-1} + h_{L-1} W_{L-1}

Default sizes 8-32-32-2 (1410 parameters). C++ accumulates `b[k]` first, then `m = 0, 1, ...` in order (as in
`mec_correction.hpp`). The twin may use `jnp.dot` (round-off level differences are expected and allowed).

## 4. Output mapping (always inside the admissible set)

    a  = tanh(z[0])                      level, mapped by s_of_level(a, smax, lam, mu_hi), mu_hi = mu_upper(P, nu)
    t  = tanh(z[1])
    s2 = t >= 0 ? t * s2_hi : -t * s2_lo

    s2 range: if (P.picard2_cap && host.picard == 2): s2_lo = -2, s2_hi = 0
              else                                    s2_lo = -3, s2_hi = 0.75 * (1 - x0^2)

`[nu^2, mu_hi] x [s2_lo, s2_hi]` is inside the exact joint admissible set of the first-order host
(`bands/FIRST_ORDER.md`: the full band [nu^2, 1] holds for s2 in [-3, 3/4 (1-nu^2)]; with 2 Picard iterations the cap
`mu_hi` is valid for s2 in [-2, 0] only). During the first `startup` steps the dose is the host: `a = 0`, `s2 = 0`.

The existing doses (`host`, `lw`, `lxf`, `const`, `ev`) get `s2 = clamp(P.s2_const, s2_lo, s2_hi)` at every face
(after startup); `P.s2_const = 0` (default) must reproduce the current results bit for bit.

## 5. Flux with the dispersion channel

Per face, unchanged:

    s_eff = s_of_level(a, smax, lam, mu_hi),   s_low = max(s_eff, smax)
    F_low = 0.5 (f_L + f_R) - 0.5 s_low (U_R - U_L)                       (existing expression, existing order)
    A     = 0.5 (s_low - s_eff) (U_R - U_L)                               (anti-diffusive part, existing)

New, only when `s2 != 0` (so that `s2 = 0` leaves every floating-point operation unchanged):

    g_c = (q_c, q_c u_c, k_c u_c)  for c_0..c_3                            (advective fluxes, as in imex1.hpp's MEC path)
    B2  = 0.5 (g_3 - g_2 - g_1 + g_0)                                      (componentwise)
    A  += -(1/6) s2 B2

The Fourier symbol of this term is the `(2/3) s2 S` factor of the band analysis (c1 = -1/6). Zalesak FCT (existing,
on density, one factor `alpha_f` per face applied to all three components) limits the total `A`, and
`F = F_low + alpha_f A`. The face then runs with

    mu_eff = lam (s_low - alpha_f (s_low - s_eff)),   s2_eff = alpha_f s2,

a convex combination of `(lam s_low, 0)` and `(lam s_eff, s2)`. Both are in the joint set and the joint set is convex,
so `(mu_eff, s2_eff)` is admissible.

## 6. Diagnostics

`Stats` gains `sum_s2` (sum of `s2_eff` over faces) and `viol_joint` (max over faces of
`max(lo - mu_eff, mu_eff - min(hi, mu_upper), 0)`, with `[lo, hi] = bands1::band_1d(x0, s2_eff)`; infinity if not ok).
`main_ldo1d` writes `mean s2_eff` and `viol_joint` into header slots 18 and 19 (currently 0).

## 7. Weights file (`learned/netio.py`)

Text: line 1 `LDONET v1`; line 2 the number of layers `L`; for each layer a line `n_in n_out`, then `n_in` lines of
`n_out` numbers (the rows of `W`), then one line of `n_out` numbers (`b`). Numbers are written with `%.17g`.

## 8. C++ interface

* `host1d/ldo_net.hpp`: `struct Net { load(path); eval(const double* x, double* z) const; n_in, n_out }`.
* `ldo1d::Params`: `Dose::net`, `const Net* net = nullptr`, `double s2_const = 0.0`.
* `main_ldo1d` keys: `dose=net weights=<file>`; `s2=<value>` (constant s2 for any dose); `dump=<file>`: per-face
  records of the LAST step, `N+1` records of 15 doubles: `f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu`.
* All existing checks of `experiments/verify_prototype.py` keep passing; the existing doses with `s2 = 0` stay bit-identical
  (bit-exact host checks, and the stored `experiments/results/suite_1d.json` values for LW-FCT, EV-FCT, host+fix).
* New verify checks: `s2` constant (+0.5, -1.5) and `net` with random weights, on the periodic tests with the host fix:
  `viol_joint < 1e-14`, FCT bounds `< 1e-12`, conservation `< 1e-12`.

## 9. JAX twin (`learned/twin.py`)

* float64 (`jax_enable_x64`), CPU.
* Initial data identical to `main_ldo1d` for: sod, lax, toro3, toro4, toro5, toromod, dblrare, rptworare, rptwoshocks,
  rpcontact, smooth, contact, contact1e3, contact1e5, colliding, blast (default `T`, `cfl`, `eps`, BC, domain; blast on
  the mirrored domain with `2 N` cells).
* `step`: replicates `ldo1d::step` for the DK closure: advective flux with all doses of section 4 (EV not required),
  FCT on/off, `picard` iterations, the pressure system solved exactly (dense or banded direct solve; the C++ solves it
  by GMRES to its tolerance), the upstream energy reassembly (`ce=0`) or the conservative update (`ce=1`), and every
  floor (`RHO_MIN`, `P_MIN`) where the C++ applies it. The state carries `rho, q, E, p` (`p` is the stored pressure
  used as the first Picard iterate, exactly as `State::p`).
* `run`: replicates `ldo1d::run` (acoustic CFL for the first `startup` steps, `dt = min(cfl dx / spd, T - t)`, loop
  while `t < T - 1e-13`).
* Training rollout: `lax.scan` over a fixed maximum number of steps, steps with `t >= T` masked (identity, with a safe
  dummy `dt` so that no NaN or inf is formed in the unselected branch), `dt` under `stop_gradient`, optional
  `jax.checkpoint` per step; jit-able, vmap-able over initial states of the same `N` and BC.

## 10. Golden test, gradient check, benchmark (`learned/golden_test.py`)

* C++ runs use the host fix plus `gtol=1e-14 grestart=<N+8> gmaxit=<large>` so that the pressure solves converge.
* Final `rho, u, p`: max abs difference / max abs value per field. Target `<= 1e-9`; report every case.
* Per-face dump of the last step (features, `a`, `s2`, `alpha`): target `<= 1e-10`.
* Cases: every dose (host, lw, lxf, const a = -0.5 with s2 = 0.5, const a = 0.3 with s2 = -1.5, net with two random
  networks from `netio.init_random`) on sod; lw and net on toro3, rpcontact, contact1e5, dblrare, smooth (cfl 0.95 and
  0.4), colliding (N = 400) and blast; the upstream path without the host fix (host and lw) with a looser tolerance.
* Gradient check: a scalar loss of the final density, directional derivatives along 5 random parameter directions from
  `jax.jvp` vs central finite differences; target relative error `<= 1e-5` (report outliers caused by FCT switching).
* Benchmark: jit compile time, forward and forward+backward wall time of the training rollout for N = 100 and 200,
  batch 1 and 8 (vmap), 200 steps.
