# Learned dose, rounds 1-3: specification

This file is the contract between the C++ operator (`host1d/ldo1d.hpp`, `host1d/ldo_net.hpp`, `host1d/main_ldo1d.cpp`)
and the differentiable JAX twin (`learned/twin.py`). Both must implement exactly what is written here; the golden test
(`learned/golden_test.py`) checks that they agree.

Round 1 learns two channels per face: the dissipation level `a` and the dispersion coefficient `s2` (sigma_2).
Round 2 adds pressure positivity with a floor relaxation (section 11) and the output mapping on the exact joint set
(section 12). Round 3 changes the training (one training-only derivative of the twin, section 12) and adds an optional
relaxation of the FCT bounds at smooth extrema (section 13). Everything learned runs on the first-order host with the host fix
(`ce=1 jacobi=1 warm=1 picard=3`) and its Mach guard (section 4), which is on by default with the host fix.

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
`ref = 0.5 (v_1 + v_2)`, `phi_L = phi(D_L, D_C, ref)`, `phi_R = phi(D_R, D_C, ref)`. With `u_f = 0.5 (u_1 + u_2)` and the
upwind weight of the `c_0` side

    r  = u_f / smax                      (in [-1, 1]; smax as in section 1)
    wu = 0.5 + 0.5 r,   wd = 0.5 - 0.5 r
    up = wu phi_L + wd phi_R,   dn = wu phi_R + wd phi_L       (C++: the two products, then the sum, in this order)

    x4 = up(rho), x5 = dn(rho), x6 = up(p), x7 = dn(p)

In uniform flow (`u_1 = u_2`) this is the upwind/downwind pair (`wu` = 1 or 0); at a symmetric stagnation point
(`u_1 = -u_2`) `up = dn`. The weight is continuous in the state: an earlier rule `u_f >= 0 ? (phi_L, phi_R) :
(phi_R, phi_L)` broke mirror symmetry at `u_f = +-0` (both signs took the `c_0` side: |x4 - x4(mirrored)| up to 1.07 on
a smeared stationary contact and 1.80 on a stationary wave) and switched for `|u_f|` at round-off level.

All features are dimensionless, invariant under rho -> c rho, p -> c p, independent of eps (no sound speed: the dose
stays asymptotic-preserving) and mirror symmetric (x -> -x, u -> -u maps the features of a face to those of the
mirrored face; bit for bit in the C++, since `r -> -r` swaps `wu` and `wd` exactly).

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

`[nu^2, mu_hi] x [s2_lo, s2_hi]` is inside the exact joint admissible set of the explicit first-order host
(`bands/FIRST_ORDER.md`: the full band [nu^2, 1] holds for s2 in [-3, 3/4 (1-nu^2)]; with 2 Picard iterations the cap
`mu_hi` was derived for the reassembly update (`ce=0`), s2 in [-2, 0] and local Mach numbers M <= 1 only). During the
first `startup` steps the dose is the host: `a = 0`, `s2 = 0`. The level used is `clamp(a, -1, 1)` (also for
`dose=const` with `|a| > 1`); the dump and `Stats::sum_a` record the clamped value.

The existing doses (`host`, `lw`, `lxf`, `const`, `ev`) get `s2 = clamp(P.s2_const, s2_lo, s2_hi)` at every face
(after startup); `P.s2_const = 0` (default) must reproduce the current results bit for bit.

### 4.1 Validated stability domain of the coupled step and the Mach guard

The explicit joint set is exact for the coupled IMEX step with converged Picard iterations (`bands/FIRST_ORDER.md`).
With a fixed number of lagged Picard iterations it is stable only in part of the (local Mach number, nu) plane. Measured
with the linearised one-step matrix of `ldo1d::step` (uniform state, `eps = gamma M^2`, a 7 x 7 grid of the product set
plus the host point, 721 wave numbers; spot checks in 50-digit arithmetic at M = 1e-6 and M = 100 .. 1e4; the one-step
Fourier matrices of the C++ and of the twin agree with the model to 1.2e-8 for M >= 0.1, and to 1.4e-5 at M = 0.01
where the round-off of the low-Mach pressure coupling limits the measurement), the largest stable face Courant number
nu*(M) of the whole product set is

| configuration | nu*(M) | domain used, `nu_limit(M)` |
|---|---|---|
| `ce=1 picard=3` (host fix) | 1 up to M = 1.55; 0.991 (1.57), 0.952 (1.65), 0.902 (1.8), 0.862 (2), 0.811 (2.5), 0.787 (3), 0.758 (5), 0.746 (10), 0.7425 (1000) | 1 for M <= 1.5, linear to 0.7 at M = 2, 0.7 beyond |
| `ce=0 picard=3` | 1 up to M = 2.3; 0.977 (2.5), 0.931 (3), 0.877 (5), 0.853 (20), 0.852 (1000) | 1 for M <= 2, linear to 0.8 at M = 3, 0.8 beyond |
| `ce=0 picard=2`, cap on (upstream) | 0.994 up to M = 1.01; 0.708 (1.1), 0.603 (1.5), 0.561 (2), 0.520 (5), 0.514 (20) | 0.99 for M <= 1, 0.45 above |

The worst point is the corner `(mu = 1, s2 = s2_hi)` (the host fix) or `mu = 1` at `nu <= 0.77`, where the 2-Picard cap
is 1 (upstream). Outside its domain the host fix is unstable even at the host dose (nu = 0.95, M = 2: 11% growth per
step; rptwoshocks N = 200, whose far field has M = 5.35, runs with L1(rho) = 0.054 at cfl 0.8 but 1.24 at cfl 0.9
and 2.22 at cfl 0.95, with thousands of pressure-floor clips). `ce=1 picard=2` is unstable even at s2 = 0 on the
capped band, at subsonic Mach numbers (nu* = 0.62 at M = 0.85, 0.55 at M = 1: +2.8e-3 per step at nu = 0.6, M = 1,
mu = 1). `picard=1` is unstable at M = 1.5 already at nu = 0.5. On the guard curve `nu = nu_limit(M)` the worst growth
over 100 Mach numbers in [1e-3, 20] is at round-off level for all three configurations (2.7e-12 to 4e-12 depending on
the sampling; in float64 it grows like M^2, 1.6e-10 at M = 40).

* Local Mach number of a cell: `M_c = |u_c| / c_c`, `c_c = sqrt(gamma p_c / (eps rho_c))` with `rho_c`, `u_c`, `p_c` of
  section 1 (the quantities of the time-step rule); of a face: `M_f = max(M_L, M_R)`.
* `nu_limit(M)` = `nu_a` for `M <= M_a`, `nu_a + (nu_b - nu_a) ((M - M_a) / (M_b - M_a))` for `M_a < M < M_b`, `nu_b`
  otherwise (also for NaN), with `(nu_a, M_a, M_b, nu_b)` from the table: `(1, 1.5, 2, 0.7)`, `(1, 2, 3, 0.8)`,
  `(0.99, 1, 1, 0.45)`. Every other configuration (`picard = 1` or `>= 4` with `ce=0`, `p2cap=0`, the MK closure) has
  no validated domain.
* Mach guard (`ldo1d::run`, `Params::mach_guard`, key `mguard=`; on by default iff `ce=1`): `dt = min(cfl dx / spd,
  T - t)`, then `dt = min(dt, min_f nu_limit(M_f) dx / smax_f)` over the faces `f = 0..N` (cells `f-1`, `f` through
  `Ext`), from the state before the step. Where the guard does not bind, dt is the upstream value bit for bit; it binds
  only where M > 1.5 and nu > 0.7 (host fix), so none of the stored results changes (all of them run at cfl 0.4, or at
  cfl 0.95 on smooth with M <= 1.464). With the guard, rptwoshocks N = 200 with the host fix gives L1(rho) = 0.0552-0.0554
  (host) and 0.0474-0.0490 (lw) at every cfl in [0.7, 1] (0.0554 and 0.0490 for cfl >= 0.85). On the upstream path (`ce=0`) the guard is off by default, so that
  the LDO path with the host dose reproduces the upstream host bit for bit; there the run reports the faces outside
  the domain (section 6).
* Refused configurations (`ldo1d::check_config`, `main_ldo1d` exit status 2, `twin.Opts`): `picard < 1`; `ce=1` with
  `picard != 3`; `dose=net` or `s2 != 0` with `closure=mk` (the band analysis with s2 covers the DK closure only);
  `mguard=1` on a configuration without a validated domain; `cfl` outside (0, 1] (the band is empty for nu > 1).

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

`Stats` gains `sum_s2` (sum of `s2_eff` over faces), `sum_absA` and `sum_s2w` (sums of `|A_rho|` and of
`|A_rho| s2_eff` over faces, `A_rho` the anti-diffusive density flux before limiting) and `viol_joint` (max over faces
of `max(lo - mu_eff, mu_eff - min(hi, mu_upper), 0)`, with `[lo, hi] = bands1::band_1d(x0, s2_eff)`
(`ldo1d::band_capped` under the round-2 mapping, section 12), and with the 2-Picard cap also
`max(s2_eff, -2 - s2_eff)`; infinity if not ok). `main_ldo1d` writes the `|A_rho|`-weighted mean
`sum_s2w / sum_absA` (0 if `sum_absA = 0`) and `viol_joint` into header slots 18 and 19. The weighting removes faces
whose anti-diffusive flux is at round-off level, where alpha (hence `s2_eff`) is arbitrary: their plain mean differed
by up to 0.08 between the C++ and the twin on runs whose states agree to 1e-6. Slot 11 (limited fraction) keeps its
definition (stored results) and still counts such faces; neither slot is a training signal or a tight golden check.

`viol_joint` certifies membership in the explicit joint set only. It is not a stability certificate: the coupled step
also needs every face inside the validated domain of section 4.1. `Stats` therefore also records `max_mach` (largest
`M_f`), `dom_faces` (faces with `nu > nu_limit(M_f) + 1e-12`), `dom_excess` (max of `nu - nu_limit(M_f)`, 0 if every
face is inside) and `guard_steps` (steps whose dt the guard reduced); `main_ldo1d` prints them (`stability domain:`
line; the header has no free slot), or that the configuration has no validated domain.

## 7. Weights file (`learned/netio.py`)

Text: line 1 `LDONET v1`; line 2 the number of layers `L`; for each layer a line `n_in n_out`, then `n_in` lines of
`n_out` numbers (the rows of `W`), then one line of `n_out` numbers (`b`). Numbers are written with `%.17g`;
`netio.save` refuses a network that the readers refuse. `netio.load` follows the loop of `Net::load` in `ldo_net.hpp`
and reads the numbers with the C library's `strtod` and `strtol`, as `Net::load` does, so the two readers accept the
same files and read the same values. Both refuse, naming the file and line, a missing or extra number, a non-finite
number, 0 or more than 64 layers, a layer size outside 1-1024 or unequal to the previous layer's output size, and
anything but blank lines after the last layer.

## 8. C++ interface

* `host1d/ldo_net.hpp`: `struct Net { load(path); eval(const double* x, double* z) const; n_in, n_out }`.
* `ldo1d::Params`: `Dose::net`, `const Net* net = nullptr`, `double s2_const = 0.0`.
* `main_ldo1d` keys: `dose=net weights=<file>`; `s2=<value>` (constant s2 of the doses host, lw, lxf, const, ev, as in
  section 4; ignored with a warning for `dose=net`); `dump=<file>`: per-face records of the LAST step, `N+1` records
  of 15 doubles: `f, x0..x7, a, s2, alpha, mu_eff, s2_eff, nu` (raw native float64, no header; N = number of cells,
  `2 N` for blast; `a` clamped to [-1, 1]); `mguard=0|1` (Mach guard, section 4.1). Refused configurations: section 4.1.
* Keys of the golden test (they change no result): `startup=<n>` (startup steps, default 5); `trace=<file>`: the
  state before every step and after the last one, records of `3 + 4 N` doubles `steps t dt rho q E p` (the last
  record holds the final state and `dt = 0`); test `wave` (entropy wave on [0, 1], periodic, eps = 1:
  `rho = 1 + amp cos(2 pi k x)`, `u = p = 1`, keys `k=` and `amp=`; `var=u` or `var=p` puts the wave into u or p
  instead, `M=<Mach>` sets `eps = gamma M^2`, so that the one-step Fourier matrix of (rho, q, E) can be measured;
  `u0=<velocity>` sets the base velocity, default 1, e.g. `u0=0` for a stationary wave with a stagnation point at every
  face).
* All existing checks of `experiments/verify_prototype.py` keep passing; the existing doses with `s2 = 0` stay bit-identical
  (bit-exact host checks, and the stored `experiments/results/suite_1d.json` values for LW-FCT, EV-FCT, host+fix).
* New verify checks: `s2` constant (+0.5, -1.5) and `net` with random weights, on the periodic tests with the host fix:
  `viol_joint < 1e-14`, FCT bounds `< 1e-12`, conservation `< 1e-12`. Stability regression: the one-step Fourier
  matrix of the C++ (test `wave`, `var=rho|u|p`, `M=`) against the linear model, and its spectral radius at the
  product-set corners inside the validated domain of every configuration with one (<= 1 + 1e-9), outside it (> 1:
  the domain is needed); rptwoshocks at cfl 0.9 with the host fix (guard on: L1(rho) < 0.1, no pressure-floor clips,
  no face outside the domain; guard off: unstable); the refused configurations exit with status 2.

## 9. JAX twin (`learned/twin.py`)

* float64 (`jax_enable_x64`), CPU.
* Initial data identical to `main_ldo1d` for: sod, lax, toro3, toro4, toro5, toromod, dblrare, rptworare, rptwoshocks,
  rpcontact, smooth, contact, contact1e3, contact1e5, colliding, blast (default `T`, `cfl`, `eps`, BC, domain; blast on
  the mirrored domain with `2 N` cells), and wave (`k`, `amp`, `var`, `M`, `u0`; section 8).
* `step`: replicates `ldo1d::step` for the DK closure: advective flux with all doses of section 4 (EV not required),
  FCT on/off, `picard` iterations, the pressure system solved exactly (dense or banded direct solve; the C++ solves it
  by GMRES to its tolerance) for the correction to the current Picard iterate, `p + A^{-1} (b - A p)`, so that exactly
  uniform regions stay exactly uniform as with the C++ GMRES (the elimination of `A^{-1} b` leaves round-off noise
  there, which the FCT then limits), the upstream energy reassembly (`ce=0`) or the conservative update (`ce=1`), and every
  floor (`RHO_MIN`, `P_MIN`) where the C++ applies it. The state carries `rho, q, E, p` (`p` is the stored pressure
  used as the first Picard iterate, exactly as `State::p`).
* `run`: replicates `ldo1d::run` (acoustic CFL for the first `startup` steps, `dt = min(cfl dx / spd, T - t)`, the
  Mach guard of section 4.1, loop while `t < T - 1e-13`) and the `Stats` of section 6; refuses what section 4.1
  refuses (`Opts` validation; `cfl` outside (0, 1]); checks the network shapes (8 inputs, 2 outputs, consistent layers).
* Training rollout: `lax.scan` over a fixed maximum number of steps (static; a rollout stops there even if t < T:
  check `reached(t, consts)`, size it with `steps_needed()`, bucket problems by step count, since masked steps cost as
  much as active ones), steps with `t >= T` masked (identity, with the safe dummy `dt = min(cfl dx / max(|u| + c),
  the CFL rule)`: positive and finite also for a flow at rest, where `cfl dx / max(|u|, 1e-14)` gave dt ~ 1e11 and NaN
  gradients), `dt` under `stop_gradient`, `jax.checkpoint` per step (default on), truncated backpropagation
  (`tbptt=K`: `stop_gradient` on the carried state every K active steps); jit-able, vmap-able over initial states of
  the same `N` and BC; `make_rollout` caches the jitted function, converts its inputs to float64 jax arrays (no retrace
  for numpy inputs) and can shard the batch over host devices.
* Gradient defaults: `fct_grad='reg'` with `fct_grad_delta = 1e-6` (the Zalesak ratios differentiated with the inflow
  padded by 1e-6 times the local density bound; 1e-10 gave a biased gradient on FCT-active runs). `fct_grad='exact'`
  and `'frozen'` are diagnostics only (NaN/inf, or biased). For input-sensitive networks the full-horizon gradient
  explodes: train with `tbptt` (20..100) and global-norm clipping (`clip_by_global_norm`, log `global_norm`).
* The loss is discontinuous at round-off level (an operator property shared with the C++, section 10): where the
  anti-diffusive density flux is at round-off level, the Zalesak factor jumps between 0 and 1 and multiplies the O(1)
  momentum and energy parts (the review traced a jump of 0.38 L0 on dblrare at its symmetry plane; the golden test meets
  the same mechanism on rptwoshocks, where an FMA-contracted round-off difference flips alpha at the symmetry-plane face
  and changes q by 4% in one step). AD ignores the jumps; finite differences see them (on lax N = 200 a single step
  size of 1e-5 gave the wrong sign for one direction). Making the limiter continuous at round-off scale would change
  every FCT dose, including the stored LW-FCT/EV-FCT/host+fix results, so it is a round-2 change; until then down-weight
  symmetric stagnation problems (dblrare) in the loss or average them over a few cfl jitters.
* Accepted round-off-level differences to the C++: FMA contraction and fusion (1 ulp); XLA flushes subnormal results to
  zero where g++ keeps them (so the exact-zero tests of the FCT can differ at a subnormal); batched (vmap, sharded) and
  single runs agree only to round-off times the operator's sensitivity, not bit for bit.

## 10. Golden test, gradient check, benchmark (`learned/golden_test.py`)

* C++ runs use the host fix plus `gtol=1e-14 grestart=<N+8> gmaxit=100000` so that the pressure solves converge;
  rpcontact and contact1e5 use `gtol` 3e-10 and 2e-11, the smallest tolerances their GMRES attains (no smaller one
  converges: the relative residual cannot be evaluated more accurately, because of cancellation in `A p` where
  `sig_c h >> 1/(gamma-1)`).
* Final `rho, u, p`: max abs difference / max abs value per field; report every case. Target
  `<= max(1e-9, 10 spread)`; equal step counts only where the run is not chaotic (spread <= 1e-9): on chaotic runs a
  round-off difference can change the number of steps by one without any defect (rptwoshocks with a saturating random
  network: 808 vs 807 steps while every teacher-forced step agrees to 1.6e-14), and the final-state target carries little
  information there; the teacher forcing below is the precise check. The operator is discontinuous at round-off level (one FCT factor per face, computed from
  the density alone, multiplies all three components; the Zalesak branch is chosen by the sign of the density jump;
  inflows at round-off level give arbitrary ratios) and the smoothness features amplify round-off by up to
  `1/(1e-6 ref)`, so on many runs a round-off perturbation grows to 1e-7..1e-1 (the C++ itself moves that much under a
  1-ulp change of `cfl`), and 1e-9 is attainable only where the run is insensitive. The spread of a run is the
  largest final-state change of the C++ under `cfl` + 1 ulp, `cfl` + 2 ulp and a 10x looser `gtol` (the twin solves
  exactly, the C++ to `gtol`), and of the twin under `cfl` + 1 ulp.
* Teacher forcing (the precise check that both implement the same map): from the C++ state before every step
  (`trace=`), the twin's `dt` (with the Mach guard) and one twin step against the C++'s next state, per field relative
  to max |field|: `dt <= 1e-14`, `rho <= 1e-14`, `q, E, p <= max(1e-11, 1e3 gtol)` (the C++ solves to the relative
  residual `gtol`; measured: rho <= 7.8e-16; q, E, p <= 2.6e-13 at gtol 1e-14, up to 2.3e-12 on a startup=0 step, and
  16..250 gtol at the loose tolerances). A step that fails under jit is evaluated once more op by op (no FMA
  contraction, the C++ arithmetic) and counted as FMA-degenerate: at a face whose anti-diffusive density flux is at
  round-off level while its momentum and energy parts are O(1) (the symmetry plane of rptwoshocks with a network dose),
  an FMA-contracted round-off difference flips the FCT factor between 0 and 1 and changes q by 4% (op by op: 2e-16).
* Per-face dump of the last step (features, `a`, `s2`, `alpha`, `mu_eff`, `s2_eff`, `nu`), the twin's computed from the
  C++ state before that step: target `<= 1e-10`.
  - Exemption: `alpha`, `mu_eff` and `s2_eff` are not compared at a face whose C++ anti-diffusive flux is subnormal, nor
    at its two neighbours. g++ keeps such a flux and the FCT limits it, while XLA flushes it to zero and skips the face
    (section 9). The state is the same either way.
* Cases: every dose (host, lw, lxf, const a = -0.5 with s2 = 0.5, const a = 0.3 with s2 = -1.5, net with two random
  networks from `netio.init_random`) on sod; lw and net on toro3, rpcontact, contact1e5, dblrare, smooth (cfl 0.95 and
  0.4), colliding (N = 400) and blast; two constant networks at corners of the (a, s2) product set (a = -1 with
  s2 = s2_hi, a = +1 with s2 = s2_lo) on sod and smooth; lw and net on smooth at cfl 0.99; host, lw and net on
  rptwoshocks at cfl 0.9 (the Mach guard binds at every step) and lw on toro3 at cfl 0.9 (the guard's ramp); N = 200
  otherwise (blast: 400 cells). With the host fix no face may lie outside the validated domain in either
  implementation. The upstream path without the host fix (host and lw; picard 2 with the cap, upstream reassembly,
  GMRES from 0 without preconditioner) on sod, toro3, rpcontact, contact1e5, dblrare, smooth (cfl 0.95), colliding and
  blast, and net (s2 range [-2, 0]) on sod and smooth, with the same checks and a looser `gtol` where that GMRES needs
  one: rpcontact 1e-9 (it attains no `gtol <= 1e-10`), contact1e5 1e-10.
* Fourier test of the dispersion channel on both implementations: test `wave`, one step at `nu = cfl` (`startup=0`,
  `T = cfl dx`), dose const, FCT off: the amplification of mode k within `1e-12` of
  `G = 1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S]` (mu from `s_of_level`, s2 clamped as in section 4).
* One-step Fourier matrix of (rho, q, E) on both implementations against the linear model
  (`experiments/verify_prototype.py`, `coupled_matrix`): test `wave` with the wave in rho, u or p separately, M = 0.01,
  0.3, 1, 2, nu = 0.3 and 0.9, dose const with (a, s2) in {(-1, -3), (0, -1.5), (0.5, 0.1425), (1, 0.5)} (clamped),
  FCT off, for `picard=3` with `ce=1` and `ce=0` and `picard=2` (cap) with `ce=0`; central differences extrapolated to
  zero amplitude from 1e-6 and 1e-7: `max |G - G_model| / max(1, |G|) <= 1e-6` for M >= 0.1, `5e-5` at M = 0.01 (the
  round-off of the low-Mach pressure coupling limits the measurement to 1.4e-5 for every amplitude). The entropy-wave
  test above has u = 1, so q u = q and k u = k: it cannot detect errors in the momentum and energy components of B2.
* Gradient check: a scalar loss of the final density (`mean((rho - rho0)^2)`, sod and smooth, N = 50, 30 steps, dose net
  from `netio.init_lw`, `fct_grad_delta = 1e-10`, which is exact on these runs: the check of the AD machinery; the
  default pad 1e-6 changes them by up to 3e-2 relative, on the direction with the smallest derivative, and is reported), directional derivatives along 5 random parameter
  directions from `jax.jvp` vs central finite
  differences with the `dt` sequence frozen (`dt` is under `stop_gradient`, section 9), best of h = 1e-3 .. 1e-6; target
  relative error `<= 1e-5` (report outliers caused by FCT switching); the reverse mode (`grad . v`) equals `jvp` to 1e-10.
  These short runs cannot see the bias of the FCT derivative pad; so also: lax and toro3, N = 200, full T, `grad . v`
  along 20 random unit directions against central differences at frozen dt, taken as the median over the step sizes
  1e-3, 3e-4, ..., 1e-6 (the loss jumps at round-off-level FCT decisions, so a single step size is unreliable):
  `|AD - FD| / |FD| <= 0.25` and cosine `>= 0.99` with the default pad (measured 0.027 / 0.99991 on lax and 0.105 /
  0.99931 on toro3; the former pad 1e-10 gives 0.032 / 0.99987 and 2.35 / -0.733).
* Benchmark: jit compile time, forward and forward+backward wall time of the training rollout for N = 100 and 200,
  batch 1 and 8 (vmap), 200 steps.

## 11. Pressure positivity (round 2)

Source: Z. Chen, R. Demattè, W. Boscheri, S. Millmore, *A Structure- and Pressure-Positivity-Preserving
Semi-implicit IMEX Finite Volume Scheme for Ideal MHD ...*, arXiv:2608.15837, sections 3.4-3.5. The pressure floor is
built into the implicit pressure solve by a steep-slope modification of the internal-energy relation. The modified
system is solved by a semi-smooth Newton iteration. Nothing is clipped afterwards, and mass, momentum and energy stay
exactly conservative.

Round 2 adds one conservative step that is not in the paper: the floor relaxation (`prelax=1`, below). The paper's
method bounds the pressure but not the internal energy. Stress tests found near-vacuum runs that blow up and a LeBlanc
tube that loses accuracy; the relaxation removes both.

### Configuration

| C++ (`ldo1d::Params`) | twin (`Opts`) | `main_ldo1d` key | default | meaning |
|---|---|---|---|---|
| `positivity` | `positivity` | `pos=0\|1` | 0 | enable |
| `p_eps` | `p_eps` | `peps=` | 1e-7 | pressure floor p_eps |
| `pos_theta` | `pos_theta` | `ptheta=` | 0.9 | target floor theta p_eps (Corollary 1) |
| `pos_M0` | `pos_M0` | `pm0=` | 1e6 / (gamma - 1) | baseline steep slope M0 |
| `pos_newton` | `pos_newton` | `pnewton=` | 50 | max Newton iterations per solve |
| `pos_relax` | `pos_relax` | `prelax=0\|1` | 0 | floor relaxation (needs `pos=1`) |

Refused by `check_config` and `Opts.validate`, whether or not `pos=1`:
- `pos=1` with `ce=0`: the upstream reassembly is not conservative;
- `pos=1` with `closure=mk`: the MK terms make the off-diagonal entries of `T` sign-indefinite, so Theorem 1 does not
  hold (measured: min p = 0.984 theta p_eps with converged solves); the twin has no MK closure;
- `prelax=1` without `pos=1`;
- `p_eps` not finite or `<= 0`;
- `theta` outside (0, 1);
- `M0` not finite or `<= 1/(gamma - 1)`;
- `pnewton` not an integer `>= 1`; NaN is refused everywhere.

`main_ldo1d` exits with status 2 on an unknown key, and on a test key (`rL uL pL rR uR pR x0 bc`, or `k amp var M u0`)
given to another test.

Hosts:
- **round-2 host:** `ce=1 jacobi=1 warm=1 picard=3 pos=1 prelax=1`, i.e. `RS.FIX2` and twin `HOST_FIX2`;
- **paper's method alone:** `pos=1 prelax=0`;
- **round-1 host:** `RS.FIX` and `HOST_FIX`, unchanged, so that stored results remain reproducible.

### Modified internal-energy relation

With `V(p) = p / (gamma - 1)` and a slope `M > 1/(gamma - 1)`, the modified relation is
`V_mod(p) = V(p)` for `p >= p_eps` (physical branch) and `V_mod(p) = V(p_eps) + M (p - p_eps)` for `p < p_eps`
(floored branch). It is continuous and strictly increasing. On a branch it is affine,
`V_mod(p) = D_i p + c_i`, with:
- physical branch: `D_i = 1/(gamma - 1)`, `c_i = 0`;
- floored branch: `D_i = M`, `c_i = V(p_eps) - M p_eps`.

### Each Picard iteration (replaces the linear solve of section 9 / `ldo1d::step`)

`h`, `b`, `sig_c` and the matrix `A` are unchanged:
- `(A p)_i = d_i p_i + cp_i p_{Ext(i+2)} + cm_i p_{Ext(i-2)}`;
- `d_i = 1/(gamma-1) + sig_c (h_{i+1} + h_{i-1})`, `cp_i = -sig_c h_{i+1}`, `cm_i = -sig_c h_{i-1}`.

So `A = diag(1/(gamma-1)) + T`. `T` has zero row sums and non-positive off-diagonal entries, also with the clamped
transmissive indices, where coinciding indices add up. The modified system is `V_mod(p) + T p = b`:

1. **Slope (Corollary 1).** `M = max(M0, (V(p_eps) - b_min)_+ / ((1 - theta) p_eps))`, with `b_min = min_i b_i`.
2. **Start.** The start is the Picard iterate entering the solve, `p^0`. For the first iteration this is
   `max(S.p, P_MIN)`, the round-1 start. The starting floored set is `F^0 = {i : p^0_i < p_eps}`.
3. **Newton iteration**, `s = 0, 1, ...`. Solve the branch system
   `J_s p^{s+1} = b - c(F^s)`, with `J_s = A + diag((M - 1/(gamma-1)) 1[i in F^s])` and
   `c(F^s)_i = V(p_eps) - M p_eps` for `i in F^s`, 0 otherwise.
   - **C++.** GMRES with the warm start `p^s` and the Jacobi preconditioner `1 / diag(J_s)`, to `gtol` relative to
     `||b - c(F^s)||`. The floored rows hold entries of about `M p_eps` and dominate that norm, which has two effects:
     - the floored pressures are accurate to about `gtol p_eps`, so the Theorem 1 bound holds to the same relative
       accuracy;
     - the physical rows are solved to `gtol ||b - c||` rather than `gtol ||b||`, that is `||b - c|| / ||b||` times
       less accurately: 86 on LeBlanc, 4e4 with `p_eps = 1e-5`. With the default `p_eps` there is no measurable effect
       on the step: per-step errors 7.1e-11 against 7.8e-11.

     Scaling the floored rows by `1/M` would reverse the trade-off. It was tried: floored pressures then lose about
     `gtol ||b|| / p_eps` relative accuracy (Theorem 1 margin -2.7e-7 `p_eps` at `gtol = 1e-14`), so it is not used.
     A run with a large `p_eps` should use a tighter `gtol`.
   - **Twin.** `p^s + J_s^{-1} (b - c - J_s p^s)`, direct solve. The returned pressure is a separate final solve:
     - `p^0 + J_F^{-1} (b - c(F) - J_F p^0)`, with `F` the floored set of the last Newton iteration;
     - then one Jacobi refinement step `r_i / (J_F)_ii` on the rows of `F`, with `r = b - c(F) - J_F p`, under
       `stop_gradient`.

     The defect form loses about `eps |p^0_i|` absolutely, and a floored row multiplies that by `M`. Measured on the
     periodic rp: a margin of -1.3e-10 `p_eps` before the refinement, -2.6e-16 after.

   Then set `F^{s+1} = {i : p^{s+1}_i < p_eps}`. Stop when `F^{s+1} = F^s`: `p^{s+1}` then solves the modified
   system to the linear-solve accuracy (semi-smooth Newton for a piecewise-linear system; it terminates in finitely
   many steps, Brugnano and Casulli).

   Also stop when `max_i |p^{s+1}_i - p^s_i| <= 1e-13 max_i |p^{s+1}_i|` (`s >= 1`). A cell sitting at `p_eps`,
   where both branches agree, can otherwise flip with the linear-solve error. Stop after `pos_newton` iterations at
   the latest; that solve is counted as non-converged and the last iterate is used.
4. **No clip.** The round-1 `p = max(p, P_MIN)` after the solve is skipped. The solution satisfies
   `min_i p_i >= min(p_eps, p_eps + (b_min - V(p_eps)) / M) >= theta p_eps` (Theorem 1 and Corollary 1). The proof
   uses only zero row sums and non-positive off-diagonal entries of `T`, so it also holds with the transmissive
   boundary rows. This is up to the linear-solve error. At the default `gtol = 1e-10` that error reaches a few `1e-8`
   `p_eps` (stress tests: -2.7e-8 `p_eps`). The bound `pos_margin >= -1e-12 p_eps` of the tests is therefore checked
   with `gtol <= 1e-14`.
5. **Rest of the iteration, unchanged.** The momentum update `q = fq - hdtdx/eps (p_{i+1} - p_{i-1})`, then
   `h = max(gamma p / ((gamma-1) rho_new), 0)` for the next iteration.

**Bit-identity.** If every iterate stays `>= p_eps`, then `F^0` is empty, one Newton iteration is the round-1 solve
(same matrix, right-hand side, warm start and preconditioner), and the skipped clip was a no-op.

### Final pressure (conservative energy update, `ce=1`)

`E^{n+1} = fE - hdtdx (h_last q)_{i+1} + hdtdx (h_last q)_{i-1}` is unchanged. Nothing clips it afterwards; only the
conservative floor relaxation (`prelax=1`, below) changes it.
With `k_new = 0.5 eps q^2 inv_rho` and `pn = (gamma-1) (E^{n+1} - k_new)`, as in round 1:
- if `pn >= p_eps`: `p^{n+1} = pn` (round 1 bit for bit);
- otherwise: `p^{n+1} = p_eps + (e - V(p_eps)) / M_f` (the floored branch of `V_mod^{-1}`), where:
  - `e = E^{n+1} - k_new`;
  - `M_f = max(M_K, (V(p_eps) - e_min)_+ / ((1 - theta) p_eps))`;
  - `M_K` is the slope of the last Picard solve;
  - `e_min = min_i e_i`.

So `p^{n+1} >= theta p_eps` in every cell, and `(rho e)^{n+1} = V_mod(p^{n+1})` with slope `M_f`. On a floored cell
the stored internal energy `E - k` can be small or negative while the stored pressure is the positive surrogate
(paper, Remark 3). The equation-of-state relation is relaxed there only, and nothing is created: header slot 15
(p-floor clips) is 0 by construction.

**Why the final pressure comes from the modified relation and not from a further solve.** The paper assembles
`E = V_mod(p) + k` after a second pressure solve that is followed by no momentum update. The host fix instead updates
`E` in flux form with the final momentum (`ce=1`), whose coupled-step stability and Mach guard are validated
(section 4.1). Keeping that structure leaves every non-floored run bit-identical. The paper's two-stage arrangement
would be a different time integrator that needs its own stability domain.

### Floor relaxation (`prelax=1`; not in the paper)

**Why it is needed.** The modified relation bounds the pressure, not the internal energy `e = E - k`, which is
unbounded below on a floored cell. Kinetic energy that the discrete step creates without paying for it becomes an
internal-energy debt, and conservation charges that debt to the neighbours.

Stress tests used test `rp` with transmissive and periodic boundaries, N = 200 to 1600, cfl 0.1 to 1, and the doses
host, lw and lw with `s2 = 0.75`. With `pos=1 prelax=0` they found two failures:
- **Near vacuum.** Double rarefactions with `u = +-3..5` and periodic collisions and expansions with `u = +-2..10`, at
  cfl 0.1 with the LW doses.
  - 43 of 885 runs end in NaN or run away (3 with `pos=0`). The round-1 network r1 goes from 0 to 13 NaN in 54 runs.
  - The debt grows without bound: `e` reaches -1.9e6 at constant total energy before the NaN.
- **LeBlanc tube** (`rL=1 pL=0.04 rR=1e-3 pR=4e-11 x0=0.25 T=0.9`).
  - The first step accelerates the first light cell to `u ~ 76`; the exact solution never exceeds 0.57.
  - Round 1 clips there, which creates the energy; it then drives a precursor ahead of the shock.
  - `pos=1` instead charges the energy to the heavy gas, about 28 % of its internal energy, which weakens the
    rarefaction.
  - L1(rho) with the host dose at cfl 0.9: 4.2e-2, against 7.1e-3 for round 1.

**Algorithm.** It runs after the conservative energy update and before the final pressure:
- **State.** `rho = rho_new`, `q = q^{n+1}`, `E = E^{n+1}`, `k_i = 0.5 eps q_i^2 inv_rho_i` and `e_i = E_i - k_i`.
- **Triples.** A centre `i` relaxes the triple `c = (i-1, i, i+1)`:
  - periodic: mod N;
  - transmissive: cut to the existing cells, `(0, 1)` for `i = 0` and `(N-2, N-1)` for `i = N-1`.
- **Order.** Pass `p` takes the centres with `i = p (mod 3)`, for passes 0, 1 and 2.
  - With periodic boundaries and `N mod 3 != 0`, the centres whose triples wrap onto those of the first centres get
    passes of their own: for `N mod 3 = 1` centre `N-1` is pass 3; for `N mod 3 = 2` centres `N-2` and `N-1` are
    passes 3 and 4.
  - Periodic `N < 3` and transmissive `N = 1`: nothing.
  - The triples of one pass share no cell, so a pass does not depend on order; each pass uses the values the
    previous pass left.
- **Which centres.** A centre is relaxed when `e_i < 0` (current value) and `Krel > 0`, where `m = sum rho`,
  `Q = sum q`, `K = sum k` over `c` (summed in the order of `c`), and `Krel = K - 0.5 eps Q^2 / m`. `Krel` is the
  triple's kinetic energy relative to its mass-weighted mean velocity `ub = Q / m`.
- **How far.** Relaxing all velocities of the triple by the fraction `beta` toward `ub` releases `Krel beta (2 - beta)`.
  With `need = -e_i`, `beta = 1` if `need >= Krel`, else `beta = 1 - sqrt(1 - need / Krel)`, which releases exactly
  the debt.
- **Momentum.** `q_j' = q_j + beta (rho_j ub - q_j)` for every cell of `c` but the last; the last gets `Q` minus the
  others (accumulated in the order of `c`). Then `k_j' = 0.5 eps q_j'^2 inv_rho_j`.
- **Energy.** The released energy `R = sum (k_j - k_j')` (in the order of `c`) goes to the centre:
  `E_i' = E_i + (k_i' - k_i) + R`. The neighbours keep their internal energy: `E_j' = E_j + (k_j' - k_j)`.

The final pressure above then uses the relaxed `E` and `k`, including `e_min` and `M_f`.

**Properties.**
- **Conservation.** Mass is untouched. Each relaxed triple keeps its momentum exactly (`Q` minus the others) and its
  energy to round-off, so the step stays exactly conservative.
- **No heating beyond the debt.** The released energy is the debt, or the triple's whole relative kinetic energy if
  that is smaller. So the centre ends at `e_i = 0` (or still below), and no cell is heated by the relaxation.
- **Velocity.** Every velocity moves toward the triple's mass-weighted mean, which the heavier cells dominate. So the
  spurious velocity of a light cell is taken out rather than handed to a light neighbour. It is a partially inelastic
  collision of the three cells: a local, momentum-conserving dissipation, as small as the debt allows.
- **Energy of the neighbours.** A neighbour keeps its internal energy to round-off. Its kinetic energy can rise or
  fall, and its total energy follows.
- **Where it acts.** Only on cells with `e < 0`, which would otherwise be floored. A run in which no internal energy
  goes negative is the `prelax=0` run bit for bit: in the C++, and in every forward value of the twin (state, steps,
  Stats, rollout loss). The twin's reverse-mode gradients agree only to round-off (at most 4e-14 relative), because
  XLA compiles the backward pass differently.
- **Round-off sensitivity.** The triggers `e < 0` and `Krel > 0` are discontinuous at round-off level, like the FCT
  factor (section 9). Under jit, XLA may contract `E - k` into an FMA, so a decision can differ from the C++ where
  `|e| ~ ulp(k)`. Op by op the twin is `relax_floored` bit for bit (unit test: 240 random states, N = 1 to 202, both
  boundaries); under jit the values differ by at most 1 ulp. The golden test's op-by-op fallback covers decision flips.
- **Counters.** The relaxation can lift a cell above `V(p_eps)` before the final pressure. Such a cell is not counted
  in `pos_floored_final`, and if no solve floored either, the run shows no floored cell at all while it differs from
  `pos=0`. So a bit-identity test against `pos=0` must also require `pos_relax_cells = 0`.
- **Pressure bound.** Theorem 1 and Corollary 1 concern the solve and are unaffected; the final pressure stays
  `>= theta p_eps`.

**Why triples and the debt limit.** A first version relaxed each face that had a cell with `e < 0`, pairwise, all the
way to the pair's common velocity, and gave all the released energy to the cells with `e < 0`. A stress test on 3,294
runs found two problems with it:
- **Silent failures.** The pair could hand a light debt cell's spurious velocity to a light neighbour with `e >= 0`,
  which was never relaxed again. Full relaxation also released far more than the debt and overheated light cells,
  which then drove the next spurious acceleration. There were three silent failures (finite but wrong), for example
  periodic `u = +-10`, N = 400, cfl 0.9, lw: peak |u| 7.9e8, final debt -150 against a total energy of 50. Round 1 and
  `prelax=0` handled these three cases cleanly.
- **Cold expansions.** In a cold 123 problem (`rho = 1`, `p = 1e-6`, `u = -+0.5`) a round-off debt of -2e-8 fully
  relaxed the diverging centre pair, releasing 6.5e-3 per cell and heating the centre 2600-fold: L1(p) up to 1491
  times round 1.

The triple, debt-limited rule removes both. On the stress grid (11 problems, N = 200, 400, 800, cfl 0.1 to 0.9, doses
host, lw and lw `s2 = 0.75`; 495 runs per host):

| host | hard failures | runaways (peak |u| > 10 x exact) | runaways in cells with `rho >= 1e-3 rho0_min` | worst peak / exact |
|---|---|---|---|---|
| round 1 (`pos=0`) | 1 | 88 | 50 | 1e6 |
| paper's method alone (`prelax=0`) | 29 | 99 | 52 | 4e6 |
| pairwise full relaxation | 0 | 28 | 2 | 7.9e7 |
| triple, debt-limited (this rule) | 0 | 17 | 0 | 32.5 |

The geometric-mean L1 ratios against round 1 are the same for the triple and pairwise rules:
- **Density and pressure.** LeBlanc 0.51 (rho) and 0.43 (p), rptwoshocks 0.76 and 0.81, double rarefactions 0.96 to
  1.03, blast 1.00.
- **Velocity.** L1(u) of the double rarefactions is 1.09 to 1.14 with the triple rule, against 0.90 to 0.98 with the
  pairwise rule. It includes the vacuum cells.

On the cases that broke the pairwise rule the triple rule gives:
- **Periodic u = +-10, N = 400, cfl 0.9, lw.** Peak |u| 58 and debt -0.01, against 7.9e8 and -2.6e6.
- **Six-jump periodic collisions, u = +-5.** Peak |u| 16 and 55, energy conserved to 3e-15.
- **The cold 123 problem.** L1(p) 9.6e-8, the same as round 1 (7.9e-8) and `prelax=0` (9.5e-8).

**Also measured** with the triple rule:
- **Formerly failing near-vacuum cases.** Every near-vacuum configuration that failed with `prelax=0` completes.
  Periodic energy is conserved to 1e-14; round 1 changes it by +3 % to +14 %, and by +1e8 in one run.
- **LeBlanc.** L1(rho) is 4.3e-3 with the host dose at cfl 0.9 and 3.0e-3 with lw. For comparison: `prelax=0` gives
  4.2e-2 and 5.4e-2, round 1 gives 7.1e-3 and 1.2e-2. Round 1's precursor is gone.

### Pressure of a stored state

C++ `ldo1d::cell_pressure`, twin `pres_state`. With `pos=1`:
- if `(gamma-1) (E_i - 0.5 eps q_i^2 / max(rho_i, RHO_MIN)) >= p_eps`: `imex1d::pres(rho_i, q_i, E_i, eps)`;
- otherwise: the stored `S.p_i`.

Without `pos`, it is `imex1d::pres` as before. It replaces every round-1 use of `imex1d::pres` on the state:
- `run()`: the sound speed for dt, and the cell Mach number of the Mach guard;
- `advective_flux`: the cell Mach numbers and the feature pressure `pc`;
- the EV entropy.

So a floored cell is supersonic for the guard (`c ~ sqrt(gamma p_eps / (eps rho))`). The initial state is unchanged
(`S.p = imex1d::pres` of the initial data).

### Diagnostics

`Stats` and twin `info`, printed by `main_ldo1d` on a `positivity:` line (the header has no free slot):
- `pos_floored_solve`: cells with `p < p_eps` after each solve, summed over solves;
- `pos_floored_final`: cells on the floored branch of the final pressure, summed over steps;
- `pos_newton`: Newton iterations, summed;
- `pos_newton_max`: the largest per solve;
- `pos_nonconv`: solves that hit `pos_newton`;
- `pos_min_p`: smallest pressure of any solve or final pressure;
- `pos_margin`: the smallest Theorem 1 margin, `min_i p_i - min(p_eps, p_eps + (b_min - V(p_eps)) / M)` over solves;
- `pos_M_max`: the largest slope used, `M` of the solves and `M_f` of the final pressures;
- `pos_relax_cells`: relaxed centres (cells with `e < 0` whose triple was relaxed), summed over steps;
- `pos_relax_energy`: kinetic energy converted into internal energy by the relaxation, `sum R dx` over steps.

### Twin gradient

What is held fixed:
- the floored set: `stop_gradient` on the branch search, which runs in a `lax.while_loop`;
- the slopes `M` and `M_f`;
- the refinement step;
- the set of relaxed centres (the masks).

The pressure is the solution of that branch's linear system, differentiated through the linear solve. It is the
implicit derivative at fixed `M`, exact where `M = M0`; where Corollary 1 sets `M`, the `dM` term is dropped, which
changes the jvp by at most about 2e-7 relative. A floored cell's pressure depends on the data only at O(1/M). The
relaxation is differentiated as written, on its fixed set of centres; its `beta` (a square root) is guarded where it
is not used, so no NaN enters a gradient.

### Tests

**Golden test** (`learned/golden_test.py`, part 7).

Setup:
- N = 200 and each test's default T;
- the C++ runs with `gtol=1e-14 grestart=N+8 gmaxit=100000`;
- doses lw and net (`netio.init_random(seed=1)`) on each case, plus lw with `s2 = 0.75` on rptwoshocks at cfl 0.25;
- every case runs with the round-2 host `RS.FIX2` / `HOST_FIX2` (`prelax=1`), and the lw cases also with `prelax=0`.

Cases:
- rptwoshocks at cfl 0.25 and 0.1 (thousands of p-floor clips in round 1);
- dblrare;
- test `rp` with `uL = -3, uR = 3` (rho = 1, p = 0.4, near-vacuum);
- test `rp bc=periodic` with `uL = 2, uR = -2, p = 0.1` (a collision and an expansion in one periodic box);
- test `rp` with `uL = -3, uR = 3`, p = 0.4, at cfl 0.1 with lw and `s2 = 0.75`, which ends in NaN with `prelax=0`;
- the LeBlanc tube at cfl 0.9 with the host dose, N = 400 (C++ only).

What it checks:
- teacher-forced steps against the C++, with the section 10 tolerances, and in addition on cells with C++ next-state
  `p < p_eps`: `|p_twin - p_C++| <= 1e-10 p_eps`, identical floored sets, and per-step Newton, floored and relaxed
  counts summing to the C++ totals;
- 0 p-floor clips;
- `pos_min_p >= theta p_eps (1 - 1e-12)`;
- `pos_margin >= -1e-12 p_eps`;
- `pos_nonconv = 0`;
- on periodic runs, mass and energy conserved to 1e-13 relative, and momentum to 1e-13 relative to `sum |q| dx`;
- every golden case that floors and relaxes nothing (`pos_floored_solve = pos_floored_final = pos_relax_cells = 0`)
  is identical with `pos=0` and `pos=1`, in both implementations (C++ output file; twin state, step count and Stats);
- the rp cfl 0.1 case completes with max|u| <= 2 max|u_0| over the whole run (the final state alone would not catch a
  transient: round 1 reaches 66 at t = 0.014 but ends at 2.0);
- LeBlanc with `prelax=1` has `L1(rho) <= 6e-3` against the exact solution.

**Gradient check with floored cells.** Part 5 adds a `HOST_FIX2` case on an asymmetric flooring problem:
- `rp rL=1 uL=-2.8 pL=0.4 rR=0.8 uR=3.1 pR=0.3`, N = 50, full T, dose net `init_lw`;
- loss with rho, p and q;
- it asserts `pos_floored_solve > 0` and applies the section 10 targets (1e-5 against finite differences, and
  `grad . v = jvp` to 1e-10).

Mirror-symmetric flooring problems are unsuitable: their finite differences are dominated by round-off FCT jumps at
the symmetry plane, with and without positivity.

**New test `rp`** (`main_ldo1d`, twin). A Riemann problem on [0, 1] with keys:
- `rL uL pL rR uR pR` (default: Sod);
- `x0` (0.5), `T` (0.2), `bc=transmissive|periodic` (transmissive);
- with periodic boundaries the jump at `x0` is joined by a second one at x = 0;
- eps = 1, cfl 0.4 as the other Riemann tests.

## 12. Output mapping on the exact joint set (round 2)

Round 1 mapped the network outputs onto the product set `[nu^2, mu_hi] x [-3, s2_hi]`, `s2_hi = 3/4 (1 - nu^2)`,
through `tanh`. That has two consequences:
- **The corner is out of reach.** The corner `(nu^2, s2_hi)` was reached only asymptotically: R1 sat at
  `s2 = 0.99 s2_hi`, and R2 needed `z1 ~ 6`.
- **Larger dispersion coefficients are excluded.** The exact joint set admits larger dispersion coefficients. They
  cancel more of Lax-Wendroff's phase error, at the price of the least extra dissipation `mu_min(nu, s2) - nu^2`
  (`ROUND1.md`, "Linear headroom").

With constant doses on the frontier, `s2 = c (1 - nu^2)` with `mu = mu_min(nu, s2)`, the best `c` depends on the
problem and the resolution. The sweep below ran on the round-1 host, with `c` on the grid
{0.75, 0.85, 0.95, 1, 1.1, 1.25}, over the 17 suite cases other than CollidingPulses, Blast and the contacts at
p = 1e3 and 1e5:

| problem | best c | L1(rho) / S2MAX at that c |
|---|---|---|
| Lax, Toro3, Toro4 | 1.25 (the top of the grid) | 0.88-0.92 |
| contact | 0.95-1.0 | 0.91 |
| smooth, cfl 0.4, N = 100 / 200 / 400 | 0.85-0.95 | 0.78 / 0.83 / 0.92 |
| smooth, cfl 0.95 | 0.75 (the corner) | 1.00 |
| CollidingStreams, TwoRare | 0.75 (the corner) | 1.00 |

"Best c" is the best grid value. For Lax, Toro3 and Toro4 it lies at the top of the grid, so larger values (up to the
cap 1.45) are not ruled out. The best single constant on the grid, `c = 0.85`, gives 0.968 of S2MAX (geometric mean of
L1(rho)) on those 17 cases, and 0.968 on all 21 suite cases on the round-2 host (`evaluate.py`, LW+s2f0.85). A
per-face choice is what the network is for.

### Mapping

Key `map2=1`: C++ `Params::map2`, twin `Opts.map2`. The default is 0, the round-1 mapping. It applies to `dose=net`.

Refused (`check_config`, `Opts.validate`):
- `picard=2`;
- `closure=mk`;
- any dose other than `net`: map2 is the network's mapping, and the constant control on the exact set is `s2f`.

Per face, with `x0 = min(nu, 1)` (feature `x[0]`) and `n = 1 - x0^2`:

- **s2 range.**
  - `s2_lo = -3`, the corner `s2_c = 0.75 n`, and the cap `s2_cap = c_cap n` with `c_cap = 1.45` (`kS2CapFactor`).
  - The cap lies below the upper fold for every `x0`: `s2_max_1d(x0) / n` decreases from infinity at `x0 = 0` to
    1.5 at `x0 -> 1`. So the exact band is never empty, contains `mu = x0`, and stays away from the fold, where it
    collapses to a point and `mu_min` is not differentiable.
  - In floating point the fold test is ill-conditioned near `x0 = 1`, where `s2_max_1d(x0)` and the cap both vanish
    like `1 - x0`. `bands1::band_1d` declared the band empty below the cap for `x0` within 3.3e-15 of 1: 9 of the last
    2e6 doubles below 1 at `s2 = 1.45 n`, 3 at `1.4 n`. Such a face is the fastest face of a cfl = 1 run: on smooth at
    cfl 1 and N = 100, 16 to 28 of the 98 steps after startup (depending on the dose) have a face with
    `0 < 1 - x0 < 3.3e-15`. There `viol_joint` became infinite, the network dose gave NaN where `a <= 0` (and
    `mu = mu_upper` where `a > 0`), and `s2f` gave `mu = mu_upper`. So neither implementation evaluates the fold (next
    item).
- **s2.** The corner is interior and reached at `z1 = 0`, with an O(1) slope on both sides:
  - `z1 >= 0`: `s2 = clamp(s2_c + n z1, s2_lo, s2_cap)`;
  - `z1 < 0`: `s2 = clamp(s2_c + (s2_c - s2_lo) z1, s2_lo, s2_cap)`.
- **Level.** `a = clamp(z0, -1, 1)`, a hard clamp, so the frontier `a = -1` is reached exactly.
- **mu.** `[lo, hi] = ldo1d::band_capped(x0, s2)`; the twin's `bands_jax.band_capped` has the same closed forms and
  brackets, with its own edge solver:
  - closed forms in the Lax-Wendroff and Lax-Friedrichs ranges (as `band_1d`);
  - elsewhere, the edge of `{Psi <= 0}` bracketed by `[x0^2, x0]` (lower) and `[x0, 1]` (upper), which is never empty.
    The C++ finds it with `bands1::detail::convex_edge` (Newton, probing, bisection), the twin with 64 bisection steps
    and one Newton step;
  - in C++ it equals `band_1d` bit for bit wherever `1 - x0 >= 1e-14` and `x0 >= 1.2e-30` (no difference on 3.8e6
    sampled points with `x0 >= 1e-20` and on 6e5 with `x0` in [1e-30, 1e-20], where differences appear only below
    1.12e-30). Below that the two stop at different points above the edge, but no face of a run gets there
    (`x0 >= 1e-27 / dx`: `dt > 1e-13`, `smax >= 1e-14`). Closer to 1 the sampled differences stay below 2e-15;
  - the C++ and the twin agree to about 3e-15 (largest sampled differences: 2.9e-15 at `s2 = 1.45 (1 - x0^2)` with
    `1 - x0` ~ 1e-12 .. 1e-9, 2.4e-15 for `x0` within 1e-13 of 1). The edges are ill-conditioned near the cap, where
    both are within 1.7e-15 of 60-digit references.

  The mapping from the band:
  - `mu_lo = lo`, which equals `x0^2` for `s2 <= s2_c`;
  - `mu_top = min(mu_upper(P, nu), hi)`;
  - `mu_mid = clamp(x0, mu_lo, mu_top)`, the host level kept inside the band;
  - `a <= 0`: `mu = mu_lo + (a + 1)(mu_mid - mu_lo)`;
  - `a > 0`: `mu = mu_mid + a (mu_top - mu_mid)`;
  - and `s_eff = mu / lam`.

  For `s2 <= s2_c` this equals round 1's `s_of_level` in exact arithmetic (`mu_lo = nu^2`, `mu_mid = nu`,
  `mu_top = mu_upper`). It is not bit-identical, since `mu / lam` rounds differently.
- **Startup steps.** The host dose, as before (`a = 0`, `s2 = 0`, `s_eff = s_of_level(0) = smax`).
- **Initialisation.** `netio.init_lw` with output biases `(-1, 0)`: S2MAX up to the output weights. With zero output
  weights (`train.py --round 2`) it is S2MAX to round-off per step.
  - With converged pressure solves (`gtol = 1e-14`) the final states agree to 6e-14 on sod and smooth.
  - At the default `gtol`, a 1-ulp difference grows with the pressure-solve error on smooth (3e-12). Where an FCT
    decision at round-off flips, the difference becomes visible: dblrare 6.9e-3 (one flip at the symmetry plane,
    7.8e-15 with `fct=0`), rptworare 2e-6.

**Constant control.** Key `s2f=<c>`: C++ `Params::s2_frontier`, twin `Opts.s2_frontier`, NaN (off) by default. It
applies to the doses `host`, `lw`, `lxf` and `const`:
- `s2 = clamp(c n, s2_lo, s2_cap)`;
- `mu = clamp(lam s_of_level(a), mu_lo, mu_top)`: the dose's round-1 level, raised to the frontier where it lies below
  it.

For example, `dose=lw s2f=0.85` is the best single constant above, and `dose=lw s2f=0.75` is S2MAX to round-off per
step.

Refused:
- with `dose=net` or `dose=ev`;
- with `s2=` (`s2_const != 0`);
- non-finite values (NaN is `Params::s2_frontier`'s "off" value, so `main_ldo1d` refuses `s2f=nan` in its key
  parser);
- with `picard=2` or `closure=mk`.

### Why it stays admissible

`(mu, s2)` lies in the exact joint set `A(nu)` by construction. FCT and the low-order flux are unchanged:
- `s_low = max(s_eff, smax)`;
- the anti-diffusive part `ds Delta U - (1/6) s2 B2` is limited with one factor per face.

So the effective pair is a convex combination of `(lam s_low, 0)` and `(mu, s2)`. Both lie in `A(nu)`, and `A(nu)` is
convex (`bands/FIRST_ORDER.md`).

`viol_joint` keeps checking it, with `band_capped` in both implementations under the round-2 mapping:
`s2_eff = alpha s2` stays in the mapped range.

### Coupled-step stability and the Mach guard

The coupled step is linearly stable on the extended set inside the round-1 validated domain (`nu <= nu_limit(M)`).
This was checked with the model of `verify_prototype.coupled_matrix` (`picard=3`, `ce=1`):
- `nu` in {0.05 ... 0.99}, `M` in {1e-3 ... 20}, `phi` on 541 points;
- both band edges `mu_min` and `mu_max` at 10 values of `s2` from `s2_c` to `2 n`;
- result: max spectral radius - 1 <= 1.4e-13, against <= 1.4e-12 at the round-1 corner.

So the Mach guard is unchanged. `verify_prototype` adds the C++ one-step Fourier matrix at frontier points: spectral
radius `<= 1 + 1e-9` inside the domain.

### Twin

`learned/bands_jax.py`, `band_capped(x0, s2)`:
- **Bracketing.** On the mapped range `s2 <= 1.45 (1 - x0^2)`, `mu = x0` is admissible: checked on a grid of `x0` and
  `s2 / n` in [0.75, 1.45], where `x0` lies inside the band. So `x0` brackets both edges, `[x0^2, x0]` and `[x0, 1]`,
  and the fold is not needed.
- **Edges.** The closed forms apply in the Lax-Wendroff and Lax-Friedrichs ranges. Elsewhere 64 bisection steps run
  under `stop_gradient`, followed by one differentiable Newton step on `Psi`, which gives the exact implicit
  derivative.
- **Accuracy.** Values agree with the C++ `band_1d` to 6.7e-16 on the 5250 points of the band table in that range,
  and with `ldo1d::band_capped` to about 3e-15 on random samples (largest differences at the cap and for `x0` within
  1e-13 of 1, where the band is that narrow). Against a 40-digit
  reference, the derivatives of the edge solver are accurate to 1.3e-10 (`s2`) and 1.6e-11 (`x0`); float64 central
  differences resolve only 1.3e-7 and 1.3e-6 near `x0 = 1`.
- **Gradients.** They are finite also on the masked branches where the closed form applies. `psi` takes its
  discriminant's square root with a NaN-free derivative.

`mu_min_1d`, `mu_max_1d` and `s2_max_1d` (with the fold) remain for general use.

**Gradient of the clamps (`Opts.clamp_grad`, round 3; training only, no C++ key).**
- **Values.** Both settings compute the same clamps with the same operations, so every value is bit for bit the same
  as the C++.
- **`exact` (default).** The clamp's own derivative: zero for a clamped value.
- **The problem with `exact`.** The level starts on the frontier (`z0 = -1`). Faces that would like less dissipation
  push it below -1, where its derivative vanishes, and through the shared weights they pull the other faces down too.
  So after a few iterations of round 2 the level channel was dead on 92-100 % of the faces (raw `z0` well below -1),
  and faces where more dissipation would help could no longer raise it.
- **`pass`** (`twin.clamp_pass`, a `jax.custom_vjp`). The reverse-mode derivative passes the cotangent `g` to the
  clamped value only when a gradient-descent step would move it back inside:
  - below the lower bound, `min(g, 0)`;
  - above the upper bound, `max(g, 0)`;
  - the active bound receives `g` (the cap `1.45 (1 - x0^2)` depends on `x0`).

  It is applied to the level clamp `[-1, 1]` and to the s2 clamp `[-3, 1.45 (1 - x0^2)]`.
- **Scope.** `pass` has no forward-mode rule, so the golden gradient checks (JVP) use `exact`. It needs `dose='net'`
  with `map2=True`.

### Tests

- **Golden test (part 8).** `map2=1` with a random network (`init_random(seed=1)`), and `init_lw` biases `(-1, 0)` with
  zero output weights (S2MAX):
  - teacher forcing against the C++, for the round-1 cases and the positivity cases;
  - the gradient check of part 5 with `map2=1`:
    - on the asymmetric rp of section 11, with output biases (-0.9, 0.3): 29 floored solve cells, 8 relaxed cells, s2
      beyond the corner everywhere. The part-5 network clamps `a` at -1 under map2 and floors only 2 cells.
    - on sod with biases (-0.5, 0.3);
  - `s2f` = 0.85 and 1.45 with `dose=lw` on sod, lax, toro3 and smooth (cfl 0.4 and 1); `s2f=0.75` and S2MAX on
    every part-8 test (the corner network and `s2f=0.75` must reproduce S2MAX);
  - smooth at cfl = 1 with every dose of the part (the fastest face has `x0` within a few 1e-15 of 1).
- **verify_prototype (check 9):**
  - `viol_joint <= 1e-14`, on the suite cases and smooth at cfl = 1 (with `band_1d`, random network 2 gave NaN there
    and `s2f = 1.25, 1.45` and 3 gave `viol_joint = inf`);
  - FCT bounds;
  - S2MAX reproduced by the corner network and by `s2f=0.75`, to 1e-12 on sod and smooth with converged pressure
    solves (other cases reported);
  - the C++ Fourier matrix at frontier points (`dose=lw s2f=c`, `c` in {1, 1.45}) inside the validated domain;
  - the refusals.

## 13. FCT bounds at smooth extrema (round 3)

The Zalesak FCT of section 5 keeps the limited density of cell `i` inside

    rho_i^max = max of rho^n and rho^L over {i-1, i, i+1},   rho_i^min = max(RHO_MIN, min of the same).

A smooth maximum moving across the grid raises the largest cell average: a parabola with second difference `d`
(`d = rho_{i-1} - 2 rho_i + rho_{i+1}` of its cell averages), translated by `nu` cells in one step, raises it by
`(|d| / 2) nu (1 - nu)` when it starts on a cell face (up to `|d| / 8`). The plain bounds forbid that, so FCT clips
smooth extrema, step after step (terracing). On the smooth suite case at cfl 0.4 this costs S2MAX 9-20 % of its L1
error (N = 100-400; FCT off: 0.909, 0.842, 0.796 of FCT on), concentrated at the maxima; at cfl 0.95 nothing. On a
single-mode entropy wave of amplitude 1e-3 at eps = 1 it costs nothing measurable, but at M = 0.05 and amplitude 0.3
the relaxation below reduces S2MAX's error by 4-8 % at cfl 0.5 and by 26-33 % at cfl 0.9 (N = 50-200;
`learned/ROUND3.md`, section 7.1).

### Relaxed bounds (`fctrelax=<kappa>`, `Params::fct_relax`; `fctratio=<sigma>`, `Params::fct_relax_ratio`)

Off by default (`kappa = 0`): then nothing below is evaluated and every result is unchanged bit for bit. With
`kappa > 0`, per step, from `rho^n` (the stored density, not floored; the boundary extension `Ext` of the host for
every index below):

    d_i = rho_{i-1} - 2 rho_i + rho_{i+1}                                  (evaluated left to right)
    c_i = min(d_{i-1}, d_i, d_{i+1})  if all three > 0
          max(d_{i-1}, d_i, d_{i+1})  if all three < 0                     (minmod: the curvature has one sign over
          0                           otherwise                            the five cells i-2..i+2)
    c_i = 0  if |c_i| < sigma max(|d_{i-1}|, |d_i|, |d_{i+1}|)             (smooth curvature only; default sigma = 1/2)
    c_i = 0  if the boundary is transmissive and i < 2 or i > N - 3        (the stencil i-2..i+2 inside the domain)
    max_j = rho_j >= rho_{j-1} and rho_j >= rho_{j+1},   min_j = rho_j <= rho_{j-1} and rho_j <= rho_{j+1}
    rho_i^max = rho_i^max - kappa c_i   if c_i < 0 and (max_{i-1} or max_i or max_{i+1})
    rho_i^min = rho_i^min - kappa c_i   if c_i > 0 and (min_{i-1} or min_i or min_{i+1})     (before the RHO_MIN floor)

and the FCT of section 5 runs with these bounds (the ratios `Q^+- / P^+-`, the factor per face, the bound check
`fct_viol` of header slot 16).

- **Why the conditions.** Without the ratio test (sigma = 0), the relaxation acted on the dispersive wiggles behind
  shocks: their curvature has one sign over three cells, and a relaxation proportional to it lets them grow step by
  step. On the 10 Riemann problems of the suite (N = 400) with LW-FCT, S2MAX, the control `s2f=0.85` and r3, and
  kappa in {1/8, 1/4, 1/2, 1}, 124 of the 160 combinations got worse:
  - Lax 12-41 %, Toro5 17-77 %;
  - RP0 1.5-2.0 times, and 55-187 times in three combinations;
  - Toro3 with LW-FCT at kappa = 1/8 did not reach T: its time step collapsed.
  The ratio test is a smooth-extremum test like MOOD's `u2` detection (Diot, Clain and Loubere 2012): curvatures of
  one sign and of comparable size (sigma = 1/2 is this operator's choice).
  - For the cell averages of a cosine with `m` cells per wavelength, the test passes at the cell of the maximum for
    `m >= 6` when the maximum sits at the cell's centre (ratio `cos(2 pi / m)`), and for `m >= 9` wherever it sits (on
    a face: 0.53 at `m = 9`, 0.41 at `m = 8`). It fails for `m <= 5`, the 2-5-cell wiggles.
  - When the maximum crosses a face, the cell that has to rise is often the neighbour, whose ratio is lower. Translated
    exactly by `nu` (100 phases x 49 values of `nu`), every rise above the plain bound is covered for `m >= 12`. At
    `m = 11, 10, 9` respectively 5 %, 19 % and 42 % of them are not, with shortfalls of at most 0.013, 0.05 and 0.11
    `|d|`.
  - On Lax and Toro3 (LW-FCT, N = 400) the cells that meet the other conditions have median ratios 0.20 and 0.11 on the
    plain runs, and 2 % of them reach 0.75. On Lax without the ratio test the median is 0.30 and 5-7 % reach 0.75.
- **Only next to an extremum.** In monotone regions the plain bounds do not bind; the extremum condition keeps the
  relaxation away from the feet and tops of smeared jumps, where the curvature has one sign over a few cells.
- **Not at a transmissive boundary.** The clamped extension repeats the boundary value, so a monotone profile looks
  like an extremum at the boundary cell and `d_0 = rho_1 - rho_0` is a first difference. Without the last condition
  the relaxation acted there (RP0 with S2MAX: final density changed by up to 4.6e-5 absolute, 5e-8 relative; found
  in review).
- **The amount.** `kappa |c|` with `kappa >= 1/8` covers the exact translation of a parabola for every `nu`
  (`|c| = |d|` for a parabola). Nothing else bounds the excess; there is no relative cap.

### What it changes

- The limited density respects the relaxed bounds (`fct_viol` to round-off); positivity is unchanged
  (`rho^min >= RHO_MIN`).
- Conservation, the face factors `alpha_f in [0, 1]` and the effective pair `(mu_eff, s2_eff)` inside the joint set
  (section 5) are unchanged: the relaxation changes only how far `alpha_f` may go toward 1.
- The density may now exceed the plain local bounds by up to `kappa |c|` per step at a smooth extremum (reported).

### Diagnostics (C++ only; `Stats::relax_cells`, `Stats::relax_excess`)

With `kappa > 0` `main_ldo1d` prints `fct relaxation: kappa=.. relax_cells=.. relax_excess=..`: the cells whose bound
was relaxed, summed over steps, and the largest excess of the limited density over the plain bounds, relative to
`max(1, |rho^max|)`, over all cells and steps. `relax_cells` counts every relaxed bound, whether or not it binds: also
in the startup steps (no anti-diffusive flux), at round-off-level curvature, and a lower bound floored back to
`RHO_MIN`.

### Twin

`Opts.fct_relax` and `Opts.fct_relax_ratio` (`parse_keys`: `fctrelax=`, `fctratio=`), the same operations in the same
order (`mx - kappa c`, `mn - kappa c`). The conditions are discrete (no gradient); the relaxed bound enters the Zalesak
ratios, so with `fct_grad = 'reg'` the pad `fct_grad_delta * mx` uses the relaxed `mx`.

### Refused

`kappa` negative or not finite; `kappa > 0` with `fct=0`; `sigma` outside [0, 1]; a malformed number (exit status 2 in
`main_ldo1d`, `ValueError` in the twin).

### Tests

- **Golden test (part 9).** `fctrelax=0.25` (sigma 1/2) with LW-FCT, S2MAX and the random network `net1` under map2,
  round-2 host, N = 200: smooth at cfl 0.4 and 0.95, sod, lax, toro3 and the periodic rp of part 7.
  - Teacher forcing against the C++ as in part 2.
  - On smooth flow with LW-FCT and S2MAX the relaxation must change the final density (by more than 1e-6).
  - With `kappa = 1e-300` cells are selected but no bound moves, so the output file must be the plain run's bit for bit.
  - Part 5 has a gradient problem with the relaxation (smooth at cfl 0.4, map2).
- **verify_prototype (check 10).** On the suite cases of check 9, smooth N = 200, colliding and blast, with LW-FCT,
  S2MAX and a random map2 network:
  - the relaxed FCT bounds, the band, the joint set, the domain, finite states, conservation on the periodic tests;
  - on smooth at cfl 0.4 a changed result (LW-FCT and S2MAX) and S2MAX's gain (L1 at most 0.95 of the plain run's);
  - `fctrelax=0` and `kappa = 1e-300` writing the plain run's output file;
  - the refusals.
