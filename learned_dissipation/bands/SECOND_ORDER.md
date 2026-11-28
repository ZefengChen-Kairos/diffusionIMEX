# Second-order (MUSCL) IMEX host: admissible sets for the learned dissipation operator

Deliverables (all in `learned_dissipation/bands/`):

| file | content |
|---|---|
| `second_order.py` | Explicit-subsystem analysis: symbols, convexity proof, exact regions, explicit box with exact certification, s2 study, brute force, figures. Run time about 5 min. |
| `coupled_second_order.py` | Linearised coupled IMEX step for both tableaux: validation, host map, check of the explicit box, coupled-safe box, stagnation limit. Writes the header. Run time about 25 min on 4 cores; run `second_order.py` first. |
| `tables/second_order_regions.json` | Exact regions (s2 = 0) at `nu = 0, 0.01, ..., 1`: band edges, binding wavenumbers, boundary polygons, brute-force results. |
| `tables/second_order_box_explicit.json` | Explicit inner box per node, with certification flags. |
| `tables/second_order_box_coupled.json` | Coupled-safe inner box per node, with verification records. |
| `tables/second_order_s2.json` | Bands versus s2; maximum admissible s2 at the box corners. |
| `tables/second_order_coupled.json` | Model validation, host map over `(nu, M)`, every exception of the explicit box in the coupled step, coupled versus explicit edges, stagnation limit. |
| `tables/second_order_lookup_checks.json` | Python reference lookups used by the C++ test. |
| `bands_second_order.hpp` | Header-only C++17 lookup (generated); see section 7. |
| `tests/test_bands_second_order.cpp` | C++ test of the header against the tables, plus an independent C++ brute force. |
| `figures/second_order_regions.png`, `second_order_box_explicit.png`, `second_order_coupled.png` | Figures. |

Run from the repository root:

    python learned_dissipation/bands/second_order.py
    python learned_dissipation/bands/coupled_second_order.py
    g++ -std=c++17 -O2 -Wall -Wextra learned_dissipation/bands/tests/test_bands_second_order.cpp -o /tmp/t2 && /tmp/t2 learned_dissipation/bands

## 0. Results in brief

1. **The explicit stability regions are convex.** `K = {|P(z)| <= 1}` is convex for both explicit polynomials, SSP2(3,3,2) and LSDIRK2 (proof in section 2). It follows that:
   - for every `nu` and `s2`, the exact admissible set in `(m_h, mu_l)` is convex, whether for centred slopes, zero slopes, or their intersection; it is therefore star-shaped about the host `(1, 0)`, which it contains for all `nu <= 1` (SSP2(3,3,2)) and all `nu < 1` (LSDIRK2);
   - a box is admissible iff its four corners are;
   - the requested conservative interpolation in `nu` (max of the lower bounds, min of the upper bounds) is provably safe.
2. **Exact band at `mu_l = 0`.** It is `[m_lo(nu), r/(2nu)]`, with `r = 2 + 16^(1/3) = 4.5198` (SSP2(3,3,2)) or `r = 2` (LSDIRK2).
   - The upper bound comes from `phi = pi`.
   - The lower bound binds at finite wavenumber (`phi ≈ 1.0–1.23`), not at long waves. As `nu -> 0` it is `(1024/729)` times the long-wave estimates `nu^3/3` and `nu^3`.
   - The zero-slope set is the interval `mt_lo(nu) <= nu m_h + mu_l <= r/2`. It never binds for `m_h >= 0`.
   - Stagnation (`nu -> 0`): admissible iff `0 <= mu_l <= r/2`.
3. **The dispersion channel only enlarges the region.** `s2 in [0, 6]` (in particular `[0, 1]`) cannot destabilise anything admissible at `s2 = 0` (proved). The second-order host shrinks `|Im z|`, whereas the first-order host with `c1 = -1/6` grows it.
4. **Explicit inner box `[m_lo, m_hi] x [0, mu_hi]`.** It is tabulated at `nu = 0:0.01:1`, with the corners certified in exact rational arithmetic.
   - Valid for SSP2(3,3,2) up to `nu = 1` and for LSDIRK2 up to `nu = 0.99`.
   - The host is inside at every valid node.
   - It is proven for the explicit subsystem, for both slopes and every `s2 in [0, 1]`.
5. **The coupled IMEX step does not preserve the explicit region.** This uses the linearised semi-implicit double-tableau step with implicit pressure stages (Picard converged), validated against the original C++ host code. The exceptions, all real, are listed in section 6:
   - **(E1) SSP2(3,3,2) at `M <~ 0.1`:** near-odd-even modes (`pi - phi` between 1.35 and 6.1 times `M/nu`) cap the total dissipation at about `0.88 r/2`.
   - **(E2) Both tableaux at `M ≈ 0.3–1`:** the lower `m_h` edge rises, by up to 31% (SSP2(3,3,2)) and up to 2.25x (LSDIRK2).
   - **(E3) The LSDIRK2 host:** unstable with centred slopes for `nu > 0.757` (onset near `M ≈ 0.46`; at `nu >= 0.80` for `M ≈ 0.35–1`). The threshold was corrected by the independent review; the 0.05-step host map in section 6.2 first shows it at 0.80.
   - **(E4) Stagnation:** the explicit SSP2(3,3,2) box is unstable at `nu -> 0`.

   A **coupled-safe box** is therefore also tabulated. It is a subset of the explicit box, numerically verified for `M in [1e-6, 1]`, `s2 in [0, 1]` and both slopes. It is valid for SSP2(3,3,2) up to `nu = 1` (host always inside) and for LSDIRK2 up to `nu = 0.77` (host excluded at 0.75–0.77).

| proved (exact) | numerically verified |
|---|---|
| symbols from the flux formulas; `P(z)` from the tableaux (sympy) | band edges as numbers (sup/inf over `phi` to about 1e-10) |
| convexity of `K` for both tableaux | coupled-step results (grids in `M` and `phi`; not proved) |
| convexity of all explicit admissible sets; strip structure | the coupled box and its interpolation |
| interpolation in `nu` is conservative (joint convexity in `(nu, nu m_h, mu_l, nu s2)`) | upper bound `r/(2nu)` attained at `phi = pi` (necessary: proved; that no other `phi` binds: verified) |
| `R(nu, s2)` contains `R(nu, 0)` for `s2 in [0, 6]` | small-`nu` asymptotes (derived to leading order, checked against the exact numbers) |
| every explicit node box: 4 corners x 2 slopes x `s2 in {0, 1}`, exact rational Sturm test on the stored doubles | |

## 1. Setting and conventions

Scalar frozen-coefficient analysis, `f = a q`, `a > 0`, `nu = a dt/dx`, `phi = k dx`, `S = sin^2(phi/2)`, `s = sin(phi)`.

Face flux of the second-order (MUSCL) host with the three LDO channels:

    F = 1/2 (f(q^L) + f(q^R)) - 1/2 (dx/dt) [ nu m_h (q^R - q^L) + mu_l (q_{i+1} - q_i) ] + (1/12) s2 B2,
    B2 = 1/2 (f_{i+2} - f_{i+1} - f_i + f_{i-1}).

The host (MUSCL-Rusanov, `imex2.hpp`) is `m_h = 1, mu_l = 0, s2 = 0`. The MEC paper's `sigma_1` is `1 - m_h`.

Fourier symbol times `dt`. Section A of `second_order.py` derives it symbolically from the flux (residual 0); this also confirms the `s2` term obtained from `B2` with `c2 = +1/12`.

| slope | `z(phi)` |
|---|---|
| centred `1/2 (q_{i+1} - q_{i-1})` | `-i nu s (1 + S) - 2 nu m_h S^2 - 2 mu_l S + i (nu/3) s2 s S` |
| zero (limiter at extrema/shocks) | `-i nu s - 2 (nu m_h + mu_l) S + i (nu/3) s2 s S` |

For zero slopes only `mu_tot = nu m_h + mu_l` matters. Each channel moves only one part of `z`: `m_h` and `mu_l` move `Re z`, and `s2` moves `Im z`.

Explicit stability polynomials, recomputed from the tableaux as `1 + z b^T (I - z A~)^{-1} 1`:

| tableau | `P(z)` | factorised form | real-axis extent `r` |
|---|---|---|---|
| SSP2(3,3,2) (MEC host, multiphase `RKs=3`) | `1 + z + z^2/2 + z^3/12` | `1/3 + (2/3)(1 + z/2)^3` | `2 + 16^(1/3) = 4.519842` |
| LSDIRK2 (multiphase default `RKs=2`) | `1 + z + z^2/2` | `(1 + (1+z)^2)/2` | `2` |

The fully discrete explicit scheme is stable iff `|P(z(phi))| <= 1` for all `phi` in `[0, pi]`.

## 2. Structure: convexity (proved)

**Lemma (K is convex).** `K = {z : |P(z)| <= 1}` is convex for both tableaux.

*Proof.* Write `g = log P`. The boundary `Re g = 0` has signed curvature `kappa = -|g'| Re(g''/g'^2)`, with `K` on its left. Moreover `g''/g'^2 = P P''/P'^2 - 1`.

- **SSP2(3,3,2):** `P P''/P'^2 = 2/3 + 1/(3 w^3)` with `w = 1 + z/2`. On `|P| = 1` we have `w^3 = (-1 + 3 e^{it})/2`, so `1 - Re(P P''/P'^2) = 2(1 - cos t)/(5 - 3 cos t) >= 0`.
- **LSDIRK2:** `P P''/P'^2 = 1/2 + 1/(2(1+z)^2)`. On `|P| = 1` we have `(1+z)^2 = -1 + 2 e^{it}`, so `1 - Re(...) = 3(1 - cos t)/(5 - 4 cos t) >= 0`.

These identities are checked by sympy in section A. Hence `kappa >= 0` everywhere. The only critical points (`z = -2` with `P = 1/3`; `z = -1` with `P = 1/2`) lie inside `K`, so the boundary is smooth. `K` is the preimage of a disc containing 0 under `w -> w^3` (resp. `w -> w^2`), hence star-shaped about `w = 0` and simply connected. A simply connected region with a smooth boundary of non-negative curvature is convex. A Monte-Carlo midpoint test agrees; the control case, the classical RK3 polynomial `1 + z + z^2/2 + z^3/6`, is correctly flagged as non-convex. ∎

**Consequences.**

1. *Strips.* For fixed `phi` the channels move `z` horizontally. Stability is therefore `X_lo(Y) <= Re z <= X_hi(Y)`, where `[X_lo, X_hi]` is the horizontal section of `K` at `Y = Im z(phi)`. In the channel variables each such condition is a strip:

       centred:  L(S) <= nu S m_h + mu_l <= U(S),   L = -X_hi(Y)/(2S),  U = -X_lo(Y)/(2S),  Y = -nu s (1 + (1 - s2/3) S)
       zero:     L0(S) <= nu m_h + mu_l <= U0(S),   Y = -nu s (1 - (s2/3) S)

   Every exact admissible set (centred, zero, intersection) is an intersection of strips, hence **convex**. Being convex, it is star-shaped about each of its points, in particular about the host whenever it contains the host.
2. *Joint convexity in `nu`.* `z` is linear in `(nu, p = nu m_h, mu_l, q = nu s2)`. The set of stable `(nu, p, mu_l, q)` is therefore convex. A fixed channel point that is admissible at `nu_k` and at `nu_{k+1}` is admissible on all of `[nu_k, nu_{k+1}]`, because `(nu, nu m_h, mu_l, nu s2)` moves along a segment. This proves the requested interpolation. On `[nu_k, nu_{k+1}]` the box `[max m_lo, min m_hi] x [0, min mu_hi]` lies in both node boxes, so its corners are admissible at both ends and hence everywhere in between.
   - *Remark:* linear interpolation of `(nu m_lo, nu m_hi, mu_hi)` is also provably safe, by the same argument. It is continuous in `nu`, but it is not what the header implements.
3. *Dispersion channel* (section 5): `s2` only rescales `Im z` by `|t| <= 1`.
4. *Vertices suffice.* A box (or any polygon) is admissible iff its vertices are. Any convex combination of an admissible point with the host is admissible too, e.g. a positivity cap `theta` that scales the correction.

## 3. Exact admissible sets for s2 = 0

**How the boundaries are computed.** `L, U, L0, U0` come from the horizontal sections of `K`:
- **LSDIRK2:** closed form, `X_hi = -Y^4/((sqrt(1+Y^2)+1)^2 (1 + sqrt(2 sqrt(1+Y^2) - 1 - Y^2)))` and `X_lo = -1 - sqrt(...)`.
- **SSP2(3,3,2):** bisection plus a Newton polish on `h(X;Y) = sum_k a_k(Y) X^k`, whose coefficients are exact (`a_0 = Y^4/12 + Y^6/144`). This gives full relative accuracy of `X_hi ~ -Y^4/24`.

The suprema and infima over `phi` use 40401 points (geometric down to `phi = 1e-7`) with parabolic refinement. All 101 nodes are written to `tables/second_order_regions.json`, including boundary polygons in `mu_l`.

**Band of `m_h` at `mu_l = 0`.** `phi*` is the binding wavenumber of the lower edge. The upper edge is `r/(2 nu)`, attained at `phi = pi`.

| nu | SSP2(3,3,2) lower (`phi*`) | `nu^3/3` | upper | LSDIRK2 lower (`phi*`) | `nu^3` | upper |
|---|---|---|---|---|---|---|
| 0.05 | 5.84892e-05 (1.230) | 4.167e-05 | 45.198 | 1.75238e-04 (1.229) | 1.25e-04 | 20 |
| 0.1 | 4.66995e-04 (1.228) | 3.333e-04 | 22.599 | 1.39375e-03 (1.224) | 1.0e-03 | 10 |
| 0.2 | 3.70719e-03 (1.221) | 2.667e-03 | 11.300 | 1.09048e-02 (1.202) | 8.0e-03 | 5 |
| 0.3 | 1.23570e-02 (1.209) | 9.0e-03 | 7.5331 | 3.55854e-02 (1.168) | 2.7e-02 | 3.3333 |
| 0.4 | 2.88096e-02 (1.193) | 2.133e-02 | 5.6498 | 8.09408e-02 (1.124) | 6.4e-02 | 2.5 |
| 0.5 | 5.51583e-02 (1.173) | 4.167e-02 | 4.5198 | 0.151102 (1.071) | 0.125 | 2 |
| 0.6 | 9.31937e-02 (1.150) | 7.2e-02 | 3.7665 | 0.249335 (1.010) | 0.216 | 1.6667 |
| 0.7 | 0.144443 (1.125) | 0.1143 | 3.2285 | 0.378583 (0.938) | 0.343 | 1.4286 |
| 0.8 | 0.210230 (1.098) | 0.1707 | 2.8249 | 0.542038 (0.847) | 0.512 | 1.25 |
| 0.9 | 0.291746 (1.070) | 0.243 | 2.5110 | 0.744352 (0.699) | 0.729 | 1.1111 |
| 0.95 | 0.338752 (1.056) | 0.2858 | 2.3789 | 0.863271 (0.551) | 0.8574 | 1.0526 |
| 1.0 | 0.390107 (1.043) | 0.3333 | 2.2599 | 1 (`phi* -> 0`) | 1 | 1 |

At `nu = 0.4` this reproduces the established `[0.0288, 5.65]` (SSP2(3,3,2)) and `[0.0809, 2.5]` (LSDIRK2).

**Small-`nu` asymptote of the lower edge** (derived; agrees with the table to 0.1% at `nu = 0.05`). To leading order, stability requires `2 Re z + c (Im z)^4 <= 0`, with `c = 1/12` for SSP2(3,3,2) (`|P(iy)|^2 = 1 + y^4/12 + y^6/144`) and `c = 1/4` for LSDIRK2. With `Im z = -nu s (1+S)` this gives `m_h >= 4 c nu^3 (1-S)^2 (1+S)^4`. The right-hand side is maximal at `S = 1/3` (`phi = 1.2310`, about 5.1 points per wavelength), where `(1-S)^2 (1+S)^4 = 1024/729`. Hence

    m_lo = (1024/729) nu^3/3 (1 + O(nu))   (SSP2(3,3,2)),        m_lo = (1024/729) nu^3 (1 + O(nu))   (LSDIRK2).

The long-wave conditions (`phi^4` coefficients `-nu(3 m_h - nu^3)/12` and `-nu(m_h - nu^3)/4`, recomputed in section A) are too permissive by the factor 1.405 at small `nu`. The binding wavenumber moves to `phi -> 0` only for LSDIRK2 at `nu = 1`.

**Zero slopes.** The admissible set is exactly `mt_lo(nu) <= nu m_h + mu_l <= r/2`:
- `mt_hi = r/2` comes from `phi = pi`.
- `mt_lo = (16c/27) nu^4 (1 + O(nu))` binds at `S = 1/3`. Examples: 4.931e-6 (SSP2(3,3,2)) and 1.475e-5 (LSDIRK2) at `nu = 0.1`; 4.352e-2 and 0.1095 at `nu = 1`.

The lower zero-slope line never binds for `m_h >= 0` (checked at `nu = 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1`).

**Shape of the intersection** (the set used with a limiter; `figures/second_order_regions.png`). It is convex. For `mu_l >= 0` it is bounded by:
- the segment `mu_l = 0`, `m_lo(nu) <= m_h <= r/(2nu)`;
- the line `nu m_h + mu_l = r/2` on the upper right (`phi = pi`);
- a convex, decreasing lower-left curve starting at `(m_lo(nu), 0)`.

The lower-left curve crosses `m_h = 0` at `mu_0(nu)`, the low-order diffusion needed when all high-order dissipation is removed:

| nu | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|
| `mu_0` SSP2(3,3,2) | 2e-5 | 3.4e-4 | 5.17e-3 | 2.456e-2 | 7.228e-2 | 0.1119 | 0.1654 |
| `mu_0` LSDIRK2 | 6e-5 | 9.8e-4 | 1.404e-2 | 6.193e-2 | 0.1741 | 0.2697 | — |

For `m_h < 0` the curve follows the zero-slope line `nu m_h + mu_l = mt_lo`, and the region reaches `mu_l = r/2` at `m_h <= 0`. At `nu = 1`, LSDIRK2's band at `mu_l = 0` degenerates to the single point `m_h = 1`: the host is marginal there, with `|P| = 1` at `phi = pi`.

**Stagnation.** As `nu -> 0`, `z -> -2 mu_l S`. The scheme is admissible iff `0 <= mu_l <= r/2` (2.2599 for SSP2(3,3,2), 1 for LSDIRK2), whatever `m_h` is.

**Brute force** (`second_order.py` section E; 4399 `phi` points: geometric down to 1e-6 near 0 and near `pi`, plus `pi`):

| tableau | inside points: max of `max|G| - 1` | points 0.1% outside: min of `max|G| - 1` |
|---|---|---|
| SSP2(3,3,2) | +2.2e-16 (1200 points) | +1.4e-10 (800 points) |
| LSDIRK2 | +2.2e-16 (1200 points) | +1.6e-9 (800 points) |

Inside points are drawn at random `nu`, random `mu_l` in `[0, mu_top]` and random `m_h` in the exact interval. Outside points sit 0.1% beyond the exact `m_h` interval; every one of them violates the bound.

## 4. Explicit inner box (proved for the explicit subsystem)

**Construction rule** at node `nu` (`MARGIN = 2%`, cap `m_h <= 4`):
- `m_lo = 1.02 x` the exact lower edge at `mu_l = 0`, rounded up to 6 significant figures.
- The top-right corner lies on the ray `(b + t/nu, t)`, `b = max(1, m_lo)`. The added high-order dissipation `nu (m_h - 1)` equals the added low-order diffusion `mu_l` along it, so each channel gets half of the remaining budget. `t = 0.98 t_max`.
- If the ray leaves `m_h <= 4` first, the corner is `(4, 0.98 mu_max(4))`. The cap is active for `nu <= 0.32` (SSP2(3,3,2)) and `nu <= 0.14` (LSDIRK2); `m_h` only acts through `nu m_h`.
- `m_hi` and `mu_hi` are rounded down.
- At `nu = 0` the box is `[0, 4] x [0, 0.98 r/2]`.

**Certification.** At every node, the 4 corners x 2 slopes x `s2 in {0, 1}` pass an exact test: `|P|^2 - 1`, a polynomial of degree up to 12 in `S` with rational coefficients, has no root in `(0, 1]` (Sturm count) and is negative at `S = 1/2`. The test uses the exact binary doubles stored in the table, with the node `nu_k = k/100`. Combined with section 2, the interpolated box is admissible for every real `nu` in `[0, nu_max]` and every `s2 in [0, 1]`.

| nu | SSP2(3,3,2) `m_lo` | `m_hi` | `mu_hi` | LSDIRK2 `m_lo` | `m_hi` | `mu_hi` |
|---|---|---|---|---|---|---|
| 0 | 0 | 4 | 2.21472 | 0 | 4 | 0.98 |
| 0.01 | 4.77574e-07 | 4 | 2.17552 | 1.43265e-06 | 4 | 0.9408 |
| 0.05 | 5.9659e-05 | 4 | 2.01872 | 1.78743e-04 | 4 | 0.784 |
| 0.1 | 4.76336e-04 | 4 | 1.82272 | 1.42163e-03 | 4 | 0.588 |
| 0.2 | 3.78134e-03 | 4 | 1.43072 | 1.11229e-02 | 2.96 | 0.392 |
| 0.3 | 1.26042e-02 | 4 | 1.03872 | 3.62971e-02 | 2.14333 | 0.343 |
| 0.4 | 2.93858e-02 | 3.2784 | 0.911361 | 8.25597e-02 | 1.735 | 0.294 |
| 0.5 | 5.62615e-02 | 2.72472 | 0.862361 | 0.154125 | 1.49 | 0.245 |
| 0.6 | 9.50577e-02 | 2.3556 | 0.813361 | 0.254322 | 1.32666 | 0.196 |
| 0.7 | 0.147332 | 2.09194 | 0.764361 | 0.386155 | 1.21 | 0.147 |
| 0.8 | 0.214435 | 1.8942 | 0.715361 | 0.552879 | 1.1225 | 0.098 |
| 0.9 | 0.297581 | 1.7404 | 0.666361 | 0.75924 | 1.05444 | 0.049 |
| 0.99 | 0.387072 | 1.62854 | 0.622261 | 0.990069 | 1.00494 | 0.0049 |
| 1.0 | 0.397909 | 1.61736 | 0.617361 | invalid | | |

**Brute force on interpolated boxes** at random `nu` (corners and random interior points, `s2` in {0, 1, random}, both slopes): max `max|G| - 1 = 2.2e-16` over 30000 samples per tableau, in Python. The independent C++ brute force in the test gives 0 over 15000 samples.

**Parametrisation.** `map_to_box` in the header maps `m_h = m_lo + (m_hi - m_lo) sigma(o1)` and `mu_l = mu_hi sigma(o2)`, with `sigma` the logistic function. This is a smooth bijection from `R^2` onto the open box.

## 5. Dispersion channel s2

**Proposition (proved).** For both slopes and both tableaux, `R(nu, s2)` contains `R(nu, 0)` for every `s2 in [0, 6]`.

*Proof.* `s2` changes only `Im z`, as `Y(s2) = t(S) Y(0)` with `t = (1 + (1 - s2/3) S)/(1 + S)` (centred) or `t = 1 - s2 S/3` (zero). For `s2 in [0, 6]`, `|t| <= 1`. `K` is convex and symmetric about the real axis, so `(X, Y)` in `K` implies `(X, tY)` in `K`. ∎

The region therefore does not shrink: `c2 = +1/12` pulls `Im z` towards 0. This is the opposite of the first-order host, where `c1 = -1/6` multiplies `|Im z|` by `1 + (2/3) s2 S` and the band shrinks. The joint set in `(m_h, mu_l, s2)` is convex and contains `R(nu, 0) x [0, 6]`. The explicit box is therefore admissible for all `s2 in [0, 1]`.

How the region grows: the lower edge at `mu_l = 0` versus `s2` (the upper edge `r/(2nu)` is unchanged):

| nu | SSP2(3,3,2) s2 = 0 | 0.25 | 0.5 | 0.75 | 1 | LSDIRK2 s2 = 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 0.00371 | 0.00342 | 0.00318 | 0.00297 | 0.00281 | 0.01090 | 0.01009 | 0.00939 | 0.00881 | 0.00836 |
| 0.4 | 0.02881 | 0.02669 | 0.02487 | 0.02336 | 0.02221 | 0.08094 | 0.07562 | 0.07111 | 0.06751 | 0.06502 |
| 0.6 | 0.09319 | 0.08680 | 0.08134 | 0.07692 | 0.07372 | 0.24933 | 0.23591 | 0.22530 | 0.21821 | 0.21600 |
| 0.8 | 0.21023 | 0.19702 | 0.18598 | 0.17743 | 0.17201 | 0.54204 | 0.52199 | 0.51223 | 0.51200 | 0.51200 |
| 1.0 | 0.39011 | 0.36795 | 0.35030 | 0.33811 | 0.33333 | 1 | 1 | 1 | 1 | 1 |

`s2` does not change the `phi^4` coefficient, so the lower edge falls until it reaches the long-wave value (`nu^3/3` or `nu^3`).

**Maximum admissible `s2` at the four box corners** (searched in `[0, 12]`, both slopes):
- 12, i.e. at least the search limit, everywhere except at the top-right corner.
- The top-right corner gives 10.49, 9.65 and 8.96 for SSP2(3,3,2) at `nu = 0.8, 0.9, 1`, and 11.08 for LSDIRK2 at `nu = 0.9`.

All values are well above 1, consistent with the proven bound of 6.

## 6. Coupled second-order IMEX step

### 6.1 Model

The model is the linearised rescaled Euler equations, with `U = (rho, q, E)` and `eps = gamma M^2` for the base state `rho0 = u0 = p0 = 1`.

- **Explicit part.** The advective operator `D` is the TV-split flux `(q, q^2/rho, eps q^3/(2 rho^2))` with Jacobian `A`. Its MUSCL-Rusanov dissipation `|u|` acts on all three variables, as in `imex2.hpp`. The channels enter as in section 1, with `A` in place of `a` in the central and `B2` parts.
- **Implicit pressure stage `Imp(tau)`.** Time step `tau dt`, collocated 2dx central differences, Picard converged, solved in closed form:
  - `p' = eps N/D` with `D = eps(1 + u0 sigma)/(g-1) + (tau lam s)^2 h0`, `sigma = i tau lam s`, `N = E* - (sigma h0 + eps u0) q* + (sigma u0 h0 + eps u0^2/2) rho*`;
  - `q' = q* - sigma N/D`;
  - `E' - E* = -sigma (h0 q' + q0 h')`.
  - This form stays well conditioned as `eps -> 0`.
- **Stages.** `Q_E = U^n + sum At_mj K_j`, `Q_I = U^n + sum A_mj K_j`, `U^(m) = Imp_{A_mm}(Q_I + A_mm Z Q_E)`, `K_m = (U^(m) - Q_I)/A_mm`, `U^{n+1} = U^(s)`.
- **Assembly and criterion.** `G - I` is assembled directly. Eigenvalues come from a trace-shifted Cardano solver, checked against LAPACK. The criterion is `max |lambda|^2 - 1 <= 1e-12`.

**Validation** (`coupled_second_order.py` section A, and the C++ cross-check):
- **Explicit-only limit:** the eigenvalues are `{P(z_adv), P(z_adv), P(z_0)}` to 1.5e-8. The 1e-8 level comes from the Jordan block of `A`: the TV advective subsystem has eigenvalues `u, u, 0` and is defective.
- **Implicit stage:** the closed form agrees with the linear solve of the reference first-order model (`coupled.py`) to 5.8e-16.
- **First-order host** (1-stage forward/backward Euler, zero slopes): the band `[nu, 1/nu]` in `m` is unchanged for `M = 1, 1e-2, 1e-4` at `nu = 0.2, 0.4, 0.6`. Excess at `0.97 nu` is about 4e-5 to 5e-4, at `nu` and `1/nu` it is at most 1.7e-14, and at `1.03/nu` it is 0.12. This reproduces `coupled.py`.
- **Gas `gamma` drops out:** spectra for `gamma = 1.1, 1.4, 5/3, 3` at equal `M` agree to 2e-11. All coupled results depend only on `(nu, M)`.
- **Cardano versus LAPACK:** 60 random cases agree to 1.4e-11 in `|lambda|^2`, with no sign flips at the 1e-12 tolerance.
- **Original C++ host code.** The original drivers were scratch files. They use `imex2.hpp` `step2` unmodified for SSP2(3,3,2) and with the tableau constants swapped for LSDIRK2, `-DMEC_NOLIM`, periodic boundaries, Picard 40–80, GMRES tolerance 1e-13 to 1e-14, and small-amplitude cosine perturbations of each variable. The reproducible version is `tests/production/check_production.py` (about 20 s). It uses the byte-for-byte host copies in `host1d/upstream/1d` and generates the LSDIRK2 variant at build time. The code's one-step matrix, extrapolated to zero amplitude, matches `G_minus_I` to 3.8e-9 (SSP2(3,3,2) host, nu = 0.4, M = 0.5), 4.1e-9 (LSDIRK2 host, nu = 0.8, M = 0.5, E3: spectral radius 1.000104561 in both) and 9.4e-8 (SSP2(3,3,2) with `-DMEC_LFFLOOR=5.3`, i.e. m_h = 5.3, nu = 0.4, M = 0.01, E1: 1.15347227 vs 1.15347244), all relative. The agents' records:
  - The one-step 3x3 Fourier matrices agree with the linear model to <= 1e-5 relative for all `nu in {0.2, 0.4, 0.8}`, `M in {1, 0.5, 0.1, 0.01}` and `k in {1, 3, 8, 12, 15}` of `N = 32`. At `M = 1e-3` the difference falls from 2e-4 to 5e-6 when the amplitude goes from 1e-7 to 1e-5, i.e. it is solver tolerance, not model error.
  - A 12000-step run of the LSDIRK2 host at `nu = 0.8`, `M = 0.5` (`N = 50`, `k = 3`, `phi = 0.377`) grows by 1.000104494 per step. The linear model predicts 1.000104561.
  - With the `m_h` and `mu_l` channels added to the host flux, eight explicitly admissible but coupled-unstable points (and stable controls) have spectral radii equal to the linear model to 1e-7, or 4e-4 for the explosively growing cases. Examples: SSP2(3,3,2), `nu = 0.4`, `M = 0.01`, `m_h = 5.3`: 1.15347 (model) vs 1.15388 (code). LSDIRK2, `nu = 0.6`, `M = 0.5`, `m_h = 0.4`: 1.0008585 in both.

### 6.2 Host map (`m_h = 1, mu_l = 0, s2 = 0`; 34 Mach numbers in `[1e-6, 1]`, `nu = 0.05:0.05:1`)

- **SSP2(3,3,2):** stable everywhere, both slopes.
- **LSDIRK2, zero slopes:** stable everywhere.
- **LSDIRK2, centred slopes: unstable** at these points:

  | nu | unstable M range | max `|lambda|^2 - 1` |
  |---|---|---|
  | 0.80 | `[0.4, 0.65]` | 2.1e-4 |
  | 0.85 | `[0.35, 0.85]` | 2.0e-3 |
  | 0.90 | `[0.35, 1]` | 6.7e-3 |
  | 0.95 | `[0.35, 1]` | 1.5e-2 |
  | 1.00 | `[0.2, 1]` | 7.4e-2 |

  These are long and intermediate waves, `phi ≈ 0.38–1.8`.

  This map samples `nu` only in steps of 0.05, so the onset lies below its first unstable row. The independent review (continuous optimisation over `M` and `phi`) puts the threshold at **`nu* = 0.7573`**: the centred LSDIRK2 host is coupled-stable for `nu <= 0.757` and unstable from `nu ≈ 0.758` on, first near `M ≈ 0.46`, `phi ≈ 0.1`. Examples: `|lambda|^2 - 1 = 6.9e-8` (nu = 0.76), `6.4e-6` (0.77), `3.6e-5` (0.78). This agrees with section 6.4, where the coupled lower edge passes 1 between `nu = 0.75` (0.970) and `0.76`. With a finer `M` grid the maxima above are also somewhat larger, e.g. 2.3e-2 at `nu = 0.95` and 8.9e-2 at `nu = 1`.

The multiphase code's default (`RKs=2`, CFL 0.1) is far from this zone.

### 6.3 Exceptions: the explicit region is not stable in the coupled step

Coupled versus explicit `m_h` edges at `mu_l = 0` (`coupled_second_order.py` section D; both slopes, `s2 = 0`):

| tableau | nu | explicit band | coupled lower edge, M = 0.3 / 0.5 / 0.7 / 1 | coupled upper edge, M = 1e-6 / 1e-2 / 3e-2 / 0.1 |
|---|---|---|---|---|
| SSP2(3,3,2) | 0.2 | [0.00371, 11.300] | 0.00371 / 0.00457 / 0.00486 / 0.00441 | 9.948 / 9.999 / 10.428 / 11.300 |
| | 0.4 | [0.02881, 5.650] | 0.02881 / 0.03022 / 0.03494 / 0.03306 | 4.973 / 4.973 / 5.023 / 5.461 |
| | 0.6 | [0.09319, 3.767] | 0.09319 / 0.09319 / 0.10104 / 0.10149 | 3.317 / 3.309 / 3.321 / 3.470 |
| | 0.8 | [0.21023, 2.825] | 0.21023 / 0.21023 / 0.21023 / 0.21576 | 2.487 / 2.481 / 2.478 / 2.538 |
| LSDIRK2 | 0.2 | [0.01090, 5] | 0.02456 / 0.02229 / 0.01790 / 0.01420 | 5 at every M |
| | 0.4 | [0.08094, 2.5] | 0.13000 / 0.15321 / 0.12852 / 0.10372 | 2.5 at every M |
| | 0.6 | [0.24933, 1.6667] | 0.25973 / 0.49204 / 0.41308 / 0.32106 | 1.6667 at every M |
| | 0.8 | [0.54204, 1.25] | 0.54204 / 1.16620 / 0.97904 / 0.75778 | 1.25 at every M |

The lower edges equal the explicit ones for `M <= 0.1`, and the upper edges equal the explicit ones for `M >= 0.3`. `M = 1e-3` gives the same upper edges as `M = 1e-6` to within 0.05%.

**(E1) SSP2(3,3,2), too much dissipation, `M <~ 0.1`.**
- **Mechanism.** At `phi = pi` the 2dx central differences of the pressure stage vanish and the step is purely explicit, `z = -2(nu m_h + mu_l)`. Just below `pi` the implicit stage has an acoustic CFL of order one, in a band `(pi - phi) nu/M` in `[1.35, 6.1]` with its peak at 3.06. That band is the same for all `nu` and all `M <= 0.01`, so it defines a low-Mach limit problem. There the semi-implicit stage coupling shrinks the usable real-axis interval from `[-4.52, 0]` to about `[-3.98, 0]`. At `m_h = 0.95 r/(2nu)`, `|lambda|^2 - 1 ≈ 0.50` in this band.
- **Size.** The upper `m_h` edge becomes `≈ 0.880 r/(2 nu)`: 9.948, 4.973, 3.317 and 2.487 at `nu = 0.2, 0.4, 0.6, 0.8` for `M <= 1e-3`, against 11.30, 5.650, 3.767 and 2.825. The worst `M` is `1e-3–0.03`.
- **Persistence.** The band persists down to `M = 1e-6` and below. It is invisible on uniform `phi` grids; the checks use grids clustered at `pi` down to `1e-9`.
- **Effect on the explicit box.** The top-right corner fails at all 101 nodes (worst `|lambda|^2 - 1 = 0.97` at `nu = 1`, `M = 0.046`, `phi = 3.010`). The top-left corner fails at `nu <= 0.05`.
- **Contrast.** LSDIRK2 shows no such reduction: its real-axis endpoint has `P(-2) = +1` rather than `-1`.

**(E2) Both tableaux, too little dissipation, `M ≈ 0.3–1`.**
- **What happens.** Long and intermediate waves (`phi ≈ 0.4–1.8`) raise the lower `m_h` edge.
- **SSP2(3,3,2):** up to +31% (0.00486 against 0.00371 at `nu = 0.2`, `M = 0.7`). The lower-left corner of the explicit box fails at 82 nodes (`nu in [0.01, 0.82]`, worst 2.1e-3 at `nu = 0.57`, `M = 0.8`).
- **LSDIRK2:** up to 2.25x (0.0246 against 0.0109 at `nu = 0.2`, `M = 0.3`; 0.153 against 0.081 at `nu = 0.4`; 0.492 against 0.249 at `nu = 0.6`, `M = 0.5`; 1.166 against 0.542 at `nu = 0.8`, `M = 0.5`, which is beyond the host). The lower-left corner of the explicit box fails at all 99 valid nodes with `nu > 0`.

**(E3) LSDIRK2 at large `nu`.**
- **Explicit box.** At large `nu` the other points fail as well: the lower-right corner for `nu in [0.79, 0.99]`, the centre for `nu >= 0.91`, the upper-left corner for `nu >= 0.92` and the upper-right corner for `nu >= 0.95`. The worst case is 5.5e-2 at `nu = 0.99`, `M = 0.25`, `phi ≈ 1.75`.
- **Consequence.** From `nu = 0.79` on, no `m_h` at `mu_l = 0` inside the explicit box is coupled-stable for all `M`. At `nu = 0.78`, the coupled lower edge plus the 5% margin exceeds the explicit `m_hi`. The coupled table therefore ends at `nu = 0.77`.

**(E4) Stagnation** (`nu in {1e-4, 1e-3, 5e-3}`, `M` down to 1e-10, i.e. acoustic CFL `nu/M` up to `5e7`).
- **SSP2(3,3,2):** the explicit box is unstable (`|lambda|^2 - 1 = 0.71`, `phi = pi - 1e-5`), because `mu_hi(0) = 2.21` exceeds the coupled limit `≈ 1.99` (mechanism E1).
- **LSDIRK2:** the explicit box is stable at stagnation.

**No exception found.**
- `s2 in [0, 1]` never destabilised a point inside the coupled-safe boxes. It was checked at `s2 = 0` and `1` at every check, and at random `s2` in the brute force. As in the explicit analysis, `s2` lowers the lower edges slightly, e.g. at `nu = 0.5` with centred slopes: SSP2(3,3,2) 0.0639 → 0.0480, LSDIRK2 0.2883 → 0.2875.
- The first-order host band is unchanged.

### 6.4 Coupled-safe box (numerically verified)

**Construction rule.**
- The box lies inside the explicit node box.
- `m_lo = max(explicit m_lo, 1.05 x` coupled lower edge at `mu_l = 0` over all `M`) where the explicit lower-left corner is coupled-unstable on the check grid. Where it is coupled-stable, the code (`_coupled_node_job`, branch `j == 0`) keeps `m_lo = explicit m_lo`. That is the case for SSP2(3,3,2) at `nu >= 0.83`, where the margin over the coupled edge is the explicit 2% at most, not 5% (clarified by the independent review; the box values are unchanged).
- The top-right corner lies on the path `(min(b + t/nu, explicit m_hi), t)`, `b = max(1, m_lo)`, with `t = 0.95 x` the coupled limit.

**Verification.**
- At every node and at the midpoint of every interval (interpolated box), 13 points (corners, edge thirds, centre) are checked for `s2 in {0, 1}`, both slopes and 34 Mach numbers in `[1e-6, 1]`. The `phi` grid has 918 points, clustered geometrically at 0 and `pi` down to 1e-9.
- 6400 random samples per tableau: random `nu`, random corner or interior point, `M` log-uniform in `[1e-6, 1]`, random `s2`, both slopes, LAPACK eigenvalues on 3199 `phi` points. Max `|lambda|^2 - 1` is 4.6e-16 (SSP2(3,3,2)) and 1.3e-15 (LSDIRK2).
- The stagnation check of E4 passes for both coupled boxes.

| nu | SSP2(3,3,2) coupled `m_lo / m_hi / mu_hi` | LSDIRK2 coupled `m_lo / m_hi / mu_hi` |
|---|---|---|
| 0 | 0 / 4 / 1.89092 | 0 / 4 / 0.98 |
| 0.01 | 6.72352e-07 / 4 / 1.85175 | 3.82702e-06 / 4 / 0.9408 |
| 0.05 | 8.3809e-05 / 4 / 1.69973 | 4.73145e-04 / 4 / 0.784 |
| 0.1 | 6.64122e-04 / 4 / 1.50972 | 3.65913e-03 / 4 / 0.588 |
| 0.2 | 5.13588e-03 / 4 / 1.12932 | 2.65846e-02 / 2.96 / 0.392 |
| 0.3 | 1.64546e-02 / 3.6739 / 0.80217 | 7.87742e-02 / 2.14333 / 0.343 |
| 0.4 | 3.66879e-02 / 2.88495 / 0.753983 | 0.165959 / 1.735 / 0.294 |
| 0.5 | 6.7049e-02 / 2.41185 / 0.705928 | 0.302725 / 1.49 / 0.245 |
| 0.6 | 0.108375 / 2.09636 / 0.657816 | 0.521703 / 1.32666 / 0.196 |
| 0.7 | 0.161399 / 1.87022 / 0.609156 | 0.82838 / 1.21 / 0.147 |
| 0.77 | 0.205797 / 1.74704 / 0.575225 | 1.10254 / 1.14636 / 0.1127 (host excluded) |
| 0.8 | 0.226785 / 1.70081 / 0.560652 | invalid |
| 0.9 | 0.297581 / 1.56905 / 0.512147 | invalid |
| 1.0 | 0.397909 / 1.4626 / 0.462605 | invalid |

SSP2(3,3,2) keeps the host at every node, with a usable box up to `nu = 1`. LSDIRK2 loses the host at the nodes `nu >= 0.75`. In the interpolated lookup it is lost already for `nu >= 0.74`, because the interval [0.74, 0.75] takes the lower bound of node 0.75 (independent review). At `nu = 0.75` the coupled lower edge is 0.970 and the 5% margin pushes `m_lo` above 1. It loses the box at `nu >= 0.78`.

## 7. C++ header `bands_second_order.hpp`

The header is generated, header-only C++17, has no dependencies, and compiles with `-Wall -Wextra` without warnings. Namespace `ldo::bands2`:

    enum class Integrator { SSP332, LSDIRK2 };  enum class Model { Explicit, Coupled };
    struct Box { double m_lo, m_hi, mu_hi; bool valid; };
    Box box(Integrator, Model, double nu);   // conservative interpolation; valid on [0, nu_max], false outside or for nu < 0
    Box node_box(Integrator, Model, int k);  // node k, nu = k/100
    double nu_max(Integrator, Model);        // SSP: 1.00 / 1.00, LSDIRK2: 0.99 / 0.77 (explicit / coupled)
    void map_to_box(const Box&, double o1, double o2, double& m_h, double& mu_l);   // logistic bijection

Here `nu = |u| dt/dx` uses the full step `dt` and the face velocity used for the Rusanov speed. `box` brackets `nu` by the largest node `<= nu` and the next one. On that interval it returns the max of the two lower bounds and the min of the upper bounds, exactly as the Python reference does.

Endpoint rule. For LSDIRK2 the node after `nu_max` is invalid. The first version therefore returned `valid = false` for `box(LSDIRK2, Explicit, 0.99)` and `box(LSDIRK2, Coupled, 0.77)` (found by the independent review). Now, when `nu` is exactly a node whose right neighbour is invalid, `box` (and the Python `lookup`/`box_lookup`) uses the interval to its left. The result is the intersection of the two node boxes, a subset of the certified box of node `k`, so `box` is valid on `[0, nu_max]` for both tableaux. Only these two lookups changed (2 of 2028 test vectors). Both were checked:
- explicit `[0.990069, 1.00494] x [0, 0.0049]` at `nu = 0.99`: exact Sturm count, no root of `(|P|^2 - 1)/S` in `(0, 1]` for 4 corners x 2 slopes x `s2 in {0, 1}`;
- coupled `[1.10254, 1.14636] x [0, 0.1127]` at `nu = 0.77`: max `|lambda|^2 - 1 = 9.5e-16` over 4 corners, `s2 in {0, 0.5, 1}`, both slopes, 97 Mach numbers and the fine phi grid.

The header and test vectors can be regenerated from the stored node tables in under a second with `python learned_dissipation/bands/coupled_second_order.py --header-only`.

`tests/test_bands_second_order.cpp` checks:
- all 404 node values and the node array, bit for bit against the JSON tables;
- the `nu_max` values;
- 2028 lookups against the Python reference, at random `nu`, every node, and edge cases such as `nu < 0` and `nu > 1`;
- an independent C++ brute force of the explicit box (both slopes, `s2` in [0, 1], 3400 `phi` points);
- that the coupled box lies inside the explicit box at every sampled `nu`;
- the round trip of `map_to_box`.

## 8. Caveats and open points

- **Linear analysis only.** The analysis is frozen-coefficient, periodic and linear. The limiter is nonlinear: only its two linear limits, centred slopes and zero slopes, are covered. Minmod's one-sided slopes in smooth monotone regions are not covered.
- **The coupled results are numerical.** They come from grids in `M` (34 values) and `phi` (918 points; 3199 in the random check), with 5% margins. The coupled region is not known to be convex, so between nodes the coupled box is verified at interval midpoints and by random sampling, not proved.
- **What the coupled model includes.** It follows `imex2.hpp`: Rusanov dissipation on `(rho, q, E)`, the ideal-gas pressure stage (`gamma` drops out at fixed `M`), and `M <= 1`. Not analysed:
  - the multiphase code's variant (path-conservative, dissipation on the kinetic-energy jump in the energy rows);
  - supersonic `M > 1`;
  - 2D;
  - the positivity cap `theta` of the MEC correction (a convex combination with the host, hence harmless in the explicit model).
- **Which box to use.** For an IMEX code at moderate or low Mach numbers, use `Model::Coupled`. The explicit box is the exact answer only for the advective subsystem in isolation, and it is violated by E1–E4 above.
