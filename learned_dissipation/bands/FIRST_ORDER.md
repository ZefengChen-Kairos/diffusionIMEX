# Exact admissible dissipation sets: first-order all-Mach IMEX host

Label `bands-first-order`. Everything here is reproduced by

```
python learned_dissipation/bands/first_order.py          # sympy proofs, tables, figures, brute-force verification (~5 min)
python learned_dissipation/bands/first_order.py --quick  # same with fewer random samples (~2-3 min)
g++ -std=c++17 -O2 -Wall -Wextra -I learned_dissipation/bands learned_dissipation/bands/tests/test_bands_first_order.cpp -o /tmp/test_bands_first_order
/tmp/test_bands_first_order learned_dissipation/bands/tables
```

Files: `first_order.py` (library and `__main__`), `bands_first_order.hpp` (C++17 header), `tests/test_bands_first_order.cpp`,
`tables/first_order_{1d_band,1d_thresholds,2d_box,picard2_caps,verification}.json`,
`figures/first_order_{1d_sets,1d_feasibility,2d_K,coupled}.png`.

## 0. Results at a glance

"Proven" means a symbolic or analytic proof; every proof step marked (sympy) is checked by `symbolic_proofs()`, 23 checks.
"Verified" means brute force: max|G| on log-clustered frequency grids, tolerance 1e-12; the residuals are in Section 8.

| # | statement | status |
|---|---|---|
| 1 | 1D, s2 = 0: stable iff nu^2 <= mu <= 1 | proven + verified |
| 2 | 1D, joint (mu, s2): the admissible set A(nu) is convex. Its exact edges mu_min(nu,s2) and mu_max(nu,s2) are computed by an exact algorithm. The full band [nu^2, 1] holds iff s2 is in [max(-3(1+sqrt(1-nu^2)), -3/2(1+1/nu)), 3/4(1-nu^2)], an interval that contains [-3, 3/4(1-nu^2)] | proven + verified |
| 3 | 1D feasibility domain: some mu works iff s2_lo(nu) <= s2 <= s2_hi(nu), with closed-form parametric edges (fold curves; type change at nu_A = sqrt((sqrt5-1)/2)) | proven + verified |
| 4 | Lax-Wendroff point mu = nu^2 stays stable iff s2 in [-3(1+sqrt(1-nu^2)), 3/4(1-nu^2)]. Host mu = nu stays stable iff s2 in [s2_host_lo, s2_host_hi] (parametric closed form) | proven + verified |
| 5 | 2D, s2 = 0: K(nu_x,nu_y) = {mu_x, mu_y >= 0 : mu_x + mu_y <= 1, nu_x^2/mu_x + nu_y^2/mu_y <= 1}, exactly. The same formula holds in d dimensions | proven + verified (2D), spot-checked (3D) |
| 6 | A box [lo_x,hi_x] x [lo_y,hi_y] is admissible iff hi_x + hi_y <= 1 and nu_x^2/lo_x + nu_y^2/lo_y <= 1. Hence [nu_d nt, 1/2] is stable whenever it is nonempty. The recommended `box_2d` uses lo_d = nu_d nt, hi_d = lo_d + w_d(1 - nt^2), nt = \|nu_x\|+\|nu_y\| | proven + verified |
| 7 | Coupled linearised first-order IMEX step (implicit pressure subsystem, Picard-converged, collocated 2dx implicit fluxes): spectral radius <= 1 iff the explicit amplification factor g satisfies \|g\| <= 1. So the explicit band is EXACT for the coupled step, for every Mach number, in 1D and 2D, including s2 != 0 | proven + verified |
| 8 | Production setting, 2 lagged Picard iterations (`imex1.hpp`: `picard = 2`): a thin sliver below mu = 1 is unstable at near-sonic Mach numbers (M >~ 0.85, worst at M = 1) for nu > 0.7709 (1D). In 2D a corner-sum cap of about 0.995 is needed at M ~ 1. Confirmed with the unmodified production code. For M <~ 0.8, and for R_p = 1 or 3 at any M in [1e-6, 1], the whole band is stable. All of this is for s2 = 0; with s2 near the ends of its full-band range the R_p = 2 sliver is larger and starts at M ~ 0.7 (Section 5, independent review) | verified numerically (not proven) |

## 1. Conventions

These are the conventions of the C++ prototype; see also the docstring of `first_order.py`.

* nu = a dt/dx with frozen material speed a; only |nu| enters. mu = s_eff dt/dx is the face diffusion number (the network channel); the Rusanov host is mu = nu. phi = k dx in [0, pi], S = sin^2(phi/2), a := (2/3) s2.
* First-order face flux F = (f_L+f_R)/2 - (dx/dt) mu (q_R-q_L)/2 + c1 s2 B2, with c1 = -1/6 and B2 = (f_{i+2} - f_{i+1} - f_i + f_{i-1})/2. The flux difference of B2 has the symbol -4 i sin(phi) S (sympy), so

  G(phi) = 1 - 2 mu S - i nu sin(phi) [1 + (2/3) s2 S].

* 2D (unsplit forward Euler, direction-by-direction faces, s2 = 0): G = 1 - 2 mu_x S_x - 2 mu_y S_y - i (nu_x sin phi_x + nu_y sin phi_y).
* Stability means von Neumann stability for frozen coefficients: max over phi of |G| <= 1. For the scalar schemes the n-step symbol is the scalar power G(phi)^n, so this is l2 stability for constant coefficients. Section 6 covers variable coefficients and the systems case.

## 2. 1D, s2 = 0 (Theorem 1)

Identity (sympy, with sin(phi) = 2 sin(phi/2) cos(phi/2)):

  |G|^2 - 1 = 4 S f(S),   f(S) = S mu^2 - mu + nu^2 (1-S) (1 + a S)^2.

For s2 = 0, f is linear in S: f(S) = (1-S)(nu^2 - mu) + S mu (mu - 1). A linear function is <= 0 on [0,1] iff it is <= 0 at both ends. As S -> 0+, |G|^2 - 1 ~ 4 S f(0), so f(0) <= 0 is also necessary. Hence

  **stable  <=>  nu^2 <= mu <= 1**   (Lax-Wendroff .. Lax-Friedrichs),

and |G|^2 - 1 = -4S[(1-S)(mu - nu^2) + S mu(1-mu)] gives the dissipation explicitly. In the multiplier m = mu/nu used by `my_checks/coupled.py` the band is m in [nu, 1/nu].

## 3. 1D, joint (mu, s2) (Theorem 2)

**Structure.** For fixed phi, G is affine in (mu, s2). The unit disk is convex, so A(nu) = {(mu, s2) : stable} is convex. In particular, for fixed s2 the admissible mu-set is an interval

  [mu_min, mu_max] = intersection over S in (0,1] of [r_-(S), r_+(S)],  r_+- = (1 +- sqrt(1 - 4 S c(S)))/(2S),  c(S) = nu^2 (1-S)(1+aS)^2.

Equivalently, stable iff Psi(mu) := max_{S in [0,1]} f(S) <= 0. Since f is a cubic in S, Psi is exact and cheap: evaluate f at S = 0, at S = 1, and at the real roots in (0,1) of the quadratic f'(S) = 0. Psi is convex in mu, with dPsi/dmu = 2 S* mu - 1 by the envelope theorem.

**Decomposition (sympy).** f = -(1-S)(mu - nu^2) - S mu(1-mu) + nu^2 a S(1-S)(2 + aS). Consequences:

* s2 in [-3, 0] (a in [-2, 0]): the last term is <= 0, so the band is exactly [nu^2, 1] for every nu in [0,1]. Negative s2 shrinks |Im G| and costs nothing. The necessity of [nu^2,1] (S -> 0 and S = 1) does not depend on s2.
* Lax-Wendroff point (sympy): f(S; nu^2) = nu^2 S h(S) with h = nu^2 + 2a - 1 + (a^2-2a)S - a^2 S^2. For 0 < a < 2, h' = a^2 - 2a - 2a^2 S < 0, so the maximum is at S = 0 and the condition is a <= (1-nu^2)/2. For a < -2 the vertex value is h(S*) = nu^2 - 1 + (1+a/2)^2. Together:
  **mu_min = nu^2  <=>  s2 in [-3(1+sqrt(1-nu^2)), 3/4 (1-nu^2)]**. This confirms the expected 3/4(1-nu^2).
* Lax-Friedrichs point (sympy): f(S; 1) = (1-S)(nu^2(1+aS)^2 - 1), so **mu_max = 1 <=> s2 in [-3/2 (1+1/nu), 3/2 (1/nu - 1)]**.
* Full band: since 3/4(1-nu^2) <= 3/2(1/nu - 1) (their ratio is nu(1+nu)/2 <= 1), **[nu^2, 1] is admissible iff s2 in [max(-3(1+sqrt(1-nu^2)), -3/2(1+1/nu)), 3/4(1-nu^2)] ⊇ [-3, 3/4(1-nu^2)]**. This gives a product parametrisation (mu, s2) in [nu^2,1] x [-3, 3/4(1-nu^2)] that is exactly stable with no coupling between the channels.
* Host point mu = nu (sympy): f = nu(nu(1 + q(S)) - 1) with q = aS(1-S)(2+aS). The critical points satisfy a = 2(1-2S)/(S(3S-2)) and give q = 4(1-S)^2(2S-1)/(3S-2)^2. Hence the host stays stable iff s2 in [s2_host_lo, s2_host_hi], where both edges follow from **nu = 1/(1+Q(S)), s2 = 3(1-2S)/(S(3S-2))**, with S in (1/2, 2/3) for the upper edge and (2/3, 1) for the lower edge. Each branch is monotone and is inverted by bisection.

**Interior edges (tangency surface).** Where mu_min > nu^2 or mu_max < 1, the edge is an interior tangency f = f_S = 0 of the line mu - mu^2 S with the cubic c(S). Eliminating gives the explicit parametrisation (sympy)

  nu^2 = N(a,S) = (1 - 2a + 3aS) / ((1+aS)(1 - aS + 2aS^2)^2),   mu = M(a,S) = (1 - 2a + 3aS)/(1 - aS + 2aS^2).

The point is a lower edge if 2 S mu < 1 and an upper edge if 2 S mu > 1. Along this curve dN/dS = -2a(3aS - a + 2)(4aS^2 - 3aS + 2S - 1)/(...) (sympy). So nu is extremal exactly at the fold 2 S mu = 1, which is where the two edges meet and the band collapses.

**Feasibility domain (closed form).** A line cannot be tangent to a cubic at two points, so a collapse is either a fold or a tangency combined with an end point (mu = nu^2 at S -> 0, or mu = 1 at S = 1). For s2 > 0 the end-point cases are impossible: M(a,S) = 1 forces S = 1, and an upper-branch tangency with M = N forces S = (a-2)/(2a) < 1/2. Moreover the fold equation 4aS^2 - (3a-2)S - 1 = 0 has exactly one positive root. Parametrised by the collapse value mu* = 1/(2S) (sympy):

  **s2 > 0 edge:  nu = mu*(3mu*-2)/(2mu*-1)^{3/2},  s2_hi = 3 mu*(1-mu*)/(3mu*-2),  mu* in (2/3, 1)**  (monotone; s2_hi ~ 4/(sqrt3 nu) as nu -> 0, s2_hi ~ 3(1-nu) as nu -> 1).

  **s2 < 0 edge:** for nu >= nu_A = sqrt((sqrt5-1)/2) = 0.786151 it is the Lax-Wendroff collapse s2_lo = -3(1+sqrt(1-nu^2)) with mu* = nu^2. For nu < nu_A it is the fold nu = mu*(2-3mu*)/(2mu*-1)^{3/2}, s2_lo = 3mu*(1-mu*)/(3mu*-2), mu* in [(sqrt5-1)/2, 2/3). The type change is at a_fold = -(1+sqrt5) and S_A = (1+sqrt5)/4 (sympy). For nu >= nu_A, the band at s2 = s2_lo is the single point {nu^2}. A convexity argument then shows that nothing below s2_lo is feasible.

In the exploration, a brute-force bisection on min_mu Psi reproduced s2_hi(nu) to 10 digits (nu = 0.05 ... 0.99). The fold points were exactly marginal (max|G| - 1 = O(1e-16)) and moving s2 outward by 1e-6 gave growth. The repo script checks that s2 beyond either edge (by 1e-3 relative) is unstable for every mu (Section 8).

**Algorithm (`band_1d`, identical in Python and C++).**

1. Take |nu|; if nu > 1 the band is empty. If nu = 0 the band is [0, 1] for any s2.
2. If s2 is in both closed-form ranges (Lax-Wendroff and Lax-Friedrichs), return [nu^2, 1].
3. Otherwise compute [s2_lo, s2_hi] and the collapse values mu* by bisection on the monotone fold curves; return empty outside.
4. For s2 >= 0 (resp. < 0), (mu*_hi, s2) (resp. (mu*_lo, s2)) is admissible by convexity, since it lies on the segment from (mu*, 0) to the collapse point. Starting from this interior point, find the edge of the convex sublevel set {Psi <= 0}. Use Newton from the infeasible side (monotone for a convex function), then a few probing and bisection steps.

The returned edges satisfy Psi <= 0 in floating point, so max|G| <= 1 + O(1e-16). The C++ cost is about 7 ns per call in the closed-form region and about 2 microseconds otherwise (Section 8).

**Representative values** (from `first_order.py`, full table in `tables/first_order_1d_thresholds.json`; s2 = 1 is the MEC dispersion-cancelling value):

| nu | s2_lo | s2_hi | full band s2-range | host s2-range | band at s2 = 0.5 | band at s2 = 1 |
|---|---|---|---|---|---|---|
| 0.1 | -25.0802 | 21.0788 | [-5.9850, 0.7425] | [-14.0701, 9.6000] | [0.0100, 1] | [0.0103, 1] |
| 0.2 | -13.5206 | 9.5150 | [-5.9394, 0.7200] | [-10.2261, 5.7908] | [0.0400, 1] | [0.0415, 1] |
| 0.3 | -9.6601 | 5.6472 | [-5.8618, 0.6825] | [-8.4281, 4.0340] | [0.0900, 1] | [0.0943, 1] |
| 0.4 | -7.7249 | 3.7014 | [-5.2500, 0.6300] | [-7.2880, 2.9432] | [0.1600, 1] | [0.1706, 1] |
| 0.5 | -6.5602 | 2.5223 | [-4.5000, 0.5625] | [-6.4515, 2.1671] | [0.2500, 1] | [0.2746, 1] |
| 0.6 | -5.7812 | 1.7242 | [-4.0000, 0.4800] | [-5.7774, 1.5689] | [0.3601, 1] | [0.4168, 1] |
| 0.7 | -5.2227 | 1.1409 | [-3.6429, 0.3825] | [-5.1923, 1.0829] | [0.4961, 1] | [0.6415, 0.9434] |
| 0.8 | -4.8000 | 0.6883 | [-3.3750, 0.2700] | [-4.6442, 0.6727] | [0.6817, 0.9882] | empty |
| 0.9 | -4.3077 | 0.3182 | [-3.1667, 0.1425] | [-4.0700, 0.3164] | empty | empty |
| 0.95 | -3.9367 | 0.1541 | [-3.0789, 0.0731] | [-3.7233, 0.1539] | empty | empty |

s2 = 1 is feasible iff nu <= 0.728745 (closed form: mu* = sqrt(2/3)). Figure `figures/first_order_1d_sets.png` shows A(nu) in the (s2, mu) plane and `figures/first_order_1d_feasibility.png` the domain in (nu, s2).

## 4. 2D first-order host, s2 = 0 (Theorem 3)

**Theorem.** For all (nu_x, nu_y),

  **K(nu_x, nu_y) = { (mu_x, mu_y) : mu_x, mu_y >= 0,  mu_x + mu_y <= 1,  nu_x^2/mu_x + nu_y^2/mu_y <= 1 }**

(read nu^2/mu as 0 when nu = 0; mu_d > 0 is required when nu_d != 0). K is nonempty iff |nu_x| + |nu_y| <= 1.

**Proof.** Write X = S_x, Y = S_y, sigma_d = sin(phi_d)/2 (so sigma_x^2 = X(1-X)), L = mu_x X + mu_y Y, LW = nu_x^2/mu_x + nu_y^2/mu_y. The following identity is exact (sympy, using sigma^2 = X(1-X)):

  (|G|^2 - 1)/4 = - [ (1 - LW)(mu_x sigma_x^2 + mu_y sigma_y^2) + (1 - mu_x - mu_y)(mu_x X^2 + mu_y Y^2) + mu_x mu_y (X - Y)^2 + R ],
  R = (nu_x mu_y sigma_y - nu_y mu_x sigma_x)^2 / (mu_x mu_y) >= 0.

It combines the Lagrange form of Cauchy-Schwarz, (nu.sigma)^2 = LW (mu_x sigma_x^2 + mu_y sigma_y^2) - R, with L(1-L) = mu_x X(1-X) + mu_y Y(1-Y) + (1-s)(mu_x X^2 + mu_y Y^2) + mu_x mu_y (X-Y)^2. So LW <= 1 and mu_x + mu_y <= 1 give |G| <= 1 for every phi (sufficiency).

Necessity: (phi_x, phi_y) = (pi, pi) gives |1 - 2(mu_x+mu_y)| <= 1, and (pi, 0), (0, pi) give mu_d in [0,1]. Along phi = t(xi, eta) with t -> 0, |G|^2 - 1 = t^2[(nu_x xi + nu_y eta)^2 - (mu_x xi^2 + mu_y eta^2)] + O(t^3). So diag(mu) - nu nu^T must be positive semidefinite, which is equivalent to LW <= 1.

The 1D case (mu_y = nu_y = 0) is Theorem 1. The same identity with d terms gives K_d = {mu >= 0 : sum mu_d <= 1, sum nu_d^2/mu_d <= 1} in d dimensions; a 3D spot check is in Section 8. The boundary of K computed independently by ray casting against the exact per-frequency slabs agrees with the closed form to 4e-16 (`figures/first_order_2d_K.png`).

**Boxes.** The sum constraint is worst at the upper corner and the long-wave functional is worst at the lower corner. Therefore **a box [lo_x,hi_x] x [lo_y,hi_y] lies in K iff hi_x + hi_y <= 1 and nu_x^2/lo_x + nu_y^2/lo_y <= 1**, and the other two corners are then automatically inside. Consequences:

* The previously sampled box [nu_d nt, 1/2], nt = |nu_x| + |nu_y|, is proven stable whenever it is nonempty (max_d nu_d nt <= 1/2): its lower corner has LW = 1 exactly and its upper corner has sum 1. It is empty for nu_d nt > 1/2, and it excludes the host point when nu_d > 1/2. So it is not usable at high CFL.
* The per-direction 1D bounds mu_d >= nu_d^2 have LW = 2 and are unstable (growth up to 12%/step, reproduced).
* **Recommended `box_2d(nu_x, nu_y, w_x = 1/2)`:** lo_d = |nu_d| nt and hi_d = lo_d + w_d (1 - nt^2), with w_y = 1 - w_x. The lower corner is the point of the long-wave curve with the smallest mu_x + mu_y (= nt^2), and the upper corner lies on mu_x + mu_y = 1. This box is exactly inside K for every nt <= 1 and every split w_x in [0,1]. With the default split w_x = 1/2 it always contains the host point (nu_d <= hi_d because nu_d <= (1+nt)/2). For a general split it contains the host iff |nu_d|/(1+nt) <= w_d for both directions, i.e. |nu_x|/(1+nt) <= w_x <= 1 - |nu_y|/(1+nt); in particular w_x = 1 with nu_y != 0 excludes it (correction by the independent review; the earlier text said "always"). For nu_y = 0 it gives lo_x = nu_x^2 (the 1D Lax-Wendroff bound), and w_x = 1 recovers the 1D band [nu_x^2, 1] exactly. For nu_d = 0 (stagnation in one direction) it still allows adding dissipation: [0, w_d(1-nt^2)], and [0, 1/2]^2 at full stagnation. For nu_x = nu_y and w = 1/2 it coincides with [nu_d nt, 1/2]. A box with hi_x + hi_y = 1 cannot dominate another such box in both directions, so the split w_x is a genuine design choice (e.g. more room in the shock-normal direction).
* Robustness for added dissipation: inside the box, mu_d >= nu_d (the part above the host) gives a scheme with nonnegative coefficients and row and column sums 1. With frozen nu this holds for arbitrary face-to-face variation of mu: the coefficient of the downwind neighbour is (mu_face - nu)/2 and of the cell itself 1 - sum over its faces of mu_face/2 >= 1 - hi_x - hi_y >= 0. So the update is an l1, l2 and l-infinity contraction with no frozen-coefficient argument for mu. The same holds in 1D for mu in [nu, 1] with s2 = 0.

**Dispersion in 2D.** Per-direction s2_d in [-3, 0] leaves K unchanged, because |1 + a_d S_d| <= 1 only shrinks |Im G| and the necessary conditions do not involve s2. For s2 > 0 a sufficient condition follows from writing G as the convex combination G = theta G_x + (1-theta) G_y of 1D symbols with Courant numbers nu_d/theta_d. In particular B(theta) = [nu_x^2/theta, theta] x [nu_y^2/(1-theta), 1-theta] with s2_d in [-3, 3/4(1 - (nu_d/theta_d)^2)] is stable. The exact 2D set with s2 > 0 was not computed.

## 5. Coupled first-order IMEX step (Theorem 4)

**Model** (generalises `my_checks/coupled.py`). Linearise about a uniform state (rho0, u0, p0) of the rescaled Euler equations (eps = gamma M^2 for rho0 = u0 = p0 = 1). The explicit Rusanov advective step uses the same mu on rho, q, E and the dispersion channel on the advective fluxes (q, qu, ku). It is followed by the implicit pressure subsystem: q^{n+1} = q* - (dt/(2dx eps)) delta_2 p, E^{n+1} = E* - (dt/(2dx)) delta_2(h q), E^{n+1} = p/(gamma-1) + eps q^2/(2 rho). Enthalpy h and kinetic energy are taken at the converged Picard iterate, and the implicit fluxes use collocated 2dx central differences (symbol i sin phi). In 2D the analogous 4x4 model follows `src/2d/imex1.hpp`.

**Theorem.** Let w = q - u0 rho (= rho0 u') and P = p'/(eps c), c^2 = gamma p0/(eps rho0). In the variables (rho, w, P) the amplification matrix is block upper triangular (sympy, exact for general gamma, eps, rho0, u0, p0, lambda, mu, s2):

  G = [[ g, -delta, 0 ], [ 0, A ]],   A = (I + i [[0, a],[a, u0 sigma]])^{-1} diag(g, 1 - D),

with g = 1 - D - i nu sin(phi)(1 + aS) the scalar explicit factor, D = 2 mu S, delta = i lambda sin(phi)(1 + aS), sigma = lambda sin(phi) and a = c |sigma|. The explicit step does not advect the pressure at all (P* = (1-D)P, because the explicit energy flux is purely kinetic), and the implicit step leaves rho unchanged. The matrix [[0, a],[a, u0 sigma]] is real symmetric, so (I + i ...)^{-1} is a normal contraction in the 2-norm, and diag(g, 1-D) is diagonal. Hence

  rho(A) <= ||A||_2 <= max(|g|, |1 - D|),   spectrum(G) = {g} ∪ spectrum(A).

|g| <= 1 for all phi implies mu in [0,1] (take phi = pi), hence |1-D| <= 1. So **rho(G(phi)) <= 1 for all phi  <=>  |g(phi)| <= 1 for all phi**. Necessity holds because g is an exact eigenvalue: the entropy mode (rho, w, P) = (1, 0, 0). The explicit band is therefore exact for the coupled step at every Mach number (M -> 0 included), every s2, and at stagnation (u0 = 0, any acoustic Courant number). In 2D the same holds (sympy): spectrum = {g, g (shear), acoustic pair}, with the acoustic block (I + i B)^{-1} diag(g, g, 1-D) and B symmetric after the same scaling. So the exact coupled set is K of Theorem 3, for all flow angles. As M -> 0 the acoustic eigenvalues tend to 0, so the coupled band is Mach-uniform rather than merely bounded.

Verification: random points of the band with M log-uniform in [1e-6, 1] and s2 over the whole feasible range, stagnation with c dt/dx up to 1e6, 2D at angles 0..90 deg and M = 1 ... 1e-6. A direct conservative-variable 3x3/4x4 eigenvalue computation agrees with the block formula to ~1e-14 for M >= 1e-3 (Section 8). For M << 1e-3 only the block form is used, because the conservative matrices are ill-conditioned (entries ~1/M^2).

**Power-boundedness.** The theorem is the von Neumann (spectral radius) condition. G is non-normal (a 3x3 or 4x4 system), so uniform boundedness of G^n is not implied by it and is not proven here. Numerically, sup_n ||G^n||_2 in the (rho, w, P) basis (n up to 40/eps^2 with phi = eps and pi - eps, eps down to 1e-3, band edges included) is at most 4.67 (M = 1, mu = 1, phi -> pi) and 1.24 for M <= 1e-2. These values come from phi near 0 and pi only. An independent scan over the whole phi range confirms the overall maximum 4.67 (4.668), but for M <= 1e-2 it gives up to 1.40, at nu = 0.99, mu = nu^2, phi = 1.55 (1.40 also at M = 0.1). It saturates as eps -> 0, so there is no secular growth, consistent with a uniformly diagonalisable G (the entropy and acoustic eigenvalues stay separated, proportional to sigma). This is evidence, not a proof.

**Production setting: R_p lagged Picard iterations.** `imex1.hpp` runs `picard = 2`. Each iteration solves for p with h(p^{(k-1)}, rho*) and k(q^{(k-1)}) lagged, and starts from p^{(0)} = p^n and q^{(0)} = q*. The linearised iteration is a scalar recursion in Fourier space:

  p^{(k)} = beta + kappa p^{(k-1)}  (k >= 2),  p^{(1)} = beta + gamma kappa p^n,  kappa = -i u0 sigma/(1 + a^2),  |kappa| <= M/2,

so p^{n+1} = (1 - kappa^K) p_inf + kappa^{K-1} gamma kappa p^n. This closed form matches a direct conservative implementation of the code's iteration to 3e-15. The entropy mode is still an exact eigenvector (mu outside the band is still unstable), but the acoustic block changes at O(M^2):

* R_p = 1, 3, 4 and the converged iteration: stable on the whole band [nu^2, 1] (nu in [0.02, 0.99], M in [1e-6, 1]; max(rho-1) at round-off).
* **R_p = 2: unstable in a thin sliver below mu = 1 for nu > 0.770867 at near-sonic Mach numbers** (worst at M = 1, phi ~ 2.9, i.e. wavelength ~2.2 cells). At mu = 1 the growth starts at M ~ 0.97 (nu = 0.8), 0.9 (nu = 0.9) and 0.85 (nu = 0.99), and is zero to round-off for M <= 0.8. So the low-Mach regime the all-Mach scheme targets is unaffected. Largest stable mu (1D): 0.999986 (nu = 0.78), 0.999863 (0.8), 0.999101 (0.85), 0.997860 (0.9), 0.996306 (0.95), 0.994919 (0.99). For nu >= 0.996 even the host mu = nu is unstable at M = 1, and for nu >= 0.998 no mu is stable. In 2D the corner sum has to be capped at all CFL numbers when M ~ 1; the worst case is grid-aligned flow with all extra dissipation transverse. Largest stable sum: 0.99983 (nt = 0.05), 0.99937 (0.1), 0.99803 (0.2), 0.99600 (0.4), 0.99518 (0.6), 0.99478 (0.9), 0.99469 (0.99). The growth again starts only at M ~ 0.85-0.9 and vanishes for M <= 0.8.
* **Confirmed on the unmodified production code.** A scratch driver calls `imex1d::step` with `-DMEC_LFFLOOR=1.11` (mu = 0.999), periodic, N = 256, M = 1, CFL 0.9, 1e-6 noise. With picard = 2 the pressure perturbation grows at 1.9e-3 to 2.4e-3 per step (predicted 2.19e-3) until the run breaks down by step 5000. With picard = 3 (and 20) it decays.
  The reproducible version is `tests/production/check_production.py`. It runs the same code on one Fourier mode (N = 32, k = 15, phi = 2.945). The one-step 3x3 matrix measured from the code by central differences, extrapolated to zero amplitude, matches `coupled_cons_1d` (lagged Picard) to 2.7e-9 relative. Spectral radius: picard = 2 gives 1.002006129 from code and model; picard = 3 gives 0.994427989 (code) vs 0.994427991 (model). A 3000-step nonlinear run grows by 1.002006479 per step.
  At finite amplitude the code differs from the linear model by an amount proportional to the amplitude. This comes from the kinks of the Rusanov speed max(|u_L|, |u_R|) and max|u|; it is not a model error.
  The prototype operator applies the cap automatically when picard = 2 (`host1d/ldo1d.hpp`, `Params::picard2_cap`). `experiments/verify_prototype.py` check 5 runs 1e-6 noise on a uniform M = 1 flow at nu = 0.9 with the Lax-Friedrichs dose for about 4270 steps. Uncapped it grows to 1.7e-4; capped, or with picard = 3, it decays to 8e-9.
* Conservative rules for the prototype (verified on fine grids, Section 8): **mu <= mu_cap_picard2_1d(nu) = (nu <= 0.77 ? 1 : 0.994)** in 1D, and **hi_x + hi_y <= sum_cap_picard2_2d(nt) = 1 - min(0.006, 0.0125 nt)** in 2D (`box_2d(nu_x, nu_y, w_x, sum_cap)`). Alternatively run 1 or 3 Picard iterations, or converge Picard (for M <= 1; at supersonic M see the last item of this section). See `figures/first_order_coupled.png` and `tables/first_order_picard2_caps.json`.
* **Validity of these caps: s2 = 0 (independent review).** The R_p = 2 analysis above, the caps and their verification all use s2 = 0. With the dispersion channel the sliver changes:
  - For s2 in [-2, 0] the rules above stay valid (reviewer check: nu in [0.05, 0.997], mu in [nu^2, cap], 29 Mach numbers in [1e-6, 1]; max(|lambda|^2 - 1) = 2e-14).
  - Near the ends of the full-band range it grows. s2 = -3 makes mu = 1 unstable for nu > 0.6455, with largest stable mu 0.9926 at nu = 0.77, 0.9915 at 0.78 and 0.963 at 0.97. For example |lambda|^2 - 1 = 2.8e-2 at nu = 0.77, s2 = -3, mu = 1, M = 1.
  - At the positive end, mu = 1 becomes unstable for nu > 0.7603 (s2 = 0.1), 0.7504 (0.2) and 0.7412 (0.3).
  - These were confirmed with the agent's own block model and with a literal nonlinear grid implementation of the imex1.hpp step.
  - With R_p = 1, 3 or 4 every sampled point of the product set [nu^2, 1] x [s2_full_min, s2_full_max] stays stable (20 nu in [0.05, 0.99], 5 s2 values, 3 mu values, 19 Mach numbers; max 9e-14).

  So with picard = 2, either keep s2 in [-2, 0] or use 1, 3 or converged Picard iterations (for M <= 1).
* **Supersonic Mach numbers and the conservative energy update (round-1 review; `learned/SPEC.md` section 4.1).** Everything above uses the reassembly energy update of `imex1.hpp` (ce=0) and M <= 1. With a fixed number of lagged Picard iterations the product set [nu^2, mu_hi] x [s2_lo, s2_hi] is stable only below a Mach-dependent face Courant number nu*(M) (linearised `ldo1d::step`, 7 x 7 grid of the product set plus the host point, 721 wave numbers; one-step Fourier matrices of the C++ agree with the model to 9e-9 for M >= 0.1):
  - ce=0, 3 iterations: nu* = 1 up to M = 2.3, then 0.977 (2.5), 0.931 (3), 0.877 (5), 0.853 (20);
  - ce=1 (the host fix), 3 iterations: nu* = 1 up to M = 1.55, then 0.991 (1.57), 0.952 (1.65), 0.862 (2), 0.787 (3), 0.746 (10), 0.7425 (1000). At nu = 0.95, M = 2 the step grows by 11% per step even at the host dose; rptwoshocks (far-field M = 5.35) runs with L1(rho) = 0.054 at CFL 0.8 but 1.24 at CFL 0.9;
  - ce=0, 2 iterations with the cap: 0.994 up to M = 1.01, then 0.708 (1.1), 0.603 (1.5), 0.561 (2), 0.520 (5), 0.514 (20), so the cap holds for M <= 1 only;
  - ce=1, 2 iterations: unstable even at subsonic M on the capped band with s2 = 0 (nu* = 0.62 at M = 0.85, 0.55 at M = 1);
  - 1 iteration: unstable at M = 1.5 already at nu = 0.5.
  The converged iteration (row 7 of the summary table) is stable at every M. `host1d/ldo1d.hpp` therefore limits the time step to nu <= nu_limit(M) at every face (the Mach guard; on by default with the host fix, nu_limit = 1 up to M = 1.5, linear to 0.7 at M = 2, 0.7 beyond) and refuses ce=1 with picard != 3.

## 6. Scope and caveats

* All statements are linear and use frozen coefficients (constant nu, mu, s2, background state), periodic Fourier modes and exact arithmetic. The positivity rescaling and the limiters of the host are not part of the analysis.
* Variable face-wise mu (frozen nu) is covered rigorously only for the monotone part: mu_d >= nu_d inside the band or box with s2 = 0 (Section 4, "Robustness for added dissipation"). For mu below the host (anti-dissipation down to the long-wave limit) only the frozen-coefficient statement holds. In the interior of the band the schemes are strictly dissipative (|G|^2 <= 1 - c S), so classical frozen-coefficient theory applies to smoothly varying coefficients; this is not claimed here as a proof. The lower edges themselves (mu = nu^2, the LW curve) are marginal for long waves, as Lax-Wendroff is.
* The coupled theorem needs the same diffusion number on rho, q and E, and the dispersion channel applied to the advective flux vector, as in the host code. It is the von Neumann condition; power-boundedness is only checked numerically (Section 5).
* gamma = 1.4 enters only the Picard-lag analysis (kappa_1 = gamma kappa). Theorems 1-4 do not depend on gamma.

## 7. C++ header and test

`bands_first_order.hpp`, namespace `ldo::bands1`, is header-only C++17 with no dependencies:

| function | meaning |
|---|---|
| `Band band_1d(nu, s2 = 0)` | exact [mu_min, mu_max] (`ok = false` if empty) |
| `mu_min_1d`, `mu_max_1d`, `feasible_1d` | convenience wrappers (NaN if empty) |
| `S2Range s2_range_1d(nu)`, `s2_min_1d`, `s2_max_1d` | feasible s2-range and collapse values mu* |
| `s2_lw_min/max`, `s2_lf_min/max`, `s2_full_min/max` | closed-form thresholds |
| `psi_1d(mu, nu, s2, val, S*)` | exact Psi (stable iff val <= 0) |
| `Box2D box_2d(nu_x, nu_y, w_x = 0.5, sum_cap = 1)` | recommended 2D per-direction intervals |
| `in_K2(mu_x, mu_y, nu_x, nu_y, tol)` | exact 2D membership |
| `mu_cap_picard2_1d(nu)`, `sum_cap_picard2_2d(nt)` | conservative caps for the 2-Picard production host |
| `map_unit(t, lo, hi)` | network output t in [0,1] -> lo + t (hi - lo) |

Suggested use per face: compute nu (and nu_x, nu_y in 2D) from the frozen material speeds. Choose s2 inside [s2_full_min, s2_full_max] for an uncoupled product parametrisation, or inside [s2_min_1d, s2_max_1d] with the exact band. Then set mu = map_unit(t, band.lo, band.hi), capped by mu_cap_picard2_1d if picard = 2.

`tests/test_bands_first_order.cpp` checks every row of the JSON tables against the header (bands, thresholds, boxes, caps). It re-verifies stability by brute force in C++ (1500 random (nu, s2) with both edges and an interior point; 200 random 2D boxes), checks edge cases (nu = 0, nu = 1, nu > 1, stagnation, w_x = 1 recovers 1D) and times the calls. Output of the last run: Section 8.

## 8. Verification record

Last full run: `python learned_dissipation/bands/first_order.py`, seed 20261128, 271 s, all 15 checks PASS. Raw numbers are in `tables/first_order_verification.json`. Frequency grids: 1D uses 20801 points with phi from 1e-9 to pi - 1e-9 (log-clustered at both ends, plus 0 and pi). 2D uses a 135331-point tensor grid (both signs of phi_y, log-clustered) plus a polar fan at the origin, with Nelder-Mead refinement for the outside points. Tolerance: max|G| <= 1 + 1e-12.

| check | result |
|---|---|
| symbolic proofs (sympy) | 23 / 23 identities verified (list printed by the script) |
| 1D inside: 3000 random feasible (nu, s2), mu = mu_min, mu_max and a random interior point (s2 up to +-60, including s2 = 0 and [-3,3]) | max(max\|G\|-1) = +2.2e-16 |
| 1D outside: mu_min - 1e-3 max(mu_min, 0.01) and mu_max (1 + 1e-3); 3000 points | min(max\|G\|-1) = +6.5e-10 (median 2.5e-4) |
| 1D outside, offset 1e-4 | min(max\|G\|-1) = +6.2e-12 (median 2.5e-5). Growth is quadratic in the offset at the Lax-Wendroff edge, where the contact is at S -> 0 |
| 1D infeasible s2 (1e-3 beyond s2_lo or s2_hi; 98 nu; 801 mu each) | min over mu of max(\|G\|^2-1) = +5.8e-4 |
| closed-form thresholds (LW, LF, host) vs brute-force bisection, nu = 0.1 ... 0.9 | all within the resolution set by the order of contact (max ratio 0.21). Host and lower-LW thresholds agree to ~1e-7. Upper LW agrees to 4e-4 because the growth is ~delta^3 there |
| 2D inside: random points of K (on both boundary pieces) for 120 random (nu_x, nu_y) | max(max\|G\|-1) = 0.0 |
| 2D: corners of box_2d with random split w | max(max\|G\|-1) = +2.2e-16 |
| 2D: corners of [nu_d nt, 1/2] when nonempty | max(max\|G\|-1) = +2.2e-16 |
| 2D outside: long-wave curve scaled by 1 - 1e-3 (69 points) / sum line scaled by 1 + 1e-3 (87 points) | min growth +5.3e-10 / +2.0e-3 |
| 2D: per-direction 1D bound mu_d = nu_d^2 | growth up to 0.12 per step (unstable) |
| 2D: ray-cast numerical boundary vs closed form (6 cases x 90 rays) | max distance 3.9e-16 |
| 3D spot check of the d-dimensional box (40 random nu, 35^3 grid) | max(max\|G\|-1) = +4.4e-16 |
| coupled 1D, Picard-converged, inside: 1500 random (nu, s2) x 3 mu, M log-uniform in [1e-6, 1] | max(rho-1) = +2.2e-16 |
| coupled 1D, stagnation (nu = 0, c dt/dx = 1e-2 ... 1e6) | max(rho-1) = 0 |
| coupled 1D outside (same offsets as 1D) | min(rho-1) = +1.2e-9 |
| coupled 1D: direct conservative 3x3 eigenvalues vs block formula (M in [1e-3,1]) | max \|diff\| = 1.9e-14 |
| coupled 1D Mach table (nu = 0.1..0.99, s2 in {0, full-band max, -3}, M = 1 ... 1e-6, 7 mu) | max(rho-1) = +2.2e-16 |
| transient growth sup_n \|\|G^n\|\|_2 in the (rho, w, p/(eps c)) basis, n up to 40/eps^2, phi = eps, pi - eps, eps down to 1e-3, band edges included | max 4.67 (M = 1, mu = 1, phi -> pi); 1.24 for M <= 1e-2. Saturates as eps -> 0, no secular growth |
| lagged Picard: closed form vs direct iteration of the code's linearised Picard loop | max \|eig diff\| = 6.3e-15 (1D), 4.5e-15 (2D) |
| R_p = 1, 3, 4 over nu in [0.02, 0.99], mu in [nu^2, 1], M in [1e-6, 1] | max(rho-1) = +2.2e-16 |
| R_p = 2, same scan | max(rho-1) = +9.5e-3 (nu = 0.99, mu = 1, M = 1) |
| R_p = 2 measured caps | 1D: 1 (nu <= 0.77), 0.999986 (0.78) ... 0.994919 (0.99), 0.994703 (0.996). Host unstable for nu >= 0.995 at M = 1. 2D corner sum: 0.999831 (nt = 0.05) ... 0.994688 (0.99) |
| conservative caps mu_cap_picard2_1d, sum_cap_picard2_2d (1D: 400 nu x 3 mu x 25 M; 2D: 11 nt x 6 angles x 5 splits x 5 points x 9 M) | max(rho-1) = +2.2e-16 (1D and 2D); below every measured cap |
| coupled 2D, converged: box corners + random points of K, angles 0, 15, 30, 45, 60, 90 deg, 3 CFL, M = 1 ... 1e-6 | max(rho-1) = 0.0 |
| coupled 2D outside (box corners scaled by 1 -+ 1e-3) | min(rho-1) = +7.7e-8 |
| production code (unmodified `imex1.hpp`, picard = 2 vs 3, mu = 0.999, nu = 0.9, M = 1) | picard = 2: growth 1.9e-3 to 2.4e-3 per step (predicted 2.19e-3), breakdown by step 5000; picard = 3: decays |

C++ test (`g++ -std=c++17 -O2 -Wall -Wextra`, no warnings; also clean with `-Wpedantic -Wshadow`):

```
[1] rows           3315 rows (2054 feasible): max |C++ - Python| = 9.99e-16
[1] rows_adapted   2079 rows (2079 feasible): max |C++ - Python| = 3.00e-15
[2] thresholds      101 rows: max relative |C++ - Python| = 9.83e-16
[3] 2D boxes        231 rows: max |C++ - Python| = 0.00e+00
[4] Picard-2 caps: max(header cap - measured cap) = 0.00e+00 (1D), -4.56e-04 (2D)  (<= 0 required)
[5] 1D brute force (1500 (nu,s2), 20803 phi): inside max(max|G|-1) = +2.22e-16; outside min(max|G|-1) = +6.26e-10
[6] 2D brute force (200 boxes, 63938 phi points): corners max(max|G|-1) = +4.44e-16; outside min = +1.78e-07
[7] edge cases checked
[8] cost per call: band_1d full-band region 7.2 ns, band_1d iterative region 2116 ns, box_2d 3.0 ns
ALL CHECKS PASSED (0 failures)
```

At the exact feasibility edges (s2 = s2_lo or s2_hi) the band collapses to the point mu*. There the edges have square-root sensitivity, so Python and C++ may disagree about feasibility in the last bit. The adapted table therefore stops at t = 0.001 and 0.999, and the exact edges are compared through the thresholds table.
