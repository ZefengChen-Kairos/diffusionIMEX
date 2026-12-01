# Learned dissipation operator (LDO) for all-Mach IMEX finite-volume schemes

A per-interface dissipation level, chosen by a small network, that can **add** dissipation where it is needed
(shocks, stagnation, post-shock noise) and **remove** it where it is not (smooth flow, contacts), while the
properties that matter are guaranteed by construction rather than by training:

| property | how it is guaranteed |
|---|---|
| conservation | the operator only changes the interface flux |
| fully discrete linear stability | the network output is mapped into the **exact** stable band of the host, coupled IMEX step included (`bands/`) |
| density bounds / positivity | Zalesak FCT: the part below the host's dissipation is limited by one factor per face |
| asymptotic preservation | the dissipation is scaled by material speeds and dx/dt only, never by c/sqrt(eps); the band does not depend on eps |
| energy conservation of the host | conservative energy update + converged pressure solve (host fix, see below) |

This directory is a research prototype that follows the review of the MEC paper
("Learning dissipation and dispersion: a modified-equation constraint for all-Mach IMEX finite-volume schemes").
It starts with the 1D first-order host, where everything can be checked exactly, before the second-order host,
2D and the multiphase TV-IMEX solver.

## The operator (first-order host)

At each face, with lambda = dt/dx and the host Rusanov speed s = max(|u_L|, |u_R|):

    F = 1/2 (f_L + f_R) - 1/2 s_eff (U_R - U_L),     mu = lambda * s_eff,     nu = lambda * s

* exact fully discrete stable band of the forward-Euler host: **mu in [nu^2, 1]**
  (mu = nu^2 is Lax-Wendroff, mu = nu the Rusanov host, mu = 1 Lax-Friedrichs);
  the linearised **coupled** IMEX step (implicit pressure included) has exactly the same band, proven for converged
  Picard at every Mach number and checked for 1, 3 or 4 lagged Picard iterations at M <= 1 (`bands/FIRST_ORDER.md`);
  at supersonic M a fixed number of lagged iterations is stable only below a Mach-dependent face Courant number
  (the Mach guard below);
* with the upstream default of **2 lagged Picard iterations** a thin sliver just below mu = 1 is unstable at
  near-sonic Mach numbers for nu > 0.77 (about 0.4% growth per step at nu = 0.9, mu = 1, M = 1).
  The operator then caps the upper edge at `mu_cap_picard2_1d(nu)` (0.994 for nu > 0.77) automatically.
  The host fix below uses 3 Picard iterations, stable on the whole band for M <= 1.5;
* **Mach guard** (round-1 review, `learned/SPEC.md` section 4.1): with the host fix (ce=1, 3 Picard iterations) the
  coupled step is stable on the whole (mu, s2) product set only for nu <= nu*(M): 1 up to M = 1.55, 0.862 at M = 2,
  0.746 at M = 10, 0.7425 as M -> inf (nu = 0.95 at M = 2 grows by 11% per step even at the host dose). `run()` limits
  dt so that nu <= nu_limit(M) at every face (1 up to M = 1.5, linear to 0.7 at M = 2, 0.7 beyond); this binds only
  where M > 1.5 and nu > 0.7, so no stored result changes. ce=1 with 2 Picard iterations is unstable even at subsonic
  M and is refused; the 2-Picard cap holds for M <= 1 only (opt-in guard `mguard=1` on the upstream path);
* the dose is a level `a in [-1, 1]` (a network outputs it through tanh):
  `a = -1 -> nu^2`, `a = 0 -> nu` (the host, reproduced bit for bit), `a = +1 -> 1` (or the Picard-2 cap),
  linear in between;
  at stagnation (nu = 0) the band is [0, 1], so dissipation can still be added there;
* where `a < 0` (less dissipation than the host) the difference is an anti-diffusive flux limited by Zalesak FCT on
  density, with the same factor applied to all components, so the effective level stays inside
  [mu_target, nu], i.e. inside the band.

Dose policies: `host` (a = 0), `lw` (a = -1, i.e. Lax-Wendroff + FCT), `lxf` (a = +1), `const` (any a), `ev`
(entropy viscosity of Guermond et al., mapped into the band), and `net` (round 1 of the learned dose, `learned/`):
a 8-32-32-2 network maps 8 dimensionless face features to the level a and a dispersion coefficient s2 inside the
product set [nu^2, mu_hi] x [-3, 3/4 (1 - nu^2)] of the exact joint set. The dispersion term -(1/6) s2 B2 is part of
the anti-diffusive flux, so the FCT limits it too, and the effective pair stays admissible (convex combination).
`s2=<value>` adds a constant dispersion coefficient to the other doses; `s2=0` (default) reproduces them bit for bit.

## Admissible sets (`bands/`)

Exact fully discrete (von Neumann) admissible sets for the dissipation and dispersion channels, with closed forms,
tables, figures and C++ headers. Two agents derived them and a third reviewed them independently; that review
re-derived every formula and brute-forced every region.

**First-order host** (`bands/FIRST_ORDER.md`, `bands_first_order.hpp`, namespace `ldo::bands1`; proven unless stated):

* 1D: |G|^2 - 1 = 4 S f(S), so the scheme is stable iff nu^2 <= mu <= 1.
  With the dispersion channel s2 (correction c s2 B2, c = -1/6) the joint set in (mu, s2) is convex.
  The full band [nu^2, 1] holds for every s2 in [-3, 3/4 (1 - nu^2)] (exact range slightly wider), so dissipation and
  dispersion can be chosen independently on this product set.
  MEC's dispersion-cancelling value s2 = 1 is feasible only for nu <= 0.7287.
* 2D: the exact set is K = {mu_x + mu_y <= 1, nu_x^2/mu_x + nu_y^2/mu_y <= 1}. Applying the 1D lower bound per
  direction (mu_d = nu_d^2) is unstable (up to 12% growth per step). `box_2d` returns a stable product box.
* Coupled IMEX step: the step is block triangular after a change of variables, so the explicit band is exact for the
  coupled step at every Mach number. This holds in 1D and 2D, with s2 != 0 and at stagnation.
  Power-boundedness of the non-normal step matrix is checked only numerically: transient growth is at most 4.67.
* Two lagged Picard iterations (`imex1.hpp` default): the unstable sliver above.
  It was confirmed on the unmodified host code (`bands/tests/production/check_production.py`).
  The caps are valid for s2 in [-2, 0] only. Near the ends of the s2 range the sliver is larger, so a
  dispersion channel needs 1, 3 or converged Picard iterations.

**Second-order hosts** (`bands/SECOND_ORDER.md`, generated `bands_second_order.hpp`, namespace `ldo::bands2`).
The tableaux are SSP2(3,3,2) and LSDIRK2, and the channels are:
- the multiplier m_h of the reconstructed-jump Rusanov dissipation (host 1);
- an added cell-jump diffusion number mu_l (host 0);
- the dispersion channel s2.

* Explicit subsystem (proven): both stability regions {|P| <= 1} are convex, so every admissible set is convex and a
  box is admissible iff its corners are. At mu_l = 0 the band is [m_lo(nu), r/(2 nu)] with r = 4.52 (SSP2(3,3,2)) or 2
  (LSDIRK2), e.g. [0.0288, 5.65] and [0.0809, 2.5] at nu = 0.4. The exact lower edge is 1024/729 times the long-wave
  estimate for small nu. s2 in [0, 6] never shrinks the region.
* Coupled step (numerical): the explicit region is **not** stable in the coupled step. There are four exceptions:
  - E1: SSP2(3,3,2) at M <~ 0.1, the upper edge drops to about 0.88 r/(2 nu);
  - E2: the lower edge rises at M ~ 0.3-1;
  - E3: the LSDIRK2 host itself (centred slopes) is unstable from nu* = 0.7573 on, first near M = 0.46,
    and at nu = 0.9 over M ~ 0.35-1;
  - E4: the explicit SSP2(3,3,2) box is unstable at stagnation.
  `Model::Coupled` boxes are coupled-safe (numerically verified for M in [1e-6, 1], s2 in [0, 1], both slope limits).
  They are valid up to nu = 1 (SSP2(3,3,2)) and nu = 0.77 (LSDIRK2).
  The code's one-step Fourier matrices match the linear model to 4e-9 (hosts) and 9e-8 (E1) after extrapolation to
  zero amplitude. E1 and E3 are reproduced on the unmodified host code.
* The multiphase TV-IMEX code runs LSDIRK2 at CFL 0.1 by default, far from E3.

Corrections from the independent review, all applied:
- the Picard-2 caps hold for s2 in [-2, 0] only;
- the LSDIRK2 host threshold is nu* = 0.7573, not 0.80;
- `box_2d` contains the host point only for |nu_x|/(1+nt) <= w_x <= 1 - |nu_y|/(1+nt), which includes the default
  w_x = 1/2;
- `box(LSDIRK2, ., nu_max)` returned invalid; fixed, and the box is now valid on [0, nu_max];
- the transient growth for M <= 1e-2 is 1.40, not 1.24.

Not analysed yet:
- the exact 2D joint set with s2 > 0 (only a sufficient condition);
- M > 1 for the second-order hosts and in 2D (the first-order 1D limits were measured in round 1, see the Mach guard);
- the second-order host in 2D;
- minmod's one-sided slopes;
- the multiphase code's dissipation on kinetic-energy jumps.

## Host fix

The upstream first-order host is not energy conservative: after the Picard loop it rebuilds
E = p/(gamma-1) + k(q) instead of applying the conservative energy update. The prototype adds, as options:

* `ce=1`: conservative energy update E = E* - dt/(2dx) [(h q)_{i+1} - (h q)_{i-1}] with the final momentum, p from the EOS;
* `jacobi=1 warm=1`: Jacobi-preconditioned, warm-started GMRES for the pressure system;
* `picard=3`: three Picard iterations.

All three are needed together. `ce=1` alone pushes the unconverged GMRES residual (RP0) or the Picard defect
(supersonic smooth flow at CFL 0.95 with heavy dissipation) into the pressure, which then hits its floor.
With the full fix, mass, momentum and energy are conserved to round-off on every periodic test,
and RP0 runs in about 5 s instead of about 60 s (all solves converge at the suite's CFL 0.4; at CFL 0.9-1 the GMRES of
RP0 and the p0 = 1e5 contact still hits its iteration cap with the default tolerance 1e-10 and restart 30).

## First results (1D, non-learned doses)

`experiments/results/suite_1d.md` (N = 400 unless stated, L1(rho), gain over the uncorrected upstream host).
`MEC` is the published learned correction on the same host; `LW-FCT` and `EV-FCT` are this operator with a = -1 and
with entropy viscosity, both with the host fix.

| test | MEC | host fix only | LW-FCT | EV-FCT |
|---|---|---|---|---|
| Sod / Lax | +25% / +42% | +2% / +3% | +37% / +48% | +34% / +46% |
| Toro 3 / 4 / 5 | +41% / +41% / +31% | +4% / +4% / +5% | +51% / +50% / +54% | +51% / +49% / +54% |
| moving Sod / blast (N=800) | +38% / +36% | +5% / +0% | +53% / +59% | +52% / +59% |
| RP0 (1e5:1 contact) | +65% | +0% | +69% | +69% |
| colliding streams (local Rusanov, no GLF) | -8% | +77% | +81% | +77% |
| double rarefactions (u = -+2 / -+1) | +16% / +8% | +7% / +7% | +29% / +25% | +29% / +24% |
| smooth, CFL 0.95, N = 100 / 400 | +97% / +99% | 0% | +76% / +93% | same as LW |
| smooth, CFL 0.4, N = 100 / 400 | +75% / +79% | 0% | +87% / +97% | same as LW |
| contact, p0 = 1 / 1e5 | +70% / +64% | 0% | +67% / +67% | +67% / +67% |
| colliding pulses (acoustic control) | +1% | 0% | +1% | +1% |

Observations:

* The provably safe classical baseline (Lax-Wendroff + FCT inside the exact band, with the host fix) beats the
  published learned correction on every test except the CFL-0.95 smooth test and the p0 = 1 contact.
  The learned operator therefore has to be measured against LW-FCT, not against the host.
* At CFL 0.4 LW-FCT is second order on the smooth test (orders 1.74, 1.85); MEC is first order there (0.93, 0.97),
  because its dose stays below the Lax-Wendroff corner.
* MEC's advantage at CFL 0.95 (about 9x smaller error than LW-FCT) comes from its dispersion channel;
  LW-FCT also clips smooth extrema (FCT) and terraces in long-time smooth transport.
* LW-FCT overshoots more at the strongest shocks (Toro 3/4/5: 5-6% of the density range against 0.1% for the host).
* The entropy-viscosity sensor adds almost nothing over LW-FCT in 1D: in smooth flow it selects Lax-Wendroff,
  and at shocks the FCT limiter already does the work.
* The host fix alone removes most of the colliding-streams error: it came from energy non-conservation
  on the stagnation plateau, not from dissipation.

## What the learned dose should do next

Start from LW-FCT (a = -1) rather than from the host, and learn the corrections the classical operator lacks,
each inside an exact admissible set:

1. a dispersion channel in smooth regions, inside the joint (mu, s2) set: for the first-order host the product set
   [nu^2, 1] x [-3, 3/4 (1 - nu^2)] (`bands1::band_1d`, `s2_full_min/max`), with 3 Picard iterations;
2. relaxing the FCT bounds at smooth extrema (to remove clipping and terracing);
3. adding dissipation (a > 0) at the strongest shocks to remove overshoots.

The network is trained through a differentiable twin of exactly this operator (`learned/twin.py`). Round 1 (items 1
and 3: the level a and the dispersion channel s2) is specified in `learned/SPEC.md` and implemented in both codes;
`learned/golden_test.py` checks that they agree: initial data bit for bit, every step from the C++ trajectory to
3.7e-16 (rho) and 2.6e-13 (q, E, p at the GMRES tolerance 1e-14), per-face dumps to 5.6e-15, the s2 term's Fourier
symbol to 1.2e-15, the one-step 3x3 Fourier matrices against the linear model, and the gradients against finite
differences. Item 2 (FCT bound relaxation at smooth extrema) is round 3's `fctrelax=<kappa>` (`learned/SPEC.md`,
section 13; off by default).

**Round 1 result** (`learned/ROUND1.md`, reviewed independently):

* **Pipeline:** the training pipeline is correct. The gain comes from the dispersion channel, not from learning.
* **Non-learned control:** S2MAX is LW-FCT with s2 = 0.75 (1 - nu^2) at every face (`dose=lw s2=0.75`). Its
  geometric mean of L1(rho) / L1(LW-FCT) over the 21 suite cases is 0.735 (MEC: 1.053). It is better than LW-FCT on
  19 cases and better than MEC on 18.
* **Networks:** neither trained network is adopted.
  - R1 (trained from LW-FCT) ends near that constant corner on most faces and is 1.5% worse than it (suite
    geometric mean). On the M = 5.35 colliding streams, which are out of its training distribution, it is 35% worse
    than LW-FCT.
  - R2 (trained from the corner) learned to add dissipation behind strong shocks. It reduces the colliding-streams
    error by 17-60% relative to S2MAX at every tested N (100-1600, cfl 0.4) and CFL (0.2-0.9, N = 400). Elsewhere
    its gains depend on the CFL, and it is 10-19% worse than S2MAX on Toro5 at N >= 800.
* **Positivity:** the whole LW-FCT family, both networks included, hits the pressure floor on the colliding streams
  at cfl <= 0.3. The density-only FCT does not prevent it.
* **Round 2:** the plan (exact joint set beyond the corner, a positivity bound, harder and longer training
  problems, held-out selection) is at the end of `learned/ROUND1.md`; its results follow.

**Round 2 result** (`learned/ROUND2.md`, reviewed independently):

* **Pressure positivity:** the method of arXiv:2608.15837 (sections 3.4-3.5) with a conservative floor relaxation
  (`pos=1 prelax=1`, the round-2 host).
  - It conserves mass, momentum and energy exactly and clips nothing.
  - On 495 near-vacuum and strong-shock stress runs it has no hard failure and no runaway in cells with matter;
    the method alone has 29 hard failures.
  - LeBlanc L1(rho) is 4.3e-3, against 7.1e-3 for round 1.
* **Exact joint set:** the network's output mapping (`map2=1`) reaches beyond round 1's corner into the exact
  admissible set (s2 up to 1.45 (1 - nu^2), mu on the whole exact band). The best constant on it (`s2f=0.85`) gives
  0.968 of S2MAX.
* **Network:** chosen on problems disjoint from the suite.
  - Suite (21 cases): 0.927 of S2MAX and 0.681 of LW-FCT. Contacts gain 22 %, and Lax, MovingSod, Toro3 and Toro4
    4-8 %; CollidingStreams loses 8 % and smooth flow at N = 400 4-9 %.
  - On a different mix of problems (held out for earlier checkpoints of the same run) it equals S2MAX. On
    well-resolved smooth flow, the extra dissipation that its larger dispersion coefficient needs costs up to a factor
    2.
  - It is not adopted as a general replacement for S2MAX. Next: resolution-aware training, dissipation behind strong
    shocks, and the FCT relaxation at smooth extrema.

**Round 3 result** (`learned/ROUND3.md`, reviewed independently):

* **Diagnosis.** In round 2 the level channel had no gradient below the frontier, well-resolved smooth flow was rare
  in the data, and the objective did not reward dissipation behind strong shocks.
* **Network r3** (live level channel, single low modes and stagnation problems in the data):
  - suite 0.919 of S2MAX (round 2: 0.927);
  - smooth flow at N = 400, cfl 0.4: 0.926 (round 2: 1.090);
  - CollidingStreams 1.056 (round 2: 1.076).

  The level still sits on the frontier, and a warm start from round 1's R2 loses R2's shock dissipation within 50
  iterations.
* **Noise:** with three seeds per recipe, the round-3 recipe beats round 2's for every seed on the suite (0.911-0.919
  against 0.925-0.927 of S2MAX), on smooth flow and on CollidingStreams, and loses for every seed on the contacts.
  Seed-to-seed differences of single runs are up to 0.8 %.
* **FCT bounds relaxed at smooth extrema** (`fctrelax=0.25`, `learned/SPEC.md` section 13, off by default). The
  relaxation acts only where the curvature is smooth (MOOD-like ratio test).
  - S2MAX gains 2.9 % on the suite (8 % on smooth flow, 3.6 % on Toro3 and Toro4), with nothing measurable lost
    elsewhere.
  - Without the ratio test the relaxation is unstable behind shocks.
  - A network trained on the relaxed host (r3x) beats S2MAX on the smooth suite cases on average (0.954, against 1.024
    for r3). It still loses up to 4 % at cfl 0.95 and 4-18 % on the well-resolved waves at N = 200, and it keeps less
    of the contact gain. On the relaxed host r3 as trained (0.936 of S2MAX) is still the better network.

## Layout

    bands/FIRST_ORDER.md, SECOND_ORDER.md     derivations, proofs, verification, review notes
    bands/first_order.py, second_order.py, coupled_second_order.py   generate tables/, figures/ and the headers
    bands/bands_first_order.hpp, bands_second_order.hpp              header-only C++17 band and box functions
    bands/tests/           C++ tests of the headers; production/ cross-checks the models against the host code
    host1d/ldo1d.hpp       the operator, FCT, dose policies and host fix on the first-order IMEX host
    host1d/main_ldo1d.cpp  driver: main_ldo1d <test> <N> <hllc1|host|mec|ldo> [key=value ...]
    host1d/upstream/       unchanged copies of the MEC repository's 1D host, HLLC reference and MEC correction
    experiments/run_suite.py         1D comparison suite -> experiments/results/suite_1d.{md,json}
    experiments/verify_prototype.py  regression checks (bit-exact host, band, FCT bounds, conservation)
    experiments/upstream/            unchanged copies of the MEC repository's exact Riemann solver and MUSCL reference
    host1d/ldo_net.hpp     the network of the learned dose (reads the netio text format)
    learned/SPEC.md        contract between the C++ operator and the JAX twin (features, mapping, s2 term, Mach guard)
    learned/netio.py       network weights I/O and initialisation
    learned/twin.py        differentiable float64 JAX twin of ldo1d (run, step, training rollout)
    learned/golden_test.py C++ vs twin: initial data, teacher-forced steps, dumps, Fourier tests, gradients, benchmark
    learned/exact.py       exact references of the training problems (Riemann problems, periodic entropy waves)
    learned/bands_jax.py   the exact 1D band in JAX (edges and their derivatives; band_capped for the round-2 mapping)
    learned/train.py       training, rounds 1-3 (pools, truncated backpropagation, Adam, 4-device shard_map;
                           rounds 2-3: selection sets run to the final time; --resume, --fct-relax)
    learned/evaluate.py    C++ suite evaluation of trained weights against host, MEC, LW-FCT, EV-FCT, S2MAX and (round 2)
                           LW+s2f0.85, the best constant on the exact joint set
    learned/ROUND1.md      round-1 results, review and round-2 plan
    learned/ROUND2.md      round-2 results: pressure positivity, the exact joint set, training and evaluation
    learned/ROUND3.md      round-3 results: the live level channel, new training data, the FCT relaxation at smooth
                           extrema, seed noise
    learned/weights/round1/  the two round-1 checkpoints (not adopted), their configs and training logs
    learned/weights/round2/  the round-2 checkpoints, their configs and training logs
    learned/weights/round3/  the round-3 checkpoints, their configs and training logs

## How to run

    python learned_dissipation/experiments/verify_prototype.py      # about 11 min (checks 1-10)
    python learned_dissipation/experiments/run_suite.py [--quick]
    python learned_dissipation/learned/golden_test.py               # 25-35 min, 4 cores (needs jax, float64 on CPU)
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 1 --out learned_dissipation/build/train/r1          # round 1: 1-1.3 s per iteration on 4 CPUs
    python learned_dissipation/learned/evaluate.py learned_dissipation/learned/weights/round1/r2_it250.txt --round 1 \
        --label R2 --out learned_dissipation/build/eval/r2.json --md learned_dissipation/build/eval/r2.md   # in C++
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 2 --out learned_dissipation/build/train/r2c --iters 1200 --sel-alt --save-ckpts   # about 3 s per iteration
    python learned_dissipation/learned/evaluate.py <weights> --round 2 --label R2N --extra-cfl 0.2,0.8 \
        --out learned_dissipation/build/eval/r2n.json --md learned_dissipation/build/eval/r2n.md         # about 14 min
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 3 --out learned_dissipation/build/train/r3 --iters 1200 --sel-alt --save-ckpts   # about 50 min
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        <the run's arguments but --overwrite> --resume   # after an interruption; bit for bit if the code is unchanged
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned_dissipation/learned/train.py \
        --round 3 --fct-relax 0.25 --out learned_dissipation/build/train/r3x --iters 1200 --sel-alt --save-ckpts
    python learned_dissipation/learned/evaluate.py <weights> --round 3 --fct-relax 0.25 --label R3X --extra-cfl 0.2,0.8 \
        --out learned_dissipation/build/eval/r3x.json --md learned_dissipation/build/eval/r3x.md   # every method relaxed

    python learned_dissipation/bands/first_order.py                 # about 5 min (proofs, checks, tables, figures)
    python learned_dissipation/bands/second_order.py
    python learned_dissipation/bands/coupled_second_order.py        # 20-40 min; --header-only: header + test vectors, < 1 s
    python learned_dissipation/bands/tests/production/check_production.py     # about 20 s
    g++ -std=c++17 -O2 -Wall -Wextra -I learned_dissipation/bands learned_dissipation/bands/tests/test_bands_first_order.cpp -o /tmp/t1 && /tmp/t1 learned_dissipation/bands/tables
    g++ -std=c++17 -O2 -Wall -Wextra learned_dissipation/bands/tests/test_bands_second_order.cpp -o /tmp/t2 && /tmp/t2 learned_dissipation/bands

Requires g++ (C++17) and numpy; the band scripts also use scipy, sympy and matplotlib; `learned/` uses jax. Binaries are built into
`learned_dissipation/build/` (ignored by git).

## Provenance

`host1d/upstream/` and `experiments/upstream/` are byte-for-byte copies of files from the MEC repository
(`src/1d/{imex1,imex2,Godunov-HLLC}.hpp`, `src/mec/mec_{correction,weights}.hpp`,
`experiments/1d/{exact_riemann,config,euler,reference}.py`), kept unchanged so that the prototype can be compared
with the published host bit for bit.
