# Learned dissipation operator (LDO) for all-Mach IMEX finite-volume schemes

A per-interface dissipation level, chosen by a small network, that can **add** dissipation where it is needed
(shocks, stagnation, post-shock noise) and **remove** it where it is not (smooth flow, contacts), while the
properties that matter are guaranteed by construction rather than by training:

| property | how it is guaranteed |
|---|---|
| conservation | the operator only changes the interface flux |
| fully discrete linear stability | the network output is mapped into the **exact** stable band of the host (`bands/`) |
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
  the linearised **coupled** IMEX step (implicit pressure included, Picard converged) has exactly the same band
  for M from 1 to 1e-4 (`bands/FIRST_ORDER.md`);
* the dose is a level `a in [-1, 1]` (a network outputs it through tanh):
  `a = -1 -> nu^2`, `a = 0 -> nu` (the host, reproduced bit for bit), `a = +1 -> 1`, linear in between;
  at stagnation (nu = 0) the band is [0, 1], so dissipation can still be added there;
* where `a < 0` (less dissipation than the host) the difference is an anti-diffusive flux limited by Zalesak FCT on
  density, with the same factor applied to all components, so the effective level stays inside
  [mu_target, nu], i.e. inside the band.

Dose policies implemented so far (no learning yet): `host` (a = 0), `lw` (a = -1, i.e. Lax-Wendroff + FCT),
`lxf` (a = +1), `const` (any a), `ev` (entropy viscosity of Guermond et al., mapped into the band).
The learned policy is the next stage; it will be trained through a differentiable twin of exactly this operator.

## Host fix

The upstream first-order host is not energy conservative: after the Picard loop it rebuilds
E = p/(gamma-1) + k(q) instead of applying the conservative energy update. The prototype adds, as options:

* `ce=1`: conservative energy update E = E* - dt/(2dx) [(h q)_{i+1} - (h q)_{i-1}] with the final momentum, p from the EOS;
* `jacobi=1 warm=1`: Jacobi-preconditioned, warm-started GMRES for the pressure system;
* `picard=3`: three Picard iterations.

All three are needed together. `ce=1` alone pushes the unconverged GMRES residual (RP0) or the Picard defect
(supersonic smooth flow at CFL 0.95 with heavy dissipation) into the pressure, which then hits its floor.
With the full fix, mass, momentum and energy are conserved to round-off on every periodic test,
and RP0 runs in about 5 s instead of about 60 s (all solves converge).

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

1. a dispersion channel in smooth regions, inside the joint (mu, s2) band (`bands/`);
2. relaxing the FCT bounds at smooth extrema (to remove clipping and terracing);
3. adding dissipation (a > 0) at the strongest shocks to remove overshoots.

The network must be trained through a differentiable twin of exactly this operator, with a golden test against
the C++ code with the operator switched on.

## Layout

    bands/                 exact admissible sets (first- and second-order hosts, 1D/2D, coupled IMEX) + C++ headers
    host1d/ldo1d.hpp       the operator, FCT, dose policies and host fix on the first-order IMEX host
    host1d/main_ldo1d.cpp  driver: main_ldo1d <test> <N> <hllc1|host|mec|ldo> [key=value ...]
    host1d/upstream/       unchanged copies of the MEC repository's 1D host, HLLC reference and MEC correction
    experiments/run_suite.py         1D comparison suite -> experiments/results/suite_1d.{md,json}
    experiments/verify_prototype.py  regression checks (bit-exact host, band, FCT bounds, conservation)
    experiments/upstream/            unchanged copies of the MEC repository's exact Riemann solver and MUSCL reference

## How to run

    python learned_dissipation/experiments/verify_prototype.py
    python learned_dissipation/experiments/run_suite.py [--quick]

Requires g++ (C++17) and numpy. The binary is built into `learned_dissipation/build/` (ignored by git).

## Provenance

`host1d/upstream/` and `experiments/upstream/` are byte-for-byte copies of files from the MEC repository
(`src/1d/{imex1,imex2,Godunov-HLLC}.hpp`, `src/mec/mec_{correction,weights}.hpp`,
`experiments/1d/{exact_riemann,config,euler,reference}.py`), kept unchanged so that the prototype can be compared
with the published host bit for bit.
