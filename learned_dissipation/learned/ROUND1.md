# Round 1 of the learned dose: results and review

Round 1 trains the network dose of `SPEC.md` (level a and dispersion coefficient s2 on the product set
[nu^2, mu_hi] x [-3, 3/4 (1 - nu^2)], FCT on density, host fix, Mach guard) through the JAX twin (`train.py`), and
evaluates it with the C++ operator on the 1D suite (`evaluate.py`). Three independent reviews checked the results:
- a C++ robustness sweep, 590 unique runs beyond the suite;
- a skeptic pass: round-off spreads, ablated networks, distribution shift and fresh twin pools;
- an audit of the training pipeline, with independent recomputation.

Every number below was reproduced by at least one of them, with three exceptions, which were measured or derived
separately:
- the FCT-off smooth errors;
- the evaluate.py group means ('contacts once' and R2's group row);
- the band values and the expansion under Round 2.

A fourth review fact-checked this document against the raw outputs and rechecked those three. Key numbers were
re-run once more before this was written.

## Verdict

1. **The training pipeline is correct.** The audit checked each part and found no bug in it. Its one bug report, a
   stale 17-case summary in the first evaluation output, concerned the evaluation and is fixed. What was checked:
   - the exact references match the upstream solver to 5.9e-13 on all 4352 pool problems;
   - the loss, the normalisation, the validity mask, truncated backpropagation, dt handling, Adam and the 4-device
     psum are correct;
   - iteration 1 of both runs replays bit for bit;
   - AD equals central differences of the truncated objective (median ratio 1.000);
   - the logged validation values are reproduced exactly;
   - there is no data leakage.

2. **The round-1 gain comes from the dispersion channel, not from learning.** The non-learned control
   **S2MAX** is LW-FCT with s2 = s2_hi = 0.75 (1 - nu^2) at every face, i.e. the corner (mu = nu^2, s2 = s2_hi)
   of the product set. Command: `dose=lw s2=0.75`.
   - Over the 21 suite cases its geometric mean of L1(rho) / L1(LW-FCT) is **0.735**. It is better than LW-FCT on
     19 cases and better than MEC on 18. For comparison: MEC 1.053, EV-FCT 1.016, and the uncorrected upstream
     host (no host fix) 3.43.
   - The gain is concentrated in smooth flow and contacts. Geometric means per group: smooth 0.509, contacts
     0.678, Riemann problems 0.892, colliding pulses + blast 0.947.

3. **R1 does not beat S2MAX.** R1 was trained from LW-FCT with the loss normalised by LW-FCT. It ended near the
   corner on most faces: a = -1.00, and median s2 / s2_hi is 0.99 on Sod, Toro3 and smooth flow, 0.95 on the contact
   and 0.89 on CollidingStreams.
   - Suite geometric mean R1 / S2MAX is 1.0149.
   - It fails on CollidingStreams: -35% vs LW-FCT at N = 400. The deficit grows with resolution: -19, -29, -35, -42,
     -53% for N = 100 to 1600.
   - The cause is strongly negative s2 (down to -2.85) on the stagnation plateau, with a period-3 pattern behind
     the shocks. The case is out of distribution. The training collide family has |u| <= 3 a_mean, where a_mean is
     the mean sound speed of the two states, so strong symmetric collisions are not covered. Some asymmetric
     training problems do reach inflow Mach > 5. On symmetric collisions (twin, N = 400, cfl 0.4), R1 vs LW-FCT is
     +4% at M = 1-2, -11% at M = 3 and -35% at M = 5.35.
   - It is not a horizon effect: on in-distribution collisions (twin), R1 / S2MAX stays 0.99-1.00 up to 720
     steps.
   - Its only real gains are on smooth flow, against S2MAX:
     - 4-30% better at cfl 0.2 (N = 100-1600, outside the training CFL range);
     - 2-5% better at cfl 0.4 for N = 200-800, but 0.5% worse at N = 100 and 0.9% worse at N = 1600;
     - about 2% better at cfl 0.7 for N >= 200.

4. **R2 learned one useful thing, and it is narrow.** R2 was trained from the corner with the loss normalised by
   S2MAX. It keeps s2 = s2_hi everywhere and raises the level a (up to +0.62) at a few faces behind strong shocks.
   - **CollidingStreams:** R2 / S2MAX is 0.40-0.83 at every N (100-1600, cfl 0.4) and every cfl (0.2-0.9,
     N = 400). On symmetric collisions (twin) it is +8% to +48% vs LW-FCT for M = 1 to 7.
   - **No non-learned equivalent found:** entropy viscosity (EV-FCT with c_E 0.25 / 1 / 4 and evmax 0.25 / 1)
     plus the same s2 is 22-315% *worse* than S2MAX on this case.
   - **Everywhere else it is not robust:**
     - Toro3/Toro4: +6% / +8% at the suite's cfl 0.4 (N >= 400), but -5% / -3% at cfl 0.3 and within ±1% for
       cfl >= 0.5;
     - Toro5: -10% at N = 800 and -19% at N = 1600;
     - Blast: -5.5%.
   - **Suite and pools:** the suite geometric mean R2 / S2MAX is 0.966, but 0.996 without CollidingStreams. On two
     independent fresh training-distribution pools the Riemann gain is 0.2-0.3%, and in density alone it is not
     significant.

5. **Positivity is not guaranteed by the current FCT, which limits density only.** On CollidingStreams every
   LW-based dose (LW-FCT, S2MAX, R1, R2) hits the pressure floor hundreds to thousands of times at cfl <= 0.25. At
   cfl 0.3 all of them do except LW-FCT, which clips twice. This includes cfl 0.25-0.3, inside the training range.
   The host dose never clips. 15-17% of the Riemann validation problems hit the floor too, which makes the
   gradients heavy-tailed.

**Neither network is adopted.** S2MAX is the baseline round 2 has to beat, and R2's shock dissipation is the one
learned effect worth keeping. Within the round-1 product set the trained networks rarely beat the constant corner.
The exceptions are:
- R2 on CollidingStreams, and on Toro3/Toro4 at cfl 0.4;
- R1 on smooth flow at low CFL.

The validation pools did not predict suite behaviour in either direction.

## Runs

| run | start | loss normalised by | iterations (planned) | checkpoint | weights |
|---|---|---|---|---|---|
| R1 | `init_lw`, output biases (-4, 0): a ≈ -0.9993, s2 ≈ 0 | LW-FCT | 540 (2000) | it 500 (best validation) | `weights/round1/r1_it500.txt` |
| R2 | `init_lw`, output biases (-4, +4): a ≈ -0.9993, s2 ≈ 0.9993 s2_hi | S2MAX | 373 (1500) | it 250 (best validation) | `weights/round1/r2_it250.txt` |

Both runs used the same pools and the same settings:
- four buckets: periodic N = 100 / 200 (S = 80 / 120 steps), Riemann N = 100 / 200 (S = 40 / 80), all with K = 20;
- batch 16 per bucket, lr 2e-3 with warm-up and cosine decay, global-norm clipping at 5x the running median.

Commands (4 virtual CPU devices, `XLA_FLAGS=--xla_force_host_platform_device_count=4`):

    python learned/train.py --round 1 --out build/train/r1 --iters 2000
    python learned/train.py --round 1 --out build/train/r2 --iters 1500 --init-bias-s2 4 --baseline s2max
    python learned/evaluate.py learned/weights/round1/r1_it500.txt --round 1 --label R1 --out ... --md ...

(`--round 1` was added in round 2; the default of `train.py` is now round 3. `evaluate.py` requires `--round 1`.)

Training was stopped early, at 27% (R1) and 25% (R2) of the schedule, with the learning rate still at 85-88% of
its peak. R1's validation loss was still falling slowly (0.75341 at it 450, 0.75297 at it 500). R2's fluctuated at
the 1e-3 level between checkpoints. `weights/round1/` also holds the configs
`r1_config.json` and `r2_config.json` and the training logs `r1_log.jsonl` and `r2_log.jsonl`.

## 1D suite (21 cases, N as in run_suite.py, host fix, Mach guard)

L1(rho); gain = 1 - L1 / L1(reference), positive = smaller error. Every difference quoted here exceeds the
round-off spread of both methods, except the two marked "(within spread)". The spread is the largest change under
cfl (1 +- 1e-12) and gtol = 1e-12. LW-FCT is itself round-off-chaotic, at 2e-4 to 1.1e-3 (relative), on the 8 shock
cases. S2MAX's spread is at most 1e-6, except on DoubleRare123 (8e-4) and Blast (4e-4).

| case | LW-FCT | S2MAX | R1 | R2 | S2MAX vs LW-FCT | R1 vs S2MAX | R2 vs S2MAX |
|---|---|---|---|---|---|---|---|
| Sod | 4.8848e-03 | 4.7289e-03 | 4.7240e-03 | 4.7286e-03 | +3.2% | +0.1% | +0.0% |
| Lax | 1.0338e-02 | 8.9690e-03 | 9.0122e-03 | 8.9500e-03 | +13.2% | -0.5% | +0.2% |
| Toro3 | 5.2362e-02 | 4.6531e-02 | 4.6724e-02 | 4.3693e-02 | +11.1% | -0.4% | +6.1% |
| Toro4 | 5.1786e-02 | 4.6109e-02 | 4.6341e-02 | 4.2627e-02 | +11.0% | -0.5% | +7.6% |
| Toro5 | 2.0265e-01 | 1.6599e-01 | 1.7129e-01 | 1.6835e-01 | +18.1% | -3.2% | -1.4% |
| MovingSod | 4.6385e-03 | 4.0075e-03 | 4.1628e-03 | 4.0053e-03 | +13.6% | -3.9% | +0.1% |
| RP0 | 6.8613e+00 | 4.6301e+00 | 4.6065e+00 | 4.6296e+00 | +32.5% | +0.5% | +0.0% |
| CollidingStreams | 2.6448e-02 | 2.6554e-02 | 3.5821e-02 | 1.3749e-02 | -0.4% | -34.9% | +48.2% |
| DoubleRare123 | 1.6425e-02 | 1.6018e-02 | 1.6039e-02 | 1.6023e-02 | +2.5% | -0.1% | -0.0% (within spread) |
| TwoRare | 1.4657e-02 | 1.5017e-02 | 1.5025e-02 | 1.5015e-02 | -2.5% | -0.1% | +0.0% |
| Smooth cfl 0.95, N = 100 | 4.7851e-03 | 4.0777e-03 | 4.0808e-03 | 4.0777e-03 | +14.8% | -0.1% | -0.0% |
| Smooth cfl 0.95, N = 200 | 1.2378e-03 | 1.0242e-03 | 1.0249e-03 | 1.0242e-03 | +17.3% | -0.1% | -0.0% |
| Smooth cfl 0.95, N = 400 | 3.1889e-04 | 2.5832e-04 | 2.5779e-04 | 2.5832e-04 | +19.0% | +0.2% | -0.0% |
| Smooth cfl 0.4, N = 100 | 1.7692e-02 | 6.0936e-03 | 6.1216e-03 | 6.0974e-03 | +65.6% | -0.5% | -0.1% |
| Smooth cfl 0.4, N = 200 | 5.3041e-03 | 1.6208e-03 | 1.5879e-03 | 1.6228e-03 | +69.4% | +2.0% | -0.1% |
| Smooth cfl 0.4, N = 400 | 1.4736e-03 | 4.2670e-04 | 4.0961e-04 | 4.2687e-04 | +71.0% | +4.0% | -0.0% |
| Contact p0 = 1 | 5.7343e-03 | 3.8899e-03 | 3.8754e-03 | 3.8892e-03 | +32.2% | +0.4% | +0.0% |
| Contact p0 = 1e3 | 5.7235e-03 | 3.8791e-03 | 3.8672e-03 | 3.8785e-03 | +32.2% | +0.3% | +0.0% |
| Contact p0 = 1e5 | 5.7230e-03 | 3.8778e-03 | 3.8656e-03 | 3.8774e-03 | +32.2% | +0.3% | +0.0% |
| CollidingPulses | 2.1645e-03 | 2.1640e-03 | 2.1640e-03 | 2.1640e-03 | +0.0% | -0.0% | -0.0% |
| Blast | 8.6375e-02 | 7.7496e-02 | 7.7494e-02 | 8.1777e-02 | +10.3% | +0.0% (within spread) | -5.5% |

Geometric means:

| | all 21 | contacts once | smooth (6) | contacts (3) | Riemann (10) | pulses + blast (2) |
|---|---|---|---|---|---|---|
| S2MAX / LW-FCT | 0.7348 | 0.7411 | 0.509 | 0.678 | 0.892 | 0.947 |
| R1 / S2MAX | 1.0149 | 1.0169 | 0.990 | 0.997 | 1.039 | 1.000 |
| R2 / S2MAX | 0.9657 | 0.9622 | 1.000 | 1.000 | 0.924 | 1.027 |

R1 / S2MAX without CollidingStreams: 1.0006. R2 / S2MAX without CollidingStreams: 0.9963. Wins over S2MAX: R1 on 9
of 21 cases, R2 on 11. These tables are produced by
`evaluate.py learned/weights/round1/{r1_it500,r2_it250}.txt`. A rerun of R1 reproduced the first evaluation bit for
bit.

Further suite results:
- Constant networks reproduce the two doses bit for bit on all 21 cases: (a = -1, t = 1) gives S2MAX and
  (a = -1, t = 0) gives LW-FCT. So the network path adds no error of its own.
- **Ablation.** The R1-vs-S2MAX difference is in the s2 channel. R1 with the level forced to LW reproduces it:
  geometric mean R1 / R1(level = LW) is 1.0007, and the largest case is 1.2% (CollidingStreams). The R2-vs-S2MAX
  difference is in the level channel. R2 with the level forced to LW is within 0.24% of S2MAX on every case.
- **Shift (N = 800 and cfl 0.6; 26 cases):** S2MAX / LW-FCT 0.728, R1 / S2MAX 1.017, R2 / S2MAX 0.957. At cfl 0.9:
  S2MAX is better than LW-FCT on 8 of 9 Riemann problems, by 0.6-10%.

## What the dispersion channel costs

FCT limits density only. The momentum and energy parts of the s2 term take the same factor, so s2 > 0 is not free
at strong shocks. Numbers are at N = 400 and give S2MAX against LW-FCT.

- **Density overshoot**, as a fraction of the exact range, rises 43-65% at N = 400 and 64-71% at N = 800:
  - Toro3 0.047 -> 0.078, Toro4 0.048 -> 0.075, Toro5 0.061 -> 0.098, CollidingStreams 0.102 -> 0.145;
  - at N = 800, Toro3/Toro4 0.042 -> 0.072 / 0.069.
  - R2's shock dissipation brings Toro3/Toro4 below LW-FCT: 0.039 / 0.041 at cfl 0.4. It does so at cfl 0.2 too,
    but not at cfl 0.6.
- **Ringing:**
  - CollidingStreams: TV(p) / TV(p_exact) 2.24 -> 2.36, and the pre-shock undershoot min p 0.082 -> 0.072 (exact
    0.1);
  - Toro5: grid-scale star-region oscillation about 0.02 against 0.008.
- **L1(u) and L1(p)** stay within ±1-4%, with two exceptions:
  - CollidingStreams L1(p) is 7.6% worse;
  - DoubleRare123 L1(u) is 7.6% better.

  RP0 is left out: its L1(u) and L1(p) are at solver-tolerance level, so their ratios mean nothing.
- S2MAX removes LW-FCT's pressure-floor clips on DoubleRare123. LW-FCT clips 4 times at N = 400, 4-6 times per
  run for N = 100-1600 at cfl 0.4, and 26 times at cfl 0.2.

## Smooth advection and CFL (rho = 2 + sin^4(pi x), one period)

- **Order:** S2MAX, R1 and R2 are second order at every cfl, with observed orders 1.87-2.06 for N >= 100.
- **R1 vs S2MAX:**
  - at cfl 0.2: better by 4, 16, 23, 27, 30% for N = 100-1600, with an 8x smaller Linf at N = 1600 (less clipping
    of extrema);
  - at cfl 0.4: better by 2-5% for N = 200-800, worse by 0.5% at N = 100 and by 0.9% at N = 1600;
  - at cfl 0.7: about 2% better for N = 200-1600, 0.7% worse at N = 100;
  - at cfl 0.95: 0.1-0.2% better for N >= 400, 0.1% worse at N = 100 and 200.
- **R2** equals S2MAX within 0.35%.
- **MEC** is first order at cfl <= 0.4. Its correction (the unchanged upstream MEC code) is not restricted to the
  product set. At cfl 0.7 / 0.95 it is 3.5-3.6x / 7.8x more accurate than S2MAX, R1 and R2 (N = 1600).
- **The FCT clips smooth extrema.** S2MAX with FCT off is still linearly stable in the product set. FCT raises its
  error by:
  - at cfl 0.4: 10%, 19% and 26% for N = 100, 200 and 400 (6.094e-3 / 5.542e-3, 1.621e-3 / 1.365e-3,
    4.267e-4 / 3.395e-4);
  - at cfl 0.95: 0.1%, 0.0% and 0.7%.

**Linear headroom beyond the corner.** At mu = nu^2 the leading phase error is proportional to
s2 - (1 - nu^2). S2MAX therefore leaves exactly 25% of Lax-Wendroff's phi^3 phase error at every nu; the cancelling
value s2 = 1 - nu^2 lies outside the product set. Points of the exact joint set (|G| <= 1 on 4001 phases) do
better, on two Fourier modes of the smooth test at cfl 0.4:

| N | error / S2MAX error | mu - nu^2 | s2 (s2_hi = 0.63) |
|---|---|---|---|
| 100 | 0.42 | 2.2e-3 | 0.78 |
| 200 | 0.62 | 1.3e-3 | 0.75 |
| 400 | 0.74 | 4.9e-4 | 0.70 |

The best point depends on resolution, because the extra dissipation mu - nu^2 > 0 damps at O(phi^2). So no single
constant dose is best at every N. A network that sees the local smoothness could adapt to it; this is untested.

## Positivity (pressure floor)

CollidingStreams (rptwoshocks, inflow M = 5.35), N = 400. Each entry is L1(rho) / number of p-floor clips:

| cfl | host dose (+ host fix) | LW-FCT | S2MAX | R1 | R2 |
|---|---|---|---|---|---|
| 0.1 | 4.478e-02 / 0 | 2.213e-01 / 5930 | 1.505e-01 / 4216 | 2.256e-01 / 4881 | 1.224e-01 / 3431 |
| 0.2 | 3.819e-02 / 0 | 7.732e-02 / 1976 | 1.132e-01 / 1664 | 1.117e-01 / 1612 | 9.418e-02 / 1993 |
| 0.25 | 3.610e-02 / 0 | 3.618e-02 / 992 | 6.296e-02 / 898 | 7.642e-02 / 998 | 3.668e-02 / 731 |
| 0.3 | 3.454e-02 / 0 | 2.702e-02 / 2 | 2.926e-02 / 508 | 4.787e-02 / 482 | 1.179e-02 / 326 |
| 0.35 | 3.322e-02 / 0 | 2.616e-02 / 0 | 2.737e-02 / 0 | 4.120e-02 / 0 | 1.235e-02 / 0 |
| 0.4 | 3.216e-02 / 0 | 2.645e-02 / 0 | 2.655e-02 / 0 | 3.582e-02 / 0 | 1.375e-02 / 0 |

- The clipped cells lie just upstream of the shocks. At N = 100 and 200 the first clip comes after 30-36 steps,
  inside the 40 / 80-step training horizons.
- The formal run checks (viol_joint, FCT bounds, stability domain, finiteness) all pass in these runs, so
  `evaluate.py` now counts the clips and reports them per method.
- In training, 17% (rp100) and 15% (rp200) of the Riemann validation problems hit the floor under LW-FCT, and
  58-59% of those with inflow Mach > 5. The resulting per-problem gradient norms reach 233x the median. R2's
  gradient-norm clipping (at 5x the running median) fired in 126 of its 373 iterations; R1's fired in 21 of 540.

## Training signal and data: what limited round 1

From the audit (the gradient measurements are at the R1 weights) and the other two reviews:

- **Truncated backpropagation (K = 20)** recovers 37% / 27% of the full-horizon gradient norm on the periodic
  buckets (cosine 0.96 / 0.94), against 85% on rp100. So the periodic buckets are weighted 2.7-3.7x lower than in
  the evaluated objective.
- **Freezing dt** changes the rp100 directional derivatives by factors of 0.68-3.4, with 2 sign flips in 9
  directions, and those on rp200 by up to 5%. On the periodic buckets dt = cfl dx / |u0| does not depend on the
  parameters.
- **Sub-cell jump positions** set an irreducible error floor. Initial jumps sit at the face nearest to x0 while the
  reference uses x0 itself. On average this floor is 20% / 15% of LW-FCT's error on rp100 / rp200, and it pulls the
  Riemann ratios toward 1.
- **The loss** is rho + 0.5 (u + p), while the suite reports L1(rho).
- **Checkpoint selection** used the reported validation pool. R2's Riemann gain of 0.36% / 0.44% shrinks to
  0.2-0.3% on two independent fresh pools.
- **Coverage:**
  - the collide family only up to |u| = 3 a_mean, so no strong symmetric collisions;
  - only 0.14% of the accepted non-contact Riemann problems have M < 0.3;
  - no periodic acoustics, so features x1, x3, x6 and x7 are zero on every periodic face;
  - Toro3 (pressure ratio 1e5) and RP0 (density ratio 1e5) lie outside the pool range;
  - no interacting waves;
  - horizons of 40-120 steps, against 108-1622 in the suite.
- **Open question: R1's period-3 pattern.** On the CollidingStreams plateau R1's s2 is negative at 98 of 401
  faces, with a minimum of -2.85. Behind the left shock (faces 56-68) it is -2.4 to -2.7 on every third face,
  alternating with +0.6 to +0.74, and the FCT factor is 0 at alternate faces. Two features of the operator could
  drive this, and neither has been tested as the cause:
  - the smoothness features amplify round-off by up to 1 / (1e-6 ref);
  - the FCT factor is discontinuous at round-off level (SPEC sections 9-10).
- **The tanh output never reaches the corner.**
  - R1 sits at s2 / s2_hi of about 0.99. On fresh periodic pools R1 / S2MAX is 1.0056 / 1.0027 (audit) and
    1.0074 / 0.9996 (skeptic). Whether the gap comes from the saturation was not tested.
  - R2 holds the corner only with z1 of about 5-6, where 1 - t^2 is between 2.5e-5 and 2e-4, so its s2 gradient
    almost vanishes.

## Round 2

In order of expected value:

1. **Admissible set.** Map the network onto the exact joint set A(nu): s2 in `bands1::s2_range_1d(nu)` (for
   nu = 0.4, [-7.72, 3.70]), with mu >= `mu_min_1d(nu, s2)`. For example, at nu = 0.4 the phase-exact
   s2 = 1 - nu^2 = 0.84 needs mu - nu^2 >= 3.9e-3. Use a parametrisation that represents the corner exactly with
   a non-vanishing gradient, e.g. a residual around (nu^2, s2_hi).
   - Option: a fourth-difference dissipation channel. At mu = nu^2, |G|^2 - 1 = 4 nu^2 S^2 (nu^2 + 4/3 s2 - 1)
     + O(S^3), with S = sin^2(phi/2). So the phase-exact s2 = 1 - nu^2 grows at O(phi^4). Damping of the same order
     can cancel that, without the O(phi^2) damping that mu > nu^2 adds.
   - The fourth-difference option needs new exact bands. Both options need a re-validation of the coupled
     3-Picard step and of the Mach-guard domain, which were established on the product box only.
2. **Positivity.** Add a pressure / internal-energy bound to the anti-diffusive flux, or fall back to the host flux
   where the low-order update would reach the floor. Do this before training on hypersonic collisions.
3. **Data and loss:**
   - add symmetric and strong collisions up to M of about 10, pressure and density ratios up to 1e5-1e6,
     interacting waves, low-Mach Riemann problems and periodic acoustics;
   - put jumps on faces;
   - use a density-weighted loss that matches the suite metric;
   - use K = 40-80 with per-problem gradient clipping;
   - evaluate at a fixed physical end time.
4. **Selection and reporting.** Select checkpoints on a held-out, suite-like, long-horizon twin set that is never
   reported. Report bootstrap intervals and cfl x N sweeps, not one suite configuration.
5. **FCT bound relaxation at smooth extrema** (README item 2). At cfl 0.4 the FCT raises S2MAX's smooth-flow error
   by 10-26%.
