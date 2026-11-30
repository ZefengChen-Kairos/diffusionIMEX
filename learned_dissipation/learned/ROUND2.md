# Round 2 of the learned dose

Round 2 makes three changes to round 1 (`ROUND1.md`), then trains and evaluates a new network:

1. **Pressure positivity.** The method of arXiv:2608.15837, sections 3.4-3.5, replaces round 1's a-posteriori pressure
   clip. A conservative floor relaxation is added, because the method alone does not bound the internal energy
   (`SPEC.md`, section 11).
2. **The output mapping.** It now covers the exact joint admissible set beyond the corner of round 1's product set
   (`SPEC.md`, section 12).
3. **Training data, loss and model selection** (`train.py --round 2`).

<!-- RESULTS -->

## 1. Pressure positivity

### The paper's method

Implemented in the C++ operator and the JAX twin (`pos=1`):
- **Modified relation.** The internal-energy relation `V(p) = p / (gamma - 1)` is replaced below `p_eps = 1e-7` by
  a steep line of slope `M`.
- **Slope.** Each Picard pressure solve takes `M` from Corollary 1, so that `p >= 0.9 p_eps`.
- **Solver.** The modified system is solved by a semi-smooth Newton iteration over the floored set.
- **Final pressure.** `V_mod^{-1}(E - k)`.
- **No clip.** Nothing is clipped, so mass, momentum and energy are exactly conservative. A run that floors nothing is
  the round-1 run bit for bit.

Verification (`verify_prototype.py` check 8, `golden_test.py` part 7):
- **Theorem 1.** It holds to the linear-solve accuracy: margin >= -1e-12 `p_eps` with converged solves, a few 1e-8
  `p_eps` at the default GMRES tolerance.
- **Newton.** It needs at most 2-3 iterations per solve.
- **Conservation.** Periodic runs conserve mass, momentum and energy to 1e-14.
- **Twin vs C++.** The twin agrees with the C++ step by step: floored pressures to 4e-14 `p_eps`, identical floored
  sets and counts.

### What the method does not bound

It bounds the pressure, not the internal energy `e = E - k` of a floored cell. A stress test ran 885 runs: near-vacuum
double rarefactions, periodic collisions, LeBlanc, a blast, colliding streams; N = 200-1600; cfl 0.1-1; doses host, LW,
LW+s2. It found two failures:

- **Near vacuum.** With low-dissipation doses at small cfl, kinetic energy that the discrete step creates without
  paying for it becomes an internal-energy debt that grows without bound: `e -> -1.9e6` at constant total energy, then
  NaN. 43 of 885 runs fail, against 3 with round 1's clip. On near-vacuum problems the round-1 network r1 goes from 0
  to 13 NaN out of 54.
- **LeBlanc tube.** The first time step accelerates the first light cell to `u ~ 76`; the exact solution never
  exceeds 0.57. The two methods put the cost of that kinetic energy in different places:
  - round 1's clip creates the energy, and it then drives a precursor ahead of the shock;
  - the paper's method charges it to the heavy gas (about 28 % of its internal energy) and weakens the rarefaction:
    L1(rho) = 4.2e-2, against 7.1e-3 for round 1.

### The floor relaxation (`prelax=1`, not in the paper)

After the conservative energy update, each cell with `e < 0` is relaxed together with its two neighbours toward
their mass-weighted mean velocity. The fraction is the one whose released relative kinetic energy is exactly the debt;
that energy goes to the debt cell. Properties:
- mass, momentum and energy are conserved;
- the neighbours keep their internal energy;
- no cell is heated beyond `e = 0`;
- the spurious velocity of a light cell is taken out by its heavier neighbours rather than handed to a light one.

A first version relaxed faces pairwise and all the way to a common velocity. It had three silent failures (finite but
wrong) and overheated cold expansions, so it was replaced (`SPEC.md` section 11 gives the details). On the stress grid,
495 runs per host:

| host | hard failures | runaways (peak u > 10 x exact) | in cells with matter | worst peak / exact |
|---|---|---|---|---|
| round 1 (clip) | 1 | 88 | 50 | 1e6 |
| paper's method alone | 29 | 99 | 52 | 4e6 |
| pairwise full relaxation | 0 | 28 | 2 | 7.9e7 |
| triple, debt-limited (round 2) | 0 | 17 | 0 | 32.5 |

Geometric-mean L1 against round 1, for the triple rule:
- **LeBlanc.** 0.51 (rho) and 0.43 (p). L1(rho) = 4.3e-3 with the host dose at cfl 0.9, and 3.0e-3 with LW; round 1
  gives 7.1e-3 and 1.2e-2.
- **rptwoshocks.** 0.76 (rho) and 0.81 (p).
- **Double rarefactions.** 0.96-1.03.
- **Blast.** 1.00.

Periodic runs conserve energy to 1e-14; round 1's clips change it by +3 % to +14 %. Every run that floors and relaxes
nothing is the round-1 run bit for bit; 110 of the 120 suite configurations are such runs.

Costs: C++ +0-30 % wall time on flooring runs; twin training rollout, forward plus backward, about 1.45x the round-1
host.

The round-2 host is `ce=1 jacobi=1 warm=1 picard=3 pos=1 prelax=1` (`run_suite.FIX2`, twin `HOST_FIX2`).

## 2. The output mapping on the exact joint set (`map2=1`)

Round 1 reached the corner `(nu^2, 3/4 (1 - nu^2))` of its product set only asymptotically, through `tanh`. It
excluded larger dispersion coefficients, which cancel more of Lax-Wendroff's phase error at the cost of the least
extra dissipation `mu_min(nu, s2) - nu^2`. The round-2 mapping changes three things:
- **The corner is interior.** It is reached at `z1 = 0`, with O(1) slopes on both sides.
- **The s2 range** extends to `1.45 (1 - nu^2)`, below the band's fold for every `nu`.
- **The level `a`** places `mu` on the exact band `[mu_min(nu, s2), mu_max(nu, s2)]`, with the frontier at `a = -1`.

The constant control `s2f=c` puts the LW dose on the frontier at `s2 = c (1 - nu^2)`: `c = 0.75` is S2MAX, and the
best single constant, `c = 0.85`, gives 0.968 of S2MAX on the 21 suite cases (geometric mean of L1(rho), round-2
host).

The coupled step stays linearly stable on the extended set inside the validated domain: spectral radius - 1
<= 1.4e-13, so the Mach guard is unchanged. Admissibility holds by construction: `viol_joint` stays at round-off. The
twin's band, `bands_jax.band_capped`, agrees with the C++ to 6.7e-16. The corner network reproduces S2MAX to
round-off in both implementations.

**cfl = 1 (found by the review).** The C++ first computed the band with `bands1::band_1d`, which tests s2 against
the fold. Near `x0 = 1` the fold and the cap both vanish like `1 - x0`, and the fold loses its relative accuracy:
for `x0` within 3.3e-15 of 1, as at the fastest face of a cfl = 1 run, the band came out empty below the cap. The
network dose then turned the state into NaN (smooth at cfl 1 with r2b's network and with a random network), and
`s2f = 1.4, 1.45` silently used `mu = mu_upper` at those faces. The C++ now uses `ldo1d::band_capped`, the twin's
algorithm (each edge bracketed by `mu = x0`, no fold). It is never empty, and it equals `band_1d` bit for bit
wherever `1 - x0 >= 1e-14`. The twin, so the training, was not affected, and no evaluation run comes near
cfl 1 (largest 0.95), so no result changes. `verify_prototype` check 9 and golden part 8 now include smooth at
cfl = 1.

## 3. Training (`train.py --round 2`)

Changes from round 1:
- **Host and mapping.** The round-2 host and mapping: `Opts(dose='net', map2=True, **HOST_FIX2)`.
- **Initial network.** It is exactly S2MAX: output biases (-1, 0), zero output weights. The loss is normalised by
  S2MAX, so 1 means "as good as the corner".
- **Data.** Riemann problems are stronger. The ranges below are those of the generated pools (2 x 2048 problems):
  - pressure ratios up to 1e6; density ratios up to 5.9e3 (99th percentile 0.7e3-1e3);
  - collisions with each side drawn up to 10 times the mean sound speed, so `|uR - uL|` reaches 19 times it. Where
    one side is much colder the local Mach number of an initial state reaches ~1e3 (99th percentile ~200);
  - expansions drawn up to 98 % of the vacuum limit. Draws whose star pressure falls below 1e-6 of the initial
    pressure, or whose star density below 1e-4 of the initial density, are rejected, so the pools reach 87 % (star
    pressure down to 2.7e-6 of the initial one);
  - cfl from 0.1 to 0.95.

  Jumps sit on faces and box edges are snapped to faces, so the discrete initial data and the exact solution agree.
- **Loss.** The velocity error is weighted by the exact density, so that near-vacuum cells do not dominate it.
- **Truncation windows.** They are longer: K = 30-40 steps instead of 20.
- **Gradient clipping.** Per problem, at 5 times the running median of the bucket's per-problem gradient norms.
- **Model selection.** Every 50 iterations the twin runs a selection set of 13 problems to their final time at
  N = 200. The score is the geometric mean of L1(rho) / L1(S2MAX), and `best.txt` is the checkpoint with the lowest
  score. There are two sets (`train.py --sel-set`):
  - `suite` (`SELECTION_SUITE`, used by run r2b): sod, lax, toro3, toro4, toromod, dblrare, rptworare, the contacts at
    p = 1 and 1e5, smooth at cfl 0.95 and 0.4, an expansion to 80 % of the vacuum limit (rp at u = -+3, p = 0.4) and
    a collision (rp at u = +-3, p = 0.1). **It is not held out:** 10 of its 13 problems are initial-value problems of
    the evaluation suite, and its two smooth runs are suite runs.
  - `disjoint` (`SELECTION_DISJOINT`, the default, used by run r2c): no initial-value problem of the evaluation suite
    or of its N and cfl sweeps. It has the same kinds of problem: shock tubes with pressure ratios 10, 100 and 1e4, a
    general Riemann problem, a transonic rarefaction, an asymmetric and a strong shock collision, a moderate expansion
    and one to 76 % of the vacuum limit, a moving contact, a low-Mach contact (p = 1e4), and two smooth entropy waves
    (one at cfl 0.9 moving left, one at M = 0.05 and cfl 0.5).

### Runs

**r2b.** 1200 iterations, batch 16 per bucket, 4 CPU devices, 68 min. The loss on the validation pools (window-end
errors relative to S2MAX, mean over the four buckets) drops to 0.89 by iteration 150 and then stays within 0.889-0.893:
- periodic buckets: 0.79 (N = 100) and 0.83 (N = 200);
- Riemann buckets: 0.973 and 0.961.

The selection score on the suite set follows: 0.969 at iteration 50, 0.942 at 150, then 0.935-0.945. `best.txt` is
iteration 650 (0.9354); the last iteration scores 0.9359. After iteration 150 the checkpoints differ by less than the
noise of the score, so which one is selected matters little (section 4).

<!-- R2C-RUN -->

### What the network does

The C++ runs record the mean level and the `|A_rho|`-weighted mean `s2_eff` of every run (r2b, iteration 650):
- **Level.** The mean level is between -0.95 and -0.995 on every suite case: the network stays at the frontier
  `mu = mu_min(x0, s2)`.
- **Dispersion.** `s2` lies beyond the corner on every case. On the Riemann problems and contacts the mean is
  0.79-0.97, against 0.53-0.69 for S2MAX and 0.59-0.78 for LW+s2f0.85. On smooth at cfl 0.4 (`x0 = 0.4` at every
  face) it is 0.90 (1 - x0^2), against 0.75 for S2MAX and 0.85 for LW+s2f0.85.

So the network acts mostly like the constant control at `c ~ 0.9-1`, with a modest local modulation. It does not add
dissipation behind strong shocks, which round 1's R2 had learned: the mean level on CollidingStreams is -0.994.

## 4. Evaluation in C++

The suite of round 1 (21 cases) and the 10 Riemann problems again at N = 100, 200, 800 and at cfl 0.2, 0.8 (50 runs),
every method of the operator on the round-2 host (`evaluate.py --round 2`). Reference points on the 21 cases:
S2MAX / LW-FCT = 0.735, and LW+s2f0.85 / S2MAX = 0.968. Geometric means of L1(rho), r2b:

| | it 350 | it 650 (`best.txt`) | it 1200 (last) |
|---|---|---|---|
| vs S2MAX | 0.927 | 0.925 | 0.928 |
| vs LW-FCT | 0.681 | 0.680 | 0.682 |
| vs LW+s2f0.85 | 0.958 | 0.956 | 0.959 |
| better than S2MAX on | 14 / 21 | 11 / 21 | 11 / 21 |
| better than LW+s2f0.85 on | 14 / 21 | 13 / 21 | 13 / 21 |
| vs S2MAX, the three contacts counted once (19 cases) | 0.946 | 0.945 | 0.949 |
| vs S2MAX, the 50 runs of the N and cfl sweeps | 0.955 | 0.957 | 0.959 |

By group (it 650, vs S2MAX): smooth (6 cases) 0.958, contacts (3) 0.750, Riemann problems (10) 0.948, colliding
pulses and blast 1.004.

Per case (it 650, vs S2MAX):
- **Gains.**
  - contacts at p = 1, 1e3, 1e5: -25 %;
  - RP0: -29 % (-11 % to -29 % in the sweeps);
  - smooth at cfl 0.4: -28 % at N = 100 and -15 % at N = 200;
  - MovingSod -12 %, Lax -7 %, Toro3 -5 %, Toro4 -6 % (similar in the sweeps).
- **Losses.**
  - CollidingStreams: +8 %, and +7 % to +14 % at every N and cfl of the sweeps;
  - smooth at N = 400: +14 % at cfl 0.4 and +6 % at cfl 0.95; +3 % at cfl 0.95 and N = 200;
  - Toro5 +3.5 % at N = 400 (but -3 % to -5 % in the sweeps), TwoRare +1 %, Sod +2 % at N = 200 and 800.

The network floors no pressure on any suite case. Some pressure solves stop at the GMRES iteration cap: on the
contact at p = 1e5 for every method of the operator, and on RP0 at N = 800 and at cfl 0.8 for all but EV-FCT. Their
relative residuals stay below 5.4e-10.

**Does the overlap of the selection set inflate these numbers?** No. The checkpoints after iteration 150 differ by
less than the noise of the selection score, and the last one, which no selection touched, is within 0.003 of the
selected one. The suite cases outside the selection set do as well as those inside it:

| subset (vs S2MAX) | cases | it 650 | it 1200 |
|---|---|---|---|
| suite, initial-value problem in the r2b selection set | 15 | 0.927 | 0.932 |
| suite, not in it (Toro5, RP0, CollidingStreams, Contact_p1000, CollidingPulses, Blast) | 6 | 0.918 | 0.917 |
| sweeps, not in it (Toro5, RP0, CollidingStreams) | 15 | 0.943 | 0.947 |

But a suite that shares the selection's problems cannot show what both of them miss: section 5.

<!-- R2C-EVAL -->

## 5. Held-out problems: the disjoint selection set

The disjoint set (section 3) was not used to train or to choose r2b. Twin, N = 200, L1(rho) relative to S2MAX:

| problem | LW-FCT | LW+s2f0.85 | r2b it 350 | it 650 | it 1200 |
|---|---|---|---|---|---|
| shock tube, p ratio 10 | 1.030 | 0.992 | 0.997 | 0.989 | 0.980 |
| shock tube, p ratio 100 | 1.112 | 0.979 | 0.930 | 0.927 | 0.925 |
| shock tube, p ratio 1e4 | 1.133 | 0.974 | 0.916 | 0.914 | 0.913 |
| general | 1.067 | 0.986 | 0.962 | 0.962 | 0.962 |
| transonic rarefaction | 1.044 | 0.988 | 0.988 | 0.986 | 0.988 |
| shock collision | 1.050 | 1.001 | 1.005 | 1.017 | 1.026 |
| strong shock collision | 1.134 | 0.990 | 0.986 | 0.986 | 0.971 |
| expansion | 0.997 | 1.001 | 1.002 | 1.002 | 1.002 |
| expansion to 76 % of vacuum | 1.046 | 0.996 | 1.011 | 1.012 | 1.013 |
| moving contact | 1.435 | 0.940 | 0.775 | 0.762 | 0.758 |
| low-Mach contact (p = 1e4) | 1.449 | 0.939 | 0.777 | 0.763 | 0.759 |
| entropy wave, k = 3, cfl 0.9 | 1.558 | 1.062 | 1.031 | 1.036 | 1.053 |
| entropy wave, k = 1, M = 0.05, cfl 0.5 | 6.278 | 1.249 | 1.962 | 1.964 | 2.063 |
| **geometric mean** | **1.3188** | **1.0049** | **0.9988** | **0.9965** | **0.9995** |

On problems it was not selected on, r2b is about as good as S2MAX overall (0.997 at iteration 650). The gains on
contacts (-24 %) and strong shock tubes (-7 % to -9 %) hold there too. The smooth entropy wave at 200 cells per
wavelength costs a factor 2 and cancels them in the geometric mean.

The loss grows with resolution at every Mach number, most at cfl 0.5. Entropy wave `k = 1`, `amp = 0.3`, `u0 = 1`,
one period (test `wave`), r2b it 650 / S2MAX (LW+s2f0.85 / S2MAX in brackets):

| N (cells per wavelength) | cfl | eps = 1 (no M key) | M = 0.3 | M = 0.05 |
|---|---|---|---|---|
| 50 | 0.5 | 1.074 (1.023) | 1.039 (0.993) | 0.814 (0.745) |
| 50 | 0.9 | 1.019 (1.026) | 1.026 (1.038) | 0.854 (0.935) |
| 100 | 0.5 | 1.269 (1.127) | 1.367 (1.119) | 1.203 (0.865) |
| 100 | 0.9 | 1.042 (1.061) | 1.041 (1.071) | 0.933 (1.063) |
| 200 | 0.5 | 1.649 (1.337) | 1.940 (1.433) | 1.964 (1.249) |
| 200 | 0.9 | 1.079 (1.119) | 1.095 (1.157) | 1.096 (1.284) |

The cause is the price of the larger dispersion coefficient. Beyond the corner the band starts at
`mu_min(x0, s2) > x0^2`, and this extra dissipation costs an O(k^2) error, while the error of the corner itself is
higher order in k. On a well-resolved wave the extra dissipation dominates. The constant control LW+s2f0.85 pays the
same price, less of it (`c = 0.85` against the network's ~0.9-1). This is also why smooth at N = 400 is worse than
S2MAX in the suite. The network has not learnt to return to the corner where the flow is smooth and well resolved.

## Commands

    # r2b (its selection set is now --sel-set suite) and r2c (the default set; also scores the other set, keeps
    # every checkpoint)
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 2 --out build/train/r2b \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set suite
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 2 --out build/train/r2c \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts
    python learned/evaluate.py <weights> --round 2 --label R2N --extra-N 100,200,800 --extra-cfl 0.2,0.8 \
        --out ... --md ...

The checkpoints, configurations and training logs are in `learned/weights/round2/`.
