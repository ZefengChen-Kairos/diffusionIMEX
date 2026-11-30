# Round 2 of the learned dose

Round 2 makes three changes to round 1 (`ROUND1.md`), then trains and evaluates a new network:

1. **Pressure positivity.** The method of arXiv:2608.15837, sections 3.4-3.5, replaces round 1's a-posteriori pressure
   clip. A conservative floor relaxation is added, because the method alone does not bound the internal energy
   (`SPEC.md`, section 11).
2. **The output mapping.** It now reaches beyond the corner of round 1's product set into the exact joint admissible
   set (`SPEC.md`, section 12).
3. **Training data, loss and model selection** (`train.py --round 2`).

## Summary

- **Pressure positivity (section 1).**
  - **The paper's method** (`pos=1`) bounds the pressure as Theorem 1 states, to the accuracy of the linear solves.
    It conserves mass, momentum and energy exactly, and leaves every run that floors nothing bit for bit unchanged.
  - **What it misses.** It does not bound the internal energy. Near vacuum the debt grows until NaN (43 of 885 stress
    runs), and on the LeBlanc tube the error is 6 times round 1's.
  - **The fix.** A conservative floor relaxation (`prelax=1`, not in the paper) removes these failures: no hard
    failure and no runaway in cells with matter on the stress grid. LeBlanc L1(rho) is 4.3e-3, against 7.1e-3 for
    round 1.
- **The exact joint set (section 2).**
  - The network can now go beyond round 1's corner into the exact admissible set. s2 reaches 1.45 (1 - nu^2), below
    the fold (far below it at small nu), and mu covers the whole exact band. The coupled step stays stable inside the
    validated domain.
  - The best constant on the set, LW+s2f0.85, gives 0.968 of S2MAX on the suite.
  - The review found a NaN at cfl 1 in the C++ band; it is fixed, and no result changes.
- **The network (sections 3-5).**
  - **What it learned.** Trained from S2MAX, mainly a larger dispersion coefficient at the frontier
    `mu = mu_min(nu, s2)`, with a `c` that depends on the problem: `s2 ~ 0.85 (1 - nu^2)` on smooth flow at high cfl,
    `~ 1.0` on contacts, 1.1-1.2 at strong shocks.
  - **Selection.** The checkpoint was chosen on problems disjoint from the suite (run r2c, iteration 300).
  - **C++ suite** (21 cases, none used for training or selection): 0.927 of S2MAX, 0.681 of LW-FCT and 0.958 of
    LW+s2f0.85, better than S2MAX on 14 of 21.
    - Gains: contacts -22 %, RP0 -28 %, smooth at cfl 0.4 -28 % and -17 % (N = 100, 200), Lax, MovingSod, Toro3 and
      Toro4 -4 % to -8 % (Sod -1 %).
    - Losses: CollidingStreams +8 % (+6 % to +15 % in the sweeps); smooth at N = 400, +9 % at cfl 0.4 and +4 % at
      cfl 0.95.
  - **Held-out twin problems** (a different mix; held out for r2b's checkpoints): 0.996-0.999 of S2MAX.
    - A smooth entropy wave at 200 cells per wavelength costs a factor 2, which cancels the gains on contacts and
      strong shock tubes.
    - The reason: beyond the corner the band starts above `nu^2`, and that extra dissipation dominates on
      well-resolved smooth flow. The network has not learned to return to the corner there.
  - **Verdict.** Not adopted as a general replacement for S2MAX; worth using where contacts and strong shock tubes
    dominate.
  - **Next** (section 6): resolution-aware training, dissipation behind strong shocks, and the FCT relaxation at
    smooth extrema.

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

The coupled step stays linearly stable on the extended set inside the validated domain (spectral radius - 1
<= 1.4e-13), so the Mach guard is unchanged. Admissibility holds by construction: `viol_joint` stays at round-off.
The twin's band, `bands_jax.band_capped`, agrees with the C++ to about 3e-15 (the edges are ill-conditioned near the
cap). The corner network reproduces S2MAX to round-off per step in both implementations. With converged pressure
solves the final states agree to 6e-14 on sod and smooth; an FCT decision that flips at round-off can still make a
visible difference (dblrare: 6.9e-3 at the default GMRES tolerance).

**cfl = 1 (found by the review).** The C++ first computed the band with `bands1::band_1d`, which tests s2 against
the fold. Near `x0 = 1` the fold and the cap both vanish like `1 - x0`, and the fold loses its relative accuracy:
for `x0` within 3.3e-15 of 1, as at the fastest face of a cfl = 1 run, the band came out empty below the cap. The
network dose then turned the state into NaN (smooth at cfl 1 with r2b's network and with a random network), and
`s2f` above 1.2 (up to the cap 1.45) silently used `mu = mu_upper` at those faces. The C++ now uses `ldo1d::band_capped`, with the
twin's closed forms and brackets (each edge bracketed by `mu = x0`, no fold). It is never empty, and it equals
`band_1d` bit for bit wherever `1 - x0 >= 1e-14` (down to `x0` ~ 1e-30, far below any face of a run). The twin,
so the training, was not affected, and no evaluation run comes near cfl 1 (largest 0.95), so no result changes.
`verify_prototype` check 9 and golden part 8 now include smooth at cfl = 1.

## 3. Training (`train.py --round 2`)

Changes from round 1:
- **Host and mapping.** The round-2 host and mapping: `Opts(dose='net', map2=True, **HOST_FIX2)`.
- **Initial network.** The corner: output biases (-1, 0) and zero output weights give `(a, s2) = (-1, s2_c)` at
  every face, so each step is S2MAX's to round-off (whole runs can differ where an FCT decision flips at round-off).
  The loss is normalised by S2MAX, so 1 means "as good as the corner".
- **Data.** Riemann problems are stronger. The ranges below are those of the generated pools (2 x 2048 problems):
  - pressure ratios up to 1e6;
  - initial density ratios up to 5.9e3 for the contacts and 825 otherwise (99th percentile 0.7e3-1e3). With the
    star states the solutions span density ratios up to ~2e6;
  - collisions with each side drawn up to 10 times the mean sound speed, so `|uR - uL|` reaches 19 times it. Where
    one side is much colder the local Mach number of an initial state reaches ~1e3 (99th percentile ~200);
  - expansions drawn up to 98 % of the vacuum limit. Draws whose star pressure falls below 1e-6 of the initial
    pressure, or whose star density below 1e-4 of the initial density, are rejected, so the pools reach 87 % (star
    pressure down to 2.7e-6 of the initial one);
  - cfl from 0.1 to 0.95.

  Jumps sit on faces and box edges are snapped to faces, so the discrete initial data and the exact solution agree.
- **Loss.** The velocity error is weighted by the exact density, so that near-vacuum cells do not dominate it.
- **Rollouts and truncation windows.** Riemann rollouts are 50 % longer (S = 60 and 120 steps instead of 40 and 80),
  and the truncation windows are K = 30-40 steps instead of 20.
- **Gradient clipping.** Per problem, at 5 times the running median of the bucket's per-problem gradient norms.
- **Model selection.** Every 50 iterations the twin runs a selection set of 13 problems to their final time at
  N = 200. The score is the geometric mean of L1(rho) / L1(S2MAX), and `best.txt` is the checkpoint with the lowest
  score. There are two sets (`train.py --sel-set`):
  - `suite` (`SELECTION_SUITE`, used by run r2b): sod, lax, toro3, toro4, toromod, dblrare, rptworare, the contacts at
    p = 1 and 1e5, smooth at cfl 0.95 and 0.4, an expansion to 80 % of the vacuum limit (rp at u = -+3, p = 0.4) and
    a collision (rp at u = +-3, p = 0.1). **It is not held out.** 11 of its 13 problems are initial-value problems of
    the evaluation suite (toromod is MovingSod). 9 of its runs repeat evaluation runs: its two smooth runs are suite
    runs, and its seven Riemann runs at N = 200, cfl 0.4 are runs of the N sweep.
  - `disjoint` (`SELECTION_DISJOINT`, the default, used by run r2c): no initial-value problem of the evaluation suite
    or of its N and cfl sweeps. It has the same kinds of problem: shock tubes with pressure ratios 10, 100 and 1e4, a
    general Riemann problem, a transonic rarefaction, an asymmetric and a strong shock collision, a moderate expansion
    and one to 76 % of the vacuum limit, a moving contact, a low-Mach contact (p = 1e4), and two smooth entropy waves
    (one at cfl 0.9 moving left, one at M = 0.05 and cfl 0.5).

### Runs

**r2b.** 1200 iterations, batch 16 per bucket, 4 CPU devices, 68 min.
- **Validation pools.** The loss (window-end errors relative to S2MAX, mean over the four buckets) drops to 0.89 by
  iteration 150, then stays within 0.889-0.893. Periodic buckets: 0.79 (N = 100) and 0.83 (N = 200); Riemann
  buckets: 0.973 and 0.961.
- **Suite selection set.** The score is 0.969 at iteration 50 and 0.942 at 150, then between 0.935 and 0.945.
  `best.txt` is iteration 650 (0.9354); the last iteration scores 0.9359.

**r2c.** The same run with the disjoint selection set (`--sel-set disjoint --sel-alt --save-ckpts`).
- **Same run as r2b.** With the same seed, the pools and every update are those of r2b. All 1225 training and
  validation records of the two logs are identical apart from the selection scores and wall-clock times, and so are
  the last weights.
  r2c also scores the suite set, and reproduces r2b's score at every checkpoint. Only the choice of `best.txt` differs.
- **Disjoint-set score.** It is worse than S2MAX at first: 1.042 at iteration 50 and 1.036 at 100. From iteration
  150 on it stays between 0.995 and 1.016 (iterations 250, 300, 650, 750, 1150: 0.997, 0.995, 0.996, 0.997, 0.996;
  400-600: 1.006-1.016).
- **`best.txt`.** Iteration 300 (0.9953). On problems it was not trained on, no checkpoint beats S2MAX by more than
  0.5 %.

### What the network does

The C++ runs record the mean level and the `|A_rho|`-weighted mean `s2_eff` of every run. Values for r2c iteration
300, with r2b iteration 650 in brackets:
- **Level.** Excluding the 5 startup steps (where `a = 0`), its mean level is -0.996 to -1.000 (-0.981 to -1.000),
  against exactly -1 for S2MAX: the network stays at or very near the frontier `mu = mu_min(x0, s2)`.
- **Dispersion.** The effective constant is `c = 0.75 x` the ratio of the network's mean `s2_eff` to S2MAX's. (For
  LW+s2f0.85 this proxy gives 0.84-0.85, against the exact 0.85.) Its values:
  - smooth at cfl 0.95: 0.82-0.85 (0.83-0.86);
  - smooth at cfl 0.4: 0.89-0.90 (0.90-0.91);
  - DoubleRare123 and TwoRare: 0.93 (0.94);
  - Sod 0.96 (0.98), MovingSod 0.98 (1.01), Lax 1.00 (1.03);
  - the contacts 1.01 (1.03), RP0 1.04 (1.05);
  - Blast 1.10 (1.12), Toro3 and Toro4 1.12 (1.14), Toro5 and CollidingStreams 1.16 (1.19).

So the network acts like the constant control on the frontier, with a `c` that depends on the problem: about 0.85 on
smooth flow at high cfl, 1 on contacts, 1.1-1.2 at strong shocks. It does not add dissipation behind strong shocks,
which round 1's R2 had learned: on CollidingStreams its mean level after startup is -0.999 (-0.997).

## 4. Evaluation in C++

The suite of round 1 (21 cases) and the 10 Riemann problems again at N = 100, 200, 800 and at cfl 0.2, 0.8 (50 runs),
every method of the operator on the round-2 host (`evaluate.py --round 2`). Reference points on the 21 cases:
S2MAX / LW-FCT = 0.735, and LW+s2f0.85 / S2MAX = 0.968. Geometric means of L1(rho):

| | r2c it 300 (`best.txt` of r2c) | r2b it 350 | r2b it 650 (`best.txt` of r2b) | r2b it 1200 (last) |
|---|---|---|---|---|
| vs S2MAX | 0.927 | 0.927 | 0.925 | 0.928 |
| vs LW-FCT | 0.681 | 0.681 | 0.679 | 0.682 |
| vs LW+s2f0.85 | 0.958 | 0.958 | 0.956 | 0.959 |
| better than S2MAX on | 14 / 21 | 14 / 21 | 11 / 21 | 11 / 21 |
| better than LW+s2f0.85 on | 14 / 21 | 14 / 21 | 13 / 21 | 13 / 21 |
| vs S2MAX, the three contacts counted once (19 cases) | 0.944 | 0.946 | 0.945 | 0.949 |
| vs S2MAX, the 50 runs of the N and cfl sweeps | 0.958 | 0.955 | 0.957 | 0.959 |
| vs S2MAX: smooth (6) / contacts (3) / Riemann (10) / pulses and blast (2) | 0.942 / 0.781 / 0.952 / 0.997 | 0.955 / 0.767 / 0.951 / 0.998 | 0.958 / 0.750 / 0.948 / 1.004 | 0.969 / 0.745 / 0.950 / 1.003 |

Per case (r2c it 300 vs S2MAX; r2b it 650 in brackets):
- **Gains.**
  - contacts at p = 1, 1e3, 1e5: -22 % (-25 %);
  - RP0: -28 % (-29 %), and -15 % to -29 % in the sweeps;
  - smooth at cfl 0.4: -28 % (-28 %) at N = 100, -17 % (-15 %) at N = 200;
  - Lax -7 % (-7 %), MovingSod -8 % (-12 %), Toro4 -5 % (-6 %), Toro3 -4 % (-5 %). In the sweeps these four gain
    1 % to 10 %, least at cfl 0.8.
- **Losses.**
  - CollidingStreams: +8 % (+8 %), and +6 % to +15 % in the sweeps;
  - smooth at N = 400: +9 % (+14 %) at cfl 0.4 and +4 % (+6 %) at cfl 0.95; at cfl 0.95, N = 200: +2 % (+3 %);
  - Toro5 +3 % (+3.5 %) at N = 400, but -2 % to -6 % in the sweeps; TwoRare +1 % (+1 %).

**Pressure floor.** The network floors no pressure on the 21 suite cases. In the sweeps at cfl 0.2 it floors and
relaxes cells:
- CollidingStreams: 836 cells (841 for r2b), about a third of what LW-FCT (2546), S2MAX (2588) and LW+s2f0.85
  (2480) floor there;
- DoubleRare123: 32 cells (32), against 30 for LW-FCT, 24 for LW+s2f0.85 and none for S2MAX; and 2 cells at
  N = 100.

LW-FCT and EV-FCT also floor 6 cells on the suite case DoubleRare123.

**GMRES cap.** Some pressure solves stop at the iteration cap, with relative residuals of at most 5.4e-10:
- on the contact at p = 1e5, for every method of the operator;
- on RP0 at N = 800 and at cfl 0.8, for every method run there (EV-FCT is not run on the sweeps);
- single solves on RP0 at N = 100-400, for some methods.

**Selection and the suite.** r2b chose its checkpoint on a set that overlaps the suite (section 3). r2c chose on
problems disjoint from it, so for r2c the whole suite is held out.
- **No inflation by the overlap.** The two choices give the same suite numbers, 0.927 and 0.925, and the four
  checkpoints differ by at most 0.003.
- **The suite is not a neutral sample.** Four of its 21 cases are contact problems (the three contacts and RP0),
  where the network gains 22-28 % (r2b it 650: 25-29 %). On the four suite cases outside both selection sets that are not contacts (Toro5,
  CollidingStreams, CollidingPulses, Blast), the network is worse than S2MAX: 1.024 for r2c it 300 and 1.031 for r2b
  it 650. The contacts at p = 1e3 and RP0, outside r2b's set, gain as much as the selected contacts.

Section 5 shows what a different mix of problems gives.

## 5. Held-out problems: the disjoint selection set

The disjoint set (section 3) was not used to train or to choose r2b's checkpoints, so for r2b it is held out. It
chose r2c's checkpoint, so r2c's column is the best of 25 selection scores, not a test. Twin, N = 200, L1(rho)
relative to S2MAX:

| problem | LW-FCT | LW+s2f0.85 | r2b it 350 | r2b it 650 | r2b it 1200 | r2c it 300 (selected here) |
|---|---|---|---|---|---|---|
| shock tube, p ratio 10 | 1.030 | 0.992 | 0.997 | 0.989 | 0.980 | 0.997 |
| shock tube, p ratio 100 | 1.112 | 0.979 | 0.929 | 0.927 | 0.925 | 0.931 |
| shock tube, p ratio 1e4 | 1.133 | 0.974 | 0.916 | 0.914 | 0.913 | 0.918 |
| general | 1.067 | 0.986 | 0.962 | 0.962 | 0.962 | 0.962 |
| transonic rarefaction | 1.044 | 0.988 | 0.988 | 0.986 | 0.988 | 0.988 |
| shock collision | 1.050 | 1.001 | 1.005 | 1.017 | 1.026 | 1.003 |
| strong shock collision | 1.134 | 0.990 | 0.986 | 0.986 | 0.971 | 0.997 |
| expansion | 0.997 | 1.001 | 1.002 | 1.002 | 1.002 | 1.002 |
| expansion to 76 % of vacuum | 1.046 | 0.996 | 1.011 | 1.012 | 1.012 | 1.010 |
| moving contact | 1.435 | 0.940 | 0.775 | 0.761 | 0.758 | 0.786 |
| low-Mach contact (p = 1e4) | 1.449 | 0.939 | 0.777 | 0.763 | 0.759 | 0.786 |
| entropy wave, k = 3, cfl 0.9 | 1.558 | 1.062 | 1.031 | 1.036 | 1.053 | 1.019 |
| entropy wave, k = 1, M = 0.05, cfl 0.5 | 6.278 | 1.249 | 1.962 | 1.964 | 2.063 | 1.821 |
| **geometric mean** | **1.319** | **1.005** | **0.999** | **0.996** | **0.999** | **0.995** |

On problems it was not selected on, r2b is about as good as S2MAX: 0.996-0.999.
- **What holds.** The gains on contacts (-22 % to -24 %) and strong shock tubes (-7 % to -9 %) hold here too.
- **What cancels them.** The smooth entropy wave at 200 cells per wavelength costs a factor 2.
- **r2c.** Even the best of its checkpoints on this set, chosen on it, is only 0.995. Its contact gains are smaller
  (-21 %) and its loss on the wave too (1.82).

The loss grows with resolution at every Mach number, most at cfl 0.5. Entropy wave `k = 1`, `amp = 0.3`, `u0 = 1`,
one period (test `wave`), network / S2MAX for r2c it 300 / r2b it 650 (LW+s2f0.85 / S2MAX in brackets):

| N (cells per wavelength) | cfl | eps = 1 (no M key) | M = 0.3 | M = 0.05 |
|---|---|---|---|---|
| 50 | 0.5 | 1.055 / 1.074 (1.023) | 1.036 / 1.039 (0.993) | 0.830 / 0.814 (0.745) |
| 50 | 0.9 | 1.013 / 1.019 (1.026) | 1.017 / 1.026 (1.038) | 0.867 / 0.854 (0.935) |
| 100 | 0.5 | 1.246 / 1.269 (1.127) | 1.353 / 1.367 (1.119) | 1.190 / 1.203 (0.865) |
| 100 | 0.9 | 1.030 / 1.042 (1.061) | 1.027 / 1.041 (1.071) | 0.930 / 0.933 (1.063) |
| 200 | 0.5 | 1.570 / 1.649 (1.337) | 1.824 / 1.940 (1.433) | 1.821 / 1.964 (1.249) |
| 200 | 0.9 | 1.055 / 1.079 (1.119) | 1.067 / 1.095 (1.157) | 1.042 / 1.096 (1.284) |

**Why.** Beyond the corner the band starts at `mu_min(x0, s2) > x0^2`. That extra dissipation costs an O(k^2) error,
while the corner's own error is of higher order in k, so on a well-resolved wave the extra dissipation dominates.
The effective `c` on this wave (N = 200, from the mean `s2_eff`) shows how much of it each dose pays:
- **cfl 0.5.** The network's `c` is 0.875 (r2c) and 0.885 (r2b), above LW+s2f0.85's 0.85, and it loses more.
- **cfl 0.9.** Its `c` is 0.84-0.85, the constant's, yet it beats LW+s2f0.85 in every cell of the table. There its
  local modulation helps, but not enough to return to the corner.

At N = 200, S2MAX beats both the network and LW+s2f0.85 in every cell. At N <= 100 a larger `c` can still pay at
M = 0.05 (the networks 0.93 at N = 100, cfl 0.9; LW+s2f0.85 0.87 at N = 100, cfl 0.5), and LW+s2f0.85 also wins at
N = 50, cfl 0.5, M = 0.3. The network's losses on smooth flow at N = 400 in the suite fit the same trend. There the
network loses at both cfl, while LW+s2f0.85 gains at cfl 0.4 (0.92) and loses more than the network at cfl 0.95
(1.12). The network has not learned to return to the corner where the flow is smooth and well resolved.

## 6. Assessment and next steps

**The host.** The round-2 host is an improvement in its own right. Positivity holds with exact conservation, the
failures of the paper's method alone are removed, and every run that floors nothing is unchanged.

**The network.**
- **On the suite** (held out for r2c), it is 7 % better than S2MAX in geometric mean and 4 % better than the best
  constant.
- **On a different mix of problems** it is no better than S2MAX. That mix is held out for r2b's checkpoints of the
  same run (0.996-0.999); r2c, selected on it, scores 0.995.
- **Its gains** are on contacts (-22 % to -28 %) and shock tubes (-4 % to -8 %).
- **Its losses** are on well-resolved smooth flow (up to a factor 2 at 200 cells per wavelength) and on
  CollidingStreams (+8 %).

So it is not adopted as a general replacement for S2MAX. It is worth using where contacts and strong shock tubes
dominate.

Next:
1. **Resolution.** Train on pure smooth, well-resolved problems (single and few-mode entropy and acoustic waves at
   50-400 cells per wavelength, N = 400), so that the loss rewards returning to the corner there. Check that the
   features can tell resolution apart.
2. **Strong shocks.** Find out why the level stays at the frontier behind strong shocks, where round 1's R2 added
   dissipation (CollidingStreams), and add stagnation problems of that kind to the data.
3. **FCT bound relaxation at smooth extrema** (item 5 of the round-2 plan): clipping at extrema costs accuracy on
   smooth flow as well.
4. **Evaluation.** Keep the disjoint selection set, and estimate the noise of the scores (bootstrap over problems,
   a second seed).

## Commands

    # r2b (its selection set is now --sel-set suite) and r2c (the default set; also scores the other set, keeps
    # every checkpoint)
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 2 --out build/train/r2b \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set suite
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 2 --out build/train/r2c \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts
    python learned/evaluate.py <weights> --round 2 --label R2N --extra-N 100,200,800 --extra-cfl 0.2,0.8 \
        --out ... --md ...

The checkpoints, configurations and training logs are in `learned/weights/round2/`: r2c iteration 300 (`best.txt`
of r2c), r2b iterations 350, 650 (`best.txt` of r2b) and 1200 (the last of both runs).
