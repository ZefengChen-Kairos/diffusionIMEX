# Round 3 of the learned dose

*In progress: the warm-start run r3w, the FCT relaxation (section 7 of the plan), the seed study and the assessment are being completed.*

Round 2 (`ROUND2.md`, section 6) left two weaknesses of the network:
- **Well-resolved smooth flow.** It went beyond the corner there and lost up to a factor 2.
- **Strong shocks.** Round 1's R2 had learned to add dissipation behind them; round 2 did not, and lost 8 % on
  CollidingStreams.

Round 3 finds the causes and changes the training. The operator and the C++ are those of round 2: round 3 changed
only the training (`train.py --round 3`) and one training-only derivative in the twin (`Opts.clamp_grad`). The FCT
bound relaxation at smooth extrema and noise estimates of the scores are still to do.

<!-- SUMMARY -->

## 1. Diagnosis

### 1.1 The level channel was dead

Map2 clamps the level, `a = clamp(z0, -1, 1)`, and round 2 started every face exactly on the frontier (`z0 = -1`).
- **The mechanism.** Faces that want less dissipation push `z0` below -1, where the clamp's derivative is zero. Through
  the shared weights they pull the other faces down too. Faces where more dissipation would help, once below -1,
  send no gradient back.
- **The evidence.** The raw output `z0` of the network, from the features of C++ last-step dumps:

| network | faces with `z0 < -1` | median `z0` | faces with `a > -0.99` on CollidingStreams (N = 400) |
|---|---|---|---|
| r2c it 300 | 94-100 % | -1.2 to -1.5 | 0-6 |
| r2b it 650 | 94-100 % | -1.6 to -2.8 | 0-6 |
| r2b it 1200 | 92-100 % | -1.8 to -3.7 | 0-4 |
| round 1's R2 (tanh mapping) | 92-100 % | -6 to -8.9 | 16-47 (`z0` up to +0.7) |

  The level sinks with training. R2's `a = tanh(z0)` has a small but nonzero derivative everywhere; with Adam, which
  normalises the step, that sufficed to learn dissipation behind strong shocks.
- **A direct check.** On sod with r2c's network, the derivative of a rollout loss with respect to the level
  channel's output bias is exactly 0. With the fix below it is -1.6e-3.

### 1.2 Well-resolved smooth flow was rare in the data

A quarter of the periodic problems of rounds 1-2 were pure Fourier problems. Their number of modes was uniform in
1..8 with a slow spectral decay, so most of them were under-resolved at N = 100. Single-mode, well-resolved waves were
about 2 % of all training problems.

On under-resolved modes a larger dispersion coefficient helps, so on average the data rewarded `c ~ 0.85-0.9`
everywhere. On well-resolved waves the corner is best (`ROUND2.md`, section 5).

### 1.3 Strong shocks: what the objective rewards

**CollidingStreams in C++.** R2's advantage appears early: its L1(rho) / S2MAX is 0.81 at t = 0.02 and 0.60 at
t = 0.05, then 0.52-0.57 to t = 0.8. So the training horizon (60-120 steps) is not the problem.

**On the round-2 validation pool (rp100, 128 problems)**, R2's loss relative to S2MAX is:
- 0.997 on the collisions;
- 1.009 on the strong ones (`|uR - uL| > 6` times the mean sound speed);
- 1.001 on all problems.

So the round-2 objective gives no reward for R2's dissipation on these problems. Their collisions are asymmetric,
with a moving contact.

**On symmetric collisions**, R2's loss is 0.70-0.84 of S2MAX. These are equal and opposite streams whose collision
point stays at rest, as in CollidingStreams. The table gives the round-2 loss on such problems (twin, N = 200):

| streams (rho, p, Mach), cfl | R2 | r2c it 300 | r3a it 150 | LW-FCT |
|---|---|---|---|---|
| 1, 0.1, 2; cfl 0.4 / 0.8 | 0.738 / 0.844 | 1.048 / 1.040 | 1.023 / 1.032 | 0.969 / 0.985 |
| 1, 0.1, 4; cfl 0.4 / 0.8 | 0.730 / 0.759 | 1.058 / 1.053 | 1.035 / 1.046 | 1.024 / 1.020 |
| 0.5, 1, 3; cfl 0.4 / 0.8 | 0.701 / 0.783 | 1.035 / 1.072 | 1.029 / 1.040 | 0.995 / 0.975 |
| 2, 0.02, 5; cfl 0.4 / 0.8 | 0.700 / 0.737 | 1.044 / 1.023 | 1.035 / 1.020 | 1.002 / 0.993 |
| 1, 1, 8; cfl 0.4 / 0.8 | 0.750 / 0.747 | 1.049 / 1.080 | 1.036 / 1.055 | 1.009 / 1.023 |

Such stagnation problems were missing from the training data.

## 2. Changes

- **`Opts.clamp_grad = 'pass'`** (`twin.clamp_pass`; `SPEC.md`, section 12).
  - **What it does.** The reverse-mode derivative of the two map2 clamps passes a gradient only where a descent step
    moves the clamped value back inside. A level below the frontier can therefore be raised where more dissipation
    lowers the loss.
  - **Values unchanged.** The clamps compute the same values bit for bit, so the C++ is unchanged.
  - **Checked by** golden part 5b.
- **Data, periodic (`PERIODIC_MIX3`).** A quarter of the periodic problems are 1-3 low modes (k <= 3, decay exponent
  1.5-3). That is 33 to 200 cells per wavelength at N = 100 and 200; single modes are 16 % of the periodic problems.
- **Data, Riemann (`RIEMANN_MIX3`).** A tenth of the Riemann problems are stagnation problems:
  - equal and opposite streams at Mach 0.3-10;
  - half with equal states, half with densities within a factor 1.26 (`|u*|` at most half the mean sound speed).
- **Defaults.** `train.py --round 3` sets all three. `--clamp-grad`, `--periodic` and `--riemann` select them one by
  one. The round-2 pools regenerate bit for bit.
- **`--init-from`** starts from given weights; `--init-s2-corner` zeroes the s2 channel (s2 = s2_c under map2). The
  warm start from R2 (section 3) is this.
  - **R2 converted to map2.** Its hidden layers and level channel, with s2 at the corner. It reproduces R2's
    CollidingStreams in C++: L1(rho) 1.38e-2, against 1.38e-2 for R2 and 2.66e-2 for S2MAX.
- **`--clip-early`** (section 6) clips from the first iterations.
- **`--resume`** continues an interrupted run from its last validation.
  - **Why.** The container restarted twice during this round.
  - **Tested.** A run stopped after validation 2 and resumed gives the same records, `last.txt` and `best.txt` as an
    uninterrupted one.

**A design caveat.** The stagnation family and the warm start were chosen after seeing CollidingStreams, a suite case,
fail. The well-resolved smooth data were chosen after seeing smooth at N = 400 fail. The selection set stays
disjoint from the suite, but the suite is not an independent test of these two design decisions.

## 3. Runs

All runs use seed 0, 1200 iterations and the disjoint selection set (`ROUND2.md`, section 3), scored every 50
iterations.

| run | changes from r2c | best on the disjoint set | its score |
|---|---|---|---|
| r2c (round 2) | - | it 300 | 0.9953 |
| r3a | clamp_grad = pass, smooth modes (no stagnation problems); stopped at it 486 by a container restart | it 450 | 0.9907 |
| r3 | clamp_grad = pass, smooth modes, stagnation problems | it 450 | 0.9881 |
| r3w | as r3, warm start from R2 (level), s2 at the corner, `--clip-early` | <!-- R3W --> | |

<!-- R3W-RUN -->

**The level stays on the frontier in r3a and r3, though its channel is live.** At r3a iterations 150 and 300 and
at r3 iteration 450, the raw level is -1.00 on every face of every dump. No face has `a > -0.99`, and the mean level
after startup is -0.9998 to -1.0000. With a gradient available, the network still prefers the frontier. It gets
the dissipation it wants at shocks from a larger `s2`, which raises `mu_min`.

**Disjoint-set ratios at the selected checkpoints** (twin, N = 200, relative to S2MAX):

| problem | r2c it 300 | r3a it 450 | r3 it 450 |
|---|---|---|---|
| shock tube, p ratio 10 | 0.997 | 0.998 | 0.998 |
| shock tube, p ratio 100 | 0.931 | 0.938 | 0.940 |
| shock tube, p ratio 1e4 | 0.918 | 0.926 | 0.929 |
| general | 0.962 | 0.966 | 0.966 |
| transonic rarefaction | 0.988 | 0.990 | 0.990 |
| shock collision | 1.003 | 1.003 | 1.003 |
| strong shock collision | 0.997 | 1.002 | 0.974 |
| expansion | 1.002 | 1.002 | 1.003 |
| expansion to 76 % of vacuum | 1.010 | 1.008 | 1.013 |
| moving contact | 0.786 | 0.822 | 0.830 |
| low-Mach contact | 0.786 | 0.824 | 0.832 |
| entropy wave, k = 3, cfl 0.9 | 1.019 | 1.004 | 1.002 |
| entropy wave, k = 1, M = 0.05, cfl 0.5 | 1.821 | 1.549 | 1.498 |
| **geometric mean** | **0.995** | **0.991** | **0.988** |

The smooth waves improve and the contacts give some of their gain back. The stagnation data improve the strong
(asymmetric) collision.

## 4. Evaluation in C++

The suite (21 cases) and the N and cfl sweeps (50 runs), every method on the round-2 host (`evaluate.py --round 3`).
Geometric means of L1(rho):

| | r2c it 300 | r3a it 450 | r3 it 450 |
|---|---|---|---|
| vs S2MAX | 0.927 | 0.922 | 0.919 |
| vs LW-FCT | 0.681 | 0.677 | 0.676 |
| vs LW+s2f0.85 | 0.958 | 0.953 | 0.950 |
| better than S2MAX on | 14 / 21 | 14 / 21 | 14 / 21 |
| better than LW+s2f0.85 on | 14 / 21 | 16 / 21 | 16 / 21 |
| vs S2MAX, the three contacts counted once | 0.944 | 0.937 | 0.934 |
| vs S2MAX, the 50 sweep runs | 0.958 | 0.957 | 0.953 |
| vs S2MAX: smooth (6) / contacts (3) / Riemann (10) / pulses and blast (2) | 0.942 / 0.781 / 0.952 / 0.997 | 0.919 / 0.789 / 0.955 / 0.988 | 0.912 / 0.794 / 0.952 / 0.986 |

Per case, r3 it 450 vs S2MAX (r2c it 300 in brackets):
- **Smooth flow.**
  - at N = 400: -7 % (+9 %) at cfl 0.4 and +2 % (+4 %) at cfl 0.95;
  - at N = 100, 200 and cfl 0.4: -25 % (-28 %) and -20 % (-17 %).
- **Contacts:** -21 % (-22 %); RP0 -28 % (-28 %).
- **Shock tubes:** Lax -7 % (-7 %), MovingSod -7 % (-8 %), Toro3 -4 % (-4 %), Toro4 -5 % (-5 %).
- **CollidingStreams:** +6 % (+8 %), and +4 % to +10 % in the sweeps.
- **Others:** Toro5 +2 % (+3 %), Blast -3 % (-1 %).

**Resolution study** (entropy wave k = 1, one period; network / S2MAX for r3 it 450 / r2c it 300, LW+s2f0.85 in
brackets):

| N | cfl | eps = 1 | M = 0.3 | M = 0.05 |
|---|---|---|---|---|
| 50 | 0.5 | 1.004 / 1.055 (1.023) | 1.044 / 1.036 (0.993) | 0.895 / 0.830 (0.745) |
| 50 | 0.9 | 1.007 / 1.013 (1.026) | 1.008 / 1.017 (1.038) | 0.862 / 0.867 (0.935) |
| 100 | 0.5 | 1.149 / 1.246 (1.127) | 1.235 / 1.353 (1.119) | 1.126 / 1.190 (0.865) |
| 100 | 0.9 | 1.016 / 1.030 (1.061) | 1.012 / 1.027 (1.071) | 0.907 / 0.930 (1.063) |
| 200 | 0.5 | 1.364 / 1.570 (1.337) | 1.539 / 1.824 (1.433) | 1.498 / 1.821 (1.249) |
| 200 | 0.9 | 1.028 / 1.055 (1.119) | 1.032 / 1.067 (1.157) | 0.969 / 1.042 (1.284) |

The penalty on well-resolved waves shrinks by a quarter to a third but does not vanish. At cfl 0.5 the network still
pays for its dispersion coefficient: its effective `c` on smooth flow is 0.85-0.86 at cfl 0.4 (r2c: 0.89-0.90) and
0.80-0.82 at cfl 0.95 (r2c: 0.82-0.85).

<!-- R3W-EVAL -->

## 5. What the network does

r3 it 450 (C++ dumps):
- **Level.** On or within 2e-4 of the frontier everywhere after startup.
- **Effective `c`** (0.75 times its mean `s2_eff` relative to S2MAX's):
  - smooth flow 0.80-0.86;
  - contacts and rarefactions 0.97-0.98, Sod and MovingSod 0.98, Lax 0.99;
  - RP0 1.04, CollidingStreams 1.06, Toro3 and Toro4 1.07-1.08, Blast 1.07, Toro5 1.10.

It is still a frontier dose with a problem-dependent dispersion coefficient. It now stays closer to the corner on
smooth flow and goes less far beyond it at shocks than r2c (CollidingStreams 1.06 against 1.16).

## 6. A gradient explosion through the features

A first warm-start run (`r3w_poisoned`) froze at iteration 3.
- **What happened.** A per-problem gradient of norm 1.5e24 reached Adam unclipped: per-problem clipping only started
  after 64 norms and global clipping after 20. The Adam moments became ~1e10 (`m`) and ~1e18 (`sqrt(v)`), every
  later step ~1e-9, and the weights stopped changing.
- **The problem.** rp200 pool index 1024: a collision with a cold stream at Mach ~38 (`L = (0.113, 2.65, 42.2)`,
  `R = (0.134, -24.1, 0.0384)`).
- **The cause**, by elimination, with the same network on that problem:

| twin setting | per-problem gradient norm |
|---|---|
| as trained | 1.5e24 |
| FCT factors frozen (`fct_grad = 'frozen'`) | 7.6e23 |
| network inputs frozen (`feat_grad = 'frozen'`) | 3.8 |
| without the floor relaxation | 29 (but a different trajectory) |

  So the gradient comes through the features. The pressure smoothness features have derivatives up to
  `1 / (1e-6 ref)`, and `ref` is ~`p_eps` on floored cells. A network that adds dissipation behind strong shocks
  leads there; the round-2 networks did not.
- **`--clip-early`.** Per-problem clipping from iteration 1 (the first cap from the batch's own median), global
  clipping from iteration 2, and the clipped norms in the history. With it, r3w trains normally: gradient norms
  20-34, never clipped globally in the first 50 iterations. The default stays off, so r2b-r3 reproduce; their norms
  stayed below 9.
- **Open.** The feature derivative near the floor itself is not regularised. A gradient-only regularisation (like
  `fct_grad = 'reg'`) would remove the outliers at the source.

## 7. Assessment and next steps

<!-- ASSESSMENT -->

## Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 3 --out build/train/r3 \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 3 --out build/train/r3w \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts --clip-early \
        --init-from learned/weights/round1/r2_it250.txt --init-s2-corner
    python learned/train.py ... --resume       # after an interruption, with the run's own arguments
    python learned/evaluate.py <weights> --round 3 --label R3 --extra-N 100,200,800 --extra-cfl 0.2,0.8 --out ... --md ...

The checkpoints, configurations and logs are in `learned/weights/round3/`.
