# Round 3 of the learned dose

Round 2 (`ROUND2.md`, section 6) left two weaknesses of the network:
- **Well-resolved smooth flow.** It went beyond the corner there and lost up to a factor 2.
- **Strong shocks.** Round 1's R2 had learned to add dissipation behind them; round 2 did not, and lost 8 % on
  CollidingStreams.

Round 3 finds the causes and changes the training (sections 1-6). It also adds an optional relaxation of the FCT
bounds at smooth extrema (section 7) and measures how much of the differences between runs is noise (section 4.1).
- **Training changes.** `train.py --round 3`, and one training-only derivative in the twin (`Opts.clamp_grad`). On the
  plain FCT bounds the operator and the C++ are those of round 2.
- **The relaxation.** `fctrelax=<kappa>`, `SPEC.md` section 13: a change of the operator, off by default, so every
  earlier result is unchanged.

## Summary

- **Why round 2 missed (section 1).**
  - The level channel had no gradient below the frontier (the clamp).
  - Well-resolved single-mode waves were about 2 % of the data (smooth problems with at most 3 low modes about 7 %).
  - The objective rewarded R2's dissipation behind strong shocks mainly where the collision point stays at rest:
    much on symmetric collisions (0.70-0.84 of S2MAX), which were missing from the data, and about 3 % on the few
    round-2 collisions whose contact is nearly at rest.
- **r3 (sections 2-5).** A straight-through derivative of the clamps toward the inside (training only), one to three
  low modes (k <= 3) and stagnation problems in the data. At iteration 450:
  - suite 0.919 of S2MAX (r2c: 0.927);
  - smooth at N = 400, cfl 0.4: 0.926 (r2c: 1.090);
  - CollidingStreams 1.056 (r2c: 1.076);
  - the penalty on well-resolved waves shrinks by about a third.

  The level still sits on the frontier: the network adds dissipation at shocks through `s2` beyond the corner.
- **Noise (section 4.1).** Three seeds of each recipe: the r3 recipe beats r2c's for every seed on the suite (0.911-0.919
  against 0.925-0.927), smooth flow and CollidingStreams, and loses for every seed on the contacts. Between seeds of one
  recipe the suite score varies by up to 0.8 %; the selected checkpoint is about 1 % better than its run's typical
  checkpoint on the selection set.
- **Warm start from round 1's R2 (r3w, section 3).** R2's dissipation behind strong shocks is lost within 50
  iterations. The one-sided clamp derivative then lets the level cross the frontier unchecked, and the run becomes
  unstable.
- **A gradient explosion (section 6).** It came through the pressure smoothness features near the floor and froze one
  run; `--clip-early` prevents it.
- **FCT bounds relaxed at smooth extrema (section 7, `SPEC.md` section 13).** S2MAX gains 2.9 % on the suite: 8 % on
  smooth flow, 3.6 % on Toro3 and Toro4, 2 % on the blast. It loses nothing measurable elsewhere. The curvature-ratio
  test is essential: without it the relaxation feeds the wiggles behind shocks and at contacts (Lax up to 41 % and
  Toro5 up to 77 % worse; the pure contact RP0 up to 187 times).
- **r3x, trained on the relaxed host (section 7.5).**
  - **Smooth flow.** It beats S2MAX on the suite's smooth cases on average (0.954), but still loses by up to 4 % at
    cfl 0.95.
  - **Resolution.** It nearly removes the resolution penalty at cfl 0.5 (1.05-1.09 at N = 200), though at cfl 0.9 the
    M = 0.05 wave still costs 18 %.
  - **Net.** It keeps less of the gains on the contacts (RP0 included) and on Toro3 and Toro4, so on the relaxed host
    r3 as trained (0.936 of S2MAX) beats it (0.954).
- **Verification.** The golden test (new part 9) and `verify_prototype.py` (new check 10) pass. An independent review
  of the relaxation found 16 issues; all are fixed. They include a relaxation at transmissive boundaries, two checks
  that could not fail, and a gradient problem whose relaxed bound never bound.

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
- **A direct check.** On sod (twin, N = 50) with r2c's network, take the derivative of `mean((rho - rho_0)^2)` with
  respect to the level channel's output bias.
  - Over 10 steps (5 of them startup steps) it is exactly 0 with the plain clamp, and -1.8e-3 with the fix below.
  - Over 30-60 steps the plain clamp gives -3e-5 to -4e-5, from the few faces above the frontier. That is about a
    hundredth of the fix's -4.0e-3 to -4.3e-3.

### 1.2 Well-resolved smooth flow was rare in the data

About a third (35 %) of the periodic problems of rounds 1-2 were pure Fourier problems. Their number of modes was
uniform in 1..8 with a slow spectral decay, so most of them were under-resolved at N = 100. Single-mode, well-resolved
waves were about 2 % of all training problems.

On under-resolved modes a larger dispersion coefficient helps, so on average the data rewarded `c ~ 0.85-0.9`
everywhere. On well-resolved waves the corner is best (`ROUND2.md`, section 5).

### 1.3 Strong shocks: what the objective rewards

**CollidingStreams in C++.** R2's advantage appears early: its L1(rho) / S2MAX is 0.81 at t = 0.02 (41 steps) and
0.60 at t = 0.05 (101 steps), then about 0.5 (0.49-0.58 at t = 0.1, 0.2, ..., 0.8). So the training horizon (60-120
steps) is not the problem.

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
  1.5-3). That is 33 to 200 cells per wavelength at N = 100 and 200; single modes are 11 % of the periodic problems.
- **Data, Riemann (`RIEMANN_MIX3`).** A tenth of the Riemann problems are stagnation problems:
  - equal and opposite streams at Mach 0.3-10;
  - half with equal states, half with densities within a factor 1.26 (`|u*|` at most 0.58 of the mean sound speed,
    reached at Mach 10; below 0.2 of it up to Mach 3).
- **Defaults.** `train.py --round 3` sets all three. `--clamp-grad`, `--periodic` and `--riemann` select them one by
  one. The round-2 pools regenerate bit for bit.
- **`--init-from`** starts from given weights (an 8-32-32-2 network, read as the C++ reader reads it, before
  anything is written; not a file the run, or a resume of it, overwrites or deletes, nor one linked to such a file);
  `--init-s2-corner` zeroes the s2 channel (s2 = s2_c under map2). The warm start from R2 (section 3) is this.
  `--init-bias`, `--init-bias-s2` and `--init-gain` do not apply with it and are refused.
  - **R2 converted to map2.** Its hidden layers and level channel, with s2 at the corner. It reproduces R2's
    CollidingStreams in C++: L1(rho) 1.38e-2, against 1.38e-2 for R2 and 2.66e-2 for S2MAX.
- **`--clip-early`** (section 6) clips from the first iterations.
- **`--resume`** continues an interrupted run from its last validation, with the run's own arguments except
  `--overwrite`, and `XLA_FLAGS` (the number of devices is part of the configuration).
  - **Why.** The container restarted twice during this round.
  - **Tested.** A run stopped after validation 2 and resumed gives the same records, `last.txt` and `best.txt` as an
    uninterrupted one, also with a warm start whose file was deleted in between (a resume reads its parameters from
    `resume.pkl`).
  - **Safeguards.** `resume.pkl` records the run's configuration and a fingerprint of the training code (and of the
    jax, jaxlib and numpy versions). A `resume.pkl` of another configuration is refused, and a resume with changed code
    is reported (`code_changed` in the log), as it is then not guaranteed to be bit for bit. The `resume.pkl` files of
    the runs in this document predate these records: they are resumed with a warning (`unchecked` in the log). Any
    `resume.pkl` must match the log, which holds a validation at its iteration. The log is rewritten atomically.
    `--init-from`, which a resume does not read, is accepted as recorded or as another path to the same file (a
    relative recorded path is taken from the current directory or from any directory above `--out`).
  - **Fresh runs.** A fresh run refuses a directory that holds a run (its `config.json`). `--overwrite` replaces that
    run: its outputs, checkpoints included, are deleted first and `config.json` last, so none of them stays next to the
    new run's (after an interrupted `--overwrite` the directory still holds a run). Invalid option values are refused
    before anything is written: unknown buckets, `--val-every` or `--val` below 1, a batch outside 1 to `--pool` or not
    divisible by the number of devices, a negative `--iters` or `--seed`, `--sel-N` below 3, and a non-finite or
    negative `--lr` or `--init-gain` (or a non-finite `--init-bias*`). Pools and validation sets may have any size:
    they run in chunks padded to a multiple of the devices. A bucket left with fewer than `--batch` problems, or with
    no validation problem, by the problems whose baseline run is invalid stops the run with a message.

**A design caveat.** The stagnation family and the warm start were chosen after seeing CollidingStreams, a suite case,
fail. The well-resolved smooth data were chosen after seeing smooth at N = 400 fail. The selection set stays
disjoint from the suite, but the suite is not an independent test of these two design decisions.

## 3. Runs

The runs of this section use seed 0 (other seeds: section 4.1), 1200 iterations and the disjoint selection set
(`ROUND2.md`, section 3), scored every 50 iterations.

| run | changes from r2c | best on the disjoint set | its score |
|---|---|---|---|
| r2c (round 2) | - | it 300 | 0.9953 |
| r3a | clamp_grad = pass, smooth modes (no stagnation problems); stopped at it 486 by a container restart | it 450 | 0.9907 |
| r3 | clamp_grad = pass, smooth modes, stagnation problems | it 450 | 0.9881 |
| r3w | as r3, warm start from R2 (level), s2 at the corner, `--clip-early`; unstable, stopped at it 234 | it 0 (the start) | 0.9931 |

r3a predates the stagnation family and `--riemann`: its configuration has no `riemann` key, and `--round 3` now
includes the stagnation problems. It is reproduced by `--round 3 --riemann 2` (its pools regenerate bit for bit).

**r3w loses R2's shock dissipation, then the level crosses the frontier unchecked.** The raw level `z0` of its
checkpoints, from C++ last-step dumps (N = 400):

| checkpoint | rptwoshocks, T = 0.8: largest `z0`, faces with `a > -0.99` | sod: median `z0` | smooth, cfl 0.4: median `z0`, faces with `a > -0.99` |
|---|---|---|---|
| it 0 (R2 converted) | +0.72, 11 | -8.86 | -8.74, 0 |
| it 50 | -1.46, 0 | -6.13 | -4.57, 0 |
| it 100 | -0.73, 6 | -1.97 | -0.94, 380 of 401 |
| it 150 | -0.81, 4 | -1.15 | -1.07, 0 |

- **Shock dissipation lost.** By iteration 50, R2's dissipation behind strong shocks is gone. The objective does not
  reward it (section 1.3), and the stagnation problems are too few to keep it. On the disjoint set, the strong
  collision goes from 0.921 of S2MAX at the start to 0.992.
- **The level rises unchecked.** Below the frontier, `clamp_pass` passes only the gradients that would raise the level,
  so nothing holds the smooth faces back until they cross.
  - At iteration 98 they cross at once: `z0 = -0.94` on 95 % of the faces of smooth.
  - The periodic training losses jump from about 0.9 to 2-6 times S2MAX's.
  - The selection score reaches 1.57 at iteration 100, with the M = 0.05 entropy wave at 38 times S2MAX's error.
- **Afterwards.** On smooth flow the level falls back just below the frontier (median `z0` -1.03 to -1.07 at iteration
  150; sod -1.15), and the training oscillates: selection 1.07-1.10 at iterations 150-200. I stopped the run at
  iteration 234. Its best checkpoint is its starting point.
- **When `clamp_pass` is safe.** It works when the level starts on the frontier (r3a, r3): there the faces sit at the
  boundary, and the gradients from both sides act from the first step. Far below the frontier it is blind on one
  side. A warm start would need the level moved to the frontier first, or a two-sided straight-through derivative.

**The level stays on the frontier in r3a and r3, though its channel is live.** At r3a iterations 150 and 300 and at r3
iteration 450, the raw level is -1.00 on every face of every dump. No face has `a > -0.99`, and the mean level after
startup is -0.9988 to -1.0000 (r3a it 300: -0.9988 to -0.9997; r3a it 150 and r3 it 450: -0.9998 to -1.0000). With a
gradient available, the network still prefers the frontier. It gets the dissipation it wants at shocks from a larger
`s2`, which raises `mu_min`.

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
| vs S2MAX, the three contacts counted once | 0.944 | 0.937 | 0.933 |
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

The penalty on well-resolved waves shrinks by about a third (the excess over S2MAX at N = 100-200, cfl 0.5 falls by
33-40 %) but does not vanish.
- **More than its mean dispersion coefficient.** On these waves the network's effective `c` is 0.84-0.85 (r2c:
  0.875-0.885), the same as LW+s2f0.85's. Yet it loses more than LW+s2f0.85 in 8 of the 9 cells at cfl 0.5.
- **On the suite's smooth flow** its `c` is 0.85-0.86 at cfl 0.4 (r2c: 0.89-0.90) and 0.80-0.82 at cfl 0.95 (r2c:
  0.82-0.85).

### 4.1 How much of this is noise

The recipes of r2c (round 2) and r3 were each trained with seeds 0, 1 and 2. The seed sets the training pools, the
initial weights' random draws and the batch order; the selection set is the same. Each run's selected checkpoint was
evaluated in C++ as in section 4 (plain host; "other" = the pulses and the blast):

| recipe | seed | selected | disjoint set | suite vs S2MAX | sweeps vs S2MAX | vs LW+s2f0.85 | smooth / contacts / Riemann / other | CollidingStreams | smooth N = 400, cfl 0.4 |
|---|---|---|---|---|---|---|---|---|---|
| r2c | 0 | it 300 | 0.9953 | 0.927 | 0.958 | 0.958 | 0.942 / 0.781 / 0.952 / 0.997 | 1.076 | 1.090 |
| r2c | 1 | it 1100 | 0.9966 | 0.925 | 0.956 | 0.956 | 0.956 / 0.752 / 0.949 / 1.002 | 1.087 | 1.127 |
| r2c | 2 | it 900 | 0.9940 | 0.927 | 0.960 | 0.958 | 0.949 / 0.771 / 0.951 / 1.001 | 1.075 | 1.100 |
| r3 | 0 | it 450 | 0.9881 | 0.919 | 0.953 | 0.950 | 0.912 / 0.794 / 0.952 / 0.986 | 1.056 | 0.926 |
| r3 | 1 | it 100 | 0.9889 | 0.911 | 0.949 | 0.942 | 0.910 / 0.790 / 0.939 / 0.975 | 1.048 | 0.831 |
| r3 | 2 | it 400 | 0.9875 | 0.914 | 0.952 | 0.945 | 0.908 / 0.786 / 0.946 / 0.983 | 1.036 | 0.941 |

- **Within a run.** From iteration 150 on, the disjoint score of successive checkpoints scatters with a standard
  deviation of 0.005-0.008 (ranges 0.987-1.010 for r3's seeds, 0.994-1.029 for r2c's). The selected checkpoint is the
  best of the run's 25 validations: 0.6-1.3 % below the mean of its checkpoints from iteration 150 on, so optimistic
  by about that much. Where it falls is partly chance: iterations 100-450 for r3, 300-1100 for r2c.
- **Across seeds.** The suite score of the selected checkpoint varies by 0.8 % between r3's seeds (0.911-0.919) and
  0.2 % between r2c's (0.925-0.927).
- **Between the recipes.** r3's recipe is better than r2c's for every seed on:
  - the disjoint set, the suite (mean 0.915 against 0.926), the sweeps and the control;
  - smooth flow (0.908-0.912 against 0.942-0.956), smooth N = 400 at cfl 0.4, and CollidingStreams (1.036-1.056
    against 1.075-1.087).

  r2c's recipe is better for every seed on the contacts (0.752-0.781 against 0.786-0.794). The Riemann problems
  overlap. A complete separation of three seeds against three is the strongest a permutation test can give with
  three seeds each (p = 0.05, one-sided), so the gain of round 3 is real but small: about 1 % on the suite.
- **What this means for single numbers.** A difference of less than about 1 % between two single runs (for example r3
  against r3a in section 4: 0.919 against 0.922) is within the noise. r3x against r3 on the relaxed host (0.954
  against 0.936, section 7.5) is about twice that, but r3x is a single seed.

## 5. What the network does

r3 it 450 (C++ dumps):
- **Level.** Within 6e-4 of the frontier on every face of the last-step dumps (`a <= -0.9994`); its mean after
  startup is within 2e-4 of it on the 21 suite cases.
- **Effective `c`** (0.75 times its mean `s2_eff` relative to S2MAX's):
  - smooth flow 0.80-0.86;
  - contacts and rarefactions 0.97-0.98, Sod and MovingSod 0.98, Lax 0.99;
  - RP0 1.04, CollidingStreams 1.06, Toro3 and Toro4 1.07-1.08, Blast 1.07, Toro5 1.10.

It is still a frontier dose with a problem-dependent dispersion coefficient. Compared with r2c:
- **Smooth flow and strong shocks.** It stays closer to the corner on smooth flow and goes less far beyond it at the
  strong shocks (CollidingStreams 1.06 against 1.16, Toro3-5 1.07-1.10 against 1.12-1.16).
- **Weaker waves.** On Sod, MovingSod, the rarefactions and the colliding pulses it goes slightly further (0.95-0.98
  against 0.92-0.98).

## 6. A gradient explosion through the features

A first warm-start run (`r3w_poisoned`) stopped learning at iteration 3.
- **What happened.** At iteration 3 one problem's gradient, of norm 8.0e22, reached Adam unclipped (batch gradient
  1.2e21): per-problem clipping only started after 64 norms of a bucket and global clipping after 20.
- **Its effect on Adam.** The moments became up to ~3e19 (`m`) and ~1e17-1e19 (`sqrt(v)`), so later gradients (norm
  ~20) no longer counted. The momentum of that one gradient kept moving every weight by ~2e-4 per iteration, decaying
  by 0.9 per iteration: up to 4.8e-3 by iteration 50, with the selection score going from 0.993 to 1.032. The weights
  stopped changing after about iteration 100 (selection 1.035).
- **The problem.** rp200 pool index 1024: a collision with a cold stream at Mach ~38 (`L = (0.113, 2.65, 42.2)`,
  `R = (0.134, -24.1, 0.0384)`).
- **The cause**, by elimination, with the starting network (R2 converted) on that problem, where its gradient norm
  is 1.5e24:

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
  clipping from iteration 2, and the clipped norms in the history.
  - With it, r3w trains past the explosion: gradient norms 12-34, never clipped globally in the first 50 iterations.
    Its later instability is the other problem (section 3).
  - The default stays off, so r2b-r3 reproduce (r3a with `--riemann 2`, section 3); their norms stayed below 9.
- **Open.** The feature derivative near the floor itself is not regularised. A gradient-only regularisation (like
  `fct_grad = 'reg'`) would remove the outliers at the source.

## 7. FCT bounds relaxed at smooth extrema

The FCT of section 5 of `SPEC.md` keeps the density of every cell within the extremes of its neighbourhood, so it
clips smooth extrema. Round 3 adds an optional relaxation of those bounds (`fctrelax=<kappa>`, `SPEC.md`, section 13),
off by default.

### 7.1 What the clipping costs

Ratio of L1(rho) with FCT off to with FCT on (C++, round-2 host):

| | S2MAX | LW-FCT | LW+s2f0.85 |
|---|---|---|---|
| smooth (`2 + sin^4`), cfl 0.4, N = 100 / 200 / 400 | 0.909 / 0.842 / 0.796 | 1.051 / 0.892 / 0.805 | 0.895 / 0.874 / 0.899 |
| smooth, cfl 0.95, N = 100 / 200 / 400 | 0.999 / 1.000 / 0.993 | 0.995 / 0.946 / 0.908 | 0.999 / 1.000 / 1.000 |
| entropy wave k = 1 (amplitude 1e-3), cfl 0.5, N = 50 / 100 / 200 | 0.995 / 0.999 / 1.000 | 0.810 / 0.713 / 0.650 | 0.996 / 1.001 / 1.000 |

- **Where.** On smooth at N = 400, cfl 0.4, with S2MAX, the cost sits at the two maxima (x = +-0.5). The 60 cells
  around them (30 each) carry 1.44e-4 of the L1 error with FCT and 6.0e-5 without, and the peak is 2.99849 against
  2.99947 without FCT (exact 2.99988): terracing.
- **Entropy waves.** On an entropy wave of amplitude 1e-3 at eps = 1, the FCT limits 1-4 % of the faces of S2MAX (about
  two faces per step; N = 200 down to 50, cfl 0.5) and costs nothing measurable. At low Mach number it matters: on the
  waves of the resolution study (amplitude 0.3) at M = 0.05, the relaxation of 7.2 reduces S2MAX's error by 4-8 % at cfl
  0.5 and by 26-33 % at cfl 0.9 (N = 50-200). At eps = 1 and M = 0.3 it changes S2MAX by at most 5 %.

### 7.2 The relaxation, and a first version that failed

The relaxation raises the upper bound of a cell next to a local maximum of `rho^n` by `kappa |c|`. Here `c` is the
minmod of the three second differences around the cell (the lower bound next to a minimum likewise). `kappa >= 1/8`
covers the exact translation of a parabola.

- **The first version failed.** It had no further condition. On the 10 Riemann problems of the suite (N = 400), with
  LW-FCT, S2MAX, the control and R3 and `kappa` in {0.125, 0.25, 0.5, 1}, it made 124 of the 160 combinations worse:
  - Lax 12-41 %, Toro5 17-77 %;
  - RP0 1.5-2.0 times, and 55-187 times in three combinations;
  - Toro3 with LW-FCT at `kappa = 0.125` did not reach the final time: its time step collapsed.

  These numbers are for the current code with `fctratio=0`. Before the transmissive-boundary fix below, Toro3 with
  LW-FCT at `kappa = 0.5` reached 8.7 times the error instead.
- **The cause.** The cells it relaxed there are the dispersive wiggles behind shocks. Their curvature has one sign
  over three cells, but it varies strongly from cell to cell. On the plain runs of Lax and Toro3 (LW-FCT, N = 400) the
  median ratio `min |d| / max |d|` of those cells is 0.20 and 0.11, and 2 % reach 0.75. A relaxation proportional to
  their curvature lets them grow step by step.
- **The fix.** The relaxation now also needs `min |d| >= sigma max |d|` over the three second differences, with
  `sigma = 1/2`. This is a smooth-extremum test like MOOD's `u2` detection (curvatures of one sign and of comparable
  size).
  - **Resolution covered.** The cell averages of a cosine with `m` cells per wavelength pass it at the maximum for
    `m >= 9` wherever the maximum sits (`m >= 6` if it sits at a cell centre); 2-5-cell wiggles fail.
  - **Neighbour cells.** When the maximum crosses a face, the cell that has to rise is often the neighbour. With
    `kappa = 1/4` every rise is covered from `m = 12` on; at `m = 9-11`, 5-42 % are still clipped, by at most 0.11
    `|d|` (`SPEC.md`, section 13).
- **Transmissive boundaries.** A first version also relaxed the cells within two cells of a transmissive boundary. The
  clamped extension makes a monotone profile look like an extremum there. RP0 with S2MAX changed by up to 4.6e-5
  absolute (5e-8 of its density scale of 1000), less than the 1.5e-7 that round-off curvature still causes (7.3);
  found in review. Those cells are now excluded. All numbers below are for the corrected version.

### 7.3 Suite sweep of kappa and sigma

Geometric mean over the 21 suite cases of L1(rho) relaxed / plain, the same method on both sides (C++). R3 is r3 it 450,
trained on the plain bounds.

| method | kappa 0.125, sigma 1/2 | 0.25, 1/2 | 0.5, 1/2 | 0.25, 3/4 | 0.5, 3/4 |
|---|---|---|---|---|---|
| LW-FCT | 0.979 | 0.981 | 0.981 | 0.979 | 0.979 |
| S2MAX | 0.973 | 0.971 | 0.971 | 0.976 | 0.976 |
| LW+s2f0.85 | 0.978 | 0.976 | 0.976 | 0.983 | 0.983 |
| R3 | 0.997 | 0.989 | 0.989 | 0.996 | 0.996 |

- **S2MAX at `kappa = 0.25`, `sigma = 1/2`, by group:** smooth 0.920, contacts 1.000, Riemann 0.991, pulses and blast
  0.990. On smooth at cfl 0.4 it is 0.912 / 0.844 / 0.796 at N = 100 / 200 / 400: the whole gain of switching FCT off
  (7.1).
- **Robust in `kappa`.** For S2MAX, LW-FCT and the control, the smooth cases do not depend on `kappa` from 0.125 to
  0.5: the relaxed bounds no longer bind at the smooth extrema.
- **Overshoot.** The largest increase of the suite's overshoot measure is 0.0005 of the density range for S2MAX and
  the control. For LW-FCT it is 0.009, on TwoRare, whose centre undershoot (rho 0.064 against the exact 0.211) is
  0.187 of the range already.
  - Per step the limited density may go past the plain bounds. Check 10 of `verify_prototype.py` finds up to 3 % of
    `max(1, rho^max)` over its 16 cases (most on the Riemann problems), and the final states stay as above.
  - On piecewise-constant states the curvature is round-off; it can still pass the conditions. On RP0 with S2MAX this
    changes the final density by 1.5e-7 relative.
- **The network trained on the plain bounds** gains on the Riemann problems (0.963) and the blast (0.946), but loses
  on smooth flow at cfl 0.4 (1.02-1.11). Its blast density overshoots by 3.7 % of the range, against 0 on the plain
  bounds. It relied on the clipping, so it has to be retrained on the relaxed host (section 7.5).
- **The choice.** `kappa = 0.25` (twice the parabola's need), `sigma = 1/2`.

### 7.4 The relaxed host in C++

The suite and the sweeps, every method of the operator with `fctrelax=0.25` (`evaluate.py --round 3 --fct-relax
0.25`), R3 = r3 it 450 as trained on the plain bounds. Geometric means of L1(rho):

| | suite (21) | sweeps (50) |
|---|---|---|
| LW-FCT, relaxed / plain | 0.981 | 1.001 |
| EV-FCT, relaxed / plain | 0.979 | - |
| S2MAX, relaxed / plain | 0.971 | 0.988 |
| LW+s2f0.85, relaxed / plain | 0.976 | 0.985 |
| R3, relaxed / plain | 0.989 | 0.975 |
| R3 vs S2MAX, both relaxed (both plain) | 0.936 (0.919) | 0.941 (0.953) |
| R3 vs LW+s2f0.85, both relaxed (both plain) | 0.963 (0.950) | |
| S2MAX vs MEC, relaxed (plain) | 0.678 (0.698) | |

- **The constant controls gain.** S2MAX gains on:
  - smooth flow (0.920);
  - Toro3 and Toro4 (0.964 each);
  - the blast (0.981);
  - Lax and Toro5, by 1 % (0.991, 0.990).

  It changes the other cases by at most 0.3 %.
- **The network gains less on the suite and more in the sweeps.** Its smooth cases at cfl 0.4 get worse (N = 100,
  200, 400: 1.108, 1.079, 1.024 of its plain-bound error). Toro3 and Toro4 get better (0.851, 0.849).
- **On the relaxed host it now loses to S2MAX on smooth flow:** 1.024 by group, 1.191 at N = 400, cfl 0.4. It still
  wins on the contacts (0.794) and the Riemann problems (0.925, from 0.952).

### 7.5 A network trained on the relaxed host (r3x)

r3x is the r3 recipe on the relaxed host (`train.py --round 3 --fct-relax 0.25`, seed 0). The loss normalisation and
the selection baselines are relaxed as well. Its disjoint-set score is best at iteration 100 (0.9914 of the relaxed
S2MAX) and stays at 1.00-1.02 afterwards.

**The run was interrupted twice.**
- **A bug fix.** The first r3x run (before the transmissive-boundary fix of 7.2) was stopped and discarded.
- **A full disk.** The second run was resumed from its iteration-50 checkpoint with `--resume`; one log record had
  been cut off and was dropped.

C++, every method relaxed (`evaluate.py --round 3 --fct-relax 0.25`), against S2MAX on the same host:

| | r3x it 100 | r3 it 450 (trained on the plain bounds) |
|---|---|---|
| suite (21) | 0.954 | 0.936 |
| sweeps (50) | 0.964 | 0.941 |
| vs LW-FCT / vs LW+s2f0.85 | 0.694 / 0.981 | 0.681 / 0.963 |
| smooth / contacts / Riemann / pulses and blast | 0.954 / 0.919 / 0.959 / 0.983 | 1.024 / 0.794 / 0.925 / 0.968 |
| smooth, cfl 0.4, N = 400 | 0.932 | 1.191 |
| CollidingStreams | 1.005 | 1.055 |
| RP0, Toro3, Toro4 | 0.853, 0.936, 0.930 | 0.718, 0.846, 0.836 |
| better than S2MAX on | 14 / 21 | 13 / 21 |

**Resolution study** on the relaxed host (twin, network / S2MAX):

| N | cfl | eps = 1 | M = 0.3 | M = 0.05 |
|---|---|---|---|---|
| 100 | 0.5 | 1.025 (r3: 1.172) | 0.990 (1.345) | 0.967 (1.541) |
| 200 | 0.5 | 1.087 (1.339) | 1.084 (1.529) | 1.054 (1.690) |
| 200 | 0.9 | 1.041 (1.033) | 1.063 (1.054) | 1.184 (1.330) |

- **Smooth flow improves.** Trained on the relaxed host, the network beats S2MAX on the suite's smooth cases on
  average (0.954; 0.85-0.93 at cfl 0.4) but still loses at cfl 0.95 (1.005-1.038). Its penalty on well-resolved waves
  drops from 1.34-1.69 to 1.05-1.09 at N = 200, cfl 0.5.
- **At cfl 0.9 and M = 0.05** the reference moved: the relaxed S2MAX is 26-33 % better there than on the plain
  bounds (7.1). Both networks now lose to it there (r3x 1.184, r3 1.330 at N = 200), although r3 beat the plain S2MAX
  (0.969).
- **The contacts and shock tubes pay for it.** The contacts gain 8 % instead of 21 %, RP0 15 % instead of 28 %, and
  Toro3 and Toro4 6-7 % instead of 15-16 %.
- **Net effect.** On the relaxed host, r3 used as trained (0.936) beats r3x (0.954). In absolute L1, r3x on the
  relaxed host equals r3 on the plain host (suite 1.008, sweeps 0.999).
- **Where `s2` moved.** r3x's mean effective dispersion coefficient (section 5) moved toward the corner at shocks,
  at contacts and on smooth flow at cfl 0.4, but not at cfl 0.95:
  - contacts 0.88 (r3: 0.97-0.98), RP0 0.92 (1.04), Toro3 1.01 (1.07);
  - smooth flow at cfl 0.4: 0.81 (r3: 0.85-0.87); at cfl 0.95: 0.81 (r3: 0.80-0.82).

  Its gain on smooth flow is at cfl 0.4, where its mean `c` moved toward the corner. At cfl 0.95, where `c` did not
  move, it does not gain (1.005-1.038 of S2MAX; r3 1.002-1.025).
- **The training, not just the selection.** Through the whole run, r3x's contacts on the disjoint set stay at 0.92-0.95
  of S2MAX (r3: 0.81-0.90), so the weaker contact gain is not only a matter of the early checkpoint.
- **Caveat.** r3x is a single seed.

## 8. Assessment and next steps

**What round 3 settled**
1. **The level channel.** It was dead in round 2 and is live now, but the trained network still keeps the level on the
   frontier everywhere. It gets the dissipation it wants at shocks from `s2` beyond the corner, which raises `mu_min`.
   The training objective rewards R2's dissipation behind strong shocks only on symmetric stagnation problems (R2
   0.70-0.84 of S2MAX, section 1.3). With these a tenth of the Riemann problems, the network started from R2 loses
   that dissipation within 50 iterations. Recovering it would take an objective that weights strong collisions
   (stagnation problems, longer horizons), not a different mapping.
2. **Well-resolved smooth flow.** The new data shrink the network's penalty there by about a third, but do not remove
   it. Its effective dispersion coefficient on smooth flow stays at 0.80-0.86, beyond the corner (0.75), which is best
   for resolved waves. No feature measures the resolution directly, and one is the obvious next step.
   - **A candidate.** `sqrt(((d_{i+1} - d_{i-1})^2 + (d_{i+1} - 2 d_i + d_{i-1})^2) / ((rho_{i+1} - rho_{i-1})^2 +
     d_i^2))` is `4 sin^2(k dx / 2)`, about `(k dx)^2`, at every cell of a single-mode wave.
   - **Not the simpler ratio.** `|d| / |rho_{i+1} - rho_{i-1}|` is `tan(k dx / 2) |cot(k x)|`: zero at the inflection
     points and unbounded at the extrema.
3. **The FCT relaxation at smooth extrema.** For the constant doses it is a cheap host improvement, robust in `kappa`.
   - S2MAX gains 2.9 % on the suite and 8 % on smooth flow, and loses nothing measurable elsewhere.
   - The control gains 2.4 %; LW-FCT gains 2 % on the suite but nothing in the sweeps.
   - A network trained on the plain bounds loses on it at smooth extrema and has to be retrained (7.3, 7.5).
   - The ratio test is essential: the relaxation without it fed the dispersive wiggles behind shocks and at contacts.
4. **r3x.** Training on the relaxed host removes most of the smooth-flow penalty and costs part of the contact and
   shock-tube gains. With the current features the network does not keep both. r3x is a single seed (section 7.5).
5. **Noise.** The round-3 recipe is better than round 2's on the suite by about 1 % for every one of three seeds; single
   runs differ by up to 0.8 % from seed to seed, and the selected checkpoint is optimistic by about 1 % on the
   selection set (section 4.1).

**Next steps (round 4)**
- Make the relaxed bounds part of the host (`kappa = 1/4`, `sigma = 1/2`) for training and evaluation.
- A resolution-aware input feature, and a mild preference for the corner on resolved smooth flow.
- If dissipation behind strong shocks is wanted: weight stagnation and strong-collision problems in the objective, or
  train them over longer horizons.
- Regularise the derivative of the pressure smoothness features near the floor (section 6), so that `--clip-early`
  is not needed.
- Report every learned result as a mean over at least three seeds (section 4.1).

## Commands

    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 3 --out build/train/r3 \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 3 --out build/train/r3w \
        --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts --clip-early \
        --init-from learned/weights/round1/r2_it250.txt --init-s2-corner
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 3 --fct-relax 0.25 \
        --out build/train/r3x --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts
    XLA_FLAGS=--xla_force_host_platform_device_count=4 python learned/train.py --round 3 --riemann 2 \
        --out build/train/r3a --iters 1200 --val-every 50 --sel-N 200 --sel-set disjoint --sel-alt --save-ckpts   # r3a
    python learned/train.py ... --seed 1        # the seed study: --round 3 (r3s1, r3s2) and --round 2 (r2cs1, r2cs2)
    XLA_FLAGS=... python learned/train.py ... --resume   # after an interruption: the run's arguments but --overwrite
    python learned/evaluate.py <weights> --round 3 --label R3 --extra-N 100,200,800 --extra-cfl 0.2,0.8 --out ... --md ...
    python learned/evaluate.py <weights> --round 3 --fct-relax 0.25 ...   # every method of the operator relaxed

The checkpoints, configurations and logs are in `learned/weights/round3/`: r3 and r3a (it 450), r3x (it 100), the
seed runs, and the configuration and log of r3w.
