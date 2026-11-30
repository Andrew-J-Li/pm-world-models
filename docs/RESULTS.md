# Results log

Every run is logged here, including failures. Validation is used for all choices.
Test numbers are reported once per frozen configuration.
Raw outputs: `results/*.json` (repo) and `MyDrive/pm-world-models/results/` (Drive).

## R1 — Win-probability baselines (2026-11-30)

Script: `scripts/run_baselines.py`. Splits: train 1999–2022 (6,404 games, 1,048,641
pre-snap states), val 2023 (285 games, 46,168), test 2024–25 (569 games, 90,913). Ties
are dropped. Features: 19 pre-snap game-state features (`nflwm/features.py`), checked
against the forbidden-input list.

Selection (val log loss): LR C=10 → 0.4565. LightGBM (15 leaves, min_child 1000,
lr 0.05, 199 iterations) → 0.4541.

**Test (2024–25), log loss with 95% game-block bootstrap CI:**

| Model | Log loss | CI | Brier | ECE |
|---|---|---|---|---|
| nflfastR vegas WP *(reference; fit on all seasons incl. test)* | 0.4432 | [0.415, 0.474] | 0.1469 | 0.017 |
| **LightGBM** | **0.4474** | [0.418, 0.480] | 0.1480 | 0.015 |
| Logistic regression | 0.4488 | [0.420, 0.481] | 0.1484 | 0.016 |
| nflfastR WP, no spread *(reference)* | 0.4841 | [0.460, 0.508] | 0.1640 | 0.022 |
| Pregame spread only | 0.6001 | [0.573, 0.628] | 0.2068 | 0.044 |

Paired differences vs LightGBM: LR +0.001 [−0.004, +0.007] (tie). nflfastR vegas
−0.004 [−0.010, +0.001] (tie, despite its in-sample advantage).

By quarter (LightGBM): Q1 0.580 · Q2 0.507 · Q3 0.419 · Q4 0.302 · OT 0.514.
Most of the remaining uncertainty is early in the game, which is where a learned
representation of team/player strength could help.

**Takeaway:** the bar for JEPA is LightGBM ≈ 0.447 on test (≈ 0.454 on val).

## R2 — Anti-collapse strength sweep (phase A1), attempt 1: FAILED (OOM)

Launched 9 runs (seed 0) with 3 in parallel on a T4. The first three (none, EMA m=0.99,
EMA m=0.996) died with CUDA OOM at their first eval. Causes: (1) the notebook kernel
from the timing run still held 6.7 GB of GPU memory; (2) each run's eval kept all
train-game embeddings on the GPU (~1.5 GB). Fix: embeddings go to CPU memory and only
the sampled probe tokens move to the GPU; the kernel is restarted before sweeps. All
9 relaunched from scratch. No results from attempt 1 are used.

## R2b — Phase A1 attempt 2: LOST (Colab reclaimed the GPU VM)

About 20 minutes into the relaunched sweep, the T4 session disappeared ("session lost
404/401"), along with its local disk (data copy, partial results). Only ~0.6 compute
units were spent. Probable cause: the sweep ran as detached processes, so the notebook
kernel looked idle and Colab reclaimed the GPU. Fixes:
1. `scripts/sweep.py BLOCK=1` keeps a kernel execution alive, printing progress every
   60 s, until the queue finishes.
2. `scripts/colab_gpu_sweep.ps1` recreates the session and data idempotently.
3. Results JSONs are copied into the repo and checkpoints into Drive after each run.

## R2c — Phase A1 batch 1 (seed 0, 30 epochs, val)

| Run | WP probe val LL | RankMe /256 | per-dim std | dead dims | R² score diff | R² next-play yds | val pred loss |
|---|---|---|---|---|---|---|---|
| none | 0.4696 | 107 | **0.010** | 0 | 0.999 | 0.054 | 0.0000 |
| EMA m=0.99 | 0.4645 | 73 | 0.045 | 0 | 0.999 | 0.051 | 0.0004 |
| EMA m=0.996 | **0.4629** | 77 | 0.066 | 0 | 0.999 | 0.049 | 0.0008 |

Trajectories (epochs 1 → 30):
- **none:** std 0.052 → 0.010 and WP probe 0.4666 → 0.4696. It gets *worse* while its
  prediction loss goes to ~0. That's textbook collapse. RankMe *rose* (83 → 107)
  because it is scale-invariant, so **RankMe alone misses scale collapse**, while
  per-dim std catches it.
- **EMA:** std also shrinks (0.29 → 0.066 at m=0.996) but WP improves (0.4665 →
  0.4629). EMA slows collapse rather than preventing it.
- Linear-probe WP for all of these is still worse than the raw-feature baselines on val
  (LR 0.4565, LightGBM 0.4541). Whether z *adds* information beyond the features is
  tested by the hybrid evaluation (`scripts/eval_wp.py`).

## R3 — Phase A1 complete: anti-collapse strength selection (seed 0, val)

![A1 curves](figures/ablation_A1.png)

| Method | Config | WP probe val LL | RankMe /256 | per-dim std | top-1 SV share | R² next-play yds |
|---|---|---|---|---|---|---|
| none | — | 0.4696 | 107 | 0.010 | 0.395 | 0.054 |
| EMA | m=0.99 | 0.4645 | 73 | 0.045 | 0.236 | 0.051 |
| EMA | **m=0.996** ✔ | 0.4629 | 77 | 0.066 | 0.133 | 0.049 |
| VICReg | **λ=0.1** ✔ | 0.4658 | 160 | 1.003 | 0.061 | 0.033 |
| VICReg | λ=1 | 0.4689 | 117 | 0.477 | 0.102 | 0.051 |
| VICReg | λ=10 | 0.4689 | 98 | 0.247 | 0.146 | 0.051 |
| SIGReg | λ=0.1 | 0.4627 | **15** | 0.74 | 0.29 | 0.033 |
| SIGReg | **λ=1** ✔ | **0.4621** | 33 | 0.93 | — | — |
| SIGReg | λ=10 | 0.4682 | 109 | 0.98 | 0.156 | 0.050 |

✔ = selected by the D23 rule. Overall: SIGReg λ=1 (0.4621) and EMA m=0.996 (0.4629) are
tied within 0.002, so RankMe decides → **EMA m=0.996 is the phase-B base model**.

**Findings (single seed; A2 adds seeds):**
1. **Two different collapse modes, caught by different metrics.** `none` collapses in
   *scale* (std → 0.010, while RankMe stays high at 107, because RankMe is
   scale-invariant). SIGReg λ=0.1 collapses in *dimension* (std healthy at 0.74, but
   RankMe 15). Neither metric alone detects both.
2. **Isotropy ≠ usefulness.** VICReg λ=0.1 has the best-conditioned latent (RankMe 160,
   top singular value only 6%), but worse WP than EMA or SIGReg. Too-strong
   regularization (λ=10) hurts both VICReg and SIGReg.
3. **Prediction loss is misleading across methods:** `none` reaches ~0 because
   collapsed targets are trivially predictable (D27).
4. All configs sit at 0.462–0.470 val WP-probe LL. The raw-feature baselines are 0.4565
   (LR) and 0.4541 (LightGBM). A *linear* probe on z doesn't yet beat hand features;
   the hybrid test addresses whether z adds information.

## R4 — Phase A2: 3 seeds per selected method (val, final epoch)

| Method | WP probe val LL, mean ± sd (seeds 0, 1, 2) | RankMe | per-dim std | R² next-play yds |
|---|---|---|---|---|
| random init (untrained, 1 seed) | 0.4673 | 81 | 0.394 | 0.054 |
| none | 0.4686 ± 0.0011 (0.4696, 0.4674, 0.4688) | 103 ± 5 | 0.013 | 0.050 |
| EMA m=0.996 | **0.4636 ± 0.0008** (0.4629, 0.4633, 0.4645) | 78 ± 1 | 0.068 | 0.049 |
| VICReg λ=0.1 | 0.4645 ± 0.0026 (0.4658, 0.4661, 0.4615) | 154 ± 7 | 0.997 | 0.033 |
| SIGReg λ=1 | 0.4641 ± 0.0039 (0.4621, 0.4616, 0.4687) | 35 ± 2 | 0.93 | 0.033 |

Findings:
1. **Collapse destroys information on every seed:** `none` is worse than an *untrained*
   encoder in 3/3 seeds.
2. **Working anti-collapse gives a small, consistent gain over random init**
   (≈ 0.003–0.004 LL). EMA is the most stable (sd 0.0008).
3. **EMA, VICReg and SIGReg are statistically indistinguishable on val** (seed sd is
   0.001–0.004 and val is only 285 games). SIGReg seed 2 drifted from 0.4627 (epoch 10)
   to 0.4687 with normal training losses: a representation change, not a training
   failure. The A1 single-seed ranking (SIGReg > EMA) does not survive seeds.
4. VICReg and SIGReg both push next-play-yards R² down (0.033 vs ~0.05). They discard
   more of the unpredictable play-level detail.
5. The probe weight decay kept landing at the grid edge (1e-5). The final evals use
   {0, 1e-6, …, 1e-3}.

## R5 — Phase B: context / horizon / action ablations (EMA m=0.996, seed 0, val)

| Variant | WP probe val LL | RankMe | per-dim std | R² next-play yds |
|---|---|---|---|---|
| base (multi-horizon k∈{1..32}, players) | 0.4629 | 77 | 0.066 | 0.049 |
| **next play only (k=1)** | **0.4664** | 83 | 0.085 | **0.069** |
| no player identity | 0.4626 | 73 | 0.067 | 0.050 |
| + action-conditioned predictor | 0.4613 | 36 | 0.187 | 0.045 |
| SIGReg λ=1 + action (exploratory, D30) | 0.4627 | 32 | 0.923 | 0.031 |

Seed noise reference (A2): EMA sd ≈ 0.0008.
- **Horizon matters:** next-play-only targets hurt WP by +0.0035 (~4 seed sd) and
  *raise* next-play-yards R² (0.049 → 0.069). With only k=1 to predict, the latent
  keeps more play-level detail and less game-level trajectory. This supports D15.
- **Player identity: no measurable effect** through a linear probe (Δ −0.0003, within
  noise). Team embeddings plus game state carry what the probe can use. Players may
  still matter for the action counterfactuals (ball-carrier identity).
- **Action conditioning:** slightly better encoder (−0.0016, ~2 sd, single seed). The
  predictor gets the true play call, so the encoder doesn't have to encode a
  play-call distribution. It is weak evidence; I'd want seeds before claiming it.

## R6 — Hybrid check on val (smoke test of `eval_wp.py`, EMA m=0.996 seed 0)

Identical val plays (2023):
- LightGBM (features): 0.4554
- Linear probe on z: 0.4643
- LightGBM (features + 32 PCs of z): 0.4581

Paired game-bootstrap 95% CIs vs LightGBM: probe [−0.006, +0.022]; hybrid
[−0.005, +0.011]. **The latent does not add measurable information beyond the hand
features on val.** Note that the hybrid's early stopping also uses val, so if anything
this is optimistic for the hybrid. Test results follow (R7).
