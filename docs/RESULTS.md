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
