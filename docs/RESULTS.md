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

## R7 — TEST evaluation (2024–25, run once on frozen checkpoints; D29)

All models are scored on the identical 90,913 plays / 569 games. LightGBM on hand
features = **0.4481** on this set. Mean ± sd over 3 seeds. CIs are paired
game-bootstrap 95%. Raw output: `results/eval/wp_test_*.json`.

| Encoder | Linear probe on z | LightGBM + 32 PCs of z | Hybrid significantly better than LightGBM |
|---|---|---|---|
| random init (untrained) | 0.4626 | 0.4487 | 0/1 |
| none (collapsed) | 0.4647 ± 0.0014 | 0.4492 ± 0.0011 | 0/3 |
| EMA m=0.996 | 0.4601 ± 0.0026 | 0.4525 ± 0.0008 | 0/3 |
| SIGReg λ=1 | **0.4590 ± 0.0011** | 0.4475 ± 0.0008 | 0/3 |
| VICReg λ=0.1 | 0.4617 ± 0.0053 | **0.4467 ± 0.0011** | 1/3 (s1: Δ −0.0025 [−0.0047, −0.0003]) |

Test findings:
1. **Hand-feature LightGBM wins.** Every linear probe on z is significantly worse than
   LightGBM (all CIs exclude 0, Δ ≈ +0.009 to +0.018).
2. **Pretraining helps the representation on held-out seasons.** Probe ordering:
   SIGReg < EMA < VICReg < random init < none. Collapse (`none`) is again worst, below
   an untrained encoder. On test, SIGReg is both best and most stable, unlike val,
   where EMA was the most stable. The method ranking isn't robust across splits; the
   none-vs-regularized gap is.
3. **Does z add information beyond the features? Essentially no.** Adding SIGReg or
   VICReg PCs to LightGBM gives Δ ≈ −0.0006 / −0.0014 (significant in 1 of 6 runs).
   Adding EMA PCs *hurts* (+0.0044), plausibly because EMA's latent is low-variance
   and anisotropic (top singular direction 13% vs ~6% for VICReg), so its top PCs are
   noisy features for trees. **Isotropic latents (SIGReg/VICReg) combine better with
   downstream models**, a small but consistent pattern.
4. Calibration of the probes is fine (ECE ≈ 0.02); the gap is sharpness, not bias.

## R8 — Action-conditioned counterfactuals: validation and the Lynch case

`scripts/counterfactual.py`. Outputs in `results/analysis/cf_*_lynch.json`.

**Validation on 2023 (47,936 plays):**

| Model | Prediction error, true vs shuffled action | corr(WP of predicted next state, WP of actual next state) | log loss, WP(predicted next) vs WP(actual next) |
|---|---|---|---|
| EMA + action | −15.7% | 0.961 | 0.4688 vs 0.4617 |
| SIGReg + action | −20.9% | 0.980 | 0.4683 vs 0.4625 |

Both models use the play call (error drops 16–21% vs a shuffled action), and their
predicted next states track the real ones closely (r ≈ 0.96–0.98).

**Super Bowl XLIX, 2nd-and-goal at the NE 1, 0:26 left** (actual: Wilson pass,
intercepted). Δ WP for SEA vs the actual pass call, one play ahead (k=1):

| Counterfactual | EMA + action | SIGReg + action |
|---|---|---|
| Lynch run, middle, shotgun | **−0.31** | **+0.14** |
| Lynch run, middle, under center | −0.13 | +0.12 |
| Lynch run, off tackle right | −0.09 | +0.12 |

**The two models disagree in sign.** Both pass the same validation, and they are tied
on WP-probe quality. So the counterfactual is **not identified by this data/model
class**: the conclusion depends on arbitrary modeling choices. Reasons:
(a) a single, extreme, out-of-distribution state (Super Bowl, 1-yard line, 26 s);
(b) the deterministic predictor outputs E[z] for a bimodal outcome (TD vs INT/stop),
and WP(E[z]) is not E[WP]; (c) play-call confounding (D-section caveats).
**Honest takeaway for the talk: a JEPA world model that validates well on average can
still give contradictory answers to the specific counterfactual you care about.** A
claim like "they should have run it" needs agreement across seeds and methods (and
ideally a stochastic predictor), which we do not have.

Also noted: the "actual" action was encoded as *pass short middle*, but the play was
*short right*. This is a minor encoding error. Location has a small effect on k=1
predictions, and it doesn't change the sign disagreement.

## R9 — Post-hoc C1 (D35): MLP readout on features vs z — INCONCLUSIVE, informative failure

Same MLP (2×256) on raw features vs on frozen z, early-stopped on val, test once.
Output: `results/eval/mlp_probe_11ckpts.json`.

| Input | Test LL | Val LL |
|---|---|---|
| raw 19 features | **0.4466** (better than LightGBM 0.4481) | 0.4523 |
| z: random init | 0.4592 | 0.4641 |
| z: none s0 | 0.4594 | 0.4648 |
| z: SIGReg s0/s1/s2 | 0.4638 / 0.4674 / 0.4604 | 0.465 / 0.465 / 0.466 |
| z: EMA s0/s1/s2 | **0.5346 / 0.5336 / 0.4952** | 0.519 / 0.519 / 0.502 |
| z: VICReg s0/s1/s2 | **0.5168 / 0.5149 / 0.4804** | 0.500 / 0.502 / 0.469 |

The MLP on EMA/VICReg latents is far *worse* than the linear probe and is already bad
on val. This is the game-identity memorization from D18 under a more flexible readout:
the label is constant within a game, and these latents carry enough
team/player/season identity to memorize the 6,404 training games. Early stopping can't
help, because overfitting starts in epoch 1. SIGReg's latent and the low-information
ones (random init, collapsed) don't show it.

Takeaways:
1. The check does **not** answer representation vs readout. A fair nonlinear readout
   needs game-level regularization: training on one token per game per step,
   group-dropout of identity dimensions, or grouped early stopping. That's left as
   future work.
2. **EMA and VICReg latents contain strong, non-generalizing identity information;
   SIGReg's isotropic-Gaussian latent does not.** This fits R7 (SIGReg and VICReg
   PCs combine better with trees than EMA's) only partly: VICReg is isotropic but
   still memorizable. So it's isotropy plus SIGReg's normality constraint, not
   isotropy alone. Single post-hoc check; treat as a hypothesis.
3. A plain MLP on the 19 hand features is the strongest WP model we have (0.4466 test).

## R10 — Post-hoc C2 (D37): regularized nonlinear readout, equal tuning budget

Same 8-config MLP grid for every input, selected on val, test once (seed 0).
Output: `results/eval/mlp_probe_grid_5ckpts.json`.

| Input | Selected config | Val | Test | Test Δ vs features [95% CI] |
|---|---|---|---|---|
| **raw 19 features** | h256, drop 0.1 | 0.4523 | **0.4466** | — |
| z: random init | h64, drop 0.1 | 0.4591 | 0.4556 | +0.009 [+0.004, +0.015] |
| z: none (collapsed) | h64, drop 0.1 | 0.4601 | 0.4561 | +0.010 [+0.003, +0.017] |
| z: EMA m=0.996 | h64, drop 0.5 | 0.4651 | 0.4637 | +0.017 [+0.009, +0.026] |
| z: SIGReg λ=1 | h64, drop 0.5 | **0.4530** | 0.4656 | +0.019 [+0.012, +0.026] |
| z: VICReg λ=0.1 | h64, drop 0.5 | 0.4703 | 0.4698 | +0.023 [+0.014, +0.032] |

(Weight decay 1e-4 vs 1e-2 made no difference anywhere. Dropout and width did.)

Findings:
1. **With an equal, tuned nonlinear readout, every latent is significantly worse than
   the raw features on test.** The gap is the representation, not the readout. That
   answers the C1 question.
2. **Under a nonlinear readout, pretrained latents are *worse* than an untrained
   encoder** (opposite of the linear-probe ordering in R7). Pretraining adds
   information that a flexible model latches onto and that doesn't transfer.
3. **Val→test generalization gap:** SIGReg nearly matches the features on val (2023:
   0.4530 vs 0.4523) but not on test (2024–25: +0.019). Hypothesis (untested): the
   latent encodes team/player identity and strength learned through 2022. That is
   still informative for 2023 but stale by 2024–25 (roster turnover). This would also
   explain R9's memorization and R7's small hybrid effects. A test would be a rolling
   retrain, or removing team/player embeddings (single-seed B result: no-player had no
   linear-probe effect).
4. The best WP model in this project is a plain MLP on hand-crafted pre-snap features
   (test 0.4466, better than LightGBM's 0.4481).

## Correction — nflfastR "in-sample" label

R1 and R7 labelled nflfastR's `vegas_home_wp` as "(ref, in-sample)". That was an
assumption: the seasons nflfastR's WP model was trained on are not documented in the
data, so they *may* overlap 2024–25. The label is now "external reference model;
training seasons unverified". Direction is unchanged: on the 90,913 test plays it
scores 0.4432 vs our best (features MLP, R10) 0.4466 (Brier 0.1469 vs 0.1479). The
paired CI for that gap has not been computed yet (comparison MDE ≈ 0.008).

## R11 — S3b: value of the pregame Vegas inputs (test 2024–25)

`scripts/kalshi_backtest.py::wp_test_no_vegas`. Same MLP config (D37), train
1999–2022, early stopping on 2023:
- with Vegas: 0.4472
- **without** spread_line / total_line / spread_x_time_frac: **0.4835**
- paired Δ +0.036, game-bootstrap CI lower bound +0.020 (excludes 0; upper bound
  truncated in the log, so the full JSON comes from the re-run)

The pregame line carries ≈0.036 log loss of information. This is the ceiling for
roster features in a no-Vegas model, and it is ≫ the MDE (≈0.008), so building
roster-capability features is justified (D47 rules). The no-Vegas MLP matches
nflfastR's spread-free WP (0.4841).

## R12 — S6 clock-state feature (D48), test 2024–25 once

`scripts/clock_ablation.py` → `results/eval/clock_ablation.json`.

**Proxy validation (2023), passed.** Game-clock seconds between consecutive snaps:
clock_stopped=0 median 38 s (IQR 33–42, n=23,954); clock_stopped=1 median 6 s
(IQR 4–9, n=17,511).

| Test 2024–25 | features MLP | + clock features | paired Δ [95% CI] |
|---|---|---|---|
| all plays (90,913) | 0.4472 | 0.4462 | −0.0010 [−0.0042, +0.0021] |
| Q4/OT, \|score diff\| ≤ 8 (12,742) | 0.5030 | 0.4993 | −0.0037 [−0.0078, +0.0004] |

Val: 0.4544 → 0.4524. Primary (overall) result: no detectable effect (MDE ≈ 0.008),
as pre-registered. Secondary (late and close): directionally helpful, but the CI
includes 0 (subset MDE ≈ 0.006), so this is suggestive, not established. The feature is
kept for subsequent models (cheap, causal, validated).

## R13 — Kalshi fundamentals (D45-A/B)

`scripts/kalshi_fundamentals.py` → `results/eval/kalshi_fundamentals.json`. 49 games.

- **Impulse response (TD, n=227).** Δ moneyline mid toward the scorer vs t−5 s:
  −10 s −0.03¢, 0 s −0.01¢ (placebo flat), +5 s +0.99¢, +10 s +4.70¢, +20 s +5.92¢,
  +30 s +6.08¢, +120 s +6.04¢. FG (n=170): about +1.4¢ by +10–20 s, flat placebo.
  `time_of_day` marks the snap; the market reprices within ~20 s.
- **Clock alignment (D45-B): passes.** The max-jump median offset is +2 s (criterion
  ±10 s), but only 45% of TDs fall individually within ±10 s. The tail (IQR −96 to +8 s)
  is the method picking the drive's big play. The flat placebo of the impulse response
  is the stronger evidence.
- **Cost wall:** half-spread 0.5¢ + taker fee 1–2¢ (rounded up) = 1.5–2.5¢ per side.
- **Market calibration (7,850 in-game states):** log loss 0.546, ECE 0.062, apparent
  overconfidence at 0.6–0.9. **Not interpretable yet:** 49 games with shared outcomes.
  It needs a game-bootstrap CI and the same-states model comparison (backtest step).

## R14 — Kalshi: model vs market, and hold-to-settlement backtest (S3/S3b)

`scripts/kalshi_backtest.py` → `results/eval/kalshi_backtest.json`. WP models trained
1999–2024 with 2025 early stopping (val LL: features 0.4789, no-Vegas 0.5054). 49 games
mapped.

**Calibration on in-game states** (paired game bootstrap; Δ = model − Kalshi mid):
- Tune (wk 2–3, 32 games, 4,754 states): mid 0.5745 · features 0.5733
  (Δ −0.001 [−0.023, +0.020]) · no-Vegas 0.5555 (Δ −0.019 [−0.107, +0.063]) ·
  blend 0.5721.
- **Test (wk 4–5, 17 games, 2,670 states):** **mid 0.5266** · features 0.5387
  (Δ +0.012 [−0.015, +0.037]) · no-Vegas 0.5606 (Δ +0.034 [−0.103, +0.151]) ·
  blend 0.5307.
- The market is best on test. No difference is significant, and the test is
  underpowered (CI widths 0.05–0.25).

**Backtest** (1 contract/signal, hold to settlement, ceil taker fee; L and θ chosen on
wk 2–3):
- features: selected L=5 s, θ=0.02; tune +$34.6 (2,384 trades); **test −$115.2**
  (1,342 trades, −8.6¢/trade, CI [−$359, +$122]).
- no-Vegas: selected L=5 s, θ=0.02; tune +$362.8 (3,696); **test −$43.7** (2,114,
  −2.1¢/trade, CI [−$435, +$381]).

**Reviewer notes:** (1) the selected θ sits at the grid's lower edge (tuning wanted
maximal trading), a noise-fitting signal; (2) stacking 1 contract per signal on the
same game's outcome makes PnL a function of a few results. Per-game position caps,
exits, and depth-capped sizing (D45-E) are not yet implemented, so treat this as a
first pass; (3) 2026 in-game log loss (0.53–0.57) is far above the 2024–25 test
(0.447). Small, upset-heavy sample.

**Conclusion:** no model beats the Kalshi moneyline; no tradable edge detected. This
matches the teammate's crypto-binary finding of a well-calibrated market. With 17 test
games, absence of evidence ≠ evidence of absence.

## R15 — S0: supervised transformer over plays (the fair deep baseline), 3 seeds

`scripts/train_sup.py` → `results/eval/sup_s{0,1,2}.json`. Same causal transformer as the
JEPA encoder (4×256, team + player embeddings), trained end-to-end on the win label,
dropout 0.3, early stopping on 2023. Test 2024–25 once vs the features MLP on identical
plays (paired game bootstrap).

| seed | val | epochs | test transformer | test MLP | Δ [95% CI] |
|---|---|---|---|---|---|
| 0 | 0.4644 | 10 | 0.4697 | 0.4473 | [+0.010, +0.034] |
| 1 | 0.4614 | 6 | 0.4640 | 0.4473 | [+0.008, +0.027] |
| 2 | 0.4646 | 7 | 0.4533 | 0.4473 | [−0.000, +0.014] |

Mean 0.4623 ± 0.0083. **The deep transformer does not beat the simple MLP.** It is
significantly worse on 2/3 seeds and not significantly different on the third. Seed
variance is large (sd 0.008 ≈ one MDE). Its val loss (~0.463) also trails the MLP's
(0.4523), so the gap is not just val→test drift. Overtime is especially poor
(0.56–0.69). Next: S0b (no identity embeddings) and S5 (multi-task, flip, JEPA
init) in round 3 test whether identity shortcuts and sparse supervision are why.

## R16 — S1 identity drift: CONFIRMED under the pre-registered rule (seed 0)

Grid-MLP readout (D37), test 2024–25 once; features MLP = 0.4466.
`results/eval/mlp_probe_grid_s1.json`.

| latent | val | test | val→test gap | test Δ vs features [CI] |
|---|---|---|---|---|
| SIGReg, with IDs (R10) | 0.4530 | 0.4656 | +0.0126 | +0.019 [+0.012, +0.026] |
| SIGReg, no team/player IDs | 0.4577 | 0.4561 | −0.0016 | +0.010 [+0.004, +0.015] |
| SIGReg, train 2013–2022 | 0.4593 | 0.4580 | −0.0013 | +0.011 [+0.005, +0.018] |
| EMA, with IDs (R10) | 0.4651 | 0.4637 | −0.0014 | +0.017 [+0.009, +0.026] |
| **EMA, no team/player IDs** | 0.4540 | **0.4504** | −0.0036 | **+0.004 [−0.000, +0.008]** |
| EMA, train 2013–2022 | 0.4632 | 0.4579 | −0.0053 | +0.011 [+0.006, +0.017] |

D45-D criterion (SIGReg gap shrinks ≥ 50% without worse test): met by both no-IDs and
recency → D47 row **Yes/Yes: explicit roster/identity drift** → replace IDs with
as-of-kickoff state (S7). The EMA no-ID latent is the first learned representation
statistically tied with the hand features. Single seed; multi-seed confirmation is next.

## R17 — S2 stochastic world model counterfactuals (3 seeds, MDN K=8)

`results/analysis/cf_ema_s{0,1,2}_act_mdn8_lam1.0_m0.996_all.json`.

Validation (2023): action reduces next-latent error 18.8 / 11.0 / 10.3% vs shuffled;
corr(WP of predicted next, WP of actual next) 0.90 / 0.96 / 0.98.

**Primary, goal-to-go ≤ 2 yds, downs 1–3, 2024–25 (1,099 snaps, 432 games):**
E[WP | generic run] − E[WP | short pass], offense perspective, 64 samples each:
seed 0 −0.04 pts [−0.53, +0.46]; seed 1 −0.23 [−0.63, +0.21]; seed 2 −0.16 [−0.51, +0.19].
Share of snaps where run is better: 49.9 / 49.5 / 49.6%.
**Verdict:** the seeds agree, and the null holds: no detectable run-vs-pass difference at the
goal line (any effect < ~0.5 WP pts), consistent with mixed-strategy equilibrium.

**Lynch (case study only):** ΔWP for a Lynch run up the middle from shotgun is +15.5 / +7.5 /
+6.1 pts (sign-consistent), but under center (+16.6 / +9.1 / −2.4) and off tackle
(+2.2 / +2.2 / −4.3) are not. Not a claim.

## R18 — S7 as-of-kickoff team/QB state (D49): primary NOT confirmed; val and test disagree

`scripts/state_ablation.py` → `results/eval/state_ablation.json`. Features MLP (D37
config), same 1M subsample and seed in every arm, clock features in all arms. 41 state
features (home/away team Elo + EWM off/def rates + active-QB rates). Elo coverage 100%
after the D52 fix.

| arm | val 2023 | test 2024–25 | test Δ [95% CI] |
|---|---|---|---|
| A no-Vegas | 0.4729 | 0.4835 | — |
| **B no-Vegas + state** (primary) | **0.5031** | **0.4681** | −0.015 [−0.041, +0.009] vs A |
| C Vegas | 0.4524 | 0.4462 | — |
| D Vegas + state | 0.4844 | 0.4596 | +0.013 [−0.002, +0.027] vs D−C |
| pregame: Elo-diff logistic vs spread logistic (569 games) | — | 0.622 vs 0.599 | spread − Elo −0.024 [−0.040, −0.006] |

- The primary test is not significant, and val shows state features *hurting* (+0.030),
  so under the protocol this configuration is rejected. Opposite val/test signs mean the
  result is unstable.
- Likely mechanism: 41 game-constant, near-unique-per-team-game features let the MLP
  memorize games (as in R9). Early stopping hit at epoch 4.
- Elo itself carries real pregame signal: 0.622 vs coin 0.693, ≈75% of the spread's
  pregame improvement. The D53 gate (Elo has signal) passes.

## R19 — Round 3: S5 v2, S0b, fingerprint probe

**S5 v2** (no IDs, multi-task win + margin + next play, home/away flip; *with* Vegas, so
secondary under D58). `results/eval/v2_s{0,1,2}_mt_flip.json` (`scripts/train_sup2.py`).
Test: 0.4510 / 0.4524 / 0.4484 (mean 0.4506 ± 0.002) vs features MLP 0.4473. CIs
[−0.003, +0.010], [−0.006, +0.018], [−0.004, +0.006]: **tied on 3/3 seeds**, the first deep
model to match the hand features on every seed. Val 0.4562 / 0.4560 / 0.4552.

**S0b** (supervised transformer, no IDs, with Vegas): test 0.4525 / 0.4584 / 0.4543 (mean
0.4551), worse than the MLP on 3/3 seeds (CIs [0.000, +0.011], [+0.004, +0.019],
[+0.001, +0.013]). `results/eval/sup_s*_noplay_noteam.json`.

**Fingerprint probe** (linear 32-way probe z → offense team, 2023 held-out half, chance
0.031). `results/eval/fingerprint_probe.json`: raw state 0.038 (no-Vegas raw 0.022); JEPA
EMA with IDs 0.073; no-ID EMA 0.061; no-ID SIGReg 0.041; EMA 2013–2022 (has IDs) 0.092.
D47 criterion (no-ID z ≥ 2× the raw-state control): **not met** (1.6×, 1.1×). Implicit
fingerprinting is weak.

**Failed:** the S5 arms "+JEPA init" and "+no-Vegas" produced no output in round 3 (cause
unknown: no error captured by the old filter). The no-Vegas configuration is re-run as
ladder rung 1 in round 7 with per-run logs. The with-Vegas JEPA-init arm is dropped
(secondary under D58); no-market init is ladder rung 4 (round 6).

## R20 — Markets as win-probability models (D63), identical plays

`scripts/fetch_market_history.py` → `results/eval/market_accuracy.json`
(`scripts/market_accuracy.py`). Models are frozen (train 1999–2022, early stop 2023).
Δ = row − first row, paired game bootstrap.

**2025 season (278 games, 44,025 plays; both markets fresh):**
- Kalshi candle mid 0.4817 (Brier 0.1616)
- Polymarket 0.4825 (Δ +0.001 [−0.000, +0.002])
- MLP with-market 0.4833 (Δ +0.002 [−0.007, +0.011])
- **MLP no-market 0.5104 (Δ +0.029 [+0.006, +0.053])**
- nflfastR WP 0.5103
- nflfastR Vegas WP 0.4776 (Δ −0.004 [−0.011, +0.003])

**2026 to ~week 13 (177 games, 28,141 plays):**
- Kalshi candle 0.4669
- Polymarket 0.4676
- MLP with-market 0.4674 (Δ +0.000 [−0.008, +0.009])
- **MLP no-market 0.5062 (Δ +0.039 [+0.011, +0.070])**
- nflfastR WP 0.5058
- nflfastR Vegas WP 0.4661

**2026 wk 2–5, exact tape (49 games, 7,483 plays):**
- Kalshi tape bid/ask 0.5489
- Kalshi candle 0.5489 (Δ 0.000 [−0.001, +0.001])
- MLP no-market 0.5513
- MLP with-market 0.5569
- nflfastR 0.5530 / Vegas 0.5509
- All CIs include 0. A small, upset-heavy sample.

**Candlestick approximation check (49 games, 7,483 plays):** |candle mid − tape mid| mean
0.77¢, median 0.0¢, 95th pct 4.0¢, correlation 0.9974. Log-loss difference vs tape
0.000 [−0.001, +0.001]. **Minute candles are an adequate stand-in for captured bid/ask
for this purpose.**

**Findings:**
1. The two markets agree closely (Kalshi ≈ Polymarket within 0.001).
2. Markets significantly beat every **no-market** model (by 0.03–0.04).
3. Our with-market MLP and nflfastR's Vegas WP are statistically tied with the markets.
   The market's in-game edge over a model that already has the closing line is not
   detectable.
4. The no-market gap (≈0.03–0.04) matches R11's Vegas-input value (0.036). In this
   framing, the market's advantage over our no-market model is largely the pregame
   information.

## R21 (interim) — Round 6: SOTA ladder rungs 2–4 and no-market JEPAs (val 2023 only)

Comparator: the no-market MLP, val 0.4723 (from the round-6 readout run). Ladder numbers
are the best val epoch of S5 v2 (`results/eval/ladder_v2_s{seed}_mt_flip_novegas_{arm}.json`).
Best-epoch selection on the same val set is optimistic for every arm, the MLP included.

| rung | arm | val per seed | mean |
|---|---|---|---|
| 2 | + clock | 0.4770 / 0.4779 / 0.4870* | 0.4806 |
| 3 | + Elo/team/QB current state | 0.4691 / 0.4685 / 0.4716 | **0.4697** |
| 4 | rung 3 + init from no-market EMA JEPA | 0.4739 / (seed 1 lost) / 0.4696 | 0.4718 (2 seeds) |

\*Seed 2 early-stopped at epoch 4. S5 v2 val curves swing 0.47–0.50 between epochs, so
early stopping (patience 3) is fragile. Rung 1 (no state) runs in round 7, so rung 2
can't be judged yet.

- **Rung 3 is below the no-market MLP on all 3 seeds** (mean −0.0026). This is a validation
  result only; it is not confirmed until the single Holm-corrected test.
- **JEPA init (rung 4)** shows no gain over rung 3 on the 2 seeds that ran.

**No-market JEPAs (final-epoch linear WP probe, val):**
- EMA: s0 0.4760, s2 0.4739 (s1 died at launch, likely GPU OOM; rerun in round 8)
- SIGReg: 0.4781 / 0.4759 / 0.4810
- untrained encoder: 0.4820
- RankMe: EMA ~56, SIGReg ~43, untrained 70

**Tuned-MLP readout, EMA s0:**
- val: 0.4732 vs features MLP 0.4723
- test: 0.4883 vs 0.4841, Δ +0.0042 [+0.0003, +0.0084]
- Significantly worse than the hand features: the with-market tie (R16) does not carry
  over to no-market.

The interpretability run failed on an int8 label dtype; fixed in `scripts/interpret.py`,
rerun in round 8.

**R21 update — round 7 (first pass, constant LR, patience 3; val 2023):**

| arm | seeds | mean |
|---|---|---|
| rung 1: S5 v2, no market, no state | 0.4754 / 0.4756 / 0.4893* | 0.4801 |
| rung 2: + clock | 0.4770 / 0.4779 / 0.4870* | 0.4806 |
| rung 3 A: + state, ⅔ offseason carryover | 0.4691 / 0.4685 / 0.4716 | **0.4697** |
| rung 3 B: team state reset to league average | 0.4738 / 0.4796 / 0.4810 | 0.4781 |
| rung 3 C: team + QB reset | 0.4785 / 0.4867 / 0.4851 | 0.4834 |

\*Stopped at epoch 4.

- **Clock adds nothing** (consistent with R12).
- **Current state helps:** A beats rung 1 by ~0.010 on seeds 0–1, and seed 2's baseline
  is unreliable.
- **Offseason carryover beats resetting** on 3/3 seeds. A < B < C: carrying team and QB
  estimates across the offseason is worth about 0.008–0.014. Resetting the QB too makes it worse.

Because of the early-stopping fragility, ladder decisions wait for the D65 re-run (round 9).

## R22 — No-market JEPAs, 3 seeds: pretraining ≈ untrained encoder

Tuned-MLP readout (8-config grid chosen on 2023, `NO_MARKET=1`), from
`results/eval/mlp_probe_grid_nomarket.json` (`scripts/mlp_probe.py`, round 8). The comparator
is the no-market features MLP: val 0.4723, test 0.4841. Paired game-bootstrap CI is vs the
features MLP.

| encoder | val per seed | val mean | test per seed | test mean |
|---|---|---|---|---|
| EMA, no IDs | 0.4732 / 0.4734 / 0.4755 | 0.4740 | 0.4883 / 0.4869 / 0.4890 | 0.4881 |
| SIGReg, no IDs | 0.4786 / 0.4744 / 0.4767 | 0.4766 | 0.4912 / 0.4928 / 0.4941 | 0.4927 |
| untrained encoder | 0.4745 | — | 0.4893 | — |

**Δ vs features (test):**
- EMA: s0 +0.004 [+0.000, +0.008]; s1 +0.003 [−0.000, +0.006]; s2 +0.005 [+0.002, +0.008]
- SIGReg: +0.007 to +0.010, all CIs above 0

**Findings:**
- Without market inputs, **no frozen latent matches the hand features** (2 of 3 EMA seeds
  significantly worse; the third CI just touches 0).
- **EMA pretraining is roughly equal to an untrained encoder** (val 0.4740 vs 0.4745,
  test 0.4881 vs 0.4893, single untrained seed, no paired CI).
- **SIGReg is worse than untrained** on 3/3 seeds.
- The linear-probe ordering (EMA < SIGReg < untrained) does not survive a nonlinear readout.

The R16 with-market tie was helped by the spread and total being in the tokens. Readout
test numbers are representation diagnostics and are not used for any ladder decision (D59).

**Rung 4 (JEPA init), now 3 seeds (first pass):** 0.4739 / 0.4734 / 0.4696, mean 0.4723
vs rung 3's 0.4697. No benefit from JEPA initialisation. Pending the D65 re-run.

New EMA s1 (rerun alone): linear probe 0.4731, RankMe 53.8; its checkpoint is backed up to Azure.

## R23 — Touchdown repricing at 1 s, uncontaminated (D66)

`results/eval/kalshi_reprice_1s.json`. 240 TDs in 48 tape games (226 with quotes at every lag).

**Gap from a TD to the next snap:** minimum 34 s, median 48 s, 90th pct 74 s; 0% under 30 s.
The next play is the extra point (216) or a 2-point try (21). So **every value up to +33 s
is before any later play**, and the censored and uncensored curves are identical there.

**Mean move toward the scorer, relative to t−5 s:**

| seconds | move |
|---|---|
| −10, 0 (placebo) | −0.03¢, −0.01¢ |
| +5 | +0.85¢ |
| +10 | +4.55¢ |
| +15 | +5.52¢ |
| +20 | +5.77¢ |
| +30 | +5.94¢ |

1 s before the try snaps: **+6.0¢ ± 0.8**. The original +30 s ≈ 6¢ claim stands.

Beyond about 45 s the censored sample shrinks to TDs with long gaps (e.g. reviews), so
those values (+8–11¢) are selection-biased and not shown. The old 5-second table's
+30 value was not contaminated.

## R24 — SOTA ladder, round 9 (D65 schedule: cosine LR + patience 8), val 2023

`results/eval/ladder_v2_s{seed}_mt_flip_novegas{arm}_cos.json`. The comparator is the
no-market MLP (val 0.4723). This supersedes the R21 first pass.

| rung | arm | seeds | mean |
|---|---|---|---|
| 1 | S5 v2, no market, no state | 0.4672 / 0.4697 / 0.4697 | 0.4689 |
| 2 | + clock | 0.4680 / 0.4686 / 0.4686 | 0.4684 |
| 3A | + team/QB state, ⅔ offseason carryover | 0.4633 / 0.4697 / 0.4621 | **0.4650** |
| 3B | team state reset each season | 0.4735 / 0.4769 / 0.4730 | 0.4745 |
| 3C | team + QB reset | 0.4785 / 0.4821 / 0.4766 | 0.4791 |
| 4 | 3A + no-market EMA JEPA init | 0.4667 / 0.4634 / 0.4642 | 0.4648 |

**Schedule fix:** the old schedule stopped too early (rung 1 improved 0.4801 → 0.4689).
Every arm now trains 13–30 epochs. The S5 v2 base alone now beats the no-market MLP on val
(0.4689 vs 0.4723).

**Clock:** −0.0005, below any detectable effect. Not adopted (consistent with R12).

**Current state (3A):** −0.0039 vs rung 1. Seeds 0 and 2 improve by 0.004–0.008; seed 1
ties. Adopted.

**Carryover (D62) is decisive:**
- A (0.4650) < B (0.4745) < C (0.4791), on 3/3 seeds.
- Resetting to league average is *worse than having no state at all* (B and C > rung 1).
  An early-season estimate built from a few games, without the prior, adds noise.

**JEPA init (4):** −0.0002 vs 3A, a tie. Not adopted, since it adds a pretraining dependency
for no gain.

**Ladder decision (val only):** the SOTA candidate is rung 3A, i.e. S5 v2 (no market) +
current team/QB state with ⅔ carryover. It also includes the clock features, which come
with the state set. Next: the history ablation (D67) and injuries (D68) on top of 3A; then
one Holm-corrected test vs the no-market MLP.

## R25 — Why touchdown repricing starts ~4–6 s after the timestamp (D66 follow-up)

`results/eval/kalshi_reprice_1s.json` (`by_length`). If the 4–6 s delay were the play's
own duration, short TDs (over ~2 s after the snap) would move first. They don't.

| TD length | n | +4 s | +6 s | +10 s | +30 s |
|---|---|---|---|---|---|
| ≤5 yds | 105 | +0.3¢ | +1.0¢ | +2.6¢ | 3.3¢ |
| 6–29 yds | 97 | +0.1¢ | +2.2¢ | +5.4¢ | 6.8¢ |
| 30+ yds | 24 | +0.3¢ | +2.9¢ | +9.8¢ | 14.0¢ |

**Findings:**
- All lengths start moving at about 4–6 s. For goal-line scores, that's a ~2–4 s reaction lag.
- Long TDs move while the play is still running.
- Short TDs move less, because the first-and-goal was already mostly priced in.

**Possible causes of the lag:** trader and feed latency (TV delay, quote refresh), a ~2 s
nflverse timestamp offset (R13), and 1 s capture granularity. They can't be separated
without an independent clock.

## R26 — Correction to R25: the market reacts at the score, not 2–4 s later

R25 assumed a 1-yard TD ends ~2 s after the snap and inferred a 2–4 s reaction lag. That
assumption was wrong. nflverse records the wall-clock end of each play (`end_clock_time`):
- TD plays last a median of **4.2 s** from snap to end (IQR 3.3–5.5, n = 221).
- An independent check agrees: the game clock used by the TD play has median 5 s (4 s for
  ≤5-yard TDs, 8.5 s for 30+), in whole seconds.

Re-aligned on the end of the play (`results/eval/kalshi_reprice_1s.json`,
`aligned_on_play_end`):

| seconds after the score | 0 | +1 | +2 | +4 | +10 | +20 |
|---|---|---|---|---|---|---|
| ≤5 yds (n=96) | 0.0¢ | +0.6¢ | +1.1¢ | +1.7¢ | +3.0¢ | 3.2¢ |
| 6–29 (n=92) | +0.5¢ | +1.5¢ | +3.1¢ | +4.4¢ | +6.0¢ | 6.3¢ |
| 30+ (n=22) | +5.3¢ | +6.4¢ | +8.2¢ | +10.2¢ | +11.3¢ | 12.2¢ |

**Corrected findings:**
- Repricing begins within about 1 s of the score.
- About half the move is priced within 2–3 s, and ~70% within 4 s.
- On long TDs, much of the move happens before the score, during the run.
- The "2–4 s reaction lag" in R25 is withdrawn. The site text is replaced.

## R27 — History ablation (D67): attending to earlier plays isn't needed

Same inputs and training as rung 3A (no market, team/QB state with ⅔ carryover, multitask,
flip, D65 schedule); only the sequence encoder changes. Val 2023, 3 seeds,
`results/eval/ladder_v2_s*_mt_flip_novegas_state{_win0,_win1,_win4,_win16,_gru,}_cos.json`.

Causality check (`scripts/check_causal.py`): passed. Future leak is 0 for every encoder;
window models have 0 sensitivity to tokens outside their window.

| encoder | sees | seeds | mean |
|---|---|---|---|
| window MLP k=0 | this play only | 0.4660 / 0.4625 / 0.4644 | 0.4643 |
| window MLP k=1 | + previous play | 0.4642 / 0.4610 / 0.4625 | **0.4626** |
| window MLP k=4 | + last 4 | 0.4628 / 0.4658 / 0.4630 | 0.4639 |
| window MLP k=16 | + last 16 | 0.4677 / 0.4692 / 0.4656 | 0.4675 |
| GRU, 2 layers | whole game | 0.4643 / 0.4629 / 0.4623 | 0.4632 |
| transformer (rung 3A) | whole game | 0.4633 / 0.4697 / 0.4621 | 0.4650 |

**Findings:**
- A model that sees only the current token (its pre-snap state plus the previous play's
  outcome, plus team/QB state) is within 0.001 of the transformer.
- All encoders sit within 0.005 of each other.
- A long window (k = 16) is slightly worse: more inputs to overfit.
- Within-game history adds nothing measurable to win probability beyond the current state.
  This is consistent with R22: the JEPA ≈ untrained encoder.

The D71 candidate decision waits for round 13's size sweep.

## R28 — Can the next play call be predicted? Yes, about as well as anyone; our linear probe understated it

Benchmark on 2023 run/pass plays (n = 35,474, 58.2% pass). Trees are trained on 2016–2022.
`results/analysis/pass_benchmark_2023.json`.

| predictor | log loss | accuracy |
|---|---|---|
| base rate | 0.680 | 58.2% |
| our linear probe: raw state / latent (interpret) | 0.635 / 0.616 | – |
| gradient-boosted trees, situation only | 0.564 | 69.2% |
| nflfastR xpass (benchmark only; forbidden as an input) | 0.565 | 69.6% |
| trees, situation + shotgun + no-huddle | 0.543 | 72.0% |

**Findings:**
- The interpret probe is linear by design (it tests linear decodability). Pass/run is strongly
  nonlinear in the situation.
- ~70% accuracy from the situation alone matches nflfastR's dedicated model. Teams mix calls,
  so the ceiling is low.
- Pre-snap formation (shotgun, no-huddle) is legal pre-snap information and adds ~3 points of
  accuracy. Our tokens hold play t's shotgun only as the action, never as an encoder input.

**Follow-ups:**
1. A nonlinear (tuned-MLP) pass probe on the latents vs the untrained control.
2. Pre-snap formation (shotgun, no-huddle; personnel 2016–25) as a state input.

## R29 — In-game injury state (D68): worse on validation, not adopted

Rung 3A (no market, team/QB state ⅔ carryover, D65 schedule) ± injury state. Val 2023,
`results/eval/ladder_v2_s*_mt_flip_novegas_state_inj_cos.json`.

| arm | seeds | mean |
|---|---|---|
| rung 3A | 0.4633 / 0.4697 / 0.4621 | 0.4650 |
| + injury state | 0.4690 / 0.4755 / 0.4659 | 0.4701 |

Worse on 3/3 seeds (+0.004 to +0.006). **Not adopted** (D71 pools exclude it).

**Not yet tested, but plausible causes:**
- Reporting drift: injuries per game rise from ~1.6 (2005) to ~3.5 (2023), so the
  validation season looks different from most training seasons.
- 8 more inputs that are rarely non-zero, which invites overfitting.
- Overlap: the QB-changed flag repeats the in-game QB switch already in the QB state.

A targeted check (only the QB-changed flag; or text features only from 2016) could
separate these, but isn't scheduled.

## R30 — Previous-play penalty/play-call extras (D69): worse on validation (provisional)

Rung 3A ± extras, val 2023, `results/eval/ladder_v2_s*_mt_flip_novegas_state_px_cos.json`:
0.4711 / 0.4732 / 0.4670 (mean 0.4704) vs 0.4633 / 0.4697 / 0.4621 (0.4650). Worse on 3/3 seeds.

**Flag:** the injury (R29) and extras arms both lose ~0.005 on every seed. They were built on
a new CPU session; the base `xstate_*` files came from the earlier session. Before
concluding, verify that the 16 shared features are identical across the files, so the
comparison is not confounded by the pipeline. The round-13 MLP comparison (base / +injury /
+extras, identical plays) is an independent check. Status: not adopted, pending that check.

## R31 — Strictly pre-snap submodels (D73), main fold (train 1999–2022, held-out 2023)

`results/eval/subfeatures_main.json` (`scripts/subfeatures.py`). Inputs exclude every play-t
field, enforced by assertion.

| submodel | 2023 held-out | reference |
|---|---|---|
| pass probability | log loss 0.5591, accuracy 70.0% (n = 35,606) | nflfastR xpass 0.5645 / 69.6%; situation-only trees 0.5640 / 69.2% (R28, n = 35,474) |
| series converts | log loss 0.5993, accuracy 68.3% | – |
| drive result (5 classes) | log loss 1.137 | – |
| yards on play t | R² 0.023 | – |

**Finding:** with no formation information, our pass probability beats nflfastR's model.
The gain comes from the previous play and current team/QB strength.

Out-of-fold features are written for training seasons (4 season blocks) and held-out features
for 2023–2026. The 2020–22 folds are being built for the D72 rolling selection.

## R32 — Round 13: small MLP + state (D70a); the size sweep was lost to a VM reclaim

`results/eval/mlp_state.json`. Grid-tuned per-play MLP, val 2023, identical plays (46,168), 3 seeds:

| inputs | n | seeds | mean |
|---|---|---|---|
| no-market hand features | 18 | 0.4723 / 0.4725 / 0.4733 | 0.4727 |
| + team/QB state | 34 | 0.4697 / 0.4698 / 0.4701 | **0.4699** |
| + team/QB + injury | 43 | 0.4729 / 0.4714 / 0.4722 | 0.4722 |
| + team/QB + penalty/play-call | 58 | 0.4718 / 0.4710 / 0.4706 | 0.4711 |

- Team/QB state helps the simple model too (−0.0028; tight seeds).
- Injury and extras hurt again, matching the transformer (R29, R30). Two model classes now agree.
- The base-state file of this comparison (built on the earlier CPU session) was lost with the
  GPU VM, so the cross-session confound flagged in R30 can't be checked directly. The D72
  rolling folds use only files built in one session (`_qbg`).
- **Decision:** injury and extras are dropped from the candidate pools.

**The size sweep (D70b) produced no results:** "Connection was lost", and the GPU VM was
reclaimed mid-sweep. All S5 v2 checkpoints from rounds 9–13 were lost (result JSONs are in the
repo; JEPA checkpoints are on Azure). Instead, D72's rolling folds include a fixed small size
set: 64×1, 128×2, 256×4.

## R33 — Memorisation test (D75): even a model that can't memorise games gets ~nothing from injury / play calls

LightGBM win probability, ≥2,000 plays per leaf, L2 = 10, early stopping on each fold.
`results/eval/wp_gbm_cv{2020..2023}.json`. Val log loss:

| fold | base | +injury | +penalty/play-call | +both |
|---|---|---|---|---|
| 2020 | 0.4500 | 0.4523 | 0.4509 | 0.4514 |
| 2021 | 0.4514 | 0.4517 | 0.4518 | 0.4498 |
| 2022 | 0.5268 | 0.5247 | 0.5272 | 0.5250 |
| 2023 | 0.4771 | 0.4777 | 0.4775 | 0.4755 |
| mean Δ vs base | – | +0.0003 | +0.0005 | −0.0009 |

- Injury alone and play calls alone: no gain.
- Both together: −0.0016 to −0.0018 in 3 folds, +0.0014 in 2020. Mean −0.0009, inside fold-to-fold noise.

**Sparsity (D76; share of non-zero training rows, 2023 fold):**
- QB injury out 1.39% (~14,600 rows, well above the 2,000-row leaf floor); other injury groups 6–12%; QB changed 7.2%.
- Penalties: declined 0.14% (~1,500 rows, too sparse to split alone), pass interference 0.7%, holding 1.8%.

**Finding:** the earlier losses in the transformer and MLP (R29, R30, R32) look like
memorisation or noise. The information itself is weak, so it is not worth a place in the
final models. A note, not a conclusion: the combined set's small gain in 3/4 folds could be
revisited through the D73 submodels.

**Season difficulty:** 2022 is much harder for every model, external ones included.
nflfastR WP 0.557 and Vegas WP 0.509, vs 0.46–0.48 and 0.42–0.45 in 2019–2021 and 2023.
This is not a pipeline issue. It is why folds are compared as paired differences within each
season.

## R34 — Roster-continuity carryover (D74): continuity doesn't predict persistence

Fit on 2003–2019 (544 team-seasons). Point differential per game in season s regressed on
season s−1, scaled by non-QB roster continuity (mean continuity 0.66):
a = 0.432, b = −0.005; fitted fixed carry = 0.429.

**Findings:**
- Continuity adds nothing beyond a fixed shrink, so the roster variant is effectively
  fixed carry ≈ 0.43.
- **Caveat:** point differential is a noisy measure of strength, so this regression slope is
  biased toward 0 (regression dilution), and 0.43 likely understates true persistence.
- The D74 MLP comparison (carry ½, ⅔, ¾, 1, roster ≈ 0.43) on 4 folds decides empirically.
  It is running now on the GPU.

## R35 (partial) — Offseason carryover (D74), small MLP, folds 2020–2022

`results/eval/mlp_state_carry_cv{2020,2021,2022}.json`. Val log loss, mean of 3 seeds, identical plays:

| carry | 2020 | 2021 | 2022 | mean of 3 |
|---|---|---|---|---|
| ½ | 0.4400 | 0.4443 | 0.5290 | 0.4711 |
| ⅔ (incumbent) | 0.4412 | 0.4422 | 0.5295 | 0.4710 |
| ¾ | 0.4419 | 0.4412 | 0.5297 | 0.4709 |
| 1 | 0.4444 | 0.4372 | 0.5301 | 0.4706 |
| roster-fitted (≈0.43) | 0.4395 | 0.4453 | 0.5288 | 0.4712 |
| hand features, no state | – | 0.4605 | 0.5525 | – |

- No carry value wins: the preferred value flips between seasons and the means are within 0.0006.
  Under D74's rule (ties keep ⅔), ⅔ stays, pending fold 2023.
- Team/QB state itself is the robust gain: −0.018 (2021) and −0.023 (2022) vs hand features
  alone.

Fold 2023 was lost when the Claude Code session ended. The local chain died, the Colab VMs went
idle and were reclaimed, and the CPU VM's submodel files went with them.

**Infrastructure (D77):**
- Chains now run as detached Windows processes (`.runlogs/`) that survive the agent session.
- Each VM builds its own data, so no long idle staging.
- The GPU runs a busy-wait while it waits for the CPU.
- Results are pulled into the repo per fold.
- Scripts: `scripts/colab_cpu_sub.ps1` (data + D73 submodels) and `scripts/colab_gpu_final.ps1`
  (data → D74 fold 2023 → round-15 sequence and JEPA folds → simple folds with submodels).

## R35 (complete) — Offseason carryover (D74), 4 rolling folds: ⅔ stays

`results/eval/mlp_state_carry_cv{2020..2023}.json`. Small MLP, mean of 3 seeds per fold.

| carry | 2020 | 2021 | 2022 | 2023 | mean |
|---|---|---|---|---|---|
| ½ | 0.4400 | 0.4443 | 0.5290 | 0.4720 | 0.4713 |
| ⅔ | 0.4412 | 0.4422 | 0.5295 | 0.4702 | 0.4708 |
| ¾ | 0.4419 | 0.4412 | 0.5297 | 0.4692 | 0.4705 |
| 1 | 0.4444 | 0.4372 | 0.5301 | 0.4680 | 0.4699 |
| roster-fitted (≈0.43) | 0.4395 | 0.4453 | 0.5288 | 0.4729 | 0.4716 |

- **Full carry vs ⅔:** per-fold differences +0.0032 / −0.0050 / +0.0006 / −0.0022. Mean −0.0009,
  pooled SE ≈ 0.0018, so a tie. Per D74, **⅔ is kept**.
- There is a weak hint that more carry helps in recent seasons (2021, 2023).
- Roster continuity: no benefit (consistent with R34).

## R36 — Round 15 sequence pool on 4 rolling folds (D72/D76): history helps; the GRU is the sequence candidate

`results/eval/ladder_v2_s{0..3}_mt_flip_novegas_state_qbg*_cos_cv{2020..2023}.json`. One seed per fold,
`_qbg` state, D65 schedule. Val log loss:

| model | 2020 | 2021 | 2022 | 2023 | mean | Δ vs per-play k=0 (mean ± SE) |
|---|---|---|---|---|---|---|
| transformer 256×4 | 0.4351 | 0.4306 | 0.5240 | 0.4615 | 0.4628 | −0.0039 ± 0.0011 (4/4 better) |
| GRU 2×256 | 0.4341 | 0.4363 | 0.5226 | 0.4600 | 0.4633 | −0.0035 ± 0.0014 (4/4) |
| window k=1 | 0.4368 | 0.4359 | 0.5233 | 0.4652 | 0.4653 | −0.0014 ± 0.0003 (4/4) |
| transformer 128×2 | 0.4364 | 0.4415 | 0.5222 | 0.4616 | 0.4654 | −0.0013 ± 0.0022 |
| per-play network k=0 | 0.4382 | 0.4364 | 0.5253 | 0.4669 | 0.4667 | – |
| transformer 64×1 | 0.4424 | 0.4496 | 0.5304 | 0.4707 | 0.4733 | +0.0066 ± 0.0022 |

**Findings:**
- **Within-game history helps** by ~0.004, consistently across 4 seasons. **This reverses R27's
  2023-only reading** that k=0 tied the transformer: one season was too noisy, as the audit
  predicted (D72).
- **Sequence candidate (D71/D76):** the transformer 256×4 and the GRU are tied (Δ −0.0005,
  within 1 SE). The pre-registered tie rule picks the simpler model, so **the GRU** (~¼ of the
  transformer's parameters) is the sequence candidate.
- **Simple-pool contender** from this round: the per-play network k=0 (0.4667). It is compared
  with the small MLP (± state ± submodels) when those folds finish.

JEPA fold 2020 (readout, val only; `test` = None as required):
- no-market EMA: 0.4834
- EMA + state: 0.4452
- EMA + state with k ∈ {1, 2, 4}: 0.4436
- References in the same fold: no-market features MLP 0.4814; small MLP + state 0.4412 (R35).

## R37 (partial) — JEPA + team/QB state: the static-rating shortcut is real but mild (D72 item 4)

Linear-probe R² of the frozen latent, validation, folds 2020 / 2021 (`results/jepa/ema_s*_cv202[01].json`):

| JEPA | field position | down | score | Elo / team / QB (static) | WP probe |
|---|---|---|---|---|---|
| no state | 0.993 / 0.992 | 0.992 / 0.992 | 1.000 / 1.000 | – | 0.4796 / 0.4636 |
| + state, k = 1…32 | 0.947 / 0.950 | 0.914 / 0.947 | 0.993 / 0.997 | 0.996–0.999 | 0.4454 / 0.4543 |
| + state, k = 1, 2, 4 | 0.948 / 0.956 | 0.928 / 0.963 | 0.993 / 0.997 | 0.997–0.999 | 0.4436 / 0.4571 |

**Findings:**
- **Static inputs are encoded almost perfectly, and dynamic play state degrades:** field
  position 0.99 → 0.95, down 0.99 → 0.91–0.96. This is the audit's predicted shortcut:
  constant-within-game inputs are cheap to predict.
- Short horizons recover part of the loss on down (+0.014 / +0.016).
- Win probability still improves a lot with state (−0.03 in 2020).
- Folds 2022–2023 are pending.

**Ops note:** the per-fold "pack results" exec hung after the 2021 JEPA readout. An orphaned
`colab exec` from the first failed GPU chain was still alive and was killed. The hung step
was killed too, and the 2021 files were fetched directly. Nothing was lost.

## R38 — Round 15 JEPA pool on 4 rolling folds: short-horizon JEPA + state is the JEPA candidate; it trails the plain MLP

Tuned-MLP readout of the frozen latent, val only.
`results/eval/mlp_probe_grid_3ckpts_*cv{2020..2023}.json`, `results/jepa/ema_s{0..3}_*_cv*.json`.

| JEPA | 2020 | 2021 | 2022 | 2023 | mean | Δ vs small MLP + `_qbg` state (R35) |
|---|---|---|---|---|---|---|
| no state | 0.4834 | 0.4644 | 0.5593 | 0.4741 | 0.4953 | +0.0245 ± 0.008 |
| + state, k = 1…32 | 0.4452 | 0.4431 | 0.5424 | 0.4760 | 0.4767 | +0.0059 ± 0.0025 |
| + state, k = 1, 2, 4 | 0.4436 | 0.4426 | 0.5433 | 0.4733 | 0.4757 | +0.0049 ± 0.0030 |

References: no-market features MLP 0.4814 / 0.4609 / 0.5518 / 0.4723; small MLP + state mean 0.4708.

**Findings:**
- **JEPA candidate (D71):** + state with k = 1, 2, 4. It beats the full-horizon version by 0.0010
  (per fold −0.0016 / −0.0005 / +0.0009 / −0.0027; SE ≈ 0.0008, so not a tie).
- **Representation finding, now on 4 seasons:** the best JEPA latent is ~0.005 worse than an
  MLP on the same inputs. Pretraining adds nothing beyond the inputs, and with team/QB state the
  latent spends capacity on the static ratings (R37).
- 2023 is the only fold where adding state hurt the JEPA (0.4760 vs 0.4741); unexplained.

## R39 — Round 15 simple pool on 4 folds; the three D71 candidates are chosen

`results/eval/mlp_state_sub_cv{2020..2023}.json` (small MLP, 3 seeds per fold) and
`ladder_*_win0_cos_cv*.json` (per-play network, 1 seed per fold).

| simple model | 2020 | 2021 | 2022 | 2023 | mean | Δ vs MLP + state (mean ± SE) |
|---|---|---|---|---|---|---|
| MLP, hand features | 0.4811 | 0.4605 | 0.5525 | 0.4727 | 0.4917 | +0.0209 ± 0.0077 |
| MLP + team/QB state | 0.4412 | 0.4422 | 0.5295 | 0.4702 | 0.4708 | – |
| MLP + state + D73 submodels | 0.4398 | 0.4396 | 0.5284 | 0.4696 | 0.4694 | −0.0014 ± 0.0004 (4/4) |
| per-play network k=0 (multitask + flip) | 0.4382 | 0.4364 | 0.5253 | 0.4669 | 0.4667 | −0.0041 ± 0.0006 (4/4) |

**Findings:**
- **Stacking (D73) helps, a little but in every fold.** It closes about a third of the gap to the
  per-play network.
- **The multitask + flip recipe on a single play** is the strongest no-history model. It beats
  the stacked MLP by 0.0027 in 4/4 folds.

**The three D71 candidates, selected on 4-fold rolling validation:**
- **simple:** per-play network (window k=0, rung-3A inputs, `_qbg`), mean 0.4667
- **sequence:** GRU 2×256 (tie with the transformer 256×4; the tie rule picks the simpler model),
  mean 0.4633 (R36)
- **JEPA:** EMA JEPA + team/QB state, horizons {1, 2, 4}, frozen, with a tuned-MLP readout,
  mean 0.4757 (R38)

The comparator is the no-market hand-feature MLP.

## R40 — FINAL TEST (D71/D78), run once

`results/eval/final_test.json`, `final_preds_{2024-25,2026}.parquet` (`scripts/eval_final.py`).
Each candidate is the mean of 3 seeds trained on 1999–2022, with early stopping and readout on
2023, no market inputs. Identical plays across all rows. Paired game bootstrap with 2,000
resamples; Holm over 6 comparisons per split.

**2024–25 (primary; 569 games, 90,913 plays):**

| model | log loss | Brier | ECE | accuracy | per seed |
|---|---|---|---|---|---|
| sequence: GRU | **0.4552** | 0.1513 | 0.018 | 77.3% | 0.4554 / 0.4561 / 0.4566 |
| simple: per-play network | 0.4601 | 0.1532 | 0.022 | 77.0% | 0.4605 / 0.4607 / 0.4623 |
| JEPA + state (k = 1, 2, 4) | 0.4621 | 0.1532 | 0.013 | 77.2% | 0.4681 / 0.4617 / 0.4627 |
| comparator: no-market features MLP | 0.4834 | 0.1639 | 0.021 | 74.2% | |
| nflfastR WP (descriptive) | 0.4841 | 0.1640 | 0.022 | 74.3% | |
| nflfastR Vegas WP (descriptive; uses the closing line) | 0.4432 | 0.1469 | 0.017 | 78.2% | |

| comparison | Δ log loss [95% CI] | p (Holm) | significant |
|---|---|---|---|
| simple − comparator | −0.0232 [−0.0383, −0.0090] | 0.005 | yes |
| sequence − comparator | −0.0281 [−0.0441, −0.0133] | <0.001 | yes |
| JEPA − comparator | −0.0213 [−0.0398, −0.0032] | 0.054 | no (raw p 0.018) |
| sequence − simple | −0.0049 [−0.0084, −0.0016] | 0.016 | yes |
| JEPA − simple | +0.0019 [−0.0066, +0.0103] | 0.69 | no |
| JEPA − sequence | +0.0068 [−0.0010, +0.0147] | 0.19 | no |

**2026 weeks 1–12 (prospective, never used; 178 games, 28,803 plays):**
- GRU 0.4779, per-play 0.4820, JEPA 0.4833, comparator 0.5059.
- nflfastR WP 0.5076; nflfastR Vegas WP 0.4681.
- Every candidate beats the comparator by 0.023–0.028 (same direction and size as 2024–25),
  but with 178 games no comparison survives Holm. Sequence − comparator: −0.028
  [−0.055, −0.001], raw p 0.046, Holm 0.28.

**Conclusions:**
1. Knowing current team/QB strength plus a dense multitask recipe lowers no-market win
   probability log loss by ~0.023–0.028, confirmed on held-out test (and in the same direction
   prospectively).
2. Game history (GRU vs per-play network) adds a further 0.005 on test, significant after Holm.
   This matches the four-season validation (R36).
3. The JEPA candidate is not distinguishable from the per-play network and does not
   significantly beat the comparator after Holm. Self-supervised pretraining adds nothing
   beyond its inputs.
4. **Every no-market model still trails nflfastR's Vegas-anchored WP** (0.4432 on 2024–25),
   by 0.012 for the best (GRU). The closing line still carries information our current-state
   features do not.

## R41 — Final candidates vs the markets on identical 2026 plays (D78, descriptive)

`results/eval/final_markets_2026.json` (`scripts/final_markets.py`; one-shot predictions from R40;
D63 alignment rule). Δ is relative to the market, paired game bootstrap with 1,000 resamples.

| | Kalshi candle mid (177 games, 28,614 plays) | Polymarket (177 games, 28,163 plays) |
|---|---|---|
| market | 0.4688 | 0.4684 |
| GRU | 0.4785, Δ +0.010 [−0.007, +0.027] | 0.4763, Δ +0.008 [−0.009, +0.025] |
| per-play network | 0.4826, Δ +0.014 [−0.006, +0.034] | 0.4804, Δ +0.012 [−0.008, +0.031] |
| JEPA + state | 0.4842, Δ +0.015 [−0.005, +0.039] | 0.4821, Δ +0.014 [−0.007, +0.037] |
| no-market features MLP | 0.5069, Δ +0.038 [+0.008, +0.069] | 0.5045, Δ +0.036 [+0.005, +0.068] |
| nflfastR Vegas WP | 0.4681, Δ −0.001 [−0.007, +0.006] | 0.4668 |

Exact tape (weeks 2–5; 49 games, 7,502 plays): Kalshi 0.5517 vs GRU 0.5327, per-play 0.5363,
JEPA 0.5283, nflfastR Vegas 0.5534. Every CI includes 0 (wide; early-season, upset-heavy).

**Findings:**
- With no market inputs, the GRU closes ~¾ of the gap between the hand-feature model and the
  markets (+0.038 → +0.010). It is no longer statistically distinguishable from Kalshi or
  Polymarket on 177 games, while the hand-feature model is clearly worse.
- That is not evidence of parity or of an edge: 177 games is small, and the point estimate is
  still +0.008–0.010 behind.
- nflfastR's Vegas-anchored WP ties the markets, as before.

### R41 note (masks)

Each market comparison uses only plays where that market had a fresh price, so the masks differ
and so do the GRU scores:
- full 2026 (R40): 28,803 plays, GRU 0.4779;
- Kalshi-candle mask: 28,614 plays, GRU 0.4785 (Δ +0.010);
- Polymarket mask: 28,163 plays, GRU 0.4763 (Δ +0.008).

Compare Δs only within a mask.

### Note on nflfastR as out of sample

nflfastR's `wp_model` and `wp_model_spread` ship as serialized XGBoost objects in
`fastrmodels` (CRAN releases 2025-05-15 and 2026-02-07). Their documented build code is the
Open Source Football post of 2020-09-28, so they were trained before our 2024–26 evaluation
seasons. We have not verified that the 2025/2026 releases contain byte-identical objects.

## R42 — Where the final-test gain lives: leverage strata (D85, descriptive)

`results/eval/final_leverage.json` (`scripts/final_leverage.py`). Computed from the saved
one-shot predictions after the final test, so it changes no selection.
- Strata use nflfastR's no-market WP as an external reference, not our own predictions.
- Δ is vs the hand-feature MLP, paired game bootstrap.

| stratum (2024–25) | plays | GRU | per-play | JEPA | MLP | GRU − MLP [95% CI] |
|---|---|---|---|---|---|---|
| all | 90,913 | 0.4552 | 0.4601 | 0.4621 | 0.4834 | −0.028 [−0.044, −0.013] |
| competitive (ref WP 20–80%) | 56,559 | 0.6022 | 0.6089 | 0.6055 | 0.6462 | −0.044 [−0.067, −0.023] |
| **late & close (4th/OT, ref WP 20–80%)** | 8,246 | 0.6190 | 0.6341 | 0.6281 | 0.6236 | **−0.005 [−0.024, +0.014]** |
| **garbage (ref WP < 3% or > 97%)** | 10,964 | 0.0283 | 0.0280 | 0.0326 | 0.0244 | **+0.004 [−0.001, +0.007]** |

**2026 shows the same pattern:**
- late & close: GRU +0.000 [−0.027, +0.029];
- garbage: GRU +0.007 [+0.005, +0.010], significantly worse;
- competitive: GRU −0.047 [−0.085, −0.011].

**Finding:**
- The whole no-market gain is in competitive states, mostly before the 4th quarter, where
  knowing team and QB strength matters.
- In late, close games, our models are no better than the hand-feature MLP or nflfastR. The
  per-play network is +0.010 worse there.
- In garbage time they are slightly *underconfident*: worse than the MLP, significantly so in
  2026.
- So the reported gain should not be read as better late-game decision modelling.
- Follow-up candidates: late-game calibration, and home-field advantage that can interact with
  the clock (D85 arm `--flip_in`). Neither changes the R40 result.

### R41 check (D85): no candle lookahead

On identical plays (weeks 2–5, 7,483 plays), the Kalshi 1-minute candle mid and the exact
bid/ask tape score the same: 0.5489 vs 0.5489, candle − tape Δ [−0.0010, +0.0008].
- Candles are taken at a period end at or before the snap (`time_of_day` is the snap; R26), so
  they are stale, never ahead.
- The early-weeks result where models beat the Kalshi mid is a property of that sample
  (early-season, upset-heavy), not of timestamp quality.

## R43 — Counterfactuals on the final models (D79; pass-propensity strata pending)

Files: `results/analysis/cf_sup_v2_s{0,1,2}_mt_flip_novegas_state_qbg_{gru,win0}_cos_call.json`
(supervised call heads) and `cf_ema_s{0,1,2}_act_noplay_k1-2-4_noteam_mdn8_novegas_state_qbg_lam1.0_m0.996_all.json`
(call-conditioned JEPA). No market inputs, no identity (the call carries no player).

**Do the models use the call? (2023)**
- Supervised: touchdown log loss on the play is 38–63% lower with the true call than a shuffled
  one; turnover log loss 19–22% lower.
- The final-win head barely uses the call: 0.4658–0.4660 with the true call vs 0.4661–0.4663
  shuffled.
- JEPA: next-state error is 29 / 52 / 52% lower; corr(predicted, actual next WP) 0.93 / 0.98 / 0.98.

**Goal line, 2024–25 (1,099 snaps, 432 games):** run (middle, under center) − short pass (middle,
shotgun), offense perspective, ΔWP in pts.

| model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| GRU | 0.00 [−0.38, +0.38] | +0.52 [+0.44, +0.60] | +0.43 [+0.34, +0.52] |
| per-play network | +0.66 [+0.51, +0.81] | +0.75 [+0.60, +0.88] | −0.06 [−0.32, +0.22] |
| JEPA | −0.01 [−1.11, +1.00] | −0.02 [−0.20, +0.17] | −0.65 [−1.24, −0.08] |

- ΔP(turnover), run − pass: −1.4 to −3.0 pts in all six supervised runs.
- ΔP(TD), run − pass: −24 to +6 pts; the sign varies by run.
- Calibration (supervised, 2024–25 goal-line snaps): actual TD rate 52.0% on runs (n = 765) vs
  49.7% on passes (n = 334). The models give *passes* the higher P(TD). Runs are called in easier
  spots, which is confounding the models cannot see.

**Lynch (Super Bowl XLIX; 2014 is a training season, case study only):**
- P(turnover): 0.5–1.2% on a run up the middle vs 1.5–2.8% on the pass thrown, lower in every
  supervised run.
- ΔWP for a run up the middle under center: −25.7 to +13.3 pts across the 9 runs. The sign is not
  stable.

**Verdict:**
- Robust across all 9 runs: at the goal line the run − pass swing in win probability is under
  1 point, so there is no large edge either way (as R17).
- Robust in every supervised run: runs carry less turnover risk.
- Not robust: touchdown odds by call, and any ΔWP for the Lynch play.
- The final models do not settle the Lynch call. Pass-propensity strata (D84) follow in the D81
  chain.

## R44 — How seasons differ: style drifts, the situation-to-win mapping does not (D89, descriptive)

`results/eval/season_drift.json` (`scripts/season_drift.py`). No deep models, no market inputs.
The two model-based probes never score a season after 2023.

**League trends, regular season, 1999 → 2026 (2026 = weeks 1–12):**
- shotgun snaps 12% → 62% (peak 72% in 2023);
- dropback share 58% → 60%;
- completion rate 57% → 64%;
- 4th-down go rate 12% → 20%;
- extra points made 98.9% → 95.7% (drop at the 2015 rule change);
- kickoff touchbacks 10% → 73% (2023) → 16% (after the 2024 kickoff);
- home win rate 59.5% → 52.1%.

**Domain classifier** (gradient-boosted trees, game-grouped held-out AUC of telling a season's
plays from 2023–25 plays; 0.50 = identical):
- Situation only (down, distance, field position, score, clock, timeouts): 0.67 for 1999,
  0.59–0.62 for 2000–2015, 0.54–0.57 for 2016–2022.
- Situation + previous-play style (shotgun, dropback, run, no-huddle, yards): 0.88 for 1999,
  0.73 for 2010, 0.58 for 2019, 0.53 for 2022.
- Null control (2023–25 split against itself): 0.49 / 0.50.

**Win-probability transfer** (situation-only model, 4-season training block ending g seasons
before the test season; extra log loss vs the freshest block; test seasons 2012–2023):

| g (seasons older) | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|
| mean Δ | +0.0020 | +0.0016 | −0.0002 | −0.0007 | −0.0007 | −0.0011 | +0.0007 | +0.0013 |
| SD over seasons | 0.0044 | 0.0047 | 0.0055 | 0.0057 | 0.0051 | 0.0031 | 0.0037 | 0.0054 |

**Training window** (same model and test seasons, mean log loss):
- last 4 seasons: 0.4951; last 10: 0.4911; every earlier season: 0.4900.
- All vs last 4: −0.0051 ± 0.0031, better in 12/12 seasons.
- All vs last 10: −0.0011 ± 0.0011, better in 10/12.

**Finding:**
- Playing style has drifted a long way, and old seasons are easy to recognise by it.
- The mapping from game situation to winning shows no detectable ageing.
- More seasons beat fresher seasons for a situation-only model.
- Caveat: the deep models also read previous-play style, where the drift lives. D87 tests
  recency windows, weights and rule-era flags in those models.

## R45 — Final test by quarter, and calibration (descriptive, from the saved one-shot predictions)

`results/eval/final_calibration.json` (`scripts/final_calibration.py`). Changes no selection.

**Log loss by quarter, 2024–25:**

| | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| hand-feature MLP | 0.656 | 0.554 | 0.444 | 0.304 |
| GRU | 0.593 | 0.516 | 0.425 | 0.305 |
| nflfastR Vegas WP | 0.578 | 0.503 | 0.417 | 0.293 |

- The no-market gain is −0.063 in the 1st quarter and 0.000 in the 4th, the same picture as R42.
- 2026 repeats it: Q1 0.668 → 0.594; Q4 0.312 → 0.317.

**Calibration:**
- 2024–25: the GRU is within about 5 points of the diagonal in every decile (ECE 0.018).
- 2026: every model, nflfastR Vegas WP included, over-predicts the home team
  (ECE 0.054 GRU, 0.035 Vegas WP). Home teams have under-performed this season (178 games),
  so this is a season effect, not specific to our model.

## R46 — College football as extra training data: real signal, but redundant with full NFL history (D90)

`results/eval/college_probe.json` (`scripts/college_probe.py`). Situation-only gradient-boosted
WP model; NFL test seasons 2018–2023; NFL training 1999..T−1; college training
2008..min(T−1, 2021) (the public cfbfastR-data files end at 2021).

| arm | mean log loss | Δ vs NFL only | seasons better |
|---|---|---|---|
| NFL only | 0.4893 | — | — |
| + college, weighted by NFL-likeness | 0.4885 | −0.0008 ± 0.0010 | 5/6 |
| + all college (is_college input) | 0.4887 | −0.0006 ± 0.0010 | 4/6 |
| + all college, no flag | 0.4891 | −0.0003 ± 0.0007 | 3/6 |
| + college, both teams top 65 (Elo at kickoff) | 0.4888 | −0.0006 ± 0.0008 | 4/6 |
| + college, both teams top 25 | 0.4889 | −0.0004 ± 0.0010 | 4/6 |
| college only | 0.4991 | +0.0098 ± 0.0034 | 0/6 |
| last 4 NFL seasons only | 0.4954 | +0.0061 ± 0.0040 | 0/6 |
| last 4 NFL seasons + all college | 0.4913 | +0.0019 ± 0.0025 | 2/6 |

- Data-starved regime: 4 NFL seasons + college vs 4 NFL seasons alone = −0.0042 ± 0.0022, better
  in 6/6.
- AUC of telling college plays from NFL plays by situation: 0.90 (all), 0.90 (top 65),
  0.93 (top 25).
- College plays kept per season: about 100–130k, of which about 30k have both teams in the top 65
  and 6–9k in the top 25.

**Verdict, by the rule fixed in D90:**
- No arm beats NFL only by more than its paired SD, so college data is not taken into the deep
  models.
- A team-quality bar does not help: stricter bars leave less data and smaller gains, and
  top-team games look no more NFL-like in situation.
- College data does carry transferable signal: it recovers about two-thirds of the loss from
  having only 4 NFL seasons. It is redundant once 20+ NFL seasons are available.

**Caveat:** this is a situation-only model. Our deep models' main gain is team/QB strength,
which college games cannot supply for NFL teams. A different use of college data, as a prior for
rookies' ratings, was not tested.

## R47 — Checks from review 5: home bias, garbage time, substitutions, candles late in close games (descriptive)

`results/eval/audit5_checks.json` (`scripts/audit5_checks.py`) and
`results/eval/tape_candle_q4.json` (`scripts/tape_candle_q4.py`). From the saved one-shot
predictions; changes no selection.

**Home-team bias (review point 1: confirmed).** Mean predicted home WP minus actual, all plays:

| | home win rate (games) | GRU | per-play | hand MLP | nflfastR Vegas WP |
|---|---|---|---|---|---|
| 2024–25 | 54.1% | +0.010 | +0.018 | +0.005 | −0.007 |
| 2026 | 51.1% | +0.053 | +0.060 | +0.043 | +0.033 |

- Vegas WP is itself +0.033 on 2026, so that much is the season.
- Our models sit about +0.02 above the line in both periods, so that part is structural. It is
  consistent with a home-field edge learned over 1999–2022, when home teams won more.
- A single home-logit shift fitted on 2024–25 and applied to 2026:
  - GRU 0.4779 → 0.4748 (−0.0032 [−0.0067, +0.0005]);
  - per-play 0.4820 → 0.4762 (−0.0059 [−0.0119, +0.0003]).
- R44's "no ageing" wording is amended: the situation-to-win mapping is stable *except* for
  home-field advantage, whose drift costs too little per play (≈0.002) to show in that probe.

**Garbage time (reference WP < 3% or > 97%).**
- The leader won 99.6% of the time. Our GRU gave the leader 98.5%; the hand MLP 99.1%;
  nflfastR 99.3%.
- So the deep models are *underconfident* in the tails, not overconfident.
- A temperature fitted on 2024–25 garbage plays (T = 0.72, i.e. sharpen) and applied to 2026:
  GRU 0.0342 → 0.0297, against the MLP's 0.0271. That recovers about 60% of the deficit.

**Quarterback substitutions in garbage time.**
- A team has changed QB on about 4% of all plays.
- Garbage-time plays with no QB change (88% of them) show the same deficit: GRU − MLP +0.0037
  on 2024–25 and +0.0077 [+0.0053, +0.0108] on 2026.
- Trailing team changed QB: +0.0059 / +0.0045.
- Leading team changed QB: too few plays to say (118 and 50).
- So substitutions are not the cause.
- Caveat: a backup counts only once he has 5 dropbacks, and the models see a new QB only on his
  first pass. A backup who just hands off is invisible.

**Candles vs exact tape late in close games (review point 6).**
- 4th quarter/OT with reference WP 20–80%, weeks 2–5: 875 plays, 31 games.
- Candle 0.6142 vs tape 0.6167; Δ −0.0026 [−0.0083, +0.0033]; mean price gap 1.6¢.
- No detectable look-ahead where prices move most. The interval is wider than in the all-plays
  check.

**History × closing line, preview from D80 season 2020 only:**
- GRU − per-play is −0.0042 without market inputs and −0.0018 with the Vegas line.
- Transformer − per-play: −0.0031 → −0.0019.
- About half of the game-history gain may be recovering team strength the line already knows.
  To be confirmed on all four seasons.

## R48 — Lineup headroom: knowing who plays is worth at most about a third of the gap to the line (D93)

`results/eval/lineup_probe.json` (`scripts/lineup_probe.py`). Pregame home-win log loss, 2,182
games, 2016–2023, logistic regression fitted on earlier seasons (2014 on). Paired bootstrap vs
Elo.

| arm | log loss | Δ vs Elo [95% CI] | seasons better |
|---|---|---|---|
| Elo only | 0.6370 | — | — |
| + usual QB active (pregame) | 0.6337 | −0.0034 [−0.0072, +0.0002] | 5/8 |
| + availability by position group (pregame) | 0.6323 | −0.0048 [−0.0112, +0.0012] | 5/8 |
| + who actually played (upper bound) | 0.6279 | −0.0092 [−0.0166, −0.0019] | 6/8 |
| Elo + closing spread | 0.6122 | −0.0249 [−0.0327, −0.0172] | 8/8 |
| closing spread alone | 0.6112 | −0.0258 | 8/8 |

- Availability added on top of the spread: +0.0025 [−0.0017, +0.0066]. The line already has it.
- Coefficients (last fold, standardised): QB 0.20, skill 0.14, OL 0.14–0.18, DB 0.10–0.17,
  DL ≈ 0.03, LB ≈ 0.03.
- Coverage: 99.99% of snaps map to a player id; 94% of games have roster status for both teams.
- 2.1% of players who took a snap were listed not-ACT for that week (roster snapshot noise).

**Reading:**
- Weighted by playing time, perfect knowledge of the lineup recovers 37% of the Elo-to-line gap.
- What is knowable before kickoff recovers about 19%, most of it the quarterback, and is not
  significant on its own.
- The headroom is real but bounded.
- Playing time is a crude weight (a star and a replacement-level starter count the same), so
  quality-weighted ratings are the step that could raise the ceiling.
- Baseline caveat: this is Elo only; our deep models also have team efficiency and QB ratings.
  They learn of a QB change only at the new quarterback's first pass.

## R49 — Does our model add information to the Kalshi price? Not detectably (D94 gate)

`results/eval/market_blend.json` (`scripts/market_blend.py`).
- 2026 plays with a fresh 1-minute Kalshi candle mid: 28,614 plays, 177 games.
- Logistic blends fitted on weeks 1–8 (120 games), scored on weeks 9–12 (57 games, 9,165 plays).
- Paired game bootstrap vs the raw mid.

| predictor (scored on weeks 9–12) | log loss | Δ vs raw mid [95% CI] | fitted weights |
|---|---|---|---|
| Kalshi mid, raw | 0.4033 | — | — |
| mid, recalibrated | 0.4038 | +0.0005 [−0.023, +0.024] | 0.97 |
| mid + GRU | 0.4048 | +0.0015 [−0.022, +0.024] | mid 0.61, GRU 0.38 |
| mid + per-play network | 0.4068 | +0.0035 | mid 0.57, model 0.42 |
| mid + nflfastR Vegas WP | 0.4080 | +0.0048 | mid 0.21, Vegas WP 0.75 |
| GRU, raw (no market) | 0.4176 | +0.0143 [−0.010, +0.042] | — |

- On weeks 1–8 the fit gives the GRU a 0.38 weight. Out of sample that blend is no better than
  the mid alone.
- Nothing beats the raw mid on the later weeks.
- With 57 test games the intervals are ±0.02, so a small contribution cannot be excluded.
- Median quoted spread at the snap: 1¢.
- Our GRU and the mid differ by 4.9¢ on average, and by more than half the spread plus 2¢ on
  59% of plays. The model disagrees with the market by more than trading costs most of the
  time, while being no more accurate. Those disagreements are our noise, not the market's.

**Reading:**
- No evidence of a fair-value edge.
- Any market-making case would have to rest on microstructure (spread capture vs being picked
  off), where we have no speed advantage and no live data feed.

## R50 — Kalshi price calibration by price level: no significant mispricing in any bucket (D95)

`results/eval/market_tails.json` (`scripts/market_tails.py`). Every market-minute with volume in
the 1-minute candles: 255,952 minutes, 458 games, 2025–2026. Game-clustered bootstrap.

| mid bucket | minutes | mean mid | YES won | won − mid [95% CI] | buy YES at ask, net of taker fee |
|---|---|---|---|---|---|
| 0–2¢ | 2,058 | 1.5¢ | 2.5% | +0.9¢ [−1.0, +3.4] | +0.2¢ [−1.7, +2.7] |
| 2–5¢ | 5,493 | 3.5¢ | 5.6% | +2.1¢ [−1.6, +6.5] | +1.2¢ [−2.4, +5.6] |
| 5–10¢ | 8,144 | 7.6¢ | 9.7% | +2.1¢ [−1.6, +6.4] | +1.0¢ [−2.7, +5.3] |
| 35–50¢ | 48,160 | 42.1¢ | 40.7% | −1.4¢ [−5.2, +2.9] | −3.7¢ |
| 50–65¢ | 48,494 | 58.0¢ | 59.3% | +1.4¢ [−3.0, +5.2] | −0.9¢ |
| 90–95¢ | 8,131 | 92.6¢ | 90.4% | −2.1¢ [−6.4, +1.5] | −3.2¢ |
| 95–98¢ | 5,448 | 96.6¢ | 94.7% | −1.8¢ [−6.2, +1.7] | −2.6¢ |
| 98–100¢ | 1,855 | 98.5¢ | 97.7% | −0.8¢ [−3.1, +1.1] | −1.4¢ |

(All 12 buckets are in the JSON.)

- No bucket's interval excludes zero.
- The point estimates lean towards longshots winning slightly more often than priced: +1 to +2¢
  at 2–10¢, mirrored at 90–98¢.
- A game's two markets mirror each other and minutes within a game are highly correlated, so 458
  games resolve only effects of about 4¢ or more.
- This is not evidence of an edge. It is the one hypothesis here that more seasons of the same
  data could confirm or kill.

## R51 — Kalshi vs Polymarket on the same games: within about a cent, no persistent gaps (D95 test 2)

`results/eval/cross_venue.json` (`scripts/cross_venue.py`). 102,312 matched minutes, 455 games
(2025–2026).
- Kalshi side: bid and ask of the home-team market.
- Polymarket side: one price per minute. Its own spread and costs are not in our data, so every
  "beyond cost" figure is an upper bound.

| | pregame | in game |
|---|---|---|
| minutes | 27,084 | 75,228 |
| mean / median / 90th / 99th pct absolute gap | 0.4¢ / 0.0¢ / 1¢ / 2¢ | 0.8¢ / 0.5¢ / 2¢ / 5¢ |
| minutes where Polymarket is outside Kalshi's quotes by more than Kalshi's taker fee | 0.65% | 9.9% |
| average excess on those minutes | 0.2¢ | 1.1¢ |
| those episodes lasting ≥ 2 min / ≥ 5 min | 62% / 38% (of only 34 episodes) | 23% / 1.8% |

- In game, 77% of the apparent gaps last a single minute. That is consistent with the two feeds
  being sampled a few seconds apart during a price jump, not with a tradeable dislocation.
- Minutes inside episodes of 5+ minutes are 0.8% of in-game time.
- When the two disagree by more than 3¢ (2,260 minutes, 397 games), neither is more accurate:
  log loss Polymarket − Kalshi = +0.004 [−0.004, +0.012].

**Reading:** the two venues are arbitraged tightly at the 1-minute scale. No cross-venue edge is
visible in data of this resolution.

## R52 — nflfastR Vegas WP against Kalshi: no taker edge; as a market-making anchor, a small positive signal (exploratory)

**Taker backtest** (`results/eval/vegas_wp_edge.json`, `scripts/vegas_wp_edge.py`). 455 games,
2025–2026. Buy when the model disagrees with the quote by more than the fee plus a margin; hold
to settlement.

| price used | log loss, model − mid | net per contract at 2¢ margin | at 5¢ | at 10¢ |
|---|---|---|---|---|
| last candle before the snap (stale, flatters the model) | −0.003 [−0.009, +0.003] | +3.4¢ [−1.2, +7.8] | +4.3¢ [−2.6, +11.2] | +0.7¢ |
| first candle after the snap | +0.002 [−0.004, +0.008] | +1.1¢ [−2.5, +4.5] | +1.5¢ [−3.6, +6.1] | −0.3¢ |
| exact tape at the snap (49 games) | +0.002 [−0.012, +0.015] | −3.4¢ [−16.8, +9.4] | +5.7¢ [−14.4, +24.0] | +1.1¢ |

Nothing is significant. The positive point estimates shrink as the price gets more realistic.

**Market-making simulation** (`results/eval/mm_sim*.json`, `scripts/mm_sim.py`). 49 games of
exact tape (2026 weeks 2–5).
- One contract per order.
- Quotes are posted D seconds after the previous play ended and cancelled 1 s before the snap.
- Conservative fills: we are filled only when the market trades through or sweeps our price.
- Per-fill markout to the mid at the start of the next quoting window (after the play), in cents,
  before fees:

| policy | D = 3 s | D = 10 s | D = 20 s | fills per game (D = 10) |
|---|---|---|---|---|
| join the best bid and ask | −0.82 [−0.93, −0.69] | −0.75 [−0.92, −0.59] | −0.75 [−0.97, −0.53] | 39 |
| quote model fair ± 1¢ | −0.14 [−0.41, +0.11] | +0.06 [−0.34, +0.43] | +0.01 [−0.64, +0.58] | 17 |
| quote model fair ± 2¢ | +0.04 [−0.30, +0.37] | +0.32 [−0.20, +0.80] | +0.23 [−0.53, +0.89] | 13 |
| quote model fair ± 3¢ | +0.30 [−0.02, +0.67] | **+0.74 [+0.17, +1.26]** | +0.69 [−0.05, +1.47] | 9 |
| join the touch only on the side the model agrees with | +0.10 [−0.31, +0.55] | +0.56 [−0.11, +1.23] | +0.30 [−0.63, +1.15] | 8 |

- **Naive market making loses about 0.8¢ per fill.** Being picked off costs more than the 1¢
  spread pays.
- **Anchoring quotes on nflfastR's Vegas WP removes that loss.** Quotes 3¢ from the model's fair
  value show +0.7¢ per fill when posted 10–20 s after the previous play. The effect grows with
  the distance from fair and does not depend on a 3-second information advantage.
- **Mechanism consistent with the data:** when the price is pushed 3¢ or more from the model's
  value, it tends to come back about 1¢ within a minute.
- **Why this is only a lead:**
  - 49 games; seven policies × three delays were tried.
  - Settlement P&L is too noisy to confirm it (±10¢).
  - An assumed maker fee of 0.0175·p·(1−p) (≈0.4¢ at even odds) would remove about half.
  - Fills assume we know the game state 10–20 s after each play, and each fill then holds a
    position through the next play.

## R53 — The market-making lead is a timing effect, not a better fair value (D96)

`results/eval/mm_mechanism.json` (`scripts/mm_mechanism.py`). 407 games with 1-minute candles
that were not in the tape sample; 32,277 snaps with a clean pre-snap quote (a candle closed
≥ 10 s after the previous play ended and ≥ 1 s before the snap).

**Pre-registered primary (D96 amendment): passed.**
- On snaps where nflfastR Vegas WP and the Kalshi mid differ by ≥ 3¢ (11,230 snaps, 392 games,
  mean gap 5.6¢), the mid moves +0.45¢ toward the model within a minute [+0.35, +0.56].
- Secondary: ≥ 2¢ gives +0.39¢; ≥ 5¢ gives +0.71¢; 3 minutes gives +0.50¢.
- The mid closes about 10% of the gap per minute (slope 0.097 [0.072, 0.125]).

**Exploratory decomposition (not pre-registered) shows what that is.**

| subset of the ≥ 3¢ snaps | quote ≥ 10 s after the play | ≥ 20 s | ≥ 30 s |
|---|---|---|---|
| all | +0.45 [+0.35, +0.56] | +0.40 [+0.28, +0.53] | +0.35 [+0.19, +0.51] |
| previous play ordinary | +0.24 [+0.13, +0.35] | +0.17 [+0.04, +0.31] | +0.08 [−0.09, +0.26] |
| previous play had a penalty, review, timeout, score or turnover | +1.09 [+0.85, +1.34] | +0.99 | +0.91 |
| the same gap was already there one snap earlier | +0.09 [−0.07, +0.24] | +0.18 [−0.03, +0.39] | +0.31 [+0.01, +0.60] |

- Gaps the model has held for more than one play mostly do not close. There is no drift at
  10 s, and the 30 s cell is small and borderline.
- After ordinary plays the drift is small and gone within about 30 s.
- The drift is concentrated after plays whose official result can arrive late (penalties,
  reviews, scores, turnovers). There our play-by-play "knows" the final ruling at a timestamp
  when the market may not yet have had it.

**Reading:**
- The price moving toward the model is the market finishing its adjustment to the last play,
  not the model seeing something the market misses.
- Capturing it requires knowing each play's official result within roughly 10–20 s. That is the
  same speed requirement as before: public broadcasts are 19–60 s behind.
- With R49 (the model adds nothing to the price out of sample) and R52's taker results, there
  is no model-based edge here.
- R52's simulated market-making gain should be read as the value of fast official play results.

## R54 — Kalshi's other NFL markets: tightly quoted where liquid, no consistent mispricing (D95 test 1)

`results/eval/thin_markets_calib.json` (`scripts/fetch_thin_markets.py`,
`scripts/thin_markets_calib.py`). Hourly quotes over the last 8 hours before close for a per-game
sample of liquid settled markets (≥ 2,000 contracts traded): 7,949 markets, 2025–2026.

**Liquidity (all settled markets):**
- spreads: 13,540 markets, 2.1bn contracts;
- totals: 10,511 markets, 1.1bn;
- anytime-touchdown props: 8,662 markets, 0.73bn;
- first-half winner: 684 markets, 64M.

**Quoted spread in the liquid sample:** median 1¢ in all four series; mean 1.6–4.2¢.

**Calibration by price level (game-clustered):**
- Of 21 series × price buckets, 18 show no significant difference between price and win rate.
- Taking liquidity is negative after fees in most buckets (typically −1 to −6¢).
- Three buckets have intervals that exclude zero, uncorrected for 21 comparisons:
  - touchdown props priced under 5¢ won 1.7% vs 2.8% priced (overpriced longshots; selling them
    nets +0.3¢ [−0.4, +0.9] after fees, not significant);
  - totals priced 95–100¢ won 98.9% vs 96.4% (buying nets +1.6¢ [+0.1, +2.5]);
  - first-half winner at 65–85¢ won 84% vs 72% (283 quotes).
- The 95–100¢ result has the opposite sign to the game-winner market's 95–98¢ bucket (R50), so it
  is treated as a lead, not a finding.

**Reading:** the liquid part of these markets is as tightly made as the game-winner market, and
price levels are calibrated within what this sample can resolve.

## R55 — Avellaneda–Stoikov market making and order-book imbalance on the tape (D98)

`results/eval/as_sim.json` (`scripts/as_sim.py`), `results/eval/mm_imbalance.json`
(`scripts/mm_imbalance.py`). Exact tape, 49 games. σ², A and k were estimated on the first 24
games (by date); every policy was scored on the last 25. Inventory cap 20 contracts, one
contract per quote, conservative fills, no fees.

**Estimated parameters:**
- σ² = 5.6e-5 per game second (sd 0.45 over a full game).
- Fill rate per second by distance from the mid: 0.5¢ → 0.0051; 1.5¢ → 0.0015; 2.5¢ → 0.0008.
- That gives k ≈ 69 per dollar, so the model's "2/k" spread term is about 2.9¢, wider than the
  market's 1¢.

| policy | fills/game | mean abs. inventory | 60 s markout per fill (¢) | profit/game, settled (¢) | sd of game profit (¢) |
|---|---|---|---|---|---|
| join the touch, between plays | 93 | 6.5 | −0.60 [−0.91, −0.29] | −35 [−236, +172] | 539 |
| AS around the mid, γ = 0.03 | 10 | 0.4 | −0.56 [−1.45, +0.25] | +4 [−27, +42] | 88 |
| AS around the mid, γ = 0.1 | 9 | 0.3 | −0.95 [−2.04, 0.00] | +4 [−19, +32] | 63 |
| AS around the mid, never pulling quotes, γ = 0.1 | 102 | 0.6 | −1.14 [−1.60, −0.70] | −93 [−154, −39] | 150 |
| join the touch, never pulling quotes | 557 | 11.9 | −0.69 [−0.81, −0.57] | −326 [−523, −108] | 542 |
| AS around nflfastR Vegas WP, γ = 0.1 | 27 | 2.7 | +1.14 [+0.03, +2.41] | +64 [−56, +184] | 318 |

- **Inventory control works as advertised.** AS cuts the spread of game profit by 5–9× vs joining
  the touch.
- **It does not create an edge.** Around the market mid, per-fill markouts stay negative and
  profit is zero within noise.
- **Never pulling quotes (the textbook setting) loses significantly.** The price moves in jumps
  at each play, not as a diffusion.
- **The only positive rows use nflfastR Vegas WP as the reference price.** That is the timing
  effect of R53, not the quoting model.

**Order-book imbalance** (I = bid size / (bid + ask size); 7,138 one-tick-spread windows):
- It predicts the next move, as in other large-tick markets. corr(I, pre-snap mid move) = +0.22;
  lowest quintile −0.29¢, highest +0.36¢.
- A late joiner cannot monetise it under our fill rule. Quoting only on the heavy side still has
  negative markouts (−0.55¢ at 10 s; −0.80¢ after the play), because we are filled only when the
  level in front of us is swept.

### R53 note — what nflfastR's Vegas WP is made of (source read 2026-12-01)

`nflverse/nflfastR`, `R/helper_add_ep_wp.R` (master).

**Inputs.** `wp_model_features` (lines 510–522) plus the spread:
- receive-2nd-half-kickoff, home, half and game seconds remaining, score differential, down,
  distance, yard line, both teams' timeouts;
- score differential ÷ exp(−4 × share of game elapsed);
- the closing spread, entering as `spread_time = posteam_spread × exp(−4 × elapsed share)`
  (lines 565–577).
- There is nothing else: no injuries, lineups, weather or live prices.

**How rows are valued:**
- Extra-point and kickoff rows are valued from hypothetical next states (PAT make probability;
  receiving team's 1st-and-10 at the typical start).
- Rows without a down (timeouts, administrative rows) take the *next* play's value
  (`nafill(..., type = "nocb")`, lines 1396–1398).
- The end-of-game row is set to the result (line 1454).

**In our 2026 data,** 29,951 rows are used as snaps:
- 4,071 have no down (1,841 kickoffs, 820 extra points, 1,329 timeout/administrative rows);
- 4 are exactly 0 or 1.

**Consequence.** The model holds no information the market lacks. In our simulations its value for
a snap is computed from the official state after the previous play (penalty decisions, review
outcomes, spot, clock), and we granted that 10 s after the play ended. That timing is the source
of R52's positive market-making rows (R53).

## R56 — Player ratings, submodels in the deep models, roster-based Elo start (D81–D83)

Kaggle run `nflwm-ps` (97.5 minutes, 2× T4). `results/eval/ladder_v2_s*_qbg{ply,pe,plc,sub*,plsub*}_*_cos_cv*.json`,
`results/eval/player_carry_fit.json`, `subfeatures_cv*.json`; table from `scripts/d86_select.py`.
- Four rolling folds, one seed per fold, D78 recipe.
- Δ is validation log loss vs the `_qbg` reference on the same fold. The reference runs came from
  Colab, these from Kaggle; a same-machine reference re-run (`nflwm-ref`) is in progress.

| added input | per-play network | GRU |
|---|---|---|
| strict pre-snap submodels (D82) | **−0.0032 ± 0.0009 (4/4)** | −0.0008 ± 0.0009 (3/4) |
| ball-carrier/receiver ratings, yards (D81) | −0.0003 ± 0.0021 (2/4) | −0.0009 ± 0.0032 (2/4) |
| the same ratings from EPA | +0.0008 ± 0.0023 (1/4) | −0.0006 ± 0.0031 (2/4) |
| roster-based Elo start (D83) | −0.0007 ± 0.0014 (2/4) | −0.0001 ± 0.0004 (2/4) |
| ratings + submodels | −0.0015 ± 0.0027 (2/4) | −0.0012 ± 0.0032 (3/4) |

- **Submodels help the per-play network in every fold.** It reaches 0.4635, level with the GRU
  (0.4633). For the GRU the gain is small.
- **Player ratings add nothing detectable,** with yards or with EPA.
  - Coverage: weekly ACT rosters were used for 13,356 of 14,904 team-games.
  - 3,034 player-weeks were removed by Out/Doubtful designations.
  - Roster status values: ACT 676,810; RES 84,293; DEV 73,803; CUT 50,120; INA 26,108.
- **Roster-based Elo start (D83) is not supported.** Direct log-loss fit on 2003–2019:
  a = 0.514, QB +7.6 Elo per SD, rushing +1.7, receiving +1.0.
  - Leave-one-season-out log loss: Elo only 0.62681; Elo + roster 0.62734 (worse); fixed ⅔ carry
    0.62736.
  - Margin-MSE version: ⅔ carry is best out of sample (187.05 vs 187.14 Elo only vs 187.37 with
    roster).
  - The roster terms do not help out of sample. This matches R34.
- **Next-season scores** exist for the non-submodel arms but have no reference yet. For the
  submodel arms they are invalid in this run (submodel features were not built for the following
  season). Both are fixed in `nflwm-ref`.

**Verdict so far (pending the same-machine reference):**
- Submodel features join the per-play recipe.
- Player ratings and the roster-based Elo start do not.

### R43 addendum — goal-line counterfactuals by pass propensity (D84, pre-registered)

`results/analysis/cf_strata.json` (`scripts/cf_strata.py`). P(pass) comes from the strict
pre-snap submodel's main fold (trained 1999–2022). Of the 1,099 goal-line snaps, 666 fall in the
mixed band 0.25–0.75, 243 in 0.35–0.65, 415 are run-heavy and 18 pass-heavy.

Run − pass ΔWP in the mixed band (points):
- GRU: +0.10 [−0.39, +0.57], +0.52 [+0.41, +0.62], +0.35 [+0.23, +0.47];
- per-play network: +0.45 [+0.26, +0.66], +0.55 [+0.36, +0.74], −0.09 [−0.47, +0.29];
- JEPA: −0.57 [−2.05, +0.94], +0.14 [−0.11, +0.40], −0.47 [−1.22, +0.29].

In the narrower band every model is within ±0.6 points. Restricting to snaps where both calls are
realistic does not change the conclusion: the difference is under one point, and its sign is not
consistent across models.

## R57 — Flip/Vegas study (D80) on all four folds; recency and rule eras (D87)

**Source:** Kaggle `nflwm-era` (164 min, CHAIN_DONE), `results/eval/ladder_*_cos_d80*`, `*_hl*`, `*_tw*`, `*_era*`,
`results/eval/d86_table.json` (`scripts/d86_select.py`). Fold 2022 was also run on Colab; the two agree to about
0.0001 (e.g. both-views per-play 0.5231 vs 0.5230). The Kaggle files are kept because they carry next-season scores;
the Colab copies are set aside.

Δ = validation log loss vs the no-market flip reference (`..._cos_d80`), mean over 2020–2023, folds won.
Next-season Δ currently rests on a single season (fold 2022 → 2023): read it as a check, not a verdict.

| ingredient | per-play | GRU | transformer |
|---|---|---|---|
| closing Vegas line (flip) | −0.0115, 4/4 | −0.0106, 4/4 | −0.0103, 4/4 |
| no flip (no market) | +0.0006, 3/4 | +0.0035, 1/4 | +0.0071, 0/4 |
| consistency loss λ=1 (no market) | +0.0022, 1/4 | +0.0024, 1/4 (next +0.021) | +0.0045, 1/4 |
| both views each step, TTA score | −0.0040, 4/4 | −0.0033, 4/4 (next +0.006) | +0.0021, 0/4 |
| flip flag as input | −0.0003, 2/4 | −0.0002, 3/4 | +0.0006, 1/4 |

D87 (vs `_cos`, no market): no recency or era variant helps. GRU: half-life 10 y +0.0009 (1/4), half-life 5 y +0.0011
(1/4), last 15 y +0.0017 (1/4), last 10 y +0.0043 (0/4), rule-era flags +0.0009 (1/4). Per-play: all within ±0.001.

**Reading.**
- The closing line is worth about 0.010–0.012 in every architecture and every fold (with-line track).
- Flip augmentation helps the sequence models and is neutral for the per-play network: keep it.
- The consistency loss is rejected in both tracks; exact symmetry comes from averaging the two orientations at
  prediction time instead.
- Both-views training improves the flip-averaged score of the per-play network and GRU, but the GRU's next-season
  score is worse; not adopted until the `nflwm-ref` next-season scores arrive.
- More seasons beat fresher seasons (consistent with R44); no recency weighting or rule-era input enters the recipe.
