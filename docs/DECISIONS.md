# Decision log

Each entry gives the decision, the alternatives considered, and why. Newest last.

## Data and infrastructure

**D1. Process the Kalshi tape on Azure, not locally.** Alternatives: download (~230 GB
of football order books) or Colab (cross-cloud egress ~$20, slow). Chosen: a temporary
VM next to the storage, writing an NFL-only extract back to `tape/nfl/`. Why: the user
wants minimal local disk use, there's no egress cost, and it's fast.

**D2. VM in northcentralus (8 cores) instead of centralus.** centralus was over its
10-vCPU quota (38 used by the teammate's VMs). The user picked the quota-compatible
option over requesting an increase or sharing the busy analysis VM. Cost: ~$5–7
including cross-region reads.

**D3. Filter by series name, split by category, keep lines byte-identical.** Why:
- The `regime=football` folders contain every sport.
- The teammate found that filtering by ticker list silently dropped markets, so we
  filter by series.
- Byte-identical lines keep the extract re-parseable with the original schema.
- Category folders (moneyline, spread, props, ...) make the WP work cheap and allow a
  per-market-type analysis.
- One merged file per hour avoids ~$6 of per-file write fees.

**D4. Switch the filter's JSON parser to orjson mid-run.** The job was CPU-bound
(~50% of lines mention NFL). The job is resumable via per-hour manifests, so the
restart was safe.

**D5. Polymarket dropped as a venue.** The captured sports tape has 0 NFL tokens. Not a
choice, a data limitation. Tapes are kept separate in any case.

**D6. nflverse in Google Drive, loaded per season.** Loading all 28 seasons × 372
columns at once runs out of memory on a standard Colab runtime, so everything (fetch,
profile, features) works one season at a time.

## Modeling protocol

**D7. Splits: train 1999–2022, val 2023, test 2024–25 (WP). The Kalshi 2026 window is
split weeks 2–3 (tune) / weeks 4–5 (test).** Alternatives: random play/game splits
(leak team-season strength and rule eras) or rolling-origin CV (more compute). Time
splits match deployment and the rule-change non-stationarity.

**D8. Ties dropped from WP training and eval.** About 0.2% of games. The label is
undefined, and treating them as 0.5 would distort log loss.

**D9. nflfastR WP is a reference, not a competitor.** It was fit on all seasons,
including our test seasons, so it has an in-sample advantage. It is reported with a
"(ref, in-sample)" tag.

**D10. Game-level block bootstrap for all CIs.** Plays within a game share the
outcome label, so play-level CIs would be far too narrow.

**D11. Baseline tuning budget.** LR: 4 values of C. LightGBM: a 4-config grid with
early stopping on val. This is small but proportionate. The point is a strong,
honestly-tuned bar, not a leaderboard.

## JEPA design

**D12. Token t = pre-snap state of play t + the observed outcome of play t−1.** The
outcome of play t is never in token t. The play-t action is stored separately and only
used by the action-conditioned predictor (ablation), never by the encoder. Why: this
makes every latent z_t a legitimate pre-snap belief state, so a WP probe on z_t is
leak-free.

**D13. Player vocabulary from train seasons only, with min 20 touches.** Players unseen
in training map to `<unk>`. That is a deliberate cold start for 2024+ rookies, so the
test reflects deployment.

**D14. Four anti-collapse variants trained identically:** EMA+stop-grad, VICReg, SIGReg
(LeJEPA/LeWorldModel, end-to-end), and none (control). Same encoder, predictor, data,
optimizer and epochs; only the regularizer and target path differ. Three seeds each.
Why: the methods half of the talk is about which of these work, so everything else is
held fixed.

**D15. Multi-horizon targets k ∈ {1, 2, 4, 8, 16, 32} plays.** A single k=1 target
mostly rewards copying the current state (the next state is nearly identical).
Longer horizons force the latent to encode where the game is going, which is what WP
needs. A single-k run is an ablation.

**D16. Representation metrics on val every 5 epochs:**
- RankMe (effective rank), per-dimension std, dead dims, top singular value share,
  and the SIGReg normality statistic (computed for all variants, not just SIGReg).
- Linear probes for WP, score, clock, possession, field position, down and distance.
- R² for next-play yards, a detail that is unpredictable from the pre-snap state.
  High R² there would be a red flag for leakage.

## Scope

**D17. No slide deck** (user's choice). Cut order if time runs short: rollout
consistency → trading backtest → player value. The collapse ablations, the WP
comparison and the Lynch case study are kept.

## Engineering issues found in smoke tests (2026-11-30)

**D18. The WP probe is fit on tokens from all 6,404 training games, not a subset.** The
smoke test (300 games) gave a probe val log loss of 0.78, worse than a coin flip. The
win label is constant within a game, and z carries team/player identity, so with few
games a linear probe memorizes game identity. Sampling 300k tokens across all train
games, with weight decay chosen on val, removes that failure.

**D19. Embedding init std 0.02 (GPT-style) instead of PyTorch's N(0,1).** About 10
summed N(0,1) embeddings per token (players, teams, play-type categories, position)
swamped the linear projection of the 16 numeric state features. At init, linear probes
recovered score diff with R² ≈ 0.03. Small init keeps the state signal visible from
step 0. It is the same for every variant, so the ablation stays fair.

**D20. The GPU session builds its own copy of the data instead of using Drive.**
Mounting Drive on a new Colab VM needs an interactive browser approval, and the user
is away. The GPU VM re-fetches nflverse and rebuilds the sequences with identical code
and a train-only vocabulary (deterministic). Small result JSONs are copied back. This
adds ~5 min; nothing about the data changes.

**D21. T4 instead of L4.** Two L4 allocation attempts timed out. T4 has no native bf16,
so the runs are fp32. Mixed precision is enabled automatically only on GPUs with native
bf16. The model is small (~5M params), so fp32 on T4 is fast enough.

**D22. Parallel runs on one GPU.** The models are small, so 3 runs share the T4 via a
detached `xargs -P` queue (`scripts/sweep.py`). That is ~3× throughput, and runs don't
depend on the CLI connection staying open.

## Ablation A: anti-collapse methods

**D23. Phase A1 picks each method's strength on val (seed 0); phase A2 then runs 3
seeds at the chosen strength.**
- Grids: VICReg λ ∈ {0.1, 1, 10}, SIGReg λ ∈ {0.1, 1, 10}, EMA momentum ∈ {0.99,
  0.996}, plus `none`.
- 30 epochs, d=256, 4 layers (5.4M params), batch 64 games, AdamW 3e-4 one-cycle.
  Identical across methods.
- **Selection criterion (pre-declared): final-epoch val WP-probe log loss.** Ties within
  0.002 are broken by higher RankMe. The talk is about representations that are useful
  downstream, so a downstream metric selects. RankMe and the other collapse metrics
  are reported for every config, not used to select.
- Why tune per method: a single shared λ would favor whichever method's default scale
  happens to fit.

Timing (T4, fp32): 20 s/epoch for one run alone. After a single epoch, SIGReg λ=1
already reached WP-probe val log loss 0.464 (raw-feature LR: 0.4565, LightGBM 0.454).
Linear probes: score diff R² 0.987, clock 0.97. Next-play yards R² 0.044.

**D24. Sweeps run in blocking mode, and results are copied off the VM as they
finish** (after losing attempt 2 to Colab reclaiming an idle-looking GPU VM). Colab VM
disks are ephemeral and Drive can't be mounted unattended on new sessions, so the repo
(JSON results) and Drive (checkpoints, via the Drive-mounted CPU session) are the
durable stores.

**D25. Data building runs in a subprocess, never in the notebook kernel.** The in-kernel
fetch/build left ~7 GB resident in the kernel. With three training runs sharing the
VM's 12.7 GB RAM, the kernel was OOM-killed, taking the keep-alive waiter with it (the
training processes survived). The `setsid` keep-alive bug (D24 follow-up) is also
fixed: `setsid` forks when its caller already leads a session, so `poll()` returned at
once.

**D26. Checkpoints are stored in Azure (`tape/nfl-research/ckpt/`), not Drive.** The
Drive-mounted CPU session timed out from idleness, and remounting needs an interactive
browser approval. The storage account is already used for `tape/nfl/`, is durable and
costs cents. JSON results also go into the repo (`results/jepa/`). Local disk is only
used for transit.

**D27. Raw val prediction loss is not compared across methods.** The `none` control
reached val prediction loss ≈ 0.0000 *because* it collapsed (per-dim std 0.010):
collapsed targets are trivially predictable. Each method's latent has a different
scale (VICReg std ≈ 1, EMA ≈ 0.05), so the analysis reports scale-normalized
prediction error (MSE / target variance) and downstream probes instead.

**D28. The Kalshi summary job was rewritten for speed and run detached.** The first
attempt hit Azure run-command's 90-minute limit at 4,200 / 13,524 files (pure-Python
JSON, plus 20k-element spread samples pickled between processes). Fix: orjson,
2k-sample caps per file, launched with nohup.

**D29. Phase A2 and B, pre-registered before the A1 SIGReg results are final.**
- **A2 (seeds):** for each method, the A1 winner (D23 rule) gets seeds 1 and 2, so 3
  seeds per method. A **random-init control** (`--epochs 0`, identical architecture,
  untrained) shows what a linear probe gets from architecture alone.
- **B (context/horizon/action), on the overall A1 winner only:** (i) `--no_players`
  (player identity removed), (ii) `--horizons 1` (next play only), (iii) `--action`
  (action-conditioned predictor, needed for the counterfactuals). Seed 0 only, because
  of budget. Reported as single-seed results, with the A2 seed spread as the noise
  reference.
- **Test evaluation** (`scripts/eval_wp.py SPLIT=test`) runs once, after A2, on the
  per-method A1 winners. It compares the WP probe, LightGBM, and LightGBM + z PCs on
  identical plays with game-bootstrap CIs.

**D30. Additions to the pre-registered A2/B queue.** (1) A SIGReg λ=1 `--action` run
next to the EMA one. Counterfactual quality may depend on the regularizer, and SIGReg
was tied for best. It is labeled exploratory; the EMA action model is primary per D29.
(2) The waiter `pgrep` matched its own shell (`[p]ython3` fix), so it never exited.

**D31. Azure teardown (2026-11-30 ~12:20 UTC).** Deleted the `nfl-filter` VM, OS disk,
NIC, public IP, NSG and VNet, plus the VM identity's Storage Blob Data Contributor role
on `kalshiobfdfaed53`. Verified: no `nfl-filter*` resources remain, and the principal
has 0 role assignments. Kept: `tape/nfl/` (extract, manifests, summary, logs) and
`tape/nfl-research/ckpt/`. The teammate's resources were not touched. Their ongoing
costs (notably the running 32-core `kalshi-analysis` VM) were reported to the user.
Approximate total Azure cost of this work: VM ~6 h × ~$0.35/h + cross-region reads
(~230 GB × ~$0.02) + transactions ≈ $7–8.

**D32. Kalshi game set:** 49 in-window games (weeks 2–4 complete + week 5 TNF). The
tuning/test split stays as D7: weeks 2–3 (32 games) / weeks 4–5 (17 games).

**D33. Test results are reported as run, including negatives.** LightGBM on hand
features beats every JEPA probe. Hybrid gains are ≈ 0. The Lynch counterfactual
flips sign between two equally valid models. Nothing was re-tuned after seeing test
numbers. The counterfactual analysis is reported as an identifiability failure
rather than as a recommendation.

**D34. Not done (time):** 4th-down policy, player value, rollout consistency, and
the Kalshi backtest. The cut order (D17) was followed. The counterfactual
instability (R8) argues for a stochastic predictor and multi-seed agreement before
running the 4th-down analysis, so doing it now would not have been principled anyway.

**D35. Post-hoc check C1: nonlinear readout (pre-registered before running).** Question:
is the gap to LightGBM (R7) about the representation or the readout? Method: the same
MLP (2×256, GELU, dropout 0.1, AdamW, early stopping on val log loss, max 20 epochs)
trained on (a) the raw 19 pre-snap features and (b) z for each frozen checkpoint
(random init; none s0; EMA, SIGReg, VICReg s0–2). Trained on a 1M-token train sample,
stopped on val, test reported once. Primary comparison: MLP(z) − MLP(features),
paired game bootstrap on test. This is labeled post-hoc: it was motivated by R7, so
it is exploratory, not confirmatory.

**D36. Stopping point (2026-11-30, ~16:30 UTC).** The GPU session is stopped. Total
compute: Colab ≈ 9–10 of 100 units; Azure ≈ $7–8. C1 is reported as inconclusive
(R9). The next principled steps, not started: (1) game-grouped nonlinear readout;
(2) stochastic predictor + multi-seed agreement before any counterfactual or 4th-down
claims; (3) Kalshi backtest on weeks 4–5 using the plain-features MLP as the
strongest WP model.

**D37. Post-hoc check C2: regularized nonlinear readout (pre-registered).** Fixes C1's
confound. For each input (raw features; z of random init, none s0, EMA s0, SIGReg s0,
VICReg s0), the MLP config is selected on val from the same 8-point grid: hidden ∈
{64, 256} × dropout ∈ {0.1, 0.5} × weight decay ∈ {1e-4, 1e-2}. The identical grid is used for every input, so the tuning budget is equal. Early stopping is on val. Test is reported once for the
val-selected config. Seed 0 only (budget), so this is exploratory.

**D38. C2 closes the readout question** (R10). The GPU session is stopped. I'm stopping
autonomous ablation here: the remaining principled steps (rolling retrain or the
identity-drift test, a stochastic predictor for counterfactuals, the Kalshi backtest)
are new research directions, not ablations of the current setup, and they deserve the
user's prioritization.

## Round 2 (2026-11-30, user-requested: identity drift, stochastic predictor, Kalshi backtest)

**D39. Pre-registered round-2 experiments.**
- **S1 Identity drift.** (a) JEPA without team embeddings and without player
  embeddings (`--no_players --no_teams`), EMA m=0.996 and SIGReg λ=1, seed 0. (b) A
  recency retrain: the same configs trained on 2013–2022 only. Readouts: linear probe
  and the D37 grid MLP. Metric: the val–test gap and test Δ vs the features MLP. The
  identity hypothesis predicts that removing identity shrinks the val→test gap.
- **S2 Stochastic predictor.** A mixture-of-Gaussians predictor (K=8, diagonal) in
  latent space, trained by NLL against EMA targets, 3 seeds. A counterfactual (Lynch;
  run vs pass at goal-to-go ≤ 2 in val/test seasons) is reported only if all 3 seeds
  agree in sign and their 95% intervals overlap. WP of a counterfactual = mean over 64
  samples of probe(sample), not probe(mean).
- **S3 Kalshi backtest.** WP model = the features MLP (D37 config), refit on
  1999–2025 (2026 is never used for fitting). Market = Kalshi KXNFLGAME home-team
  yes bid/ask from `ticker` messages. Signal at each play: model − mid. Trade
  1 contract at the executable ask/bid at time_of_day + latency L, held to settlement,
  paying the taker fee 7·p(1−p)¢ rounded up. Entry threshold and L ∈ {5, 15, 30 s}
  are tuned on weeks 2–3 (32 games), tested once on weeks 4–5 (17 games).
  Also reported: log loss of model vs market mid on in-game states.
- **S0 Control: end-to-end supervised transformer.** The same encoder architecture,
  trained directly on the win label from scratch, with game-level batching, dropout
  0.3, early stopping on val, 3 seeds. This answers "would a transformer over
  play-by-play win if trained for WP directly?"

**D40. Labels and the Vegas dependency (user question).** All WP models train on the
*realized outcome* (`label = result > 0`), never on another model's WP. nflfastR
`wp`/`vegas_wp`/`ep`/`epa`/`xpass` are on the enforced forbidden-input list and are used
only as references. The one external forecast we consume is the pregame closing
spread/total, which is an input known at kickoff. Added ablation **S3b**: the features
MLP without `spread_line`, `total_line`, `spread_x_time_frac` (same D37 config, same
splits), reported for both the WP test and the Kalshi backtest. It quantifies how
much skill is inherited from the betting market.

**D41. Vegas inputs removed for trading (user request).** For the Kalshi analysis, the
primary WP model is no-Vegas (no spread_line, total_line, spread_x_time_frac). Trading
against the market using the market's pregame line is partly circular. With-Vegas is
kept as a reference. Sequence models get a `--no_vegas` flag (zeroes the spread/total
state inputs) for retrains.

**D42. S4 pre-registered: margin-distribution head vs binary label.** The same features
MLP, with heads for (a) binary win (BCE, current) and (b) a categorical distribution
over final home margin (bins −40…+40, clipped), giving P(win) = P(margin > 0). Ties
are excluded from evaluation as before. Also (c) multi-task a + b. Judged on test WP
log loss (2024–25), paired game bootstrap; hyperparameters/early stopping on val.
Motivation: more information per game (~6.4k independent labels). Plain MSE on margin
is rejected a priori because it targets the mean, not P(margin > 0).

**D43. NFL only (user decision).** No college-football pretraining. The Kalshi
"offseason" category = `KXNFLDRAFT*` (draft markets) + `KXNEXTTEAMNFL` (player's next
team). It is relabeled "draft & player moves" in reports.

**D44. SIGReg audit (user question) and a reference-faithful re-run.** Audit of
`nflwm/model.py::sigreg`:
- The statistic is correct. NumPy check, N=4096, D=256: N(0,I) 0.54; mean +0.5 241;
  ×0.1 792; ×3 1047; constant 970; LayerNorm'd Gaussian rows 0.57.
- **Limitation:** rank-15 data scores only 36. 1-D projection tests are weak against
  dimensional collapse when marginal variances stay ≈ 1. This explains SIGReg λ=0.1
  (RankMe 15) in R3.
- **Deviations from LeJEPA's reference:** (1) t ∈ [0,3] vs [−5,5]: a factor of 2 by
  symmetry, plus negligible tails; (2) **loss scale**: ours is pred + 10λ·mean-EP,
  theirs is (1−λ)·pred + λ·N·EP with λ≈0.05. Our selected λ=1 is ≈ 20× weaker than
  their default, so rounds 1–2 SIGReg results are "SIGReg at our λ grid", not
  "LeJEPA default"; (3) applied after the encoder LayerNorm (compatible per check);
  (4) 4,096 correlated tokens per step.
- **Follow-up (queued after round 2):** `--sigreg_ref` uses the exact reference form,
  λ ∈ {0.02, 0.05, 0.1}, seed 0, same protocol, val selection, test once.

**D45. Process upgrades adopted from the teammate's Microstructure JEPA study.**
- **A. Fundamentals before models (Kalshi):**
  - (i) Impulse response of the moneyline mid (home-team yes) around scoring plays:
    Δmid from t−5 s to t+k s for k ∈ {−60, −30, −10, 0, 5, 10, 20, 30, 60, 120, 300} s,
    signed by scoring team. Negative k is a placebo (it should be flat if the clocks
    align).
  - (ii) Market calibration curve and log loss of the mid on in-game states.
  - (iii) The cost wall: fee 7p(1−p) + half-spread vs the distribution of
    |model − mid|.
- **B. Clock validation:** estimate the nflverse `time_of_day` ↔ Kalshi offset as the
  lag maximizing |Δmid| around touchdowns. The backtest's latency grid is valid only
  if the median offset is within ±10 s; otherwise the misalignment is reported and
  the grid is shifted by it.
- **C. Three bars:** every representation result is shown against handcrafted,
  random-init and supervised-transformer (S0) baselines.
- **D. Written predictions.** S1 (identity drift):
  - *Confirmed if* removing team/player embeddings OR training on 2013–2022
    shrinks the val→test gap of the grid-MLP readout (SIGReg: val 0.4530 → test
    0.4656) by ≥ 50% without worsening test.
  - *Refuted if* the gap is unchanged (±25%).
  - S0: *transformer beats features MLP* only if the test CI excludes 0 in its
    favor.
- **E. Execution realism:** cap the per-signal size at the displayed size at the touch;
  report per-week PnL and game-clustered standard errors; report results with and
  without fees.

**D46. Deep play-transformer program (user priority).**
- **S0b:** S0 with `--no_players --no_teams`, 3 seeds. Motivated by the interim S1
  signal (val, single seed, mid-training): JEPA without identity embeddings reaches
  0.4590 vs 0.4629 with them; the 2013–2022 recency retrain is worse (0.4675).
- **S5, play transformer v2 (pre-registered):** end-to-end causal transformer over
  play tokens with
  (1) no identity embeddings;
  (2) multi-task heads: win BCE (primary) + final-margin categorical (S4 bins) +
      next-play outcome (yards bin, turnover, score type), with loss weights
      1 / 0.5 / 0.25;
  (3) home/away flip augmentation (negate home-perspective quantities, swap
      timeouts, label → 1 − label) with p = 0.5;
  (4) init from scratch vs from the best JEPA encoder (fine-tune all);
  (5) with and without Vegas inputs.
  3 seeds per arm. Arm selection on val; test once vs the features MLP (paired
  game bootstrap). Prediction: beats the features MLP only if the CI excludes 0 in
  its favor; otherwise "simple wins" stands.

**D47. S1 interpretation table, fingerprint probe, roster-feature rules (user-supplied
framework, adopted before S1 test results).**
- **Interpretation of S1** (val→test gap closes? no-IDs × recency):
  - Yes/Yes → explicit roster drift → stationary active-roster capability features.
  - No/Yes → regime shift or implicit fingerprinting → rolling retrains and era
    normalisation before depth charts.
  - Yes/No → long-horizon ID lookup → keep IDs stripped; add roster features only
    if absolute val loss drops materially.
  - No/No → split noise or readout bottleneck → `--sigreg_ref`, the end-to-end
    transformer, residual targets.
  Interim (val only, unfinished): no-IDs 0.4590 vs 0.4629 (helps); recency 0.4675
  (hurts) → provisionally Yes/No.
- **Fingerprint probe:** a linear 32-way probe z → offense team, fit on a random half
  of the 2023 games and scored on the other half. Encoders: with IDs, no IDs,
  recency. Controls: the same probe on the raw state, with and without the
  spread/total. Implicit fingerprinting is confirmed if the no-ID z beats the
  raw-state control by ≥ 2× in accuracy.
- **Roster-feature rules** (if built):
  - No player IDs. Use stationary trailing capability vectors per unit (QB, receivers,
    OL, defense). Model-derived stats (EPA, CPOE) are allowed only as prior-week
    lagged aggregates.
  - Snap info only as prior-week rolling shares, plus within-game counts from
    play-by-play up to t−1.
  - Pregame depth charts serve the representation; trading claims must come from
    in-game attrition and load.
  - Trading-model inputs are restricted to what a live public play-by-play feed shows
    before the next snap. Participation/FTN stay research-only.
- **Residual target candidate for S5:** win outcome relative to the pregame
  spread-implied WP (available 1999+). Kalshi-mid residuals are not trainable
  (49 games).

**D48. S6 clock-state ablation (user request; pre-registered).**
- **Feature:** `clock_stopped` (causal proxy from the preceding pbp row in the same game).
  It is 1 if that row was a timeout, incomplete pass, spike, score, accepted penalty,
  or possession change, or a new quarter started, or the two-minute warning was
  crossed, or the play went out of bounds inside the last 2:00 of the 1st half / last
  5:00 of the 4th. Plus `clock_stopped_late` = clock_stopped × (half_seconds_remaining ≤ 300).
- **Proxy validation (must pass before results count):** median game-clock seconds
  elapsed between consecutive snaps must separate clearly (running ≫ stopped) on 2023.
- **Test:** features MLP (D37 config, same subsample and seed) with vs without the two
  features. Train 1999–2022, early stop 2023, test 2024–25 once, paired game
  bootstrap.
  - *Primary:* overall Δ log loss (expected < MDE ≈ 0.008).
  - *Secondary:* Q4/OT states with |score diff| ≤ 8.

**D49. Static identity embeddings were a design error; replaced by as-of-kickoff
state (user critique, adopted).** `nn.Embedding` rows per team abbreviation / player ID
are learned once over 1999–2022, so they encode a franchise's or player's long-run
average, not current strength. Replacement, **S7 (pre-registered)**:
- **Team state** before game g, from games strictly before g's date:
  - Elo: K=20, margin multiplier, home field 48 Elo points, ⅓ regression to 1500 between seasons.
  - Exponentially weighted (half-life 6 games, ⅓ shrink to league mean at each new season)
    offense and defense rates: yards/play, success rate (own definition: ≥40% of ydstogo on 1st, ≥60% on 2nd,
    100% on 3rd/4th), points/drive, turnover rate, sack rate, explosive-play rate (≥20
    yds), pass rate.
- **QB state:** the same EWM rates per passer (yards/dropback, success, sack, INT rates),
  shrunk toward the position mean by prior attempts (k=150). Active QB in-game = the
  passer on the offense's most recent pass in this game (causal), else the team's
  previous-game starter.
- **No nflfastR model outputs**, even lagged (EP/EPA/CPOE may be fit on test seasons).
- **Tests (test 2024–25 once, paired game bootstrap):**
  - *Primary:* no-Vegas MLP + state vs no-Vegas MLP. Prediction: recovers a significant
    part of the 0.036 Vegas gap.
  - *Secondary:* with-Vegas MLP + state vs with-Vegas MLP (expected ≈ 0), and the
    transformer with state vectors replacing ID embeddings (after round 3).

**D50. Interpretability ("does the JEPA understand football?") — exploratory,
descriptive, 2023.** Encoders: EMA m=0.996 s0, EMA no-IDs s0, untrained (control).
Probes fit on 2016–2022 tokens, read on 2023.
(1) Field-value sweep: move the ball in the current token of real 1st-and-10 snaps
(Q1–Q3, |diff| ≤ 7), read the probe WP; compare to the empirical win rate by yard line.
(2) Drive-outcome probe (TD/FG/none, labels from fixed_drive_result) as a yard line ×
down grid vs empirical frequencies.
(3) Play-call anticipation: probe z_t → play t is a pass (the call is not in token t), vs a
raw-state probe and actual rates by down × distance.
(4) |corr| of the top-8 PCs with football variables.
Interpretation limits: the field sweep edits one token while history stays fixed
(off-distribution); a linear probe shows decodability, not causal use.

**D51. S8 (proposed, not started): richer play-call tokens.** Previous-play formation,
personnel, shotgun/no-huddle, play action, motion, RPO, screen, blitzers (2016+/2022+, with an
availability flag) in tokens and in the action predictor. Research-only (absent in 2026).

**D52. S7 Elo join bug, found and fixed before any result was used.** nflverse
play-by-play uses *current* team codes for every season (LA, LAC, LV). nflverse schedules
use *historical* ones (STL through 2015, SD through 2016, OAK through 2019). Elo computed
from schedules therefore failed to join for those teams' games in 1999–2019 (~7% of
training rows got mean-filled Elo; val/test were unaffected). Fix: Elo is computed from
play-by-play's own game results, so codes are consistent by construction, and the run
aborts if Elo coverage < 99.9% on any split. The first S7 run was stopped and is
discarded; no S7 numbers from it were reported.

**D53. Differentiable Elo (proposed; gated on S7).** Elo updates are differentiable
(sigmoid expectation, linear update, log margin multiplier), so K, HFA, season
regression and scale can be learned by unrolling ratings through games in date order
(week-batched, ~550 steps; truncated BPTT at season boundaries; gradient clipping).
Causality is preserved: ratings use prior games only. Parameters are fit on train
seasons; val/test ratings are run forward on realized results. Plan, judged on val:
(1) fit the 4 constants to pregame log loss on train; (2) Elo as a WP-MLP input,
trained jointly; (3) an "Elo-RNN" with a vector team state and a learned update rule.
Proceed only if S7 shows Elo carries signal in the no-Vegas model.

**D54. Next JEPA ablations (pre-registered, queued after rounds 3–4).** All use the
no-identity encoder, D23 protocol, choices on 2023, test once, paired game bootstrap.
- **A1:** no-ID EMA and SIGReg, seeds 1–2 (confirm R16 across 3 seeds). *Claim allowed:*
  "tied with hand features" only if the 3-seed mean grid-MLP test Δ CI includes 0.
- **A2:** no-ID + as-of-kickoff state tokens (S7 team/QB state replacing IDs), 3 seeds.
- **A3:** no-ID + no-Vegas tokens, 3 seeds; reference = no-Vegas MLP (0.4835).
- **A4:** dynamic-only JEPA targets (clock/score/static fields masked from the target
  latent), 2 seeds.
- **A5:** scale (8 layers × 512), no IDs, 2 seeds.
- **A6:** SIGReg reference form (D44), no IDs, λ ∈ {0.02, 0.05, 0.1}, seed 0.
- **A7:** stochastic counterfactuals (goal-line + Lynch) on no-ID action encoders,
  3 seeds.
Sourcing rule: every result is reported with checkpoint tag, script, results JSON and
RESULTS section. The site carries model cards (Models page).

**D55. S7b (pre-registered): compact, memorization-resistant state.** Home − away
*differences* only: Elo diff, off/def ypp, SR and ppd diffs, active-QB ypd/SR/sack/INT
diffs (~11 features). The MLP config is chosen on val from the D37 grid (not fixed), arms as
in S7. Primary: no-Vegas + compact state vs no-Vegas; claim requires val and test to agree
and the test CI to exclude 0.

**D56. Throughput (user question).** One GPU per account (a second T4 failed to
allocate), and the T4 is already saturated by 3 runs. Speedups adopted: (1) fp16 autocast +
GradScaler on GPUs without bf16 (≈2×); (2) screen-then-confirm: 10-epoch screens, only
finalists run 30 epochs with 3 seeds; (3) non-JEPA work on parallel CPU sessions.

**D57. fp16 on T4 with a fairness rule.** `train_jepa.py` now autocasts to fp16 with
GradScaler on GPUs without bf16. SIGReg, VICReg and the prediction loss are computed in
fp32. Replications of earlier fp32 runs (A1 seeds) use `NO_AMP=1` so precision isn't a
confound. fp16 is used for new 10-epoch screens; finalists are re-run under the same
precision as their comparators.

**D58. No market information until the end (user decision).** No Vegas spread/total
and no Kalshi prices in any model during development. Market information is added only
as a final stage and benchmark.
- **Primary baseline:** features MLP on `F.FEATURES_NOVEGAS` (16 non-market features +
  2 clock features): test 0.4835, val 0.4729 (R18 arm A). External reference: nflfastR
  spread-free WP (0.4841).
- **All earlier JEPA/transformer results** used spread/total inside tokens. They are
  reclassified as "with market info" and are no longer primary.
- **Implementation:** `PlayEncoder(no_vegas=True)` zeroes spread/total inside the encoder
  (non-persistent buffer). Every loader reads `no_vegas` from the checkpoint's saved
  args. `mlp_probe.py NO_MARKET=1` compares against the no-Vegas features MLP.
- **Re-based program (round 5):** no-ID + no-Vegas JEPA (EMA, SIGReg) × 3 seeds is the
  new base, plus its readouts. A1/A2/A4–A7 and S7b follow on that base. Round-4
  interpretability is re-run on the no-market encoder. Round 3's with-Vegas S5 arms are
  secondary; its no-Vegas arm is primary.

**D59. SOTA ladder (user request), no-market.** A running best model built by stacking
components onto S5 v2 (no IDs, multi-task, flip, `--no_vegas`):
(1) S5 v2 no-market → (2) + per-play clock state → (3) + per-play Elo and compact team/QB
state (home − away diffs; active QB switches in-game; strictly prior games; standardized on
train) → (4) + JEPA init from the round-5 no-market encoder → later: differentiable Elo
(D53), play-call enrichment (S8).
- **Rule:** a rung is kept only if the 3-seed mean val log loss improves on the previous rung
  (decided on 2023 only).
- **Test** (2024–25) is evaluated once, at the end, for the final stack and each rung, Holm-
  corrected, vs the no-market features MLP (0.4835) on identical plays.

**D60. Compute.** (1) Supervised transformer seeds run 3 in parallel on one GPU via the
generalized sweep runner (SCRIPT/ARGS_ENV); (2) CPU-only work on parallel CPU sessions;
(3) request an A100 for the ladder after round 3 (fallback T4).

**D61. Rung-3 state is current-state only (user requirement, confirmed against code).**
No fixed per-team/per-player vectors anywhere in the ladder (S5 v2 has
use_players=False, use_teams=False). Team/QB identifiers are used only as lookup keys
for *recent performance numbers*:
- Elo updated after every game (⅓ regression at season start).
- Team rates: EWM over games (half-life 6), ⅓ shrink at season start.
- QB rates: EWM over that QB's own games, shrunk to the league mean by sample size; the
  QB follows the player across teams and switches in-game.
All values are recorded before the game updates them. Standardization constants are
global (train seasons), not per entity.
Open option: a "no carryover" variant (hard reset to league mean each season) to measure
early-season reliance on last year. Not queued pending the user's call.

**D62. Offseason carryover ablation (user request), rung 3 variants, pre-registered.**
- **A (default):** team Elo/rates carry ⅔ into the new season; QB state follows the player
  with no reset.
- **B (`_resetteam`):** team Elo/rates reset to league average each season; QB still
  follows the player.
- **C (`_resetall`):** team and QB reset to league average each season.
- No market-based preseason estimates (win totals, futures) per D58.
- 3 seeds each, val-only; decided by 3-seed mean val log loss (2023). Also reported: val
  log loss on weeks 1–4 (where carryover should matter most) and weeks 5+.

**D63. Markets as win-probability models (user request), pre-registered.** Three sources,
never pooled, each labeled by provenance:
- **Kalshi bid/ask (tape):** exact best bid/ask from our captured feed. 49 games, 2026
  weeks 2–5. Mid at the last quote at or before the snap (age ≤ 120 s).
- **Kalshi candlesticks (approximate):** public `/historical/markets/{ticker}/candlesticks`
  1-minute bars. Mid = (yes_bid.close + yes_ask.close)/2 of the last bar that **ended
  at or before** the snap. Staleness ≤ 60 s by construction. Covers the 2025 season
  (incl. playoffs) and 2026 through ~week 13; preseason excluded.
- **Polymarket price history (approximate):** CLOB `prices-history` (fidelity 1 min) for
  the game's moneyline market (event slug `nfl-{away}-{home}-{date}`). Polymarket's price
  series, not a bid/ask quote. Last point ≤ snap, age ≤ 120 s.

**Approximation check:** on the 49 tape games, report mean |candle mid − tape mid|, and
the log-loss difference between candle and tape mids on identical plays.

**Evaluation:** home-win log loss / Brier / ECE, ties dropped, game-bootstrap CIs.
- (a) **2025 season** (part of our test set): Kalshi candles and Polymarket vs our models
  (no-market MLP = primary; with-market MLP) and nflfastR WP / Vegas WP, on identical
  plays where every source has a valid price.
- (b) **2026 weeks 2–5:** the same plus Kalshi tape bid/ask.
- Our models are the frozen D37/R10/R18 configs (trained 1999–2022, early stop 2023), not
  refit. Market rows are added to the win-probability page as a separate,
  source-labeled table; they are not merged into the 2024–25 table (different plays).

**D64. Temporal partition, stated explicitly (reviewer-style clarification).** Train
1999–2022; val 2023 (selection only); test 2024–25 (once per frozen config). **2026 is
never used to fit or select any model**; it is held out for market comparisons (Kalshi
tape wk 2–5, candlesticks/Polymarket to ~wk 13). 2026 Elo/state features are computed
causally (no parameters learned). Disclosed exception: the R14 Kalshi backtest refit its
MLPs on 1999–2024 with 2025 early stopping. Those models are separate from the WP-table
models, and the D63 market-accuracy tables use the frozen 1999–2022 models. Footer and
Data page updated.

**D65. Ladder training schedule fix, before any ladder decision.** Round 6/7 S5 v2 runs used
constant LR 3e-4 with early-stopping patience 3. Their val loss swings 0.47–0.50 between
epochs, and seed 2 stopped at epoch 4 in both rung 1 and the clock arm. Decision: re-run
every ladder arm with cosine LR decay over 30 epochs and patience 8, identically for all
arms, 3 seeds, val only (tags `*_cos`, `scripts/colab_round9.ps1`). Ladder decisions are
taken from the `_cos` runs. The round 6/7 numbers stay in R21 as the first pass; the
carryover conclusion is reported from both passes. No test data is touched.

**D66. Touchdown repricing at 1 s, checked for contamination from the next play.** Reviewer
question: could the +30 s value include the try's or kickoff's price move? Script:
`scripts/kalshi_reprice.py`. It finds each TD's next snap, skipping timeout rows (in 2026
pbp they carry stale timestamps ~50 s earlier, so 4% of consecutive plays look like they
went backwards in time). A TD contributes at lag L only if L < its gap to the next snap.
The site chart stops before the shortest gap.

**D67. Does attending to earlier plays matter? (history ablation).** Same inputs and
training as ladder rung 3A (no market, current state with carryover, multitask, flip, D65
schedule). Only the sequence encoder changes (`PlayEncoder(arch=...)`):
- window MLP on the last k+1 tokens, k ∈ {0, 1, 4, 16}; k = 0 sees this play only
- a 2-layer GRU
- the causal transformer (round 9's `_cos` rung 3A)

3 seeds each, val only. Before training, `scripts/check_causal.py` verifies that no encoder
reads future tokens and that the window MLP cannot see beyond its window.

Reading: if k = 0 ties the transformer, within-game history adds nothing to win
probability beyond the current state. (Queued as round 10, `scripts/colab_round10.ps1`.)

**D68. In-game injury state parsed from play text (replaces the 0/1 injury flag as the injury
signal).** `nflwm/injury.py`, `scripts/build_injury.py`, `results/eval/injury_parse.json`.
- **Parser:** handles every era's format. A player is out from the play after the injury
  until a logged return or his reappearance in later play text; "will not return" means out
  for the game. Positions come from weekly rosters.
- **Features per snap (home − away, from strictly earlier plays):** players out by group (QB,
  skill, OL, DL, LB, DB, total), plus QB changed (latest passer ≠ first passer; from passer
  ids, valid in all seasons).
- **Pre-registered rule:** text features are used only for seasons with parse rate ≥ 0.8
  (2005+). Earlier seasons are zeroed and get `inj_avail` = 0.
- **Excluded:** the "His return is Questionable/Probable" status. It appears in 30–48% of
  injuries in 2005–22 and ~0% from 2024, so a model would learn a signal that vanishes at test.
- **Ablation:** rung 3A ± injury state, 3 seeds, val (round 11).
- **Flip check on the built files:** max |2μ/σ| over difference features is 0.05 SD; the
  injury features are centred exactly.
- **Injury event tokens:** a possible later transformer-only ablation. The state version is
  primary because every model class can use it.

**D69. Explicit previous-play penalty and play-call extras.** The state change between tokens
already implies penalty yardage, but only implicitly. Models that see one play at a time
can't separate "15 yards by play" from "15 yards by penalty", and a nullified play loses its
content entirely.

Added per token t, all from play t−1 (no leakage), in `scripts/build_state_seq.py`
(`PLAYX=1`, tag `_px`):
- **Penalty:** home-signed accepted penalty yards (`d_pen_yds`; declined → 0, since nflverse
  still lists yards for declined penalties); which side was flagged (`d_pen_side`);
  nullified-play flag; declined flag; category (pre-snap, holding, pass interference,
  personal foul, other).
- **Play calling:** shotgun, no-huddle, QB dropback, scramble, air yards (/10, plus an
  availability flag).
- **Not included yet:** participation (2016–25, missing 2026) and FTN charting (2022+).

The `d_` features are centred at 0 so the flip negation is exact. Ablation: rung 3A ± extras,
3 seeds, val (round 12, after round 11).

**D70. Smaller models.** Only 6,404 independent win/loss outcomes support the ~3.2M-parameter
S5 v2 (1.09M plays, but one label per game). Two checks, validation only:
- **(a) Small MLP + state** (`scripts/mlp_state.py`). The same MLP and 8-config grid as the
  features baseline, on the no-market hand features, plus current team/QB state, plus
  injury (D68) or penalty/play-call extras (D69). Identical plays. The config is chosen on
  seed 0, then re-run with seeds 1 and 2.
- **(b) S5 v2 size sweep** on rung-3A inputs: width {64, 128, 256} × layers {1, 2, 4},
  3 seeds, same D65 schedule.

**Selection rule:** prefer the smallest model within 0.002 of the best 3-seed val mean.
Round 13, after round 12.

**D71. Three final candidates, pre-registered before any of their test numbers exist.** All are
no-market (D58) and selected on validation 2023 only (3-seed mean). Ties within 0.002 go to the
smaller or simpler model.

1. **Best simple model:** a per-play MLP, with no sequence. Inputs are the no-market hand
   features plus the best state variant from D70a (team/QB; ± injury D68; ± penalty/play-call
   D69).
2. **Best deep(ish) autoregressive model:** a causal sequence model over the game's plays.
   Pool: S5 v2 transformer at any size from D70b or round 9, the GRU or window-k≥1 models from
   D67, on rung-3A inputs ± whichever of D68/D69 helped.
3. **Best JEPA:** a frozen self-supervised encoder plus the tuned MLP readout. Pool: no-market
   EMA/SIGReg (rounds 6/8) and EMA + team/QB state (round 14, with a matched untrained
   control). Its readout selection is val-only (`VAL_ONLY=1`).

**Final test, run once on 2024–25:**
- Each candidate's prediction is the mean of its 3 seeds' probabilities. Per-seed log losses
  are also reported.
- Primary comparisons: each candidate vs the no-market hand-feature MLP, plus the 3 pairwise
  comparisons. Paired game bootstrap, Holm over these 6.
- Descriptive only: nflfastR WP (no market) and, on 2025 identical plays, the Kalshi and
  Polymarket mids.

**D72. Audit response: amendment to D71, recorded before any rolling-validation result exists.**

1. **Selection uses blocked rolling validation, not 2023 alone.** 285 games give a paired SE of
   ~0.003, so the ladder's −0.0039 is only ~1.4 SE, and S7's validation gain did not replicate.
   - Folds: VAL_SEASON ∈ {2020, 2021, 2022, 2023}; each trains on 1999..Y−1 (`nflwm/features.py`
     `CV_SUFFIX`); ≈1,100 validation games in total.
   - One seed per fold (fold index), so the 4 fits average over seasons and seeds together.
   - Rounds 10–14 on 2023 are now *screening only*. Shortlists from them go to the rolling folds:
     - Simple: per-play MLP + state (± D69 if round 12 helps).
     - Sequence: transformer 256×4, window k=0, k=1, GRU, and the two best round-13 sizes.
     - JEPA: no-market EMA; EMA + state; EMA + state with k ∈ {1, 2, 4}.
   - Selection: mean of the 4 folds. Ties within one pooled paired SE go to the simpler model.
   - Disclosed: feature standardisation constants and token vocabularies were fitted on
     1999–2022, which includes the 2020–22 folds (scale constants only; no labels).
2. **Prospective confirmation on 2026.** The same three frozen D71 models, with no refitting, are
   also scored on 2026 weeks 1–12 (~180 games). 2026 has never been used to fit or select
   anything (D64). 2024–25 stays the primary test but is disclosed as adaptively exposed.
3. **Active-QB trick plays fixed.** 0.2–0.4% of team-plays (24–43 games per season) had a
   WR/RB/P/K as the active QB after a trick pass. Passers rostered only at non-QB positions no
   longer update the active QB (`QB_GATE=1`, tag `_qbg`). Passers absent from rosters
   (1999–2001) are still allowed. This changes 0.47% of 2023 tokens. All D72 runs use `_qbg`.
   - Initialisation was already causal: before a team's first pass, the active QB is its
     previous game's primary passer (`nflwm/strength.py`).
4. **JEPA static-rating shortcut.** `train_jepa.py` now logs probe R² for static inputs (Elo,
   team, QB differences) next to the dynamic ones. Round 14 adds a short-horizon JEPA + state
   (k ∈ {1, 2, 4}).
5. **Checks completed:**
   - Market timing: scoring the Kalshi tape mid at the snap, 1 s, 5 s and 30 s before gives
     log loss 0.5457 / 0.5457 / 0.5456 / 0.5460 (49 games, 7,849 plays). The mid moves 0.02¢
     in the last second, so the market tie is not post-snap leakage. Rule: last observation
     (quote, or candle *end*) at or before the snap.
   - Injury text was parsed from all pbp rows, including the timeout/admin rows excluded only
     for the timestamp analysis.
   - nflfastR WP: the model files were first committed 2021-02-05 (nflverse/fastrmodels).
     Later commits (2022–2025) are labelled re-exports for xgboost compatibility, and no
     retraining commit was found. So 2024–26 are very likely out of sample (dated, not
     byte-verified).
   - The D62 reset rows (3B, 3C) are *retrained* models whose features were rebuilt with zero
     offseason carryover (CARRY=0, QB_RESET). They are not inference-time ablations.

**D73. Strictly pre-snap "submodel" features (stacking), recorded before any result.** Train
gradient-boosted submodels on football sub-tasks and feed their predictions to the small WP
model.

- **Inputs (strict: nothing about play t):**
  - The pre-snap situation from the possession team's view: down, distance, yard line,
    score difference, game and half clock, quarter, both teams' timeouts, goal-to-go, overtime,
    postseason, possession team is home.
  - The causal clock-stopped proxies (D48).
  - The *previous* token's outcome and call: type, yards, first down, turnover, TD, penalty,
    shotgun, no-huddle, dropback, possession change.
  - Team/QB strength (`_qbg`, D72), signed to the possession team.
  - **Excluded by assertion:** every play-t field (shotgun, no-huddle, dropback, pass/rush,
    air yards, run/pass location, personnel, formation), all market fields (spread, total,
    nflfastR wp/ep/xpass), and all FORBIDDEN_INPUTS.
- **Sub-tasks (labels are play-t or future outcomes):**
  1. Play t is a pass (run/pass plays).
  2. Yards gained on play t (scrimmage plays, clipped to [−20, 60]).
  3. The series earns a first down or TD (`series_success`).
  4. Drive result: TD / FG / punt / turnover (incl. downs, missed FG, safety) / end of half.
  Derived feature: expected drive points = 7·P(TD) + 3·P(FG).
- **No stacking leakage:**
  - Training-season features are out-of-fold: training seasons are split into 4 season
    blocks, and each block is predicted by submodels fit on the other three.
  - Validation and test features come from submodels fit on all training seasons.
  - Every D72 rolling fold rebuilds its submodels from seasons before its validation year only.
- **Small model:** the D70 grid-tuned MLP on no-market features + `_qbg` team/QB state, ± the
  submodel features (home-signed where they depend on possession).
- **Selection:** the mean over the 4 rolling folds (D72).
- **Diagnostics:** each submodel's held-out quality on the validation season. Pass probability
  is compared with nflfastR xpass as a benchmark; xpass stays forbidden as an input.

**D74. Offseason carryover alternatives, recorded before any result.** Only ⅔ vs reset was tested
(D62); ⅔ is an Elo convention, never tuned.
- **Variants:** fixed carry ∈ {½, ⅔, ¾, 1}, and **roster-based carry**:
  carry = a + b·continuity, clipped to [0.1, 1].
  - Continuity = the share of the team's previous-season scrimmage yards (passing + rushing +
    receiving; no EPA) produced by players on its week-1 roster (`strength.roster_continuity`).
  - a and b are fitted by least squares of point differential per game in season s on season
    s−1, scaled by continuity, on **2003–2019 only**, i.e. before every rolling-fold
    validation season (`fit_roster_carry`).
  - Fallback where continuity is unavailable (before 2003): the fitted fixed carry.
- QB state stays player-level and unchanged.
- Each variant is its own state file, all built in one CPU session with the QB gate (D72):
  `_qbg_c50`, `_qbg` (⅔), `_qbg_c75`, `_qbg_c100`, `_qbg_roster`.
- **Evaluation:** the D70 grid-tuned small MLP on the 4 rolling folds (D72), on identical plays.
  Selection is the mean over folds; ties within one pooled SE keep ⅔ (the incumbent). If another
  variant wins, it is re-run with the S5 v2 transformer on the same folds before it replaces ⅔
  anywhere.

**D75. Can a model that cannot memorise games use injury / play-call information?** The
transformer and the small MLP both got worse with them (R29, R30, R32), consistent with
game-level memorisation.
- **Test:** LightGBM win probability with min 2,000 plays per leaf (~12 games), so no rule can
  isolate one game, plus L2 = 10. Arms: base (no-market features + `_qbg`), +injury,
  +penalty/play-call, +both.
- Run on the 4 rolling folds (`scripts/wp_gbm.py`), with early stopping on each fold's validation
  season.
- **Reading:** if injury or play calls help here but not in the MLPs, the information is real and
  the earlier losses were memorisation; that would argue for feeding them only through
  constrained models or the D73 submodels.

**D76. Second audit: pool definitions and guardrails, recorded before any round-15 result.**
1. **Pool bug fixed.** `window k=0` sees no play history, so it is not a sequence model. It is a
   per-play network with S5 v2's recipe (multitask heads, flip augmentation, cosine LR,
   previous-play outcome fields in token t).
   - It moves to the **simple** pool, which now holds the per-play small MLP (± state,
     ± submodels) and the per-play multitask+flip network (k = 0).
   - The **sequence** pool keeps only models that consume history: window k = 1, GRU, and
     transformers.
   - Round 15 trains exactly the same models; only the pool labels change.
   - Reason: on 2023, k=0 (0.4643) beats the small MLP + state (0.4699) by 0.0056, more than any
     history effect (R27, R32). The transformer's edge over the MLP was the training recipe,
     not sequence modelling. D71 now separates recipe gains (simple MLP vs k=0) from history
     gains (k=0 vs sequence). D73's stacked MLP tests whether submodel supervision closes the
     same gap.
2. **D74 continuity is non-QB only.** Rushing + receiving yards; passing yards excluded. QB
   state already follows the player, and passing yards double-count the passer. Continuity
   applies to team ratings and Elo only. Changed before any D74 file was built.
3. **D75 sparsity log.** Non-zero training rows per injury and extras feature are logged, so
   "no signal" can be told apart from "too sparse to split with 2,000-play leaves".
4. **D73 guardrails checked in code.** Submodel blocks split whole seasons (`np.array_split`
   over sorted seasons), and no season or era indicator is an input.
5. **D71 training window is identical for all three candidates.** Each trains on 1999–2022,
   with early stopping and any readout or grid choice on 2023, 3 seeds (the Y=2023
   rolling-fold configuration). No refit on 1999–2023, so no candidate gets a one-season
   recency edge.
6. **Notes for the write-up:**
   - The 49-game tape slice scores higher than the 177-game candle sample (0.5457 vs 0.4669)
     because it is different games: weeks 2–5 were harder for every model, e.g. nflfastR 0.553
     on the same plays (R20). The timing check uses all timed plays with a fresh quote, which
     is a slightly different filter from R20's 0.5489.
   - nflfastR's xpass is built to be team-neutral: it is the baseline for Pass Rate Over
     Expected. Our pre-snap submodel beats it mainly by adding causal team/QB tendencies, not
     by out-engineering the situational model.

**D78. Final test: exact procedure, recorded before training the final models.**
- **Candidates (R39):**
  - simple: per-play network (window k=0)
  - sequence: GRU 2×256
  - JEPA: EMA + `_qbg` state, horizons {1, 2, 4}, frozen + tuned-MLP readout
  - comparator: the no-market hand-feature MLP
- **Training:** each trained 3× (seeds 0–2) on 1999–2022, with early stopping and the readout or
  grid choice on 2023 (identical window for all, D76). The prediction is the mean of the 3 seeds;
  per-seed log losses are reported.
- **Plays:** inner join on (game_id, play_id) across all predictors and nflfastR WP/Vegas WP, so
  every row is scored on the same plays.
- **Splits:** 2024–25 (primary; disclosed as adaptively exposed) and 2026 weeks 1–12
  (prospective, never used).
- **Tests:** 6 comparisons per split. Each candidate vs the comparator, plus
  sequence−simple, JEPA−simple and JEPA−sequence. Paired game bootstrap, 2,000 resamples;
  two-sided p = 2·min(P(Δ≤0), P(Δ≥0)); Holm at α = 0.05 within each split.
- **Descriptive only:** nflfastR WP and Vegas WP on the same plays. Markets are added afterwards
  from the saved per-play predictions, on identical plays.
- **Run once.** Script: `scripts/eval_final.py`; output: `results/eval/final_test.json`,
  `final_preds_{2024-25,2026}.parquet`.

## D79 — Counterfactuals on the final models (2026-12-01, user-requested)

The user asked for the Lynch call to be rerun on our most state-of-the-art models. The earlier
action models (R8, R17) predate the no-market rule (D58) and the no-identity rule (D61).

**Supervised (GRU, per-play network).**
- Use the D78 candidate recipe, 3 seeds, retrained with `--call_head`.
- The play-t call (type, gap, direction, depth, shotgun; no identities) is embedded and added to
  `h_t` after the causal encoder.
- Heads predict the final result (`q_win`) and play t's own outcome (TD, turnover, FG, yards).
- The pre-snap win head never sees the call.

**JEPA.**
- Use the final JEPA configuration (EMA, k = 1, 2, 4, team/QB state, no players, teams or market)
  plus `--action --mdn 8`, 3 seeds.
- The call's ball carrier, target and passer are zeroed, so the call carries no identity either.

**Consequence.** No model can say "Lynch" specifically, only "a run up the middle by this team in
this state".

**Checks (fixed before results):**
- 2023 outcome log loss with the true vs a shuffled call (the call must matter).
- The R17 goal-line pool on 2024–25: offense-perspective run − pass, game bootstrap.
- Calibration of P(TD | actual call) against realised rates.
- The Lynch play stays a case study (2014 is a training season).
- Not causal: calls respond to defensive looks the models cannot see.

**Site.** The Counterfactuals page is merged into Football IQ as a section.

## D80 — Flip consistency, flip ablation and Vegas inputs on the best supervised models (2026-12-01, user-requested)

**Context.**
- Every final supervised model trains with the home/away flip (random mirror, p = ½, with a flip-flag
  embedding).
- Flip was introduced together with the multitask heads and never measured on its own.
- Nothing enforces p(x) = 1 − p(flip x) for the same game seen both ways.

**Design.** Per-play network (k = 0), GRU and transformer 256×4, on the 4 rolling folds (2020–23),
one seed per fold, D78 recipe (team/QB state `_qbg`). New tag `_cos_d80`. Six arms:
- A: flip, no market (rerun of the current recipe as the paired baseline)
- B: no flip, no market (flip ablation)
- C: flip, Vegas spread and total as inputs (the spread sign flips with the orientation)
- D: no flip, Vegas
- E: A + consistency loss: BCE on both orientations every step + λ·mean((ℓ(x) + ℓ(flip x))²), λ = 1,
  fixed in advance
- F: C + consistency loss

**Also logged on every flip model:**
- the mean and 95th-percentile flip gap |p(x) − (1 − p(flip x))| on val;
- val log loss with test-time symmetrisation, p_sym = ½[p(x) + 1 − p(flip x)].

**Reading.**
- Mean Δ over the 4 folds with ± SD and the count of folds won, paired with A on the same fold.
- Vegas arms are compared descriptively with nflfastR Vegas WP on the same val plays.
- Any with-Vegas test-set claim would need its own single pre-registered test, which is not part
  of this study.

**D80 addendum (before any results).** E (consistency loss) differs from A in two ways: the
penalty, and seeing both orientations every step (twice the gradient signal per step). A control
arm separates them:
- **Arm G:** flip, no market, both orientations every step, λ = 0 (`--both_views`).

Comparisons, each as mean over 4 folds ± SD and folds won, same seed per fold:
- G − A: the effect of both views per step.
- E − G: the effect of the penalty itself.
- A-symmetrised − A: the effect of prediction-time averaging.

Enforcement check: E's flip gap must be far below A's, or the penalty is not doing its job.

## D81 — Player ratings for ball carriers and receivers (2026-12-01, user-requested)

`nflwm/players.py`. Causal, built from raw yards and success like the team ratings.
- **Per-player ratings:** EWM (half-life 6 games, ⅔ carried into a new season) of yards per carry
  and success rate (designed runs), yards per target and success rate (all targets), with usage
  (EWM carries and targets).
- **Shrinkage:** toward the league mean with 60 carries / 50 targets of pseudo-data.
- **Team per game (pre-kickoff):** usage-weighted rating of the *available* players.
  - Available = weekly roster status ACT (2002+), or the players who last played for the team
    (1999–2001), minus players listed Out or Doubtful on that week's injury report (2009+).
  - Plus the share of the team's recent usage that is unavailable (rushing, receiving).
- **Features:** home − away, centred at 0 so the flip negation is exact.
- **EPA arm:** the same ratings from nflfastR EPA per touch (success = EPA > 0). EPA is an
  nflfastR model output whose training seasons may overlap ours, so it is a secondary arm; the
  yards version is primary.
- **Not included:** defence stays team-level (play-by-play credits individual defenders too
  sparsely). In-game "who was injured" removal is not in this round.

## D82 — Strict pre-snap submodels inside the deep models

The D73 out-of-fold LightGBM features (pass probability, expected yards, series success, drive
outcome probabilities, expected drive points) are appended to the per-play network's and GRU's
per-play inputs.
- Fold-specific files: `sub_cv{Y}.parquet` from `scripts/subfeatures.py` with VAL_SEASON = Y.
- Possession-relative probabilities are unchanged by the flip; the two home-signed expectations
  (`d_exp_drive_pts`, `d_exp_yards`) are negated.
- Plays without submodel output (kickoffs etc.) get 0 and `sub_avail` = 0.

## D83 — Season-start Elo from roster quality (user-requested)

Start-of-season Elo = 1500 + a·(last season's Elo − 1500) + b₁·QB + b₂·rushing + b₃·receiving,
replacing the fixed ⅔ carry for Elo only (the team rates keep ⅔).
- Roster terms come from the season-start roster's player ratings: the QB with most past
  dropbacks, and usage-weighted carriers and receivers, each at his latest rating wherever he
  played.
- Fit by least squares on 2003–2019 (before every validation season).
- Target: each team's end-of-season Elo from a run reset to 1500 every season, so it depends only
  on that season's results. Last season's Elo comes from the same run.
- Diagnostic: leave-one-season-out R² with Elo only vs Elo + roster (`PLAYER_CARRY` log line).

## Protocol for D81–D83

- 4 rolling folds (2020–23), one seed per fold, per-play network and GRU, D78 recipe.
- Arms, each against the existing `_qbg` run with the same seed on the same fold:
  - `_qbgply` (player ratings, yards)
  - `_qbgpe` (player ratings, EPA)
  - `_qbgplc` (roster-quality Elo start)
  - `_qbgsub{Y}` (submodels)
  - `_qbgplsub{Y}` (player ratings + submodels)
- Reported as mean Δ ± SD and folds won. An input joins the final recipe only if it helps across
  folds, and any such change needs a new pre-registered test.

## D84 — Pre-results amendments to D79–D83 after external review (2026-12-01)

**D83 (Elo start).**
- The primary fit is now direct.
- (a, b_QB, b_rush, b_rec) minimise the log loss of Elo's own pre-game win probability on every
  2003–2019 game, through the full K = 20 recursion with the candidate season-start rule.
  Nelder-Mead; roster terms in Elo points per SD.
- Secondary fit: point-margin MSE, with margin = (Elo gap + home field) / 25.
- The end-of-season-Elo regression is kept only as a diagnostic: its target is damped by the
  17-game reset run, so its scale is wrong for this job.
- Leave-one-season-out loss is reported for Elo-only, Elo + roster and fixed ⅔ carry.
  Output: `results/eval/player_carry_fit.json`.
- Synthetic recovery test (planted QB effect): b_QB ≈ 55 Elo/SD recovered, other roster terms
  near 0. Held-out log loss 0.6743 (Elo + roster) vs 0.6834 (Elo only) vs 0.6872 (⅔).
- Bug caught by that test: scipy's default Nelder-Mead start step for a zero coefficient
  (0.00025) left the b's at ~0. Fixed with an explicit, properly scaled initial simplex.

**D81 (player ratings), coverage.**
- Weekly ACT rosters start in 2002 and injury reports in 2009. Before those dates, "nobody
  missing" would otherwise be indistinguishable from "no data".
- Two symmetric flags added: `pl_roster_avail` and `pl_report_avail`.
- Availability uses only pre-kickoff information: weekly roster status and the week's
  Out/Doubtful designations, never snap counts.
- A player's rating is frozen while he is absent: it updates only on games he plays, so missing
  weeks never decay or zero it.
- The status values in `rosters_weekly` are logged (`ROSTER_STATUS`) to check that ACT means
  what is assumed.

**D79 (counterfactuals), stratification.**
- Every goal-line snap's run − pass ΔWP is saved (`cf_snaps_<model>.parquet`).
- Reported overall and in the mixed-call band 0.25 ≤ P(pass) ≤ 0.75, with clock-forced snaps
  (P(pass) > 0.75 or < 0.25) separately.
- P(pass) comes from the strict pre-snap pass submodel (D73/R31), main fold trained 1999–2022,
  so 2024–25 is out of sample.
- Game-bootstrap CIs (`scripts/cf_strata.py`). The mixed band is the headline.

**D80 (consistency loss), home-field advantage: no change needed.**
- The flip flag already plays the role of the proposed signed home indicator.
- flip(x) is the same physical game with the "home" slot holding the real away team, the label
  becomes 1 − y, and flag = 1 tells the model the slots are swapped.
- The Bayes-optimal predictor therefore satisfies ℓ(flip x, flag 1) = −ℓ(x, flag 0) exactly,
  home-field advantage included, so the penalty does not push home-field advantage to 0.
- `flip_all` toggles the flag (`flip = 1 − previous`), so the check holds for already-flipped
  batch rows too.
- Empirical check: the flag embedding should keep a non-zero home edge under E. The val
  home-win rate vs the mean prediction will be reported for A, E and G.

## D85 — Response to the second external review (2026-12-01)

Each point was checked against the code and data.

**Rejected, with evidence:**
- **"1-minute candle lookahead" (R41).**
  - Candles are matched at a period end at or before the snap, and `time_of_day` is the snap.
  - Tape and candle score identically on the same plays (R41 check, R42 section).
  - The gap is not an artefact.
- **"Consistency penalty uses log loss and pushes toward certainty."** ℓ is the win logit
  (`o["win"]`), not a loss.
- **"Consistency forces home-field advantage to 0."**
  - The flip flag identifies which slot is the real home team, so the Bayes-optimal predictor
    satisfies the antisymmetry exactly (D84).
- **"D83 regresses on a noisy end-of-season Elo."** Already replaced by the direct
  downstream-loss fit (D84).
- **"D81's EPA arm breaks the ban."**
  - The ban covers current-play model outputs.
  - EPA from past games is a secondary arm, labelled as such.
  - nflfastR's models were built in 2020 (R41 note), before every evaluation season.
- **"Replace JEPA with a terminal-margin head."** The supervised candidates already train a
  final-margin head (81 bins) plus next-play yards and events.
- **"Market-making study."** Out of scope: markets are benchmarks only.

**Accepted and acted on:**
- **The flip flag is only an output intercept.** It is added after the encoder and feeds a
  linear win head, so the learned home-field advantage is a constant logit shift and cannot
  shrink as the clock runs out.
  - New D80 arms: `--flip_in`, with the flag as a per-token input to the encoder, alone and with
    the consistency loss.
- **Leverage-stratified evaluation.** Done descriptively on the saved final-test predictions
  (R42). The gain is concentrated in competitive states; there is none late in close games and
  a small loss in garbage time.
- **Common-support counterfactuals.** 0.25–0.75 stays the pre-set band; 0.35–0.65 is added as
  a secondary band (`cf_strata.py`).
- **Test contamination (R18).**
  - Agreed: 2024–25 is not untouched; it is disclosed in the audit summary.
  - 2026 is clean and reproduces the ordering and effect size.
  - Next step: a prospective extension through the end of the 2026 season.
    - The final checkpoints were not kept (ephemeral VMs), so this needs a pre-registered
      replicate retrain (same config and seeds), with checkpoints saved, scored once on
      weeks 13+.

**Deferred (noted in Limits):**
- Era and rule-regime indicators (2011 kickoff, 2015 PAT, 2023–24 kickoff rules).
- Personnel-group controls for counterfactuals (2016+ only).
- Unit-level ridge or Kalman ratings including defence.
- Flip augmentation for the JEPA.
- More than one seed per fold.

## D86 — New goal: the most accurate model, two tracks (2026-12-01, user decision)

**Tracks**, selected and tested the same way and reported separately:
- **No-market:** football data only, as D58.
- **With-line:** adds the closing Vegas spread and total. These are known pre-kickoff, so this
  is not leakage. No in-game market prices in either track.

**Selection.** Only on the 4 rolling validation folds (2020–23).
- An ingredient joins a track's recipe only if it improves the 4-fold mean and wins most folds.
- Ingredient studies:
  - D80: flip variants and Vegas arms.
  - D81–D83: player ratings, submodels, roster-based Elo start.
  - D87: recency and rule regimes.
- **Ensembling / stacking** of the GRU, transformer and per-play network:
  - every validation run saves its predictions (`valpred_*.parquet`);
  - the stacker can use game-phase inputs, aimed at R42's late-game and garbage-time weakness;
  - its gain is measured leave-one-fold-out, so it is never scored on a fold it was fitted on.
- The winning recipe per track is frozen before any test scoring.

**Test (user decision).**
- Train the frozen recipe on 1999–2022 (3 seeds, early stopping on 2023), saving checkpoints.
- Score **2024–25 once, disclosed as the second use of that test set** (after R40, R42).
- Also score 2026 weeks 1–12 descriptively (also a second look).
- Paired game bootstrap vs the R40 candidates and nflfastR (Vegas) WP.

## D87 — Training-data recency and rule regimes (user-requested)

**Question:** is old data (e.g. 2002) out of distribution for modern football? Rule changes
include kickoff to the 35 (2011), PAT from the 15 (2015), 10-minute OT (2017), kickoff and
touchback changes (2018) and the dynamic kickoff (2024), on top of the trend in passing.

**Arms** (per-play network and GRU, D78 recipe, 4 folds, paired with the `_qbg` baseline):
- `_tw10`, `_tw15`: train only on the last 10 or 15 seasons before the validation season.
- `_hl5`, `_hl10`: keep all seasons; game weight 0.5^(age/H), with age counted in seasons
  before the validation season. Applies to every loss term; validation is unweighted.
- `_era`: one-hot rule-regime flags (≥ 2011, 2015, 2017, 2018, 2024) as per-play inputs,
  unchanged by the flip.

**Deferred:** a domain-classifier importance weight (plays that look like recent seasons,
fitted on training seasons only) is the principled version of "cluster the good data". It is
next if recency helps.

## D88 — Kaggle as a second GPU (2026-12-01, user-provided access)

**Why:** one Colab T4 runs the queued studies serially (10+ hours), and a second Colab GPU was
refused.

**How:**
- `scripts/kaggle_build.py` builds a self-contained Kaggle script kernel (T4 ×2, private).
- The repo's `nflwm/` package and scripts are embedded and unpacked to `/content`, so every
  script runs exactly as on Colab.
- Data is fetched and built inside the kernel, as on Colab.
- `sweep.py` gains `NGPU`, which spreads runs over both GPUs (job index mod NGPU).
- Results are copied to the kernel output after every stage.

**Split:**
- Kaggle `nflwm-ps`: D81–D83 (player ratings, submodels, roster-based Elo start) plus the
  main-fold pass submodel for the D79 strata.
- Kaggle `nflwm-era`: D87 (recency, rule regimes), then D80 folds 2023 and 2022.
- Colab: D80 from fold 2020 upward.

**Comparability rule:** within a fold, every arm of a study comes from one compute source, so
paired comparisons never mix hardware.

**Credential handling:** the API token is read from the user's file at run time, never written
to the repo or logs.

## D89 — Site audit: simpler pages, charts first (2026-12-01, user-requested)

**Principle:** each page leads with its current result and a chart; superseded phases are folded,
not deleted; every figure cites its results file.

**Changes:**
- **Overview:** rewritten around the final test.
  - New "where the accuracy comes from" bar (share of the closing line's information recovered
    without market inputs).
  - The final-test chart and seven one-line findings replace the long summary.
  - The stale claim that every no-market model is 0.03–0.04 worse than the markets is removed.
- **Win probability:**
  - The protocol steps are folded.
  - New charts: accuracy decomposition, log loss by quarter, leverage bars with intervals,
    calibration.
  - The validation chart moved here from the Overview.
  - The 2023-only screening and the with-market phase are folded into one "Earlier phases" block.
- **Fundamentals:** new section "Seasons differ, but old football still teaches" (R44): eight
  trend panels with rule changes, the season-distinguishability curve, the training-age curve
  and the training-window bars.
- **Markets:**
  - A chart leads.
  - Order is now: our models vs markets, repricing speed, backtest.
  - Clock alignment, the extract table and the earlier hand-feature comparison follow, the last
    two folded.
- **Limits merged into the audit page** ("Audit and limits"); stale limit bullets updated;
  reviews 3 and 4 added.
- **Not changed:** Data, JEPA, Football IQ, Models (already restructured; JS charts cannot be
  folded safely).

New descriptive analyses computed for this: R44 (season drift) and R45 (by quarter,
calibration).

## D90 — Would college football help as training data? (2026-12-01, user-requested; design fixed before results)

**Question:** R44 found that more NFL seasons beat fresher ones. College football has roughly
three times as many games per season. Does adding it help NFL win probability, and does it help
more if only games between strong college teams are included?

**Probe** (`scripts/college_probe.py`):
- Same simple model as R44: gradient-boosted trees on the game situation only.
- NFL test seasons 2018–2023 (never 2024+).
- For test season T: NFL training 1999..T−1; college training 2008..min(T−1, 2021), since the public files end at 2021 (cfbfastR-data
  play-by-play; 2004–2007 only warm up a college Elo).

**Arms**, each scored on the same NFL plays, paired difference vs NFL only:
- `+college_all`: every college game, with an `is_college` input (0 at test).
- `+college_noflag`: the same without that input.
- `+top65`, `+top25`: only college games where both teams rank in the top 65 / top 25 of a
  causal college Elo at kickoff (the "good enough" bar).
- `+weighted`: every college play, weighted by how NFL-like its situation is (domain classifier
  fitted on training rows; density-ratio weights clipped at 3).
- `college_only`: how far college alone transfers.
- `nfl4` and `nfl4+college_all`: with only 4 NFL seasons, does college substitute for missing
  NFL history?

Also reported: AUC of telling college plays from NFL plays, all games vs top-ranked games.

**Reading rule:** college data is worth taking into the deep models only if an arm beats NFL only
in most test seasons by more than the paired SD. Otherwise it stays out.

**Known differences that may limit transfer:** clock stops on first downs (until 2023), overtime
format, kicking quality, far larger talent mismatches.

## D91 — Next-season scores, to remove early-stopping optimism from model selection (2026-12-01)

**Problem seen in the first D80 fold (2020):**
- With the plain random flip, the two orientations of the same validation game disagree by 0.04
  to 0.10 in probability on average.
- Averaging the two views often scores *worse* than the view the checkpoint was chosen on
  (GRU 0.4389 vs 0.4341).
- Two equally good views should ensemble to a better score. So the chosen view is flattered:
  each checkpoint is the best of 20–30 epochs on that one view of a ~260-game season.
- Arms with steadier training (both views per step, consistency loss) are flattered less, which
  biases best-epoch validation comparisons against them.

**Fix, for every validation run from now on:**
- The selected checkpoint is also scored on the season after its validation season, when that
  season is ≤ 2023 (never the test seasons): `next_ll`, and `next_ll_tta` for flip models.
- That season played no part in training or early stopping, so the comparison is free of the
  optimism.
- It exists for folds 2020–2022 (next seasons 2021–2023).
- The flipped view's own validation loss (`val_ll_flipview`) is recorded too.

**Reading rule:** for D80–D87 and the D86 build, an ingredient must win on the next-season score
as well as on the validation mean. Where the two disagree, the next-season score decides.

**Coverage:**
- Colab's D80 folds 2020–2021 were launched with the earlier trainer and do not have these
  fields.
- D80 folds 2022–2023 run on Kaggle with them; 2022 gives a next-season score, 2023 does not
  (its next season is a test season).
- If the D80 verdict hinges on the bias, folds 2020–2021 will be rerun with the new trainer.

## D92 — Response to review 5 (2026-12-01)

**Confirmed against the data and acted on:**
- **Home-field drift (R47).** Our models over-predict home teams by about 0.02 relative to the
  closing line in both 2024–25 and 2026.
  - The home-field edge moves to a recent-seasons parameter. Candidates for the D86 build, chosen
    on validation only:
    - (a) a home-logit shift fitted on the most recent validation seasons;
    - (b) flip flag and era flags as encoder inputs (`--flip_in --era`), so home-field advantage
      can vary by era and game state.
  - Everything else keeps all seasons since 1999 (R44).
- **Garbage time (R47).** The deficit is tail *under*confidence and is largely fixable by
  calibration. The D86 stacker gets game-phase inputs and is fitted out of fold on the
  validation seasons. Substitutions are ruled out as the cause.
- **Early-stopping optimism (D91 amended).** Next-season scoring only audits the problem and
  loses fold 2023.
  - The trainer gains `--swa F`: no early stopping, the full epoch budget, weights averaged over
    the final fraction F. Nothing is chosen on the validation season, and all four folds are
    kept.
  - The epoch budget is fixed once on an inner split (train ≤ 2018, validate 2019).
  - The D86 build and its comparisons use this; next-season scores remain a cross-check.
- **Consistency (user question).** Exact p ↔ 1 − p agreement becomes a requirement for the final
  models. It is delivered by prediction-time averaging of the two orientations:
  - it is exact;
  - it is free;
  - by convexity it is never worse than the average of the two views' log losses.
  The consistency *loss* is kept only if it wins on accuracy.
- **History × closing line.** Already in the D80 grid (per-play network, GRU and transformer,
  each with and without the Vegas line); reported as its own result once four seasons are in.
- **Candle vs tape late in close games:** checked (R47).
- **Prospective test.** In addition to the disclosed second use of 2024–25 (D86, user decision):
  - each D86 track is scored once on 2026 weeks 13 through the playoffs;
  - that data will not be downloaded until the models are frozen with saved checkpoints.

**Accepted, queued behind the running studies:**
- A one-step rollout for counterfactuals: play-outcome probabilities from the call heads times
  the frozen per-play network's value at the resulting state. This replaces the noise-floor
  final-result head.
- Separating the 57% block of the decomposition into ratings and training recipe on the test
  set.

**Not accepted as stated:**
- "The consistency loss erases home-field advantage."
  - The flag identifies the true home team in both orientations, so a model with full
    home-field advantage has zero view gap.
  - The gap measures disagreement about the same physical game, not the home edge.
  - The 2020 caution stands: nothing is concluded from that season alone.
- "Garbage-time loss is tail overconfidence." The data show the opposite sign.

## D93 — On-field strength from actual players: measure the headroom first (2026-12-01, user-requested)

**Goal:** team strength from the players actually on the field, not only team and quarterback
ratings.

**Data available (nflverse):**
- per-game snap counts by player (2013–2026);
- weekly rosters with game-day status ACT / INA / RES (2002+);
- per-play on-field players (2016–2025; none for 2026).

**Step 1 (this decision), a game-level headroom probe before any modelling:** pregame home-win
log loss, walk-forward over 2016–2023. Arms:
- Elo;
- Elo + availability of the players who took the team's snaps over its last four games, by
  position group (QB, OL, skill, DL, LB, DB), from pregame-knowable roster status;
- the same from who actually played (not knowable: an upper bound);
- the closing spread as the ceiling.

**Rule for the next step:**
- If the upper bound is a material share of the Elo-to-line gap, build quality-weighted player
  strength:
  - ratings for skill players as in D81;
  - an adjusted plus-minus from the on-field data for the others.
- Player strength then feeds the models as pregame availability-adjusted strength and as an
  in-game "who has left" state built from earlier plays only.
- If not, lineup work stops at D81.

**Causality rules:**
- Pregame features may use only roster status and injury designations known before kickoff.
- In-game features may use only plays before the current snap.
- Snap counts of the game being predicted are never an input (the oracle arm is a diagnostic
  only).

## D94 — Market making and training on Kalshi data: gate first (2026-12-01, user question)

**Scope.** Research and simulation only; no orders are placed by this project, and nothing here
is trading advice.

**Data we hold:**
- exact top-of-book tape with sizes for 49 games (2026 weeks 2–5, ~3.3M quote updates);
- 1-minute candles for 177 games;
- Polymarket 1-minute prices.

**Gate 1 (done, R49): does the model add information to the price?** A blend fitted on early
weeks is no better than the mid alone on later weeks. No fair-value edge shown.

**Gate 2 (proposed, not started): is passive quoting profitable before any model?**
- On the 49-game tape, simulate a naive quoter resting at the best bid and ask.
- Measure spread captured against the price move after the fill (markouts at 5 s, 30 s and the
  next snap), by game state.
- Assume conservative fills (filled only when the opposite side trades through) and include fees.
- Pre-set reading: if the net is negative in every state, the question is closed.

**Not done:**
- Training a deep model on Kalshi prices. 49 games is too few, and a model given the mid simply
  becomes the mid.
- Any market claim would also need 2026 weeks 13+ kept untouched as its test.

## D95 — Pathways to a market edge: what is ruled out, what is left (2026-12-01, user question)

**Ruled out or unsupported by our evidence:**
- Speed: R26, plus public feed latencies.
- A better in-game win probability in the main market: R41, R49.
- Lineup information beyond the line: R48.
- Tail mispricing at the 4¢ scale: R50.
- Taker strategies on model-market gaps: R14.

**Remaining hypotheses, each with the test that would close it:**
1. Thinner markets on the same events (spreads, totals, props). Test: a liquidity and spread
   scan of the Kalshi extract, then calibration.
2. Cross-venue gaps, Kalshi vs Polymarket. Test: frequency, size and duration of gaps beyond
   costs on the two 1-minute series.
3. The small longshot tilt in R50. Test: more seasons of candles.
4. Pregame prices days ahead. Test: needs price history we do not hold.

**Standard for any claim:** pre-registered, net of fees at quoted prices and sizes, scored on
2026 weeks 13+ or later data.

**Scope:** research only; no orders are placed and nothing here is advice.

## D96 — Pre-registered holdout test of the market-making lead (2026-12-01; written before the holdout data is extracted)

**Background.** R52 found, on the 49 games of exact tape we had (2026-09-15 to 10-09), that
quoting 3¢ either side of nflfastR's Vegas WP gave a positive per-fill markout, while naive
quoting lost. That was exploratory: 21 policy × delay combinations were tried.

**Holdout.** Our Azure archive holds the same exact tape for games from 2026-10-10 to 2026-11-18.
It has never been extracted or analysed. Those games are the holdout.

**Frozen rule** (the code in `scripts/mm_sim.py` as committed with this decision):
- Fair value: nflfastR `vegas_home_wp` for the coming snap.
- Quotes: floor(F − 3¢) and ceil(F + 3¢), never crossing the market.
- Posted 10 s after the previous play ended (at most 40 s before the snap); cancelled 1 s before
  the snap.
- One contract per order.
- Fills as coded: the market trades through or sweeps our price.

**Primary metric.** Mean per-fill markout to the mid at the start of the next quoting window, in
cents, with a game-clustered bootstrap 95% interval.

**Confirmed only if both hold:**
- the interval's lower bound is above 0;
- the point estimate exceeds the assumed maker fee (0.0175·p·(1−p), about 0.4¢).

**Secondary, reported but not decisive:**
- the 20 s delay;
- the ±2¢ quotes;
- the 60 s markout;
- joining the touch (expected to be negative).

**If it fails,** the market-making question is closed for this project.

**If it passes,** it is still a simulation: real fees, queue behaviour, a live data source and
inventory risk through each play would each need checking before any conclusion about trading.

Research only; no orders are placed and nothing here is advice.

**D96 amendment (written before the substitute test is run).**
- The planned holdout does not exist. The archive's exact quotes end on 2026-10-09; the later
  games have only pregame quotes from that day. So the frozen market-making rule cannot be
  re-run on fresh tape.
- **Substitute test:** the *mechanism* behind R52, on games that were not in the tape sample.
  - Data: 1-minute candles for 2025 and 2026, excluding the 49 tape games.
  - Clean-timing rule: for each snap, take a candle that closed at least 10 s after the previous
    play ended and at least 1 s before the snap. Snaps without such a candle are skipped.
  - Gap = nflfastR Vegas WP − Kalshi mid at that candle.
  - **Primary metric:** on snaps with |gap| ≥ 3¢, the mean move of the Kalshi mid toward the
    model over the next minute, with a game-clustered bootstrap.
  - **Confirmed** if the interval's lower bound is above 0.
  - Secondary: |gap| ≥ 2¢, a 3-minute horizon, and the unconditional slope of the 1-minute move
    on the gap.
- **Limits:**
  - This tests whether the price comes back toward the model. It does not test passive fills.
  - A pass keeps the market-making lead alive.
  - It could only be confirmed on new exact tape, which would have to be captured going forward.

## D97 — Market work: status after the scans (2026-12-01)

**Tested and closed:**
- Speed.
- A better in-game fair value: our models (R49) and nflfastR's Vegas WP (R52, R53).
- Cross-venue gaps (R51).
- Price-level mispricing in the game-winner market (R50) and in the liquid spread, total,
  first-half and touchdown markets (R54).
- Naive market making (R52): about −0.8¢ per fill.

**The one positive result was explained.** Quoting around nflfastR's Vegas WP passed its
pre-registered substitute test, but the decomposition shows it is the market completing its
reaction to the last play. It is not capturable without official results within about 10–20 s.

**Leads left open (weak, uncorrected):**
- near-certain totals (95–100¢) winning more often than priced;
- sub-5¢ touchdown props winning less often than priced.

Each needs the full market set and an untouched period before any conclusion.

**Decision.** No further market work unless the user asks. A market-making claim would need new
exact tape captured going forward (the archive stops on 2026-10-09) and a live data source.

Research only; no orders are placed and nothing here is advice.

## D98 — Which market-making model fits this market (2026-12-01, user question; R55)

**The market:**
- a binary contract;
- the price jumps at scheduled moments (each snap) and is nearly flat in between;
- the spread is pinned at one tick, with tens of thousands of contracts queued at the touch;
- the flow right after each play is informed.

**How the standard models fare:**
- **Avellaneda–Stoikov / Guéant–Lehalle–Fernandez-Tapia** (diffusion price, uninformed Poisson
  fills). The inventory skew is useful and cheap. The spread and no-adverse-selection parts do
  not fit.
- **Glosten–Milgrom / Kyle** (the spread is compensation for informed traders). This describes
  the main loss here: about 0.6–0.8¢ per fill from being picked off. Its practical content is
  *when* to quote: stay out during and just after plays.
- **Large-tick / queue-reactive models** (Cont–de Larrard; Huang–Lehalle–Rosenbaum). These fit
  the one-tick book. The imbalance signal exists here (R55), but its value depends on queue
  position, which our tape cannot observe.
- **Cartea–Jaimungal–Penalva-style control** with a short-term alpha and jumps. This is the
  closest single framework. The alpha it would need is the post-play drift of R53, which
  requires fast official results.

**View for this project.** A sensible quoter here would combine:
- adverse-selection timing (pull around plays);
- queue and imbalance logic for which side to quote;
- an AS-style inventory skew for risk;
- the market's own mid as fair value.

No choice of model removes the two binding constraints: information latency, and queue position
in a one-tick book.

**Decision.** No further market-making simulation unless new exact tape (with depth or trades)
is captured.

## D99 — Ensembles and stackers for the D86 build: rules fixed before the candidates exist (2026-12-01)

**Script:** `scripts/d86_stack.py`. Written and tried on the R56 player-study predictions (not
the D86 candidates) to check the code; the rules below were fixed before any candidate
reference/SWA/Vegas predictions were downloaded.

**Members.** Each member contributes the logit of its flip-averaged home-win probability
(`p_tta`), so every member is exactly flip-consistent before combining.

**Combiners, simplest first:**
- `single`: each member alone.
- `mean`: unweighted mean of logits. Nothing fitted.
- `temp`: best single member with one fitted scale.
- `temp_phase`: the scale varies with game phase (elapsed fraction, and |score difference|
  capped at 28). Aimed at the garbage-time under-confidence of R45.
- `linear`: intercept (home edge) plus one weight per member.
- `phase`: weights vary with the same two phase variables.

Both phase variables are identical from either team's side, so the combiner cannot break
p(home) + p(away) = 1.

**Measurement.** Leave-one-fold-out over the validation seasons 2020–2023: fitted on three,
scored on the fourth. The "best single member" inside `temp` is also chosen on the three
fitting folds. Paired game bootstrap against the best single member.

**Selection rule.**
- A combiner replaces the best single member only if it lowers the 4-fold mean **and** wins at
  least 3 of 4 folds.
- A combiner with more fitted parameters replaces a simpler one only under the same rule.
- Ties go to the simpler combiner (`mean` before any fitted one).

**For the test.** The chosen combiner is refitted on all four folds' predictions; its
coefficients are committed to git before any 2024–25 prediction is produced.

**Code check on the R56 predictions (4 members; not a result for the build):** no combiner beat
the best single member (GRU + submodels, 0.4642 flip-averaged). Fitted combiners won seasons
2020–2021 and lost 2022, a season where every model scores about 0.52. A fitted home edge or
scale does not transfer across seasons reliably; that is a warning for the home-edge shift
planned in D92.
