# Evaluation protocol

Every claim in this project is reviewed by a human. This file sets the bar each
research target must clear, and records where existing results fall short of it.

## Rules that apply to every target

1. **Pre-registered hypothesis.** Each experiment has a written hypothesis,
   primary metric, comparator, and the result that would confirm or refute it,
   committed (docs/DECISIONS.md) *before* its test numbers exist.
2. **Selection on val, test once.** Every hyperparameter, arm choice, threshold
   and early-stopping decision uses val (2023; Kalshi weeks 2–3). Test (2024–25;
   Kalshi weeks 4–5) is evaluated once per frozen configuration. No re-runs after
   seeing test.
3. **The right unit of uncertainty.** Plays within a game share the outcome, so
   CIs are game-level block bootstrap (≥500 resamples). Model comparisons are
   **paired** (same plays, same resample).
4. **Seeds.** Primary claims need ≥3 seeds. Report mean ± sd and every seed.
   Single-seed results are labelled *exploratory* and never headline.
5. **Three bars + the market.** A representation must be compared against
   handcrafted features, an untrained encoder of the same architecture, and a
   supervised model of the same architecture. A trading claim must be compared
   against the market's own probability.
6. **Minimum detectable effect (MDE).** Each comparison states its MDE (≈ 2.8 × SE
   of the paired difference: 80% power, two-sided α = 0.05). A null result is
   reported as "no effect larger than the MDE", not "no effect".
7. **Multiple comparisons.** Each round names *one* primary comparison per target.
   All other arms are secondary and Holm-corrected within the round. Every arm is
   reported, including losers.
8. **Controls.** Placebos where a mechanism is claimed (negative lags,
   shuffled actions, shuffled-within-game labels). Leakage guards on all inputs.
9. **Effect size, not just significance.** Report Δ log loss alongside what it
   means (Brier, ECE, and per-quarter where relevant).

## Observed noise levels (for MDEs)

From the round-1 test evaluation (paired game bootstrap, 569 test games):

| Comparison type | SE of paired Δ log loss | MDE (≈2.8·SE) |
|---|---|---|
| Two feature models on the same features (e.g. LR vs LightGBM) | ≈ 0.0028 | ≈ 0.008 |
| Features model vs features + latent (hybrid) | ≈ 0.0013 | ≈ 0.004 |
| Different inputs, same readout (MLP(z) vs MLP(features)) | ≈ 0.003 | ≈ 0.008 |
| Linear probe on z vs LightGBM | ≈ 0.005 | ≈ 0.015 |

Validation (285 games) is about 1.4× noisier. Kalshi test (17 games) is far too
small for PnL claims beyond "no significant edge". The Kalshi results are reported
as calibration and mechanism, with PnL as secondary.

## Per-target standard

### T1 — Representation quality (collapse)
- **Primary:** val WP-probe log loss, final epoch, 3 seeds. **Secondary:** RankMe,
  per-dim std, R² of next-play yards (should stay low), test probe.
- **Bars:** untrained encoder; collapsed (`none`) control.
- **Claim allowed:** "method X avoids collapse" if its per-dim std and RankMe stay
  healthy on all seeds *and* its probe beats the untrained encoder on test (CI).
- **Status:** none-vs-untrained ✔ (3/3 seeds, val and test). Method ranking ✘
  (flips val→test, within MDE). SIGReg tested only at our λ scale ✘ (D44:
  reference-form re-run pending).

### T2 — Win probability (simple vs deep)
- **Primary (round 3):** S5 best arm (selected on val) vs features MLP, test,
  paired Δ, 3 seeds. **Secondary:** S0, S0b, the other S5 arms, the no-Vegas pair.
- **Bars:** features MLP (with the same Vegas setting), LightGBM, untrained
  encoder.
- **Claim allowed:** "deep beats simple" only if the Holm-corrected CI excludes 0
  in the deep model's favour on test.
- **Status:** "simple wins" holds for frozen-latent readouts (R7, R10). The fair
  deep comparison (S0/S5) is pending.

### T3 — Identity drift (S1)
- **Primary:** change in the val→test gap of the grid-MLP readout for the no-ID
  encoder vs the with-ID encoder (seed 0, then 3 seeds if the effect exceeds the MDE).
  Interpreted by the D47 table.
- **Control:** fingerprint probe (offense-team decodability vs the raw-state
  control).
- **Status:** interim val signal only (single seed, unfinished).

### T4 — Counterfactuals
- **Primary:** sign agreement of ΔWP(run − pass) across 3 stochastic-predictor
  seeds, aggregated over all goal-to-go ≤ 2 snaps in 2024–25 (game-bootstrap CI).
  The Lynch play is a case study only.
- **Required validation before any claim:** (a) action information reduces
  prediction error vs shuffled actions; (b) the counterfactual effect for the
  *actual* action matches the observed next-state WP on average (calibration of
  conditional predictions).
- **Status:** deterministic models disagree in sign (R8) → no claim. Stochastic
  run pending.

### T5 — Kalshi
- **Primary:** log loss of the model vs the Kalshi mid on in-game states, test
  weeks 4–5, paired game bootstrap, **no-Vegas model** (D41).
- **Prerequisites:** clock alignment validated (D45-B); impulse response with a
  flat placebo.
- **Secondary:** hold-to-settlement PnL with fees, per-week, game-clustered SE,
  size capped at displayed depth. Reported as exploratory given 17 test games.

## Known shortfalls in results already reported

- R3 strength selection used a single seed per config.
- R5 (horizon, players, actions) is single-seed → exploratory.
- R8 counterfactuals: deterministic predictor; no conditional-calibration check.
- R9/R10 readout checks are seed 0 only.
- Round 1 reported no MDEs. They are added above and will be attached to every
  new table.
