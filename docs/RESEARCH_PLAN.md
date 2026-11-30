# Research plan: JEPA world model for NFL game state → win probability → Kalshi trading

Status: draft v0.1 (2026-11-30). Owner: Andrew Li.
Audience: quant club presentation. Secondary goal: a strategy that makes money after fees.

## 0. Priorities and timeline (decided 2026-11-30)

Deadline: presentation in **72 hours** (~2026-12-03).

1. **Representation quality** of the JEPA world model and the collapse ablations. This
   is the main contribution.
2. **Football findings** from the world model (§4c): action-conditioned
   counterfactuals on famous plays, 4th-down policy, player value.
3. **Trading**, backtest only, using the existing Kalshi capture (no new collection for
   now). This is the least important part.

Cut order if time runs short: rollout consistency (§4b) → trading backtest →
player-value analysis. The collapse ablations and at least one counterfactual case
study are not cut.

## 1. Questions we are answering

The project has two parts, and each has a headline question.

**A. Representation learning (the methods half of the talk)**
1. Can a JEPA world model learn a useful latent game state from NFL play-by-play,
   without collapsing?
2. Which anti-collapse method works best here: EMA + stop-grad, VICReg-style
   variance/covariance, or SIGReg (LeJEPA / LeWorldModel)? How do we measure
   that beyond "the loss didn't go to zero"?

**B. Football and markets (the results half)**
3. Does a probe on the frozen latent give better-calibrated win probability than
   strong baselines (nflfastR WP, gradient boosting on game-state features, and the
   Kalshi market price itself)?
4. Can the gap between model WP and Kalshi price be traded profitably after fees,
   spread, latency and liquidity?

Every claim in the talk must trace back to one of these questions, with a
pre-specified metric and test set (see §5).

## 2. Data

| Source | Use | Span | Where it lives |
|---|---|---|---|
| nflverse play-by-play | pretraining, WP labels, baselines | 1999–2026 | Google Drive (via Colab) |
| nflverse rosters, player stats, schedules (incl. closing spread/total) | player/team context, pregame priors | 1999–2026 | Google Drive |
| Kalshi NFL order books + trades | market-implied WP; trading backtest | 2026-09-15 → 2026-10-09, plus 11-17/18 | Azure `tape/nfl/` (see `docs/DATA.md`) |
| Polymarket sports | ~~second venue~~ — no NFL markets captured (see below) | 2026-09-16 → 10-09 | Azure `tape/polymarket/regime=sports/` (untouched) |

**Polymarket:** the captured "sports" tape (~95k tokens) contains **no NFL markets**.
It is almost entirely soccer plus tennis, so a two-venue NFL comparison is not possible
with existing data. Polymarket and Kalshi tapes are kept separate in any case.

### 2b. How detailed is play-by-play? (what can we condition on)

| Layer | Seasons | Fields (examples) |
|---|---|---|
| nflverse PBP (~370 cols) | 1999– | play_type, pass_length (short/deep), pass_location / run_location (L/M/R), run_gap (end/tackle/guard), shotgun, no_huddle, qb_dropback, scramble, air_yards, YAC, passer/rusher/receiver/tackler IDs, penalties, `xpass` |
| Participation (NGS) | 2016–2025 (not yet for 2026) | offense_formation, offense_personnel, defense_personnel, defenders_in_box, number_of_pass_rushers, the 22 player IDs and positions on the field, **defense_man_zone_type, defense_coverage_type**, route, time_to_throw, was_pressure (per-season non-null coverage still to be measured) |
| FTN charting | 2022– | play action, RPO, screen, motion, blitz / # blitzers, QB location, QB out of pocket, catchable, contested, drop, throwaway, trick play, QB sneak, read thrown |

Verified 2026-11-30: PBP 2023 has 49,665 plays × 372 columns. `time_of_day` is a UTC
wall-clock timestamp with millisecond precision. 2026 PBP is available through week 12.
Super Bowl XLIX's final drive is present (`game_id = 2014_21_NE_SEA`, "(:26) (Shotgun)
R.Wilson pass…", pre-snap nflfastR wp 0.63).
| NGS tracking (x/y at 10 Hz) | Big Data Bowl samples only | everything, but only a few weeks per release |

So the action space for conditioning is: run vs pass, run gap/direction, pass
depth/direction, ball carrier/target, shotgun, play action / screen / RPO (2022+),
personnel and formation (2016+), and 4th-down go/punt/FG. Defensive coverage is the
weak spot: it's only available as box count / rushers / blitz broadly, and as coverage
type in recent seasons at best.

Ways to make it more detailed: (a) join participation + FTN onto PBP (free, planned);
(b) Big Data Bowl tracking for a coverage/formation sub-study (free, small); (c) paid
PFF / SIS charting (out of scope).

"Full player tracking" (Next Gen Stats x/y positions at 10 Hz) exists publicly only
for the Big Data Bowl samples (a few weeks of selected seasons). It is **out of scope
for v1**. We use player identity and box-score context from play-by-play instead.

## 3. Model

**State at play t**
- *Game-state tokens:* score diff, clock, quarter, down, distance, yardline,
  timeouts, possession, home/away, pregame spread and total.
- *Play-history tokens:* one token per prior play in the game, embedding play type,
  yards, EPA, success, penalty, turnover, involved player IDs.
- *Context tokens:* team embeddings, plus player embeddings with in-game cumulative
  box score and a prior from earlier seasons only.

**JEPA**
- Context encoder: causal transformer over the tokens, giving z_t.
- Target encoder: encodes the state at t+k, giving z_{t+k}. In the EMA variant it is
  an EMA copy with stop-gradient. In the SIGReg variant it shares weights end-to-end
  (LeWM style).
- Predictor: (z_t, k) → ẑ_{t+k}, with k sampled from {next play, end of drive, end
  of quarter, end of half}.
- Loss: latent prediction loss plus the anti-collapse term under study.

**Injuries (two sources, both as-of safe)**
- *Pregame availability:* nflverse weekly injury reports (2009–2026, ~5–6k rows per
  season: Out / Doubtful / Questionable + practice status). They go into the player
  context tokens as a status embedding. Only the final report published before kickoff
  is used. Actual inactives are inferred from who appears in the game (participation
  2016+, or pbp involvement) and are only used as a *label/check*, never as an input
  before kickoff.
- *In-game injuries:* pbp `desc` contains "X was injured during the play" (874 plays
  in 2024). These become events in the play-history tokens: the player is flagged
  unavailable from that play until they reappear in a later play. That's the only
  causal signal we have for return, so it's an approximation.
- Ablation: player context with vs without injury status. Expected effect: mostly on
  QB injuries, both pregame (starter out) and in-game (backup enters).

**Other game factors** (added 2026-11-30; ✅ = in v1 state, ◻ = later / ablation)
- ✅ Environment: roof, surface, temp, wind (pbp), and altitude via the stadium ID.
- ✅ Schedule context: home/away, rest days (`home_rest`/`away_rest`), division game,
  neutral site, playoff vs regular season, week 18.
- ✅ Kicker and punter identity (FG range matters for 4th-down analysis).
- ✅ **Era / rule changes:** a season token, plus flags for the 2015 XP distance, the
  2022/2024–25 OT rules and the 2024 dynamic kickoff. These shifts make the data
  non-stationary, which is one reason the splits are by time.
- ◻ Coach embedding (`home_coach`/`away_coach`): coach tendencies drive 4th-down and
  pace decisions, so it's needed so the counterfactuals aren't just averaging coaches.
- ◻ Unit strength from the 22 players on the field (participation 2016–2025).
- ◻ Referee crew (schedules `referee`), for penalty rates.
- ◻ Cold-start players (rookies, new signings): fall back to a position + draft-slot
  prior embedding.
- ⚠ **2026 participation is missing** (nflverse has it only through 2025), and the
  Kalshi window is 2026. The model must therefore work with participation fields
  missing: train with random field dropout, and evaluate the "no participation"
  variant separately.
- Not modeled: motivation (resting starters, tanking), in-season trades beyond the
  roster snapshot, and line movement. The pregame closing line is an input; in-game
  market prices are never inputs, because they're what we compare against.

**Downstream:** a linear / small-MLP probe from z_t to the home-win label (frozen
encoder), then full fine-tuning as a comparison.

**Ablations (planned)**
1. Anti-collapse method: EMA+SG, VICReg, SIGReg (LeWM), none (expected to collapse).
2. Horizon conditioning: single k vs multi-k.
3. Context: game state only, + play history, + player/team tokens.
4. **Action conditioning** (play call → predictor): enables "go for it vs punt"
   counterfactuals. This is a side result, not the core idea.
5. Scale: model width/depth, number of seasons in pretraining.

**Representation-quality metrics** (logged throughout training, for every ablation)
- Effective rank / RankMe of the embedding covariance, and per-dimension std
  (catches complete and dimensional collapse).
- Gaussianity of random 1-D projections (the quantity SIGReg optimizes; reported for
  all methods, not only SIGReg).
- Linear-probe accuracy on known quantities: score diff, possession, field position,
  time left. Probe accuracy on *unpredictable* details should be low; that is what
  JEPA is supposed to discard.
- Downstream WP log loss vs training step. Watch for the "representation laziness"
  failure mode (no collapse, but the useful state is missing).

## 4. Trading layer

- Signal: model WP − market-implied WP (mid price, and executable bid/ask).
- Execution model: cross the spread at the quoted ask/bid, size capped by visible
  depth, Kalshi taker fee, and a **latency buffer** between when a play's information
  would really be available to us and the quote we trade against.
- Strategy is chosen on the validation window only, then run once on test.

### 4b. Rollout-consistency ablation (cross-market)

Idea: if the world model can **sample** full game rollouts, the distribution of
rollouts is a single joint model of every market on the game (moneyline, spreads,
totals, quarters, player props). Pricing every market from the same simulated games
makes them consistent with each other by construction. We then trade where Kalshi's
prices disagree with each other more than our joint distribution allows.

What this needs beyond the core model:
- **Stochasticity.** A standard JEPA predictor is deterministic: it predicts the
  *mean* future latent, not a distribution. Rollouts need a stochastic predictor
  (latent noise variable, mixture density, or diffusion head in latent space) plus a
  **play-outcome decoder** that samples observable outcomes per play (play type,
  ball carrier/target, yards, score, turnover, clock). Player props settle on
  player stats, so the decoder must say *who* got the ball.
- **Autoregressive rollout:** sample a play → update state → re-encode → repeat to
  the end of the game. Run N thousand rollouts per decision point and settle every
  market on each rollout.

How it's evaluated (same protocol as §5):
1. **Market-free consistency baseline first.** Check no-arbitrage relations purely
   inside Kalshi prices: moneyline vs spread ladder, total vs team totals, quarter/half
   winners vs full game, prop ladders (monotonicity). This measures how much
   inconsistency exists *before* any model, and whether it survives fees.
2. **Rollout calibration per market type:** log loss / Brier of rollout-implied
   probabilities for each category on the test window, and the calibration of joint
   events (e.g. P(home wins ∧ over)), which is where single-market models can't help.
3. **Trading:** relative-value trades (long the cheap leg, short the rich leg)
   ranked by model disagreement, with the same fee/latency/depth execution model.

Risk: compounding error. Small per-play biases blow up over ~130 sampled plays, so
we track rollout drift (simulated vs actual distributions of score, play counts and
player stat lines) on validation games.

### 4c. Football analyses from the world model

These use the action-conditioned predictor (ablation 4) plus the WP probe. Each one
reports ΔWP (and Δ expected points) between the actual action and the
counterfactual, with a bootstrap interval over model seeds and over similar
historical situations.

1. **Super Bowl XLIX, 2nd-and-goal at the 1, 0:26 left** (Seahawks vs Patriots,
   Feb 2015). Actual: pass, intercepted. Counterfactual: Marshawn Lynch run. The
   action is (play type = run, rusher = Lynch, run gap). Then extend to a small set of
   other famous decisions.
2. **4th-down policy.** For every 4th down in the test seasons: model ΔWP of go vs
   punt vs FG, compared with what coaches did. Headline: how much WP per season teams
   leave on the table, by team and by game situation. Compared against the nflfastR
   / Ben Baldwin 4th-down model as a sanity check.
3. **Player value.** Swap one player embedding for a replacement-level embedding
   (position mean over low-snap players) and measure the ΔWP over a season's
   plays. This is "WP above replacement" from the world model. Validated by
   correlation with known measures (EPA/play, PFF-style grades where public).

**Honesty caveats, stated in the talk:**
- These are model counterfactuals, not causal estimates. Play calls are confounded by
  game state and defensive alignment, which the model only partly sees.
- Super Bowl XLIX (2014 season) is in the training split. That's acceptable for a
  counterfactual case study but must be said. The 4th-down and player-value results
  are reported on test seasons only.
- Only actions the data describes can be conditioned on (see §2b).

## 5. Validation protocol (non-negotiable)

**Splits are by time, never by play or by game shuffled across seasons.**

| Split | Pretraining & WP | Trading |
|---|---|---|
| Train | seasons 1999–2022 | — |
| Validation | 2023 | Kalshi weeks used for strategy tuning (first ~half of the window) |
| Test (touched once) | 2024–2025 | remaining Kalshi weeks |
| Never used for fitting | 2026 pre-Kalshi weeks are allowed only for fine-tuning, before the trading test window | — |

**Leakage rules**
1. Player priors, team ratings and normalization statistics are computed only from
   data strictly before the game being predicted (rolling, as-of joins).
2. Features from play t use only information available when play t starts: no
   end-of-play fields (yards gained, EPA of play t) in the state for play t.
3. nflverse fields that are themselves model outputs (`wp`, `ep`, `epa`, `vegas_wp`)
   are never inputs to the WP head. EPA of *past* plays is allowed in history tokens
   and is flagged as an ablation: its EP model was fit on all seasons, so it carries
   mild look-ahead.
4. The pregame spread used is the closing line (known at kickoff), not anything later.
5. Market alignment: a play's timestamp (`time_of_day`, UTC) plus a latency buffer
   (start at 10–30 s, swept as a sensitivity) decides which quote we may trade. We
   never trade at a quote earlier than the information we use.
6. Kalshi settlement and final-score data are only used as labels.
7. Hyperparameters, early stopping and strategy thresholds are chosen on validation.
   Test results are reported once. Every run is logged, including failures.

**Statistics**
- Plays within a game are correlated. All CIs are **game-level block bootstrap**.
- WP metrics: log loss, Brier, ECE + reliability curves, sliced by quarter and score
  margin.
- Trading metrics: PnL after fees, per-game PnL distribution, Sharpe across games,
  turnover, max drawdown. Report the number of independent games, which will be small
  (see §7).
- Baselines are given the same features and the same tuning budget as our model.

## 6. Milestones (72-hour schedule)

| Window | Work |
|---|---|
| H0–H8 | Kalshi extract + summary stats (`docs/DATA.md`). PBP + participation + FTN into Drive. Feature/token builder with leakage checks. Baselines (LR, LightGBM, nflfastR WP). |
| H8–H30 | JEPA v0 training on Colab GPU. Collapse metrics. Anti-collapse ablations (EMA+SG / VICReg / SIGReg / none), multiple seeds. |
| H30–H48 | Context and horizon ablations. Action-conditioned predictor. WP probe vs baselines on test. |
| H48–H62 | Football analyses (§4c). Kalshi calibration comparison and simple backtest. |
| H62–H72 | Figures, slides, dry run. |

Original milestone list:

1. **Data** — Kalshi NFL extract on Azure (in progress). nflverse PBP into Drive.
   `docs/DATA.md` with counts.
2. **Baselines** — logistic regression, LightGBM, and nflfastR WP on 2024–25 test.
   Market-implied WP on the Kalshi games. Align plays ↔ quotes.
3. **JEPA v0** — game-state + play-history tokens, EMA+SG. Collapse metrics dashboard.
4. **Anti-collapse ablations** — VICReg, SIGReg (LeWM). Pick the winner on validation.
5. **Context ablations** — player/team tokens, multi-horizon. Action conditioning
   as a side experiment.
6. **WP evaluation** on test vs baselines.
7. **Trading backtest** on the Kalshi test window.
8. **Talk.**

## 7. Known risks / open items

- **Small trading sample.** The Kalshi capture covers roughly 4 NFL weeks (~60 games).
  That is enough to *measure* calibration vs the market, but thin for proving a
  profitable strategy. The collector VM is deallocated, so restarting it for the rest
  of the 2026 season and playoffs would roughly double the test set.
- **Timestamp precision.** nflverse `time_of_day` is the play's wall-clock time, with
  roughly second-level accuracy. The market reacts faster than any public feed, which
  is why the latency sweep matters.
- **Live data source** for real trading (not needed for the backtest) is still to be
  chosen.
- The baselines are strong. A null result on WP (JEPA ≈ LightGBM) is a legitimate
  finding; the representation ablations still stand on their own.
