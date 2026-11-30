# Teammate's prior work on the Kalshi tape (survey, 2026-11-30)

Read-only survey of `kalshiobfdfaed53/tape/{scripts,control,study,research,derived}`.

## What exists
- **Football panels (NFL + NCAAF pooled):** `extract_ob.py`, `build_*panel.py`,
  `make_gframe*.py`, `subsec1–5.py`. These do sub-second microstructure / lead-lag on
  each game's densest 4.5 h window. Their football sample was 58 NCAAF + 14 NFL games,
  all in September.
- **MLB:** most of the trading code (`jtrade*`, `jedge*`, `jmaker*`, `joint*`,
  `fit_gamestate`, `gumbo_backfill`, `map_games`). `scripts/settle.json` holds
  18,802 MLB settlements and **no NFL**.
- **Crypto:** quoter order logs (`derived/orders/`), BTC model studies (`research/`).
- The scripts import a `sim` / `tools` package (order-book replay, panel builders) that
  is **not** in the container, so they can't be run as they stand.

## Reused in this project
- **Ticker parsing:** `^(KX[A-Z0-9]+)-([0-9A-Z]+)-(.+)$` gives (series, game code,
  outcome). NFL game codes look like `26SEP28PHICHI` (no kickoff time). Sort
  chronologically by parsing the date, because a plain string sort puts OCT before SEP.
  Filter by *game code*, not by a ticker list: an earlier ticker list silently dropped
  every half, quarter and prop market.
- **Fees:** taker fee = 7·p·(1−p) ¢ per contract (football multiplier 1.0), rounded
  **up** per order. Maker fee is 0 except on `quadratic_with_maker_fees` series.
- **Their cost estimate for football:** 0.69¢ half-spread + 0.36¢ fee ≈ 1.05¢ one
  way, ≈ 2.1¢ round trip.
- **Leakage protocol:** game-disjoint, time-ordered folds; train / select / holdout;
  shuffled-within-game and predict-the-past controls; a causal recompute of features
  from the raw tape diffed against the panel (`lookahead.py`). Never cast timestamps to
  float32 (≈128 s resolution). Never use a backward `merge_asof` across markets.

## Their findings (football)
- Sub-second lead-lag edge ≈ 0.85¢ gross, but **negative after fees** (−0.80¢ net),
  roughly breakeven only at extreme prices. A passive exit filled 3–6% → strategy
  abandoned. Implication for us: **microstructure edges are already ruled out**, so we
  target slower, model-based mispricing (minutes, not milliseconds).
- Quote age: moneyline median 0.23 s, totals 1.98 s, spreads 2.85 s.
- There are ~14 spread markets per game for every moneyline market. Pooling them
  drowned the moneyline signal, so we analyze each category separately.

## Data-quality caveats for the tape
- `raw/regime=football/` contains 897 non-football series (unknown series default to
  "football"). Our filter handles this.
- Prices are decimal-dollar **strings**. Parse explicitly (a string-concat bug once
  produced all-NaN targets).
- Trade side labels were found inverted at one point. Use `taker_side` /
  `taker_outcome_side` and verify against the price response.
- A tape audit (2026-11-18, 45 min window) matched replay vs snapshot 99.98%. The
  failures were in NBA, tennis and soccer, not NFL.
- A market whose first record is a delta can't be anchored until its first snapshot,
  so order-book replay must start at a snapshot.
- The control catalog `markets-football.json` (built ~2026-09-15) lists 143 KXNFL*
  series / 10,916 tickers and 32 KXNFLGAME games open at that time.
