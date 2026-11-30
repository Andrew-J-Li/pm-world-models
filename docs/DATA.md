# Data catalog

What every dataset contains, which dates it covers, how many samples it has, and
where it lives. Numbers are measured, not estimated, unless marked *(est.)*.
Machine-readable profiles: `docs/data_profile/*.json`. Profiling scripts:
`scripts/profile_nflverse.py`, `scripts/summarize_kalshi_nfl.py`.

Last updated: 2026-11-30.

---

## 1. nflverse (football)

Source: nflverse via `nflreadpy`, fetched 2026-11-30 by `scripts/fetch_nflverse.py`.
Storage: Google Drive `MyDrive/pm-world-models/data/nflverse/`, containing
`pbp/pbp_{1999..2026}.parquet`, `ftn_charting`, `injuries` (94,586 rows, 2009–2026),
`schedules`, `rosters_weekly`, `player_stats_week`, `players`, `participation`
(.parquet), and `manifest.json`. Nothing is stored on the local machine.

### 1.1 Summary

| Table | Rows | Cols | Seasons | Notes |
|---|---:|---:|---|---|
| Play-by-play | 1,310,674 (1,266,856 with a play type) | 372 | 1999 – 2026 wk 12 | 7,451 games |
| Schedules | 7,548 games | 46 | 1999 – 2026 | dates 1999-09-12 → 2027-01-10 (future 2026 games incl.) |
| Participation | 478,989 plays | 27 | 2016 – 2025 | **not yet available for 2026** |
| FTN charting | 213,692 plays | 28 | 2022 – 2026 | |
| Player stats (weekly) | 488,532 | 150 | 1999 – 2026 | 11,690 distinct players |
| Rosters (weekly) | 935,653 | 36 | 2002 – 2026 | |
| Players (master) | 26,512 | 39 | — | IDs, positions, draft info |
| Injury reports | ~4.5–6.2k / season (2026: 3,834 so far) | 16 | 2009 – 2026 | report_status Out/Doubtful/Questionable, practice status |

### 1.2 Play-by-play per season

| Season | Games (REG + POST) | Plays | First → last date |
|---|---|---:|---|
| 1999 | 258 (247 + 11) | 42,391 | 1999-09-12 → 2000-01-30 |
| 2000 | 257 (246 + 11) | 41,479 | 2000-09-03 → 2001-01-28 |
| 2013 | 267 (256 + 11) | 46,752 | 2013-09-05 → 2014-02-02 |
| 2014 | 267 (256 + 11) | 46,236 | 2014-09-04 → 2015-02-01 |
| 2015 | 267 (256 + 11) | 46,722 | 2015-09-10 → 2016-02-07 |
| 2023 | 285 (272 + 13) | 48,222 | 2023-09-07 → 2024-02-11 |
| 2024 | 285 (272 + 13) | 48,046 | 2024-09-05 → 2025-02-09 |
| 2025 | 285 (272 + 13) | 47,326 | 2025-09-04 → 2026-02-08 |
| 2026 | 178 (178 + 0) | 30,153 | 2026-09-09 → 2026-11-29 (through week 12) |

All 28 seasons are in `docs/data_profile/nflverse.json` → `pbp.per_season`.

Play types (all seasons): pass 536,288 · run 394,360 · no_play 121,238 · kickoff
74,794 · punt 67,081 · extra_point 32,006 · field_goal 28,509 · qb_kneel 10,491 ·
qb_spike 2,062.

### 1.3 Field coverage (share of non-null over *all* plays, so pass-only fields top out near the pass share ≈ 0.4)

| Field | 1999 | 2005 | 2006 | 2011 | 2016 | 2026 |
|---|---|---|---|---|---|---|
| time_of_day (UTC wall clock) | 0.00 | 0.97 | 0.97 | 0.97 | 0.99 | 1.00 |
| pass_length / air_yards | 0.00 | 0.00 | 0.36–0.38 | 0.39–0.40 | 0.41 | 0.38–0.39 |
| run_gap | 0.21 | 0.22 | 0.23 | 0.23 | 0.21 | 0.22 |
| xpass | 0.00 | 0.79 | 0.78 | 0.78 | 0.79 | 0.78 |
| spread_line, epa | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Implications:
- **Pass depth/location and air yards only exist from 2006.** Action conditioning on
  pass depth therefore trains on 2006+.
- `time_of_day` (needed to align with Kalshi quotes) is missing for 1999–2004. That
  doesn't matter, since Kalshi data is 2026 only.

### 1.4 Participation coverage by season (share of all plays)

| Field | 2016–17 | 2018–22 | 2023–25 |
|---|---|---|---|
| offense_players / defense_players (22 IDs) | 1.00 | 1.00 | 1.00 |
| offense_personnel, defenders_in_box | 0.76 / 0.74 | 0.76 / 0.74 | 1.00 |
| offense_formation | 0.72 | 0.72–0.73 | 0.80 |
| defense_man_zone_type | 0.00 | 0.38–0.39 | 1.00 |
| defense_coverage_type | 0.00 | 0.38–0.39 | 0.49 |
| route, was_pressure | 0.37–0.39 | 0.36–0.39 | 1.00 |
| time_to_throw | 0.38–0.40 | 0.38–0.39 | 0.43–0.44 |

Coverage types (2016–2025): COVER_1 45,902 · COVER_3 44,096 · COVER_2 25,747 ·
COVER_4 19,202 · COVER_6 10,196 · COVER_0 6,866 · 2_MAN 6,134 · COMBO 1,746 ·
COVER_9 1,354 · PREVENT 431 · BLOWN 101 · null 317,214.

So **defensive coverage is usable for 2018–2025** (pass plays only).

### 1.5 FTN charting coverage

2022: 41,643 plays · 2023: 48,225 · 2024: 48,031 · 2025: 47,316 · 2026: 28,477.
`is_play_action`, `is_rpo`, `is_screen_pass`, `is_motion` and `n_blitzers` are 100%
populated in every season. `read_thrown` is 47% in 2022, 100% after.

### 1.6 Injuries

- Weekly injury reports: rows per season 2009: 4,821 … 2024: 6,215, 2025: 6,068,
  2026: 3,834 (in progress).
- In-game: 874 plays in 2024 whose `desc` contains "injured".

---

## 2. Kalshi NFL tape

Source: teammate's Kalshi WebSocket collector. Storage: Azure storage account
`kalshiobfdfaed53` (centralus), container `tape`.

### 2.1 Raw capture (all sports, before filtering)

- The whole storage account holds 3.13 TB in 4,754,496 blobs (Azure metrics,
  2026-11-30), which includes crypto, commodities and Polymarket.
- `raw/regime=football/` (order book deltas, snapshots, tickers, trades, lifecycle)
  and `trades/regime=football/` both contain **every sport** despite the name: NFL,
  NCAAF, MLB, NPB, KBO, tennis, WNBA, soccer and more.
- **Dates (hourly partitions, UTC):**

| Dates | Hours |
|---|---|
| 2026-09-15 | 20:00–23:00 (4 h) |
| 2026-09-16 → 2026-10-08 | full days (24 h each; trades missing one hour on 10-08) |
| 2026-10-09 | 00:00–19:00 (20 h) |
| *gap* 2026-10-09 20:00 → 2026-11-17 08:00 | collector off |
| 2026-11-17 | 08:00–23:00 (16 h) |
| 2026-11-18 | 00:00–05:00 (6 h) |

- Example sizes: order books ≈ 235–650 MB/hour, trades ≈ 4–12 MB/hour (gzip JSONL,
  5-minute files).
- NFL messages are 10–50% of messages depending on the hour (higher on game days).

### 2.2 NFL-only extract — `tape/nfl/`

Completed 2026-11-30. 1,195 / 1,195 source hours, 0 failures (filter 84 min after an
orjson restart). 13,524 output files. Summary from `scripts/summarize_kalshi_nfl.py`;
full tables in `docs/data_profile/kalshi/{categories,series,games}.csv` and
`summary.json`. Logs and scripts are in `tape/nfl/_logs/`.

**Coverage:** every category has data from **2026-09-15 20:35 UTC → 2026-11-18 05:26 UTC**,
within the capture hours in §2.1 (598 hours with data; nothing during the Oct 9 → Nov 17
gap).

**By category** (trades stream; contracts = Kalshi `count_fp`; notional = contracts × price paid by the taker side; spread = median yes ask − yes bid over `ticker` messages, in $):

| Category | Markets (orderbook) | Trades | Contracts | Notional | Median spread | Orderbook size (gz) |
|---|---:|---:|---:|---:|---:|---:|
| moneyline (KXNFLGAME) | 212 | 6,922,158 | 1,161.1 M | $523.6 M | $0.01 | 1.8 GB |
| spread | 8,312 | 2,998,613 | 387.5 M | $190.5 M | $0.13 | 14.7 GB |
| player_prop | 27,740 | 3,637,458 | 407.8 M | $132.6 M | $0.07 | 19.2 GB |
| total | 10,457 | 1,771,813 | 224.7 M | $112.7 M | $0.10 | 13.8 GB |
| team_future | 2,840 | 272,757 | 84.4 M | $21.9 M | $0.02 | 3.9 GB |
| period_winner | 2,025 | 529,733 | 40.1 M | $17.0 M | $0.05 | 2.8 GB |
| other (see note) | 12,677 | 131,442 | 22.6 M | $7.5 M | $0.10 | 4.0 GB |
| team_prop | 3,713 | 171,195 | 8.8 M | $4.0 M | $0.19 | 1.5 GB |
| player_future | 3,066 | 88,401 | 21.0 M | $3.8 M | $0.09 | 2.3 GB |
| offseason (draft & player moves: `KXNFLDRAFT*`, `KXNEXTTEAMNFL`) | 1,432 | 24,986 | 3.2 M | $0.9 M | $0.05 | 0.3 GB |
| game_other | 567 | 23,805 | 0.8 M | $0.3 M | $0.12 | 0.3 GB |

Total ≈ $1.02 B notional and ≈ 16.6 M trades. The orderbook stream holds ≈ 2.2 B messages
(mostly `orderbook_delta`) in ≈ 64 GB gzip.

Note: `other` = 92 series my category rules didn't match, mostly player-prop variants
(`KXNFLESCALATOR*`, `KXNFLLADDER*`), `KXNFLMATCHUP`, survivor-style
(`KXNFLLASTTOLOSE`), overtime/tie, and season novelty markets. It is not used for WP
work; refine the rules if those markets are needed.

**Games (moneyline events):** 106 distinct `KXNFLGAME` events traded in the capture.
**49 games kicked off inside the Sep 15 → Oct 9 window**: all of week 2 (Sep 17–21,
16 games), week 3 (Sep 24–28, 16), week 4 (Oct 1–5, 16), and week 5's Thursday game
(Oct 8). These have in-game trading (median 98,168 trades per game, minimum 28,037).
The other 57 events are later games with pre-game trading only (traded during the
window or on Nov 17–18). Per-event first/last timestamps and stats are in
`docs/data_profile/kalshi/games.csv`.

Kalshi split for trading work (D7): weeks 2–3 (32 games) = tuning, weeks 4–5 (17
games) = test.

Layout:
```
tape/nfl/{orderbook,trades}/category={moneyline,spread,total,period_winner,
          player_prop,team_prop,player_future,team_future,game_other,offseason,
          other,_control}/dt=YYYY-MM-DD/hh=HH/part-00000.jsonl.gz
tape/nfl/_manifest/{stream}/dt=/hh=.json   per-hour input/output counts
tape/nfl/_summary/{summary.json,categories.csv,series.csv,games.csv}
```
Each kept line is byte-identical to the source line.

Message schema (Kalshi WS v2): `{"recv_ns", "worker", "msg": {"type", "sid",
"seq", "msg": {...}}}` with types `orderbook_snapshot`, `orderbook_delta`
(price_dollars, delta_fp, side), `ticker` (yes_bid/ask, sizes, volume, open
interest), `trade` (yes/no price, count_fp, taker_side), `market_lifecycle_v2`.

---

## 3. Polymarket sports tape

- `tape/polymarket/regime=sports/`: 2026-09-16 → 2026-10-09, hourly, ≈ 640 MB/hour.
  The token map (`control/polymarket-sports.json`) has 95,612 tokens.
- **No NFL markets**: 0 tokens tagged nfl / american football, and 0 questions naming
  NFL teams. Mostly soccer (91,628 tokens tagged soccer) plus tennis. Not used.
  Left untouched and kept separate from Kalshi.
