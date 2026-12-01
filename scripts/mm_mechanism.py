"""D96 substitute test (pre-registered in the D96 amendment): does the Kalshi price move back toward nflfastR's Vegas WP
when the two are 3 cents or more apart? Games NOT in the exact-tape sample only.

For each snap, a 1-minute candle that closed at least 10 s after the previous play ended and at least 1 s before the
snap (so the quote is neither stale relative to the previous play nor contaminated by this one). gap = model - mid.
Primary: on snaps with |gap| >= 3c, mean of sign(gap) * (mid one minute later - mid), game-clustered bootstrap.
Secondary: |gap| >= 2c; three minutes later; slope of the one-minute move on the gap over all clean snaps.

    python scripts/mm_mechanism.py <pbp_2026.parquet> <markets_dir> <tape.parquet> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

import season_drift as SD

PBP26, MKT, TAPE, OUT = sys.argv[1:5]
MIN_AFTER = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0   # seconds between the previous play ending and the quote (10 = pre-registered)
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
COLS = ["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day", "end_clock_time", "vegas_home_wp", "result",
        "penalty", "replay_or_challenge", "timeout", "play_type", "touchdown", "interception", "fumble_lost"]
SD.COLS = COLS
pb = pd.concat([SD.fetch(2025).to_pandas(), pl.read_parquet(PBP26, columns=COLS).to_pandas()], ignore_index=True)
pb = pb.dropna(subset=["time_of_day", "vegas_home_wp", "result"]).sort_values(["game_id", "play_id"])
pb["t"] = pd.to_datetime(pb.time_of_day, utc=True, format="ISO8601").astype("int64") / 1e9
pb["e"] = pd.to_datetime(pb.end_clock_time, utc=True, format="ISO8601", errors="coerce").astype("int64") / 1e9
pb.loc[pb.end_clock_time.isna(), "e"] = np.nan
kc = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
kc = kc[(kc.yes_ask_close >= kc.yes_bid_close) & (kc.yes_bid_close > 0) & (kc.yes_ask_close < 1)].sort_values("end_ts")
kc["mid"] = (kc.yes_bid_close + kc.yes_ask_close) / 2
tape_tickers = set(pd.read_parquet(TAPE, columns=["ticker"]).ticker.unique())
teams = set(pb.home_team) | set(pb.away_team)


def split_codes(code):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


kmap = {}
for tk in kc.ticker.unique():
    m = re.match(r"KXNFLGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", tk)
    ah = split_codes(m.group(4)) if m else None
    if ah and ALIAS.get(m.group(5), m.group(5)) == ah[1]:
        kmap[(f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}", ah[0], ah[1])] = tk
rows, skipped_tape = [], 0
for gid, g in pb.groupby("game_id"):
    r0 = g.iloc[0]
    tk = kmap.get((r0.game_date, r0.away_team, r0.home_team))
    if tk is None:
        continue
    if tk in tape_tickers:
        skipped_tape += 1
        continue
    c = kc[kc.ticker == tk]
    if len(c) < 60:
        continue
    ce, cm = c.end_ts.values.astype(float), c.mid.values
    pos = {int(x): k for k, x in enumerate(ce)}
    t, e, F = g.t.values, g.e.values, g.vegas_home_wp.values
    # exploratory robustness (added after the primary result): was the previous play one whose final ruling can arrive late?
    special = ((g.penalty.fillna(0) == 1) | (g.replay_or_challenge.fillna(0) == 1) | (g.timeout.fillna(0) == 1) | g.play_type.isna() | (g.play_type == "no_play")
               | (g.touchdown.fillna(0) == 1) | (g.interception.fillna(0) == 1) | (g.fumble_lost.fillna(0) == 1)).values
    last_gap = np.nan
    for i in range(1, len(g)):
        prev_end = e[i - 1] if np.isfinite(e[i - 1]) else t[i - 1] + 8
        k = np.searchsorted(ce, t[i] - 1, side="right") - 1          # last candle closing >= 1 s before the snap
        if k < 0 or ce[k] < prev_end + MIN_AFTER:
            last_gap = np.nan
            continue
        k1, k3 = pos.get(int(ce[k]) + 60), pos.get(int(ce[k]) + 180)
        if k1 is None:
            continue
        rows.append((gid, F[i] - cm[k], cm[k1] - cm[k], (cm[k3] - cm[k]) if k3 is not None else np.nan, bool(special[i - 1]), last_gap))
        last_gap = F[i] - cm[k]
D = pd.DataFrame(rows, columns=["game_id", "gap", "d1", "d3", "prev_special", "prev_gap"])
print(f"{len(D):,} clean snaps in {D.game_id.nunique()} games (tape games excluded: {skipped_tape})")
rng = np.random.default_rng(0)
g = D.game_id.values
ug = np.unique(g)
idx = {u: np.where(g == u)[0] for u in ug}
picks = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(2000)]
rep = {"n_snaps": int(len(D)), "n_games": int(len(ug)), "tape_games_excluded": skipped_tape, "tests": {}}
s = np.sign(D.gap.values)
for name, thr, col in (("PRIMARY |gap|>=3c, 1 min", 0.03, "d1"), ("|gap|>=2c, 1 min", 0.02, "d1"), ("|gap|>=5c, 1 min", 0.05, "d1"), ("|gap|>=3c, 3 min", 0.03, "d3")):
    m = (np.abs(D.gap.values) >= thr) & np.isfinite(D[col].values)
    v = np.where(m, s * D[col].values, np.nan) * 100
    bs = [np.nanmean(v[p]) for p in picks]
    rep["tests"][name] = {"n": int(m.sum()), "games": int(len(np.unique(g[m]))), "mean_move_toward_model_cents": float(np.nanmean(v)),
                          "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "mean_abs_gap_cents": float(100 * np.abs(D.gap.values[m]).mean())}
    r = rep["tests"][name]
    print(f"{name:26s} n={r['n']:6,} ({r['games']} games)  mean |gap| {r['mean_abs_gap_cents']:.1f}c  move toward model {r['mean_move_toward_model_cents']:+.2f}c [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]")
print("-- exploratory robustness (not pre-registered)")
rep["robustness"] = {}
persist = np.isfinite(D.prev_gap.values) & (np.sign(D.prev_gap.values) == s) & (np.abs(D.prev_gap.values) >= 0.03)
for name, extra in (("previous play ordinary (no penalty, review, timeout, score or turnover)", ~D.prev_special.values),
                    ("previous play had a penalty, review, timeout, score or turnover", D.prev_special.values),
                    ("gap of 3c+ already present at the previous snap, same sign", persist),
                    ("ordinary previous play AND gap already present", persist & ~D.prev_special.values)):
    m = (np.abs(D.gap.values) >= 0.03) & extra
    v = np.where(m, s * D.d1.values, np.nan) * 100
    bs = [np.nanmean(v[p]) for p in picks]
    rep["robustness"][name] = {"n": int(m.sum()), "mean_move_toward_model_cents": float(np.nanmean(v)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    print(f"{name:70s} n={m.sum():6,}  {np.nanmean(v):+.2f}c [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
x, y = D.gap.values, D.d1.values
slope = lambda p: float(np.cov(x[p], y[p])[0, 1] / np.var(x[p]))
bs = [slope(p) for p in picks]
rep["slope_1min_move_on_gap"] = {"slope": slope(np.arange(len(D))), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
print("slope of the 1-minute move on the gap:", round(rep["slope_1min_move_on_gap"]["slope"], 4), [round(v, 4) for v in rep["slope_1min_move_on_gap"]["ci95"]])
json.dump(rep, open(OUT, "w"), indent=1)
