"""Review-5 check (D92): do Kalshi 1-minute candles still match the exact bid/ask tape on late, close plays, where prices
move most? Same alignment as scripts/final_markets.py (last candle / quote at or before the snap). 2026 weeks 2-5.

    python scripts/tape_candle_q4.py <pbp_2026.parquet> <markets_dir> <tape.parquet> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

PBP, MKT, TAPE, OUT = sys.argv[1:5]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def asof(ts, v, t, max_age):
    i = np.searchsorted(ts, t, side="right") - 1
    out = np.full(len(t), np.nan)
    ok = i >= 0
    age = np.where(ok, t - ts[np.maximum(i, 0)], np.inf)
    good = ok & (age <= max_age)
    out[good] = v[i[good]]
    return out


def split_codes(code, teams):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


pr = pd.read_parquet("results/eval/final_preds_2026.parquet")
meta = pl.read_parquet(PBP, columns=["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day"]).with_columns(pl.col("play_id").cast(pl.Int64)).to_pandas()
df = pr.merge(meta, on=["game_id", "play_id"], how="inner").dropna(subset=["time_of_day"])
df["t"] = pd.to_datetime(df.time_of_day, utc=True, format="ISO8601").astype("int64") // 10**9
kc = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
kc["mid"] = (kc.yes_bid_close + kc.yes_ask_close) / 2
kc = kc[kc.mid.between(0.005, 0.995) & (kc.yes_ask_close >= kc.yes_bid_close)].sort_values("end_ts")
tape = pd.read_parquet(TAPE)
tape = tape[tape.yes_bid.between(0.01, 0.99) & tape.yes_ask.between(0.01, 0.99)].copy()
tape["mid"] = (tape.yes_bid + tape.yes_ask) / 2
tape["ts"] = tape.ts_ms // 1000
tape = tape.sort_values("ts")
teams = set(df.home_team) | set(df.away_team)
kmap = {}
for tk in set(kc.ticker) | set(tape.ticker):
    m = re.match(r"KXNFLGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", tk)
    ah = split_codes(m.group(4), teams) if m else None
    if ah and ALIAS.get(m.group(5), m.group(5)) == ah[1]:
        kmap[(f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}", ah[0], ah[1])] = tk
df["k"] = [kmap.get((d, a, h)) for d, a, h in zip(df.game_date, df.away_team, df.home_team)]
df["candle"], df["tape"] = np.nan, np.nan
for tk, idx in df.groupby("k").groups.items():
    c, q = kc[kc.ticker == tk], tape[tape.ticker == tk]
    if len(c):
        df.loc[idx, "candle"] = asof(c.end_ts.values, c.mid.values, df.loc[idx, "t"].values, 60)
    if len(q):
        df.loc[idx, "tape"] = asof(q.ts.values, q.mid.values, df.loc[idx, "t"].values, 120)
d = df.dropna(subset=["candle", "tape"])
ll = lambda y, p: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(p, 1e-6, 1 - 1e-6)))
rep = {}
for name, mask in (("all", np.ones(len(d), bool)), ("q4_close", ((d.qtr >= 4) & d.home_wp.between(0.2, 0.8)).values), ("q4", (d.qtr >= 4).values)):
    x = d[mask]
    y, g = x.label.values.astype(float), x.game_id.values
    dl = ll(y, x.candle.values) - ll(y, x.tape.values)
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(0)
    bs = [dl[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(1000)]
    rep[name] = {"n_plays": int(len(x)), "n_games": int(len(ug)), "ll_candle": float(ll(y, x.candle.values).mean()), "ll_tape": float(ll(y, x.tape.values).mean()),
                 "candle_minus_tape": [float(dl.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                 "mean_abs_price_gap_cents": float(100 * np.abs(x.candle.values - x.tape.values).mean()),
                 "ll_gru": float(ll(y, x.sequence.values).mean()), "ll_vegas_wp": float(ll(y, x.vegas_home_wp.values).mean())}
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep[name].items()})
json.dump(rep, open(OUT, "w"), indent=1)
