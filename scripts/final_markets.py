"""D78 descriptive add-on: the three final candidates vs Kalshi and Polymarket on identical 2026 plays.

Uses the saved per-play predictions (results/eval/final_preds_2026.parquet; one-shot final test, D78) and the
market series with the D63 alignment rule: last quote or completed 1-min candle at or before the snap
(candles <=60 s old, Polymarket and tape <=120 s). Sources are never pooled. Paired game bootstrap
vs the market in each table. Descriptive only (no selection, no Holm claim).

    PYTHONPATH=. python scripts/final_markets.py <pbp_2026.parquet> <markets_dir> <tape.parquet> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, ".")
from nflwm import metrics as M  # noqa: E402

PBP, MKT, TAPE, OUT = sys.argv[1:5]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
NICK = {"ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers", "CHI": "Bears", "CIN": "Bengals",
        "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers", "HOU": "Texans", "IND": "Colts",
        "JAX": "Jaguars", "KC": "Chiefs", "LA": "Rams", "LAC": "Chargers", "LV": "Raiders", "MIA": "Dolphins", "MIN": "Vikings",
        "NE": "Patriots", "NO": "Saints", "NYG": "Giants", "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks",
        "SF": "49ers", "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders"}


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


def main():
    pr = pd.read_parquet("results/eval/final_preds_2026.parquet")
    meta = pl.read_parquet(PBP, columns=["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day"]).with_columns(
        pl.col("play_id").cast(pl.Int64)).to_pandas()
    df = pr.merge(meta, on=["game_id", "play_id"], how="inner").dropna(subset=["time_of_day"])
    df["t"] = pd.to_datetime(df.time_of_day, utc=True, format="ISO8601").astype("int64") // 10**9
    kc = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
    kc["mid"] = (kc.yes_bid_close + kc.yes_ask_close) / 2
    kc = kc[kc.mid.between(0.005, 0.995) & (kc.yes_ask_close >= kc.yes_bid_close)].sort_values("end_ts")
    pm = pd.read_parquet(f"{MKT}/polymarket_prices_1m.parquet").sort_values("ts")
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
    df["k_ticker"] = [kmap.get((d, a, h)) for d, a, h in zip(df.game_date, df.away_team, df.home_team)]
    for c in ("kalshi_candle", "kalshi_tape", "polymarket"):
        df[c] = np.nan
    for tk, idx in df.groupby("k_ticker").groups.items():
        c = kc[kc.ticker == tk]
        if len(c):
            df.loc[idx, "kalshi_candle"] = asof(c.end_ts.values, c.mid.values, df.loc[idx, "t"].values, 60)
        q = tape[tape.ticker == tk]
        if len(q):
            df.loc[idx, "kalshi_tape"] = asof(q.ts.values, q.mid.values, df.loc[idx, "t"].values, 120)
    for gid, idx in df.groupby("game_id").groups.items():
        p = pm[(pm.game_id == gid) & (pm.outcome == NICK.get(df.loc[idx[0], "home_team"]))]
        if len(p):
            df.loc[idx, "polymarket"] = asof(p.ts.values, p.price.values, df.loc[idx, "t"].values, 120)
    y = df.label.values
    models = ["sequence", "simple", "jepa", "baseline", "vegas_home_wp"]
    rep = {"n_plays_with_preds": int(len(df)), "coverage": {c: {"games": int(df.loc[df[c].notna(), "game_id"].nunique()),
                                                                "plays": int(df[c].notna().sum())} for c in ("kalshi_candle", "kalshi_tape", "polymarket")}}

    def score(cols, label):
        mask = df[cols].notna().all(axis=1).values
        preds = {c: np.clip(df.loc[mask, c].values.astype(float), 1e-6, 1 - 1e-6) for c in cols}
        r = M.evaluate(y[mask], preds, df.loc[mask, "game_id"].values, n_boot=1000)
        r["label"] = label
        print("MKT", label, r["n_games"], "games", r["n_plays"], "plays", {k: round(v["log_loss"], 4) for k, v in r["models"].items()}, flush=True)
        return r
    rep["candle"] = score(["kalshi_candle"] + models, "Kalshi 1-min candle mid vs final candidates")
    rep["polymarket"] = score(["polymarket"] + models, "Polymarket vs final candidates")
    rep["tape"] = score(["kalshi_tape"] + models, "Kalshi exact bid/ask (weeks 2-5) vs final candidates")
    json.dump(rep, open(OUT, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
