"""D63: markets as win-probability models, scored on identical plays with our models.

Sources (never pooled): Kalshi tape bid/ask (exact, 2026 wk2-5), Kalshi 1-min candlestick
mid (approximate), Polymarket 1-min price (approximate). Models: features MLP with and
without market inputs (frozen D37 config, train 1999-2022, early stop 2023),
nflfastR home_wp / vegas_home_wp. Home-win label; ties dropped.

    colab exec -s cpu -f scripts/market_accuracy.py --env NFLVERSE_DIR=... --env MKT_DIR=/content/markets
"""

import json
import os
import re
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nflreadpy"], check=True)
sys.path.insert(0, "/content")
import nflreadpy as nfl  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from mlp_probe import train_mlp  # noqa: E402

MKT = os.environ.get("MKT_DIR", "/content/markets")
OUT = os.environ.get("OUT", "/content/work/results/eval/market_accuracy.json")
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
MAX_AGE = 120  # seconds


def split_codes(code, teams):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


def asof(df_t, df_v, t, max_age):
    """value of the last observation at or before t (seconds), if fresher than max_age."""
    i = np.searchsorted(df_t, t, side="right") - 1
    out = np.full(len(t), np.nan)
    ok = i >= 0
    age = np.full(len(t), np.inf)
    age[ok] = t[ok] - df_t[i[ok]]
    good = ok & (age <= max_age)
    out[good] = df_v[i[good]]
    return out


def main():
    # ---- models (frozen protocol)
    st = {k: F.load_states(F.SPLITS[k]) for k in ("train", "val")}
    rng = np.random.default_rng(0)
    sub = rng.choice(st["train"].height, min(1_000_000, st["train"].height), replace=False)
    models = {}
    for name, cols in (("MLP no-market", F.FEATURES_NOVEGAS), ("MLP with-market", F.FEATURES)):
        X = {k: st[k].select(cols).to_numpy().astype(np.float64) for k in st}
        pred, vll, _ = train_mlp(X["train"][sub], st["train"]["label"].to_numpy()[sub], X["val"], st["val"]["label"].to_numpy(),
                                 hidden=256, drop=0.1, wd=1e-4)
        models[name] = (pred, cols, vll)
    teams_nick = dict(zip(*nfl.load_teams().select("team_abbr", "team_nick").to_pandas().T.values))
    rep = {"model_val_2023": {k: v[2] for k, v in models.items()}}
    # ---- market series
    kc = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
    kc["mid"] = (kc.yes_bid_close + kc.yes_ask_close) / 2
    kc = kc[kc.mid.between(0.005, 0.995) & (kc.yes_ask_close >= kc.yes_bid_close)].sort_values("end_ts")
    pm = pd.read_parquet(f"{MKT}/polymarket_prices_1m.parquet").sort_values("ts")
    tape = pd.read_parquet(f"{MKT}/kalshi_ml_quotes.parquet")
    tape = tape[tape.yes_bid.between(0.01, 0.99) & tape.yes_ask.between(0.01, 0.99)].copy()
    tape["mid"] = (tape.yes_bid + tape.yes_ask) / 2
    tape["ts"] = tape.ts_ms // 1000
    tape = tape.sort_values("ts")
    for season in (2025, 2026):
        pbp = F.load_pbp([season])
        s = F.build_state(pbp).with_columns(pl.col("play_id").cast(pl.Int64))
        meta = pbp.select("game_id", pl.col("play_id").cast(pl.Int64), "home_team", "away_team", "game_date", "home_wp",
                          "vegas_home_wp", "week")
        s = s.drop(["week"]).join(meta, on=["game_id", "play_id"], how="inner").filter(pl.col("time_of_day").is_not_null())
        df = s.to_pandas()
        df["t"] = pd.to_datetime(df.time_of_day, utc=True, format="ISO8601").astype("int64") // 10**9
        for name, (pred, cols, _) in models.items():
            df[name] = pred(df[cols].to_numpy().astype(np.float64))
        teams = set(df.home_team) | set(df.away_team)
        # Kalshi ticker -> (game, home side)
        kmap = {}
        for tk in set(kc.ticker) | set(tape.ticker):
            m = re.match(r"KXNFLGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", tk)
            if not m:
                continue
            ah = split_codes(m.group(4), teams)
            if not ah:
                continue
            date = f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}"
            side = ALIAS.get(m.group(5), m.group(5))
            if side == ah[1]:
                kmap[(date, ah[0], ah[1])] = tk
        df["k_ticker"] = [kmap.get((d, a, h)) for d, a, h in zip(df.game_date, df.away_team, df.home_team)]
        df["kalshi_candle"] = np.nan
        df["kalshi_tape"] = np.nan
        df["polymarket"] = np.nan
        for tk, idx in df.groupby("k_ticker").groups.items():
            c = kc[kc.ticker == tk]
            if len(c):
                df.loc[idx, "kalshi_candle"] = asof(c.end_ts.values, c.mid.values, df.loc[idx, "t"].values, 60)
            q = tape[tape.ticker == tk]
            if len(q):
                df.loc[idx, "kalshi_tape"] = asof(q.ts.values, q.mid.values, df.loc[idx, "t"].values, MAX_AGE)
        for gid, idx in df.groupby("game_id").groups.items():
            p = pm[pm.game_id == gid]
            if not len(p):
                continue
            home_nick = teams_nick.get(df.loc[idx[0], "home_team"])
            ph = p[p.outcome == home_nick]
            if len(ph):
                df.loc[idx, "polymarket"] = asof(ph.ts.values, ph.price.values, df.loc[idx, "t"].values, MAX_AGE)
        y = df.label.values
        cov = {c: {"games": int(df.loc[df[c].notna(), "game_id"].nunique()), "plays": int(df[c].notna().sum())}
               for c in ("kalshi_candle", "kalshi_tape", "polymarket")}
        rep[f"coverage_{season}"] = cov
        base = ["MLP no-market", "MLP with-market", "home_wp", "vegas_home_wp"]

        def score(cols, mask, label):
            mask = mask & df[cols].notna().all(axis=1).values
            if mask.sum() < 100:
                return None
            preds = {c: np.clip(df.loc[mask, c].values.astype(float), 1e-6, 1 - 1e-6) for c in cols}
            r = M.evaluate(y[mask], preds, df.loc[mask, "game_id"].values, n_boot=500)
            r["label"] = label
            return r
        allm = np.ones(len(df), bool)
        rep[f"{season}_candle_vs_models"] = score(["kalshi_candle"] + base, allm, "Kalshi candle mid vs models, plays with a fresh candle")
        rep[f"{season}_poly_vs_models"] = score(["polymarket"] + base, allm, "Polymarket vs models, plays with a fresh price")
        rep[f"{season}_all_sources"] = score(["kalshi_candle", "polymarket"] + base, allm, "identical plays, both markets fresh")
        if season == 2026:
            rep["2026_tape_vs_candle_vs_models"] = score(["kalshi_tape", "kalshi_candle"] + base, allm, "tape games (wk 2-5)")
            m = df.kalshi_tape.notna() & df.kalshi_candle.notna()
            d = (df.loc[m, "kalshi_candle"] - df.loc[m, "kalshi_tape"]).abs()
            rep["candle_approximation_check"] = {"plays": int(m.sum()), "games": int(df.loc[m, "game_id"].nunique()),
                                                 "mean_abs_diff": float(d.mean()), "median_abs_diff": float(d.median()),
                                                 "p95_abs_diff": float(d.quantile(0.95)),
                                                 "corr": float(np.corrcoef(df.loc[m, "kalshi_candle"], df.loc[m, "kalshi_tape"])[0, 1])}
        for k in [k for k in rep if k.startswith(str(season)) or k == "candle_approximation_check"]:
            r = rep[k]
            if r and "models" in r:
                print("MKT", k, r["n_games"], "games", r["n_plays"], "plays", {c: round(v["log_loss"], 4) for c, v in r["models"].items()}, flush=True)
            elif r:
                print("MKT", k, r, flush=True)
        print("COVER", season, cov, flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=1, default=str)
    print("MKT_DONE", OUT)


if __name__ == "__main__":
    main()
