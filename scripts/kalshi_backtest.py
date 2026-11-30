"""S3 (D39/D40): calibration vs Kalshi, plus a hold-to-settlement taker backtest.

WP models: features MLP (D37 config, hidden 256 / dropout 0.1), trained 1999-2024 with
2025 used for early stopping, so 2026 is never used for fitting. S3b variant: the same
without the Vegas spread/total features.

Market: Kalshi KXNFLGAME home-team yes bid/ask (last quote at or before t), from the
compact quote file built by scripts/extract_kalshi_ml.py.

Alignment: a play's information is available at its `time_of_day` (UTC wall clock,
start of play) + latency L. We only trade the quote at that time, never earlier.
Fee per contract: ceil(7 * p * (1-p)) cents (Kalshi taker, rounded up per order).
Strategy: at each play, if model - ask > theta, buy YES at ask; if bid - model > theta,
buy NO at (1 - bid). 1 contract per signal, held to settlement.
theta in {0.02 .. 0.12}, L in {5, 15, 30} s, chosen on weeks 2-3 (max total PnL),
then weeks 4-5 tested once.

    colab exec -s cpu -f scripts/kalshi_backtest.py --env QUOTES=/content/kalshi_ml_quotes.parquet
"""

import datetime as dt
import itertools
import json
import math
import os
import re
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nflreadpy", "polars", "pyarrow"], check=True)
sys.path.insert(0, "/content")
import nflreadpy as nfl  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from mlp_probe import train_mlp  # noqa: E402

QUOTES = os.environ.get("QUOTES", "/content/kalshi_ml_quotes.parquet")
OUT = os.environ.get("OUT", "/content/work/results/eval/kalshi_backtest.json")
NOVEGAS = [f for f in F.FEATURES if f not in ("spread_line", "total_line", "spread_x_time_frac")]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS", "LV": "LV"}
MON = {"SEP": 9, "OCT": 10, "NOV": 11}
TUNE_WEEKS, TEST_WEEKS = (2, 3), (4, 5)


def fee(p):
    return math.ceil(round(7 * p * (1 - p), 6)) / 100.0


def fit_models():
    st = {s: F.load_states([s]) for s in range(1999, 2026)}
    tr = pl.concat([st[s] for s in range(1999, 2025)])
    va = st[2025]
    rng = np.random.default_rng(0)
    sub = rng.choice(tr.height, min(1_000_000, tr.height), replace=False)
    models = {}
    for name, cols in (("mlp_features", F.FEATURES), ("mlp_no_vegas", NOVEGAS)):
        X = tr.select(cols).to_numpy().astype(np.float64)
        y = tr["label"].to_numpy()
        pred, vll, ep = train_mlp(X[sub], y[sub], va.select(cols).to_numpy().astype(np.float64),
                                  va["label"].to_numpy(), hidden=256, drop=0.1, wd=1e-4)
        models[name] = (pred, cols, vll)
        print(name, "val(2025) ll", round(vll, 4), "epochs", ep, flush=True)
    return models


def split_codes(code, teams):
    for i in (2, 3):
        a, h = code[:i], code[i:]
        a, h = ALIAS.get(a, a), ALIAS.get(h, h)
        if a in teams and h in teams:
            return a, h
    return None


def wp_test_no_vegas():
    """S3b on the standard WP split (train 1999-2022, val 2023, test 2024-25)."""
    st = {k: F.load_states(F.SPLITS[k]) for k in ("train", "val", "test")}
    rng = np.random.default_rng(0)
    sub = rng.choice(st["train"].height, min(1_000_000, st["train"].height), replace=False)
    preds = {}
    for name, cols in (("mlp_features", F.FEATURES), ("mlp_no_vegas", NOVEGAS)):
        X = {k: st[k].select(cols).to_numpy().astype(np.float64) for k in st}
        y = {k: st[k]["label"].to_numpy() for k in st}
        pred, _, _ = train_mlp(X["train"][sub], y["train"][sub], X["val"], y["val"], hidden=256, drop=0.1, wd=1e-4)
        preds[name] = pred(X["test"])
    te = st["test"]
    return M.evaluate(te["label"].to_numpy(), preds, te["game_id"].to_numpy(), qtr=te["qtr"].to_numpy(), n_boot=500)


def main():
    s3b = wp_test_no_vegas()
    print("S3B_WP_TEST", {k: round(v["log_loss"], 4) for k, v in s3b["models"].items()}, s3b["log_loss_diff_ci95"], flush=True)
    models = fit_models()
    pbp = F.load_pbp([2026])
    st26 = F.build_state(pbp).with_columns(pl.col("play_id").cast(pl.Int64))
    meta = (pbp.select(["game_id", "play_id", "week", "home_team", "away_team", "game_date", "time_of_day"])
            .with_columns(pl.col("play_id").cast(pl.Int64)))
    st26 = st26.drop(["week", "time_of_day"]).join(meta, on=["game_id", "play_id"], how="inner")
    teams = set(st26["home_team"].unique().to_list()) | set(st26["away_team"].unique().to_list())
    for name, (pred, cols, _) in models.items():
        st26 = st26.with_columns(pl.Series(name, pred(st26.select(cols).to_numpy().astype(np.float64))))
    q = pd.read_parquet(QUOTES)
    q["event"] = q["ticker"].str.rsplit("-", n=1).str[0]
    q["side"] = q["ticker"].str.rsplit("-", n=1).str[1]
    # map Kalshi events -> nflverse games
    games = st26.select(["game_id", "home_team", "away_team", "game_date", "week"]).unique().to_pandas()
    emap = {}
    for ev in q["event"].unique():
        m = re.match(r"KXNFLGAME-26([A-Z]{3})(\d\d)([A-Z]+)$", ev)
        if not m:
            continue
        ah = split_codes(m.group(3), teams)
        if not ah:
            continue
        cand = games[(games.away_team == ah[0]) & (games.home_team == ah[1])]
        if len(cand) == 1:
            home_side = [s for s in q.loc[q.event == ev, "side"].unique() if ALIAS.get(s, s) == ah[1]]
            if home_side:
                emap[cand.iloc[0].game_id] = f"{ev}-{home_side[0]}"
    print("mapped games:", len(emap), flush=True)
    df = st26.filter(pl.col("game_id").is_in(list(emap)) & pl.col("time_of_day").is_not_null()).to_pandas()
    df["home_ticker"] = df["game_id"].map(emap)
    df["t_ms"] = pd.to_datetime(df["time_of_day"], utc=True, format="ISO8601").astype("int64") // 1_000_000
    qq = q[q.ticker.isin(df.home_ticker.unique())].sort_values("ts_ms")

    def attach(lat_s):
        d = df.copy()
        d["t_q"] = d["t_ms"] + int(lat_s * 1000)
        d = d.sort_values("t_q")
        out = pd.merge_asof(d, qq[["ticker", "ts_ms", "yes_bid", "yes_ask"]].rename(columns={"ticker": "home_ticker"}),
                            left_on="t_q", right_on="ts_ms", by="home_ticker", direction="backward")
        out = out[(out.t_q - out.ts_ms <= 60_000) & out.yes_bid.between(0.01, 0.99) & out.yes_ask.between(0.01, 0.99)]
        out["mid"] = (out.yes_bid + out.yes_ask) / 2
        return out

    report = {"mapped_games": len(emap), "model_val2025_ll": {k: v[2] for k, v in models.items()},
              "s3b_wp_test_2024_25": s3b}
    # ---- calibration: model vs market mid on in-game states (L = 0)
    c0 = attach(0)
    for wk_name, wks in (("tune_w2-3", TUNE_WEEKS), ("test_w4-5", TEST_WEEKS)):
        c = c0[c0.week.isin(wks)]
        preds = {"kalshi_mid": c.mid.clip(0.01, 0.99).to_numpy()}
        for name in models:
            preds[name] = c[name].to_numpy()
        preds["blend_50_50"] = 0.5 * preds["kalshi_mid"] + 0.5 * preds["mlp_features"]
        report[f"calibration_{wk_name}"] = M.evaluate(c.label.to_numpy(), preds, c.game_id.to_numpy(),
                                                       qtr=c.qtr.to_numpy(), n_boot=500)
        print(wk_name, {k: round(v["log_loss"], 4) for k, v in report[f"calibration_{wk_name}"]["models"].items()},
              "n_games", c.game_id.nunique(), flush=True)

    # ---- backtest
    def run(d, model, theta):
        buy = d[model] - d.yes_ask > theta
        sell = d.yes_bid - d[model] > theta
        pnl_yes = d.label - d.yes_ask - d.yes_ask.map(fee)
        pnl_no = (1 - d.label) - (1 - d.yes_bid) - (1 - d.yes_bid).map(fee)
        pnl = np.where(buy, pnl_yes, 0.0) + np.where(sell, pnl_no, 0.0)
        per_game = pd.Series(pnl, index=d.game_id.values).groupby(level=0).sum()
        return float(pnl.sum()), int(buy.sum() + sell.sum()), per_game

    bt = {}
    for model in models:
        grid = []
        for L, th in itertools.product((5, 15, 30), (0.02, 0.04, 0.06, 0.08, 0.10, 0.12)):
            d = attach(L)
            tot, n, _ = run(d[d.week.isin(TUNE_WEEKS)], model, th)
            grid.append({"L": L, "theta": th, "pnl": tot, "trades": n})
        best = max(grid, key=lambda g: g["pnl"])
        d = attach(best["L"])
        tot, n, pg = run(d[d.week.isin(TEST_WEEKS)], model, best["theta"])
        rng = np.random.default_rng(0)
        boots = [pg.sample(len(pg), replace=True, random_state=int(rng.integers(1e9))).sum() for _ in range(2000)]
        bt[model] = {"tune_grid": grid, "selected": best,
                     "test": {"pnl_usd_per_contract_unit": tot, "trades": n, "games": int(len(pg)),
                              "pnl_per_trade": tot / n if n else None,
                              "game_bootstrap_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                              "per_game": pg.round(4).to_dict()}}
        print("BACKTEST", model, "selected", best, "test pnl", round(tot, 2), "trades", n,
              bt[model]["test"]["game_bootstrap_ci95"], flush=True)
    report["backtest"] = bt
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(report, open(OUT, "w"), indent=1, default=str)
    print("KALSHI_DONE", OUT)


if __name__ == "__main__":
    main()
