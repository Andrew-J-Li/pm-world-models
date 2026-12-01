"""D95 probe: is the Kalshi NFL game market mispriced by price level (favourite-longshot / tail effects)?

Uses the 1-minute candles directly (each has the market's final result): for every market-minute, the quoted bid and ask
and whether YES won. By price bucket: how often YES won vs the mid, and the average result of TAKING liquidity
(buy YES at the ask, or buy NO by selling at the bid) after the taker fee 0.07 * p * (1 - p) per contract.
Game-clustered bootstrap. Descriptive; no model involved.

    python scripts/market_tails.py <markets_dir> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd

MKT, OUT = sys.argv[1:3]
c = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
c = c[(c.yes_ask_close >= c.yes_bid_close) & (c.yes_bid_close > 0) & (c.yes_ask_close < 1) & c.result.isin(["yes", "no"])].copy()
c["y"] = (c.result == "yes").astype(float)
c["mid"] = (c.yes_bid_close + c.yes_ask_close) / 2
c["game"] = c.ticker.str.extract(r"(KXNFLGAME-\d\d[A-Z]{3}\d\d[A-Z]+)-")[0]
c["season"] = c.ticker.str.extract(r"KXNFLGAME-(\d\d)")[0].astype(int) + 2000
# keep minutes with trading (volume > 0), so quotes are live
c = c[c.volume > 0]
fee = lambda p: 0.07 * p * (1 - p)
edges = [0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 1.0]
c["b"] = pd.cut(c.mid, edges, labels=False, include_lowest=True)
rep = {"n_minutes": int(len(c)), "n_games": int(c.game.nunique()), "seasons": sorted(int(s) for s in c.season.unique()), "buckets": []}
rng = np.random.default_rng(0)
games = c.game.unique()
gi = {g: np.where(c.game.values == g)[0] for g in games}
picks = [np.concatenate([gi[g] for g in rng.choice(games, len(games))]) for _ in range(500)]
y, mid, ask, bid, b = c.y.values, c.mid.values, c.yes_ask_close.values, c.yes_bid_close.values, c.b.values
buy_yes = y - ask - fee(ask)            # per contract, held to settlement
buy_no = (1 - y) - (1 - bid) - fee(bid)
print(f"{len(c):,} market-minutes with volume, {len(games)} games, seasons {rep['seasons']}")
print("bucket (mid)      n_min  games  mean_mid  YES_won   won-mid [95% CI]        buyYES@ask net [CI]        buyNO@bid net [CI]")
for k in range(len(edges) - 1):
    m = b == k
    if m.sum() < 200:
        continue
    def ci(x):
        bs = [x[p][b[p] == k].mean() for p in picks]
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    d = y - mid
    r = {"lo": edges[k], "hi": edges[k + 1], "n_minutes": int(m.sum()), "n_games": int(c.game[m].nunique()), "mean_mid": float(mid[m].mean()), "yes_won": float(y[m].mean()),
         "won_minus_mid": [float(d[m].mean()), *ci(d)], "buy_yes_net": [float(buy_yes[m].mean()), *ci(buy_yes)], "buy_no_net": [float(buy_no[m].mean()), *ci(buy_no)],
         "mean_spread": float((ask[m] - bid[m]).mean())}
    rep["buckets"].append(r)
    f = lambda v: f"{100*v[0]:+.2f}c [{100*v[1]:+.2f}, {100*v[2]:+.2f}]"
    print(f"{edges[k]:.2f}-{edges[k+1]:.2f}  {m.sum():8,}  {r['n_games']:5}   {r['mean_mid']:.3f}    {r['yes_won']:.3f}   {f(r['won_minus_mid'])}   {f(r['buy_yes_net'])}   {f(r['buy_no_net'])}")
json.dump(rep, open(OUT, "w"), indent=1)
