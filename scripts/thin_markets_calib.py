"""D95 test 1: are Kalshi's other NFL markets (spreads, totals, first-half winner, anytime-touchdown props) mispriced by
price level? Hourly bid/ask candles over the last 8 hours before close for a per-game sample of liquid settled markets
(scripts/fetch_thin_markets.py). For each series and price bucket: how often YES won vs the mid, and the average result
of taking liquidity (buy YES at the ask / buy NO at the bid), net of the taker fee 0.07 p (1-p), held to settlement.
Bootstrap clustered by game (event). Descriptive; no model.

    python scripts/thin_markets_calib.py <dir with thin_candles_1h.parquet> <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

D, OUT = sys.argv[1:3]
c = pd.read_parquet(f"{D}/thin_candles_1h.parquet")
for k in ("bid", "ask", "volume"):
    c[k] = pd.to_numeric(c[k], errors="coerce")
c = c[(c.ask >= c.bid) & (c.bid > 0) & (c.ask < 1) & (c.volume > 0) & c.result.isin(["yes", "no"])].copy()
c["y"] = (c.result == "yes").astype(float)
c["mid"] = (c.bid + c.ask) / 2
fee = lambda p: 0.07 * p * (1 - p)
edges = [0, 0.05, 0.15, 0.35, 0.65, 0.85, 0.95, 1.0]
rep = {}
rng = np.random.default_rng(0)
for s, x in c.groupby("series"):
    x = x.reset_index(drop=True)
    y, mid, ask, bid = x.y.values, x.mid.values, x.ask.values, x.bid.values
    b = np.digitize(mid, edges[1:-1])
    ev = x.event.values
    ue = np.unique(ev)
    idx = {u: np.where(ev == u)[0] for u in ue}
    picks = [np.concatenate([idx[u] for u in rng.choice(ue, len(ue))]) for _ in range(500)]
    by, bn = y - ask - fee(ask), (1 - y) - (1 - bid) - fee(bid)
    r = {"n_obs": int(len(x)), "n_markets": int(x.ticker.nunique()), "n_games": int(len(ue)), "median_spread_cents": float(100 * np.median(ask - bid)),
         "mean_spread_cents": float(100 * (ask - bid).mean()), "buckets": []}
    print(f"\n== {s}: {r['n_obs']:,} hourly quotes, {r['n_markets']:,} markets, {r['n_games']} games, median spread {r['median_spread_cents']:.0f}c, mean {r['mean_spread_cents']:.1f}c")
    print("   mid bucket     n   mean_mid  YES_won  won-mid [95% CI]          buy YES@ask net          buy NO@bid net")
    for k in range(len(edges) - 1):
        m = b == k
        if m.sum() < 150:
            continue
        def ci(v):
            bs = [v[p][b[p] == k].mean() for p in picks if (b[p] == k).any()]
            return [float(v[m].mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        row = {"lo": edges[k], "hi": edges[k + 1], "n": int(m.sum()), "mean_mid": float(mid[m].mean()), "yes_won": float(y[m].mean()),
               "won_minus_mid": ci(y - mid), "buy_yes_net": ci(by), "buy_no_net": ci(bn)}
        r["buckets"].append(row)
        f = lambda v: f"{100*v[0]:+5.1f}c [{100*v[1]:+5.1f}, {100*v[2]:+5.1f}]"
        print(f"   {edges[k]:.2f}-{edges[k+1]:.2f}  {m.sum():6,}   {row['mean_mid']:.3f}    {row['yes_won']:.3f}   {f(row['won_minus_mid'])}   {f(row['buy_yes_net'])}   {f(row['buy_no_net'])}")
    rep[s] = r
json.dump(rep, open(OUT, "w"), indent=1)
