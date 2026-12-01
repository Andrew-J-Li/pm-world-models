"""D95 follow-up: nflfastR's Vegas-anchored win probability is as accurate as the market. Does trading on it pay?

Taker rule, per snap: buy the home side if model p - ask - fee > m, buy the away side if bid - fee - model p > m
(fee = 0.07 p (1-p) per contract), hold to settlement. m in {2, 5, 10} cents. Per-contract result with a game-clustered
bootstrap. Three price alignments:
  before   last 1-minute Kalshi candle that closed at or before the snap. Flatters the model: the quote can be up to a
           minute old and may not yet include the previous play, which the model already knows.
  after    first candle that closes after the snap (within 60 s). Closer to what could be traded, but can include the
           play itself.
  tape     exact bid/ask at the snap, 2026 weeks 2-5 only (49 games). The clean one.
Also: log loss of the model vs the Kalshi mid on the same snaps. Descriptive; nflfastR's model is external and unfitted here.

    python scripts/vegas_wp_edge.py <pbp_2026.parquet> <games.parquet> <markets_dir> <tape.parquet> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

import season_drift as SD

PBP26, GAMES, MKT, TAPE, OUT = sys.argv[1:6]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
fee = lambda p: 0.07 * p * (1 - p)
COLS = ["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day", "vegas_home_wp", "home_wp", "result", "qtr"]

SD.COLS = COLS
pb = pd.concat([SD.fetch(2025).to_pandas(), pl.read_parquet(PBP26, columns=COLS).to_pandas()], ignore_index=True)
pb = pb.dropna(subset=["time_of_day", "vegas_home_wp", "result"])
pb = pb[pb.result != 0]
pb["t"] = pd.to_datetime(pb.time_of_day, utc=True, format="ISO8601").astype("int64") // 10**9
pb["y"] = (pb.result > 0).astype(float)
kc = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
kc = kc[(kc.yes_ask_close >= kc.yes_bid_close) & (kc.yes_bid_close > 0) & (kc.yes_ask_close < 1)].sort_values("end_ts")
tape = pd.read_parquet(TAPE)
tape = tape[tape.yes_bid.between(0.01, 0.99) & tape.yes_ask.between(0.01, 0.99) & (tape.yes_ask >= tape.yes_bid)].copy()
tape["ts"] = tape.ts_ms / 1000.0
tape = tape.sort_values("ts")
teams = set(pb.home_team) | set(pb.away_team)


def split_codes(code):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


kmap = {}
for tk in set(kc.ticker) | set(tape.ticker):
    m = re.match(r"KXNFLGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", tk)
    ah = split_codes(m.group(4)) if m else None
    if ah and ALIAS.get(m.group(5), m.group(5)) == ah[1]:
        kmap[(f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}", ah[0], ah[1])] = tk
pb["k"] = [kmap.get((d, a, h)) for d, a, h in zip(pb.game_date, pb.away_team, pb.home_team)]
for c in ("b_bid", "b_ask", "a_bid", "a_ask", "t_bid", "t_ask"):
    pb[c] = np.nan
for tk, idx in pb.groupby("k").groups.items():
    t = pb.loc[idx, "t"].values
    c = kc[kc.ticker == tk]
    if len(c):
        i = np.searchsorted(c.end_ts.values, t, side="right") - 1
        ok = (i >= 0) & (t - c.end_ts.values[np.maximum(i, 0)] <= 60)
        pb.loc[idx[ok], "b_bid"], pb.loc[idx[ok], "b_ask"] = c.yes_bid_close.values[i[ok]], c.yes_ask_close.values[i[ok]]
        j = np.searchsorted(c.end_ts.values, t, side="right")
        ok = (j < len(c)) & (c.end_ts.values[np.minimum(j, len(c) - 1)] - t <= 60)
        pb.loc[idx[ok], "a_bid"], pb.loc[idx[ok], "a_ask"] = c.yes_bid_close.values[j[ok]], c.yes_ask_close.values[j[ok]]
    q = tape[tape.ticker == tk]
    if len(q):
        i = np.searchsorted(q.ts.values, t, side="right") - 1
        ok = (i >= 0) & (t - q.ts.values[np.maximum(i, 0)] <= 120)
        pb.loc[idx[ok], "t_bid"], pb.loc[idx[ok], "t_ask"] = q.yes_bid.values[i[ok]], q.yes_ask.values[i[ok]]
rng = np.random.default_rng(0)
rep = {}
ll = lambda y, p: -(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))
for name, pre in (("before", "b"), ("after", "a"), ("tape", "t")):
    d = pb.dropna(subset=[f"{pre}_bid", f"{pre}_ask"])
    p, y, bid, ask, g = d.vegas_home_wp.values, d.y.values, d[f"{pre}_bid"].values, d[f"{pre}_ask"].values, d.game_id.values
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    picks = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000)]
    dl = ll(y, p) - ll(y, (bid + ask) / 2)
    r = {"n_snaps": int(len(d)), "n_games": int(len(ug)), "ll_model": float(ll(y, p).mean()), "ll_mid": float(ll(y, (bid + ask) / 2).mean()),
         "ll_model_minus_mid": [float(dl.mean()), float(np.percentile([dl[k].mean() for k in picks], 2.5)), float(np.percentile([dl[k].mean() for k in picks], 97.5))],
         "mean_abs_gap_cents": float(100 * np.abs(p - (bid + ask) / 2).mean()), "rules": {}}
    print(f"\n== {name}: {len(d):,} snaps, {len(ug)} games | log loss model {r['ll_model']:.4f} vs mid {r['ll_mid']:.4f} (Δ {dl.mean():+.4f} [{r['ll_model_minus_mid'][1]:+.4f}, {r['ll_model_minus_mid'][2]:+.4f}]) | mean |model − mid| {r['mean_abs_gap_cents']:.1f}c")
    buy_home = p - ask - fee(ask)
    buy_away = bid - fee(bid) - p
    pnl_home = y - ask - fee(ask)
    pnl_away = (1 - y) - (1 - bid) - fee(bid)
    for m in (0.02, 0.05, 0.10):
        sig_h, sig_a = buy_home > m, buy_away > m
        pnl = np.where(sig_h, pnl_home, np.where(sig_a, pnl_away, np.nan))
        sig = sig_h | sig_a
        if sig.sum() < 30:
            continue
        bs = [np.nanmean(pnl[k]) for k in picks if np.isfinite(pnl[k]).any()]
        gsig = len(np.unique(g[sig]))
        r["rules"][f"{int(100 * m)}c"] = {"signals": int(sig.sum()), "share_of_snaps": float(sig.mean()), "games_with_signal": int(gsig),
                                           "net_per_contract_cents": [float(100 * np.nanmean(pnl)), float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))],
                                           "win_rate": float((pnl[sig] > 0).mean())}
        v = r["rules"][f"{int(100 * m)}c"]
        print(f"   edge > {int(100 * m):2d}c: {v['signals']:6,} signals ({100 * v['share_of_snaps']:.1f}% of snaps, {gsig} games)  net per contract {v['net_per_contract_cents'][0]:+.2f}c [{v['net_per_contract_cents'][1]:+.2f}, {v['net_per_contract_cents'][2]:+.2f}]  win rate {100 * v['win_rate']:.0f}%")
    rep[name] = r
json.dump(rep, open(OUT, "w"), indent=1)
