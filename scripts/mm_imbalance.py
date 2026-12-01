"""D98: large-tick check. In a book whose spread is pinned at one tick, the standard signal is top-of-book imbalance
I = bid size / (bid size + ask size). Does it predict the next move of the Kalshi NFL game price, and does joining the
touch only on the heavy side change the market-making result?

Exact tape, 49 games, quoting windows between plays (10 s after a play to 1 s before the snap), one observation per
window taken at its start, spread = 1 cent only. Reported: the mid's move to the end of the window by imbalance
quintile; and per-fill markouts (conservative fills, as scripts/mm_sim.py) for: join both sides; bid only when I >= 0.7 /
ask only when I <= 0.3; and the opposite (lean against the imbalance). Game-clustered bootstrap.

    python scripts/mm_imbalance.py <pbp_2026.parquet> <tape.parquet> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

PBP, TAPE, OUT = sys.argv[1:4]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
pb = pl.read_parquet(PBP, columns=["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day", "end_clock_time", "result"]).to_pandas()
pb = pb.dropna(subset=["time_of_day", "result"])
pb = pb[pb.result != 0].sort_values(["game_id", "play_id"])
pb["t"] = pd.to_datetime(pb.time_of_day, utc=True, format="ISO8601").astype("int64") / 1e9
pb["e"] = pd.to_datetime(pb.end_clock_time, utc=True, format="ISO8601", errors="coerce").astype("int64") / 1e9
pb.loc[pb.end_clock_time.isna(), "e"] = np.nan
tape = pd.read_parquet(TAPE)
tape = tape[tape.yes_bid.between(0.01, 0.99) & tape.yes_ask.between(0.01, 0.99) & (tape.yes_ask > tape.yes_bid) & (tape.bid_size > 0) & (tape.ask_size > 0)].copy()
tape["ts"] = tape.ts_ms / 1000.0
teams = set(pb.home_team) | set(pb.away_team)


def split_codes(code):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


kmap = {}
for tk in tape.ticker.unique():
    m = re.match(r"KXNFLGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", tk)
    ah = split_codes(m.group(4)) if m else None
    if ah and ALIAS.get(m.group(5), m.group(5)) == ah[1]:
        kmap[(f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}", ah[0], ah[1])] = tk
obs, fills = [], {"both sides": [], "with the imbalance": [], "against the imbalance": []}
for gid, g in pb.groupby("game_id"):
    r0 = g.iloc[0]
    tk = kmap.get((r0.game_date, r0.away_team, r0.home_team))
    if tk is None:
        continue
    q = tape[tape.ticker == tk].sort_values("ts")
    if len(q) < 500:
        continue
    ts, bid, ask, last, bs, as_ = q.ts.values, q.yes_bid.values, q.yes_ask.values, q["last"].values, q.bid_size.values, q.ask_size.values
    tr = np.r_[False, np.diff(q.volume.values) > 0]
    mid = (bid + ask) / 2
    mid_at = lambda x: mid[min(max(np.searchsorted(ts, x, side="right") - 1, 0), len(ts) - 1)]
    t, e = g.t.values, g.e.values
    for i in range(1, len(g)):
        pe = e[i - 1] if np.isfinite(e[i - 1]) else t[i - 1] + 8
        w0, w1 = max(pe + 10, t[i] - 40), t[i] - 1
        if w1 - w0 < 3:
            continue
        a0, a1 = np.searchsorted(ts, w0, side="right") - 1, np.searchsorted(ts, w1, side="right")
        if a0 < 0 or a1 - a0 < 2 or ts[a0] < w0 - 30 or abs((ask[a0] - bid[a0]) - 0.01) > 1e-6:
            continue
        I = bs[a0] / (bs[a0] + as_[a0])
        nxt = (e[i] if np.isfinite(e[i]) else t[i] + 8) + 3
        obs.append((gid, I, 100 * (mid[a1 - 1] - mid[a0]), 100 * (mid_at(nxt) - mid[a0])))
        sl = slice(a0 + 1, a1)
        for side, P in (("buy", bid[a0]), ("sell", ask[a0])):
            hit = ((tr[sl] & (last[sl] < P - 1e-9)) | (ask[sl] <= P + 1e-9) | (bid[sl] < P - 1e-9)) if side == "buy" else \
                  ((tr[sl] & (last[sl] > P + 1e-9)) | (bid[sl] >= P - 1e-9) | (ask[sl] > P + 1e-9))
            if not hit.any():
                continue
            s = 1.0 if side == "buy" else -1.0
            rec = (gid, 100 * s * (mid_at(ts[a0 + 1 + np.argmax(hit)] + 10) - P), 100 * s * (mid_at(nxt) - P))
            fills["both sides"].append(rec)
            heavy = (side == "buy" and I >= 0.7) or (side == "sell" and I <= 0.3)
            light = (side == "buy" and I <= 0.3) or (side == "sell" and I >= 0.7)
            if heavy:
                fills["with the imbalance"].append(rec)
            if light:
                fills["against the imbalance"].append(rec)
O = pd.DataFrame(obs, columns=["game_id", "I", "d_window", "d_after"])
rng = np.random.default_rng(0)
ug = O.game_id.unique()
rep = {"n_windows": int(len(O)), "n_games": int(len(ug)), "corr_imbalance_vs_move_in_window": float(np.corrcoef(O.I, O.d_window)[0, 1]), "quintiles": [], "policies": {}}
print(f"{len(O):,} one-tick-spread windows in {len(ug)} games; corr(imbalance, mid move before the snap) = {rep['corr_imbalance_vs_move_in_window']:+.3f}")
O["q"] = pd.qcut(O.I, 5, labels=False)
for k, x in O.groupby("q"):
    rep["quintiles"].append({"quintile": int(k) + 1, "mean_imbalance": float(x.I.mean()), "mid_move_in_window_cents": float(x.d_window.mean()), "n": int(len(x))})
    print(f"  imbalance quintile {int(k) + 1} (mean I {x.I.mean():.2f}): mid moves {x.d_window.mean():+.3f}c before the snap  (n={len(x):,})")
for name, f in fills.items():
    if len(f) < 30:
        continue
    g = np.array([x[0] for x in f])
    M = np.array([x[1:] for x in f], dtype=float)
    u = np.unique(g)
    idx = {v: np.where(g == v)[0] for v in u}
    picks = [np.concatenate([idx[v] for v in rng.choice(u, len(u))]) for _ in range(1000)]
    ci = lambda v: [float(v.mean()), float(np.percentile([v[p].mean() for p in picks], 2.5)), float(np.percentile([v[p].mean() for p in picks], 97.5))]
    rep["policies"][name] = {"fills": len(f), "fills_per_game": len(f) / len(ug), "markout_10s": ci(M[:, 0]), "markout_after_play": ci(M[:, 1])}
    r = rep["policies"][name]
    print(f"{name:24s} {r['fills_per_game']:5.1f} fills/game   10 s {r['markout_10s'][0]:+.2f}c [{r['markout_10s'][1]:+.2f}, {r['markout_10s'][2]:+.2f}]   after the play {r['markout_after_play'][0]:+.2f}c [{r['markout_after_play'][1]:+.2f}, {r['markout_after_play'][2]:+.2f}]")
json.dump(rep, open(OUT, "w"), indent=1)
