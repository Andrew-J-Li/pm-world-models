"""D94 gate 2 / D95: simulated passive quoting on the Kalshi NFL game market, with and without a model fair value.

Data: exact top-of-book tape (about one snapshot per second, with sizes, last trade price and cumulative volume) for the
home-team market of 49 games (2026 weeks 2-5), and nflverse snap and play-end times. One contract per order.

Quoting windows: quotes are posted 3 s after the previous play ended (at most 40 s before the snap) and cancelled 1 s
before the snap, so they never rest through a play. The 'through' variants leave them up until the play has ended, to
show what not pulling costs. Knowing the snap time and the previous play's result within 3 s is OPTIMISTIC: we have no
live feed.

Policies:
  touch        join the market's best bid and best ask
  fair h       quote floor(F - h) / ceil(F + h) around F = nflfastR Vegas WP for the coming snap (h = 1, 2, 3 cents),
               never crossing the market
  touch+filter join the touch only on the side the model agrees with (bid only if F >= mid + 2c, ask only if F <= mid - 2c)

Fills (conservative; our order was never really in the book):
  a resting buy at B fills if a trade prints below B; or prints at B when B improved the market bid at posting (price
  priority); or the market's best bid falls below B while B was at or behind the touch (the level in front of us was
  consumed or pulled); or the market's ask comes down to B. Sells mirror this.

Results per fill, in cents: edge vs the mid at the fill; markout = mid 10 s and 60 s later and at the start of the next
quoting window (after the play), relative to the fill price, signed so positive is good for us; and held to settlement.
Net figures subtract an ASSUMED maker fee of 0.0175 p (1 - p) (to be verified against Kalshi's schedule).
Game-clustered bootstrap.

    python scripts/mm_sim.py <pbp_2026.parquet> <tape.parquet> <out.json>
"""
import json
import math
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

PBP, TAPE, OUT = sys.argv[1:4]
DELAY = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0   # seconds after the previous play ended before we can quote
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
mfee = lambda p: 0.0175 * p * (1 - p)

pb = pl.read_parquet(PBP, columns=["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day", "end_clock_time", "vegas_home_wp", "result"]).to_pandas()
pb = pb.dropna(subset=["time_of_day", "vegas_home_wp", "result"])
pb = pb[pb.result != 0].sort_values(["game_id", "play_id"])
pb["t"] = pd.to_datetime(pb.time_of_day, utc=True, format="ISO8601").astype("int64") / 1e9
pb["e"] = pd.to_datetime(pb.end_clock_time, utc=True, format="ISO8601", errors="coerce").astype("int64") / 1e9
pb.loc[pb.end_clock_time.isna(), "e"] = np.nan
tape = pd.read_parquet(TAPE)
tape = tape[tape.yes_bid.between(0.01, 0.99) & tape.yes_ask.between(0.01, 0.99) & (tape.yes_ask > tape.yes_bid)].copy()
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

POL = [("touch", None, False), ("touch, left up through the play", None, True), ("fair ±1c", 0.01, False), ("fair ±2c", 0.02, False), ("fair ±3c", 0.03, False),
       ("fair ±2c, left up through the play", 0.02, True), ("touch + model filter", "filter", False)]
fills = {p[0]: [] for p in POL}
windows = {p[0]: 0 for p in POL}
n_games = 0
for gid, g in pb.groupby("game_id"):
    r0 = g.iloc[0]
    tk = kmap.get((r0.game_date, r0.away_team, r0.home_team))
    if tk is None:
        continue
    q = tape[tape.ticker == tk].sort_values("ts")
    if len(q) < 500:
        continue
    n_games += 1
    ts, bid, ask, last, vol = q.ts.values, q.yes_bid.values, q.yes_ask.values, q["last"].values, q.volume.values
    mid = (bid + ask) / 2
    traded = np.r_[False, np.diff(vol) > 0]
    y = float(r0.result > 0)
    t, e, F = g.t.values, g.e.values, g.vegas_home_wp.values
    mid_at = lambda x: mid[min(max(np.searchsorted(ts, x, side="right") - 1, 0), len(ts) - 1)]
    for i in range(1, len(g)):
        prev_end = e[i - 1] if np.isfinite(e[i - 1]) else t[i - 1] + 8
        w0 = max(prev_end + DELAY, t[i] - 40)
        if t[i] - 1 - w0 < 3:
            continue
        nxt = (e[i] if np.isfinite(e[i]) else t[i] + 8) + 3          # start of the next quoting window
        for name, h, through in POL:
            w1 = (nxt - 3) if through else (t[i] - 1)
            a0 = np.searchsorted(ts, w0, side="right") - 1
            a1 = np.searchsorted(ts, w1, side="right")
            if a0 < 0 or a1 - a0 < 2 or ts[a0] < w0 - 30:
                continue
            mb, ma = bid[a0], ask[a0]
            m0 = (mb + ma) / 2
            if h is None:
                B, A = mb, ma
            elif h == "filter":
                B = mb if F[i] >= m0 + 0.02 else None
                A = ma if F[i] <= m0 - 0.02 else None
            else:
                B = min(math.floor((F[i] - h) * 100 + 1e-9) / 100, round(ma - 0.01, 2))
                A = max(math.ceil((F[i] + h) * 100 - 1e-9) / 100, round(mb + 0.01, 2))
            windows[name] += 1
            sl = slice(a0 + 1, a1)
            for side, P in (("buy", B), ("sell", A)):
                if P is None or not (0.01 <= P <= 0.99):
                    continue
                if side == "buy":
                    prio = P > mb + 1e-9
                    hit = (traded[sl] & ((last[sl] < P - 1e-9) | (prio & (np.abs(last[sl] - P) < 1e-9)))) | (ask[sl] <= P + 1e-9) | ((bid[sl] < P - 1e-9) & (P <= mb + 1e-9))
                else:
                    prio = P < ma - 1e-9
                    hit = (traded[sl] & ((last[sl] > P + 1e-9) | (prio & (np.abs(last[sl] - P) < 1e-9)))) | (bid[sl] >= P - 1e-9) | ((ask[sl] > P + 1e-9) & (P >= ma - 1e-9))
                k = np.argmax(hit) if hit.any() else -1
                if k < 0:
                    continue
                tf = ts[a0 + 1 + k]
                s = 1.0 if side == "buy" else -1.0
                fills[name].append((gid, s * (mid[a0 + 1 + k] - P), s * (mid_at(tf + 10) - P), s * (mid_at(tf + 60) - P), s * (mid_at(nxt) - P), s * (y - P), mfee(P)))

rng = np.random.default_rng(0)
rep = {"n_games": n_games, "delay_s": DELAY, "policies": {}}
print(f"{n_games} games, quotes posted {DELAY:.0f} s after the previous play ended")
print(f"{'policy':38s} fills/game  fill%win | edge vs mid at fill | markout 10s          | markout 60s          | after the play       | to settlement, net of assumed maker fee")
for name, _, _ in POL:
    f = fills[name]
    if len(f) < 30:
        print(f"{name:38s} too few fills ({len(f)})")
        continue
    g = np.array([x[0] for x in f])
    M = np.array([x[1:] for x in f], dtype=float) * 100
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    picks = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000)]
    def ci(v):
        bs = [v[p].mean() for p in picks]
        return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    r = {"fills": len(f), "fills_per_game": len(f) / n_games, "fill_rate_per_window": len(f) / max(windows[name], 1), "edge_at_fill": ci(M[:, 0]), "markout_10s": ci(M[:, 1]),
         "markout_60s": ci(M[:, 2]), "markout_after_play": ci(M[:, 3]), "settlement": ci(M[:, 4]), "settlement_net_fee": ci(M[:, 4] - M[:, 5]),
         "markout_after_play_net_fee": ci(M[:, 3] - M[:, 5])}
    rep["policies"][name] = r
    c = lambda v: f"{v[0]:+5.2f} [{v[1]:+5.2f},{v[2]:+5.2f}]"
    print(f"{name:38s} {r['fills_per_game']:7.1f}   {100 * r['fill_rate_per_window']:5.1f}%  | {c(r['edge_at_fill'])} | {c(r['markout_10s'])} | {c(r['markout_60s'])} | {c(r['markout_after_play'])} | {c(r['settlement_net_fee'])}")
json.dump(rep, open(OUT, "w"), indent=1)
