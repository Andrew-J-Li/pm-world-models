"""D98: Avellaneda-Stoikov (2008) market making on the Kalshi NFL game market, simulated on the exact tape.

Model (Avellaneda & Stoikov, "High-frequency trading in a limit order book", Quantitative Finance 2008):
  reservation price   r = s - q * gamma * sigma^2 * (T - t)
  total spread        gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
  quotes              r -/+ spread / 2
with s the reference price, q the inventory, gamma the risk aversion, sigma^2 the price variance per unit time, T - t the
time left, and fills arriving at rate A * exp(-k * distance from the reference price).

Here: prices in dollars (a contract pays $1), time in game seconds remaining, 1-cent ticks, one contract per quote,
inventory cap of 20 contracts, quotes never cross the market. sigma^2, A and k are ESTIMATED ON THE FIRST HALF of the games
(by date) and every policy is scored on the SECOND HALF. Fills use the conservative rule of scripts/mm_sim.py.

Policies:
  touch                join the best bid and ask (inventory cap only): the no-model baseline
  AS, s = market mid   gamma in {0.01, 0.03, 0.1, 0.3}; quotes live only between plays (10 s after a play to 1 s before the snap)
  AS continuous        gamma = 0.1, quotes never pulled (the textbook setting)
  AS, s = model        s = nflfastR Vegas WP for the coming snap, between plays

Per game: profit with inventory settled at the final result and marked at the last mid, number of fills, average and
maximum inventory. Per fill: the mid 60 s later relative to the fill price. Maker fee NOT included (shown separately as an
assumption). Game-clustered bootstrap. Simulation only; no orders are placed.

    python scripts/as_sim.py <pbp_2026.parquet> <tape.parquet> <out.json>
"""
import json
import math
import re
import sys

import numpy as np
import pandas as pd
import polars as pl

PBP, TAPE, OUT = sys.argv[1:4]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
QCAP, DELAY = 20, 10.0

pb = pl.read_parquet(PBP, columns=["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day", "end_clock_time", "vegas_home_wp", "result",
                                   "game_seconds_remaining"]).to_pandas()
pb = pb.dropna(subset=["time_of_day", "vegas_home_wp", "result", "game_seconds_remaining"])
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

G = []
for gid, g in pb.groupby("game_id"):
    r0 = g.iloc[0]
    tk = kmap.get((r0.game_date, r0.away_team, r0.home_team))
    if tk is None:
        continue
    q = tape[tape.ticker == tk].sort_values("ts")
    if len(q) < 500:
        continue
    d = {"gid": gid, "date": r0.game_date, "y": float(r0.result > 0), "ts": q.ts.values, "bid": q.yes_bid.values, "ask": q.yes_ask.values, "last": q["last"].values,
         "traded": np.r_[False, np.diff(q.volume.values) > 0], "t": g.t.values, "e": g.e.values, "F": g.vegas_home_wp.values, "gsr": g.game_seconds_remaining.values.astype(float)}
    d["mid"] = (d["bid"] + d["ask"]) / 2
    # quoting windows between plays: (start, end, index of the coming snap)
    W = []
    for i in range(1, len(g)):
        pe = d["e"][i - 1] if np.isfinite(d["e"][i - 1]) else d["t"][i - 1] + 8
        w0, w1 = max(pe + DELAY, d["t"][i] - 40), d["t"][i] - 1
        if w1 - w0 >= 3:
            W.append((w0, w1, i))
    d["W"] = W
    G.append(d)
G.sort(key=lambda d: (d["date"], d["gid"]))
cal, ev = G[: len(G) // 2], G[len(G) // 2:]
print(f"{len(G)} games: {len(cal)} to estimate sigma, A, k ({cal[0]['date']} to {cal[-1]['date']}); {len(ev)} to score ({ev[0]['date']} to {ev[-1]['date']})")


def mid_at(d, x):
    return d["mid"][np.clip(np.searchsorted(d["ts"], x, side="right") - 1, 0, len(d["ts"]) - 1)]


# ---- sigma^2 per game second, from snap-to-snap mid changes
num = den = 0.0
for d in cal:
    m = mid_at(d, d["t"])
    dg = np.maximum(d["gsr"][:-1] - d["gsr"][1:], 0)
    ok = dg > 0
    num += float(((m[1:] - m[:-1])[ok] ** 2).sum())
    den += float(dg[ok].sum())
SIG2 = num / den
# ---- fill rate vs distance from the mid: resting bids n ticks below the best bid, and asks above the best ask
expo, hits = np.zeros(5), np.zeros(5)
dist = [[] for _ in range(5)]
for d in cal:
    ts, bid, ask, last, tr = d["ts"], d["bid"], d["ask"], d["last"], d["traded"]
    for w0, w1, _ in d["W"]:
        a0, a1 = np.searchsorted(ts, w0, side="right") - 1, np.searchsorted(ts, w1, side="right")
        if a0 < 0 or a1 - a0 < 2:
            continue
        sl = slice(a0 + 1, a1)
        m0 = (bid[a0] + ask[a0]) / 2
        for n in range(5):
            for side in (0, 1):
                P = bid[a0] - 0.01 * n if side == 0 else ask[a0] + 0.01 * n
                if not 0.01 <= P <= 0.99:
                    continue
                hit = ((tr[sl] & (last[sl] < P - 1e-9)) | (ask[sl] <= P + 1e-9) | (bid[sl] < P - 1e-9)) if side == 0 else \
                      ((tr[sl] & (last[sl] > P + 1e-9)) | (bid[sl] >= P - 1e-9) | (ask[sl] > P + 1e-9))
                k = np.argmax(hit) if hit.any() else -1
                expo[n] += (ts[a0 + 1 + k] - ts[a0]) if k >= 0 else (ts[a1 - 1] - ts[a0])
                hits[n] += k >= 0
                dist[n].append(abs(m0 - P))
lam = hits / np.maximum(expo, 1)
dd = np.array([np.mean(x) for x in dist])
slope, icpt = np.polyfit(dd, np.log(np.maximum(lam, 1e-9)), 1)
K, A = -slope, math.exp(icpt)
print(f"sigma^2 = {SIG2:.3e} per game second (sd over a full game {math.sqrt(SIG2 * 3600):.2f}); fill rate per second by distance: "
      + ", ".join(f"{100 * x:.1f}c: {l:.4f}" for x, l in zip(dd, lam)) + f"; A = {A:.4f}, k = {K:.0f} per dollar")


def simulate(d, mode, gamma=None, ref="mid", continuous=False):
    ts, bid, ask, last, tr, mid = d["ts"], d["bid"], d["ask"], d["last"], d["traded"], d["mid"]
    if continuous:
        a0 = max(np.searchsorted(ts, d["t"][0], side="right") - 1, 0)
        a1 = np.searchsorted(ts, (d["e"][-1] if np.isfinite(d["e"][-1]) else d["t"][-1] + 8), side="right")
        nxt = np.clip(np.searchsorted(d["t"], ts[a0:a1], side="left"), 0, len(d["t"]) - 1)
        segs = [(a0, a1, nxt)]
    else:
        segs = []
        for w0, w1, i in d["W"]:
            a0, a1 = np.searchsorted(ts, w0, side="right") - 1, np.searchsorted(ts, w1, side="right")
            if a0 >= 0 and a1 - a0 >= 2:
                segs.append((a0, a1, np.full(a1 - a0, i)))
    q, cash, fills, mo, qabs = 0, 0.0, 0, [], []
    for a0, a1, idx in segs:
        for j in range(a0, a1 - 1):
            i = idx[j - a0]
            mb, ma = bid[j], ask[j]
            if mode == "touch":
                B, Aq = mb, ma
            else:
                s = d["F"][i] if ref == "model" else mid[j]
                tau = max(d["gsr"][i], 1.0)
                r = s - q * gamma * SIG2 * tau
                half = (gamma * SIG2 * tau + (2 / gamma) * math.log(1 + gamma / K)) / 2
                B = min(math.floor((r - half) * 100 + 1e-9) / 100, round(ma - 0.01, 2))
                Aq = max(math.ceil((r + half) * 100 - 1e-9) / 100, round(mb + 0.01, 2))
            n = j + 1
            if q < QCAP and 0.01 <= B <= 0.99:
                prio = B > mb + 1e-9
                if (tr[n] and (last[n] < B - 1e-9 or (prio and abs(last[n] - B) < 1e-9))) or ask[n] <= B + 1e-9 or (bid[n] < B - 1e-9 and B <= mb + 1e-9):
                    q += 1; cash -= B; fills += 1
                    mo.append(mid_at(d, ts[n] + 60) - B)
            if q > -QCAP and 0.01 <= Aq <= 0.99:
                prio = Aq < ma - 1e-9
                if (tr[n] and (last[n] > Aq + 1e-9 or (prio and abs(last[n] - Aq) < 1e-9))) or bid[n] >= Aq - 1e-9 or (ask[n] > Aq + 1e-9 and Aq >= ma - 1e-9):
                    q -= 1; cash += Aq; fills += 1
                    mo.append(Aq - mid_at(d, ts[n] + 60))
            qabs.append(abs(q))
    return {"pnl_settle": 100 * (cash + q * d["y"]), "pnl_mark": 100 * (cash + q * mid[-1]), "fills": fills, "mo": mo, "mean_abs_q": float(np.mean(qabs)) if qabs else 0.0,
            "max_abs_q": int(max(qabs)) if qabs else 0, "end_q": q}


POL = [("touch (inventory cap only)", dict(mode="touch"))] + [(f"AS, mid, gamma {g}", dict(mode="as", gamma=g)) for g in (0.01, 0.03, 0.1, 0.3)] + \
      [("AS continuous, mid, gamma 0.1", dict(mode="as", gamma=0.1, continuous=True)), ("touch continuous", dict(mode="touch", continuous=True))] + \
      [(f"AS, model fair, gamma {g}", dict(mode="as", gamma=g, ref="model")) for g in (0.03, 0.1)]
rng = np.random.default_rng(0)
rep = {"n_calibration_games": len(cal), "n_scored_games": len(ev), "sigma2_per_game_second": SIG2, "A_per_second": A, "k_per_dollar": K, "inventory_cap": QCAP, "policies": {}}
print(f"\nscored on {len(ev)} games (cents; profit per game with inventory settled at the result / marked at the last mid)")
print(f"{'policy':32s} fills/g  mean|q| max|q|  60s markout per fill      profit/game settled        profit/game marked         sd of game profit")
picks = [rng.integers(0, len(ev), len(ev)) for _ in range(2000)]
for name, kw in POL:
    R = [simulate(d, **kw) for d in ev]
    ps, pm = np.array([r["pnl_settle"] for r in R]), np.array([r["pnl_mark"] for r in R])
    mo_g = [100 * np.array(r["mo"]) for r in R]
    allmo = np.concatenate(mo_g) if sum(len(x) for x in mo_g) else np.array([0.0])
    bmo = [np.concatenate([mo_g[i] for i in p]).mean() for p in picks if sum(len(mo_g[i]) for i in p)]
    ci = lambda v: [float(v.mean()), float(np.percentile([v[p].mean() for p in picks], 2.5)), float(np.percentile([v[p].mean() for p in picks], 97.5))]
    r = {"fills_per_game": float(np.mean([x["fills"] for x in R])), "mean_abs_inventory": float(np.mean([x["mean_abs_q"] for x in R])), "max_abs_inventory": int(max(x["max_abs_q"] for x in R)),
         "markout_60s_per_fill": [float(allmo.mean()), float(np.percentile(bmo, 2.5)), float(np.percentile(bmo, 97.5))], "profit_per_game_settled": ci(ps), "profit_per_game_marked": ci(pm),
         "sd_game_profit_settled": float(ps.std()), "sd_game_profit_marked": float(pm.std())}
    rep["policies"][name] = r
    c = lambda v: f"{v[0]:+7.1f} [{v[1]:+7.1f},{v[2]:+7.1f}]"
    c2 = lambda v: f"{v[0]:+5.2f} [{v[1]:+5.2f},{v[2]:+5.2f}]"
    print(f"{name:32s} {r['fills_per_game']:6.0f}  {r['mean_abs_inventory']:5.1f}  {r['max_abs_inventory']:4d}   {c2(r['markout_60s_per_fill'])}   {c(r['profit_per_game_settled'])}  {c(r['profit_per_game_marked'])}   {r['sd_game_profit_settled']:6.0f} / {r['sd_game_profit_marked']:.0f}")
json.dump(rep, open(OUT, "w"), indent=1)
