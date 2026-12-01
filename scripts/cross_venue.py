"""D95 test 2: do Kalshi and Polymarket prices for the same NFL game differ by more than trading costs, and for how long?

1-minute series for both venues (2025 and 2026). Kalshi: bid and ask of the home-team market. Polymarket: one price
per minute for the home team (no bid/ask in our data, so its own spread is NOT modelled: every 'beyond cost' figure
below is an upper bound). The Polymarket sample is matched to the last Kalshi candle that ended at or before it
(at most 60 s older), so a gap during a fast move can be pure staleness; we therefore also require gaps to persist.

Reported, pregame (before kickoff) and in-game separately:
  - distribution of |Polymarket - Kalshi mid|
  - share of minutes where Polymarket is outside Kalshi's quotes by more than Kalshi's taker fee (0.07 p (1-p))
  - persistence: how many of those last >= 2 and >= 5 consecutive minutes
  - who is right: when they disagree by > 3 cents, does the outcome side with Kalshi or Polymarket? (game-clustered)

    python scripts/cross_venue.py <games.parquet> <markets_dir> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd

GAMES, MKT, OUT = sys.argv[1:4]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
NICK = {"ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers", "CHI": "Bears", "CIN": "Bengals",
        "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers", "HOU": "Texans", "IND": "Colts",
        "JAX": "Jaguars", "KC": "Chiefs", "LA": "Rams", "LAC": "Chargers", "LV": "Raiders", "MIA": "Dolphins", "MIN": "Vikings",
        "NE": "Patriots", "NO": "Saints", "NYG": "Giants", "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks",
        "SF": "49ers", "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders"}
fee = lambda p: 0.07 * p * (1 - p)

g = pd.read_parquet(GAMES)
g = g[g.season.isin([2025, 2026]) & g.home_score.notna() & (g.home_score != g.away_score)].copy()
g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC").astype("int64") // 10**9
g["y"] = (g.home_score > g.away_score).astype(float)
teams = set(g.home_team) | set(g.away_team)
kc = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
kc = kc[(kc.yes_ask_close >= kc.yes_bid_close) & (kc.yes_bid_close > 0) & (kc.yes_ask_close < 1)].sort_values("end_ts")
pm = pd.read_parquet(f"{MKT}/polymarket_prices_1m.parquet").sort_values("ts")


def split_codes(code):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


kmap = {}
for tk in kc.ticker.unique():
    m = re.match(r"KXNFLGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", tk)
    ah = split_codes(m.group(4)) if m else None
    if ah and ALIAS.get(m.group(5), m.group(5)) == ah[1]:
        kmap[(f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}", ah[0], ah[1])] = tk
rows = []
for r in g.itertuples():
    tk = kmap.get((r.gameday, r.away_team, r.home_team))
    p = pm[(pm.game_id == r.game_id) & (pm.outcome == NICK.get(r.home_team))]
    if tk is None or p.empty:
        continue
    c = kc[kc.ticker == tk]
    i = np.searchsorted(c.end_ts.values, p.ts.values, side="right") - 1
    ok = (i >= 0)
    age = np.where(ok, p.ts.values - c.end_ts.values[np.maximum(i, 0)], 1e9)
    ok &= age <= 60
    d = pd.DataFrame({"game_id": r.game_id, "ts": p.ts.values[ok], "poly": p.price.values[ok], "bid": c.yes_bid_close.values[i[ok]],
                      "ask": c.yes_ask_close.values[i[ok]], "y": r.y, "pre": p.ts.values[ok] < r.kick})
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D = D[D.poly.between(0.02, 0.98)]
D["mid"] = (D.bid + D.ask) / 2
D["gap"] = D.poly - D.mid
# outside Kalshi's quotes by more than its taker fee: Polymarket above the ask (+fee) or below the bid (-fee)
D["beyond"] = np.where(D.poly > D.ask + fee(D.ask), D.poly - D.ask - fee(D.ask), np.where(D.poly < D.bid - fee(D.bid), D.bid - fee(D.bid) - D.poly, 0.0))
rep = {"n_games": int(D.game_id.nunique()), "n_minutes": int(len(D)), "note": "Polymarket spread and costs not modelled: upper bounds"}
print(f"{len(D):,} matched minutes, {D.game_id.nunique()} games")
rng = np.random.default_rng(0)
for name, x in (("pregame", D[D.pre]), ("in_game", D[~D.pre])):
    if x.empty:
        continue
    a = x.gap.abs().values
    flag = (x.beyond > 0).values
    # persistence within a game: runs of consecutive flagged minutes
    runs = []
    for _, gg in x.groupby("game_id"):
        f = (gg.beyond > 0).values
        n = 0
        for v in f:
            if v:
                n += 1
            elif n:
                runs.append(n)
                n = 0
        if n:
            runs.append(n)
    runs = np.array(runs) if runs else np.array([0])
    big = x[x.gap.abs() > 0.03]
    # who is right when they disagree by > 3 cents: log loss of each on those minutes, game-clustered
    who = None
    if len(big) > 200:
        ll = lambda p: -(big.y.values * np.log(np.clip(p, 1e-4, 1)) + (1 - big.y.values) * np.log(np.clip(1 - p, 1e-4, 1)))
        dl = ll(big.poly.values) - ll(big.mid.values)
        gs = big.game_id.values
        ug = np.unique(gs)
        idx = {u: np.where(gs == u)[0] for u in ug}
        bs = [dl[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(1000)]
        who = {"n_minutes": int(len(big)), "n_games": int(len(ug)), "ll_poly_minus_kalshi": [float(dl.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    r = {"n_minutes": int(len(x)), "n_games": int(x.game_id.nunique()), "mean_abs_gap_cents": float(100 * a.mean()), "median_abs_gap_cents": float(100 * np.median(a)),
         "p90_abs_gap_cents": float(100 * np.percentile(a, 90)), "p99_abs_gap_cents": float(100 * np.percentile(a, 99)),
         "kalshi_median_spread_cents": float(100 * (x.ask - x.bid).median()),
         "share_minutes_beyond_kalshi_cost": float(flag.mean()), "mean_excess_when_beyond_cents": float(100 * x.beyond[flag].mean()) if flag.any() else 0.0,
         "runs": int(len(runs)), "share_runs_2min_plus": float((runs >= 2).mean()), "share_runs_5min_plus": float((runs >= 5).mean()),
         "minutes_in_runs_5min_plus_share": float(runs[runs >= 5].sum() / max(len(x), 1)), "disagree_gt_3c": who}
    rep[name] = r
    print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "disagree_gt_3c"}))
    print("   who is right when >3c apart:", who)
json.dump(rep, open(OUT, "w"), indent=1)
