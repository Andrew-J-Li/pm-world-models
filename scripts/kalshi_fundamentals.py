"""D45 A+B: Kalshi NFL fundamentals before any trading model.

(i)   Impulse response of the home-team moneyline mid around scoring plays (signed
      so + = toward the scoring team), with negative-lag placebo.
(ii)  Market calibration: mid vs realised outcome on in-game states.
(iii) Cost wall: taker fee + half-spread vs price level.
(B)   Clock offset nflverse time_of_day <-> Kalshi ts: lag maximising the mean
      |mid jump| in a sliding 10 s window around touchdowns.

    colab exec -s cpu -f scripts/kalshi_fundamentals.py --env QUOTES=/content/kalshi_ml_quotes.parquet
"""

import json
import os
import re
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402

QUOTES = os.environ.get("QUOTES", "/content/kalshi_ml_quotes.parquet")
OUT = os.environ.get("OUT", "/content/work/results/eval/kalshi_fundamentals.json")
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
LAGS = ([int(x) for x in os.environ["LAGS"].split(",")] if os.environ.get("LAGS")
        else [-60, -30, -10, -5, 0, 5, 10, 20, 30, 60, 120, 300])


def split_codes(code, teams):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


def main():
    pbp = F.load_pbp([2026], columns=["game_id", "play_id", "week", "home_team", "away_team", "time_of_day",
                                      "touchdown", "td_team", "field_goal_result", "posteam", "result",
                                      "total_home_score", "total_away_score", "qtr", "play_type"])
    teams = set(pbp["home_team"].unique().to_list())
    q = pd.read_parquet(QUOTES)
    q["event"] = q["ticker"].str.rsplit("-", n=1).str[0]
    q["side"] = q["ticker"].str.rsplit("-", n=1).str[1]
    games = pbp.select(["game_id", "home_team", "away_team", "week", "result"]).unique().to_pandas()
    emap = {}
    for ev in q["event"].unique():
        m = re.match(r"KXNFLGAME-26([A-Z]{3})(\d\d)([A-Z]+)$", ev)
        ah = split_codes(m.group(3), teams) if m else None
        if not ah:
            continue
        cand = games[(games.away_team == ah[0]) & (games.home_team == ah[1])]
        hs = [s for s in q.loc[q.event == ev, "side"].unique() if ALIAS.get(s, s) == ah[1]]
        if len(cand) == 1 and hs:
            emap[cand.iloc[0].game_id] = f"{ev}-{hs[0]}"
    qq = q[q.ticker.isin(emap.values())].copy()
    qq = qq[qq.yes_bid.between(0.01, 0.99) & qq.yes_ask.between(0.01, 0.99)]
    qq["mid"] = (qq.yes_bid + qq.yes_ask) / 2
    qq = qq.sort_values("ts_ms")
    rep = {"mapped_games": len(emap)}

    # scoring events
    ev = pbp.filter(pl.col("game_id").is_in(list(emap)) & pl.col("time_of_day").is_not_null()
                    & ((pl.col("touchdown") == 1) | (pl.col("field_goal_result") == "made"))).to_pandas()
    ev["t_ms"] = pd.to_datetime(ev.time_of_day, utc=True, format="ISO8601").astype("int64") // 1_000_000
    ev["scorer"] = np.where(ev.touchdown == 1, ev.td_team, ev.posteam)
    ev["sign"] = np.where(ev.scorer == ev.home_team, 1.0, -1.0)
    ev["kind"] = np.where(ev.touchdown == 1, "TD", "FG")
    ev["ticker"] = ev.game_id.map(emap)

    def mid_at(tick, t_ms):
        s = qq[qq.ticker == tick]
        i = np.searchsorted(s.ts_ms.values, t_ms, side="right") - 1
        ok = (i >= 0)
        out = np.full(len(t_ms), np.nan)
        out[ok] = s.mid.values[i[ok]]
        age = np.full(len(t_ms), np.inf)
        age[ok] = t_ms[ok] - s.ts_ms.values[i[ok]]
        out[age > 120_000] = np.nan
        return out

    # (B) clock offset: for each TD, the shift d maximizing |mid(t+d+5s) - mid(t+d-5s)|
    offs = []
    for _, r in ev[ev.kind == "TD"].iterrows():
        grid = np.arange(-180, 181, 2) * 1000
        a = mid_at(r.ticker, r.t_ms + grid + 5000)
        b = mid_at(r.ticker, r.t_ms + grid - 5000)
        jump = np.abs(a - b)
        if np.isfinite(jump).any():
            offs.append(int(grid[np.nanargmax(jump)] / 1000))
    offs = np.array(offs)
    rep["clock_offset_s"] = {"n_td": int(len(offs)), "median": float(np.median(offs)),
                             "iqr": [float(np.percentile(offs, 25)), float(np.percentile(offs, 75))],
                             "share_within_10s": float((np.abs(offs - np.median(offs)) <= 10).mean())}
    print("CLOCK", rep["clock_offset_s"], flush=True)

    # (i) impulse response, signed toward the scorer, relative to t-5s
    ir = {}
    for kind in ("TD", "FG"):
        e = ev[ev.kind == kind]
        base = np.array([mid_at(t, np.array([tm - 5000]))[0] for t, tm in zip(e.ticker, e.t_ms)])
        rows = {}
        for L in LAGS:
            v = np.array([mid_at(t, np.array([tm + L * 1000]))[0] for t, tm in zip(e.ticker, e.t_ms)])
            d = (v - base) * e.sign.values * 100
            d = d[np.isfinite(d)]
            rows[L] = {"mean_cents": float(d.mean()) if len(d) else None,
                       "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None, "n": int(len(d))}
        ir[kind] = rows
    rep["impulse_response"] = ir
    print("IMPULSE", {k: {L: round(v["mean_cents"] or 0, 2) for L, v in r.items()} for k, r in ir.items()}, flush=True)

    # (ii) calibration of mid on in-game play states
    st = pbp.filter(pl.col("game_id").is_in(list(emap)) & pl.col("time_of_day").is_not_null()
                    & pl.col("result").is_not_null() & (pl.col("result") != 0)).to_pandas()
    st["t_ms"] = pd.to_datetime(st.time_of_day, utc=True, format="ISO8601").astype("int64") // 1_000_000
    st["mid"] = np.concatenate([mid_at(emap[g], grp.t_ms.values) for g, grp in st.groupby("game_id", sort=False)])
    st["y"] = (st.result > 0).astype(int)
    st = st[np.isfinite(st.mid)]
    p, y = st.mid.clip(0.01, 0.99).values, st.y.values
    rep["market_calibration"] = {"n_states": int(len(st)), "n_games": int(st.game_id.nunique()),
                                 "log_loss": M.log_loss(y, p), "brier": M.brier(y, p), "ece": M.ece(y, p),
                                 "reliability": M.reliability(y, p)}
    print("CALIB", {k: v for k, v in rep["market_calibration"].items() if k != "reliability"}, flush=True)

    # (iii) cost wall by price level (fee + half-spread, cents)
    qq["half_spread_c"] = (qq.yes_ask - qq.yes_bid) / 2 * 100
    qq["fee_c"] = np.ceil(np.round(7 * qq.mid * (1 - qq.mid), 6))
    bins = pd.cut(qq.mid, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
    rep["cost_wall_cents"] = (qq.groupby(bins, observed=True)[["half_spread_c", "fee_c"]].median()
                              .assign(total=lambda d: d.half_spread_c + d.fee_c).round(2)
                              .reset_index().astype({"mid": str}).to_dict("records"))
    print("COST", rep["cost_wall_cents"], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=1, default=str)
    print("FUND_DONE", OUT)


if __name__ == "__main__":
    main()
