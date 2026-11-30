"""Touchdown repricing at 1-second resolution, censored at the next play (D66).

For every touchdown in the 49 tape games (2026 wk 2-5), the home-team moneyline mid is
signed toward the scoring team and measured relative to 5 s before the TD's nflverse
timestamp. Two curves:
  * uncensored: every TD at every lag (the original D45 definition);
  * censored:   a TD contributes at lag L only if the next play (the try, or anything
                after it) has not yet started, i.e. L < next_play_time - td_time.
The censored curve can't be contaminated by the try or the kickoff. Also reports the gap
distribution and each TD's mid just before its next play.

    PYTHONPATH=. NFLVERSE_DIR=... QUOTES=... OUT=... python scripts/kalshi_reprice.py
"""

import json
import os
import re

import numpy as np
import pandas as pd
import polars as pl

from nflwm import features as F

QUOTES = os.environ["QUOTES"]
OUT = os.environ["OUT"]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
LAGS = list(range(-30, 91))


def split_codes(code, teams):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


def main():
    pbp = F.load_pbp([2026], columns=["game_id", "play_id", "home_team", "away_team", "time_of_day", "touchdown",
                                      "td_team", "play_type", "desc", "result", "yards_gained", "return_yards", "end_clock_time",
                                      "game_seconds_remaining"])
    teams = set(pbp["home_team"].unique().to_list())
    q = pd.read_parquet(QUOTES)
    q["event"] = q["ticker"].str.rsplit("-", n=1).str[0]
    q["side"] = q["ticker"].str.rsplit("-", n=1).str[1]
    games = pbp.select(["game_id", "home_team", "away_team"]).unique().to_pandas()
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
    q = q[q.ticker.isin(emap.values()) & q.yes_bid.between(0.01, 0.99) & q.yes_ask.between(0.01, 0.99)]
    q = q.assign(mid=(q.yes_bid + q.yes_ask) / 2).sort_values("ts_ms")
    book = {t: (g.ts_ms.values, g.mid.values) for t, g in q.groupby("ticker")}

    def mid_at(tick, t_ms):
        ts, mid = book[tick]
        i = np.searchsorted(ts, t_ms, side="right") - 1
        out = np.full(len(t_ms), np.nan)
        ok = i >= 0
        out[ok] = mid[i[ok]]
        age = np.where(ok, t_ms - ts[np.maximum(i, 0)], np.inf)
        out[age > 120_000] = np.nan
        return out

    # real plays with a timestamp, in order; the next play after a TD is normally the try
    p = (pbp.filter(pl.col("game_id").is_in(list(emap)) & pl.col("time_of_day").is_not_null()
                    & pl.col("play_type").is_not_null())
         .filter(~pl.col("desc").fill_null("").str.contains(r"^Timeout #"))  # timeout rows carry stale, out-of-order timestamps
         .sort(["game_id", "play_id"]).to_pandas())
    p["t_ms"] = pd.to_datetime(p.time_of_day, utc=True, format="ISO8601").astype("int64") // 1_000_000
    p["next_t_ms"] = p.groupby("game_id").t_ms.shift(-1)
    p["next_type"] = p.groupby("game_id").play_type.shift(-1)
    td = p[(p.touchdown == 1) & p.next_t_ms.notna()].copy()
    td["gap_s"] = (td.next_t_ms - td.t_ms) / 1000
    td["sign"] = np.where(td.td_team == td.home_team, 1.0, -1.0)
    td["ticker"] = td.game_id.map(emap)

    base = np.array([mid_at(k, np.array([t - 5000]))[0] for k, t in zip(td.ticker, td.t_ms)])
    M = np.stack([mid_at(k, t + np.array(LAGS) * 1000) for k, t in zip(td.ticker, td.t_ms)])  # n_td x lags
    D = (M - base[:, None]) * td.sign.values[:, None] * 100
    gap = td.gap_s.values
    rows = []
    for j, L in enumerate(LAGS):
        d_all = D[:, j][np.isfinite(D[:, j])]
        keep = np.isfinite(D[:, j]) & (L < gap)
        d_c = D[keep, j]
        rows.append({"lag": L,
                     "all_mean": float(d_all.mean()), "all_se": float(d_all.std(ddof=1) / np.sqrt(len(d_all))), "all_n": int(len(d_all)),
                     "cens_mean": float(d_c.mean()) if len(d_c) > 1 else None,
                     "cens_se": float(d_c.std(ddof=1) / np.sqrt(len(d_c))) if len(d_c) > 1 else None, "cens_n": int(len(d_c))})
    # each TD's mid 1 s before its next play: the full repricing before the try
    pre = np.array([mid_at(k, np.array([nt - 1000]))[0] for k, nt in zip(td.ticker, td.next_t_ms)])
    dpre = ((pre - base) * td.sign.values * 100)
    dpre = dpre[np.isfinite(dpre)]
    # play length test: if the timestamp is the snap, long TDs (ball travels far) should reprice later
    ylen = np.maximum(td.yards_gained.fillna(0).values, td.return_yards.fillna(0).values)
    by_len = {}
    for lab, sel in (("short (<=5 yds)", ylen <= 5), ("medium (6-29)", (ylen > 5) & (ylen < 30)), ("long (30+)", ylen >= 30)):
        rr = []
        for j, L in enumerate(LAGS):
            v = D[sel, j]
            v = v[np.isfinite(v)]
            rr.append({"lag": L, "mean": float(v.mean()) if len(v) else None, "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": int(len(v))})
        by_len[lab] = rr
    # R26: align on the END of the TD play (nflverse end_clock_time = wall clock when the play ended,
    # i.e. when the score happened) instead of the snap; cross-checked against game-clock duration
    td["end_ms"] = pd.to_datetime(td.end_clock_time, utc=True, format="ISO8601", errors="coerce").astype("int64") // 1_000_000
    td.loc[td.end_clock_time.isna(), "end_ms"] = np.nan
    td["play_s"] = (td.end_ms - td.t_ms) / 1000
    ok_end = td.end_ms.notna().values & (td.play_s.values > 0) & (td.play_s.values < 30)
    base_e = np.array([mid_at(k, np.array([int(t) - 5000]))[0] if o else np.nan for k, t, o in zip(td.ticker, td.end_ms.fillna(0), ok_end)])
    LAG_E = list(range(-15, 31))
    DE = np.full((len(td), len(LAG_E)), np.nan)
    for r_, (k, t, o) in enumerate(zip(td.ticker, td.end_ms.fillna(0), ok_end)):
        if o:
            DE[r_] = (mid_at(k, int(t) + np.array(LAG_E) * 1000) - base_e[r_]) * td.sign.values[r_] * 100
    end_curve = {}
    for lab, sel in (("all", np.ones(len(td), bool)), ("short (<=5 yds)", ylen <= 5), ("medium (6-29)", (ylen > 5) & (ylen < 30)), ("long (30+)", ylen >= 30)):
        rr = []
        for j, L in enumerate(LAG_E):
            v = DE[sel & ok_end, j]
            v = v[np.isfinite(v)]
            rr.append({"lag": L, "mean": float(v.mean()) if len(v) else None, "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": int(len(v))})
        end_curve[lab] = rr
    clock_dur = None
    rep = {"aligned_on_play_end": end_curve,
           "play_duration_s": {"median": float(np.nanmedian(td.play_s[ok_end])), "p25": float(np.nanpercentile(td.play_s[ok_end], 25)),
                               "p75": float(np.nanpercentile(td.play_s[ok_end], 75)), "n": int(ok_end.sum())},
           "by_length": by_len, "n_td": int(len(td)), "games": int(td.game_id.nunique()),
           "gap_s": {"min": float(gap.min()), "p10": float(np.percentile(gap, 10)), "median": float(np.median(gap)),
                     "p90": float(np.percentile(gap, 90)), "share_lt_30": float((gap < 30).mean()),
                     "share_lt_60": float((gap < 60).mean())},
           "next_play_types": td.next_type.value_counts().to_dict(),
           "pre_next_play_move_cents": {"mean": float(dpre.mean()), "se": float(dpre.std(ddof=1) / np.sqrt(len(dpre))), "n": int(len(dpre))},
           "curve": rows}
    json.dump(rep, open(OUT, "w"), indent=1)
    print("GAP", rep["gap_s"], rep["next_play_types"])
    print("PRE_NEXT", rep["pre_next_play_move_cents"])
    print("PLAYDUR", rep["play_duration_s"])
    for lab, rr in end_curve.items():
        print("END", lab, "n", rr[0]["n"], {r["lag"]: round(r["mean"], 2) for r in rr if r["lag"] in (-10, -4, -2, -1, 0, 1, 2, 3, 4, 6, 10, 20)})
    for lab, rr in by_len.items():
        print("LEN", lab, "n", rr[0]["n"], {r["lag"]: round(r["mean"], 2) for r in rr if r["lag"] in (0, 2, 4, 6, 8, 10, 12, 15, 20, 30)})
    for r in rows:
        if r["lag"] in (-10, 0, 5, 10, 15, 20, 30, 45, 60, 90):
            print(r["lag"], round(r["all_mean"], 2), r["all_n"], "| cens", None if r["cens_mean"] is None else round(r["cens_mean"], 2), r["cens_n"])


if __name__ == "__main__":
    main()
