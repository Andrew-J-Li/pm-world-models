"""D94 gate for any market work: does our model carry information the Kalshi price does not already have?

Stacking test on 2026 plays with a fresh Kalshi 1-minute candle mid (alignment as scripts/final_markets.py): a logistic
blend of logit(mid) and logit(model) is fitted on the EARLIER weeks and scored on the LATER weeks (time-forward, games
never split). Compared with the mid alone, raw and recalibrated on the same earlier weeks. Descriptive: 2026 weeks 1-12
were never used for model selection; this fits two or three blend weights on its first part only.

    python scripts/market_blend.py <pbp_2026.parquet> <markets_dir> <out.json>
"""
import json
import re
import sys

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression

PBP, MKT, OUT = sys.argv[1:4]
ALIAS = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
clip = lambda p: np.clip(p, 1e-4, 1 - 1e-4)
logit = lambda p: np.log(clip(p) / (1 - clip(p)))
ll = lambda y, p: -(y * np.log(clip(p)) + (1 - y) * np.log(1 - clip(p)))


def asof(ts, v, t, max_age):
    i = np.searchsorted(ts, t, side="right") - 1
    out = np.full(len(t), np.nan)
    ok = i >= 0
    age = np.where(ok, t - ts[np.maximum(i, 0)], np.inf)
    good = ok & (age <= max_age)
    out[good] = v[i[good]]
    return out


def split_codes(code, teams):
    for i in (2, 3):
        a, h = ALIAS.get(code[:i], code[:i]), ALIAS.get(code[i:], code[i:])
        if a in teams and h in teams:
            return a, h
    return None


pr = pd.read_parquet("results/eval/final_preds_2026.parquet")
meta = pl.read_parquet(PBP, columns=["game_id", "play_id", "home_team", "away_team", "game_date", "time_of_day", "week"]).with_columns(pl.col("play_id").cast(pl.Int64)).to_pandas()
df = pr.merge(meta, on=["game_id", "play_id"], how="inner").dropna(subset=["time_of_day"])
df["t"] = pd.to_datetime(df.time_of_day, utc=True, format="ISO8601").astype("int64") // 10**9
kc = pd.read_parquet(f"{MKT}/kalshi_candles_1m.parquet")
kc["mid"] = (kc.yes_bid_close + kc.yes_ask_close) / 2
kc["spr"] = kc.yes_ask_close - kc.yes_bid_close
kc = kc[kc.mid.between(0.005, 0.995) & (kc.spr >= 0)].sort_values("end_ts")
teams = set(df.home_team) | set(df.away_team)
kmap = {}
for tk in set(kc.ticker):
    m = re.match(r"KXNFLGAME-(\d\d)([A-Z]{3})(\d\d)([A-Z]+)-([A-Z]+)$", tk)
    ah = split_codes(m.group(4), teams) if m else None
    if ah and ALIAS.get(m.group(5), m.group(5)) == ah[1]:
        kmap[(f"20{m.group(1)}-{MON[m.group(2)]:02d}-{m.group(3)}", ah[0], ah[1])] = tk
df["k"] = [kmap.get((d, a, h)) for d, a, h in zip(df.game_date, df.away_team, df.home_team)]
df["mid"], df["spr"] = np.nan, np.nan
for tk, idx in df.groupby("k").groups.items():
    c = kc[kc.ticker == tk]
    df.loc[idx, "mid"] = asof(c.end_ts.values, c.mid.values, df.loc[idx, "t"].values, 60)
    df.loc[idx, "spr"] = asof(c.end_ts.values, c.spr.values, df.loc[idx, "t"].values, 60)
d = df.dropna(subset=["mid"]).copy()
SPLIT = 8
tr, te = d[d.week <= SPLIT], d[d.week > SPLIT]
print("plays", len(d), "games", d.game_id.nunique(), "| fit weeks <=", SPLIT, len(tr), tr.game_id.nunique(), "| test", len(te), te.game_id.nunique(), "| median spread (cents)", round(100 * float(d.spr.median()), 1))
y_tr, y_te, g_te = tr.label.values.astype(float), te.label.values.astype(float), te.game_id.values
arms = {"mid recalibrated": ["mid"], "mid + GRU": ["mid", "sequence"], "mid + per-play": ["mid", "simple"], "mid + nflfastR Vegas WP": ["mid", "vegas_home_wp"],
        "mid + GRU + Vegas WP": ["mid", "sequence", "vegas_home_wp"], "GRU recalibrated (no market)": ["sequence"]}
L = {"mid (raw)": ll(y_te, te.mid.values), "GRU (raw)": ll(y_te, te.sequence.values)}
rep = {"split_week": SPLIT, "n_fit_games": int(tr.game_id.nunique()), "n_test_games": int(te.game_id.nunique()), "n_test_plays": int(len(te)),
       "median_spread_cents": float(100 * d.spr.median()), "arms": {}}
for name, cols in arms.items():
    m = LogisticRegression(C=1e4, max_iter=2000).fit(np.column_stack([logit(tr[c].values) for c in cols]), y_tr)
    L[name] = ll(y_te, m.predict_proba(np.column_stack([logit(te[c].values) for c in cols]))[:, 1])
    rep["arms"][name] = {"weights": dict(zip(cols, [float(w) for w in m.coef_[0]])), "intercept": float(m.intercept_[0])}
ug = np.unique(g_te)
idx = {u: np.where(g_te == u)[0] for u in ug}
rng = np.random.default_rng(0)
picks = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(2000)]
for name, l in L.items():
    dl = l - L["mid (raw)"]
    bs = [dl[p].mean() for p in picks]
    rep["arms"].setdefault(name, {}).update(log_loss=float(l.mean()), delta_vs_mid=float(dl.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(f"{name:30s} ll {l.mean():.4f}  vs raw mid {dl.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  w={ {k: round(v, 2) for k, v in rep['arms'][name].get('weights', {}).items()} }")
# how far apart are model and market, relative to the spread?
gap = np.abs(d.sequence.values - d.mid.values)
rep["model_market_gap"] = {"mean_abs_cents": float(100 * gap.mean()), "share_gap_gt_half_spread_plus_2c": float((gap > d.spr.values / 2 + 0.02).mean())}
print("model-market gap: mean abs", round(100 * gap.mean(), 1), "cents; share of plays where the gap exceeds half the spread + 2c:", round(rep["model_market_gap"]["share_gap_gt_half_spread_plus_2c"], 3))
json.dump(rep, open(OUT, "w"), indent=1)
