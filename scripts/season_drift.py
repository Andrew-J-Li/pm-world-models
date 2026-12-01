"""Fundamentals probe (D89): how do NFL seasons differ from each other, and does old data still describe today's game?

Three descriptive probes, no deep models and no market inputs. Nothing here selects a model; the two model-based probes
never score a season after 2023.

  1. trends   league-wide rates per regular season, 1999-2026 (dropback share, shotgun, completion %, points per game,
              4th-down go rate, extra-point success, kickoff touchback rate, home win %).
  2. domain   can a classifier tell a season's plays from 2023-25 plays? Game-grouped held-out AUC (0.5 = identical),
              with situation-only inputs vs situation + previous-play style inputs. Null control: 2023-25 vs itself.
  3. transfer hand-feature win-probability model (gradient-boosted trees, situation only) trained on a 4-season block that
              ends g seasons before the test season; extra log loss vs the freshest block, test seasons 2012-2023.
              Plus training-window comparison on the same test seasons: last 4 vs last 10 vs all earlier seasons.

Play-by-play is streamed from the nflverse release into memory, season by season (nothing is written to disk).

    python scripts/season_drift.py results/eval/season_drift.json
"""
import io
import json
import sys
import time
import urllib.request

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

OUT = sys.argv[1]
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{s}.parquet"
COLS = ["season", "season_type", "game_id", "play_id", "play_type", "down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
        "half_seconds_remaining", "score_differential", "posteam", "home_team", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
        "shotgun", "no_huddle", "qb_dropback", "yards_gained", "extra_point_result", "field_goal_result", "touchback", "result",
        "home_score", "away_score", "location", "complete_pass", "pass_attempt", "sack", "interception", "fumble_lost"]
SIT = ["down", "ydstogo", "yardline_100", "score_differential", "game_seconds_remaining", "half_seconds_remaining", "qtr",
       "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
STYLE = ["prev_dropback", "prev_shotgun", "prev_no_huddle", "prev_yards", "prev_run"]
rng = np.random.default_rng(0)


def fetch(s):
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL.format(s=s), headers={"User-Agent": "python-urllib"})
            b = urllib.request.urlopen(req, timeout=180).read()
            assert b[-4:] == b"PAR1", "truncated"
            return pl.read_parquet(io.BytesIO(b), columns=COLS)
        except Exception as e:
            print("retry", s, attempt, repr(e)[:100], flush=True)
            time.sleep(10)
    raise RuntimeError(f"could not fetch {s}")


def trends(p):
    reg = p.filter(pl.col("season_type") == "REG")
    rp = reg.filter(pl.col("play_type").is_in(["run", "pass"]))
    g = reg.select("game_id", "home_score", "away_score", "result", "location").unique("game_id")
    d4 = reg.filter((pl.col("down") == 4) & pl.col("play_type").is_in(["run", "pass", "punt", "field_goal"]))
    xp = reg.filter(pl.col("extra_point_result").is_not_null())
    ko = reg.filter(pl.col("play_type") == "kickoff")
    pa = rp.filter((pl.col("pass_attempt") == 1) & (pl.col("sack").fill_null(0) == 0))
    hg = g.filter((pl.col("location") == "Home") & (pl.col("result") != 0))
    return {"games": g.height, "dropback": float(rp["qb_dropback"].fill_null(0).mean()), "shotgun": float(rp["shotgun"].fill_null(0).mean()),
            "completion": float(pa["complete_pass"].fill_null(0).mean()), "ppg": float((g["home_score"] + g["away_score"]).mean()),
            "go4": float(d4["play_type"].is_in(["run", "pass"]).mean()), "xp": float((xp["extra_point_result"] == "good").mean()),
            "touchback": float(ko["touchback"].fill_null(0).mean()), "home_win": float((hg["result"] > 0).mean()),
            "ypp": float(rp["yards_gained"].fill_null(0).mean()), "no_huddle": float(rp["no_huddle"].fill_null(0).mean())}


def plays(p):
    """Scrimmage-situation rows with previous-play style features (as in the play tokens) and the posteam-wins label."""
    q = (p.filter(pl.col("play_type").is_in(["run", "pass", "punt", "field_goal"]) & pl.col("down").is_not_null()
                  & pl.col("game_seconds_remaining").is_not_null() & pl.col("posteam").is_not_null())
         .sort(["game_id", "play_id"])
         .with_columns(prev_dropback=pl.col("qb_dropback").shift(1).over("game_id").fill_null(0), prev_shotgun=pl.col("shotgun").shift(1).over("game_id").fill_null(0),
                       prev_no_huddle=pl.col("no_huddle").shift(1).over("game_id").fill_null(0), prev_yards=pl.col("yards_gained").shift(1).over("game_id").fill_null(0),
                       prev_run=(pl.col("play_type").shift(1).over("game_id") == "run").fill_null(False).cast(pl.Float64),
                       is_home=(pl.col("posteam") == pl.col("home_team")).cast(pl.Float64))
         .with_columns(y=pl.when(pl.col("is_home") == 1).then(pl.col("result") > 0).otherwise(pl.col("result") < 0).cast(pl.Float64)))
    return q.select(["season", "game_id", "result", "y", "is_home"] + SIT + STYLE).with_columns([pl.col(c).cast(pl.Float32) for c in SIT + STYLE])


def game_split(gid, frac=0.7):
    ug = np.unique(gid)
    tr = set(rng.permutation(ug)[: int(frac * len(ug))].tolist())
    m = np.array([g in tr for g in gid])
    return m, ~m


def auc(A, B, cols, n=30000):
    """Held-out AUC of telling A from B (balanced, game-grouped split)."""
    n = min(n, A.height, B.height)
    a, b = A.sample(n, seed=0), B.sample(n, seed=0)
    X = np.vstack([a.select(cols).to_numpy(), b.select(cols).to_numpy()])
    y = np.r_[np.ones(n), np.zeros(n)]
    gid = np.r_[a["game_id"].to_numpy(), b["game_id"].to_numpy()]
    tr, te = game_split(gid)
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0).fit(X[tr], y[tr])
    return float(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))


def fit_wp(D, n=250000):
    D = D.filter(pl.col("result") != 0)
    if D.height > n:
        D = D.sample(n, seed=0)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, l2_regularization=1.0, random_state=0).fit(
        D.select(SIT + ["is_home"]).to_numpy(), D["y"].to_numpy())


def ll(m, D):
    D = D.filter(pl.col("result") != 0)
    p = np.clip(m.predict_proba(D.select(SIT + ["is_home"]).to_numpy())[:, 1], 1e-6, 1 - 1e-6)
    y = D["y"].to_numpy()
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    T, P = {}, {}
    for s in range(1999, 2027):
        p = fetch(s)
        T[s] = trends(p)
        P[s] = plays(p)
        print("season", s, "games", T[s]["games"], "plays", P[s].height, flush=True)
    rep = {"trends": {str(s): v for s, v in T.items()}}
    json.dump(rep, open(OUT, "w"), indent=1)

    # ---- 2. domain classifier vs 2023-25
    ref = pl.concat([P[s] for s in (2023, 2024, 2025)])
    dom = {}
    for s in range(1999, 2023):
        dom[str(s)] = {"situation": auc(P[s], ref, SIT), "situation_style": auc(P[s], ref, SIT + STYLE)}
        print("domain", s, dom[str(s)], flush=True)
    rg = np.unique(ref["game_id"].to_numpy())
    half = set(rng.permutation(rg)[: len(rg) // 2].tolist())
    in_half = pl.Series([g in half for g in ref["game_id"].to_list()])
    dom["null_control"] = {"situation": auc(ref.filter(in_half), ref.filter(~in_half), SIT), "situation_style": auc(ref.filter(in_half), ref.filter(~in_half), SIT + STYLE)}
    print("domain null", dom["null_control"], flush=True)
    rep["domain"] = dom
    json.dump(rep, open(OUT, "w"), indent=1)

    # ---- 3. WP transfer by training-data age (test seasons 2012-2023 only)
    tests = list(range(2012, 2024))
    block = {e: fit_wp(pl.concat([P[s] for s in range(e - 3, e + 1)])) for e in range(2002, 2023)}
    age = {}
    for g in range(0, 18, 2):
        d = [ll(block[t - 1 - g], P[t]) - ll(block[t - 1], P[t]) for t in tests if t - 1 - g >= 2002]
        age[str(g)] = {"mean": float(np.mean(d)), "sd": float(np.std(d)), "n_seasons": len(d), "worse_in": int(np.sum(np.array(d) > 0)), "per_season": d}
        print("age", g, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in age[str(g)].items() if k != "per_season"}, flush=True)
    rep["wp_age"] = age
    win = {"last4": [], "last10": [], "all": []}
    for t in tests:
        m10 = fit_wp(pl.concat([P[s] for s in range(t - 10, t)]))
        mall = fit_wp(pl.concat([P[s] for s in range(1999, t)]), n=600000)
        win["last4"].append(ll(block[t - 1], P[t]))
        win["last10"].append(ll(m10, P[t]))
        win["all"].append(ll(mall, P[t]))
        print("window", t, [round(win[k][-1], 4) for k in win], flush=True)
    rep["wp_window"] = {"test_seasons": tests, **win}
    json.dump(rep, open(OUT, "w"), indent=1)
    print("DRIFT_DONE")


if __name__ == "__main__":
    main()
