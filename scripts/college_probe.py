"""D90 probe: would college football games help as extra training data for NFL win probability?

Same simple model as the season-drift probe (R44): gradient-boosted trees on the game situation only (down, distance,
field position, score, clock, timeouts, home). NFL test seasons 2018-2023 only (never 2024+). For test season T, NFL
training data is 1999..T-1 and college data is 2008..min(T-1, 2021) (the public college files end at 2021) (college seasons 2004-2007 only warm up the college Elo).

Arms (each scored on the same NFL plays; paired difference vs NFL only):
  nfl            NFL only
  +college_all   NFL + every college game, with an is_college input (0 at test)
  +college_noflag  the same without the is_college input
  +top65 / +top25  NFL + only college games where BOTH teams rank in the top 65 / top 25 of a causal college Elo at kickoff
  +weighted      NFL + every college play weighted by how NFL-like its situation is (domain classifier, fit on training rows)
  college_only   college only (how far does it transfer?)
  nfl4, nfl4+college_all   data-starved regime: last 4 NFL seasons, without / with college
Also: held-out AUC of telling college plays from NFL plays (all games vs top-25 games).

College play-by-play: cfbfastR-data (sportsdataverse), streamed into memory.

    python scripts/college_probe.py results/eval/college_probe.json
"""
import io
import json
import math
import sys
import time
import urllib.request

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import season_drift as SD

OUT = sys.argv[1]
CURL = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/pbp/parquet/play_by_play_{s}.parquet"
CC = ["game_id", "season", "week", "period", "start.adj_TimeSecsRem", "start.TimeSecsRem", "start.down", "start.distance", "start.yardsToEndzone",
      "start.is_home", "start.pos_score_diff", "start.posTeamTimeouts", "start.defPosTeamTimeouts", "homeTeamName", "awayTeamName", "homeScore",
      "awayScore", "rush", "pass", "punt", "fg_attempt"]
SIT = SD.SIT
X_COLS = SIT + ["is_home"]
TESTS = list(range(2018, 2024))
rng = np.random.default_rng(0)


def fetch_college(s):
    for attempt in range(5):
        try:
            b = urllib.request.urlopen(urllib.request.Request(CURL.format(s=s), headers={"User-Agent": "python-urllib"}), timeout=300).read()
            assert b[-4:] == b"PAR1"
            d = pl.read_parquet(io.BytesIO(b))
            d = d.select([c for c in CC if c in d.columns])
            num = [c for c in d.columns if c not in ("homeTeamName", "awayTeamName", "game_id")]  # column types differ between seasons
            return d.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in num] + [pl.col("game_id").cast(pl.Int64, strict=False)])
        except Exception as e:
            print("retry college", s, attempt, repr(e)[:100], flush=True)
            time.sleep(10)
    raise RuntimeError(f"college {s}")


def college_games(d):
    return (d.group_by("game_id").agg(season=pl.col("season").first(), week=pl.col("week").first(), home=pl.col("homeTeamName").first(), away=pl.col("awayTeamName").first(),
                                      hs=pl.col("homeScore").max(), as_=pl.col("awayScore").max()).drop_nulls().sort(["season", "week", "game_id"]))


def college_elo(games):
    """Causal Elo (K=25, home 55, 1/3 regression between seasons). Returns {game_id: (rank_home, rank_away)} at kickoff,
    ranks among teams with >= 10 games played so far (others rank 999)."""
    elo, n, last, out = {}, {}, {}, {}
    cur_season, ranks = None, {}
    week_key = None
    for gid, season, week, h, a, hs, as_ in games.select("game_id", "season", "week", "home", "away", "hs", "as_").iter_rows():
        if (season, week) != week_key:  # refresh the ranking once per week, from games before this week
            if season != cur_season:
                for t in elo:
                    elo[t] = 1500 + (elo[t] - 1500) * (2 / 3)
                cur_season = season
            order = sorted((t for t in elo if n.get(t, 0) >= 10), key=lambda t: -elo[t])
            ranks = {t: i + 1 for i, t in enumerate(order)}
            week_key = (season, week)
        out[gid] = (ranks.get(h, 999), ranks.get(a, 999))
        eh, ea = elo.get(h, 1500.0), elo.get(a, 1500.0)
        exp_h = 1 / (1 + 10 ** (-(eh + 55 - ea) / 400))
        mov = hs - as_
        res = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
        wd = (eh + 55 - ea) if mov > 0 else (ea - eh - 55)
        mult = math.log(abs(mov) + 1) * 2.2 / (wd * 0.001 + 2.2) if mov != 0 else 1.0
        dlt = 25 * mult * (res - exp_h)
        elo[h], elo[a] = eh + dlt, ea - dlt
        n[h], n[a] = n.get(h, 0) + 1, n.get(a, 0) + 1
    return out


def college_plays(d, games, ranks):
    g = games.with_columns(result=(pl.col("hs") - pl.col("as_")).cast(pl.Float64)).select("game_id", "result")
    rk = pl.DataFrame({"game_id": list(ranks), "rk": [max(v) for v in ranks.values()]}, schema={"game_id": games["game_id"].dtype, "rk": pl.Int64})
    q = (d.filter(pl.col("start.down").is_between(1, 4) & (pl.col("period") <= 4)
                  & (pl.col("rush").fill_null(0) + pl.col("pass").fill_null(0) + pl.col("punt").fill_null(0) + pl.col("fg_attempt").fill_null(0) > 0))
         .join(g, on="game_id", how="inner").join(rk, on="game_id", how="left")
         .with_columns(down=pl.col("start.down"), ydstogo=pl.col("start.distance"), yardline_100=pl.col("start.yardsToEndzone"),
                       score_differential=pl.col("start.pos_score_diff"), game_seconds_remaining=pl.col("start.adj_TimeSecsRem"),
                       half_seconds_remaining=pl.col("start.TimeSecsRem"), qtr=pl.col("period"),
                       posteam_timeouts_remaining=pl.col("start.posTeamTimeouts"), defteam_timeouts_remaining=pl.col("start.defPosTeamTimeouts"),
                       is_home=pl.col("start.is_home").cast(pl.Float64))
         .filter(pl.col("yardline_100").is_between(1, 99) & pl.col("ydstogo").is_between(1, 99) & pl.col("half_seconds_remaining").is_between(0, 1800)
                 & pl.col("posteam_timeouts_remaining").is_between(0, 3) & pl.col("defteam_timeouts_remaining").is_between(0, 3)
                 & (pl.col("score_differential").abs() <= 80) & (pl.col("result") != 0))
         .with_columns(y=pl.when(pl.col("is_home") == 1).then(pl.col("result") > 0).otherwise(pl.col("result") < 0).cast(pl.Float64)))
    return q.select(["season", pl.col("game_id").cast(pl.Utf8), "result", "y", "is_home", "rk"] + SIT).with_columns([pl.col(c).cast(pl.Float32) for c in SIT])


def fit(X, y, w=None):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, l2_regularization=1.0, random_state=0).fit(X, y, sample_weight=w)


def ll(m, X, y):
    p = np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def xy(D, flag=None):
    X = D.select(X_COLS).to_numpy().astype(np.float32)
    if flag is not None:
        X = np.hstack([X, np.full((len(X), 1), flag, np.float32)])
    return X, D["y"].to_numpy()


def cap(D, n):
    return D.sample(n, seed=0) if D.height > n else D


def main():
    N = {}
    for s in range(1999, 2024):
        N[s] = SD.plays(SD.fetch(s)).filter(pl.col("result") != 0)
        print("nfl", s, N[s].height, flush=True)
    raw, gl = {}, []
    for s in range(2004, 2022):  # the public files end at 2021
        raw[s] = fetch_college(s)
        gl.append(college_games(raw[s]))
        print("college", s, raw[s].height, "games", gl[-1].height, flush=True)
    games = pl.concat(gl).sort(["season", "week", "game_id"])
    ranks = college_elo(games)
    C = {}
    for s in range(2008, 2022):
        C[s] = college_plays(raw[s], games.filter(pl.col("season") == s), ranks)
        print("college plays", s, C[s].height, "top65", C[s].filter(pl.col("rk") <= 65).height, "top25", C[s].filter(pl.col("rk") <= 25).height,
              "home-pos win rate", round(float(C[s].filter(pl.col("is_home") == 1)["y"].mean()), 3), flush=True)
    del raw
    rep = {"tests": TESTS, "college_plays": {str(s): {"all": C[s].height, "top65": C[s].filter(pl.col("rk") <= 65).height, "top25": C[s].filter(pl.col("rk") <= 25).height} for s in C}}

    # ---- how different do college plays look? (situation only; game-grouped held-out AUC)
    nfl_ref = pl.concat([N[s] for s in range(2015, 2022)])
    col_ref = pl.concat([C[s] for s in range(2015, 2022)])
    rep["auc_vs_nfl"] = {"college_all": SD.auc(col_ref, nfl_ref, SIT), "college_top65": SD.auc(col_ref.filter(pl.col("rk") <= 65), nfl_ref, SIT),
                         "college_top25": SD.auc(col_ref.filter(pl.col("rk") <= 25), nfl_ref, SIT)}
    print("AUC", rep["auc_vs_nfl"], flush=True)

    arms = ["nfl", "+college_all", "+college_noflag", "+top65", "+top25", "+weighted", "college_only", "nfl4", "nfl4+college_all"]
    res = {a: [] for a in arms}
    for t in TESTS:
        Xte, yte = xy(N[t])
        Xte1 = np.hstack([Xte, np.zeros((len(Xte), 1), np.float32)])
        nfl = pl.concat([N[s] for s in range(1999, t)])
        nfl4 = pl.concat([N[s] for s in range(t - 4, t)])
        col = pl.concat([C[s] for s in range(2008, min(t, 2022))])
        Xn, yn = xy(nfl)
        Xn1 = np.hstack([Xn, np.zeros((len(Xn), 1), np.float32)])
        res["nfl"].append(ll(fit(Xn, yn), Xte, yte))

        def pooled(cc, n=500000, flag=True, base=(Xn, Xn1, yn), w=None):
            cc = cap(cc, n)
            Xc, yc = xy(cc, 1.0 if flag else None)
            Xb = base[1] if flag else base[0]
            m = fit(np.vstack([Xb, Xc]), np.r_[base[2], yc], w)
            return ll(m, Xte1 if flag else Xte, yte)
        res["+college_all"].append(pooled(col))
        res["+college_noflag"].append(pooled(col, flag=False))
        res["+top65"].append(pooled(col.filter(pl.col("rk") <= 65)))
        res["+top25"].append(pooled(col.filter(pl.col("rk") <= 25)))
        # NFL-likeness weights from a domain classifier on training rows (situation only)
        cc = cap(col, 500000)
        Xc0, yc0 = xy(cc)
        k = min(200000, len(Xn), len(Xc0))
        i1, i2 = rng.choice(len(Xn), k, replace=False), rng.choice(len(Xc0), k, replace=False)
        dom = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=0).fit(np.vstack([Xn[i1], Xc0[i2]]), np.r_[np.ones(k), np.zeros(k)])
        p = np.clip(dom.predict_proba(Xc0)[:, 1], 1e-3, 1 - 1e-3)
        wc = np.clip(p / (1 - p), 0, 3)
        Xc1 = np.hstack([Xc0, np.ones((len(Xc0), 1), np.float32)])
        res["+weighted"].append(ll(fit(np.vstack([Xn1, Xc1]), np.r_[yn, yc0], np.r_[np.ones(len(Xn)), wc]), Xte1, yte))
        res["college_only"].append(ll(fit(Xc0, yc0), Xte, yte))
        X4, y4 = xy(nfl4)
        X41 = np.hstack([X4, np.zeros((len(X4), 1), np.float32)])
        res["nfl4"].append(ll(fit(X4, y4), Xte, yte))
        res["nfl4+college_all"].append(pooled(col, base=(X4, X41, y4)))
        print("test", t, {a: round(res[a][-1], 4) for a in arms}, "mean college weight", round(float(wc.mean()), 2), flush=True)
        rep["log_loss"] = res
        json.dump(rep, open(OUT, "w"), indent=1)
    base = np.array(res["nfl"])
    rep["summary"] = {a: {"mean": float(np.mean(res[a])), "delta_vs_nfl": float(np.mean(np.array(res[a]) - base)), "sd": float(np.std(np.array(res[a]) - base)),
                          "better_in": int(np.sum(np.array(res[a]) < base)), "n": len(base)} for a in arms}
    b4 = np.array(res["nfl4"])
    d4 = np.array(res["nfl4+college_all"]) - b4
    rep["summary"]["nfl4+college_all"]["delta_vs_nfl4"] = float(d4.mean())
    rep["summary"]["nfl4+college_all"]["sd_vs_nfl4"] = float(d4.std())
    rep["summary"]["nfl4+college_all"]["better_than_nfl4_in"] = int((d4 < 0).sum())
    json.dump(rep, open(OUT, "w"), indent=1)
    for a in arms:
        print("SUMMARY", a, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep["summary"][a].items()}, flush=True)
    print("COLLEGE_DONE")


if __name__ == "__main__":
    main()
