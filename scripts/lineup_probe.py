"""D93 probe: how much could knowing who is actually on the field add to a pregame prediction?

Game-level, pregame home-win log loss, walk-forward: for each test season T in 2016-2023 a logistic regression is fitted
on 2014..T-1 and scored on T (never 2024+). Everything is a home-minus-away difference.

Arms:
  elo            our causal Elo difference (K=20, home 48, 2/3 offseason carry)
  +qb            + is the usual quarterback available (weekly roster status ACT), pregame-knowable
  +pregame       + availability by position group (QB, OL, skill, DL, LB, DB): the share of the team's snaps over its last
                 4 games held by players whose weekly roster status for this game is ACT (inactives are declared before kickoff)
  +oracle        the same shares computed from who actually played a snap in this game. NOT knowable before kickoff:
                 an upper bound on what a perfect lineup forecast (weighted by playing time) could add
  +spread        Elo + the closing Vegas spread (the ceiling: the line prices injuries, depth and matchups)
  spread         the closing spread alone

Leak check for the pregame arm: how often a player listed as not ACT for a week nevertheless played snaps that week.

Data: nflverse snap counts (2013+), weekly rosters, players crosswalk (streamed into memory); schedule file passed in.

    python scripts/lineup_probe.py <games.parquet> results/eval/lineup_probe.json
"""
import io
import json
import math
import sys
import urllib.request

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

GAMES, OUT = sys.argv[1], sys.argv[2]
REL = "https://github.com/nflverse/nflverse-data/releases/download/"
FR = {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV", "JAC": "JAX", "WSH": "WAS"}
GROUP = {"QB": "qb", "T": "ol", "G": "ol", "C": "ol", "OL": "ol", "RB": "skill", "WR": "skill", "TE": "skill", "FB": "skill",
         "DE": "dl", "DT": "dl", "NT": "dl", "DL": "dl", "LB": "lb", "OLB": "lb", "ILB": "lb", "MLB": "lb",
         "CB": "db", "S": "db", "FS": "db", "SS": "db", "DB": "db"}
GROUPS = ["qb", "ol", "skill", "dl", "lb", "db"]
TESTS = list(range(2016, 2024))


def get(u):
    b = urllib.request.urlopen(urllib.request.Request(REL + u, headers={"User-Agent": "python-urllib"}), timeout=300).read()
    return pl.read_parquet(io.BytesIO(b))


def elo_diffs(g):
    elo, last, out = {}, {}, {}
    for gid, season, h, a, hs, as_, loc in g.select("game_id", "season", "home", "away", "home_score", "away_score", "location").iter_rows():
        for t in (h, a):
            elo.setdefault(t, 1500.0)
            if last.get(t) is not None and last[t] != season:
                elo[t] = 1500 + (elo[t] - 1500) * 2 / 3
            last[t] = season
        hfa = 0.0 if loc == "Neutral" else 48.0
        out[gid] = (elo[h] - elo[a] + hfa) / 100
        exp_h = 1 / (1 + 10 ** (-(elo[h] + hfa - elo[a]) / 400))
        mov = hs - as_
        res = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
        wd = (elo[h] + hfa - elo[a]) if mov > 0 else (elo[a] - elo[h] - hfa)
        mult = math.log(abs(mov) + 1) * 2.2 / (wd * 0.001 + 2.2) if mov != 0 else 1.0
        d = 20 * mult * (res - exp_h)
        elo[h] += d
        elo[a] -= d
    return out


def main():
    g = (pl.read_parquet(GAMES).filter(pl.col("home_score").is_not_null())
         .with_columns(home=pl.col("home_team").replace(FR), away=pl.col("away_team").replace(FR)).sort(["gameday", "game_id"]))
    ed = elo_diffs(g)
    g = g.filter(pl.col("season").is_between(2013, 2023))
    cross = get("players/players.parquet")
    pc = [c for c in ("pfr_id", "gsis_id") if c in cross.columns]
    cross = cross.select(pc).drop_nulls().unique("pfr_id")
    p2g = dict(zip(cross["pfr_id"].to_list(), cross["gsis_id"].to_list()))
    snaps, act = [], {}
    for s in range(2013, 2024):
        sc = get(f"snap_counts/snap_counts_{s}.parquet").with_columns(team=pl.col("team").replace(FR))
        snaps.append(sc.select("game_id", "season", "week", "team", "pfr_player_id", "position", "offense_snaps", "defense_snaps"))
        r = get(f"weekly_rosters/roster_weekly_{s}.parquet").with_columns(team=pl.col("team").replace(FR)).drop_nulls(["gsis_id", "week"])
        for (wk, tm), x in r.filter(pl.col("status") == "ACT").group_by(["week", "team"]):
            act[(s, int(wk), tm)] = set(x["gsis_id"].to_list())
        print("season", s, "snap rows", sc.height, "roster rows", r.height, flush=True)
    S = pl.concat(snaps).with_columns(grp=pl.col("position").replace_strict(GROUP, default=None),
                                      snaps=pl.col("offense_snaps").fill_null(0) + pl.col("defense_snaps").fill_null(0),
                                      gsis=pl.col("pfr_player_id").replace_strict(p2g, default=None)).filter(pl.col("grp").is_not_null() & (pl.col("snaps") > 0))
    mapped = float((S["gsis"].is_not_null() * S["snaps"]).sum() / S["snaps"].sum())
    print("snap-weighted share of players with a gsis id:", round(mapped, 4), flush=True)
    by_tg = {k: x for k, x in S.group_by(["game_id", "team"])}
    hist, feats, leak_n, leak_d = {}, {}, 0, 0
    for gid, season, week, h, a in g.select("game_id", "season", "week", "home", "away").iter_rows():
        for t in (h, a):
            cur = by_tg.get((gid, t))
            if cur is None:
                continue
            played = dict(zip(cur["pfr_player_id"].to_list(), cur["grp"].to_list()))
            past = hist.get(t, [])
            roster = act.get((season, int(week), t))
            f = {}
            if len(past) >= 2:
                w = {}
                for pg in past[-4:]:
                    for pid, grp, n in pg:
                        w[(pid, grp)] = w.get((pid, grp), 0.0) + n
                for grp in GROUPS:
                    tot = sum(n for (pid, gg), n in w.items() if gg == grp)
                    if tot <= 0:
                        continue
                    f[f"oracle_{grp}"] = sum(n for (pid, gg), n in w.items() if gg == grp and pid in played) / tot
                    if roster is not None:
                        ok = [(pid, n) for (pid, gg), n in w.items() if gg == grp and p2g.get(pid)]
                        tk = sum(n for _, n in ok)
                        if tk > 0:
                            f[f"pre_{grp}"] = sum(n for pid, n in ok if p2g[pid] in roster) / tk
                if roster is not None:  # leak check: listed not-ACT but played
                    for pid in played:
                        gs = p2g.get(pid)
                        if gs:
                            leak_d += 1
                            leak_n += gs not in roster
            feats[(gid, t)] = f
            hist.setdefault(t, []).append(list(zip(cur["pfr_player_id"].to_list(), cur["grp"].to_list(), cur["snaps"].to_list())))
    rows = []
    for gid, season, h, a, res, spread in g.select("game_id", "season", "home", "away", "result", "spread_line").iter_rows():
        fh, fa = feats.get((gid, h), {}), feats.get((gid, a), {})
        if res == 0 or spread is None:
            continue
        r = {"game_id": gid, "season": season, "y": float(res > 0), "elo": ed[gid], "spread": spread / 7}
        for k in [f"{p}_{grp}" for p in ("oracle", "pre") for grp in GROUPS]:
            r[k] = (fh[k] - fa[k]) if (k in fh and k in fa) else None
        rows.append(r)
    D = pl.DataFrame(rows).filter(pl.col("season") >= 2014)
    lineup = [f"{p}_{grp}" for p in ("oracle", "pre") for grp in GROUPS]
    cov = {k: float(D[k].is_not_null().mean()) for k in lineup}
    D = D.drop_nulls(lineup)
    print("games with every lineup feature:", D.height, "coverage", {k: round(v, 3) for k, v in cov.items()}, flush=True)
    print("avail means (abs diff):", {k: round(float(D[k].abs().mean()), 3) for k in lineup}, flush=True)
    arms = {"elo": ["elo"], "+qb": ["elo", "pre_qb"], "+pregame": ["elo"] + [f"pre_{x}" for x in GROUPS], "+oracle": ["elo"] + [f"oracle_{x}" for x in GROUPS],
            "+spread": ["elo", "spread"], "spread": ["spread"], "+spread+pregame": ["elo", "spread"] + [f"pre_{x}" for x in GROUPS]}
    P = {a: [] for a in arms}
    Y, SE = [], []
    coefs = {}
    for t in TESTS:
        tr, te = D.filter(pl.col("season") < t), D.filter(pl.col("season") == t)
        Y += te["y"].to_list()
        SE += [t] * te.height
        for a, cols in arms.items():
            mu, sd = tr.select(cols).to_numpy().mean(0), tr.select(cols).to_numpy().std(0) + 1e-9
            m = LogisticRegression(C=1.0, max_iter=1000).fit((tr.select(cols).to_numpy() - mu) / sd, tr["y"].to_numpy())
            P[a] += m.predict_proba((te.select(cols).to_numpy() - mu) / sd)[:, 1].tolist()
            if t == TESTS[-1]:
                coefs[a] = dict(zip(cols, [round(float(c), 3) for c in m.coef_[0]]))
    y = np.array(Y)
    ll = lambda p: -(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - np.array(p), 1e-6, 1)))
    L = {a: ll(np.array(P[a])) for a in arms}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    rep = {"n_games": int(len(y)), "tests": TESTS, "snap_gsis_coverage": mapped, "feature_coverage": cov,
           "not_act_but_played_share": leak_n / max(leak_d, 1), "coefs_last_fold": coefs, "arms": {}}
    for a in arms:
        d = L[a] - L["elo"]
        bs = [d[i].mean() for i in idx]
        per = [float(d[np.array(SE) == t].mean()) for t in TESTS]
        rep["arms"][a] = {"log_loss": float(L[a].mean()), "delta_vs_elo": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          "seasons_better": int(sum(x < 0 for x in per)), "per_season_delta": per}
        print("ARM", a, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep["arms"][a].items() if k != "per_season_delta"}, flush=True)
    d2 = L["+spread+pregame"] - L["+spread"]
    rep["pregame_beyond_spread"] = {"delta": float(d2.mean()), "ci95": [float(np.percentile([d2[i].mean() for i in idx], 2.5)), float(np.percentile([d2[i].mean() for i in idx], 97.5))]}
    print("pregame beyond spread", rep["pregame_beyond_spread"], "| not-ACT-but-played share", round(rep["not_act_but_played_share"], 4), flush=True)
    print("coefs", coefs.get("+pregame"), coefs.get("+oracle"), flush=True)
    json.dump(rep, open(OUT, "w"), indent=1)
    print("LINEUP_DONE")


if __name__ == "__main__":
    main()
