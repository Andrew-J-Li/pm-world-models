"""D81: player ratings for ball carriers and receivers, and each team's expected-lineup strength.

Causal: everything for game g uses only games strictly before g, plus information published before
kickoff (weekly roster status, the week's injury report). No nflfastR model outputs (no EPA/WP):
raw yards and success only, like nflwm/strength.py.

Per player (EWM by the player's games, half-life 6 games, carry 2/3 of the counts into a new season,
shrunk to the league mean with pseudo-counts):
  rush: yards per carry, success rate        (designed runs: rusher on run plays, QB scrambles excluded)
  recv: yards per target, success rate        (receiver on pass plays; incomplete targets count, 0 yards)
  usage: EWM carries and targets              (who the team actually uses)

Per team and game (pre-kickoff):
  candidates  = players on the team's weekly roster with status ACT (2002+), else players whose most
                recent team is this team (1999-2001); minus players listed Out/Doubtful on that week's
                injury report (2009+)
  rush_val    = usage-weighted mean of (ypc - league ypc) over available candidates; rush_sr_val likewise
  rec_val, rec_sr_val for targets
  rush_missing, rec_missing = share of the team's recent usage held by its players who are NOT available
metric="epa" (D81 arm): the same ratings from nflfastR EPA per touch (success = EPA > 0) instead of raw
yards. EPA comes from nflfastR's expected-points model, fit on many seasons, so it can carry a little
information from later seasons; the yards version is the leakage-clean primary.
Features enter the models as home - away differences (d_*), centred at 0 so the flip negation is exact.
"""
import os

import numpy as np
import polars as pl

from . import features as F

DECAY = 0.5 ** (1 / 6)
CARRY = 2 / 3
K_RUSH, K_TGT, K_PASS = 60.0, 50.0, 150.0
STATS = ("rn", "ry", "rsr", "tn", "ty", "tsr", "pn", "py", "psr")
FRANCHISE = {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV", "JAC": "JAX", "WSH": "WAS",
             "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "SL": "LA"}
TEAM_FEATS = ["rush_val", "rush_sr_val", "rec_val", "rec_sr_val", "rush_missing", "rec_missing"]
FEATURES = [f"d_{c}" for c in TEAM_FEATS] + ["pl_roster_avail", "pl_report_avail"]  # D81 amendment: coverage flags
# pl_roster_avail: both teams' weekly ACT rosters exist (2002+); pl_report_avail: the week's injury report exists (2009+).
# Symmetric (unchanged by the flip). They let the model separate "no player missing" from "no data on who is missing".


def _success():
    d, y, togo = pl.col("down"), pl.col("yards_gained").fill_null(0), pl.col("ydstogo")
    return ((d == 1) & (y >= 0.4 * togo)) | ((d == 2) & (y >= 0.6 * togo)) | (((d == 3) | (d == 4)) & (y >= togo))


def player_games(seasons, base=None, metric="yards"):
    cols = ["game_id", "season", "week", "game_date", "posteam", "play_type", "down", "ydstogo", "yards_gained",
            "rusher_player_id", "receiver_player_id", "qb_scramble", "passer_player_id", "qb_dropback"] + (["epa"] if metric == "epa" else [])
    out = []
    for s in seasons:
        p = F.load_pbp([s], base or F.DRIVE_DIR, columns=cols).filter(pl.col("posteam").is_not_null())
        if metric == "epa":
            p = p.with_columns(sr=(pl.col("epa").fill_null(0) > 0).cast(pl.Float64), y=pl.col("epa").fill_null(0).cast(pl.Float64))
        else:
            p = p.with_columns(sr=_success().cast(pl.Float64), y=pl.col("yards_gained").fill_null(0).cast(pl.Float64))
        ru = (p.filter((pl.col("play_type") == "run") & pl.col("rusher_player_id").is_not_null() & (pl.col("qb_scramble").fill_null(0) == 0))
              .group_by(["game_id", "season", "week", "game_date", "posteam", pl.col("rusher_player_id").alias("pid")])
              .agg(rn=pl.len().cast(pl.Float64), ry=pl.col("y").sum(), rsr=pl.col("sr").sum()))
        re = (p.filter((pl.col("play_type") == "pass") & pl.col("receiver_player_id").is_not_null())
              .group_by(["game_id", "season", "week", "game_date", "posteam", pl.col("receiver_player_id").alias("pid")])
              .agg(tn=pl.len().cast(pl.Float64), ty=pl.col("y").sum(), tsr=pl.col("sr").sum()))
        pa = (p.filter((pl.col("qb_dropback").fill_null(0) == 1) & pl.col("passer_player_id").is_not_null())
              .group_by(["game_id", "season", "week", "game_date", "posteam", pl.col("passer_player_id").alias("pid")])
              .agg(pn=pl.len().cast(pl.Float64), py=pl.col("y").sum(), psr=pl.col("sr").sum()))
        k = ["game_id", "season", "week", "game_date", "posteam", "pid"]
        out.append(ru.join(re, on=k, how="full", coalesce=True).join(pa, on=k, how="full", coalesce=True).fill_null(0.0))
    return pl.concat(out)


def _avail_tables(base=None):
    """(season, week, team) -> set of ACT gsis ids; and -> set of Out/Doubtful ids. Missing files -> empty."""
    d = base or F.DRIVE_DIR
    act, out = {}, {}
    rp = os.path.join(d, "rosters_weekly.parquet")
    if os.path.exists(rp):
        r = pl.read_parquet(rp, columns=["season", "week", "team", "gsis_id", "status"]).drop_nulls(["gsis_id", "team", "season", "week"])
        print("ROSTER_STATUS", dict(r.group_by("status").len().sort("len", descending=True).head(8).iter_rows()), flush=True)
        r = r.filter(pl.col("status") == "ACT")
        for (s, w, t), g in r.group_by(["season", "week", "team"]):
            act[(int(s), int(w), FRANCHISE.get(t, t))] = set(g["gsis_id"].to_list())
    ip = os.path.join(d, "injuries")
    files = [os.path.join(ip, f) for f in os.listdir(ip)] if os.path.isdir(ip) else ([ip + ".parquet"] if os.path.exists(ip + ".parquet") else [])
    for f in files:
        i = pl.read_parquet(f).select("season", "week", "team", "gsis_id", "report_status").drop_nulls(["gsis_id", "team", "season", "week"])
        i = i.filter(pl.col("report_status").is_in(["Out", "Doubtful"]))
        for (s, w, t), g in i.group_by(["season", "week", "team"]):
            out[(int(s), int(w), FRANCHISE.get(t, t))] = set(g["gsis_id"].to_list())
    return act, out, {k[0] for k in out}


def build(seasons=range(1999, 2027), base=None, prior_seasons=2022, metric="yards"):
    pg = player_games(list(seasons), base, metric).with_columns(pl.col("posteam").replace(FRANCHISE))
    tr = pg.filter(pl.col("season") <= prior_seasons)
    pr = {"ypc": float(tr["ry"].sum() / tr["rn"].sum()), "rsr": float(tr["rsr"].sum() / tr["rn"].sum()),
          "ypt": float(tr["ty"].sum() / tr["tn"].sum()), "tsr": float(tr["tsr"].sum() / tr["tn"].sum()),
          "ypd": float(tr["py"].sum() / tr["pn"].sum())}
    act, out, report_seasons = _avail_tables(base)
    games = pg.select("game_id", "season", "week", "game_date", "posteam").unique().sort(["game_date", "game_id"])
    by_game = {k[0]: g for k, g in pg.group_by(["game_id"])}
    st, last_team = {}, {}            # pid -> state dict; pid -> most recent team
    rows, starts, diag = [], [], {"act_used": 0, "team_games": 0, "out_removed": 0}
    seen_start = set()
    order = games.group_by(["game_id"], maintain_order=True).agg(pl.col("season").first(), pl.col("week").first(),
                                                                pl.col("posteam"))
    for gid, season, week, teams in order.iter_rows():
        for t in teams:  # pre-game features from the state BEFORE this game
            diag["team_games"] += 1
            a = act.get((season, week, t))
            cands = ({p for p in a if p in st} if a else {p for p, lt in last_team.items() if lt == t})
            if a:
                diag["act_used"] += 1
            pool = {p for p, lt in last_team.items() if lt == t} | cands
            o = out.get((season, week, t), set())
            diag["out_removed"] += len(cands & o)
            avail = cands - o
            if (season, t) not in seen_start:  # D83: season-start roster quality (no injury filter), each player's latest rating
                seen_start.add((season, t))
                sv = {"season": season, "team": t, "roster_from_act": bool(a)}
                for kind, n, y, K, mu in (("rush", "rn", "ry", K_RUSH, pr["ypc"]), ("rec", "tn", "ty", K_TGT, pr["ypt"])):
                    w = {p: st[p][n] for p in cands if st[p][n] > 0}
                    tot = sum(w.values())
                    sv[f"{kind}_val"] = (sum(wi * ((st[p][y] + K * mu) / (st[p][n] + K) - mu) for p, wi in w.items()) / tot) if tot else 0.0
                qbs = [p for p in cands if st[p]["pn"] > 0]
                q = max(qbs, key=lambda p: st[p]["pn"]) if qbs else None
                sv["qb_val"] = ((st[q]["py"] + K_PASS * pr["ypd"]) / (st[q]["pn"] + K_PASS) - pr["ypd"]) if q else 0.0
                starts.append(sv)
            r = {"game_id": gid, "team": t, "roster_avail": 1.0 if a else 0.0, "report_avail": 1.0 if season in report_seasons else 0.0}
            for kind, n, y, sr, K, mu_y, mu_sr in (("rush", "rn", "ry", "rsr", K_RUSH, pr["ypc"], pr["rsr"]),
                                                    ("rec", "tn", "ty", "tsr", K_TGT, pr["ypt"], pr["tsr"])):
                use_all = sum(st[p][n] for p in pool if p in st)
                w = {p: st[p][n] for p in avail if st[p][n] > 0}
                tot = sum(w.values())
                if tot > 0:
                    r[f"{kind}_val"] = sum(wi * ((st[p][y] + K * mu_y) / (st[p][n] + K) - mu_y) for p, wi in w.items()) / tot
                    r[f"{kind}_sr_val"] = sum(wi * ((st[p][sr] + K * mu_sr) / (st[p][n] + K) - mu_sr) for p, wi in w.items()) / tot
                else:
                    r[f"{kind}_val"] = r[f"{kind}_sr_val"] = 0.0
                miss = sum(st[p][n] for p in pool if p in st and p not in avail)
                r[f"{kind}_missing"] = miss / use_all if use_all > 0 else 0.0
            rows.append(r)
        g = by_game[gid]
        for rr in g.iter_rows(named=True):  # update after the game
            p = rr["pid"]
            s = st.get(p)
            if s is None:
                s = {k: 0.0 for k in STATS}
                s["season"] = rr["season"]
            elif s["season"] != rr["season"]:
                s = {**{k: CARRY * s[k] for k in STATS}, "season": rr["season"]}
            st[p] = {**{k: DECAY * s[k] + rr[k] for k in STATS}, "season": rr["season"]}
            last_team[p] = rr["posteam"]
    diag["prior"] = pr
    return pl.DataFrame(rows), diag, pl.DataFrame(starts)
