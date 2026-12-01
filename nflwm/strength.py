"""S7 (D49): as-of-kickoff TEAM and QB state, computed only from games strictly before
the game in question. Replaces static identity embeddings.

No nflfastR model outputs are used (no EP/EPA/WP/CPOE/xpass), only raw yards, downs,
scores, turnovers, sacks.

Team state (per team, per game, pre-kickoff):
  elo                       margin-aware Elo (K=20, home 48, 1/3 regression between seasons)
  off_/def_ rates           EWM (half-life 6 games, 1/3 shrink at season start, prior pseudo-
                            counts to the league mean) of: yards/play, success rate, points/
                            drive, turnover rate, sack rate, explosive rate (>=20 yds),
                            pass rate (offense only meaningful but kept symmetric)
QB state (per passer, per game, pre-kickoff):
  yards/dropback, success rate, sack rate, interception rate; EWM by games played,
  shrunk to the league mean with k=150 dropbacks.
Active QB at a snap (causal): the passer on the team's most recent pass earlier in this
game; before the team's first pass, the passer with most dropbacks in its previous game.
"""

import math
import os

import numpy as np
import polars as pl

from . import features as F

DECAY = 0.5 ** (1 / 6)
SEASON_SHRINK = 2 / 3
PRIOR_N = 30.0        # pseudo-plays of league-mean prior for team rates
QB_K = 150.0          # pseudo-dropbacks for QB shrinkage
RATES = ["ypp", "sr", "to", "sack", "expl", "pass"]
TEAM_COLS = (["elo"] + [f"off_{r}" for r in RATES] + ["off_ppd"]
             + [f"def_{r}" for r in RATES] + ["def_ppd"])
QB_COLS = ["qb_ypd", "qb_sr", "qb_sack", "qb_int", "qb_n"]


def _success(df):
    d, y, togo = pl.col("down"), pl.col("yards_gained").fill_null(0), pl.col("ydstogo")
    return (((d == 1) & (y >= 0.4 * togo)) | ((d == 2) & (y >= 0.6 * togo))
            | (((d == 3) | (d == 4)) & (y >= togo)) | (pl.col("touchdown").fill_null(0) == 1)
            & (pl.col("td_team") == pl.col("posteam")))


def game_stats(seasons, base=None):
    """Per (game, offense team) counts from raw play-by-play."""
    cols = ["game_id", "season", "game_date", "posteam", "defteam", "play_type", "down", "ydstogo",
            "yards_gained", "touchdown", "td_team", "interception", "fumble_lost", "sack",
            "qb_dropback", "passer_player_id", "fixed_drive", "home_team", "away_team",
            "home_score", "away_score", "location"]
    out_t, out_q, out_g = [], [], []
    for s in seasons:
        p = F.load_pbp([s], base or F.DRIVE_DIR, columns=cols)
        # game results from play-by-play itself: team codes match the play rows (nflverse pbp
        # uses current codes LA/LAC/LV for all seasons; schedules use STL/SD/OAK historically)
        out_g.append(p.select("game_id", "season", pl.col("game_date").alias("gameday"), "home_team", "away_team",
                              "home_score", "away_score", "location").unique("game_id"))
        p = p.filter(pl.col("play_type").is_in(["run", "pass"]) & pl.col("posteam").is_not_null())
        p = p.with_columns(sr=_success(p).cast(pl.Float64),
                           to=(pl.col("interception").fill_null(0) + pl.col("fumble_lost").fill_null(0)).clip(0, 1).cast(pl.Float64),
                           sack=pl.col("sack").fill_null(0).cast(pl.Float64),
                           expl=(pl.col("yards_gained").fill_null(0) >= 20).cast(pl.Float64),
                           pas=(pl.col("play_type") == "pass").cast(pl.Float64),
                           y=pl.col("yards_gained").fill_null(0).cast(pl.Float64))
        t = p.group_by(["game_id", "season", "game_date", "posteam", "defteam"]).agg(
            n=pl.len().cast(pl.Float64), ypp=pl.col("y").sum(), sr=pl.col("sr").sum(), to=pl.col("to").sum(),
            sack=pl.col("sack").sum(), expl=pl.col("expl").sum(), pas=pl.col("pas").sum(),
            drives=pl.col("fixed_drive").n_unique().cast(pl.Float64),
            pts=pl.when(pl.col("posteam").first() == pl.col("home_team").first()).then(pl.col("home_score").first())
            .otherwise(pl.col("away_score").first()).cast(pl.Float64))
        out_t.append(t)
        qb = p.filter((pl.col("qb_dropback").fill_null(0) == 1) & pl.col("passer_player_id").is_not_null())
        q = qb.group_by(["game_id", "season", "game_date", "posteam", "passer_player_id"]).agg(
            n=pl.len().cast(pl.Float64), y=pl.col("y").sum(), sr=pl.col("sr").sum(),
            sack=pl.col("sack").sum(), ints=pl.col("interception").fill_null(0).sum().cast(pl.Float64))
        out_q.append(q)
    return pl.concat(out_t), pl.concat(out_q), pl.concat(out_g, how="diagonal_relaxed")


def elo_table(sched, carry=2 / 3, start=None, ends=None):
    """Pre-game Elo for home and away, all games in date order.
    start (D83): callable(team, season, elo_prev) -> season-start Elo, replacing the carry rule.
    ends: optional dict filled with {(team, season): Elo at the end of that season}."""
    g = sched.filter(pl.col("home_score").is_not_null()).sort(["gameday", "game_id"])
    elo, last_season, rows = {}, {}, []
    for r in g.iter_rows(named=True):
        for t in (r["home_team"], r["away_team"]):
            if t not in elo:
                elo[t] = 1500.0
            if last_season.get(t) is not None and last_season[t] != r["season"]:
                if ends is not None:
                    ends[(t, last_season[t])] = elo[t]
                if start is not None:
                    elo[t] = start(t, r["season"], elo[t])
                else:
                    c = carry(t, r["season"]) if callable(carry) else carry  # D74: roster-based carry per team
                    elo[t] = 1500 + (elo[t] - 1500) * c  # D62: carry=0 resets to league average
            last_season[t] = r["season"]
        h, a = elo[r["home_team"]], elo[r["away_team"]]
        rows.append((r["game_id"], r["home_team"], h, r["away_team"], a))
        hfa = 0.0 if (r.get("location") == "Neutral") else 48.0
        exp_h = 1 / (1 + 10 ** (-(h + hfa - a) / 400))
        mov = r["home_score"] - r["away_score"]
        res = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
        wdiff = (h + hfa - a) if mov > 0 else (a - h - hfa)
        mult = math.log(abs(mov) + 1) * 2.2 / (wdiff * 0.001 + 2.2) if mov != 0 else 1.0
        d = 20 * mult * (res - exp_h)
        elo[r["home_team"]] += d
        elo[r["away_team"]] -= d
    return pl.DataFrame(rows, schema=["game_id", "home_team", "elo_home", "away_team", "elo_away"], orient="row")


def ewm_team(t, prior, carry=SEASON_SHRINK):
    """Pre-game EWM rates for each team (offense rows and defense rows)."""
    keys = ["ypp", "sr", "to", "sack", "expl", "pas"]
    rows = []
    for side, team_col in (("off", "posteam"), ("def", "defteam")):
        st = {}
        for r in t.sort(["game_date", "game_id"]).iter_rows(named=True):
            tm = r[team_col]
            s = st.get(tm)
            if s is None:
                s = st[tm] = {"num": {k: 0.0 for k in keys}, "n": 0.0, "pts": 0.0, "drv": 0.0, "season": r["season"]}
            if s["season"] != r["season"]:
                c = carry(tm, r["season"]) if callable(carry) else carry  # D74
                for k in keys:
                    s["num"][k] *= c
                s["n"] *= c
                s["pts"] *= c
                s["drv"] *= c
                s["season"] = r["season"]
            rec = {"game_id": r["game_id"], "team": tm}
            for k in keys:
                rec[f"{side}_{'pass' if k == 'pas' else k}"] = (s["num"][k] + PRIOR_N * prior[k]) / (s["n"] + PRIOR_N)
            rec[f"{side}_ppd"] = (s["pts"] + 3 * prior["ppd"]) / (s["drv"] + 3)
            rows.append((side, rec))
            for k in keys:
                s["num"][k] = DECAY * s["num"][k] + r[k]
            s["n"] = DECAY * s["n"] + r["n"]
            s["pts"] = DECAY * s["pts"] + r["pts"]
            s["drv"] = DECAY * s["drv"] + r["drives"]
    off = pl.DataFrame([r for sd, r in rows if sd == "off"])
    dff = pl.DataFrame([r for sd, r in rows if sd == "def"])
    return off.join(dff, on=["game_id", "team"], how="full", coalesce=True)


def ewm_qb(q, prior, reset_each_season=False):
    rows, st = [], {}
    for r in q.sort(["game_date", "game_id"]).iter_rows(named=True):
        pid = r["passer_player_id"]
        s = st.get(pid) or {"n": 0.0, "y": 0.0, "sr": 0.0, "sack": 0.0, "ints": 0.0, "season": r["season"]}
        if reset_each_season and s.get("season") != r["season"]:  # D62 variant C: QB restarts at league mean
            s = {"n": 0.0, "y": 0.0, "sr": 0.0, "sack": 0.0, "ints": 0.0, "season": r["season"]}
        n = s["n"]
        rows.append({"game_id": r["game_id"], "passer_player_id": pid,
                     "qb_ypd": (s["y"] + QB_K * prior["ypd"]) / (n + QB_K),
                     "qb_sr": (s["sr"] + QB_K * prior["sr"]) / (n + QB_K),
                     "qb_sack": (s["sack"] + QB_K * prior["sack"]) / (n + QB_K),
                     "qb_int": (s["ints"] + QB_K * prior["int"]) / (n + QB_K),
                     "qb_n": n})
        st[pid] = {**{k: DECAY * s[k] + r[k] for k in ("n", "y", "sr", "sack", "ints")}, "season": r["season"]}
    return pl.DataFrame(rows)


FRANCHISE = {"STL": "LA", "LAR": "LA", "SD": "LAC", "OAK": "LV", "JAC": "JAX", "WSH": "WAS"}


def roster_continuity(base=None):
    """D74/D76: share of a team's previous-season NON-QB production (rushing + receiving yards) produced by
    players on its week-1 roster this season. Passing yards are excluded: QB state already follows the player,
    and passing yards would double-count the passer (they reappear as receiving yards). Needs weekly rosters
    (2002+). Team codes mapped to pbp's."""
    import os as _os
    b = base or F.DRIVE_DIR
    ros = pl.read_parquet(_os.path.join(b, "rosters_weekly.parquet"), columns=["season", "week", "team", "gsis_id"]).drop_nulls()
    ros = ros.with_columns(pl.col("team").replace(FRANCHISE))
    wk1 = ros.filter(pl.col("week") == pl.col("week").min().over("season")).select("season", "team", pl.col("gsis_id").alias("pid")).unique()
    ps = pl.read_parquet(_os.path.join(b, "player_stats_week.parquet"))
    tcol = "team" if "team" in ps.columns else "recent_team"
    ycols = [c for c in ("rushing_yards", "receiving_yards") if c in ps.columns]
    ps = (ps.filter(pl.col("season_type") == "REG" if "season_type" in ps.columns else pl.lit(True))
          .select(pl.col("player_id").alias("pid"), "season", pl.col(tcol).replace(FRANCHISE).alias("team"),
                  pl.sum_horizontal([pl.col(c).fill_null(0) for c in ycols]).alias("yds"))
          .group_by(["season", "team", "pid"]).agg(pl.col("yds").sum()))
    prev = ps.with_columns((pl.col("season") + 1).alias("season"))  # last season's production, keyed to this season
    tot = prev.group_by(["season", "team"]).agg(pl.col("yds").sum().alias("tot"))
    kept = prev.join(wk1, on=["season", "team", "pid"], how="inner").group_by(["season", "team"]).agg(pl.col("yds").sum().alias("kept"))
    return tot.join(kept, on=["season", "team"], how="left").with_columns(
        continuity=(pl.col("kept").fill_null(0) / pl.col("tot")).clip(0, 1)).filter(pl.col("season") >= 2003)


def fit_roster_carry(games, cont, fit_seasons=range(2003, 2020)):
    """D74: fit carry = a + b*continuity from point differential per game, season s vs s-1, on seasons
    <= 2019 only (before every rolling-fold validation season). Returns (callable, fit summary)."""
    g = games.filter(pl.col("home_score").is_not_null())
    long = pl.concat([g.select("season", pl.col("home_team").alias("team"), (pl.col("home_score") - pl.col("away_score")).alias("pd")),
                      g.select("season", pl.col("away_team").alias("team"), (pl.col("away_score") - pl.col("home_score")).alias("pd"))])
    pdg = long.group_by(["season", "team"]).agg(pl.col("pd").mean().alias("pd"))
    pair = pdg.join(pdg.with_columns((pl.col("season") + 1).alias("season")).rename({"pd": "pd_prev"}), on=["season", "team"])
    pair = pair.join(cont.select("season", "team", "continuity"), on=["season", "team"], how="left")
    fit = pair.filter(pl.col("season").is_in(list(fit_seasons)) & pl.col("continuity").is_not_null())
    x, c_, y = fit["pd_prev"].to_numpy(), fit["continuity"].to_numpy(), fit["pd"].to_numpy()
    A = np.stack([x, c_ * x], 1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    fixed = float((x @ y) / (x @ x))
    cmap = {(t, s_): float(v) for s_, t, v in cont.select("season", "team", "continuity").iter_rows()}

    def carry(team, season):
        v = cmap.get((FRANCHISE.get(team, team), season))
        return float(np.clip(a + b * v, 0.1, 1.0)) if v is not None else float(np.clip(fixed, 0.1, 1.0))
    summ = {"a": float(a), "b": float(b), "fixed_fit": fixed, "n_team_seasons": int(fit.height),
            "continuity_mean": float(np.mean(c_)), "carry_at_mean": float(a + b * np.mean(c_))}
    return carry, summ


def fit_player_start(games, starts, fit_seasons=range(2003, 2020)):
    """D83: season-start Elo = 1500 + a*(last Elo - 1500) + b . roster quality (QB, rushing, receiving ratings of the
    season-start roster, nflwm/players.py). Fit by least squares on fit_seasons with target = end-of-season Elo from a
    run reset to 1500 each season (depends on that season's results only); last season's Elo from the same run.
    Returns (start callable, summary incl. leave-one-season-out R^2 of Elo-only vs Elo + roster)."""
    ends = {}
    elo_table(games, carry=0.0, ends=ends)
    sv = {(r["team"], r["season"]): r for r in starts.iter_rows(named=True)}
    R = ["qb_val", "rush_val", "rec_val"]
    rows = []
    for (t, s), e in ends.items():
        if s in fit_seasons and (t, s - 1) in ends and (t, s) in sv:
            rows.append([s, e - 1500, ends[(t, s - 1)] - 1500] + [sv[(t, s)][c] for c in R])
    A = np.array(rows, dtype=float)
    yrs, y, X = A[:, 0], A[:, 1], A[:, 2:]

    def loso(cols):
        err, tot = 0.0, 0.0
        for s in np.unique(yrs):
            tr, te = yrs != s, yrs == s
            b = np.linalg.lstsq(X[tr][:, cols], y[tr], rcond=None)[0]
            err += ((y[te] - X[te][:, cols] @ b) ** 2).sum()
            tot += (y[te] ** 2).sum()
        return 1 - err / tot
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    a0 = float(np.linalg.lstsq(X[:, :1], y, rcond=None)[0][0])
    summ = {"n": len(y), "a_last_elo": float(coef[0]), **{f"b_{c}": float(v) for c, v in zip(R, coef[1:])},
            "a_elo_only": a0, "loso_r2_elo_only": float(loso([0])), "loso_r2_elo_plus_roster": float(loso([0, 1, 2, 3]))}

    def start(t, season, elo_prev):
        r = sv.get((t, season))
        roster = sum(coef[1 + i] * r[c] for i, c in enumerate(R)) if r else 0.0
        return 1500 + coef[0] * (elo_prev - 1500) + roster
    return start, summ


def _elo_games(games):
    g = games.filter(pl.col("home_score").is_not_null()).sort(["gameday", "game_id"])
    return [(int(r["season"]), r["home_team"], r["away_team"], float(r["home_score"] - r["away_score"]),
             r.get("location") == "Neutral") for r in g.iter_rows(named=True)]


def _elo_run_loss(G, start, fit_seasons, objective):
    """Run the same Elo recursion as elo_table with a season-start rule; return the mean loss of the pre-game
    prediction on games in fit_seasons. logloss: Elo win probability vs result (ties = 0.5);
    mse: predicted margin (Elo gap + home field) / 25 vs actual margin."""
    elo, last, tot, n = {}, {}, 0.0, 0
    stop = max(fit_seasons)
    for season, h, a, mov, neutral in G:
        if season > stop:
            break
        for t in (h, a):
            if t not in elo:
                elo[t] = 1500.0
            if last.get(t) is not None and last[t] != season:
                elo[t] = start(t, season, elo[t])
            last[t] = season
        eh, ea = elo[h], elo[a]
        hfa = 0.0 if neutral else 48.0
        exp_h = 1 / (1 + 10 ** (-(eh + hfa - ea) / 400))
        if season in fit_seasons:
            if objective == "logloss":
                y = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
                p = min(max(exp_h, 1e-6), 1 - 1e-6)
                tot -= y * math.log(p) + (1 - y) * math.log(1 - p)
            else:
                tot += ((eh + hfa - ea) / 25 - mov) ** 2
            n += 1
        res = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
        wdiff = (eh + hfa - ea) if mov > 0 else (ea - eh - hfa)
        mult = math.log(abs(mov) + 1) * 2.2 / (wdiff * 0.001 + 2.2) if mov != 0 else 1.0
        d = 20 * mult * (res - exp_h)
        elo[h] += d
        elo[a] -= d
    return tot / max(n, 1)


def fit_player_start_direct(games, starts, fit_seasons=range(2003, 2020), objective="logloss", loso=True):
    """D83 (amended, primary): choose (a, b_qb, b_rush, b_rec) of the season-start rule
    elo = 1500 + a*(elo_prev - 1500) + b . roster  by minimising the downstream loss of Elo's own pre-game prediction on
    every game of fit_seasons (Nelder-Mead through the full Elo recursion). Also fits the Elo-only rule (b = 0).
    Leave-one-season-out within fit_seasons compares Elo-only vs Elo + roster out of sample."""
    from scipy.optimize import minimize
    G = _elo_games(games)
    R = ["qb_val", "rush_val", "rec_val"]
    fit_rows = starts.filter(pl.col("season").is_in(list(fit_seasons)))
    sd = {c: float(fit_rows[c].std() or 1.0) for c in R}   # b is in Elo points per SD of each roster term
    sv = {(r["team"], int(r["season"])): {c: r[c] / sd[c] for c in R} for r in starts.iter_rows(named=True)}

    def rule(th):
        def start(t, season, prev):
            r = sv.get((t, season))
            return 1500 + th[0] * (prev - 1500) + (sum(th[1 + i] * r[c] for i, c in enumerate(R)) if r and len(th) > 1 else 0.0)
        return start

    def fit(seasons, k):
        x0 = np.array([2 / 3] + [0.0] * (k - 1))
        simplex = np.vstack([x0] + [x0 + np.eye(k)[i] * (0.2 if i == 0 else 20.0) for i in range(k)])
        res = minimize(lambda th: _elo_run_loss(G, rule(th), set(seasons), objective), x0, method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-7, "maxiter": 800, "initial_simplex": simplex})
        return res.x, float(res.fun)
    fs = list(fit_seasons)
    th_full, l_full = fit(fs, 4)
    th_elo, l_elo = fit(fs, 1)
    summ = {"objective": objective, "a": float(th_full[0]), **{f"b_{c}_elo_per_sd": float(v) for c, v in zip(R, th_full[1:])},
            "roster_sd": sd,
            "fit_loss": l_full, "a_elo_only": float(th_elo[0]), "fit_loss_elo_only": l_elo,
            "fit_loss_carry_2_3": _elo_run_loss(G, rule([2 / 3]), set(fs), objective)}
    if loso:
        lo = {"elo_only": 0.0, "elo_plus_roster": 0.0, "carry_2_3": 0.0}
        for s_ in fs:
            rest = [x for x in fs if x != s_]
            for name, k in (("elo_only", 1), ("elo_plus_roster", 4)):
                th, _ = fit(rest, k)
                lo[name] += _elo_run_loss(G, rule(th), {s_}, objective) / len(fs)
            lo["carry_2_3"] += _elo_run_loss(G, rule([2 / 3]), {s_}, objective) / len(fs)
        summ["loso_mean_loss"] = lo
    return rule(th_full), summ


def build(seasons=range(1999, 2027), base=None, out_dir=None, carry=SEASON_SHRINK, qb_reset=False):
    t, q, games = game_stats(list(seasons), base)
    start = None
    if carry == "players":  # D83: Elo carry estimated from the season-start roster's player ratings
        from . import players as PL
        _, _, starts = PL.build(list(seasons), base)
        _, summ = fit_player_start(games, starts)
        print("PLAYER_CARRY end-Elo regression (diagnostic)", summ, flush=True)
        _, summ_mse = fit_player_start_direct(games, starts, objective="mse")
        print("PLAYER_CARRY direct margin-MSE fit (secondary)", summ_mse, flush=True)
        start, summ_ll = fit_player_start_direct(games, starts, objective="logloss")
        print("PLAYER_CARRY direct log-loss fit (primary, used)", summ_ll, flush=True)
        if out_dir is None:
            os.makedirs("/content/work/results/eval", exist_ok=True)
            import json as _j
            _j.dump({"end_elo_regression": summ, "direct_mse": summ_mse, "direct_logloss": summ_ll},
                    open("/content/work/results/eval/player_carry_fit.json", "w"), indent=1)
        carry = SEASON_SHRINK  # the team EWM rates keep the 2/3 carry; only Elo uses the fitted start
    if carry == "roster":  # D74
        carry, summ = fit_roster_carry(games, roster_continuity(base))
        print("ROSTER_CARRY", summ, flush=True)
    train = t.filter(pl.col("season") <= 2022)
    prior = {k: float(train[k].sum() / train["n"].sum()) for k in ("ypp", "sr", "to", "sack", "expl", "pas")}
    prior["ppd"] = float(train["pts"].sum() / train["drives"].sum())
    qt = q.filter(pl.col("season") <= 2022)
    qprior = {"ypd": float(qt["y"].sum() / qt["n"].sum()), "sr": float(qt["sr"].sum() / qt["n"].sum()),
              "sack": float(qt["sack"].sum() / qt["n"].sum()), "int": float(qt["ints"].sum() / qt["n"].sum())}
    team = ewm_team(t, prior, carry)
    elo = elo_table(games, carry, start=start)  # from pbp game results (consistent team codes), not schedules
    elo_long = pl.concat([elo.select(pl.col("game_id"), pl.col("home_team").alias("team"), pl.col("elo_home").alias("elo")),
                          elo.select(pl.col("game_id"), pl.col("away_team").alias("team"), pl.col("elo_away").alias("elo"))])
    team = team.join(elo_long, on=["game_id", "team"], how="left")
    qbs = ewm_qb(q, qprior, qb_reset)
    # previous-game starter per team (most dropbacks), for the pre-first-pass fallback
    starters = (q.sort("n", descending=True).group_by(["game_id", "posteam"], maintain_order=True).first()
                .sort(["posteam", "game_date"]).with_columns(prev_starter=pl.col("passer_player_id").shift(1).over("posteam"))
                .select("game_id", pl.col("posteam").alias("team"), "prev_starter"))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        team.write_parquet(os.path.join(out_dir, "team_state.parquet"))
        qbs.write_parquet(os.path.join(out_dir, "qb_state.parquet"))
        starters.write_parquet(os.path.join(out_dir, "starters.parquet"))
    return team, qbs, starters, {"team_prior": prior, "qb_prior": qbprior_safe(qprior)}


def qbprior_safe(p):
    return {k: float(v) for k, v in p.items()}


def active_qbs(pbp, nonqb_ids=None):
    """Per play: passer of each team's most recent pass EARLIER in this game (causal).
    D72: with nonqb_ids (players rostered only at non-QB positions), trick-play passers (WR/RB/P/K) never
    become the active QB; passers absent from the rosters (e.g. 1999-2001) are still allowed."""
    p = pbp.sort(["game_id", "play_id"]).select("game_id", "play_id", "posteam", "home_team", "away_team", "passer_player_id",
                                                "qb_dropback")
    out = []
    for side in ("home", "away"):
        ok = ~pl.col("passer_player_id").is_in(list(nonqb_ids)) if nonqb_ids is not None else pl.lit(True)
        last = (pl.when((pl.col("posteam") == pl.col(f"{side}_team")) & pl.col("passer_player_id").is_not_null() & ok)
                .then(pl.col("passer_player_id")).otherwise(None))
        out.append(p.with_columns(last.alias("_l")).with_columns(
            pl.col("_l").shift(1).forward_fill().over("game_id").alias(f"{side}_qb")).select("game_id", "play_id", f"{side}_qb"))
    return out[0].join(out[1], on=["game_id", "play_id"])


def attach(states, pbp_seasons, team, qbs, starters, base=None, nonqb_ids=None):
    """Add home_/away_ team state, Elo diff and active-QB state to pre-snap rows."""
    tcols = [c for c in team.columns if c not in ("game_id", "team")]
    out = []
    for s in pbp_seasons:
        p = F.load_pbp([s], base or F.DRIVE_DIR, columns=["game_id", "play_id", "posteam", "home_team", "away_team",
                                                           "passer_player_id", "qb_dropback"])
        aq = active_qbs(p, nonqb_ids).with_columns(pl.col("play_id").cast(pl.Int64))
        st = states.filter(pl.col("season") == s).with_columns(pl.col("play_id").cast(pl.Int64))
        g = p.select("game_id", "home_team", "away_team").unique()
        st = st.join(aq, on=["game_id", "play_id"], how="left").join(g, on="game_id", how="left")
        for side in ("home", "away"):
            st = st.join(team.rename({c: f"{side}_{c}" for c in tcols}).rename({"team": f"{side}_team"}),
                         on=["game_id", f"{side}_team"], how="left")
            st = st.join(starters.rename({"team": f"{side}_team", "prev_starter": f"{side}_prev_qb"}),
                         on=["game_id", f"{side}_team"], how="left")
            st = st.with_columns(pl.coalesce(f"{side}_qb", f"{side}_prev_qb").alias(f"{side}_qb_id"))
            st = st.join(qbs.rename({c: f"{side}_{c}" for c in QB_COLS}).rename({"passer_player_id": f"{side}_qb_id"}),
                         on=["game_id", f"{side}_qb_id"], how="left")
        out.append(st)
    st = pl.concat(out, how="diagonal_relaxed").with_columns(elo_diff=pl.col("home_elo") - pl.col("away_elo"))
    return st


def state_feature_names(team):
    tcols = [c for c in team.columns if c not in ("game_id", "team")]
    return ([f"home_{c}" for c in tcols] + [f"away_{c}" for c in tcols] + ["elo_diff"]
            + [f"{side}_{c}" for side in ("home", "away") for c in QB_COLS])
