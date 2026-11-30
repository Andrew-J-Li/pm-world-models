"""Profile every nflverse table we use: rows, columns, seasons, date range, games,
plays per season, and per-season non-null coverage of the fields we condition on.

Runs on Colab (data loaded in memory from nflverse; nothing stored locally):
    colab exec -s nfl -f scripts/profile_nflverse.py --timeout 900
Prints one JSON document between PROFILE_JSON_BEGIN / PROFILE_JSON_END markers.
"""

import json
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nflreadpy", "polars", "pyarrow"],
               check=True)
import nflreadpy as nfl  # noqa: E402
import polars as pl  # noqa: E402

FIRST, LAST = 1999, 2026
prof = {}


def coverage(df, cols, by="season"):
    cols = [c for c in cols if c in df.columns]
    out = df.group_by(by).agg([pl.len().alias("rows")] +
                              [pl.col(c).is_not_null().mean().round(3).alias(c) for c in cols])
    return {str(r[by]): {k: v for k, v in r.items() if k != by} for r in out.sort(by).to_dicts()}


def basic(df, date_col=None):
    d = {"rows": df.height, "cols": df.width, "columns": df.columns}
    if "season" in df.columns:
        d["seasons"] = [int(df["season"].min()), int(df["season"].max())]
    if date_col and date_col in df.columns:
        d["date_range"] = [str(df[date_col].min()), str(df[date_col].max())]
    return d


# --- play-by-play (one season at a time: all seasons at once OOMs a standard runtime)
COV_COLS = ["time_of_day", "pass_length", "pass_location", "run_location", "run_gap",
            "air_yards", "passer_player_id", "rusher_player_id", "receiver_player_id", "xpass",
            "spread_line", "total_line", "epa", "wp", "vegas_wp", "weather", "temp", "wind"]
p = {"per_season": {}, "coverage": {}, "play_type_counts": {}, "rows": 0, "games": 0,
     "plays_with_play_type": 0}
for season in range(FIRST, LAST + 1):
    df = nfl.load_pbp([season])
    if not p.get("columns"):
        p["columns"], p["cols"] = df.columns, df.width
    real = df.filter(pl.col("play_type").is_not_null())
    p["rows"] += df.height
    p["games"] += df["game_id"].n_unique()
    p["plays_with_play_type"] += real.height
    p["per_season"][str(season)] = {
        "games": df["game_id"].n_unique(),
        "reg_games": df.filter(pl.col("season_type") == "REG")["game_id"].n_unique(),
        "post_games": df.filter(pl.col("season_type") == "POST")["game_id"].n_unique(),
        "rows": df.height, "plays": real.height,
        "first_date": str(df["game_date"].min()), "last_date": str(df["game_date"].max()),
        "max_week": int(df["week"].max()),
    }
    p["coverage"].update(coverage(real, COV_COLS))
    for k, v in real.group_by("play_type").len().iter_rows():
        p["play_type_counts"][k] = p["play_type_counts"].get(k, 0) + v
    del df, real
    print("pbp", season, "ok", flush=True)
p["seasons"] = [FIRST, LAST]
prof["pbp"] = p

# --- schedules
sch = nfl.load_schedules()
s = basic(sch, "gameday")
s["games_per_season"] = {str(k): v for k, v in sch.group_by("season").len().sort("season").iter_rows()}
s["coverage"] = coverage(sch, ["spread_line", "total_line", "home_moneyline", "away_moneyline",
                               "home_score", "away_score"])
prof["schedules"] = s

# --- participation
part = nfl.load_participation(list(range(2016, 2026)))
part = part.with_columns(pl.col("nflverse_game_id").str.slice(0, 4).cast(pl.Int32).alias("season"))
q = basic(part)
q["coverage"] = coverage(part, ["offense_formation", "offense_personnel", "defense_personnel",
                                "defenders_in_box", "number_of_pass_rushers", "offense_players",
                                "defense_players", "defense_man_zone_type",
                                "defense_coverage_type", "route", "time_to_throw", "was_pressure"])
q["coverage_type_counts"] = dict(part.group_by("defense_coverage_type").len()
                                 .sort("len", descending=True).head(20).iter_rows())
prof["participation"] = q

# --- FTN charting
# per season: seasons disagree on the date_pulled timezone, so concat fails otherwise
_ftn = []
for _s in range(2022, LAST + 1):
    try:
        _ftn.append(nfl.load_ftn_charting([_s]).drop("date_pulled", strict=False))
    except Exception as e:
        print("ftn", _s, "unavailable:", str(e)[:100])
ftn = pl.concat(_ftn, how="diagonal_relaxed")
f = basic(ftn)
f["coverage"] = coverage(ftn, ["is_play_action", "is_rpo", "is_screen_pass", "is_motion",
                               "n_blitzers", "n_pass_rushers", "qb_location", "read_thrown"])
prof["ftn_charting"] = f

# --- player stats / rosters / players
ps = nfl.load_player_stats(list(range(FIRST, LAST + 1)))
prof["player_stats_week"] = {**basic(ps), "players": ps["player_id"].n_unique(),
                             "rows_per_season": {str(k): v for k, v in
                                                 ps.group_by("season").len().sort("season").iter_rows()}}
del ps
ro = nfl.load_rosters_weekly(list(range(2002, LAST + 1)))
prof["rosters_weekly"] = {**basic(ro), "rows_per_season": {str(k): v for k, v in
                                                           ro.group_by("season").len().sort("season").iter_rows()}}
del ro
pl_ = nfl.load_players()
prof["players"] = basic(pl_)

print("PROFILE_JSON_BEGIN")
print(json.dumps(prof, default=str))
print("PROFILE_JSON_END")
