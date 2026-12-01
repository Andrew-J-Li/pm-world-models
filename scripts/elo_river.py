"""Football IQ graphic: every team's Elo through one season (nflwm.strength.elo_table, same rule
the models use), from nflverse schedules. Highlights are chosen from the data: the Super Bowl
teams and the season's biggest regular-season riser and faller.
    python scripts/elo_river.py <games.parquet> <season> <out.json>"""
import json
import math
import sys

import polars as pl

sys.path.insert(0, ".")
from nflwm.strength import FRANCHISE, elo_table  # noqa: E402

games_path, season, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
g = (pl.read_parquet(games_path).filter(pl.col("season") <= season)
     .with_columns(pl.col("home_team").replace(FRANCHISE), pl.col("away_team").replace(FRANCHISE)))
pre = elo_table(g, carry=2 / 3)
s = g.filter(pl.col("season") == season).select("game_id", "week", "game_type", "home_team", "away_team", "home_score", "away_score", "location")
s = s.join(pre.select("game_id", "elo_home", "elo_away"), on="game_id").sort(["week", "game_id"])
paths = {}
for r in s.iter_rows(named=True):
    h, a = r["elo_home"], r["elo_away"]
    hfa = 0.0 if r["location"] == "Neutral" else 48.0
    exp_h = 1 / (1 + 10 ** (-(h + hfa - a) / 400))
    mov = r["home_score"] - r["away_score"]
    res = 1.0 if mov > 0 else 0.0 if mov < 0 else 0.5
    wdiff = (h + hfa - a) if mov > 0 else (a - h - hfa)
    mult = math.log(abs(mov) + 1) * 2.2 / (wdiff * 0.001 + 2.2) if mov != 0 else 1.0
    d = 20 * mult * (res - exp_h)  # identical to elo_table's update
    for t, before, after in ((r["home_team"], h, h + d), (r["away_team"], a, a - d)):
        p = paths.setdefault(t, [])
        if not p:
            p.append([r["week"] - 1, round(before, 1)])
        p.append([r["week"], round(after, 1)])
sb = s.filter(pl.col("game_type") == "SB").row(0, named=True)
champ = sb["home_team"] if sb["home_score"] > sb["away_score"] else sb["away_team"]
runner = sb["away_team"] if champ == sb["home_team"] else sb["home_team"]
reg_end = s.filter(pl.col("game_type") == "REG")["week"].max()
delta = {t: [x for x in p if x[0] <= reg_end][-1][1] - p[0][1] for t, p in paths.items()}
others = {t: v for t, v in delta.items() if t not in (champ, runner)}
riser, faller = max(others, key=others.get), min(others, key=others.get)
json.dump({"season": season, "paths": paths, "champion": champ, "runner_up": runner, "riser": riser, "faller": faller,
           "riser_delta": round(delta[riser], 1), "faller_delta": round(delta[faller], 1), "reg_end_week": reg_end,
           "source": "nflverse schedules (games.parquet); nflwm.strength.elo_table, carry 2/3"}, open(out, "w"), indent=1)
print("ELO", season, "champ", champ, "runner", runner, "riser", riser, round(delta[riser], 1), "faller", faller, round(delta[faller], 1))
