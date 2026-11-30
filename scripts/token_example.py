"""Extract one game's tokens (same filter/order as nflwm/seq.py) for the site's tokenization
graphics. Human-readable values only; no model involved.

    colab exec -s cpu -f scripts/token_example.py --env GAME=2014_21_NE_SEA
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402

GAME = os.environ.get("GAME", "2014_21_NE_SEA")
OUT = os.environ.get("OUT", f"/content/work/results/analysis/token_example_{GAME}.json")


def main():
    season = int(GAME[:4])
    p = F.load_pbp([season]).filter(pl.col("game_id") == GAME).sort("play_id")
    p = p.filter(pl.col("play_type").is_in(list(F.PLAY_TYPES)) & pl.col("game_seconds_remaining").is_not_null())
    rows = []
    for r in p.iter_rows(named=True):
        home_ball = r["posteam"] == r["home_team"]
        rows.append({
            "play_id": int(r["play_id"]), "qtr": r["qtr"], "clock": r["time"], "posteam": r["posteam"],
            "home_ball": bool(home_ball), "down": r["down"], "ydstogo": r["ydstogo"], "yardline_100": r["yardline_100"],
            "home_diff": (r["total_home_score"] or 0) - (r["total_away_score"] or 0),
            "home_score": r["total_home_score"], "away_score": r["total_away_score"],
            "home_to": r["home_timeouts_remaining"], "away_to": r["away_timeouts_remaining"],
            "play_type": r["play_type"], "yards": r["yards_gained"], "touchdown": bool(r["touchdown"] or 0),
            "turnover": bool((r["interception"] or 0) or (r["fumble_lost"] or 0)), "penalty": bool(r["penalty"] or 0),
            "run_gap": r["run_gap"], "run_location": r["run_location"], "pass_length": r["pass_length"],
            "pass_location": r["pass_location"], "desc": (r["desc"] or "")[:180],
            "spread": r["spread_line"], "total": r["total_line"],
        })
    meta = {"game_id": GAME, "home": p["home_team"][0], "away": p["away_team"][0], "season": season,
            "final_home": int(p["home_score"][0]), "final_away": int(p["away_score"][0]), "n_tokens": len(rows)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"meta": meta, "tokens": rows}, open(OUT, "w"), indent=1, default=str)
    print("TOKENS", meta, flush=True)


if __name__ == "__main__":
    main()
