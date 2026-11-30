"""D68: per-play causal injury state for every season (nflwm/injury.py), with diagnostics.
    colab exec -s cpu -f scripts/build_injury.py --env NFLVERSE_DIR=/content/work/data/nflverse
Writes /content/work/data/injury/inj_{season}.parquet and results/eval/injury_parse.json."""
import json
import os
import sys

sys.path.insert(0, "/content")
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import injury as I  # noqa: E402

OUT = os.environ.get("INJ_DIR", "/content/work/data/injury")
RES = os.environ.get("RES", "/content/work/results/eval/injury_parse.json")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.dirname(RES), exist_ok=True)
ros = pl.read_parquet(os.path.join(F.DRIVE_DIR, "rosters_weekly.parquet"))
print("roster cols", [c for c in ros.columns if c in ("season", "week", "team", "jersey_number", "position", "full_name")], flush=True)
diag = {}
for s in range(1999, 2027):
    p = F.load_pbp([s], columns=["game_id", "play_id", "season", "week", "home_team", "away_team", "desc", "posteam", "passer_player_id"])
    p = p.with_columns(pl.col("play_id").cast(pl.Int64))
    df, d, logs = I.build(p, ros.filter(pl.col("season") == s))
    df.write_parquet(os.path.join(OUT, f"inj_{s}.parquet"))
    d["inj_per_game"] = round(d["injuries"] / max(d["games"], 1), 2)
    d["share_plays_nonzero"] = round(float((df["d_inj_total"] != 0).mean()), 3)
    d["share_plays_qb_changed"] = round(float((df["d_qb_changed"] != 0).mean()), 3)
    if s == 2024:
        d["examples"] = [list(map(str, e)) for e in logs[:12]]
    diag[s] = d
    print("INJ", s, {k: v for k, v in d.items() if k != "examples"}, flush=True)
json.dump(diag, open(RES, "w"), indent=1)
print("INJ_DONE", flush=True)
