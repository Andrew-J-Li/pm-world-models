"""Download nflverse data into Google Drive (run inside a Colab session with Drive
mounted at /content/drive). Nothing is stored on the local machine.

    colab exec -s nfl -f scripts/fetch_nflverse.py

Writes parquet files to /content/drive/MyDrive/pm-world-models/data/nflverse/ and a
manifest.json with row counts, seasons and file sizes.
"""

import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nflreadpy", "polars", "pyarrow"],
               check=True)
import nflreadpy as nfl  # noqa: E402

OUT = os.environ.get("NFLVERSE_OUT", "/content/drive/MyDrive/pm-world-models/data/nflverse")
os.makedirs(OUT, exist_ok=True)
FIRST, LAST = 1999, 2026

manifest = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tables": {}}


def save(name, df, by_season=False):
    path = os.path.join(OUT, f"{name}.parquet")
    df.write_parquet(path)
    info = {"rows": df.height, "cols": df.width, "bytes": os.path.getsize(path)}
    if "season" in df.columns:
        seasons = sorted(df["season"].unique().to_list())
        info["seasons"] = [seasons[0], seasons[-1]] if seasons else []
        if by_season:
            info["rows_by_season"] = {str(k): v for k, v in
                                      df.group_by("season").len().sort("season").iter_rows()}
    manifest["tables"][name] = info
    print(f"{name}: {info['rows']:,} rows, {info['bytes']/1e6:.1f} MB", flush=True)


# PBP one file per season: all seasons at once OOMs a standard Colab runtime.
os.makedirs(os.path.join(OUT, "pbp"), exist_ok=True)
pbp_info = {}
for season in range(FIRST, LAST + 1):
    path = os.path.join(OUT, "pbp", f"pbp_{season}.parquet")
    df = None
    for attempt in range(6):  # GitHub release downloads fail transiently (500s, truncated files): retry each season
        try:
            df = nfl.load_pbp([season])
            break
        except Exception as e:
            print(f"pbp {season}: retry {attempt} after {e!r}"[:200], flush=True)
            time.sleep(15 * (attempt + 1))
    if df is None:
        print(f"pbp {season}: FAILED", flush=True)
        continue
    df.write_parquet(path)
    pbp_info[str(season)] = {"rows": df.height, "bytes": os.path.getsize(path)}
    print(f"pbp {season}: {df.height:,} rows", flush=True)
    del df
manifest["tables"]["pbp"] = {"per_season": pbp_info, "cols": 372}


def _ftn():
    import polars as pl
    parts = [nfl.load_ftn_charting([s]).drop("date_pulled", strict=False)
             for s in range(2022, LAST + 1)]
    return pl.concat(parts, how="diagonal_relaxed")


def _injuries():
    import polars as pl
    return pl.concat([nfl.load_injuries([s]) for s in range(2009, LAST + 1)],
                     how="diagonal_relaxed")


jobs = [
    ("ftn_charting", _ftn, True),
    ("injuries", _injuries, True),
    ("schedules", lambda: nfl.load_schedules(), False),
    ("rosters_weekly", lambda: nfl.load_rosters_weekly(list(range(2002, LAST + 1))), False),
    ("player_stats_week", lambda: nfl.load_player_stats(list(range(FIRST, LAST + 1))), False),
    ("players", lambda: nfl.load_players(), False),
    ("participation", lambda: nfl.load_participation(list(range(2016, 2026))), False),
]
for name, fn, by_season in jobs:
    try:
        save(name, fn(), by_season)
    except Exception as e:  # keep going; record what failed
        manifest["tables"][name] = {"error": repr(e)}
        print(f"{name}: FAILED {e!r}", flush=True)

with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print("DONE", OUT)
