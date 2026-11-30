"""Pre-snap game-state features and win labels from nflverse play-by-play.

Everything is from the HOME team's perspective. Every feature must be known
before the snap of the play it describes (see FORBIDDEN_INPUTS and
`assert_no_leakage`).
"""

import os

import numpy as np
import polars as pl

DRIVE_DIR = os.environ.get("NFLVERSE_DIR", "/content/drive/MyDrive/pm-world-models/data/nflverse")

# Seasons used for each split (docs/RESEARCH_PLAN.md §5)
SPLITS = {"train": list(range(1999, 2023)), "val": [2023], "test": [2024, 2025]}

# Columns that are model outputs, post-play outcomes, or the label itself.
# None of these may be used as an input to a model of pre-snap state.
FORBIDDEN_INPUTS = {
    "wp", "def_wp", "home_wp", "away_wp", "vegas_wp", "vegas_home_wp", "wpa",
    "vegas_wpa", "vegas_home_wpa", "home_wp_post", "away_wp_post", "ep", "epa",
    "result", "home_score", "away_score", "total", "yards_gained", "posteam_score_post",
    "defteam_score_post", "score_differential_post", "touchdown", "interception",
    "fumble_lost", "success", "first_down", "series_success", "series_result",
    "fixed_drive_result", "drive_ended_with_score", "label", "xpass", "pass_oe",
}

FEATURES = [
    "home_score_diff", "game_seconds_remaining", "half_seconds_remaining", "qtr",
    "home_has_ball", "down", "ydstogo", "home_yardline_100", "goal_to_go",
    "home_timeouts_remaining", "away_timeouts_remaining", "spread_line", "total_line",
    "home_receives_2h_kickoff", "is_overtime", "is_postseason",
    # engineered interactions (all from the above)
    "diff_x_time", "diff_per_sqrt_time", "spread_x_time_frac",
]

PLAY_TYPES = {"pass", "run", "punt", "field_goal", "kickoff", "extra_point",
              "qb_kneel", "qb_spike", "no_play"}


def load_pbp(seasons, base=DRIVE_DIR, columns=None):
    frames = []
    for s in seasons:
        df = pl.read_parquet(os.path.join(base, "pbp", f"pbp_{s}.parquet"), columns=columns)
        frames.append(df)
    return pl.concat(frames, how="diagonal_relaxed")


def build_state(pbp: pl.DataFrame) -> pl.DataFrame:
    """One row per pre-snap state with features, label and ids."""
    df = pbp.filter(
        pl.col("play_type").is_in(list(PLAY_TYPES))
        & pl.col("game_seconds_remaining").is_not_null()
        & pl.col("result").is_not_null()
        & (pl.col("result") != 0)  # drop ties (label undefined); ~0.2% of games
    )
    home_ball = (pl.col("posteam") == pl.col("home_team")).cast(pl.Int8)
    # nflverse total_*_score are scores at the START of the play
    diff = (pl.col("total_home_score") - pl.col("total_away_score")).cast(pl.Float64)
    t = pl.col("game_seconds_remaining").clip(0, 3600).cast(pl.Float64)
    df = df.with_columns(
        home_score_diff=diff,
        home_has_ball=home_ball,
        home_yardline_100=pl.when(home_ball == 1).then(pl.col("yardline_100"))
        .otherwise(100 - pl.col("yardline_100")),
        down=pl.col("down").fill_null(0),
        ydstogo=pl.col("ydstogo").fill_null(0),
        goal_to_go=pl.col("goal_to_go").fill_null(0),
        is_overtime=(pl.col("qtr") >= 5).cast(pl.Int8),
        is_postseason=(pl.col("season_type") == "POST").cast(pl.Int8),
        home_receives_2h_kickoff=(pl.col("home_opening_kickoff") == 0).cast(pl.Int8),
        diff_x_time=diff * (1 - t / 3600),
        diff_per_sqrt_time=diff / (t + 1).sqrt(),
        spread_x_time_frac=pl.col("spread_line") * t / 3600,
        label=(pl.col("result") > 0).cast(pl.Int8),
    )
    keep = ["game_id", "play_id", "season", "week", "time_of_day", "label"] + FEATURES
    return df.select(keep).drop_nulls(subset=FEATURES)


def load_states(seasons, base=DRIVE_DIR):
    """build_state season by season (all columns of many seasons at once OOMs Colab)."""
    return pl.concat([build_state(load_pbp([s], base)) for s in seasons], how="vertical_relaxed")


def assert_no_leakage(feature_cols):
    bad = set(feature_cols) & FORBIDDEN_INPUTS
    assert not bad, f"forbidden (post-play / model-output) inputs used: {bad}"


def assert_split_disjoint(splits=SPLITS):
    seen = {}
    for name, seasons in splits.items():
        for s in seasons:
            assert s not in seen, f"season {s} in both {seen[s]} and {name}"
            seen[s] = name
    assert max(splits["train"]) < min(splits["val"]) < min(splits["test"]), "splits not time-ordered"


def to_numpy(state: pl.DataFrame, cols=FEATURES):
    assert_no_leakage(cols)
    return state.select(cols).to_numpy().astype(np.float64), state["label"].to_numpy()
