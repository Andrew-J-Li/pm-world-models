"""Per-game play sequences for the JEPA world model.

Token t describes the situation just before snap t:
  * pre-snap state of play t (score, clock, down/distance, field position, timeouts,
    spread, ...), from the home perspective (features.FEATURES subset), and
  * the OBSERVED OUTCOME of play t-1 (type, yards, turnover, score, penalty, involved
    players). That outcome is known before snap t, so it is causal.
Nothing about play t's own outcome is in token t (no leakage). The play-t action
(type, run gap, pass depth/location, ball carrier) is stored separately as `act_*`
for the action-conditioned predictor; it is never part of the encoder input.

Seasons are built one at a time (memory) and saved to Drive as .npz.
"""

import os

import numpy as np
import polars as pl

from . import features as F

STATE_COLS = ["home_score_diff", "game_seconds_remaining", "half_seconds_remaining", "qtr",
              "home_has_ball", "down", "ydstogo", "home_yardline_100", "goal_to_go",
              "home_timeouts_remaining", "away_timeouts_remaining", "spread_line",
              "total_line", "home_receives_2h_kickoff", "is_overtime", "is_postseason"]
STATE_SCALE = np.array([14, 3600, 1800, 4, 1, 4, 10, 100, 1, 3, 3, 7, 45, 1, 1, 1], np.float32)

PLAY_TYPE_VOCAB = ["<none>", "pass", "run", "punt", "field_goal", "kickoff", "extra_point",
                   "qb_kneel", "qb_spike", "no_play"]
RUN_GAP_VOCAB = ["<none>", "end", "tackle", "guard", "middle"]  # middle = run_location middle
LOC_VOCAB = ["<none>", "left", "middle", "right"]
PASS_LEN_VOCAB = ["<none>", "short", "deep"]
MAX_LEN = 224  # covers >99.9% of games (plays with a play_type)


def _vocab_idx(col, vocab):
    m = {v: i for i, v in enumerate(vocab)}
    return pl.col(col).fill_null("<none>").replace_strict(m, default=0).cast(pl.Int16)


def build_player_vocab(seasons, base=F.DRIVE_DIR, min_plays=20):
    """Player IDs from TRAIN seasons only (unseen players -> index 1 = <unk>)."""
    cnt = {}
    for s in seasons:
        df = pl.read_parquet(os.path.join(base, "pbp", f"pbp_{s}.parquet"),
                             columns=["passer_player_id", "rusher_player_id",
                                      "receiver_player_id"])
        for c in df.columns:
            for pid, n in df[c].drop_nulls().value_counts().iter_rows():
                cnt[pid] = cnt.get(pid, 0) + n
    ids = sorted(p for p, n in cnt.items() if n >= min_plays)
    return {p: i + 2 for i, p in enumerate(ids)}  # 0 = none, 1 = unk


def build_team_vocab(base=F.DRIVE_DIR):
    df = pl.read_parquet(os.path.join(base, "schedules.parquet"), columns=["home_team", "away_team"])
    teams = sorted(set(df["home_team"].to_list()) | set(df["away_team"].to_list()))
    return {t: i + 1 for i, t in enumerate(teams)}


def build_season(season, player_vocab, team_vocab, base=F.DRIVE_DIR):
    pbp = F.load_pbp([season], base)
    st = pbp.filter(pl.col("play_type").is_in(list(F.PLAY_TYPES))
                    & pl.col("game_seconds_remaining").is_not_null()
                    & pl.col("result").is_not_null() & (pl.col("result") != 0))
    st = st.sort(["game_id", "play_id"])
    home_ball = (pl.col("posteam") == pl.col("home_team")).cast(pl.Int8)
    pid = lambda c: pl.col(c).replace_strict(player_vocab, default=1).fill_null(0).cast(pl.Int32)
    run_gap = (pl.when(pl.col("run_location") == "middle").then(pl.lit("middle"))
               .otherwise(pl.col("run_gap")))
    st = st.with_columns(
        home_score_diff=(pl.col("total_home_score") - pl.col("total_away_score")).cast(pl.Float32),
        home_has_ball=home_ball,
        home_yardline_100=pl.when(home_ball == 1).then(pl.col("yardline_100"))
        .otherwise(100 - pl.col("yardline_100")),
        down=pl.col("down").fill_null(0), ydstogo=pl.col("ydstogo").fill_null(0),
        goal_to_go=pl.col("goal_to_go").fill_null(0),
        is_overtime=(pl.col("qtr") >= 5).cast(pl.Int8),
        is_postseason=(pl.col("season_type") == "POST").cast(pl.Int8),
        home_receives_2h_kickoff=(pl.col("home_opening_kickoff") == 0).cast(pl.Int8),
        a_type=_vocab_idx("play_type", PLAY_TYPE_VOCAB),
        a_gap=run_gap.fill_null("<none>").replace_strict(
            {v: i for i, v in enumerate(RUN_GAP_VOCAB)}, default=0).cast(pl.Int16),
        a_loc=pl.coalesce("pass_location", "run_location").fill_null("<none>").replace_strict(
            {v: i for i, v in enumerate(LOC_VOCAB)}, default=0).cast(pl.Int16),
        a_len=_vocab_idx("pass_length", PASS_LEN_VOCAB),
        a_shotgun=pl.col("shotgun").fill_null(0).cast(pl.Int8),
        a_carrier=pl.coalesce(pid("rusher_player_id"), pl.lit(0)),
        a_target=pid("receiver_player_id"), a_passer=pid("passer_player_id"),
        # outcome of THIS play (used as the next token's "previous outcome")
        o_yards=pl.col("yards_gained").fill_null(0).cast(pl.Float32),
        o_turnover=(pl.col("interception").fill_null(0) + pl.col("fumble_lost").fill_null(0))
        .clip(0, 1).cast(pl.Int8),
        o_td=pl.col("touchdown").fill_null(0).cast(pl.Int8),
        o_fg=(pl.col("field_goal_result") == "made").fill_null(False).cast(pl.Int8),
        o_penalty=pl.col("penalty").fill_null(0).cast(pl.Int8),
        o_first=pl.col("first_down").fill_null(0).cast(pl.Int8),
        o_injury=pl.col("desc").str.contains("(?i)was injured").fill_null(False).cast(pl.Int8),
        label=(pl.col("result") > 0).cast(pl.Int8),
        home_t=pl.col("home_team").replace_strict(team_vocab, default=0).cast(pl.Int16),
        away_t=pl.col("away_team").replace_strict(team_vocab, default=0).cast(pl.Int16),
    ).with_columns([pl.col(c).fill_null(0) for c in STATE_COLS])

    games = st.partition_by("game_id", maintain_order=True)
    G = len(games)
    out = {
        "state": np.zeros((G, MAX_LEN, len(STATE_COLS)), np.float32),
        "prev_cat": np.zeros((G, MAX_LEN, 4), np.int16),      # type, gap, loc, len of t-1
        "prev_num": np.zeros((G, MAX_LEN, 7), np.float32),    # yards/10, turnover, td, fg, pen, 1st, injury
        "prev_players": np.zeros((G, MAX_LEN, 3), np.int32),  # carrier, target, passer of t-1
        "act_cat": np.zeros((G, MAX_LEN, 5), np.int16),       # type, gap, loc, len, shotgun of t
        "act_players": np.zeros((G, MAX_LEN, 3), np.int32),
        "mask": np.zeros((G, MAX_LEN), bool),
        "label": np.zeros(G, np.int8), "teams": np.zeros((G, 2), np.int16),
        "season": np.full(G, season, np.int16), "game_id": np.array([g["game_id"][0] for g in games]),
        "play_id": np.zeros((G, MAX_LEN), np.int32),
    }
    for i, g in enumerate(games):
        n = min(g.height, MAX_LEN)
        s = (g.select(STATE_COLS).to_numpy()[:n] / STATE_SCALE).astype(np.float32)
        out["state"][i, :n] = s
        cat = g.select(["a_type", "a_gap", "a_loc", "a_len"]).to_numpy()[:n]
        num = g.select(["o_yards", "o_turnover", "o_td", "o_fg", "o_penalty", "o_first",
                        "o_injury"]).to_numpy()[:n].astype(np.float32)
        num[:, 0] /= 10.0
        ply = g.select(["a_carrier", "a_target", "a_passer"]).to_numpy()[:n]
        # shift by one: token t sees play t-1's type/outcome/players
        out["prev_cat"][i, 1:n] = cat[:n - 1]
        out["prev_num"][i, 1:n] = num[:n - 1]
        out["prev_players"][i, 1:n] = ply[:n - 1]
        out["act_cat"][i, :n] = g.select(["a_type", "a_gap", "a_loc", "a_len", "a_shotgun"]).to_numpy()[:n]
        out["act_players"][i, :n] = ply
        out["mask"][i, :n] = True
        out["label"][i] = g["label"][0]
        out["teams"][i] = (g["home_t"][0], g["away_t"][0])
        out["play_id"][i, :n] = g["play_id"].to_numpy()[:n]
    return out


def build_all(seasons, out_dir, player_vocab, team_vocab, base=F.DRIVE_DIR):
    os.makedirs(out_dir, exist_ok=True)
    for s in seasons:
        path = os.path.join(out_dir, f"seq_{s}.npz")
        if os.path.exists(path):
            continue
        np.savez_compressed(path, **build_season(s, player_vocab, team_vocab, base))
        print("seq", s, "saved", flush=True)
