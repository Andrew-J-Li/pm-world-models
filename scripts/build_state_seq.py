"""D59 rungs 2-3: per-play extra inputs aligned to the token sequences (seq_{season}.npz).

For every token (game, play): clock state (D48) and compact as-of-kickoff state
(home - away differences; active-QB state switches in-game), all causal. Standardized
with train-season (1999-2022) means/stds. Missing (e.g. no QB history) -> 0 after
standardization (= train mean) plus an availability flag.

Output: {SEQ_DIR}/xstate_{season}.npz with array xstate [G, T, F] (float16) and
{SEQ_DIR}/xstate_meta.json (feature names, means, stds).

    colab exec -s cpu -f scripts/build_state_seq.py --env NFLVERSE_DIR=... --env SEQ_DIR=...
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import strength as S  # noqa: E402

SEQ = os.environ.get("SEQ_DIR", "/content/work/data/seq")
OUT = os.environ.get("XSTATE_DIR", SEQ)
CARRY = os.environ.get("CARRY", str(2 / 3))           # D62: 2/3 (A) or 0 (B, C); D74: 0.5/0.75/1 or "roster"
CARRY = CARRY if CARRY in ("roster", "players") else float(CARRY)  # D83: "players" = fitted roster-quality start
QB_RESET = os.environ.get("QB_RESET") == "1"           # D62: C resets QBs too
TAG = os.environ.get("XSTATE_TAG", "")                 # file-name suffix, e.g. "_resetteam"
DIFFS = [("elo", "elo_diff")] + [(c, f"d_{c}") for c in ("off_ypp", "off_sr", "off_ppd", "off_to", "def_ypp", "def_sr", "def_ppd", "def_to")]
QB = ["qb_ypd", "qb_sr", "qb_sack", "qb_int"]
INJURY = os.environ.get("INJURY") == "1"               # D68: + in-game injury state (nflwm/injury.py)
INJ_DIR = os.environ.get("INJ_DIR", "/content/work/data/injury")
INJ_MIN_PARSE = 0.8                                     # D68 (pre-registered): injury text used only where parse rate >= 0.8
QB_GATE = os.environ.get("QB_GATE") == "1"             # D72: only rostered QBs can become the active QB
PLAYERS = os.environ.get("PLAYERS", "")              # D81: "yards" or "epa" player ratings (nflwm/players.py)
SUB_FILE = os.environ.get("SUB_FILE", "")             # D82: fold-specific strict pre-snap submodel features (scripts/subfeatures.py)
SUB_P = ["p_pass", "exp_yards", "p_series", "p_drive_td", "p_drive_fg", "p_drive_punt", "p_drive_turnover", "p_drive_endhalf"]
SUB_D = ["d_exp_drive_pts", "d_exp_yards"]             # home-signed: negated by the flip
PLAYX = os.environ.get("PLAYX") == "1"                 # D69: explicit previous-play penalty + play-call extras
PRESNAP = {"False Start", "Delay of Game", "Defensive Offside", "Encroachment", "Neutral Zone Infraction",
           "Illegal Formation", "Illegal Shift", "Illegal Motion", "Offensive Offside", "Defensive Delay of Game"}
HOLD = {"Offensive Holding", "Defensive Holding"}
PI = {"Defensive Pass Interference", "Offensive Pass Interference"}
PERSONAL = {"Unnecessary Roughness", "Roughing the Passer", "Face Mask", "Unsportsmanlike Conduct", "Horse Collar Tackle",
            "Taunting", "Personal Foul", "Roughing the Kicker", "Illegal Use of Hands"}
PX_FEATS = ["d_pen_yds", "d_pen_side", "pen_nullified", "pen_declined", "pen_presnap", "pen_hold", "pen_pi", "pen_personal",
            "pen_other", "px_shotgun", "px_no_huddle", "px_dropback", "px_scramble", "px_air_yds", "px_air_avail"]


def prev_play_extras(pbp, rowfilter):
    """D69: features of the PREVIOUS token row (play t-1) in the same game, attached to token t.
    Home-signed quantities are prefixed d_ so the home/away flip negates them."""
    q = (pbp.filter(rowfilter).sort(["game_id", "play_id"])
         .with_columns(pl.col("play_id").cast(pl.Int64)))
    pen = (pl.col("penalty").fill_null(0) == 1)
    dec = pl.col("desc").fill_null("").str.contains("declined")
    acc = pen & ~dec
    away_flag = pl.col("penalty_team") == pl.col("away_team")
    home_flag = pl.col("penalty_team") == pl.col("home_team")
    pt = pl.col("penalty_type").fill_null("")
    cur = q.with_columns(
        d_pen_yds=pl.when(acc & away_flag).then(pl.col("penalty_yards").fill_null(0) / 10)
        .when(acc & home_flag).then(-pl.col("penalty_yards").fill_null(0) / 10).otherwise(0.0),
        d_pen_side=pl.when(pen & away_flag).then(1.0).when(pen & home_flag).then(-1.0).otherwise(0.0),
        pen_nullified=(pen & (pl.col("play_type") == "no_play")).cast(pl.Float64),
        pen_declined=(pen & dec).cast(pl.Float64),
        pen_presnap=(pen & pt.is_in(list(PRESNAP))).cast(pl.Float64),
        pen_hold=(pen & pt.is_in(list(HOLD))).cast(pl.Float64),
        pen_pi=(pen & pt.is_in(list(PI))).cast(pl.Float64),
        pen_personal=(pen & pt.is_in(list(PERSONAL))).cast(pl.Float64),
        pen_other=(pen & ~pt.is_in(list(PRESNAP | HOLD | PI | PERSONAL))).cast(pl.Float64),
        px_shotgun=pl.col("shotgun").fill_null(0).cast(pl.Float64),
        px_no_huddle=pl.col("no_huddle").fill_null(0).cast(pl.Float64),
        px_dropback=pl.col("qb_dropback").fill_null(0).cast(pl.Float64),
        px_scramble=pl.col("qb_scramble").fill_null(0).cast(pl.Float64),
        px_air_yds=(pl.col("air_yards").fill_null(0) / 10).cast(pl.Float64),
        px_air_avail=pl.col("air_yards").is_not_null().cast(pl.Float64),
    )
    shifted = cur.select(["game_id", "play_id"] + [pl.col(c).shift(1).over("game_id").fill_null(0.0).alias(c) for c in PX_FEATS])
    return shifted


def main():
    team, qbs, starters, _ = S.build(range(1999, 2027), carry=CARRY, qb_reset=QB_RESET)
    nonqb_ids = None
    if QB_GATE:
        ros = pl.read_parquet(os.path.join(F.DRIVE_DIR, "rosters_weekly.parquet"), columns=["gsis_id", "position"]).drop_nulls("gsis_id")
        ever_qb = set(ros.filter(pl.col("position") == "QB")["gsis_id"].to_list())
        nonqb_ids = set(ros["gsis_id"].to_list()) - ever_qb
        print("QB_GATE non-QB passers blocked:", len(nonqb_ids), "ids; ever-QB:", len(ever_qb), flush=True)
    feats = F.CLOCK_FEATURES + [n for _, n in DIFFS] + [f"d_{q}" for q in QB] + ["qb_avail"]
    if INJURY:
        from nflwm import injury as I
        parse = json.load(open(os.environ.get("INJ_PARSE", "/content/work/results/eval/injury_parse.json")))
        feats = feats + I.FEATURES + ["inj_avail"]
    if PLAYX:
        feats = feats + PX_FEATS
    if PLAYERS:
        from nflwm import players as PL
        ptab, pdiag, _ = PL.build(range(1999, 2027), metric=PLAYERS)
        print("PLAYERS", PLAYERS, {k: v for k, v in pdiag.items()}, flush=True)
        feats = feats + PL.FEATURES
    if SUB_FILE:
        subdf = (pl.read_parquet(SUB_FILE).with_columns(pl.col("play_id").cast(pl.Int64))
                 .rename({"h_exp_drive_pts": "d_exp_drive_pts", "h_exp_yards": "d_exp_yards"})
                 .select(["game_id", "play_id"] + SUB_P + SUB_D).with_columns(sub_avail=pl.lit(1.0)))
        feats = feats + SUB_P + SUB_D + ["sub_avail"]
    per_season = {}
    for s in range(1999, 2027):
        # same row filter as the token sequences (nflwm/seq.py), not build_state(): build_state drops
        # rows with any null WP feature, which left ~4% of tokens unmatched (caught by the coverage assert)
        pbp = F.add_clock_features(F.load_pbp([s]))
        st = (pbp.filter(pl.col("play_type").is_in(list(F.PLAY_TYPES)) & pl.col("game_seconds_remaining").is_not_null()
                         & pl.col("result").is_not_null() & (pl.col("result") != 0))
              .select("game_id", "play_id", "season", *F.CLOCK_FEATURES).with_columns(pl.col("play_id").cast(pl.Int64)))
        st = S.attach(st, [s], team, qbs, starters, nonqb_ids=nonqb_ids)
        cols = {}
        for c, name in DIFFS:
            if c == "elo":
                cols[name] = pl.col("home_elo") - pl.col("away_elo")
            else:
                cols[name] = pl.col(f"home_{c}") - pl.col(f"away_{c}")
        for q in QB:
            cols[f"d_{q}"] = pl.col(f"home_{q}") - pl.col(f"away_{q}")
        cols["qb_avail"] = (pl.col("home_qb_ypd").is_not_null() & pl.col("away_qb_ypd").is_not_null()).cast(pl.Float64)
        st = st.with_columns(**cols).with_columns(pl.col("play_id").cast(pl.Int64))
        if PLAYX:
            rf = (pl.col("play_type").is_in(list(F.PLAY_TYPES)) & pl.col("game_seconds_remaining").is_not_null()
                  & pl.col("result").is_not_null() & (pl.col("result") != 0))
            st = st.join(prev_play_extras(pbp, rf), on=["game_id", "play_id"], how="left")
        if INJURY:
            inj = pl.read_parquet(os.path.join(INJ_DIR, f"inj_{s}.parquet")).with_columns(pl.col("play_id").cast(pl.Int64))
            st = st.join(inj, on=["game_id", "play_id"], how="left")
            ok = (parse[str(s)]["parse_rate"] or 0) >= INJ_MIN_PARSE
            text_feats = [c for c in I.FEATURES if c != "d_qb_changed"]  # QB change uses passer ids: valid every season
            st = st.with_columns([(pl.col(c).fill_null(0) if ok else pl.lit(0)).cast(pl.Float64).alias(c) for c in text_feats]
                                 + [pl.col("d_qb_changed").fill_null(0).cast(pl.Float64), pl.lit(1.0 if ok else 0.0).alias("inj_avail")])
        if PLAYERS:
            pc = PL.TEAM_FEATS + ["roster_avail", "report_avail"]
            for side in ("home", "away"):
                st = st.join(ptab.select(["game_id", "team"] + pc).rename({c: f"{side}_pl_{c}" for c in pc}).rename({"team": f"{side}_team"}),
                             on=["game_id", f"{side}_team"], how="left")
            st = st.with_columns([(pl.col(f"home_pl_{c}").fill_null(0) - pl.col(f"away_pl_{c}").fill_null(0)).alias(f"d_{c}") for c in PL.TEAM_FEATS]
                                 + [(pl.col("home_pl_roster_avail").fill_null(0) * pl.col("away_pl_roster_avail").fill_null(0)).alias("pl_roster_avail"),
                                    pl.col("home_pl_report_avail").fill_null(0).alias("pl_report_avail")])
        if SUB_FILE:
            st = st.join(subdf, on=["game_id", "play_id"], how="left").with_columns(
                [pl.col(c).fill_null(0.0) for c in SUB_P + SUB_D + ["sub_avail"]])
        per_season[s] = st.select(["game_id", "play_id"] + feats)
    train = pl.concat([per_season[s] for s in range(1999, 2023)])
    mu = {c: float(train[c].mean()) for c in feats}
    sd = {c: float(train[c].std() or 1.0) for c in feats}
    for c in ("clock_stopped", "clock_stopped_late", "qb_avail", "inj_avail"):  # binary: keep raw
        mu[c], sd[c] = 0.0, 1.0
    if PLAYX:  # binaries raw; home-signed penalty features centred at 0 so the flip is exact
        for c in PX_FEATS:
            if c in ("d_pen_yds", "d_pen_side"):
                mu[c] = 0.0
            elif c != "px_air_yds":
                mu[c], sd[c] = 0.0, 1.0
    if PLAYERS:
        for c in PL.FEATURES:
            mu[c] = 0.0
        for c in ("pl_roster_avail", "pl_report_avail"):  # binary flags: keep raw
            sd[c] = 1.0
    if SUB_FILE:
        for c in SUB_D:
            mu[c] = 0.0
        mu["sub_avail"], sd["sub_avail"] = 0.0, 1.0
    if INJURY:  # home-away injury differences: centre at 0 so the flip (negation) is exact
        for c in I.FEATURES:
            mu[c] = 0.0
    json.dump({"features": feats, "mean": mu, "std": sd, "train_seasons": [1999, 2022], "carry": CARRY, "qb_reset": QB_RESET, "qb_gate": QB_GATE, "injury": INJURY, "inj_min_parse": INJ_MIN_PARSE, "playx": PLAYX, "players": PLAYERS, "sub_file": SUB_FILE},
              open(os.path.join(OUT, f"xstate{TAG}_meta.json"), "w"), indent=1)
    cover = {}
    for s, st in per_season.items():
        seq = np.load(os.path.join(SEQ, f"seq_{s}.npz"))
        gid, pid, mask = seq["game_id"], seq["play_id"], seq["mask"]
        G, T = mask.shape
        key = pl.DataFrame({"game_id": np.repeat(gid[:, None], T, 1)[mask], "play_id": pid[mask].astype(np.int64),
                            "_i": np.arange(int(mask.sum()))})
        j = key.join(st, on=["game_id", "play_id"], how="left").sort("_i")
        X = np.zeros((int(mask.sum()), len(feats)), np.float32)
        for k, c in enumerate(feats):
            v = j[c].to_numpy().astype(np.float64)
            v = (v - mu[c]) / sd[c]
            X[:, k] = np.nan_to_num(v, nan=0.0)
        cover[s] = float(j["elo_diff"].is_not_null().mean())
        out = np.zeros((G, T, len(feats)), np.float16)
        out[mask] = X.astype(np.float16)
        np.savez_compressed(os.path.join(OUT, f"xstate{TAG}_{s}.npz"), xstate=out)
    assert min(cover.values()) >= 0.99, f"xstate join coverage too low: {cover}"
    print("XSTATE_DONE features", len(feats), "min coverage", round(min(cover.values()), 4), flush=True)


if __name__ == "__main__":
    main()
