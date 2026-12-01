"""D73: strictly pre-snap submodel features (stacking) for the small WP model.

For the fold given by VAL_SEASON (D72; default = train 1999-2022, val 2023), fit LightGBM
submodels on football sub-tasks using ONLY information available before play t's formation, and
write out-of-fold features for training seasons plus held-out features for the validation (and,
for the default fold, test + 2026) seasons.

    colab exec -s cpu -f scripts/subfeatures.py --env VAL_SEASON=2021 --env NFLVERSE_DIR=...
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
OUT = os.environ.get("SUB_DIR", f"{ROOT}/data/subfeat")
XTAG = os.environ.get("XTAG", "_qbg")
os.makedirs(OUT, exist_ok=True)

# Every play-t field that could reveal the call or formation. None may be an input (D73).
CURRENT_PLAY = {"shotgun", "no_huddle", "qb_dropback", "pass", "rush", "pass_attempt", "rush_attempt", "air_yards",
                "pass_location", "run_location", "run_gap", "pass_length", "offense_formation", "offense_personnel",
                "defense_personnel", "defenders_in_box", "play_type", "qb_scramble", "qb_kneel", "qb_spike",
                "sack", "penalty", "yards_gained", "spread_line", "total_line", "vegas_wp", "vegas_home_wp", "xpass"}
SIT = ["down", "ydstogo", "yardline_100", "pos_score_diff", "game_seconds_remaining", "half_seconds_remaining", "qtr",
       "posteam_timeouts_remaining", "defteam_timeouts_remaining", "goal_to_go", "is_overtime", "is_postseason",
       "pos_is_home", "clock_stopped", "clock_stopped_late"]
PREV = ["prev_type", "prev_yards", "prev_first", "prev_turnover", "prev_td", "prev_penalty", "prev_shotgun",
        "prev_no_huddle", "prev_dropback", "prev_same_pos"]
TYPE_CODE = {"pass": 1, "run": 2, "punt": 3, "field_goal": 4, "kickoff": 5, "extra_point": 6, "qb_kneel": 7,
             "qb_spike": 8, "no_play": 9}
DRIVE = {"Touchdown": 0, "Field goal": 1, "Punt": 2, "Turnover": 3, "Turnover on downs": 3, "Missed field goal": 3,
         "Safety": 3, "Opp touchdown": 3, "End of half": 4}


def season_frame(s):
    p = F.add_clock_features(F.load_pbp([s]))
    p = p.filter(pl.col("play_type").is_in(list(F.PLAY_TYPES)) & pl.col("game_seconds_remaining").is_not_null()
                 & pl.col("result").is_not_null() & (pl.col("result") != 0)).sort(["game_id", "play_id"])
    home = pl.col("posteam") == pl.col("home_team")
    p = p.with_columns(
        play_id=pl.col("play_id").cast(pl.Int64),
        pos_score_diff=(pl.col("posteam_score") - pl.col("defteam_score")).cast(pl.Float64),
        is_overtime=(pl.col("qtr") >= 5).cast(pl.Int8), is_postseason=(pl.col("season_type") == "POST").cast(pl.Int8),
        pos_is_home=home.cast(pl.Int8),
        _type=pl.col("play_type").replace_strict(TYPE_CODE, default=0).cast(pl.Int16),
        _to=((pl.col("interception").fill_null(0) + pl.col("fumble_lost").fill_null(0)) > 0).cast(pl.Int8),
        # labels (play-t / future outcomes)
        y_pass=pl.when(pl.col("play_type").is_in(["pass", "run"])).then((pl.col("play_type") == "pass").cast(pl.Float64)),
        y_yards=pl.when(pl.col("play_type").is_in(["pass", "run"])).then(pl.col("yards_gained").clip(-20, 60).cast(pl.Float64)),
        y_series=pl.when(pl.col("play_type").is_in(["pass", "run"])).then(pl.col("series_success").cast(pl.Float64)),
        y_drive=pl.when(pl.col("play_type").is_in(["pass", "run"])).then(pl.col("fixed_drive_result").replace_strict(DRIVE, default=None)),
    )
    g = pl.col("game_id")
    p = p.with_columns(
        prev_type=pl.col("_type").shift(1).over(g), prev_yards=pl.col("yards_gained").shift(1).over(g),
        prev_first=pl.col("first_down").shift(1).over(g), prev_turnover=pl.col("_to").shift(1).over(g),
        prev_td=pl.col("touchdown").shift(1).over(g), prev_penalty=pl.col("penalty").shift(1).over(g),
        prev_shotgun=pl.col("shotgun").shift(1).over(g), prev_no_huddle=pl.col("no_huddle").shift(1).over(g),
        prev_dropback=pl.col("qb_dropback").shift(1).over(g),
        prev_same_pos=(pl.col("posteam") == pl.col("posteam").shift(1).over(g)).cast(pl.Int8),
    )
    keep = ["game_id", "play_id", "season", "home_team", "posteam"] + SIT + PREV + ["y_pass", "y_yards", "y_series", "y_drive"]
    return p.select(keep)


def state_frame(s, feats):
    seq = np.load(f"{SEQ}/seq_{s}.npz")
    m = seq["mask"]
    X = np.load(f"{SEQ}/xstate{XTAG}_{s}.npz")["xstate"][m].astype(np.float32)
    df = pl.DataFrame({"game_id": np.repeat(seq["game_id"][:, None], m.shape[1], 1)[m], "play_id": seq["play_id"][m].astype(np.int64)})
    keep = [i for i, f in enumerate(feats) if f.startswith("d_") or f == "elo_diff"]
    return df.hstack(pl.DataFrame(X[:, keep], schema=[f"h_{feats[i]}" for i in keep]))


def main():
    tr_s, va_s = F.SPLITS["train"], F.SPLITS["val"]
    extra = [2024, 2025, 2026] if not os.environ.get("VAL_SEASON") else ([va_s[0] + 1] if va_s[0] + 1 <= 2023 else [])  # D91: next season for the next-season score
    feats = json.load(open(f"{SEQ}/xstate{XTAG}_meta.json"))["features"]
    frames = []
    for s in tr_s + va_s + extra:
        d = season_frame(s).join(state_frame(s, feats), on=["game_id", "play_id"], how="left")
        frames.append(d)
    D = pl.concat(frames, how="vertical_relaxed")
    hcols = [c for c in D.columns if c.startswith("h_")]
    # team/QB strength signed to the possession team (home-minus-away -> posteam-minus-defteam)
    D = D.with_columns([(pl.when(pl.col("pos_is_home") == 1).then(pl.col(c)).otherwise(-pl.col(c))).alias("p" + c[1:]) for c in hcols])
    X_COLS = SIT + PREV + ["p" + c[1:] for c in hcols]
    bad = (set(X_COLS) & CURRENT_PLAY) | (set(X_COLS) & F.FORBIDDEN_INPUTS)
    assert not bad, f"D73 violated: current-play / forbidden inputs {bad}"
    X = D.select(X_COLS).to_numpy().astype(np.float32)
    season = D["season"].to_numpy()
    is_tr = np.isin(season, tr_s)
    blocks = np.array_split(np.array(sorted(tr_s)), 4)
    params = dict(learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, n_jobs=os.cpu_count())
    tasks = [("p_pass", "y_pass", dict(objective="binary"), 400), ("exp_yards", "y_yards", dict(objective="regression"), 400),
             ("p_series", "y_series", dict(objective="binary"), 400), ("drive", "y_drive", dict(objective="multiclass", num_class=5), 400)]
    out = {"game_id": D["game_id"], "play_id": D["play_id"]}
    diag = {}
    for name, ycol, obj, rounds in tasks:
        y = D[ycol].to_numpy().astype(np.float64)
        lab = ~np.isnan(y)
        k = 5 if name == "drive" else 1
        pred = np.full((len(D), k), np.nan)

        def fit(mask):
            m = mask & lab
            return lgb.train({**params, **obj}, lgb.Dataset(X[m], y[m]), num_boost_round=rounds)

        def predict(mdl, mask):
            v = mdl.predict(X[mask])
            return v.reshape(len(v), -1)
        for b in blocks:  # out-of-fold for training seasons
            hold = np.isin(season, b)
            mdl = fit(is_tr & ~hold)
            pred[hold] = predict(mdl, hold)
        mdl = fit(is_tr)  # all training seasons -> validation (and test) rows
        pred[~is_tr] = predict(mdl, ~is_tr)
        if name == "drive":
            for j, c in enumerate(["td", "fg", "punt", "turnover", "endhalf"]):
                out[f"p_drive_{c}"] = pred[:, j]
            out["exp_drive_pts"] = 7 * pred[:, 0] + 3 * pred[:, 1]
        else:
            out[name] = pred[:, 0]
        vm = np.isin(season, va_s) & lab
        if name in ("p_pass", "p_series"):
            pv = np.clip(pred[vm, 0], 1e-6, 1 - 1e-6)
            diag[name] = {"val_log_loss": float(-np.mean(y[vm] * np.log(pv) + (1 - y[vm]) * np.log(1 - pv))),
                          "val_acc": float(((pv > 0.5) == y[vm]).mean()), "n": int(vm.sum())}
        elif name == "exp_yards":
            diag[name] = {"val_r2": float(1 - np.mean((y[vm] - pred[vm, 0]) ** 2) / np.var(y[vm])), "n": int(vm.sum())}
        else:
            pv = np.clip(pred[vm], 1e-6, 1)
            diag[name] = {"val_log_loss": float(-np.mean(np.log(pv[np.arange(vm.sum()), y[vm].astype(int)]))), "n": int(vm.sum())}
        print("SUB", name, diag[name], flush=True)
    S = pl.DataFrame(out)
    # home-signed versions (the WP model is from the home team's view)
    sign = pl.when(D["pos_is_home"] == 1).then(1.0).otherwise(-1.0)
    S = S.with_columns((pl.col("exp_drive_pts") * pl.Series(np.where(D["pos_is_home"].to_numpy() == 1, 1.0, -1.0))).alias("h_exp_drive_pts"),
                       (pl.col("exp_yards") * pl.Series(np.where(D["pos_is_home"].to_numpy() == 1, 1.0, -1.0))).alias("h_exp_yards"))
    tag = F.CV_SUFFIX or "_main"
    S.write_parquet(f"{OUT}/sub{tag}.parquet")
    json.dump({"inputs": X_COLS, "diag": diag, "train": tr_s, "val": va_s, "extra": extra},
              open(f"{ROOT}/results/eval/subfeatures{tag}.json", "w"), indent=1)
    print("SUB_DONE", tag, S.shape, flush=True)


if __name__ == "__main__":
    main()
