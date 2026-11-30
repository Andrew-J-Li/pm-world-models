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
CARRY = float(os.environ.get("CARRY", str(2 / 3)))     # D62: 2/3 (A) or 0 (B, C)
QB_RESET = os.environ.get("QB_RESET") == "1"           # D62: C resets QBs too
TAG = os.environ.get("XSTATE_TAG", "")                 # file-name suffix, e.g. "_resetteam"
DIFFS = [("elo", "elo_diff")] + [(c, f"d_{c}") for c in ("off_ypp", "off_sr", "off_ppd", "off_to", "def_ypp", "def_sr", "def_ppd", "def_to")]
QB = ["qb_ypd", "qb_sr", "qb_sack", "qb_int"]
INJURY = os.environ.get("INJURY") == "1"               # D68: + in-game injury state (nflwm/injury.py)
INJ_DIR = os.environ.get("INJ_DIR", "/content/work/data/injury")
INJ_MIN_PARSE = 0.8                                     # D68 (pre-registered): injury text used only where parse rate >= 0.8


def main():
    team, qbs, starters, _ = S.build(range(1999, 2027), carry=CARRY, qb_reset=QB_RESET)
    feats = F.CLOCK_FEATURES + [n for _, n in DIFFS] + [f"d_{q}" for q in QB] + ["qb_avail"]
    if INJURY:
        from nflwm import injury as I
        parse = json.load(open(os.environ.get("INJ_PARSE", "/content/work/results/eval/injury_parse.json")))
        feats = feats + I.FEATURES + ["inj_avail"]
    per_season = {}
    for s in range(1999, 2027):
        # same row filter as the token sequences (nflwm/seq.py), not build_state(): build_state drops
        # rows with any null WP feature, which left ~4% of tokens unmatched (caught by the coverage assert)
        pbp = F.add_clock_features(F.load_pbp([s]))
        st = (pbp.filter(pl.col("play_type").is_in(list(F.PLAY_TYPES)) & pl.col("game_seconds_remaining").is_not_null()
                         & pl.col("result").is_not_null() & (pl.col("result") != 0))
              .select("game_id", "play_id", "season", *F.CLOCK_FEATURES).with_columns(pl.col("play_id").cast(pl.Int64)))
        st = S.attach(st, [s], team, qbs, starters)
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
        if INJURY:
            inj = pl.read_parquet(os.path.join(INJ_DIR, f"inj_{s}.parquet")).with_columns(pl.col("play_id").cast(pl.Int64))
            st = st.join(inj, on=["game_id", "play_id"], how="left")
            ok = (parse[str(s)]["parse_rate"] or 0) >= INJ_MIN_PARSE
            text_feats = [c for c in I.FEATURES if c != "d_qb_changed"]  # QB change uses passer ids: valid every season
            st = st.with_columns([(pl.col(c).fill_null(0) if ok else pl.lit(0)).cast(pl.Float64).alias(c) for c in text_feats]
                                 + [pl.col("d_qb_changed").fill_null(0).cast(pl.Float64), pl.lit(1.0 if ok else 0.0).alias("inj_avail")])
        per_season[s] = st.select(["game_id", "play_id"] + feats)
    train = pl.concat([per_season[s] for s in range(1999, 2023)])
    mu = {c: float(train[c].mean()) for c in feats}
    sd = {c: float(train[c].std() or 1.0) for c in feats}
    for c in ("clock_stopped", "clock_stopped_late", "qb_avail", "inj_avail"):  # binary: keep raw
        mu[c], sd[c] = 0.0, 1.0
    if INJURY:  # home-away injury differences: centre at 0 so the flip (negation) is exact
        for c in I.FEATURES:
            mu[c] = 0.0
    json.dump({"features": feats, "mean": mu, "std": sd, "train_seasons": [1999, 2022], "carry": CARRY, "qb_reset": QB_RESET, "injury": INJURY, "inj_min_parse": INJ_MIN_PARSE},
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
