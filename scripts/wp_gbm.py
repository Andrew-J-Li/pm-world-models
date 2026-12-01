"""D75: can a model that CANNOT memorise games use injury and play-call information?

Win-probability LightGBM with very large leaves (min 2,000 plays per leaf, ~12 games' worth), so no
rule can isolate a single game. Inputs on identical plays, per rolling fold (VAL_SEASON, D72):
  base     no-market hand features + team/QB state (_qbg)
  +inj     + in-game injury state (D68 columns from xstate_inj)
  +px      + previous-play penalty / play-call extras (D69 columns from xstate_px)
  +both
Early stopping on the fold's validation season; validation log loss reported. Val only.
    colab exec -s cpu -f scripts/wp_gbm.py --env VAL_SEASON=2021
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import injury as I  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
PX = ["d_pen_yds", "d_pen_side", "pen_nullified", "pen_declined", "pen_presnap", "pen_hold", "pen_pi", "pen_personal",
      "pen_other", "px_shotgun", "px_no_huddle", "px_dropback", "px_scramble", "px_air_yds", "px_air_avail"]


def xs(seasons, tag, keep=None):
    feats = json.load(open(f"{SEQ}/xstate{tag}_meta.json"))["features"]
    idx = [i for i, f in enumerate(feats) if keep is None or f in keep]
    out = []
    for s in seasons:
        seq = np.load(f"{SEQ}/seq_{s}.npz")
        m = seq["mask"]
        X = np.load(f"{SEQ}/xstate{tag}_{s}.npz")["xstate"][m][:, idx].astype(np.float32)
        df = pl.DataFrame({"game_id": np.repeat(seq["game_id"][:, None], m.shape[1], 1)[m], "play_id": seq["play_id"][m].astype(np.int64)})
        out.append(df.hstack(pl.DataFrame(X, schema=[f"{tag}:{feats[i]}" for i in idx])))
    return pl.concat(out)


def main():
    rep = {}
    J = {}
    for k in ("train", "val"):
        ss = F.SPLITS[k]
        j = F.load_states(ss).with_columns(pl.col("play_id").cast(pl.Int64))
        for tag, keep in (("_qbg", None), ("_inj", set(I.FEATURES) | {"inj_avail"}), ("_px", set(PX))):
            j = j.join(xs(ss, tag, keep), on=["game_id", "play_id"], how="inner")
        J[k] = j
    base = list(dict.fromkeys(F.FEATURES_NOVEGAS)) + [c for c in J["train"].columns if c.startswith("_qbg:")]
    inj = [c for c in J["train"].columns if c.startswith("_inj:")]
    px = [c for c in J["train"].columns if c.startswith("_px:")]
    y = {k: J[k]["label"].to_numpy() for k in J}
    # D76: sparsity log, so "no signal" can be told apart from "too sparse to split at 2,000 per leaf"
    nz = {c: int((J["train"][c] != 0).sum()) for c in inj + px}
    print("NONZERO train rows per feature:", nz, "of", J["train"].height, flush=True)
    rep["_nonzero_train_rows"] = nz
    rng = np.random.default_rng(0)
    sub = rng.choice(J["train"].height, min(1_000_000, J["train"].height), replace=False)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=2000, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, lambda_l2=10.0, verbose=-1, n_jobs=os.cpu_count())
    for arm, cols in (("base", base), ("+inj", base + inj), ("+px", base + px), ("+both", base + inj + px)):
        Xtr = J["train"].select(cols).to_numpy().astype(np.float32)[sub]
        Xva = J["val"].select(cols).to_numpy().astype(np.float32)
        dtr, dva = lgb.Dataset(Xtr, y["train"][sub]), lgb.Dataset(Xva, y["val"])
        m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        p = np.clip(m.predict(Xva, num_iteration=m.best_iteration), 1e-6, 1 - 1e-6)
        ll = float(-np.mean(y["val"] * np.log(p) + (1 - y["val"]) * np.log(1 - p)))
        rep[arm] = {"val_log_loss": ll, "n_inputs": len(cols), "rounds": int(m.best_iteration)}
        print("GBM", F.CV_SUFFIX or "_2023", arm, round(ll, 4), len(cols), m.best_iteration, flush=True)
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    json.dump({"rows": {k: J[k].height for k in J}, "arms": rep}, open(f"{ROOT}/results/eval/wp_gbm{F.CV_SUFFIX or '_cv2023'}.json", "w"), indent=1)
    print("GBM_DONE", flush=True)


if __name__ == "__main__":
    main()
