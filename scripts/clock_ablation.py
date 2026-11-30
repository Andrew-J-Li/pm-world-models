"""S6 (D48): does a causal clock-stopped feature improve the features MLP?

1) Proxy validation on 2023: game-clock seconds elapsed between consecutive snaps,
   split by clock_stopped (should be small when stopped, ~30-40 s when running).
2) Same MLP (D37 config, same subsample/seed) with vs without CLOCK_FEATURES.
   Train 1999-2022, early stop 2023, test 2024-25 once; paired game bootstrap.
   Primary: overall. Secondary: Q4/OT with |score diff| <= 8.

    colab exec -s cpu2 -f scripts/clock_ablation.py --env NFLVERSE_DIR=/content/work/data/nflverse
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from mlp_probe import train_mlp  # noqa: E402

OUT = os.environ.get("OUT", "/content/work/results/eval/clock_ablation.json")


def main():
    st = {k: F.load_states(F.SPLITS[k]) for k in ("train", "val", "test")}
    rep = {"rows": {k: v.height for k, v in st.items()},
           "share_stopped": {k: float(v["clock_stopped"].mean()) for k, v in st.items()}}
    # ---- 1) proxy validation on 2023
    v = st["val"].sort(["game_id", "play_id"]).with_columns(
        elapsed=(pl.col("game_seconds_remaining").shift(1).over("game_id") - pl.col("game_seconds_remaining")),
        same_half=(pl.col("half_seconds_remaining").shift(1).over("game_id") > pl.col("half_seconds_remaining")))
    v = v.filter(pl.col("same_half") & pl.col("elapsed").is_between(0, 60 * 3))
    val = v.group_by("clock_stopped").agg(pl.len().alias("n"), pl.col("elapsed").median().alias("median_s"),
                                          pl.col("elapsed").quantile(0.25).alias("p25"), pl.col("elapsed").quantile(0.75).alias("p75"))
    rep["proxy_validation_2023"] = val.sort("clock_stopped").to_dicts()
    print("PROXY", rep["proxy_validation_2023"], flush=True)
    # ---- 2) ablation
    rng = np.random.default_rng(0)
    sub = rng.choice(st["train"].height, min(1_000_000, st["train"].height), replace=False)
    y = {k: st[k]["label"].to_numpy() for k in st}
    preds, vals = {}, {}
    for name, cols in (("mlp_features", F.FEATURES), ("mlp_features+clock", F.FEATURES + F.CLOCK_FEATURES)):
        X = {k: st[k].select(cols).to_numpy().astype(np.float64) for k in st}
        pred, vll, ep = train_mlp(X["train"][sub], y["train"][sub], X["val"], y["val"], hidden=256, drop=0.1, wd=1e-4)
        preds[name], vals[name] = pred(X["test"]), vll
        print(name, "val", round(vll, 4), "epochs", ep, flush=True)
    te = st["test"]
    rep["val"] = vals
    rep["test_overall"] = M.evaluate(y["test"], preds, te["game_id"].to_numpy(), qtr=te["qtr"].to_numpy(), n_boot=500)
    late = ((te["qtr"] >= 4) & (te["home_score_diff"].abs() <= 8)).to_numpy()
    rep["test_late_close"] = M.evaluate(y["test"][late], {k: v[late] for k, v in preds.items()},
                                        te["game_id"].to_numpy()[late], n_boot=500)
    for k in ("test_overall", "test_late_close"):
        r = rep[k]
        print("S6", k, {m: round(x["log_loss"], 4) for m, x in r["models"].items()}, r["log_loss_diff_ci95"],
              "plays", r["n_plays"], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=1, default=str)
    print("CLOCK_DONE", OUT)


if __name__ == "__main__":
    main()
