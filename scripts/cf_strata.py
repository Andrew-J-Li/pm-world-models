"""D79 amendment (pre-registered before results): goal-line counterfactuals stratified by pre-snap pass propensity.

Joins every saved goal-line snap (results/analysis/cf_snaps_<model>.parquet, from cf_sup.py and counterfactual.py)
to P(pass) from the strict pre-snap pass submodel (D73/R31; main fold: trained 1999-2022, so 2024-25 is out of
sample; no current-play inputs). Reports offense-perspective run - pass dWP overall and in the mixed-call band
0.25 <= P(pass) <= 0.75, where both calls are realistic, with game-bootstrap CIs. Clock-forced snaps
(P(pass) > 0.75 or < 0.25) are reported separately.

    colab exec -s gpu -f scripts/cf_strata.py
"""
import glob
import json
import os

import numpy as np
import polars as pl

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SUB = os.environ.get("SUB_MAIN", f"{ROOT}/data/subfeat/sub_main.parquet")
LO, HI = 0.25, 0.75


def boot(g, x, n=2000):
    ug = np.unique(g)
    rng = np.random.default_rng(0)
    idx = {u: np.where(g == u)[0] for u in ug}
    bs = [x[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarise(d):
    if d.height == 0:
        return {"n_snaps": 0}
    g, x = d["game_id"].to_numpy(), d["dwp"].to_numpy()
    return {"n_snaps": d.height, "n_games": int(len(np.unique(g))), "mean_dwp_pts": float(100 * x.mean()),
            "ci95_pts": [100 * v for v in boot(g, x)]}


def main():
    sub = pl.read_parquet(SUB, columns=["game_id", "play_id", "p_pass"]).with_columns(pl.col("play_id").cast(pl.Int64))
    out = {"band": [LO, HI], "models": {}}
    for f in sorted(glob.glob(f"{ROOT}/results/analysis/cf_snaps_*.parquet")):
        name = os.path.basename(f)[len("cf_snaps_"):-len(".parquet")]
        d = pl.read_parquet(f).with_columns(pl.col("play_id").cast(pl.Int64)).join(sub, on=["game_id", "play_id"], how="left")
        r = {"coverage_p_pass": float(d["p_pass"].is_not_null().mean()), "all": summarise(d),
             "mixed": summarise(d.filter(pl.col("p_pass").is_between(LO, HI))),
             "mixed_narrow_35_65": summarise(d.filter(pl.col("p_pass").is_between(0.35, 0.65))),  # secondary (D85)
             "pass_heavy": summarise(d.filter(pl.col("p_pass") > HI)), "run_heavy": summarise(d.filter(pl.col("p_pass") < LO))}
        out["models"][name] = r
        print("STRATA", name, json.dumps({k: (v.get("mean_dwp_pts"), v.get("n_snaps")) if isinstance(v, dict) else v for k, v in r.items()}), flush=True)
    json.dump(out, open(f"{ROOT}/results/analysis/cf_strata.json", "w"), indent=1)
    print("STRATA_DONE")


if __name__ == "__main__":
    main()
