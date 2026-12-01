"""D85 (descriptive, after the one-shot final test; changes no selection): final-test log loss by game leverage.

Strata are defined by nflfastR's no-market WP (an external reference, so not by our own predictions):
  late_close  4th quarter / OT with reference WP in [0.2, 0.8]
  competitive any quarter, reference WP in [0.2, 0.8]
  garbage     reference WP < 0.03 or > 0.97
Paired game bootstrap (1,000) for each candidate minus the hand-feature MLP within a stratum.

    python scripts/final_leverage.py   (reads results/eval/final_preds_{2024-25,2026}.parquet)
"""
import json

import numpy as np
import polars as pl

M = ["sequence", "simple", "jepa", "baseline", "home_wp", "vegas_home_wp"]


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    out = {}
    for sp in ("2024-25", "2026"):
        d = pl.read_parquet(f"results/eval/final_preds_{sp}.parquet")
        ref = pl.col("home_wp")
        strata = {"all": pl.lit(True), "late_close": (pl.col("qtr") >= 4) & ref.is_between(0.2, 0.8),
                  "competitive": ref.is_between(0.2, 0.8), "garbage": (ref < 0.03) | (ref > 0.97)}
        out[sp] = {}
        for name, cond in strata.items():
            x = d.filter(cond)
            y, g = x["label"].to_numpy().astype(float), x["game_id"].to_numpy()
            L = {m: ll(y, x[m].to_numpy()) for m in M}
            ug = np.unique(g)
            idx = {u: np.where(g == u)[0] for u in ug}
            rng = np.random.default_rng(0)
            picks = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000)]
            diffs = {}
            for m in ("sequence", "simple", "jepa"):
                dl = L[m] - L["baseline"]
                bs = [dl[p].mean() for p in picks]
                diffs[f"{m} - baseline"] = [float(dl.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            out[sp][name] = {"n_plays": x.height, "n_games": int(len(ug)), "log_loss": {m: float(L[m].mean()) for m in M}, "diff_vs_baseline": diffs}
            print(sp, name, x.height, {m: round(float(L[m].mean()), 4) for m in M},
                  {k: [round(v, 4) for v in vv] for k, vv in diffs.items()}, flush=True)
    json.dump(out, open("results/eval/final_leverage.json", "w"), indent=1)


if __name__ == "__main__":
    main()
