"""Descriptive (after the one-shot final test; changes no selection): calibration and log loss by quarter of the final
candidates, from the saved predictions results/eval/final_preds_{2024-25,2026}.parquet.

    python scripts/final_calibration.py   -> results/eval/final_calibration.json
"""
import json

import numpy as np
import polars as pl

M = ["sequence", "simple", "jepa", "baseline", "home_wp", "vegas_home_wp"]
out = {}
for sp in ("2024-25", "2026"):
    d = pl.read_parquet(f"results/eval/final_preds_{sp}.parquet")
    y = d["label"].to_numpy().astype(float)
    q = np.minimum(d["qtr"].to_numpy().astype(int), 5)
    r = {"n_plays": d.height, "calibration": {}, "by_quarter": {}, "n_by_quarter": {str(k): int((q == k).sum()) for k in range(1, 6)}}
    for m in M:
        p = np.clip(d[m].to_numpy().astype(float), 1e-6, 1 - 1e-6)
        b = np.minimum((p * 10).astype(int), 9)
        r["calibration"][m] = [{"pred": float(p[b == k].mean()), "obs": float(y[b == k].mean()), "n": int((b == k).sum())} for k in range(10) if (b == k).any()]
        l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        r["by_quarter"][m] = {str(k): float(l[q == k].mean()) for k in range(1, 6) if (q == k).any()}
    out[sp] = r
    print(sp, {m: [round(v, 3) for v in r["by_quarter"][m].values()] for m in ("sequence", "baseline", "vegas_home_wp")})
    print("  calib GRU", [(round(c["pred"], 2), round(c["obs"], 2)) for c in r["calibration"]["sequence"]])
json.dump(out, open("results/eval/final_calibration.json", "w"), indent=1)
