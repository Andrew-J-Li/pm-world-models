"""Aggregate final-epoch val metrics across seeds for the selected configs (A2).

    python scripts/aggregate_seeds.py  -> markdown table on stdout
Reports mean ± sd over seeds plus each seed's value, and a paired comparison against
the random-init control.
"""

import glob
import json
import re
import statistics as st

CONFIGS = {  # selected in A1 (D23)
    "none": "none_s{}_lam1.0",
    "EMA m=0.996": "ema_s{}_lam1.0_m0.996",
    "VICReg λ=0.1": "vicreg_s{}_lam0.1",
    "SIGReg λ=1": "sigreg_s{}_lam1.0",
}
METRICS = [("WP probe LL", lambda e: e["probe_val"]["wp_probe_val_logloss"], 4),
           ("RankMe", lambda e: e["rep_val"]["rankme"], 0),
           ("per-dim std", lambda e: e["rep_val"]["std_mean"], 3),
           ("R² score diff", lambda e: e["probe_val"]["r2_home_score_diff"], 3),
           ("R² next-play yds", lambda e: e["probe_val"]["r2_next_play_yards"], 3)]


def final(tag):
    try:
        r = json.load(open(f"results/jepa/{tag}.json"))
    except FileNotFoundError:
        return None
    if r["epochs"][-1]["epoch"] < r["args"]["epochs"]:
        return None  # unfinished
    return [e for e in r["epochs"] if "probe_val" in e][-1]


rand = final("rand_init_s0") if glob.glob("results/jepa/rand_init_s0.json") else None
print("| Method | seeds | " + " | ".join(m[0] for m in METRICS) + " |")
print("|---|---|" + "---|" * len(METRICS))
if rand:
    print("| random init (untrained) | 1 | " + " | ".join(
        f"{f(rand):.{d}f}" for _, f, d in METRICS) + " |")
for name, pat in CONFIGS.items():
    es = [(s, final(pat.format(s))) for s in range(3)]
    es = [(s, e) for s, e in es if e]
    if not es:
        continue
    cells = []
    for _, f, d in METRICS:
        v = [f(e) for _, e in es]
        sd = st.stdev(v) if len(v) > 1 else float("nan")
        cells.append(f"{st.mean(v):.{d}f} ± {sd:.{d}f} ({', '.join(f'{x:.{d}f}' for x in v)})")
    print(f"| {name} | {len(es)} | " + " | ".join(cells) + " |")
