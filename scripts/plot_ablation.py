"""Plot representation-quality curves for JEPA runs from results/jepa/*.json.

    python scripts/plot_ablation.py [glob] [out.png]
Panels: WP-probe val log loss, RankMe, mean per-dim std (log), next-play-yards R²,
score-diff R², val prediction loss (log). One line per run, colored by method.
"""

import glob
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pattern = sys.argv[1] if len(sys.argv) > 1 else "results/jepa/*.json"
out = sys.argv[2] if len(sys.argv) > 2 else "docs/figures/ablation_A1.png"
COLORS = {"none": "#9e9e9e", "ema": "#1f77b4", "vicreg": "#2ca02c", "sigreg": "#d62728"}
PANELS = [
    ("WP probe val log loss", lambda e: e["probe_val"]["wp_probe_val_logloss"], False),
    ("RankMe (effective rank, of 256)", lambda e: e["rep_val"]["rankme"], False),
    ("mean per-dim std of z", lambda e: e["rep_val"]["std_mean"], True),
    ("R² next-play yards (should stay low)", lambda e: e["probe_val"]["r2_next_play_yards"], False),
    ("R² home score diff", lambda e: e["probe_val"]["r2_home_score_diff"], False),
    ("val prediction loss", lambda e: e["val_pred_loss"], True),
]

runs = []
for p in sorted(glob.glob(pattern)):
    r = json.load(open(p))
    ev = [e for e in r["epochs"] if "probe_val" in e]
    if ev:
        runs.append((r, ev))
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (title, f, logy) in zip(axes.flat, PANELS):
    for r, ev in runs:
        a = r["args"]
        style = "-" if a["reg"] != "ema" else "--"
        lab = r["tag"]
        ax.plot([e["epoch"] for e in ev], [f(e) for e in ev], style, marker="o", ms=3,
                color=COLORS.get(a["reg"], "k"), alpha=0.5 + 0.5 * (a.get("lam", 1) >= 1), label=lab)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("epoch")
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
axes[0, 0].axhline(0.4541, color="k", ls=":", lw=1)
axes[0, 0].text(0.5, 0.4541, " LightGBM val 0.454", fontsize=8, va="bottom")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
import os  # noqa: E402

os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110)
print("saved", out, "runs:", len(runs))
