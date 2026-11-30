"""Print a compact status line per run from $NFLWM_ROOT/results/jepa/*.json and logs."""

import glob
import json
import os
import subprocess

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
print(subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout.strip())
print("running:", subprocess.run("pgrep -fc train_jepa.py", shell=True, capture_output=True,
                                 text=True).stdout.strip())
for p in sorted(glob.glob(f"{ROOT}/results/jepa/*.json")):
    r = json.load(open(p))
    ev = [e for e in r["epochs"] if "probe_val" in e]
    last = r["epochs"][-1] if r["epochs"] else {}
    s = f"{r['tag']:<36} ep {last.get('epoch', 0):>3}/{r['args']['epochs']} t={last.get('elapsed_s', 0):.0f}s"
    if ev:
        e = ev[-1]
        s += (f" | val_pred {e['val_pred_loss']:.4f} rankme {e['rep_val']['rankme']:.1f}"
              f" wp_ll {e['probe_val']['wp_probe_val_logloss']:.4f}"
              f" r2_diff {e['probe_val']['r2_home_score_diff']:.3f}"
              f" r2_yds {e['probe_val']['r2_next_play_yards']:.3f}")
    print(s)
for p in sorted(glob.glob(f"{ROOT}/logs/*.log")):
    tail = open(p, errors="ignore").read().strip().splitlines()[-1:] or [""]
    if "Error" in tail[0] or "Traceback" in open(p, errors="ignore").read():
        print("ERROR in", os.path.basename(p), ":", tail[0][:300])
