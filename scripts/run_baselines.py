"""Win-probability baselines (milestone 2). Runs on Colab with Drive mounted.

Protocol (docs/RESEARCH_PLAN.md §5): fit on train seasons, choose hyperparameters on
val, evaluate on test once. nflfastR's own WP columns are reported as reference only:
they were fit on all seasons (including our test seasons), so they have an in-sample
advantage.

    colab upload nflwm/features.py /content/nflwm/features.py   (and metrics.py, __init__.py)
    colab exec -s nfl -f scripts/run_baselines.py --timeout 1800
"""

import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "polars", "pyarrow",
                "scikit-learn"], check=True)
sys.path.insert(0, "/content")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402

OUT = "/content/drive/MyDrive/pm-world-models/results"
os.makedirs(OUT, exist_ok=True)
F.assert_split_disjoint()
F.assert_no_leakage(F.FEATURES)

t0 = time.time()
state = {k: F.load_states(v) for k, v in F.SPLITS.items()}
ref_cols = ["game_id", "play_id", "home_wp", "vegas_home_wp"]
ref = F.load_pbp(F.SPLITS["test"], columns=ref_cols)
print({k: v.height for k, v in state.items()}, f"{time.time()-t0:.0f}s", flush=True)

Xtr, ytr = F.to_numpy(state["train"])
Xva, yva = F.to_numpy(state["val"])
Xte, yte = F.to_numpy(state["test"])
gva, gte = state["val"]["game_id"].to_numpy(), state["test"]["game_id"].to_numpy()
qte = state["test"]["qtr"].to_numpy()

results = {"protocol": {"train": F.SPLITS["train"], "val": F.SPLITS["val"],
                        "test": F.SPLITS["test"], "features": F.FEATURES},
           "sizes": {k: {"plays": v.height, "games": v["game_id"].n_unique()}
                     for k, v in state.items()}}

# --- pregame-only: spread -> WP (logistic on spread_line alone)
i_sp = F.FEATURES.index("spread_line")
pre = LogisticRegression(max_iter=1000).fit(Xtr[:, [i_sp]], ytr)

# --- logistic regression: choose C on val
sc = StandardScaler().fit(Xtr)
best = None
for C in [0.01, 0.1, 1.0, 10.0]:
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
    ll = M.log_loss(yva, m.predict_proba(sc.transform(Xva))[:, 1])
    print("LR C", C, "val ll", round(ll, 5), flush=True)
    if best is None or ll < best[0]:
        best = (ll, C, m)
results["lr_selection"] = {"C": best[1], "val_log_loss": best[0]}
lr = best[2]

# --- LightGBM: small grid on val with early stopping on val log loss
mono = [0] * len(F.FEATURES)
best = None
for leaves in [15, 63]:
    for lr_ in [0.05]:
        for mcs in [200, 1000]:
            params = dict(objective="binary", learning_rate=lr_, num_leaves=leaves,
                          min_child_samples=mcs, feature_fraction=0.9, bagging_fraction=0.8,
                          bagging_freq=1, verbose=-1, seed=0)
            d_tr = lgb.Dataset(Xtr, ytr)
            d_va = lgb.Dataset(Xva, yva, reference=d_tr)
            b = lgb.train(params, d_tr, num_boost_round=3000, valid_sets=[d_va],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            ll = M.log_loss(yva, b.predict(Xva, num_iteration=b.best_iteration))
            print("LGB", leaves, lr_, mcs, "iters", b.best_iteration, "val ll", round(ll, 5),
                  flush=True)
            if best is None or ll < best[0]:
                best = (ll, dict(params, best_iteration=b.best_iteration), b)
results["lgb_selection"] = {"params": best[1], "val_log_loss": best[0]}
gbm = best[2]

# --- test, evaluated once
te = state["test"].join(ref, on=["game_id", "play_id"], how="left")
preds = {
    "lightgbm": gbm.predict(Xte, num_iteration=gbm.best_iteration),
    "logreg": lr.predict_proba(sc.transform(Xte))[:, 1],
    "pregame_spread_only": pre.predict_proba(Xte[:, [i_sp]])[:, 1],
}
ok = te["home_wp"].is_not_null() & te["vegas_home_wp"].is_not_null()
okn = ok.to_numpy()
ref_preds = {"lightgbm": preds["lightgbm"][okn],
             "nflfastR_wp(ref,in-sample)": te["home_wp"].to_numpy()[okn],
             "nflfastR_vegas_wp(ref,in-sample)": te["vegas_home_wp"].to_numpy()[okn]}
results["test"] = M.evaluate(yte, preds, gte, qtr=qte)
results["test_vs_nflfastR"] = M.evaluate(yte[okn], ref_preds, gte[okn], qtr=qte[okn])
results["feature_importance_gain"] = dict(zip(F.FEATURES, map(float, gbm.feature_importance("gain"))))
results["elapsed_s"] = time.time() - t0

with open(os.path.join(OUT, "baselines.json"), "w") as f:
    json.dump(results, f, indent=1)
print("RESULTS_JSON_BEGIN")
print(json.dumps(results))
print("RESULTS_JSON_END")
