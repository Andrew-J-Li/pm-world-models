"""S7 (D49): does as-of-kickoff team/QB state recover the value of the Vegas line?

Arms (same MLP config D37, same 1M train subsample, train 1999-2022, early stop 2023,
test 2024-25 once, paired game bootstrap). All arms include the D48 clock features.
  A  no-Vegas features
  B  no-Vegas features + team/QB state           <- primary: B vs A
  C  Vegas features
  D  Vegas features + team/QB state              <- secondary: D vs C
Also: pregame-only references on 2024-25 (Elo-diff logistic vs spread logistic).

    colab exec -s cpu -f scripts/state_ablation.py --env NFLVERSE_DIR=/content/work/data/nflverse
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from nflwm import strength as S  # noqa: E402
from mlp_probe import train_mlp  # noqa: E402

OUT = os.environ.get("OUT", "/content/work/results/eval/state_ablation.json")
NOVEGAS = [f for f in F.FEATURES if f not in ("spread_line", "total_line", "spread_x_time_frac")]


def main():
    team, qbs, starters, priors = S.build(range(1999, 2027))
    sfeat = S.state_feature_names(team)
    st = {}
    for k in ("train", "val", "test"):
        base = F.load_states(F.SPLITS[k])
        st[k] = S.attach(base, F.SPLITS[k], team, qbs, starters)
    means = {c: float(st["train"][c].mean()) for c in sfeat}
    cover = {k: {c: float(st[k][c].is_not_null().mean()) for c in ("home_elo", "home_off_ypp", "home_qb_ypd", "away_qb_ypd")}
             for k in st}
    for k in st:
        st[k] = st[k].with_columns([pl.col(c).fill_null(means[c]) for c in sfeat])
    rep = {"priors": priors, "coverage_before_fill": cover, "n_state_features": len(sfeat), "state_features": sfeat,
           "rows": {k: v.height for k, v in st.items()}}
    print("COVER", cover, flush=True)
    for k in cover:  # D49 fix: abort rather than silently mean-fill a join failure
        assert cover[k]["home_elo"] >= 0.999, f"Elo coverage {cover[k]['home_elo']:.4f} on {k}: team-code join failure"
    rng = np.random.default_rng(0)
    sub = rng.choice(st["train"].height, min(1_000_000, st["train"].height), replace=False)
    y = {k: st[k]["label"].to_numpy() for k in st}
    arms = {"A_noVegas": NOVEGAS + F.CLOCK_FEATURES, "B_noVegas+state": NOVEGAS + F.CLOCK_FEATURES + sfeat,
            "C_Vegas": F.FEATURES + F.CLOCK_FEATURES, "D_Vegas+state": F.FEATURES + F.CLOCK_FEATURES + sfeat}
    preds, vals = {}, {}
    for name, cols in arms.items():
        X = {k: st[k].select(cols).to_numpy().astype(np.float64) for k in st}
        pred, vll, ep = train_mlp(X["train"][sub], y["train"][sub], X["val"], y["val"], hidden=256, drop=0.1, wd=1e-4)
        preds[name], vals[name] = pred(X["test"]), vll
        print(name, "val", round(vll, 4), "epochs", ep, flush=True)
    te = st["test"]
    g = te["game_id"].to_numpy()
    rep["val"] = vals
    rep["primary_B_vs_A"] = M.evaluate(y["test"], {"A_noVegas": preds["A_noVegas"], "B_noVegas+state": preds["B_noVegas+state"]}, g, n_boot=500)
    rep["secondary_D_vs_C"] = M.evaluate(y["test"], {"C_Vegas": preds["C_Vegas"], "D_Vegas+state": preds["D_Vegas+state"]}, g, n_boot=500)
    rep["gap_B_vs_C"] = M.evaluate(y["test"], {"C_Vegas": preds["C_Vegas"], "B_noVegas+state": preds["B_noVegas+state"]}, g, n_boot=500)
    # pregame-only references: one row per test game (first snap), logistic on a single score
    from sklearn.linear_model import LogisticRegression
    first = {k: st[k].sort(["game_id", "play_id"]).group_by("game_id", maintain_order=True).first() for k in ("train", "test")}
    pre = {}
    for name, col in (("elo_diff", "elo_diff"), ("spread", "spread_line")):
        m = LogisticRegression().fit(first["train"].select(col).to_numpy(), first["train"]["label"].to_numpy())
        pre[name] = m.predict_proba(first["test"].select(col).to_numpy())[:, 1]
    rep["pregame_test"] = M.evaluate(first["test"]["label"].to_numpy(), pre, first["test"]["game_id"].to_numpy(), n_boot=500)
    for k in ("primary_B_vs_A", "secondary_D_vs_C", "gap_B_vs_C", "pregame_test"):
        r = rep[k]
        print("S7", k, {m: round(v["log_loss"], 4) for m, v in r["models"].items()}, r["log_loss_diff_ci95"], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=1, default=str)
    print("STATE_DONE", OUT)


if __name__ == "__main__":
    main()
