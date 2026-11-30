"""D70: the small-MLP baseline with the useful state added. Validation only (D59: test once at the end).

Same MLP and 8-config grid as the features baseline (scripts/mlp_probe.py, D37). Inputs, on
identical plays (inner join on game_id, play_id):
  feat          the no-market hand features (FEATURES_NOVEGAS: 17 non-market + clock)
  feat+state    + current team/QB state (xstate, 2/3 carryover; Elo, team-rate and QB diffs)
  feat+inj      + state + in-game injury state (xstate_inj, D68)
  feat+px       + state + previous-play penalty/play-call extras (xstate_px, D69)
The grid picks a config on val with seed 0; that config is re-run with seeds 1 and 2.

    colab exec -s gpu -f scripts/mlp_state.py --env TAGS=,_inj,_px
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

sys.path.insert(0, "/content")
from nflwm import features as F  # noqa: E402

import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("mlp_probe", "/content/mlp_probe.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
TAGS = os.environ.get("TAGS", ",_inj,_px").split(",")
SUB = os.environ.get("SUB") == "1"  # D73: add the strictly pre-snap submodel features as an extra arm
SUB_DIR = os.environ.get("SUB_DIR", f"{ROOT}/data/subfeat")
SUB_COLS = ["p_pass", "exp_yards", "p_series", "p_drive_td", "p_drive_fg", "p_drive_punt", "p_drive_turnover",
            "p_drive_endhalf", "exp_drive_pts", "h_exp_drive_pts", "h_exp_yards"]
SPL = ("train", "val")


def xstate_frame(seasons, tag):
    meta = json.load(open(f"{SEQ}/xstate{tag}_meta.json"))
    frames = []
    for s in seasons:
        seq = np.load(f"{SEQ}/seq_{s}.npz")
        m = seq["mask"]
        X = np.load(f"{SEQ}/xstate{tag}_{s}.npz")["xstate"][m].astype(np.float32)
        df = pl.DataFrame({"game_id": np.repeat(seq["game_id"][:, None], m.shape[1], 1)[m],
                           "play_id": seq["play_id"][m].astype(np.int64)})
        frames.append(df.hstack(pl.DataFrame(X, schema=[f"x{tag}_{c}" for c in meta["features"]])))
    return pl.concat(frames), [f"x{tag}_{c}" for c in meta["features"]]


def main():
    rng = np.random.default_rng(0)
    st = {k: F.load_states(F.SPLITS[k]).with_columns(pl.col("play_id").cast(pl.Int64)) for k in SPL}
    xs = {}
    for tag in TAGS:
        for k in SPL:
            xs[(tag, k)] = xstate_frame(F.SPLITS[k], tag)
    # identical rows for every input: join all xstate variants
    J = {}
    if SUB:
        sf = F.CV_SUFFIX if F.CV_SUFFIX and F.CV_SUFFIX != "_cv2023" else "_main"
        subdf = pl.read_parquet(f"{SUB_DIR}/sub{sf}.parquet").with_columns(pl.col("play_id").cast(pl.Int64))
    for k in SPL:
        j = st[k]
        for tag in TAGS:
            j = j.join(xs[(tag, k)][0], on=["game_id", "play_id"], how="inner")
        if SUB:
            j = j.join(subdf, on=["game_id", "play_id"], how="inner")
        J[k] = j
    print("rows", {k: J[k].height for k in SPL}, flush=True)
    sub = rng.choice(J["train"].height, min(1_000_000, J["train"].height), replace=False)
    y = {k: J[k]["label"].to_numpy() for k in SPL}
    base = list(dict.fromkeys(F.FEATURES_NOVEGAS))
    arms = {"feat": base}
    names = {"": "feat+state", "_inj": "feat+state+injury", "_px": "feat+state+penalty/playcall", "_qbg": "feat+state(qbg)"}
    for tag in TAGS:
        arms[names.get(tag, tag)] = base + xs[(tag, "train")][1]
    if SUB:  # D73 stacked arm: first state tag + submodel features
        arms[names.get(TAGS[0], TAGS[0]) + "+sub"] = base + xs[(TAGS[0], "train")][1] + SUB_COLS
    rep = {}
    for arm, cols in arms.items():
        X = {k: J[k].select(cols).to_numpy().astype(np.float64) for k in SPL}
        _, v0, ep0, cfg = P.tuned(X["train"][sub], y["train"][sub], X["val"], y["val"])
        vals = [v0]
        for seed in (1, 2):
            _, v, _ = P.train_mlp(X["train"][sub], y["train"][sub], X["val"], y["val"], seed=seed, **cfg)
            vals.append(v)
        rep[arm] = {"n_inputs": len(cols), "cfg": cfg, "val_per_seed": vals, "val_mean": float(np.mean(vals))}
        print("MLPSTATE", arm, len(cols), "inputs", cfg, [round(v, 4) for v in vals], "mean", round(float(np.mean(vals)), 4), flush=True)
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    json.dump({"rows": {k: J[k].height for k in SPL}, "arms": rep}, open(f"{ROOT}/results/eval/mlp_state{F.CV_SUFFIX}.json", "w"), indent=1)
    print("MLPSTATE_DONE", flush=True)


if __name__ == "__main__":
    main()
