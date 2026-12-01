"""D86 / D99: ensembles and stackers of validation predictions, measured leave-one-fold-out.

Members are validation-prediction files (valpred_*.parquet, written by train_sup2.py) for the four rolling folds.
Each member contributes z = logit of its flip-averaged home-win probability (p_tta; p when the run has no flip).
For every fold Y the combiner is fitted on the other three folds and scored on Y, so no combiner is scored on a
fold it was fitted on. Combiners, from no parameters to most:

    single      each member alone
    mean        unweighted mean of the members' logits (nothing fitted)
    temp        best single member with a fitted scale: logit = a * z
    temp_phase  ... scale varies with game phase: a = a0 + a1*late + a2*blow   (tail calibration, R45)
    linear      logit = b + sum_m w_m z_m
    phase       logit = (b0 + b1*late) + sum_m (w_m + u_m*late + v_m*blow) z_m

late = fraction of regulation elapsed (0 at kickoff, 1 at the end); blow = min(|score difference|, 28) / 28. Both are
the same from either team's point of view, so a combiner without an intercept keeps p(home) + p(away) = 1 exactly, and
the intercept b is a plain home edge.

Fitting: Newton steps on the log loss with a small ridge (1e-3 per play-normalised unit). Reported per fold and on
average, with the paired game bootstrap of each combiner against the best single member.

    python scripts/d86_stack.py <valpred_dir> <out.json> name=<tag with {s} seed and {y} fold> [name=...]
    e.g.  gru=v2_s{s}_mt_flip_novegas_state_qbg_gru_cos_r2_cv{y}
"""
import json
import os
import sys

import numpy as np
import polars as pl

DIR, OUT = sys.argv[1:3]
MEMBERS = dict(a.split("=", 1) for a in sys.argv[3:])
FOLDS = [2020, 2021, 2022, 2023]
EPS = 1e-6


def logit(p):
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ll(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit(X, y, ridge=1e-3, start=None):
    w = np.zeros(X.shape[1]) if start is None else start.astype(np.float64).copy()
    for _ in range(50):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y) / len(y) + ridge * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def load(fold):
    df = None
    for name, pat in MEMBERS.items():
        f = os.path.join(DIR, "valpred_" + pat.format(s=fold - 2020, y=fold) + ".parquet")
        d = pl.read_parquet(f)
        col = "p_tta" if "p_tta" in d.columns else "p"
        d = d.select("game_id", "play_id", "label", "secs", "sdiff", pl.col(col).alias(name))
        df = d if df is None else df.join(d.select("game_id", "play_id", name), on=["game_id", "play_id"], how="inner")
    return df


def design(df, kind, names):
    Z = np.stack([logit(df[n].to_numpy()) for n in names], 1)
    late = 1 - df["secs"].to_numpy().astype(np.float64)
    blow = np.minimum(np.abs(df["sdiff"].to_numpy().astype(np.float64)) * 14, 28) / 28
    one = np.ones(len(df))
    if kind == "temp":
        return Z
    if kind == "temp_phase":
        return np.concatenate([Z, Z * late[:, None], Z * blow[:, None]], 1)
    if kind == "linear":
        return np.concatenate([one[:, None], Z], 1)
    if kind == "phase":
        return np.concatenate([one[:, None], late[:, None], Z, Z * late[:, None], Z * blow[:, None]], 1)
    raise ValueError(kind)


def start(kind, k):
    if kind == "temp":
        return np.ones(1)
    if kind == "temp_phase":
        return np.r_[1.0, 0, 0]
    if kind == "linear":
        return np.r_[0.0, np.full(k, 1 / k)]
    return np.r_[0.0, 0.0, np.full(k, 1 / k), np.zeros(2 * k)]


def main():
    data = {y: load(y) for y in FOLDS}
    names = list(MEMBERS)
    y_of = {y: data[y]["label"].to_numpy().astype(np.float64) for y in FOLDS}
    preds = {}  # combiner -> fold -> logit on that fold
    for n in names:
        preds[f"single:{n}"] = {y: logit(data[y][n].to_numpy()) for y in FOLDS}
    preds["mean"] = {y: np.mean([preds[f"single:{n}"][y] for n in names], 0) for y in FOLDS}
    # the best single member is chosen on the three fitting folds too, so "temp" never peeks at the scored fold
    coefs = {}
    for y in FOLDS:
        rest = [f for f in FOLDS if f != y]
        tr = pl.concat([data[f] for f in rest])
        ytr = np.concatenate([y_of[f] for f in rest])
        best = min(names, key=lambda n: ll(ytr, logit(tr[n].to_numpy())))
        for kind in ("temp", "temp_phase", "linear", "phase"):
            use = [best] if kind.startswith("temp") else names
            w = fit(design(tr, kind, use), ytr, start=start(kind, len(use)))
            preds.setdefault(kind, {})[y] = design(data[y], kind, use) @ w
            coefs.setdefault(kind, {})[y] = {"members": use, "w": [float(x) for x in w]}
    single_mean = {n: np.mean([ll(y_of[y], preds[f"single:{n}"][y]) for y in FOLDS]) for n in names}
    ref = min(single_mean, key=single_mean.get)
    rng = np.random.default_rng(0)
    gid = np.concatenate([data[y]["game_id"].to_numpy() for y in FOLDS])
    yy = np.concatenate([y_of[y] for y in FOLDS])
    ug, inv = np.unique(gid, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    loss = lambda z: np.logaddexp(0, z) - yy * z
    ref_l = loss(np.concatenate([preds[f"single:{ref}"][y] for y in FOLDS]))
    draws = rng.integers(0, len(ug), (2000, len(ug)))
    rep = {"members": MEMBERS, "reference": ref, "plays": int(len(yy)), "games": int(len(ug)), "rows": [], "coefs": coefs}
    print(f"{len(yy):,} plays, {len(ug)} games; reference = best single member on the 4-fold mean: {ref}")
    print(f"{'combiner':22s} " + " ".join(str(y) for y in FOLDS) + "    mean    Δ vs ref [95% CI]        folds won")
    for name, pf in preds.items():
        per = [ll(y_of[y], pf[y]) for y in FOLDS]
        d = loss(np.concatenate([pf[y] for y in FOLDS])) - ref_l
        s = np.bincount(inv, weights=d)
        boot = s[draws].sum(1) / cnt[draws].sum(1)
        won = sum(a < ll(y_of[y], preds[f"single:{ref}"][y]) for a, y in zip(per, FOLDS))
        row = {"combiner": name, "per_fold": dict(zip(map(str, FOLDS), per)), "mean": float(np.mean(per)), "delta_pooled": float(d.mean()),
               "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "folds_won": int(won)}
        rep["rows"].append(row)
        print(f"{name:22s} " + " ".join(f"{x:.4f}" for x in per) + f"  {np.mean(per):.4f}  {d.mean():+.4f} [{row['ci'][0]:+.4f}, {row['ci'][1]:+.4f}]  {won}/4")
    json.dump(rep, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
