"""Probabilistic metrics with game-level block bootstrap CIs."""

import numpy as np

EPS = 1e-6


def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins=20):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [{"bin": b, "n": int((idx == b).sum()),
             "pred": float(p[idx == b].mean()) if (idx == b).any() else None,
             "obs": float(y[idx == b].mean()) if (idx == b).any() else None}
            for b in range(bins)]


def game_bootstrap(y, preds: dict, games, metric=log_loss, n=1000, seed=0):
    """CI of each model's metric and of each model's difference vs the first model,
    resampling whole games (plays within a game are correlated)."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(games, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(ug)))
    ends = np.append(starts[1:], len(order))
    names = list(preds)
    stats = {k: [] for k in names}
    diffs = {k: [] for k in names[1:]}
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        rows = np.concatenate([order[starts[g]:ends[g]] for g in pick])
        vals = {k: metric(y[rows], preds[k][rows]) for k in names}
        for k in names:
            stats[k].append(vals[k])
        for k in names[1:]:
            diffs[k].append(vals[k] - vals[names[0]])
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return ({k: ci(v) for k, v in stats.items()},
            {f"{k} - {names[0]}": ci(v) for k, v in diffs.items()})


def evaluate(y, preds: dict, games, qtr=None, n_boot=500):
    out = {"n_plays": int(len(y)), "n_games": int(len(np.unique(games))), "models": {}}
    for k, p in preds.items():
        out["models"][k] = {"log_loss": log_loss(y, p), "brier": brier(y, p), "ece": ece(y, p),
                            "reliability": reliability(y, p)}
        if qtr is not None:
            out["models"][k]["log_loss_by_qtr"] = {
                str(int(q)): log_loss(y[qtr == q], p[qtr == q]) for q in np.unique(qtr)}
    ci, dci = game_bootstrap(y, preds, games, n=n_boot)
    out["log_loss_ci95"] = ci
    out["log_loss_diff_ci95"] = dci
    return out
