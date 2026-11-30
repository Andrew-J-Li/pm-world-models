"""Evaluate frozen JEPA checkpoints as win-probability models against the baselines,
on IDENTICAL plays (inner join on game_id, play_id).

SPLIT=val  -> used for model/config selection (any number of times)
SPLIT=test -> run ONCE per frozen configuration (logged in docs/RESULTS.md)

Models compared:
  lightgbm_features      - R1 baseline params, raw pre-snap features
  probe_z                - linear logistic probe on z_t (frozen encoder); wd chosen on val
  lightgbm_features+zpc  - LightGBM on raw features + top-32 PCs of z (PCA fit on train):
                           does the latent add information beyond the hand features?

    colab exec -s gpu -f scripts/eval_wp.py --env CKPTS="sigreg_s0_lam1.0,ema_s0_lam1.0_m0.996" --env SPLIT=val
"""

import json
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
sys.path.insert(0, "/content")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from nflwm import model as Mdl  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
SPLIT = os.environ.get("SPLIT", "val")
CKPTS = [c for c in os.environ["CKPTS"].split(",") if c]
dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "act_cat", "act_players", "mask",
        "label", "teams"]
LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=1000,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0)
LGB_ITERS = 199  # R1 selection on val


def load_seq(seasons):
    parts = [np.load(f"{SEQ}/seq_{s}.npz") for s in seasons]
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in KEYS}
    for k in KEYS:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    gid = np.concatenate([p["game_id"] for p in parts])
    pid = np.concatenate([p["play_id"] for p in parts])
    return d, gid, pid


@torch.no_grad()
def embed(model, d, bs=256):
    out = []
    for i in range(0, len(d["mask"]), bs):
        b = {k: v[i:i + bs].to(dev) for k, v in d.items()}
        out.append(model.enc(b).float().cpu())
    return torch.cat(out)


def token_frame(d, gid, pid, z):
    m = d["mask"].numpy()
    g = np.repeat(gid[:, None], m.shape[1], 1)[m]
    return pl.DataFrame({"game_id": g, "play_id": pid[m].astype(np.int64)}), z[torch.from_numpy(m)].numpy()


def fit_probe(ztr, ytr, zva, yva):
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-6
    a = torch.from_numpy((ztr - mu) / sd).float().to(dev)
    b = torch.from_numpy((zva - mu) / sd).float().to(dev)
    yt = torch.from_numpy(ytr).float().to(dev)
    best = None
    for wd in [0.0, 1e-6, 1e-5, 1e-4, 1e-3]:  # extended after A2: val picks kept hitting 1e-5 edge
        w = torch.zeros(a.shape[1], device=dev, requires_grad=True)
        c = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, c], lr=1, max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(a @ w + c, yt) + wd * (w ** 2).sum()
            l.backward()
            return l
        opt.step(closure)
        p = torch.sigmoid(b @ w + c).detach().cpu().numpy()
        ll = M.log_loss(yva, p)
        if best is None or ll < best[0]:
            best = (ll, wd, w.detach(), c.detach())
    return best, mu, sd


def main():
    rng = np.random.default_rng(0)
    st = {k: F.load_states(F.SPLITS[k]) for k in ("train", "val", SPLIT) if k in F.SPLITS}
    seqs = {k: load_seq(F.SPLITS[k]) for k in st}
    report = {"split": SPLIT, "ckpts": {}}
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    for tag in CKPTS:
        cfg = json.load(open(f"{ROOT}/results/jepa/{tag}.json"))["args"]
        model = Mdl.JEPA(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, reg=cfg["reg"],
                         d=cfg["d"], layers=cfg["layers"], action=cfg["action"],
                         use_players=not cfg["no_players"],
                         use_teams=not cfg.get("no_teams", False), mdn=cfg.get("mdn", 0), no_vegas=cfg.get("no_vegas", False)).to(dev)
        model.load_state_dict(torch.load(f"{ROOT}/results/jepa/{tag}.pt", map_location=dev))
        model.eval()
        frames = {}
        for k, (d, gid, pid) in seqs.items():
            ids, z = token_frame(d, gid, pid, embed(model, d))
            frames[k] = (ids.with_row_index("zi"), z)
        # join each split's feature rows to token rows -> identical plays for every model
        J = {}
        for k in st:
            ids, z = frames[k]
            # nflverse play_id is Float64; sequence play ids are ints
            j = st[k].with_columns(pl.col("play_id").cast(pl.Int64)).join(
                ids, on=["game_id", "play_id"], how="inner")
            J[k] = (j, z[j["zi"].to_numpy()])
        # PCA on train z (subsample) for the hybrid model
        jtr, ztr = J["train"]
        sub = rng.choice(len(ztr), min(300000, len(ztr)), replace=False)
        mu = ztr[sub].mean(0)
        _, _, vt = np.linalg.svd(ztr[sub] - mu, full_matrices=False)
        pcs = lambda z: (z - mu) @ vt[:32].T
        Xf = {k: J[k][0].select(F.FEATURES).to_numpy() for k in J}
        y = {k: J[k][0]["label"].to_numpy() for k in J}
        # probe: fit on train subsample, wd chosen on val
        (vll, wd, w, c), pmu, psd = fit_probe(ztr[sub], y["train"][sub], J["val"][1], y["val"])
        zs = torch.from_numpy((J[SPLIT][1] - pmu) / psd).float().to(dev)
        preds = {"lightgbm_features": None,
                 "probe_z": torch.sigmoid(zs @ w + c).cpu().numpy()}
        g1 = lgb.train(LGB_PARAMS, lgb.Dataset(Xf["train"], y["train"]), LGB_ITERS)
        preds["lightgbm_features"] = g1.predict(Xf[SPLIT])
        Xh = {k: np.hstack([Xf[k], pcs(J[k][1])]) for k in J}
        # hybrid: iterations chosen on val with early stopping (val is never the test)
        g2 = lgb.train(LGB_PARAMS, lgb.Dataset(Xh["train"], y["train"]), 3000,
                       valid_sets=[lgb.Dataset(Xh["val"], y["val"])],
                       callbacks=[lgb.early_stopping(100, verbose=False)])
        preds["lightgbm_features+zpc"] = g2.predict(Xh[SPLIT], num_iteration=g2.best_iteration)
        games = J[SPLIT][0]["game_id"].to_numpy()
        qtr = J[SPLIT][0]["qtr"].to_numpy()
        res = M.evaluate(y[SPLIT], preds, games, qtr=qtr, n_boot=500)
        res["probe_wd"] = wd
        res["hybrid_best_iter"] = g2.best_iteration
        res["coverage_rows"] = {k: len(J[k][0]) for k in J}
        report["ckpts"][tag] = res
        print(tag, {k: round(v["log_loss"], 4) for k, v in res["models"].items()},
              res["log_loss_diff_ci95"], flush=True)
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    out = f"{ROOT}/results/eval/wp_{SPLIT}_{'+'.join(CKPTS)[:120]}.json"
    json.dump(report, open(out, "w"), indent=1)
    print("EVAL_JSON_BEGIN")
    print(json.dumps(report))
    print("EVAL_JSON_END")


if __name__ == "__main__":
    main()
