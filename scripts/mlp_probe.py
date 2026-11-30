"""Post-hoc check C1 (D35): the same MLP readout on raw features vs on frozen z.

Train on train tokens (1M sample), early-stop on val log loss, report val + test
(test once). Plays are identical across inputs (inner join on game_id, play_id).

    colab exec -s gpu -f scripts/mlp_probe.py --env CKPTS=rand_init_s0,ema_s0_lam1.0_m0.996
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from nflwm import model as Mdl  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
CKPTS = [c for c in os.environ.get("CKPTS", "").split(",") if c]
dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "act_cat", "act_players", "mask",
        "label", "teams"]
SPL = ("train", "val", "test")


def load_seq(seasons):
    parts = [np.load(f"{SEQ}/seq_{s}.npz") for s in seasons]
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in KEYS}
    for k in KEYS:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    return d, np.concatenate([p["game_id"] for p in parts]), np.concatenate([p["play_id"] for p in parts])


@torch.no_grad()
def embed(model, d, bs=256):
    return torch.cat([model.enc({k: v[i:i + bs].to(dev) for k, v in d.items()}).float().cpu()
                      for i in range(0, len(d["mask"]), bs)])


def train_mlp(Xtr, ytr, Xva, yva, seed=0, epochs=20, bs=4096, hidden=256, drop=0.1, wd=1e-4):
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(dev)
    a, b = f(Xtr), f(Xva)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    net = nn.Sequential(nn.Linear(a.shape[1], hidden), nn.GELU(), nn.Dropout(drop),
                        nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(a), device=dev)
        for i in range(0, len(a), bs):
            idx = perm[i:i + bs]
            loss = nn.functional.binary_cross_entropy_with_logits(net(a[idx]).squeeze(-1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.sigmoid(net(b).squeeze(-1)).cpu().numpy()
        ll = M.log_loss(yva, p)
        if ll < best - 1e-5:
            best, bad = ll, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    net.load_state_dict(best_state)
    net.eval()

    def predict(X):
        with torch.no_grad():
            return torch.sigmoid(net(f(X)).squeeze(-1)).cpu().numpy()
    return predict, best, ep + 1


GRID = [dict(hidden=h, drop=d, wd=w) for h in (64, 256) for d in (0.1, 0.5) for w in (1e-4, 1e-2)]


def tuned(Xtr, ytr, Xva, yva):
    """D37: same 8-config grid for every input; pick by val log loss."""
    if os.environ.get("GRID") != "1":
        return train_mlp(Xtr, ytr, Xva, yva) + ({},)
    best = None
    for cfg in GRID:
        pred, v, ep = train_mlp(Xtr, ytr, Xva, yva, **cfg)
        print("   grid", cfg, "val", round(v, 4), "ep", ep, flush=True)
        if best is None or v < best[1]:
            best = (pred, v, ep, cfg)
    return best


def main():
    rng = np.random.default_rng(0)
    st = {k: F.load_states(F.SPLITS[k]).with_columns(pl.col("play_id").cast(pl.Int64)) for k in SPL}
    seqs = {k: load_seq(F.SPLITS[k]) for k in SPL}
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    report = {"ckpts": {}}
    feat_cache = None
    for tag in CKPTS:
        if tag == "rand_init_s0":
            cfg = {"reg": "sigreg", "d": 256, "layers": 4, "action": False, "no_players": False}
        else:
            cfg = json.load(open(f"{ROOT}/results/jepa/{tag}.json"))["args"]
        torch.manual_seed(0)
        model = Mdl.JEPA(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, reg=cfg["reg"],
                         d=cfg["d"], layers=cfg["layers"], action=cfg["action"],
                         use_players=not cfg["no_players"],
                         use_teams=not cfg.get("no_teams", False), mdn=cfg.get("mdn", 0), no_vegas=cfg.get("no_vegas", False),
                         n_extra=(len(json.load(open(f"{SEQ}/xstate{cfg.get('xstate_tag', '')}_meta.json"))["features"]) if cfg.get("state") else 0)).to(dev)
        if cfg.get("state"):  # D71: state JEPAs read the same xstate inputs they were trained with
            for k in SPL:
                seqs[k][0]["xstate"] = torch.from_numpy(np.concatenate([np.load(f"{SEQ}/xstate{cfg.get('xstate_tag', '')}_{s}.npz")["xstate"] for s in F.SPLITS[k]]).astype(np.float32))
        else:
            for k in SPL:
                seqs[k][0].pop("xstate", None)
        model.load_state_dict(torch.load(f"{ROOT}/results/jepa/{tag}.pt", map_location=dev))
        model.eval()
        J = {}
        for k in SPL:
            d, gid, pid = seqs[k]
            z = embed(model, d)
            m = d["mask"].numpy()
            ids = pl.DataFrame({"game_id": np.repeat(gid[:, None], m.shape[1], 1)[m],
                                "play_id": pid[m].astype(np.int64)}).with_row_index("zi")
            j = st[k].join(ids, on=["game_id", "play_id"], how="inner")
            J[k] = (j, z[torch.from_numpy(m)].numpy()[j["zi"].to_numpy()])
        sub = rng.choice(len(J["train"][0]), min(1_000_000, len(J["train"][0])), replace=False)
        y = {k: J[k][0]["label"].to_numpy() for k in SPL}
        Xz = {k: J[k][1] for k in SPL}
        fcols = F.FEATURES_NOVEGAS if os.environ.get("NO_MARKET") == "1" else F.FEATURES  # D58
        Xf = {k: J[k][0].select(fcols).to_numpy().astype(np.float64) for k in SPL}
        res = {}
        if feat_cache is None:  # features don't depend on the checkpoint; identical rows
            pf, vf, ef, cf = tuned(Xf["train"][sub], y["train"][sub], Xf["val"], y["val"])
            feat_cache = (pf(Xf["test"]), vf, ef, cf)
        pz, vz, ez, cz = tuned(Xz["train"][sub], y["train"][sub], Xz["val"], y["val"])
        preds = {"mlp_features": feat_cache[0], "mlp_z": pz(Xz["test"])}
        res["val"] = {"mlp_features": feat_cache[1], "mlp_z": vz}
        res["epochs"] = {"mlp_features": feat_cache[2], "mlp_z": ez}
        res["selected_cfg"] = {"mlp_features": feat_cache[3], "mlp_z": cz}
        if os.environ.get("VAL_ONLY") == "1":  # D71: candidate selection never looks at test
            res["test"] = None
        else:
            res["test"] = M.evaluate(y["test"], preds, J["test"][0]["game_id"].to_numpy(), n_boot=500)
        report["ckpts"][tag] = res
        print(tag, "val", {k: round(v, 4) for k, v in res["val"].items()},
              "test", None if res["test"] is None else ({k: round(v["log_loss"], 4) for k, v in res["test"]["models"].items()},
                                                        res["test"]["log_loss_diff_ci95"]), flush=True)
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    out = f"{ROOT}/results/eval/mlp_probe{'_grid' if os.environ.get('GRID') == '1' else ''}_{len(CKPTS)}ckpts_{CKPTS[0]}{F.CV_SUFFIX}.json"
    json.dump(report, open(out, "w"), indent=1)
    print("MLP_DONE", out)


if __name__ == "__main__":
    main()
