"""S0 (D39): the JEPA encoder architecture trained END-TO-END on the win label.

Answers "would a transformer over play-by-play beat the simple MLP if trained for WP
directly?" Same encoder (causal transformer over play tokens) + linear head per token,
BCE on the game's home-win label at every valid token. Game-level batches, dropout
0.3, AdamW, early stopping on val log loss (patience 3), then a single test evaluation
vs the features MLP (D37 val-selected config: hidden 256, dropout 0.1) on identical
plays, with a paired game bootstrap.

    colab exec -s gpu -f scripts/train_sup.py --env SUP_ARGS="--seed 0"
"""

import argparse
import json
import os
import shlex
import sys
import time

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from nflwm.model import PlayEncoder  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "mask", "label", "teams"]


def load_seq(seasons):
    parts = [np.load(f"{SEQ}/seq_{s}.npz") for s in seasons]
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in KEYS}
    for k in KEYS:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    return d, np.concatenate([p["game_id"] for p in parts]), np.concatenate([p["play_id"] for p in parts])


class Sup(nn.Module):
    def __init__(self, n_players, n_teams, no_players, no_teams):
        super().__init__()
        self.enc = PlayEncoder(n_players, n_teams, 256, 4, 4, use_players=not no_players,
                               use_teams=not no_teams, dropout=0.3)
        self.head = nn.Linear(256, 1)

    def forward(self, b):
        return self.head(self.enc(b)).squeeze(-1)


@torch.no_grad()
def predict(model, d, bs=256):
    model.eval()
    out = []
    for i in range(0, len(d["mask"]), bs):
        b = {k: v[i:i + bs].to(dev) for k, v in d.items()}
        out.append(torch.sigmoid(model(b)).float().cpu())
    return torch.cat(out)


def token_ll(p, d):
    m = d["mask"]
    y = d["label"][:, None].expand_as(m)[m].float().numpy()
    return M.log_loss(y, p[m].numpy())


def train_features_mlp(Xtr, ytr, Xva, yva):
    from mlp_probe import train_mlp  # same function/config as D37
    return train_mlp(Xtr, ytr, Xva, yva, hidden=256, drop=0.1, wd=1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="300 games, 1 epoch, smoke_ tag; never a result")
    ap.add_argument("--max_epochs", type=int, default=30)
    ap.add_argument("--no_players", action="store_true")
    ap.add_argument("--no_teams", action="store_true")
    args = ap.parse_args(shlex.split(os.environ.get("SUP_ARGS", "")))
    tag = f"sup_s{args.seed}{'_noplay' if args.no_players else ''}{'_noteam' if args.no_teams else ''}"
    if args.smoke:
        tag, args.max_epochs = "smoke_" + tag, 1
    torch.manual_seed(args.seed)
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    (tr, _, _), (va, _, _) = load_seq(F.SPLITS["train"]), load_seq(F.SPLITS["val"])
    te, gte, pte = load_seq(F.SPLITS["test"])
    if args.smoke:
        tr, va, te = ({k: v[:n] for k, v in d.items()} for d, n in ((tr, 300), (va, 60), (te, 60)))
        gte, pte = gte[:60], pte[:60]
    trg = {k: v.to(dev) for k, v in tr.items()}
    model = Sup(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, args.no_players, args.no_teams).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    best, best_state, bad, log = 1e9, None, 0, []
    t0 = time.time()
    for ep in range(args.max_epochs):
        model.train()
        perm = torch.randperm(len(trg["mask"]), device=dev)
        for i in range(0, len(perm), 64):
            b = {k: v[perm[i:i + 64]] for k, v in trg.items()}
            logit = model(b)
            y = b["label"][:, None].expand_as(b["mask"]).float()
            loss = nn.functional.binary_cross_entropy_with_logits(logit[b["mask"]], y[b["mask"]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vll = token_ll(predict(model, va), va)
        log.append({"epoch": ep + 1, "val_ll": vll, "t": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if vll < best - 1e-5:
            best, bad = vll, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                break
    model.load_state_dict(best_state)
    # ---- single test evaluation on identical plays vs the features MLP
    st = {k: F.load_states(F.SPLITS[k]).with_columns(pl.col("play_id").cast(pl.Int64))
          for k in ("train", "val", "test")}
    p = predict(model, te)
    m = te["mask"].numpy()
    ids = pl.DataFrame({"game_id": np.repeat(gte[:, None], m.shape[1], 1)[m],
                        "play_id": pte[m].astype(np.int64), "p_sup": p.numpy()[m]})
    j = st["test"].join(ids, on=["game_id", "play_id"], how="inner")
    rng = np.random.default_rng(0)
    sub = rng.choice(st["train"].height, min(1_000_000, st["train"].height), replace=False)
    Xf = {k: st[k].select(F.FEATURES).to_numpy().astype(np.float64) for k in st}
    yf = {k: st[k]["label"].to_numpy() for k in st}
    pf, vf, _ = train_features_mlp(Xf["train"][sub], yf["train"][sub], Xf["val"], yf["val"])
    preds = {"mlp_features": pf(j.select(F.FEATURES).to_numpy().astype(np.float64)),
             "transformer_supervised": j["p_sup"].to_numpy()}
    res = M.evaluate(j["label"].to_numpy(), preds, j["game_id"].to_numpy(),
                     qtr=j["qtr"].to_numpy(), n_boot=500)
    out = {"tag": tag, "args": vars(args), "train_log": log, "best_val_ll": best,
           "features_mlp_val_ll": vf, "test": res}
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    json.dump(out, open(f"{ROOT}/results/eval/{tag}.json", "w"), indent=1)
    print("SUP", tag, "val", round(best, 4), "test", {k: round(v["log_loss"], 4) for k, v in res["models"].items()},
          res["log_loss_diff_ci95"], flush=True)


if __name__ == "__main__":
    main()
