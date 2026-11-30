"""D47 fingerprint probe: can the offense's team be linearly decoded from z?

For each encoder, embed 2023 (val) tokens, fit a multinomial logistic probe
z -> offense team on a random half of the games, and score accuracy on the other
half. Controls: the same probe on the raw 16-d state (with and without the
spread/total). Chance = 1/32.

    colab exec -s gpu -f scripts/fingerprint_probe.py --env CKPTS=ema_s0_lam1.0_m0.996,ema_s0_noplay_noteam_lam1.0_m0.996
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from nflwm import model as Mdl  # noqa: E402
from nflwm.seq import STATE_COLS  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
CKPTS = [c for c in os.environ.get("CKPTS", "").split(",") if c]
dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "act_cat", "act_players", "mask", "label", "teams"]


def probe(X, y, train_mask, n_cls, steps=300, wd=1e-4):
    X = torch.as_tensor(X, dtype=torch.float32, device=dev)
    mu, sd = X[train_mask].mean(0), X[train_mask].std(0) + 1e-6
    X = (X - mu) / sd
    y = torch.as_tensor(y, device=dev)
    W = torch.zeros(X.shape[1], n_cls, device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=steps, line_search_fn="strong_wolfe")
    tm = torch.as_tensor(train_mask, device=dev)

    def closure():
        opt.zero_grad()
        l = torch.nn.functional.cross_entropy(X[tm] @ W + b, y[tm]) + wd * (W ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    with torch.no_grad():
        return float(((X[~tm] @ W + b).argmax(-1) == y[~tm]).float().mean())


def main():
    p = np.load(f"{SEQ}/seq_2023.npz")
    d = {k: torch.from_numpy(p[k]) for k in KEYS}
    for k in KEYS:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    m = d["mask"].numpy()
    G = m.shape[0]
    rng = np.random.default_rng(0)
    train_games = rng.permutation(G)[: G // 2]
    gmask = np.zeros(G, bool)
    gmask[train_games] = True
    tok_train = np.repeat(gmask[:, None], m.shape[1], 1)[m]
    st = d["state"].numpy()[m]
    has_ball = st[:, STATE_COLS.index("home_has_ball")] > 0.5
    teams = d["teams"].numpy()
    home = np.repeat(teams[:, :1], m.shape[1], 1)[m]
    away = np.repeat(teams[:, 1:], m.shape[1], 1)[m]
    off = np.where(has_ball, home, away)
    classes, y = np.unique(off, return_inverse=True)
    res = {"chance": 1 / len(classes), "n_tokens": int(len(y)), "n_teams": int(len(classes))}
    novegas = [i for i, c in enumerate(STATE_COLS) if c not in ("spread_line", "total_line")]
    res["raw_state"] = probe(st, y, tok_train, len(classes))
    res["raw_state_no_vegas"] = probe(st[:, novegas], y, tok_train, len(classes))
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    for tag in CKPTS:
        cfg = json.load(open(f"{ROOT}/results/jepa/{tag}.json"))["args"]
        model = Mdl.JEPA(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, reg=cfg["reg"], d=cfg["d"],
                         layers=cfg["layers"], action=cfg["action"], use_players=not cfg["no_players"],
                         use_teams=not cfg.get("no_teams", False), mdn=cfg.get("mdn", 0), no_vegas=cfg.get("no_vegas", False)).to(dev)
        model.load_state_dict(torch.load(f"{ROOT}/results/jepa/{tag}.pt", map_location=dev))
        model.eval()
        with torch.no_grad():
            z = torch.cat([model.enc({k: v[i:i + 128].to(dev) for k, v in d.items()}).float().cpu()
                           for i in range(0, G, 128)])
        res[tag] = probe(z[torch.from_numpy(m)].numpy(), y, tok_train, len(classes))
        print(tag, res[tag], flush=True)
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/eval/fingerprint_probe.json", "w"), indent=1)
    print("FINGERPRINT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
