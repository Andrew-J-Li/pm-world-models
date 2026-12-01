"""Pretrain a JEPA world model variant and log representation-quality metrics.

Reports VALIDATION metrics only (choices are made on val). Test evaluation is a
separate step (scripts/eval_test.py) run once on frozen choices.

    colab exec -s gpu -f scripts/train_jepa.py --env JEPA_ARGS="--reg sigreg --seed 0"
"""

import argparse
import json
import math
import os
import shlex
import sys
import time

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from nflwm import model as Mdl  # noqa: E402
from nflwm.features import SPLITS  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/drive/MyDrive/pm-world-models")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
AMP = False
AMP_DTYPE = None
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "act_cat", "act_players", "mask",
        "label", "teams"]


XTAG = None  # D71: xstate tag ("" = team/QB state); None = no state inputs


def load(seasons, dev):
    parts = [np.load(f"{SEQ}/seq_{s}.npz") for s in seasons]
    out = {}
    if XTAG is not None:
        out["xstate"] = torch.from_numpy(np.concatenate([np.load(f"{SEQ}/xstate{XTAG}_{s}.npz")["xstate"] for s in seasons]).astype(np.float32)).to(dev)
    for k in KEYS:
        a = np.concatenate([p[k] for p in parts])
        t = torch.from_numpy(a)
        if t.dtype in (torch.int16, torch.int32, torch.int8) and k not in ("label",):
            t = t.long()
        out[k] = t.to(dev)
    out["season"] = torch.from_numpy(np.concatenate([p["season"] for p in parts]))
    return out


def batch_of(d, idx):
    return {k: d[k][idx] for k in KEYS + (["xstate"] if "xstate" in d else [])}


@torch.no_grad()
def embed(model, d, bs=256):
    zs = []
    for i in range(0, len(d["mask"]), bs):
        b = batch_of(d, slice(i, i + bs))
        zs.append(model.enc(b).float().cpu())  # keep big embeddings off the GPU
    return torch.cat(zs)


def token_table(d, z, max_tokens=None, seed=0):
    """Flatten valid tokens: z, win label (home perspective), state, next-play yards."""
    m = d["mask"]
    zt = z[m]
    y = d["label"][:, None].expand_as(m)[m].float()
    st = d["state"][m]
    nxt = torch.zeros_like(d["prev_num"][..., 0])
    nxt[:, :-1] = d["prev_num"][:, 1:, 0]          # yards of play t (shown in token t+1)
    ny = nxt[m]
    game = torch.arange(len(m), device=m.device)[:, None].expand_as(m)[m]
    xs = d["xstate"][m].float() if "xstate" in d else None
    if max_tokens and len(zt) > max_tokens:
        g = torch.Generator(device="cpu").manual_seed(seed)
        sel = torch.randperm(len(zt), generator=g)[:max_tokens].to(zt.device)
        zt, y, st, ny, game = zt[sel], y[sel], st[sel], ny[sel], game[sel]
        xs = xs[sel] if xs is not None else None
    return zt, y, st, ny, game, xs


def fit_logistic(x, y, wd, steps=300):
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + wd * (w ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    return w.detach(), b.detach()


def ridge_r2(xtr, ytr, xva, yva, lam=1e-2):
    xtr1 = torch.cat([xtr, torch.ones(len(xtr), 1, device=xtr.device)], 1)
    xva1 = torch.cat([xva, torch.ones(len(xva), 1, device=xva.device)], 1)
    A = xtr1.T @ xtr1 + lam * len(xtr) * torch.eye(xtr1.shape[1], device=xtr.device)
    beta = torch.linalg.solve(A, xtr1.T @ ytr)
    res = yva - xva1 @ beta
    return float(1 - (res ** 2).mean() / yva.var())


XFEATS = []  # D72: names of xstate columns (static, constant within a game) when --state


def probes(ztr, ytr, sttr, nytr, zva, yva, stva, nyva, xstr=None, xsva=None):
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-6
    a, b = (ztr - mu) / sd, (zva - mu) / sd
    best = None
    for wd in [1e-5, 1e-4, 1e-3]:
        w, c = fit_logistic(a, ytr, wd)
        p = torch.sigmoid(b @ w + c).clamp(1e-6, 1 - 1e-6)
        ll = float(-(yva * p.log() + (1 - yva) * (1 - p).log()).mean())
        if best is None or ll < best[0]:
            best = (ll, wd)
    out = {"wp_probe_val_logloss": best[0], "wp_probe_wd": best[1]}
    names = ["home_score_diff", "game_seconds_remaining", "home_has_ball", "home_yardline_100",
             "down", "ydstogo"]
    from nflwm.seq import STATE_COLS
    for n in names:
        j = STATE_COLS.index(n)
        out[f"r2_{n}"] = ridge_r2(a, sttr[:, j], b, stva[:, j])
    out["r2_next_play_yards"] = ridge_r2(a, nytr, b, nyva)  # unpredictable detail
    # D72 audit: does the latent spend capacity on STATIC kickoff ratings (constant within a game)
    # at the expense of DYNAMIC play state? Log R2 for the static inputs too.
    if xstr is not None:
        for n in ("elo_diff", "d_off_ypp", "d_qb_ypd"):
            if n in XFEATS:
                j = XFEATS.index(n)
                out[f"r2_static_{n}"] = ridge_r2(a, xstr[:, j], b, xsva[:, j])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reg", default="sigreg", choices=["ema", "vicreg", "sigreg", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--horizons", default="", help="comma list, e.g. 1 (default: all)")
    ap.add_argument("--no_teams", action="store_true")
    ap.add_argument("--no_vegas", action="store_true", help="D58: zero spread/total inputs")
    ap.add_argument("--sigreg_ref", action="store_true", help="LeJEPA reference SIGReg form (D44)")
    ap.add_argument("--mdn", type=int, default=0, help="K>0: mixture-density predictor (S2)")
    ap.add_argument("--train_from", type=int, default=0, help="first train season (S1 recency)")
    ap.add_argument("--action", action="store_true")
    ap.add_argument("--no_players", action="store_true")
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--state", action="store_true", help="D71: current team/QB state inputs (xstate)")
    ap.add_argument("--xstate_tag", default="", help="xstate file suffix with --state")
    ap.add_argument("--max_games", type=int, default=0, help="smoke tests only")
    args = ap.parse_args(shlex.split(os.environ.get("JEPA_ARGS", "")))
    from nflwm.features import CV_SUFFIX
    tag = (args.tag or "") + CV_SUFFIX if args.tag else None
    tag = tag or f"{args.reg}_s{args.seed}{'_act' if args.action else ''}{'_noplay' if args.no_players else ''}{'_k' + args.horizons.replace(',', '-') if args.horizons else ''}{'_noteam' if args.no_teams else ''}{f'_mdn{args.mdn}' if args.mdn else ''}{f'_from{args.train_from}' if args.train_from else ''}{'_ref' if args.sigreg_ref else ''}{'_novegas' if args.no_vegas else ''}{('_state' + args.xstate_tag) if args.state else ''}_lam{args.lam}{f'_m{args.ema}' if args.reg == 'ema' else ''}"
    if not args.tag:
        tag += CV_SUFFIX  # D72: fold-specific checkpoints never overwrite the main ones
    out_dir = f"{ROOT}/results/jepa"
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    global AMP
    # D56: bf16 on GPUs with native support (L4/A100); fp16 + GradScaler otherwise (T4);
    # set NO_AMP=1 to force fp32 (rounds 1-3 ran fp32)
    global AMP_DTYPE
    AMP = dev == "cuda" and os.environ.get("NO_AMP") != "1"
    AMP_DTYPE = torch.bfloat16 if (AMP and torch.cuda.is_bf16_supported(including_emulation=False)) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=AMP and AMP_DTYPE == torch.float16)
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    global XTAG
    n_extra = 0
    if args.state:
        XTAG = args.xstate_tag
        XFEATS[:] = json.load(open(f"{SEQ}/xstate{XTAG}_meta.json"))["features"]
        n_extra = len(XFEATS)
    tr = load([s for s in SPLITS["train"] if s >= args.train_from], dev)
    va = load(SPLITS["val"], dev)
    if args.max_games:
        tr = {k: v[:args.max_games] for k, v in tr.items()}
        va = {k: v[:args.max_games // 4] for k, v in va.items()}
    model = Mdl.JEPA(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, reg=args.reg,
                     d=args.d, layers=args.layers, action=args.action,
                     use_players=not args.no_players, lam=args.lam, ema=args.ema,
                     horizons=[int(x) for x in args.horizons.split(',')] if args.horizons else None,
                     use_teams=not args.no_teams, mdn=args.mdn, n_extra=n_extra,
                     sigreg_ref=args.sigreg_ref, no_vegas=args.no_vegas).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.05)
    n = len(tr["mask"])
    steps_per_epoch = math.ceil(n / args.bs)
    total = max(args.epochs * steps_per_epoch, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total, pct_start=0.05)
    log = {"args": vars(args), "tag": tag, "n_params": sum(p.numel() for p in model.parameters()),
           "n_train_games": n, "n_val_games": len(va["mask"]), "epochs": []}
    print(tag, "params", log["n_params"], "train games", n, flush=True)
    t0 = time.time()
    # --epochs 0 = random-init control: evaluate the untrained encoder once
    for ep in range(max(args.epochs, 1)):
        model.train()
        perm = torch.randperm(n, device=dev)
        agg = {}
        for i in range(steps_per_epoch if args.epochs else 0):
            b = batch_of(tr, perm[i * args.bs:(i + 1) * args.bs])
            if not args.action:
                b.pop("act_cat"), b.pop("act_players")
            elif args.no_players:  # D79: no identity anywhere, incl. the call (ball carrier / target / passer)
                b["act_players"] = torch.zeros_like(b["act_players"])
            with torch.autocast(dev, dtype=AMP_DTYPE or torch.bfloat16, enabled=AMP):
                loss, logs = model.loss(b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            model.update_ema()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0) + v / steps_per_epoch
        rec = {"epoch": ep + 1 if args.epochs else 0, "train": agg, "elapsed_s": time.time() - t0}
        if (ep + 1) % args.eval_every == 0 or ep == 0 or ep + 1 >= args.epochs:
            model.eval()
            with torch.autocast(dev, dtype=AMP_DTYPE or torch.bfloat16, enabled=AMP):
                zva = embed(model, va)
                ztr = embed(model, tr)
            cpu = lambda d: {k: v.cpu() for k, v in d.items()}
            v_tab = [t.to(dev) if t is not None else None for t in token_table(cpu(va), zva)]
            # probe fit on tokens from ALL train games: the label is constant within a
            # game, so few games lets the probe memorize game identity (seen in smoke test)
            t_tab = [t.to(dev) if t is not None else None for t in token_table(cpu(tr), ztr, max_tokens=300000)]
            del ztr
            rec["rep_val"] = Mdl.rep_metrics(v_tab[0][torch.randperm(len(v_tab[0]), device=dev)[:20000]])
            # val prediction loss (no grad)
            with torch.no_grad(), torch.autocast(dev, dtype=AMP_DTYPE or torch.bfloat16, enabled=AMP):
                vl = []
                for i in range(0, len(va["mask"]), 64):
                    b = batch_of(va, slice(i, i + 64))
                    if not args.action:
                        b.pop("act_cat"), b.pop("act_players")
                    elif args.no_players:
                        b["act_players"] = torch.zeros_like(b["act_players"])
                    vl.append(model.loss(b)[1]["pred"])
            rec["val_pred_loss"] = float(np.mean(vl))
            rec["probe_val"] = probes(t_tab[0], t_tab[1], t_tab[2], t_tab[3],
                                      v_tab[0], v_tab[1], v_tab[2], v_tab[3], t_tab[5], v_tab[5])
        log["epochs"].append(rec)
        print(json.dumps({k: v for k, v in rec.items()}), flush=True)
        json.dump(log, open(f"{out_dir}/{tag}.json", "w"), indent=1)
    torch.save(model.state_dict(), f"{out_dir}/{tag}.pt")
    print("TRAIN_DONE", tag, flush=True)


if __name__ == "__main__":
    main()
