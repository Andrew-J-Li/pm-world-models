"""S5 (D46): play transformer v2, a deep causal transformer over play tokens trained
end-to-end, built to address the weaknesses measured so far:

  * no identity embeddings (no team / player ids)            -> identity-drift fix
  * multi-task heads: win (BCE, primary), final-margin bins, next-play outcome
                                                              -> denser supervision
  * home/away flip augmentation with a flip-flag embedding    -> each game mirrored w.p. 1/2 per draw (not 2x data/epoch)
  * optional init from a JEPA encoder (fine-tune all)         -> does pretraining help?
  * optional no-Vegas (zero spread/total inputs)              -> trading-primary

Early stopping on val WIN log loss; one test evaluation vs the features MLP (D37
config) on identical plays (paired game bootstrap).

    colab exec -s gpu -f scripts/train_sup2.py --env SUP_ARGS="--seed 0 --multitask --flip"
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
from nflwm.seq import STATE_COLS, PLAY_TYPE_VOCAB, RUN_GAP_VOCAB, LOC_VOCAB, PASS_LEN_VOCAB  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "mask", "label", "teams"]
XSIGN = None  # +1 / -1 per extra feature: -1 for home-away differences (negated on flip)
SI = {c: i for i, c in enumerate(STATE_COLS)}
MARGIN_BINS = np.arange(-40, 41, 1)            # 81 classes, clipped
YDS_EDGES = torch.tensor([-5, 0, 3, 6, 10, 20])  # 7 yard bins (yards/10 scale below)


XTAG = ""
CALL = False  # D79: call-conditioned heads (play call of play t, added after the causal encoder)


def load_seq(seasons, margins, xstate=False):
    parts = [np.load(f"{SEQ}/seq_{s}.npz") for s in seasons]
    keys = KEYS + (["act_cat"] if CALL else [])
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in keys}
    for k in keys:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    gid = np.concatenate([p["game_id"] for p in parts])
    d["season"] = torch.from_numpy(np.concatenate([p["season"] for p in parts]).astype(np.int64))
    d["margin"] = torch.tensor([margins.get(g, 0.0) for g in gid], dtype=torch.float32)
    if xstate:
        d["xstate"] = torch.from_numpy(np.concatenate([np.load(f"{SEQ}/xstate{XTAG}_{s}.npz")["xstate"] for s in seasons]))
    return d, gid, np.concatenate([p["play_id"] for p in parts])


def game_margins(seasons):
    df = F.load_pbp(seasons, columns=["game_id", "result"]).unique("game_id").drop_nulls()
    return dict(zip(df["game_id"].to_list(), df["result"].to_list()))


class V2(nn.Module):
    def __init__(self, n_players, n_teams, multitask, no_vegas=False, n_extra=0, arch="tf", window=0, width=256, layers=4, call=False,
                 flip_in=False):
        super().__init__()
        self.flip_in = flip_in  # D85: flip flag as a per-token INPUT, so home-field advantage can interact with clock/score
        n_extra = n_extra + (1 if flip_in else 0)
        # D70 size sweep: width x layers (heads fixed at 4)
        self.enc = PlayEncoder(n_players, n_teams, width, layers, 4, use_players=False, use_teams=False, dropout=0.3,
                               no_vegas=no_vegas, n_extra=n_extra, arch=arch, window=window)
        self.flip_emb = nn.Embedding(2, width)
        nn.init.normal_(self.flip_emb.weight, std=0.02)
        self.win = nn.Linear(width, 1)
        self.multitask = multitask
        if multitask:
            self.margin = nn.Linear(width, len(MARGIN_BINS))
            self.yds = nn.Linear(width, len(YDS_EDGES) + 1)
            self.evt = nn.Linear(width, 3)  # turnover, td, fg on the next play
        self.call = call
        if call:  # D79: q(h_t, a_t). The call enters AFTER the encoder, so h_t and the win head stay pre-snap
            self.a_type, self.a_gap = nn.Embedding(len(PLAY_TYPE_VOCAB), width), nn.Embedding(len(RUN_GAP_VOCAB), width)
            self.a_loc, self.a_len, self.a_sg = nn.Embedding(len(LOC_VOCAB), width), nn.Embedding(len(PASS_LEN_VOCAB), width), nn.Embedding(2, width)
            self.q = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
            self.q_win, self.q_evt, self.q_yds = nn.Linear(width, 1), nn.Linear(width, 3), nn.Linear(width, len(YDS_EDGES) + 1)

    def call_heads(self, h, a):
        e = (self.a_type(a[..., 0]) + self.a_gap(a[..., 1]) + self.a_loc(a[..., 2]) + self.a_len(a[..., 3])
             + self.a_sg(a[..., 4].clamp(0, 1)))
        g = self.q(h + e)
        return {"q_win": self.q_win(g).squeeze(-1), "q_evt": self.q_evt(g), "q_yds": self.q_yds(g)}

    def forward(self, b):
        if self.flip_in:
            T = b["mask"].shape[1]
            fl = b["flip"].float()[:, None, None].expand(-1, T, 1)
            b = {**b, "xstate": torch.cat([b["xstate"].float(), fl], -1) if "xstate" in b else fl}
            h = self.enc(b)
        else:
            h = self.enc(b) + self.flip_emb(b["flip"])[:, None]
        out = {"win": self.win(h).squeeze(-1)}
        if self.multitask:
            out.update(margin=self.margin(h), yds=self.yds(h), evt=self.evt(h))
        if self.call and "act_cat" in b:
            out["h"] = h
            out.update(self.call_heads(h, b["act_cat"]))
        return out


def flip(b, p):
    """Swap home/away perspective for a random subset of games (prob p)."""
    B = b["mask"].shape[0]
    f = (torch.rand(B, device=b["mask"].device) < p)
    b["flip"] = f.long()
    if not f.any():
        return b
    s = b["state"].clone()
    fi = f[:, None]
    s[..., SI["home_score_diff"]] = torch.where(fi, -s[..., SI["home_score_diff"]], s[..., SI["home_score_diff"]])
    s[..., SI["home_has_ball"]] = torch.where(fi, 1 - s[..., SI["home_has_ball"]], s[..., SI["home_has_ball"]])
    s[..., SI["home_yardline_100"]] = torch.where(fi, 1 - s[..., SI["home_yardline_100"]], s[..., SI["home_yardline_100"]])
    s[..., SI["spread_line"]] = torch.where(fi, -s[..., SI["spread_line"]], s[..., SI["spread_line"]])
    s[..., SI["home_receives_2h_kickoff"]] = torch.where(fi, 1 - s[..., SI["home_receives_2h_kickoff"]], s[..., SI["home_receives_2h_kickoff"]])
    h, a = s[..., SI["home_timeouts_remaining"]].clone(), s[..., SI["away_timeouts_remaining"]].clone()
    s[..., SI["home_timeouts_remaining"]] = torch.where(fi, a, h)
    s[..., SI["away_timeouts_remaining"]] = torch.where(fi, h, a)
    b["state"] = s
    if "xstate" in b and XSIGN is not None:  # home-away differences flip sign with the perspective
        sgn = torch.where(f[:, None, None], XSIGN.to(b["xstate"].device), torch.ones_like(XSIGN).to(b["xstate"].device))
        b["xstate"] = (b["xstate"].float() * sgn).to(b["xstate"].dtype)
    b["label"] = torch.where(f, 1 - b["label"], b["label"])
    b["margin"] = torch.where(f, -b["margin"], b["margin"])
    return b


def flip_all(b):
    """D80: the other orientation of every game in b (flag toggled), for consistency / test-time symmetrisation."""
    prev = b.get("flip", torch.zeros(b["mask"].shape[0], dtype=torch.long, device=b["mask"].device))
    c = flip(dict(b), 1.0)
    c["flip"] = 1 - prev
    return c


def no_vegas(d):
    d["state"][..., SI["spread_line"]] = 0
    d["state"][..., SI["total_line"]] = 0
    return d


def losses(model, b, multitask, cons=0.0, both=False):
    if cons > 0 or both:  # D80: both orientations every step (+ logit antisymmetry penalty if cons > 0)
        b2 = flip_all(b)
        o1, o2 = model(b), model(b2)
        m = b["mask"]
        pen = ((o1["win"] + o2["win"]) ** 2)[m].mean() if cons > 0 else 0.0
        return 0.5 * (losses_o(model, b, multitask, o1) + losses_o(model, b2, multitask, o2)) + cons * pen
    return losses_o(model, b, multitask, None)


def _wm(lt, sel, b):
    """D87: mean of per-token losses lt (already restricted to sel), weighted by each game's weight b["w"] if present."""
    if lt.dim() > 1:
        lt = lt.mean(-1)
    if "w" not in b:
        return lt.mean()
    ww = b["w"][:, None].expand_as(sel)[sel]
    return (lt * ww).sum() / ww.sum().clamp_min(1e-8)


def losses_o(model, b, multitask, o):
    o = model(b) if o is None else o
    m = b["mask"]
    y = b["label"][:, None].expand_as(m).float()
    bce = lambda z, t: nn.functional.binary_cross_entropy_with_logits(z, t, reduction="none")
    ce = lambda z, t: nn.functional.cross_entropy(z, t, reduction="none")
    L = _wm(bce(o["win"][m], y[m]), m, b)
    if multitask:
        mb = torch.bucketize(b["margin"].clamp(-40, 40), torch.tensor(MARGIN_BINS, device=m.device, dtype=torch.float32))
        mb = mb.clamp(0, len(MARGIN_BINS) - 1)[:, None].expand_as(m)
        L = L + 0.5 * _wm(ce(o["margin"][m], mb[m]), m, b)
        nxt = torch.zeros_like(b["prev_num"])
        nxt[:, :-1] = b["prev_num"][:, 1:]
        valid = m.clone()
        valid[:, -1] = False
        valid[:, :-1] &= m[:, 1:]
        yb = torch.bucketize(nxt[..., 0] * 10, YDS_EDGES.to(m.device).float())
        L = L + 0.25 * (_wm(ce(o["yds"][valid], yb[valid]), valid, b) + _wm(bce(o["evt"][valid], nxt[..., 1:4][valid]), valid, b))
        if "q_win" in o:  # D79 call-conditioned heads: final win, and play t's own outcome
            L = L + 0.5 * _wm(bce(o["q_win"][m], y[m]), m, b)
            L = L + 0.5 * (_wm(ce(o["q_yds"][valid], yb[valid]), valid, b) + _wm(bce(o["q_evt"][valid], nxt[..., 1:4][valid]), valid, b))
    return L


@torch.no_grad()
def predict(model, d, bs=256, tta=False):
    """tta (D80): p_sym = (p(x) + 1 - p(flip x)) / 2, exactly flip-consistent."""
    model.eval()
    out = []
    for i in range(0, len(d["mask"]), bs):
        b = {k: v[i:i + bs].to(dev) for k, v in d.items()}
        b["flip"] = torch.zeros(len(b["mask"]), dtype=torch.long, device=dev)
        p = torch.sigmoid(model(b)["win"]).float()
        if tta:
            p = 0.5 * (p + 1 - torch.sigmoid(model(flip_all(b))["win"]).float())
        out.append(p.cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="300 games, 1 epoch, smoke_ tag; never a result")
    ap.add_argument("--max_epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--cosine", action="store_true", help="D65: cosine LR decay over max_epochs (stabilises noisy val)")
    ap.add_argument("--tag_suffix", default="")
    ap.add_argument("--arch", default="tf", choices=["tf", "window", "gru"], help="D67 history ablation")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--width", type=int, default=256, help="D70 size sweep")
    ap.add_argument("--layers", type=int, default=4, help="D70 size sweep")
    ap.add_argument("--multitask", action="store_true")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--no_vegas", action="store_true")
    ap.add_argument("--init_jepa", default="", help="JEPA tag to initialise the encoder from")
    ap.add_argument("--state", action="store_true", help="D59: per-play clock + Elo/team/QB diffs")
    ap.add_argument("--val_only", action="store_true", help="D59 ladder: no test evaluation here")
    ap.add_argument("--state_set", default="all", choices=["all", "clock"], help="rung 2 = clock, rung 3 = all")
    ap.add_argument("--xstate_tag", default="", help="D62 carryover variant file suffix (e.g. _resetteam)")
    ap.add_argument("--cons", type=float, default=0.0, help="D80: flip-consistency penalty weight (both orientations each step)")
    ap.add_argument("--swa", type=float, default=0.0, help="D92: no early stopping; average weights over this final fraction of max_epochs")
    ap.add_argument("--train_window", type=int, default=0, help="D87: train only on the last N seasons before the validation season")
    ap.add_argument("--recency_hl", type=float, default=0.0, help="D87: game weight 0.5**(age/H), age = seasons before the validation season")
    ap.add_argument("--era", action="store_true", help="D87: rule-regime indicators as extra per-play inputs (needs --state)")
    ap.add_argument("--flip_in", action="store_true", help="D85: flip flag fed into the encoder (context-dependent HFA)")
    ap.add_argument("--both_views", action="store_true", help="D80 control: both orientations every step, no penalty")
    ap.add_argument("--save_pred", default="", help="D86 final build: comma-separated seasons whose predictions are written (no scoring) to results/eval/testpred_{tag}.parquet")
    ap.add_argument("--call_head", action="store_true", help="D79: call-conditioned heads for counterfactuals (needs --multitask)")
    args = ap.parse_args(shlex.split(os.environ.get("SUP_ARGS", "")))
    tag = (f"v2_s{args.seed}{'_mt' if args.multitask else ''}{'_flip' if args.flip else ''}"
           f"{'_novegas' if args.no_vegas else ''}{'_init' if args.init_jepa else ''}"
           f"{('_state' if args.state_set == 'all' else '_clock') if args.state else ''}{args.xstate_tag}{'' if args.arch == 'tf' else ('_gru' if args.arch == 'gru' else f'_win{args.window}')}{'' if (args.width, args.layers) == (256, 4) else f'_w{args.width}l{args.layers}'}{args.tag_suffix}{'_call' if args.call_head else ''}{f'_cons{args.cons:g}' if args.cons else ''}{'_both' if args.both_views and not args.cons else ''}{'_fin' if args.flip_in else ''}{f'_tw{args.train_window}' if args.train_window else ''}{f'_hl{args.recency_hl:g}' if args.recency_hl else ''}{'_era' if args.era else ''}{f'_swa{args.max_epochs}' if args.swa else ''}{F.CV_SUFFIX}")
    if args.smoke:
        tag, args.max_epochs = "smoke_" + tag, 1
    torch.manual_seed(args.seed)
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    margins = game_margins(list(range(1999, 2026)))
    global XSIGN, XTAG, CALL
    XTAG = args.xstate_tag
    CALL = args.call_head
    assert not CALL or args.multitask
    n_extra = 0
    if args.state:
        meta = json.load(open(f"{SEQ}/xstate{XTAG}_meta.json"))
        feats = meta["features"]
        keep = [i for i, c in enumerate(feats) if args.state_set == "all" or c.startswith("clock")]
        n_extra = len(keep)
        XSIGN = torch.tensor([-1.0 if (feats[i] == "elo_diff" or feats[i].startswith("d_")) else 1.0 for i in keep])
    (tr, _, _), (va, gva, pva) = load_seq(F.SPLITS["train"], margins, args.state), load_seq(F.SPLITS["val"], margins, args.state)
    te, gte, pte = load_seq(F.SPLITS["test"], margins, args.state)
    # D91: the season after the validation season (only when it is still a validation-era season, <= 2023; never the test
    # seasons). The checkpoint is chosen on the validation season, so this score is free of early-stopping optimism.
    _ny = F.SPLITS["val"][0] + 1
    nx = load_seq([_ny], margins, args.state)[0] if (os.environ.get("VAL_SEASON") and _ny <= 2023) else None
    _nx = [nx] if nx is not None else []
    if args.state:
        for d_ in (tr, va, te, *_nx):
            d_["xstate"] = d_["xstate"][..., keep]
    vs = F.SPLITS["val"][0]
    if args.train_window:  # D87: recency window
        sel = tr["season"] >= vs - args.train_window
        tr = {k: v[sel] for k, v in tr.items()}
        print("TRAIN_WINDOW", args.train_window, "games", int(sel.sum()), flush=True)
    if args.recency_hl:  # D87: recency weights (training loss only; validation is unweighted)
        tr["w"] = (0.5 ** ((vs - 1 - tr["season"]).float() / args.recency_hl)).float()
        print("RECENCY_HL", args.recency_hl, "mean weight", float(tr["w"].mean()), flush=True)
    if args.era:  # D87: rule regimes (symmetric under the flip)
        assert args.state
        cuts = [2011, 2015, 2017, 2018, 2024]  # kickoff to the 35; PAT from the 15; 10-min OT; kickoff/touchback changes; dynamic kickoff
        cuts = [c for c in cuts if c < vs]  # a regime that starts after the training seasons has no trained weight: never feed it (the 2024 flag on the test seasons)
        for d_ in (tr, va, te, *_nx):
            e = torch.stack([(d_["season"] >= c).float() for c in cuts], -1)[:, None, :].expand(-1, d_["mask"].shape[1], -1)
            d_["xstate"] = torch.cat([d_["xstate"].float(), e], -1)
        n_extra += len(cuts)
        XSIGN = torch.cat([XSIGN, torch.ones(len(cuts))])
    if args.smoke:
        tr, va, te = ({k: v[:n] for k, v in d.items()} for d, n in ((tr, 300), (va, 60), (te, 60)))
        gte, pte = gte[:60], pte[:60]
        gva, pva = gva[:60], pva[:60]
    if args.no_vegas:
        tr, va, te = no_vegas(tr), no_vegas(va), no_vegas(te)
        _nx = [no_vegas(d_) for d_ in _nx]
    model = V2(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, args.multitask, args.no_vegas, n_extra, args.arch, args.window, args.width, args.layers, args.call_head, args.flip_in).to(dev)
    n_used = sum(p.numel() for n_, p in model.named_parameters() if "e_player" not in n_ and "e_team" not in n_)
    print("PARAMS used", n_used, "(excl. unused player/team tables)", flush=True)
    if args.init_jepa:
        sd = torch.load(f"{ROOT}/results/jepa/{args.init_jepa}.pt", map_location=dev)
        enc = {k[4:]: v for k, v in sd.items() if k.startswith("enc.")}
        missing = model.enc.load_state_dict(enc, strict=False)
        print("init from", args.init_jepa, "missing", len(missing.missing_keys), flush=True)
    trg = {k: v.to(dev) for k, v in tr.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4 if not args.init_jepa else 1e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epochs) if args.cosine else None
    best, best_state, bad, log, t0 = 1e9, None, 0, [], time.time()
    swa_state, swa_n = None, 0
    for ep in range(args.max_epochs):
        model.train()
        perm = torch.randperm(len(trg["mask"]), device=dev)
        for i in range(0, len(perm), 64):
            b = {k: v[perm[i:i + 64]] for k, v in trg.items()}
            b = flip(b, 0.5 if args.flip else 0.0)
            loss = losses(model, b, args.multitask, args.cons, args.both_views)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if sched:
            sched.step()
        pv = predict(model, va)
        m = va["mask"]
        vll = M.log_loss(va["label"][:, None].expand_as(m)[m].float().numpy(), pv[m].numpy())
        log.append({"epoch": ep + 1, "val_ll": vll, "t": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if args.swa:  # D92: no checkpoint selection. Train the full budget; average weights over the final fraction of epochs
            if ep >= int(round(args.max_epochs * (1 - args.swa))):
                sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if swa_state is None:
                    swa_state = sd
                else:
                    for k, v in sd.items():
                        if v.is_floating_point():
                            swa_state[k] += (v - swa_state[k]) / (swa_n + 1)
                swa_n += 1
            continue
        if vll < best - 1e-5:
            best, bad = vll, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    if args.swa:
        best_state = swa_state
        model.load_state_dict(best_state)
        m_ = va["mask"]
        best = M.log_loss(va["label"][:, None].expand_as(m_)[m_].float().numpy(), predict(model, va)[m_].numpy())  # scored once, nothing chosen on it
        print("SWA", tag, "epochs averaged", swa_n, "val", round(best, 4), flush=True)
    model.load_state_dict(best_state)
    torch.save(best_state, f"{ROOT}/results/jepa/{tag}.pt")
    extra = {}
    if args.flip:  # D80: flip consistency of the selected checkpoint, and test-time symmetrisation (same val plays)
        m = va["mask"]
        yv = va["label"][:, None].expand_as(m)[m].float().numpy()
        p0 = predict(model, va)[m].numpy()
        pt = predict(model, va, tta=True)[m].numpy()
        pf = 2 * pt - p0  # = 1 - p(flip x)
        extra = {"val_ll_tta": M.log_loss(yv, pt), "flip_gap_mean_abs": float(np.abs(p0 - pf).mean()),
                 "flip_gap_p95": float(np.percentile(np.abs(p0 - pf), 95)),
                 "val_ll_flipview": M.log_loss(yv, np.clip(pf, 1e-6, 1 - 1e-6))}
        print("FLIPCHK", tag, json.dumps(extra), flush=True)
    if _nx:  # D91: next-season score of the selected checkpoint
        try:
            d_ = _nx[0]
            mn = d_["mask"]
            yn = d_["label"][:, None].expand_as(mn)[mn].float().numpy()
            extra["next_season"] = _ny
            extra["next_ll"] = M.log_loss(yn, predict(model, d_)[mn].numpy())
            if args.flip:
                extra["next_ll_tta"] = M.log_loss(yn, predict(model, d_, tta=True)[mn].numpy())
            print("NEXT", tag, json.dumps({k: v for k, v in extra.items() if k.startswith("next")}), flush=True)
        except Exception as e:  # never lose the run's result to an extra
            print("NEXT_FAILED", repr(e)[:200], flush=True)
    if args.save_pred:  # D86: predictions only, for the frozen final recipe. Nothing is scored here.
        frames = []
        for ys in args.save_pred.split(","):
            d_, g_, pid_ = load_seq([int(ys)], game_margins([int(ys)]), args.state)
            if args.state:
                d_["xstate"] = d_["xstate"][..., keep]
            if args.era:
                e = torch.stack([(d_["season"] >= c).float() for c in cuts], -1)[:, None, :].expand(-1, d_["mask"].shape[1], -1)
                d_["xstate"] = torch.cat([d_["xstate"].float(), e], -1)
            if args.no_vegas:
                d_ = no_vegas(d_)
            mk_ = d_["mask"].numpy()
            fr = {"game_id": np.repeat(g_[:, None], mk_.shape[1], 1)[mk_], "play_id": pid_[mk_].astype(np.int64), "p": predict(model, d_).numpy()[mk_]}
            if args.flip:
                fr["p_tta"] = predict(model, d_, tta=True).numpy()[mk_]
            frames.append(pl.DataFrame(fr))
        os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
        pl.concat(frames).write_parquet(f"{ROOT}/results/eval/testpred_{tag}.parquet")
        print("SAVE_PRED", tag, args.save_pred, sum(f.height for f in frames), "plays", flush=True)
    if args.val_only:  # D59: rungs are chosen on val; test is scored once at the end (eval_ladder)
        os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
        try:
            # D86: save the selected checkpoint's validation predictions (for ensembles / stacking, fit leave-one-fold-out)
            mv = va["mask"].numpy()
            vp = {"game_id": np.repeat(gva[:, None], mv.shape[1], 1)[mv], "play_id": pva[mv].astype(np.int64),
                  "label": va["label"][:, None].expand_as(va["mask"]).numpy()[mv], "p": predict(model, va).numpy()[mv],
                  # game phase for stacking / leverage (token-scale values, identical across runs)
                  "secs": va["state"][..., SI["game_seconds_remaining"]].numpy()[mv], "sdiff": va["state"][..., SI["home_score_diff"]].numpy()[mv],
                  "qtr": va["state"][..., SI["qtr"]].numpy()[mv]}
            if args.flip:
                vp["p_tta"] = predict(model, va, tta=True).numpy()[mv]
            pl.DataFrame(vp).write_parquet(f"{ROOT}/results/eval/valpred_{tag}.parquet")
        except Exception as e:
            print("VALPRED_FAILED", repr(e)[:200], flush=True)
        json.dump({"tag": tag, "args": vars(args), "train_log": log, "best_val_ll": best, **extra},
                  open(f"{ROOT}/results/eval/ladder_{tag}.json", "w"), indent=1)
        print("V2", tag, "val", round(best, 4), "(val only)", flush=True)
        return
    # ---- single test evaluation, identical plays, vs features MLP (same Vegas setting)
    cols = F.FEATURES_NOVEGAS if args.no_vegas else F.FEATURES  # D58 comparator: no-market MLP incl. clock
    st = {k: F.load_states(F.SPLITS[k]).with_columns(pl.col("play_id").cast(pl.Int64)) for k in ("train", "val", "test")}
    p = predict(model, te)
    mk = te["mask"].numpy()
    ids = pl.DataFrame({"game_id": np.repeat(gte[:, None], mk.shape[1], 1)[mk],
                        "play_id": pte[mk].astype(np.int64), "p_v2": p.numpy()[mk]})
    j = st["test"].join(ids, on=["game_id", "play_id"], how="inner")
    from mlp_probe import train_mlp
    rng = np.random.default_rng(0)
    sub = rng.choice(st["train"].height, min(1_000_000, st["train"].height), replace=False)
    X = {k: st[k].select(cols).to_numpy().astype(np.float64) for k in st}
    y = {k: st[k]["label"].to_numpy() for k in st}
    pf, vf, _ = train_mlp(X["train"][sub], y["train"][sub], X["val"], y["val"], hidden=256, drop=0.1, wd=1e-4)
    preds = {"mlp_features": pf(j.select(cols).to_numpy().astype(np.float64)), "transformer_v2": j["p_v2"].to_numpy()}
    res = M.evaluate(j["label"].to_numpy(), preds, j["game_id"].to_numpy(), qtr=j["qtr"].to_numpy(), n_boot=500)
    out = {"tag": tag, "args": vars(args), "train_log": log, "best_val_ll": best, "features_mlp_val_ll": vf, "test": res}
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    json.dump(out, open(f"{ROOT}/results/eval/{tag}.json", "w"), indent=1)
    print("V2", tag, "val", round(best, 4), "test", {k: round(v["log_loss"], 4) for k, v in res["models"].items()},
          res["log_loss_diff_ci95"], flush=True)


if __name__ == "__main__":
    main()
