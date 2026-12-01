"""Action-conditioned counterfactuals from a trained JEPA (--action) checkpoint.

For a pre-snap state z_t, the predictor gives E[z_{t+k} | z_t, action] for any
action (play type, run gap, pass depth/location, shotgun, ball carrier / target /
passer). A linear WP probe (fit on train tokens, weight decay chosen on val) maps
latents to home win probability. Counterfactual effect = probe(pred(z_t, a_cf)) −
probe(pred(z_t, a_actual)), at horizons k=1 and k=2 plays.

Caveats (stated with results): (1) model counterfactuals, not causal estimates: play
calls are confounded with unobserved defensive alignment; (2) the predictor outputs
the EXPECTED latent, so WP(E[z]) is not E[WP(z)] for outcome-bimodal plays;
(3) a play inside the training seasons is a case study, not a held-out test.

Validation first (VALIDATE): on val-season plays, compare
  (a) prediction error with the TRUE action vs a SHUFFLED action (must be lower), and
  (b) the probe WP of the predicted next latent vs the probe WP of the actual next
      latent (correlation, and calibration against the game outcome).

    colab exec -s gpu -f scripts/counterfactual.py --env CKPT=sigreg_s0_act_lam1.0 --env MODE=lynch
"""

import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import model as Mdl  # noqa: E402
from nflwm import seq as S  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
CKPT = os.environ["CKPT"]
MODE = os.environ.get("MODE", "validate")
dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "act_cat", "act_players", "mask",
        "label", "teams"]
K1, K2 = Mdl.HORIZONS.index(1), Mdl.HORIZONS.index(2)
CFG = json.load(open(f"{ROOT}/results/jepa/{CKPT}.json"))["args"]
XT = CFG.get("xstate_tag", "") if CFG.get("state") else None   # D79: current team/QB state inputs
NOPLAY = CFG.get("no_players", False)                           # D79: no identity in the call either


def load_seq(seasons):
    parts = [np.load(f"{SEQ}/seq_{s}.npz") for s in seasons]
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in KEYS}
    for k in KEYS:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    if XT is not None:
        d["xstate"] = torch.from_numpy(np.concatenate([np.load(f"{SEQ}/xstate{XT}_{s}.npz")["xstate"] for s in seasons]).astype(np.float32))
    if NOPLAY:
        d["act_players"] = torch.zeros_like(d["act_players"])
    return d, np.concatenate([p["game_id"] for p in parts]), np.concatenate([p["play_id"] for p in parts])


def load_model():
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    cfg = CFG
    n_extra = len(json.load(open(f"{SEQ}/xstate{XT}_meta.json"))["features"]) if XT is not None else 0
    assert cfg["action"], "counterfactuals need an --action checkpoint"
    m = Mdl.JEPA(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, reg=cfg["reg"], d=cfg["d"],
                 layers=cfg["layers"], action=True, use_players=not cfg["no_players"],
                 use_teams=not cfg.get("no_teams", False), mdn=cfg.get("mdn", 0), no_vegas=cfg.get("no_vegas", False), n_extra=n_extra).to(dev)
    m.load_state_dict(torch.load(f"{ROOT}/results/jepa/{CKPT}.pt", map_location=dev))
    return m.eval(), vocab


@torch.no_grad()
def embed(model, d, bs=256):
    return torch.cat([model.enc({k: v[i:i + bs].to(dev) for k, v in d.items()}).float().cpu()
                      for i in range(0, len(d["mask"]), bs)])


def fit_probe(model):
    """Logistic WP probe on train tokens (300k sample), wd chosen on val."""
    rng = np.random.default_rng(0)
    tr, _, _ = load_seq(F.SPLITS["train"])
    va, _, _ = load_seq(F.SPLITS["val"])
    ztr, zva = embed(model, tr), embed(model, va)
    mtr, mva = tr["mask"], va["mask"]
    xtr = ztr[mtr]
    ytr = tr["label"][:, None].expand_as(mtr)[mtr].float()
    sel = torch.from_numpy(rng.choice(len(xtr), min(300000, len(xtr)), replace=False))
    xtr, ytr = xtr[sel], ytr[sel]
    xva, yva = zva[mva], va["label"][:, None].expand_as(mva)[mva].float()
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    a, b = ((xtr - mu) / sd).to(dev), ((xva - mu) / sd).to(dev)
    ytr, yva = ytr.to(dev), yva.to(dev)
    best = None
    for wd in [0.0, 1e-6, 1e-5, 1e-4, 1e-3]:  # extended after A2: val picks kept hitting 1e-5 edge
        w = torch.zeros(a.shape[1], device=dev, requires_grad=True)
        c = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, c], lr=1, max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(a @ w + c, ytr) + wd * (w ** 2).sum()
            l.backward()
            return l
        opt.step(closure)
        p = torch.sigmoid(b @ w + c).clamp(1e-6, 1 - 1e-6)
        ll = float(-(yva * p.log() + (1 - yva) * (1 - p).log()).mean())
        if best is None or ll < best[0]:
            best = (ll, wd, w.detach(), c.detach())
    ll, wd, w, c = best
    mu, sd = mu.to(dev), sd.to(dev)
    return (lambda z: torch.sigmoid(((z - mu) / sd) @ w + c)), {"probe_val_ll": ll, "wd": wd}


@torch.no_grad()
def predict(model, z, k_idx, act_cat, act_players):
    """Expected next latent (mixture mean for the stochastic predictor)."""
    k = torch.full(z.shape[:-1], k_idx, device=dev, dtype=torch.long)
    if model.mdn:
        return model.pred.mean(z, k, act_cat, act_players)
    return model.pred(z, k, act_cat, act_players)


@torch.no_grad()
def wp_dist(model, wp, z, k_idx, c, p, n=64):
    """S2: WP of each sampled next latent (E[WP], not WP(E[z])). Deterministic models
    return a single value."""
    k = torch.full(z.shape[:-1], k_idx, device=dev, dtype=torch.long)
    if model.mdn:
        s = model.pred.sample(z, k, c, p, n=n)       # n x ... x D
        return wp(s.reshape(-1, s.shape[-1])).reshape(s.shape[:-1])
    return wp(model.pred(z, k, c, p).reshape(-1, z.shape[-1])).reshape(1, *z.shape[:-1])


def validate(model, wp):
    va, gid, pid = load_seq(F.SPLITS["val"])
    z = embed(model, va).to(dev)
    m = va["mask"].to(dev)
    nxt = m.clone()
    nxt[:, -1] = False
    nxt[:, :-1] &= m[:, 1:]                        # token t has a successor
    ac, ap = va["act_cat"].to(dev), va["act_players"].to(dev)
    zhat = predict(model, z, K1, ac, ap)
    perm = torch.randperm(len(ac), device=dev)     # shuffle actions across games
    zhat_sh = predict(model, z, K1, ac[perm], ap[perm])
    ztrue = torch.zeros_like(z)
    ztrue[:, :-1] = z[:, 1:]
    err = ((zhat - ztrue) ** 2).mean(-1)[nxt]
    err_sh = ((zhat_sh - ztrue) ** 2).mean(-1)[nxt]
    p_pred, p_true = wp(zhat[nxt]).cpu().numpy(), wp(ztrue[nxt]).cpu().numpy()
    y = va["label"].to(dev)[:, None].expand_as(m)[nxt].float().cpu().numpy()
    ll = lambda p: float(-np.mean(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))))
    return {"pred_mse_true_action": float(err.mean()), "pred_mse_shuffled_action": float(err_sh.mean()),
            "action_mse_reduction_pct": float(100 * (1 - err.mean() / err_sh.mean())),
            "corr_wp_pred_vs_actual_next": float(np.corrcoef(p_pred, p_true)[0, 1]),
            "logloss_wp_of_predicted_next": ll(p_pred), "logloss_wp_of_actual_next": ll(p_true),
            "n_tokens": int(nxt.sum())}


def act(type_, gap="<none>", loc="<none>", length="<none>", shotgun=0, carrier=0, target=0, passer=0):
    v = lambda vocab, x: vocab.index(x)
    if NOPLAY:
        carrier = target = passer = 0
    cat = torch.tensor([[v(S.PLAY_TYPE_VOCAB, type_), v(S.RUN_GAP_VOCAB, gap), v(S.LOC_VOCAB, loc),
                         v(S.PASS_LEN_VOCAB, length), shotgun]], device=dev)
    return cat, torch.tensor([[carrier, target, passer]], device=dev)


CALLS_NOID_SPEC = {  # shared with scripts/cf_sup.py
    "run up the middle (guard), under center": dict(type_="run", gap="guard", loc="middle", shotgun=0),
    "run up the middle (guard), shotgun": dict(type_="run", gap="guard", loc="middle", shotgun=1),
    "run off right tackle, under center": dict(type_="run", gap="tackle", loc="right", shotgun=0),
    "pass deep (shotgun)": dict(type_="pass", loc="middle", length="deep", shotgun=1),
}
CALLS_NOID = {}


def lynch(model, wp, vocab):
    season = 2014
    pbp = F.load_pbp([season], columns=["game_id", "play_id", "desc", "rusher_player_name",
                                         "rusher_player_id", "passer_player_id",
                                         "receiver_player_id", "posteam", "qtr",
                                         "game_seconds_remaining", "yardline_100", "down"])
    gid = "2014_21_NE_SEA"
    g = pbp.filter(pl.col("game_id") == gid)
    play = g.filter((pl.col("posteam") == "SEA") & (pl.col("qtr") == 4)
                    & (pl.col("yardline_100") <= 2) & (pl.col("down") == 2)).tail(1)
    lynch_id = (pbp.filter((pl.col("rusher_player_name") == "M.Lynch") & pl.col("game_id").str.contains("SEA"))
                ["rusher_player_id"].mode()[0])
    pv = vocab["players"]
    pidx = lambda x: pv.get(x, 1) if x else 0
    d, gids, pids = load_seq([season])
    gi = int(np.where(gids == gid)[0][0])
    ti = int(np.where(pids[gi] == play["play_id"][0])[0][0])
    z = embed(model, {k: v[gi:gi + 1] for k, v in d.items()}).to(dev)[:, ti]
    p0 = float(wp(z)[0])  # home = SEA (game_id ..._NE_SEA: away NE, home SEA)
    actual = act("pass", loc="right", length="short", shotgun=1,  # play was "short right"
                 target=pidx(play["receiver_player_id"][0]), passer=pidx(play["passer_player_id"][0]))
    cfs = {
        "actual: Wilson short pass right (shotgun)": actual,
        "short pass middle (shotgun)": act("pass", loc="middle", length="short", shotgun=1, target=1, passer=1),
        "Lynch run, middle (guard), shotgun": act("run", gap="guard", loc="middle", shotgun=1, carrier=pidx(lynch_id)),
        "Lynch run, middle (guard), under center": act("run", gap="guard", loc="middle", shotgun=0, carrier=pidx(lynch_id)),
        "Lynch run, off tackle right": act("run", gap="tackle", loc="right", shotgun=0, carrier=pidx(lynch_id)),
        "generic run, middle (unknown back)": act("run", gap="guard", loc="middle", shotgun=0, carrier=1),
        "QB sneak-style run (Wilson)": act("run", gap="middle", loc="middle", shotgun=0, carrier=pidx(play["passer_player_id"][0])),
    }
    if NOPLAY:  # D79: identity-free models cannot know who carries the ball
        cfs = {k: v for k, v in cfs.items() if k.startswith(("actual", "short pass"))}
        cfs.update(CALLS_NOID)
    out = {"play": play["desc"][0], "lynch_id": lynch_id, "lynch_in_vocab": lynch_id in pv,
           "pre_snap_wp_SEA": p0, "counterfactuals": {}}
    for name, (c, p) in cfs.items():
        r = {}
        for kname, kidx in (("k1", K1), ("k2", K2)):
            ws = wp_dist(model, wp, z[None], kidx, c[None], p[None]).flatten().cpu().numpy()
            r[f"wp_{kname}"] = float(ws.mean())
            r[f"wp_{kname}_p05_p95"] = [float(np.percentile(ws, 5)), float(np.percentile(ws, 95))]
        out["counterfactuals"][name] = r
    base = out["counterfactuals"]["actual: Wilson short pass right (shotgun)"]
    for r in out["counterfactuals"].values():
        r["delta_vs_actual_k1"] = r["wp_k1"] - base["wp_k1"]
        r["delta_vs_actual_k2"] = r["wp_k2"] - base["wp_k2"]
    return out


def goal_line(model, wp, vocab, seasons=(2024, 2025), n=64):
    """S2 aggregate: across all goal-to-go plays with <= 2 yards to go (downs 1-3, run or
    pass) in the test seasons, the model's E[WP] after a generic run vs a generic pass,
    from the possession team's perspective. Game-bootstrap CI over plays."""
    rows = []
    d, gids, pids = load_seq(list(seasons))
    pbp = F.load_pbp(list(seasons), columns=["game_id", "play_id", "goal_to_go", "ydstogo", "down",
                                             "play_type", "posteam", "home_team"])
    pbp = pbp.filter((pl.col("goal_to_go") == 1) & (pl.col("ydstogo") <= 2) & pl.col("down").is_in([1, 2, 3])
                     & pl.col("play_type").is_in(["run", "pass"]))
    key = {(g, int(p)): (pt == ht) for g, p, pt, ht in pbp.select(["game_id", "play_id", "posteam", "home_team"]).iter_rows()}
    run_c, run_p = act("run", gap="guard", loc="middle", shotgun=0, carrier=1)
    pas_c, pas_p = act("pass", loc="middle", length="short", shotgun=1, target=1, passer=1)
    for gi in range(len(gids)):
        hits = [(ti, key[(gids[gi], int(pids[gi][ti]))]) for ti in range(d["mask"].shape[1])
                if d["mask"][gi, ti] and (gids[gi], int(pids[gi][ti])) in key]
        if not hits:
            continue
        z = embed(model, {k: v[gi:gi + 1] for k, v in d.items()}).to(dev)[0]
        for ti, home_off in hits:
            zz = z[ti:ti + 1][None]
            wr = wp_dist(model, wp, zz, K1, run_c[None], run_p[None], n).mean().item()
            wpass = wp_dist(model, wp, zz, K1, pas_c[None], pas_p[None], n).mean().item()
            dlt = (wr - wpass) * (1 if home_off else -1)   # offense perspective
            rows.append((gids[gi], dlt, int(pids[gi][ti])))
    g = np.array([r[0] for r in rows]); x = np.array([r[1] for r in rows])
    os.makedirs(f"{ROOT}/results/analysis", exist_ok=True)  # D79 amendment: per-snap rows for stratification
    pl.DataFrame({"game_id": g, "play_id": [r[2] for r in rows], "dwp": x}).write_parquet(f"{ROOT}/results/analysis/cf_snaps_{CKPT}.parquet")
    ug = np.unique(g); rng = np.random.default_rng(0)
    bs = []
    for _ in range(1000):
        pick = rng.choice(ug, len(ug))
        bs.append(np.concatenate([x[g == u] for u in pick]).mean())
    return {"n_plays": int(len(x)), "n_games": int(len(ug)), "mean_dWP_run_minus_pass": float(x.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "share_run_better": float((x > 0).mean())}


def main():
    CALLS_NOID.update({k: act(**v) for k, v in CALLS_NOID_SPEC.items()})
    model, vocab = load_model()
    wp, pinfo = fit_probe(model)
    report = {"ckpt": CKPT, "probe": pinfo, "validation": validate(model, wp)}
    print("VALIDATION", json.dumps(report["validation"]), flush=True)
    if MODE in ("goal_line", "all"):
        report["goal_line"] = goal_line(model, wp, vocab)
        print("GOAL_LINE", json.dumps(report["goal_line"]), flush=True)
    if MODE in ("lynch", "all"):
        report["lynch"] = lynch(model, wp, vocab)
        print("LYNCH", json.dumps(report["lynch"], indent=1), flush=True)
    os.makedirs(f"{ROOT}/results/analysis", exist_ok=True)
    json.dump(report, open(f"{ROOT}/results/analysis/cf_{CKPT}_{MODE}.json", "w"), indent=1)
    print("CF_DONE")


if __name__ == "__main__":
    main()
