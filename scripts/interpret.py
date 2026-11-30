"""Interpretability: does the JEPA understand football? (D50, exploratory, 2023 data)

For each encoder (trained JEPA(s) + the untrained control):
 1. FIELD VALUE: take real 1st-and-10 snaps (Q1-Q3, |score diff| <= 7), move the ball to
    each yard line 1..99 *in the current token only*, read WP via a linear probe fit on
    train tokens. Compare with the empirical home-win rate by yard line (raw outcomes).
 2. DRIVE OUTCOME: linear 3-way probe z -> drive result (TD / FG / no score), fit on
    train tokens. Heatmap over yard line (10-yd bins) x down for P(TD) and P(score),
    vs empirical frequencies on 2023 (from fixed_drive_result; label only, never input).
 3. PLAY-CALL ANTICIPATION: probe z_t -> play t is a pass (the call is NOT in token t).
    Down x distance heatmap vs actual pass rates; control probe on the raw state.
 4. LATENT GEOMETRY: |corr| of the top-8 PCs of z with football variables.

Probes are fit on 2016-2022 tokens and read on 2023. Every heatmap is reported with
the untrained-encoder control.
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
from nflwm.seq import STATE_COLS, STATE_SCALE  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
CKPTS = [c for c in os.environ.get("CKPTS", "").split(",") if c]
dev = "cuda" if torch.cuda.is_available() else "cpu"
KEYS = ["state", "prev_cat", "prev_num", "prev_players", "act_cat", "act_players", "mask", "label", "teams"]
SI = {c: i for i, c in enumerate(STATE_COLS)}
PROBE_SEASONS = list(range(2016, 2023))


def load(seasons):
    parts = [np.load(f"{SEQ}/seq_{s}.npz") for s in seasons]
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in KEYS}
    for k in KEYS:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    return d, np.concatenate([p["game_id"] for p in parts]), np.concatenate([p["play_id"] for p in parts])


@torch.no_grad()
def embed(model, d, bs=128):
    return torch.cat([model.enc({k: v[i:i + bs].to(dev) for k, v in d.items()}).float().cpu()
                      for i in range(0, len(d["mask"]), bs)])


def fit_softmax(X, y, n_cls, wd=1e-4, steps=300):
    X = torch.as_tensor(X, dtype=torch.float32, device=dev)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    y = torch.as_tensor(np.asarray(y), device=dev).long()  # labels may arrive as int8 (Char)
    W = torch.zeros(X.shape[1], n_cls, device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = torch.nn.functional.cross_entropy(Xs @ W + b, y) + wd * (W ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    W, b = W.detach(), b.detach()
    return lambda Z: torch.softmax(((torch.as_tensor(Z, dtype=torch.float32, device=dev) - mu) / sd) @ W + b, -1).cpu().numpy()


def labels_for(seasons, gid, pid, mask):
    """Per-token drive result (0 none, 1 FG, 2 TD for the offense) and is-pass for play t."""
    pbp = F.load_pbp(seasons, columns=["game_id", "play_id", "fixed_drive_result", "play_type"])
    pbp = pbp.with_columns(pl.col("play_id").cast(pl.Int64),
                           drive=pl.when(pl.col("fixed_drive_result") == "Touchdown").then(2)
                           .when(pl.col("fixed_drive_result") == "Field goal").then(1).otherwise(0),
                           is_pass=(pl.col("play_type") == "pass").cast(pl.Int8))
    ids = pl.DataFrame({"game_id": np.repeat(gid[:, None], mask.shape[1], 1)[mask], "play_id": pid[mask].astype(np.int64)})
    j = ids.join(pbp.select("game_id", "play_id", "drive", "is_pass", "play_type"), on=["game_id", "play_id"], how="left")
    return j["drive"].fill_null(0).to_numpy(), j["is_pass"].fill_null(0).to_numpy(), j["play_type"].to_list()


def main():
    tr, gtr, ptr = load(PROBE_SEASONS)
    va, gva, pva = load([2023])
    mtr, mva = tr["mask"].numpy(), va["mask"].numpy()
    dtr, ptr_pass, typ_tr = labels_for(PROBE_SEASONS, gtr, ptr, mtr)
    dva, pva_pass, typ_va = labels_for([2023], gva, pva, mva)
    st_va = va["state"].numpy()[mva] * 1.0
    sv = lambda c: st_va[:, SI[c]] * STATE_SCALE[SI[c]]
    yva = np.repeat(va["label"].numpy()[:, None], mva.shape[1], 1)[mva]
    scrim_tr = np.array([t in ("run", "pass") for t in typ_tr])
    scrim_va = np.array([t in ("run", "pass") for t in typ_va])
    rng = np.random.default_rng(0)
    out = {"n_val_tokens": int(mva.sum())}

    # empirical references (2023)
    yd = sv("home_yardline_100")
    hb = sv("home_has_ball") > 0.5
    first10 = (sv("down") == 1) & (np.abs(sv("ydstogo") - 10) < 0.5) & (sv("qtr") <= 3) & (np.abs(sv("home_score_diff")) <= 7)
    off_yd = np.where(hb, yd, 100 - yd)   # yards from the OFFENSE's goal line... distance to score
    bins = np.arange(0, 101, 10)
    emp_field = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = first10 & hb & (yd > lo) & (yd <= hi)
        emp_field.append({"yd_lo": int(lo), "yd_hi": int(hi), "n": int(m.sum()), "home_win": float(yva[m].mean()) if m.any() else None})
    out["empirical_field_winrate_home_offense_1st10"] = emp_field
    grid = []
    for down in (1, 2, 3, 4):
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = scrim_va & (sv("down") == down) & (off_yd > lo) & (off_yd <= hi)
            grid.append({"down": down, "yd_lo": int(lo), "n": int(m.sum()),
                         "p_td": float((dva[m] == 2).mean()) if m.any() else None,
                         "p_score": float((dva[m] > 0).mean()) if m.any() else None})
    out["empirical_drive_grid"] = grid
    dd = []
    for down in (1, 2, 3):
        for togo_lo, togo_hi, lab in ((0, 3, "1-3"), (3, 6, "4-6"), (6, 10, "7-10"), (10, 99, "11+")):
            m = scrim_va & (sv("down") == down) & (sv("ydstogo") > togo_lo) & (sv("ydstogo") <= togo_hi)
            dd.append({"down": down, "togo": lab, "n": int(m.sum()), "pass_rate": float(pva_pass[m].mean()) if m.any() else None,
                       "_mask": m})
    # raw-state control probe for play calls
    st_tr = tr["state"].numpy()[mtr]
    sub = rng.choice(np.where(scrim_tr)[0], min(400_000, int(scrim_tr.sum())), replace=False)
    raw_pass = fit_softmax(st_tr[sub], ptr_pass[sub], 2)(st_va)[:, 1]

    vocab = json.load(open(f"{SEQ}/vocab.json"))
    for tag in CKPTS:
        cfg = json.load(open(f"{ROOT}/results/jepa/{tag}.json"))["args"]
        model = Mdl.JEPA(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, reg=cfg["reg"], d=cfg["d"], layers=cfg["layers"],
                         action=cfg["action"], use_players=not cfg["no_players"], use_teams=not cfg.get("no_teams", False),
                         mdn=cfg.get("mdn", 0), no_vegas=cfg.get("no_vegas", False)).to(dev)
        model.load_state_dict(torch.load(f"{ROOT}/results/jepa/{tag}.pt", map_location=dev))
        model.eval()
        ztr = embed(model, tr)[torch.from_numpy(mtr)].numpy()
        zva = embed(model, va)[torch.from_numpy(mva)].numpy()
        s_all = rng.choice(len(ztr), min(400_000, len(ztr)), replace=False)
        ytr = np.repeat(tr["label"].numpy()[:, None], mtr.shape[1], 1)[mtr]
        wp = fit_softmax(ztr[s_all], ytr[s_all], 2)
        drive = fit_softmax(ztr[sub], dtr[sub], 3)
        pas = fit_softmax(ztr[sub], ptr_pass[sub], 2)
        r = {}
        # 1) field-value sweep: move the ball in the current token only
        gi, ti = np.where(mva)
        sel = np.where(first10 & hb)[0]
        sel = rng.choice(sel, min(300, len(sel)), replace=False)
        curve = []
        for yl in range(1, 100, 2):
            d = {k: v.clone() for k, v in va.items()}
            zs = []
            for i in sel:
                g, t = gi[i], ti[i]
                one = {k: v[g:g + 1].clone() for k, v in d.items()}
                one["state"][0, t, SI["home_yardline_100"]] = float(yl / STATE_SCALE[SI["home_yardline_100"]])
                one["mask"][0, t + 1:] = False
                with torch.no_grad():
                    zs.append(model.enc({k: v.to(dev) for k, v in one.items()})[0, t].float().cpu().numpy())
            curve.append({"yardline_100": yl, "wp": float(wp(np.stack(zs))[:, 1].mean())})
        r["field_sweep"] = curve
        # 2) drive outcome grid from the probe
        pd_va = drive(zva)
        r["drive_grid"] = [{"down": g["down"], "yd_lo": g["yd_lo"],
                            "p_td": float(pd_va[scrim_va & (sv("down") == g["down"]) & (off_yd > g["yd_lo"]) & (off_yd <= g["yd_lo"] + 10), 2].mean())
                            if g["n"] else None} for g in grid]
        # 3) play-call anticipation (scrimmage plays)
        pp = pas(zva)[:, 1]
        ll = lambda p, y: float(-np.mean(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))))
        r["pass_probe_logloss"] = {"latent": ll(pp[scrim_va], pva_pass[scrim_va]), "raw_state": ll(raw_pass[scrim_va], pva_pass[scrim_va]),
                                   "base_rate": ll(np.full(scrim_va.sum(), pva_pass[scrim_va].mean()), pva_pass[scrim_va])}
        r["pass_grid"] = [{"down": c["down"], "togo": c["togo"], "actual": c["pass_rate"],
                           "latent": float(pp[c["_mask"]].mean()) if c["n"] else None,
                           "raw_state": float(raw_pass[c["_mask"]].mean()) if c["n"] else None} for c in dd]
        # 4) latent geometry
        zc = zva - zva.mean(0)
        _, sv_, vt = np.linalg.svd(zc[rng.choice(len(zc), min(50_000, len(zc)), replace=False)], full_matrices=False)
        pcs = zc @ vt[:8].T
        vars_ = {"score_diff": sv("home_score_diff"), "seconds_left": sv("game_seconds_remaining"), "home_has_ball": sv("home_has_ball"),
                 "field_position": yd, "down": sv("down"), "ydstogo": sv("ydstogo"), "spread": sv("spread_line")}
        r["pc_corr"] = {f"PC{i+1}": {k: float(abs(np.corrcoef(pcs[:, i], v)[0, 1])) for k, v in vars_.items()} for i in range(8)}
        r["pc_var_share"] = (sv_[:8] ** 2 / (sv_ ** 2).sum()).tolist()
        out[tag] = r
        print("INTERP", tag, "pass ll", r["pass_probe_logloss"], flush=True)
    for c in dd:
        c.pop("_mask")
    out["empirical_pass_grid"] = dd
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    json.dump(out, open(f"{ROOT}/results/eval/interpret.json", "w"), indent=1)
    print("INTERP_DONE")


if __name__ == "__main__":
    main()
