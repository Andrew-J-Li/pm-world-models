"""D71/D78: the single pre-registered final test.

Candidates (chosen on 4-fold rolling validation, R36, R38, R39), each the mean of 3 seeds trained on
1999-2022 with early stopping / readout choice on 2023:
  simple   per-play network (window k=0, multitask + flip, team/QB state _qbg)  v2_s{0,1,2}_mt_flip_novegas_state_qbg_win0_cos
  sequence GRU 2x256 (same recipe)                                              v2_s{0,1,2}_mt_flip_novegas_state_qbg_gru_cos
  jepa     EMA JEPA + state, horizons {1,2,4}, frozen + tuned-MLP readout       ema_s{0,1,2}_noplay_k1-2-4_noteam_novegas_state_qbg_lam1.0_m0.996
Comparator: no-market hand-feature MLP (8-config grid on 2023, 3 seeds).
Splits scored: 2024-25 (primary; disclosed as adaptively exposed) and 2026 weeks 1-12 (prospective).
Statistics (D78): identical plays (inner join), paired game bootstrap with 2000 resamples, two-sided
p = 2*min(P(d<=0), P(d>=0)), Holm over the 6 comparisons within each split. nflfastR WP / Vegas WP shown
descriptively. Per-play predictions are saved so the market comparison can be added on identical plays.
"""

import importlib.util
import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import metrics as M  # noqa: E402
from nflwm import model as Mdl  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _load("train_sup2", "/content/train_sup2.py")
P = _load("mlp_probe", "/content/mlp_probe.py")
ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
XTAG = "_qbg"
T.XTAG = XTAG
dev = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (0, 1, 2)
SPLITS = {"2024-25": [2024, 2025], "2026": [2026]}
N_BOOT = 2000


def tokens_frame(gid, pid, mask, probs):
    m = mask.numpy() if hasattr(mask, "numpy") else mask
    return pl.DataFrame({"game_id": np.repeat(gid[:, None], m.shape[1], 1)[m], "play_id": pid[m].astype(np.int64),
                         "p": probs[torch.from_numpy(m)].numpy().astype(np.float64)})


def v2_preds(arch, window, seasons):
    margins = T.game_margins(seasons)
    d, gid, pid = T.load_seq(seasons, margins, xstate=True)
    d = T.no_vegas(d)
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    n_extra = d["xstate"].shape[-1]
    out = None
    for s in SEEDS:
        tag = f"v2_s{s}_mt_flip_novegas_state{XTAG}{'_win0' if arch == 'window' else '_gru'}_cos"
        mdl = T.V2(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, True, True, n_extra, arch, window, 256, 4).to(dev)
        mdl.load_state_dict(torch.load(f"{ROOT}/results/jepa/{tag}.pt", map_location=dev))
        p = T.predict(mdl, {k: v for k, v in d.items() if k != "margin"})
        f = tokens_frame(gid, pid, d["mask"], p).rename({"p": f"s{s}"})
        out = f if out is None else out.join(f, on=["game_id", "play_id"])
    return out


def jepa_states(seasons):
    d, gid, pid = P.load_seq(seasons)
    d["xstate"] = torch.from_numpy(np.concatenate([np.load(f"{SEQ}/xstate{XTAG}_{s}.npz")["xstate"] for s in seasons]).astype(np.float32))
    return d, gid, pid


def jepa_preds(test_sets):
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    rng = np.random.default_rng(0)
    st = {k: F.load_states(F.SPLITS[k]).select("game_id", pl.col("play_id").cast(pl.Int64), "label") for k in ("train", "val")}
    data = {"train": jepa_states(F.SPLITS["train"]), "val": jepa_states(F.SPLITS["val"])}
    for name, ss in test_sets.items():
        data[name] = jepa_states(ss)
    outs = {name: None for name in test_sets}
    for s in SEEDS:
        tag = f"ema_s{s}_noplay_k1-2-4_noteam_novegas_state{XTAG}_lam1.0_m0.996"
        cfg = json.load(open(f"{ROOT}/results/jepa/{tag}.json"))["args"]
        mdl = Mdl.JEPA(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, reg=cfg["reg"], d=cfg["d"], layers=cfg["layers"],
                       action=False, use_players=False, use_teams=False, no_vegas=True, horizons=[1, 2, 4],
                       n_extra=data["train"][0]["xstate"].shape[-1]).to(dev)
        mdl.load_state_dict(torch.load(f"{ROOT}/results/jepa/{tag}.pt", map_location=dev))
        mdl.eval()
        Z = {}
        for k, (d, gid, pid) in data.items():
            z = P.embed(mdl, d)
            m = d["mask"].numpy()
            Z[k] = (pl.DataFrame({"game_id": np.repeat(gid[:, None], m.shape[1], 1)[m], "play_id": pid[m].astype(np.int64)}).with_row_index("zi"),
                    z[torch.from_numpy(m)].numpy())
        J = {k: st[k].join(Z[k][0], on=["game_id", "play_id"], how="inner") for k in ("train", "val")}
        Xtr, Xva = Z["train"][1][J["train"]["zi"].to_numpy()], Z["val"][1][J["val"]["zi"].to_numpy()]
        sub = rng.choice(len(Xtr), min(1_000_000, len(Xtr)), replace=False)
        pred, v, _, c = P.tuned(Xtr[sub], J["train"]["label"].to_numpy()[sub], Xva, J["val"]["label"].to_numpy())
        print("JEPA readout seed", s, "val", round(v, 4), c, flush=True)
        for name in test_sets:
            ids, z = Z[name]
            f = ids.select("game_id", "play_id").with_columns(pl.Series(f"s{s}", pred(z)))
            outs[name] = f if outs[name] is None else outs[name].join(f, on=["game_id", "play_id"])
    return outs


def baseline_preds(test_sets):
    cols = list(dict.fromkeys(F.FEATURES_NOVEGAS))
    st = {k: F.load_states(F.SPLITS[k]) for k in ("train", "val")}
    tst = {name: F.load_states(ss) for name, ss in test_sets.items()}
    rng = np.random.default_rng(0)
    Xtr, ytr = st["train"].select(cols).to_numpy().astype(np.float64), st["train"]["label"].to_numpy()
    Xva, yva = st["val"].select(cols).to_numpy().astype(np.float64), st["val"]["label"].to_numpy()
    sub = rng.choice(len(Xtr), min(1_000_000, len(Xtr)), replace=False)
    outs = {name: t.select("game_id", pl.col("play_id").cast(pl.Int64)) for name, t in tst.items()}
    pred0, v0, _, cfg = P.tuned(Xtr[sub], ytr[sub], Xva, yva)
    print("baseline cfg", cfg, "val", round(v0, 4), flush=True)
    for s in SEEDS:
        pred = pred0 if s == 0 else P.train_mlp(Xtr[sub], ytr[sub], Xva, yva, seed=s, **cfg)[0]
        for name, t in tst.items():
            outs[name] = outs[name].with_columns(pl.Series(f"s{s}", pred(t.select(cols).to_numpy().astype(np.float64))))
    return outs


def compare(y, games, preds, pairs):
    """Paired game bootstrap of log-loss differences; two-sided p; Holm over the listed pairs."""
    rng = np.random.default_rng(0)
    ug, inv = np.unique(games, return_inverse=True)
    ll = {k: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1 - 1e-6))) for k, p in preds.items()}
    gsum = {k: np.bincount(inv, weights=v, minlength=len(ug)) for k, v in ll.items()}
    gcnt = np.bincount(inv, minlength=len(ug)).astype(float)
    res = []
    boots = {(a, b): [] for a, b in pairs}
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(ug), len(ug))
        n = gcnt[pick].sum()
        for a, b in pairs:
            boots[(a, b)].append((gsum[a][pick].sum() - gsum[b][pick].sum()) / n)
    for a, b in pairs:
        d = np.array(boots[(a, b)])
        obs = float(ll[a].mean() - ll[b].mean())
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        res.append({"a": a, "b": b, "diff_a_minus_b": obs, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": p})
    order = sorted(range(len(res)), key=lambda i: res[i]["p"])
    m, running = len(res), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * res[i]["p"]))
        res[i]["p_holm"] = running
        res[i]["significant_holm_0.05"] = running < 0.05
    return res


def main():
    out = {"protocol": "D71/D72/D76/D78", "n_boot": N_BOOT, "seeds": list(SEEDS), "splits": {}}
    frames = {"simple": {n: v2_preds("window", 0, ss) for n, ss in SPLITS.items()},
              "sequence": {n: v2_preds("gru", 0, ss) for n, ss in SPLITS.items()}}
    frames["jepa"] = jepa_preds(SPLITS)
    frames["baseline"] = baseline_preds(SPLITS)
    os.makedirs(f"{ROOT}/results/eval", exist_ok=True)
    for name, ss in SPLITS.items():
        lab = F.load_states(ss).select("game_id", pl.col("play_id").cast(pl.Int64), "label")
        pbp = F.load_pbp(ss, columns=["game_id", "play_id", "home_wp", "vegas_home_wp", "qtr"]).with_columns(pl.col("play_id").cast(pl.Int64))
        j = lab.join(pbp, on=["game_id", "play_id"], how="inner")
        per_seed = {}
        for cand in ("simple", "sequence", "jepa", "baseline"):
            f = frames[cand][name]
            j = j.join(f.with_columns(pl.mean_horizontal([f"s{s}" for s in SEEDS]).alias(cand)).rename({f"s{s}": f"{cand}_s{s}" for s in SEEDS}),
                       on=["game_id", "play_id"], how="inner")
        j = j.drop_nulls(["home_wp", "vegas_home_wp"])
        y, games = j["label"].to_numpy(), j["game_id"].to_numpy()
        preds = {c: j[c].to_numpy() for c in ("simple", "sequence", "jepa", "baseline")}
        for cand in preds:
            per_seed[cand] = [M.log_loss(y, j[f"{cand}_s{s}"].to_numpy()) for s in SEEDS]
        desc = {"nflfastR_wp": j["home_wp"].to_numpy(), "nflfastR_vegas_wp": j["vegas_home_wp"].to_numpy()}
        metrics = {k: {"log_loss": M.log_loss(y, p), "brier": M.brier(y, p), "ece": M.ece(y, p),
                       "acc": float(((p > 0.5) == y).mean())} for k, p in {**preds, **desc}.items()}
        pairs = [("simple", "baseline"), ("sequence", "baseline"), ("jepa", "baseline"),
                 ("sequence", "simple"), ("jepa", "simple"), ("jepa", "sequence")]
        out["splits"][name] = {"n_plays": int(len(y)), "n_games": int(len(np.unique(games))), "metrics": metrics,
                               "per_seed_log_loss": per_seed, "comparisons": compare(y, games, preds, pairs)}
        j.select(["game_id", "play_id", "qtr", "label", "simple", "sequence", "jepa", "baseline", "home_wp", "vegas_home_wp"]).write_parquet(
            f"{ROOT}/results/eval/final_preds_{name}.parquet")
        print("FINAL", name, {k: round(v["log_loss"], 4) for k, v in metrics.items()}, flush=True)
        for c in out["splits"][name]["comparisons"]:
            print("  ", c["a"], "-", c["b"], round(c["diff_a_minus_b"], 4), [round(x, 4) for x in c["ci95"]], "p_holm", round(c["p_holm"], 4), flush=True)
    json.dump(out, open(f"{ROOT}/results/eval/final_test.json", "w"), indent=1)
    print("FINAL_DONE", flush=True)


if __name__ == "__main__":
    main()
