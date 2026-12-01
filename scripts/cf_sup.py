"""D79: call-conditioned counterfactuals from the final supervised candidates (GRU, per-play network).

Each model is the D78 candidate recipe retrained with call heads (train_sup2.py --call_head): the play call
for play t (type, run gap, direction, pass depth, shotgun; no identities) is embedded and added to the
pre-snap encoding h_t AFTER the causal encoder, and small heads predict (a) the final result (q_win) and
(b) play t's own outcome (touchdown, turnover, field goal; yards). Swapping the call gives the model's
answer to "what if they had called X here?". Model counterfactuals, not causal estimates: calls are chosen
against defensive looks the model cannot see.

  1. Validation (2023): does the call head use the call? Play-outcome log loss with the true call vs a
     call shuffled across games; q_win vs the pre-snap win head.
  2. Goal line (2024-25, as R17): goal-to-go, <= 2 yds, downs 1-3, run or pass snaps. Offense-perspective
     q_win(run) - q_win(pass) and P(TD) difference; paired game bootstrap. Plus realised outcomes by the
     actual call (descriptive) and the head's calibration on them.
  3. Lynch (case study; 2014 is a training season): Super Bowl XLIX, 2nd-and-goal at the NE 1.

    colab exec -s gpu -f scripts/cf_sup.py --env TAGS=v2_s0_..._call,...
"""
import json
import os
import sys

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

import train_sup2 as T  # noqa: E402
from nflwm import features as F  # noqa: E402
from nflwm.seq import LOC_VOCAB, PASS_LEN_VOCAB, PLAY_TYPE_VOCAB, RUN_GAP_VOCAB  # noqa: E402

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
SEQ = os.environ.get("SEQ_DIR", f"{ROOT}/data/seq")
dev = "cuda" if torch.cuda.is_available() else "cpu"
EVT = ["turnover", "td", "fg"]
CALLS = {
    "actual: short pass right (shotgun)": ("pass", "<none>", "right", "short", 1),
    "short pass middle (shotgun)": ("pass", "<none>", "middle", "short", 1),
    "run up the middle (guard), under center": ("run", "guard", "middle", "<none>", 0),
    "run up the middle (guard), shotgun": ("run", "guard", "middle", "<none>", 1),
    "run off right tackle, under center": ("run", "tackle", "right", "<none>", 0),
    "pass deep (shotgun)": ("pass", "<none>", "middle", "deep", 1),
}
CUR_TAG = [""]
RUN, PASS = "run up the middle (guard), under center", "short pass middle (shotgun)"  # R17 goal-line pair


def code(c):
    return torch.tensor([PLAY_TYPE_VOCAB.index(c[0]), RUN_GAP_VOCAB.index(c[1]), LOC_VOCAB.index(c[2]),
                         PASS_LEN_VOCAB.index(c[3]), c[4]])


def load_model(tag):
    cfg = json.load(open(f"{ROOT}/results/eval/ladder_{tag}.json"))["args"]
    T.XTAG, T.CALL = cfg["xstate_tag"], True
    n_extra = len(json.load(open(f"{SEQ}/xstate{T.XTAG}_meta.json"))["features"])
    vocab = json.load(open(f"{SEQ}/vocab.json"))
    m = T.V2(len(vocab["players"]) + 2, len(vocab["teams"]) + 1, True, cfg["no_vegas"], n_extra, cfg["arch"],
             cfg["window"], cfg["width"], cfg["layers"], True).to(dev)
    m.load_state_dict(torch.load(f"{ROOT}/results/jepa/{tag}.pt", map_location=dev))
    return m.eval(), cfg


def data(seasons, cfg):
    d, g, p = T.load_seq(seasons, T.game_margins(seasons), True)
    return (T.no_vegas(d) if cfg["no_vegas"] else d), g, p


@torch.no_grad()
def run(m, d, call=None, perm=None, bs=128):
    """q_win, q_evt (B x T x 3), pre-snap win; call=None uses the actual call (optionally shuffled by perm)."""
    out = {"q_win": [], "q_evt": [], "win": []}
    ac = d["act_cat"] if perm is None else d["act_cat"][perm]
    for i in range(0, len(d["mask"]), bs):
        b = {k: v[i:i + bs].to(dev) for k, v in d.items()}
        b["flip"] = torch.zeros(len(b["mask"]), dtype=torch.long, device=dev)
        b["act_cat"] = (ac[i:i + bs].to(dev) if call is None
                        else code(call).to(dev).expand(*b["mask"].shape, 5).clone())
        o = m(b)
        out["q_win"].append(torch.sigmoid(o["q_win"]).float().cpu())
        out["q_evt"].append(torch.sigmoid(o["q_evt"]).float().cpu())
        out["win"].append(torch.sigmoid(o["win"]).float().cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def validate(m, cfg):
    d, _, _ = data(F.SPLITS["val"], cfg)
    msk = d["mask"].clone()
    nxt = msk.clone()
    nxt[:, -1] = False
    nxt[:, :-1] &= msk[:, 1:]
    outcome = torch.zeros_like(d["prev_num"][..., 1:4])
    outcome[:, :-1] = d["prev_num"][:, 1:, 1:4]
    y = outcome[nxt].numpy()
    r_true = run(m, d)
    r_sh = run(m, d, perm=torch.randperm(len(d["mask"]), generator=torch.Generator().manual_seed(0)))
    yw = d["label"][:, None].expand_as(msk)[msk].float().numpy()
    rep = {"n_plays": int(nxt.sum())}
    for j, e in enumerate(EVT):
        rep[f"{e}_ll_true_call"] = ll(y[:, j], r_true["q_evt"][nxt][:, j].numpy())
        rep[f"{e}_ll_shuffled_call"] = ll(y[:, j], r_sh["q_evt"][nxt][:, j].numpy())
        rep[f"{e}_ll_cut_pct"] = 100 * (1 - rep[f"{e}_ll_true_call"] / rep[f"{e}_ll_shuffled_call"])
    rep["q_win_ll_true_call"] = ll(yw, r_true["q_win"][msk].numpy())
    rep["q_win_ll_shuffled_call"] = ll(yw, r_sh["q_win"][msk].numpy())
    rep["presnap_win_ll"] = ll(yw, r_true["win"][msk].numpy())
    return rep


def boot(g, x, n=1000):
    ug = np.unique(g)
    rng = np.random.default_rng(0)
    idx = {u: np.where(g == u)[0] for u in ug}
    bs = [x[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def goal_line(m, cfg, seasons=(2024, 2025)):
    d, gids, pids = data(list(seasons), cfg)
    pbp = F.load_pbp(list(seasons), columns=["game_id", "play_id", "goal_to_go", "ydstogo", "down", "play_type", "posteam",
                                             "home_team", "touchdown", "td_team", "interception", "fumble_lost"])
    pbp = pbp.filter((pl.col("goal_to_go") == 1) & (pl.col("ydstogo") <= 2) & pl.col("down").is_in([1, 2, 3])
                     & pl.col("play_type").is_in(["run", "pass"]))
    key = {(g, int(p)): r for g, p, *r in pbp.select(["game_id", "play_id", "posteam", "home_team", "play_type", "touchdown", "td_team",
                                                      "interception", "fumble_lost"]).iter_rows()}
    rr, rp, ra = run(m, d, CALLS[RUN]), run(m, d, CALLS[PASS]), run(m, d)
    rows = []
    for gi in range(len(gids)):
        for ti in np.where(d["mask"][gi].numpy())[0]:
            k = (gids[gi], int(pids[gi][ti]))
            if k not in key:
                continue
            pos, home, ptype, td, tdteam, inter, fum = key[k]
            s = 1 if pos == home else -1
            wo = lambda r: r["q_win"][gi, ti].item() if s == 1 else 1 - r["q_win"][gi, ti].item()
            rows.append(dict(g=gids[gi], pid=int(pids[gi][ti]), dwp=wo(rr) - wo(rp), dtd=rr["q_evt"][gi, ti, 1].item() - rp["q_evt"][gi, ti, 1].item(),
                             dto=rr["q_evt"][gi, ti, 0].item() - rp["q_evt"][gi, ti, 0].item(),
                             ptd_run=rr["q_evt"][gi, ti, 1].item(), ptd_pass=rp["q_evt"][gi, ti, 1].item(),
                             call=ptype, ptd_actual=ra["q_evt"][gi, ti, 1].item(), td=int(td == 1 and tdteam == pos),
                             to=int((inter or 0) == 1 or (fum or 0) == 1)))
    df = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    # D79 amendment: per-snap rows, so the pooled result can be stratified by pre-snap pass propensity afterwards
    pl.DataFrame({k: v for k, v in df.items()}).rename({"g": "game_id", "pid": "play_id"}).write_parquet(
        f"{ROOT}/results/analysis/cf_snaps_{CUR_TAG[0]}.parquet")
    out = {"n_plays": len(rows), "n_games": int(len(np.unique(df["g"])))}
    for k, lab in (("dwp", "dWP_run_minus_pass"), ("dtd", "dPTD_run_minus_pass"), ("dto", "dPTO_run_minus_pass")):
        out[f"mean_{lab}"] = float(df[k].mean())
        out[f"ci95_{lab}"] = boot(df["g"], df[k])
    out["share_run_better_wp"] = float((df["dwp"] > 0).mean())
    out["mean_ptd_run"], out["mean_ptd_pass"] = float(df["ptd_run"].mean()), float(df["ptd_pass"].mean())
    for c in ("run", "pass"):  # descriptive: what actually happened, and the head's calibration on it
        sel = df["call"] == c
        out[f"actual_{c}"] = {"n": int(sel.sum()), "td_rate": float(df["td"][sel].mean()), "turnover_rate": float(df["to"][sel].mean()),
                              "model_ptd_given_actual_call": float(df["ptd_actual"][sel].mean())}
    return out


def lynch(m, cfg):
    gid = "2014_21_NE_SEA"
    pbp = F.load_pbp([2014], columns=["game_id", "play_id", "desc", "posteam", "qtr", "yardline_100", "down"])
    play = pbp.filter((pl.col("game_id") == gid) & (pl.col("posteam") == "SEA") & (pl.col("qtr") == 4)
                      & (pl.col("yardline_100") <= 2) & (pl.col("down") == 2)).tail(1)
    d, gids, pids = data([2014], cfg)
    gi = int(np.where(gids == gid)[0][0])
    ti = int(np.where(pids[gi] == play["play_id"][0])[0][0])
    one = {k: v[gi:gi + 1] for k, v in d.items()}
    out = {"play": play["desc"][0], "counterfactuals": {}}
    for name, c in CALLS.items():
        r = run(m, one, c)
        out["counterfactuals"][name] = {"wp_SEA": r["q_win"][0, ti].item(), "p_td": r["q_evt"][0, ti, 1].item(),
                                        "p_turnover": r["q_evt"][0, ti, 0].item(), "p_fg": r["q_evt"][0, ti, 2].item()}
        out["presnap_wp_SEA"] = r["win"][0, ti].item()  # SEA is home (game_id ..._NE_SEA)
    base = out["counterfactuals"]["actual: short pass right (shotgun)"]
    for r in out["counterfactuals"].values():
        r["d_wp_vs_actual"] = r["wp_SEA"] - base["wp_SEA"]
        r["d_td_vs_actual"] = r["p_td"] - base["p_td"]
        r["d_to_vs_actual"] = r["p_turnover"] - base["p_turnover"]
    return out


def main():
    os.makedirs(f"{ROOT}/results/analysis", exist_ok=True)
    for tag in os.environ["TAGS"].split(","):
        CUR_TAG[0] = tag
        m, cfg = load_model(tag)
        rep = {"tag": tag, "validation": validate(m, cfg)}
        print("CFS VALIDATION", tag, json.dumps(rep["validation"]), flush=True)
        rep["goal_line"] = goal_line(m, cfg)
        print("CFS GOAL_LINE", tag, json.dumps(rep["goal_line"]), flush=True)
        rep["lynch"] = lynch(m, cfg)
        print("CFS LYNCH", tag, json.dumps({k: round(v["d_wp_vs_actual"], 4) for k, v in rep["lynch"]["counterfactuals"].items()}), flush=True)
        json.dump(rep, open(f"{ROOT}/results/analysis/cf_sup_{tag}.json", "w"), indent=1)
    print("CFS_DONE")


if __name__ == "__main__":
    main()
