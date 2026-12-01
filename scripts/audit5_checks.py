"""Descriptive checks prompted by review 5 (D92), from the saved one-shot final-test predictions. Changes no selection.

  A. home bias     mean predicted home WP minus actual home win rate, all plays and each game's first play, per model.
                   Then a single home-logit shift fitted on 2024-25 and applied to 2026 (forward in time).
  B. garbage time  (reference nflfastR WP < 3% or > 97%): how confident each model is in the leader vs how often the leader
                   won; a temperature fitted on 2024-25 garbage plays and applied to 2026.
  C. quarterback substitutions in garbage time: GRU vs hand-feature MLP when the leading / trailing team has changed its
                   quarterback (current passer differs from the team's first regular passer of the game), vs when it has not.

    python scripts/audit5_checks.py <pbp_2026.parquet> results/eval/audit5_checks.json
"""
import json
import sys

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar

import season_drift as SD

PBP26, OUT = sys.argv[1], sys.argv[2]
M = ["sequence", "simple", "jepa", "baseline", "home_wp", "vegas_home_wp"]
clip = lambda p: np.clip(p, 1e-6, 1 - 1e-6)
logit = lambda p: np.log(clip(p) / (1 - clip(p)))
sig = lambda z: 1 / (1 + np.exp(-z))
ll = lambda y, p: -(y * np.log(clip(p)) + (1 - y) * np.log(1 - clip(p)))


def boot(g, x, n=1000):
    ug = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in ug}
    rng = np.random.default_rng(0)
    bs = [x[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(n)]
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def qb_flags(p):
    """Per play: has the home / away team changed quarterback? Regular passers only (>= 5 dropbacks in the game)."""
    d = p.filter((pl.col("qb_dropback") == 1) & pl.col("passer_player_id").is_not_null() & pl.col("posteam").is_not_null())
    cnt = d.group_by(["game_id", "posteam", "passer_player_id"]).len().filter(pl.col("len") >= 5).drop("len")
    d = d.join(cnt, on=["game_id", "posteam", "passer_player_id"], how="inner").sort(["game_id", "play_id"])
    first = d.group_by(["game_id", "posteam"], maintain_order=True).agg(first_qb=pl.col("passer_player_id").first())
    out = p.select("game_id", "play_id", "home_team", "away_team").sort(["game_id", "play_id"])
    for side in ("home", "away"):
        cur = (d.join(first, on=["game_id", "posteam"]).filter(pl.col("posteam") == pl.col(f"{side}_team"))
               .select("game_id", "play_id", (pl.col("passer_player_id") != pl.col("first_qb")).cast(pl.Float64).alias(f"{side}_chg")))
        out = out.join(cur, on=["game_id", "play_id"], how="left").with_columns(
            pl.col(f"{side}_chg").shift(1).forward_fill().over("game_id").fill_null(0.0))  # known before the snap
    return out.select("game_id", pl.col("play_id").cast(pl.Int64), "home_chg", "away_chg")


def main():
    SD.COLS = ["game_id", "play_id", "posteam", "home_team", "away_team", "passer_player_id", "qb_dropback"]
    pb = {"2024-25": pl.concat([SD.fetch(2024), SD.fetch(2025)]), "2026": pl.read_parquet(PBP26, columns=SD.COLS)}
    P = {sp: pl.read_parquet(f"results/eval/final_preds_{sp}.parquet").with_columns(pl.col("play_id").cast(pl.Int64)) for sp in pb}
    rep = {}
    # ---- A. home bias
    for sp, d in P.items():
        y = d["label"].to_numpy().astype(float)
        first = d.sort(["game_id", "play_id"]).group_by("game_id", maintain_order=True).first()
        rep[f"home_bias_{sp}"] = {"home_win_rate_games": float(first["label"].mean()), "n_games": first.height,
                                  **{m: {"all_plays_pred_minus_actual": float(d[m].mean() - y.mean()),
                                         "first_play_pred": float(first[m].mean()), "first_play_pred_minus_actual": float(first[m].mean() - first["label"].mean())} for m in M}}
        print("HOME", sp, "home win", round(rep[f"home_bias_{sp}"]["home_win_rate_games"], 3),
              {m: (round(rep[f"home_bias_{sp}"][m]["first_play_pred"], 3), round(rep[f"home_bias_{sp}"][m]["all_plays_pred_minus_actual"], 3)) for m in M}, flush=True)
    a, b = P["2024-25"], P["2026"]
    rep["home_shift"] = {}
    for m in ("sequence", "simple", "baseline"):
        za, ya = logit(a[m].to_numpy()), a["label"].to_numpy().astype(float)
        c = minimize_scalar(lambda c: ll(ya, sig(za + c)).mean(), bounds=(-1, 1), method="bounded").x
        zb, yb, gb = logit(b[m].to_numpy()), b["label"].to_numpy().astype(float), b["game_id"].to_numpy()
        d_ = ll(yb, sig(zb + c)) - ll(yb, sig(zb))
        rep["home_shift"][m] = {"shift_logit_fit_2024_25": float(c), "ll_2026_before": float(ll(yb, sig(zb)).mean()), "ll_2026_after": float(ll(yb, sig(zb + c)).mean()),
                                "delta_ci": boot(gb, d_)}
        print("SHIFT", m, {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in rep["home_shift"][m].items()}, flush=True)
    # ---- B. garbage time confidence and temperature
    garb = {}
    for sp, d in P.items():
        g = d.filter((pl.col("home_wp") < 0.03) | (pl.col("home_wp") > 0.97))
        lead_home = (g["home_wp"].to_numpy() > 0.5)
        y = g["label"].to_numpy().astype(float)
        won = np.where(lead_home, y, 1 - y)
        garb[sp] = {"n_plays": g.height, "n_games": g["game_id"].n_unique(), "leader_won": float(won.mean()),
                    **{m: {"mean_p_leader": float(np.where(lead_home, g[m].to_numpy(), 1 - g[m].to_numpy()).mean()), "log_loss": float(ll(y, g[m].to_numpy()).mean())} for m in M}}
        print("GARBAGE", sp, garb[sp]["n_plays"], "leader won", round(garb[sp]["leader_won"], 4),
              {m: (round(garb[sp][m]["mean_p_leader"], 4), round(garb[sp][m]["log_loss"], 4)) for m in M}, flush=True)
    rep["garbage"] = garb
    ga = a.filter((pl.col("home_wp") < 0.03) | (pl.col("home_wp") > 0.97))
    gb_ = b.filter((pl.col("home_wp") < 0.03) | (pl.col("home_wp") > 0.97))
    rep["garbage_temperature"] = {}
    for m in ("sequence", "simple"):
        za, ya = logit(ga[m].to_numpy()), ga["label"].to_numpy().astype(float)
        T = minimize_scalar(lambda T: ll(ya, sig(za / T)).mean(), bounds=(0.3, 3), method="bounded").x
        zb, yb = logit(gb_[m].to_numpy()), gb_["label"].to_numpy().astype(float)
        rep["garbage_temperature"][m] = {"T_fit_2024_25": float(T), "ll_2026_before": float(ll(yb, sig(zb)).mean()), "ll_2026_after": float(ll(yb, sig(zb / T)).mean()),
                                         "baseline_ll_2026": float(ll(yb, gb_["baseline"].to_numpy()).mean())}
        print("TEMP", m, {k: round(v, 4) for k, v in rep["garbage_temperature"][m].items()}, flush=True)
    # ---- C. quarterback substitutions in garbage time
    rep["qb_sub"] = {}
    for sp, d in P.items():
        j = d.join(qb_flags(pb[sp]), on=["game_id", "play_id"], how="left").with_columns(pl.col("home_chg").fill_null(0.0), pl.col("away_chg").fill_null(0.0))
        g = j.filter((pl.col("home_wp") < 0.03) | (pl.col("home_wp") > 0.97))
        lead_home = g["home_wp"].to_numpy() > 0.5
        lead_chg = np.where(lead_home, g["home_chg"].to_numpy(), g["away_chg"].to_numpy()) > 0
        trail_chg = np.where(lead_home, g["away_chg"].to_numpy(), g["home_chg"].to_numpy()) > 0
        y, gid = g["label"].to_numpy().astype(float), g["game_id"].to_numpy()
        dl = ll(y, g["sequence"].to_numpy()) - ll(y, g["baseline"].to_numpy())
        pl_seq = np.where(lead_home, g["sequence"].to_numpy(), 1 - g["sequence"].to_numpy())
        pl_mlp = np.where(lead_home, g["baseline"].to_numpy(), 1 - g["baseline"].to_numpy())
        r = {"share_all_plays_with_any_qb_change": float(((j["home_chg"] > 0) | (j["away_chg"] > 0)).mean())}
        for name, mask in (("no_change", ~lead_chg & ~trail_chg), ("leader_changed_qb", lead_chg), ("trailer_changed_qb", trail_chg & ~lead_chg)):
            if mask.sum() < 50:
                r[name] = {"n_plays": int(mask.sum())}
                continue
            r[name] = {"n_plays": int(mask.sum()), "n_games": int(len(np.unique(gid[mask]))), "gru_minus_mlp": boot(gid[mask], dl[mask]),
                       "p_leader_gru": float(pl_seq[mask].mean()), "p_leader_mlp": float(pl_mlp[mask].mean()),
                       "leader_won": float(np.where(lead_home, y, 1 - y)[mask].mean())}
        rep["qb_sub"][sp] = r
        print("QBSUB", sp, json.dumps({k: ({kk: (round(vv, 4) if isinstance(vv, float) else ([round(x, 4) for x in vv] if isinstance(vv, list) else vv)) for kk, vv in v.items()} if isinstance(v, dict) else round(v, 4)) for k, v in r.items()}), flush=True)
    json.dump(rep, open(OUT, "w"), indent=1)
    print("AUDIT5_DONE")


if __name__ == "__main__":
    main()
