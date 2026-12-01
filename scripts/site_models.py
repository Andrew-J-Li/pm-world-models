"""Per-model cards for the results site. One card per specific model that appears in a
results table; configuration is read from each run's saved args where available."""

import json
import os
import statistics as st

R = "results"

FEAT19 = ("19 pre-snap features: score diff, game and half seconds left, quarter, home possession, down, "
          "distance, field position, goal-to-go, both teams' timeouts, closing spread, closing total, "
          "2nd-half kickoff, overtime, postseason, and three interactions (diff × time elapsed, diff / √time left, "
          "spread × time fraction).")
FEAT_NOMKT = ("16 non-market pre-snap features (the 19 minus spread, total and spread × time) "
              "+ 2 clock-state features (clock stopped at the snap; same, last 5 minutes of a half).")
ENC = ("Causal transformer, 4 layers × 256 wide, 4 heads, pre-LayerNorm, GELU, dropout 0.1, final LayerNorm. "
       "Token t = linear(16 pre-snap state numbers) + linear(7 outcome numbers of play t−1) + embeddings of play "
       "t−1's type, run gap, location, pass depth{players}{teams} + position embedding.")
JEPA_OBJ = ("Predicts z<sub>t+k</sub>, k ∈ {{1, 2, 4, 8, 16, 32}} plays, from z<sub>t</sub> with an MLP predictor "
            "(256→1024→1024→256, residual) + horizon embedding. 30 epochs, AdamW 3e-4 one-cycle, batch 64 games.")
REG = {"ema": "EMA target encoder (momentum {m}), stop-gradient",
       "vicreg": "VICReg variance + covariance on the latent (λ={lam}), gradients through both branches",
       "sigreg": "SIGReg: Epps–Pulley normality on 256 random projections (λ={lam}, our scale; see D44), end-to-end",
       "none": "no anti-collapse term (control)"}
PROBE = ("Readout: L2 logistic regression on standardized z, fit on 300k training tokens (1999–2022), "
         "penalty chosen on 2023. Tuned-MLP readout: the features-MLP grid (8 configs) chosen on 2023.")


def jl(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def jepa_card(cid, name, tags, extra_summary, results, tests=None):
    runs = [jl(f"{R}/jepa/{t}.json") for t in tags]
    runs = [r for r in runs if r]
    if not runs:
        return None
    a = runs[0]["args"]
    players = "" if a.get("no_players") else " + summed embeddings of play t−1's carrier, target, passer"
    teams = "" if a.get("no_teams") else " + team embedding (home − away)"
    enc = ENC.format(players=players, teams=teams)
    flags = []
    if a.get("no_players") or a.get("no_teams"):
        flags.append("no team/player identity embeddings")
    if a.get("no_vegas"):
        flags.append("no market inputs (spread/total zeroed)")
    if a.get("train_from"):
        flags.append(f"trained on {a['train_from']}–2022 only")
    if a.get("horizons"):
        flags.append(f"horizon k={a['horizons']} only")
    if a.get("action"):
        flags.append("action-conditioned predictor")
    if a.get("mdn"):
        flags.append(f"{a['mdn']}-component mixture-density predictor")
    reg = REG.get(a["reg"], a["reg"]).format(m=a.get("ema", ""), lam=a.get("lam", ""))
    config = [("Method", reg if a["epochs"] else "untrained: same architecture, random weights, 0 epochs (control)"),
              ("Variant", "; ".join(flags) or "base"),
              ("Seeds", ", ".join(str(r["args"]["seed"]) for r in runs)),
              ("Parameters", f'{runs[0].get("n_params", 0)/1e6:.1f}M (incl. target copy for EMA)'),
              ("Checkpoints", ", ".join(f"<code>{t}</code>" for t in tags))]
    return {"id": cid, "name": name, "kind": "JEPA", "summary": extra_summary,
            "arch": enc + (" " + JEPA_OBJ if a["epochs"] else ""), "config": config,
            "inputs": "Play-token sequence of the game so far (pre-snap state + previous play's outcome).",
            "training": "6,404 games, 1999–2022 (val 2023 for selection)." if not a.get("train_from") else f"{a['train_from']}–2022 games (val 2023).",
            "readout": PROBE, "code": "<code>nflwm/model.py</code>, <code>scripts/train_jepa.py</code>",
            "results": results}


def build(ctx):
    """ctx: dict of loaded result blobs from build_site.main()."""
    tests, c2, base, g1 = ctx["tests"], ctx["c2"], ctx["base"], ctx.get("g1")
    cards = []
    m_r1, m_b = base["test_vs_nflfastR"]["models"], base["test"]["models"]
    mlp = c2["rand_init_s0"]["test"]["models"]["mlp_features"]["log_loss"]
    f4 = lambda x: f"{x:.4f}"

    def probe3(pat):
        v = [tests[pat.format(s)]["models"]["probe_z"]["log_loss"] for s in range(3) if pat.format(s) in tests]
        return f"{st.mean(v):.4f} ± {st.stdev(v):.4f} (3 seeds)" if len(v) > 1 else "–"

    cards.append({"id": "mlp_vegas", "name": "MLP · 19 features (with market inputs)", "kind": "Feature model",
                  "summary": "Our best with-market win-probability model.",
                  "arch": "2-layer MLP, 256 hidden units, GELU, dropout 0.1, AdamW lr 1e-3, weight decay 1e-4, early stopping on 2023 (config chosen from an 8-point grid, D37).",
                  "inputs": FEAT19, "training": "1M sampled pre-snap states from 1999–2022; val 2023; test 2024–25.",
                  "code": "<code>scripts/mlp_probe.py::train_mlp</code>",
                  "results": [("Test log loss", f4(mlp), "R10"), ("+ clock features", "0.4462", "R12")]})
    cards.append({"id": "mlp_novegas", "name": "MLP · no market inputs (primary baseline)", "kind": "Feature model",
                  "summary": "The primary baseline from D58 onward: no Vegas or Kalshi information.",
                  "arch": "Same MLP as above.", "inputs": FEAT_NOMKT,
                  "training": "1M sampled states, 1999–2022; val 2023; test 2024–25.",
                  "code": "<code>scripts/state_ablation.py</code> (arm A), <code>scripts/kalshi_backtest.py::wp_test_no_vegas</code>",
                  "results": [("Test log loss", "0.4835", "R11, R18"), ("Val log loss", "0.4729", "R18")]})
    cards.append({"id": "lgbm", "name": "LightGBM · 19 features", "kind": "Feature model",
                  "summary": "Gradient-boosted trees on the same features.",
                  "arch": "LightGBM, 15 leaves, min child samples 1,000, learning rate 0.05, 199 rounds (early stopping on 2023), feature fraction 0.9, bagging 0.8.",
                  "inputs": FEAT19, "training": "1,048,641 states, 1999–2022.", "code": "<code>scripts/run_baselines.py</code>",
                  "results": [("Test log loss", f4(m_r1["lightgbm"]["log_loss"]), "R1"), ("Brier", f'{m_r1["lightgbm"]["brier"]:.4f}', "R1")]})
    cards.append({"id": "logreg", "name": "Logistic regression · 19 features", "kind": "Feature model",
                  "summary": "Linear baseline.", "arch": "L2 logistic regression, C=10 (chosen on 2023 from {0.01, 0.1, 1, 10}), standardized inputs.",
                  "inputs": FEAT19, "training": "1,048,641 states, 1999–2022.", "code": "<code>scripts/run_baselines.py</code>",
                  "results": [("Test log loss", f4(m_b["logreg"]["log_loss"]), "R1")]})
    cards.append({"id": "spread_only", "name": "Pregame spread only", "kind": "Reference",
                  "summary": "Win probability from the closing spread alone, no game state.",
                  "arch": "Logistic regression on spread_line.", "inputs": "Closing spread.", "training": "1999–2022.",
                  "code": "<code>scripts/run_baselines.py</code>", "results": [("Test log loss", f4(m_b["pregame_spread_only"]["log_loss"]), "R1")]})
    cards.append({"id": "elo_pregame", "name": "Elo (pregame only)", "kind": "Reference",
                  "summary": "Team strength from past results only.",
                  "arch": "Logistic regression on the home − away Elo difference at kickoff. Elo: K=20, home field 48, one-third regression between seasons, margin multiplier; computed from play-by-play results, strictly before each game.",
                  "inputs": "Elo difference.", "training": "First snap of each 1999–2022 game.", "code": "<code>nflwm/strength.py</code>, <code>scripts/state_ablation.py</code>",
                  "results": [("Test log loss (569 games, pregame)", "0.6222", "R18"), ("Spread on the same games", "0.5985", "R18")]})
    cards.append({"id": "state_mlp", "name": "MLP · no market + team/QB state (S7)", "kind": "Feature model",
                  "summary": "Primary S7 arm: as-of-kickoff team and QB state added to the no-market MLP.",
                  "arch": "Same MLP as above.", "inputs": FEAT_NOMKT + " + 41 state features: home and away Elo; exponentially weighted (half-life 6 games) offense/defense yards per play, success rate, turnover, sack, explosive and pass rates, points per drive; active-QB yards per dropback, success, sack and INT rates (shrunk with k=150).",
                  "training": "1M states, 1999–2022.", "code": "<code>nflwm/strength.py</code>, <code>scripts/state_ablation.py</code>",
                  "results": [("Test log loss", "0.4681", "R18"), ("Val log loss", "0.5031 (worse than without state)", "R18")]})
    for cid, name, summ, key in (("nflfastr_vegas", "nflfastR Vegas WP", "External: nflfastR's own WP model with the pregame spread (column vegas_home_wp). Training seasons unverified.", "nflfastR_vegas_wp(ref,in-sample)"),
                                 ("nflfastr_wp", "nflfastR WP", "External: nflfastR's WP model without the spread (column home_wp). Training seasons unverified.", "nflfastR_wp(ref,in-sample)")):
        cards.append({"id": cid, "name": name, "kind": "External reference", "summary": summ,
                      "arch": "Gradient-boosted trees fit by the nflfastR authors.", "inputs": "nflfastR's game-state features" + (" + spread" if "vegas" in cid else ""),
                      "training": "Unknown; may overlap our test seasons.", "code": "nflverse play-by-play column",
                      "results": [("Test log loss", f4(m_r1[key]["log_loss"]), "R1"), ("Brier", f'{m_r1[key]["brier"]:.4f}', "R1")]})
    cards.append({"id": "kalshi_mid", "name": "Kalshi market mid", "kind": "External reference",
                  "summary": "The market's own probability: midpoint of the best yes bid and ask for the home team's moneyline.",
                  "arch": "–", "inputs": "Kalshi KXNFLGAME ticker quotes, last quote at or before snap time + latency.",
                  "training": "–", "code": "<code>scripts/extract_kalshi_ml.py</code>, <code>scripts/kalshi_backtest.py</code>",
                  "results": [("Test log loss (weeks 4–5, 17 games)", "0.5266", "R14"), ("Tune (weeks 2–3, 32 games)", "0.5745", "R14")]})
    cards.append({"id": "kalshi_candle", "name": "Kalshi mid (1-minute candlesticks, approximate)", "kind": "External reference",
                  "summary": "Kalshi's public historical 1-minute bars for each KXNFLGAME market. Approximate: one sample per minute.",
                  "arch": "–", "inputs": "Mid = (best yes bid close + best yes ask close) / 2 of the last bar that ended at or before the snap (≤60 s old); home-team market.",
                  "training": "–", "code": "<code>scripts/fetch_market_history.py</code>, <code>scripts/market_accuracy.py</code>",
                  "results": [("See the market tables", "Win probability page", "D63")]})
    cards.append({"id": "polymarket", "name": "Polymarket (1-minute price history, approximate)", "kind": "External reference",
                  "summary": "Polymarket CLOB price history for each game's moneyline market (event slug nfl-{away}-{home}-{date}). A price series, not a bid/ask quote.",
                  "arch": "–", "inputs": "Last price at or before the snap (≤120 s old), home team's outcome.",
                  "training": "–", "code": "<code>scripts/fetch_market_history.py</code>, <code>scripts/market_accuracy.py</code>",
                  "results": [("See the market tables", "Win probability page", "D63")]})
    # JEPA cards
    def r3(pat, rsec):
        res = [("Test linear probe", probe3(pat), "R7")]
        t0 = pat.format(0)
        if t0 in c2:
            res.append(("Test tuned-MLP readout (seed 0)", f4(c2[t0]["test"]["models"]["mlp_z"]["log_loss"]), "R10"))
        return res
    specs = [("jepa_none", "JEPA latent, collapsed (no regulariser)", "none_s{}_lam1.0", "Control: collapses (scale).", "R3, R4, R7"),
             ("jepa_ema", "JEPA latent, EMA (with IDs)", "ema_s{}_lam1.0_m0.996", "EMA anti-collapse, with team/player embeddings.", "R3, R4, R7"),
             ("jepa_vicreg", "JEPA latent, VICReg (with IDs)", "vicreg_s{}_lam0.1", "VICReg anti-collapse, with team/player embeddings.", "R3, R4, R7"),
             ("jepa_sigreg", "JEPA latent, SIGReg (with IDs)", "sigreg_s{}_lam1.0", "SIGReg anti-collapse, with team/player embeddings.", "R3, R4, R7")]
    for cid, name, pat, summ, rs in specs:
        c = jepa_card(cid, name, [pat.format(s) for s in range(3)], summ, r3(pat, rs))
        if c:
            cards.append(c)
    c = jepa_card("jepa_untrained", "JEPA latent, untrained (control)", ["rand_init_s0"], "Same architecture, random weights.",
                  [("Test linear probe", f4(tests["rand_init_s0"]["models"]["probe_z"]["log_loss"]), "R7"),
                   ("Test tuned-MLP readout", f4(c2["rand_init_s0"]["test"]["models"]["mlp_z"]["log_loss"]), "R10")])
    if c:
        cards.append(c)
    for cid, name, tag in (("jepa_ema_noid", "JEPA latent, EMA, no IDs", "ema_s0_noplay_noteam_lam1.0_m0.996"),
                           ("jepa_sigreg_noid", "JEPA latent, SIGReg, no IDs", "sigreg_s0_noplay_noteam_lam1.0"),
                           ("jepa_ema_recent", "JEPA latent, EMA, 2013–2022 only", "ema_s0_from2013_lam1.0_m0.996"),
                           ("jepa_sigreg_recent", "JEPA latent, SIGReg, 2013–2022 only", "sigreg_s0_from2013_lam1.0"),
                           ("jepa_ema_k1", "JEPA latent, EMA, next-play target only", "ema_s0_k1_lam1.0_m0.996"),
                           ("jepa_ema_noplayer", "JEPA latent, EMA, no player embeddings", "ema_s0_noplay_lam1.0_m0.996")):
        res = []
        if g1 and tag in g1:
            r = g1[tag]
            res = [("Val tuned-MLP readout", f4(r["val"]["mlp_z"]), "R16"), ("Test tuned-MLP readout", f4(r["test"]["models"]["mlp_z"]["log_loss"]), "R16")]
        rj = jl(f"{R}/jepa/{tag}.json")
        if rj:
            e = [x for x in rj["epochs"] if "probe_val" in x][-1]
            res.insert(0, ("Val linear probe", f4(e["probe_val"]["wp_probe_val_logloss"]), "R5, R16"))
        c = jepa_card(cid, name, [tag], "Identity-drift / ablation variant (seed 0).", res)
        if c:
            cards.append(c)
    for cid, name, tags, summ, rsec in (("act_ema", "EMA + action predictor (deterministic)", ["ema_s0_act_lam1.0_m0.996"], "Used for the R8 Lynch counterfactual.", "R8"),
                                        ("act_sigreg", "SIGReg + action predictor (deterministic)", ["sigreg_s0_act_lam1.0"], "Used for the R8 Lynch counterfactual.", "R8"),
                                        ("act_mdn", "EMA + mixture-density action predictor (stochastic)", [f"ema_s{s}_act_mdn8_lam1.0_m0.996" for s in range(3)],
                                         "Used for the R17 goal-line and Lynch counterfactuals; WP averaged over 64 sampled futures.", "R17")):
        c = jepa_card(cid, name, tags, summ + " Predictor also receives play t's call (type, run gap, location, pass depth, shotgun, carrier/target/passer).",
                      [("Counterfactual results", "see the counterfactuals section of the Football IQ page", rsec)])
        if c:
            cards.append(c)
    sups = ctx.get("sups", {})
    for cid, name, pre, summ in (("sup_ids", "Supervised transformer (with IDs)", "sup_s", "The JEPA encoder architecture (dropout 0.3) + a linear win head, trained end-to-end on the game result."),
                                 ("sup_noid", "Supervised transformer (no IDs)", "sup_s", "Same, without team/player embeddings (S0b).")):
        ks = sorted(k for k in sups if k.startswith(pre) and (("noplay" in k) == (cid == "sup_noid")) and not k.startswith("smoke"))
        if not ks:
            continue
        v = [sups[k]["test"]["models"]["transformer_supervised"]["log_loss"] for k in ks]
        cards.append({"id": cid, "name": name, "kind": "Deep supervised", "summary": summ,
                      "arch": ENC.format(players="" if cid == "sup_noid" else " + player embeddings", teams="" if cid == "sup_noid" else " + team embedding") + " BCE on the home-win label at every token; early stopping on 2023 (patience 3).",
                      "inputs": "Play-token sequence.", "training": "6,404 games, 1999–2022.", "code": "<code>scripts/train_sup.py</code>",
                      "config": [("Seeds", ", ".join(k.split("_")[1][1:] for k in ks))],
                      "results": [("Test log loss per seed", ", ".join(f4(x) for x in v), "R15"), ("Features MLP on same plays", "0.4473", "R15")]})

    # ---- no-market JEPAs (D58), 3 seeds, tuned-MLP readout (R22)
    nm = jl(f"{R}/eval/mlp_probe_grid_nomarket.json") or {"ckpts": {}}
    def nm_res(tags):
        rows = [nm["ckpts"].get(t) for t in tags]
        rows = [r for r in rows if r]
        if not rows:
            return []
        out = [("Tuned-MLP readout, val 2023, per seed", ", ".join(f4(r["val"]["mlp_z"]) for r in rows), "R22")]
        if all(r.get("test") for r in rows):
            out.append(("Tuned-MLP readout, test 2024–25, per seed", ", ".join(f4(r["test"]["models"]["mlp_z"]["log_loss"]) for r in rows), "R22"))
            out.append(("No-market features MLP on the same plays (val / test)", f'{f4(rows[0]["val"]["mlp_features"])} / {f4(rows[0]["test"]["models"]["mlp_features"]["log_loss"])}', "R22"))
        return out
    for cid, name, pat, summ in (
            ("jepa_ema_nomarket", "JEPA latent, EMA, no IDs, no market", "ema_s{}_noplay_noteam_novegas_lam1.0_m0.996",
             "The current JEPA: EMA anti-collapse, no team/player identity, spread/total zeroed (D58). Roughly ties an untrained encoder."),
            ("jepa_sigreg_nomarket", "JEPA latent, SIGReg, no IDs, no market", "sigreg_s{}_noplay_noteam_novegas_lam1.0",
             "SIGReg anti-collapse, no identity, no market inputs. Worse than untrained on 3/3 seeds with the tuned readout.")):
        tags = [pat.format(i) for i in range(3)]
        c = jepa_card(cid, name, tags, summ, nm_res(tags))
        if c:
            cards.append(c)
    c = jepa_card("jepa_untrained_nomarket", "JEPA latent, untrained, no market (control)", ["rand_init_nomarket"],
                  "Same architecture with random weights and no market inputs: the bar any pretraining must beat.", nm_res(["rand_init_nomarket"]))
    if c:
        cards.append(c)

    # ---- S5 v2 ladder (D59, D62, D65): one card per arm, val 2023 only (R24)
    S5 = ("Causal transformer over plays, 4 layers × 256 wide, 4 heads, dropout 0.3, + a learned home/away flip-flag embedding. "
          "Heads: home win (BCE at every token), final margin (81 classes), next-play yards (7 bins) and turnover/TD/FG events (multitask). ")
    arms = [("s5_base", "S5 v2 transformer · no market, no team state", "", "Ladder rung 1."),
            ("s5_clock", "S5 v2 transformer · + clock features", "_clock", "Ladder rung 2 (not adopted: no gain)."),
            ("s5_state", "S5 v2 transformer · + team/QB state, ⅔ carryover", "_state", "Ladder rung 3A: the current best no-market model on validation (SOTA candidate)."),
            ("s5_state_resetteam", "S5 v2 transformer · team state reset each season", "_state_resetteam", "Carryover variant B (D62)."),
            ("s5_state_resetall", "S5 v2 transformer · team + QB state reset each season", "_state_resetall", "Carryover variant C (D62)."),
            ("s5_jepa_init", "S5 v2 transformer · rung 3A initialised from the no-market EMA JEPA", "_init_state", "Ladder rung 4 (not adopted: ties rung 3A)."),
            ("h_win0", "Window MLP k=0 · this play only (rung-3A inputs)", "_state_win0", "History ablation (D67): no access to earlier tokens."),
            ("h_win1", "Window MLP k=1 · + previous token (rung-3A inputs)", "_state_win1", "History ablation (D67)."),
            ("h_win4", "Window MLP k=4 · + last 4 tokens (rung-3A inputs)", "_state_win4", "History ablation (D67)."),
            ("h_win16", "Window MLP k=16 · + last 16 tokens (rung-3A inputs)", "_state_win16", "History ablation (D67)."),
            ("h_gru", "GRU · 2 layers over the game (rung-3A inputs)", "_state_gru", "History ablation (D67): recurrent instead of attention."),
            ("s5_state_inj", "S5 v2 transformer · rung 3A + in-game injury state", "_state_inj", "D68 ablation: players currently out by position group (parsed from play text, 2005+) and QB changed. Worse on 3/3 seeds; dropped (R29)."),
            ("s5_state_px", "S5 v2 transformer · rung 3A + previous-play penalty/play-call extras", "_state_px", "D69 ablation: signed penalty yards, side flagged, nullified/declined, category, previous shotgun/no-huddle/dropback/scramble/air yards. Worse on 3/3 seeds; dropped (R30).")]
    for cid, name, arm, summ in arms:
        runs = [jl(f"{R}/eval/ladder_v2_s{i}_mt_flip_novegas{arm}_cos.json") for i in range(3)]
        runs = [r for r in runs if r]
        if not runs:
            continue
        inp = "Play-token sequence, spread/total zeroed (D58)"
        if "state" in arm or arm.startswith("_state_"):
            inp += "; + per-play current team/QB state: Elo difference, 8 team-rate differences, 4 QB differences, QB-known flag, clock features"
            inp += {"_state": " (⅔ offseason carryover)", "_state_resetteam": " (team ratings reset to league average each season)",
                    "_state_resetall": " (team and QB reset each season)", "_init_state": " (⅔ carryover)"}.get(arm, "")
        elif arm == "_clock":
            inp += "; + clock-stopped proxy features"
        cards.append({"id": cid, "name": name, "kind": "Deep supervised (sequence)", "summary": summ,
                      "arch": ({"_state_win0": "MLP on the current token only (no sequence): ", "_state_gru": "2-layer GRU (256) over the play sequence instead of attention: "}.get(arm)
                               or (f"MLP on the current token and the previous {arm[10:]} tokens, concatenated (causal window): " if arm.startswith("_state_win") else "")) + S5 + ("Encoder initialised from <code>ema_s{seed}_noplay_noteam_novegas_lam1.0_m0.996</code>, lr 1e-4." if "init" in arm else ""),
                      "inputs": inp + ".",
                      "training": "1999–2022 (6,404 games); home/away flip augmentation p=0.5; AdamW 3e-4, cosine decay over 30 epochs, early stopping on 2023 with patience 8 (D65); about 3.2M parameters used.",
                      "code": "<code>scripts/train_sup2.py</code>, <code>scripts/build_state_seq.py</code>, <code>nflwm/strength.py</code>",
                      "config": [("Seeds", ", ".join(str(r["args"]["seed"]) for r in runs)),
                                 ("Epochs run", ", ".join(str(len(r["train_log"])) for r in runs))],
                      "results": [("Validation 2023 log loss per seed (best epoch)", ", ".join(f4(r["best_val_ll"]) for r in runs), "R24"),
                                  ("Mean", f4(st.mean(r["best_val_ll"] for r in runs)), "R24"),
                                  ("Test", "not yet scored: one pre-registered test at the end (D71)", "D71")]})
    # ---- round 15 (D72): four rolling validation seasons
    import site_cv as SCV
    D = SCV.data()
    def r4(d, rid):
        return [(f"Validation {y} (trained on seasons before {y})", f4(d[y]), rid) for y in SCV.FOLDS if y in d] + \
               ([("Mean of 4 seasons", f4(st.mean(d.values())), rid)] if len(d) == 4 else [])
    extra = [("mlp_state", "Small MLP · no market + team/QB state (_qbg)", "Feature model", "The comparison bar for the simple and JEPA pools.",
              "2-layer MLP (width and dropout from an 8-config grid chosen on each validation season).", "18 no-market hand features + 16 team/QB state differences (⅔ carryover, trick-play QB fix).", D["mlp_state"], "R35, R39", "<code>scripts/mlp_state.py</code>"),
             ("mlp_sub", "Small MLP · + team/QB state + strict submodel features (D73)", "Feature model", "Stacked model: 11 features from gradient-boosted submodels that see nothing about the current play.",
              "Same MLP grid.", "As above + pass probability, expected yards, series conversion, drive outcome (5 classes), expected drive points; out-of-fold for training seasons.", D["mlp_sub"], "R39", "<code>scripts/subfeatures.py</code>, <code>scripts/mlp_state.py</code>"),
             ("s5_w128", "S5 v2 transformer 128×2 (team/QB state)", "Deep supervised (sequence)", "Size sweep (D70) on four seasons.",
              "Causal transformer, 2 layers × 128, same heads and recipe as S5 v2.", "Play tokens + team/QB state (_qbg).", D["tf128"], "R36", "<code>scripts/train_sup2.py</code>"),
             ("s5_w64", "S5 v2 transformer 64×1 (team/QB state)", "Deep supervised (sequence)", "Size sweep (D70): too small.",
              "Causal transformer, 1 layer × 64.", "Play tokens + team/QB state (_qbg).", D["tf64"], "R36", "<code>scripts/train_sup2.py</code>"),
             ("jepa_state_all", "JEPA latent · EMA + team/QB state, horizons 1…32", "JEPA", "JEPA given team/QB strength in every token.",
              "EMA JEPA (4 × 256 causal encoder + MLP predictor), no IDs, no market, + 16 state inputs; frozen, tuned-MLP readout.", "Play tokens + team/QB state (_qbg).", D["j_all"], "R37, R38", "<code>scripts/train_jepa.py</code>, <code>scripts/mlp_probe.py</code>"),
             ("jepa_state_k124", "JEPA latent · EMA + team/QB state, horizons 1, 2, 4 (JEPA candidate)", "JEPA", "Short prediction horizons; the JEPA candidate for the final test.",
              "As above with prediction horizons k ∈ {1, 2, 4} plays only.", "Play tokens + team/QB state (_qbg).", D["j_k124"], "R37, R38", "<code>scripts/train_jepa.py</code>, <code>scripts/mlp_probe.py</code>")]
    for cid, name, kind, summ, arch, inp, d, rid, code in extra:
        if d:
            cards.append({"id": cid, "name": name, "kind": kind, "summary": summ, "arch": arch, "inputs": inp,
                          "training": "Four rolling folds: each trained on 1999 → season before the validation year; validation only (D72).",
                          "code": code, "results": r4(d, rid)})
    for c in cards:  # add the four-season results to the existing per-play / GRU / transformer cards
        k = {"h_win0": "k0", "h_win1": "k1", "h_gru": "gru", "s5_state": "tf"}.get(c["id"])
        if k and D[k]:
            c["results"] = c["results"] + r4(D[k], "R36")
    # D79: call-conditioned versions of the final models (counterfactuals only)
    sup = {a_: [jl(f"{R}/analysis/cf_sup_v2_s{i}_mt_flip_novegas_state_qbg_{a_}_cos_call.json") for i in range(3)] for a_ in ("gru", "win0")}
    for a_, cid, name in (("gru", "cf_gru_call", "GRU + play-call heads (counterfactuals)"), ("win0", "cf_win0_call", "Per-play network + play-call heads (counterfactuals)")):
        rs = [r for r in sup[a_] if r]
        if not rs:
            continue
        cards.append({"id": cid, "name": name, "kind": "Counterfactual model",
                      "summary": "The final-candidate recipe retrained with heads that take the play call, used only to ask 'what if they had called X?'. Not causal: calls respond to defensive looks the model cannot see.",
                      "arch": ("Same encoder as the final " + ("GRU" if a_ == "gru" else "per-play network") + ". The call for play t (type, run gap, direction, pass depth, shotgun; no player identity) "
                               "is embedded and added to the pre-snap encoding after the causal encoder; a 2-layer MLP feeds heads for the final result, and touchdown, turnover, field goal and yards on play t. The pre-snap win head never sees the call."),
                      "inputs": "As the final candidate (no market, team/QB state, QB gate, ⅔ carry), plus the play-t call for the call heads only",
                      "training": "1999–2022, early stopping on 2023, 3 seeds, multitask + flip + cosine schedule (D78 recipe), call-head losses weighted 0.5.",
                      "code": "<code>scripts/train_sup2.py --call_head</code>, <code>scripts/cf_sup.py</code>",
                      "results": [(f"seed {r['tag'][4]}: TD log-loss cut vs shuffled call (2023)", f"{r['validation']['td_ll_cut_pct']:.1f}%", "R43") for r in rs]
                                 + [(f"seed {r['tag'][4]}: goal-line run − pass ΔWP (2024–25)", f"{100 * r['goal_line']['mean_dWP_run_minus_pass']:+.2f} pts", "R43") for r in rs]})
    jr = [jl(f"{R}/analysis/cf_ema_s{i}_act_noplay_k1-2-4_noteam_mdn8_novegas_state_qbg_lam1.0_m0.996_all.json") for i in range(3)]
    jr = [r for r in jr if r]
    if jr:
        cards.append({"id": "cf_jepa_act", "name": "JEPA + state + play-call mixture predictor (counterfactuals)", "kind": "Counterfactual model",
                      "summary": "The final JEPA configuration with a predictor that takes the play call and samples 64 possible next states (8-component mixture).",
                      "arch": "Causal transformer 256 × 4 encoder, EMA target (0.996), horizons 1, 2, 4; predictor gets the call embedding (no player identity: carrier, target and passer zeroed); linear WP probe on the latent.",
                      "inputs": "As the final JEPA (no market, no team/player identity, team/QB state), plus the play-t call",
                      "training": "1999–2022, 30 epochs, 3 seeds.",
                      "code": "<code>scripts/train_jepa.py --action --mdn 8 --no_players</code>, <code>scripts/counterfactual.py</code>",
                      "results": [(f"seed {i}: next-state error cut vs shuffled call (2023)", f"{r['validation']['action_mse_reduction_pct']:.1f}%", "R43") for i, r in enumerate(jr)]
                                 + [(f"seed {i}: goal-line run − pass ΔWP (2024–25)", f"{100 * r['goal_line']['mean_dWP_run_minus_pass']:+.2f} pts", "R43") for i, r in enumerate(jr)]})
    return cards


STATUS = {  # D76 pools; everything not listed is superseded by the no-market / current-state rules
    "h_win0": "final candidate", "h_gru": "final candidate", "jepa_state_k124": "final candidate",
    "cf_gru_call": "counterfactual", "cf_win0_call": "counterfactual", "cf_jepa_act": "counterfactual",
    "s5_state": "tied, not chosen", "h_win1": "validated", "mlp_state": "baseline", "mlp_sub": "validated", "s5_w128": "validated",
    "s5_w64": "dropped", "jepa_state_all": "validated", "jepa_ema_nomarket": "validated",
    "mlp_novegas": "baseline", "s5_base": "baseline", "jepa_untrained_nomarket": "baseline", "spread_only": "baseline", "elo_pregame": "baseline",
    "s5_clock": "dropped", "s5_state_resetteam": "dropped", "s5_state_resetall": "dropped", "s5_jepa_init": "dropped",
    "s5_state_inj": "dropped", "s5_state_px": "dropped", "h_win4": "dropped", "h_win16": "dropped", "jepa_sigreg_nomarket": "dropped"}
FAMILY = [("Feature models and simple references", ("Feature model", "Reference")),
          ("Supervised networks: per-play and sequence", ("Deep supervised", "Deep supervised (sequence)")),
          ("JEPA latents", ("JEPA",)),
          ("External models and markets", ("External reference",))]


def status_of(c):
    if c["id"] in STATUS:
        return STATUS[c["id"]]
    if c["kind"] == "External reference":
        return "reference"
    if c["id"].startswith("act"):
        return "case study"
    return "superseded"


def render(cards, head, src):
    groups = []
    for title, kinds in FAMILY:
        cs = [c for c in cards if c["kind"] in kinds]
        if cs:
            groups.append((title, cs))
    seen = {c["id"] for _, cs in groups for c in cs}
    rest = [c for c in cards if c["id"] not in seen]
    if rest:
        groups.append(("Other", rest))
    jump = ('<nav class="jump">' + " · ".join(f'<a href="#fam{i}">{t}</a> ({len(cs)})' for i, (t, cs) in enumerate(groups)) + "</nav>"
            '<p class="muted">Tags: <span class="tag t-final-candidate">final candidate</span> goes to the final test (D78) · <span class="tag t-validated">validated</span> four-season results, not chosen · <span class="tag t-tied,-not-chosen">tied, not chosen</span> · '
            '<span class="tag t-baseline">baseline</span> comparison bar · <span class="tag t-dropped">dropped</span> tested, did not help · '
            '<span class="tag t-superseded">superseded</span> earlier phase (market inputs or identity embeddings) · '
            '<span class="tag t-reference">reference</span> external · <span class="tag t-case-study">case study</span></p>')
    html = jump
    for i, (title, cs) in enumerate(groups):
        html += f'<h2 id="fam{i}">{title}</h2>' + _render_cards(cs)
    return html


def _render_cards(cards):
    out = []
    for c in cards:
        cfg = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in c.get("config", []))
        res = "".join(f"<li>{lab}: <b>{val}</b> <span class=\"muted\">({rs})</span></li>" for lab, val, rs in c["results"])
        out.append(f'<article class="card" id="{c["id"]}"><div class="kind">{c["kind"]} <span class="tag t-{status_of(c).replace(' ', '-')}">{status_of(c)}</span></div><h3>{c["name"]}</h3>'
                   f'<p>{c["summary"]}</p><dl><dt>Architecture</dt><dd>{c["arch"]}</dd>{cfg}'
                   f'<dt>Inputs</dt><dd>{c["inputs"]}</dd><dt>Training</dt><dd>{c["training"]}</dd>'
                   + (f'<dt>Readout</dt><dd>{c["readout"]}</dd>' if c.get("readout") else "")
                   + f'<dt>Code</dt><dd>{c["code"]}</dd></dl><h4>Results</h4><ul class="res">{res}</ul></article>')
    return '<div class="cards">' + "".join(out) + "</div>"
