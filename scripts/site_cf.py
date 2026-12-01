"""Football IQ · Counterfactuals section built on the final models (D79), with the earlier models (R8, R17) folded below.

Reads results/analysis/cf_sup_*_call.json (GRU and per-play network with call heads), the call-conditioned JEPA files
cf_ema_s*_act_noplay_..._all.json, and cf_strata.json (pass-propensity strata, D84) when present.
"""
import json
import os

R = "results"
SUP = {a: [f"{R}/analysis/cf_sup_v2_s{i}_mt_flip_novegas_state_qbg_{a}_cos_call.json" for i in range(3)] for a in ("gru", "win0")}
JEPA = [f"{R}/analysis/cf_ema_s{i}_act_noplay_k1-2-4_noteam_mdn8_novegas_state_qbg_lam1.0_m0.996_all.json" for i in range(3)]
ACT_SUP, ACT_J = "actual: short pass right (shotgun)", "actual: Wilson short pass right (shotgun)"


def _jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def section(mcard, table, lynch_graphic, keymap, old_html):
    sup = {a: [x for x in map(_jl, fs) if x] for a, fs in SUP.items()}
    jep = [x for x in map(_jl, JEPA) if x]
    if not (sup["gru"] or sup["win0"]):
        return old_html
    strata = _jl(f"{R}/analysis/cf_strata.json")
    sname = {"gru": ("GRU", "cf_gru_call"), "win0": ("per-play network", "cf_win0_call")}
    runs = [(sname[a][0], sname[a][1], i, r) for a in ("gru", "win0") for i, r in enumerate(sup[a])]
    pct = lambda x: f"{100 * x:+.2f}"

    # ---- Lynch graphic: P(TD), P(turnover) from the supervised heads; ΔWP across every model and seed
    ent, dw = {}, {}
    for _, _, _, r in runs:
        for name, v in r["lynch"]["counterfactuals"].items():
            k = keymap.get(name)
            if k:
                ent.setdefault(k, {"ptd": [], "pto": []})
                ent[k]["ptd"].append(v["p_td"])
                ent[k]["pto"].append(v["p_turnover"])
                dw.setdefault(k, []).append(100 * v["d_wp_vs_actual"])
    for r in jep:
        for name, v in r["lynch"]["counterfactuals"].items():
            k = keymap.get(name)
            if k:
                dw.setdefault(k, []).append(100 * v["delta_vs_actual_k1"])
    g_ent = {k: {"ptd": sum(v["ptd"]) / len(v["ptd"]), "pto": sum(v["pto"]) / len(v["pto"]),
                 "dwp": (sum(dw[k]) / len(dw[k]), min(dw[k]), max(dw[k]))} for k, v in ent.items()}
    act = [r["lynch"]["counterfactuals"][ACT_SUP] for _, _, _, r in runs]
    actual = {"ptd": sum(a["p_td"] for a in act) / len(act), "pto": sum(a["p_turnover"] for a in act) / len(act)}
    n_models = len(runs) + len(jep)
    graphic = lynch_graphic(g_ent, f"Models: the GRU and per-play network with play-call heads{' and the call-conditioned JEPA' if jep else ''}, {n_models} runs (3 seeds each); touchdown and turnover chances come from the two supervised models.", actual)

    # ---- goal-line pool
    gl = []
    for lab, cid, i, r in runs:
        g = r["goal_line"]
        gl.append([mcard(f"{lab} · seed {i}", cid), f'{pct(g["mean_dWP_run_minus_pass"])} [{pct(g["ci95_dWP_run_minus_pass"][0])}, {pct(g["ci95_dWP_run_minus_pass"][1])}]',
                   f'{pct(g["mean_dPTD_run_minus_pass"])}', f'{pct(g["mean_dPTO_run_minus_pass"])}'])
    for i, r in enumerate(jep):
        g = r["goal_line"]
        gl.append([mcard(f"JEPA · seed {i}", "cf_jepa_act"), f'{pct(g["mean_dWP_run_minus_pass"])} [{pct(g["ci95"][0])}, {pct(g["ci95"][1])}]', "–", "–"])
    gl_html = table(["model", "ΔWP run − pass (pts) [95% CI]", "ΔP(TD) on the play (pts)", "ΔP(turnover) on the play (pts)"], gl)
    st_html = ""
    if strata:
        rows = []
        for name, v in strata["models"].items():
            lab = ("GRU" if "_gru_" in name else "per-play network" if "_win0_" in name else "JEPA") + f" · seed {name[4] if name.startswith('v2_') else name[5]}"
            f = lambda s: (f'{s["mean_dwp_pts"]:+.2f} [{s["ci95_pts"][0]:+.2f}, {s["ci95_pts"][1]:+.2f}] <span class="muted">n={s["n_snaps"]}</span>' if s.get("n_snaps") else "–")
            rows.append([lab, f(v["all"]), f(v["mixed"]), f(v.get("mixed_narrow_35_65", {})), f(v["pass_heavy"]), f(v["run_heavy"])])
        st_html = ("<h3>Only where both calls are realistic (pre-registered strata)</h3>"
                   "<p>Snaps split by the strict pre-snap pass submodel's P(pass) (trained 1999–2022, so out of sample here). The headline is the 0.25–0.75 band; 0.35–0.65 is a secondary check.</p>"
                   + table(["model", "all snaps", "P(pass) 0.25–0.75", "0.35–0.65", "pass-heavy (&gt; 0.75)", "run-heavy (&lt; 0.25)"], rows))

    # ---- validation and calibration
    val = []
    for lab, cid, i, r in runs:
        v, g = r["validation"], r["goal_line"]
        val.append([mcard(f"{lab} · seed {i}", cid), f'{v["td_ll_cut_pct"]:.0f}%', f'{v["turnover_ll_cut_pct"]:.0f}%',
                    f'{v["q_win_ll_true_call"]:.4f} / {v["q_win_ll_shuffled_call"]:.4f}',
                    f'{100 * g["actual_run"]["model_ptd_given_actual_call"]:.0f}% vs {100 * g["actual_run"]["td_rate"]:.0f}%',
                    f'{100 * g["actual_pass"]["model_ptd_given_actual_call"]:.0f}% vs {100 * g["actual_pass"]["td_rate"]:.0f}%'])
    val_html = table(["model", "TD log loss cut (true vs shuffled call)", "turnover log loss cut", "win log loss, true / shuffled call",
                      "goal-line runs: P(TD) model vs actual", "goal-line passes: P(TD) model vs actual"], val)
    if jep:
        val_html += table(["model", "next-state error cut vs shuffled call", "corr(predicted, actual next WP)"],
                          [[mcard(f"JEPA · seed {i}", "cf_jepa_act"), f'{r["validation"]["action_mse_reduction_pct"]:.1f}%', f'{r["validation"]["corr_wp_pred_vs_actual_next"]:.2f}'] for i, r in enumerate(jep)])

    return ('<h2 id="counterfactuals">Counterfactuals: what if they had called something else?</h2>'
            "<p><b>How it works.</b> Our final models, retrained so they can also take the play call: type, run gap, direction, pass depth and shotgun or under center. "
            "In the GRU and per-play network the call enters <i>after</i> the encoder has read the game, and small heads predict the touchdown, turnover, field goal and yards on that play, plus the final result. "
            "The JEPA's predictor samples 64 possible next states for a given call. Swapping the call answers \"what if they had called X here?\".</p>"
            "<p><b>What this is not:</b> a causal estimate. Teams choose calls against defensive looks the models cannot see. And with no player identity, no model knows it is Lynch carrying the ball: "
            "a call means \"a run up the middle by this Seattle team, in this game state, with these team and QB ratings\". Code: <code>scripts/cf_sup.py</code>, <code>scripts/counterfactual.py</code> (D79, D84).</p>"
            "<h3>The Lynch call</h3>" + graphic
            + "<p><b>Reading it.</b> Every model and seed agrees on one thing: a run carried about 2–4× less turnover risk than the pass Seattle threw. "
              "They do not agree on touchdowns or on the overall swing in win probability, which ranges widely and flips sign between models and seeds. "
              "The final-result head barely reacts to the call (its log loss is almost the same with a shuffled call), so the win-probability column is the least reliable; touchdown and turnover chances on the play are the models' clearer signal. "
              "2014 is a training season, so this play is a case study, not a test.</p>"
            + "<h3>All goal-line snaps, 2024–25</h3><p>Every goal-to-go snap with 2 or fewer yards to go (downs 1–3), run (up the middle, under center) vs short pass (middle, shotgun), from the offense's side. Paired game bootstrap.</p>"
            + gl_html
            + "<p><b>Reading it.</b> Across models and seeds the run − pass swing in win probability stays under 1 point, the same small-or-no-difference picture as the earlier models. "
              "Runs consistently carry lower turnover risk; whether they score more often depends on the model.</p>"
            + st_html
            + "<h3>Do the models use the call? (2023) And are they calibrated where it matters? (2024–25)</h3>" + val_html
            + "<p>The call cuts touchdown and turnover log loss on the play by a large margin, so the models do use it. Calibration on goal-line snaps compares the model's average P(TD) for the call actually made with how often it actually scored. "
              "Runs are called where scoring is easier, which is part of why model and actual rates differ.</p>"
            + '<p class="src">Source: <code>results/analysis/cf_sup_*_call.json</code>, <code>cf_ema_s*_act_noplay_*_all.json</code>, <code>cf_strata.json</code> (D79, D84; R43)</p>'
            + '<details class="fold"><summary>Earlier models (R8, R17): with market inputs and player identity</summary>' + old_html + "</details>")
