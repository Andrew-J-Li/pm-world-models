"""Four-fold rolling-validation sections for the site (D72; R33-R39). Reads results/eval/*_cv*.json."""
import glob
import json
import os
import re
import statistics as st

R = "results"
FOLDS = ("2020", "2021", "2022", "2023")


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def f4(x):
    return f"{x:.4f}"


def ladder(arm):
    out = {}
    for f in glob.glob(f"{R}/eval/ladder_v2_s*_mt_flip_novegas_state_qbg{arm}_cos_cv*.json"):
        out[re.search(r"_cv(\d{4})\.json$", f).group(1)] = jl(f)["best_val_ll"]
    return out


def mlp_arm(prefix, key):
    out = {}
    for y in FOLDS:
        r = jl(f"{R}/eval/{prefix}_cv{y}.json")
        if r and key in r["arms"]:
            out[y] = r["arms"][key]["val_mean"]
    return out


def jepa(kind):
    out = {}
    for f in glob.glob(f"{R}/eval/mlp_probe_grid_3ckpts_*_cv20??.json"):
        y = re.search(r"_cv(\d{4})\.json$", f).group(1)
        for k, v in jl(f)["ckpts"].items():
            arm = "none" if "state" not in k else ("k124" if "k1-2-4" in k else "kall")
            if arm == kind:
                out[y] = v["val"]["mlp_z"]
    return out


def diff_stats(a, b):
    ys = [y for y in FOLDS if y in a and y in b]
    d = [a[y] - b[y] for y in ys]
    if len(d) < 2:
        return None
    return st.mean(d), st.stdev(d) / len(d) ** 0.5, sum(x < 0 for x in d), len(d)


def table(cols, rows, hl=(), cls=""):
    h = "".join(f"<th>{c}</th>" for c in cols)
    b = "".join(f'<tr{" class=hl" if i in hl else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for i, r in enumerate(rows))
    return f'<div class="tablewrap {cls}"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def pool_table(rows, ref, mcard):
    """rows: (card_id, label, dict fold->val). Δ vs ref dict."""
    out = []
    for cid, lab, d in rows:
        if len(d) < 4:
            continue
        ds = diff_stats(d, ref) if d is not ref else None
        out.append([mcard(lab, cid)] + [f4(d[y]) for y in FOLDS] + [f4(st.mean(d[y] for y in FOLDS)),
                    "ref." if ds is None or d is ref else f"{ds[0]:+.4f} ±{ds[1]:.4f}<br><small>{ds[2]}/{ds[3]} seasons better</small>"])
    return out


def data():
    D = {"k0": ladder("_win0"), "k1": ladder("_win1"), "gru": ladder("_gru"), "tf": ladder(""), "tf128": ladder("_w128l2"),
         "tf64": ladder("_w64l1"), "mlp": mlp_arm("mlp_state_sub", "feat"), "mlp_state": mlp_arm("mlp_state_sub", "feat+state(qbg)"),
         "mlp_sub": mlp_arm("mlp_state_sub", "feat+state(qbg)+sub"), "j_none": jepa("none"), "j_all": jepa("kall"), "j_k124": jepa("k124")}
    D["carry"] = {lab: mlp_arm("mlp_state_carry", key) for lab, key in (("½", "_qbg_c50"), ("⅔ (kept)", "feat+state(qbg)"), ("¾", "_qbg_c75"),
                                                                        ("1 (full)", "_qbg_c100"), ("roster-fitted ≈0.43", "_qbg_roster"))}
    D["gbm"] = {y: (jl(f"{R}/eval/wp_gbm_cv{y}.json") or {}).get("arms", {}) for y in FOLDS}
    return D


def winprob_section(mcard):
    D = data()
    if len(D["gru"]) < 4:
        return ""
    head = ["model"] + list(FOLDS) + ["mean", "Δ vs ref."]
    simple = pool_table([("mlp_novegas", "small MLP · hand features", D["mlp"]), ("mlp_state", "small MLP · + team/QB state (reference)", D["mlp_state"]),
                         ("mlp_sub", "small MLP · + state + submodel features", D["mlp_sub"]), ("h_win0", "<b>per-play network (k=0) · candidate</b>", D["k0"])],
                        D["mlp_state"], mcard)
    seq = pool_table([("h_win0", "per-play network k=0 (reference, no history)", D["k0"]), ("h_win1", "window · + previous play", D["k1"]),
                      ("h_gru", "<b>GRU 2×256 · candidate</b>", D["gru"]), ("s5_state", "transformer 256×4", D["tf"]),
                      ("s5_w128", "transformer 128×2", D["tf128"]), ("s5_w64", "transformer 64×1", D["tf64"])], D["k0"], mcard)
    jep = pool_table([("mlp_state", "small MLP · + team/QB state (reference)", D["mlp_state"]), ("jepa_ema_nomarket", "JEPA · no state", D["j_none"]),
                      ("jepa_state_all", "JEPA + state · horizons 1…32", D["j_all"]), ("jepa_state_k124", "<b>JEPA + state · horizons 1, 2, 4 · candidate</b>", D["j_k124"])],
                     D["mlp_state"], mcard)
    return ("<h2>Four validation seasons: choosing the three candidates</h2>"
            "<p>After the external audit (D72), every shortlisted model was refit four times, each time trained only on seasons before its validation season (2020, 2021, 2022, 2023; about 1,100 games instead of 285). "
            "Differences are taken within each season, then averaged, because seasons differ a lot in difficulty (2022 is hard for every model, including nflfastR). Ties within one standard error go to the simpler model (D72).</p>"
            "<h3>Simple models (one snap, no game history)</h3>" + table(head, simple, cls="cv4")
            + "<p>Team/QB strength is the big gain (−0.021 vs hand features). Strictly pre-snap submodel features add a small, consistent −0.0014 (4/4 seasons). "
              "The per-play network with the transformer's multitask + flip recipe is best (−0.0041, 4/4) and is the <b>simple candidate</b>.</p>"
            "<h3>Sequence models (use earlier plays)</h3>" + table(head, seq, cls="cv4")
            + "<p><b>Game history does help</b>: the transformer and the GRU beat the per-play network in all four seasons by about 0.004. "
              "This reverses the 2023-only screening (where they looked tied), which is exactly why selection moved to four seasons. "
              "The transformer and GRU tie (0.0005 apart, within one standard error), so the simpler <b>GRU is the sequence candidate</b>.</p>"
            "<h3>JEPA (frozen self-supervised latent + tuned readout)</h3>" + table(head, jep, cls="cv4")
            + "<p>Giving the JEPA team/QB strength helps it a lot, and short prediction horizons help a little; that version is the <b>JEPA candidate</b>. "
              "It still trails a plain MLP on the same inputs by about 0.005: self-supervised pretraining adds nothing beyond its inputs (R38).</p>"
            '<p class="src">Source: <code>results/eval/ladder_*_cv*.json</code>, <code>mlp_state_sub_cv*.json</code>, <code>mlp_probe_grid_3ckpts_*_cv*.json</code> (R36, R38, R39)</p>')


def carry_section():
    D = data()
    rows = []
    for lab, d in D["carry"].items():
        if len(d) == 4:
            rows.append([lab] + [f4(d[y]) for y in FOLDS] + [f4(st.mean(d.values()))])
    if not rows:
        return ""
    return ("<h3>How much of last season should carry over? (four seasons, D74)</h3>"
            + table(["carryover", "2020", "2021", "2022", "2023", "mean"], rows, hl=(1,))
            + "<p>Fixed carry of ½, ⅔, ¾ and 1, and a roster-based carry (the share of last season's non-QB production still on the roster), compared with the small MLP on four validation seasons. "
              "All are within 0.0017 of each other and the preferred value changes from season to season; full carry is best on average by 0.0009, inside one standard error. "
              "By the rule fixed in advance, ⅔ stays. Roster continuity does not predict how much a team's strength persists (fitted weight ≈ 0).</p>"
              '<p class="src">Source: <code>results/eval/mlp_state_carry_cv*.json</code> (R34, R35)</p>')


def gbm_sentence():
    D = data()["gbm"]
    if not all(D.values()):
        return ""
    def m(arm):
        return st.mean(D[y][arm]["val_log_loss"] - D[y]["base"]["val_log_loss"] for y in FOLDS)
    return (f"<p><b>Is the loss just memorisation?</b> A gradient-boosted model that cannot single out games (at least 2,000 plays per leaf) gets at most "
            f"{abs(m('+both')):.4f} from injury and play-call information together over four seasons (injury alone {m('+inj'):+.4f}, play calls alone {m('+px'):+.4f}), "
            "within season-to-season noise. The information is real but weak, so it stays out of the final models (R33).</p>")


def jepa_static_section():
    rows = []
    for f in sorted(glob.glob(f"{R}/jepa/ema_s*_cv2021.json")):
        r = jl(f)
        e = [x for x in r["epochs"] if "probe_val" in x][-1]["probe_val"]
        name = "no state" if "state" not in f else ("+ state, horizons 1, 2, 4" if "k1-2-4" in f else "+ state, horizons 1…32")
        stat = [v for k, v in e.items() if k.startswith("r2_static_")]
        rows.append([name, f'{e.get("r2_home_yardline_100", 0):.3f}', f'{e.get("r2_down", 0):.3f}', f'{e.get("r2_home_score_diff", 0):.3f}',
                     f"{min(stat):.3f}–{max(stat):.3f}" if stat else "–"])
    if not rows:
        return ""
    return ("<h3>Does the JEPA take the static-rating shortcut? (2021 fold)</h3>"
            + table(["JEPA", "field position R²", "down R²", "score R²", "team/QB ratings R²"], rows)
            + "<p>With team/QB ratings in its input, the latent encodes those constant-within-game numbers almost perfectly, and its hold on fast-changing play state loosens "
              "(field position 0.99 → 0.95, down 0.99 → 0.95). Short horizons recover part of it. This is the shortcut an auditor predicted: constant inputs are cheap to predict. "
              "Win probability still improves with the ratings (R37).</p>")


def final_section(mcard, hrows):
    r = jl(f"{R}/eval/final_test.json")
    if not r:
        return ""
    lab = {"sequence": ("GRU · sequence candidate", "h_gru", "jepa"), "simple": ("per-play network · simple candidate", "h_win0", "v"),
           "jepa": ("JEPA + team/QB state · JEPA candidate", "jepa_state_k124", "bad"), "baseline": ("no-market hand-feature MLP · comparator", "mlp_novegas", "nv"),
           "nflfastR_wp": ("nflfastR WP · descriptive", "nflfastr_wp", "nv"), "nflfastR_vegas_wp": ("nflfastR Vegas WP · uses the closing line", "nflfastr_vegas", "ref")}
    nice = {"simple": "simple", "sequence": "sequence", "jepa": "JEPA", "baseline": "comparator"}
    html = "<h3>Results: run once, on the same plays for every row</h3>"
    for sp, title in (("2024-25", "2024–25 test (primary)"), ("2026", "2026 weeks 1–12 (prospective: never used to fit or select anything)")):
        x = r["splits"][sp]
        rows = sorted(((mcard(lab[k][0], lab[k][1]), f'accuracy {v["acc"]:.1%} · ECE {v["ece"]:.3f}', v["log_loss"], lab[k][2]) for k, v in x["metrics"].items()), key=lambda t: t[2])
        ref = min(t[2] for t in rows)
        comps = [[f'{nice[c["a"]]} − {nice[c["b"]]}', f'{c["diff_a_minus_b"]:+.4f}', f'[{c["ci95"][0]:+.4f}, {c["ci95"][1]:+.4f}]',
                  f'{c["p_holm"]:.3f}', "yes" if c["significant_holm_0.05"] else "no"] for c in x["comparisons"]]
        html += (f"<h4>{title}: {x['n_games']} games, {x['n_plays']:,} plays</h4>" + "<figure>" + hrows(rows, ref, 0.045) + "</figure>"
                 + table(["comparison", "Δ log loss", "95% CI", "p (Holm)", "significant"], comps))
    html += ("<p><b>What it shows.</b> Without any market input, current team/QB strength plus a dense multitask training recipe cut log loss by 0.023–0.028 against the hand-feature baseline, "
             "significant on 2024–25 and the same size on 2026 (too few games there to survive the correction). Game history adds a further 0.005 (GRU vs per-play network), significant on 2024–25. "
             "The JEPA candidate is indistinguishable from the per-play network and does not clear the corrected bar against the baseline. "
             "<b>Every no-market model still trails nflfastR's Vegas-anchored model</b> (by 0.012 for the GRU on 2024–25): the closing line still knows something our team and QB ratings do not.</p>"
             '<p class="src">Source: <code>results/eval/final_test.json</code>, <code>final_preds_*.parquet</code> (<code>scripts/eval_final.py</code>, D78, R40)</p>')
    return html


def markets_final_section(mcard):
    r = jl(f"{R}/eval/final_markets_2026.json")
    if not r:
        return ""
    lab = {"kalshi_candle": "Kalshi mid (1-min candles)", "polymarket": "Polymarket", "kalshi_tape": "Kalshi mid (exact bid/ask)",
           "sequence": mcard("GRU · no market inputs", "h_gru"), "simple": mcard("per-play network · no market inputs", "h_win0"),
           "jepa": mcard("JEPA + state · no market inputs", "jepa_state_k124"), "baseline": mcard("hand-feature MLP · no market inputs", "mlp_novegas"),
           "vegas_home_wp": mcard("nflfastR Vegas WP · uses the closing line", "nflfastr_vegas")}
    html = ("<h2>Our final models vs the markets (2026, identical plays)</h2>"
            "<p>The three final candidates' one-shot 2026 predictions (Win probability page) scored against the market price at each snap, on exactly the plays where that market had a fresh price. Δ is relative to the market.</p>")
    for key, title in (("candle", "vs Kalshi (1-minute candles)"), ("polymarket", "vs Polymarket"), ("tape", "vs Kalshi exact bid/ask, weeks 2–5 only")):
        x = r[key]
        first = list(x["models"])[0]
        rows = []
        for m, v in x["models"].items():
            d = x["log_loss_diff_ci95"].get(f"{m} - {first}")
            rows.append([lab[m], f4(v["log_loss"]), "—" if m == first else f"{v['log_loss'] - x['models'][first]['log_loss']:+.4f} [{d[0]:+.4f}, {d[1]:+.4f}]"])
        html += f"<h3>{title}: {x['n_games']} games, {x['n_plays']:,} plays</h3>" + table(["predictor", "log loss", "Δ vs market [95% CI]"], rows, hl=(0,))
    html += ("<p><b>Reading it.</b> With no market inputs at all, the GRU closes about three quarters of the gap between a hand-feature model and the markets (from +0.038 to +0.010) "
             "and is no longer statistically distinguishable from Kalshi or Polymarket on 177 games, while the hand-feature model is clearly worse. That is not evidence of parity or of an edge: "
             "the sample is small and the GRU is still about 0.01 behind on average. On the 49 early-season games with exact bid/ask, all three models score better than the Kalshi mid, but the intervals are wide and include zero.</p>"
             "<p><b>Checks.</b> Each table uses only plays where that market had a fresh price, so the plays differ slightly between tables (the GRU scores 0.4785 on the Kalshi plays, 0.4763 on the Polymarket plays, 0.4779 on all 2026 plays); compare differences only within a table. "
             "The 1-minute candle cannot see the play: it is taken at a minute boundary at or before the snap, and on the same 7,483 plays it scores exactly like the exact bid/ask tape (0.5489 vs 0.5489, difference [−0.0010, +0.0008]). "
             "nflfastR's models were built in 2020 (fastrmodels; build code dated 2020-09-28), before every season scored here.</p>"
             '<p class="src">Source: <code>results/eval/final_markets_2026.json</code> (<code>scripts/final_markets.py</code>, R41)</p>')
    return html


def leverage_section():
    r = jl(f"{R}/eval/final_leverage.json")
    if not r:
        return ""
    lab = {"all": "all plays", "competitive": "competitive (reference WP 20–80%)", "late_close": "<b>late and close</b> (4th quarter/OT, reference WP 20–80%)",
           "garbage": "<b>garbage time</b> (reference WP &lt; 3% or &gt; 97%)"}
    rows = []
    for k in ("all", "competitive", "late_close", "garbage"):
        x, y = r["2024-25"][k], r["2026"][k]
        d1, d2 = x["diff_vs_baseline"]["sequence - baseline"], y["diff_vs_baseline"]["sequence - baseline"]
        rows.append([lab[k], f'{x["n_plays"]:,}', f4(x["log_loss"]["sequence"]), f4(x["log_loss"]["baseline"]),
                     f"{d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}]", f"{d2[0]:+.3f} [{d2[1]:+.3f}, {d2[2]:+.3f}]"])
    return ("<h3>Where the gain lives: by game leverage</h3>"
            "<p>The same one-shot predictions, split by how close the game is, using nflfastR's no-market win probability as the reference, so the split does not depend on our own models. Descriptive only: it was computed after the final test and changes no selection.</p>"
            + table(["plays", "n (2024–25)", "GRU", "hand-feature MLP", "GRU − MLP, 2024–25", "GRU − MLP, 2026"], rows)
            + "<p><b>Reading it.</b> The whole gain is in competitive states, mostly before the 4th quarter, where knowing each team's and quarterback's strength matters. "
              "<b>Late in close games our models are no better than the hand-feature model or nflfastR</b>, and in garbage time they are slightly underconfident (significantly so in 2026). "
              "Late-game calibration and a home-field effect that can fade with the clock are being tested (D85).</p>"
              '<p class="src">Source: <code>results/eval/final_leverage.json</code> (<code>scripts/final_leverage.py</code>, R42)</p>')
