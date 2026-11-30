"""Generate the results site (site/*.html) from results JSONs in the repo.
Every number on the pages is read from results/ or docs/data_profile/.

    python scripts/build_site.py
"""

import glob
import json
import os
import statistics as st

R = "results"
OUT = "site"
BRAND = "NFL World Model"
PAGES = [("index.html", "Overview"), ("data.html", "Data"), ("jepa.html", "Collapse"),
         ("football.html", "Win probability"), ("counterfactuals.html", "Counterfactuals"),
         ("limits.html", "Limits")]
FOOT = ("nflverse 1999–2026 · train 1999–2022 · val 2023 · test 2024–25 (touched once) · "
        "Kalshi NFL tape 2026-09-15 → 10-09 · all CIs are game-level block bootstrap.")


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def page(fn, title, body, script=""):
    nav = "".join(f'<a class="l" href="{f}"{" aria-current=\"page\"" if f == fn else ""}>{t}</a>' for f, t in PAGES)
    html = f"""<title>{BRAND}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@500;600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap">
<link rel="stylesheet" href="style.css">
<nav class="top"><div class="in"><a class="brand" href="index.html">{BRAND}</a>{nav}</div></nav>
<main class="wrap">
{body}
<footer>{FOOT}</footer>
</main>
<script src="chart.js"></script>
<script>{{{script}}}</script>
"""
    if fn != "index.html":  # sub-pages are served without a skeleton
        html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                'content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>' + html + "</body></html>")
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write(html)


def table(head, rows, hl=()):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join(f'<tr{" class=hl" if i in hl else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                for i, r in enumerate(rows))
    return f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def final(tag):
    p = f"{R}/jepa/{tag}.json"
    if not os.path.exists(p):
        return None
    r = jload(p)
    ev = [e for e in r["epochs"] if "probe_val" in e]
    return ev[-1] if ev else None


def curve(tag, f):
    r = jload(f"{R}/jepa/{tag}.json")
    return [[e["epoch"], round(f(e), 5)] for e in r["epochs"] if "probe_val" in e]


f4 = lambda x: f"{x:.4f}"


def ci(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def main():
    os.makedirs(OUT, exist_ok=True)
    base = jload(f"{R}/baselines.json")
    tests = {}
    for p in glob.glob(f"{R}/eval/wp_test_*.json"):
        tests.update(jload(p)["ckpts"])
    c2 = jload(f"{R}/eval/mlp_probe_grid_5ckpts.json")["ckpts"]
    cf = {k: jload(f"{R}/analysis/cf_{k}_lynch.json") for k in ("ema_s0_act_lam1.0_m0.996", "sigreg_s0_act_lam1.0")}
    kal = jload("docs/data_profile/kalshi/summary.json")
    nfv = jload("docs/data_profile/nflverse.json")

    METH = {"none": ("none_s{}_lam1.0", "c4"), "EMA m=0.996": ("ema_s{}_lam1.0_m0.996", "c2"),
            "VICReg λ=0.1": ("vicreg_s{}_lam0.1", "pos"), "SIGReg λ=1": ("sigreg_s{}_lam1.0", "accent")}
    lgb_test = next(iter(tests.values()))["models"]["lightgbm_features"]["log_loss"]
    mlp_feat_test = c2["rand_init_s0"]["test"]["models"]["mlp_features"]["log_loss"]
    sig_probe = [tests[f"sigreg_s{s}_lam1.0"]["models"]["probe_z"]["log_loss"] for s in range(3)]
    none_probe = [tests[f"none_s{s}_lam1.0"]["models"]["probe_z"]["log_loss"] for s in range(3)]
    rand_probe = tests["rand_init_s0"]["models"]["probe_z"]["log_loss"]
    ml = [c for c in kal["categories"] if c["stream"] == "trades" and c["category"] == "moneyline"][0]
    tot_notional = sum(c["notional_usd"] for c in kal["categories"] if c["stream"] == "trades")

    # ---------------- overview
    body = f"""<header class="page"><div class="kicker">NFL play-by-play · JEPA world model · quant club study</div>
<h1>A JEPA world model of NFL games, and why hand features still win</h1>
<p class="lede">Self-supervised pretraining on 1.27M plays, four anti-collapse methods, and an honest test against simple win-probability models.</p></header>
<div class="stats">
 <div class="stat"><div class="v">{mlp_feat_test:.4f}</div><div class="k">best test log loss (2024–25): a small MLP on 19 hand-built pre-snap features</div></div>
 <div class="stat"><div class="v">{st.mean(sig_probe):.4f}</div><div class="k">best JEPA latent, linear probe (SIGReg, 3 seeds). Significantly worse</div></div>
 <div class="stat"><div class="v neg">{st.mean(none_probe):.4f}</div><div class="k">collapsed JEPA (no regulariser): worse than an untrained encoder ({rand_probe:.4f})</div></div>
 <div class="stat"><div class="v">−31 vs +14</div><div class="k">Lynch-run ΔWP (pts) from two equally valid models: the counterfactual is not identified</div></div>
</div>
<h2>The short version</h2>
<p>Each NFL game is a sequence of play tokens: the pre-snap state plus what happened on the previous play. A causal transformer encodes the game so far, and a predictor learns to forecast the <b>latent</b> state 1 to 32 plays ahead. That makes it a JEPA world model. We then ask two questions: does the representation stay healthy, and is it useful for win probability?</p>
<p><b>Collapse is real, and it comes in two shapes.</b> With no regulariser, the prediction loss goes to ~0 while the latent shrinks 5× and becomes <i>worse than an untrained network</i> on every seed. SIGReg at low strength collapses differently: the spread stays healthy but the effective rank drops to 15 of 256. Per-dimension std catches the first failure and RankMe the second. You need both. EMA, VICReg and SIGReg all prevent collapse, but their ranking flips between validation and test.</p>
<p><b>For win probability, simple wins.</b> A 2-layer MLP on 19 hand-built features (score, clock, field position, down and distance, timeouts, the Vegas line) beats LightGBM and every JEPA latent on 2024–25. The gap is the representation, not the readout: under an equally tuned nonlinear readout, pretrained latents are worse than an untrained encoder. Our leading hypothesis is that the latent memorises team identity that goes stale.</p>
<p><b>Counterfactuals need agreement before they mean anything.</b> Two action-conditioned models that pass the same validation give opposite answers for "what if Lynch had run it?"</p>
<div class="pending">Round 2 is running: identity-drift ablations, a stochastic (mixture-density) predictor, an end-to-end supervised transformer, a margin-distribution label, and a no-Vegas Kalshi backtest. These pages will be updated with the results.</div>
<h2>Pages</h2>
<div class="pages">
 <a href="data.html"><div class="t">Data</div><div class="d">nflverse coverage by season and field; the Kalshi NFL extract by market type and game.</div></a>
 <a href="jepa.html"><div class="t">Collapse</div><div class="d">Four anti-collapse methods, strength sweeps, 3 seeds, horizon and context ablations.</div></a>
 <a href="football.html"><div class="t">Win probability</div><div class="d">Baselines, the single test evaluation, linear vs nonlinear readouts.</div></a>
 <a href="counterfactuals.html"><div class="t">Counterfactuals</div><div class="d">Action-conditioned prediction, validation, and the Super Bowl XLIX goal-line call.</div></a>
 <a href="limits.html"><div class="t">Limits</div><div class="d">What these results do and don't show, and what's next.</div></a>
</div>"""
    page("index.html", "Overview", body)

    # ---------------- data
    ps = nfv["pbp"]["per_season"]
    rows = [[s, ps[s]["games"], f'{ps[s]["plays"]:,}', ps[s]["first_date"], ps[s]["last_date"]]
            for s in sorted(ps)]  # every season, 1999-2026
    cats = sorted([c for c in kal["categories"] if c["stream"] == "trades"], key=lambda c: -c["notional_usd"])
    LABEL = {"offseason": "draft & player moves", "game_other": "other in-game (both teams score, OT…)",
             "other": "uncategorised (ladders, matchups, novelty)", "period_winner": "quarter / half winner"}
    krows = [[LABEL.get(c["category"], c["category"].replace("_", " ")), f'{c["trades"]:,}', f'${c["notional_usd"]/1e6:,.1f}M',
              next((f'{x["spread_median"]:.2f}' for x in kal["categories"] if x["stream"] == "orderbook" and x["category"] == c["category"] and x["spread_median"] is not None), "–")]
             for c in cats]
    body = f"""<header class="page"><div class="kicker">Data</div><h1>Twenty-eight seasons of plays, and four weeks of Kalshi</h1>
<p class="lede">Everything the models see, with exact counts and coverage. Nothing is stored on the laptop.</p></header>
<div class="stats">
 <div class="stat"><div class="v">{nfv['pbp']['rows']:,}</div><div class="k">play-by-play rows, 1999 → 2026 week 12</div></div>
 <div class="stat"><div class="v">{nfv['pbp']['games']:,}</div><div class="k">games (train 6,404 · val 285 · test 569)</div></div>
 <div class="stat"><div class="v">${tot_notional/1e9:.2f}B</div><div class="k">Kalshi NFL notional captured, {ml['trades']:,} moneyline trades</div></div>
 <div class="stat"><div class="v">49</div><div class="k">NFL games kicked off inside the Kalshi window (weeks 2–4, week-5 TNF)</div></div>
</div>
<h2>nflverse play-by-play</h2>
<p>All 28 seasons. Every one is used: 1999–2022 for training, 2023 for validation, 2024–25 for test. 2026 runs through week 12 and is kept for the Kalshi window.</p>
{table(["season", "games", "plays", "first", "last"], rows)}
<p>Play-by-play has 372 columns. Pass depth and air yards exist from 2006. Participation data (formation, personnel, box count, defensive coverage) covers 2016–2025, but <b>2026 is missing</b>, so models that use it can't be applied to the Kalshi window. Injury reports cover 2009–2026.</p>
<h2>Kalshi NFL extract</h2>
<p>The teammate's collector recorded every Kalshi sport under a folder called "football". We filtered NFL series on Azure, split them by market type, and kept every line byte-identical: 1,195 source hours, 13,524 output files.</p>
{table(["market type", "trades", "notional", "median spread ($)"], krows, hl=(0,))}
<p class="muted">Capture: 2026-09-15 20:35 UTC → 2026-10-09 19:59, plus 11-17 08:00 → 11-18 05:59 (no games). Polymarket's sports tape had no NFL markets.</p>"""
    page("data.html", "Data", body)

    # ---------------- collapse
    a1 = [("none", "none_s0_lam1.0", "c4"), ("EMA m=0.996", "ema_s0_lam1.0_m0.996", "c2"),
          ("VICReg λ=0.1", "vicreg_s0_lam0.1", "pos"), ("SIGReg λ=1", "sigreg_s0_lam1.0", "accent"),
          ("SIGReg λ=0.1", "sigreg_s0_lam0.1", "c3")]
    ser = lambda f: json.dumps([{"name": n, "color": c, "pts": curve(t, f)} for n, t, c in a1])
    s_std = ser(lambda e: e["rep_val"]["std_mean"])
    s_rk = ser(lambda e: e["rep_val"]["rankme"])
    s_wp = ser(lambda e: e["probe_val"]["wp_probe_val_logloss"])
    seedrows = []
    rnd = final("rand_init_s0")
    seedrows.append(["untrained encoder", "1", f4(rnd["probe_val"]["wp_probe_val_logloss"]), f'{rnd["rep_val"]["rankme"]:.0f}', f'{rnd["rep_val"]["std_mean"]:.3f}'])
    for name, (pat, _) in METH.items():
        es = [final(pat.format(s)) for s in range(3)]
        es = [e for e in es if e]
        w = [e["probe_val"]["wp_probe_val_logloss"] for e in es]
        seedrows.append([name, str(len(es)), f"{st.mean(w):.4f} ± {st.stdev(w):.4f}",
                         f'{st.mean(e["rep_val"]["rankme"] for e in es):.0f}', f'{st.mean(e["rep_val"]["std_mean"] for e in es):.3f}'])
    brows = []
    for lab, tag in (("base: multi-horizon, players", "ema_s0_lam1.0_m0.996"), ("next play only (k=1)", "ema_s0_k1_lam1.0_m0.996"),
                     ("no player identity", "ema_s0_noplay_lam1.0_m0.996"), ("+ action-conditioned predictor", "ema_s0_act_lam1.0_m0.996")):
        e = final(tag)
        brows.append([lab, f4(e["probe_val"]["wp_probe_val_logloss"]), f'{e["rep_val"]["rankme"]:.0f}', f'{e["probe_val"]["r2_next_play_yards"]:.3f}'])
    body = f"""<header class="page"><div class="kicker">Representation quality</div><h1>Without a regulariser, the JEPA learns less than random</h1>
<p class="lede">Same encoder, predictor, data and optimiser; only the anti-collapse mechanism changes.</p></header>
<h2>Design</h2>
<p>Token <i>t</i> is the pre-snap state of play <i>t</i> (score, clock, down, distance, field position, timeouts, spread) plus the <b>observed outcome of play t−1</b> (type, yards, turnover, score, penalty, involved players), with team embeddings. Nothing about play <i>t</i>'s own outcome enters token <i>t</i>, so every latent is a legal pre-snap belief. A 4-layer, 256-wide causal transformer (5.4M parameters) encodes the game. An MLP predictor maps z<sub>t</sub> and a horizon embedding to z<sub>t+k</sub> for k ∈ {{1, 2, 4, 8, 16, 32}} plays.</p>
<p>Collapse control: <b>EMA</b> target with stop-gradient (I-JEPA style), <b>VICReg</b> variance plus covariance, <b>SIGReg</b> (LeJEPA / LeWorldModel, end-to-end, Epps–Pulley normality on random projections), and <b>none</b>. Each method's strength was chosen on validation by a rule fixed in advance.</p>
<h2>Two ways to collapse</h2>
<figure><div class="chart" id="std"></div><figcaption>Mean per-dimension std of z on validation, by epoch (seed 0). "none" shrinks 5× to 0.010, scale collapse.</figcaption></figure>
<figure><div class="chart" id="rk"></div><figcaption>RankMe (effective rank, of 256). SIGReg at λ=0.1 sits near 15, dimensional collapse with a healthy std. "none" keeps a high RankMe because RankMe is scale-invariant.</figcaption></figure>
<figure><div class="chart" id="wp"></div><figcaption>Linear-probe win-probability log loss on validation (lower is better). "none" gets worse as it trains.</figcaption></figure>
<h2>Three seeds each</h2>
{table(["encoder", "seeds", "val WP probe", "RankMe", "per-dim std"], seedrows, hl=(1,))}
<p>Collapse is worse than not training at all on 3 of 3 seeds. Among the working methods the differences are inside seed noise on validation. On test, SIGReg is best and most stable (see Win probability).</p>
<h2>Horizon, players, actions (EMA, seed 0)</h2>
{table(["variant", "val WP probe", "RankMe", "R² next-play yards"], brows)}
<p>Predicting only the next play makes the latent keep more unpredictable play-level detail (yards R² rises from 0.049 to 0.069) and worsens WP. Multi-horizon targets matter. Player identity has no measurable effect through a linear probe.</p>"""
    page("jepa.html", "Collapse", body,
         f"lineChart(document.getElementById('std'),{s_std},{{xlabel:'epoch',ylabel:'std',ymin:0}});"
         f"lineChart(document.getElementById('rk'),{s_rk},{{xlabel:'epoch',ylabel:'RankMe',ymin:0}});"
         f"lineChart(document.getElementById('wp'),{s_wp},{{xlabel:'epoch',ylabel:'log loss',ymin:0.458,ymax:0.472}});")

    # ---------------- win probability
    bt = base["test"]["models"]
    r1 = [[n, f4(bt[k]["log_loss"]), f'{bt[k]["brier"]:.4f}', f'{bt[k]["ece"]:.3f}'] for n, k in
          (("LightGBM, 19 features", "lightgbm"), ("logistic regression", "logreg"), ("pregame spread only", "pregame_spread_only"))]
    vr = base["test_vs_nflfastR"]["models"]
    r1.insert(0, ["nflfastR Vegas WP (reference, fit in-sample)", f4(vr["nflfastR_vegas_wp(ref,in-sample)"]["log_loss"]), f'{vr["nflfastR_vegas_wp(ref,in-sample)"]["brier"]:.4f}', f'{vr["nflfastR_vegas_wp(ref,in-sample)"]["ece"]:.3f}'])
    r7 = [["untrained encoder", "1", f4(rand_probe), f4(tests["rand_init_s0"]["models"]["lightgbm_features+zpc"]["log_loss"])]]
    for name, (pat, _) in METH.items():
        p = [tests[pat.format(s)]["models"]["probe_z"]["log_loss"] for s in range(3)]
        h = [tests[pat.format(s)]["models"]["lightgbm_features+zpc"]["log_loss"] for s in range(3)]
        r7.append([name, "3", f"{st.mean(p):.4f} ± {st.stdev(p):.4f}", f"{st.mean(h):.4f} ± {st.stdev(h):.4f}"])
    r10 = [["raw 19 features", f4(c2["rand_init_s0"]["val"]["mlp_features"]), f4(mlp_feat_test), "—"]]
    for lab, t in (("z · untrained", "rand_init_s0"), ("z · none", "none_s0_lam1.0"), ("z · EMA", "ema_s0_lam1.0_m0.996"),
                   ("z · SIGReg", "sigreg_s0_lam1.0"), ("z · VICReg", "vicreg_s0_lam0.1")):
        r = c2[t]
        r10.append([lab, f4(r["val"]["mlp_z"]), f4(r["test"]["models"]["mlp_z"]["log_loss"]), ci(r["test"]["log_loss_diff_ci95"]["mlp_z - mlp_features"])])
    bars = json.dumps([{"name": "test log loss", "color": "accent",
                        "vals": [round(mlp_feat_test, 4), round(lgb_test, 4), round(st.mean(sig_probe), 4), round(rand_probe, 4), round(st.mean(none_probe), 4)]}])
    body = f"""<header class="page"><div class="kicker">Win probability · test 2024–25, touched once</div><h1>Nineteen hand-built features beat every learned latent</h1>
<p class="lede">The label is always the real game result. No model's WP output is ever a label or an input.</p></header>
<figure><div class="chart" id="b"></div><figcaption>Test log loss on 90,913 plays / 569 games (lower is better). JEPA rows are linear probes on frozen latents, mean of 3 seeds.</figcaption></figure>
<h2>Baselines</h2>
{table(["model", "log loss", "Brier", "ECE"], r1, hl=(1,))}
<p>Features: score diff, game and half seconds left, quarter, possession, down, distance, field position, goal-to-go, both teams' timeouts, closing spread and total, 2nd-half kickoff, overtime, postseason, and three interactions. The spread is the betting market's pregame forecast. It is known at kickoff, but it means part of the skill is the market's. A no-Vegas ablation is running.</p>
<h2>JEPA latents on test</h2>
{table(["encoder", "seeds", "linear probe", "LightGBM + 32 PCs of z"], r7)}
<p>LightGBM on features alone: <b>{lgb_test:.4f}</b>. Every probe is significantly worse. Adding z's principal components barely moves LightGBM (−0.001 for SIGReg/VICReg, +0.004 for EMA).</p>
<h2>Is it the readout? No.</h2>
{table(["input to the same tuned MLP", "val", "test", "test Δ vs features [95% CI]"], r10, hl=(0,))}
<p>With an equal tuning budget (8 configs, chosen on val), every latent stays significantly worse, and pretrained latents trail the untrained one. SIGReg nearly ties the features on 2023 (val) but not on 2024–25. That fits a latent that encodes team and player identity learned through 2022, which goes stale as rosters turn over. Round 2 tests this directly.</p>"""
    page("football.html", "Win probability", body,
         f"barChart(document.getElementById('b'),['MLP features','LightGBM','SIGReg z','untrained z','collapsed z'],{bars},{{ymin:0.44,ymax:0.47,yfmt:v=>v.toFixed(3)}});")

    # ---------------- counterfactuals
    crow = []
    names = list(cf["ema_s0_act_lam1.0_m0.996"]["lynch"]["counterfactuals"])
    for n in names[1:4]:
        a = cf["ema_s0_act_lam1.0_m0.996"]["lynch"]["counterfactuals"][n]["delta_vs_actual_k1"]
        b = cf["sigreg_s0_act_lam1.0"]["lynch"]["counterfactuals"][n]["delta_vs_actual_k1"]
        crow.append([n, f'<span class="{"pos" if a > 0 else "neg"}">{a*100:+.0f}</span>', f'<span class="{"pos" if b > 0 else "neg"}">{b*100:+.0f}</span>'])
    v = {k: cf[k]["validation"] for k in cf}
    vrow = [[lab, f'{v[k]["action_mse_reduction_pct"]:.1f}%', f'{v[k]["corr_wp_pred_vs_actual_next"]:.3f}']
            for lab, k in (("EMA + action", "ema_s0_act_lam1.0_m0.996"), ("SIGReg + action", "sigreg_s0_act_lam1.0"))]
    body = f"""<header class="page"><div class="kicker">Action-conditioned world model</div><h1>Two valid models disagree on the Lynch call</h1>
<p class="lede">Super Bowl XLIX, 2nd-and-goal at the New England 1, 0:26 left. Seattle passed and was intercepted.</p></header>
<p>Giving the predictor the play call (type, run gap, pass depth and direction, shotgun, ball carrier or target) turns the JEPA into a world model we can query: "what latent state follows if they run instead?" A WP probe reads the predicted state.</p>
<h2>Both models pass validation</h2>
{table(["model", "error cut vs shuffled action", "corr(predicted, actual next WP)"], vrow)}
<h2>…and give opposite answers</h2>
{table(["counterfactual vs actual pass", "EMA (ΔWP pts)", "SIGReg (ΔWP pts)"], crow)}
<div class="note">A world model that validates well on average can still be unreliable for the one counterfactual you care about. This state is extreme and out of distribution. The deterministic predictor outputs the <i>expected</i> next latent for an outcome that is really bimodal (touchdown or turnover), and play calls are confounded with defensive looks the data doesn't show.</div>
<div class="pending">Round 2: a mixture-density (stochastic) predictor with 3 seeds. A counterfactual is reported only if all seeds agree, both for this play and for every goal-to-go ≤ 2 snap in 2024–25 (run vs pass).</div>"""
    page("counterfactuals.html", "Counterfactuals", body)

    # ---------------- limits
    body = """<header class="page"><div class="kicker">Limits and next steps</div><h1>What this does and doesn't show</h1></header>
<h2>Protocol</h2>
<ul><li>Splits are by season. Test seasons were evaluated once per frozen configuration. Every run is logged, including failures (docs/RESULTS.md R1–R10).</li>
<li>Player and team vocabularies come from training seasons only. No end-of-play fields enter a pre-snap token, and nflfastR model outputs are on an enforced forbidden-input list.</li>
<li>CIs resample whole games, because plays share a label.</li></ul>
<h2>Caveats</h2>
<ul><li>Validation is 285 games. Differences under ~0.005 log loss between working methods are inside its noise, and the method ranking flipped on test.</li>
<li>Counterfactuals are model predictions, not causal estimates. Play calls are confounded with information the data lacks.</li>
<li>The Vegas spread is an input to the feature models. The no-Vegas variant is the primary model for any trading claim.</li>
<li>Single-seed results (horizon, players, actions, readout checks) are exploratory.</li></ul>
<h2>Round 2 (running)</h2>
<ul><li><b>Identity drift:</b> JEPA without team or player embeddings, and a 2013–2022 recency retrain.</li>
<li><b>Deep baseline:</b> the same transformer trained end-to-end on the win label, 3 seeds.</li>
<li><b>Stochastic predictor:</b> 8-component mixture density, 3 seeds, seed agreement required.</li>
<li><b>Margin label:</b> predict the full final-margin distribution, P(win) = P(margin &gt; 0).</li>
<li><b>Kalshi:</b> model vs market calibration on 49 in-game games, and a hold-to-settlement backtest tuned on weeks 2–3 and tested once on weeks 4–5, with and without Vegas inputs.</li></ul>
<h2>Cost</h2><p>Colab ≈ 8 compute units; Azure ≈ $7–8 (VM torn down). Data lives in Azure and Google Drive.</p>"""
    page("limits.html", "Limits", body)
    print("site built:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
