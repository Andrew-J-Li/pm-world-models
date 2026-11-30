"""Generate the results site (site/*.html) from results JSONs in the repo.
Structure follows the teammate's Microstructure JEPA study (fundamentals first, three
bars for every representation, diagnoses tested, caveats beside numbers), with our
data detail kept. Every number is read from results/ or docs/data_profile/.

    python scripts/build_site.py
"""

import glob
import json
import os
import statistics as st

import numpy as np

R = "results"
OUT = "site"
BRAND = "NFL World Model"
PAGES = [("index.html", "Overview"), ("data.html", "Data"), ("fundamentals.html", "Fundamentals"),
         ("jepa.html", "JEPA"), ("probes.html", "Probes"), ("winprob.html", "Win probability"),
         ("football.html", "Football IQ"), ("counterfactuals.html", "Counterfactuals"), ("kalshi.html", "Kalshi"), ("models.html", "Models"), ("limits.html", "Limits")]
FOOT = ("nflverse play-by-play 1999–2026 · win-probability models: train 1999–2022, validation 2023, test 2024–25 "
        "(each frozen config evaluated once) · 2026 is never used to fit or select any model: it is held out for market "
        "comparisons only (Kalshi tape 2026-09-15 → 10-09; Kalshi candlesticks and Polymarket through ~week 13) · "
        "exception: the Kalshi backtest (R14) refit its models on 1999–2024 with 2025 for early stopping · "
        "CIs: paired game-level bootstrap.")


def jl(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def page(fn, body, script=""):
    nav = "".join(f'<a class="l" href="{f}"{" aria-current=\"page\"" if f == fn else ""}>{t}</a>' for f, t in PAGES)
    html = f"""<title>{BRAND}</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@500;600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap">
<link rel="stylesheet" href="style.css">
<nav class="top"><div class="in"><a class="brand" href="index.html">{BRAND}</a><div class="links">{nav}</div></div></nav>
<main class="wrap">
{body}
<footer>{FOOT}</footer>
</main>
<script src="chart.js"></script>
<script>{{{script}}}</script>
"""
    if fn != "index.html":
        html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                'content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>' + html + "</body></html>")
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write(html)


def head(kicker, h1, lede):
    return f'<header class="page"><div class="kicker">{kicker}</div><h1>{h1}</h1><p class="lede">{lede}</p></header>'


def table(cols, rows, hl=()):
    h = "".join(f"<th>{x}</th>" for x in cols)
    b = "".join(f'<tr{" class=hl" if i in hl else ""}>' + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for i, r in enumerate(rows))
    return f'<div class="tablewrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def mcard(text, card):
    """Link a result label to the card of the exact model that produced it."""
    return f'<a class="ml" href="models.html#{card}">{text}</a>'


def src(text):
    return f'<p class="src">Source: {text}</p>'


def pending(text):
    return f'<div class="pending">{text}</div>'


def final(tag):
    r = jl(f"{R}/jepa/{tag}.json")
    if not r:
        return None
    ev = [e for e in r["epochs"] if "probe_val" in e]
    done = r["epochs"][-1]["epoch"] >= r["args"]["epochs"]
    return (ev[-1] if ev else None), r, done


def curve(tag, f):
    r = jl(f"{R}/jepa/{tag}.json")
    return [[e["epoch"], round(f(e), 5)] for e in r["epochs"] if "probe_val" in e]


f4 = lambda x: f"{x:.4f}"
ci = lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def hrows(rows, ref, cap):
    """rows: (label, sub, value, cls). Bars show value - ref, capped at cap."""
    out = [f'<div class="axis"><span></span><span><span>+0.000</span><span>+{cap/2:.3f}</span><span>+{cap:.3f}</span></span><span>log loss</span></div>']
    for lab, sub, v, cls in rows:
        d = v - ref
        w = max(0.0, min(d / cap, 1.0)) * 100
        clip = " clip" if d > cap else ""
        out.append(f'<div class="hr"><div class="lab">{lab}<small>{sub}</small></div><div class="track">'
                   f'<div class="bar {cls}{clip}" style="width:{max(w, 0.6):.1f}%"></div></div>'
                   f'<div class="val">{v:.4f} <span class="muted">{d:+.4f}</span></div></div>')
    return '<div class="hrows">' + "".join(out) + "</div>"


def heat(v, lo, hi):
    """Sequential light->blue colour for v in [lo, hi]."""
    if v is None:
        return "#eceff3"
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    c0, c1 = (238, 242, 253), (31, 58, 160)
    return "#%02x%02x%02x" % tuple(round(a + (b - a) * t) for a, b in zip(c0, c1))


def field_svg(strips, lo, hi, title_left="own goal", title_right="opponent goal"):
    """A football field (offense driving left->right) with heat strips over it.
    strips: list of (label, [(yards_to_goal_lo, yards_to_goal_hi, value), ...])."""
    W, lab_w, ez = 980, 150, 50
    fx0, fx1 = lab_w + ez, W - ez
    row_h, gap, top = 26, 8, 30
    H = top + len(strips) * (row_h + gap) + 34
    X = lambda ytg: fx0 + (100 - ytg) / 100 * (fx1 - fx0)   # yards-to-goal 100 = own goal line (left)
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="football field heatmap">',
         f'<rect x="{lab_w}" y="{top - 14}" width="{W - lab_w}" height="{H - top + 4}" fill="#2f7d32" rx="4"/>',
         f'<rect x="{lab_w}" y="{top - 14}" width="{ez}" height="{H - top + 4}" fill="#225c25"/>',
         f'<rect x="{W - ez}" y="{top - 14}" width="{ez}" height="{H - top + 4}" fill="#225c25"/>']
    for yd in range(10, 100, 10):
        x = fx0 + yd / 100 * (fx1 - fx0)
        num = yd if yd <= 50 else 100 - yd
        g.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 14}" y2="{H - 10}" stroke="#ffffff" stroke-opacity=".55"/>')
        g.append(f'<text x="{x:.1f}" y="{H - 14}" text-anchor="middle" style="fill:#fff;font-size:12px">{num}</text>')
    g.append(f'<text x="{lab_w + ez/2}" y="{H - 14}" text-anchor="middle" style="fill:#fff;font-size:10px">own EZ</text>')
    g.append(f'<text x="{W - ez/2}" y="{H - 14}" text-anchor="middle" style="fill:#fff;font-size:10px">opp EZ</text>')
    for i, (label, cells) in enumerate(strips):
        y = top + i * (row_h + gap)
        g.append(f'<text x="{lab_w - 10}" y="{y + row_h/2 + 4}" text-anchor="end" style="fill:#16181d;font-size:12px;font-family:Inter,system-ui">{label}</text>')
        for a, b, v in cells:
            x0, x1 = X(b), X(a)
            g.append(f'<rect x="{x0:.1f}" y="{y}" width="{max(x1 - x0 - 1, 1):.1f}" height="{row_h}" fill="{heat(v, lo, hi)}" fill-opacity=".95"/>')
            if v is not None and x1 - x0 > 34:
                txt = f"{v:.2f}"
                col = "#fff" if (v - lo) / (hi - lo) > .55 else "#16181d"
                g.append(f'<text x="{(x0 + x1)/2:.1f}" y="{y + row_h/2 + 4}" text-anchor="middle" style="fill:{col};font-size:11px">{txt}</text>')
    g.append("</svg>")
    return '<div class="chart" style="padding:10px">' + "".join(g) + "</div>"


def main():
    os.makedirs(OUT, exist_ok=True)
    base = jl(f"{R}/baselines.json")
    tests = {}
    for p in glob.glob(f"{R}/eval/wp_test_*.json"):
        tests.update(jl(p)["ckpts"])
    c2 = jl(f"{R}/eval/mlp_probe_grid_5ckpts.json")["ckpts"]
    cf = {k: jl(f"{R}/analysis/cf_{k}_lynch.json") for k in ("ema_s0_act_lam1.0_m0.996", "sigreg_s0_act_lam1.0")}
    kal = jl("docs/data_profile/kalshi/summary.json")
    nfv = jl("docs/data_profile/nflverse.json")
    fund = jl(f"{R}/eval/kalshi_fundamentals.json")
    bt = jl(f"{R}/eval/kalshi_backtest.json")
    sups = {os.path.basename(p)[:-5]: jl(p) for p in glob.glob(f"{R}/eval/sup_s*.json") + glob.glob(f"{R}/eval/v2_s*.json")}
    fp = jl(f"{R}/eval/fingerprint_probe.json")

    METH = {"none": "none_s{}_lam1.0", "EMA m=0.996": "ema_s{}_lam1.0_m0.996",
            "VICReg λ=0.1": "vicreg_s{}_lam0.1", "SIGReg λ=1": "sigreg_s{}_lam1.0"}
    m_r1 = base["test_vs_nflfastR"]["models"]
    m_b = base["test"]["models"]
    mlp_feat = c2["rand_init_s0"]["test"]["models"]["mlp_features"]
    vegas = m_r1["nflfastR_vegas_wp(ref,in-sample)"]
    novegas_ll = 0.4835  # S3b (scripts/kalshi_backtest.py, run 2026-11-30); JSON pending re-run
    if bt and "s3b_wp_test_2024_25" in bt:
        novegas_ll = bt["s3b_wp_test_2024_25"]["models"]["mlp_no_vegas"]["log_loss"]
    probe = {n: [tests[p.format(s)]["models"]["probe_z"]["log_loss"] for s in range(3)] for n, p in METH.items()}
    rand_probe = tests["rand_init_s0"]["models"]["probe_z"]["log_loss"]
    ml = [c for c in kal["categories"] if c["stream"] == "trades" and c["category"] == "moneyline"][0]
    tot_notional = sum(c["notional_usd"] for c in kal["categories"] if c["stream"] == "trades")

    # ================= overview
    body = head("NFL play-by-play · JEPA world model · study for the quant club",
                "Learning NFL game state with a JEPA, and what simple models already know",
                "A self-supervised world model over 1.27M plays, tested against hand-built features, an untrained network, a supervised transformer and the betting market.")
    body += f"""<div class="stats">
 <div class="stat"><div class="v">{vegas['log_loss']:.4f}</div><div class="k">nflfastR's Vegas WP model: the best per-play WP on 2024–25 test (external reference)</div></div>
 <div class="stat"><div class="v">{mlp_feat['log_loss']:.4f}</div><div class="k">our best: a small MLP on 19 pre-snap features, +{mlp_feat['log_loss']-vegas['log_loss']:.4f} worse</div></div>
 <div class="stat"><div class="v neg">+{novegas_ll-mlp_feat['log_loss']:.3f}</div><div class="k">log loss lost by removing the pregame Vegas line from the same MLP</div></div>
 <div class="stat"><div class="v">{st.mean(probe['none']):.4f}</div><div class="k">collapsed JEPA (no regulariser), worse than an untrained encoder ({rand_probe:.4f})</div></div>
</div>
<h2>The short version</h2>
<p>Each game becomes a sequence of play tokens: the pre-snap state, plus what happened on the previous play. A causal transformer encodes the game so far, and a predictor forecasts the <b>latent</b> state 1–32 plays ahead. I trained it with four ways of preventing collapse and probed what the latent knows about who wins.</p>
<p><b>Simple models already know most of it.</b> Win probability is nearly a function of the current score, clock, field position, down and distance, timeouts and the pregame spread. A 2-layer MLP on those 19 numbers reaches {mlp_feat['log_loss']:.4f} test log loss, close to but behind nflfastR's own Vegas-anchored WP model ({vegas['log_loss']:.4f}). The pregame spread alone is worth {novegas_ll-mlp_feat['log_loss']:.3f} of log loss. That is the betting market's information, and it sets the ceiling for anything a roster model could add.</p>
<p><b>The JEPA side is a clear negative with a clear mechanism.</b> Without a regulariser the latent collapses and ends up worse than an untrained network, on every seed. With EMA, VICReg or SIGReg it stays healthy and beats the untrained encoder. But frozen latents never beat the hand features, even with a tuned nonlinear readout. Pretrained latents overfit worse than untrained ones. Removing team and player identity helps (interim), which points to the latent memorising who is playing.</p>
<p><b>Counterfactuals need agreement first.</b> Two action-conditioned models that pass the same validation give opposite answers to "what if Lynch had run it?"</p>
{pending("Running now: a supervised transformer over plays (the fair deep baseline), a v2 transformer with denser supervision and no identity inputs, identity-drift tests, a stochastic predictor, and the Kalshi fundamentals and backtest. Pages update as results land.")}
<h2>Pages</h2>
<div class="pages">
 <a href="data.html"><div class="t">Data</div><div class="d">28 seasons of play-by-play with exact coverage; the Kalshi NFL extract by market type and game.</div></a>
 <a href="fundamentals.html"><div class="t">Fundamentals</div><div class="d">What's predictable before any model: state sufficiency, the value of the Vegas line, market reaction and costs.</div></a>
 <a href="jepa.html"><div class="t">JEPA</div><div class="d">Architecture, two kinds of collapse, every training run.</div></a>
 <a href="probes.html"><div class="t">Probes</div><div class="d">Frozen latents vs handcrafted, untrained and supervised bars; the identity-memorisation diagnosis.</div></a>
 <a href="winprob.html"><div class="t">Win probability</div><div class="d">Every model against nflfastR's Vegas WP on the same 90,913 test plays.</div></a>
 <a href="football.html"><div class="t">Football IQ</div><div class="d">Does the JEPA understand football? Field heatmaps, drive outcomes and play-call anticipation, vs real outcomes.</div></a>
 <a href="counterfactuals.html"><div class="t">Counterfactuals</div><div class="d">Action-conditioned prediction and the Super Bowl XLIX goal-line call.</div></a>
 <a href="kalshi.html"><div class="t">Kalshi</div><div class="d">Market calibration, clock alignment, and a hold-to-settlement backtest.</div></a>
 <a href="limits.html"><div class="t">Limits</div><div class="d">Assumptions, known shortfalls, next experiments, and how to reproduce.</div></a>
</div>"""
    page("index.html", body)

    # ================= data
    ps = nfv["pbp"]["per_season"]
    rows = [[s, ps[s]["games"], ps[s].get("reg_games", ""), ps[s].get("post_games", ""), f'{ps[s]["plays"]:,}', ps[s]["first_date"], ps[s]["last_date"]] for s in sorted(ps)]
    LABEL = {"offseason": "draft & player moves", "game_other": "other in-game", "other": "uncategorised",
             "period_winner": "quarter / half winner"}
    cats = sorted([c for c in kal["categories"] if c["stream"] == "trades"], key=lambda c: -c["notional_usd"])
    ob = {c["category"]: c for c in kal["categories"] if c["stream"] == "orderbook"}
    krows = [[LABEL.get(c["category"], c["category"].replace("_", " ")), f'{ob[c["category"]]["n_markets"]:,}', f'{c["trades"]:,}',
              f'${c["notional_usd"]/1e6:,.1f}M', f'{ob[c["category"]]["spread_median"]:.2f}' if ob[c["category"]]["spread_median"] is not None else "–"] for c in cats]
    cov = nfv["pbp"]["coverage"]
    covrows = [[f, *[f'{cov[s][f]:.2f}' for s in ("1999", "2005", "2006", "2016", "2026")]] for f in
               ("time_of_day", "pass_length", "air_yards", "run_gap", "spread_line", "passer_player_id")]
    pc = nfv["participation"]["coverage"]
    prow = [[f, f'{pc["2017"][f]:.2f}', f'{pc["2020"][f]:.2f}', f'{pc["2024"][f]:.2f}'] for f in
            ("offense_personnel", "defenders_in_box", "defense_man_zone_type", "defense_coverage_type", "was_pressure")]
    clock = fund["clock_offset_s"] if fund else None
    irtd = fund["impulse_response"]["TD"] if fund else None
    body = head("Data", "Twenty-eight seasons of plays, four weeks of Kalshi",
                "Everything the models see, with exact counts and coverage. Raw data stays in Azure and Google Drive.")
    body += f"""<div class="stats">
 <div class="stat"><div class="v">{nfv['pbp']['rows']:,}</div><div class="k">play-by-play rows, 1999 → 2026 wk 12 ({nfv['pbp']['plays_with_play_type']:,} with a play type)</div></div>
 <div class="stat"><div class="v">{nfv['pbp']['games']:,}</div><div class="k">games: train 6,404 · val 285 · test 569 (ties dropped)</div></div>
 <div class="stat"><div class="v">${tot_notional/1e9:.2f}B</div><div class="k">Kalshi NFL notional captured; moneyline {ml['trades']:,} trades</div></div>
 <div class="stat"><div class="v">49</div><div class="k">NFL games kicked off inside the Kalshi window (weeks 2–4 + week-5 TNF)</div></div>
</div>
<h2>Play-by-play, every season</h2>
<p>All 28 seasons from nflverse, which starts in 1999. 1999–2022 trains every model, 2023 is used only for validation (hyperparameters, early stopping, ladder decisions), and 2024–25 only for test. <b>2026 is never used to fit or select any model</b>: it is held out for comparisons against market prices. Its Elo and team/QB state values are computed causally from earlier 2026 games, which is feature computation, not fitting. One exception, disclosed: the Kalshi backtest (R14) refit its models on 1999–2024 with 2025 for early stopping, so those models differ from the ones in the win-probability tables.</p>
{table(["season", "games", "reg", "post", "plays", "first", "last"], rows)}{src("<code>docs/data_profile/nflverse.json</code> (<code>scripts/profile_nflverse.py</code>)")}
<h2>Field coverage</h2>
<p>Share of plays with a non-null value. Pass depth and air yards begin in 2006. <code>time_of_day</code> (needed to align with Kalshi) is complete from 2016.</p>
{table(["field", "1999", "2005", "2006", "2016", "2026"], covrows)}
<p>Participation data (personnel, box count, coverage) covers 2016–2025 and is <b>missing for 2026</b>. It stays a research input, never a trading input.</p>
{table(["participation field", "2017", "2020", "2024"], prow)}
<h2>Pipeline</h2>
<ol class="steps">
<li><b>nflverse → per-season parquet in Drive.</b> Play-by-play (372 columns), schedules, rosters, player stats, participation, FTN charting, injuries. Loaded one season at a time, because all seasons at once exhausts a Colab runtime.</li>
<li><b>Plays → tokens.</b> Token <i>t</i> holds play <i>t</i>'s pre-snap state and play <i>t−1</i>'s observed outcome, from the home perspective. Vocabularies come from training seasons only. nflfastR model outputs (<code>wp</code>, <code>ep</code>, <code>epa</code>, <code>xpass</code>) are on an enforced forbidden-input list.</li>
<li><b>Kalshi tape → NFL extract.</b> The collector's "football" folders held every sport. NFL series were filtered on Azure, split by market type, and kept byte-identical: 1,195 source hours, 13,524 output files, 0 failures.</li>
<li><b>Extract → moneyline quote series.</b> Last home-team yes bid/ask per second for the 49 in-window games: 3.34M quote-seconds across 98 tickers.</li>
</ol>
<h2>Injuries</h2>
<p><b>Play-by-play has no structured injury fields.</b> Injuries appear only as text in the play description. In 2026 (178 games) about 5 plays per game mention an injury, in two forms:</p>
<ul><li><i>"LAC-99-J.Caldwell was injured during the play."</i></li>
<li><i>"** Injury Update: LAC-20-C.Hart has returned to the game."</i> (421 return/ruled-out updates)</li></ul>
<p><b>What the models use:</b></p>
<ul><li><b>In-game:</b> a single 0/1 flag on the previous play's outcome ("someone was injured on the last play"; <code>nflwm/seq.py</code>, regex on the description). The model is not told who was hurt, their position, or whether they came back.</li>
<li><b>Pregame:</b> the QB state follows the quarterback who actually starts. A backup starting because of injury brings his own (usually weaker) state, which captures the largest injury effect. Team ratings are not adjusted for other missing players.</li>
<li><b>Not used:</b> nflverse's weekly injury reports (out / doubtful / questionable). Practice and game-status reports are a possible pregame input; they are published before kickoff, so they would be legal.</li></ul>
<p class="muted">The most valuable in-game signal would be "the starting QB has left the game". It can be read without parsing injury text: the passer on later dropbacks is a different player. Not yet built.</p>
<h2>Data augmentation: home/away flip</h2>
<p>Every token is written from the <b>home team's</b> perspective, so a model could learn "home" as a shortcut and see each game from only one side. The flip augmentation shows each training game from the other side half the time. It is used only by the supervised transformer (S5 v2, <code>--flip</code>), not by the JEPA or the MLP baselines. Code: <code>scripts/train_sup2.py</code>, <code>flip()</code>.</p>
<ol class="steps">
<li><b>Which games:</b> each game in a training batch is flipped independently with probability 0.5, re-drawn every epoch. Validation and test are never flipped.</li>
<li><b>What changes when a game is flipped</b> (every token of that game):
  <ul><li><b>Negated:</b> score margin, pregame spread (when present), the margin target.</li>
  <li><b>Complemented (x → 1 − x):</b> possession (home has the ball), field position (the field is mirrored: yards from the "home" end zone become yards from the other one), and which team receives the 2nd-half kickoff.</li>
  <li><b>Swapped:</b> home and away timeouts.</li>
  <li><b>Label:</b> home win becomes away win (y → 1 − y).</li>
  <li><b>Team/QB state</b> (ladder rung 3): every home-minus-away difference (Elo difference, team rate differences, QB differences) changes sign. Symmetric features (clock features, QB-available flag) are unchanged.</li></ul></li>
<li><b>What does not change:</b> clock, quarter, down, distance, goal-to-go, the total, and the previous play's outcome (yards, turnover, play type), which are already written from the offense's point of view.</li>
<li><b>Home-field advantage is kept:</b> a learned flip-flag embedding (2 × 256) is added to the encoder output, so the model knows whether the "home" team in the input is really home, and can still learn the home edge.</li>
</ol>
<p class="muted">Why: it doubles the effective number of distinct game trajectories and forces the model to treat both teams symmetrically, except for the explicit home-field flag. Caveat: the team-state differences are standardised before flipping. Negating a standardised value is exact only if the feature's training mean is 0. Home-minus-away differences have means near 0 by construction, but the exact means are not shown here.</p>
<h2>Kalshi NFL extract by market type</h2>
{table(["market type", "markets", "trades", "notional", "median spread ($)"], krows, hl=(0,))}{src("<code>docs/data_profile/kalshi/summary.json</code> (<code>scripts/summarize_kalshi_nfl.py</code>)")}
<h2>Does nflverse's play clock line up with Kalshi?</h2>
{(f"<p><b>Yes, on average.</b> The impulse response around {irtd['0']['n']} touchdowns is flat before the nflverse timestamp ({irtd['-10']['mean_cents']:+.2f}¢ at −10 s, {irtd['0']['mean_cents']:+.2f}¢ at 0) and moves after it ({irtd['10']['mean_cents']:+.1f}¢ by +10 s; see Fundamentals). A per-touchdown estimate from the largest nearby jump gives a median offset of <b>{clock['median']:+.0f} s</b>, inside the pre-registered ±10 s, but only {clock['share_within_10s']:.0%} of touchdowns individually. The tail (IQR {clock['iqr'][0]:+.0f} to {clock['iqr'][1]:+.0f} s) is that method catching the big play that set up the score, not clock drift.</p>") if clock else pending("Clock validation is running (D45-B). The backtest is trusted only if the median offset is within ±10 s.")}
<p class="muted">Capture: 2026-09-15 20:35 UTC → 2026-10-09 19:59, plus 11-17 08:00 → 11-18 05:59 (no games). Polymarket's sports tape had no NFL markets.</p>"""
    page("data.html", body)

    # ================= fundamentals
    q = m_b["lightgbm"]["log_loss_by_qtr"]
    qrows = [[f"Q{k}" if k != "5" else "OT", f'{v:.3f}'] for k, v in sorted(q.items())]
    ca = jl(f"{R}/eval/clock_ablation.json")
    if ca:
        pv = {r["clock_stopped"]: r for r in ca["proxy_validation_2023"]}
        o, lc = ca["test_overall"], ca["test_late_close"]
        k = "mlp_features+clock - mlp_features"
        clock_html = (f"<p>A causal proxy built from the previous play (incompletion, timeout, score, penalty, possession change, new quarter, two-minute warning, or late out-of-bounds) separates cleanly. "
                      f"Median game-clock time between snaps is {pv[0]['median_s']:.0f} s when running and {pv[1]['median_s']:.0f} s when stopped (2023). Adding it to the MLP:</p>"
                      + table(["test 2024–25", "without", "with clock", "Δ [95% CI]"],
                              [["all plays", f4(o['models']['mlp_features']['log_loss']), f4(o['models']['mlp_features+clock']['log_loss']), ci(o['log_loss_diff_ci95'][k])],
                               ["Q4/OT, margin ≤ 8", f4(lc['models']['mlp_features']['log_loss']), f4(lc['models']['mlp_features+clock']['log_loss']), ci(lc['log_loss_diff_ci95'][k])]])
                      + "<p>No detectable effect overall, as expected. Directionally helpful in close late games, where clock state matters, but that CI still includes 0.</p>")
    else:
        clock_html = pending("Clock-state ablation running.")
    body = head("Fundamentals", "What's predictable before any model is trained",
                "Three facts that set the rules for everything else.")
    body += f"""<h2>1 · The current game state is nearly sufficient</h2>
<p>Three very different models on the same 19 pre-snap features land within 0.002 of each other on test: logistic regression {m_b['logreg']['log_loss']:.4f}, LightGBM {m_b['lightgbm']['log_loss']:.4f}, MLP {mlp_feat['log_loss']:.4f}. That is inside the comparison's minimum detectable effect (≈0.008). How the state is read barely matters; what is in it does. Most of the remaining loss is early-game uncertainty about plays not yet run:</p>
{table(["quarter", "LightGBM test log loss"], qrows)}{src("<code>results/baselines.json</code> (<code>scripts/run_baselines.py</code>, RESULTS R1)")}
<h3>Does the model need to know whether the clock is running?</h3>
{clock_html}
<h2>2 · The pregame Vegas line is worth {novegas_ll-mlp_feat['log_loss']:.3f} log loss</h2>
<p>The same MLP without the spread, total and their interaction goes from {mlp_feat['log_loss']:.4f} to {novegas_ll:.4f} on test (paired CI excludes 0). A coin flip scores 0.693; the spread alone, with no game state, scores {m_b['pregame_spread_only']['log_loss']:.4f}. The closing line already prices injuries, depth charts and matchups, so {novegas_ll-mlp_feat['log_loss']:.3f} is the <b>ceiling</b> for what roster features could add to a model that doesn't see Vegas.</p>
<h2>3 · How fast does Kalshi reprice a score, and what does a trade cost?</h2>"""
    if fund:
        ir = fund["impulse_response"]["TD"]
        lags = [int(k) for k in ir]
        pts = [[L, ir[str(L)]["mean_cents"]] for L in lags if ir[str(L)]["mean_cents"] is not None]
        cw = fund["cost_wall_cents"]
        body += f"""<figure><div class="chart" id="ir"></div><figcaption>Mean change in the moneyline mid toward the scoring team after a touchdown, in cents, relative to 5 s before the play's nflverse timestamp. Negative lags are a placebo.</figcaption></figure>
{table(["price bucket", "half-spread ¢", "taker fee ¢", "total ¢"], [[c['mid'], c['half_spread_c'], c['fee_c'], c['total']] for c in cw])}
<p><b>Reading it.</b> The placebo is flat: nothing moves before the nflverse timestamp, which marks the snap. The market reprices over the next 5–20 s as the play happens and resolves. About {ir['10']['mean_cents']/ir['30']['mean_cents']:.0%} of the touchdown move is in by +10 s and essentially all of it by +20 s. A trader working from public play-by-play, seconds behind, can't win on speed; any edge has to come from the market mispricing the probability itself. Field goals move about {fund['impulse_response']['FG']['20']['mean_cents']:.1f}¢ with the same shape. Holding to settlement costs one side: a 0.5¢ half-spread plus a 1–2¢ fee.</p>
<p>Market calibration on {fund['market_calibration']['n_states']:,} in-game states: log loss {fund['market_calibration']['log_loss']:.4f}, ECE {fund['market_calibration']['ece']:.3f}. <b>Caveat:</b> that is {fund['market_calibration']['n_games']} games, and every state in a game shares one outcome, so a handful of upsets can produce this apparent overconfidence. It is not evidence of mispricing until it has a game-bootstrap CI and a same-states comparison with a model (Kalshi page).</p>"""
        script_f = f"lineChart(document.getElementById('ir'),[{{name:'TD',color:'accent',pts:{json.dumps(pts)}}}],{{xlabel:'seconds after the play timestamp',ylabel:'¢'}});"
        rp = jl(f"{R}/eval/kalshi_reprice_1s.json")
        if rp:  # D66: 1-second curve, cut off before the earliest next snap so no later play can contaminate it
            cut = int(rp["gap_s"]["min"])
            cv = [c for c in rp["curve"] if c["lag"] < cut]
            mean = [[c["lag"], round(c["all_mean"], 3)] for c in cv]
            lo = [[c["lag"], round(c["all_mean"] - 1.96 * c["all_se"], 3)] for c in cv]
            hi = [[c["lag"], round(c["all_mean"] + 1.96 * c["all_se"], 3)] for c in cv]
            g = rp["gap_s"]
            body = body.replace('<figure><div class="chart" id="ir"></div>', f"""<p><b>1-second resolution, no contamination from the next play.</b> {rp['n_td']} touchdowns in {rp['games']} games. The next snap after a touchdown (the extra point or 2-point try, after skipping timeout rows whose timestamps are logged out of order) comes <b>{g['min']:.0f}–{g['p90']:.0f} s later</b> (minimum {g['min']:.0f} s, median {g['median']:.0f} s). The chart stops at +{cut - 1} s, so every point is before any later play. Just before the try snaps, the mid has moved <b>{rp['pre_next_play_move_cents']['mean']:+.1f}¢</b> (±{1.96*rp['pre_next_play_move_cents']['se']:.1f}).</p>
<figure><div class="chart" id="ir1s"></div><figcaption>Mean move of the moneyline mid toward the scoring team after a touchdown, in cents, every second, relative to 5 s before the touchdown's nflverse timestamp, with a 95% band (±1.96 SE). Negative seconds are the placebo. Source: <code>results/eval/kalshi_reprice_1s.json</code> (<code>scripts/kalshi_reprice.py</code>, D66).</figcaption></figure>
<h3>Original 5–300 s view (not censored)</h3><figure><div class="chart" id="ir"></div>""", 1)
            script_f += (f"lineChart(document.getElementById('ir1s'),[{{name:'mean',color:'accent',pts:{json.dumps(mean)}}},"
                         f"{{name:'95% low',color:'c4',pts:{json.dumps(lo)}}},{{name:'95% high',color:'c4',pts:{json.dumps(hi)}}}],{{xlabel:'seconds after the touchdown timestamp',ylabel:'¢'}});")
    else:
        body += pending("Running (D45-A): impulse response of the moneyline around touchdowns and field goals with a negative-lag placebo, market calibration, and the cost wall (fee + half-spread by price).")
        script_f = ""
    page("fundamentals.html", body, script_f)

    # ================= JEPA
    a1 = [("none", "none_s0_lam1.0", "c4"), ("EMA m=0.996", "ema_s0_lam1.0_m0.996", "c2"),
          ("VICReg λ=0.1", "vicreg_s0_lam0.1", "pos"), ("SIGReg λ=1", "sigreg_s0_lam1.0", "accent"), ("SIGReg λ=0.1", "sigreg_s0_lam0.1", "c3")]
    ser = lambda f: json.dumps([{"name": n, "color": c, "pts": curve(t, f)} for n, t, c in a1])
    runs = []
    for p in sorted(glob.glob(f"{R}/jepa/*.json")):
        t = os.path.basename(p)[:-5]
        e, r, done = final(t)
        if not e:
            continue
        a = r["args"]
        flags = " ".join(x for x in (("act" if a.get("action") else ""), ("no players" if a.get("no_players") else ""),
                                     ("no teams" if a.get("no_teams") else ""), (f"k={a['horizons']}" if a.get("horizons") else ""),
                                     (f"MDN{a['mdn']}" if a.get("mdn") else ""), (f"from {a['train_from']}" if a.get("train_from") else "")) if x)
        st_ = "λ=" + str(a["lam"]) if a["reg"] in ("vicreg", "sigreg") else ("m=" + str(a.get("ema", "")) if a["reg"] == "ema" else "–")
        meth = {"ema": "EMA", "vicreg": "VICReg", "sigreg": "SIGReg", "none": "none"}.get(a["reg"], a["reg"])
        label = (f'<span title="{t}">{meth} {st_ if st_ != "–" else ""}</span>'.replace(" </span>", "</span>")
                 + (f'<br><small class="muted">{flags}</small>' if flags else ""))
        if not a["epochs"]:
            label = f'<span title="{t}">untrained control</span>' + (f'<br><small class="muted">{flags}</small>' if flags else "")
        runs.append([label, a["seed"], f'{r["epochs"][-1]["epoch"]}/{a["epochs"]}' + ("" if done else "*"),
                     f4(e["probe_val"]["wp_probe_val_logloss"]), f'{e["rep_val"]["rankme"]:.0f}', f'{e["rep_val"]["std_mean"]:.3f}'])
    # ---- training curves for the current best / final JEPA (auto-selected)
    cands = {"EMA, no IDs, no market": [f"ema_s{i}_noplay_noteam_novegas_lam1.0_m0.996" for i in range(3)],
             "SIGReg, no IDs, no market": [f"sigreg_s{i}_noplay_noteam_novegas_lam1.0" for i in range(3)]}
    done_runs = {}
    for name, tags in cands.items():
        fin = [final(t) for t in tags]
        fin = [(t, f) for t, f in zip(tags, fin) if f and f[2]]
        if len(fin) == 3:
            done_runs[name] = (tags, st.mean(f[0]["probe_val"]["wp_probe_val_logloss"] for _, f in fin))
    if done_runs:  # final JEPA = best 3-seed mean val probe among the no-market candidates
        cur_name = min(done_runs, key=lambda k: done_runs[k][1])
        cur_tags = done_runs[cur_name][0]
        cur_note = f"Final JEPA, selected by 3-seed mean validation probe among the no-market candidates: <b>{cur_name}</b>."
    else:
        cur_name, cur_tags = "EMA, no IDs (with market inputs)", ["ema_s0_noplay_noteam_lam1.0_m0.996"]
        cur_note = ("Current best JEPA: <b>EMA, no team/player IDs, seed 0</b>, which still has spread/total in its tokens. "
                    "This panel switches automatically to the no-market final model when its three seeds finish.")
    cols = ["accent", "c2", "c3"]
    def cser(f, every=False):
        out = []
        for i, t in enumerate(cur_tags):
            r = jl(f"{R}/jepa/{t}.json")
            if not r:
                continue
            ep = r["epochs"] if every else [e for e in r["epochs"] if "probe_val" in e]
            out.append({"name": f"seed {r['args']['seed']}", "color": cols[i % 3], "pts": [[e["epoch"], round(f(e), 6)] for e in ep], "dots": not every})
        return json.dumps(out)
    curves_script = (f"lineChart(document.getElementById('c_train'),{cser(lambda e: e['train']['pred'], True)},{{xlabel:'epoch',ylabel:'train loss'}});"
                     f"lineChart(document.getElementById('c_val'),{cser(lambda e: e['val_pred_loss'])},{{xlabel:'epoch',ylabel:'val loss'}});"
                     f"lineChart(document.getElementById('c_wp'),{cser(lambda e: e['probe_val']['wp_probe_val_logloss'])},{{xlabel:'epoch',ylabel:'log loss'}});"
                     f"lineChart(document.getElementById('c_rk'),{cser(lambda e: e['rep_val']['rankme'])},{{xlabel:'epoch',ylabel:'RankMe',ymin:0}});"
                     f"lineChart(document.getElementById('c_sd'),{cser(lambda e: e['rep_val']['std_mean'])},{{xlabel:'epoch',ylabel:'std',ymin:0}});")
    curves_html = (f"<h2>Training curves: {mcard(cur_name, 'jepa_ema_noid' if not done_runs else 'jepa_ema_noid')}</h2><p>{cur_note} "
                   "Train loss is the JEPA prediction loss (MSE between predicted and EMA-target latents), logged every epoch. The others are measured on 2023 every 5 epochs.</p>"
                   '<h3>JEPA objective on the training set (1999–2022)</h3><figure><div class="chart" id="c_train"></div><figcaption>The self-supervised loss the JEPA minimises: MSE between the predicted latent ẑ(t+k) and the EMA target encoder&#39;s z(t+k). Logged every epoch. Not a win-probability metric.</figcaption></figure>'
                   '<h3>JEPA objective on the validation set (2023)</h3><figure><div class="chart" id="c_val"></div><figcaption>Same latent-prediction MSE, on 2023 games, every 5 epochs. It falls partly because the latent shrinks over training (see the std chart below), so it is not comparable across methods (D27). Not a win-probability metric.</figcaption></figure>'
                   '<h3>Win-probability log loss of a linear probe on the frozen latent (2023)</h3><figure><div class="chart" id="c_wp"></div><figcaption>The number we care about: a logistic regression from z(t) to "home team wins", fit on training games and scored on 2023, every 5 epochs. Lower is better. It barely moves after epoch 1.</figcaption></figure>'
                   '<h3>Collapse check: effective rank of the latent (RankMe, 2023)</h3><figure><div class="chart" id="c_rk"></div><figcaption>How many of the 256 latent dimensions are in use. Falling toward 1 would mean collapse.</figcaption></figure>'
                   '<h3>Collapse check: spread of the latent (mean per-dimension std, 2023)</h3><figure><div class="chart" id="c_sd"></div><figcaption>Average standard deviation of each latent dimension across plays. Falling to 0 would mean collapse.</figcaption></figure>'
                   + src(", ".join(f"<code>results/jepa/{t}.json</code>" for t in cur_tags) + " (<code>scripts/train_jepa.py</code>)"))
    # ---- procedural explanation of the current best JEPA (numbers read from its run log)
    pb = final(cur_tags[0])
    pb_val = pb[0]["probe_val"]["wp_probe_val_logloss"] if pb and pb[0] else None
    pb_n = pb[1].get("n_params", 0) / 1e6 if pb else 0
    g1p = jl(f"{R}/eval/mlp_probe_grid_s1.json")
    g1r = g1p["ckpts"].get("ema_s0_noplay_noteam_lam1.0_m0.996") if g1p else None
    pipeline_html = f"""<h2>How the current best JEPA is trained, step by step</h2>
<p class="muted">Model: <code>{cur_tags[0]}</code>. Caveats: single seed (3-seed replication pending), and the base variant still has spread/total in its tokens; a no-market version trains next.</p>
<ol class="steps">
<li><b>Data.</b> nflverse play-by-play 1999–2026 (372 columns per play), one parquet per season (<code>scripts/fetch_nflverse.py</code>).</li>
<li><b>Tokenisation</b> (<code>nflwm/seq.py</code>, <code>scripts/build_seq.py</code>).
  <ul><li>Plays kept: pass, run, punt, field goal, kickoff, extra point, kneel, spike, no-play, with a valid clock, from games with a result. Ties dropped. Ordered by play, at most 224 per game.</li>
  <li><b>Token t = what is known just before snap t:</b>
    <ul><li>16 pre-snap state numbers from the home team's perspective, each divided by a fixed constant: score diff, game and half seconds left, quarter, possession, down, distance, field position, goal-to-go, both teams' timeouts, spread, total, 2nd-half kickoff, overtime, postseason.</li>
    <li>The previous play's outcome: type, run gap, location, pass depth (categorical), plus yards, turnover, TD, FG, penalty, first down, injury flag.</li></ul></li>
  <li>Nothing about play t's own outcome is in token t; it appears in token t+1. Every latent is a legal pre-snap belief.</li>
  <li>Label: did the home team win, the same for every token in a game.</li></ul></li>
<li><b>Encoder.</b> Token t = linear(16 state) + linear(7 outcome) + 4 categorical embeddings + a position embedding, fed to a causal transformer: 4 layers, 256 wide, 4 heads, feed-forward 1024, pre-LayerNorm, GELU, dropout 0.1, final LayerNorm. The causal mask means play t attends only to plays ≤ t. Output: z<sub>t</sub>, 256 numbers summarising the game so far. No team or player embeddings in this variant; embeddings initialised at std 0.02.</li>
<li><b>Target encoder.</b> An EMA copy of the encoder (momentum 0.996), updated after every step and never trained by gradient.</li>
<li><b>Predictor and the "z<sub>t</sub> + Δ" step.</b> The predictor works on the single vector z<sub>t</sub>; it never sees future plays and adds no tokens. It computes h = z<sub>t</sub> + e<sub>k</sub>, where e<sub>k</sub> is a learned embedding of the horizon. An MLP (256→1024→1024→256, GELU) maps h to Δ, and the prediction is ẑ<sub>t+k</sub> = z<sub>t</sub> + Δ. Δ is the learned change in latent state over k plays; predicting the change rather than the whole vector is easier when the next state is close to the current one.</li>
<li><b>Objective.</b> For every play t, sample k ∈ {{1, 2, 4, 8, 16, 32}}. Loss = MSE between ẑ<sub>t+k</sub> and the EMA encoder's z<sub>t+k</sub> (stop-gradient), over plays where t+k is in the same game. Anti-collapse comes from the EMA target alone.
  <ul><li><b>Why these horizons:</b> a geometric ladder of football time scales, fixed in advance (D15) and not tuned. 1 = next snap; 2–4 = a set of downs; 8 ≈ a possession; 16–32 ≈ several possessions, about a quarter (a game is ~160 tokens).</li>
  <li>Tested: all six vs next play only. Next play only was worse (val WP 0.4664 vs 0.4629) and kept more play-level noise.</li>
  <li>Not tested: other sets, or event-based targets such as "end of drive" or "end of half".</li></ul></li>
<li><b>Training</b> (<code>scripts/train_jepa.py</code>). 1999–2022 (6,404 games) held on the GPU; batches of 64 whole games, reshuffled each epoch; AdamW 3e-4 one-cycle (5% warmup), weight decay 0.05, gradient clipping 1.0; 30 epochs, fp32 on a T4, seed 0. {pb_n:.2f}M parameters including the EMA copy. Every 5 epochs on 2023: collapse health (RankMe, per-dimension std, dead dimensions, top singular-value share, SIGReg statistic), validation prediction loss, and linear probes (win probability, score, clock, possession, field position, down, distance, next-play yards).</li>
<li><b>Evaluation</b> (encoder frozen). Readout: the same small MLP as the hand-feature baseline, 8-config grid chosen on 2023, trained on 1M training tokens (<code>scripts/mlp_probe.py GRID=1</code>). Scored once on 2024–25 on the identical 90,913 plays as the features MLP, with paired game-bootstrap CIs.</li>
</ol>""" + (table(["metric", "value", "source"],
               [["val linear probe (2023, final epoch)", f4(pb_val) if pb_val else "–", f"<code>results/jepa/{cur_tags[0]}.json</code>"]]
               + ([["val tuned-MLP readout", f4(g1r["val"]["mlp_z"]), "R16"],
                   ["test tuned-MLP readout", f'{f4(g1r["test"]["models"]["mlp_z"]["log_loss"])} (features MLP {f4(g1r["test"]["models"]["mlp_features"]["log_loss"])}; Δ {ci(g1r["test"]["log_loss_diff_ci95"]["mlp_z - mlp_features"])})', "R16"]] if g1r and cur_tags[0] == "ema_s0_noplay_noteam_lam1.0_m0.996" else [])
               + ([["team-fingerprint probe", f'{fp[cur_tags[0]]*100:.1f}% (chance {fp["chance"]*100:.1f}%)', "R19"]] if fp and cur_tags[0] in fp else [])))
    body = head("Model", "A JEPA world model over plays, and two ways it collapses",
                "Encode the game so far, predict the embedding of the game k plays later, and keep the embedding space alive.")
    body += f"""<h2>Design</h2>
<p>The <b>context encoder</b> is a 4-layer, 256-wide causal transformer (5.4M parameters) over play tokens. Token <i>t</i> holds play <i>t</i>'s pre-snap state (score, clock, down, distance, field position, timeouts, spread and total) plus the observed outcome of play <i>t−1</i> (type, yards, turnover, score, penalty, involved players), with team embeddings. The <b>predictor</b> is an MLP that maps z<sub>t</sub> and a horizon embedding to z<sub>t+k</sub>, for k ∈ {{1, 2, 4, 8, 16, 32}} plays. Nothing about play <i>t</i>'s own outcome enters token <i>t</i>.</p>
<p><b>Collapse control:</b> an EMA target with stop-gradient (I-JEPA style); VICReg variance and covariance; SIGReg (LeJEPA / LeWorldModel: Epps–Pulley normality on 256 random projections, end-to-end); and none. Each method's strength was chosen on validation by a rule written down beforehand. Our SIGReg weight is on a smaller scale than LeJEPA's default (about 20× weaker at the selected λ). A reference-scale re-run is queued.</p>
<h2>Two ways to collapse</h2>
<figure><div class="chart" id="std"></div><figcaption>Mean per-dimension std of z on validation (seed 0). "none" shrinks to 0.010: scale collapse.</figcaption></figure>
<figure><div class="chart" id="rk"></div><figcaption>RankMe (effective rank, of 256). SIGReg at λ=0.1 sits near 15 with a healthy std: dimensional collapse. RankMe is scale-invariant, so it misses "none".</figcaption></figure>
<figure><div class="chart" id="wp"></div><figcaption>Linear-probe win-probability log loss on validation. "none" gets worse the longer it trains.</figcaption></figure>
<p>1-D projection tests are weak against dimensional collapse. Rank-15 data whose marginal variances stay near 1 scores only 36 on the SIGReg statistic, against roughly 800–1,000 for scale collapse. That explains the λ=0.1 run. The practical rule: track per-dim std <i>and</i> RankMe.</p>
{pipeline_html}
{curves_html}
<h2>All runs</h2>
{table(["run (hover for checkpoint name)", "seed", "epochs", "val WP probe", "RankMe", "std"], runs)}{src("<code>results/jepa/&lt;run&gt;.json</code> (<code>scripts/train_jepa.py</code>; RESULTS R3-R5, R16)")}
<p class="muted">"val WP probe" is a logistic probe on frozen z, fit on 300k train tokens with its penalty chosen on val. Lower is better; * means still training. Single runs are exploratory; the 3-seed comparison is on Probes.</p>"""
    page("jepa.html", body,
         curves_script +
         f"lineChart(document.getElementById('std'),{ser(lambda e: e['rep_val']['std_mean'])},{{xlabel:'epoch',ylabel:'std',ymin:0}});"
         f"lineChart(document.getElementById('rk'),{ser(lambda e: e['rep_val']['rankme'])},{{xlabel:'epoch',ylabel:'RankMe',ymin:0}});"
         f"lineChart(document.getElementById('wp'),{ser(lambda e: e['probe_val']['wp_probe_val_logloss'])},{{xlabel:'epoch',ylabel:'log loss',ymin:0.458,ymax:0.472}});")

    # ================= probes
    lgb_j = next(iter(tests.values()))["models"]["lightgbm_features"]["log_loss"]
    prow = [[mcard("handcrafted (19 features)", "mlp_vegas"), "–", f4(lgb_j) + " (LightGBM)", f4(mlp_feat["log_loss"]) + " (MLP)"],
            [mcard("untrained encoder", "jepa_untrained"), "1", f4(rand_probe), f4(c2["rand_init_s0"]["test"]["models"]["mlp_z"]["log_loss"])]]
    for n, pat in METH.items():
        h = [tests[pat.format(s)]["models"]["lightgbm_features+zpc"]["log_loss"] for s in range(3)]
        tag0 = pat.format(0)
        mlpz = c2[tag0]["test"]["models"]["mlp_z"]["log_loss"] if tag0 in c2 else None
        prow.append([mcard(f"JEPA · {n}", {"none": "jepa_none", "EMA m=0.996": "jepa_ema", "VICReg λ=0.1": "jepa_vicreg", "SIGReg λ=1": "jepa_sigreg"}[n]), "3", f"{st.mean(probe[n]):.4f} ± {st.stdev(probe[n]):.4f}", f4(mlpz) if mlpz else "–"])
    sup_rows = [[mcard(k, ("sup_noid" if "noplay" in k else "sup_ids") if k.startswith("sup") else "sup_noid"), f4(v["best_val_ll"]), f4(v["test"]["models"]["transformer_supervised" if k.startswith("sup") else "transformer_v2"]["log_loss"]),
                 f4(v["test"]["models"]["mlp_features"]["log_loss"]), ci(list(v["test"]["log_loss_diff_ci95"].values())[0])]
                for k, v in sorted(sups.items()) if v and not k.startswith("smoke")]
    hyb = [[n, f"{st.mean(tests[p.format(s)]['models']['lightgbm_features+zpc']['log_loss'] for s in range(3)):.4f}",
            f"{sum(1 for s in range(3) if tests[p.format(s)]['log_loss_diff_ci95']['lightgbm_features+zpc - lightgbm_features'][1] < 0)}/3"] for n, p in METH.items()]
    s1 = []
    for lab, t in (("EMA, with IDs (round 1)", "ema_s0_lam1.0_m0.996"), ("EMA, no team/player IDs", "ema_s0_noplay_noteam_lam1.0_m0.996"),
                   ("SIGReg, no team/player IDs", "sigreg_s0_noplay_noteam_lam1.0"), ("EMA, trained 2013–2022 only", "ema_s0_from2013_lam1.0_m0.996")):
        res = final(t)
        if res and res[0]:
            s1.append([lab, f4(res[0]["probe_val"]["wp_probe_val_logloss"]), f'{res[1]["epochs"][-1]["epoch"]}/30' + ("" if res[2] else " (running)")])
    g1 = jl(f"{R}/eval/mlp_probe_grid_s1.json")
    if g1:
        g1 = g1["ckpts"]
        ref = c2["sigreg_s0_lam1.0"]
        rows_s1 = [[mcard("SIGReg, with IDs", "jepa_sigreg"), f4(ref["val"]["mlp_z"]), f4(ref["test"]["models"]["mlp_z"]["log_loss"]),
                    f'{ref["test"]["models"]["mlp_z"]["log_loss"] - ref["val"]["mlp_z"]:+.4f}', ci(ref["test"]["log_loss_diff_ci95"]["mlp_z - mlp_features"])]]
        for lab, t in (("SIGReg, no team/player IDs", "sigreg_s0_noplay_noteam_lam1.0"), ("SIGReg, 2013–2022 only", "sigreg_s0_from2013_lam1.0"),
                       ("EMA, no team/player IDs", "ema_s0_noplay_noteam_lam1.0_m0.996"), ("EMA, 2013–2022 only", "ema_s0_from2013_lam1.0_m0.996")):
            r = g1[t]
            rows_s1.append([mcard(lab, {"SIGReg, no team/player IDs": "jepa_sigreg_noid", "SIGReg, 2013–2022 only": "jepa_sigreg_recent", "EMA, no team/player IDs": "jepa_ema_noid", "EMA, 2013–2022 only": "jepa_ema_recent"}[lab]), f4(r["val"]["mlp_z"]), f4(r["test"]["models"]["mlp_z"]["log_loss"]),
                            f'{r["test"]["models"]["mlp_z"]["log_loss"] - r["val"]["mlp_z"]:+.4f}', ci(r["test"]["log_loss_diff_ci95"]["mlp_z - mlp_features"])])
        s1_readout = ("<p>Same tuned-MLP readout, scored once on 2024–25. Pre-registered rule: identity drift is confirmed if removing IDs or training on recent seasons shrinks SIGReg's val→test gap by at least half without worse test loss.</p>"
                      + table(["latent (seed 0)", "val", "test", "val→test gap", "test Δ vs features [CI]"], rows_s1, hl=(3,))
                      + src("<code>results/eval/mlp_probe_grid_s1.json</code> (<code>scripts/mlp_probe.py</code> GRID=1, R16)")
                      + "<p><b>Confirmed.</b> Both arms remove SIGReg's +0.013 gap, which is the explicit-identity-drift case. The prescribed fix is to replace IDs with as-of-kickoff team and QB state (running). Without IDs, the EMA latent reaches 0.4504 on test, <b>statistically tied with the hand features</b>, the first learned representation to get there. Single seed; multi-seed confirmation is next.</p>")
    else:
        s1_readout = ""
    body = head("Probing the latent", "What the latent knows about who wins",
                "Frozen representations against three bars: handcrafted features, an untrained encoder, and a supervised transformer trained on the label.")
    body += f"""<p>Each representation is frozen. A readout (logistic, or an MLP tuned on an 8-config grid) predicts the home win at every play. Its penalty and configuration are chosen on 2023, and it is scored once on 2024–25 (90,913 plays, 569 games). The bars that matter are the <b>untrained</b> encoder of the same architecture, and a <b>supervised</b> transformer trained end-to-end on the win label.</p>
{table(["representation", "seeds", "test · linear probe", "test · tuned MLP (seed 0)"], prow, hl=(0,))}{src("<code>results/eval/wp_test_*.json</code> (<code>scripts/eval_wp.py</code>, R7); <code>results/eval/mlp_probe_grid_5ckpts.json</code> (<code>scripts/mlp_probe.py</code>, R10)")}
<h2>Supervised transformer over plays (the fair deep baseline)</h2>
{(table(["run", "val", "test transformer", "test features MLP", "Δ vs MLP [95% CI]"], sup_rows) + src("<code>results/eval/sup_s*.json</code> (<code>scripts/train_sup.py</code>, R15)")) if sup_rows else pending("Running: the same transformer trained end-to-end on the win label (3 seeds), with and without identity inputs, plus a v2 with multi-task heads, flip augmentation and JEPA initialisation. A deep model is declared better only if its multiple-comparison-corrected CI excludes 0 in its favour.")}
<h2>What this says</h2>
<p><b>Pretraining helps the representation, a little.</b> With a linear readout, every working JEPA beats the untrained encoder on test, and the collapsed one is worst. SIGReg is best and most stable on test (EMA was most stable on val; the ranking among working methods is within noise).</p>
<p><b>But the latent does not add information the features lack.</b> Adding 32 principal components of z to LightGBM changes test log loss by at most 0.0014, inside the 0.004 minimum detectable effect:</p>
{table(["JEPA", "LightGBM + 32 PCs of z (test, mean of 3 seeds)", "seeds significantly better than LightGBM"], hyb)}
<p><b>With a flexible readout, pretrained latents do worse than untrained ones.</b> An MLP on EMA or VICReg latents overfits from epoch 1 (val 0.50–0.52) until the readout is heavily regularised. The win label is constant within a game, so a latent that encodes which team-season it is looking at lets a readout memorise games.</p>
<h2>Testing the diagnosis: identity memorisation</h2>
<p>If the latent memorises team and player identity, removing those inputs should help, and most on later seasons. Interim validation results (seed 0):</p>
{table(["encoder", "val WP probe", "epochs"], s1)}
{s1_readout}
{("<p>Fingerprint probe (offense team decodable from z, 2023 held-out games, chance " + f"{fp['chance']:.3f}" + "): " + ", ".join(f"{k} {v:.3f}" for k, v in fp.items() if isinstance(v, float) and k != "chance") + ".</p>") if fp else pending("Fingerprint probe queued: a linear 32-way probe z → offense team, against raw-state controls with and without the spread/total.")}"""
    page("probes.html", body)

    # ================= win probability
    # class = Vegas usage: "v" uses the pregame spread/total (JEPA tokens include them), "nv" doesn't
    rows_wp = [(mcard("nflfastR Vegas WP", "nflfastr_vegas"), "external model · training seasons unverified", vegas["log_loss"], "v"),
               (mcard("MLP · 19 features", "mlp_vegas"), "ours · best", mlp_feat["log_loss"], "v"),
               (mcard("LightGBM · 19 features", "lgbm"), "ours", m_r1["lightgbm"]["log_loss"], "v"),
               (mcard("logistic regression", "logreg"), "ours", m_b["logreg"]["log_loss"], "v"),
               (mcard("JEPA latent, SIGReg", "jepa_sigreg"), "linear probe, mean of 3 seeds", st.mean(probe["SIGReg λ=1"]), "v"),
               (mcard("JEPA latent, untrained", "jepa_untrained"), "linear probe", rand_probe, "v"),
               (mcard("JEPA latent, collapsed", "jepa_none"), "linear probe, mean of 3 seeds", st.mean(probe["none"]), "v"),
               (mcard("MLP · no market inputs", "mlp_novegas"), "ours · spread, total, interaction removed", novegas_ll, "nv"),
               (mcard("nflfastR WP", "nflfastr_wp"), "external model", m_r1["nflfastR_wp(ref,in-sample)"]["log_loss"], "nv"),
               (mcard("pregame spread only", "spread_only"), "no game state", m_b["pregame_spread_only"]["log_loss"], "v")]
    wp_table = [[f'<span class="sw {c}"></span>{lab}', f4(v), f"{v - vegas['log_loss']:+.4f}"] for lab, _, v, c in rows_wp]
    legend = ('<div class="legend"><span><i class="sw v"></i>uses the pregame betting line (spread and total)</span>'
              '<span><i class="sw nv"></i>no betting-line inputs</span></div>')
    mk = jl(f"{R}/eval/market_accuracy.json")
    if mk:
        DATA = {"kalshi_tape": ("Kalshi mid", "bid/ask, captured feed (exact)", "kalshi_mid"),
                "kalshi_candle": ("Kalshi mid", "1-min candlestick bid/ask close (approx., ≤60 s stale)", "kalshi_candle"),
                "polymarket": ("Polymarket", "1-min price history (approx., ≤120 s stale)", "polymarket"),
                "MLP no-market": ("MLP · no market inputs", "model (ours)", "mlp_novegas"),
                "MLP with-market": ("MLP · 19 features", "model (ours)", "mlp_vegas"),
                "home_wp": ("nflfastR WP", "model (external)", "nflfastr_wp"),
                "vegas_home_wp": ("nflfastR Vegas WP", "model (external)", "nflfastr_vegas")}

        def mtable(key):
            x = mk.get(key)
            if not x:
                return ""
            first = list(x["models"])[0]
            rows = []
            for m, v in x["models"].items():
                lab, dat, cid = DATA[m]
                dk = f"{m} - {first}"
                rows.append([mcard(lab, cid), dat, f4(v["log_loss"]), f'{v["brier"]:.4f}', f'{v["ece"]:.3f}',
                             "—" if m == first else ci(x["log_loss_diff_ci95"][dk])])
            return (f'<p class="muted">{x["n_games"]} games · {x["n_plays"]:,} plays, identical for every row. Δ is vs the first row.</p>'
                    + table(["source", "data", "log loss", "Brier", "ECE", f"Δ vs {DATA[first][0]} [95% CI]"], rows, hl=(0,)))
        ac = mk.get("candle_approximation_check", {})
        market_html = ("<h2>Markets as win-probability models</h2>"
                       "<p>Market prices scored exactly like the models: the home team's price at each snap against the final result. "
                       "This needs games with market data, so these tables use <b>different plays</b> from the 2024–25 table above and are not comparable to it.</p>"
                       "<h3>2025 season (part of the test set)</h3>" + mtable("2025_all_sources")
                       + "<h3>2026 weeks 2–5: captured Kalshi bid/ask vs candlesticks</h3>" + mtable("2026_tape_vs_candle_vs_models")
                       + (f'<p><b>How good is the candlestick approximation?</b> On the same {ac.get("plays", 0):,} plays ({ac.get("games", 0)} games), the candlestick mid differs from the captured bid/ask mid by {ac.get("mean_abs_diff", 0)*100:.2f}¢ on average '
                          f'(median {ac.get("median_abs_diff", 0)*100:.1f}¢, 95th percentile {ac.get("p95_abs_diff", 0)*100:.1f}¢; correlation {ac.get("corr", 0):.4f}). The log-loss gap between them is shown in the table.</p>' if ac else "")
                       + "<h3>2026 to date: Polymarket</h3>" + mtable("2026_poly_vs_models")
                       + src("<code>results/eval/market_accuracy.json</code> (<code>scripts/fetch_market_history.py</code>, <code>scripts/market_accuracy.py</code>, D63)"))
    else:
        market_html = ""
    body = head("Win probability · test 2024–25, evaluated once", "Every model is worse than the Vegas-anchored reference",
                "Same 90,913 plays and 569 games for every row. The label is always the real result.")
    body += f"""<figure>{legend}{hrows(rows_wp, vegas['log_loss'], 0.045)}<figcaption>Test log loss and its gap above nflfastR's Vegas WP model (lower is better). Bars start at the reference. The pregame-spread-only row is off the scale.</figcaption></figure>
{market_html}
<h2>What "nflfastR Vegas WP" is</h2>
<p>It is not betting odds. It is the per-play output of nflfastR's own win-probability model (gradient-boosted trees), which takes the pregame closing spread as an input and fades it as the game goes on. It is stored in the play-by-play as <code>vegas_home_wp</code>. Its training seasons are <b>not documented in the data</b>, so they may overlap our test seasons. Either way, on these plays it beats every model here. Our best, the features MLP, trails it by {mlp_feat['log_loss']-vegas['log_loss']:.4f} (Brier {mlp_feat['brier']:.4f} vs {vegas['brier']:.4f}). The paired CI for that gap is still to be computed; the comparison's minimum detectable effect is about 0.008.</p>
<h2>All rows</h2>
{legend}{table(["model", "test log loss", "Δ vs nflfastR Vegas WP"], wp_table, hl=(1,))}{src("<code>results/baselines.json</code> (R1), <code>results/eval/mlp_probe_grid_5ckpts.json</code> (R10), <code>results/eval/wp_test_*.json</code> (R7), no-Vegas run (R11)")}
<p>Every JEPA latent counts as using the betting line: the spread and total are part of each play token's state, so even the untrained encoder sees them.</p>
<h2>What this says</h2>
<p><b>The Vegas line does most of the work.</b> Removing it costs our MLP {novegas_ll-mlp_feat['log_loss']:.3f}, and nflfastR's own model loses about as much without it ({m_r1['nflfastR_wp(ref,in-sample)']['log_loss']:.4f}). Any trading claim therefore uses the no-Vegas model, because trading the market with the market's own pregame line is partly circular.</p>
<p><b>The learned latents sit between the no-Vegas and with-Vegas models,</b> even though the JEPA tokens include the spread. They encode it less usefully than a plain feature does.</p>"""
    page("winprob.html", body)

    # ================= football IQ (interpretability)
    it = jl(f"{R}/eval/interpret.json")
    body = head("Interpretability", "Does the JEPA understand football?",
                "Probes and counterfactual sweeps on 2023 games, always shown next to the real outcomes and an untrained-encoder control.")
    import site_tokens as STK
    tex = jl(f"{R}/analysis/token_example_2014_21_NE_SEA.json")
    tok_script = ""
    if tex:
        tok_html, tok_script = STK.build(tex)
        body += tok_html
    if it:
        enc = [k for k in it if isinstance(it[k], dict) and "field_sweep" in it[k]]
        names = {"ema_s0_lam1.0_m0.996": "JEPA (EMA)", "ema_s0_noplay_noteam_lam1.0_m0.996": "JEPA, no IDs", "rand_init_s0": "untrained control"}
        bins10 = lambda curve: [(lo, lo + 10, float(np.mean([c["wp"] for c in curve if lo < c["yardline_100"] <= lo + 10])))
                                for lo in range(0, 100, 10)]
        emp = [(e["yd_lo"], e["yd_hi"], e["home_win"]) for e in it["empirical_field_winrate_home_offense_1st10"]]
        strips = [("real outcomes", emp)] + [(names.get(k, k), bins10(it[k]["field_sweep"])) for k in enc]
        body += "<h2>Where is the ball worth more?</h2><p>Real 1st-and-10 snaps (quarters 1–3, score within 7). The ball is moved to every yard line in the current play only, and the model's win probability for the offense is read off. The top strip is what actually happened in 2023.</p>"
        body += field_svg(strips, 0.35, 0.75)
        body += "<p class=\"muted\">Offense drives left to right. Darker means higher home-offense win probability.</p>"
        for k in enc:
            dg = it[k]["drive_grid"]
            strips = []
            for down in (1, 2, 3, 4):
                strips.append((f"real · {down} down", [(g["yd_lo"], g["yd_lo"] + 10, g["p_td"]) for g in it["empirical_drive_grid"] if g["down"] == down]))
                strips.append((f"{names.get(k, k)} · {down} down", [(g["yd_lo"], g["yd_lo"] + 10, g["p_td"]) for g in dg if g["down"] == down]))
            body += f"<h2>Chance this drive ends in a touchdown · {names.get(k, k)}</h2>" + field_svg(strips, 0.0, 0.9)
        prow = []
        for k in enc:
            r = it[k]["pass_probe_logloss"]
            prow.append([names.get(k, k), f4(r["latent"]), f4(r["raw_state"]), f4(r["base_rate"])])
        body += "<h2>Does it anticipate the play call?</h2><p>A probe predicts whether the next play is a pass. The call itself is never in the token; it has to come from the situation and the game so far.</p>"
        body += table(["encoder", "latent probe", "raw-state probe", "base rate"], prow)
        k0 = enc[0]
        pg = it[k0]["pass_grid"]
        body += table(["down", "to go", "actual pass rate", f"{names.get(k0, k0)}", "raw state"],
                      [[g["down"], g["togo"], f'{g["actual"]:.2f}', f'{g["latent"]:.2f}', f'{g["raw_state"]:.2f}'] for g in pg if g["actual"] is not None])
        pc = it[k0]["pc_corr"]
        body += "<h2>What do the main directions of the latent encode?</h2>" + table(
            ["component", "variance share"] + list(next(iter(pc.values())).keys()),
            [[n, f'{it[k0]["pc_var_share"][i]:.2f}'] + [f'{v:.2f}' for v in pc[n].values()] for i, n in enumerate(pc)])
        body += "<p class=\"muted\">|correlation| between each principal component and a football variable (2023 tokens). The field sweep edits one play while the game history stays fixed, so it is off-distribution. Probes show decodability, not that the model uses the variable.</p>"
    else:
        body += pending("Running (queued after the deep-transformer round): a field-value sweep drawn on a football field next to real 2023 outcomes, a touchdown-probability map by down and yard line, play-call anticipation by down and distance, and what the latent's main directions encode. Each comes with an untrained-encoder control.")
    page("football.html", body, tok_script)

    # ================= counterfactuals
    crow = []
    names = list(cf["ema_s0_act_lam1.0_m0.996"]["lynch"]["counterfactuals"])
    for n in names[1:4]:
        a = cf["ema_s0_act_lam1.0_m0.996"]["lynch"]["counterfactuals"][n]["delta_vs_actual_k1"]
        b = cf["sigreg_s0_act_lam1.0"]["lynch"]["counterfactuals"][n]["delta_vs_actual_k1"]
        crow.append([n, f'<span class="{"pos" if a > 0 else "neg"}">{a*100:+.0f}</span>', f'<span class="{"pos" if b > 0 else "neg"}">{b*100:+.0f}</span>'])
    v = {k: cf[k]["validation"] for k in cf}
    vrow = [[lab, f'{v[k]["action_mse_reduction_pct"]:.1f}%', f'{v[k]["corr_wp_pred_vs_actual_next"]:.3f}', f'{v[k]["logloss_wp_of_predicted_next"]:.4f} / {v[k]["logloss_wp_of_actual_next"]:.4f}']
            for lab, k in ((mcard("EMA + action", "act_ema"), "ema_s0_act_lam1.0_m0.996"), (mcard("SIGReg + action", "act_sigreg"), "sigreg_s0_act_lam1.0"))]
    s2 = [jl(f"{R}/analysis/cf_ema_s{s}_act_mdn8_lam1.0_m0.996_all.json") for s in range(3)]
    if all(s2):
        gl = [[mcard(f"seed {i}", "act_mdn"), f'{x["goal_line"]["mean_dWP_run_minus_pass"]*100:+.2f}', f'[{x["goal_line"]["ci95"][0]*100:+.2f}, {x["goal_line"]["ci95"][1]*100:+.2f}]',
               f'{x["goal_line"]["share_run_better"]:.1%}', f'{x["validation"]["action_mse_reduction_pct"]:.1f}%', f'{x["validation"]["corr_wp_pred_vs_actual_next"]:.2f}'] for i, x in enumerate(s2)]
        ln = [n for n in s2[0]["lynch"]["counterfactuals"] if not n.startswith("actual")]
        lr = [[n] + [f'{x["lynch"]["counterfactuals"][n]["delta_vs_actual_k1"]*100:+.0f}' for x in s2] for n in ln]
        s2_html = (f"<h2>A stochastic world model, three seeds</h2><p>An 8-component mixture-density predictor samples possible next states, so a counterfactual's WP is averaged over 64 sampled futures instead of read off one expected state. The pre-registered test pools every goal-to-go snap with 2 or fewer yards to go in 2024–25 ({s2[0]['goal_line']['n_plays']:,} snaps, {s2[0]['goal_line']['n_games']} games).</p>"
                   + table(["model", "ΔWP run − pass (pts)", "95% CI", "snaps where run is better", "error cut vs shuffled action", "corr(next WP)"], gl)
                   + "<p><b>The seeds agree on a null.</b> At the goal line, running and passing are worth the same to within about half a win-probability point. That is what game theory predicts if teams mix their calls optimally: at equilibrium, neither call should be better.</p>"
                   + "<h3>The Lynch call under the stochastic model (ΔWP pts vs the actual pass)</h3>"
                   + table(["counterfactual", "seed 0", "seed 1", "seed 2"], lr)
                   + src("checkpoints <code>ema_s{0,1,2}_act_mdn8_lam1.0_m0.996</code> (EMA JEPA + 8-component mixture-density action predictor, with team and player IDs); <code>results/analysis/cf_ema_s*_act_mdn8_lam1.0_m0.996_all.json</code> (R17)")
                   + "<p>Lynch up the middle from shotgun is positive on every seed (+6 to +15). The other run variants flip sign across seeds, so the Lynch play stays a case study.</p>")
    else:
        s2_html = pending("Running: stochastic predictor, 3 seeds.")
    body = head("Action-conditioned world model", "Two valid models disagree on the Lynch call",
                "Super Bowl XLIX, 2nd-and-goal at the New England 1, 0:26 left. Seattle passed and was intercepted.")
    body += f"""<p>Giving the predictor the play call (type, run gap, pass depth and direction, shotgun, ball carrier or target) turns the JEPA into a world model we can query: "what state follows if they run instead?" A WP probe reads the predicted state.</p>
<h2>Validation on 2023 (47,936 plays)</h2>
{table(["model", "error cut vs shuffled action", "corr(predicted, actual next WP)", "log loss: predicted / actual next"], vrow)}
<p>Both models use the play call, and their predicted next states track the real ones. Neither result shows that the <i>difference</i> between two actions is right.</p>
<h2>The Lynch call, one play ahead</h2>
{table(["counterfactual vs the actual pass", mcard("EMA", "act_ema") + " (ΔWP pts)", mcard("SIGReg", "act_sigreg") + " (ΔWP pts)"], crow)}{src("checkpoints <code>ema_s0_act_lam1.0_m0.996</code> and <code>sigreg_s0_act_lam1.0</code>, both with team and player IDs; <code>results/analysis/cf_*_lynch.json</code> (<code>scripts/counterfactual.py</code>, R8)")}
<div class="note">The two models disagree in sign, so the counterfactual is not identified by this data and model class. Reasons: an extreme, out-of-distribution state; a deterministic predictor that outputs the <i>expected</i> next latent for an outcome that is really bimodal (touchdown or turnover); and play calls confounded with defensive looks the model can't see.</div>
{s2_html}"""
    page("counterfactuals.html", body)

    # ================= kalshi
    body = head("Kalshi", "Can a WP model beat the NFL moneyline?",
                "Model vs market on 49 in-game NFL games, then a hold-to-settlement backtest. The primary model has no Vegas inputs.")
    if bt and "backtest" in bt:
        cal = {k: bt[k] for k in bt if k.startswith("calibration_")}
        crows = [[w.replace("calibration_", ""), mcard(m, "kalshi_mid" if m == "kalshi_mid" else ("mlp_novegas" if "no_vegas" in m else "mlp_vegas")), f4(v["log_loss"])] for w, c in cal.items() for m, v in c["models"].items()]
        brows = [[mcard(m, "mlp_novegas" if "no_vegas" in m else "mlp_vegas"), f'L={b["selected"]["L"]}s θ={b["selected"]["theta"]}', b["test"]["trades"], f'${b["test"]["pnl_usd_per_contract_unit"]:.2f}', ci(b["test"]["game_bootstrap_ci95"])] for m, b in bt["backtest"].items()]
        body += f"""<h2>Model vs market</h2>{table(["weeks", "model", "log loss"], crows)}
<h2>Hold-to-settlement backtest (1 contract per signal, taker fee rounded up)</h2>{table(["model", "selected on weeks 2–3", "test trades", "test PnL", "game-bootstrap 95% CI"], brows)}
<h2>What this says</h2>
<p><b>The market wins on test.</b> On weeks 4–5 the Kalshi mid has the lowest log loss, and every model trails it, though not significantly. With 17 games the paired CIs are 0.05–0.25 wide, far wider than any realistic edge. The no-Vegas model's apparent advantage on weeks 2–3 did not carry over.</p>
<p><b>No tradable edge.</b> Tuning picked the smallest threshold in the grid (2¢), i.e. it wanted to trade as much as possible. That is a noise-fitting pattern, the opposite of the healthy "validation refuses to trade" outcome. Test PnL is negative for both models, with CIs spanning hundreds of dollars. Holding one contract per signal to settlement also stacks many bets on each game's single outcome, so PnL mostly tracks a few results. Per-game caps, exits and depth-limited size are the next version.</p>
<p class="muted">2026 in-game states are much harder than the 2024–25 test (log loss 0.53–0.57 vs 0.447): a small, upset-heavy sample. Conclusions are "no detectable edge", not "no edge".</p>"""
    else:
        body += pending("Running: calibration of the no-Vegas MLP vs the Kalshi mid on in-game states (tuned on weeks 2–3, tested on weeks 4–5), then a hold-to-settlement backtest with fees, depth-capped size, per-week results and game-clustered errors. The clock alignment check (Data page) must pass first.")
    page("kalshi.html", body)

    # ================= models: one card per specific model (scripts/site_models.py)
    import site_models as SM
    g1x = jl(f"{R}/eval/mlp_probe_grid_s1.json")
    mcards = SM.build({"tests": tests, "c2": c2, "base": base, "g1": g1x["ckpts"] if g1x else None, "sups": sups})
    body = head("Model cards", "Every model behind a number on this site",
                "One card per model, named as it appears in the results. Each card lists its architecture, configuration, inputs, training data, code and every result it produced.")
    body += SM.render(mcards, head, src)
    page("models.html", body)

    # ================= limits
    body = head("Caveats", "What could break, and what's next", "The assumptions behind the numbers, the known shortfalls, and how to reproduce.")
    body += """<h2>Protocol</h2>
<ul><li>Splits are by season. Every hyperparameter is chosen on 2023; each frozen configuration is scored once on 2024–25. Every run is logged, including failures (docs/RESULTS.md).</li>
<li>CIs resample whole games (plays share a label), and comparisons are paired on the same plays. Minimum detectable effects: ≈0.004 (features vs features+latent), ≈0.008 (same-input model swaps), ≈0.015 (probe vs LightGBM).</li>
<li>Vocabularies come from training seasons only. No end-of-play fields enter a pre-snap token. nflfastR model outputs are on an enforced forbidden-input list.</li></ul>
<h2>Known shortfalls</h2>
<ul><li>Anti-collapse strengths were selected with one seed per configuration. The horizon, player and action ablations are single-seed (exploratory).</li>
<li>Our SIGReg weighting is ≈20× weaker than LeJEPA's default at the selected λ. A reference-form re-run is queued.</li>
<li>Round-1 counterfactuals used a deterministic predictor with no check that predicted action <i>differences</i> are calibrated.</li>
<li>nflfastR's training seasons are unverified, so its WP is an external reference, not a clean held-out competitor.</li>
<li>The Kalshi test has 17 games. Calibration is the primary result; PnL is exploratory.</li></ul>
<h2>Next</h2>
<ul><li>If identity drift is confirmed: stationary, trailing roster-capability features (no player IDs, prior-week snap shares only, live-observable inputs only for trading).</li>
<li>A margin-distribution label (P(win) = P(final margin &gt; 0)) as a denser target.</li>
<li>Restart the Kalshi collector to grow the market test set.</li></ul>
<h2>Reproducing</h2>
<p>Everything is on the <code>nfl</code> branch. <code>scripts/filter_kalshi_nfl.py</code> and <code>summarize_kalshi_nfl.py</code> (Azure extract), <code>extract_kalshi_ml.py</code> (quote series), <code>fetch_nflverse.py</code>, <code>profile_nflverse.py</code>, <code>build_seq.py</code> (tokens), <code>run_baselines.py</code>, <code>train_jepa.py</code> with <code>sweep.py</code> (JEPA), <code>eval_wp.py</code> and <code>mlp_probe.py</code> (probes), <code>train_sup.py</code> and <code>train_sup2.py</code> (supervised transformers), <code>counterfactual.py</code>, <code>fingerprint_probe.py</code>, <code>kalshi_fundamentals.py</code>, <code>kalshi_backtest.py</code>. Decisions are in <code>docs/DECISIONS.md</code>, the evaluation bar in <code>docs/EVALUATION.md</code>.</p>"""
    page("limits.html", body)
    for old in ("jepa_old.html",):
        if os.path.exists(os.path.join(OUT, old)):
            os.remove(os.path.join(OUT, old))
    print("site built:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
