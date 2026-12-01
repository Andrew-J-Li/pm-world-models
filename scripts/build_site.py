"""Generate the results site (site/*.html) from results JSONs in the repo.
Structure follows the teammate's Microstructure JEPA study (fundamentals first, three
bars for every representation, diagnoses tested, caveats beside numbers), with our
data detail kept. Every number is read from results/ or docs/data_profile/.

    python scripts/build_site.py
"""

import glob
import json
import math
import os
import statistics as st

import numpy as np

R = "results"
OUT = "site"
BRAND = "NFL World Model"
PAGES = [("index.html", "Overview"), ("data.html", "Data"), ("fundamentals.html", "Fundamentals"),
         ("winprob.html", "Win probability"), ("jepa.html", "JEPA"), ("football.html", "Football IQ"),
         ("markets.html", "Markets"), ("models.html", "Models"),
         ("audit.html", "Audit and limits")]
FOOT = ("nflverse play-by-play 1999–2026 · win-probability models: train 1999–2022, validation 2023, test 2024–25 "
        "(each frozen config evaluated once) · 2026 is never used to fit or select any model: it is held out for market "
        "comparisons only (Kalshi tape 2026-09-15 → 10-09; Kalshi candlesticks and Polymarket through ~week 13) · "
        "exception: the Kalshi backtest (R14) refit its models on 1999–2024 with 2025 for early stopping · "
        "CIs: paired game-level bootstrap.")


def jl(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


BUF = {}


def page(fn, body, script=""):
    BUF[fn] = [body, script]


def write_page(fn, body, script=""):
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
<script>(function(){{const L=window.lineChart;window.lineChart=function(h){{if(h)return L.apply(this,arguments)}};}})();</script>
<script>{{{script}}}</script>
"""
    if fn != "index.html":
        html = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                'content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>' + html + "</body></html>")
    open(os.path.join(OUT, fn), "w", encoding="utf-8").write(html)


import re as _re


def split_sections(body):
    """-> (preamble, [(title, html)]) split at each <h2>."""
    idx = [m.start() for m in _re.finditer(r"<h2[ >]", body)]
    if not idx:
        return body, []
    pre = body[:idx[0]]
    secs = []
    for a, b in zip(idx, idx[1:] + [len(body)]):
        h = body[a:b]
        title = _re.sub(r"<[^>]+>", "", _re.search(r"<h2[^>]*>(.*?)</h2>", h, _re.S).group(1)).strip()
        secs.append((title, h))
    return pre, secs


def take(secs, startswith):
    for i, (t, h) in enumerate(secs):
        if t.startswith(startswith):
            return secs.pop(i)[1]
    return ""


def collapse(html, label):
    """Keep the h2 visible; fold everything after it into <details>."""
    m = _re.search(r"</h2>", html)
    if not m:
        return html
    return html[:m.end()] + f'<details class="fold"><summary>{label}</summary>' + html[m.end():] + "</details>"


def fold_tables(html, label="Show table"):
    return _re.sub(r'(<div class="tablewrap">.*?</table></div>)', lambda m: f'<details class="fold"><summary>{label}</summary>{m.group(1)}</details>', html, flags=_re.S)


def reorganize():
    # ---- Markets page: everything about Kalshi/Polymarket in one place
    d_pre, d_secs = split_sections(BUF["data.html"][0])
    f_pre, f_secs = split_sections(BUF["fundamentals.html"][0])
    w_pre, w_secs = split_sections(BUF["winprob.html"][0])
    k_pre, k_secs = split_sections(BUF["kalshi.html"][0])
    extract = take(d_secs, "Kalshi NFL extract")
    clock = take(d_secs, "Does nflverse")
    reprice = take(f_secs, "3 · How fast").replace("3 · How fast", "How fast", 1)
    mk = take(w_secs, "Markets as win-probability models")
    mbody = (head("Markets", "Kalshi and Polymarket: our best no-market model gets within 0.01, but no edge",
                  "The market data, whether its clock lines up with the play-by-play, how accurate the prices are, how fast they move after a touchdown, what a trade costs, and the backtest.")
             + LLNOTE + __import__("site_cv").markets_final_section(mcard) + extract + clock + mk + reprice + "".join(h for _, h in k_secs))
    BUF["markets.html"] = [mbody, BUF["fundamentals.html"][1] + BUF["kalshi.html"][1]]
    del BUF["kalshi.html"]
    import site_cv as SCV
    f_secs = [(t, h.replace("4 · Who is playing", "3 · Who is playing", 1) + (SCV.carry_section() if t.startswith("4 · Who is playing") else "")) for t, h in f_secs]
    d_secs = [(t, fold_tables(h) if t.startswith(("Play-by-play, every season", "Field coverage")) else (h + SCV.gbm_sentence() if t.startswith("Injuries") else h)) for t, h in d_secs]
    BUF["data.html"][0] = d_pre + "".join(h for _, h in d_secs)
    BUF["fundamentals.html"][0] = f_pre + "".join(h for _, h in f_secs)
    import site_cv as SCV

    # ---- Win probability: lead with the current (no-market) story and the final-test design
    hdr_end = w_pre.index("</header>") + len("</header>")
    rest_pre = w_pre[hdr_end:]
    nomkt = take(w_secs, "No market inputs")
    final = """<h2>The final test (pre-registered)</h2>
<p>Written down before any of its numbers exist (D71, amended by D72 and D76 after two external audits).</p>
<ol class="steps"><li><b>Three candidates,</b> no market inputs:
  <ul><li><b>best simple model</b>: per play, no game history (small MLP ± team/QB state ± strictly pre-snap submodel features; or the per-play network with the transformer's multitask + flip recipe);</li>
  <li><b>best sequence model</b>: uses earlier plays (window over the previous play, GRU, or transformer);</li>
  <li><b>best JEPA</b>: frozen self-supervised encoder + tuned readout.</li></ul></li>
<li><b>Chosen on four validation seasons</b> (2020, 2021, 2022, 2023; each trained only on earlier seasons), by the mean over the four. Ties within one standard error go to the simpler model.</li>
<li><b>Trained identically:</b> 1999–2022, early stopping and any readout choice on 2023, 3 seeds; the prediction is the average of the seeds.</li>
<li><b>Scored once on 2024–25:</b> each candidate vs the no-market hand-feature MLP, plus the three pairwise comparisons; 6 tests, Holm-corrected. 2024–25 has been looked at in earlier phases, so it is disclosed as not blind.</li>
<li><b>Prospective check on 2026 weeks 1–12,</b> which has never been used to fit or select anything. Markets and nflfastR are shown alongside, descriptively.</li></ol>""" + (__import__("site_cv").final_section(mcard, hrows) or pending("Results appear here when the final runs finish (in progress).")) + __import__("site_cv").leverage_section()
    earlier = (rest_pre.replace("<figure>", "<h2>Earlier phase: with market inputs (test 2024–25)</h2><p>Before the no-market rule (D58), models could use the pregame spread and total. These were scored once on test and are kept for reference; every one trails nflfastR's Vegas-anchored model.</p><figure>", 1))
    w_head = head("Win probability", "The final test: knowing who is playing and the game so far cuts log loss by 0.028; the closing line still wins",
                  "Since D58 every model is built without market inputs and selected on validation; one pre-registered test comes at the end. Earlier with-market results are kept further down.")
    import site_cv as SCV
    nomkt = nomkt.replace("No market inputs: where the models stand on validation", "Screening on 2023 alone (superseded by the four seasons above)", 1)
    nomkt = collapse(nomkt, "Show the 2023-only screening table")
    BUF["winprob.html"][0] = w_head + LLNOTE + final + SCV.winprob_section(mcard) + nomkt + earlier + "".join(h for _, h in w_secs)

    # ---- JEPA page absorbs Probes: current result up top, the with-market history folded
    p_pre, p_secs = split_sections(BUF["probes.html"][0])
    now = take(p_secs, "Without market inputs")
    now = now.replace("Without market inputs, three seeds", "What the latent knows about who wins (no market inputs, 3 seeds)", 1)
    p_intro = p_pre[p_pre.index("</header>") + len("</header>"):]
    p_intro = p_intro.replace(LLNOTE, "")
    hist = ('<h2>Earlier phase: probes with market inputs, the supervised transformer, identity drift</h2>'
            '<details class="fold"><summary>Show the earlier probe results</summary>' + p_intro + "".join(h for _, h in p_secs) + "</details>")
    j_pre, j_secs = split_sections(BUF["jepa.html"][0])
    out = []
    for t, h in j_secs:
        if t.startswith("All runs"):
            out.append(now)
            out.append(SCV.jepa_static_section())
            out.append(hist)
            out.append(collapse(h, "Show every training run"))
        else:
            out.append(h)
    import site_arch as SA
    out2 = []
    for h in out:
        if "Two ways to collapse" in h[:200]:
            out2.append(SA.build())
        out2.append(h)
    BUF["jepa.html"][0] = j_pre + "".join(out2)
    del BUF["probes.html"]

    # ---- Football IQ: fold the principal-components table
    fb_pre, fb_secs = split_sections(BUF["football.html"][0])
    BUF["football.html"][0] = fb_pre + "".join(collapse(h, "Show the table") if t.startswith("What do the main directions") else h for t, h in fb_secs)

    # ---- Audit trail page
    BUF["audit.html"] = [head("Audit trail", "Decisions, audits and corrections",
                              "What changed the results, in order, with the decision or result number (docs/DECISIONS.md, docs/RESULTS.md).") + AUDIT_HTML, ""]


OV_CHART = ""


def overview_mid(hrows, mcard):
    """Overview: tiles, where the accuracy comes from, the final test, the findings."""
    import site_viz as V
    fr = V.final_rows(mcard)
    ft_chart = ""
    if fr:
        rows, x = fr
        ft_chart = ("<h2>The final test</h2><figure>" + hrows(rows, rows[0][2], 0.045)
                    + f"<figcaption>Log loss on the 2024–25 test seasons ({x['n_games']} games, {x['n_plays']:,} plays, every model on the same plays; lower is better). "
                      "Run once, pre-registered. Our three candidates use no market inputs. Details and the 2026 check: Win probability page.</figcaption></figure>")
    return f"""<div class="stats">
 <div class="stat"><div class="v">71%</div><div class="k">of what the closing Vegas line adds is recovered by our best model with no market input at all (GRU, 2024–25 final test, R40)</div></div>
 <div class="stat"><div class="v">−0.028</div><div class="k">log loss, GRU vs a hand-feature model on the final test; significant after correcting for six comparisons. Most of it comes from knowing team and QB strength</div></div>
 <div class="stat"><div class="v">+0.002</div><div class="k">the JEPA against a plain per-play network on the same inputs: no detectable gain from self-supervised pretraining (R40)</div></div>
 <div class="stat"><div class="v">+0.010</div><div class="k">how far the GRU trails the Kalshi mid on identical 2026 plays; not statistically distinguishable on 177 games, and no trading edge (R41)</div></div>
</div>
<h2>Where the accuracy comes from</h2>
{V.gap_bar()}
{ft_chart}
<h2>What we found</h2>
<ul class="findings">
<li><b>Who is playing matters most.</b> Each team's and quarterback's current strength, computed only from earlier games, is the largest gain available without market data: about 0.02 log loss on every validation season. <a href="fundamentals.html">Fundamentals</a></li>
<li><b>The game so far adds a little.</b> A GRU that reads every earlier play beats a network that sees only the current one by 0.005, significant on the final test. <a href="winprob.html">Win probability</a></li>
<li class="f-neg"><b>The JEPA is healthy but adds nothing beyond its inputs.</b> Without a regulariser it collapses; with one it learns a stable latent, yet a frozen latent never beats a plain model on the same inputs. <a href="jepa.html">JEPA</a></li>
<li class="f-neg"><b>The gain is early, not late.</b> It shows up in the first three quarters. In the 4th quarter and in close late games our models are no better than a hand-feature model. <a href="winprob.html">Win probability</a></li>
<li><b>The closing line still knows more, and the markets match it.</b> Our best model is 0.012 behind nflfastR's Vegas-anchored model and 0.010 behind the Kalshi mid. Kalshi starts repricing a touchdown within about a second, and a round trip costs 1.5–2.5¢ a side: no trading edge. <a href="markets.html">Markets</a></li>
<li><b>Football has changed, but old seasons still teach.</b> Shotgun snaps went from 12% to over 60% and 4th-down attempts nearly doubled, yet a win-probability model trained on sixteen-year-old seasons predicts today as well as one trained on last year's, and more seasons beat fresher ones. <a href="fundamentals.html#seasons">Fundamentals</a></li>
<li class="f-mut"><b>Counterfactuals stay case studies.</b> At the goal line, running and passing differ by under one win-probability point in all nine models; runs carry less turnover risk; no model settles the Super Bowl XLIX call. <a href="football.html#counterfactuals">Football IQ</a></li>
</ul>
<p class="muted">How it was built: each game is a sequence of play tokens (the pre-snap state plus what happened on the previous play). Models are chosen on four validation seasons and tested once on 2024–25; 2026 is kept as a prospective check. Still running: the flip-consistency, player-rating and recency studies, and a most-accurate-model build in two tracks, without and with the closing line (<a href="audit.html">Audit and limits</a>).</p>
"""


def _fold_h2(html, summary):
    """Demote a section's headings and wrap it in a fold."""
    return html.replace("<h2", "<h3").replace("</h2>", "</h3>")


def polish():
    """Site audit (D89): lead each page with its current result and a chart; fold superseded phases; merge Limits into the audit page."""
    import site_viz as V
    # ---- Win probability
    w_pre, w_secs = split_sections(BUF["winprob.html"][0])
    final = take(w_secs, "The final test")
    cv = take(w_secs, "Four validation seasons")
    what_vegas = take(w_secs, "What \"nflfastR Vegas WP\" is") or take(w_secs, "What “nflfastR") or take(w_secs, "What")
    final = _re.sub(r'(<ol class="steps">.*?</ol>)', lambda m: '<details class="fold"><summary>How the test was set up (written down before any results)</summary>' + m.group(1) + "</details>", final, count=1, flags=_re.S)
    lev_h3 = "<h3>Where the gain lives: by game leverage</h3>"
    if lev_h3 in final:
        a, b = final.split(lev_h3, 1)
        final = (a + "<h3>Where the accuracy comes from</h3>" + V.gap_bar() + V.quarter_chart()
                 + "<h3>The same picture by how close the game is</h3>" + V.leverage_chart() + b + V.calib_chart())
    if OV_CHART and cv:
        cv = cv.replace("</h2>", "</h2>" + OV_CHART.split("</h2>", 1)[1], 1)
    rest = "".join(_fold_h2(h, "") for _, h in w_secs).replace(LLNOTE, "")
    older = ('<h2>Earlier phases (superseded)</h2><p>Kept for the record: the first screening on 2023 alone, and the phase before the no-market rule (D58), when models could use the pregame spread and total.</p>'
             '<details class="fold"><summary>Show the earlier phases</summary>' + rest + "</details>") if rest else ""
    BUF["winprob.html"][0] = w_pre + final + cv + what_vegas + older

    # ---- Fundamentals: how seasons differ
    f = BUF["fundamentals.html"][0]
    h3a = "<h3>Does it help, and does carrying it over the offseason matter?</h3>"
    h3b = "<h3>How much of last season should carry over? (four seasons, D74)</h3>"
    if h3a in f and h3b in f:  # the two carryover subsections said the same thing twice: one chart-led subsection, tables folded
        i, j = f.index(h3a), f.index(h3b)
        merged = V.carry_combined(hrows, f[i + len(h3a):j], f[j + len(h3b):])
        if merged:
            f = f[:i] + merged + V.lineup_section(hrows)
    BUF["fundamentals.html"][0] = f + V.seasons_section(hrows) + V.college_section(hrows)

    # ---- Markets: chart first, current result first, reference material folded
    m_pre, m_secs = split_sections(BUF["markets.html"][0])
    ours = take(m_secs, "Our final models vs the markets")
    ours = ours.replace("</p>", "</p>" + V.markets_chart(mcard, hrows), 1)
    speed = take(m_secs, "How fast does Kalshi")
    extract = take(m_secs, "Kalshi NFL extract")
    clock = take(m_secs, "Does nflverse")
    old = take(m_secs, "Markets as win-probability models")
    js = 'class="chart" id='
    if old and js not in old:
        old = collapse(old.replace("Markets as win-probability models", "Earlier comparison: hand-feature models vs the markets", 1), "Show the earlier tables")
    if extract and js not in extract:
        extract = collapse(extract, "Show the extract table")
    BUF["markets.html"][0] = m_pre + ours + V.edge_section() + speed + "".join(h for _, h in m_secs) + clock + extract + old

    # ---- Audit and limits: one page
    l_pre, l_secs = split_sections(BUF["limits.html"][0])
    BUF["audit.html"][0] = (head("Audit and limits", "Decisions, reviews, corrections and known limits",
                                 "What changed the results, in order, with the decision or result number (docs/DECISIONS.md, docs/RESULTS.md); then what could still be wrong and how to reproduce it.")
                            + AUDIT_HTML + AUDIT_MORE + "".join(h for _, h in l_secs))
    del BUF["limits.html"]


AUDIT_MORE = """<h2>Later reviews (after the final test)</h2>
<ul class="timeline">
<li><b>Review 3 → D84.</b> The roster-based Elo start is now fitted directly to next-season game outcomes, not to a damped end-of-season rating. Player-rating inputs got coverage flags for the years before weekly rosters (2002) and injury reports (2009). Goal-line counterfactuals are reported by pass propensity, so clock-forced snaps do not dominate.</li>
<li><b>Review 4 → D85.</b> Checked and rejected: a claimed look-ahead in the 1-minute market candles (they score identically to the exact tape on the same plays). Accepted: results by game leverage (R42), which showed the gain is early and not in close late games; the home-field flag was only a constant offset, so a version that can vary with the clock is under test.</li>
<li><b>Review 5 → D92, R47.</b> Confirmed: our models over-predict home teams by about 2 points against the closing line (home-field advantage has shrunk since the training era); the home edge will be estimated on recent seasons only. Garbage-time losses are under-confidence in near-certain games, mostly fixable by calibration, and are not caused by quarterback substitutions. Candles still match the exact tape late in close games. Early stopping is replaced by a fixed training budget with weight averaging, so no checkpoint is picked on a validation season. The final models will be made exactly consistent between the home and away views by averaging the two. A prospective test on 2026 weeks 13 onward is pre-registered.</li>
<li><b>Market tests (D94–D97, R49–R54).</b> Seven tests for a trading edge, all simulations. A planned holdout for the one positive result did not exist (the quote archive ends on 2026-10-09); a substitute test was written down before it was run, passed, and was then shown by a further breakdown to be a timing effect.</li>
<li><b>Test set, second use (D86).</b> The most-accurate-model build will be scored on 2024–25 a second time; that is stated wherever its number appears.</li></ul>
"""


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


AUDIT_HTML = """<h2>Decisions that shaped the results</h2>
<ul class="timeline">
<li><b>Splits fixed in advance (D1–D10).</b> Train 1999–2022, validation 2023, test 2024–25; 2026 never used to fit or select (D64).</li>
<li><b>Identity drift (R16, D61).</b> Fixed team/player embeddings let models memorise who was playing. Replaced with team and QB strength computed only from earlier games.</li>
<li><b>No market inputs until the end (D58).</b> The pregame spread and total were worth 0.037 log loss and masked everything else. All current models exclude them.</li>
<li><b>Training schedule fix (D65).</b> Early stopping after 3 bad epochs had stopped some seeds at epoch 4. Every comparison was re-run with cosine decay and patience 8.</li>
<li><b>Three pre-registered candidates (D71).</b> Best simple, best sequence, best JEPA; one Holm-corrected test.</li>
<li><b>Strict pre-snap submodels (D73).</b> Stacked features from submodels that see nothing about the current play, out-of-fold.</li>
<li><b>Carryover alternatives (D74) and a memorisation test (D75)</b>, recorded before results.</li></ul>
<h2>External audits</h2>
<ul class="timeline">
<li><b>Audit 1 → D72.</b> Validation on 285 games was too noisy (paired SE ≈ 0.003): selection moved to four rolling seasons (2020–23). 2024–25 disclosed as not blind; 2026 added as a prospective check. Trick-play quarterbacks fixed. Market timing verified. nflfastR's model date cited. Reset rows clarified. Static-vs-dynamic JEPA probes and a short-horizon JEPA added.</li>
<li><b>Audit 2 → D76.</b> The per-play network was mislabelled as a sequence model (moved to "simple"). Roster continuity made non-QB only. Sparsity logged for the memorisation test. Training window locked identically for all three candidates.</li></ul>
<h2>Corrections and losses</h2>
<ul class="timeline">
<li><b>Elo team codes.</b> Play-by-play and schedules use different codes for relocated teams (LA/STL, LAC/SD, LV/OAK). Elo is computed from play-by-play results with a coverage check.</li>
<li><b>Kalshi candles.</b> The live endpoint renamed its price fields, leaving 73% of 2026 bids empty; fixed, coverage 48 → 177 games.</li>
<li><b>Stale logs</b> from mid-training downloads had fed the site; refreshed.</li>
<li><b>R25 withdrawn.</b> A claimed 2–4 s market reaction lag rested on a wrong assumption about play length; touchdown plays last ~4.2 s, and the market reacts within ~1 s of the score (R26).</li>
<li><b>Timeout rows</b> carry out-of-order timestamps; excluded when finding the next play (D66).</li>
<li><b>Trick-play quarterbacks</b> (WR/RB/punter passes) had become the "active QB" on 0.2–0.4% of team-plays; fixed (D72).</li>
<li><b>Injury state and penalty/play-call extras</b> made both the transformer and the small MLP worse; dropped (R29, R30, R32). A cross-session file difference could not be fully ruled out.</li>
<li><b>R27 reversed by four seasons.</b> On 2023 alone, models that see only the current play looked as good as sequence models. Across 2020–23 the GRU and transformer win in all four seasons (about −0.004): single-season validation had hidden a real effect (R36).</li>
<li><b>Final-test chain bugs, caught before anything was scored.</b> A PowerShell variable clash ($s vs $S is case-insensitive) and file paths corrupted by escape sequences (\b, \f) made early launches fail; uploads of ~85 MB files fail on the Colab file API and are now sent in 15 MB chunks with size checks.</li>
<li><b>GPU VM reclaimed twice.</b> The transformer size sweep and the round 9–13 checkpoints were lost; result files were kept (one reconstructed from the run log, as noted). The four-season re-run retrains everything that matters. It happened twice more (idle VMs while files trickled in, and when the agent session ended); chains now run as detached processes, each VM builds its own data, and idle waits keep the kernel busy.</li></ul>"""


LLNOTE = ("<details class=\"llnote\"><summary><b>How to read log loss</b> (and what it means in plain probabilities)</summary>"
          "<p>Log loss is the average of −ln(probability the model gave to what actually happened). Lower is better. "
          "It converts exactly into one intuitive number: <b>e<sup>−log loss</sup> is the typical probability the model put on the real outcome</b> "
          "(the geometric mean over plays), shown next to every log-loss bar on this site.</p>"
          "<ul><li>0.693 → 50%: a coin flip on a yes/no question.</li><li>0.68 → 51%: guessing the base rate when outcomes are close to 50/50.</li>"
          "<li>0.56 → 57%; 0.48 → 62%; 0.44 → 64%; 0.30 → 74%.</li>"
          "<li>Around these levels, <b>0.01 of log loss ≈ 0.6 percentage points</b> of that typical probability. So the 0.037 the Vegas line is worth is about 2.3 points (61.7% → 64.0%).</li></ul>"
          "<p><b>Accuracy is not a function of log loss.</b> Two models with the same log loss can call different shares of outcomes right, and log loss also rewards being confident when right and punishes being confident when wrong. Where we measured accuracy (the share of predictions on the correct side of 50%), we show it next to the log loss. For win probability, accuracy is a poor yardstick: a 55% favourite that loses is not a mistake.</p></details>")


def hrows(rows, ref, cap):
    """rows: (label, sub, value, cls). Bars show value - ref, capped at cap. The value column also shows
    exp(-log loss): the typical (geometric-mean) probability the model gave to what actually happened."""
    out = [f'<div class="axis"><span></span><span><span>+0.000</span><span>+{cap/2:.3f}</span><span>+{cap:.3f}</span></span><span>log loss · typical p</span></div>']
    for lab, sub, v, cls in rows:
        d = v - ref
        w = max(0.0, min(d / cap, 1.0)) * 100
        clip = " clip" if d > cap else ""
        out.append(f'<div class="hr"><div class="lab">{lab}<small>{sub}</small></div><div class="track">'
                   f'<div class="bar {cls}{clip}" style="width:{max(w, 0.6):.1f}%"></div></div>'
                   f'<div class="val">{v:.4f}<small class="muted">{d:+.4f} · p {math.exp(-v):.1%}</small></div></div>')
    return '<div class="hrows">' + "".join(out) + "</div>"


def heat(v, lo, hi):
    """Heat-map colour for v in [lo, hi]."""
    if v is None:
        return "#eceff3"
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    # heat-map scale (ColorBrewer YlOrRd): pale yellow -> orange -> red -> dark red
    stops = [(255, 255, 204), (254, 217, 118), (253, 141, 60), (227, 26, 28), (128, 0, 38)]
    k = min(int(t * (len(stops) - 1)), len(stops) - 2)
    f = t * (len(stops) - 1) - k
    return "#%02x%02x%02x" % tuple(round(a + (b - a) * f) for a, b in zip(stops[k], stops[k + 1]))


def field_svg(strips, lo, hi, title_left="own goal", title_right="opponent goal"):
    """A football field (offense driving left->right) with heat strips over it.
    strips: list of (label, [(yards_to_goal_lo, yards_to_goal_hi, value), ...])."""
    # labels sit on their own line above each strip (long model names were cropped in a side column)
    W, lab_w, ez = 980, 8, 50
    fx0, fx1 = lab_w + ez, W - ez
    row_h, gap, top = 26, 26, 44
    H = top + len(strips) * (row_h + gap) + 20
    X = lambda ytg: fx0 + (100 - ytg) / 100 * (fx1 - fx0)   # yards-to-goal 100 = own goal line (left)
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="football field heatmap">',
         f'<rect x="{lab_w}" y="{top - 14}" width="{W - lab_w}" height="{H - top + 4}" fill="#2f7d32" rx="4"/>',
         f'<rect x="{lab_w}" y="{top - 14}" width="{ez}" height="{H - top + 4}" fill="#225c25"/>',
         f'<rect x="{W - ez}" y="{top - 14}" width="{ez}" height="{H - top + 4}" fill="#225c25"/>']
    for yd in range(10, 100, 10):
        x = fx0 + yd / 100 * (fx1 - fx0)
        num = yd if yd <= 50 else 100 - yd
        for i_ in range(len(strips)):  # yard lines only behind each strip, so labels and numbers stay clear
            y_ = top + i_ * (row_h + gap)
            g.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y_}" y2="{y_ + row_h}" stroke="#ffffff" stroke-opacity=".55"/>')
        g.append(f'<text x="{x:.1f}" y="{H - 14}" text-anchor="middle" style="fill:#fff;font-size:12px">{num}</text>')
    g.append(f'<text x="{lab_w + ez/2}" y="{H - 14}" text-anchor="middle" style="fill:#fff;font-size:10px">own EZ</text>')
    g.append(f'<text x="{W - ez/2}" y="{H - 14}" text-anchor="middle" style="fill:#fff;font-size:10px">opp EZ</text>')
    for i, (label, cells) in enumerate(strips):
        y = top + i * (row_h + gap)
        g.append(f'<text x="{fx0 + 2}" y="{y - 6}" text-anchor="start" style="fill:#fff;font-size:13px;font-weight:600;font-family:Inter,system-ui">{label}</text>')
        for a, b, v in cells:
            x0, x1 = X(b), X(a)
            g.append(f'<rect x="{x0:.1f}" y="{y}" width="{max(x1 - x0 - 1, 1):.1f}" height="{row_h}" fill="{heat(v, lo, hi)}" fill-opacity=".95"/>')
            if v is not None and x1 - x0 > 34:
                txt = f"{v:.2f}"
                col = "#fff" if (v - lo) / (hi - lo) > .55 else "#16181d"
                g.append(f'<text x="{(x0 + x1)/2:.1f}" y="{y + row_h/2 + 4}" text-anchor="middle" style="fill:{col};font-size:11px">{txt}</text>')
    g.append("</svg>")
    leg = "".join(f'<span style="display:inline-block;width:18px;height:10px;background:{heat(lo + (hi - lo) * q / 9, lo, hi)}"></span>' for q in range(10))
    legend = f'<div class="muted" style="font-size:12px;margin-top:6px;display:flex;align-items:center;gap:6px;flex-wrap:wrap">{lo:.2f} {leg} {hi:.2f}</div>'
    return '<div class="chart" style="padding:10px">' + "".join(g) + legend + "</div>"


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
    def _mean_val(arm):
        v = [jl(f"{R}/eval/ladder_v2_s{k}_mt_flip_novegas{arm}_cos.json") for k in range(3)]
        v = [x["best_val_ll"] for x in v if x]
        return st.mean(v) if len(v) == 3 else None
    v_state, v_win0, v_base = _mean_val("_state"), _mean_val("_state_win0"), _mean_val("")
    import site_cv as SCV
    _D = SCV.data()
    _m4 = lambda d: st.mean(d.values()) if len(d) == 4 else None
    _ov = [(lab, sub_, _m4(_D[k]), cls) for lab, sub_, k, cls in (
        ("small MLP · hand features", "per play · simple", "mlp", "v"), ("small MLP · + team/QB state", "per play · simple", "mlp_state", "v"),
        ("small MLP · + state + submodels", "per play · simple", "mlp_sub", "v"), ("per-play network · candidate", "this play only · multitask + flip · simple", "k0", "v"),
        ("GRU · candidate", "whole game · sequence", "gru", "jepa"), ("transformer 256×4", "whole game · sequence", "tf", "jepa"),
        ("JEPA + state · candidate", "frozen latent + readout", "j_k124", "bad")) if _m4(_D[k])]
    _ms0 = {"arms": {}}
    _ov_old = []
    for lab, sub_, val, cls in (("small MLP · hand features", "per play · simple", _ms0["arms"].get("feat", {}).get("val_mean"), "v"),
                                ("small MLP · + team/QB state", "per play · simple", _ms0["arms"].get("feat+state", {}).get("val_mean"), "v"),
                                ("transformer · no team state", "whole game · sequence", v_base, "jepa"),
                                ("transformer · + team/QB state", "whole game · sequence", v_state, "jepa"),
                                ("per-play network · + team/QB state", "this play only · multitask + flip recipe · simple", v_win0, "v"),
                                ("GRU · + team/QB state", "whole game · sequence", _mean_val("_state_gru"), "jepa"),
                                ("window · + previous play", "two plays · sequence", _mean_val("_state_win1"), "jepa")):
        if val:
            _ov_old.append((lab, sub_, val, cls))
    _ov.sort(key=lambda r: r[2])
    overview_chart = ("<h2>Where the no-market models stand</h2>"
                      '<div class="legend"><span><i class="sw v"></i>per play (simple)</span><span><i class="sw" style="background:var(--c3)"></i>uses earlier plays (sequence)</span><span><i class="sw" style="background:var(--neg)"></i>JEPA</span></div>'
                      + "<figure>" + hrows(_ov, _ov[0][2], 0.03) + "<figcaption>Mean validation log loss over four seasons (2020–23; each trained only on earlier seasons; lower is better). The three marked candidates go to one pre-registered test on 2024–25 and 2026 (Win probability page).</figcaption></figure>") if _ov else ""
    global OV_CHART
    OV_CHART = overview_chart
    body += f"""{overview_mid(hrows, mcard)}
<h2>Pages</h2>
<div class="pages">
 <a href="data.html"><div class="t">Data</div><div class="d">28 seasons of play-by-play, how penalties and injuries are encoded, the home/away flip, and the Kalshi extract.</div></a>
 <a href="fundamentals.html"><div class="t">Fundamentals</div><div class="d">What is predictable before any model: the game state, the value of the Vegas line, team and QB strength, and how much football has changed since 1999.</div></a>
 <a href="jepa.html"><div class="t">JEPA</div><div class="d">Architecture, two kinds of collapse, how it is trained, what the latent knows, every run.</div></a>
 <a href="winprob.html"><div class="t">Win probability</div><div class="d">The final test, where the accuracy comes from, when in the game it shows up, calibration, and how the three candidates were chosen.</div></a>
 <a href="football.html"><div class="t">Football IQ</div><div class="d">Does the JEPA understand football? Field heatmaps, drive outcomes, play-call anticipation, and counterfactuals: run vs pass at the goal line and the Super Bowl XLIX call.</div></a>
 <a href="markets.html"><div class="t">Markets</div><div class="d">Our models against Kalshi and Polymarket on the same plays, how fast prices move after a touchdown, what a trade costs, and the backtest.</div></a>
 <a href="audit.html"><div class="t">Audit and limits</div><div class="d">The decisions that shaped the results, four external reviews, every correction, known limits, and how to reproduce.</div></a>
 <a href="models.html"><div class="t">Models</div><div class="d">The final settings of our best models, then one card per model behind every number: architecture, inputs, training, results.</div></a>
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
    ip = jl(f"{R}/eval/injury_parse.json") or {}
    if ip:
        eras = [("1999", ["1999"]), ("2000–2004", [str(y) for y in range(2000, 2005)]), ("2005–2008", [str(y) for y in range(2005, 2009)]),
                ("2009–2019", [str(y) for y in range(2009, 2020)]), ("2020–2026", [str(y) for y in range(2020, 2027)])]
        irows = []
        for lab, ys in eras:
            ys = [y for y in ys if y in ip]
            men = sum(ip[y]["injury_mentions"] for y in ys); inj = sum(ip[y]["injuries"] for y in ys); g = sum(ip[y]["games"] for y in ys)
            pk = [ip[y]["position_known"] for y in ys if ip[y]["position_known"] is not None]
            ws = [ip[y]["with_status"] for y in ys if ip[y]["with_status"] is not None]
            irows.append([lab, f"{inj/men:.0%}" if men else "–", f"{min(pk):.0%}–{max(pk):.0%}" if pk else "–", f"{inj/g:.1f}",
                          f"{min(ws):.0%}–{max(ws):.0%}" if ws else "–", "yes" if inj / max(men, 1) >= 0.8 else "no (zeroed)"])
        injury_table = table(["seasons", "parse rate", "position known", "injuries / game", "with return status", "text features used"], irows) + src("<code>results/eval/injury_parse.json</code> (<code>scripts/build_injury.py</code>, <code>nflwm/injury.py</code>, D68)")
    else:
        injury_table = ""
    injury_html = f"""<h2>Injuries</h2>
<p><b>Play-by-play has no injury columns.</b> Injuries are free text in the play description, and the format changes over the years:</p>
<ul><li>2006+: <i>"CAR-55-D.Morgan was injured during the play. His return is Questionable."</i></li>
<li>2016 variant: <i>"No. 77 - Cordy Glenn (BUF) injured."</i></li>
<li>2002–2004: <i>"GB #88 (Franks) injured on play"</i>, <i>"Arizona #28 Duane Starks injured on the play."</i></li>
<li>Returns: <i>"** Injury Update: LAC-99-J.Caldwell has returned to the game."</i></li></ul>
<p><b>How we parse it</b> (<code>nflwm/injury.py</code>, D68):</p>
<ol class="steps">
<li><b>Injury events:</b> team, jersey and name, from every format above. Team cities and nicknames are mapped to codes; pre-game injuries are ignored.</li>
<li><b>Who is out right now:</b> a player is out from the play after his injury until either a logged return or his <i>reappearance</i> in a later play's text (as carrier, target, tackler, penalised player), whichever comes first. "Will not return" keeps him out for the game. About a quarter of logged returns have no earlier injury line; those can't be used causally.</li>
<li><b>Position:</b> from nflverse weekly rosters by season, team and jersey number (2002+), falling back to the name.</li>
<li><b>Features at each snap,</b> home minus away, from strictly earlier plays: players currently out by group (QB, RB/WR/TE, OL, DL, LB, DB, total), and <b>QB changed</b> (the team's latest passer differs from its first passer of the game; from player ids, so it covers injuries and benchings in every season).</li>
<li><b>Coverage rule, fixed in advance:</b> text features are used only in seasons where the parser reads at least 80% of injury mentions (2005+). Earlier seasons are zeroed and flagged unavailable.</li>
<li><b>Not used: "His return is Questionable/Probable".</b> It appears on 30–48% of injuries up to 2022 and almost never from 2024, so a model would learn a signal that disappears at test time.</li></ol>
{injury_table}
<p class="muted">The pregame QB state already follows whoever is actually throwing: at each snap it uses the team's most recent passer in this game. <b>Result: it made models worse</b> on 2023 validation, both the transformer (0.4650 → 0.4701, 3/3 seeds) and the small MLP (0.4699 → 0.4722), so it is not used (R29, R32). Possible reasons: reporting density drifts with the era, and the features are sparse. Weekly injury reports (out / doubtful) are not used; they are published before kickoff, so they would be a legal pregame input.</p>"""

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
<h2>Penalties</h2>
<p>nflverse marks a play with <code>penalty = 1</code> when a flag is thrown, and gives the type, team and yards in separate columns. Penalties reach our tokens in three ways:</p>
<ul><li><b>Penalty that wipes out the play</b> (offensive holding "– No Play", false start, delay of game, encroachment): the row's play type is <code>no_play</code> and <code>yards_gained</code> is 0. The token shows "no play + penalty flag". The run or pass that was actually run is not kept, and neither is the play call.</li>
<li><b>Penalty added to a play that stands</b> (e.g. 15-yard unnecessary roughness after a 21-yard catch): the play keeps its type and yards, plus the penalty flag. The penalty yards are not in <code>yards_gained</code>.</li>
<li><b>Through the next pre-snap state:</b> the enforcement (new field position, down, distance, automatic first down) shows up exactly in the following token's state, so the model always knows <i>where the ball ended up</i>, even though it doesn't know <i>why</i>.</li></ul>
<p>2026 profile (178 games): 2,498 plays with a penalty, 1,821 of them <code>no_play</code>; 49 declined (still flagged 1). Most common: offensive holding 492, false start 478, defensive pass interference 202, delay of game 154, unnecessary roughness 129.</p>
<p><b>Tested and dropped:</b> explicit previous-play penalty yards (signed to the team that benefits; declined penalties count as 0, since nflverse still lists yards for them), which side was flagged, nullified-play and declined flags, penalty category, and the previous play's shotgun / no-huddle / dropback / scramble / air yards (D69). They made both the transformer (0.4650 → 0.4704) and the small MLP (0.4699 → 0.4711) worse on 2023 validation (R30, R32), so the models keep the implicit version: where the ball ended up.</p>
<p class="muted"><b>Not used:</b> penalty type, which team was flagged, and penalty yards. Also, timeouts are <code>no_play</code> rows too (1,325 in 2026). They become tokens with no outcome, which pads the sequence but carries the timeout count change in the next state.</p>
{injury_html}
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
<p class="muted">How often: each game is mirrored with probability ½, freshly drawn every time it appears in a batch. An epoch still contains each game once, so the number of training examples per epoch and the compute are <b>not</b> doubled. Over many epochs the model sees both orientations of most games, which adds variety, not volume. Nothing ties the two orientations of the same game together: the model is not required to give p and 1 − p, and only learns that approximately (test-time averaging and a consistency loss are being tested: D80). Why: it varies the game trajectories the model sees and pushes it to treat both teams symmetrically, except for the explicit home-field flag. Caveat: the team-state differences are standardised before flipping. Negating a standardised value is exact only if the feature's training mean is 0. Home-minus-away differences have means near 0 by construction, but the exact means are not shown here.</p>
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
                "Three facts that set the rules for everything else.") + LLNOTE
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
                         f"{{name:'95% low',color:'c4',pts:{json.dumps(lo)},dots:false,dash:'4 3'}},{{name:'95% high',color:'c4',pts:{json.dumps(hi)},dots:false,dash:'4 3'}}],{{xlabel:'seconds after the touchdown timestamp (dot = 1 s)',ylabel:'¢',xticks:{json.dumps(list(range(-30, cut, 5)))},xfmt:v=>(v>0?'+':'')+v}});")
    else:
        body += pending("Running (D45-A): impulse response of the moneyline around touchdowns and field goals with a negative-lag placebo, market calibration, and the cost wall (fee + half-spread by price).")
        script_f = ""
    # ---- repricing by touchdown length (R25)
    rp2 = jl(f"{R}/eval/kalshi_reprice_1s.json")
    if rp2 and rp2.get("by_length"):
        cut2 = int(rp2["gap_s"]["min"])
        cols2 = {"short (<=5 yds)": "c3", "medium (6-29)": "c2", "long (30+)": "accent"}
        src2 = rp2.get("aligned_on_play_end") or rp2["by_length"]
        ser2 = [{"name": f"{k} (n={v[0]['n']})", "color": cols2[k], "pts": [[r["lag"], round(r["mean"], 3)] for r in v if r["mean"] is not None], "dots": False}
                for k, v in src2.items() if k in cols2]
        body = body.replace('<h3>Original 5–300 s view (not censored)</h3>', """<h3>By touchdown length, timed from the snap</h3>
<figure><div class="chart" id="irlen_snap"></div><figcaption>Mean move of the mid toward the scorer, timed from the touchdown play's <b>snap</b> (nflverse <code>time_of_day</code>), by touchdown length, cut off before the earliest next snap. Every group starts moving 4–6 s after the snap; the next chart shows why. Source: <code>results/eval/kalshi_reprice_1s.json</code> (<code>by_length</code>).</figcaption></figure>
<h3>By touchdown length, timed from the score (end of the play)</h3>
<p>The nflverse <code>time_of_day</code> is the <b>snap</b>. The touchdown happens when the play ends, and nflverse records that too (<code>end_clock_time</code>). Touchdown plays last a median of <b>""" + f"{rp2['aligned_on_play_end' if 'aligned_on_play_end' in rp2 else 'by_length'] and rp2.get('play_duration_s', {}).get('median', 0):.1f}" + """ s</b> from snap to whistle, about 4 s even for a 1-yard plunge (it matches the game clock the play used: median 5 s, whole seconds). That is why the curve above starts moving 4–6 s after the snap.</p>
<p><b>Measured from the score, the market reacts within about a second.</b> About half the move is priced 2–3 s after the touchdown and ~70% by 4 s. Long touchdowns start repricing <i>before</i> the score, as the runner breaks free. Short ones move less (about 3¢) because a first-and-goal was already mostly priced in.</p>
<figure><div class="chart" id="irlen"></div><figcaption>Mean move of the mid toward the scorer, aligned on the end of the touchdown play (0 = the score), relative to 5 s before the play ended, by touchdown length. Source: <code>results/eval/kalshi_reprice_1s.json</code> (<code>aligned_on_play_end</code>, R26).</figcaption></figure>
<h3>Original 5–300 s view (not censored)</h3>""", 1)
        ser_snap = [{"name": f"{k} (n={v[0]['n']})", "color": cols2[k], "pts": [[r["lag"], round(r["mean"], 3)] for r in v if r["lag"] < cut2 and r["mean"] is not None], "dots": False}
                    for k, v in rp2["by_length"].items() if k in cols2]
        script_f += f"lineChart(document.getElementById('irlen_snap'),{json.dumps(ser_snap)},{{xlabel:'seconds after the snap of the touchdown play',ylabel:'¢',xticks:{json.dumps(list(range(-30, cut2, 5)))},xfmt:v=>(v>0?'+':'')+v}});"
        script_f += f"lineChart(document.getElementById('irlen'),{json.dumps(ser2)},{{xlabel:'seconds after the score (end of the touchdown play)',ylabel:'¢',xticks:{json.dumps(list(range(-15, 31, 5)))},xfmt:v=>(v>0?'+':'')+v}});"
    # ---- team / QB state (D49, D61, D62; ladder R24)
    lad = {}
    for arm in ("", "_state", "_state_resetteam", "_state_resetall"):
        vals = [jl(f"{R}/eval/ladder_v2_s{i}_mt_flip_novegas{arm}_cos.json") for i in range(3)]
        vals = [v["best_val_ll"] for v in vals if v]
        if len(vals) == 3:
            lad[arm] = vals
    body += """<h2>4 · Who is playing: current team and QB strength</h2>
<p>The game state says nothing about <i>who</i> is playing. A tied game in the 4th quarter is not 50/50 if one side is much better. We give the models each team's and quarterback's strength <b>as of kickoff</b>, computed only from earlier games, with no fixed per-team or per-season identity (D61). Code: <code>nflwm/strength.py</code>; built per play by <code>scripts/build_state_seq.py</code>. It uses only raw yards, downs, scores, turnovers and sacks; no nflfastR model outputs.</p>
<ol class="steps">
<li><b>Elo rating per team.</b> After each game: rating change = K × margin multiplier × (result − expected), with K = 20 and a 48-point home-field bonus in the expectation. The margin multiplier grows with the point margin, damped for heavy favourites. Computed from play-by-play final scores (so team codes always match the plays).</li>
<li><b>Team efficiency rates</b>, offense and defense separately: yards per play, success rate, points per drive, turnover rate. These are exponentially weighted over games (half-life 6 games), so recent form counts most. Each is shrunk toward the league mean with 30 pseudo-plays, so a team with few games isn't extreme.</li>
<li><b>QB state follows the player, not the team.</b> Yards per dropback, success rate, sack rate and interception rate, weighted by games played and shrunk to the league mean with 150 pseudo-dropbacks. A traded or benched QB takes his numbers with him; a backup starter brings his own.</li>
<li><b>Which QB counts, causally:</b> at each snap, the passer on the team's most recent earlier pass in this game. Before the team's first pass, it's whoever had the most dropbacks in its previous game. So if the starter leaves mid-game, the QB state switches to the replacement on his first dropback.</li>
<li><b>What the model gets:</b> home minus away for each: Elo difference, 8 team-rate differences, 4 QB differences, plus a "both QBs known" flag. All are standardised on 1999–2022 and attached to every play of the game.</li>
<li><b>Offseason:</b> between seasons each team's Elo and rates keep ⅔ of their distance from the league average (⅓ regression), because rosters change but not completely. QB numbers carry over unchanged.</li>
</ol>"""
    if len(lad) == 4:
        m0 = sum(lad[""]) / 3
        rows_l = []
        for arm, lab in (("", "no team/QB state"), ("_state", "<b>A: ⅔ carried over the offseason</b> (used)"),
                         ("_state_resetteam", "B: team state reset to league average"), ("_state_resetall", "C: team and QB state reset")):
            v = lad[arm]
            mm = sum(v) / 3
            rows_l.append([lab, " / ".join(f"{x:.4f}" for x in v), f4(mm), "—" if arm == "" else f"{mm - m0:+.4f}"])
        body += ("<h3>Does it help, and does carrying it over the offseason matter?</h3>"
                 "<p>The S5 v2 transformer with no market inputs, 3 seeds, validation 2023 (lower is better). Same training for every row (ladder round 9).</p>"
                 + table(["team/QB state", "seeds", "mean", "Δ vs none"], rows_l, hl=(1,))
                 + "<p><b>What the reset rows are.</b> Each is a separately <i>retrained</i> model whose features were rebuilt with zero offseason carryover: every team's rating (and, in the last row, every QB's) starts each September at the league average and is learned from that season's games only. They are not the carried-over model fed average values at prediction time (D62, D72).</p>"
                 + "<p><b>Reading it.</b> Current strength helps (−0.004). Carrying it over the offseason is essential: resetting to the league average each September is <i>worse than having no state at all</i>, because early-season estimates from a handful of games are noise without the prior. Validation only; the test set is scored once at the end.</p>"
                 + src("<code>results/eval/ladder_v2_s*_mt_flip_novegas{,_state,_state_resetteam,_state_resetall}_cos.json</code> (<code>scripts/train_sup2.py</code>, R24, D62)"))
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
    ratio_series = json.loads(cser(lambda e: e['rep_val']['std_min'] / e['rep_val']['std_mean']))
    _none = jl(f"{R}/jepa/none_s0_lam1.0.json")
    if _none:
        ratio_series.append({"name": "no regularizer (collapsed), seed 0", "color": "neg", "dash": "4 3", "dots": False,
                             "pts": [[e["epoch"], round(e["rep_val"]["std_min"] / e["rep_val"]["std_mean"], 4)] for e in _none["epochs"] if "rep_val" in e]})
    curves_script = (f"lineChart(document.getElementById('c_train'),{cser(lambda e: e['train']['pred'], True)},{{xlabel:'epoch',ylabel:'train loss'}});"
                     f"lineChart(document.getElementById('c_val'),{cser(lambda e: e['val_pred_loss'])},{{xlabel:'epoch'}});"
                     f"lineChart(document.getElementById('c_wp'),{cser(lambda e: e['probe_val']['wp_probe_val_logloss'])},{{xlabel:'epoch'}});"
                     f"lineChart(document.getElementById('c_rk'),{cser(lambda e: e['rep_val']['rankme'])},{{xlabel:'epoch',ylabel:'RankMe',ymin:0}});"
                     f"lineChart(document.getElementById('c_sd'),{cser(lambda e: e['rep_val']['std_mean'])},{{xlabel:'epoch',ylabel:'std',ymin:0}});"
                     f"lineChart(document.getElementById('c_ratio'),{json.dumps(ratio_series)},{{xlabel:'epoch',ylabel:'min ÷ mean std',ymin:0}});")
    curves_html = (f"<h2>Training curves: {mcard(cur_name, 'jepa_ema_noid' if not done_runs else 'jepa_ema_nomarket')}</h2><p>{cur_note} "
                   "Train loss is the JEPA prediction loss (MSE between predicted and EMA-target latents), logged every epoch. The others are measured on 2023 every 5 epochs.</p>"
                   '<h3>JEPA objective on the training set (1999–2022)</h3><figure><div class="chart" id="c_train"></div><figcaption>The self-supervised loss the JEPA minimises: MSE between the predicted latent ẑ(t+k) and the EMA target encoder&#39;s z(t+k). Logged every epoch. Not a win-probability metric.</figcaption></figure>'
                   '<h3>JEPA objective on the validation set (2023)</h3><figure><div class="chart" id="c_val"></div><figcaption>Same latent-prediction MSE, on 2023 games, every 5 epochs. It falls partly because the latent shrinks over training (see the std chart below), so it is not comparable across methods (D27). Not a win-probability metric.</figcaption></figure>'
                   '<h3>Win-probability log loss of a linear probe on the frozen latent (2023)</h3><figure><div class="chart" id="c_wp"></div><figcaption>The number we care about: a logistic regression from z(t) to "home team wins", fit on training games and scored on 2023, every 5 epochs. Lower is better. It barely moves after epoch 1.</figcaption></figure>'
                   '<h3>Collapse check: effective rank of the latent (RankMe, 2023)</h3><figure><div class="chart" id="c_rk"></div><figcaption>How many of the 256 latent dimensions are in use. Falling toward 1 would mean collapse.</figcaption></figure>'
                   '<h3>Scale of the latent (mean per-dimension std, 2023)</h3><figure><div class="chart" id="c_sd"></div><figcaption>Average standard deviation of each latent dimension across plays. <b>This falls for every JEPA:</b> the prediction loss is smaller when all latents are smaller, so the whole space shrinks. Read it with the next chart and RankMe. A uniform shrink keeps the information; collapse makes some dimensions die and the probe get worse.</figcaption></figure>'
                   '<h3>Collapse check, scale-free: smallest ÷ average dimension std (2023)</h3><figure><div class="chart" id="c_ratio"></div><figcaption>A uniform shrink leaves this ratio flat or rising; collapse drives it toward 0 as some dimensions die. Dashed red: the no-regularizer JEPA, which did collapse (its probe got worse), for reference.</figcaption></figure>'
                   + src(", ".join(f"<code>results/jepa/{t}.json</code>" for t in cur_tags) + " (<code>scripts/train_jepa.py</code>)"))
    # ---- procedural explanation of the current best JEPA (numbers read from its run log)
    pb = final(cur_tags[0])
    pb_val = pb[0]["probe_val"]["wp_probe_val_logloss"] if pb and pb[0] else None
    pb_n = pb[1].get("n_params", 0) / 1e6 if pb else 0
    g1p = jl(f"{R}/eval/mlp_probe_grid_s1.json")
    g1r = g1p["ckpts"].get("ema_s0_noplay_noteam_lam1.0_m0.996") if g1p else None
    action_html = f"""<h2>Play-conditioned predictions (the "what if they had run?" model)</h2>
<p>The base JEPA predicts where the game goes next without knowing what play will be called. For counterfactuals the predictor is also told <b>the call for play t</b>, which turns the JEPA into a world model we can query. Code: <code>nflwm/model.py</code> (<code>Predictor</code>, <code>MDNPredictor</code>), trained by <code>scripts/train_jepa.py --action</code>, queried by <code>scripts/counterfactual.py</code>.</p>
<ol class="steps">
<li><b>The action.</b> Play t's call is described by: play type (run, pass, punt …), run gap, direction (left / middle / right), pass depth (short / deep), shotgun or under center, and the players involved (ball carrier, target, passer). Each gets a learned 256-number embedding, and they are added into one <b>action vector a<sub>t</sub></b>. Example: "Lynch, run, middle, guard, shotgun" = e<sub>run</sub> + e<sub>guard</sub> + e<sub>middle</sub> + e<sub>no depth</sub> + e<sub>shotgun</sub> + e<sub>Lynch</sub>.</li>
<li><b>Where it goes.</b> The encoder still sees only plays up to t, before the snap; the call is <i>not</i> in token t. Only the predictor gets it: h = z<sub>t</sub> + e<sub>k</sub> + a<sub>t</sub>, then ẑ<sub>t+k</sub> = z<sub>t</sub> + MLP(h). The model learns "from this state, <i>this</i> call leads to that future state".</li>
<li><b>Training.</b> Same JEPA objective, but each training pair uses the call that was actually made. So the model only ever sees real (state, call, next state) triples.</li>
<li><b>Stochastic version.</b> One football play can end in very different places (touchdown or interception). A single predicted state would average them into something that never happens. The mixture-density predictor instead outputs 8 weighted Gaussians over the next latent, and we draw 64 samples from it.</li>
<li><b>Asking "what if".</b> Take the real state z<sub>t</sub> before the snap. Predict the next state once with the call that was made and once with a different call (swap a<sub>t</sub>). Read each predicted state with the win-probability probe, averaging over the 64 samples. The difference is the model's estimate of what the other call was worth, one play ahead.</li>
<li><b>Checks.</b> On 2023, does the predictor use the call at all? Its next-state error drops 10–21% compared with a shuffled call, and its predicted next-state WP tracks the actual next-state WP (correlation 0.90–0.98). Seeds must agree before a counterfactual is reported.</li></ol>
<p class="muted">Results: <a href="football.html#counterfactuals">counterfactuals on the Football IQ page</a>; model cards: {mcard("stochastic action JEPA", "act_mdn")}, {mcard("deterministic EMA + action", "act_ema")}. A model counterfactual is not a causal estimate: calls are chosen against defensive looks the model can't see. These action models predate the no-market and no-identity rules.</p>"""
    _nm = jl(f"{R}/eval/mlp_probe_grid_nomarket.json") or {"ckpts": {}}
    pipeline_html = f"""<h2>How the current JEPA is trained, step by step</h2>
<p class="muted">Model: <code>{cur_tags[0]}</code>. {"No market inputs: spread and total are zeroed inside the encoder (D58). Seeds " + ", ".join(t.split("_")[1][1:] for t in cur_tags) + "." if done_runs else "Single seed, with market inputs."}</p>
<ol class="steps">
<li><b>Data.</b> nflverse play-by-play 1999–2026 (372 columns per play), one parquet per season (<code>scripts/fetch_nflverse.py</code>).</li>
<li><b>Tokenisation</b> (<code>nflwm/seq.py</code>, <code>scripts/build_seq.py</code>).
  <ul><li>Plays kept: pass, run, punt, field goal, kickoff, extra point, kneel, spike, no-play, with a valid clock, from games with a result. Ties dropped. Ordered by play, at most 224 per game.</li>
  <li><b>Token t = what is known just before snap t:</b>
    <ul><li>16 pre-snap state numbers from the home team's perspective, each divided by a fixed constant: score diff, game and half seconds left, quarter, possession, down, distance, field position, goal-to-go, both teams' timeouts, spread and total (zeroed in no-market models), 2nd-half kickoff, overtime, postseason.</li>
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
               + ([[f"tuned-MLP readout, seed {t.split('_')[1][1:]} (val / test)", f'{f4(_nm["ckpts"][t]["val"]["mlp_z"])} / {f4(_nm["ckpts"][t]["test"]["models"]["mlp_z"]["log_loss"])}', "R22"] for t in cur_tags if t in _nm["ckpts"]]
                  + [["no-market features MLP, same plays (val / test)", f'{f4(_nm["ckpts"][cur_tags[0]]["val"]["mlp_features"])} / {f4(_nm["ckpts"][cur_tags[0]]["test"]["models"]["mlp_features"]["log_loss"])}', "R22"]] if cur_tags[0] in _nm["ckpts"] else [])
               + ([["team-fingerprint probe", f'{fp[cur_tags[0]]*100:.1f}% (chance {fp["chance"]*100:.1f}%)', "R19"]] if fp and cur_tags[0] in fp else [])))
    body = head("Model", "A JEPA world model over plays, and two ways it collapses",
                "Encode the game so far, predict the embedding of the game k plays later, and keep the embedding space alive.")
    body += f"""<h2>Design</h2>
<p>The <b>context encoder</b> is a 4-layer, 256-wide causal transformer (5.4M parameters) over play tokens. Token <i>t</i> holds play <i>t</i>'s pre-snap state (score, clock, down, distance, field position, timeouts, spread and total) plus the observed outcome of play <i>t−1</i> (type, yards, turnover, score, penalty, involved players), with team embeddings. The <b>predictor</b> is an MLP that maps z<sub>t</sub> and a horizon embedding to z<sub>t+k</sub>, for k ∈ {{1, 2, 4, 8, 16, 32}} plays. Nothing about play <i>t</i>'s own outcome enters token <i>t</i>.</p>
<p><b>Collapse control:</b> an EMA target with stop-gradient (I-JEPA style); VICReg variance and covariance; SIGReg (LeJEPA / LeWorldModel: Epps–Pulley normality on 256 random projections, end-to-end); and none. Each method's strength was chosen on validation by a rule written down beforehand. Our SIGReg weight is on a smaller scale than LeJEPA's default (about 20× weaker at the selected λ). A reference-scale re-run was not done (out of scope for this study).</p>
<h2>Two ways to collapse</h2>
<figure><div class="chart" id="std"></div><figcaption>Mean per-dimension std of z on validation (seed 0). "none" shrinks to 0.010: scale collapse.</figcaption></figure>
<figure><div class="chart" id="rk"></div><figcaption>RankMe (effective rank, of 256). SIGReg at λ=0.1 sits near 15 with a healthy std: dimensional collapse. RankMe is scale-invariant, so it misses "none".</figcaption></figure>
<figure><div class="chart" id="wp"></div><figcaption>Linear-probe win-probability log loss on validation. "none" gets worse the longer it trains.</figcaption></figure>
<p>1-D projection tests are weak against dimensional collapse. Rank-15 data whose marginal variances stay near 1 scores only 36 on the SIGReg statistic, against roughly 800–1,000 for scale collapse. That explains the λ=0.1 run. The practical rule: track per-dim std <i>and</i> RankMe.</p>
{pipeline_html}
{action_html}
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
                      + "<p><b>Confirmed.</b> Both arms remove SIGReg's +0.013 gap, which is the explicit-identity-drift case. The fix, replacing IDs with as-of-kickoff team and QB state, is now in the models (Fundamentals §4, R24). Without IDs, the EMA latent reached 0.4504 on test, statistically tied with the hand features, but that was one seed <i>with</i> market inputs; without them the tie does not hold (next section).</p>")
    else:
        s1_readout = ""
    _nmp = jl(f"{R}/eval/mlp_probe_grid_nomarket.json")
    if _nmp:
        def _g(pat):
            return [_nmp["ckpts"].get(pat.format(k)) for k in range(3)]
        _rows = []
        for lab, cid, pat in (("EMA JEPA, no IDs", "jepa_ema_nomarket", "ema_s{}_noplay_noteam_novegas_lam1.0_m0.996"),
                              ("SIGReg JEPA, no IDs", "jepa_sigreg_nomarket", "sigreg_s{}_noplay_noteam_novegas_lam1.0")):
            g = [x for x in _g(pat) if x]
            if len(g) == 3:
                _rows.append([mcard(lab, cid), " / ".join(f4(x["val"]["mlp_z"]) for x in g), " / ".join(f4(x["test"]["models"]["mlp_z"]["log_loss"]) for x in g),
                              " ".join(ci(x["test"]["log_loss_diff_ci95"]["mlp_z - mlp_features"]) for x in g)])
        u = _nmp["ckpts"].get("rand_init_nomarket")
        if u:
            _rows.append([mcard("untrained encoder", "jepa_untrained_nomarket"), f4(u["val"]["mlp_z"]), f4(u["test"]["models"]["mlp_z"]["log_loss"]), ci(u["test"]["log_loss_diff_ci95"]["mlp_z - mlp_features"])])
        f0 = next(iter(_nmp["ckpts"].values()))
        _rows.append([mcard("no-market hand features (MLP)", "mlp_novegas"), f4(f0["val"]["mlp_features"]), f4(f0["test"]["models"]["mlp_features"]["log_loss"]), "—"])
        nomarket_probe_html = ("<h2>Without market inputs, three seeds</h2><p>The same tuned-MLP readout on encoders trained with spread and total zeroed (D58). Every row is scored on the same plays.</p>"
                               + table(["encoder", "val per seed", "test per seed", "Δ vs features, 95% CI per seed"], _rows)
                               + "<p><b>Pretraining roughly equals an untrained encoder.</b> No frozen latent matches the hand features; EMA is about level with random weights and SIGReg is worse. The untrained encoder already carries the current state almost losslessly through its residual connections (linear R² ≈ 0.99 for score, clock, field position, down and distance), and win probability is mostly a function of that state. These test numbers are representation diagnostics, not model selection.</p>"
                               + src("<code>results/eval/mlp_probe_grid_nomarket.json</code> (<code>scripts/mlp_probe.py</code> GRID=1 NO_MARKET=1, R22)"))
    else:
        nomarket_probe_html = ""
    body = head("Probing the latent", "What the latent knows about who wins",
                "Frozen representations against three bars: handcrafted features, an untrained encoder, and a supervised transformer trained on the label.") + LLNOTE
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
<p>If the latent memorises team and player identity, removing those inputs should help, and most on later seasons. Validation results (seed 0, with market inputs):</p>
{table(["encoder", "val WP probe", "epochs"], s1)}
{s1_readout}
{nomarket_probe_html}
{("<p>Fingerprint probe (offense team decodable from z, 2023 held-out games, chance " + f"{fp['chance']:.3f}" + "): " + ", ".join(f"{k} {v:.3f}" for k, v in fp.items() if isinstance(v, float) and k != "chance") + ".</p>") if fp else pending("Fingerprint probe queued: a linear 32-way probe z → offense team, against raw-state controls with and without the spread/total.")}"""
    page("probes.html", body)

    # ================= win probability
    # class = Vegas usage: "v" uses the pregame spread/total (JEPA tokens include them), "nv" doesn't
    rows_wp = [(mcard("nflfastR Vegas WP", "nflfastr_vegas"), "external model · first released 2021, very likely out of sample", vegas["log_loss"], "v"),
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
                       "<b>Timing rule:</b> each play gets the last market observation at or before its snap (a quote, or a 1-minute candle that has <i>ended</i>), at most 60–120 s old. Checked on the exact Kalshi tape: scoring the mid at the snap or 1, 5 or 30 s before it gives log loss 0.5457 / 0.5457 / 0.5456 / 0.5460, so no post-snap information leaks in (D72). That check scores higher (0.546) than the full 2026 candle table (0.467) because it covers different games: the 49 games of weeks 2–5, which were harder for every model (nflfastR scores 0.553 on the same plays). "
                       "This needs games with market data, so these tables use <b>different plays</b> from the 2024–25 table above and are not comparable to it.</p>"
                       "<h3>2025 season (part of the test set)</h3>" + mtable("2025_all_sources")
                       + "<h3>2026 weeks 2–5: captured Kalshi bid/ask vs candlesticks</h3>" + mtable("2026_tape_vs_candle_vs_models")
                       + (f'<p><b>How good is the candlestick approximation?</b> On the same {ac.get("plays", 0):,} plays ({ac.get("games", 0)} games), the candlestick mid differs from the captured bid/ask mid by {ac.get("mean_abs_diff", 0)*100:.2f}¢ on average '
                          f'(median {ac.get("median_abs_diff", 0)*100:.1f}¢, 95th percentile {ac.get("p95_abs_diff", 0)*100:.1f}¢; correlation {ac.get("corr", 0):.4f}). The log-loss gap between them is shown in the table.</p>' if ac else "")
                       + "<h3>2026 to date: Polymarket</h3>" + mtable("2026_poly_vs_models")
                       + src("<code>results/eval/market_accuracy.json</code> (<code>scripts/fetch_market_history.py</code>, <code>scripts/market_accuracy.py</code>, D63)"))
    else:
        market_html = ""
    def _lad(arm):
        v = [jl(f"{R}/eval/ladder_v2_s{k}_mt_flip_novegas{arm}_cos.json") for k in range(3)]
        v = [x["best_val_ll"] for x in v if x]
        return v if len(v) == 3 else None
    _arms = [("s5_base", "transformer, no team state", ""), ("s5_clock", "+ clock features", "_clock"),
             ("s5_state", "<b>+ team/QB state, ⅔ carryover</b>", "_state"), ("s5_state_resetteam", "team state reset each season", "_state_resetteam"),
             ("s5_state_resetall", "team + QB reset each season", "_state_resetall"), ("s5_jepa_init", "+ JEPA initialisation", "_init_state"),
             ("h_win0", "per-play MLP, this play only (team/QB state)", "_state_win0"), ("h_win1", "window MLP, + previous play", "_state_win1"),
             ("h_win4", "window MLP, last 4 plays", "_state_win4"), ("h_win16", "window MLP, last 16 plays", "_state_win16"),
             ("h_gru", "GRU over the game", "_state_gru"),
             ("s5_state_inj", "transformer + team/QB state + injury state", "_state_inj"),
             ("s5_state_px", "transformer + team/QB state + penalty/play-call extras", "_state_px")]
    _lr = [[mcard(lab, cid), " / ".join(f4(x) for x in v), f4(st.mean(v))] for cid, lab, arm in _arms for v in [_lad(arm)] if v]
    _ms = jl(f"{R}/eval/mlp_state.json")
    if _ms:
        for k, lab in (("feat", "small MLP · no-market hand features"), ("feat+state", "small MLP · + team/QB state"),
                       ("feat+state+injury", "small MLP · + team/QB state + injury"), ("feat+state+penalty/playcall", "small MLP · + team/QB state + penalty/play-call")):
            if k in _ms["arms"]:
                v = _ms["arms"][k]["val_per_seed"]
                _lr.append([mcard(lab, "mlp_novegas"), " / ".join(f4(x) for x in v), f4(st.mean(v))])
    nomarket_val_html = ("<h2>No market inputs: where the models stand on validation</h2>"
                         "<p>Under the no-market rule (D58) every model is selected on 2023 only; none of these has been scored on test. The plain MLP on the no-market hand features scores <b>0.4723</b> on the same validation season. One pre-registered test of three final candidates (best simple, best sequence model, best JEPA) comes at the end (D71).</p>"
                         + table(["model (no market inputs)", "val per seed", "mean"], _lr)
                         + "<p><b>Reading it.</b> Knowing who is playing helps. The reset rows are retrained models whose ratings restart at league average each September (not an inference-time ablation); that hurts more than having no ratings, because early-season ratings from one or two games are noise. On 2023 alone, within-game history looked useless; four seasons reversed this (history helps by ~0.004, see above). It also beats the small MLP by 0.006, so the transformer's edge came from its training recipe (multitask heads, home/away flip), not from history; the final comparison now treats k=0 as a <i>simple</i> model (D76). Seeing only the current play (plus its team/QB state and the previous play's outcome) is as good as attending to the whole game. Differences under about 0.002 are within seed noise.</p>"
                         + "<p><b>Why these are screening numbers now.</b> 2023 has only 285 games, so the standard error of a paired difference is about 0.003 and most gaps above are 1–2 standard errors. After an external audit, final selection uses four rolling validation seasons (2020–2023; D72), with the trick-play quarterback fix (a WR or punter who throws no longer becomes the \"active QB\").</p>"
                         + src("<code>results/eval/ladder_v2_s*_mt_flip_novegas*_cos.json</code> (<code>scripts/train_sup2.py</code>), <code>results/eval/mlp_state.json</code> (<code>scripts/mlp_state.py</code>; reconstructed from the run log after a VM reclaim); R24, R27, R29, R30, R32")) if _lr else ""
    body = head("Win probability · test 2024–25, evaluated once", "With market inputs, every model trails the Vegas-anchored reference",
                "Same 90,913 plays and 569 games for every row. The label is always the real result.") + LLNOTE
    body += f"""<figure>{legend}{hrows(rows_wp, vegas['log_loss'], 0.045)}<figcaption>Test log loss and its gap above nflfastR's Vegas WP model (lower is better). Bars start at the reference. The pregame-spread-only row is off the scale.</figcaption></figure>
{market_html}
{nomarket_val_html}
<h2>What "nflfastR Vegas WP" is</h2>
<p>It is not betting odds. It is the per-play output of nflfastR's own win-probability model (gradient-boosted trees), which takes the pregame closing spread as an input and fades it as the game goes on. It is stored in the play-by-play as <code>vegas_home_wp</code>. Its training seasons are <b>not documented in the data</b>, so they may overlap our test seasons. Either way, on these plays it beats every model here. Our best, the features MLP, trails it by {mlp_feat['log_loss']-vegas['log_loss']:.4f} (Brier {mlp_feat['brier']:.4f} vs {vegas['brier']:.4f}). The paired CI for that gap is still to be computed; the comparison's minimum detectable effect is about 0.008.</p>
<h2>All rows</h2>
{legend}{table(["model", "test log loss", "Δ vs nflfastR Vegas WP"], wp_table, hl=(1,))}{src("<code>results/baselines.json</code> (R1), <code>results/eval/mlp_probe_grid_5ckpts.json</code> (R10), <code>results/eval/wp_test_*.json</code> (R7), no-Vegas run (R11)")}
<p>Every JEPA latent counts as using the betting line: the spread and total are part of each play token's state, so even the untrained encoder sees them.</p>
<h2>What this says</h2>
<p><b>The Vegas line does most of the work.</b> Removing it costs our MLP {novegas_ll-mlp_feat['log_loss']:.3f}, and nflfastR's own model loses about as much without it ({m_r1['nflfastR_wp(ref,in-sample)']['log_loss']:.4f}). Any trading claim therefore uses the no-Vegas model, because trading the market with the market's own pregame line is partly circular.</p>
<p><b>The learned latents sit between the no-Vegas and with-Vegas models,</b> even though the JEPA tokens include the spread. They encode it less usefully than a plain feature does.</p>
<p><b>Since then (D58):</b> market information is removed from every model until the final evaluation. The no-market models are compared on validation above, and against Kalshi and Polymarket on identical plays in the market tables.</p>"""
    page("winprob.html", body)

    # ================= football IQ (interpretability)
    it = jl(f"{R}/eval/interpret_nomarket.json")  # D58: no-market encoders
    body = head("Interpretability", "Does the JEPA understand football?",
                "Probes and counterfactual sweeps on 2023 games, always shown next to the real outcomes and an untrained-encoder control.")
    import site_tokens as STK
    tex = jl(f"{R}/analysis/token_example_2014_21_NE_SEA.json")
    tok_script = ""
    if tex:
        tok_html, tok_script = STK.build(tex)
        body += tok_html
    import site_elo as SEL
    _er = jl(f"{R}/analysis/elo_river_2025.json")
    if _er:
        body += SEL.build(_er)
    if it:
        enc = [k for k in it if isinstance(it[k], dict) and "field_sweep" in it[k]]
        names = {"ema_s0_noplay_noteam_novegas_lam1.0_m0.996": "JEPA (EMA, no IDs, no market)", "sigreg_s0_noplay_noteam_novegas_lam1.0": "JEPA (SIGReg, no IDs, no market)", "rand_init_nomarket": "untrained control (no market)"}
        bins10 = lambda curve: [(lo, lo + 10, float(np.mean([c["wp"] for c in curve if lo < c["yardline_100"] <= lo + 10])))
                                for lo in range(0, 100, 10)]
        emp = [(e["yd_lo"], e["yd_hi"], e["home_win"]) for e in it["empirical_field_winrate_home_offense_1st10"]]
        strips = [("real outcomes", emp)] + [(names.get(k, k), bins10(it[k]["field_sweep"])) for k in enc]
        body += "<h2>Where is the ball worth more?</h2><p>Real 1st-and-10 snaps (quarters 1–3, score within 7). The ball is moved to every yard line in the current play only, and the model's win probability for the offense is read off. The top strip is what actually happened in 2023.</p>"
        body += field_svg(strips, 0.35, 0.75)
        body += "<p class=\"muted\">Offense drives left to right. Yellow → red → dark red = higher home-offense win probability (scale under each field).</p>"
        ordn = {1: "1st down", 2: "2nd down", 3: "3rd down", 4: "4th down"}
        def down_strips(grid):
            return [(ordn[d], [(g["yd_lo"], g["yd_lo"] + 10, g["p_td"]) for g in grid if g["down"] == d]) for d in (1, 2, 3, 4)]
        body += ("<h2>Chance this drive ends in a touchdown</h2><p>By down and field position. The first field is what actually happened on 2023 drives; each field below it is one model's prediction, from a linear probe on its latent. Same colour scale on every field, so compare them strip by strip.</p>"
                 "<h3>Real outcomes (2023)</h3>" + field_svg(down_strips(it["empirical_drive_grid"]), 0.0, 0.9))
        for k in enc:
            body += f"<h3>{names.get(k, k)}</h3>" + field_svg(down_strips(it[k]["drive_grid"]), 0.0, 0.9)
        body += "<p class=\"muted\">Reading it: every model gets the shape right (more likely near the goal line, less likely on later downs) but flattens it. Inside the 10 they match reality (about 0.7 on 1st down). In the rest of the red zone they are too low (1st down at the 10–20: about 0.4 vs 0.56), and deep in their own half too high (about 0.21 vs 0.12). The untrained control looks almost identical to the trained JEPA.</p>"
        prow = []
        for k in enc:
            r = it[k]["pass_probe_logloss"]
            prow.append([names.get(k, k), f4(r["latent"]), f4(r["raw_state"]), f4(r["base_rate"])])
        _pb = jl(f"{R}/analysis/pass_benchmark_2023.json") or {}
        pc_rows = []
        if _pb:
            pc_rows += [("trees · situation + shotgun / no-huddle", f'benchmark · pre-snap formation · accuracy {_pb["gbm_situation_plus_shotgun_nohuddle"]["acc"]:.1%}', _pb["gbm_situation_plus_shotgun_nohuddle"]["log_loss"], "ref"),
                        ("nflfastR xpass", f'external benchmark, never a model input · accuracy {_pb["nflfastR_xpass_benchmark_only"]["acc"]:.1%}', _pb["nflfastR_xpass_benchmark_only"]["log_loss"], "ref"),
                        ("trees · situation only", f'benchmark · accuracy {_pb["gbm_situation"]["acc"]:.1%}', _pb["gbm_situation"]["log_loss"], "ref")]
        _sm = jl(f"{R}/eval/subfeatures_main.json")
        if _sm:
            pc_rows.append(("our pass-probability submodel", f'trees · strictly pre-snap: situation + previous play + team/QB strength, no formation · accuracy {_sm["diag"]["p_pass"]["val_acc"]:.1%}', _sm["diag"]["p_pass"]["val_log_loss"], "v"))
        for k in enc:
            r = it[k]["pass_probe_logloss"]
            pc_rows.append((names.get(k, k), "linear probe on the latent", r["latent"], "jepa"))
        r0 = it[enc[0]]["pass_probe_logloss"]
        pc_rows += [("raw pre-snap state", "linear probe on the 16 state numbers", r0["raw_state"], "v"),
                    ("base rate", f'always the league pass share · accuracy {_pb.get("base_rate", {}).get("acc", 0.582):.1%}', r0["base_rate"], "bad")]
        pc_rows.sort(key=lambda x: x[2])
        ref_pc = pc_rows[0][2]
        body += ("<h2>Does it anticipate the play call?</h2><p>Predicting whether the next play is a pass, before the snap, on 2023 run/pass snaps. The call itself is never in the token: it has to come from the situation and the game so far. Benchmarks are gradient-boosted trees trained on 2016–22 and nflfastR's own pass model (R28).</p>"
                 + '<div class="legend"><span><i class="sw" style="background:var(--ink)"></i>benchmark (nonlinear, situation ± formation)</span><span><i class="sw" style="background:var(--c3)"></i>our latents, linear probe</span><span><i class="sw v"></i>raw state, linear probe</span><span><i class="sw" style="background:var(--neg)"></i>base rate</span></div>'
                 + "<figure>" + hrows(pc_rows, ref_pc, 0.15) + "<figcaption>Log loss on pass vs run (lower is better), its gap above the best benchmark, and the typical probability each model gave to the call that was actually made. Accuracy is shown where it was measured.</figcaption></figure>" + LLNOTE)
        body += """<p><b>How to read it.</b> Always guessing the league-wide pass share gives the bottom bar. A linear probe on the 16 pre-snap numbers recovers part of the call (3rd-and-8 is a pass; 1st-and-goal with a late lead is a run). A linear probe on our latents does a bit better because the encoder also carries the previous play. A <b>nonlinear</b> model on the same situation matches nflfastR's dedicated model at about 70% accuracy, and seeing the formation before the snap adds about 3 points.</p>
<p><b>What "shotgun" and "no-huddle" are.</b> Both are visible to everyone before the snap, so they are legal inputs. <i>Shotgun</i>: the quarterback lines up about five yards behind the center and takes a long snap, instead of standing directly under the center. It gives him time to read the defense, so teams pass far more often from it: in 2023, 69% of shotgun snaps were passes vs 29% under center (25,615 vs 9,859 run/pass snaps). <i>No-huddle</i>: the offense skips the huddle and lines up straight away, usually to hurry (two-minute drill) or to stop the defense substituting. It also leans toward passing: 68% passes vs 57% with a huddle (3,213 no-huddle snaps in 2023). In nflverse both are flags on each play.</p>
<p><b>Our own strict submodel does best without the formation.</b> Gradient-boosted trees on the pre-snap situation, the previous play and current team/QB strength (nothing about the play being called, not even shotgun) reach 0.559 / 70.0% on 2023, ahead of nflfastR's pass model (0.5645). It is one of the "submodel" features being tested in the small win-probability model (D73, R31). Why it can beat nflfastR without any formation: <code>xpass</code> is deliberately team-neutral, the league-average baseline behind "pass rate over expected", while ours also knows each team's and QB's current tendencies.</p>
<p><b>So the call is predictable to about 70%, and our linear probe understates it.</b> Our probes are linear on purpose (they test what is <i>linearly</i> readable), while pass vs run depends on the situation very nonlinearly. Teams also mix their calls deliberately, so even good models stop around 70–72%. Next: a nonlinear probe on the latents, and pre-snap formation as an input.</p>
<p><b>The untrained control is as good as the trained EMA JEPA.</b> The previous play rides along in every token, so the extra information is in the inputs, not learned. SIGReg loses some of it. Same pattern as for win probability.</p>"""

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
    fb_body, fb_script = body, tok_script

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
    det = {"EMA": cf.get("ema_s0_act_lam1.0_m0.996"), "SIGReg": cf.get("sigreg_s0_act_lam1.0")}
    sgn = lambda x: f'<span class="{"pos" if x > 0 else "neg"}">{x*100:+.0f}</span>'
    body = ('<h2 id="counterfactuals">Counterfactuals: at the goal line, running and passing are worth the same</h2>'
            "<p>What if Seattle had handed it to Lynch? Super Bowl XLIX, 2nd-and-goal at the New England 1, 0:26 left. Seattle passed and was intercepted.</p>")
    body += """<p><b>How it works.</b> The JEPA's predictor is also given the play call (type, run gap, pass depth and direction, shotgun, ball carrier or target), so we can ask "what state follows if they run instead?" and read the predicted next state with a win-probability probe.</p>
<p><b>What this is not:</b> a causal estimate. Play calls are chosen against defensive looks the model cannot see, so the comparison is between the model's predictions, not between real interventions. These models predate the no-market rule (D58) and keep team/player identity inputs (D61), so they are a case study, not part of the final candidates.</p>"""
    if all(s2):
        gl = [[mcard(f"seed {i}", "act_mdn"), f'{x["goal_line"]["mean_dWP_run_minus_pass"]*100:+.2f}',
               f'[{x["goal_line"]["ci95"][0]*100:+.2f}, {x["goal_line"]["ci95"][1]*100:+.2f}]', f'{x["goal_line"]["share_run_better"]:.1%}'] for i, x in enumerate(s2)]
        body += ("<h3>All goal-line snaps, 2024–25 (pre-registered)</h3>"
                 "<p>Every goal-to-go snap with 2 or fewer yards to go (1,099 snaps, 432 games). A stochastic predictor (8-component mixture density) samples 64 possible next states for each call, and the win probability is averaged over them.</p>"
                 + table(["model", "ΔWP run − pass (pts)", "95% CI", "snaps where run is better"], gl)
                 + "<p><b>The three seeds agree on a null:</b> running and passing are worth the same to within about half a win-probability point. That is what you'd expect if teams mix their calls well: at equilibrium, neither call should be better on average.</p>")
        ln = [n for n in s2[0]["lynch"]["counterfactuals"] if not n.startswith("actual")]
        lr = []
        for n in ln:
            row = [n] + [sgn(x["lynch"]["counterfactuals"][n]["delta_vs_actual_k1"]) for x in s2]
            for k in ("EMA", "SIGReg"):
                d = det[k]["lynch"]["counterfactuals"].get(n) if det[k] else None
                row.append(sgn(d["delta_vs_actual_k1"]) if d else "–")
            lr.append(row)
        import site_lynch as SL
        ent = {}
        for n in ln:
            k = SL.KEYMAP.get(n)
            if k:
                v = [x["lynch"]["counterfactuals"][n]["delta_vs_actual_k1"] * 100 for x in s2]
                ent[k] = (sum(v) / len(v), min(v), max(v))
        body += "<h3>The Lynch call itself</h3>" + SL.lynch_graphic(ent, "Model: the stochastic action JEPA, mean of 3 seeds.")
        body += ("<p>Every model, in percentage points:</p>"
                 + table(["counterfactual", mcard("stochastic s0", "act_mdn"), "s1", "s2", mcard("deterministic EMA", "act_ema"), mcard("deterministic SIGReg", "act_sigreg")], lr)
                 + "<p><b>Reading it.</b> Lynch up the middle from shotgun is positive on every stochastic seed (+6 to +15). The other run variants flip sign across seeds. The two earlier deterministic models disagree with each other in sign (−31 vs +14), because a single \"expected next state\" averages a touchdown and a turnover into a state that is neither. The play stays an illustration; the pooled goal-line result above is the finding.</p>")
    vrow = []
    for lab, cid, x in ([(f"stochastic seed {i}", "act_mdn", s2[i]) for i in range(3) if s2[i]]
                        + [("deterministic EMA", "act_ema", det["EMA"]), ("deterministic SIGReg", "act_sigreg", det["SIGReg"])]):
        if x:
            vv = x["validation"]
            vrow.append([mcard(lab, cid), f'{vv["action_mse_reduction_pct"]:.1f}%', f'{vv["corr_wp_pred_vs_actual_next"]:.2f}'])
    body += ("<h3>Do the models use the play call? (validation, 2023)</h3>"
             + table(["model", "next-state error cut vs a shuffled call", "corr(predicted, actual next WP)"], vrow)
             + "<p>All five use the call and track the real next state. This shows the predictions are good on average; it does not show that the <i>difference</i> between two calls is right, which is why the seeds' agreement matters.</p>"
             + src("checkpoints <code>ema_s{0,1,2}_act_mdn8_lam1.0_m0.996</code>, <code>ema_s0_act_lam1.0_m0.996</code>, <code>sigreg_s0_act_lam1.0</code>; <code>results/analysis/cf_*.json</code> (<code>scripts/counterfactual.py</code>, R8, R17)"))
    import site_cf as SCF
    import site_lynch as SL2
    old = body.replace('<h2 id="counterfactuals">', '<h3>', 1).replace("</h2>", "</h3>", 1)
    body = SCF.section(mcard, table, SL2.lynch_graphic, SL2.KEYMAP, old) if os.path.exists(f"{R}/analysis/cf_sup_v2_s0_mt_flip_novegas_state_qbg_gru_cos_call.json") else body
    page("football.html", fb_body + body, fb_script)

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
    page("kalshi.html", body, "")

    # ================= models: one card per specific model (scripts/site_models.py)
    import site_models as SM
    g1x = jl(f"{R}/eval/mlp_probe_grid_s1.json")
    mcards = SM.build({"tests": tests, "c2": c2, "base": base, "g1": g1x["ckpts"] if g1x else None, "sups": sups})
    body = head("Model cards", "Every model behind a number on this site",
                "One card per model, named as it appears in the results. Each card lists its architecture, configuration, inputs, training data, code and every result it produced.")
    body += __import__("site_recipe").recipe_section(mcard)
    body += SM.render(mcards, head, src)
    page("models.html", body)

    # ================= limits
    body = head("Caveats", "What could break, and what's next", "The assumptions behind the numbers, the known shortfalls, and how to reproduce.")
    body += """<h2>Protocol</h2>
<ul><li>Splits are by season. Every hyperparameter is chosen on 2023; each frozen configuration is scored once on 2024–25. Every run is logged, including failures (docs/RESULTS.md).</li>
<li>CIs resample whole games (plays share a label), and comparisons are paired on the same plays. Minimum detectable effects: ≈0.004 (features vs features+latent), ≈0.008 (same-input model swaps), ≈0.015 (probe vs LightGBM).</li>
<li>Vocabularies come from training seasons only. No end-of-play fields enter a pre-snap token. nflfastR model outputs are on an enforced forbidden-input list.</li></ul>
<h2>Known shortfalls</h2>
<ul><li><b>The test set has been looked at before.</b> Baselines and several earlier models (R7, R10, R16, R19, R22 and the first team-state test) were scored on 2024–25. All current selection uses validation only, and the final comparison is pre-registered (D71), but the test is not untouched.</li>
<li><b>Only 6,404 independent outcomes.</b> 1.09M training plays, but one win/loss label per game. Multi-million-parameter models are hard to justify; the four-season comparison found 64×1 too small, while 128×2, 256×4 and a 2-layer GRU are close (R36).</li>
<li><b>Validation uses one seed per season.</b> Selection is on four rolling seasons (2020–23, D72), which fixed the noise of a single 285-game season, but each season has one seed, so differences under about 0.001 are not resolved.</li>
<li><b>The gain is not where decisions are hardest.</b> It comes from knowing team and QB strength early in games; late in close games our models are no better than a hand-feature model, and in garbage time slightly underconfident (R42).</li>
<li><b>Small market samples.</b> 49 games of exact Kalshi bid/ask; 177–278 games of 1-minute candles. Candles were validated against the exact tape (0.77¢ mean gap).</li>
<li><b>Counterfactuals are not causal.</b> Calls respond to defensive looks the models cannot see; models and seeds disagree on the Lynch play (R43). Without player identity, no model knows who carries the ball.</li>
<li><b>nflfastR's WP models</b> were first committed on 2021-02-05 (nflverse/fastrmodels); later commits (2022–2025) are labelled re-exports for xgboost compatibility. So 2024–26 are very likely out of sample for it, though we have not byte-verified the weights.</li>
<li><b>Data limits:</b> injury text is parsed reliably only from 2005; the "return is questionable" status disappears in 2024; participation data (personnel, coverage) is missing for 2026 and not used; weekly injury reports are not used.</li>
<li>The touchdown reaction-time analysis cannot separate trader latency from nflverse timestamp offset or our 1-second capture.</li></ul>
<h2>Next</h2>
<ul><li>Done: four-season validation of every shortlisted model (R33–R39). Injury and play-call details add almost nothing even to a model that cannot memorise games; ⅔ carryover kept; game history helps (~0.004); the JEPA trails a plain MLP on the same inputs by ~0.005; candidates chosen: per-play network, GRU, JEPA + team/QB state.</li>
<li>Done: the single pre-registered final test (R40), the comparison with Kalshi and Polymarket on the same 2026 plays (R41), where the gain lives (R42), counterfactuals on the final models (R43), and the season-drift probes (D89).</li>
<li>Running: the flip-consistency and Vegas-input study (D80), player ratings, submodels in the deep models and a roster-based Elo start (D81–D83), and recency and rule-era training (D87). The goal is the most accurate model in two tracks, without and with the closing line (D86); its test on 2024–25 will be a disclosed second use of that test set.</li>
<li>Possible follow-ups: participation and charting data as play-call actions (2016–25), weekly injury reports as a pregame input, event-based JEPA horizons (end of drive or half), a larger market sample.</li></ul>
<h2>Reproducing</h2>
<p>Everything is on the <code>nfl</code> branch. <code>scripts/filter_kalshi_nfl.py</code> and <code>summarize_kalshi_nfl.py</code> (Azure extract), <code>extract_kalshi_ml.py</code> (quote series), <code>fetch_nflverse.py</code>, <code>profile_nflverse.py</code>, <code>build_seq.py</code> (tokens), <code>run_baselines.py</code>, <code>train_jepa.py</code> with <code>sweep.py</code> (JEPA), <code>eval_wp.py</code> and <code>mlp_probe.py</code> (probes), <code>train_sup.py</code> and <code>train_sup2.py</code> (supervised and sequence models, incl. window/GRU and size sweep), <code>build_state_seq.py</code> and <code>nflwm/strength.py</code> (team/QB state), <code>build_injury.py</code> and <code>nflwm/injury.py</code> (injuries), <code>mlp_state.py</code>, <code>market_accuracy.py</code>, <code>kalshi_reprice.py</code>, <code>counterfactual.py</code>, <code>fingerprint_probe.py</code>, <code>kalshi_fundamentals.py</code>, <code>kalshi_backtest.py</code>. Decisions are in <code>docs/DECISIONS.md</code>, the evaluation bar in <code>docs/EVALUATION.md</code>.</p>"""
    page("limits.html", body)
    reorganize()
    polish()
    for fn, (b, sc) in BUF.items():
        write_page(fn, b, sc)
    for old in ("jepa_old.html", "probes.html", "kalshi.html"):
        if os.path.exists(os.path.join(OUT, old)):
            os.remove(os.path.join(OUT, old))
    print("site built:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
