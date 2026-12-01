"""Charts and chart-led sections added in the site audit (D89): inline SVG and HTML, light theme, no JavaScript.

Every figure is generated from a results file and cites it. Used by scripts/build_site.py (polish step).
"""
import json
import math
import os

R = "results"
INK, MUTED, RULE, TINT = "#16181d", "#5f6673", "#e4e7ec", "#f6f7f9"
ACC, C2, C3, NEG, POS, GREY = "#2f55d4", "#c07a12", "#7a5bc2", "#b23a3a", "#1d7a4f", "#9aa0ab"
FONT = "font-family:Inter,system-ui,sans-serif"


def jl(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def src(t):
    return f'<p class="src">Source: {t}</p>'


def legend(items):
    """items: (name, colour, dashed)."""
    sp = []
    for name, col, dash in items:
        line = (f'<svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="{col}" stroke-width="3"'
                + (' stroke-dasharray="5 4"' if dash else "") + "/></svg>")
        sp.append(f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px">{line}{name}</span>')
    return '<div class="vlegend">' + "".join(sp) + "</div>"


def _nice(lo, hi, n=4):
    span = (hi - lo) or 1.0
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n + 0.5:
            step *= m
            break
    t0 = math.ceil(lo / step - 1e-9) * step
    out = []
    while t0 <= hi + 1e-9:
        out.append(round(t0, 10))
        t0 += step
    return out


def line_svg(series, xticks, yfmt="{:.2f}", w=560, h=300, ylo=None, yhi=None, vlines=(), hlines=(), bands=(), xlab="", ylab="", aria="chart", dots=True):
    """series: dicts(name, color, xy=[(x, y)], dash=False). xticks: [(x, label)]. vlines: [(x, label)]. hlines: [(y, label)].
    bands: [(color, [(x, lo, hi)])]."""
    L, Rm, T, B = 58, 18, 16, 46
    xs = [x for s in series for x, _ in s["xy"]] + [x for x, _ in xticks]
    ys = [y for s in series for _, y in s["xy"]] + [v for _, b in bands for _, lo, hi in b for v in (lo, hi)] + [y for y, _ in hlines]
    x0, x1 = min(xs), max(xs)
    ylo = min(ys) if ylo is None else ylo
    yhi = max(ys) if yhi is None else yhi
    pad = (yhi - ylo) * 0.06 or 0.01
    ylo, yhi = ylo - pad, yhi + pad
    yt = _nice(ylo + pad, yhi - pad)
    # left margin from the widest tick label, so the axis title never sits on the numbers
    L = (26 if ylab else 8) + int(7.8 * max(len(yfmt.format(t)) for t in yt)) + 10
    X = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (w - L - Rm)
    Y = lambda y: T + (yhi - y) / (yhi - ylo) * (h - T - B)
    g = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{aria}" style="max-width:{w + 80}px;display:block">']
    for t in yt:
        g.append(f'<line x1="{L}" x2="{w - Rm}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{RULE}"/>')
        g.append(f'<text x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end" style="{FONT};font-size:13px;fill:{MUTED}">{yfmt.format(t)}</text>')
    for x, lab in xticks:
        g.append(f'<text x="{X(x):.1f}" y="{h - B + 18}" text-anchor="middle" style="{FONT};font-size:13px;fill:{MUTED}">{lab}</text>')
    for x, lab in vlines:
        g.append(f'<line x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{T}" y2="{h - B}" stroke="{GREY}" stroke-dasharray="3 4"/>')
        if lab:
            g.append(f'<text x="{X(x) + 4:.1f}" y="{T + 11}" style="{FONT};font-size:11px;fill:{MUTED}">{lab}</text>')
    for y, lab in hlines:
        g.append(f'<line x1="{L}" x2="{w - Rm}" y1="{Y(y):.1f}" y2="{Y(y):.1f}" stroke="{INK}" stroke-opacity=".55" stroke-dasharray="5 4"/>')
        if lab:
            g.append(f'<text x="{w - Rm - 4}" y="{Y(y) - 5:.1f}" text-anchor="end" style="{FONT};font-size:11px;fill:{MUTED}">{lab}</text>')
    for col, b in bands:
        pts = " ".join(f"{X(x):.1f},{Y(hi):.1f}" for x, _, hi in b) + " " + " ".join(f"{X(x):.1f},{Y(lo):.1f}" for x, lo, _ in reversed(b))
        g.append(f'<polygon points="{pts}" fill="{col}" fill-opacity=".14"/>')
    for s in series:
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in s["xy"])
        dash = ' stroke-dasharray="6 5"' if s.get("dash") else ""
        g.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        if dots and len(s["xy"]) <= 14:
            for x, y in s["xy"]:
                g.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3.6" fill="#fff" stroke="{s["color"]}" stroke-width="2"/>')
    if xlab:
        g.append(f'<text x="{(L + w - Rm) / 2:.0f}" y="{h - 6}" text-anchor="middle" style="{FONT};font-size:13px;fill:{MUTED}">{xlab}</text>')
    if ylab:
        g.append(f'<text x="13" y="{(T + h - B) / 2:.0f}" text-anchor="middle" transform="rotate(-90 13 {(T + h - B) / 2:.0f})" style="{FONT};font-size:13px;fill:{MUTED}">{ylab}</text>')
    g.append("</svg>")
    return "".join(g)


def fig(svg, leg, cap):
    return f'<figure><div class="chart">{leg}{svg}</div><figcaption>{cap}</figcaption></figure>'


# ------------------------------------------------------------------ final test: where the accuracy comes from
def gap_bar():
    ft = jl(f"{R}/eval/final_test.json")
    if not ft:
        return ""
    m = {k: v["log_loss"] for k, v in ft["splits"]["2024-25"]["metrics"].items()}
    top, bot = m["nflfastR_wp"], m["nflfastR_vegas_wp"]
    segs = [("Reading the situation (hand-feature MLP)", top - m["baseline"], GREY),
            ("Knowing who is playing, plus dense training (per-play network)", m["baseline"] - m["simple"], ACC),
            ("The game so far (GRU)", m["simple"] - m["sequence"], C3),
            ("Still only in the closing betting line", m["sequence"] - bot, "#d9dce3")]
    tot = top - bot
    bar = "".join(f'<div title="{lab}" style="flex:{max(v, 0.0004) / tot:.4f} 1 0;background:{c};min-width:6px"></div>' for lab, v, c in segs)
    rows = "".join(
        f'<div class="gaprow"><i style="background:{c}"></i><span>{lab}</span><b>{v:.4f}</b><span class="muted">{100 * v / tot:.0f}%</span></div>' for lab, v, c in segs)
    return ('<figure><div class="chart gap">'
            f'<div class="gapends"><span>nflfastR, no market<br><b>{top:.4f}</b></span><span style="text-align:right">nflfastR with the closing line<br><b>{bot:.4f}</b></span></div>'
            f'<div class="gapbar">{bar}</div>{rows}</div>'
            f"<figcaption>Log loss on the 2024–25 final test (lower is better). The bar spans the {tot:.3f} gap between a model that knows only the game situation and one that also knows the closing Vegas line. "
            f"Without any market input, our models recover {100 * (top - m['sequence']) / tot:.0f}% of it. The middle step bundles team/QB strength with the multitask training recipe; on the validation seasons, strength alone is worth about 0.02 of it.</figcaption></figure>"
            + src("<code>results/eval/final_test.json</code> (R40)"))


def quarter_chart():
    c = jl(f"{R}/eval/final_calibration.json")
    if not c:
        return ""
    q = c["2024-25"]["by_quarter"]
    ser = [{"name": "hand-feature MLP (no team strength)", "color": C2, "xy": [(k, q["baseline"][str(k)]) for k in range(1, 5)]},
           {"name": "GRU (our best, no market)", "color": ACC, "xy": [(k, q["sequence"][str(k)]) for k in range(1, 5)]},
           {"name": "nflfastR with the closing line", "color": INK, "dash": True, "xy": [(k, q["vegas_home_wp"][str(k)]) for k in range(1, 5)]}]
    svg = line_svg(ser, [(1, "1st quarter"), (2, "2nd"), (3, "3rd"), (4, "4th")], ylab="log loss", aria="log loss by quarter")
    b, s = q["baseline"], q["sequence"]
    return ("<h3>The gain is early, not late</h3>"
            + fig(svg, legend([(x["name"], x["color"], x.get("dash", False)) for x in ser]),
                  f"Log loss by quarter, 2024–25 final test. Knowing who is playing helps most at kickoff ({b['1']:.3f} → {s['1']:.3f} in the 1st quarter) and fades as the score takes over: "
                  f"in the 4th quarter the three are level ({b['4']:.3f}, {s['4']:.3f}). Overtime (few plays) is left out.")
            + src("<code>results/eval/final_calibration.json</code> (<code>scripts/final_calibration.py</code>, descriptive)"))


def leverage_chart():
    r = jl(f"{R}/eval/final_leverage.json")
    if not r:
        return ""
    rows = [("All plays", "all"), ("Competitive (ref. WP 20–80%)", "competitive"), ("Late and close (4th/OT, 20–80%)", "late_close"), ("Garbage time (<3% or >97%)", "garbage")]
    w, rh, L, Rm, T = 560, 46, 218, 20, 30
    h = T + rh * len(rows) + 30
    lo, hi = -0.075, 0.03
    X = lambda v: L + (v - lo) / (hi - lo) * (w - L - Rm)
    g = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="GRU minus hand-feature MLP by game leverage" style="max-width:640px;display:block">']
    for t in (-0.06, -0.04, -0.02, 0.0, 0.02):
        g.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{T - 6}" y2="{h - 26}" stroke="{INK if t == 0 else RULE}" stroke-width="{1.4 if t == 0 else 1}"/>')
        g.append(f'<text x="{X(t):.1f}" y="{h - 8}" text-anchor="middle" style="{FONT};font-size:12px;fill:{MUTED}">{t:+.2f}</text>')
    g.append(f'<text x="{X(-0.0375):.1f}" y="14" text-anchor="middle" style="{FONT};font-size:12px;fill:{POS}">← our model better</text>')
    g.append(f'<text x="{X(0.015):.1f}" y="14" text-anchor="middle" style="{FONT};font-size:12px;fill:{NEG}">worse →</text>')
    for i, (lab, k) in enumerate(rows):
        y = T + i * rh + rh / 2
        d, c0, c1 = r["2024-25"][k]["diff_vs_baseline"]["sequence - baseline"]
        col = POS if c1 < 0 else (NEG if c0 > 0 else GREY)
        g.append(f'<text x="{L - 10}" y="{y + 4:.1f}" text-anchor="end" style="{FONT};font-size:13px;fill:{INK}">{lab}</text>')
        g.append(f'<rect x="{min(X(0), X(d)):.1f}" y="{y - 9:.1f}" width="{abs(X(d) - X(0)):.1f}" height="18" fill="{col}" rx="2"/>')
        g.append(f'<line x1="{X(max(c0, lo)):.1f}" x2="{X(min(c1, hi)):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{INK}" stroke-width="1.6"/>')
        for c in (c0, c1):
            g.append(f'<line x1="{X(min(max(c, lo), hi)):.1f}" x2="{X(min(max(c, lo), hi)):.1f}" y1="{y - 5:.1f}" y2="{y + 5:.1f}" stroke="{INK}" stroke-width="1.6"/>')
    g.append("</svg>")
    return fig("".join(g), "", "GRU minus hand-feature MLP, log loss, 2024–25, with 95% intervals (paired game bootstrap). Green: clearly better; grey: no detectable difference.")


def calib_chart():
    c = jl(f"{R}/eval/final_calibration.json")
    ft = jl(f"{R}/eval/final_test.json")
    if not c:
        return ""
    def pts(sp, m):
        return [(b["pred"], b["obs"]) for b in c[sp]["calibration"][m] if b["n"] >= 200]
    ser = [{"name": "GRU, 2024–25", "color": ACC, "xy": pts("2024-25", "sequence")},
           {"name": "GRU, 2026 (178 games)", "color": ACC, "dash": True, "xy": pts("2026", "sequence")},
           {"name": "nflfastR with the closing line, 2026", "color": GREY, "dash": True, "xy": pts("2026", "vegas_home_wp")}]
    ser.append({"name": "perfect calibration", "color": INK, "xy": [(0, 0), (1, 1)]})
    svg = line_svg(ser[:3] + [{"name": "", "color": "#c9ced8", "xy": [(0, 0), (1, 1)]}], [(0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")],
                   yfmt="{:.0%}", w=440, h=400, ylo=0, yhi=1, xlab="predicted home win probability", ylab="how often the home team won", aria="calibration", dots=False)
    e = {sp: {m: v["ece"] for m, v in ft["splits"][sp]["metrics"].items()} for sp in ft["splits"]} if ft else None
    ece = (f" Average miss (ECE): GRU {e['2024-25']['sequence']:.3f} on 2024–25 and {e['2026']['sequence']:.3f} on 2026; nflfastR with the closing line {e['2024-25']['nflfastR_vegas_wp']:.3f} and {e['2026']['nflfastR_vegas_wp']:.3f}." if e else "")
    return ("<h3>Are the probabilities honest?</h3>"
            + fig(svg, legend([(s["name"], s["color"], s.get("dash", False)) for s in ser[:3]] + [("perfect", "#c9ced8", False)]),
                  "Plays are grouped by predicted probability; a calibrated model sits on the diagonal. On 2024–25 the GRU stays within about 5 points of it. On 2026, home teams have won less often than every model expected, "
                  "the market-anchored one included, so most of that sag is the season so far (178 games). But our models also sit about 2 points above the closing line on home teams, in 2024–25 as well: "
                  "they learned home-field advantage from 1999–2022, when home teams won more often. A single home-edge correction fitted on 2024–25 improves the 2026 score by about 0.003 (R47)." + ece)
            + src("<code>results/eval/final_calibration.json</code>, <code>final_test.json</code>"))


def final_rows(mcard, split="2024-25"):
    ft = jl(f"{R}/eval/final_test.json")
    if not ft:
        return None
    lab = {"sequence": ("GRU", "h_gru", "whole game · our best", "jepa"), "simple": ("per-play network", "h_win0", "this play only", "v"),
           "jepa": ("JEPA + team/QB state", "jepa_state_k124", "frozen self-supervised latent", "bad"),
           "baseline": ("hand-feature MLP", "mlp_novegas", "situation only, no team strength", "nv"),
           "nflfastR_wp": ("nflfastR WP", "nflfastr_wp", "public model, no market", "nv"),
           "nflfastR_vegas_wp": ("nflfastR Vegas WP", "nflfastr_vegas", "public model + closing line", "ref")}
    x = ft["splits"][split]
    rows = sorted(((mcard(lab[k][0], lab[k][1]), lab[k][2], v["log_loss"], lab[k][3]) for k, v in x["metrics"].items()), key=lambda t: t[2])
    return rows, x


# ------------------------------------------------------------------ markets
def markets_chart(mcard, hrows):
    r = jl(f"{R}/eval/final_markets_2026.json")
    if not r:
        return ""
    x = r["candle"]
    lab = {"kalshi_candle": ("Kalshi mid", "the market price at the snap", "ref"), "vegas_home_wp": (mcard("nflfastR Vegas WP", "nflfastr_vegas"), "public model + closing line", "nv"),
           "sequence": (mcard("GRU", "h_gru"), "our best, no market inputs", "jepa"), "simple": (mcard("per-play network", "h_win0"), "no market inputs", "v"),
           "jepa": (mcard("JEPA + state", "jepa_state_k124"), "no market inputs", "bad"), "baseline": (mcard("hand-feature MLP", "mlp_novegas"), "no market, no team strength", "nv")}
    rows = sorted(((lab[k][0], lab[k][1], v["log_loss"], lab[k][2]) for k, v in x["models"].items()), key=lambda t: t[2])
    return ("<figure>" + hrows(rows, x["models"]["kalshi_candle"]["log_loss"], 0.045)
            + f"<figcaption>Log loss on the same {x['n_plays']:,} plays of {x['n_games']} games in 2026 where Kalshi had a fresh price. Bars show the gap to the Kalshi mid.</figcaption></figure>")


# ------------------------------------------------------------------ fundamentals: how seasons differ
PANELS = [("dropback", "Dropback share of run/pass plays", "{:.0%}", ()), ("shotgun", "Snaps from shotgun", "{:.0%}", ()),
          ("completion", "Completion rate", "{:.0%}", ()), ("ppg", "Points per game (both teams)", "{:.1f}", ()),
          ("go4", "Going for it on 4th down", "{:.0%}", ()), ("xp", "Extra points made", "{:.1%}", ((2015, "kick moved to the 15"),)),
          ("touchback", "Kickoffs ending in a touchback", "{:.0%}", ((2011, "kickoff from the 35"), (2024, "new kickoff"))),
          ("home_win", "Home team wins", "{:.0%}", ((2020, "empty stadiums"),))]


def _spark(vals, marks, fmt):
    w, h, L, Rm, T, B = 250, 96, 6, 6, 16, 16
    yrs = sorted(vals)
    lo, hi = min(vals.values()), max(vals.values())
    pad = (hi - lo) * 0.12 or 0.01
    lo, hi = lo - pad, hi + pad
    X = lambda y: L + (y - yrs[0]) / (yrs[-1] - yrs[0]) * (w - L - Rm)
    Y = lambda v: T + (hi - v) / (hi - lo) * (h - T - B)
    g = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="trend 1999 to 2026" style="display:block">']
    for yr, lab in marks:
        g.append(f'<line x1="{X(yr):.1f}" x2="{X(yr):.1f}" y1="{T - 8}" y2="{h - B}" stroke="{NEG}" stroke-dasharray="3 3"/>')
    g.append(f'<polyline points="{" ".join(f"{X(y):.1f},{Y(vals[y]):.1f}" for y in yrs)}" fill="none" stroke="{ACC}" stroke-width="2.2" stroke-linejoin="round"/>')
    for y in (yrs[0], yrs[-1]):
        g.append(f'<circle cx="{X(y):.1f}" cy="{Y(vals[y]):.1f}" r="3.2" fill="{ACC}"/>')
    for y in (1999, 2010, 2020, 2026):
        g.append(f'<text x="{X(y):.1f}" y="{h - 3}" text-anchor="{"start" if y == 1999 else "end" if y == 2026 else "middle"}" style="{FONT};font-size:10.5px;fill:{MUTED}">{y}</text>')
    g.append("</svg>")
    return "".join(g)


def seasons_section(hrows, num="4"):
    r = jl(f"{R}/eval/season_drift.json")
    if not r or "wp_window" not in r:
        return ""
    T = {int(s): v for s, v in r["trends"].items()}
    minis = "".join(
        f'<div class="mini"><div class="mt">{title}</div><div class="mv">{fmt.format(T[1999][k])} <span class="muted">→</span> {fmt.format(T[2026][k])}</div>'
        + _spark({s: T[s][k] for s in T}, marks, fmt)
        + (f'<div class="mk">{" · ".join(f"{yr}: {lab}" for yr, lab in marks)}</div>' if marks else "") + "</div>" for k, title, fmt, marks in PANELS)
    dom = {int(s): v for s, v in r["domain"].items() if s != "null_control"}
    yrs = sorted(dom)
    dser = [{"name": "situation + how the previous play was run (shotgun, pass or run, no-huddle, yards)", "color": NEG, "xy": [(s, dom[s]["situation_style"]) for s in yrs]},
            {"name": "situation only (down, distance, field position, score, clock, timeouts)", "color": ACC, "xy": [(s, dom[s]["situation"]) for s in yrs]}]
    dsvg = line_svg(dser, [(y, str(y)) for y in (1999, 2005, 2010, 2015, 2020)], yfmt="{:.2f}", ylo=0.5, yhi=0.9, hlines=[(0.5, "0.50 = cannot tell apart")],
                    xlab="season being compared with 2023–25", ylab="AUC", aria="how distinguishable each season is from 2023-25", dots=False)
    age = r["wp_age"]
    gs = sorted(int(g) for g in age)
    asvg = line_svg([{"name": "extra log loss", "color": ACC, "xy": [(g, age[str(g)]["mean"]) for g in gs]}], [(g, str(g)) for g in gs], yfmt="{:+.3f}",
                    ylo=-0.008, yhi=0.008, hlines=[(0.0, "")], bands=[(ACC, [(g, age[str(g)]["mean"] - age[str(g)]["sd"], age[str(g)]["mean"] + age[str(g)]["sd"]) for g in gs])],
                    xlab="how many seasons older the training block is", ylab="extra log loss", aria="win probability loss by age of training data")
    w = r["wp_window"]
    n = len(w["test_seasons"])
    mean = lambda k: sum(w[k]) / n
    better = lambda a, b: sum(1 for x, y in zip(w[a], w[b]) if x < y)
    wrows = sorted([("every earlier season", "1999 up to the season before", mean("all"), "v"), ("last 10 seasons", "", mean("last10"), "v"), ("last 4 seasons", "", mean("last4"), "nv")], key=lambda t: t[2])
    nc = r["domain"]["null_control"]
    return (f'<h2 id="seasons">{num} · Seasons differ, but old football still teaches</h2>'
            "<p>Is a 2002 game out of distribution for a model that has to predict 2026? Three probes, none using deep models or market inputs. "
            "The two that involve a model never score a season after 2023.</p>"
            "<h3>The game has changed</h3>"
            f'<div class="minis">{minis}</div>'
            '<p class="cap">Regular season, 1999 → 2026 (2026 is weeks 1–12). Red lines mark rule changes. Offenses moved into the shotgun, coaches go for it on 4th down nearly twice as often, '
            "the extra point stopped being automatic in 2015, kickoff rules moved touchbacks from 10% to 73% and back under 20%, and home teams now win about 52% of games, down from about 60%.</p>"
            "<h3>Old seasons look different in style, much less in situation</h3>"
            + fig(dsvg, legend([(s["name"], s["color"], False) for s in dser]),
                  "A classifier tries to tell one season's plays from 2023–25 plays; games it never saw are scored. 0.50 means indistinguishable "
                  f"(splitting 2023–25 against itself gives {nc['situation']:.2f} and {nc['situation_style']:.2f}). The <i>situations</i> teams face have barely moved since 2000 (about 0.6). "
                  f"What gives an old season away is how plays are run: with the previous play's style added, 1999 is identified with AUC {dom[1999]['situation_style']:.2f}, and the gap closes steadily to {dom[2022]['situation_style']:.2f} by 2022.")
            + "<h3>But the link from situation to winning has not aged</h3>"
            + fig(asvg, "",
                  "A win-probability model that sees only the game situation is trained on four seasons, then tested on a season 1 to 17 years later. The line is its extra log loss compared with a model trained on the four seasons "
                  f"just before the test season (band: ±1 SD over test seasons 2012–2023). It stays within about ±0.002 of zero at every age, well inside the season-to-season spread: there is no detectable penalty for training on football that is sixteen years old.")
            + "<h3>More seasons beat fresher seasons</h3>"
            + "<figure>" + hrows(wrows, wrows[0][2], 0.008)
            + f"<figcaption>Same situation-only model, mean log loss over test seasons 2012–2023, by how much history it is trained on. Using every earlier season beats the last four in {better('all', 'last4')} of {n} seasons "
              f"({mean('all') - mean('last4'):+.4f}) and the last ten in {better('all', 'last10')} of {n} ({mean('all') - mean('last10'):+.4f}).</figcaption></figure>"
            + "<p><b>Reading it.</b> Playing style has drifted a long way, but the mapping from score, clock and field position to who wins is stable, and it is learned better from more games than from recent ones. "
              "So for win probability we keep every season since 1999. Two caveats. <b>Home-field advantage is the exception:</b> it has shrunk, its drift is too small per play to show in this probe, "
              "and our final models over-predict home teams by about 2 points against the closing line, so the home edge should be estimated on recent seasons only (R47). "
              "And our deep models also read the previous play's style, which is where the drift lives. "
              "Whether they do better with a recency window, recency weights or rule-era flags is being tested on the four validation seasons (D87).</p>"
            + src("<code>results/eval/season_drift.json</code> (<code>scripts/season_drift.py</code>, D89). Classifier and win-probability model: gradient-boosted trees, game-grouped splits."))


def college_section(hrows):
    r = jl(f"{R}/eval/college_probe.json")
    if not r or "summary" not in r:
        return ""
    S, n = r["summary"], r["summary"]["nfl"]["n"]
    lab = [("nfl", "NFL only", "every NFL season since 1999", "ref"), ("+weighted", "+ college, weighted by NFL-likeness", "all college plays, down-weighted where the situation is un-NFL-like", "v"),
           ("+college_all", "+ all college games", "", "v"), ("+top65", "+ college, both teams top 65", "by a college Elo at kickoff", "v"),
           ("+top25", "+ college, both teams top 25", "", "v"), ("nfl4+college_all", "last 4 NFL seasons + all college", "", "jepa"),
           ("nfl4", "last 4 NFL seasons only", "", "nv"), ("college_only", "college only", "no NFL games at all", "bad")]
    rows = sorted(((a, b, S[k]["mean"], c) for k, a, b, c in lab), key=lambda t: t[2])
    d = lambda k: f"{S[k]['delta_vs_nfl']:+.4f} ± {S[k]['sd']:.4f}, better in {S[k]['better_in']} of {n} seasons"
    x = S["nfl4+college_all"]
    a = r["auc_vs_nfl"]
    return ('<h3 id="college">Would college games help as extra training data?</h3>'
            "<p>College football has about three times as many games a season. We added it to the same situation-only model, either all of it, only games between strong teams, or weighted by how NFL-like each play's situation is, "
            f"and scored NFL seasons {r['tests'][0]}–{r['tests'][-1]}.</p>"
            "<figure>" + hrows(rows, rows[0][2], 0.012)
            + f"<figcaption>Mean log loss on NFL test seasons {r['tests'][0]}–{r['tests'][-1]} (each trained only on earlier seasons; college data 2008–2021). Bars show the gap to the best row.</figcaption></figure>"
            + f"<p><b>Reading it.</b> With every NFL season already in the training set, college adds almost nothing: all college games {d('+college_all')}; the NFL-likeness weighting {d('+weighted')}. "
              f"<b>A quality bar does not help:</b> requiring both teams in the top 65 gives {S['+top65']['delta_vs_nfl']:+.4f} and the top 25 {S['+top25']['delta_vs_nfl']:+.4f}; the stricter the bar, the less data is left. "
              f"None clears the bar fixed in advance (a gain larger than its season-to-season spread), so college data stays out. "
              f"It is not useless, though: with only four NFL seasons, adding college recovers most of the missing history ({x['delta_vs_nfl4']:+.4f}, better in {x['better_than_nfl4_in']} of {n}). "
              f"College alone is {S['college_only']['delta_vs_nfl']:+.4f} worse than NFL data, and college plays are easy to tell from NFL plays by situation alone (AUC {a['college_all']:.2f}; {a['college_top25']:.2f} for top-25 games), "
              "so the two games are related but not the same.</p>"
            + src("<code>results/eval/college_probe.json</code> (<code>scripts/college_probe.py</code>, D90, R46). College play-by-play: cfbfastR-data (sportsdataverse)."))


def _player_arms():
    """Fundamentals: what player ratings, submodels and a roster-based Elo start added inside the deep models (R56)."""
    t = jl(f"{R}/eval/d86_table.json")
    if not t:
        return ""
    lab = [("mt_flip_novegas_state_qbgsub_cos", "strict pre-snap submodel features"), ("mt_flip_novegas_state_qbgply_cos", "ball-carrier and receiver ratings (yards)"),
           ("mt_flip_novegas_state_qbgpe_cos", "the same ratings from EPA"), ("mt_flip_novegas_state_qbgplc_cos", "roster-based Elo start"),
           ("mt_flip_novegas_state_qbgplsub_cos", "ratings + submodels")]
    by = {(r["config"], r["arch"]): r for r in t}
    rows = []
    for cfg, name in lab:
        cells = [name]
        for arch in ("per-play", "GRU"):
            r = by.get((cfg, arch))
            d = r.get("d_val") if r else None
            cells.append(f"{d['mean']:+.4f} ± {d['sd']:.4f} <span class=\"muted\">({d['won']}/{d['n']} seasons)</span>" if d else "–")
        rows.append(cells)
    if all(c[1] == "–" for c in rows):
        return ""
    th = "".join(f"<th>{h}</th>" for h in ("added to the final recipe", "per-play network", "GRU"))
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return ("<p><b>Tested inside the deep models</b> (change in validation log loss over four seasons; negative is better):</p>"
            f'<div class="tablewrap"><table class="txt"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
            "<p>Rating the ball-carriers and receivers who are actually available, from the weekly roster and injury report, adds nothing detectable, with yards or with EPA. "
            "Estimating each team's season-start Elo from its roster's ratings adds nothing either. The one clear gain is the submodel features for the per-play network (better in all four seasons), "
            "which bring it level with the GRU; for the GRU itself they add little. These runs came from a different machine than their reference runs; a same-machine re-run with next-season scores is in progress.</p>"
            + src("<code>results/eval/d86_table.json</code> (<code>scripts/d86_select.py</code>), <code>results/eval/player_carry_fit.json</code> (D81–D83, R56)"))


def lineup_section(hrows):
    r = jl(f"{R}/eval/lineup_probe.json")
    if not r:
        return ""
    A = r["arms"]
    lab = [("spread", "closing Vegas spread alone", "prices injuries, depth and matchups", "ref"), ("+oracle", "Elo + who actually played", "not knowable before kickoff: an upper bound", "jepa"),
           ("+pregame", "Elo + who is active, by position group", "from the inactive list, knowable before kickoff", "v"),
           ("+qb", "Elo + is the usual quarterback active", "knowable before kickoff", "v"), ("elo", "Elo only", "team strength from results", "nv")]
    rows = sorted(((a, b, A[k]["log_loss"], c) for k, a, b, c in lab), key=lambda t: t[2])
    ci = lambda k: f"{A[k]['delta_vs_elo']:+.4f} [{A[k]['ci95'][0]:+.4f}, {A[k]['ci95'][1]:+.4f}]"
    gap = -A["spread"]["delta_vs_elo"]
    b = r["pregame_beyond_spread"]
    return ('<h3 id="lineups">How much could knowing the lineup add?</h3>'
            "<p>Our ratings describe teams and quarterbacks, not the other players on the field. Before building player-level strength, this measures the headroom on the simplest question: "
            "who wins, judged before kickoff. For each team and position group we take the players who took its snaps over the last four games and ask what share of that playing time is available today.</p>"
            "<figure>" + hrows(rows, rows[0][2], 0.03)
            + f"<figcaption>Pregame home-win log loss on {r['n_games']:,} games, {r['tests'][0]}–{r['tests'][-1]} (each season predicted by a model fitted on earlier seasons). Bars show the gap to the closing spread.</figcaption></figure>"
            + f"<p><b>Reading it.</b> The closing line beats Elo by {gap:.3f}. Knowing exactly who played, weighted by playing time, recovers {100 * -A['+oracle']['delta_vs_elo'] / gap:.0f}% of that ({ci('+oracle')}); "
              f"what is knowable before kickoff recovers {100 * -A['+pregame']['delta_vs_elo'] / gap:.0f}% ({ci('+pregame')}), most of it from the quarterback alone ({ci('+qb')}). "
              f"Added on top of the spread, availability gives nothing ({b['delta']:+.4f}): the line already has it. Offensive line, skill players and defensive backs carry the signal; defensive line and linebackers carry almost none. "
              "So lineups are worth pursuing but are not the whole gap to the line: playing time is a crude weight.</p>"
            + _player_arms()
            + src("<code>results/eval/lineup_probe.json</code> (<code>scripts/lineup_probe.py</code>, D93, R48). Snap counts and weekly rosters: nflverse, 2013–2023."))


def edge_section():
    """Markets page: every test for a trading edge, with its verdict (R49-R54)."""
    bl, tl, cv, ve, mm, mm10, mech, thin = (jl(f"{R}/eval/{n}.json") for n in ("market_blend", "market_tails", "cross_venue", "vegas_wp_edge", "mm_sim", "mm_sim_delay10", "mm_mechanism", "thin_markets_calib"))
    if not all((bl, tl, cv, ve, mm, mm10, mech, thin)):
        return ""
    c3 = lambda v: f"{v[0]:+.2f}¢ [{v[1]:+.2f}, {v[2]:+.2f}]"
    b = bl["arms"]["mid + GRU"]
    t2 = ve["after"]["rules"]["2c"]["net_per_contract_cents"]
    touch, f3 = mm10["policies"]["touch"]["markout_after_play"], mm10["policies"]["fair ±3c"]["markout_after_play"]
    pr = mech["tests"]["PRIMARY |gap|>=3c, 1 min"]
    rb = mech["robustness"]
    per = rb["gap of 3c+ already present at the previous snap, same sign"]
    spec = rb["previous play had a penalty, review, timeout, score or turnover"]
    rows = [
        ["Does our model add information to the Kalshi price?", f"Blend fitted on weeks 1–8, scored on weeks 9–12: {b['log_loss']:.4f} vs {bl['arms']['mid (raw)']['log_loss']:.4f} for the price alone", "<b>No.</b> No gain out of sample", "R49"],
        ["Is the price wrong at some price levels?", f"{tl['n_minutes']:,} market-minutes, {tl['n_games']} games: no price bucket is significantly off", "<b>No</b>, at the roughly 4¢ scale this can resolve", "R50"],
        ["Do Kalshi and Polymarket disagree?", f"Median gap {cv['in_game']['median_abs_gap_cents']:.1f}¢ in game; {100 * cv['in_game']['share_runs_5min_plus']:.1f}% of apparent gaps last 5+ minutes", "<b>No.</b> Within about a cent; neither is more accurate when they differ", "R51"],
        ["Does trading on nflfastR's Vegas model pay?", f"Buy when it disagrees with the quote by more than costs + 2¢: {c3(t2)} per contract", "<b>No.</b> Not distinguishable from zero", "R52"],
        ["Does simply quoting both sides pay?", f"Join the best bid and ask between plays: {c3(touch)} per fill", "<b>No.</b> Being picked off costs more than the 1¢ spread pays", "R52"],
        ["Does quoting around nflfastR's Vegas model pay?", f"Quotes 3¢ from its value: {c3(f3)} per fill before fees (49 games). On {mech['n_games']} other games the price moves {pr['mean_move_toward_model_cents']:+.2f}¢ toward the model within a minute",
         f"<b>Only with fast information.</b> The move is the market finishing its reaction to the last play: gaps that already existed one play earlier do not close ({per['mean_move_toward_model_cents']:+.2f}¢), "
         f"and most of the effect follows penalties, reviews and scores ({spec['mean_move_toward_model_cents']:+.2f}¢), where our data has the final ruling early", "R52, R53"],
        ["Are the smaller markets mispriced?", f"Spreads, totals, first-half winner, touchdown props: {sum(v['n_markets'] for v in thin.values()):,} liquid markets, median quoted spread 1¢", "<b>No consistent pattern.</b> Three of 21 price buckets differ, with no correction for the number tested", "R54"],
    ]
    th = "".join(f"<th>{h}</th>" for h in ("question", "what we measured", "verdict", "result"))
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return ('<h2 id="edge">Is there a trading edge? Seven tests</h2>'
            "<p>Every way we could think of to find an edge with the data we hold, each run as a simulation against quoted prices. None places a real order.</p>"
            f'<div class="tablewrap"><table class="txt"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'
            "<p><b>Reading it.</b> The game-winner market is quoted about 1¢ wide and is at least as accurate as anything we can build or borrow. The one positive result, quoting around a public model, "
            "turned out to measure how long the market takes to finish reacting to a play; capturing it needs official play results within about 10–20 seconds, and broadcasts are 19–60 seconds behind. "
            "Two weak leads remain untested out of sample: near-certain totals winning slightly more often than priced, and sub-5¢ touchdown props winning less often.</p>"
            + src("<code>results/eval/market_blend.json</code>, <code>market_tails.json</code>, <code>cross_venue.json</code>, <code>vegas_wp_edge.json</code>, <code>mm_sim*.json</code>, <code>mm_mechanism.json</code>, <code>thin_markets_calib.json</code> (D94–D97)"))


def carry_combined(hrows, old_reset, old_carry):
    """Fundamentals: one subsection for 'does team/QB state help' and 'how much carries over the offseason' (was two)."""
    import statistics as st
    import site_cv as SCV
    D = SCV.data()
    m4 = lambda d: st.mean(d.values()) if len(d) == 4 else None
    rows = [(lab.replace(" (kept)", " · used").replace("1 (full)", "full carry").replace("roster-fitted ≈0.43", "roster-based (≈0.43)"),
             "of last season's rating kept" if lab[0] in "½⅔¾" else ("ratings carried over unchanged" if lab.startswith("1") else "share of non-QB production still on the roster"),
             m4(d), "jepa" if "kept" in lab else "v") for lab, d in D["carry"].items() if m4(d)]
    if m4(D["mlp"]):
        rows.append(("no team/QB strength", "game situation only", m4(D["mlp"]), "nv"))
    if len(rows) < 3:
        return None
    rows.sort(key=lambda r: r[2])
    carry = [r[2] for r in rows if r[3] != "nv"]

    def mean3(arm):
        v = [jl(f"{R}/eval/ladder_v2_s{k}_mt_flip_novegas{arm}_cos.json") for k in range(3)]
        v = [x["best_val_ll"] for x in v if x]
        return st.mean(v) if len(v) == 3 else None
    none, rt, ra = mean3(""), mean3("_state_resetteam"), mean3("_state_resetall")
    reset = (f" <b>Carrying nothing is harmful.</b> In a separate experiment (transformer, 2023, 3 seeds), restarting every team at the league average each September scored {rt:.4f}, "
             f"worse than giving the model no team strength at all ({none:.4f}); restarting quarterbacks too was worse again ({ra:.4f}). Early-season ratings from a handful of games are noise without last season as a prior."
             if none and rt and ra else "")
    return ("<h3>Does it help, and how much should carry over the offseason?</h3>"
            "<figure>" + hrows(rows, rows[0][2], 0.025)
            + "<figcaption>Small MLP, mean validation log loss over four seasons (2020–23, each trained only on earlier seasons; lower is better). Bars show the gap to the best row.</figcaption></figure>"
            + f"<p><b>Reading it.</b> <b>Knowing current strength is worth about {rows[-1][2] - next(r[2] for r in rows if r[3] == 'jepa'):.3f}</b> with the ⅔ rule we use. "
              f"<b>How much carries over barely matters:</b> half, two-thirds, three-quarters, full carry and a roster-based rule are all within {max(carry) - min(carry):.4f} of each other, "
              "and the best value changes from season to season. By the rule fixed in advance, ⅔ stays. The roster-based rule found no link between how much of the roster returns and how much strength persists."
            + reset + "</p>"
            + '<details class="fold"><summary>Show both tables (per-season carryover values; the 2023 reset experiment)</summary>'
            + "<p><b>Carryover values by season (small MLP)</b></p>" + old_carry
            + "<p><b>Reset experiment (transformer, 2023, 3 seeds)</b></p>" + old_reset + "</details>")


CSS = """
/* site audit (D89): chart blocks */
.vlegend { font-size: 13px; color: var(--muted); margin-bottom: 8px; line-height: 1.9; }
.chart.gap { padding: 16px 18px; }
.gapends { display: flex; justify-content: space-between; gap: 12px; font-size: 13px; color: var(--muted); margin-bottom: 8px; }
.gapends b { color: var(--ink); font-family: var(--mono); font-weight: 400; font-size: 15px; }
.gapbar { display: flex; height: 26px; border-radius: 4px; overflow: hidden; gap: 2px; margin-bottom: 12px; }
.gaprow { display: grid; grid-template-columns: 14px minmax(0, 1fr) 4.5em 3em; gap: 10px; align-items: baseline; font-size: 14px; padding: 4px 0; border-top: 1px solid var(--rule); }
.gaprow i { width: 12px; height: 12px; border-radius: 2px; display: inline-block; align-self: center; }
.gaprow b { font-family: var(--mono); font-weight: 400; text-align: right; }
.gaprow .muted { text-align: right; }
.minis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 18px 0 8px; }
.mini { border: 1px solid var(--rule); border-radius: 6px; padding: 10px 12px 6px; background: var(--surface); min-width: 0; }
.mini .mt { font-size: 13px; color: var(--muted); }
.mini .mk { font-size: 11.5px; color: var(--neg); margin-top: 2px; }
.mini .mv { font-family: var(--display); font-size: 20px; font-weight: 600; margin: 2px 0 4px; }
p.cap { font-size: 13px; color: var(--muted); max-width: 72ch; }
ul.findings { list-style: none; padding: 0; margin: 16px 0; display: grid; gap: 10px; }
ul.findings li { border-left: 3px solid var(--accent); padding: 2px 0 2px 14px; max-width: 76ch; }
ul.findings li.f-neg { border-color: var(--neg); }
ul.findings li.f-mut { border-color: var(--c4); }
"""
