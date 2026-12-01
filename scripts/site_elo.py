"""Elo river SVG for the Football IQ page (results/analysis/elo_river_<season>.json)."""


def build(d):
    W, H, L, R, T, B = 980, 380, 52, 210, 16, 34
    pts = [p for path in d["paths"].values() for p in path]
    x0, x1 = 0, max(p[0] for p in pts)
    y0 = min(p[1] for p in pts) - 15
    y1 = max(p[1] for p in pts) + 15
    X = lambda w: L + (w - x0) / (x1 - x0) * (W - L - R)
    Y = lambda e: T + (y1 - e) / (y1 - y0) * (H - T - B)
    hl = {d["champion"]: ("var(--accent)", f'{d["champion"]} · champion'), d["runner_up"]: ("var(--c2)", f'{d["runner_up"]} · runner-up'),
          d["riser"]: ("var(--pos)", f'{d["riser"]} · biggest riser ({d["riser_delta"]:+.0f})'),
          d["faller"]: ("var(--neg)", f'{d["faller"]} · biggest faller ({d["faller_delta"]:+.0f})')}
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Elo of every team through the {d["season"]} season">']
    step = 100
    for e in range(int(y0 // step + 1) * step, int(y1) + 1, step):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(e):.1f}" y2="{Y(e):.1f}" class="ax"/><text x="{L - 8}" y="{Y(e) + 4:.1f}" text-anchor="end">{e}</text>')
    reg = d["reg_end_week"]
    g.append(f'<line x1="{X(reg + 0.5):.1f}" x2="{X(reg + 0.5):.1f}" y1="{T}" y2="{H - B}" stroke="var(--muted)" stroke-dasharray="3 4"/>'
             f'<text x="{X(reg + 0.5) + 4:.1f}" y="{T + 10}" style="fill:var(--muted);font-size:11px">playoffs</text>')
    for w in range(0, x1 + 1, 3):
        g.append(f'<text x="{X(w):.1f}" y="{H - B + 18}" text-anchor="middle">{w}</text>')
    g.append(f'<text x="{W - R + 24}" y="{H - B + 18}" text-anchor="start">week</text>')
    path = lambda p: "M" + " L".join(f"{X(w):.1f} {Y(e):.1f}" for w, e in p)
    for t, p in d["paths"].items():
        if t not in hl:
            g.append(f'<path d="{path(p)}" fill="none" stroke="var(--rule)" stroke-width="1.2"/>')
    ends = []
    for t, (col, lab) in hl.items():
        p = d["paths"][t]
        g.append(f'<path d="{path(p)}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        ends.append([Y(p[-1][1]), X(x1), col, lab])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels from overlapping
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 14)
    for y, x, col, lab in ends:
        g.append(f'<text x="{x + 6:.1f}" y="{y + 4:.1f}" style="fill:{col};font-size:12px;font-weight:600">{lab}</text>')
    g.append("</svg>")
    return (f'<h2>Team strength through a season: the {d["season"]} Elo river</h2>'
            f'<p>Every team\'s Elo, game by game, from the same rating the models use as an input (computed only from earlier results). Grey lines are the other {len(d["paths"]) - 4} teams. Highlights are picked from the data: the two Super Bowl teams, and the biggest riser and faller of the regular season (week 0 = after offseason carryover).</p>'
            '<div class="chart" style="padding:10px">' + "".join(g) + "</div>"
            f'<p class="muted">Source: <code>results/analysis/elo_river_{d["season"]}.json</code> (<code>scripts/elo_river.py</code>, <code>nflwm.strength.elo_table</code>, K=20, home +48, margin multiplier, ⅔ carryover; nflverse schedules).</p>')
