"""Super Bowl XLIX goal-line diagram for the Lynch counterfactual (Football IQ page).

Schematic, not to scale: offense (Seattle) drives left to right into the New England end zone. Each call
the models scored is a numbered route; the key under the drawing (HTML, readable on phones) gives the
model's change in Seattle's win probability vs the actual pass, mean over seeds and the seed range.
"""

# call name (old R8/R17 and new D79 spellings) -> route key
KEYMAP = {
    "Lynch run, middle (guard), under center": "run_mid_uc", "run up the middle (guard), under center": "run_mid_uc",
    "Lynch run, middle (guard), shotgun": "run_mid_sg", "run up the middle (guard), shotgun": "run_mid_sg",
    "Lynch run, off tackle right": "run_tackle", "run off right tackle, under center": "run_tackle",
    "QB sneak-style run (Wilson)": "sneak",
    "short pass middle (shotgun)": "pass_mid", "pass deep (shotgun)": "pass_deep",
}
LABEL = {"run_mid_uc": "Run up the middle, under center", "run_mid_sg": "Run up the middle, from shotgun",
         "run_tackle": "Run off right tackle", "sneak": "QB sneak", "pass_mid": "Short pass, middle",
         "pass_deep": "Deep pass"}
YD, GX, CY = 46, 500, 196            # px per yard downfield, goal-line x, field centre y
X = lambda ytg: GX - ytg * YD        # yards to goal -> x (negative = inside the end zone)


def _arrow(path, color, dash=False, marker=True):
    d = ' stroke-dasharray="7 6"' if dash else ""
    m = ' marker-end="url(#lyArrow)"' if marker else ""
    return f'<path d="{path}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round"{d}{m} style="color:{color}"/>'


def _num(x, y, n, color):
    return (f'<circle cx="{x}" cy="{y}" r="13" fill="#fff" stroke="{color}" stroke-width="3"/>'
            f'<text x="{x}" y="{y + 5}" text-anchor="middle" style="font:700 14px Inter,system-ui;fill:#16181d">{n}</text>')


def lynch_graphic(entries, model_note, actual=None):
    """entries: {route key: (mean, lo, hi)} ΔWP points vs the actual pass; or (D79 final models)
    {route key: {"dwp": (mean, lo, hi), "ptd": P(TD on the play), "pto": P(turnover on the play)}}.
    actual: {"ptd", "pto"} for the pass actually thrown."""
    rich = any(isinstance(v, dict) for v in entries.values())
    W, H = 820, 400
    run_c, pass_c, act_c = "#2f55d4", "#c07a12", "#b23a3a"
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Super Bowl XLIX goal-line play diagram">',
         '<defs><marker id="lyArrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">'
         '<path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker></defs>',
         f'<rect x="0" y="0" width="{GX}" height="{H}" fill="#2f7d32"/>',
         f'<rect x="{GX}" y="0" width="{W - GX}" height="{H}" fill="#225c25"/>',
         f'<text x="{(GX + W) / 2}" y="{H - 16}" text-anchor="middle" style="font:700 17px Inter Tight,Inter,system-ui;fill:#fff;fill-opacity:.35;letter-spacing:.3em">NEW ENGLAND END ZONE</text>']
    for ytg in (10, 5):
        g.append(f'<line x1="{X(ytg)}" x2="{X(ytg)}" y1="0" y2="{H}" stroke="#fff" stroke-opacity=".55" stroke-width="2"/>')
        g.append(f'<text x="{X(ytg)}" y="{H - 14}" text-anchor="middle" style="font:600 17px Inter,system-ui;fill:#fff">{ytg}</text>')
    for ytg in range(1, 10):
        if ytg != 5:
            for yy in (14, H - 40):
                g.append(f'<line x1="{X(ytg)}" x2="{X(ytg)}" y1="{yy}" y2="{yy + 10}" stroke="#fff" stroke-opacity=".5" stroke-width="2"/>')
    g.append(f'<line x1="{GX}" x2="{GX}" y1="0" y2="{H}" stroke="#fff" stroke-width="5"/>')
    g.append(f'<text x="{GX}" y="{H - 14}" text-anchor="middle" style="font:700 13px Inter,system-ui;fill:#fff" dx="-14">G</text>')
    los = X(1)
    g.append(f'<line x1="{los}" x2="{los}" y1="18" y2="{H - 44}" stroke="#7fb2ff" stroke-width="3" stroke-dasharray="2 5"/>')
    g.append(f'<text x="{los - 6}" y="30" text-anchor="end" style="font:600 15px Inter,system-ui;fill:#fff">line of scrimmage: the 1</text>')
    for dy in (-72, -36, 0, 36, 72):   # offensive line
        g.append(f'<circle cx="{los - 13}" cy="{CY + dy}" r="12" fill="#0b2d5c" stroke="#fff" stroke-width="2"/>')
    g.append(f'<ellipse cx="{los - 1}" cy="{CY}" rx="7" ry="4.5" fill="#8a4b1f" stroke="#fff" stroke-width="1.5"/>')
    qb, rb = (X(5), CY - 10), (X(5.2), CY + 40)
    g.append(f'<circle cx="{qb[0]}" cy="{qb[1]}" r="11" fill="#0b2d5c" stroke="#69be28" stroke-width="3"/>'
             f'<text x="{qb[0]}" y="{qb[1] - 18}" text-anchor="middle" style="font:600 15px Inter,system-ui;fill:#fff">QB (shotgun)</text>')
    g.append(f'<circle cx="{rb[0]}" cy="{rb[1]}" r="11" fill="#0b2d5c" stroke="#69be28" stroke-width="3"/>'
             f'<text x="{rb[0] - 18}" y="{rb[1] + 5}" text-anchor="end" style="font:600 15px Inter,system-ui;fill:#fff">RB</text>')
    rows, n = [], 1
    # 1: actual: short pass right (slant), intercepted at the goal line
    ix, iy = GX + 26, CY + 150
    g.append(_arrow(f"M{qb[0] + 10},{qb[1] + 10} C{X(4)},{CY + 150} {X(1.5)},{CY + 160} {ix - 12},{iy}", act_c, dash=True, marker=False))
    g.append(f'<path d="M{ix - 11},{iy - 11} L{ix + 11},{iy + 11} M{ix + 11},{iy - 11} L{ix - 11},{iy + 11}" stroke="#fff" stroke-width="6"/>'
             f'<path d="M{ix - 11},{iy - 11} L{ix + 11},{iy + 11} M{ix + 11},{iy - 11} L{ix - 11},{iy + 11}" stroke="{act_c}" stroke-width="3.5"/>')
    g.append(f'<text x="{ix + 20}" y="{iy + 5}" style="font:700 15px Inter,system-ui;fill:#fff">INTERCEPTED</text>')
    g.append(_num(X(3), CY + 158, n, act_c))
    rows.append((n, act_c, "What happened: short pass right from shotgun, intercepted at the goal line", actual if rich else None))
    routes = {
        "run_mid_uc": (f"M{rb[0] + 12},{rb[1] - 4} C{X(3)},{CY + 22} {X(1.5)},{CY + 18} {GX + 110},{CY + 18}", run_c, False, (GX + 130, CY + 18)),
        "run_mid_sg": None,  # same lane as under center; shown in the key on the same number
        "run_tackle": (f"M{rb[0] + 12},{rb[1] + 6} C{X(3)},{CY + 92} {X(1.5)},{CY + 96} {GX + 110},{CY + 96}", run_c, False, (GX + 130, CY + 96)),
        "sneak": (f"M{los + 8},{CY - 18} L{GX + 70},{CY - 18}", run_c, False, (GX + 90, CY - 18)),
        "pass_mid": (f"M{qb[0] + 8},{qb[1] - 10} Q{X(2)},{CY - 110} {GX + 120},{CY - 70}", pass_c, True, (GX + 140, CY - 70)),
        "pass_deep": (f"M{qb[0] + 4},{qb[1] - 12} Q{X(2)},{CY - 175} {W - 60},{CY - 135}", pass_c, True, (W - 40, CY - 135)),
    }
    shown = set()
    for key in ("run_mid_uc", "run_tackle", "sneak", "pass_mid", "pass_deep"):
        if key not in entries and not (key == "run_mid_uc" and "run_mid_sg" in entries):
            continue
        n += 1
        path, col, dash, (nx, ny) = routes[key]
        g.append(_arrow(path, col, dash))
        g.append(_num(nx, ny, n, col))
        for k in ((key, "run_mid_sg") if key == "run_mid_uc" else (key,)):
            if k in entries:
                rows.append((n, col, LABEL[k], entries[k]))
                shown.add(k)
    g.append("</svg>")

    def dw(v):
        if v is None:
            return '<span class="muted">baseline</span>'
        m, lo, hi = v
        cls = "pos" if m > 0.5 else ("neg" if m < -0.5 else "muted")
        rng = f' <span class="muted">(range {lo:+.0f} to {hi:+.0f})</span>' if hi - lo > 0.05 else ""
        return f'<b class="{cls}">{m:+.1f} pts</b>{rng}'

    def val(v):
        if not rich:
            return dw(v)
        if v is None:
            return '<span class="muted">–</span>'
        td = f'TD <b>{100 * v["ptd"]:.0f}%</b>' if "ptd" in v else ""
        to = f' · turnover <b>{100 * v["pto"]:.1f}%</b>' if "pto" in v else ""
        w = f' · ΔWP {dw(v["dwp"])}' if "dwp" in v else ' · ΔWP <span class="muted">baseline</span>'
        return td + to + w
    key_html = "".join(
        f'<div style="display:flex;gap:10px;align-items:baseline;padding:4px 0;border-bottom:1px solid var(--rule);flex-wrap:wrap">'
        f'<span style="flex:none;display:inline-grid;place-items:center;width:22px;height:22px;border-radius:50%;border:2.5px solid {c};font-weight:700;font-size:12px">{k}</span>'
        f'<span style="flex:1;min-width:12em">{lab}</span><span style="flex:none;text-align:right">{val(v)}</span></div>'
        for k, c, lab, v in rows)
    note = ("For each call: the model's chance of a touchdown and of a turnover on the play, then the change in Seattle's win probability "
            "one play later versus the pass actually thrown (mean, and range across models and seeds). " if rich else
            "Change in Seattle's win probability one play later if the call had been different, versus the pass actually thrown. ")
    head = ('<p class="muted" style="margin:0 0 6px">Super Bowl XLIX · 4th quarter, 0:26 left · 2nd and goal at the New England 1 · '
            'Seattle trails 28–24 with one timeout</p>')
    return (head + '<div class="chart" style="padding:0;overflow:hidden;border-radius:6px">' + "".join(g) + "</div>"
            + f'<div style="margin-top:8px;font-size:14px">{key_html}</div>'
            + f'<p class="muted" style="font-size:13px;margin-top:6px">{note}{model_note} '
              "Routes are schematic. The table below has every model.</p>")
