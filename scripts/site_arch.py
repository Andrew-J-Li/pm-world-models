"""Architecture diagrams (U-Net style block diagrams) for the JEPA page.

Each block is a layer; its HEIGHT encodes the number of units on a log scale, so wide layers are
tall. Sizes are taken from the code: nflwm/model.py (PlayEncoder, Predictor, MDNPredictor, JEPA),
scripts/train_sup2.py (V2 heads), scripts/mlp_probe.py (readout MLP), scripts/subfeatures.py.
"""
import math

COL = {"in": "var(--tint)", "att": "var(--c3)", "lin": "var(--accent)", "out": "var(--pos)", "ema": "#b9bec7", "tree": "#8a6d3b"}
FONT = "<style>text{font-family:Inter,system-ui,sans-serif}</style>"


def bh(dim):
    return max(14.0, min(110.0, 14 + 14 * math.log2(max(dim, 1) / 4)))


class Fig:
    def __init__(self, w, h, label):
        self.w, self.h, self.p, self.label = w, h, [], label

    def t(self, x, y, s, anchor="middle", size=11, muted=False, bold=False, fill=None):
        col = fill or ("var(--muted)" if muted else "var(--ink)")
        self.p.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" style="font-size:{size}px;fill:{col};{"font-weight:600;" if bold else ""}">{s}</text>')

    def box(self, x, cy, w, dim, kind, top="", bottom="", inner="", dashed=False):
        h = bh(dim)
        y = cy - h / 2
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        self.p.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h:.1f}" rx="3" fill="{COL[kind]}" stroke="var(--ink)" stroke-opacity=".3"{dash}/>')
        if inner:
            self.t(x + w / 2, cy + 4, inner, size=12, bold=True, fill="#fff" if kind not in ("in", "ema") else "var(--ink)")
        lines = [l for l in top.split("\n") if l]
        for i, line in enumerate(reversed(lines)):
            self.t(x + w / 2, y - 6 - 15 * i, line, bold=(i == len(lines) - 1))
        for i, line in enumerate([l for l in bottom.split("\n") if l]):
            self.t(x + w / 2, y + h + 14 + 13 * i, line, size=10, muted=True)
        return x, y, w, h

    def arrow(self, x1, y1, x2, y2, dashed=False):
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        self.p.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="var(--ink)" stroke-opacity=".55" stroke-width="1.4" marker-end="url(#ah)"{dash}/>')

    def op(self, x, y, sym, note=""):
        self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="var(--surface)" stroke="var(--ink)" stroke-opacity=".55"/>')
        self.t(x, y + 5, sym, size=14, bold=True)
        for i, line in enumerate([l for l in note.split("\n") if l]):
            self.t(x, y + 28 + 12 * i, line, size=10, muted=True)

    def svg(self):
        return (f'<svg viewBox="0 0 {self.w} {self.h}" width="100%" role="img" aria-label="{self.label}">{FONT}'
                '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
                '<path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" fill-opacity=".55"/></marker></defs>' + "".join(self.p) + "</svg>")


def tokens(f, x, cy, state=True):
    """Per-play token: each input projected to 256 and summed. Returns x of the Σ circle's right edge."""
    items = [("pre-snap state", "16"), ("previous play", "7 + 4 cat.")] + ([("team/QB strength", "16")] if state else []) + [("play position", "1…224")]
    span = 26 * (len(items) - 1)
    for i, (a, b) in enumerate(items):
        y = cy - span / 2 + 26 * i
        f.p.append(f'<rect x="{x}" y="{y - 8}" width="16" height="16" rx="2" fill="{COL["in"]}" stroke="var(--ink)" stroke-opacity=".3"/>')
        f.t(x - 6, y + 4, f"{a} ({b})", anchor="end", size=10, muted=True)
        f.arrow(x + 18, y, x + 58, cy)
    f.op(x + 72, cy, "Σ", "token\n256")
    return x + 84


def row(f, x, cy, items, step):
    """items: (kind, dim, top, bottom, inner) or ('op', sym, note). Draws left→right with arrows; returns list of (x0, x1)."""
    pos, prev_right = [], None
    for it in items:
        if it[0] == "op":
            cx = x + 12
            if prev_right is not None:
                f.arrow(prev_right + 2, cy, cx - 14, cy)
            f.op(cx, cy, it[1], it[2])
            pos.append((cx - 12, cx + 12))
            prev_right = cx + 12
            x += 24 + step - 44
        else:
            kind, dim, top, bottom, inner = it
            if prev_right is not None:
                f.arrow(prev_right + 2, cy, x - 2, cy)
            f.box(x, cy, 44, dim, kind, top, bottom, inner)
            pos.append((x, x + 44))
            prev_right = x + 44
            x += step
    return pos


def jepa():
    f = Fig(1060, 560, "JEPA architecture")
    c1, c2 = 160, 420
    f.t(10, 22, "Online path: the game so far, plays 1…t (causal)", anchor="start", size=12, bold=True)
    x = tokens(f, 175, c1)
    p = row(f, x + 30, c1, [("att", 256, "causal\ntransformer", "4 layers · 4 heads\nfeed-forward 1024", "×4"),
                            ("lin", 256, "Layer\nNorm", "", ""), ("out", 256, "z(t)", "game\nso far", ""),
                            ("op", "+", "+ e(k)"),
                            ("lin", 1024, "Linear", "256→1024\nGELU", ""), ("lin", 1024, "Linear", "1024→1024\nGELU", ""),
                            ("lin", 256, "Linear", "1024→256", ""), ("op", "+", "+ z(t)"),
                            ("out", 256, "ẑ(t+k)", "predicted", "")], step=80)
    zx = p[-1]
    f.t(10, 290, "Target path: plays 1…t+k, updated only as a slow average (no gradient)", anchor="start", size=12, bold=True)
    xt = tokens(f, 175, c2)
    q = row(f, xt + 30, c2, [("ema", 256, "EMA copy of\nthe encoder", "momentum 0.996\nstop-gradient", "×4"), ("out", 256, "z(t+k)", "target", "")], step=82)
    lx, ly = (zx[0] + zx[1]) / 2, (c1 + c2) / 2 + 20
    f.op(lx, ly, "L", "mean squared\nerror")
    f.arrow(lx, c1 + bh(256) / 2 + 30, lx, ly - 14)
    f.arrow(q[-1][1] + 4, c2, lx - 14, ly + 4, dashed=True)
    f.t(1050, 532, "e(k): learned embedding of the horizon k ∈ {1, 2, 4, 8, 16, 32} plays · + z(t): the predictor outputs a change to z(t)", anchor="end", size=10, muted=True)
    f.t(1050, 548, "action model: the play call a(t) is also added at the first ⊕ · stochastic variant: the last layer outputs 8 Gaussians (mixture density)", anchor="end", size=10, muted=True)
    return f.svg()


def readout():
    f = Fig(1060, 230, "Readout MLP")
    f.t(10, 22, "Frozen z(t) → win probability (8-config grid on 2023: width 64 or 256, dropout 0.1 or 0.5, weight decay)", anchor="start", size=12, bold=True)
    row(f, 120, 135, [("out", 256, "z(t)\n(frozen)", "256", ""), ("lin", 256, "Linear\n+ GELU", "→ 64 or 256\ndropout", ""),
                      ("lin", 256, "Linear\n+ GELU", "→ 64 or 256\ndropout", ""), ("out", 1, "Linear\n+ sigmoid", "P(home wins)", "")], step=190)
    return f.svg()


def small_mlp():
    f = Fig(1060, 230, "Small per-play MLP")
    f.t(10, 22, "Small per-play MLP: one snap, no game history (same grid as the readout)", anchor="start", size=12, bold=True)
    row(f, 80, 135, [("in", 18, "hand\nfeatures", "18, no market", ""), ("in", 34, "+ team/QB\nstrength", "34 inputs", ""),
                     ("tree", 45, "+ sub-\nmodels", "45 inputs (D73)", ""), ("lin", 256, "Linear\n+ GELU", "→ 256\ndropout", ""),
                     ("lin", 256, "Linear\n+ GELU", "→ 256\ndropout", ""), ("out", 1, "sigmoid", "P(home wins)", "")], step=160)
    return f.svg()


def s5():
    f = Fig(1060, 560, "S5 v2 supervised sequence model")
    cy = 250
    f.t(10, 22, "S5 v2: supervised on every play (dropout 0.3, home/away flip augmentation)", anchor="start", size=12, bold=True)
    x = tokens(f, 175, cy)
    p = row(f, x + 30, cy, [("att", 256, "encoder", "see variants\nbelow", "enc"), ("op", "+", "home/away\nflip flag"),
                            ("lin", 256, "Layer\nNorm", "256", "")], step=100)
    hx = p[-1][1]
    heads = [("P(home wins)", 1, "1 output"), ("final margin", 81, "81 classes"), ("next-play yards", 7, "7 bins"), ("TO / TD / FG", 3, "3 events")]
    ys = [cy - 165, cy - 55, cy + 55, cy + 150]
    for (lab, d, sub_), y in zip(heads, ys):
        f.arrow(hx + 4, cy, hx + 118, y)
        f.box(hx + 120, y, 44, d, "out", "", "", "")
        f.t(hx + 172, y - 2, lab, anchor="start", size=11, bold=True)
        f.t(hx + 172, y + 12, sub_, anchor="start", size=10, muted=True)
    f.t(x + 30, 488, "Encoder variants:", anchor="start", size=11, bold=True)
    f.t(x + 30, 504, "causal transformer 4 layers × 256 (also 2 × 128, 1 × 64) · GRU 2 layers × 256 ·", anchor="start", size=10, muted=True)
    f.t(x + 30, 518, "window MLP over the last k+1 tokens: (k+1)·256 → 1024 → 256 → 256 (k = 0 sees this play only)", anchor="start", size=10, muted=True)
    f.t(1050, 550, "loss = BCE(win) + 0.5·CE(margin) + 0.25·(CE(yards) + BCE(events)), at every play", anchor="end", size=10, muted=True)
    return f.svg()


def stacked():
    f = Fig(1060, 270, "Stacked submodels")
    f.t(10, 22, "Strict pre-snap submodels (D73): gradient-boosted trees whose predictions become features", anchor="start", size=12, bold=True)
    f.box(80, 150, 70, 45, "in", "pre-snap\ninputs", "situation, previous play,\nteam/QB strength")
    tasks = [("pass?", "1"), ("yards this play", "1"), ("series converts?", "1"), ("drive result", "5 classes")]
    for i, (t_, d) in enumerate(tasks):
        y = 75 + i * 50
        f.arrow(152, 150, 278, y)
        f.box(280, y, 60, 6, "tree", "", "", "trees")
        f.t(350, y + 4, f"{t_} → {d}", anchor="start", size=11)
        f.arrow(515, y, 588, 150)
    f.box(590, 150, 60, 11, "tree", "11 features", "out-of-fold")
    f.arrow(652, 150, 712, 150)
    f.t(722, 146, "→ the small per-play MLP", anchor="start", size=12, bold=True)
    f.t(722, 162, "nothing about the current play, not even its formation", anchor="start", size=10, muted=True)
    return f.svg()


def build():
    legend = ('<div class="legend">' + "".join(f'<span><i class="sw" style="background:{c}"></i>{n}</span>' for n, c in
              (("input", COL["in"]), ("attention / recurrent", COL["att"]), ("linear layer", COL["lin"]), ("output / latent", COL["out"]),
               ("EMA target (no gradient)", COL["ema"]), ("gradient-boosted trees", COL["tree"]))) + "</div>")
    panels = [("The JEPA", jepa()), ("Reading the frozen latent", readout()), ("The small per-play MLP", small_mlp()),
              ("The supervised sequence models (S5 v2 family)", s5()), ("Submodel features for the small MLP", stacked())]
    body = "".join(f'<h3>{t}</h3><div class="chart arch">{svg}</div>' for t, svg in panels)
    return ("<h2>Architectures at a glance</h2><p>Every model family on this site as a block diagram. Each block is a layer; "
            "<b>its height shows how many units it has</b> (log scale), so the 1,024-wide layers are the tallest. Sizes are from the code "
            "(<code>nflwm/model.py</code>, <code>scripts/train_sup2.py</code>, <code>scripts/mlp_probe.py</code>, <code>scripts/subfeatures.py</code>).</p>"
            + legend + body)
