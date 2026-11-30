"""Interactive tokenization figure for the Football IQ page (Super Bowl XLIX).
Returns (html, script). Data: results/analysis/token_example_<game>.json."""

import json

HORIZONS = [1, 2, 4, 8, 16, 32]


def build(ex):
    toks = ex["tokens"]
    meta = ex["meta"]
    lynch = next((i for i, t in enumerate(toks) if t["turnover"] and t["qtr"] == 4 and t["yardline_100"] is not None
                  and t["yardline_100"] <= 2), len(toks) - 1)
    half = next((i for i, t in enumerate(toks) if t["qtr"] == 3), 0)
    data = json.dumps({"t": toks, "meta": meta, "H": HORIZONS, "lynch": lynch, "half": half})
    html = f"""<h2>How a game becomes tokens</h2>
<p>Super Bowl XLIX: {meta['away']} at {meta['home']}, {meta['n_tokens']} plays, so {meta['n_tokens']} tokens. Pick any play. The strip shades what the encoder can see (plays up to and including that one) and marks the plays whose latent state the JEPA learns to predict. The card shows what is inside the token, and what is deliberately left out.</p>
<div class="tokviz">
  <div class="tokctl">
    <button type="button" id="tk-prev" aria-label="previous play">‹</button>
    <input type="range" id="tk-slider" min="0" max="{len(toks)-1}" value="{lynch}" aria-label="play index">
    <button type="button" id="tk-next" aria-label="next play">›</button>
    <span class="tkpresets"><button type="button" data-go="0">Kickoff</button><button type="button" data-go="{half}">2nd half</button><button type="button" data-go="{lynch}">The Lynch call</button></span>
  </div>
  <div class="chart tkstrip"><svg id="tk-strip" viewBox="0 0 1000 210" width="100%" role="img" aria-label="game as a token sequence"></svg>
    <div class="legend" id="tk-legend"></div></div>
  <div class="tkgrid">
    <div class="tkcard"><h3 id="tk-title"></h3>
      <h4>Inside token t: pre-snap state</h4><dl id="tk-state"></dl>
      <h4>Inside token t: the previous play's outcome</h4><dl id="tk-prev-out"></dl></div>
    <div class="tkcard out"><h4>Not in token t: this play's outcome</h4><dl id="tk-own"></dl>
      <p class="muted" id="tk-desc"></p>
      <h4>What the JEPA predicts from z<sub>t</sub></h4><p id="tk-targets"></p></div>
  </div>
  <div class="chart"><svg id="tk-field" viewBox="0 0 1000 150" width="100%" role="img" aria-label="ball position on the field"></svg></div>
</div>
<p class="muted">Every quantity is from the home team's ({meta['home']}) perspective in the model. The card shows readable values; the model sees them scaled by fixed constants. Source: <code>results/analysis/token_example_{meta['game_id']}.json</code> (<code>scripts/token_example.py</code>, same play filter as <code>nflwm/seq.py</code>).</p>"""
    script = r"""
const D = __DATA__;
const T = D.t, N = T.length, H = D.H, HOME = D.meta.home, AWAY = D.meta.away;
const COL = {pass:'var(--accent)', run:'var(--pos)', punt:'var(--c2)', kickoff:'var(--c2)', field_goal:'var(--c3)',
             extra_point:'var(--c3)', no_play:'var(--c4)', qb_kneel:'#b9bec7', qb_spike:'#b9bec7'};
const NAME = {pass:'pass', run:'run', punt:'punt', kickoff:'kickoff', field_goal:'field goal', extra_point:'extra point',
              no_play:'no play (penalty)', qb_kneel:'kneel', qb_spike:'spike'};
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, a, p) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; };
const strip = document.getElementById('tk-strip'), field = document.getElementById('tk-field');
const slider = document.getElementById('tk-slider');
const L = 40, R = 990, W = R - L, X = i => L + (i + 0.5) * W / N, bw = Math.max(1.2, W / N - 1);
const maxd = Math.max(8, ...T.map(t => Math.abs(t.home_diff)));
const Y = d => 70 - d / maxd * 50;
// legend
const used = [...new Set(T.map(t => t.play_type))];
document.getElementById('tk-legend').innerHTML = used.map(k => `<span><i style="background:${COL[k]}"></i>${NAME[k]}</span>`).join('') +
  `<span><i style="background:var(--ink)"></i>score margin (${HOME})</span>`;
function drawStrip(t) {
  strip.innerHTML = '';
  el('line', {x1: L, x2: R, y1: Y(0), y2: Y(0), class: 'zero'}, strip);
  el('text', {x: L - 6, y: Y(0) + 4, 'text-anchor': 'end'}, strip).textContent = '0';
  el('text', {x: L - 6, y: Y(maxd) + 4, 'text-anchor': 'end'}, strip).textContent = '+' + maxd;
  el('text', {x: L - 6, y: Y(-maxd) + 4, 'text-anchor': 'end'}, strip).textContent = '−' + maxd;
  el('path', {d: T.map((p, i) => (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(p.home_diff).toFixed(1)).join(' '),
              fill: 'none', stroke: 'var(--ink)', 'stroke-width': 1.5}, strip);
  el('rect', {x: L, y: 128, width: X(t) - L + bw / 2, height: 46, fill: 'var(--accent-soft)'}, strip);
  T.forEach((p, i) => {
    el('rect', {x: X(i) - bw / 2, y: 132, width: bw, height: 26, fill: COL[p.play_type] || 'var(--c4)', opacity: i <= t ? 1 : 0.28}, strip);
    el('rect', {x: X(i) - bw / 2, y: 162, width: bw, height: 8, fill: p.home_ball ? 'var(--ink)' : '#c8ccd3', opacity: i <= t ? 1 : 0.35}, strip);
  });
  el('rect', {x: X(t) - bw / 2 - 2, y: 128, width: bw + 4, height: 34, fill: 'none', stroke: 'var(--neg)', 'stroke-width': 2}, strip);
  H.forEach(k => { if (t + k < N) {
    el('path', {d: `M${X(t + k)} 124 l-4 -8 h8 z`, fill: 'var(--neg)'}, strip);
    el('text', {x: X(t + k), y: 110, 'text-anchor': 'middle'}, strip).textContent = '+' + k; } });
  el('text', {x: L, y: 196}, strip).textContent = 'seen by the encoder (plays ≤ t)';
  el('text', {x: R, y: 196, 'text-anchor': 'end'}, strip).textContent = '▲ JEPA targets z(t+k)';
  el('text', {x: L, y: 14}, strip).textContent = `${HOME} score margin`;
  el('text', {x: R, y: 182, 'text-anchor': 'end'}, strip).textContent = `possession: dark = ${HOME}, light = ${AWAY}`;
}
function drawField(t) {
  field.innerHTML = '';
  const fx = yd => 60 + yd / 100 * 880;   // yd = yards from the possession team's own goal
  el('rect', {x: 10, y: 10, width: 980, height: 110, fill: '#2f7d32', rx: 4}, field);
  el('rect', {x: 10, y: 10, width: 50, height: 110, fill: '#225c25'}, field);
  el('rect', {x: 940, y: 10, width: 50, height: 110, fill: '#225c25'}, field);
  for (let yd = 10; yd < 100; yd += 10) {
    el('line', {x1: fx(yd), x2: fx(yd), y1: 10, y2: 120, stroke: '#fff', 'stroke-opacity': .5}, field);
    el('text', {x: fx(yd), y: 140, 'text-anchor': 'middle'}, field).textContent = yd <= 50 ? yd : 100 - yd;
  }
  const p = T[t];
  if (p.yardline_100 == null) return;
  const own = 100 - p.yardline_100, end = Math.max(0, Math.min(100, own + (p.yards || 0)));
  if (p.down && p.ydstogo) el('line', {x1: fx(Math.min(100, own + p.ydstogo)), x2: fx(Math.min(100, own + p.ydstogo)), y1: 12, y2: 118, stroke: '#f2d54a', 'stroke-width': 3}, field);
  el('line', {x1: fx(own), x2: fx(own), y1: 12, y2: 118, stroke: '#7db7ff', 'stroke-width': 3}, field);
  if (p.play_type === 'run' || p.play_type === 'pass') {
    el('path', {d: `M${fx(own)} 65 L${fx(end)} 65`, stroke: '#fff', 'stroke-width': 3, 'marker-end': 'url(#arr)'}, field);
  }
  const defs = el('defs', {}, field), m = el('marker', {id: 'arr', viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto'}, defs);
  el('path', {d: 'M0 0 L10 5 L0 10 z', fill: '#fff'}, m);
  el('ellipse', {cx: fx(own), cy: 65, rx: 9, ry: 6, fill: '#8b4513', stroke: '#fff'}, field);
  el('text', {x: 20, y: 26, style: 'fill:#fff;font-size:12px'}, field).textContent = `${p.posteam} offense → (blue: line of scrimmage, yellow: first-down line, arrow: where the play ended)`;
}
const fmt = v => (v === null || v === undefined || v === '') ? '–' : v;
function dl(id, pairs) { const d = document.getElementById(id); d.innerHTML = '';
  pairs.forEach(([k, v]) => { const dt = document.createElement('dt'); dt.textContent = k; const dd = document.createElement('dd'); dd.textContent = v; d.append(dt, dd); }); }
function render(t) {
  t = Math.max(0, Math.min(N - 1, t)); slider.value = t;
  const p = T[t], q = t > 0 ? T[t - 1] : null;
  document.getElementById('tk-title').textContent = `Token ${t + 1} of ${N} · Q${p.qtr} ${p.clock || ''}`;
  dl('tk-state', [['Score (' + HOME + '–' + AWAY + ')', `${fmt(p.home_score)}–${fmt(p.away_score)} (margin ${p.home_diff > 0 ? '+' : ''}${p.home_diff})`],
    ['Clock', `Q${p.qtr}, ${fmt(p.clock)}`], ['Possession', p.posteam + (p.home_ball ? ' (home)' : ' (away)')],
    ['Down & distance', p.down ? `${p.down} & ${p.ydstogo}` : '– (kick / try)'],
    ['Field position', p.yardline_100 != null ? `${p.yardline_100} yds from the end zone` : '–'],
    ['Timeouts', `${HOME} ${fmt(p.home_to)}, ${AWAY} ${fmt(p.away_to)}`],
    ['Pregame spread / total', `${fmt(p.spread)} / ${fmt(p.total)} (removed in no-market models)`]]);
  dl('tk-prev-out', q ? [['Type', NAME[q.play_type] || q.play_type], ['Yards', fmt(q.yards)],
    ['Detail', [q.run_gap, q.run_location, q.pass_length, q.pass_location].filter(Boolean).join(' · ') || '–'],
    ['Flags', [q.touchdown && 'touchdown', q.turnover && 'turnover', q.penalty && 'penalty'].filter(Boolean).join(', ') || 'none']]
    : [['–', 'first play of the game: no previous outcome']]);
  dl('tk-own', [['Type', NAME[p.play_type] || p.play_type], ['Yards', fmt(p.yards)],
    ['Flags', [p.touchdown && 'touchdown', p.turnover && 'turnover', p.penalty && 'penalty'].filter(Boolean).join(', ') || 'none'],
    ['Appears in', t + 1 < N ? `token ${t + 2} (as its "previous play")` : 'no later token (last play)']]);
  document.getElementById('tk-desc').textContent = p.desc;
  const tg = H.filter(k => t + k < N);
  document.getElementById('tk-targets').textContent = tg.length
    ? `ẑ(t+k) = z(t) + Δ for k = ${tg.join(', ')} plays ahead, i.e. the latent state at tokens ${tg.map(k => t + k + 1).join(', ')}. The target is the EMA encoder's embedding of those prefixes; no play is predicted directly.`
    : 'No targets: within the last play of the game.';
  drawStrip(t); drawField(t);
}
slider.addEventListener('input', () => render(+slider.value));
document.getElementById('tk-prev').addEventListener('click', () => render(+slider.value - 1));
document.getElementById('tk-next').addEventListener('click', () => render(+slider.value + 1));
document.querySelectorAll('.tkpresets button').forEach(b => b.addEventListener('click', () => render(+b.dataset.go)));
render(+slider.value);
""".replace("__DATA__", data)
    return html, script
