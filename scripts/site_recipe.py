"""'Final settings' section at the top of the Models page: what goes into the three final models (D78).

Per-model settings are read from the saved run configurations (results/eval/ladder_<tag>.json args) and the
final test (results/eval/final_test.json), so the table follows the models if they change. Shared data choices
cite the decision that fixed them and the result that tested the alternatives.
"""
import json
import os

R = "results"
TAGS = {"simple": "v2_s0_mt_flip_novegas_state_qbg_win0_cos", "sequence": "v2_s0_mt_flip_novegas_state_qbg_gru_cos"}


def _jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _table(head, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tablewrap"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def recipe_section(mcard):
    a = {k: (_jl(f"{R}/eval/ladder_{t}.json") or {}).get("args", {}) for k, t in TAGS.items()}
    ft = _jl(f"{R}/eval/final_test.json")
    ll = (lambda k: f'{ft["splits"]["2024-25"]["metrics"][k]["log_loss"]:.4f}') if ft else (lambda k: "pending")
    seeds = len(ft["seeds"]) if ft else 3

    def arch(x):
        if not x:
            return "–"
        name = {"gru": "GRU over the game's plays", "window": f"per-play network (sees play t only, window k = {x.get('window', 0)})",
                "tf": "causal transformer over the game's plays"}[x["arch"]]
        return f"{name}; width {x['width']}, {x['layers']} layers"

    def aug(x):
        return ("home/away flip: each game mirrored with probability ½ (home↔away, signs of score, field position and team/QB differences swapped, label 1 − y), plus a flip-flag embedding"
                if x.get("flip") else "none")

    def train(x):
        if not x:
            return "–"
        sch = "cosine decay" if x.get("cosine") else "constant LR"
        return (f"AdamW, LR 3e-4, weight decay 0.05, batch 64 games, dropout 0.3, {sch} over {x['max_epochs']} epochs; "
                f"early stopping on 2023 win log loss (patience {x['patience']})")

    def obj(x):
        return ("win (BCE) + final-margin bins (×0.5) + next-play yards and touchdown / turnover / field-goal events (×0.25)"
                if x.get("multitask") else "win (BCE)")

    per = [
        ["What it is", arch(a["simple"]), arch(a["sequence"]),
         "causal transformer 256 × 4 encoder trained self-supervised (EMA target, momentum 0.996) to predict its own latent 1, 2 and 4 plays ahead; frozen, then an MLP readout (64 hidden, dropout 0.5) chosen on 2023"],
        ["Training objective", obj(a["simple"]), obj(a["sequence"]), "latent prediction (no labels); the readout alone is trained on win (BCE)"],
        ["Data augmentation", aug(a["simple"]), aug(a["sequence"]), "none (the flip is not implemented for the JEPA)"],
        ["Optimisation", train(a["simple"]), train(a["sequence"]), "AdamW, LR 3e-4 one-cycle, weight decay 0.05, batch 64 games, 30 epochs"],
        ["Seeds", f"{seeds}, predictions averaged", f"{seeds}, predictions averaged", f"{seeds}, predictions averaged"],
        ["Test log loss, 2024–25 (run once)", ll("simple"), ll("sequence"), ll("jepa")],
    ]
    shared = [
        ["Training data", "Seasons 1999–2022; early stopping and every choice on 2023; tested once on 2024–25; 2026 weeks 1–12 prospective only", "D71, D72, D78"],
        ["Market inputs", "<b>None.</b> Vegas spread and total are zeroed; no Kalshi or Polymarket prices", "D58 (with-Vegas versions under test: D80)"],
        ["Each play token", "Pre-snap state of play t from the home side's view: score difference, game and half clock, quarter, possession, down, distance, field position, goal-to-go, both teams' timeouts, who receives the 2nd-half kickoff, overtime, postseason, clock-stopped flags", "<code>nflwm/seq.py</code>"],
        ["Previous play", "What happened on play t − 1: play type, run gap, direction, pass depth; yards, turnover, touchdown, field goal, penalty flag, first down, injury flag", "<code>nflwm/seq.py</code>"],
        ["Team strength", "Each team's current Elo and exponentially weighted offense and defense rates (yards per play, success rate, points per drive, turnover rate), from earlier games only, as home − away differences", "D59; R35, R39"],
        ["Quarterback", "The active quarterback's weighted yards per dropback, success, sack and interception rates (differences), plus an availability flag. Only rostered quarterbacks can become the active QB (QB gate)", "D72"],
        ["Offseason rebalancing", "Each team's and QB's rating carries <b>⅔</b> of its distance from league average into the next season (regressed ⅓ to the mean)", "D62, D74; R39: ½, ¾, full carry and a roster-continuity rule all within 0.002"],
        ["Injuries", "<b>Only</b> the injured-on-the-previous-play flag in each token. Not used: the in-game injury state parsed from play descriptions (who was hurt, by position group), and the official pre-game injury reports and inactive lists", "In-game text: D68; R33, no gain even for models that cannot memorise games (it misses pre-game scratches, and parse rates drift by era). Official pre-game designations: never tested in the final models; under test in D81"],
        ["Penalty and play-call extras", "<b>Not used</b> beyond the previous-play penalty flag and play type", "D69; R33"],
        ["Strict pre-snap submodel features", "<b>Not used</b> (pass probability etc.; they help only the small MLP)", "D73; R35"],
        ["Player and team identity", "<b>None:</b> no player or team embeddings, so a model cannot memorise who is playing", "D61"],
    ]
    return ("<h2 id=\"final-settings\">Final settings of the three final models</h2>"
            "<p>What goes into the per-play network (simple), the GRU (sequence) and the JEPA + team/QB state, the three candidates of the final test (D78). "
            "Per-model settings are read from each model's saved run configuration.</p>"
            "<h3>Inputs and data choices (all three)</h3>"
            + _table(["setting", "what we use", "decision · evidence"], shared, "txt")
            + "<h3>Per model</h3>"
            + _table(["", mcard("per-play network · simple", "h_win0"), mcard("GRU · sequence", "h_gru"), mcard("JEPA + state · JEPA", "jepa_state_k124")], per, "txt")
            + '<p class="src">Source: <code>results/eval/ladder_v2_s0_mt_flip_novegas_state_qbg_{win0,gru}_cos.json</code> (args), '
              "<code>results/eval/final_test.json</code>, <code>scripts/build_state_seq.py</code> (defaults: carry ⅔, QB gate on, injury and extras off), "
              "<code>scripts/train_sup2.py</code>, <code>scripts/train_jepa.py</code>, <code>scripts/eval_final.py</code></p>")
