"""Build per-game play sequences for all seasons into Drive (data/seq/).
Vocabularies (players, teams) come from TRAIN seasons only."""

import json
import os
import sys

sys.path.insert(0, "/content")
from nflwm import seq  # noqa: E402
from nflwm.features import SPLITS  # noqa: E402

OUT = os.environ.get("SEQ_DIR", "/content/drive/MyDrive/pm-world-models/data/seq")
os.makedirs(OUT, exist_ok=True)
vp = os.path.join(OUT, "vocab.json")
if os.path.exists(vp):
    v = json.load(open(vp))
    players, teams = v["players"], v["teams"]
else:
    players = seq.build_player_vocab(SPLITS["train"])
    teams = seq.build_team_vocab()
    json.dump({"players": players, "teams": teams, "player_vocab_seasons": SPLITS["train"]},
              open(vp, "w"))
print("players", len(players), "teams", len(teams), flush=True)
seq.build_all(list(range(1999, 2027)), OUT, players, teams)
print("BUILD_DONE")
