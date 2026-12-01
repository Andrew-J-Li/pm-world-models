"""Rebuild only data/seq/vocab.json (train-season player/team vocab), same code as build_seq.py,
for a fresh VM that receives the existing seq_*.npz files instead of rebuilding them."""
import json
import os
import sys

sys.path.insert(0, "/content")
from nflwm import seq  # noqa: E402
from nflwm.features import SPLITS  # noqa: E402

OUT = os.environ.get("SEQ_DIR", "/content/work/data/seq")
os.makedirs(OUT, exist_ok=True)
players = seq.build_player_vocab(SPLITS["train"])
teams = seq.build_team_vocab()
json.dump({"players": players, "teams": teams, "player_vocab_seasons": SPLITS["train"]}, open(os.path.join(OUT, "vocab.json"), "w"))
print("VOCAB players", len(players), "teams", len(teams), flush=True)
