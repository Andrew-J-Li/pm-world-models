"""D67 sanity check: for each encoder arch, changing tokens after t must not change the
output at t (no future leakage), and window=0 must not depend on earlier tokens either."""
import sys
sys.path.insert(0, "/content")
import torch  # noqa: E402
from nflwm.model import PlayEncoder  # noqa: E402
from nflwm.seq import STATE_COLS  # noqa: E402

torch.manual_seed(0)
B, T, t = 3, 40, 20
b = {"state": torch.randn(B, T, len(STATE_COLS)), "prev_num": torch.randn(B, T, 7),
     "prev_cat": torch.zeros(B, T, 4, dtype=torch.long), "mask": torch.ones(B, T, dtype=torch.bool),
     "xstate": torch.randn(B, T, 5)}
for arch, w in [("tf", 0), ("window", 0), ("window", 4), ("gru", 0)]:
    enc = PlayEncoder(10, 10, 64, 2, 4, use_players=False, use_teams=False, dropout=0.0, n_extra=5, arch=arch, window=w).eval()
    with torch.no_grad():
        h0 = enc(b)
        fut = {k: v.clone() for k, v in b.items()}
        fut["state"][:, t + 1:] += 5
        fut["prev_num"][:, t + 1:] -= 5
        past = {k: v.clone() for k, v in b.items()}
        past["state"][:, : t - w] += 5   # outside the window
        leak = (enc(fut)[:, : t + 1] - h0[:, : t + 1]).abs().max().item()
        uses_past = (enc(past)[:, t] - h0[:, t]).abs().max().item()
    print("CAUSAL", arch, w, "future leak", f"{leak:.2e}", "| sensitivity to tokens before the window", f"{uses_past:.2e}")
    assert leak < 1e-5, f"{arch} leaks the future"
    if arch == "window":
        assert uses_past < 1e-5, "window model sees beyond its window"
print("CAUSAL_OK")
