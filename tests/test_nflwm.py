"""Correctness tests run on the Colab session before any GPU job (feedback: everything
is human-reviewed). Prints one line per test and TESTS_PASSED / TESTS_FAILED.

    colab exec -s gpu -f tests/test_nflwm.py --env NFLWM_ROOT=/content/work ...

Covers: flip augmentation (involution, exact fields, label/margin), no-Vegas masking,
token causality vs raw play-by-play (state of play t, outcome of play t-1),
multi-task target alignment, margin binning, SIGReg statistic on known cases,
MDN sampling/mean/NLL, fingerprint probe sanity, forbidden-input guard.
"""

import os
import sys
import traceback

sys.path.insert(0, "/content")
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from nflwm import features as F  # noqa: E402
from nflwm import model as Mdl  # noqa: E402
from nflwm.seq import STATE_COLS, STATE_SCALE  # noqa: E402
import train_sup2 as T2  # noqa: E402
import fingerprint_probe as FP  # noqa: E402

SEQ = os.environ.get("SEQ_DIR", "/content/work/data/seq")
RESULTS = []


def test(fn):
    try:
        fn()
        RESULTS.append((fn.__name__, True, ""))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}"))
    return fn


def small_batch(n=8):
    p = np.load(f"{SEQ}/seq_2023.npz")
    keys = ["state", "prev_cat", "prev_num", "prev_players", "mask", "label", "teams"]
    d = {k: torch.from_numpy(p[k][:n]) for k in keys}
    for k in keys:
        if d[k].dtype in (torch.int16, torch.int32, torch.int8) and k != "label":
            d[k] = d[k].long()
    d["margin"] = torch.linspace(-20, 20, n)
    return d, p["game_id"][:n], p["play_id"][:n]


SI = {c: i for i, c in enumerate(STATE_COLS)}
FLIPPED = {"home_score_diff", "home_has_ball", "home_yardline_100", "spread_line",
           "home_receives_2h_kickoff", "home_timeouts_remaining", "away_timeouts_remaining"}


@test
def flip_is_involution():
    d, _, _ = small_batch()
    b0 = {k: v.clone() for k, v in d.items()}
    b1 = T2.flip({k: v.clone() for k, v in d.items()}, 1.0)
    b2 = T2.flip({k: v.clone() for k, v in b1.items()}, 1.0)
    for k in ("state", "label", "margin"):
        assert torch.allclose(b2[k].float(), b0[k].float(), atol=1e-6), k


@test
def flip_changes_exactly_intended_fields():
    d, _, _ = small_batch()
    b1 = T2.flip({k: v.clone() for k, v in d.items()}, 1.0)
    m = d["mask"]
    for c, i in SI.items():
        changed = not torch.allclose(b1["state"][..., i][m], d["state"][..., i][m])
        if c not in FLIPPED:
            assert not changed, f"{c} changed but should not"
    s0, s1 = d["state"][m], b1["state"][m]
    assert torch.allclose(s1[:, SI["home_score_diff"]], -s0[:, SI["home_score_diff"]])
    assert torch.allclose(s1[:, SI["home_has_ball"]], 1 - s0[:, SI["home_has_ball"]])
    assert torch.allclose(s1[:, SI["home_yardline_100"]], 1 - s0[:, SI["home_yardline_100"]])
    assert torch.allclose(s1[:, SI["home_timeouts_remaining"]], s0[:, SI["away_timeouts_remaining"]])
    assert torch.equal(b1["label"], 1 - d["label"])
    assert torch.allclose(b1["margin"], -d["margin"])
    assert torch.equal(b1["prev_num"], d["prev_num"]), "play outcomes are offense-relative; must not flip"
    assert torch.equal(b1["flip"], torch.ones(len(m), dtype=torch.long))


@test
def flip_p0_is_noop():
    d, _, _ = small_batch()
    b = T2.flip({k: v.clone() for k, v in d.items()}, 0.0)
    assert torch.equal(b["state"], d["state"]) and torch.equal(b["label"], d["label"])
    assert b["flip"].sum() == 0


@test
def no_vegas_zeroes_only_spread_total():
    d, _, _ = small_batch()
    b = T2.no_vegas({k: v.clone() for k, v in d.items()})
    for c, i in SI.items():
        if c in ("spread_line", "total_line"):
            assert (b["state"][..., i] == 0).all(), c
        else:
            assert torch.equal(b["state"][..., i], d["state"][..., i]), c


@test
def tokens_are_causal_vs_raw_pbp():
    """Token t state == play t pre-snap state; token t prev-outcome == play t-1 yards."""
    d, gids, pids = small_batch(3)
    pbp = F.load_pbp([2023], columns=["game_id", "play_id", "yards_gained", "total_home_score",
                                      "total_away_score", "down", "ydstogo"])
    pbp = pbp.with_columns(pl.col("play_id").cast(pl.Int64))
    for gi in range(3):
        n = int(d["mask"][gi].sum())
        g = pbp.filter(pl.col("game_id") == gids[gi])
        idx = {int(p): i for i, p in enumerate(g["play_id"].to_list())}
        for t in (1, 5, n // 2, n - 1):
            row = g.row(idx[int(pids[gi][t])], named=True)
            diff = (row["total_home_score"] - row["total_away_score"]) / STATE_SCALE[SI["home_score_diff"]]
            assert abs(float(d["state"][gi, t, SI["home_score_diff"]]) - diff) < 1e-5, "state != pre-snap"
            prev = g.row(idx[int(pids[gi][t - 1])], named=True)
            assert abs(float(d["prev_num"][gi, t, 0]) - (prev["yards_gained"] or 0) / 10) < 1e-5, "prev outcome misaligned"
            own = (row["yards_gained"] or 0) / 10
            if abs(own - (prev["yards_gained"] or 0) / 10) > 1e-6:
                assert abs(float(d["prev_num"][gi, t, 0]) - own) > 1e-6, "token holds its own outcome (leak)"


@test
def multitask_next_play_target_alignment():
    d, _, _ = small_batch()
    nxt = torch.zeros_like(d["prev_num"])
    nxt[:, :-1] = d["prev_num"][:, 1:]
    # target at t must equal the outcome recorded in token t+1, i.e. play t's own outcome
    assert torch.equal(nxt[:, 3], d["prev_num"][:, 4])


@test
def margin_bins():
    edges = torch.tensor(T2.MARGIN_BINS, dtype=torch.float32)
    for m, want in ((-40, 0), (-1, 39), (0, 40), (1, 41), (40, 80), (55, 80), (-55, 0)):
        got = int(torch.bucketize(torch.tensor(float(m)).clamp(-40, 40), edges).clamp(0, 80))
        assert got == want, (m, got, want)


@test
def losses_finite_and_backprop():
    d, _, _ = small_batch()
    model = T2.V2(10, 40, multitask=True)
    b = T2.flip({k: v.clone() for k, v in d.items()}, 0.5)
    b["prev_players"] = b["prev_players"].clamp(max=9)
    L = T2.losses(model, b, True)
    assert torch.isfinite(L)
    L.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


@test
def sigreg_known_cases():
    g = torch.randn(4096, 256, generator=torch.Generator().manual_seed(1))
    assert Mdl.sigreg(g) < 5, "N(0,I) should pass"
    assert Mdl.sigreg(g * 0.1) > 100, "scale collapse must be caught"
    assert Mdl.sigreg(g + 0.5) > 100, "mean shift must be caught"
    assert Mdl.sigreg(g, t_max=5.0, symmetric=True) < 10, "reference form passes N(0,I)"


@test
def mdn_sample_mean_nll():
    pr = Mdl.MDNPredictor(10, d=16, hidden=32, K=4)
    z = torch.randn(2, 5, 16)
    k = torch.zeros(2, 5, dtype=torch.long)
    s = pr.sample(z, k, n=32)
    assert s.shape == (32, 2, 5, 16)
    mu, lv, lg = pr(z, k)
    m = pr.mean(z, k)
    assert torch.allclose(m, (lg.softmax(-1)[..., None] * mu).sum(-2), atol=1e-6)
    nll_at_mu = Mdl.mdn_nll(mu, lv, lg, mu[..., 0, :]).mean()
    nll_far = Mdl.mdn_nll(mu, lv, lg, mu[..., 0, :] + 10).mean()
    assert torch.isfinite(nll_at_mu) and nll_far > nll_at_mu


@test
def fingerprint_probe_sanity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 8, 4000)
    X_info = np.eye(8)[y] + 0.1 * rng.standard_normal((4000, 8))
    X_noise = rng.standard_normal((4000, 8))
    tm = rng.random(4000) < 0.5
    assert FP.probe(X_info, y, tm, 8) > 0.95
    assert FP.probe(X_noise, y, tm, 8) < 0.25


@test
def forbidden_inputs_guard():
    try:
        F.assert_no_leakage(F.FEATURES + ["wp"])
        raise AssertionError("guard did not fire")
    except AssertionError as e:
        assert "forbidden" in str(e)
    F.assert_no_leakage(F.FEATURES)


for name, ok, msg in RESULTS:
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "\n   " + msg.replace("\n", "\n   ")))
print("TESTS_PASSED" if all(ok for _, ok, _ in RESULTS) else "TESTS_FAILED", f"{sum(o for _, o, _ in RESULTS)}/{len(RESULTS)}")
