"""Build a Kaggle script kernel that runs one of our study chains on Kaggle's GPU (T4 x2), as a second compute
source next to Colab (D88). The kernel is self-contained: this repo's nflwm/ package and the needed scripts are
embedded as a base64 tarball and unpacked to /content, so every script runs exactly as on Colab.

    python scripts/kaggle_build.py <chain> <out_dir> <kaggle_user>      chain in: ps (D81-D83), era (D87 + D80 folds)
    kaggle kernels push -p <out_dir> --accelerator NvidiaTeslaT4

Results are copied to /kaggle/working/results after every stage, so a failed or timed-out kernel keeps what it finished.
"""
import base64
import io
import json
import os
import sys
import tarfile

CHAIN, OUT, USER = sys.argv[1:4]
SCRIPTS = ["fetch_nflverse.py", "build_seq.py", "build_state_seq.py", "train_sup2.py", "train_jepa.py", "sweep.py",
           "mlp_probe.py", "subfeatures.py"]

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in sorted(os.listdir("nflwm")):
        if f.endswith(".py"):
            tar.add(os.path.join("nflwm", f), arcname=f"nflwm/{f}")
    for f in SCRIPTS:
        tar.add(os.path.join("scripts", f), arcname=f)
CODE = base64.b64encode(buf.getvalue()).decode()

DRIVER = r'''
import base64, glob, io, json, os, shutil, subprocess, sys, tarfile, time
T0 = time.time()
os.makedirs("/content", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall("/content")
ROOT, SEQ, NFV = "/content/work", "/content/work/data/seq", "/content/work/data/nflverse"
for p in (SEQ, NFV, ROOT + "/results/jepa", ROOT + "/results/eval", ROOT + "/results/analysis", ROOT + "/logs", "/kaggle/working/results", "/kaggle/working/logs"):
    os.makedirs(p, exist_ok=True)
ENV = {**os.environ, "NFLWM_ROOT": ROOT, "SEQ_DIR": SEQ, "NFLVERSE_DIR": NFV, "NFLVERSE_OUT": NFV, "PYTHONUNBUFFERED": "1"}
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nflreadpy"], check=False)
NGPU = int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1)
print("GPUS", NGPU, subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.split("\n")[:2], flush=True)


def say(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


def run(script, env=None, keep=()):
    """Run a repo script exactly as on Colab; full output to a log file, selected lines echoed."""
    log = f"/kaggle/working/logs/{script[:-3]}_{int(time.time() - T0)}.log"
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, f"/content/{script}"], env={**ENV, **(env or {})}, stdout=f, stderr=subprocess.STDOUT, cwd="/content")
    txt = open(log, errors="replace").read()
    for line in txt.splitlines():
        if any(k in line for k in keep) or "Traceback" in line or "Error" in line:
            print("   ", line[:400], flush=True)
    if r.returncode != 0:
        say("FAILED", script, "rc", r.returncode, "| tail:", txt[-600:].replace("\n", " | "))
    return r.returncode == 0, txt


def save():
    for pat, dst in (("results/eval/ladder_*.json", "eval"), ("results/eval/valpred_*.parquet", "valpred"), ("results/eval/subfeatures*.json", "eval"),
                     ("results/eval/player_carry_fit.json", "eval"), ("data/seq/xstate*_meta.json", "meta"), ("results/analysis/*", "analysis")):
        os.makedirs(f"/kaggle/working/results/{dst}", exist_ok=True)
        for f in glob.glob(f"{ROOT}/{pat}"):
            shutil.copy(f, f"/kaggle/working/results/{dst}/{os.path.basename(f)}")
    for f in glob.glob(f"{ROOT}/logs/*.log"):
        shutil.copy(f, f"/kaggle/working/logs/train_{os.path.basename(f)}")


def sweep(runs, val_season):
    ok, txt = run("sweep.py", {"VAL_SEASON": str(val_season), "SWEEP": ";".join(runs), "PAR": str(2 * NGPU), "NGPU": str(NGPU), "BLOCK": "1",
                               "SCRIPT": "/content/train_sup2.py", "ARGS_ENV": "SUP_ARGS"}, keep=("SWEEP_FINISHED",))
    done = sorted(glob.glob(f"{ROOT}/results/eval/ladder_*_cv{val_season}.json"))
    say("fold", val_season, "ladder files so far:", len(done))
    save()


def data():
    say("=== fetch")
    run("fetch_nflverse.py", keep=("DONE", "FAILED"))
    import nflreadpy as nfl
    import polars as pl
    jobs = {"schedules": lambda: nfl.load_schedules(), "rosters_weekly": lambda: nfl.load_rosters_weekly(list(range(2002, 2027))),
            "players": lambda: nfl.load_players()}
    for name, fn in jobs.items():
        for attempt in range(5):
            if os.path.exists(f"{NFV}/{name}.parquet"):
                break
            try:
                fn().write_parquet(f"{NFV}/{name}.parquet")
            except Exception as e:
                say("retry", name, attempt, repr(e)[:120]); time.sleep(20)
    if not os.path.exists(f"{NFV}/injuries.parquet"):  # season by season: keep whatever exists
        parts = []
        for s in range(2009, 2027):
            try:
                parts.append(nfl.load_injuries([s]))
            except Exception as e:
                say("injuries", s, "unavailable", repr(e)[:80])
        if parts:
            pl.concat(parts, how="diagonal_relaxed").write_parquet(f"{NFV}/injuries.parquet")
    n = len(os.listdir(f"{NFV}/pbp")) if os.path.exists(f"{NFV}/pbp") else 0
    have = {k: os.path.exists(f"{NFV}/{k}.parquet") for k in ("schedules", "rosters_weekly", "injuries")}
    say("PBP_FILES", n, have)
    assert n == 28 and have["schedules"], "FETCH_INCOMPLETE"
    say("=== tokens")
    ok, txt = run("build_seq.py", keep=("BUILD_DONE", "players"))
    assert "BUILD_DONE" in txt, "TOKENS_FAILED"
    say("=== state _qbg")
    ok, txt = run("build_state_seq.py", {"QB_GATE": "1", "XSTATE_TAG": "_qbg"}, keep=("XSTATE", "QB_GATE"))
    assert "XSTATE_DONE" in txt, "STATE_FAILED"


BASE = "--multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all"
ARCH2 = ["--arch window --window 0", "--arch gru"]
FOLDS = [(0, 2020), (1, 2021), (2, 2022), (3, 2023)]


def chain_ps():
    """D81-D83: player ratings (yards, EPA), roster-based Elo start, strict pre-snap submodels in the deep models."""
    say("=== player-rating state (yards, EPA) and roster-based Elo start")
    for env in ({"PLAYERS": "yards", "XSTATE_TAG": "_qbgply"}, {"PLAYERS": "epa", "XSTATE_TAG": "_qbgpe"}, {"CARRY": "players", "XSTATE_TAG": "_qbgplc"}):
        run("build_state_seq.py", {"QB_GATE": "1", **env}, keep=("XSTATE", "PLAYERS", "PLAYER_CARRY", "ROSTER_STATUS"))
        save()
    for i, y in FOLDS:
        say("=== submodels fold", y)
        run("subfeatures.py", {"VAL_SEASON": str(y), "XTAG": "_qbg"}, keep=("SUB ", "SUB_DONE"))
        for env in ({"XSTATE_TAG": f"_qbgsub{y}"}, {"PLAYERS": "yards", "XSTATE_TAG": f"_qbgplsub{y}"}):
            run("build_state_seq.py", {"QB_GATE": "1", "SUB_FILE": f"{ROOT}/data/subfeat/sub_cv{y}.parquet", **env}, keep=("XSTATE",))
        say("=== fold", y, "(10 runs)")
        sweep([f"--seed {i} {BASE} --xstate_tag {xt} {ar}" for xt in ("_qbgply", "_qbgpe", "_qbgplc", f"_qbgsub{y}", f"_qbgplsub{y}") for ar in ARCH2], y)
    say("=== main-fold submodels (for the D79 pass-propensity strata)")
    run("subfeatures.py", {"XTAG": "_qbg"}, keep=("SUB ", "SUB_DONE"))
    import polars as pl
    sub = pl.read_parquet(f"{ROOT}/data/subfeat/sub_main.parquet", columns=["game_id", "play_id", "p_pass"])
    sub.filter(pl.col("game_id").str.slice(0, 4).is_in(["2024", "2025"])).write_parquet("/kaggle/working/results/sub_main_p_pass_2024_25.parquet")
    save()


def chain_era():
    """D87 recency / rule-regime arms, then D80 flip / Vegas folds 2023 and 2022 (Colab runs the same study from 2020 upward)."""
    b = BASE + " --xstate_tag _qbg"
    arms = ["--train_window 10", "--train_window 15", "--recency_hl 5", "--recency_hl 10", "--era"]
    for i, y in FOLDS:
        say("=== D87 fold", y, "(10 runs)")
        sweep([f"--seed {i} {b} {am} {ar}" for am in arms for ar in ARCH2], y)
    b80 = "--multitask --val_only --cosine --patience 8 --tag_suffix _cos_d80 --state --state_set all --xstate_tag _qbg"
    arms80 = ["--flip --no_vegas", "--no_vegas", "--flip", "", "--flip --no_vegas --cons 1", "--flip --cons 1", "--flip --no_vegas --both_views",
              "--flip --no_vegas --flip_in", "--flip --no_vegas --flip_in --cons 1"]
    arch3 = ARCH2 + [""]
    for i, y in ((3, 2023), (2, 2022)):
        say("=== D80 fold", y, "(27 runs)")
        sweep([f"--seed {i} {b80} {am} {ar}" for am in arms80 for ar in arch3], y)


def chain_ref():
    """D92/D99: the reference recipe re-run with the current trainer (next-season scores, saved validation predictions),
    the no-selection protocol (--swa), home edge by era (--flip_in --era), and submodel features with valid next-season
    inputs. All tags carry _cos_r2 so nothing overwrites the earlier runs."""
    b = BASE + " --xstate_tag _qbg --tag_suffix _cos_r2"
    arch3 = ARCH2 + [""]
    for i, y in FOLDS:
        say("=== submodels fold", y)
        run("subfeatures.py", {"VAL_SEASON": str(y), "XTAG": "_qbg"}, keep=("SUB_DONE",))
        run("build_state_seq.py", {"QB_GATE": "1", "SUB_FILE": f"{ROOT}/data/subfeat/sub_cv{y}.parquet", "XSTATE_TAG": f"_qbgsub{y}"}, keep=("XSTATE",))
        runs = []
        for ar in arch3:
            runs += [f"--seed {i} {b} {ar}", f"--seed {i} {b} {ar} --swa 0.2 --max_epochs 20", f"--seed {i} {b} {ar} --flip_in --era"]
        runs += [f"--seed {i} {BASE} --xstate_tag _qbgsub{y} --tag_suffix _cos_r2 {ar}" for ar in ARCH2]
        say("=== ref fold", y, f"({len(runs)} runs)")
        sweep(runs, y)


try:
    data()
    say("=== smoke")
    ok, txt = run("train_sup2.py", {"VAL_SEASON": "2021", "SUP_ARGS": f"--seed 0 {BASE} --xstate_tag _qbg --arch gru --recency_hl 10 --era --smoke"},
                  keep=("V2 ", "RECENCY", "FLIPCHK", "NEXT", "VALPRED"))
    assert ok and "NEXT " in txt and "FAILED" not in txt, "SMOKE_FAILED"
    for f in glob.glob(f"{ROOT}/results/eval/*smoke*"):
        os.remove(f)
    {"ps": chain_ps, "era": chain_era, "ref": chain_ref}[CHAIN]()
    say("CHAIN_DONE", CHAIN)
except BaseException as e:  # keep partial results; the log says what stopped it
    import traceback
    say("CHAIN_STOPPED", repr(e)[:300]); traceback.print_exc()
finally:
    save()
    say("saved", len(glob.glob("/kaggle/working/results/*/*")), "files")
'''

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "run.py"), "w", encoding="utf-8", newline="\n") as f:
    f.write(f'CHAIN = "{CHAIN}"\nCODE = "{CODE}"\n' + DRIVER)
slug = f"nflwm-{CHAIN}"
json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": "true",
           "enable_gpu": "true", "enable_internet": "true", "dataset_sources": [], "competition_sources": [], "kernel_sources": []},
          open(os.path.join(OUT, "kernel-metadata.json"), "w"), indent=1)
print("built", OUT, "code kB", len(CODE) // 1024)
