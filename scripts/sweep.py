"""Launch a queue of train_jepa.py runs as detached subprocesses on the Colab VM,
N at a time (small models share one GPU). Returns immediately; progress lives in
$NFLWM_ROOT/logs/*.log and the results JSONs.

    colab exec -s gpu -f scripts/sweep.py --env SWEEP="--reg ema --seed 0;--reg none --seed 0" --env PAR=3
"""

import os
import subprocess
import sys

ROOT = os.environ.get("NFLWM_ROOT", "/content/work")
LOGS = os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)
runs = [r.strip() for r in os.environ["SWEEP"].split(";") if r.strip()]
par = int(os.environ.get("PAR", "3"))

# a tiny shell queue: xargs -P runs `par` jobs at a time, fully detached (setsid/nohup)
qfile = os.path.join(LOGS, f"queue_{os.getpid()}.txt")
with open(qfile, "w") as f:
    f.write("\n".join(runs) + "\n")
env_prefix = " ".join(f"{k}={v}" for k, v in os.environ.items()
                      if k in ("NFLWM_ROOT", "SEQ_DIR", "NFLVERSE_DIR"))
SCRIPT = os.environ.get("SCRIPT", "/content/train_jepa.py")   # D60: any trainer
ARGS_ENV = os.environ.get("ARGS_ENV", "JEPA_ARGS")
NGPU = int(os.environ.get("NGPU", "1"))  # Kaggle T4 x2: spread the queue over both GPUs (job index mod NGPU)
if NGPU > 1:
    with open(qfile, "w") as f:
        f.write("".join(f"{i}|{r}" + chr(10) for i, r in enumerate(runs)))
    job = (f'idx="${{0%%|*}}"; a="${{0#*|}}"; tag=$(echo "$a" | tr -c "a-zA-Z0-9._-" "_"); '
           f'{env_prefix} CUDA_VISIBLE_DEVICES=$((idx % {NGPU})) {ARGS_ENV}="$a" {sys.executable} {SCRIPT} '
           f'> {LOGS}/"$tag".log 2>&1')
else:
    job = (f'tag=$(echo "$0" | tr -c "a-zA-Z0-9._-" "_"); '
           f'{env_prefix} {ARGS_ENV}="$0" {sys.executable} {SCRIPT} '
           f'> {LOGS}/"$tag".log 2>&1')
cmd = f"cat {qfile} | xargs -P {par} -I{{}} bash -c '{job}' {{}}"
proc = subprocess.Popen(["nohup", "bash", "-c", cmd],  # no `setsid`: it forks when already a session leader, so poll() returned at once
                        stdout=open(os.path.join(LOGS, "sweep.out"), "a"),
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
print(f"launched {len(runs)} runs, {par} in parallel; logs in {LOGS}", flush=True)
# BLOCK=1: keep this kernel execution alive until the queue finishes. Colab reclaims
# GPU VMs whose kernel looks idle; detached-only sweeps were lost that way (R2b).
if os.environ.get("BLOCK") == "1":
    import time
    pat = "[p]ython[0-9.]* " + SCRIPT
    while proc.poll() is None or subprocess.run(f"pgrep -f '{pat}'", shell=True, capture_output=True).returncode == 0:
        time.sleep(60)
        done = subprocess.run(f"grep -lE 'TRAIN_DONE|^V2 |^SUP ' {LOGS}/*.log 2>/dev/null | wc -l", shell=True,
                              capture_output=True, text=True).stdout.strip()
        print(time.strftime("%H:%M:%S"), f"done {done}/{len(runs)}", flush=True)
    print("SWEEP_FINISHED", flush=True)
