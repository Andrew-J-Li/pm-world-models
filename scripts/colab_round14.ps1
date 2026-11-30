# Round 14 (D71): JEPA candidate with current team/QB state. EMA, no IDs, no market, + xstate
# (team/QB, 2/3 carryover), 3 seeds, 30 epochs; + short-horizon (k=1,2,4) variant (D72 audit: static-
# rating shortcut); plus a matched untrained control (epochs 0). Logs static vs dynamic probe R2.
# Readout: tuned MLP on frozen z, VAL ONLY (test is scored once in the final evaluation).
param([string]$Session = "gpu", [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND13_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_jepa.py', 'sweep.py', 'mlp_probe.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
colab restart-kernel -s $Session 2>&1 | Out-Null
$r = @()
foreach ($s in 0, 1, 2) { $r += "--reg ema --ema 0.996 --seed $s --epochs 30 --no_players --no_teams --no_vegas --state" }
foreach ($s in 0, 1, 2) { $r += "--reg ema --ema 0.996 --seed $s --epochs 30 --no_players --no_teams --no_vegas --state --horizons 1,2,4" }
$r += "--reg ema --seed 0 --epochs 0 --no_players --no_teams --no_vegas --state --tag rand_init_state_nomarket"
Write-Output "=== JEPA + state (3 seeds) + untrained control"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=2" --env "BLOCK=1" 2>&1 | Select-Object -Last 2
colab restart-kernel -s $Session 2>&1 | Out-Null
$tags = @("ema_s0_noplay_noteam_novegas_state_lam1.0_m0.996", "ema_s1_noplay_noteam_novegas_state_lam1.0_m0.996", "ema_s2_noplay_noteam_novegas_state_lam1.0_m0.996",
          "ema_s0_noplay_k1-2-4_noteam_novegas_state_lam1.0_m0.996", "ema_s1_noplay_k1-2-4_noteam_novegas_state_lam1.0_m0.996", "ema_s2_noplay_k1-2-4_noteam_novegas_state_lam1.0_m0.996",
          "rand_init_state_nomarket")
Write-Output "=== JEPA + state readout (val only)"
colab exec -s $Session -f scripts\mlp_probe.py --timeout 0 @E --env ("CKPTS=" + ($tags -join ",")) --env "GRID=1" --env "NO_MARKET=1" --env "VAL_ONLY=1" 2>&1 | Select-String -NotMatch "UserWarning|self.tf|norm_first|grid "
Write-Output "ROUND14_DONE"
