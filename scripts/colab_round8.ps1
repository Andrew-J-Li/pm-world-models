# Round 8: redo the round-6 pieces lost when EMA seed 1 (no-market) died at launch
# (silent kill, likely GPU OOM with PAR=3). Runs alone (PAR=1) after round 7.
param([string]$Session = "gpu", [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND7_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_jepa.py', 'train_sup2.py', 'sweep.py', 'mlp_probe.py', 'interpret.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "=== EMA seed 1 no-market JEPA (rerun)"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "SWEEP=--reg ema --ema 0.996 --seed 1 --epochs 30 --no_players --no_teams --no_vegas" --env "PAR=1" --env "BLOCK=1" 2>&1 | Select-Object -Last 2
$tags = @("ema_s0_noplay_noteam_novegas_lam1.0_m0.996", "ema_s1_noplay_noteam_novegas_lam1.0_m0.996", "ema_s2_noplay_noteam_novegas_lam1.0_m0.996",
          "sigreg_s0_noplay_noteam_novegas_lam1.0", "sigreg_s1_noplay_noteam_novegas_lam1.0", "sigreg_s2_noplay_noteam_novegas_lam1.0", "rand_init_nomarket")
Write-Output "=== JEPA readout (no-market comparator, all 7)"
colab exec -s $Session -f scripts\mlp_probe.py --timeout 0 @E --env ("CKPTS=" + ($tags -join ",")) --env "GRID=1" --env "NO_MARKET=1" 2>&1 | Select-String -NotMatch "UserWarning|self.tf|norm_first|grid "
Write-Output "=== LADDER rung 4 seed 1"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "SWEEP=--seed 1 --multitask --flip --no_vegas --state --state_set all --val_only --init_jepa ema_s1_noplay_noteam_novegas_lam1.0_m0.996" --env "PAR=1" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
Write-Output "=== INTERPRET (no-market encoders)"
colab exec -s $Session -f scripts\interpret.py --timeout 0 @E --env "CKPTS=ema_s0_noplay_noteam_novegas_lam1.0_m0.996,sigreg_s0_noplay_noteam_novegas_lam1.0,rand_init_nomarket" 2>&1 | Select-String "INTERP|Error|Traceback"
Write-Output "ROUND8_DONE"
