# Round 5 (D58): the no-market base program, after round 3, on the same GPU session.
#  1) no-ID + no-Vegas JEPA: EMA and SIGReg x 3 seeds (+ untrained control), fp16
#  2) grid-MLP readout vs the no-Vegas features MLP (NO_MARKET=1)
#  3) interpretability on the no-market encoders
param([string]$Session = "gpu", [string]$Scratch, [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND3_DONE|ABORT" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_jepa.py', 'sweep.py', 'mlp_probe.py', 'interpret.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
colab restart-kernel -s $Session 2>&1 | Out-Null
$base = "--no_players --no_teams --no_vegas"
$sw = @(
  "--reg ema --ema 0.996 --seed 0 --epochs 30 $base", "--reg ema --ema 0.996 --seed 1 --epochs 30 $base", "--reg ema --ema 0.996 --seed 2 --epochs 30 $base",
  "--reg sigreg --lam 1 --seed 0 --epochs 30 $base", "--reg sigreg --lam 1 --seed 1 --epochs 30 $base", "--reg sigreg --lam 1 --seed 2 --epochs 30 $base",
  "--reg sigreg --lam 1 --epochs 0 $base --tag rand_init_nomarket"
) -join ";"
Write-Output "=== SWEEP no-market base"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "SWEEP=$sw" --env "PAR=3" --env "BLOCK=1" 2>&1 | Select-Object -Last 2
colab restart-kernel -s $Session 2>&1 | Out-Null
$tags = @("ema_s0_noplay_noteam_novegas_lam1.0_m0.996", "ema_s1_noplay_noteam_novegas_lam1.0_m0.996", "ema_s2_noplay_noteam_novegas_lam1.0_m0.996",
          "sigreg_s0_noplay_noteam_novegas_lam1.0", "sigreg_s1_noplay_noteam_novegas_lam1.0", "sigreg_s2_noplay_noteam_novegas_lam1.0", "rand_init_nomarket")
Write-Output "=== READOUT (no-market comparator)"
colab exec -s $Session -f scripts\mlp_probe.py --timeout 0 @E --env ("CKPTS=" + ($tags -join ",")) --env "GRID=1" --env "NO_MARKET=1" 2>&1 | Select-String -NotMatch "UserWarning|self.tf|norm_first|grid "
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "=== INTERPRET (no-market encoders)"
colab exec -s $Session -f scripts\interpret.py --timeout 0 @E --env "CKPTS=ema_s0_noplay_noteam_novegas_lam1.0_m0.996,sigreg_s0_noplay_noteam_novegas_lam1.0,rand_init_nomarket" 2>&1 | Select-String "INTERP|Error|Traceback"
Write-Output "ROUND5_DONE"
