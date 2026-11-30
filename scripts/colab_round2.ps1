# Round 2 (D39) on one GPU session, all blocking:
#  1) data build  2) JEPA sweep: S1 identity-drift x4 + S2 stochastic x3
#  3) S0 supervised transformer x3  4) S1 grid-MLP readout  5) S2 counterfactuals
param([string]$Session = "gpu", [string]$Scratch)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
if (-not ((colab sessions 2>&1 | Out-String) -match "\[$Session\]")) {
  foreach ($try in 1..4) {
    colab new -s $Session --gpu T4 2>&1 | Out-Null
    if ((colab sessions 2>&1 | Out-String) -match "\[$Session\]") { break }
    Write-Output "session attempt $try failed"
  }
}
$mk = Join-Path $Scratch "mk.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data','/content/work/results/jepa')]; print('dirs', os.path.exists('/content/work/data/seq/vocab.json'))" | Out-File -Encoding ascii $mk
$o = colab exec -s $Session -f $mk 2>&1 | Out-String
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_jepa.py', 'sweep.py', 'mlp_probe.py', 'train_sup.py', 'counterfactual.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
if ($o -notmatch "dirs True") {
  Write-Output "building data"
  colab exec -s $Session -f scripts\fetch_nflverse.py --timeout 900 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-Object -Last 1
  colab restart-kernel -s $Session 2>&1 | Out-Null
  colab exec -s $Session -f scripts\build_seq.py --timeout 1800 @E 2>&1 | Select-Object -Last 1
  colab restart-kernel -s $Session 2>&1 | Out-Null
}
$sw = @(
  "--reg ema --ema 0.996 --seed 0 --epochs 30 --no_players --no_teams",
  "--reg sigreg --lam 1 --seed 0 --epochs 30 --no_players --no_teams",
  "--reg ema --ema 0.996 --seed 0 --epochs 30 --train_from 2013",
  "--reg sigreg --lam 1 --seed 0 --epochs 30 --train_from 2013",
  "--reg ema --ema 0.996 --seed 0 --epochs 30 --action --mdn 8",
  "--reg ema --ema 0.996 --seed 1 --epochs 30 --action --mdn 8",
  "--reg ema --ema 0.996 --seed 2 --epochs 30 --action --mdn 8"
) -join ";"
Write-Output "=== SWEEP S1+S2"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env "SWEEP=$sw" --env "PAR=3" --env "BLOCK=1" 2>&1 | Select-Object -Last 3
colab restart-kernel -s $Session 2>&1 | Out-Null
foreach ($s in 0, 1, 2) {
  Write-Output "=== S0 seed $s"
  colab exec -s $Session -f scripts\train_sup.py --timeout 0 @E --env "SUP_ARGS=--seed $s" 2>&1 | Select-String "SUP |Error"
  colab restart-kernel -s $Session 2>&1 | Out-Null
}
Write-Output "=== S1 readout"
$s1 = "ema_s0_noplay_noteam_lam1.0_m0.996,sigreg_s0_noplay_noteam_lam1.0,ema_s0_from2013_lam1.0_m0.996,sigreg_s0_from2013_lam1.0"
colab exec -s $Session -f scripts\mlp_probe.py --timeout 0 @E --env "CKPTS=$s1" --env "GRID=1" 2>&1 | Select-String -NotMatch "UserWarning|self.tf|norm_first|grid "
colab restart-kernel -s $Session 2>&1 | Out-Null
foreach ($s in 0, 1, 2) {
  Write-Output "=== S2 CF seed $s"
  colab exec -s $Session -f scripts\counterfactual.py --timeout 0 @E --env "CKPT=ema_s$($s)_act_mdn8_lam1.0_m0.996" --env "MODE=all" 2>&1 | Select-String 'VALIDATION|GOAL_LINE|LYNCH|wp_k1|delta_vs_actual_k1|actual|Lynch|QB|generic'
  colab restart-kernel -s $Session 2>&1 | Out-Null
}
Write-Output "ROUND2_DONE"
