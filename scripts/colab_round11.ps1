# Round 11 (D68): ladder rung 3A + in-game injury state (xstate tag _inj: team/QB state with 2/3
# carryover + injury-out counts by position group + QB changed). Same training as round 9's
# rung 3A (_cos); 3 seeds, val only. Compared with ladder_v2_s*_mt_flip_novegas_state_cos.
param([string]$Session = "gpu", [string]$Scratch, [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
foreach ($x in @("xstate_inj_meta.json") + (1999..2026 | ForEach-Object { "xstate_inj_$_.npz" })) {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/seq/$x" $l | Out-Null
  colab upload -s $Session $l "/content/work/data/seq/$x" | Out-Null
  Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
}
Write-Output "injury xstate staged"
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND10_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_sup2.py', 'sweep.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
colab restart-kernel -s $Session 2>&1 | Out-Null
$r = @()
foreach ($s in 0, 1, 2) { $r += "--seed $s --multitask --flip --no_vegas --val_only --cosine --patience 8 --tag_suffix _cos --state --state_set all --xstate_tag _inj" }
Write-Output "=== INJURY ablation (rung 3A + injury state)"
colab exec -s $Session -f scripts\sweep.py --timeout 0 @E --env ("SWEEP=" + ($r -join ";")) --env "PAR=3" --env "BLOCK=1" --env "SCRIPT=/content/train_sup2.py" --env "ARGS_ENV=SUP_ARGS" 2>&1 | Select-Object -Last 2
Write-Output "ROUND11_DONE"
