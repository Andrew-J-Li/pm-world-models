# Round 4 (D50): interpretability after round 3 on the same GPU session.
param([string]$Session = "gpu", [string]$Scratch, [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND3_DONE|ABORT" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($t in @("rand_init_s0")) {
  $local = Join-Path $Scratch "$t.pt"
  az storage blob download --account-name kalshiobfdfaed53 --container-name tape --subscription 74d42228-3789-4849-86d5-104dd54632cd --auth-mode login --name "nfl-research/ckpt/$t.pt" --file $local --no-progress -o none 2>$null
  colab upload -s $Session $local "/content/work/results/jepa/$t.pt" | Out-Null
  colab upload -s $Session "results\jepa\$t.json" "/content/work/results/jepa/$t.json" | Out-Null
  Remove-Item -LiteralPath $local -Force
}
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "=== INTERPRET"
colab exec -s $Session -f scripts\interpret.py --timeout 0 @E --env "CKPTS=ema_s0_lam1.0_m0.996,ema_s0_noplay_noteam_lam1.0_m0.996,rand_init_s0" 2>&1 | Select-String "INTERP|Error|Traceback"
colab download -s $Session /content/work/results/eval/interpret.json results\eval\interpret.json
Write-Output "ROUND4_DONE"
