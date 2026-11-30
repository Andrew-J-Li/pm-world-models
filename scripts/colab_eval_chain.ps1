# Final evaluation chain on the GPU session (blocking execs keep the VM alive).
# 1) WP test evaluation, ONCE, for frozen checkpoints (D29): all seeds of the
#    selected configs + the random-init control, on identical test plays.
# 2) Counterfactual validation + Lynch case study on the action-conditioned models.
param([string]$Session = "gpu")
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'eval_wp.py', 'counterfactual.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
$env_common = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
$groups = @(
  "rand_init_s0,none_s0_lam1.0,none_s1_lam1.0,none_s2_lam1.0",
  "ema_s0_lam1.0_m0.996,ema_s1_lam1.0_m0.996,ema_s2_lam1.0_m0.996",
  "sigreg_s0_lam1.0,sigreg_s1_lam1.0,sigreg_s2_lam1.0",
  "vicreg_s0_lam0.1,vicreg_s1_lam0.1,vicreg_s2_lam0.1"
)
foreach ($g in $groups) {
  Write-Output "=== TEST $g"
  colab restart-kernel -s $Session 2>&1 | Out-Null
  colab exec -s $Session -f scripts\eval_wp.py --timeout 0 @env_common --env "SPLIT=test" --env "CKPTS=$g" 2>&1 | Select-String -NotMatch "EVAL_JSON|^\{" | Select-Object -Last 6
}
foreach ($c in 'ema_s0_act_lam1.0_m0.996', 'sigreg_s0_act_lam1.0') {
  Write-Output "=== CF $c"
  colab restart-kernel -s $Session 2>&1 | Out-Null
  colab exec -s $Session -f scripts\counterfactual.py --timeout 0 @env_common --env "CKPT=$c" --env "MODE=lynch" 2>&1 | Select-Object -Last 60
}
Write-Output "CHAIN_DONE"
