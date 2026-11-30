# Round 3 (D46/D47) on the GPU session after round 2 finishes:
#  fingerprint probe, S0b (no-identity supervised transformer) x3, S5 v2 arms x3 seeds.
param([string]$Session = "gpu", [string]$Scratch, [string]$WaitFile)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if ($WaitFile) { while (-not (Select-String -Path $WaitFile -Pattern "ROUND2_DONE" -Quiet)) { Start-Sleep -Seconds 60 } }
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'mlp_probe.py', 'train_sup.py', 'train_sup2.py', 'fingerprint_probe.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
# stage the round-1 base checkpoint for the fingerprint comparison
$t = "ema_s0_lam1.0_m0.996"; $local = Join-Path $Scratch "$t.pt"
az storage blob download --account-name kalshiobfdfaed53 --container-name tape --subscription 74d42228-3789-4849-86d5-104dd54632cd --auth-mode login --name "nfl-research/ckpt/$t.pt" --file $local --no-progress -o none 2>$null
colab upload -s $Session $local "/content/work/results/jepa/$t.pt" | Out-Null
colab upload -s $Session "results\jepa\$t.json" "/content/work/results/jepa/$t.json" | Out-Null
Remove-Item -LiteralPath $local -Force
colab restart-kernel -s $Session 2>&1 | Out-Null
# ---- smoke runs, 1 epoch / 300 games (abort if any does not complete)
$smokes = @(@("train_sup.py", "--seed 0 --no_players --no_teams --smoke", "SUP smoke_"),
            @("train_sup2.py", "--seed 0 --multitask --flip --smoke", "V2 smoke_"),
            @("train_sup2.py", "--seed 0 --multitask --flip --init_jepa ema_s0_noplay_noteam_lam1.0_m0.996 --smoke", "V2 smoke_"),
            @("train_sup2.py", "--seed 0 --multitask --flip --no_vegas --smoke", "V2 smoke_"))
foreach ($sm in $smokes) {
  colab restart-kernel -s $Session 2>&1 | Out-Null
  $o = colab exec -s $Session -f ("scripts\" + $sm[0]) --timeout 0 @E --env ("SUP_ARGS=" + $sm[1]) 2>&1 | Out-String
  if ($o -notmatch [regex]::Escape($sm[2])) { Write-Output "ABORT: smoke failed for $($sm[0]) $($sm[1])"; Write-Output $o.Substring([Math]::Max(0, $o.Length - 2500)); exit 1 }
  Write-Output ("smoke ok: " + $sm[1])
}
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "=== FINGERPRINT"
colab exec -s $Session -f scripts\fingerprint_probe.py --timeout 0 @E --env "CKPTS=ema_s0_lam1.0_m0.996,ema_s0_noplay_noteam_lam1.0_m0.996,sigreg_s0_noplay_noteam_lam1.0,ema_s0_from2013_lam1.0_m0.996" 2>&1 | Select-String "FINGERPRINT|Error"
foreach ($s in 0, 1, 2) {
  Write-Output "=== S0b seed $s"
  colab restart-kernel -s $Session 2>&1 | Out-Null
  colab exec -s $Session -f scripts\train_sup.py --timeout 0 @E --env "SUP_ARGS=--seed $s --no_players --no_teams" 2>&1 | Select-String "SUP |Error"
}
$arms = @("--multitask --flip", "--multitask --flip --init_jepa ema_s0_noplay_noteam_lam1.0_m0.996", "--multitask --flip --no_vegas")
foreach ($a in $arms) {
  foreach ($s in 0, 1, 2) {
    Write-Output "=== S5 [$a] seed $s"
    colab restart-kernel -s $Session 2>&1 | Out-Null
    colab exec -s $Session -f scripts\train_sup2.py --timeout 0 @E --env "SUP_ARGS=--seed $s $a" 2>&1 | Select-String "V2 |init from|Error"
  }
}
Write-Output "ROUND3_DONE"
