# Post-hoc check C1 (D35): new GPU session, rebuild data, stage checkpoints from Azure
# (via local scratch, deleted after upload), run scripts/mlp_probe.py in blocking mode.
param([string]$Session = "gpu", [string]$Scratch, [string]$TagList = "", [string]$Grid = "0")
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$tags = @("rand_init_s0", "none_s0_lam1.0", "ema_s0_lam1.0_m0.996", "ema_s1_lam1.0_m0.996", "ema_s2_lam1.0_m0.996",
          "sigreg_s0_lam1.0", "sigreg_s1_lam1.0", "sigreg_s2_lam1.0", "vicreg_s0_lam0.1", "vicreg_s1_lam0.1", "vicreg_s2_lam0.1")
if ($TagList) { $tags = $TagList -split "," }  # NB: PowerShell names are case-insensitive ($Tags == $tags)
if (-not ((colab sessions 2>&1 | Out-String) -match "\[$Session\]")) {
  foreach ($try in 1..3) {
    $o = colab new -s $Session --gpu T4 2>&1 | Out-String
    if ((colab sessions 2>&1 | Out-String) -match "\[$Session\]") { break }
    Write-Output "session attempt $try failed"
  }
}
$mk = Join-Path $Scratch "mk.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data','/content/work/results/jepa')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s $Session -f $mk
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
Write-Output "building data"
colab exec -s $Session -f scripts\fetch_nflverse.py --timeout 900 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-Object -Last 1
colab restart-kernel -s $Session 2>&1 | Out-Null
colab exec -s $Session -f scripts\build_seq.py --timeout 1800 --env "NFLVERSE_DIR=/content/work/data/nflverse" --env "SEQ_DIR=/content/work/data/seq" 2>&1 | Select-Object -Last 1
colab restart-kernel -s $Session 2>&1 | Out-Null
Write-Output "staging checkpoints"
foreach ($t in $tags) {
  $local = Join-Path $Scratch "$t.pt"
  az storage blob download --account-name kalshiobfdfaed53 --container-name tape --subscription 74d42228-3789-4849-86d5-104dd54632cd --auth-mode login --name "nfl-research/ckpt/$t.pt" --file $local --no-progress -o none 2>$null
  colab upload -s $Session $local "/content/work/results/jepa/$t.pt" | Out-Null
  colab upload -s $Session "results\jepa\$t.json" "/content/work/results/jepa/$t.json" | Out-Null
  Remove-Item -LiteralPath $local -Force
  Write-Output "staged $t"
}
Write-Output "running MLP probe"
colab exec -s $Session -f scripts\mlp_probe.py --timeout 0 --env "NFLWM_ROOT=/content/work" --env "SEQ_DIR=/content/work/data/seq" --env "NFLVERSE_DIR=/content/work/data/nflverse" --env ("CKPTS=" + ($tags -join ",")) --env "GRID=$Grid" 2>&1 | Select-String -NotMatch "UserWarning|self.tf|norm_first"
Write-Output "CHAIN_DONE"
