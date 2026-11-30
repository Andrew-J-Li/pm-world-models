# Create (or reuse) a Colab GPU session, build data on its local disk, and run a sweep
# in BLOCKING mode so Colab doesn't reclaim the VM as idle.
#   powershell -File scripts/colab_gpu_sweep.ps1 -Session gpu -Sweep "--reg none --seed 0;..." -Par 3
param([string]$Session = "gpu", [string]$Sweep, [int]$Par = 3, [string]$Gpu = "T4")
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$have = (colab sessions 2>&1 | Out-String) -match "\[$Session\]"
if (-not $have) {
    Write-Output "creating session $Session ($Gpu)"
    colab new -s $Session --gpu $Gpu 2>&1 | Select-Object -Last 1
}
$mk = Join-Path $env:TEMP "nflwm_mk.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data','/content/work/results/jepa')]; print('dirs ok', os.path.exists('/content/work/data/seq/vocab.json'))" | Out-File -Encoding ascii $mk
$o = colab exec -s $Session -f $mk 2>&1 | Out-String
Write-Output $o
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
foreach ($f in 'train_jepa.py', 'sweep.py', 'sweep_status.py', 'eval_wp.py') { colab upload -s $Session "scripts\$f" "/content/$f" | Out-Null }
if ($o -notmatch "dirs ok True") {
    Write-Output "building data on VM"
    colab exec -s $Session -f scripts\fetch_nflverse.py --timeout 900 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-Object -Last 1
    colab exec -s $Session -f scripts\build_seq.py --timeout 1800 --env "NFLVERSE_DIR=/content/work/data/nflverse" --env "SEQ_DIR=/content/work/data/seq" 2>&1 | Select-Object -Last 1
}
Write-Output "starting blocking sweep"
colab exec -s $Session -f scripts\sweep.py --timeout 0 --env "NFLWM_ROOT=/content/work" --env "SEQ_DIR=/content/work/data/seq" --env "NFLVERSE_DIR=/content/work/data/nflverse" --env "SWEEP=$Sweep" --env "PAR=$Par" --env "BLOCK=1" 2>&1
