# Fresh GPU VM after a reclaim: code + nflverse + vocab, then copy the EXACT token/state files from
# the cpu session (they are what every xstate/subfeature file was built against).
param([string]$Session = "gpu", [string]$Scratch, [string]$XTagList = "_qbg", [string]$SubFiles = "")
$XTags = $XTagList.Split(",")  # comma-separated (an array param does not survive powershell -File)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if (-not ((colab sessions 2>&1 | Out-String) -match "\[$Session\]")) {
  foreach ($try in 1..4) { colab new -s $Session --gpu T4 2>&1 | Out-Null; if ((colab sessions 2>&1 | Out-String) -match "\[$Session\]") { break } }
}
$mk = Join-Path $Scratch "mk.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data/seq','/content/work/data/subfeat','/content/work/results/jepa','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s $Session -f $mk 2>&1 | Out-Null
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
colab exec -s $Session -f scripts\fetch_nflverse.py --timeout 0 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-Object -Last 1
colab restart-kernel -s $Session 2>&1 | Out-Null
colab exec -s $Session -f scripts\make_vocab.py --env "NFLVERSE_DIR=/content/work/data/nflverse" --env "SEQ_DIR=/content/work/data/seq" 2>&1 | Select-String "VOCAB"
$files = (1999..2026 | ForEach-Object { "seq_$_.npz" })
foreach ($t in $XTags) { $files += "xstate$($t)_meta.json"; $files += (1999..2026 | ForEach-Object { "xstate$($t)_$_.npz" }) }
$n = 0
foreach ($x in $files) {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/seq/$x" $l | Out-Null
  if (Test-Path $l) { colab upload -s $Session $l "/content/work/data/seq/$x" | Out-Null; $n++ }
  Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
}
foreach ($x in ($SubFiles.Split(",") | Where-Object { $_ })) {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/subfeat/$x" $l | Out-Null
  if (Test-Path $l) { colab upload -s $Session $l "/content/work/data/subfeat/$x" | Out-Null; $n++ }
  Remove-Item -LiteralPath $l -Force -ErrorAction SilentlyContinue
}
Write-Output "staged $n of $($files.Count) files"
Write-Output "BOOTSTRAP_DONE"
