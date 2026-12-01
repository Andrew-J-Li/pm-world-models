# Rerun of the round-15 simple folds after the D73 submodel files failed to upload (single uploads of
# ~85 MB fail on the Colab contents API). Files go CPU VM -> here -> GPU in 15 MB chunks, are reassembled
# and size-checked on the GPU, then the 4 simple folds run and their results come back to the repo.
param([string]$Scratch)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$S = "gpu"
$E = @("--env", "NFLWM_ROOT=/content/work", "--env", "SEQ_DIR=/content/work/data/seq", "--env", "NFLVERSE_DIR=/content/work/data/nflverse")
$chunk = 15MB
foreach ($x in "sub_main.parquet", "sub_cv2020.parquet", "sub_cv2021.parquet", "sub_cv2022.parquet") {
  $l = Join-Path $Scratch $x
  colab download -s cpu "/content/work/data/subfeat/$x" $l | Out-Null
  if (-not (Test-Path $l)) { Write-Output "DOWNLOAD FAILED $x"; exit 1 }
  $bytes = [System.IO.File]::ReadAllBytes($l); $n = [Math]::Ceiling($bytes.Length / $chunk)
  for ($i = 0; $i -lt $n; $i++) {
    $part = "$l.part$i"; $len = [Math]::Min($chunk, $bytes.Length - $i * $chunk)
    $buf = New-Object byte[] $len; [Array]::Copy($bytes, $i * $chunk, $buf, 0, $len); [System.IO.File]::WriteAllBytes($part, $buf)
    $ok = $false
    foreach ($try in 1..3) { $o = colab upload -s $S $part "/content/work/data/subfeat/$x.part$i" 2>&1 | Out-String; if ($o -notmatch "failed") { $ok = $true; break } }
    Remove-Item -LiteralPath $part -Force
    if (-not $ok) { Write-Output "UPLOAD FAILED $x part $i"; exit 1 }
  }
  $asm = Join-Path $Scratch "asm.py"
  "import os,glob; d='/content/work/data/subfeat'; ps=sorted(glob.glob(d+'/$x.part*'), key=lambda p:int(p.rsplit('part',1)[1])); open(d+'/$x','wb').write(b''.join(open(p,'rb').read() for p in ps)); [os.remove(p) for p in ps]; print('ASSEMBLED', '$x', os.path.getsize(d+'/$x'))" | Out-File -Encoding ascii $asm
  $r = colab exec -s $S -f $asm 2>&1 | Out-String
  if ($r -notmatch "ASSEMBLED $x $($bytes.Length)") { Write-Output "SIZE MISMATCH $x : $r"; exit 1 }
  Write-Output "staged $x ($($bytes.Length) bytes, $n parts)"
  Remove-Item -LiteralPath $l -Force
}
foreach ($y in 2020, 2021, 2022, 2023) {
  colab restart-kernel -s $S 2>&1 | Out-Null
  Write-Output "=== SIMPLE fold $y"
  colab exec -s $S -f scripts\mlp_state.py --timeout 0 @E --env "VAL_SEASON=$y" --env "TAGS=_qbg" --env "SUB=1" --env "GRID=1" 2>&1 | Select-String "MLPSTATE|rows|not found|Error|Traceback"
  colab download -s $S "/content/work/results/eval/mlp_state_cv$y.json" "results\eval\mlp_state_sub_cv$y.json" | Out-Null
}
Write-Output "SIMPLE_RERUN_DONE"
