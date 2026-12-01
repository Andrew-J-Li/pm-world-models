# Wait for the D81-D83 chain, then run the D87 chain on the same GPU VM.
param([string]$Scratch)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
while (-not ((Get-Content .runlogs\ps.log -Raw -ErrorAction SilentlyContinue) -match "PS_CHAIN_DONE|NO_GPU|GPU_LOST|FETCH_INCOMPLETE|TOKENS_FAILED")) { Start-Sleep 60 }
& .\scripts\colab_era.ps1 -Scratch $Scratch
