# Wait for the D80 flip/Vegas chain, then run the D81/D82 chain on the same GPU VM.
param([string]$Scratch)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
while (-not ((Get-Content .runlogs\fv.log -Raw -ErrorAction SilentlyContinue) -match "FV_CHAIN_DONE|NO_GPU|GPU_LOST|FETCH_INCOMPLETE|TOKENS_FAILED")) { Start-Sleep 60 }
& .\scripts\colab_players_sub.ps1 -Scratch $Scratch
