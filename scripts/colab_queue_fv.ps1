# Wait for the D79 counterfactual chain to finish, then run the D80 flip/Vegas chain on the same GPU VM.
param([string]$Scratch)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
while (-not ((Get-Content .runlogs\cf.log -Raw -ErrorAction SilentlyContinue) -match "CF_CHAIN_DONE|NO_GPU|GPU_LOST|FETCH_INCOMPLETE|TOKENS_FAILED")) { Start-Sleep 60 }
& .\scripts\colab_flip_vegas.ps1 -Scratch $Scratch
