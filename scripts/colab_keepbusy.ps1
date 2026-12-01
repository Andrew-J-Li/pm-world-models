# Keep a Colab session's kernel busy (idle VMs get reclaimed) until a pattern appears in a log file.
param([string]$Session, [string]$Scratch, [string]$WatchLog, [string]$Pattern)
$z = Join-Path $Scratch "busy_$Session.py"
"import time; time.sleep(240); print('tick')" | Out-File -Encoding ascii $z
while (-not (Select-String -Path $WatchLog -Pattern $Pattern -Quiet)) { colab exec -s $Session -f $z 2>&1 | Out-Null }
Write-Output "KEEPBUSY_DONE"
