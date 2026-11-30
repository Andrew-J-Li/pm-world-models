# S3 / S3b on a CPU Colab session: fetch nflverse, upload the compact quote file,
# run scripts/kalshi_backtest.py (blocking), download the JSON report.
param([string]$Session = "cpu", [string]$Quotes, [string]$Scratch)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if (-not ((colab sessions 2>&1 | Out-String) -match "\[$Session\]")) { colab new -s $Session 2>&1 | Select-Object -Last 1 }
$mk = Join-Path $Scratch "mkc.py"
"import os; [os.makedirs(p, exist_ok=True) for p in ('/content/nflwm','/content/work/data','/content/work/results/eval')]; print('ok')" | Out-File -Encoding ascii $mk
colab exec -s $Session -f $mk
foreach ($f in Get-ChildItem nflwm\*.py) { colab upload -s $Session $f.FullName "/content/nflwm/$($f.Name)" | Out-Null }
colab upload -s $Session scripts\mlp_probe.py /content/mlp_probe.py | Out-Null
colab upload -s $Session $Quotes /content/kalshi_ml_quotes.parquet
colab exec -s $Session -f scripts\fetch_nflverse.py --timeout 900 --env "NFLVERSE_OUT=/content/work/data/nflverse" 2>&1 | Select-Object -Last 1
colab restart-kernel -s $Session 2>&1 | Out-Null
colab exec -s $Session -f scripts\kalshi_fundamentals.py --timeout 0 --env "NFLVERSE_DIR=/content/work/data/nflverse" --env "QUOTES=/content/kalshi_ml_quotes.parquet" 2>&1 | Select-String "CLOCK|IMPULSE|CALIB|COST|FUND_DONE|Error|Traceback"
colab download -s $Session /content/work/results/eval/kalshi_fundamentals.json results\eval\kalshi_fundamentals.json
colab restart-kernel -s $Session 2>&1 | Out-Null
colab exec -s $Session -f scripts\kalshi_backtest.py --timeout 0 --env "NFLVERSE_DIR=/content/work/data/nflverse" --env "QUOTES=/content/kalshi_ml_quotes.parquet" --env "OUT=/content/work/results/eval/kalshi_backtest.json" 2>&1 | Select-String "S3B_WP_TEST|val\(2025\)|mapped|tune_w|test_w|BACKTEST|KALSHI_DONE|Error|Traceback"
colab download -s $Session /content/work/results/eval/kalshi_backtest.json results\eval\kalshi_backtest.json
Write-Output "KALSHI_CHAIN_DONE"
