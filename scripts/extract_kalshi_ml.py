"""Extract a compact Kalshi NFL moneyline quote series (S3, D39) from tape/nfl/.

Streams one hourly file at a time through a scratch folder (deleted immediately), keeps
only `ticker` messages for KXNFLGAME games dated inside the capture window, and
downsamples to the last quote per (ticker, second). Output: one parquet (~tens of MB),
uploaded to tape/nfl-research/derived/ and kept out of the repo.

    python scripts/extract_kalshi_ml.py <scratch_dir> <out.parquet>
"""

import datetime as dt
import gzip
import os
import re
import subprocess
import sys

import orjson
import pandas as pd

ACCT, SUB = "kalshiobfdfaed53", "74d42228-3789-4849-86d5-104dd54632cd"
AZ = ["az", "storage", "blob"]
COMMON = ["--account-name", ACCT, "--container-name", "tape", "--subscription", SUB,
          "--auth-mode", "login"]
MON = {"SEP": 9, "OCT": 10, "NOV": 11}
WINDOW = (dt.date(2026, 9, 15), dt.date(2026, 10, 9))
if os.environ.get("KALSHI_FROM"):  # D96 holdout: e.g. KALSHI_FROM=2026-10-10 KALSHI_TO=2026-11-18
    WINDOW = (dt.date.fromisoformat(os.environ["KALSHI_FROM"]), dt.date.fromisoformat(os.environ["KALSHI_TO"]))


def in_window(ticker):
    m = re.match(r"KXNFLGAME-26([A-Z]{3})(\d\d)", ticker)
    if not m:
        return False
    d = dt.date(2026, MON[m.group(1)], int(m.group(2)))
    return WINDOW[0] <= d <= WINDOW[1]


def az(*args):
    return subprocess.run(AZ + list(args) + COMMON, capture_output=True, text=True, shell=True)


def main(scratch, out):
    os.makedirs(scratch, exist_ok=True)
    r = az("list", "--prefix", "nfl/orderbook/category=moneyline/", "--num-results", "*",
           "--query", "[].name", "-o", "tsv")
    names = [n for n in r.stdout.split() if n.endswith(".jsonl.gz")]
    if os.environ.get("KALSHI_FROM"):  # only hour files from the day before the first game on (in-game quotes are what we use)
        lo = (WINDOW[0] - dt.timedelta(days=1)).isoformat()
        names = [n for n in names if (re.search(r"dt=(\d{4}-\d\d-\d\d)", n) or [None, "0"])[1] >= lo]
    else:
        names = [n for n in names if "dt=2026-11" not in n]  # Nov 17-18: no in-window games
    print(len(names), "hour files", flush=True)
    rows = []
    for i, n in enumerate(sorted(names)):
        local = os.path.join(scratch, "h.jsonl.gz")
        az("download", "--name", n, "--file", local, "--no-progress", "-o", "none")
        last = {}
        with gzip.open(local, "rb") as f:
            for line in f:
                if b'"ticker"' not in line or b"KXNFLGAME" not in line:
                    continue
                rec = orjson.loads(line)
                msg = rec.get("msg") or {}
                if msg.get("type") != "ticker":
                    continue
                m = msg["msg"]
                t = m.get("market_ticker", "")
                if not in_window(t):
                    continue
                ts = int(m.get("ts_ms") or rec["recv_ns"] // 1_000_000)
                key = (t, ts // 1000)
                last[key] = (t, ts, float(m.get("yes_bid_dollars") or "nan"),
                             float(m.get("yes_ask_dollars") or "nan"),
                             float(m.get("price_dollars") or "nan"),
                             float(m.get("yes_bid_size_fp") or "nan"),
                             float(m.get("yes_ask_size_fp") or "nan"),
                             float(m.get("volume_fp") or "nan"))
        os.remove(local)
        rows.extend(last.values())
        if i % 50 == 0:
            print(i, n, len(rows), flush=True)
    df = pd.DataFrame(rows, columns=["ticker", "ts_ms", "yes_bid", "yes_ask", "last",
                                     "bid_size", "ask_size", "volume"])
    df = df.sort_values(["ticker", "ts_ms"]).drop_duplicates(["ticker", "ts_ms"])
    df.to_parquet(out, index=False)
    print("DONE", len(df), "rows", df["ticker"].nunique(), "tickers", os.path.getsize(out) / 1e6, "MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
