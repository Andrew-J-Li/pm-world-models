"""D95 test 1 data: public Kalshi market lists and hourly candles for NFL markets other than the game winner.

Public market-data endpoints only (no account). Step 1 lists every settled market of a series with its volume and
result; step 2 pulls hourly bid/ask candles over the last 8 hours before close for markets with volume >= MIN_VOL.

    python scripts/fetch_thin_markets.py <out_dir> list
    python scripts/fetch_thin_markets.py <out_dir> candles
"""
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

KB = "https://api.elections.kalshi.com/trade-api/v2"
UA = {"User-Agent": "nfl-research-script"}
SERIES = ["KXNFLSPREAD", "KXNFLTOTAL", "KXNFL1H", "KXNFL1HSPREAD", "KXNFLTD", "KXNFLRSHYDS", "KXNFLRECYDS", "KXNFLPASSYDS", "KXNFLTEAMTOTAL"]
MIN_VOL = 2000
OUT, MODE = sys.argv[1], sys.argv[2]


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2.0 * (i + 1))
        except Exception:
            time.sleep(2.0 * (i + 1))
    return None


iso = lambda ts: int(dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp())
num = lambda m, *ks: next((float(m[k]) for k in ks if m.get(k) not in (None, "")), None)

if MODE == "list":
    rows = []
    for s in SERIES:
        for ep in ("historical/markets", "markets"):
            cur, n = "", 0
            for _ in range(400):
                d = get(f"{KB}/{ep}?series_ticker={s}&limit=1000" + (f"&cursor={cur}" if cur else "")) or {}
                ms = d.get("markets", [])
                for m in ms:
                    rows.append({"series": s, "ep": ep, "ticker": m["ticker"], "event": m.get("event_ticker"), "close_time": m.get("close_time"),
                                 "result": m.get("result"), "volume": num(m, "volume", "volume_fp"), "title": (m.get("title") or "")[:80]})
                n += len(ms)
                cur = d.get("cursor")
                if not cur or not ms:
                    break
                time.sleep(0.15)
            print(s, ep, n, flush=True)
    df = pd.DataFrame(rows).drop_duplicates("ticker")
    df.to_parquet(os.path.join(OUT, "thin_markets.parquet"), index=False)
    df = df[df.result.isin(["yes", "no"])]
    print(df.groupby("series").agg(markets=("ticker", "size"), events=("event", "nunique"), vol_sum=("volume", "sum"), vol_median=("volume", "median"),
                                   liquid=("volume", lambda v: int((v >= MIN_VOL).sum()))).to_string())
else:
    df = pd.read_parquet(os.path.join(OUT, "thin_markets.parquet"))
    df = df[df.result.isin(["yes", "no"]) & (df.volume >= MIN_VOL)]
    # ~60,000 liquid markets exist; sample a fixed number per game (seeded) from the four largest series
    PER_EVENT = {"KXNFLSPREAD": 5, "KXNFLTOTAL": 5, "KXNFLTD": 12, "KXNFL1H": 99}
    df = pd.concat([x.sample(min(len(x), PER_EVENT[s_]), random_state=0) for (s_, _), x in df[df.series.isin(list(PER_EVENT))].groupby(["series", "event"])])
    print("sampled", df.groupby("series").size().to_dict(), flush=True)
    rows, done = [], 0
    for m in df.itertuples():
        close = iso(m.close_time)
        q = f"start_ts={close - 8 * 3600}&end_ts={close}&period_interval=60"
        path = (f"{KB}/historical/markets/{m.ticker}/candlesticks?{q}" if m.ep.startswith("historical") else f"{KB}/series/{m.series}/markets/{m.ticker}/candlesticks?{q}")
        d = get(path) or {}
        for c in d.get("candlesticks", []):
            b, a = c.get("yes_bid") or {}, c.get("yes_ask") or {}
            rows.append((m.series, m.event, m.ticker, c["end_period_ts"], close, b.get("close", b.get("close_dollars")), a.get("close", a.get("close_dollars")),
                         c.get("volume", c.get("volume_fp")), m.result))
        done += 1
        if done % 500 == 0:
            print("candles", done, "/", len(df), "rows", len(rows), flush=True)
            pd.DataFrame(rows, columns=["series", "event", "ticker", "end_ts", "close_ts", "bid", "ask", "volume", "result"]).to_parquet(os.path.join(OUT, "thin_candles_1h.parquet"), index=False)
        time.sleep(0.1)
    out = pd.DataFrame(rows, columns=["series", "event", "ticker", "end_ts", "close_ts", "bid", "ask", "volume", "result"])
    for c in ("bid", "ask", "volume"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out.to_parquet(os.path.join(OUT, "thin_candles_1h.parquet"), index=False)
    print("THIN_DONE markets", done, "rows", len(out), flush=True)
