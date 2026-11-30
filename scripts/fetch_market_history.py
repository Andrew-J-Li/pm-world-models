"""D63: fetch public market price histories for NFL games (2025 season, 2026 to date).

Kalshi: /historical/markets/{ticker}/candlesticks and /series/.../candlesticks are
public; for each KXNFLGAME market (both team sides) we pull 1-minute bars over the game
window [close_time - 5h, close_time]. Polymarket: for each nflverse game, event slug
nfl-{away}-{home}-{date} (date in ET, +/- 1 day), moneyline market, prices-history at
1-minute fidelity over [kickoff - 1h, kickoff + 5h].

Public market-data endpoints only; no account data. Output: two parquet files.
    python scripts/fetch_market_history.py <out_dir>
"""

import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

KB = "https://api.elections.kalshi.com/trade-api/v2"
UA = {"User-Agent": "nfl-research-script"}


def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1.5 * (i + 1))
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def iso(ts):
    return int(dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp())


def kalshi(out_dir):
    markets = []
    for ep in ("historical/markets", "markets"):
        cur = ""
        for _ in range(200):
            d = get(f"{KB}/{ep}?series_ticker=KXNFLGAME&limit=1000" + (f"&cursor={cur}" if cur else "")) or {}
            ms = d.get("markets", [])
            markets += [(m, ep) for m in ms]
            cur = d.get("cursor")
            if not cur or not ms:
                break
    rows, n_ok = [], 0
    seen = set()
    for m, ep in markets:
        t = m["ticker"]
        if t in seen or re.match(r"KXNFLGAME-\d\d(AUG|JUL)", t):  # preseason excluded
            continue
        seen.add(t)
        close = iso(m["close_time"])
        q = f"start_ts={close - 5 * 3600}&end_ts={close}&period_interval=1"
        path = (f"{KB}/historical/markets/{t}/candlesticks?{q}" if ep.startswith("historical")
                else f"{KB}/series/KXNFLGAME/markets/{t}/candlesticks?{q}")
        d = get(path) or {}
        for c in d.get("candlesticks", []):
            b, a = c.get("yes_bid") or {}, c.get("yes_ask") or {}
            pr = c.get("price") or {}
            # historical endpoint uses close/volume; live-market endpoint uses close_dollars/volume_fp
            rows.append((t, c["end_period_ts"], b.get("close", b.get("close_dollars")), a.get("close", a.get("close_dollars")),
                         pr.get("close", pr.get("close_dollars")), c.get("volume", c.get("volume_fp")), m.get("result")))
        n_ok += bool(d.get("candlesticks"))
        time.sleep(0.12)
    df = pd.DataFrame(rows, columns=["ticker", "end_ts", "yes_bid_close", "yes_ask_close", "price_close", "volume", "result"])
    for c in ("yes_bid_close", "yes_ask_close", "price_close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.to_parquet(os.path.join(out_dir, "kalshi_candles_1m.parquet"), index=False)
    print("KALSHI markets", len(seen), "with candles", n_ok, "rows", len(df), flush=True)


def polymarket(out_dir):
    g = pd.read_csv("https://github.com/nflverse/nfldata/raw/master/data/games.csv")
    g = g[(g.season.isin([2025, 2026])) & (g.game_type != "PRE") & g.home_score.notna()]
    rows, found = [], 0
    for r in g.itertuples():
        kick = pd.Timestamp(f"{r.gameday} {r.gametime}", tz="America/New_York").tz_convert("UTC")
        ev = None
        for dd in (0, 1, -1):
            day = (pd.Timestamp(r.gameday) + pd.Timedelta(days=dd)).strftime("%Y-%m-%d")
            for slug in (f"nfl-{r.away_team.lower()}-{r.home_team.lower()}-{day}",):
                d = get(f"https://gamma-api.polymarket.com/events?slug={slug}")
                if d:
                    ev = d[0]
                    break
            if ev:
                break
        if not ev:
            continue
        mls = [m for m in ev.get("markets", []) if m.get("sportsMarketType") == "moneyline"]
        if not mls:
            continue
        m = mls[0]
        outs, toks = json.loads(m["outcomes"]), json.loads(m["clobTokenIds"])
        k = int(kick.timestamp())
        found += 1
        for name, tok in zip(outs, toks):
            h = get(f"https://clob.polymarket.com/prices-history?market={tok}&startTs={k - 3600}&endTs={k + 5 * 3600}&fidelity=1") or {}
            for p in h.get("history", []):
                rows.append((r.game_id, ev["slug"], name, p["t"], p["p"]))
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["game_id", "slug", "outcome", "ts", "price"])
    df.to_parquet(os.path.join(out_dir, "polymarket_prices_1m.parquet"), index=False)
    print("POLY games", len(g), "found", found, "rows", len(df), flush=True)


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    which = sys.argv[2] if len(sys.argv) > 2 else "both"
    if which in ("both", "kalshi"):
        kalshi(out)
    if which in ("both", "polymarket"):
        polymarket(out)
    print("FETCH_DONE")
