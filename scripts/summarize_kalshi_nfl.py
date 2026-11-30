"""Summary statistics for the filtered Kalshi NFL tape (tape/nfl/), run on the
Azure filter VM after filter_kalshi_nfl.py. Writes small JSON/CSV summaries to
tape/nfl/_summary/ (and prints them), so nothing large leaves Azure.

Per category, per series, and per moneyline game it reports: first/last
timestamp, hours with data, number of markets, message counts by type, trades,
contracts traded, notional ($), and bid/ask spread stats from ticker messages.
"""

import csv
import gzip
import io
import json

try:
    import orjson
    _loads = orjson.loads
except ImportError:
    _loads = json.loads
import re
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from azure.identity import DefaultAzureCredential
from azure.storage.blob import ContainerClient

ACCOUNT_URL = "https://kalshiobfdfaed53.blob.core.windows.net"
ROOT = "nfl/"


def cc():
    return ContainerClient(ACCOUNT_URL, "tape", credential=DefaultAzureCredential())


def new_acc():
    return {"first_ms": None, "last_ms": None, "hours": set(), "markets": set(),
            "msg_types": defaultdict(int), "trades": 0, "contracts": 0.0,
            "notional": 0.0, "spreads": []}


def upd(a, ts, hour, ticker, mtype, inner):
    if ts:
        a["first_ms"] = ts if a["first_ms"] is None else min(a["first_ms"], ts)
        a["last_ms"] = ts if a["last_ms"] is None else max(a["last_ms"], ts)
    a["hours"].add(hour)
    a["markets"].add(ticker)
    a["msg_types"][mtype] += 1
    if mtype == "trade":
        n = float(inner.get("count_fp") or inner.get("count") or 0)
        p = float(inner.get("yes_price_dollars") or 0)
        a["trades"] += 1
        a["contracts"] += n
        a["notional"] += n * (p if inner.get("taker_side") == "yes" else 1 - p)
    elif mtype == "ticker":
        b, k = inner.get("yes_bid_dollars"), inner.get("yes_ask_dollars")
        if b and k and len(a["spreads"]) < 2000:  # per-blob sample; keeps IPC small
            a["spreads"].append(float(k) - float(b))


def process_blob(name):
    m = re.search(r"nfl/(\w+)/category=([^/]+)/dt=([^/]+)/hh=([^/]+)/", name)
    stream, cat, dt, hh = m.groups()
    hour = f"{dt}T{hh}"
    by_series, by_game = defaultdict(new_acc), defaultdict(new_acc)
    # stream-decompress: busy Sunday hours are multi-GB uncompressed; whole-file
    # decompression with 8 workers OOM-killed the VM twice (D28 follow-up)
    raw = io.BytesIO(cc().download_blob(name).readall())
    for line in gzip.GzipFile(fileobj=raw):
        rec = _loads(line)
        msg = rec.get("msg") or {}
        inner = msg.get("msg") or {}
        t = inner.get("market_ticker")
        if not t:
            continue
        ts = inner.get("ts_ms") or (rec.get("recv_ns", 0) // 1_000_000)
        series = t.split("-")[0]
        upd(by_series[(stream, cat, series)], ts, hour, t, msg.get("type"), inner)
        if series == "KXNFLGAME":
            upd(by_game[(stream, t.rsplit("-", 1)[0])], ts, hour, t, msg.get("type"), inner)
    return by_series, by_game


def merge(dst, src):
    for k, a in src.items():
        d = dst[k]
        for f in ("first_ms",):
            if a[f] is not None:
                d[f] = a[f] if d[f] is None else min(d[f], a[f])
        if a["last_ms"] is not None:
            d["last_ms"] = a["last_ms"] if d["last_ms"] is None else max(d["last_ms"], a["last_ms"])
        d["hours"] |= a["hours"]
        d["markets"] |= a["markets"]
        for t, n in a["msg_types"].items():
            d["msg_types"][t] += n
        d["trades"] += a["trades"]
        d["contracts"] += a["contracts"]
        d["notional"] += a["notional"]
        if len(d["spreads"]) < 200000:
            d["spreads"].extend(a["spreads"][:2000])


def finalize(a):
    import datetime as _dt
    iso = lambda ms: _dt.datetime.utcfromtimestamp(ms / 1000).isoformat() + "Z" if ms else None
    sp = a["spreads"]
    return {"first": iso(a["first_ms"]), "last": iso(a["last_ms"]),
            "hours_with_data": len(a["hours"]),
            "dates": sorted({h[:10] for h in a["hours"]}),
            "n_markets": len(a["markets"]), "msg_types": dict(a["msg_types"]),
            "trades": a["trades"], "contracts": round(a["contracts"], 2),
            "notional_usd": round(a["notional"], 2),
            "spread_median": statistics.median(sp) if sp else None,
            "spread_mean": round(statistics.fmean(sp), 4) if sp else None}


def main():
    c = cc()
    names = [b.name for b in c.list_blobs(name_starts_with=ROOT)
             if "/category=" in b.name and b.name.endswith(".jsonl.gz")]
    sizes = defaultdict(int)
    for b in c.list_blobs(name_starts_with=ROOT):
        m = re.search(r"nfl/(\w+)/category=([^/]+)/", b.name)
        if m:
            sizes[m.groups()] += b.size
    print(f"{len(names)} blobs")
    series, games = defaultdict(new_acc), defaultdict(new_acc)
    with ProcessPoolExecutor(6) as ex:
        futs = [ex.submit(process_blob, n) for n in names]
        for i, f in enumerate(as_completed(futs)):
            s, g = f.result()
            merge(series, s)
            merge(games, g)
            if i % 200 == 0:
                print(f"{i}/{len(names)}", flush=True)

    out_series = [{"stream": k[0], "category": k[1], "series": k[2], **finalize(a)}
                  for k, a in sorted(series.items())]
    cats = defaultdict(new_acc)
    for k, a in series.items():
        merge(cats, {(k[0], k[1]): a})
    out_cats = [{"stream": k[0], "category": k[1],
                 "compressed_bytes": sizes.get(k, 0), **finalize(a)}
                for k, a in sorted(cats.items())]
    out_games = [{"stream": k[0], "event": k[1], **finalize(a)} for k, a in sorted(games.items())]

    summary = {"categories": out_cats, "series": out_series, "moneyline_games": out_games}
    c.upload_blob(ROOT + "_summary/summary.json", json.dumps(summary, indent=1).encode(),
                  overwrite=True)
    for name, rows in (("categories", out_cats), ("series", out_series), ("games", out_games)):
        buf = io.StringIO()
        flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
                for r in rows]
        if flat:
            w = csv.DictWriter(buf, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)
        c.upload_blob(ROOT + f"_summary/{name}.csv", buf.getvalue().encode(), overwrite=True)
    print("SUMMARY DONE")


if __name__ == "__main__":
    main()
