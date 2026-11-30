"""Filter NFL markets out of the Kalshi "football" tape and write them, split by
market category, to tape/nfl/ in the same storage account.

The source folders (tape/{raw,trades}/regime=football/dt=*/hh=*/) actually hold
every sport. This keeps only messages whose market ticker belongs to an NFL
series, preserves each kept line byte-for-byte, and merges each hour into one
gzip file per category:

    tape/nfl/{stream}/category={cat}/dt={date}/hh={hour}/part-00000.jsonl.gz
    tape/nfl/_manifest/{stream}/dt={date}/hh={hour}.json

stream is "orderbook" (from raw/) or "trades" (from trades/). The run is
resumable: an hour whose manifest already exists is skipped.

Auth: DefaultAzureCredential (managed identity on the filter VM).
"""

import argparse
import gzip
import io
import json

try:
    import orjson
    _loads = orjson.loads
except ImportError:  # fall back to stdlib
    _loads = json.loads
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from azure.identity import DefaultAzureCredential
from azure.storage.blob import ContainerClient

ACCOUNT_URL = "https://kalshiobfdfaed53.blob.core.windows.net"
CONTAINER = "tape"
STREAMS = {"orderbook": "raw/regime=football/", "trades": "trades/regime=football/"}
OUT_ROOT = "nfl/"

# Ordered (regex on series ticker, category). First match wins.
CATEGORY_RULES = [
    (r"^KXNFLGAME$", "moneyline"),
    (r"^KXNFL(\dQ|\dH)$", "period_winner"),
    (r"^KXNFL1HFT$", "period_winner"),
    (r"^KXNFL(\dQ|\dH)?SPREAD$|^KXNFLWINMARGIN$", "spread"),
    (r"^KXNFL(\dQ|\dH)?(TEAM)?TOTAL$|^KXNFL1HTEAMTOTAL$|^KXNFLTOTALTD$", "total"),
    (r"^KXNFL(\dQ)?E?Q?BTTS$|^KXNFLBOTH$", "game_other"),
    (r"^KXNFLTEAM(TD|SACK|YDS|FIRSTTD)$|^KXNFLFIRSTTDTEAM$|^KXNFLFG$", "team_prop"),
    (r"^KXNFL(RECYDS|RSHYDS|REC|RRYDS|PASSTDS|PASSYDS|PASSATT|PASSCOMP|PASSINT|"
     r"RSHATT|TD|FIRSTTD|LONGREC|LONGRSH|FFPTS|MOSTRECYDS|MOSTRSHYDS)$", "player_prop"),
    (r"^KXLEADERNFL|^KXNFLSEASON|^KXNFL[DO]ROTY$|^KXNFL[OD]POTY$|^KXNFLCPOTY$|"
     r"^KXNFLMVP$|^KXNFLFFLEADERTOP$|^KXNFLFFWEEKTOP$", "player_future"),
    (r"^KXNFLWINS$|^KXNFL[AN]FC|^KXNFLDIVISIONORDER$|^KXNFLRACE$|^KXNFLPLAYOFF|"
     r"^KXSB|^KXNFLSB", "team_future"),
    (r"^KXNFLDRAFT|^KXNEXTTEAMNFL$", "offseason"),
]
CATEGORY_RULES = [(re.compile(p), c) for p, c in CATEGORY_RULES]


def series_of(ticker):
    return ticker.split("-", 1)[0]


def is_nfl_series(series):
    return "NFL" in series or series.startswith("KXSB")


def categorize(series):
    for rx, cat in CATEGORY_RULES:
        if rx.search(series):
            return cat
    return "other"


def ticker_of(rec):
    msg = rec.get("msg")
    if isinstance(msg, dict):
        inner = msg.get("msg")
        if isinstance(inner, dict):
            return inner.get("market_ticker")
    return None


def container():
    return ContainerClient(ACCOUNT_URL, CONTAINER, credential=DefaultAzureCredential())


def list_hours(cc, prefix):
    hours = []
    for d in cc.walk_blobs(name_starts_with=prefix, delimiter="/"):
        if not d.name.endswith("/"):
            continue
        for h in cc.walk_blobs(name_starts_with=d.name, delimiter="/"):
            if h.name.endswith("/"):
                hours.append(h.name)
    return hours


def process_hour(stream, hour_prefix, threads):
    cc = container()
    m = re.search(r"dt=([^/]+)/hh=([^/]+)/", hour_prefix)
    dt, hh = m.group(1), m.group(2)
    manifest_name = f"{OUT_ROOT}_manifest/{stream}/dt={dt}/hh={hh}.json"
    if cc.get_blob_client(manifest_name).exists():
        return manifest_name, "skipped"

    names = [b.name for b in cc.list_blobs(name_starts_with=hour_prefix)]
    bufs = {}  # category -> gzip writer over BytesIO
    stats = Counter()
    series_counts = Counter()
    game_tickers = set()
    unknown = Counter()

    def fetch(name):
        return name, cc.download_blob(name, max_concurrency=1).readall()

    def writer(cat):
        if cat not in bufs:
            raw = io.BytesIO()
            bufs[cat] = (raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6))
        return bufs[cat][1]

    with ThreadPoolExecutor(threads) as pool:
        for fut in as_completed([pool.submit(fetch, n) for n in names]):
            name, data = fut.result()
            stats["in_files"] += 1
            stats["in_bytes"] += len(data)
            try:
                lines = gzip.decompress(data).splitlines()
            except Exception as e:  # corrupt/truncated file
                logging.warning("bad gzip %s: %s", name, e)
                stats["bad_files"] += 1
                continue
            for line in lines:
                stats["in_lines"] += 1
                if b"NFL" not in line and b"KXSB" not in line:
                    continue
                rec = _loads(line)
                t = ticker_of(rec)
                if t:
                    s = series_of(t)
                    if not is_nfl_series(s):
                        continue
                    cat = categorize(s)
                    if cat == "other":
                        unknown[s] += 1
                    series_counts[s] += 1
                    if s == "KXNFLGAME":
                        game_tickers.add(t)
                    writer(cat).write(line + b"\n")
                    stats["out_lines"] += 1
                elif "market_tickers" in rec:
                    # subscription/control event: keep only its NFL tickers
                    keep = [x for x in rec["market_tickers"] if is_nfl_series(series_of(x))]
                    if keep:
                        rec["market_tickers"] = keep
                        writer("_control").write(json.dumps(rec).encode() + b"\n")
                        stats["control_lines"] += 1

    out = {}
    for cat, (raw, gz) in bufs.items():
        gz.close()
        body = raw.getvalue()
        name = f"{OUT_ROOT}{stream}/category={cat}/dt={dt}/hh={hh}/part-00000.jsonl.gz"
        cc.upload_blob(name, body, overwrite=True)
        out[cat] = len(body)
        stats["out_bytes"] += len(body)

    manifest = {
        "stream": stream, "dt": dt, "hh": hh, "source_prefix": hour_prefix,
        "stats": dict(stats), "out_bytes_by_category": out,
        "series_counts": dict(series_counts), "unknown_series": dict(unknown),
        "game_tickers": sorted(game_tickers), "finished_at": time.time(),
    }
    cc.upload_blob(manifest_name, json.dumps(manifest).encode(), overwrite=True)
    return manifest_name, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only process N hours (testing)")
    ap.add_argument("--streams", default="trades,orderbook")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    logging.getLogger("azure").setLevel(logging.WARNING)
    cc = container()
    jobs = []
    for stream in args.streams.split(","):
        hours = list_hours(cc, STREAMS[stream])
        logging.info("%s: %d hours", stream, len(hours))
        jobs += [(stream, h) for h in hours]
    if args.limit:
        jobs = jobs[: args.limit]
    done = 0
    t0 = time.time()
    with ProcessPoolExecutor(args.procs) as ex:
        futs = {ex.submit(process_hour, s, h, args.threads): (s, h) for s, h in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                name, st = f.result()
                logging.info("[%d/%d %.0fs] %s %s", done, len(jobs), time.time() - t0, name,
                             st if isinstance(st, str) else
                             f"in={st['in_bytes']/1e6:.0f}MB out={st['out_bytes']/1e6:.1f}MB")
            except Exception as e:
                logging.error("FAILED %s: %r", futs[f], e)
    logging.info("ALL DONE in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
