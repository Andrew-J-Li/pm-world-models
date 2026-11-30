"""D68: in-game injury state parsed from play descriptions (causal).

nflverse play-by-play has no injury columns; injuries are free text in `desc`, in formats that
change over the years (examples found in the data):
    2006+   "CAR-55-D.Morgan was injured during the play. His return is Questionable."
    2016    "No. 77 - Cordy Glenn (BUF) injured."
    2002-04 "GB #88 (Franks) injured on play" / "Arizona #28 Duane Starks injured on the play."
    1999    "CAR-B.Alexander was injured during the play."
    returns "** Injury Update: LAC-99-J.Caldwell has returned to the game."
A player is OUT from the play after the injury until whichever comes first:
  * a logged return;
  * his reappearance in a later play's text ("99-J.Caldwell" as carrier, target, tackler ...).
    This is skipped when the injury line said he will not return.
The state attached to a play uses only events from strictly earlier plays, the same causal
convention as the previous-play outcome in the token.

Positions: nflverse weekly rosters joined on (season, team, jersey), falling back to
(season, team, abbreviated name); otherwise the position is unknown (counted in the total only).

QB change does not depend on injury text: has this team's passer on its latest dropback
differed from its first passer of the game? This covers injuries, benchings and blowout
substitutions.
"""

import re

import numpy as np
import polars as pl

PLAYER = r"(?P<team>[A-Z]{2,3})-(?P<num>\d{1,2})-(?P<name>[A-Z][A-Za-z.'\-]*(?: [A-Z][A-Za-z.'\-]+)?)"
RET = re.compile(r"Injury Update: " + PLAYER + r" has returned to the game")
CITY = {"ARIZONA": "ARI", "CARDINALS": "ARI", "ATLANTA": "ATL", "FALCONS": "ATL", "BALTIMORE": "BAL", "RAVENS": "BAL",
        "BUFFALO": "BUF", "BILLS": "BUF", "CAROLINA": "CAR", "PANTHERS": "CAR", "CHICAGO": "CHI", "BEARS": "CHI",
        "CINCINNATI": "CIN", "BENGALS": "CIN", "CLEVELAND": "CLE", "BROWNS": "CLE", "DALLAS": "DAL", "COWBOYS": "DAL",
        "DENVER": "DEN", "BRONCOS": "DEN", "DETROIT": "DET", "LIONS": "DET", "GREEN BAY": "GB", "PACKERS": "GB",
        "HOUSTON": "HOU", "TEXANS": "HOU", "INDIANAPOLIS": "IND", "COLTS": "IND", "JACKSONVILLE": "JAX", "JAGUARS": "JAX",
        "KANSAS CITY": "KC", "CHIEFS": "KC", "MIAMI": "MIA", "DOLPHINS": "MIA", "MINNESOTA": "MIN", "VIKINGS": "MIN",
        "NEW ENGLAND": "NE", "PATRIOTS": "NE", "NEW ORLEANS": "NO", "SAINTS": "NO", "GIANTS": "NYG", "JETS": "NYJ",
        "OAKLAND": "OAK", "PHILADELPHIA": "PHI", "EAGLES": "PHI", "PITTSBURGH": "PIT", "STEELERS": "PIT",
        "SAN DIEGO": "SD", "SAN FRANCISCO": "SF", "49ERS": "SF", "SEATTLE": "SEA", "SEAHAWKS": "SEA",
        "ST. LOUIS": "STL", "TAMPA BAY": "TB", "BUCCANEERS": "TB", "TENNESSEE": "TEN", "TITANS": "TEN",
        "WASHINGTON": "WAS", "REDSKINS": "WAS", "COMMANDERS": "WAS", "JAC": "JAX"}
_CITY_RE = "|".join(sorted((re.escape(k.title()) for k in CITY), key=len, reverse=True))
INJ_PATTERNS = [
    re.compile(PLAYER + r" was injured"),
    re.compile(r"(?P<team>[A-Z]{2,3})-(?P<name>[A-Z][A-Za-z.'\-]+) was injured"),
    re.compile(r"No\. (?P<num>\d{1,2}) -? ?(?P<name>[A-Z][\w.' \-]+?) \((?P<team>[A-Z]{2,3})\) injured"),
    re.compile(r"(?P<team>\b[A-Z]{2,3}\b|" + _CITY_RE + r") #? ?(?P<num>\d{1,2})\b[^.]{0,40}?injured"),
]
STATUS = [("out", re.compile(r"(?i)will not return|ruled out|is out for the (game|remainder)|return is out")),
          ("doubtful", re.compile(r"(?i)return is doubtful")),
          ("questionable", re.compile(r"(?i)return is questionable|questionable to return")),
          ("probable", re.compile(r"(?i)return is probable"))]
GROUPS = {"QB": "qb", "RB": "skill", "FB": "skill", "WR": "skill", "TE": "skill",
          "T": "ol", "G": "ol", "C": "ol", "OT": "ol", "OG": "ol", "OL": "ol",
          "DE": "dl", "DT": "dl", "NT": "dl", "DL": "dl", "LB": "lb", "ILB": "lb", "OLB": "lb", "MLB": "lb",
          "CB": "db", "S": "db", "FS": "db", "SS": "db", "DB": "db"}
GROUP_NAMES = ["qb", "skill", "ol", "dl", "lb", "db"]
FEATURES = [f"d_inj_{g}" for g in GROUP_NAMES] + ["d_inj_total", "d_qb_changed"]


def _team(t):
    if not t:
        return None
    return CITY.get(t.upper(), t.upper() if len(t) <= 3 else None)


def parse_events(desc):
    """-> (injured [(team, num|None, name|None)], returned [(team, num, name)])."""
    if not desc or "njur" not in desc.lower():
        return [], []
    inj, seen = [], set()
    for pat in INJ_PATTERNS:
        for m in pat.finditer(desc):
            if "pre-game" in desc[max(0, m.start() - 40):m.end() + 40].lower():
                continue
            g = m.groupdict()
            tm = _team(g.get("team"))
            num = int(g["num"]) if g.get("num") else None
            name = (g.get("name") or "").strip() or None
            if tm and (num is not None or name) and (tm, num, name) not in seen and (tm, num) not in {(a, b) for a, b, _ in seen if b is not None}:
                seen.add((tm, num, name))
                inj.append((tm, num, name))
    ret = [(m["team"], int(m["num"]), m["name"]) for m in RET.finditer(desc)]
    return inj, ret


def parse_status(desc):
    for lab, pat in STATUS:
        if desc and pat.search(desc):
            return lab
    return None


def injury_mentions(desc):
    """In-game injury sentences (the parse-rate denominator): excludes updates and pre-game notes."""
    if not desc:
        return 0
    return sum(1 for m in re.finditer(r"(?i)[^.]*injur[^.]*", desc)
               if not re.search(r"(?i)injury update|pre-game|re-aggr|returned", m.group(0)))


def _mentioned(desc, num, name):
    if desc is None or num is None or not name or " " in name:
        return False  # reappearance needs the "NN-I.Name" form used in play text
    return re.search(rf"(?<![\d\-]){num}-{re.escape(name)}\b", desc) is not None


def game_states(rows, home, away, pos_of):
    """rows: dicts in play order (play_id, desc, posteam, passer_player_id).
    -> per-row features describing the state BEFORE that play, and an event log."""
    out_now = {}            # (team, num, name, status) -> group
    first_passer, last_passer = {}, {}
    feats, log = [], []
    for r in rows:
        cnt = {home: dict.fromkeys(GROUP_NAMES + ["total"], 0), away: dict.fromkeys(GROUP_NAMES + ["total"], 0)}
        for (tm, _, _, _), g in out_now.items():
            if tm in cnt:
                cnt[tm]["total"] += 1
                if g in cnt[tm]:
                    cnt[tm][g] += 1
        f = {f"d_inj_{g}": cnt[home][g] - cnt[away][g] for g in GROUP_NAMES}
        f["d_inj_total"] = cnt[home]["total"] - cnt[away]["total"]
        qc = {t: int(t in first_passer and last_passer[t] != first_passer[t]) for t in (home, away)}
        f["d_qb_changed"] = qc[home] - qc[away]
        feats.append(f)
        # ---- this play's events affect later plays only
        d = r["desc"]
        inj, ret = parse_events(d)
        injk = {(a, b) for a, b, _ in inj}
        for k in list(out_now):
            if (k[0], k[1]) not in injk and k[3] != "out" and _mentioned(d, k[1], k[2]):
                log.append(("reappeared", r["play_id"], k[:3]))
                del out_now[k]
        for p in ret:
            for k in [k for k in out_now if k[0] == p[0] and (k[1] == p[1] or (k[1] is None and k[2] and k[2] in p[2]))]:
                del out_now[k]
                log.append(("returned", r["play_id"], p))
        stt = parse_status(d) if inj else None
        for p in inj:
            out_now[p + (stt,)] = GROUPS.get(pos_of(p), "unknown")
            log.append(("injured", r["play_id"], p, pos_of(p), stt))
        pp, pt = r.get("passer_player_id"), r.get("posteam")
        if pp and pt:
            first_passer.setdefault(pt, pp)
            last_passer[pt] = pp
    return feats, log


def build(pbp, rosters=None):
    """pbp: all rows of one or more seasons; rosters: nflverse weekly rosters or None.
    -> (per-play features DataFrame, diagnostics dict, event log)."""
    pos_map, name_map = {}, {}
    if rosters is not None and rosters.height:
        r = rosters.filter(pl.col("position").is_not_null())
        for s, w, t, j, p, fn in r.select("season", "week", "team", "jersey_number", "position", "full_name").iter_rows():
            if j is not None and re.fullmatch(r"\d{1,2}", str(j)):  # skips jerseys like "69B"
                pos_map.setdefault((s, w, t, int(j)), p)
                pos_map.setdefault((s, None, t, int(j)), p)
            if fn and len(fn.split()) >= 2:
                parts = fn.split()
                name_map.setdefault((s, t, f"{parts[0][0]}.{parts[-1]}"), p)
                name_map.setdefault((s, t, parts[-1]), p)
    p = pbp.sort(["game_id", "play_id"])
    out, logs = [], []
    for (gid,), g in p.group_by(["game_id"], maintain_order=True):
        season, week = int(g["season"][0]), int(g["week"][0])
        home, away = g["home_team"][0], g["away_team"][0]

        def pos_of(k, season=season, week=week):
            tm, num, name = k
            hit = (pos_map.get((season, week, tm, num)) or pos_map.get((season, None, tm, num))) if num is not None else None
            if not hit and name:
                hit = name_map.get((season, tm, name)) or name_map.get((season, tm, name.split()[-1].split(".")[-1]))
            return hit
        rows = g.select("play_id", "desc", "posteam", "passer_player_id").to_dicts()
        feats, log = game_states(rows, home, away, pos_of)
        for rr, f in zip(rows, feats):
            out.append({"game_id": gid, "play_id": rr["play_id"], **f})
        logs += [(gid,) + e for e in log]
    df = pl.DataFrame(out)
    inj = [e for e in logs if e[1] == "injured"]
    mentions = sum(injury_mentions(d) for d in p["desc"].to_list())
    diag = {"games": p["game_id"].n_unique(), "injury_mentions": mentions, "injuries": len(inj),
            "parse_rate": round(len(inj) / mentions, 3) if mentions else None,
            "logged_returns": sum(e[1] == "returned" for e in logs),
            "reappearances": sum(e[1] == "reappeared" for e in logs),
            "position_known": round(float(np.mean([e[4] is not None for e in inj])), 3) if inj else None,
            "with_status": round(float(np.mean([e[5] is not None for e in inj])), 3) if inj else None,
            "status_out": sum(e[5] == "out" for e in inj),
            "qb_injuries": sum(e[4] == "QB" for e in inj)}
    return df, diag, logs
