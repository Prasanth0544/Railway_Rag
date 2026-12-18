"""Optional schedule evidence for /ask/smart. Only fixed SQL templates run."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

PAIR = """
SELECT DISTINCT ON (a.train_no) a.train_no, a.station, a.seq, a.departure,
       b.station, b.seq, b.arrival, a.variant
FROM railway_stops a JOIN railway_stops b
  ON a.train_no = b.train_no AND a.variant = b.variant AND a.seq < b.seq
WHERE a.station = %s AND b.station = %s
ORDER BY a.train_no, a.variant, a.seq, b.seq LIMIT 21
"""
SCHEDULE = """
SELECT train_no, station, seq, arrival, departure, variant
FROM railway_stops WHERE train_no = %s AND variant = 1 ORDER BY seq LIMIT 501
"""


@lru_cache(maxsize=1)
def station_index():
    data = json.loads((Path(__file__).resolve().parents[1] / "data" /
                       "station_codes.json").read_text(encoding="utf-8"))
    names = {}
    for code, info in data.items():
        name = info.get("name", "").lower().strip()
        for key in (name, name.removesuffix(" junction"), *info.get("aka", [])):
            if key:
                names.setdefault(key.lower().strip(), set()).add(code)
    return set(data), names


def resolve(label):
    codes, names = station_index()
    label = label.strip()
    if label.upper() in codes:
        return label.upper()
    matches = names.get(label.lower(), set())
    return next(iter(matches)) if len(matches) == 1 else None


def plan(question, info):
    category = info["intent_category"]
    if info["intent"] != "STATIC" or info.get("is_pnr"):
        return None
    if category == "BETWEEN_STATIONS" and not info.get("train_no"):
        match = re.search(r"\b(?:from|between)\s+(.+?)\s+(?:to|and)\s+(.+?)\s*[?.!]*$",
                          question.strip(), re.I)
        if match:
            start, end = map(resolve, match.groups())
            if start and end and start != end:
                return PAIR, (start, end)
    number = info.get("train_no")
    if category == "SCHEDULE_QUERY" and number and re.fullmatch(r"[0-9]{4,5}", number):
        return SCHEDULE, (number.zfill(5),)
    return None


def validate_rows(query, rows):
    sql, args = query
    if not rows:
        return []
    if sql == PAIR:
        if any((a, b) != args or i >= j for _, a, i, _, b, j, _, _ in rows):
            return []
        return [dict(train_no=n, origin=a, departure=dep, destination=b, arrival=arr,
                     variant=v) for n, a, _, dep, b, _, arr, v in rows[:20]]
    if len(rows) > 500 or len(rows) < 2 or any(
        n != args[0] or seq != idx or v != 1
        for idx, (n, _, seq, _, _, v) in enumerate(rows, 1)
    ):
        return []
    return [dict(train_no=args[0], variant=1, stops=[
        dict(code=code, arrival=arr, departure=dep) for _, code, _, arr, dep, _ in rows
    ])]


def lookup(question, info):
    dsn = os.getenv("RAILWAY_DATABASE_URL")
    if not dsn:
        return [], ""
    try:
        query = plan(question, info)
        if not query:
            return [], ""
        import psycopg
    except (OSError, ValueError, ImportError):
        return [], "Timetable configuration unavailable. Checking indexed documents."
    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '3000ms'")
            rows = conn.execute(*query).fetchall()
        result = validate_rows(query, rows)
        if result:
            return result, "Showing the first 20 matches." if len(rows) == 21 and query[0] == PAIR else ""
        return [], "No verified SQL match. Checking indexed documents."
    except psycopg.Error:
        return [], "Timetable database unavailable. Checking indexed documents."


def valid_live(payload, field, expected):
    return (isinstance(payload, dict) and payload.get("success") is True
            and str(payload.get(field, "")).strip() == str(expected).strip()
            and bool(expected))


def valid_docs(docs, train_no):
    return [doc for doc in docs if doc.page_content.strip() and (
        not train_no or not doc.metadata.get("train_no")
        or str(doc.metadata["train_no"]).zfill(5) == str(train_no).zfill(5)
    )]
