"""Run python -m scripts.import_timetable data/train_route_decoded.csv."""
import csv
import json
import os
import re
import sys
from collections import Counter

DDL = """
CREATE TABLE IF NOT EXISTS railway_stops (
    train_no text NOT NULL, variant integer NOT NULL, seq integer NOT NULL,
    station text NOT NULL, arrival text, departure text,
    PRIMARY KEY (train_no, variant, seq)
)
"""
INDEX = """CREATE INDEX IF NOT EXISTS railway_station_lookup
           ON railway_stops (station, train_no, variant, seq)"""


def clock(value):
    if value in (None, "", "First", "Last"):
        return None
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        raise ValueError("Invalid timetable time")
    return value


def records(source):
    variants = Counter()
    for row in csv.DictReader(source):
        number = row["train_number"].strip()
        if not re.fullmatch(r"[0-9]{1,5}", number) or int(number) == 0:
            raise ValueError("Invalid train number")
        number = number.zfill(5)
        variants[number] += 1
        stops = [s for s in json.loads(row["stops"]) if s.get("is_stopping", True)]
        if not 2 <= len(stops) <= 500:
            raise ValueError(f"Invalid stop count for {number}")
        for seq, stop in enumerate(stops, 1):
            code = stop["station_code"].strip().upper()
            if not re.fullmatch(r"[A-Z0-9]{1,10}|GID:-?\d+", code):
                raise ValueError(f"Invalid station code for {number}")
            yield (number, variants[number], seq, code,
                   clock(stop.get("arrival")), clock(stop.get("departure")))


def main(path):
    import psycopg
    with open(path, encoding="utf-8-sig", newline="") as source, psycopg.connect(
        os.environ["RAILWAY_DATABASE_URL"]
    ) as conn:
        conn.execute(DDL)
        conn.execute(INDEX)
        conn.execute("LOCK TABLE railway_stops IN SHARE ROW EXCLUSIVE MODE")
        conn.execute("DELETE FROM railway_stops")
        count = 0
        with conn.cursor().copy("COPY railway_stops (train_no,variant,seq,station,arrival,departure) FROM STDIN") as copy:
            for item in records(source):
                copy.write_row(item)
                count += 1
        if not count:
            raise ValueError("Empty import, rolling back")
    print(f"Imported {count} stops")


if __name__ == "__main__":
    main(sys.argv[1])
