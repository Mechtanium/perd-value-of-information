"""Turn CSV tables into the JSON that PERD's file manager takes.

    python tools/to_json.py POS_sites.csv NEG_sites.csv sites.json
    python tools/to_json.py POS_sites.csv NEG_sites.csv sites.json --columns heat_flow,amplitude_ratio
    python tools/to_json.py labelled_sites.csv                     # writes labelled_sites.json

With two tables, the first holds the positive sites and the second the negative sites, in the form of the original Value of Information App. The result is one list of records with the field label (positive or negative), the field distance from the columns PosSite_Distance and NegSite_Distance if they exist, and the columns that both tables share, or those named with --columns. With one table, its rows become records as they are, so it needs a label column of its own. Numbers become JSON numbers, and empty cells and the missing value code -9999 become null. The script needs Python alone.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

DISTANCE = {"positive": "PosSite_Distance", "negative": "NegSite_Distance"}


def value_of(cell: str | None) -> float | int | str | None:
    """A cell of a CSV table as a JSON value."""
    text = (cell or "").strip()
    if not text or text.lower() in ("nan", "null", "none"):
        return None
    try:
        number = float(text)
    except ValueError:
        return text
    if not math.isfinite(number) or number <= -9999:
        return None
    return int(number) if number.is_integer() and "." not in text and "e" not in text.lower() else number


def rows_of(path: Path) -> tuple[list[str], list[dict]]:
    """The column names and the rows of a CSV file. The separator may be a comma, a semicolon or a tab."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = text.splitlines()
    first = next((line for line in lines if line.strip()), "")
    reader = csv.DictReader(lines, delimiter=max(",;\t", key=first.count), skipinitialspace=True)
    if not reader.fieldnames:
        raise SystemExit(f"{path}: the table is empty.")
    names = [str(n).strip().strip("'\"") or f"column_{i}" for i, n in enumerate(reader.fieldnames)]
    rows = [{name: value_of(row.get(key)) for name, key in zip(names, reader.fieldnames)} for row in reader]
    return names, rows


def json_text(records: list) -> str:
    """Records as a JSON list with one record per line, which the file manager reads piece by piece."""
    return "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in records) + "\n]\n"


def labelled(positive: Path, negative: Path, columns: list[str] | None) -> list[dict]:
    """One list of labelled records from a positive and a negative table."""
    pos_names, pos_rows = rows_of(positive)
    neg_names, neg_rows = rows_of(negative)
    shared = [n for n in pos_names if n in neg_names and n not in DISTANCE.values()]
    if columns:
        missing = [c for c in columns if c not in shared]
        if missing:
            raise SystemExit(f"Both tables need the columns {', '.join(missing)}. They share {', '.join(shared[:40])}.")
        shared = columns
    records = []
    for label, rows in (("positive", pos_rows), ("negative", neg_rows)):
        for row in rows:
            record = {"label": label}
            if DISTANCE[label] in row:
                record["distance"] = row[DISTANCE[label]]
            record.update({name: row.get(name) for name in shared})
            records.append(record)
    return records


def main(arguments: list[str]) -> None:
    columns = None
    if "--columns" in arguments:
        at = arguments.index("--columns")
        if at + 1 >= len(arguments):
            raise SystemExit("--columns needs a list of names, separated by commas.")
        columns = [c.strip() for c in arguments[at + 1].split(",") if c.strip()]
        arguments = arguments[:at] + arguments[at + 2:]
    if len(arguments) == 3:
        positive, negative, target = map(Path, arguments)
        records = labelled(positive, negative, columns)
        sources = [positive.resolve(), negative.resolve()]
    elif 1 <= len(arguments) <= 2:
        source = Path(arguments[0])
        target = Path(arguments[1]) if len(arguments) > 1 else source.with_suffix(".json")
        names, records = rows_of(source)
        if columns:
            records = [{name: r.get(name) for name in columns} for r in records]
        sources = [source.resolve()]
    else:
        raise SystemExit(__doc__)
    if target.resolve() in sources:
        raise SystemExit("The result needs another name than the sources.")
    target.write_text(json_text(records), encoding="utf-8")
    print(f"{target}: {len(records):,} records with the fields {', '.join(records[0]) if records else 'none'}")


if __name__ == "__main__":
    main(sys.argv[1:])
