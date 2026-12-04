"""Persist measured data without hiding failed cases."""

import csv
import json


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(output, columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
