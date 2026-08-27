"""Shared helpers for missions: locate data + load CSVs as list-of-dicts/pandas."""
from __future__ import annotations
import csv
import os
import sys

# The report carries Vietnamese analysis, and a default Windows console is cp1252.
# Ask stdout/stderr for UTF-8 and fall back to replacement characters rather than
# letting a print() crash a mission run.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)  # make `finops` importable when run as a script


def load_csv(name: str) -> list[dict]:
    with open(os.path.join(DATA, name), newline="") as f:
        return list(csv.DictReader(f))


def num(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def catalog_by_type() -> dict:
    return {r["gpu_type"]: r for r in load_csv("price_catalog.csv")}
