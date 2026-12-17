"""SQLite storage schema and parsing helpers."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/kalshi.db")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS series (
    ticker TEXT PRIMARY KEY,
    title TEXT,
    category TEXT,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS markets (
    ticker TEXT PRIMARY KEY,
    series_ticker TEXT NOT NULL,
    event_ticker TEXT NOT NULL,
    result TEXT,
    status TEXT,
    open_time TEXT,
    close_time TEXT,
    occurrence_datetime TEXT,
    settlement_ts TEXT,
    yes_sub_title TEXT,
    rules_primary TEXT,
    rules_secondary TEXT,
    yes_bid REAL,
    yes_ask REAL,
    yes_bid_size REAL,
    yes_ask_size REAL,
    volume REAL,
    is_historical INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_markets_event ON markets(event_ticker);
CREATE INDEX IF NOT EXISTS idx_markets_result ON markets(result);

CREATE TABLE IF NOT EXISTS candles (
    ticker TEXT NOT NULL,
    end_period_ts INTEGER NOT NULL,
    yes_bid REAL,
    yes_ask REAL,
    price REAL,
    volume REAL,
    open_interest REAL,
    PRIMARY KEY (ticker, end_period_ts)
);

CREATE INDEX IF NOT EXISTS idx_candles_ticker_ts ON candles(ticker, end_period_ts);

CREATE TABLE IF NOT EXISTS candle_progress (
    ticker TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    candle_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    captured_at INTEGER NOT NULL,
    ticker TEXT NOT NULL,
    event_ticker TEXT,
    status TEXT,
    yes_bid REAL,
    yes_ask REAL,
    yes_bid_size REAL,
    yes_ask_size REAL,
    volume REAL
);

CREATE INDEX IF NOT EXISTS idx_snapshots_ticker_ts ON snapshots(ticker, captured_at);
"""


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and ensure schema tables exist."""
    path = Path(db_path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def to_float(value: Any) -> float | None:
    """Parse a string/numeric value into float, returning None for null/empty/NaN."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        value = stripped
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def parse_ts(value: Any) -> int | None:
    """Parse an ISO-8601 timestamp or numeric unix timestamp into integer unix seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(float(text))
        except ValueError:
            pass
        iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso_text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    return None
