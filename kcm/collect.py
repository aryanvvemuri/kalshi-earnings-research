"""CLI and data collection routines for Kalshi earnings-mention markets."""

from __future__ import annotations

import argparse
import sqlite3
import time
from typing import Any

from kcm.api import KalshiClient
from kcm.db import DEFAULT_DB_PATH, connect, parse_ts, to_float

FOURTEEN_DAYS_SECONDS = 14 * 86400
OPEN_STATUSES = {"open", "active"}


def _upsert_series(conn: sqlite3.Connection, series_list: list[dict[str, Any]], now_ts: int) -> None:
    rows = [
        (
            s["ticker"],
            s.get("title"),
            s.get("category"),
            now_ts,
        )
        for s in series_list
        if s.get("ticker")
    ]
    conn.executemany(
        """
        INSERT INTO series (ticker, title, category, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            title = excluded.title,
            category = excluded.category,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def _upsert_markets(
    conn: sqlite3.Connection,
    series_ticker: str,
    markets: list[dict[str, Any]],
    now_ts: int,
) -> None:
    rows = []
    for m in markets:
        ticker = m.get("ticker")
        if not ticker:
            continue
        rows.append(
            (
                ticker,
                m.get("series_ticker") or series_ticker,
                m.get("event_ticker") or "",
                (m.get("result") or "").lower(),
                (m.get("status") or "").lower(),
                m.get("open_time"),
                m.get("close_time"),
                m.get("occurrence_datetime"),
                m.get("settlement_ts"),
                m.get("yes_sub_title"),
                m.get("rules_primary"),
                m.get("rules_secondary"),
                to_float(m.get("yes_bid_dollars")),
                to_float(m.get("yes_ask_dollars")),
                to_float(m.get("yes_bid_size_fp")),
                to_float(m.get("yes_ask_size_fp")),
                to_float(m.get("volume_fp")),
                1 if m.get("_is_historical") else 0,
                now_ts,
            )
        )

    conn.executemany(
        """
        INSERT INTO markets (
            ticker, series_ticker, event_ticker, result, status,
            open_time, close_time, occurrence_datetime, settlement_ts,
            yes_sub_title, rules_primary, rules_secondary,
            yes_bid, yes_ask, yes_bid_size, yes_ask_size, volume,
            is_historical, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            series_ticker = excluded.series_ticker,
            event_ticker = excluded.event_ticker,
            result = excluded.result,
            status = excluded.status,
            open_time = excluded.open_time,
            close_time = excluded.close_time,
            occurrence_datetime = excluded.occurrence_datetime,
            settlement_ts = excluded.settlement_ts,
            yes_sub_title = excluded.yes_sub_title,
            rules_primary = excluded.rules_primary,
            rules_secondary = excluded.rules_secondary,
            yes_bid = excluded.yes_bid,
            yes_ask = excluded.yes_ask,
            yes_bid_size = excluded.yes_bid_size,
            yes_ask_size = excluded.yes_ask_size,
            volume = excluded.volume,
            is_historical = excluded.is_historical,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def collect_markets(client: KalshiClient, conn: sqlite3.Connection) -> dict[str, int]:
    """Fetch all KXEARNINGSMENTION series and upsert every recent and archived market."""
    now_ts = int(time.time())
    series_list = client.get_earnings_series()
    _upsert_series(conn, series_list, now_ts)
    conn.commit()

    total_markets = 0
    for s in series_list:
        series_ticker = s["ticker"]
        markets = client.get_markets_for_series(series_ticker)
        _upsert_markets(conn, series_ticker, markets, now_ts)
        conn.commit()
        total_markets += len(markets)

    return {"series": len(series_list), "markets": total_markets}


def collect_candles(client: KalshiClient, conn: sqlite3.Connection) -> dict[str, int]:
    """Fetch 14-day hourly candles for settled yes/no markets, resumable per ticker."""
    pending = conn.execute(
        """
        SELECT m.ticker, m.series_ticker, m.close_time, m.is_historical
        FROM markets m
        LEFT JOIN candle_progress p ON p.ticker = m.ticker
        WHERE p.ticker IS NULL
          AND lower(coalesce(m.result, '')) IN ('yes', 'no')
          AND m.close_time IS NOT NULL
        ORDER BY m.ticker
        """
    ).fetchall()

    processed = 0
    candles_written = 0
    for row in pending:
        end_ts = parse_ts(row["close_time"])
        if end_ts is None:
            continue
        start_ts = end_ts - FOURTEEN_DAYS_SECONDS
        ticker = row["ticker"]
        candles = client.get_candlesticks(
            series_ticker=row["series_ticker"],
            market_ticker=ticker,
            start_ts=start_ts,
            end_ts=end_ts,
            is_historical=bool(row["is_historical"]),
        )

        candle_rows = [
            (
                ticker,
                c["end_period_ts"],
                c["yes_bid"],
                c["yes_ask"],
                c["price"],
                c["volume"],
                c["open_interest"],
            )
            for c in candles
        ]
        conn.executemany(
            """
            INSERT INTO candles (
                ticker, end_period_ts, yes_bid, yes_ask, price, volume, open_interest
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker, end_period_ts) DO UPDATE SET
                yes_bid = excluded.yes_bid,
                yes_ask = excluded.yes_ask,
                price = excluded.price,
                volume = excluded.volume,
                open_interest = excluded.open_interest
            """,
            candle_rows,
        )
        conn.execute(
            """
            INSERT INTO candle_progress (ticker, fetched_at, candle_count)
            VALUES (?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                fetched_at = excluded.fetched_at,
                candle_count = excluded.candle_count
            """,
            (ticker, int(time.time()), len(candles)),
        )
        conn.commit()
        processed += 1
        candles_written += len(candles)

    return {"markets_processed": processed, "candles_written": candles_written}


def collect_snapshot(client: KalshiClient, conn: sqlite3.Connection) -> dict[str, int]:
    """Append timestamped bid, ask, and sizes for all currently open markets."""
    captured_at = int(time.time())
    series_list = client.get_earnings_series()

    rows = []
    for s in series_list:
        markets = client.get_recent_markets_for_series(s["ticker"])
        for m in markets:
            status = str(m.get("status") or "").lower()
            if status not in OPEN_STATUSES:
                continue
            ticker = m.get("ticker")
            if not ticker:
                continue
            rows.append(
                (
                    captured_at,
                    ticker,
                    m.get("event_ticker"),
                    status,
                    to_float(m.get("yes_bid_dollars")),
                    to_float(m.get("yes_ask_dollars")),
                    to_float(m.get("yes_bid_size_fp")),
                    to_float(m.get("yes_ask_size_fp")),
                    to_float(m.get("volume_fp")),
                )
            )

    conn.executemany(
        """
        INSERT INTO snapshots (
            captured_at, ticker, event_ticker, status,
            yes_bid, yes_ask, yes_bid_size, yes_ask_size, volume
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return {"snapshots_appended": len(rows), "captured_at": captured_at}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m kcm.collect markets|candles|snapshot`."""
    parser = argparse.ArgumentParser(description="Collect Kalshi earnings-mention market data.")
    parser.add_argument("command", choices=["markets", "candles", "snapshot"])
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite database.")
    args = parser.parse_args(argv)

    client = KalshiClient()
    conn = connect(args.db)
    try:
        if args.command == "markets":
            stats = collect_markets(client, conn)
        elif args.command == "candles":
            stats = collect_candles(client, conn)
        else:
            stats = collect_snapshot(client, conn)
    finally:
        conn.close()

    print(f"{args.command}: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
