"""Estimate earnings call start times from hourly mid-price jumps."""

from __future__ import annotations

import sqlite3
from typing import Iterable

import numpy as np
import pandas as pd

from kcm.db import parse_ts

HOUR_SECONDS = 3600
LOOKBACK_HOURS = 96


def estimate_event_call_time(
    close_times: Iterable[object],
    event_candles: pd.DataFrame,
) -> tuple[int, int] | None:
    """Estimate (est_start, upper) in unix seconds for a single event.

    `upper` is the earliest market close_time in the event. Within the 96 hours
    before `upper`, find the hour with the largest sum over the event's
    contracts of |change in mid| (after carrying sparse quotes forward).
    `est_start = min(start of that hour, upper - 1h)`.

    Returns None when no quote moved: guessing from `upper` could place the call
    after it really happened and leak the outcome into earlier prices.
    """
    parsed_closes = [ts for ct in close_times if (ts := parse_ts(ct)) is not None]
    if not parsed_closes:
        return None

    upper = min(parsed_closes)
    window_start = upper - LOOKBACK_HOURS * HOUR_SECONDS
    fallback_start = upper - HOUR_SECONDS

    if event_candles.empty:
        return None

    bounded = event_candles[event_candles["end_period_ts"] <= upper]
    if bounded.empty:
        return None

    hourly_totals: dict[int, float] = {}

    for _, group in bounded.groupby("ticker", sort=False):
        ordered = (
            group.sort_values("end_period_ts")
            .drop_duplicates(subset=["end_period_ts"], keep="last")
        )
        bids = pd.to_numeric(ordered["yes_bid"], errors="coerce").ffill()
        asks = pd.to_numeric(ordered["yes_ask"], errors="coerce").ffill()
        mids = 0.5 * (bids + asks)
        abs_dmid = mids.diff().abs().fillna(0.0)
        end_ts = ordered["end_period_ts"].to_numpy(dtype=np.int64)
        deltas = abs_dmid.to_numpy(dtype=np.float64)

        for ts, delta in zip(end_ts, deltas):
            hour_start = int(ts) - HOUR_SECONDS
            if hour_start >= window_start and ts <= upper:
                hourly_totals[int(ts)] = hourly_totals.get(int(ts), 0.0) + float(delta)

    if not hourly_totals:
        return None

    # Sort chronologically so ties pick the earliest hour (conservative against look-ahead).
    sorted_hours = sorted(hourly_totals.items(), key=lambda kv: kv[0])
    best_end_ts, best_delta = max(sorted_hours, key=lambda kv: kv[1])
    if best_delta <= 0.0:
        return None

    est_start = min(best_end_ts - HOUR_SECONDS, fallback_start)
    return int(est_start), int(upper)


def estimate_all_call_times(
    markets_df: pd.DataFrame,
    candles_df: pd.DataFrame,
) -> pd.DataFrame:
    """Estimate (est_start, upper) for every event in `markets_df`."""
    columns = ["event", "est_start", "upper"]
    if markets_df.empty:
        return pd.DataFrame(columns=columns)

    candles_by_ticker: dict[str, pd.DataFrame] = {}
    if not candles_df.empty:
        for ticker, grp in candles_df.groupby("ticker", sort=False):
            candles_by_ticker[str(ticker)] = grp

    rows: list[dict[str, object]] = []
    for event_ticker, mgrp in markets_df.groupby("event_ticker", sort=True):
        tickers = [str(t) for t in mgrp["ticker"].tolist()]
        ev_frames = [candles_by_ticker[t] for t in tickers if t in candles_by_ticker]
        ev_candles = pd.concat(ev_frames, ignore_index=True) if ev_frames else pd.DataFrame(
            columns=["ticker", "end_period_ts", "yes_bid", "yes_ask"]
        )
        res = estimate_event_call_time(mgrp["close_time"].tolist(), ev_candles)
        if res is None:
            continue
        est_start, upper = res
        rows.append({"event": str(event_ticker), "est_start": est_start, "upper": upper})

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def estimate_call_times_from_db(conn: sqlite3.Connection) -> pd.DataFrame:
    """Load settled yes/no markets and candles from SQLite and estimate event call times."""
    markets_df = pd.read_sql_query(
        """
        SELECT ticker, event_ticker, result, close_time
        FROM markets
        WHERE lower(coalesce(result, '')) IN ('yes', 'no')
          AND close_time IS NOT NULL
        """,
        conn,
    )
    candles_df = pd.read_sql_query(
        """
        SELECT c.ticker, c.end_period_ts, c.yes_bid, c.yes_ask
        FROM candles c
        INNER JOIN markets m ON m.ticker = c.ticker
        WHERE lower(coalesce(m.result, '')) IN ('yes', 'no')
        """,
        conn,
    )
    return estimate_all_call_times(markets_df, candles_df)
