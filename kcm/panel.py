"""Build the horizon-indexed pre-call quote panel without look-ahead bias."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from kcm.calltime import HOUR_SECONDS, estimate_all_call_times

HORIZONS: tuple[int, ...] = (168, 96, 72, 48, 24)
PANEL_COLUMNS = ["ticker", "event", "call_time", "h", "bid", "ask", "mid", "spread", "y"]


def _empty_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": pd.Series(dtype="object"),
            "event": pd.Series(dtype="object"),
            "call_time": pd.Series(dtype="datetime64[ns, UTC]"),
            "h": pd.Series(dtype="int64"),
            "bid": pd.Series(dtype="float64"),
            "ask": pd.Series(dtype="float64"),
            "mid": pd.Series(dtype="float64"),
            "spread": pd.Series(dtype="float64"),
            "y": pd.Series(dtype="int64"),
        }
    )


def build_panel(
    markets_df: pd.DataFrame,
    candles_df: pd.DataFrame,
    call_times_df: pd.DataFrame,
    horizons: tuple[int, ...] = HORIZONS,
    extra_shift_hours: int = 0,
) -> pd.DataFrame:
    """Create one row per settled contract and horizon `h`.

    Uses the last candle with `end_period_ts <= est_start - (h + extra_shift_hours) * 3600`,
    carrying forward sparse quotes strictly from candles at or before that cutoff.
    Excludes rows with no earlier candle or outside `0 < bid < ask < 1`.
    """
    if markets_df.empty or candles_df.empty or call_times_df.empty:
        return _empty_panel()

    call_map = {
        str(row["event"]): int(row["est_start"])
        for _, row in call_times_df.iterrows()
        if pd.notna(row["est_start"])
    }
    if not call_map:
        return _empty_panel()

    # Pre-index each ticker's sorted candles and causal forward-filled quotes.
    candle_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ticker, grp in candles_df.groupby("ticker", sort=False):
        ordered = (
            grp.sort_values("end_period_ts")
            .drop_duplicates(subset=["end_period_ts"], keep="last")
        )
        ts_arr = ordered["end_period_ts"].to_numpy(dtype=np.int64)
        bid_arr = pd.to_numeric(ordered["yes_bid"], errors="coerce").ffill().to_numpy(dtype=np.float64)
        ask_arr = pd.to_numeric(ordered["yes_ask"], errors="coerce").ffill().to_numpy(dtype=np.float64)
        candle_index[str(ticker)] = (ts_arr, bid_arr, ask_arr)

    rows: list[dict[str, object]] = []
    for _, m in markets_df.iterrows():
        result = str(m.get("result") or "").lower()
        if result not in ("yes", "no"):
            continue
        event = str(m["event_ticker"])
        est_start = call_map.get(event)
        if est_start is None:
            continue
        ticker = str(m["ticker"])
        series = candle_index.get(ticker)
        if series is None:
            continue

        ts_arr, bid_arr, ask_arr = series
        call_ts = pd.to_datetime(est_start, unit="s", utc=True)
        y = 1 if result == "yes" else 0

        for h in horizons:
            cutoff_ts = est_start - (int(h) + int(extra_shift_hours)) * HOUR_SECONDS
            pos = int(np.searchsorted(ts_arr, cutoff_ts, side="right")) - 1
            if pos < 0:
                continue
            bid = float(bid_arr[pos])
            ask = float(ask_arr[pos])
            if np.isnan(bid) or np.isnan(ask):
                continue
            if not (0.0 < bid < ask < 1.0):
                continue

            rows.append(
                {
                    "ticker": ticker,
                    "event": event,
                    "call_time": call_ts,
                    "h": int(h),
                    "bid": bid,
                    "ask": ask,
                    "mid": 0.5 * (bid + ask),
                    "spread": ask - bid,
                    "y": y,
                }
            )

    if not rows:
        return _empty_panel()

    panel = pd.DataFrame(rows, columns=PANEL_COLUMNS)
    panel["call_time"] = pd.to_datetime(panel["call_time"], utc=True)
    panel["h"] = panel["h"].astype("int64")
    panel["y"] = panel["y"].astype("int64")
    return panel


def load_panel_from_db(
    conn: sqlite3.Connection,
    horizons: tuple[int, ...] = HORIZONS,
    extra_shift_hours: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load settled markets and candles from SQLite and return (call_times_df, panel_df)."""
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
    call_times_df = estimate_all_call_times(markets_df, candles_df)
    panel_df = build_panel(
        markets_df,
        candles_df,
        call_times_df,
        horizons=horizons,
        extra_shift_hours=extra_shift_hours,
    )
    return call_times_df, panel_df
