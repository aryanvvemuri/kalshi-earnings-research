"""Offline tests for kcm.panel."""

from __future__ import annotations

import pandas as pd
import pytest

from kcm.calltime import HOUR_SECONDS
from kcm.panel import HORIZONS, build_panel


def test_panel_carry_forward_cutoff_and_extra_shift() -> None:
    est_start = 1_760_000_400
    markets = pd.DataFrame(
        [
            {"ticker": "T_OK", "event_ticker": "EV1", "result": "yes", "close_time": est_start + 10 * HOUR_SECONDS},
        ]
    )
    call_times = pd.DataFrame([{"event": "EV1", "est_start": est_start, "upper": est_start + 10 * HOUR_SECONDS}])

    candles = pd.DataFrame(
        [
            # Candle at -200h (available for h=168, 96, 72)
            {"ticker": "T_OK", "end_period_ts": est_start - 200 * HOUR_SECONDS, "yes_bid": 0.30, "yes_ask": 0.36},
            # Candle with null bid at -180h carries forward bid=0.30, updates ask=0.38
            {"ticker": "T_OK", "end_period_ts": est_start - 180 * HOUR_SECONDS, "yes_bid": None, "yes_ask": 0.38},
            # Candle at -48h exactly (used at h=48, NOT at h=72, and NOT at h=48 when extra_shift=24)
            {"ticker": "T_OK", "end_period_ts": est_start - 48 * HOUR_SECONDS, "yes_bid": 0.50, "yes_ask": 0.54},
            # Candle 1 second AFTER the h=24 cutoff (must NEVER be used at h=24!)
            {"ticker": "T_OK", "end_period_ts": est_start - 24 * HOUR_SECONDS + 1, "yes_bid": 0.90, "yes_ask": 0.94},
        ]
    )

    panel_0 = build_panel(markets, candles, call_times, horizons=HORIZONS, extra_shift_hours=0)
    by_h = panel_0.set_index("h")
    assert list(by_h.index) == [168, 96, 72, 48, 24]

    # h=168, 96, 72 carry forward from -180h
    for h in (168, 96, 72):
        assert by_h.loc[h, "bid"] == pytest.approx(0.30)
        assert by_h.loc[h, "ask"] == pytest.approx(0.38)
        assert by_h.loc[h, "mid"] == pytest.approx(0.34)
        assert by_h.loc[h, "spread"] == pytest.approx(0.08)

    # h=48 and h=24 use -48h (ignoring the candle at -24h + 1s!)
    for h in (48, 24):
        assert by_h.loc[h, "bid"] == pytest.approx(0.50)
        assert by_h.loc[h, "ask"] == pytest.approx(0.54)
        assert by_h.loc[h, "y"] == 1

    # With extra_shift_hours = 24, h=48 cutoff is -72h, so -48h candle is excluded!
    panel_24 = build_panel(markets, candles, call_times, horizons=HORIZONS, extra_shift_hours=24)
    by_h_24 = panel_24.set_index("h")
    assert by_h_24.loc[48, "bid"] == pytest.approx(0.30)
    assert by_h_24.loc[48, "ask"] == pytest.approx(0.38)
    # h=24 with extra_shift=24 sees cutoff -48h, so it picks -48h
    assert by_h_24.loc[24, "bid"] == pytest.approx(0.50)


def test_panel_excludes_no_earlier_candle_and_invalid_quotes() -> None:
    est_start = 1_760_000_400
    markets = pd.DataFrame(
        [
            {"ticker": "T_LATE", "event_ticker": "EV1", "result": "no", "close_time": est_start + 5 * HOUR_SECONDS},
            {"ticker": "T_ZERO_BID", "event_ticker": "EV1", "result": "no", "close_time": est_start + 5 * HOUR_SECONDS},
            {"ticker": "T_LOCKED", "event_ticker": "EV1", "result": "no", "close_time": est_start + 5 * HOUR_SECONDS},
            {"ticker": "T_ONE_ASK", "event_ticker": "EV1", "result": "no", "close_time": est_start + 5 * HOUR_SECONDS},
        ]
    )
    call_times = pd.DataFrame([{"event": "EV1", "est_start": est_start, "upper": est_start + 5 * HOUR_SECONDS}])

    candles = pd.DataFrame(
        [
            # Only after h=24 cutoff -> no rows for T_LATE
            {"ticker": "T_LATE", "end_period_ts": est_start - 12 * HOUR_SECONDS, "yes_bid": 0.20, "yes_ask": 0.30},
            # bid == 0 fails 0 < bid < ask < 1
            {"ticker": "T_ZERO_BID", "end_period_ts": est_start - 200 * HOUR_SECONDS, "yes_bid": 0.00, "yes_ask": 0.10},
            # bid == ask fails 0 < bid < ask < 1
            {"ticker": "T_LOCKED", "end_period_ts": est_start - 200 * HOUR_SECONDS, "yes_bid": 0.50, "yes_ask": 0.50},
            # ask == 1 fails 0 < bid < ask < 1
            {"ticker": "T_ONE_ASK", "end_period_ts": est_start - 200 * HOUR_SECONDS, "yes_bid": 0.90, "yes_ask": 1.00},
        ]
    )

    panel = build_panel(markets, candles, call_times)
    assert panel.empty
