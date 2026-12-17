"""Offline tests for kcm.calltime."""

from __future__ import annotations

import pandas as pd

from kcm.calltime import HOUR_SECONDS, estimate_all_call_times, estimate_event_call_time


def test_call_time_detection_on_hand_closed_event() -> None:
    # Call starts at hour T0; market A is hand-closed 30h later, market B 48h later.
    t0 = 1_760_000_400
    upper_expected = t0 + 30 * HOUR_SECONDS
    close_a = upper_expected
    close_b = t0 + 48 * HOUR_SECONDS

    candles = pd.DataFrame(
        [
            # Pre-call baseline quotes (sparse: gap before call)
            {"ticker": "M_A", "end_period_ts": t0 - 10 * HOUR_SECONDS, "yes_bid": 0.48, "yes_ask": 0.52},
            {"ticker": "M_B", "end_period_ts": t0 - 10 * HOUR_SECONDS, "yes_bid": 0.28, "yes_ask": 0.32},
            # Small pre-call drift
            {"ticker": "M_A", "end_period_ts": t0, "yes_bid": 0.50, "yes_ask": 0.54},
            {"ticker": "M_B", "end_period_ts": t0, "yes_bid": 0.28, "yes_ask": 0.32},
            # Call hour [t0, t0 + 1h]: both contracts jump sharply
            {"ticker": "M_A", "end_period_ts": t0 + HOUR_SECONDS, "yes_bid": 0.94, "yes_ask": 0.98},
            {"ticker": "M_B", "end_period_ts": t0 + HOUR_SECONDS, "yes_bid": 0.01, "yes_ask": 0.03},
            # Post-upper jump on M_B (must be ignored because end_period_ts > upper)
            {"ticker": "M_B", "end_period_ts": close_b, "yes_bid": 0.99, "yes_ask": 1.00},
        ]
    )

    est = estimate_event_call_time([close_a, close_b], candles)
    assert est == (t0, upper_expected)


def test_call_time_carry_forward_and_upper_minus_one_hour_cap() -> None:
    t0 = 1_760_000_400
    upper = t0 + 2 * HOUR_SECONDS
    candles = pd.DataFrame(
        [
            # Sparse quote with partial null in the middle hour; carry-forward suppresses false jump
            {"ticker": "M1", "end_period_ts": t0 - 2 * HOUR_SECONDS, "yes_bid": 0.40, "yes_ask": 0.44},
            {"ticker": "M1", "end_period_ts": t0, "yes_bid": None, "yes_ask": None},
            # Jump happens in the final hour ending at upper
            {"ticker": "M1", "end_period_ts": upper, "yes_bid": 0.88, "yes_ask": 0.92},
        ]
    )

    est = estimate_event_call_time([upper], candles)
    assert est == (upper - HOUR_SECONDS, upper)


def test_call_time_ignores_candles_after_upper_and_ties_pick_earlier() -> None:
    t0 = 1_760_000_400
    upper = t0 + 20 * HOUR_SECONDS
    markets = pd.DataFrame(
        [
            {"ticker": "C1", "event_ticker": "EV1", "close_time": upper},
            {"ticker": "C2", "event_ticker": "EV1", "close_time": upper + 24 * HOUR_SECONDS},
        ]
    )
    candles = pd.DataFrame(
        [
            {"ticker": "C1", "end_period_ts": t0 - 5 * HOUR_SECONDS, "yes_bid": 0.20, "yes_ask": 0.24},
            # Tie at t0 (0.30 move) and t0 + 2h (0.30 move)
            {"ticker": "C1", "end_period_ts": t0 + HOUR_SECONDS, "yes_bid": 0.50, "yes_ask": 0.54},
            {"ticker": "C1", "end_period_ts": t0 + 3 * HOUR_SECONDS, "yes_bid": 0.20, "yes_ask": 0.24},
            # Huge move after upper on C2 must NEVER be used
            {"ticker": "C2", "end_period_ts": upper + HOUR_SECONDS, "yes_bid": 0.95, "yes_ask": 0.99},
        ]
    )

    out = estimate_all_call_times(markets, candles)
    assert len(out) == 1
    assert out.iloc[0]["upper"] == upper
    assert out.iloc[0]["est_start"] == t0


def test_call_time_is_unknown_when_no_quote_moves() -> None:
    upper = 1_760_000_400
    candles = pd.DataFrame(
        [{"ticker": "M1", "end_period_ts": upper - k * HOUR_SECONDS, "yes_bid": 0.4, "yes_ask": 0.5} for k in (9, 5, 1)]
    )
    assert estimate_event_call_time([upper], candles) is None
    assert estimate_event_call_time([upper], candles.iloc[:0]) is None
