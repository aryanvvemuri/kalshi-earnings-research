"""Offline unit tests for kcm.api."""

from __future__ import annotations

import json
from typing import Any

import pytest
import requests

from kcm.api import KalshiAPIError, KalshiClient, parse_candle


class FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, headers: dict[str, str] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, dict[str, Any] | None, float]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float = 15.0) -> FakeResponse:
        self.calls.append((url, params, timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_parse_candle_both_formats() -> None:
    recent = {
        "end_period_ts": 1760000400,
        "yes_bid": {"open_dollars": "0.20", "close_dollars": "0.2200"},
        "yes_ask": {"close_dollars": "0.2600"},
        "price": {"close_dollars": None},
        "volume_fp": "15.00",
        "open_interest_fp": "42.00",
    }
    archived = {
        "end_period_ts": 1760000400,
        "yes_bid": {"open": "0.20", "close": "0.2200"},
        "yes_ask": {"close": "0.2600"},
        "price": {"close": None},
        "volume": "15.00",
        "open_interest": "42.00",
    }

    parsed_recent = parse_candle(recent)
    parsed_archived = parse_candle(archived)

    assert parsed_recent == parsed_archived
    assert parsed_recent == {
        "end_period_ts": 1760000400,
        "yes_bid": pytest.approx(0.22),
        "yes_ask": pytest.approx(0.26),
        "price": None,
        "volume": pytest.approx(15.0),
        "open_interest": pytest.approx(42.0),
    }


def test_rate_limit_and_retries_on_429_5xx_and_connection_error() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    session = FakeSession(
        [
            requests.ConnectionError("reset"),
            FakeResponse(429, headers={"Retry-After": "0.3"}, text="rate limited"),
            FakeResponse(503, text="unavailable"),
            FakeResponse(200, payload={"series": [{"ticker": "KXEARNINGSMENTIONNVDA"}, {"ticker": "OTHER"}]}),
        ]
    )

    client = KalshiClient(
        max_rps=8.0,
        max_retries=4,
        backoff_base=0.25,
        session=session,  # type: ignore[arg-type]
        sleep_fn=sleep,
        clock_fn=clock,
    )
    series = client.get_earnings_series()

    assert [s["ticker"] for s in series] == ["KXEARNINGSMENTIONNVDA"]
    assert len(session.calls) == 4
    # First retry backoff = 0.25, second 429 Retry-After = 0.3, third 503 backoff (attempt=2) = 1.0,
    # and rate limiter enforces 0.125s spacing where elapsed < 0.125.
    assert 0.25 in sleeps
    assert 0.3 in sleeps
    assert 1.0 in sleeps


def test_rate_limiter_spaces_consecutive_requests() -> None:
    now = [10.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    session = FakeSession(
        [
            FakeResponse(200, payload={"series": []}),
            FakeResponse(200, payload={"series": []}),
        ]
    )
    client = KalshiClient(
        max_rps=8.0,
        session=session,  # type: ignore[arg-type]
        sleep_fn=sleep,
        clock_fn=clock,
    )
    client.get_earnings_series()
    client.get_earnings_series()

    assert sleeps == [pytest.approx(0.125)]


def test_raises_after_retries_exhausted_never_silent_empty() -> None:
    session = FakeSession(
        [
            FakeResponse(500, text="err"),
            FakeResponse(502, text="err"),
            FakeResponse(503, text="err"),
        ]
    )
    client = KalshiClient(
        max_retries=2,
        backoff_base=0.01,
        session=session,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    with pytest.raises(KalshiAPIError):
        client.get_earnings_series()


def test_markets_pagination_dedupe_and_candlestick_fallback() -> None:
    session = FakeSession(
        [
            # /historical/markets page 1
            FakeResponse(
                200,
                payload={
                    "markets": [{"ticker": "T1", "result": "yes"}, {"ticker": "T2", "result": "no"}],
                    "cursor": "c1",
                },
            ),
            # /historical/markets page 2
            FakeResponse(
                200,
                payload={"markets": [{"ticker": "T3", "result": "yes"}], "cursor": ""},
            ),
            # /markets page 1 (T3 overlaps with historical, recent should win)
            FakeResponse(
                200,
                payload={"markets": [{"ticker": "T3", "result": "yes", "status": "finalized"}], "cursor": ""},
            ),
            # candlestick primary (recent) returns 404 -> falls back to historical
            FakeResponse(404, text="not found"),
            FakeResponse(
                200,
                payload={
                    "candlesticks": [
                        {
                            "end_period_ts": 1700000000,
                            "yes_bid": {"close": "0.30"},
                            "yes_ask": {"close": "0.34"},
                            "price": {"close": "0.32"},
                            "volume": "10",
                            "open_interest": "5",
                        }
                    ]
                },
            ),
        ]
    )
    client = KalshiClient(session=session, sleep_fn=lambda _: None)  # type: ignore[arg-type]

    markets = client.get_markets_for_series("KXEARNINGSMENTIONTEST")
    by_t = {m["ticker"]: m for m in markets}
    assert set(by_t) == {"T1", "T2", "T3"}
    assert by_t["T1"]["_is_historical"] is True
    assert by_t["T3"]["_is_historical"] is False

    candles = client.get_candlesticks("KXEARNINGSMENTIONTEST", "T1", 1699000000, 1700000000, is_historical=False)
    assert len(candles) == 1
    assert candles[0]["yes_bid"] == pytest.approx(0.30)
    assert "/historical/markets/T1/candlesticks" in session.calls[-1][0]
