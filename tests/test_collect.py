"""Offline tests for kcm.collect SQLite collection, resumability, and snapshots."""

from __future__ import annotations

from typing import Any

from kcm.collect import FOURTEEN_DAYS_SECONDS, collect_candles, collect_markets, collect_snapshot
from kcm.db import connect, parse_ts


class StubClient:
    def __init__(self) -> None:
        self.candle_calls: list[tuple[str, str, int, int, bool]] = []
        self.open_bid = "0.41"

    def get_earnings_series(self) -> list[dict[str, Any]]:
        return [{"ticker": "KXEARNINGSMENTIONAAPL", "title": "Apple", "category": "Mentions"}]

    def get_markets_for_series(self, series_ticker: str) -> list[dict[str, Any]]:
        return [
            {
                "ticker": "AAPL-AI-YES",
                "series_ticker": series_ticker,
                "event_ticker": "KXEARNINGSMENTIONAAPL-26Q1",
                "result": "yes",
                "status": "finalized",
                "close_time": "2026-01-30T22:00:00Z",
                "_is_historical": False,
            },
            {
                "ticker": "AAPL-VR-NO",
                "series_ticker": series_ticker,
                "event_ticker": "KXEARNINGSMENTIONAAPL-26Q1",
                "result": "no",
                "status": "settled",
                "close_time": "2026-01-30T22:00:00Z",
                "_is_historical": True,
            },
            {
                "ticker": "AAPL-OPEN",
                "series_ticker": series_ticker,
                "event_ticker": "KXEARNINGSMENTIONAAPL-26Q2",
                "result": "",
                "status": "open",
                "close_time": "2026-05-01T22:00:00Z",
                "_is_historical": False,
            },
        ]

    def get_recent_markets_for_series(self, series_ticker: str) -> list[dict[str, Any]]:
        return [
            {
                "ticker": "AAPL-OPEN",
                "event_ticker": "KXEARNINGSMENTIONAAPL-26Q2",
                "status": "open",
                "yes_bid_dollars": self.open_bid,
                "yes_ask_dollars": "0.45",
                "yes_bid_size_fp": "120",
                "yes_ask_size_fp": "80",
                "volume_fp": "500",
            },
            {
                "ticker": "AAPL-AI-YES",
                "event_ticker": "KXEARNINGSMENTIONAAPL-26Q1",
                "status": "finalized",
            },
        ]

    def get_candlesticks(
        self,
        series_ticker: str,
        market_ticker: str,
        start_ts: int,
        end_ts: int,
        is_historical: bool = False,
    ) -> list[dict[str, Any]]:
        self.candle_calls.append((series_ticker, market_ticker, start_ts, end_ts, is_historical))
        if market_ticker == "AAPL-VR-NO":
            return []
        return [
            {
                "end_period_ts": end_ts - 3600,
                "yes_bid": 0.60,
                "yes_ask": 0.64,
                "price": 0.62,
                "volume": 10.0,
                "open_interest": 20.0,
            }
        ]


def test_collect_markets_candles_resumable_and_snapshot(tmp_path: Any) -> None:
    db_path = tmp_path / "kalshi.db"
    conn = connect(db_path)
    client = StubClient()

    try:
        mkt_stats = collect_markets(client, conn)  # type: ignore[arg-type]
        assert mkt_stats == {"series": 1, "markets": 3}

        # First candle run processes only the 2 settled yes/no markets (skips open market).
        c1 = collect_candles(client, conn)  # type: ignore[arg-type]
        assert c1 == {"markets_processed": 2, "candles_written": 1}
        assert len(client.candle_calls) == 2

        close_ts = parse_ts("2026-01-30T22:00:00Z")
        assert close_ts is not None
        for _, _, start_ts, end_ts, _ in client.candle_calls:
            assert end_ts == close_ts
            assert start_ts == close_ts - FOURTEEN_DAYS_SECONDS

        # Second candle run skips both completed tickers (including AAPL-VR-NO with 0 candles).
        c2 = collect_candles(client, conn)  # type: ignore[arg-type]
        assert c2 == {"markets_processed": 0, "candles_written": 0}
        assert len(client.candle_calls) == 2

        # Snapshot appends rows without overwriting earlier snapshots.
        s1 = collect_snapshot(client, conn)  # type: ignore[arg-type]
        client.open_bid = "0.43"
        s2 = collect_snapshot(client, conn)  # type: ignore[arg-type]
        assert s1["snapshots_appended"] == 1
        assert s2["snapshots_appended"] == 1

        snaps = conn.execute("SELECT yes_bid, yes_ask, yes_bid_size FROM snapshots ORDER BY id").fetchall()
        assert len(snaps) == 2
        assert snaps[0]["yes_bid"] == 0.41
        assert snaps[1]["yes_bid"] == 0.43
    finally:
        conn.close()
