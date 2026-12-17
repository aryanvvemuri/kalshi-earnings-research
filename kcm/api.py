"""Public Kalshi v2 API client with rate limiting, retries, and candle normalization."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import requests

from kcm.db import to_float

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
SERIES_PREFIX = "KXEARNINGSMENTION"


class KalshiAPIError(RuntimeError):
    """Raised when a Kalshi API request fails after exhausting retries."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_close_price(block: Any) -> float | None:
    """Extract close price from either recent (`close_dollars`) or archived (`close`) block."""
    if not isinstance(block, dict):
        return None
    if block.get("close_dollars") is not None:
        return to_float(block.get("close_dollars"))
    return to_float(block.get("close"))


def parse_candle(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a recent or archived Kalshi candlestick payload."""
    end_ts = raw.get("end_period_ts")
    if end_ts is None:
        raise ValueError("Candle missing end_period_ts")

    vol_raw = raw["volume_fp"] if raw.get("volume_fp") is not None else raw.get("volume")
    oi_raw = (
        raw["open_interest_fp"]
        if raw.get("open_interest_fp") is not None
        else raw.get("open_interest")
    )

    return {
        "end_period_ts": int(end_ts),
        "yes_bid": _extract_close_price(raw.get("yes_bid")),
        "yes_ask": _extract_close_price(raw.get("yes_ask")),
        "price": _extract_close_price(raw.get("price")),
        "volume": to_float(vol_raw),
        "open_interest": to_float(oi_raw),
    }


class KalshiClient:
    """Read-only HTTP client for public Kalshi v2 endpoints."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        timeout: float = 15.0,
        max_rps: float = 8.0,
        max_retries: int = 5,
        backoff_base: float = 0.5,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.min_interval = 1.0 / max_rps if max_rps > 0 else 0.0
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self._lock = threading.Lock()
        self._last_request_ts: float | None = None

    def _wait_rate_limit(self) -> None:
        """Enforce minimum spacing between requests (at most ~max_rps requests/s)."""
        if self.min_interval <= 0:
            return
        with self._lock:
            now = self.clock_fn()
            if self._last_request_ts is not None:
                elapsed = now - self._last_request_ts
                if elapsed < self.min_interval:
                    self.sleep_fn(self.min_interval - elapsed)
                    now = self.clock_fn()
            self._last_request_ts = now

    def _retry_delay(self, attempt: int, response: requests.Response | None = None) -> float:
        """Compute retry wait duration, honoring numeric Retry-After when provided."""
        if response is not None and response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    parsed = float(retry_after)
                    if parsed >= 0:
                        return parsed
                except ValueError:
                    pass
        return self.backoff_base * (2**attempt)

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a GET request with rate limiting, retries, and strict error raising."""
        url = f"{self.base_url}{path}"
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._wait_rate_limit()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    raise KalshiAPIError(
                        f"Request failed for {url} after {self.max_retries + 1} attempts: {exc}"
                    ) from exc
                self.sleep_fn(self._retry_delay(attempt))
                continue

            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                msg = f"HTTP {resp.status_code} for {url}: {resp.text[:200]}"
                if attempt == self.max_retries:
                    raise KalshiAPIError(msg, status_code=resp.status_code) from last_exc
                self.sleep_fn(self._retry_delay(attempt, resp))
                continue

            if resp.status_code >= 400:
                raise KalshiAPIError(
                    f"HTTP {resp.status_code} for {url}: {resp.text[:200]}",
                    status_code=resp.status_code,
                )

            try:
                payload = resp.json()
            except ValueError as exc:
                raise KalshiAPIError(f"Invalid JSON from {url}: {exc}") from exc

            if not isinstance(payload, dict):
                raise KalshiAPIError(f"Unexpected payload type {type(payload).__name__} from {url}")
            return payload

        raise KalshiAPIError(f"Exhausted retries for {url}")

    def get_earnings_series(self) -> list[dict[str, Any]]:
        """Fetch Mentions series and keep tickers starting with KXEARNINGSMENTION."""
        data = self.get_json("/series", params={"category": "Mentions"})
        series = data.get("series")
        if series is None:
            raise KalshiAPIError("Missing 'series' key in /series response")
        return [
            item
            for item in series
            if isinstance(item, dict) and str(item.get("ticker", "")).startswith(SERIES_PREFIX)
        ]

    def get_historical_cutoff(self) -> dict[str, Any]:
        """Fetch historical archive cutoff timestamps."""
        return self.get_json("/historical/cutoff")

    def _paginate_markets(self, path: str, series_ticker: str) -> list[dict[str, Any]]:
        """Fetch all market pages for a series from a market-listing endpoint."""
        results: list[dict[str, Any]] = []
        cursor = ""
        while True:
            params: dict[str, Any] = {"series_ticker": series_ticker, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            data = self.get_json(path, params=params)
            batch = data.get("markets")
            if batch is None:
                raise KalshiAPIError(f"Missing 'markets' key in {path} response")
            results.extend(batch)
            cursor = data.get("cursor") or ""
            if not cursor:
                break
        return results

    def get_markets_for_series(self, series_ticker: str) -> list[dict[str, Any]]:
        """Query both recent and historical market endpoints and dedupe on ticker."""
        by_ticker: dict[str, dict[str, Any]] = {}

        for market in self._paginate_markets("/historical/markets", series_ticker):
            ticker = market.get("ticker")
            if ticker:
                rec = dict(market)
                rec["_is_historical"] = True
                by_ticker[ticker] = rec

        for market in self._paginate_markets("/markets", series_ticker):
            ticker = market.get("ticker")
            if ticker:
                rec = dict(market)
                rec["_is_historical"] = False
                by_ticker[ticker] = rec

        return list(by_ticker.values())

    def get_recent_markets_for_series(self, series_ticker: str) -> list[dict[str, Any]]:
        """Fetch non-archived markets for a series (used for live snapshots)."""
        return self._paginate_markets("/markets", series_ticker)

    def get_candlesticks(
        self,
        series_ticker: str,
        market_ticker: str,
        start_ts: int,
        end_ts: int,
        is_historical: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch and normalize hourly candlesticks from the appropriate endpoint."""
        params = {
            "period_interval": 60,
            "start_ts": int(start_ts),
            "end_ts": int(end_ts),
        }
        recent_path = f"/series/{series_ticker}/markets/{market_ticker}/candlesticks"
        hist_path = f"/historical/markets/{market_ticker}/candlesticks"
        primary, fallback = (hist_path, recent_path) if is_historical else (recent_path, hist_path)

        try:
            data = self.get_json(primary, params=params)
        except KalshiAPIError as exc:
            if exc.status_code != 404:
                raise
            data = self.get_json(fallback, params=params)

        raw_candles = data.get("candlesticks")
        if raw_candles is None:
            raise KalshiAPIError(f"Missing 'candlesticks' key for {market_ticker}")
        return [parse_candle(c) for c in raw_candles]
