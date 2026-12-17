"""Offline end-to-end test for kcm.report."""

from __future__ import annotations

from typing import Any

from kcm.calltime import HOUR_SECONDS
from kcm.db import connect, parse_ts
from kcm.report import generate_report


def test_generate_report_writes_markdown_with_shifts(tmp_path: Any) -> None:
    db_path = tmp_path / "kalshi.db"
    out_path = tmp_path / "report.md"
    conn = connect(db_path)

    try:
        train_dates = [f"2026-01-{d:02d}T21:00:00Z" for d in range(1, 13)]
        test_dates = [f"2026-05-{d:02d}T21:00:00Z" for d in range(1, 5)]
        all_dates = train_dates + test_dates

        for ev_idx, dt in enumerate(all_dates):
            t0 = parse_ts(dt)
            assert t0 is not None
            close_ts = t0 + 10 * HOUR_SECONDS
            event = f"KXEARNINGSMENTION-EV{ev_idx}"

            for c_idx in range(2):
                ticker = f"{event}-C{c_idx}"
                result = "no" if c_idx == 0 else "yes"
                conn.execute(
                    """
                    INSERT INTO markets (
                        ticker, series_ticker, event_ticker, result, status, close_time, is_historical, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ticker, "KXEARNINGSMENTION", event, result, "settled", close_ts, 0, t0),
                )
                candles = [
                    (ticker, t0 - 200 * HOUR_SECONDS, 0.55 if c_idx == 0 else 0.40, 0.59 if c_idx == 0 else 0.44, 0.50, 5.0, 5.0),
                    (ticker, t0 + HOUR_SECONDS, 0.05 if c_idx == 0 else 0.95, 0.09 if c_idx == 0 else 0.99, 0.50, 50.0, 10.0),
                ]
                conn.executemany(
                    """
                    INSERT INTO candles (ticker, end_period_ts, yes_bid, yes_ask, price, volume, open_interest)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    candles,
                )
        conn.commit()
    finally:
        conn.close()

    md = generate_report(db_path=db_path, out_path=out_path, n_sim=200, seed=7)
    assert out_path.exists()
    assert out_path.read_text(encoding="utf-8") == md
    assert "extra_shift_hours = 0" in md
    assert "extra_shift_hours = 24" in md
    assert "(a) always No" in md
    assert "(b) No price buckets" in md
    assert "(c) price-only logit" in md
