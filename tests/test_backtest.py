"""Offline tests for kcm.backtest."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from kcm.backtest import (
    clustered_se,
    evaluate_trade,
    fee,
    fit_no_buckets,
    fit_price_logit_cv,
    make_event_folds,
    select_first_signal,
    split_by_call_date,
    strategy_always_no,
    strategy_no_buckets,
    strategy_price_logit,
)


def test_fee_exact_and_rounded_up() -> None:
    assert fee(0.50, round_up=False) == pytest.approx(0.0175)
    assert fee(0.50, round_up=True) == pytest.approx(0.02)

    assert fee(0.20, round_up=False) == pytest.approx(0.0112)
    assert fee(0.20, round_up=True) == pytest.approx(0.02)

    assert fee(0.10, round_up=False) == pytest.approx(0.0063)
    assert fee(0.10, round_up=True) == pytest.approx(0.01)

    # Exact 1 cent fee: 0.07 * p * (1 - p) == 0.01 -> must stay 0.01 when rounded up.
    p_exact_cent = 0.5 - math.sqrt(0.25 - 1.0 / 7.0)
    assert fee(p_exact_cent, round_up=False) == pytest.approx(0.01)
    assert fee(p_exact_cent, round_up=True) == pytest.approx(0.01)


def test_buying_no_costs_one_minus_bid() -> None:
    # bid=0.30, ask=0.40 -> buying No costs 0.70, fee = 0.07 * 0.70 * 0.30 = 0.0147
    price_win, f_win, profit_win, cents_win, win_flag = evaluate_trade(
        side="no", bid=0.30, ask=0.40, y=0, round_up=False
    )
    assert price_win == pytest.approx(0.70)
    assert f_win == pytest.approx(0.0147)
    assert profit_win == pytest.approx(1.0 - 0.70 - 0.0147)
    assert cents_win == pytest.approx(28.53)
    assert win_flag == 1

    price_loss, f_loss, profit_loss, cents_loss, loss_flag = evaluate_trade(
        side="no", bid=0.30, ask=0.40, y=1, round_up=False
    )
    assert price_loss == pytest.approx(0.70)
    assert f_loss == pytest.approx(0.0147)
    assert profit_loss == pytest.approx(-0.7147)
    assert cents_loss == pytest.approx(-71.47)
    assert loss_flag == 0


def test_first_signal_buys_at_most_once() -> None:
    panel = pd.DataFrame(
        [
            # Contract C1 has positive edge at ALL horizons: must buy once at h=168.
            {"ticker": "C1", "event": "E1", "call_time": "2026-02-01T21:00:00Z", "h": 168, "bid": 0.40, "ask": 0.44, "mid": 0.42, "spread": 0.04, "y": 1, "p_yes": 0.70},
            {"ticker": "C1", "event": "E1", "call_time": "2026-02-01T21:00:00Z", "h": 96, "bid": 0.40, "ask": 0.44, "mid": 0.42, "spread": 0.04, "y": 1, "p_yes": 0.80},
            {"ticker": "C1", "event": "E1", "call_time": "2026-02-01T21:00:00Z", "h": 24, "bid": 0.40, "ask": 0.44, "mid": 0.42, "spread": 0.04, "y": 1, "p_yes": 0.90},
            # Contract C2 only clears margin=0.04 starting at h=72: must buy once at h=72 (No side).
            {"ticker": "C2", "event": "E1", "call_time": "2026-02-01T21:00:00Z", "h": 168, "bid": 0.50, "ask": 0.54, "mid": 0.52, "spread": 0.04, "y": 0, "p_yes": 0.50},
            {"ticker": "C2", "event": "E1", "call_time": "2026-02-01T21:00:00Z", "h": 72, "bid": 0.50, "ask": 0.54, "mid": 0.52, "spread": 0.04, "y": 0, "p_yes": 0.20},
            {"ticker": "C2", "event": "E1", "call_time": "2026-02-01T21:00:00Z", "h": 48, "bid": 0.50, "ask": 0.54, "mid": 0.52, "spread": 0.04, "y": 0, "p_yes": 0.15},
        ]
    )
    trades = select_first_signal(panel, p_yes_col="p_yes", margin=0.04, round_up=False)
    assert len(trades) == 2
    by_t = trades.set_index("ticker")
    assert by_t.loc["C1", "h"] == 168
    assert by_t.loc["C1", "side"] == "yes"
    assert by_t.loc["C2", "h"] == 72
    assert by_t.loc["C2", "side"] == "no"


def test_folds_never_split_an_event() -> None:
    rows = []
    for ev_idx in range(10):
        day = 1 + ev_idx
        for c_idx in range(3):
            for h in (168, 96, 24):
                rows.append(
                    {
                        "ticker": f"E{ev_idx}_C{c_idx}",
                        "event": f"E{ev_idx}",
                        "call_time": f"2026-01-{day:02d}T21:00:00Z",
                        "h": h,
                    }
                )
    df = pd.DataFrame(rows)
    folds = make_event_folds(df, n_folds=5)

    # Each event maps to exactly one fold, and folds are chronological blocks of 2 events.
    event_folds = df.assign(fold=folds).groupby("event")["fold"].nunique()
    assert (event_folds == 1).all()

    for ev_idx in range(10):
        ev_fold = folds[df["event"] == f"E{ev_idx}"].iloc[0]
        assert ev_fold == ev_idx // 2


def test_clustered_se_against_hand_computed_cases() -> None:
    # Case 1: equal cluster sizes with identical within-cluster values -> matches cluster-mean SE.
    vals_eq = np.array([10.0, 10.0, 0.0, 0.0])
    groups_eq = np.array(["A", "A", "B", "B"])
    mean_eq, se_eq, t_eq = clustered_se(vals_eq, groups_eq)
    assert mean_eq == pytest.approx(5.0)
    assert se_eq == pytest.approx(5.0)
    assert t_eq == pytest.approx(1.0)

    # Case 2: unequal cluster sizes across 3 clusters:
    # E1: [10, 14], E2: [2], E3: [6, 8] -> N=5, mean=8.0
    # S_E1 = 8, S_E2 = -6, S_E3 = -2 -> sum(S^2) = 104
    # Var_CR1 = (3/2) * 104 / 25 = 6.24 -> SE = sqrt(6.24)
    vals_un = np.array([10.0, 14.0, 2.0, 6.0, 8.0])
    groups_un = np.array(["E1", "E1", "E2", "E3", "E3"])
    mean_un, se_un, t_un = clustered_se(vals_un, groups_un)
    expected_se = math.sqrt(6.24)
    assert mean_un == pytest.approx(8.0)
    assert se_un == pytest.approx(expected_se)
    assert t_un == pytest.approx(8.0 / expected_se)


def test_date_splits_and_strategies_end_to_end() -> None:
    rng = np.random.default_rng(7)
    rows = []
    # Build 30 train events (< 2026-04-01), 6 test events, 4 fresh events
    dates = (
        [f"2026-01-{d:02d}T21:00:00Z" for d in range(1, 21)]
        + [f"2026-02-{d:02d}T21:00:00Z" for d in range(1, 11)]
        + ["2026-04-01T21:00:00Z", "2026-06-15T21:00:00Z", "2026-11-18T23:00:00Z"]
        + ["2026-11-19T00:00:00Z", "2026-12-01T21:00:00Z"]
    )
    for ev_i, dt in enumerate(dates):
        for c_i in range(5):
            mid = float(rng.uniform(0.15, 0.85))
            # Make high-mid contracts mostly resolve No (strong No edge at high prices)
            y = int(rng.random() < (0.15 if mid > 0.5 else 0.55))
            for h in (168, 96, 72, 48, 24):
                rows.append(
                    {
                        "ticker": f"EV{ev_i}_C{c_i}",
                        "event": f"EV{ev_i}",
                        "call_time": pd.Timestamp(dt),
                        "h": h,
                        "bid": round(mid - 0.02, 4),
                        "ask": round(mid + 0.02, 4),
                        "mid": mid,
                        "spread": 0.04,
                        "y": y,
                    }
                )
    panel = pd.DataFrame(rows)
    splits = split_by_call_date(panel)
    assert splits["train"]["event"].nunique() == 30
    assert splits["test"]["event"].nunique() == 3  # includes 2026-04-01 and 2026-11-18
    assert splits["fresh"]["event"].nunique() == 2  # >= 2026-11-19

    # Strategy (a)
    trades_a = strategy_always_no(splits["test"])
    assert len(trades_a) == 15
    assert (trades_a["h"] == 168).all()

    # Strategy (b)
    buckets = fit_no_buckets(splits["train"], min_bucket_trades=5)
    assert len(buckets) >= 1
    trades_b = strategy_no_buckets(splits["test"], buckets)
    assert set(trades_b["ticker"]).issubset(set(splits["test"]["ticker"]))

    # Strategy (c)
    fit_c = fit_price_logit_cv(splits["train"], min_trades=20)
    assert fit_c.chosen_margin in (0.02, 0.05, 0.08, 0.12)
    trades_c = strategy_price_logit(splits["test"], fit_c.models_by_h, fit_c.chosen_margin)
    assert trades_c["ticker"].is_unique
