"""Offline tests for kcm.montecarlo."""

from __future__ import annotations

import pandas as pd
import pytest

from kcm.backtest import fee
from kcm.montecarlo import bootstrap_ci, drawdown, null_test, power


def _sample_trades(n_events: int = 20, per_event: int = 3, bid: float = 0.28, ask: float = 0.32) -> pd.DataFrame:
    rows = []
    mid = 0.5 * (bid + ask)
    spread = ask - bid
    p_no = 1.0 - bid
    f_no = fee(p_no, round_up=False)
    for ev in range(n_events):
        for c in range(per_event):
            # Alternate outcomes for realistic between-call variation
            y = 1 if (ev % 4 == 0 and c == 0) else 0
            profit_cents = ((1.0 - y) - p_no - f_no) * 100.0
            rows.append(
                {
                    "ticker": f"EV{ev}_C{c}",
                    "event": f"EV{ev}",
                    "side": "no",
                    "bid": bid,
                    "ask": ask,
                    "mid": mid,
                    "spread": spread,
                    "y": y,
                    "profit_cents": profit_cents,
                }
            )
    return pd.DataFrame(rows)


def test_null_test_centred_on_minus_cost_of_trading() -> None:
    bid, ask = 0.28, 0.32
    trades = _sample_trades(n_events=20, per_event=3, bid=bid, ask=ask)

    expected_cost_cents = ((ask - bid) * 0.5 + fee(1.0 - bid, round_up=False)) * 100.0
    expected_null_mean = -expected_cost_cents  # -(2.0 + 1.4112) = -3.4112 cents

    res = null_test(trades, rhos=(0.0, 0.1, 0.3), n_sim=20000, round_up_fee=False, seed=123)

    for rho in (0.0, 0.1, 0.3):
        assert res[rho]["expected_null_mean_cents"] == pytest.approx(expected_null_mean, abs=1e-9)
        assert res[rho]["mean_cents"] == pytest.approx(expected_null_mean, abs=0.4)

    # Higher within-call correlation widens the null distribution.
    assert res[0.3]["std_cents"] > res[0.1]["std_cents"] > res[0.0]["std_cents"]


def test_bootstrap_power_and_drawdown() -> None:
    trades = _sample_trades(n_events=30, per_event=3)

    ci1 = bootstrap_ci(trades, n_sim=1000, seed=99)
    ci2 = bootstrap_ci(trades, n_sim=1000, seed=99)
    assert ci1 == ci2
    assert ci1["ci_low"] < ci1["mean_cents"] < ci1["ci_high"]

    pwr = power(trades, edges_cents=(2.0, 8.0), n_calls_list=(60, 240), n_sim=1000, seed=99)
    piv = pwr.pivot(index="edge_cents", columns="n_calls", values="power")
    assert piv.loc[8.0, 240] > piv.loc[2.0, 240]
    assert piv.loc[8.0, 240] >= piv.loc[8.0, 60]

    dd = drawdown(trades, season_calls=120, bankroll_dollars=1000.0, contracts_per_trade=10, n_sim=1000, seed=99)
    assert dd["p05_end_bankroll"] <= dd["median_end_bankroll"]
    assert 0.0 <= dd["prob_loss"] <= 1.0
    assert dd["median_max_drawdown_dollars"] >= 0.0
    assert dd["p95_max_drawdown_dollars"] >= dd["median_max_drawdown_dollars"]


def test_drawdown_stops_at_zero() -> None:
    trades = _sample_trades(n_events=10, per_event=2)
    trades["profit_cents"] = -50.0
    dd = drawdown(trades, season_calls=120, bankroll_dollars=100.0, contracts_per_trade=10, n_sim=50)
    assert dd["median_end_bankroll"] == dd["p05_end_bankroll"] == 0.0
    assert dd["p95_max_drawdown_pct"] == 1.0
