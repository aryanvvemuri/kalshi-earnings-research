"""Seeded, vectorised Monte Carlo diagnostics for call-level backtest results."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import t as student_t

from kcm.backtest import fee_array


def _call_aggregates(trades_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return `(call_sums_cents, call_counts)` grouped by event."""
    grouped = trades_df.groupby("event", sort=False)["profit_cents"].agg(["sum", "count"])
    return (
        grouped["sum"].to_numpy(dtype=np.float64),
        grouped["count"].to_numpy(dtype=np.float64),
    )


def bootstrap_ci(
    trades_df: pd.DataFrame,
    n_sim: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Resample whole calls to obtain a two-sided `(1 - alpha)` CI for mean cents per contract."""
    if trades_df.empty:
        return {
            "n_calls": 0,
            "n_contracts": 0,
            "mean_cents": float("nan"),
            "se_cents": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }

    call_sums, call_counts = _call_aggregates(trades_df)
    g_count = len(call_sums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g_count, size=(n_sim, g_count))

    sim_sums = call_sums[idx].sum(axis=1)
    sim_counts = call_counts[idx].sum(axis=1)
    sim_means = sim_sums / sim_counts

    return {
        "n_calls": int(g_count),
        "n_contracts": int(len(trades_df)),
        "mean_cents": float(trades_df["profit_cents"].mean()),
        "se_cents": float(np.std(sim_means, ddof=1)),
        "ci_low": float(np.percentile(sim_means, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(sim_means, 100.0 * (1.0 - alpha / 2.0))),
    }


def null_test(
    trades_df: pd.DataFrame,
    rhos: tuple[float, ...] = (0.0, 0.1, 0.3),
    n_sim: int = 5000,
    round_up_fee: bool = False,
    seed: int = 42,
) -> dict[float, dict[str, float]]:
    """Simulate outcomes under `P(Y=1) = mid` with within-call Gaussian copula correlation `rho`."""
    if trades_df.empty:
        return {
            float(rho): {
                "mean_cents": float("nan"),
                "std_cents": float("nan"),
                "p05_cents": float("nan"),
                "p50_cents": float("nan"),
                "p95_cents": float("nan"),
                "expected_null_mean_cents": float("nan"),
                "observed_mean_cents": float("nan"),
                "p_value": float("nan"),
            }
            for rho in rhos
        }

    m_trades = len(trades_df)
    q = np.clip(trades_df["mid"].to_numpy(dtype=np.float64), 1e-9, 1.0 - 1e-9)
    z_thresh = ndtri(q)
    event_codes, unique_events = pd.factorize(trades_df["event"], sort=False)
    g_count = len(unique_events)

    is_yes = trades_df["side"].to_numpy() == "yes"
    bid = trades_df["bid"].to_numpy(dtype=np.float64)
    ask = trades_df["ask"].to_numpy(dtype=np.float64)
    price_paid = np.where(is_yes, ask, 1.0 - bid)
    trade_fees = fee_array(price_paid, round_up=round_up_fee)
    expected_null_mean = float(
        np.mean(np.where(is_yes, q - ask - trade_fees, (1.0 - q) - (1.0 - bid) - trade_fees) * 100.0)
    )
    obs_mean = float(trades_df["profit_cents"].mean())

    chunk_size = max(1, min(n_sim, 2_000_000 // max(1, m_trades)))
    results: dict[float, dict[str, float]] = {}

    for rho in rhos:
        rho_f = float(rho)
        rng = np.random.default_rng(seed)
        sim_means_parts: list[np.ndarray] = []

        sqrt_rho = math.sqrt(rho_f)
        sqrt_one_minus = math.sqrt(1.0 - rho_f)

        remaining = n_sim
        while remaining > 0:
            batch = min(chunk_size, remaining)
            common = rng.standard_normal((batch, g_count))
            idio = rng.standard_normal((batch, m_trades))
            latent = sqrt_rho * common[:, event_codes] + sqrt_one_minus * idio
            y_sim = (latent < z_thresh[None, :]).astype(np.float64)
            payoff = np.where(is_yes[None, :], y_sim, 1.0 - y_sim)
            profits_cents = (payoff - price_paid[None, :] - trade_fees[None, :]) * 100.0
            sim_means_parts.append(profits_cents.mean(axis=1))
            remaining -= batch

        sim_means = np.concatenate(sim_means_parts)
        results[rho_f] = {
            "mean_cents": float(np.mean(sim_means)),
            "std_cents": float(np.std(sim_means, ddof=1)),
            "p05_cents": float(np.percentile(sim_means, 5.0)),
            "p50_cents": float(np.percentile(sim_means, 50.0)),
            "p95_cents": float(np.percentile(sim_means, 95.0)),
            "expected_null_mean_cents": expected_null_mean,
            "observed_mean_cents": obs_mean,
            "p_value": float(np.mean(sim_means >= obs_mean)),
        }

    return results


def power(
    trades_df: pd.DataFrame,
    edges_cents: tuple[float, ...] = (2.7, 5.4),
    n_calls_list: tuple[int, ...] = (60, 120, 240, 480),
    n_sim: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate statistical power of a one-sided 5% clustered t-test by true edge and N calls."""
    cols = ["edge_cents", "n_calls", "power"]
    if trades_df.empty:
        return pd.DataFrame(columns=cols)

    call_sums, call_counts = _call_aggregates(trades_df)
    g_count = len(call_sums)
    obs_mean = float(np.sum(call_sums) / np.sum(call_counts))

    rows: list[dict[str, float | int]] = []
    for edge in edges_cents:
        edge_f = float(edge)
        shifted_sums = call_sums + call_counts * (edge_f - obs_mean)
        for n_calls in n_calls_list:
            n_c = int(n_calls)
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, g_count, size=(n_sim, n_c))

            s_mat = shifted_sums[idx]
            c_mat = call_counts[idx]
            total_c = c_mat.sum(axis=1)
            mu_hat = s_mat.sum(axis=1) / total_c

            residuals = s_mat - c_mat * mu_hat[:, None]
            var_cr1 = (n_c / (n_c - 1)) * np.sum(residuals**2, axis=1) / (total_c**2)
            se = np.sqrt(var_cr1)
            t_stats = np.divide(mu_hat, se, out=np.zeros_like(mu_hat), where=se > 0.0)
            t_crit = float(student_t.ppf(1.0 - alpha, df=n_c - 1))

            rows.append(
                {
                    "edge_cents": edge_f,
                    "n_calls": n_c,
                    "power": float(np.mean(t_stats > t_crit)),
                }
            )

    return pd.DataFrame(rows, columns=cols)


def drawdown(
    trades_df: pd.DataFrame,
    season_calls: int = 120,
    bankroll_dollars: float = 1000.0,
    contracts_per_trade: int = 10,
    n_sim: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Resample 120-call seasons and report ending bankroll quantiles, loss prob, and max drawdown."""
    if trades_df.empty:
        return {
            "season_calls": float(season_calls),
            "starting_bankroll": float(bankroll_dollars),
            "contracts_per_trade": float(contracts_per_trade),
            "median_end_bankroll": float("nan"),
            "p05_end_bankroll": float("nan"),
            "median_pnl": float("nan"),
            "p05_pnl": float("nan"),
            "prob_loss": float("nan"),
            "median_max_drawdown_dollars": float("nan"),
            "p95_max_drawdown_dollars": float("nan"),
            "median_max_drawdown_pct": float("nan"),
            "p95_max_drawdown_pct": float("nan"),
        }

    call_sums_cents, _ = _call_aggregates(trades_df)
    call_pnl_dollars = (call_sums_cents / 100.0) * float(contracts_per_trade)
    g_count = len(call_pnl_dollars)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g_count, size=(n_sim, season_calls))
    step_pnl = call_pnl_dollars[idx]

    start = np.full((n_sim, 1), float(bankroll_dollars), dtype=np.float64)
    equity = np.concatenate([start, bankroll_dollars + np.cumsum(step_pnl, axis=1)], axis=1)
    # A season stops when the money runs out.
    bust = np.logical_or.accumulate(equity <= 0.0, axis=1)
    equity = np.where(bust, 0.0, equity)
    end_bankroll = equity[:, -1]
    pnl = end_bankroll - float(bankroll_dollars)

    peaks = np.maximum.accumulate(equity, axis=1)
    dd_dollars = peaks - equity
    max_dd_dollars = dd_dollars.max(axis=1)
    dd_pct = np.where(peaks > 0.0, dd_dollars / peaks, 1.0)
    max_dd_pct = dd_pct.max(axis=1)

    return {
        "season_calls": float(season_calls),
        "starting_bankroll": float(bankroll_dollars),
        "contracts_per_trade": float(contracts_per_trade),
        "median_end_bankroll": float(np.median(end_bankroll)),
        "p05_end_bankroll": float(np.percentile(end_bankroll, 5.0)),
        "median_pnl": float(np.median(pnl)),
        "p05_pnl": float(np.percentile(pnl, 5.0)),
        "prob_loss": float(np.mean(end_bankroll < float(bankroll_dollars))),
        "median_max_drawdown_dollars": float(np.median(max_dd_dollars)),
        "p95_max_drawdown_dollars": float(np.percentile(max_dd_dollars, 95.0)),
        "median_max_drawdown_pct": float(np.median(max_dd_pct)),
        "p95_max_drawdown_pct": float(np.percentile(max_dd_pct, 95.0)),
    }
