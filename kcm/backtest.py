"""Fee calculation, date splits, clustered SEs, and price-only baseline strategies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from kcm.panel import HORIZONS

TRAIN_END_UTC = pd.Timestamp("2026-04-01T00:00:00Z")
FRESH_START_UTC = pd.Timestamp("2026-11-19T00:00:00Z")
CANDIDATE_MARGINS_DOLLARS: tuple[float, ...] = (0.02, 0.05, 0.08, 0.12)
DEFAULT_BUCKET_EDGES: tuple[float, ...] = tuple(i / 10.0 for i in range(11))

TRADE_COLUMNS = [
    "ticker",
    "event",
    "call_time",
    "h",
    "side",
    "bid",
    "ask",
    "mid",
    "spread",
    "price_paid",
    "fee",
    "y",
    "win",
    "profit_cents",
    "p_yes",
    "expected_profit_cents",
]


@dataclass
class LogitFitResult:
    """Artifacts from cross-validated logistic regression training."""

    models_by_h: dict[int, LogisticRegression | float | None]
    chosen_margin: float | None
    oof_trades: pd.DataFrame
    cv_table: pd.DataFrame
    oof_p_yes: pd.Series | None = None


def fee(price: float, round_up: bool = False) -> float:
    """Kalshi fee per contract in dollars: `0.07 * p * (1 - p)`, optionally rounded up to 1c."""
    raw = 0.07 * float(price) * (1.0 - float(price))
    if not round_up:
        return raw
    return math.ceil(round(raw * 100.0, 9)) / 100.0


def fee_array(prices: np.ndarray, round_up: bool = False) -> np.ndarray:
    """Vectorized fee calculation in dollars."""
    p = np.asarray(prices, dtype=np.float64)
    raw = 0.07 * p * (1.0 - p)
    if not round_up:
        return raw
    return np.ceil(np.round(raw * 100.0, 9)) / 100.0


def expected_profit(
    p_yes: float,
    bid: float,
    ask: float,
    round_up: bool = False,
) -> tuple[str, float, float, float]:
    """Return `(best_side, best_ev, ev_yes, ev_no)` in dollars after fees."""
    p_yes_val = float(p_yes)
    ev_yes = p_yes_val - float(ask) - fee(ask, round_up=round_up)
    no_price = 1.0 - float(bid)
    ev_no = (1.0 - p_yes_val) - no_price - fee(no_price, round_up=round_up)
    if ev_yes >= ev_no:
        return "yes", ev_yes, ev_yes, ev_no
    return "no", ev_no, ev_yes, ev_no


def evaluate_trade(
    side: str,
    bid: float,
    ask: float,
    y: int,
    round_up: bool = False,
) -> tuple[float, float, float, float, int]:
    """Return `(price_paid, trade_fee, profit_dollars, profit_cents, win)`."""
    if side == "yes":
        price_paid = float(ask)
        payout = 1.0 if int(y) == 1 else 0.0
    elif side == "no":
        price_paid = 1.0 - float(bid)
        payout = 1.0 if int(y) == 0 else 0.0
    else:
        raise ValueError(f"Invalid side {side!r}; expected 'yes' or 'no'")

    trade_fee = fee(price_paid, round_up=round_up)
    profit_dollars = payout - price_paid - trade_fee
    return price_paid, trade_fee, profit_dollars, profit_dollars * 100.0, int(payout == 1.0)


def _to_utc_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="s", utc=True)
    return pd.to_datetime(series, utc=True)


def split_by_call_date(panel_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split panel into train (< 2026-04-01), test (2026-04-01..2026-11-18), fresh (> 2026-11-18)."""
    if panel_df.empty:
        return {
            "train": panel_df.copy(),
            "test": panel_df.copy(),
            "fresh": panel_df.copy(),
        }
    call_ts = _to_utc_series(panel_df["call_time"])
    return {
        "train": panel_df[call_ts < TRAIN_END_UTC].copy(),
        "test": panel_df[(call_ts >= TRAIN_END_UTC) & (call_ts < FRESH_START_UTC)].copy(),
        "fresh": panel_df[call_ts >= FRESH_START_UTC].copy(),
    }


def clustered_se(values: np.ndarray | pd.Series, groups: np.ndarray | pd.Series) -> tuple[float, float, float]:
    """Compute `(mean, se, t_stat)` using CR1 standard errors clustered by `groups`."""
    vals = np.asarray(values, dtype=np.float64)
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), float("nan")

    mean = float(np.mean(vals))
    cluster_sums = pd.Series(vals - mean).groupby(pd.Series(groups).to_numpy(), sort=False).sum()
    g_count = len(cluster_sums)
    if g_count < 2:
        return mean, float("nan"), float("nan")

    sq_sum = float(np.sum(cluster_sums.to_numpy(dtype=np.float64) ** 2))
    var_cr1 = (g_count / (g_count - 1)) * sq_sum / (n**2)
    se = math.sqrt(var_cr1)
    if se <= 1e-12:  # identical values, up to floating-point noise
        t_stat = 0.0 if abs(mean) <= 1e-12 else float("nan")
    else:
        t_stat = mean / se
    return mean, se, t_stat


def summarize_trades(trades_df: pd.DataFrame) -> dict[str, Any]:
    """Compute contracts, calls, mean cents, clustered SE, t-statistic, and hit rate."""
    if trades_df.empty:
        return {
            "contracts": 0,
            "calls": 0,
            "mean_cents": float("nan"),
            "se_cents": float("nan"),
            "t_stat": float("nan"),
            "hit_rate": float("nan"),
        }

    mean_cents, se_cents, t_stat = clustered_se(trades_df["profit_cents"], trades_df["event"])
    return {
        "contracts": int(len(trades_df)),
        "calls": int(trades_df["event"].nunique()),
        "mean_cents": mean_cents,
        "se_cents": se_cents,
        "t_stat": t_stat,
        "hit_rate": float(trades_df["win"].mean()),
    }


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADE_COLUMNS)


def _record_trade(
    row: pd.Series,
    side: str,
    p_yes: float,
    expected_ev_dollars: float,
    round_up: bool,
) -> dict[str, Any]:
    bid = float(row["bid"])
    ask = float(row["ask"])
    y = int(row["y"])
    price_paid, trade_fee, _, profit_cents, win = evaluate_trade(
        side=side, bid=bid, ask=ask, y=y, round_up=round_up
    )
    return {
        "ticker": row["ticker"],
        "event": row["event"],
        "call_time": row["call_time"],
        "h": int(row["h"]),
        "side": side,
        "bid": bid,
        "ask": ask,
        "mid": float(row["mid"]),
        "spread": float(row["spread"]),
        "price_paid": price_paid,
        "fee": trade_fee,
        "y": y,
        "win": win,
        "profit_cents": profit_cents,
        "p_yes": float(p_yes),
        "expected_profit_cents": float(expected_ev_dollars) * 100.0,
    }


def select_first_signal(
    panel_df: pd.DataFrame,
    p_yes_col: str = "p_yes",
    margin: float = 0.0,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Step h from 168 to 24; buy once the first time the better side's EV > margin."""
    if panel_df.empty:
        return _empty_trades()

    rank = {h: idx for idx, h in enumerate(horizons)}
    work = panel_df[panel_df["h"].isin(rank)].copy()
    if work.empty:
        return _empty_trades()

    work["_h_rank"] = work["h"].map(rank)
    work = work.sort_values(["ticker", "_h_rank"])

    trades: list[dict[str, Any]] = []
    for _, grp in work.groupby("ticker", sort=False):
        for _, row in grp.iterrows():
            p_yes = row[p_yes_col]
            if pd.isna(p_yes):
                continue
            side, best_ev, _, _ = expected_profit(
                p_yes=float(p_yes),
                bid=float(row["bid"]),
                ask=float(row["ask"]),
                round_up=round_up,
            )
            if best_ev > margin:
                trades.append(_record_trade(row, side, float(p_yes), best_ev, round_up))
                break

    if not trades:
        return _empty_trades()
    return pd.DataFrame(trades, columns=TRADE_COLUMNS)


def strategy_always_no(
    panel_df: pd.DataFrame,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Strategy (a): always buy No at the first available horizon."""
    if panel_df.empty:
        return _empty_trades()

    rank = {h: idx for idx, h in enumerate(horizons)}
    work = panel_df[panel_df["h"].isin(rank)].copy()
    if work.empty:
        return _empty_trades()

    work["_h_rank"] = work["h"].map(rank)
    first_rows = work.sort_values(["ticker", "_h_rank"]).groupby("ticker", sort=False).head(1)

    trades = [
        _record_trade(row, "no", float("nan"), float("nan"), round_up)
        for _, row in first_rows.iterrows()
    ]
    return pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else _empty_trades()


def _bucket_index(mid: float, edges: tuple[float, ...]) -> int:
    n_buckets = len(edges) - 1
    idx = int(np.searchsorted(edges, mid, side="right")) - 1
    return max(0, min(n_buckets - 1, idx))


def fit_no_buckets(
    train_df: pd.DataFrame,
    bucket_edges: tuple[float, ...] = DEFAULT_BUCKET_EDGES,
    min_bucket_trades: int = 20,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> list[tuple[float, float]]:
    """Strategy (b) fit: pick mid-price buckets with positive train No profit."""
    base_trades = strategy_always_no(train_df, round_up=round_up, horizons=horizons)
    if base_trades.empty:
        return []

    bucket_profits: dict[int, list[float]] = {}
    for _, row in base_trades.iterrows():
        b_idx = _bucket_index(float(row["mid"]), bucket_edges)
        bucket_profits.setdefault(b_idx, []).append(float(row["profit_cents"]))

    selected: list[tuple[float, float]] = []
    for b_idx in sorted(bucket_profits):
        profits = bucket_profits[b_idx]
        if len(profits) >= min_bucket_trades and float(np.mean(profits)) > 0.0:
            selected.append((bucket_edges[b_idx], bucket_edges[b_idx + 1]))
    return selected


def strategy_no_buckets(
    panel_df: pd.DataFrame,
    buckets: list[tuple[float, float]],
    bucket_edges: tuple[float, ...] = DEFAULT_BUCKET_EDGES,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Strategy (b) apply: step h 168->24, buy No once the first time mid falls in a chosen bucket."""
    if panel_df.empty or not buckets:
        return _empty_trades()

    allowed = {
        _bucket_index(0.5 * (low + high), bucket_edges)
        for low, high in buckets
    }
    rank = {h: idx for idx, h in enumerate(horizons)}
    work = panel_df[panel_df["h"].isin(rank)].copy()
    if work.empty:
        return _empty_trades()

    work["_h_rank"] = work["h"].map(rank)
    work = work.sort_values(["ticker", "_h_rank"])

    trades: list[dict[str, Any]] = []
    for _, grp in work.groupby("ticker", sort=False):
        for _, row in grp.iterrows():
            b_idx = _bucket_index(float(row["mid"]), bucket_edges)
            if b_idx in allowed:
                trades.append(_record_trade(row, "no", float("nan"), float("nan"), round_up))
                break

    return pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else _empty_trades()


def logit(p: np.ndarray | float) -> np.ndarray:
    """Compute log(p / (1 - p)) safely clipped away from 0 and 1."""
    arr = np.asarray(p, dtype=np.float64)
    clipped = np.clip(arr, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def make_event_folds(df: pd.DataFrame, n_folds: int = 5) -> pd.Series:
    """Assign each row to a fold from contiguous chronological blocks of events."""
    if df.empty:
        return pd.Series(dtype="int64")

    event_times = (
        df.assign(_call_ts=_to_utc_series(df["call_time"]))
        .groupby("event", sort=False)["_call_ts"]
        .min()
        .reset_index()
        .sort_values(["_call_ts", "event"])
    )
    unique_events = event_times["event"].to_numpy()
    k = min(int(n_folds), len(unique_events))
    blocks = np.array_split(unique_events, max(1, k))

    event_to_fold: dict[object, int] = {}
    for fold_id, block in enumerate(blocks):
        for ev in block:
            event_to_fold[ev] = fold_id

    return df["event"].map(event_to_fold).astype("int64")


def _build_logit_features(df: pd.DataFrame) -> np.ndarray:
    return logit(df["mid"].to_numpy(dtype=np.float64)).reshape(-1, 1)


def _fit_horizon_logit(
    df_h: pd.DataFrame,
) -> LogisticRegression | float | None:
    if df_h.empty:
        return None
    valid = df_h["mid"].notna()
    work = df_h[valid] if not valid.all() else df_h
    if work.empty:
        return None
    y = work["y"].to_numpy(dtype=np.int64)
    unique_y = np.unique(y)
    if len(unique_y) < 2:
        return float(unique_y[0])
    x = _build_logit_features(work)
    model = LogisticRegression()
    model.fit(x, y)
    return model


def _predict_horizon_logit(
    model: LogisticRegression | float | None,
    data: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    n = len(data)
    if model is None:
        return np.full(n, np.nan, dtype=np.float64)
    if isinstance(model, float):
        return np.full(n, model, dtype=np.float64)
    if isinstance(data, pd.DataFrame):
        valid = data["mid"].notna().to_numpy()
        if valid.all():
            x = _build_logit_features(data)
            return model.predict_proba(x)[:, 1]
        out = np.full(n, np.nan, dtype=np.float64)
        if valid.any():
            x = _build_logit_features(data.loc[valid])
            out[valid] = model.predict_proba(x)[:, 1]
        return out
    x = logit(data).reshape(-1, 1)
    return model.predict_proba(x)[:, 1]


def predict_logit_by_horizon(
    panel_df: pd.DataFrame,
    models_by_h: dict[int, LogisticRegression | float | None],
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.Series:
    """Predict P(Y=1) per horizon for `panel_df` using `models_by_h`."""
    preds_series = pd.Series(np.nan, index=panel_df.index, dtype="float64")
    if panel_df.empty:
        return preds_series
    for h in horizons:
        mask = panel_df["h"] == h
        if not mask.any():
            continue
        model_h = models_by_h.get(h)
        preds = _predict_horizon_logit(model_h, panel_df.loc[mask])
        preds_series.loc[mask] = preds
    return preds_series


def fit_logit_cv(
    train_df: pd.DataFrame,
    candidate_margins: tuple[float, ...] = CANDIDATE_MARGINS_DOLLARS,
    n_folds: int = 5,
    min_trades: int = 100,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> LogitFitResult:
    """Fit one logit-probability logistic regression per horizon with OOF margin selection."""
    cv_cols = ["margin", "contracts", "calls", "mean_cents", "se_cents", "t_stat", "hit_rate"]
    if train_df.empty:
        return LogitFitResult(
            {},
            None,
            _empty_trades(),
            pd.DataFrame(columns=cv_cols),
            oof_p_yes=pd.Series(dtype="float64"),
        )

    folds = make_event_folds(train_df, n_folds=n_folds)
    unique_folds = sorted(folds.unique().tolist())
    oof_p_yes = pd.Series(np.nan, index=train_df.index, dtype="float64")

    if len(unique_folds) >= 2:
        for fold_id in unique_folds:
            tr = train_df[folds != fold_id]
            va = train_df[folds == fold_id]
            for h in horizons:
                va_h = va[va["h"] == h]
                if va_h.empty:
                    continue
                model_h = _fit_horizon_logit(tr[tr["h"] == h])
                preds = _predict_horizon_logit(model_h, va_h)
                oof_p_yes.loc[va_h.index] = preds

    oof_panel = train_df.copy()
    oof_panel["p_yes"] = oof_p_yes

    cv_rows: list[dict[str, Any]] = []
    trades_by_margin: dict[float, pd.DataFrame] = {}
    for margin in candidate_margins:
        trades = select_first_signal(
            oof_panel,
            p_yes_col="p_yes",
            margin=margin,
            round_up=round_up,
            horizons=horizons,
        )
        trades_by_margin[margin] = trades
        summary = summarize_trades(trades)
        cv_rows.append({"margin": margin, **summary})

    cv_table = pd.DataFrame(cv_rows, columns=cv_cols)
    eligible = cv_table[(cv_table["contracts"] >= min_trades) & cv_table["t_stat"].notna()]

    chosen_margin: float | None = None
    if not eligible.empty:
        best_idx = eligible["t_stat"].idxmax()
        chosen_margin = float(eligible.loc[best_idx, "margin"])

    models_by_h = {
        h: _fit_horizon_logit(train_df[train_df["h"] == h])
        for h in horizons
    }
    oof_trades = trades_by_margin[chosen_margin] if chosen_margin is not None else _empty_trades()
    return LogitFitResult(
        models_by_h=models_by_h,
        chosen_margin=chosen_margin,
        oof_trades=oof_trades,
        cv_table=cv_table,
        oof_p_yes=oof_p_yes,
    )


def strategy_logit(
    panel_df: pd.DataFrame,
    models_by_h: dict[int, LogisticRegression | float | None],
    margin: float | None,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Score each horizon with trained price logit models and apply first-signal rule."""
    if panel_df.empty or margin is None:
        return _empty_trades()

    scored = panel_df.copy()
    scored["p_yes"] = predict_logit_by_horizon(
        scored, models_by_h, horizons=horizons
    )
    return select_first_signal(
        scored,
        p_yes_col="p_yes",
        margin=margin,
        round_up=round_up,
        horizons=horizons,
    )


def fit_price_logit_cv(
    train_df: pd.DataFrame,
    candidate_margins: tuple[float, ...] = CANDIDATE_MARGINS_DOLLARS,
    n_folds: int = 5,
    min_trades: int = 100,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> LogitFitResult:
    """Strategy (c) fit: one logit-mid logistic regression per horizon + OOF margin selection."""
    return fit_logit_cv(
        train_df=train_df,
        candidate_margins=candidate_margins,
        n_folds=n_folds,
        min_trades=min_trades,
        round_up=round_up,
        horizons=horizons,
    )


def strategy_price_logit(
    panel_df: pd.DataFrame,
    models_by_h: dict[int, LogisticRegression | float | None],
    margin: float | None,
    round_up: bool = False,
    horizons: tuple[int, ...] = HORIZONS,
) -> pd.DataFrame:
    """Strategy (c) apply: score each horizon with train logit model and apply first-signal rule."""
    return strategy_logit(
        panel_df=panel_df,
        models_by_h=models_by_h,
        margin=margin,
        round_up=round_up,
        horizons=horizons,
    )
