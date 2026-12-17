"""Run end-to-end backtests and Monte Carlo diagnostics and write data/report.md."""

from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from kcm.backtest import (
    fit_no_buckets,
    fit_price_logit_cv,
    split_by_call_date,
    strategy_always_no,
    strategy_no_buckets,
    strategy_price_logit,
    summarize_trades,
)
from kcm.db import DEFAULT_DB_PATH, connect
from kcm.montecarlo import bootstrap_ci, drawdown, null_test, power
from kcm.panel import load_panel_from_db

DEFAULT_REPORT_PATH = Path("data/report.md")


def _fmt_num(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "nan"
    return f"{value:.{digits}f}"


def _fmt_pct(value: float, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "nan"
    return f"{100.0 * value:.{digits}f}%"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def evaluate_shift(
    conn: sqlite3.Connection,
    extra_shift_hours: int,
    round_up_fee: bool = False,
) -> dict[str, Any]:
    """Run all three baseline strategies across splits for a given `extra_shift_hours`."""
    call_times_df, panel_df = load_panel_from_db(conn, extra_shift_hours=extra_shift_hours)
    splits = split_by_call_date(panel_df)
    train_df, test_df, fresh_df = splits["train"], splits["test"], splits["fresh"]

    min_bucket_trades = 20 if len(train_df) >= 200 else 5
    chosen_buckets = fit_no_buckets(
        train_df,
        min_bucket_trades=min_bucket_trades,
        round_up=round_up_fee,
    )
    logit_fit = fit_price_logit_cv(train_df, round_up=round_up_fee)

    strategy_trades: dict[str, dict[str, pd.DataFrame]] = {
        "(a) always No": {
            "train": strategy_always_no(train_df, round_up=round_up_fee),
            "test": strategy_always_no(test_df, round_up=round_up_fee),
            "fresh": strategy_always_no(fresh_df, round_up=round_up_fee),
        },
        "(b) No price buckets": {
            "train": strategy_no_buckets(train_df, chosen_buckets, round_up=round_up_fee),
            "test": strategy_no_buckets(test_df, chosen_buckets, round_up=round_up_fee),
            "fresh": strategy_no_buckets(fresh_df, chosen_buckets, round_up=round_up_fee),
        },
        "(c) price-only logit": {
            "train": logit_fit.oof_trades,
            "test": strategy_price_logit(
                test_df, logit_fit.models_by_h, logit_fit.chosen_margin, round_up=round_up_fee
            ),
            "fresh": strategy_price_logit(
                fresh_df, logit_fit.models_by_h, logit_fit.chosen_margin, round_up=round_up_fee
            ),
        },
    }

    # (b) picks its buckets on the same train trades it is scored on; (c) train is out of fold.
    split_labels = {("(b) No price buckets", "train"): "train (in-sample)",
                    ("(c) price-only logit", "train"): "train (out of fold)"}
    summary_rows: list[list[str]] = []
    for strat_name, by_split in strategy_trades.items():
        for split_name in ("train", "test", "fresh"):
            s = summarize_trades(by_split[split_name])
            summary_rows.append(
                [
                    strat_name,
                    split_labels.get((strat_name, split_name), split_name),
                    str(s["contracts"]),
                    str(s["calls"]),
                    _fmt_num(s["mean_cents"], 2),
                    _fmt_num(s["se_cents"], 2),
                    _fmt_num(s["t_stat"], 2),
                    _fmt_pct(s["hit_rate"], 1),
                ]
            )

    return {
        "extra_shift_hours": extra_shift_hours,
        "n_events": int(len(call_times_df)),
        "panel_rows": int(len(panel_df)),
        "chosen_buckets": chosen_buckets,
        "logit_fit": logit_fit,
        "strategy_trades": strategy_trades,
        "summary_rows": summary_rows,
    }


def build_report_markdown(
    conn: sqlite3.Connection,
    round_up_fee: bool = False,
    n_sim: int = 5000,
    seed: int = 42,
) -> str:
    """Execute the full research pipeline and format a Markdown report."""
    sections: list[str] = [
        "# Kalshi Earnings-Mention Baselines",
        "",
        f"Fee mode: `{'ceil(0.07*p*(1-p) to 1c)' if round_up_fee else '0.07*p*(1-p) exact'}`",
        "",
    ]

    shift_0 = evaluate_shift(conn, extra_shift_hours=0, round_up_fee=round_up_fee)
    shift_24 = evaluate_shift(conn, extra_shift_hours=24, round_up_fee=round_up_fee)

    headers = ["Strategy", "Split", "Contracts", "Calls", "Mean (c)", "SE (c)", "t-stat", "Hit rate"]

    for res in (shift_0, shift_24):
        shift = res["extra_shift_hours"]
        margin_str = (
            f"{res['logit_fit'].chosen_margin * 100:.0f}c"
            if res["logit_fit"].chosen_margin is not None
            else "none (>=100 trades unmet)"
        )
        bucket_str = (
            ", ".join(f"[{lo:.1f},{hi:.1f})" for lo, hi in res["chosen_buckets"])
            if res["chosen_buckets"]
            else "none"
        )
        sections.extend(
            [
                f"## Backtest (`extra_shift_hours = {shift}`)",
                "",
                f"- Events: {res['n_events']} | Panel rows: {res['panel_rows']}",
                f"- Train No buckets: {bucket_str}",
                f"- Train logit OOF chosen margin: {margin_str}",
                "",
                _markdown_table(headers, res["summary_rows"]),
                "",
            ]
        )

        cv_tbl = res["logit_fit"].cv_table
        if not cv_tbl.empty:
            cv_rows = [
                [
                    f"{row['margin'] * 100:.0f}c",
                    str(int(row["contracts"])),
                    str(int(row["calls"])),
                    _fmt_num(row["mean_cents"], 2),
                    _fmt_num(row["se_cents"], 2),
                    _fmt_num(row["t_stat"], 2),
                    _fmt_pct(row["hit_rate"], 1),
                ]
                for _, row in cv_tbl.iterrows()
            ]
            sections.extend(
                [
                    f"### Strategy (c) Train 5-Block OOF Margin Search (`extra_shift_hours = {shift}`)",
                    "",
                    _markdown_table(
                        ["Margin", "Contracts", "Calls", "Mean (c)", "SE (c)", "t-stat", "Hit rate"],
                        cv_rows,
                    ),
                    "",
                ]
            )

    # Monte Carlo diagnostics on extra_shift_hours = 0 test split (and fallback to always No if sparse)
    sections.append("## Monte Carlo Diagnostics (`extra_shift_hours = 0`, Test Split)")
    sections.append("")
    sections.append(
        "The fair-market table asks whether mid prices are unbiased, not whether a strategy makes money: "
        "a loss smaller than trading costs still gives a low P(sim>=obs)."
    )
    sections.append("")

    for strat_name in ("(a) always No", "(b) No price buckets", "(c) price-only logit"):
        trades = shift_0["strategy_trades"][strat_name]["test"]
        sections.append(f"### {strat_name}")
        sections.append("")
        if trades.empty:
            sections.append("No trades in test split.")
            sections.append("")
            continue

        ci = bootstrap_ci(trades, n_sim=n_sim, seed=seed)
        null_res = null_test(trades, n_sim=n_sim, round_up_fee=round_up_fee, seed=seed)
        pwr_df = power(trades, n_sim=n_sim, seed=seed)
        dd = drawdown(trades, n_sim=n_sim, seed=seed)

        sections.append(
            f"- Bootstrap 95% CI (whole-call resample, {ci['n_calls']} calls, "
            f"{ci['n_contracts']} contracts): mean = {_fmt_num(ci['mean_cents'], 2)}c, "
            f"CI = [{_fmt_num(ci['ci_low'], 2)}c, {_fmt_num(ci['ci_high'], 2)}c]"
        )
        sections.append("")

        null_rows = [
            [
                f"{rho:.1f}",
                _fmt_num(vals["expected_null_mean_cents"], 2),
                _fmt_num(vals["mean_cents"], 2),
                _fmt_num(vals["std_cents"], 2),
                _fmt_num(vals["p05_cents"], 2),
                _fmt_num(vals["p95_cents"], 2),
                _fmt_num(vals["observed_mean_cents"], 2),
                _fmt_num(vals["p_value"], 4),
            ]
            for rho, vals in null_res.items()
        ]
        sections.append(
            _markdown_table(
                ["rho", "Theory Mean (c)", "Sim Mean (c)", "Sim SD (c)", "p05 (c)", "p95 (c)", "Obs (c)", "P(sim>=obs)"],
                null_rows,
            )
        )
        sections.append("")

        pwr_rows = [
            [
                f"{row['edge_cents']:.1f}c",
                str(int(row["n_calls"])),
                _fmt_pct(row["power"], 1),
            ]
            for _, row in pwr_df.iterrows()
        ]
        sections.append(_markdown_table(["True Edge", "N Calls", "Power (1-sided 5%)"], pwr_rows))
        sections.append("")

        sections.append(
            f"- 120-call season drawdown ($1,000 start, 10 contracts/trade): "
            f"median end = ${_fmt_num(dd['median_end_bankroll'], 2)}, "
            f"5th pct end = ${_fmt_num(dd['p05_end_bankroll'], 2)}, "
            f"P(loss) = {_fmt_pct(dd['prob_loss'], 1)}, "
            f"median max DD = ${_fmt_num(dd['median_max_drawdown_dollars'], 2)} "
            f"({_fmt_pct(dd['median_max_drawdown_pct'], 1)}), "
            f"95th pct max DD = ${_fmt_num(dd['p95_max_drawdown_dollars'], 2)} "
            f"({_fmt_pct(dd['p95_max_drawdown_pct'], 1)})"
        )
        sections.append("")

    # Also summarize rounded-up fee sensitivity on shift = 0
    shift_0_ceil = evaluate_shift(conn, extra_shift_hours=0, round_up_fee=True)
    sections.extend(
        [
            "## Rounded-Up Cent Fee Sensitivity (`extra_shift_hours = 0`)",
            "",
            _markdown_table(headers, shift_0_ceil["summary_rows"]),
            "",
        ]
    )

    return "\n".join(sections)


def generate_report(
    db_path: str | Path = DEFAULT_DB_PATH,
    out_path: str | Path = DEFAULT_REPORT_PATH,
    round_up_fee: bool = False,
    n_sim: int = 5000,
    seed: int = 42,
) -> str:
    """Connect to SQLite, build report markdown, write `out_path`, and return the markdown."""
    conn = connect(db_path)
    try:
        report_md = build_report_markdown(
            conn,
            round_up_fee=round_up_fee,
            n_sim=n_sim,
            seed=seed,
        )
    finally:
        conn.close()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report_md, encoding="utf-8")
    return report_md


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m kcm.report`."""
    parser = argparse.ArgumentParser(description="Run Kalshi call-market baselines and write report.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite database.")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_PATH), help="Output markdown report path.")
    parser.add_argument(
        "--round-up-fee",
        action="store_true",
        help="Round fee up to the next cent as the primary table.",
    )
    parser.add_argument("--n-sim", type=int, default=5000, help="Number of Monte Carlo simulations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args(argv)

    md = generate_report(
        db_path=args.db,
        out_path=args.out,
        round_up_fee=args.round_up_fee,
        n_sim=args.n_sim,
        seed=args.seed,
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
