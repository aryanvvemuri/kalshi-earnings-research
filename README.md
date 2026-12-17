# Kalshi earnings-call market research

Do prediction markets misprice which words companies will say on earnings calls? This project collects Kalshi's public earnings-mention markets, builds a backtest that avoids look-ahead, and measures whether simple strategies survive fees.

It is research only. It uses public, read-only endpoints and has no login, API key or order placement.

## Results

Profit per contract, after fees and after paying the bid-ask spread. Standard errors (SE) are clustered by earnings call. The test period is April 1 to November 18, 2026.

| Strategy | Contracts | Calls | Profit | SE |
|---|---|---|---|---|
| Always buy No | 4,625 | 324 | −5.0¢ | 0.8¢ |
| Buy No in price ranges that worked in training | 2,610 | 324 | −2.4¢ | 0.9¢ |
| Recalibrated price | 2,887 | 317 | −0.8¢ | 0.9¢ |

**Simple price-based strategies do not make money here.** The second one earned 2.6¢ on the training data it was chosen on, then lost 2.4¢ out of sample.

### Private extension

I also tested a forecasting model that uses past earnings-call transcripts. Its code, features and settings are not in this repository, so the figures below can't be reproduced from it.

- **Against the price-only model:** +3.0¢ per contract (95% CI 1.1¢ to 4.8¢), on contracts with enough transcript history.
- **On its own:** +2.4¢ per contract after fees (95% CI −0.1¢ to 4.8¢), on 1,318 contracts across 298 calls.

The second range includes zero, so this is **not an established profitable strategy**. It is a backtest that assumes every order fills at the quoted price.

## How it works

1. **Collect.** Recent and archived markets come from Kalshi's public API with rate limiting, retries and resumable downloads, and are stored in SQLite.
2. **Estimate call times.** Markets can close days after a call, so using the close time would leak the outcome. The start is estimated from the largest hourly price move across a call's contracts. Calls with no price move are dropped.
3. **Build quotes.** Each contract is priced at 168, 96, 72, 48 and 24 hours before the call, using only quotes already visible then. A second run moves every entry 24 hours earlier as a look-ahead check.
4. **Backtest.** Trades buy at the ask, or at one minus the bid for No. They pay Kalshi's `0.07 × p × (1 − p)` fee and hold to settlement.
5. **Stress test.** The checks resample whole calls, simulate fairly priced markets with correlated outcomes, and estimate statistical power and season drawdowns.

Training data ends before April 1, 2026. Settings are chosen with cross-validation that keeps each call's contracts together.

## Run it

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m kcm.collect markets
uv run python -m kcm.collect candles
uv run python -m kcm.report
```

The tests run offline. The report is written to `data/report.md`. Market data is not included, and results will shift as new markets settle.

## Limitations

- Call times are estimated from prices after the fact. A live strategy would need to know them in advance.
- Quotes are hourly, and the backtest does not check how many contracts were available.
- Contracts on the same call are correlated, so the number of calls matters more than the number of contracts.

## Background

The question and entry schedule follow published research, "NoLBERT Calls It" ([arXiv:2611.41813](https://arxiv.org/abs/2611.41813)). This is an independent implementation.

Not affiliated with Kalshi. Nothing here is financial advice.
