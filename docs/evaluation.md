# Evaluation protocol

How to find out whether a model really beats buy-and-hold.

**Status:** the holdout period is **Decided** and must not change. Everything else on this page is
**Proposed**, based on the research in [literature.md](literature.md).

## Why this matters

Try enough models on the same history and one will win by luck. This is called *backtest
overfitting*. The current training loop invites it: it trains and scores on the same window and
repeats until the model wins often enough.

## Recommended protocol

### 1. Locked holdout

| Period | Use |
|---|---|
| Start of data to 2016-12-31 | Development: training, validation, model choice |
| 2017-01-01 to 2026-12-31 | Locked. Used once, for the final model. |

This gives exactly one unseen 10-year window, matching the goal. The cost is less development
data: about 45 years for MSCI World and 18 for MSCI Europe, but under 14 for the emerging markets
ETF. Results for emerging markets are therefore weak evidence.

**The holdout alone is not enough.** The owner pointed out that this decade was a relatively good
one for stocks, and that a much worse one can follow. One window is also just one sample. The final
verdict therefore always includes the stress check below.

The holdout is not perfectly untouched either: published papers, including some in
[literature.md](literature.md), already cover part of it. Choosing a method because it worked there
leaks a little information.

Alternatives considered:

| Option | For | Against |
|---|---|---|
| Holdout from 2019 | More development data | Under 10 years, so it cannot test the goal directly |
| Single 80/20 split | Easy to understand | One path only, and a different test period per index |

### 2. Walk-forward validation (main method during development)

Train on the past, test on the following years, move forward, repeat. This is how the model would
be used in practice. Proposed settings: expanding training window, 10 years minimum, 2-year test
blocks. Indices with a short history need a smaller minimum.

An earlier version existed for the multi-asset environment and was deleted in `4f5e13f`. View it
with `git show ad52dc1:src/trading_model/methods/walk_forward_validation.py`. It is a useful
reference, but it tests only 1 year out of every 5, so its test blocks leave gaps.

Join the test blocks into one continuous out-of-sample track record and calculate all metrics on it.

### 3. Combinatorial purged cross-validation (overfitting check)

Split the history into groups and test many combinations of them. This gives a distribution of
results instead of a single path, and an estimate of the **probability of backtest overfitting
(PBO)**. Use it when choosing between several variants, not for every experiment.

It trains on data from after the test block, so it checks robustness and does not simulate real use.

### 4. Stress check for bad decades

Bad decades exist in the development data. Rolling 10-year windows up to the end of 2016, using
monthly closing prices without dividends:

| Index | Windows with a loss | Worst window | Largest fall |
|---|---|---|---|
| MSCI World | 26 of 420 | −35 % (1999-02 to 2009-02) | −55 % (2007-10 to 2009-02) |
| MSCI Europe | 52 of 97 | −42 % (1999-03 to 2009-03) | −57 % (2000-08 to 2009-02) |
| Emerging Markets (`EEM`) | 5 of 45 | −9 % (2006-01 to 2016-01) | −62 % (2007-10 to 2009-02) |

The windows overlap, so these are not independent samples.

Report the out-of-sample walk-forward results separately for:

- the falls of 1987, 1990, 2000 to 2002 and 2007 to 2009, as far as the index has data,
- every rolling 10-year window in which buy-and-hold lost money,
- strong rising markets, where a cautious model falls behind.

Proposed rule: a model that meets the goal in the holdout but has a larger maximum drawdown than
buy-and-hold in the 2000 to 2002 or 2007 to 2009 falls does **not** count as a success.

As an additional check, build artificial 10-year histories by reshuffling blocks of real weeks
(*block bootstrap*) from the development data and report how often the model beats buy-and-hold.

### Leakage rules

- **Purge**: drop training samples whose target or feature window overlaps the test block.
- **Embargo**: leave a gap after each test block before training data starts again.
- Fit scalers, autoencoders and feature selection inside each training fold only.
- Use each economic value from its publication date, not from the period it describes.

## Baselines

Every model is compared with all of these, using the same costs:

1. Buy-and-hold
2. Constant mix with the same average investment level as the model. This shows whether the model
   times the market or simply holds less risk.
3. 200-day moving average: invested above, cash below
4. Volatility-timed momentum: more invested after good returns and in calm markets. Nagel (2025)
   shows that a seemingly complex model can be no more than this in disguise.
5. From milestone 3: a simple supervised model, such as logistic regression, and a regime model
   such as the statistical jump model of Shu et al. (2024)

PPO (the reinforcement learning method) must beat the simple methods, not only buy-and-hold.

## What to report for each experiment

- Git commit, config, data end date and random seeds
- Median and range over at least 5 seeds
- Sharpe ratio, final wealth, maximum drawdown, number of trades, total costs, average investment
- Results per walk-forward block, not only the total
- How many variants were tried before this one

- Stress check results, not only the average

The research behind this protocol is listed in [literature.md](literature.md).
