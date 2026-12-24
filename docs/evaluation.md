# Evaluation protocol

How to find out whether a model really beats buy-and-hold.

**Status: Proposed.** The owner asked for the options to be compared, based on research. This
page is the recommended starting point. The holdout dates must be confirmed before the first real
training run and must not change afterwards.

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

One 10-year window is also just one sample. Always report it together with the results from
step 2.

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
4. From milestone 3: a simple supervised model, such as logistic regression

PPO (the reinforcement learning method) must beat the simple methods, not only buy-and-hold.

## What to report for each experiment

- Git commit, config, data end date and random seeds
- Median and range over at least 5 seeds
- Sharpe ratio, final wealth, maximum drawdown, number of trades, total costs, average investment
- Results per walk-forward block, not only the total
- How many variants were tried before this one

## Research behind this

| Source | Relevant point | How it was checked |
|---|---|---|
| [Arian, Norouzi and Seco (2024)](https://doi.org/10.1016/j.knosys.2024.112477), *Knowledge-Based Systems* | In a synthetic setting, combinatorial purged cross-validation gave a lower probability of overfitting than walk-forward. | Secondary summaries only |
| [Gort et al. (2022)](https://arxiv.org/abs/2209.05559) | Tests reinforcement learning agents for overfitting and rejects those above a 10 % probability. Less overfitted agents did better in the test period. | Abstract and parts of the text. Limits: 10 cryptocurrencies, 5-minute data, about 2 months of testing. |
| López de Prado (2018), *Advances in Financial Machine Learning* | Origin of purging, embargo and combinatorial purged cross-validation | Cited in the sources above, book not read |

Both settings differ from ours, which is weekly decisions on a stock index over 10 years. The
papers support the method, not an expected result. Read the first paper in full before implementing step 3.
