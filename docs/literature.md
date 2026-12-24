# Literature

Papers that shape this project. "Read" says how much was checked, so that nobody relies on more
than was verified. Do not commit PDFs: the repository is public.

## Can an index be timed?

| Paper | Main point for us | Limits | Read |
|---|---|---|---|
| [Shu, Yu and Mulvey (2024)](https://arxiv.org/abs/2402.05272), *Downside Risk Reduction Using Regime-Switching Signals* | Closest to our goal. Switches between index and cash using only risk and return features of the index. S&P 500, 1990 to 2023, 0.1 % cost per trade: Sharpe 0.68 against 0.48, largest fall −27 % against −55 %, return 11.2 % against 10.2 % a year. | Daily decisions. Covers most of our holdout. | Abstract, features, results, conclusion |
| [Pinelis and Ruppert (2020)](https://arxiv.org/abs/2003.00656), *Machine Learning Portfolio Allocation* | Random forests on macro data and volatility decide between US stocks and cash. Better risk-adjusted return and smaller falls than buy-and-hold, 1989 to 2019. | US only, monthly | Abstract, data, parts of the results |
| [Kelly, Malamud and Zhou (2024)](https://doi.org/10.1111/jofi.13298), *The Virtue of Complexity in Return Prediction* | Argues that very large models predict market returns better than small ones. | Disputed, see next row | Abstract, introduction |
| [Nagel (2025)](https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf), *Seemingly Virtuous Complexity in Return Prediction* | Reply to the paper above: with short training windows, the complex model is only volatility-timed momentum and learns nothing from the predictors. | Working paper | Abstract, introduction |
| [Predicting Market Troughs (2025)](https://arxiv.org/abs/2509.05922) | Good statistical accuracy in detecting market lows, yet the test strategy had drawdowns above 100 % for some holding periods. Accuracy is not profit. | Needs options data that is not free | Conclusion, parts of the backtest |

## Which data helps?

| Paper | Main point for us | Read |
|---|---|---|
| [Goyal, Welch and Zafirov (2024)](https://doi.org/10.1093/rfs/hhae044), *A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction* | Tests 46 published predictors. More than a third of the 29 newer ones no longer work even in-sample, and half of the rest do poorly out-of-sample. Only a few hold up. | Abstract via search |
| [Moskowitz, Ooi and Pedersen (2012)](https://papers.ssrn.com/abstract=2089463), *Time Series Momentum* | Returns of the past 12 months predict the following months across 58 futures, including stock indices. | Abstract via search |
| [Favara et al. (2016)](https://www.federalreserve.gov/econresdata/notes/feds-notes/2016/recession-risk-and-the-excess-bond-premium-20160408.html), Federal Reserve note | The excess bond premium helps to predict recessions within 12 months. It does not test stock returns. | Excerpts via search |

## How to test fairly?

| Paper | Main point for us | Read |
|---|---|---|
| [Arian, Norouzi and Seco (2024)](https://doi.org/10.1016/j.knosys.2024.112477), *Backtest Overfitting in the Machine Learning Era* | In a synthetic setting, combinatorial purged cross-validation gave a lower probability of overfitting than walk-forward. Read in full before implementing it. | Summaries only |
| [Gort et al. (2022)](https://arxiv.org/abs/2209.05559), *Deep Reinforcement Learning for Cryptocurrency Trading* | Rejects reinforcement learning agents whose probability of overfitting is above 10 %. Limits: 10 cryptocurrencies, 5-minute data, about 2 months of testing. | Abstract, parts of the text |
| López de Prado (2018), *Advances in Financial Machine Learning* | Origin of purging, embargo and combinatorial purged cross-validation | Not read |

## What follows for this project

1. Reducing large falls is more realistic than predicting returns. This supports the two-level goal
   in [requirements.md](requirements.md).
2. Trend and volatility of the index itself come first. They need no extra data source.
3. Use few economic series with a clear reason. Most published predictors fail on new data.
4. A complex model must beat volatility-timed momentum, otherwise the complexity adds nothing.

Published results are often better than what can be repeated later. Treat the numbers above as a
hint and not as a target.
