# Architecture

Describes the code **as it is today**. The target is in [requirements.md](requirements.md), known
errors are in [known-issues.md](known-issues.md).

## Data flow

```text
Yahoo Finance ─┐
               ├─> scripts/data_ingest.py ─> PostgreSQL
FRED ──────────┘                                 │
                                                 v
                          src/trading_model/preprocessing.py
                          (join, forward-fill, flags, z-score, features)
                                                 │
                      ┌──────────────────────────┴───────────┐
                      v                                      v
  scripts/single_asset_trading_model.py   scripts/multi_asset_trading_model.py
  autoencoder, then one PPO per index     one PPO for all indices
                      │                                      │
                      └────────> compare with buy-and-hold <─┘
                                 src/evaluation/
```

## Modules

| Path | Purpose |
|---|---|
| `configs/config.yaml` | Tickers and FRED series. `index_weights` and `inception_date` are unused. |
| `src/data_handling/data_requests/` | Downloads from Yahoo Finance and FRED |
| `src/data_handling/data_saving.py` | Writes new rows to the database, skips existing dates |
| `src/models/base.py` | Database tables (SQLAlchemy), not ML models |
| `src/trading_model/preprocessing.py` | Builds one feature table per index |
| `src/trading_model/feature_engineering.py` | Daily return, 20-day average, 20-day volatility |
| `src/trading_model/trading_environments/` | `gym` environments for one and for several assets |
| `src/trading_model/methods/method_unsupervised_learning.py` | Autoencoder, adds 5 columns `ae_feat_1` to `ae_feat_5` |
| `src/trading_model/methods/method_reinforcement_traning.py` | Single-asset training loop (typo in the file name) |
| `src/trading_model/methods/method_helper.py` | Random windows, environment and model creation |
| `src/evaluation/buy_and_hold_evaluation.py` | Buy-and-hold profit |
| `tests/unit/` | Tests without a database |
| `tests/integration/` | Data checks against a filled database |
| `alembic/` | Configured, but without migrations. `database.init_db()` creates the tables. |

Leftovers from an earlier CSV design, which fail on import because of missing constants:
`src/features/feature_engineering.py` and `src/data_handling/clean_data.py`.

## Database

| Table | Key | Contents |
|---|---|---|
| `indices` | `id` | Name and Yahoo ticker |
| `raw_price_data` | `id`, unique `index_id` + `date` | Open, high, low, close, volume |
| `macro_indicators` | `country` + `date` + `metric` | One value per date |

`macro_indicators` has no publication date, which is needed to prevent look-ahead.

## Single-asset environment

| | Today | Target |
|---|---|---|
| Decision | Daily | Weekly |
| Action | A number from -1 to 1: share of cash to spend, or share of holdings to sell | Target position 0, 25, 50, 75 or 100 % |
| Price | Open | Close |
| Costs | 1 per order | 1 per order plus about 0.1 % spread |
| Cash | No interest | Money market rate |
| Observation | Cash, holdings and all feature columns, mostly unscaled | Scaled features |
| Reward | 15-day log return minus 0.1 × drawdown in that window | To be decided by experiment |

## Training loop

1. Pick a random window: 10 years for single-asset, 5 years for multi-asset.
2. Train PPO on it for about 50,000 steps.
3. Compare the profit with buy-and-hold **on the same window**.
4. After 15 wins, continue until at least 60 % of at least 10 further windows are won.

This loop does not measure whether a model works on new data. It will be replaced by the
[evaluation protocol](evaluation.md).
