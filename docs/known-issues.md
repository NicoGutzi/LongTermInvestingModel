# Known issues

Found by reading the code on 2026-12-24. Unless noted under "Tests", confirm an issue with
a test before fixing it. Remove an entry in the branch that fixes it. Numbers are never reused.

## Results are not trustworthy

| # | Issue | Where |
|---|---|---|
| 1 | The evaluation phase calls `get_random_window_for_asset(dates)` without the required `trading_years`. It crashes after 15 wins, before the model is saved. | `method_reinforcement_traning.py` |
| 2 | Model profit is read when training stops, usually in the middle of an episode. It is compared with buy-and-hold over the full 10 years. | `method_reinforcement_traning.py` |
| 3 | Training and scoring use the same window, and the "evaluation phase" keeps training. | Both training scripts |
| 4 | An action of exactly 1.0 (buy with all cash) costs more than the available cash once the fee is added. The order is dropped silently. | `step()` in both environments |
| 5 | Z-scores are calculated over the full history, so training sees the future. | `normalize_macro_data()` |
| 6 | The autoencoder is trained on the full history, including later test periods. | `method_unsupervised_learning.py` |
| 7 | Economic values are used from the date they describe, not from their publication. Worst for the yearly inflation series. | `align_macro_data()` |

## Data and features

| # | Issue | Where |
|---|---|---|
| 8 | Prices, volume, cash and holdings are not scaled. Large numbers dominate the autoencoder and PPO. | `preprocessing.py`, environments |
| 9 | Missing values become 0 **before** the z-score, which distorts mean and spread. | `preprocess_index_data()` |
| 10 | Series that have stopped are forward-filled without a warning. | `align_macro_data()` |
| 11 | Existing dates are never updated. Revisions are missed, and dividend-adjusted `EEM` prices from different downloads do not fit together. | `data_saving.py` |
| 12 | Ingestion logs price errors but still reports success. | `save_raw_data_to_db()`, `get_historical_price_data()` |
| 13 | The autoencoder sees one day at a time. It compresses features but cannot recognise trends by itself. | `method_unsupervised_learning.py` |

Problems with the sources themselves are listed in [data-sources.md](data-sources.md).

## Running the project

| # | Issue | Where |
|---|---|---|
| 15 | `gym` is no longer maintained; its successor is `gymnasium`. It works today only through the `shimmy` adapter. | `requirements.in`, environments |
| 19 | Random seeds are not set, so runs cannot be repeated. | Training scripts |
| 20 | The number of features is fixed at 22 in the multi-asset environment. | `multi_asset_trading_env.py` |
| 21 | On Linux the containers run as root, so files they write to the project folder (models, caches) belong to root. | `docker-compose.yml` |

## Tests

Unit tests in `tests/unit` run without a database. Issues 1, 4 and 5 are confirmed there by tests
marked `xfail`; such a test starts to fail as soon as its issue is fixed, as a reminder to remove
the marker.

The checks in `tests/integration` need a filled database. These are expected to fail even with
correct code:

- `test_macro_indicator_monthly` expects monthly US inflation, but the series is yearly.
- `test_macro_indicator_value_ranges` rejects negative inflation and interest rates, which have
  occurred.
- `test_raw_price_data_daily` knows only two public holidays.
