import numpy as np
import pandas as pd
import pytest

from src.trading_model.feature_engineering import add_basic_features
from src.trading_model.preprocessing import (
    add_missingness_flags,
    align_macro_data,
    normalize_macro_data,
)


def test_monthly_values_are_carried_forward():
    monthly = pd.DataFrame(
        {"value": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-01", "2020-02-01"])
    )
    days = pd.to_datetime(["2019-12-31", "2020-01-15", "2020-02-03"])
    aligned = align_macro_data(monthly, days)["value"]
    assert np.isnan(aligned.iloc[0])
    assert aligned.iloc[1:].tolist() == [1.0, 2.0]


def test_missing_values_are_flagged():
    df = add_missingness_flags(pd.DataFrame({"rate": [np.nan, 3.0]}), ["rate"])
    assert df["rate_flag"].tolist() == [1, 0]
    assert df["rate"].tolist() == [0.0, 3.0]


def test_price_features_do_not_see_the_future(random_market):
    full = add_basic_features(random_market)
    only_past = add_basic_features(random_market.iloc[:300])
    pd.testing.assert_frame_equal(full.iloc[:300], only_past, check_freq=False)


@pytest.mark.xfail(reason="Known issue 5: mean and spread are calculated over the full history")
def test_scaling_does_not_see_the_future():
    values = pd.DataFrame({"rate": np.arange(100, dtype=float)})
    full = normalize_macro_data(values.copy(), ["rate"])
    only_past = normalize_macro_data(values.iloc[:50].copy(), ["rate"])
    pd.testing.assert_frame_equal(full.iloc[:50], only_past)
