"""Shared fixtures for tests that run without a database."""
import os

# src.utils.database builds its engine at import time. The engine only connects on first use,
# so an unreachable address is enough here.
os.environ["DATABASE_URL"] = "postgresql+psycopg2://unused:unused@localhost:1/unused"

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def make_prices():
    """Build a price table from a list of opening prices."""

    def _make(opens):
        index = pd.bdate_range("2020-01-01", periods=len(opens), name="date")
        return pd.DataFrame({"open": np.array(opens, dtype=float)}, index=index)

    return _make


@pytest.fixture
def random_market():
    """Two years of artificial prices with the columns the preprocessing expects."""
    rng = np.random.default_rng(0)
    index = pd.bdate_range("2015-01-01", periods=520, name="date")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(index))))
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 0.0}, index=index
    )
