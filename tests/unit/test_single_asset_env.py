import numpy as np
import pytest

from src.trading_model import SingleAssetTradingEnv


def act(value):
    return np.array([value], dtype=np.float32)


@pytest.fixture
def env(make_prices):
    return SingleAssetTradingEnv(
        make_prices([100, 110, 120, 130]), initial_cash=10_000, buy_cost_fixed=1, sell_cost_fixed=1
    )


def test_buying_half(env):
    env.step(act(0.5))
    assert env.holdings == pytest.approx(50)
    assert env.cash == pytest.approx(10_000 - 5_000 - 1)
    assert env.total_asset == pytest.approx(4_999 + 50 * 110)


def test_selling_everything(env):
    env.step(act(0.5))
    env.step(act(-1.0))
    assert env.holdings == pytest.approx(0)
    assert env.cash == pytest.approx(4_999 + 50 * 110 - 1)


def test_holding_costs_nothing(env):
    env.step(act(0.0))
    assert env.total_asset == pytest.approx(10_000)
    assert env.trade_log == []


def test_episode_ends_at_the_last_date(env):
    done_flags = [env.step(act(0.0))[2] for _ in range(3)]
    assert done_flags == [False, False, True]


@pytest.mark.xfail(reason="Known issue 4: the order is dropped because the fee exceeds the cash")
def test_buying_with_all_cash(env):
    env.step(act(1.0))
    assert env.holdings == pytest.approx(99.99)
