"""Buy-and-hold is the yardstick for every model, so its numbers are checked by hand."""
import pytest

from src.evaluation.buy_and_hold_evaluation import (
    evaluate_buy_and_hold_multiple_assets,
    evaluate_buy_and_hold_single_asset,
)


def test_fixed_costs(make_prices):
    # (10,000 - 1) / 100 = 99.99 shares, sold at 150 minus 1 fee
    profit = evaluate_buy_and_hold_single_asset(
        make_prices([100, 120, 150]), initial_cash=10_000, buy_cost_fixed=1, sell_cost_fixed=1
    )
    assert profit == pytest.approx(99.99 * 150 - 1 - 10_000)


def test_percentage_costs(make_prices):
    # The buy fee comes on top of the price, the sell fee is taken from the proceeds
    profit = evaluate_buy_and_hold_single_asset(
        make_prices([100, 150]), initial_cash=10_000, buy_cost_pct=0.01, sell_cost_pct=0.01
    )
    assert profit == pytest.approx(10_000 / 101 * 150 * 0.99 - 10_000)


def test_flat_market_loses_exactly_the_fees(make_prices):
    profit = evaluate_buy_and_hold_single_asset(
        make_prices([100, 100]), initial_cash=10_000, buy_cost_fixed=1, sell_cost_fixed=1
    )
    assert profit == pytest.approx(-2)


def test_multiple_assets_split_the_cash_equally(make_prices):
    # 5,000 each: one doubles, one stays flat, two fees per asset
    profit = evaluate_buy_and_hold_multiple_assets(
        {"a": make_prices([100, 200]), "b": make_prices([50, 50])},
        initial_cash=10_000,
        buy_cost_fixed=1,
        sell_cost_fixed=1,
    )
    assert profit == pytest.approx((4_999 * 2 - 1) + (4_999 - 1) - 10_000)
