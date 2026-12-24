"""Small end-to-end checks. They show that the parts work together, not that a model is good."""
import pytest

from src.evaluation.buy_and_hold_evaluation import evaluate_buy_and_hold_single_asset
from src.trading_model.feature_engineering import add_basic_features
from src.trading_model.methods import method_reinforcement_traning as training
from src.trading_model.methods.method_helper import (
    create_train_env_asset,
    initialize_model_asset,
    train_on_window_asset,
)
from src.trading_model.methods.method_unsupervised_learning import train_autoencoder

COSTS = {"buy_cost_fixed": 1, "sell_cost_fixed": 1}


def test_autoencoder_adds_one_row_per_day(random_market):
    data = add_basic_features(random_market)
    latent, _ = train_autoencoder(data, latent_dim=3, epochs=1)
    assert list(latent.columns) == ["ae_feat_1", "ae_feat_2", "ae_feat_3"]
    assert latent.index.equals(data.index)


def test_ppo_trains_on_a_small_window(random_market):
    data = add_basic_features(random_market)
    model = initialize_model_asset(data, **COSTS)
    env = create_train_env_asset(data, **COSTS)
    train_on_window_asset(model, env, total_timesteps=100)
    assert model.num_timesteps >= 100
    assert env.envs[0].total_asset > 0
    assert evaluate_buy_and_hold_single_asset(data, **COSTS) != 0


@pytest.mark.xfail(
    raises=TypeError, reason="Known issue 1: the evaluation phase does not pass trading_years"
)
def test_training_loop_reaches_the_end(random_market, monkeypatch):
    class FakeModel:
        def save(self, path):
            pass

    monkeypatch.setattr(training, "initialize_model_asset", lambda *a, **k: FakeModel())
    monkeypatch.setattr(training, "train_on_window_asset", lambda *a, **k: None)
    training.train_asset_until_beat_buy_and_hold(
        random_market,
        "test",
        trading_years=1,
        required_success_rate=0.0,
        total_attempts=1,
        fixed_transactions_cost=True,
        initial_success_threshold=0,
    )
