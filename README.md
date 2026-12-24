# LongTermInvestingModel

A learning project with one clear question: **can a machine learning model beat buy-and-hold on a
stock index over 10 years, after costs and with risk considered?**

The model gives a weekly recommendation for how much to invest in an index and how much to keep in
cash. It is a decision aid and never trades by itself.

> **Status: early development.** The pipeline from data to training exists, but the evaluation has
> known errors and there are no valid results yet. See [known issues](docs/known-issues.md) and the
> [roadmap](docs/roadmap.md).

## Goal

| Level | Compared with buy-and-hold, on unseen data |
|---|---|
| Minimum | Better return per unit of risk (Sharpe ratio) |
| Main | Also more final wealth, without a larger maximum drawdown |

Indices: MSCI World, Emerging Markets and MSCI Europe, with one model each. The full rules are in
the [requirements](docs/requirements.md).

## How it works

1. **Collect**: prices from Yahoo Finance and economic data from FRED, stored in PostgreSQL.
2. **Prepare**: align all data to trading days, mark missing values, calculate features.
3. **Learn**: an autoencoder compresses the features, then a reinforcement learning agent (PPO)
   learns when to buy and sell.
4. **Compare**: measure the result against buy-and-hold.

Simple rules and classic ML models will be added as baselines before the reinforcement learning
part is developed further.

## Quick start

You need Docker and a free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html).

```powershell
git clone https://github.com/NicoGutzi/LongTermInvestingModel.git
cd LongTermInvestingModel
Copy-Item .env.example .env   # then fill in the values
docker compose build
docker compose up -d db pgadmin
docker compose run --rm data_ingest
docker compose run --rm training python scripts/single_asset_trading_model.py
```

Details, GPU use and debugging: [setup guide](docs/setup.md).

## Documentation

| Document | Contents |
|---|---|
| [Requirements](docs/requirements.md) | Goal, strategy rules, costs, success criteria |
| [Evaluation](docs/evaluation.md) | How models are tested fairly |
| [Data sources](docs/data-sources.md) | Current data, its problems, and candidates |
| [Literature](docs/literature.md) | Papers behind the method and what follows from them |
| [Setup](docs/setup.md) | Installation and commands |
| [Architecture](docs/architecture.md) | How the code works today |
| [Known issues](docs/known-issues.md) | Errors found so far |
| [Roadmap](docs/roadmap.md) | Milestones |
| [Decisions](docs/decisions.md) | What was decided and why |
| [CLAUDE.md](CLAUDE.md) | Instructions for Claude Code |

## Disclaimer

This is a personal learning project and not investment advice.

This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of
St. Louis.
