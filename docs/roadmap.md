# Roadmap

The order is deliberate: an honest measurement comes before better models. Numbers in brackets
refer to [known-issues.md](known-issues.md).

**Status: Proposed.** Current milestone: **0**.

## Milestone 0: The project runs

- [x] Docker works on the laptop
- [ ] Docker works on the training PC, including the GPU (`docker-compose.gpu.yml` is prepared)
- [ ] First full data download with a FRED key
- [x] Pinned dependencies, `.dockerignore`, database health check
- [x] Source code mounted for development, models saved outside the container
- [x] Unit tests that need no database

**Done when** tests pass on the laptop and `torch.cuda.is_available()` is true on the training PC.

## Milestone 1: Reliable data

- [ ] Replace yearly and stopped series, add the first candidates from
      [data-sources.md](data-sources.md) (10)
- [ ] Store publication dates (7)
- [ ] Decide on total return prices and check for bad values
- [ ] Ingestion fails visibly and handles revisions (11, 12)

**Done when** a test proves that no feature uses a value before its publication date.

## Milestone 2: Honest backtest without ML

- [ ] Weekly environment with five position levels, costs and interest on cash (4)
- [ ] Metrics and walk-forward validation from [evaluation.md](evaluation.md) (2, 3)
- [ ] Baselines: buy-and-hold, constant mix, 200-day average, volatility-timed momentum
- [ ] Stress check for bad decades
- [x] Holdout confirmed by the owner
- [ ] Holdout blocked in the code

**Done when** hand-calculated examples match, and an "always 100 %" strategy gives exactly the
buy-and-hold result.

## Milestone 3: Simple ML

- [ ] Features scaled inside each training fold (5, 8, 9)
- [ ] Logistic regression, then one tree-based model and the statistical jump model
      ([literature.md](literature.md))
- [ ] Experiment log with seeds and number of variants (19)

**Done when** there is a clear answer on whether simple ML beats the baselines out of sample.

## Milestone 4: Reinforcement learning

- [ ] Move from `gym` to `gymnasium` (15)
- [ ] PPO without the autoencoder, then with it, to see whether it helps (1, 6, 13)
- [ ] Combinatorial purged cross-validation for the final candidates

**Done when** PPO has been compared with all earlier methods under the same rules.

## Milestone 5: Final test

- [ ] Fix model, features and settings, then run the holdout **once**
- [ ] Write down the result, whether good or bad

## Milestone 6: Weekly report

- [ ] One command updates the data and writes the report described in
      [requirements.md](requirements.md)

## Later

- Tax analysis for Germany
- Results in EUR
- Portfolio across indices
- Recurrent or transformer-based policy networks
- Dashboard
