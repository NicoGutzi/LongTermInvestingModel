# LongTermInvestingModel

Learning project: train a model that gives a **weekly position recommendation** for a stock
index and beats buy-and-hold on that index over 10 years, after costs and with risk considered.
It is a decision aid. It never places orders.

## Read before you work

| Task touches | Read first |
|---|---|
| Goal, strategy rules, costs, success criteria | [docs/requirements.md](docs/requirements.md) |
| Training, splits, metrics, comparing models | [docs/evaluation.md](docs/evaluation.md) |
| Data sources, features, database | [docs/data-sources.md](docs/data-sources.md) |
| Choosing a method or feature | [docs/literature.md](docs/literature.md) |
| Running anything | [docs/setup.md](docs/setup.md) |
| Existing code | [docs/architecture.md](docs/architecture.md) and [docs/known-issues.md](docs/known-issues.md) |
| Continuing earlier work | [docs/handoff.md](docs/handoff.md) |
| What to do next | [docs/roadmap.md](docs/roadmap.md) |
| Why something is the way it is | [docs/decisions.md](docs/decisions.md) |

The docs mark each rule as **Decided** (owner's decision, do not change without asking) or
**Proposed** (a default nobody has confirmed). If a task depends on a proposed or missing rule,
ask instead of guessing, then record the answer in `docs/decisions.md`.

The code does not implement the requirements yet. Where they differ, the requirements describe
the target and the code describes today. Say which one you mean.

## Hard rules

1. **No automated trading.** No broker integration, no order placement.
2. **No look-ahead.** A decision at time *t* uses only what was published by *t*. Fit scalers,
   autoencoders and every other transformation on training data only.
3. **Never touch the locked holdout** during development: no training, tuning, plotting or
   summary statistics. See `docs/evaluation.md`.
4. **Compare like with like.** Strategy and buy-and-hold use the same dates, prices, costs and
   starting capital, over the full window.
5. **Report honestly.** Give results for all seeds and all variants tried, including failures.
   Never present an in-sample result as evidence that a model works.
6. **No secrets in Git.** The repository is public. Never read or print `.env`; use
   `.env.example`. Do not commit downloaded market data, databases or trained models.

## Machines

- **Laptop** (Windows 11, 13 GB RAM, no NVIDIA GPU): write code, unit tests, tiny smoke runs.
- **Training PC** (Linux, 30 GB RAM, RTX 4070 SUPER with 12 GB): all real training.

Check which machine you are on before you train. Do not start long training on the laptop; give the
owner the command for the training PC.
Stable-Baselines3 falls back to CPU silently when CUDA is missing, so check the logged device.

## Commands

Everything runs in Docker, from the repository root. The commands are the same in PowerShell and
Bash, except for `tools/verify.sh`, which needs Git Bash on Windows:

```bash
tools/verify.sh                        # must pass before work counts as done
tools/verify.sh full                   # also builds the image, before a pull request
docker compose build tests             # after changing requirements.txt or the Dockerfile
docker compose run --rm tests          # unit tests, no database or .env needed
docker compose up -d                   # PostgreSQL and pgAdmin only
docker compose run --rm data_ingest
docker compose run --rm data_checks    # checks a filled database
docker compose run --rm training       # training PC only
```

- The project folder is mounted into the container. Code changes need no rebuild.
- Add packages to `requirements.in`, then regenerate `requirements.txt` as described in
  `docs/setup.md`. Never edit `requirements.txt` by hand.
- Tests marked `xfail` document known issues. When you fix one, remove the marker and the entry in
  `docs/known-issues.md`.

## Code conventions

- Python 3.11, type hints on public functions, docstrings that explain why.
- Code, comments, docs and commit messages in English.
- Tunable values belong in `configs/config.yaml`, not in the code.
- Use `src/utils/logger.py` instead of `print`.
- Active packages are `src/data_handling`, `src/trading_model`, `src/evaluation`, `src/models`
  (SQLAlchemy tables, not ML models) and `src/utils`. `src/features` and
  `src/data_handling/clean_data.py` are leftovers and do not run.
- Every bug fix in environments, costs or evaluation needs a unit test with hand-calculated
  numbers in `tests/unit`, which runs without a database.

## Git workflow

- Never commit to `main`. One branch per topic: `feat/…`, `fix/…`, `docs/…`, `exp/…`.
- Ask before every push. The owner reviews and merges pull requests.
- Update the affected docs in the same branch as the code.

## Working with the owner

- Reply in German. Repository content stays in English.
- The owner is learning ML. Explain new terms in a sentence and say why a method fits.
- Prefer the simplest method that answers the question. A complex model has to beat the simple
  baselines before it earns its place.
