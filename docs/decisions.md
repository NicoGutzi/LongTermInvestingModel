# Decision log

Newest entries first. Add an entry when the owner decides something that affects the goal, the
method or the setup. Do not rewrite old entries; add a new one that replaces them.

## Open

| Question | Proposal | Needed before |
|---|---|---|
| Validation during development | Walk-forward, overfitting check and stress check, see [evaluation.md](evaluation.md) | Milestone 2 |
| First set of features | About 10, see [data-sources.md](data-sources.md) | Milestone 1 |
| Total return source for MSCI World | Kenneth French "Developed" from 1990, or a manual MSCI download | Milestone 1 |
| Results in EUR as well | Data currency first, EUR later | Milestone 6 |

## 2026-12-30: Working with coding agents

| Topic | Decision | Reason |
|---|---|---|
| Instructions | `AGENTS.md`, included by `CLAUDE.md` | Claude Code and Codex read the same text |
| Checks | `tools/verify.sh`, also run on GitHub for every pull request | One command decides whether work is done |
| Current state | `docs/handoff.md` | The next session or computer can continue without the chat |

## 2026-12-24: Technical setup

| Topic | Decision | Reason |
|---|---|---|
| PyTorch | CPU build on the laptop, CUDA build of the same version on the training PC | The CUDA build is several GB larger and useless without an NVIDIA GPU |
| Dependencies | Every version fixed in `requirements.txt`, generated from `requirements.in` | Unpinned packages had already broken the project: SQLAlchemy 2.1 changed its default PostgreSQL driver |
| Source code | Mounted into the container | No rebuild after code changes, trained models stay on the computer |
| Tests | Unit tests run without a database, database checks are separate | Fast feedback on the laptop |

## 2026-12-24: Holdout period

| Topic | Decision | Reason |
|---|---|---|
| Holdout | 2017-01-01 to 2026-12-31 stays locked until the final test | Exactly one unseen 10-year window, matching the goal |
| Bad decades | The holdout was a relatively good period, so results must also be judged on bad ones | Owner's concern: a much worse decade can follow |

## 2026-12-24: Project scope and setup

| Topic | Decision | Reason |
|---|---|---|
| Purpose | Signals as decision support, no automated trading | Owner's goal |
| Success | Two levels: better Sharpe ratio first, then also more wealth without a larger drawdown | It is uncertain whether the full goal is reachable |
| Scope | One model per index | Easier to understand and test |
| Frequency | Weekly | Middle ground between noise and reaction time |
| Positions | 0, 25, 50, 75, 100 %, rest in cash | Easy to follow as a recommendation |
| Costs | 1 per order plus about 0.1 % spread, interest on cash, no taxes at first | Realistic without too much complexity |
| Methods | Simple baselines and classic ML before PPO | Shows whether complexity pays off |
| Data | Free sources only, API keys are fine | Budget |
| Storage | Keep PostgreSQL | Owner's choice |
| Environment | Docker on both machines | One setup everywhere, fits PostgreSQL |
| Machines | Laptop for code and small tests, training on a separate PC with an NVIDIA GPU | The laptop is too weak |
| Output | Weekly report as a file | Simple and sufficient |
| Language | Repository in English | Consistent with the existing code |
| Git | Branches and pull requests, merged by the owner | The owner reviews every change |
