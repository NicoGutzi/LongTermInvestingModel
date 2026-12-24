# Requirements

What the project must achieve and which rules every model follows.

**Decided** = confirmed by the owner. **Proposed** = a default that still needs confirmation.

## Purpose

| Rule | Status |
|---|---|
| Train a model that beats buy-and-hold and gives signals the owner can use as one input for their own decisions. | Decided |
| Learn how ML methods are trained, tested and used along the way. | Decided |
| No automated trading with real money, ever. | Decided |

## Strategy

| Topic | Rule | Status |
|---|---|---|
| Universe | MSCI World, Emerging Markets, MSCI Europe | From existing config |
| Model scope | One model per index. It chooses between that index and cash. | Decided |
| Frequency | One decision per week | Decided |
| Positions | 0, 25, 50, 75 or 100 % invested; the rest is cash. No leverage, no short selling. | Decided |
| Timing | Decide after the last close of the week, execute at the next trading day's close | Proposed |
| Currency | Each index is evaluated in its data currency (USD or EUR), without conversion | Proposed |
| Starting capital | 10,000 units of the data currency | From existing code |

Execution uses closing prices because the opening prices are unreliable; see
[data-sources.md](data-sources.md).

## Costs

| Item | Rule | Status |
|---|---|---|
| Order fee | 1 currency unit per order | Decided |
| Spread | About 0.1 % of the traded value | Decided |
| Applied | On each buy and each sell | Proposed |
| Cash | Earns a money market rate | Decided |
| Taxes | Not in the main comparison. Separate analysis later. | Decided |

Buy-and-hold pays the same costs: one buy at the start, one sell at the end.

If the invested amount and the fee together exceed the available cash, reduce the order so that
it fits. Never drop it.

## Success criteria

Measured over a 10-year window on data the model has never seen, after costs.

| Level | Criterion | Status |
|---|---|---|
| Minimum goal | Higher Sharpe ratio than buy-and-hold | Decided |
| Main goal | Minimum goal, **and** higher final wealth, **and** a maximum drawdown no larger than buy-and-hold | Decided |

Whether the main goal is reachable is an open question. A clean negative result is a valid
outcome of this project.

Additional conditions, all **Proposed**:

- The median of at least 5 random seeds meets the criterion, not just the best seed.
- The model also beats the simple baselines in [evaluation.md](evaluation.md).
- Each index is judged separately. MSCI World is the primary one because it has the longest
  history.

### Definitions

- **Sharpe ratio**: mean weekly return above cash, divided by its standard deviation,
  multiplied by √52.
- **Maximum drawdown**: largest percentage fall of portfolio value from an earlier peak.
- **Final wealth**: portfolio value at the end of the window, after selling everything.

## Output

A command creates a weekly report as a file (**Decided**) with:

- the recommended position per index,
- the change from the previous week,
- the track record compared with buy-and-hold,
- the date of the latest data used, and a warning if a source is out of date (**Proposed**).

The report states that it is a model output and not investment advice.

## Out of scope

- Broker connections and order execution
- Individual stocks, options, leverage, short selling
- Intraday trading
- Portfolio allocation across indices (the multi-asset code stays, but is not developed further)
- Dashboard and push notifications

## Open questions

1. Confirm the proposed holdout in [evaluation.md](evaluation.md) before the first real training.
2. Should results also be shown in EUR, since the owner invests from the euro area? (Assumption
   to confirm.)
3. Which total return source replaces the price-only MSCI World series? See
   [data-sources.md](data-sources.md).
