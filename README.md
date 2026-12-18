# ibexQuant

[![CI](https://github.com/gustavobjorgefo/ibexQuant/actions/workflows/ci.yml/badge.svg)](https://github.com/gustavobjorgefo/ibexQuant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

Quantitative research and backtesting library for Brazilian equities (B3), built from official
exchange and regulator files rather than from a vendor's adjusted prices.

The goal is a system where research, backtest and live trading share the same data, features
and signal contract. The data base, the feature layer and the first vectorized engines are in
place; the event-driven engines and live trading are not built yet (see [Status](#status)).

## Why it exists

Most of the error in a retail backtest comes from the data and the execution assumptions, before
any model is involved. The library is built around four of those problems:

- **Survivorship.** Index universes are point-in-time, from B3's own portfolios. An equal-weight
  portfolio of *today's* Ibovespa members, held since 2003, shows a CAGR of 20.1%. With the members
  of each period it is 10.9%
  ([notebook 0002](research/backtests/0002_ibov_point_in_time.ipynb), before costs).
- **Identity.** Tickers change and get reused. A security master gives each security a permanent
  identifier across renames ([ADR 0012](docs/decisions/0012-security-master.md)).
- **Corporate actions.** Dividends, JCP, splits, spin-offs and subscription rights live in a ledger
  with their source. Prices are adjusted relative to an explicit anchor date, so the same request
  gives the same series ([ADR 0013](docs/decisions/0013-corporate-actions-ledger.md),
  [ADR 0014](docs/decisions/0014-anchored-adjustment.md)).
- **Execution.** Decisions are taken at a close and executed on the next session. Limit orders fill
  only when the price trades strictly through them, and costs are charged per side
  ([ADR 0017](docs/decisions/0017-backtest-engines-and-walk-forward.md)).

## How it fits together

```text
B3 and CVM files ─► data ─► Panel ─► features ─► signals ─► backtest ─► analytics
                    │       (sessions × securities,         │
                    │        point-in-time mask)            └─ walk-forward, E1 engines
                    └─ bars, security master, corporate actions, universe
```

| Package | What it does |
| --- | --- |
| [`data`](src/ibexQuant/data) | COTAHIST ingestion, security master, corporate actions, anchored adjustment, point-in-time universes, `B3Dataset` |
| [`features`](src/ibexQuant/features) | Kernels with a batch and an incremental form, and composable feature nodes |
| [`backtest`](src/ibexQuant/backtest) | Walk-forward schedule and folds; vectorized engines for positions and for day trades on daily bars |
| [`analytics`](src/ibexQuant/analytics) | Returns, risk, drawdown, benchmark-relative, rolling and trade statistics |
| [`style`](src/ibexQuant/style) | Chart identity for matplotlib |

Strategies, their parameters and their results are kept in a separate private repository.

## Where to start reading

1. [Architecture Decision Records](docs/decisions/README.md): what was decided, why, and which
   alternatives were rejected. The index also holds the roadmap and the open questions.
2. [ADR 0017](docs/decisions/0017-backtest-engines-and-walk-forward.md): execution conventions of
   the backtest engines.
3. [Notebook 0002](research/backtests/0002_ibov_point_in_time.ipynb), the survivorship study, and
   [notebook 0003](research/backtests/0003_e1_walk_forward_ibrx.ipynb), the engine's acceptance
   and an IBrX 100 walk-forward. Outputs are stripped on commit; the results are in the table at
   the top of each one.

## Quick example

Runs on simulated prices, with no data base:

```python
import numpy as np
import pandas as pd

from ibexQuant.analytics import B3_SESSIONS_PER_YEAR
from ibexQuant.backtest import equal_weight, simulate_weights
from ibexQuant.data.panel import Panel

rng = np.random.default_rng(7)
sessions = pd.bdate_range("2022-01-03", periods=756, name="timestamp")
symbols = [f"ASSET{i}" for i in range(10)]
returns = rng.normal(0.0003, 0.015, (len(sessions), len(symbols)))
close = pd.DataFrame(100 * np.exp(returns.cumsum(axis=0)), index=sessions, columns=symbols)
bars = Panel({"open": close.shift(1).fillna(100.0), "close": close})

# Hold the three strongest assets of the last 60 sessions, rebalanced every 21.
momentum = close.pct_change(60)
decisions = momentum.iloc[60:-1:21]
weights = equal_weight(decisions.rank(axis=1, ascending=False) <= 3)

result = simulate_weights(bars, weights, execution="next_open", cost_bps=5)
print(result.summary(periods_per_year=B3_SESSIONS_PER_YEAR))
```

The prices are random, so the result means nothing: the example shows the interface.

## Installation

Python 3.12 or later. The package is not on PyPI.

```bash
git clone https://github.com/gustavobjorgefo/ibexQuant
cd ibexQuant
pip install -e ".[research,dev]"
pytest
```

The B3 data base is not distributed. `ibexquant data --help` lists the commands that build it
from the raw files. Manual corrections to corporate actions and ticker links are kept in a private
repository, so a base built without them differs in some securities.

## Status

| Area | State |
| --- | --- |
| Daily B3 equities data base | Done |
| Feature kernels and nodes | Done |
| Feature sets, labels, purged validation | Not started |
| Walk-forward and vectorized engines (E1) | Done |
| Signal contract between research, backtest and execution | Decided ([ADR 0020](docs/decisions/0020-signal-contract.md)), not implemented |
| Intraday futures bars | In progress |
| Event loop with raw prices, ticks and lots (E2) | Not started |
| Event-driven engine shared with live trading (E3) | Not started |

Known limits of today's engines: adjusted prices, fractional units, linear costs, and cash that
earns nothing, so Sharpe ratios are not in excess of the CDI.

CI runs `ruff`, `mypy --strict` and the test suite on every pull request.

## References

The organization of the research follows *Advances in Financial Machine Learning* (López de Prado)
and *Inside the Black Box* (Narang).

## License

[MIT](LICENSE). This is a personal research project, not investment advice.
