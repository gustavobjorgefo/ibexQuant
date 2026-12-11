# Architecture Decision Records

This directory records the architectural decisions of ibexQuant: what was
decided, why, and which alternatives were rejected. Each record answers the
question a future reader is most likely to ask — not only *what* the code
does, but *why it is not done differently*.

## Conventions

- One file per **topic**, named `NNNN-short-title.md`, numbered sequentially.
- Every record follows the same structure: Context, Decision, Alternatives
  considered, Consequences.
- Status values:
  - **Proposed** — under discussion, not yet binding.
  - **Accepted** — binding; code must follow it.
  - **Superseded by NNNN** — replaced; kept for history, never deleted.
- A decision is never edited to say something different. To change it,
  write a new record that supersedes the old one.
- **What deserves a record.** Only decisions whose rationale is not visible
  in the code: if, months later, someone would ask "why not the simpler
  alternative?" and the code does not answer, write a record. Conventions
  that explain themselves belong in docstrings.
- **At most one record per phase**, grouping that phase's decisions as
  sections, unless a single decision is large enough to stand alone.
- Corrections that do not change a decision (e.g. a missing item in a list)
  are added as a dated **Amendments** section instead of a new record.
- Individual rules inside a record keep the identifiers used during the
  design discussion (e.g. `A5`, `D0.2a`) so they can be referenced from
  code reviews and docstrings.

## Index

| #    | Title                                                     | Status   | Phase |
|------|-----------------------------------------------------------|----------|-------|
| 0001 | [Feature engineering architecture](0001-feature-engineering-architecture.md) | Accepted | —     |
| 0002 | [Panel: the input container for features](0002-panel.md)  | Accepted | 0     |
| 0003 | [Missing data policy](0003-missing-data-policy.md)        | Accepted | 0     |
| 0004 | [Universe mask](0004-universe-mask.md)                    | Accepted | 0     |
| 0005 | [Adjusted prices and scale invariance](0005-adjusted-prices.md) | Accepted | 0 |
| 0006 | [Legacy code](0006-legacy-code.md)                        | Accepted | 0     |
| 0007 | [Minimum Python version](0007-minimum-python-version.md)  | Accepted | 0     |
| 0008 | [Kernel conventions](0008-kernel-conventions.md)          | Accepted | 1     |
| 0009 | [Performance analytics](0009-performance-analytics.md)    | Accepted | —     |
| 0010 | [Data root and storage layout](0010-data-root-and-storage-layout.md) | Accepted | H0 |
| 0011 | [COTAHIST ingestion](0011-cotahist-ingestion.md) | Accepted | H1 |
| 0012 | [Security master](0012-security-master.md) | Accepted | H2 |
| 0013 | [Corporate actions ledger](0013-corporate-actions-ledger.md) | Accepted | H3 |
| 0014 | [Anchored price adjustment](0014-anchored-adjustment.md) | Accepted | H4 |
| 0015 | [Point-in-time universe](0015-point-in-time-universe.md) | Accepted | H5 |
| 0016 | [Dataset API](0016-dataset-api.md) | Accepted | H6 |
| 0017 | [Backtest engines, walk-forward schedule and the vectorized engine](0017-backtest-engines-and-walk-forward.md) | Accepted | B1 |
| 0019 | [Intraday futures bars from B3 trades](0019-intraday-futures-bars.md) | Accepted | I1 |

## Pending items

Open questions deliberately deferred. Each one names where it will be
resolved; when it is, the resolving record is linked here.

| #  | Pending item                                                        | Resolve in            |
|----|---------------------------------------------------------------------|-----------------------|
| P1 | Timestamp convention for the live engine, compatible with `Panel` (see 0002) | Intraday bars in I1: [0019](0019-intraday-futures-bars.md) (bar labelled by its end, clock grid); live feed in E3 |
| P2 | `SessionsSinceLastObservation` node, exposing absence to the model (see 0003) | Phase 2 |
| P3 | Universe module: Ibovespa composition by effective date and point-in-time liquidity filter (see 0004) | Resolved in H5: [0015](0015-point-in-time-universe.md) |
| P4 | Unadjusted prices in `Panel` for features that are not scale invariant (see 0005) | Raw prices available through `B3Provider` (0011); adjusted alongside raw in H4 |
| P5 | Backtest runner loads data from `lookback` sessions before the backtest start, using `FeatureSet.lookback` and the trading calendar (see 0008) | Resolved in B1: [0017](0017-backtest-engines-and-walk-forward.md) (`warmup` before each fold's ranges) |
| P6 | Backtest engine produces the trades table (`entry_time`, `exit_time`, result per trade) and positions, enabling exposure and turnover metrics from holdings (see 0009) | Backtest engine design |
| P7 | `analytics/inference.py`: normality, significance of the mean, Probabilistic Sharpe Ratio; scipy as an optional `stats` extra (see 0009) | After plotting |
| P8 | Deflated Sharpe Ratio and multiple-testing corrections, which need the number of strategies tried (see 0009) | Phase 5 |
| P9 | Backtest engine option: execute on raw prices and credit event cash (JCP net of withholding) on the payment date, never combined with adjusted prices (see 0014) | Backtest engine design |
| P10 | Valuation of holdings that stop trading inside an index period (delisting returns); the exits are recorded in `index_exits.parquet` (see 0015) | E1 in B1: cash at the last close ([0017](0017-backtest-engines-and-walk-forward.md)); E2 follows conversions into the security received |
| P11 | Execution and accounting precision: adjusted prices stay at full precision for research; orders and fills use raw prices on B3's tick and lot; cash, fees and P&L in exact cents (see 0015) | Backtest engine design |
| P12 | Price levels kept across an ex-session (targets, stops, pending orders) are rescaled by the event's factor on the ex-session (see 0016) | Backtest engine design |
| P13 | Corporate event quality: the ledger build flags share events of opposite direction on one ex-session as a conflict; the jumps still kept raw (1997–2000, DROG3, ELPL4, PCAR4, ENEV3) are reviewed (see 0016); ELPL4 on 2010-12-21 is the ticker moving back to `BRELPLACNPR6`, silent for years at a price in another scale (see 0017) | Resolved by WO-0005: amendments of 2026-12-02 to [0012](0012-security-master.md), [0013](0013-corporate-actions-ledger.md) and [0016](0016-dataset-api.md) |
| P14 | Cash yield: uninvested cash earns the CDI; the series is added to the base (see 0017) | E2 engine design |

## Roadmap

### Feature engineering

| Phase | Scope                                                | Status      |
|-------|------------------------------------------------------|-------------|
| 0     | Foundations and contracts                            | Done        |
| 1     | Kernels (batch + incremental)                        | Done        |
| 2     | `Feature` abstraction and concrete nodes             | Not started |
| 3     | `FeatureSet`: DAG, batch compute, cache, `to_matrix` | Not started |
| 4     | Labels with `t1`                                     | Not started |
| 5     | Leakage-aware validation (purging, embargo)          | Not started |
| 6     | ML integration (fitted preprocessing, sample weights)| Not started |
| 7     | Streaming execution and parity tests                 | Not started |

### Historical data base

The B3 equities data base that replaces yfinance for long backtests (see
0010). Built on official sources; feeds `Panel` through `MarketDataProvider`.

| Phase | Scope                                                         | Status      |
|-------|---------------------------------------------------------------|-------------|
| H0    | Data root, storage layout, `DataStore`, `ibexquant data init` | Done        |
| H1    | COTAHIST ingestion into daily bars, `B3Provider` (raw)        | Done        |
| H2    | Security master: permanent identifiers across ticker changes  | Done        |
| H3    | Corporate actions ledger                                      | Done        |
| H4    | Anchored price adjustment                                     | Done        |
| H5    | Point-in-time universe                                        | Done        |
| H6    | `B3Dataset` API                                               | Done        |

### Intraday data

Intraday bars built from B3 trades, collected by `b3-data-collector` (see 0019). One
build per instrument type, on a shared calendar, bar builder and dataset base.

| Phase | Scope                                                                      | Status      |
|-------|----------------------------------------------------------------------------|-------------|
| I1    | WIN: 5-minute bars, intraday calendar, contract registry, continuous series | In progress |

### Backtest engines

Simulation on top of the data base (see 0016, 0017). Three levels: E1 vectorized, E2
precomputed signals with an event loop, E3 full event-driven and shared with live trading.
Two holding models: positions carried across bars, and day trades on daily bars, flat at
every close.

| Part              | Scope                                                                 | Status      |
|-------------------|-----------------------------------------------------------------------|-------------|
| Walk-forward (B1) | Layers: time windows, universe rules (static, index), eligibility, folds and their data | Done        |
| E1 position (B1)  | Vectorized target weights, drift, exits as cash, linear costs         | Done        |
| E1 day-trade (B1) | Limit fills on strict crossing (at the open if the auction crossed), stops, flat at the close | Done        |
| E2                | Event loop over precomputed signals: raw execution, event cash, tick and lot, trades table (P6, P9–P12, P14) | Not started |
| E3                | Full event-driven, live-capable (P1)                                  | Not started |

### Research and reporting

Parallel to feature engineering: evaluating what a strategy did, from numbers
to charts and reports (see 0009). Neither track depends on the other.

| Part      | Scope                                                        | Status      |
|-----------|--------------------------------------------------------------|-------------|
| Analytics | Returns, metrics, distribution, trades, relative, rolling, summary | Done        |
| Style     | Visual identity: tokens, fonts, figure finishing and export  | Not started |
| Plotting  | Analysis charts and tearsheet                                | Not started |
| Reports   | Composed documents (PDF/HTML) in the house identity          | Not started |