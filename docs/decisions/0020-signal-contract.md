# 0020 — Signal contract: STRATEGY → BACKTEST → EXECUTION

- Status: Accepted
- Date: 2026-12-09
- Phase: —
- Work order: WO-0016

## Context

A strategy's code ends where its signal is emitted. From there, the same signal must drive
a backtest engine (E1, E2, E3) and, later, live orders, with no change in meaning. Today
the only consumer is E1 day-trade, whose input `DayTradeOrders` (0017, B1.17) mixes what the
strategy decides (limit, stop) with what the portfolio decides (`size`), and holds levels on
the research panel's scale (B1.20). That is enough for a notebook and not enough for an
order: an order needs the price of the session it is sent in, a tick, a lot and a ticker.

The operating manual (§2, "Sinal, carteira e ordem") splits the chain into steps with one
owner each:

| Step | Question | Owner |
|---|---|---|
| Signal (alpha) | Direction, magnitude, horizon, confidence, entry price, exit levels | STRATEGY |
| Selection, weighting | Which eligible instruments, and how much of each | PORTFOLIO components, chosen and parameterized by STRATEGY |
| Restrictions, pre-trade check | Limits of weight, exposure, account | PORTFOLIO |
| Order | Weight → notional → quantity; order type, tick, lot | EXECUTION (BACKTEST in simulation) |

This record fixes the first arrow: what a signal carries, on which scale its prices are
expressed, and what each consumer must do with it.

### Inputs

- **S002** (specification in `ibexquant-research`, `strategies/S002-dip-liquidity/spec.md`,
  section 8): equities, day-trade on daily bars. One buy limit per security and session,
  computed after the close of `d − 1`, valid from the opening call of `d` to its end,
  flattened at the close. No target, no stop in v1. Its four questions (8.3) are answered
  here: price scale (SG1.6), tick rounding (SG1.8), unfilled orders (SG1.9) and empty
  fields (SG1.5).
- **S001** (specification in `ibexquant-research`,
  `strategies/S001-win-intraday-momentum/spec.md`, section 8): WIN, 5-minute bars, one
  market order per session at `tau_entry`, closed at market at `tau_exit` (30 minutes),
  on the contract in force, raw prices, no adjustment. No target, no stop in v1. Its four
  questions (8.3) are answered here: two clocks (SG1.3), price scale (SG1.6), a flattening
  deadline apart from the time exit (SG1.3) and empty fields (SG1.4, SG1.5).

### What the base gives

| Finding | Evidence | Decision |
|---|---|---|
| At the anchor, the adjusted price equals the raw price; bars from the anchor on are raw | 0014, H4.4 | SG1.6 |
| Levels compared with bars of the same `total_return` panel need no event factor, even on ex-sessions | 0017, B1.20 | SG1.6, SG1.11 |
| A level kept across an ex-session must be rescaled by the event's factor | 0016, P12 | SG1.7 |
| Orders and fills use raw prices on B3's tick and lot | 0015, P11 | SG1.8 |
| Intraday bars are labelled by their end, `[t − Δ, t)`; live bars may be revised | 0019, I1.8 | SG1.3 |
| Futures contracts have no `security_id`; the continuous series carries a `contract` column | 0019, I1.15, I1.17 | SG1.4, SG1.6 |
| The E1 day-trade engine cannot simulate a profit target on daily bars | 0017, B1.19 | SG1.10 |

## Decision

### Scope

- **SG1.1 — One holding model first.** This record covers the **day-trade** model of 0017
  (B1.1): every position opens and closes inside one session. S001 and S002 are both
  day-trade. Signals for the position model (holdings carried across sessions) are a later
  record or amendment.
- **SG1.2 — A signal has no size.** The signal says *what* and *at what price*; how much is
  decided downstream by selection and weighting (manual §2). The chain is:

  ```text
  signals (all eligible instruments)
    → selection and weighting (PORTFOLIO components) → size per order
    → pre-trade check (PORTFOLIO hook)
    → order: quantity, lot, tick, ticker (EXECUTION; BACKTEST in simulation)
  ```

  A signal never carries a quantity, a notional or a weight.

### Fields and time

- **SG1.3 — Time.** All timestamps are `datetime64[ms, America/Sao_Paulo]` (0019, I1.8).
  - `decision_time`: the label of the last bar whose information the signal uses. For daily
    bars, the close of `d − 1`; for intraday bars, the bar end `t`. Nothing at or after
    `decision_time` enters the signal.
  - `session`: the session `d` the signal trades in.
  - `entry_valid_from` ≥ `decision_time`: the earliest moment the entry order may work.
    S002: the opening call of `d` (the order is in the book before the pre-opening).
  - `entry_valid_until`: the moment an unfilled entry order is cancelled (SG1.9). S002: the
    end of `d`.
  - `exit_time`: the strategy's planned exit by time. S002: the closing call of `d`; S001:
    `tau_exit`.
  - `flatten_by`: the hard deadline. A position still open at `flatten_by` is closed
    whatever happened to the exit at `exit_time` (an order rejected, a feed gap). It is
    never after the end of `session` and never before `exit_time`. S002: the closing call
    of `d`, the same as `exit_time`; S001: the end of continuous trading of WIN on `d`.

  Daily and intraday strategies share one clock: S002's `decision_time` is the close of
  `d − 1`, S001's is the label `tau_entry` of the last bar it reads, and a market order
  emitted then works in the bar `[tau_entry, tau_entry + 5 min)`. How that bar fills is
  the engine's model (BACKTEST).

  The times come from the trading calendar (0019, I1.13). The latency between
  `decision_time` and the order reaching the exchange is the engine's concern (E3) and
  EXECUTION's.

- **SG1.4 — Fields.**

  | Field | Type | Required | Meaning |
  |---|---|---|---|
  | `strategy_id` | string | yes | `S001`, `S002`, … |
  | `strategy_version` | string | yes | version of the specification the signal comes from |
  | `instrument_id` | string | yes | equities: `security_id` (0012); futures: the contract code, e.g. `WINZ26` (0019, I1.14) |
  | `decision_time` | timestamp | yes | SG1.3 |
  | `session` | date | yes | SG1.3 |
  | `direction` | int, `+1` or `−1` | yes | buy or sell short; a flat signal is not emitted |
  | `entry_type` | `limit` or `market` | yes | `market` enters at `entry_valid_from` (the opening call for daily bars, the bar that starts at `decision_time` intraday) |
  | `entry_price` | float | if `limit` | SG1.6; null for `market` |
  | `entry_valid_from` | timestamp | yes | SG1.3 |
  | `entry_valid_until` | timestamp | if `limit` | SG1.3 |
  | `exit_time`, `flatten_by` | timestamp | yes | SG1.3 |
  | `stop_price` | float or null | no | protective stop of the position (SG1.6) |
  | `target_price` | float or null | no | profit target of the position (SG1.6) |
  | `magnitude` | float or null | no | expected log return from entry to exit, before costs, as forecast at `decision_time` |
  | `confidence` | float in `[0, 1]` or null | no | probability that the bet is right, e.g. from meta-labeling (AFML 3.6) |

  The horizon is `exit_time − entry`; it is not repeated as a separate field. The order
  type is explicit: a null `entry_price` never stands for "at market". The ticker is not a
  field (SG1.5).

- **SG1.5 — One identifier; null means none.**
  - The signal names the instrument by `instrument_id` only. EXECUTION resolves the ticker
    in force on `session` from the security master (0012); BACKTEST does not need it. Two
    fields that can disagree are not carried.
  - A null optional field means *there is none*: no stop, no target, no forecast. There is
    no "unknown" state. A signal missing a required field is invalid (SG1.10).
  - `magnitude` and `confidence` are forecasts, in the units of SG1.4. A statistic of a
    backtest (mean return per fill in training, a Sharpe ratio) or the raw value of a
    predictor is not a forecast and does not go in them; a strategy without a calibrated
    forecast leaves them null.

### Prices

- **SG1.6 — Scale of every price in a signal.** `entry_price`, `stop_price` and
  `target_price` are on the **raw price scale at `decision_time`**:
  - equities: the scale of the raw close at `decision_time`, which is the anchored
    adjustment of 0014 with the anchor at `decision_time` (H4.4: at the anchor, adjusted
    and raw coincide). Prices on any other anchored panel convert with one ratio per
    security, `raw_close / adjusted_close` at `decision_time`;
  - futures: the raw price of the contract named in `instrument_id`. A level computed on a
    continuous series (0019, I1.15) is translated to that contract before it goes into the
    signal, using the series' `contract` column and its adjustment. S001 reads the series
    with no adjustment, so its levels need no translation.

  Producing the signal on this scale is the producer's job; the conversion functions above
  are DATA's (they read the panel, the ledger and the continuous series).

- **SG1.7 — From the decision's scale to the session's.** When `session` is an ex-session
  of the instrument (equities), every price is multiplied by the factor of that ex-session
  (0014, H4.2) before it becomes an order, so a buy limit drops with the dividend or split
  of that morning instead of becoming more aggressive. This is P12 applied to a level that
  crosses one night. EXECUTION applies it to live orders, E2 and E3 in simulation. Live
  trading needs the factor before the opening, from events already announced: a ledger of
  announced events is a requirement for DATA (pending item P15).

- **SG1.8 — Tick.** After SG1.7, EXECUTION (and E2, E3) round limit prices to the
  instrument's tick so that the order is never more aggressive than the signal: a buy
  limit rounds down, a sell limit rounds up. A profit target is a limit on the closing
  side and follows the same rule. The rounding of stops is defined with S001 (pending).

### Lifetime and validity

- **SG1.9 — Lifetime of the orders.** A limit entry works from `entry_valid_from` to
  `entry_valid_until` and is cancelled if unfilled; nothing carries over to another
  session. An open position is closed at `exit_time` (for equities on daily bars, by an
  order in the closing call), and at `flatten_by` at the latest. A stop or a target, when
  present, closes it earlier.
- **SG1.10 — Validation and engine capability.**
  - A signal is validated before any consumer uses it. It is invalid when a required field
    is missing, `entry_type = limit` has no price or `market` has one,
    `entry_valid_from < decision_time`, `exit_time > flatten_by`, `flatten_by` falls after
    the end of `session`, or a stop or target is on the wrong side of the entry (as in
    0017, B1.17). An invalid signal raises in research and is rejected
    and logged in live trading, where it opens an incident report.
  - Each engine declares the fields it simulates. A signal with a field filled that the
    engine cannot simulate is refused with an error, never silently ignored. E1 day-trade
    refuses `target_price` (B1.19).

### Engines

- **SG1.11 — E1 day-trade reads signals through an adapter.** The adapter builds
  `DayTradeOrders` (B1.17) from signals and sizes: `buy_limit` or `sell_limit` from
  `entry_price` and `direction`, `side` for `market`, `buy_stop` or `sell_stop` from
  `stop_price`, and `size` from weighting. Prices go to the panel's scale with the ratio
  of SG1.6; on that panel no ex-session factor is needed (B1.20). E1 keeps its own fill
  rules (B1.18–B1.19) and no tick, as 0017 decided.
- **SG1.12 — Representation.** In research a batch of signals is a long `DataFrame`, one
  row per signal, with the columns of SG1.4; in E3 and live trading each signal is an
  immutable object with the same fields. The schema and its validation live in the public
  library (`ibexQuant.signals`), because they carry no strategy content. Strategies,
  parameters and signal values stay private.

### Pending, to be completed by amendment

- **Stops and targets intraday.** Neither S001 nor S002 uses them in v1. The rounding of
  stops (SG1.8) and the order of a target and a stop hit in the same bar are fixed by the
  first strategy that uses them.
- **Live bars.** A signal computed from a live bar that is later revised (0019, I1.8): the
  policy comes with the live feed's work order and E3.

## Alternatives considered

- **Size in the signal.** Rejected (SG1.2): selection and weighting depend on the cross
  section of signals and on the account; mixing them into the signal ties every strategy
  to one portfolio rule and blurs the owners of manual §2.
- **Prices on the research panel's scale** (`total_return` anchored at the end of a
  range). Rejected (SG1.6): the scale changes with the anchor, so the same signal would
  carry different numbers in different runs, and no order can be sent from it.
- **Prices as offsets from a reference** (e.g. `−k·σ` in log from the anchor). Rejected:
  attractive because scale-free, but the reference itself must then be defined, carried
  and converted, and an order needs an absolute price anyway. The offset can always be
  recovered from the absolute price and the reference.
- **Ticker in the signal**, alongside the identifier. Rejected (SG1.5): two fields that can
  disagree after a ticker change; the security master already resolves it.
- **An explicit "unknown" state for optional fields.** Rejected (SG1.5): a consumer cannot
  act on "unknown"; an incomplete signal is an error to fix, not a state to carry.
- **Engines ignoring fields they cannot simulate.** Rejected (SG1.10): a target silently
  dropped by E1 would make the backtest look like a strategy that does not exist.

## Consequences

- STRATEGY's prototypes emit signals in this format. S002 v1 fills `direction = +1`,
  `entry_type = limit`, `entry_price` and the times of SG1.3; S001 v1 fills `direction`,
  `entry_type = market` and the times. Both leave the optional fields null.
- BACKTEST: the E1 adapter (SG1.11) and the `ibexQuant.signals` schema and validation, in
  the work order of the prototypes or of E2; the intraday engine S001 needs reads the same
  signals.
- DATA: the conversion functions of SG1.6 and the ex-session factor of SG1.7 as an API;
  the ledger of announced events before any incubation (P15).
- EXECUTION: SG1.7, SG1.8 and SG1.9 for live orders, plus the ticker from the security
  master (SG1.5).
- PORTFOLIO: selection and weighting receive signals and return sizes per signal.
- New pending items: **P15** (ledger of announced corporate events, for SG1.7 live) and
  **P16** (signals for the position model, SG1.1).
