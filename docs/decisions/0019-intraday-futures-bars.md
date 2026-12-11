# 0019 — Intraday futures bars from B3 trades

- Status: Accepted
- Date: 2026-11-28
- Phase: I1
- Work order: WO-0004
- Amends: 0010 (H0.5, see the Amendments section there)

## Context

Strategy S1 needs intraday bars of the mini Ibovespa future (WIN): 5-minute bars per
contract, 15-minute bars derived from them, an intraday trading calendar, a contract
registry and a continuous series with documented rolls. The live feed comes later, but its
bars must follow the same timestamp contract as the history (P1, see 0002). The daily
equities base (H1–H6) does not help here: COTAHIST has one bar per session.

### The source

B3 publishes every trade of the day, one file per feed (equities and derivatives), and
keeps only the last 20 sessions available for download. The `b3-data-collector`
repository downloads the derivatives file every day, archives the ZIP unchanged in S3 and
publishes a typed Parquet with every row of the file, under the contract
`docs/tick_by_tick_parquet_contract.md`, schema version 1. Summary of what that contract
guarantees, and what this record relies on:

- one file per calendar day, rows in the order of the B3 text file, `source_row` keeps it;
- `timestamp` is `timestamp[ms, tz=America/Sao_Paulo]`, built from the calendar day of the
  file (`reference_date`) and the time as published; `time_raw` keeps the original text;
- `trade_date` is the session the trade belongs to, which can differ from the file's day;
- the footer carries the provenance: SHA-256 of the source ZIP, row counts, collector
  version and commit.

Coverage: sessions from 2026-05-29 to 2026-11-24. Seven derivatives sessions were never
collected and cannot be recovered: 2026-08-11, 08-20, 08-24, 08-28, 09-14, 09-16 and
09-18. The daily B3 reports used here (*Cadastro de instrumentos*,
`InstrumentsDerivatives`, and *Negócios consolidados do pregão*,
`ConsolidatedTradesDerivatives`) exist from 2026-06-29.

### What the files contain

Two probes over the derivatives files of 2026-10-13 (eve of an expiry), 10-14 (expiry of
WINV26), 11-18, 11-19 (eve of a holiday), 11-23 and 11-24. They are the evidence behind
each decision.

| Finding | Evidence | Decision |
|---|---|---|
| WIN is about 85 % of the rows: 6.3 to 8.1 million trades a day; a WIN-only Parquet is 52 to 70 MB per session | 10-13, 10-14, 11-19, 11-23, 11-24 | I1.4 |
| The roll instrument trades under its own symbol (`WI1V26Z26`, `WI1Z26G27`), up to 58 thousand trades a day | 10-13, 10-14, 11-19 | I1.5 |
| No outright WIN trade is off the 5-point tick | 10-13, 10-14, 11-19, 11-23, 11-24 | I1.6 |
| `update_action = 2` (cancelled) occurs: one row of `WI1V26Z26` | 10-13 | I1.6 |
| `(symbol, trade_id)` repeats only in two cases: a new–cancel pair (`WI1V26Z26` 256800, new at 11:57:50.536, cancelled at 12:45:51.948 with null brokers), and a trade number of the previous session meeting the same number in the current one | 10-13, 11-18, 11-19 | I1.6 |
| Every WIN row is `session_type = 1` and `channel_type = 1` | 10-13, 10-14, 11-19, 11-23, 11-24 | I1.6 |
| An early-morning batch (01:18:50.026 on 11-18, 02:29:37.971 on 11-19) repeats the last trade of each WIN instrument of the previous session, with the same number, price and quantity and the batch's own timestamp | 11-18, 11-19 | I1.7 |
| Roll-instrument trades have no matching print in the outright legs at the same millisecond and quantity: 0 % on 11-18 and 11-19; 18.5 % and 5.7 % on 10-13, explained by busy clocks and one-lot trades, not by legs (a printed leg would match every trade) | 10-13, 11-18, 11-19 | I1.5 |
| The calls execute in one millisecond with hundreds of trades: 238 to 378 trades and up to 53 thousand contracts at the front contract's first print (09:00:44–09:00:59); 140 to 560 trades at 18:31:18–18:31:28. Back contracts execute on their own, later instants (09:04:10, 18:30:00.112) | 10-13, 11-18, 11-19 | I1.9, I1.10 |
| Continuous trading starts with prints between 09:00:00 and 09:00:57; on 11-23 the front contract's first trade is at 09:03:30 | 10-13, 10-14, 11-19, 11-23, 11-24 | I1.9, I1.18 |
| Prints continue to 18:30–18:31 every day, after the 18:25 end of continuous trading: the closing call | 10-13, 10-14, 11-19, 11-23, 11-24 | I1.9 |
| On its last trading day, WINV26 stops at 16:59:59.950 while WINZ26 trades to 18:31 | 10-14 | I1.9, I1.14 |
| Liquidity moves on the last trading day itself: WINV26 20.1 M contracts vs WINZ26 0.65 M on 10-13; WINZ26 20.0 M vs WINV26 2.4 M on 10-14 | 10-13, 10-14 | I1.15, V4 |
| No null timestamp in any WIN row | 10-13, 10-14, 11-19, 11-23, 11-24 | I1.6 |

## Decision

### Source and storage

- **I1.1 — The collector owns the network; the build never touches it.** The only code
  of `ibexQuant` that reaches S3 is `ibexQuant.data.download.tick_by_tick`, which calls the
  public reader of `b3-data-collector`. It is an optional extra (`ibexQuant[s3]`), pinned to
  a release tag of the collector. Credentials are read by the collector from environment
  variables; no repository holds them. Every other module, the build included, reads local
  files only (0013).
- **I1.2 — Only schema version 1 is accepted.** Before reading a file, the build reads the
  footer and rejects the file when `schema_version != 1`, when `row_count` differs from
  `source_txt_row_count`, or when the footer's `trade_date` differs from the requested
  session. The provenance fields go to the build manifest (I1.16).
- **I1.3 — Local copies are a cache.** The S3 archive is the immutable source (amendment
  to H0.5). Fetched files go to `derived/cache/b3/tick_by_tick/deriv/YYYY-MM-DD.parquet`,
  with an atomic write. The cache can be deleted at any time; the build fetches what it
  lacks. A session's file is read once per build of that session.
- **I1.4 — Trades are not stored; bars are.** At 52 to 70 MB per session, WIN trades alone
  grow by about 15 GB a year. Bars are a few kilobytes per session. Products built later
  from the same trades (volume and dollar bars, AFML 2.3) are rebuilt from S3, which keeps
  every row.

### From trades to bars

- **I1.5 — Products are configured, instruments are classified.** The build takes a list
  of products, `("WIN",)` for now. An instrument enters the bars of a product only when it
  is an outright contract of that product: from 2026-06-29 by the registry (I1.14), before
  that by the code pattern `<product><month letter><two-digit year>`. Roll instruments,
  options and anything else of the product are counted in the report and stay out of the
  bars.
- **I1.6 — Which trades build a bar.** A trade is used when all of these hold:
  `update_action = 0`, `session_type = 1`, `trade_date` equals the session, `timestamp` is
  not null and lies inside the session window (I1.9). A row with `update_action = 2`
  removes itself and the trade of the same `(trade_date, symbol, trade_id)`. A trade
  number is unique only within its session, so that triple is the key. Any other repeat of
  the key is rejected as `duplicate_trade_id`; none was seen. Prices are not checked against
  the tick to decide anything; off-tick prices are counted (I1.18). Rejected rows are
  counted by reason, never silently dropped.
- **I1.7 — A session is built from its own file.** Session *D* uses the file of *D* only,
  so a new session is built without reading its neighbours. Rows of the file whose
  `trade_date` is another session are counted as `other_session` and never enter the bars.
  For WIN they are the early-morning batch, which repeats the previous session's last trade
  per instrument, already present in that session's own file. The batch's time varies
  (01:18, 02:29), so the rule is the date, never the clock.
- **I1.8 — Timestamp convention (resolves P1 for intraday bars).**
  - The index is `datetime64[ms, America/Sao_Paulo]`, compatible with D0.4.
  - A bar is labelled by its **end**: bar *t* holds the trades in `[t − Δ, t)`. A decision
    taken at *t* may use bar *t*; nothing in bar *t* happened at or after *t*.
  - The grid is anchored to the clock: bar ends are multiples of Δ from midnight. The base
    Δ is 5 minutes.
  - The live feed publishes bar *t* once the clock passes *t*, with the same label; how
    late it arrives is the engine's concern (E3).
  - **A historical bar is final; a live bar may be revised.** A historical bar shows the
    final state of the session's file: a trade cancelled later that day is not in it,
    although it was visible in real time until the cancellation (48 minutes in the one case
    seen). A bar published by the live feed can be revised when a cancellation arrives
    after it. The revision policy is defined in the live feed's work order, and E3 must
    handle it: no consumer may assume that bar *t* is final once the clock passes *t*.
- **I1.9 — Session window and phases.** The calendar (I1.13) gives, per product and
  session, the phases: pre-opening, opening call, continuous trading and closing call, and,
  per contract, an earlier end on its last trading day. The session window runs from the
  start of continuous trading to the end of the closing call plus two minutes, because the
  call ends at a random moment (the 18:30–18:31 prints). Bars cover the whole window with
  the same grid, so the closing-call prints land in the bar ending 18:35 and no bar carries
  a print from after its label. The opening call's execution is the contract's first print
  of the session: for the front contract between 09:00:00 and 09:00:59, so it lands in the
  bar ending 09:05; later when the opening is delayed or for back contracts (09:03:30,
  09:04:10). A trade outside the window is rejected as `out_of_hours`.
- **I1.10 — Bar fields.** `open`, `high`, `low`, `close` in index points (`float64`);
  `volume` in contracts and `trades` (`int64`); `notional_brl` = Σ price × quantity ×
  multiplier, with the multiplier in force on the session (I1.14); `auction` (`bool`). Open
  and close follow `source_row`: among trades of the same millisecond, the file's order
  decides.
  - `auction` is true when the bar holds a call's execution, found from the prints, not
    from the calendar's phase times, because a call ends at a random moment after its
    nominal time:
    - opening call: every trade at the millisecond of the contract's first print of the
      session. The front contract's first bar of the day, ending 09:05, has
      `auction = true`;
    - closing call: every trade after the end of continuous trading (I1.9).
  - A contract whose first print did not come from a call (no crossing at the opening) is
    still marked. The quality report gives the trades and contracts of each first
    millisecond, so such cases are visible (I1.18).
- **I1.11 — Longer bars are computed on read.** Any multiple of 5 minutes (10, 15, 30, 60)
  is built from the 5-minute bars on the same clock grid: first open, highest high, lowest
  low, last close, summed volume, trades and notional, `auction` if any part had it.
  Nothing is stored, so nothing goes stale. A cache in `derived/` is added only if reading
  becomes slow.
- **I1.12 — When a value is missing.** Following 0003, missing means not observable, and
  no value is ever filled.

  | Situation | Row in the index? | Values | Mask |
  |---|---|---|---|
  | Grid interval inside the window, no trade | Yes | all fields `NaN` | `listed` true |
  | Before a contract's first trading day or after its last | Yes, within the requested range | `NaN` | `listed` false |
  | Session in the calendar but not collected (the seven gaps) | Yes | `NaN` | `covered` false |
  | Outside the window, or outside the sessions | No | — | — |
  | Continuous series, current contract without a trade | Yes | `NaN` | `listed` true |

  `covered` separates "nothing traded" from "no data". It comes from the coverage table
  (I1.13). In the wide `Panel`, `NaN` in `volume` keeps the same meaning as in the prices:
  not observable.

  A third mask, `verified`, holds per session and contract, whatever the values:
  - true when that day's reconciliation against `ConsolidatedTradesDerivatives` passed
    (I1.18);
  - false when it is not possible (sessions before 2026-06-29, or the report missing for
    the day) or when it failed.

  The reason is kept in the manifest (I1.16). Together with the registry's `source`
  (`rule` before 2026-06-29, I1.14), it keeps the difference in confidence in the data:
  BACKTEST can validate with and without the sessions that were not verified.

### Reference data

- **I1.13 — Intraday calendar.** Hand-curated tables in `ibexquant-data-config`, each row
  citing its B3 *Ofício Circular*:
  - `trading_hours.csv`: per product group and validity period, the phase times;
  - `session_exceptions.csv`: sessions with different hours;
  - `holidays.csv`: the B3 holidays, including future years, needed to project
    expiries;
  - `coverage_gaps.csv`: sessions not collected, with the reason.

  `IntradayCalendar` implements `TradingCalendar` and adds `phases(session, product)`,
  `window(session, product)` and `grid(session, product, frequency)`. Its sessions are the
  B3 trading days, not the days with files, so a missing collection shows up as a gap.
- **I1.14 — Contract registry.** `curated/b3/futures_contracts.parquet`, one row per
  contract: `symbol`, `product`, `expiry_code`, `last_trading_date`, `multiplier`,
  `tick_size`, `first_seen`, `last_seen`, `source` (`official` or `rule`). It joins three
  inputs:
  - the daily `InstrumentsDerivatives` snapshots, from 2026-06-29;
  - a versioned specification per product (`contract_specs.csv` in
    `ibexquant-data-config`, with `effective_from`): multiplier, tick, contract months and
    the expiry rule. For WIN: R$ 0.20 per point, 5-point tick, even months, last trading
    day on the Wednesday closest to the 15th, moved to the next session when it is not a
    trading day;
  - the trades observed.

  A contract that expired before 2026-06-29 (WINM26) gets `source = rule`. Any
  disagreement between the official snapshot, the rule and the last trade observed is
  reported.
- **I1.15 — Continuous series.** A derived primitive, computed on read, never stored, and
  never applied to the per-contract bars.
  - Roll rules:
    - `CalendarRoll(sessions_before=0)`, the default: from the open of the session
      `sessions_before` sessions before a contract's last trading day, the series uses the
      next contract. Known in advance, identical in live trading. With `0` the switch
      happens on the last trading day, where the probe shows the liquidity already is;
    - `VolumeRoll()`: the switch happens on session *d* + 1 after the first session *d*
      where the next contract's volume exceeds the current one's. It uses only what is
      known at the close of *d*.
  - The gap of a roll is the last continuous-trading price of the new contract minus that
    of the old one, both on the session before the switch.
  - Adjustment: `"difference"` (default, AFML 2.4.3), `"ratio"` or `"none"`. Prices before
    each roll are shifted by the sum of the later gaps (or multiplied by the product of the
    later price ratios), up to `anchor`, default the end of the range (as in 0014). Volume and trades are never
    adjusted.
  - The result carries a `contract` column and the roll table (`session`, `from`, `to`,
    `gap`).

  Choosing the rule for a strategy belongs to STRATEGY.

### Build, access and quality

- **I1.16 — Layout and incremental build.**
  - `curated/b3/futures_bars_5m/product=WIN/session=YYYY-MM-DD.parquet`: one file per
    product and session, written atomically.
  - `curated/b3/futures_bars_5m/manifest.parquet`: per session, the source file's
    provenance (I1.2), the build version, rows read, rows used, rejections by reason,
    bars written, and per contract the reconciliation result and its reason (I1.18).
  - `ibexquant data build futures-bars --product WIN` builds the sessions that have no
    file, or whose source SHA-256 changed. Building a session twice from the same source
    gives the same bars.
- **I1.17 — Access.** A base class `IntradayDataset` holds what every instrument type
  shares: `instruments()`, `bars(symbols, start, end, frequency)`, `panel(symbols, start,
  end, frequency, warmup)` and `calendar`. `warmup` counts bars, as in H6.4. `bars` and
  `panel` carry the masks `listed`, `covered` and `verified` (I1.12).
  `FuturesDataset(IntradayDataset)` adds `contracts(product)`, `continuous(product, start,
  end, frequency, roll, adjustment, anchor)` and `rolls(product, start, end, roll)`. The
  continuous series carries the masks of the contract in use at each bar.
  Intraday equities and options become sibling classes in their own work orders.
- **I1.18 — Validation and reports.** `ibexquant data audit futures --product WIN` prints
  and writes:
  - coverage: first and last session, sessions missing with the reason;
  - quality per session: rejections by reason, off-tick prices, late opens and early
    closes against the calendar, intervals without trades in the front contract;
  - quality per session also gives, per contract, the trades and contracts of its first
    millisecond (the opening call's execution, I1.10);
  - reconciliation, from 2026-06-29: open, high, low, last price, volume and number of
    trades of the day, rebuilt from the bars, against `ConsolidatedTradesDerivatives`.
    A contract's day passes when every field the report publishes among these matches
    exactly; any difference sets `verified` false with the field and both values as the
    reason (I1.12). A contract without trades passes when the report has none for it.
    The settlement price is shown, not compared: it is computed by B3 from a window at
    the end of the session, not taken from the last trade.

## Verifications during implementation

Each result is recorded as an amendment before the code depends on it.

- **V1 to V3, resolved by the second probe.** Repeated trade numbers (I1.6), the
  early-morning batch (I1.7) and roll legs (I1.5). The daily reconciliation checks V3
  again: if the official volume of an outright contract exceeds the rebuilt one on days
  with roll trading, B3 counts legs that the file does not carry.
- **V4 — Roll timing.** The volume crossover of every expiry in the coverage (June,
  August, October, December 2026), measured on the bars, confirms `sessions_before = 0`
  or changes the default.

## Alternatives considered

- **Reading the ZIP in `ibexQuant`.** Rejected: the collector's Parquet keeps every row,
  in order, with the original time text and the provenance, so a second parser would
  duplicate the format knowledge.
- **Reading the collector's DataFrame reader directly in the build.** Rejected (I1.1):
  the build would depend on the network and on credentials.
- **Storing curated WIN trades.** Rejected (I1.4) on size; S3 already keeps them.
- **Bars labelled by their start**, the pandas default and common among vendors.
  Rejected (I1.8): the bar of 10:00 would hold information up to 10:05, a silent
  look-ahead.
- **Closing the last bar at 18:25 and dropping the closing call.** Rejected (I1.9): the
  call sets the last price of the day; dropping it would lose information and break the
  reconciliation.
- **Folding the closing call into the 18:25 bar.** Rejected (I1.8): that bar would carry
  prints from after its label.
- **Session-anchored grid** (bars counted from each session's open). Rejected (I1.8): a
  session opening off the grid would shift every bar, and the live feed would depend on
  the opening time.
- **Filling empty bars** (previous close, zero volume). Rejected (I1.12, 0003).
- **Storing the continuous series.** Rejected (I1.15): it depends on the rule, the
  adjustment and the anchor, and would go stale with each new contract.
- **Adding futures to `B3Dataset`.** Rejected (I1.17): contracts have no `security_id`
  and no corporate events; one class for both would blur both APIs.

## Consequences

- `ibexQuant[s3]` brings `b3-data-collector` as a dependency of the download module only.
- Building the existing history downloads about 130 MB per session from S3 once, roughly
  16 GB for the current coverage; the curated bars stay in the megabytes.
- `ibexquant-data-config` gains the calendar, specification and coverage tables, each
  row with its source.
- P1 is resolved for bars built from history; E3 uses I1.8 for the live feed and must
  handle revised live bars.
- Volume and dollar bars, other futures, intraday equities, options and the live feed
  handler are later work orders on top of I1.1–I1.17.

## Amendments

- **2026-12-03** — Stage 1 (reference data) settles how I1.13 and I1.14 are kept. The
  tables named `*.csv` above are YAML documents under the overrides root, read like
  `ticker_links.yaml` (`version: 1`, strict schema, SHA-256 of the file kept by the
  builds that use it):
  - `calendars/<name>.yaml`: one holiday list per calendar, in a format shared by every
    calendar, with the range it is complete for (`complete_from`, `complete_to`).
    `HolidayCalendar` reads any of them and raises outside that range, so a list that has
    run out never passes for a year without holidays. `b3.yaml` holds the B3 holidays of
    2026–2027. `anbima.yaml`, ANBIMA's national holidays of 2001–2099, is a second
    instance of the format and the independent check of the B3 list: every ANBIMA holiday
    on a weekday is a B3 holiday. Nothing is derived from it in this work order (a
    business-day convention for the CDI belongs to the consumer that needs it).
  - `intraday/trading_hours.yaml`: the regimes of each product group, back to back, and
    the exceptions of single sessions in the same file (no separate
    `session_exceptions` table). The regimes start on 2026-03-09, before the first
    session collected. B3's *Ofícios Circulares* give the start of the closing call, not
    its end: `closing_call_end` is 18:30, observed in the trades (the call executes from
    18:30:00 to 18:31:28), and says so in the regime's notes.
  - `intraday/coverage_gaps.yaml`: only the reasons of the known gaps. Whether a session
    is covered (I1.12) is computed by the build from the files it found, so a new gap
    shows up without anyone recording it.
  - `futures/contract_specs.yaml`: the versioned specification of I1.14. When the 15th of
    the month is a Sunday, the two Wednesdays are equally near and B3 takes the later one
    (WING26 expired on 2026-02-18).
- **2026-12-03** — Not in the grid, by scope: the equities market, its closing auction
  (whose last prints can come minutes after the nominal close) and its after-market. The
  grid covers the index futures of this work order; the equities intraday work order adds
  its own group to `trading_hours.yaml`.
