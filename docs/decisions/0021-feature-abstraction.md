# 0021 — `Feature` abstraction and concrete nodes

- Status: Accepted
- Date: 2026-12-15
- Phase: 2
- Work order: WO-0009

## Context

Phase 1 delivered the numerical layer (0008): ten batch kernels, their incremental states,
one observation-time helper and the exponential conversions. Every kernel is a pure function
over a wide DataFrame, and every state reproduces its kernel one scalar at a time. Kernels
answer *how* to compute; nothing yet answers *what* to compute.

Used directly, the kernels repeat the problems 0001 set out to remove. A script that computes
momentum and volatility from the same returns must:

1. order the calls by hand (`log_returns` before `rolling_sum`);
2. share intermediate results by hand, or compute them twice;
3. work out each warm-up by hand (1 bar of the return plus 19 of the window);
4. offer nothing a cache could key on;
5. rebuild the same chain with states for live execution — a second implementation of the
   same logic, the divergence that parity exists to prevent.

0001 decided the answer in principle (A1–A3: declarative, immutable features forming a DAG,
with batch and incremental execution from one definition). This record fixes the contract:
what a `Feature` is, which kinds of node exist, how a graph is executed before the
`FeatureSet` of Phase 3 exists, and which nodes Phase 2 ships.

WO-0009 also asks for the features of strategy S002 (amendment 1 of 2026-12-09, from section
9.1 of its specification), and makes three requirements explicit: a node with several inputs
from the same panel (`high`, `low`, `close`); nodes composed of other nodes with their own
lags, whose lookback propagates through the composition; and a test that a feature does not
look ahead.

The decisions keep the identifiers of the design discussion, grouped in four blocks:
the contract (D2.1–D2.4), node kinds and execution (D2.5–D2.11), ergonomics (D2.12–D2.17)
and the catalogue (D2.18–D2.19).

## Decision

### The contract

#### D2.1 — Lookback: past observations beyond the current one

`lookback` is the number of past observations, beyond the current one, a node needs to emit
its first valid value. It is the definition the kernels and states already use (0008). A
node with `lookback == 0` has a value from its first observation (`Field`, cross-sectional
nodes).

```text
lookback(node) = own_lookback(node) + max(lookback(input) for input in inputs)
```

The first valid value of a node needs `own_lookback + 1` valid values of its input, and the
oldest of them exists only after the input's own warm-up. With no inputs, the maximum is 0.

| Node | Own | Inputs | Total |
|---|---|---|---|
| `Field("close")` | 0 | — | 0 |
| `LogReturn(close)` | 1 | 0 | 1 |
| `RollingSum(LogReturn(close), 20)` | 19 | 1 | 20 |
| `EwmaVolatility(LogReturn(close), decay=0.94)` | 112 | 1 | 113 |
| `close / Sma(close, 20)` | 0 | max(0, 19) | 19 |
| `Lag(LogReturn(close), 5)` | 5 | 1 | 6 |

The numbers are observations, not sessions (0003): for an asset with gaps, the warm-up in
sessions is longer, so the lookback is the minimum history to load. Exponential nodes take
their own lookback from `exponential_lookback(alpha, tolerance)` (0008, D1.6).

The lookback is guaranteed by a contract test, not by documentation (D2.10): on data without
gaps, the number of leading `NaN` in a node's batch output equals its lookback.

#### D2.2 — Immutability: frozen dataclasses with identity from the base class

A node never changes after construction. If `window` could change from 20 to 60, the node
would compute one thing and identify as another, and a cache would serve the wrong result
silently.

- Concrete nodes are `@dataclass(frozen=True, eq=False)`. Any assignment after construction
  raises `FrozenInstanceError`; mypy rejects it statically.
- `eq=False` leaves equality and hashing to the base class, defined by the key (D2.3): one
  rule for identity, not two.
- Validation normalizes values (`np.int64(20)` becomes `20`), and the normalized value
  replaces the original in `__post_init__` through `object.__setattr__`. This is the only
  place the bypass is used.
- `key` and `lookback` are `functools.cached_property`: computed once, stored in the instance
  `__dict__`, which a frozen dataclass allows. No `slots=True`, which would remove that
  `__dict__`.
- Immutability is a strong convention, not an absolute guarantee: `object.__setattr__` can
  bypass any lock in Python. The goal is to prevent accidents, as in `Panel` (0002).

A consequence settles a question of Phase 3: **the graph is acyclic by construction**. A
node can only receive nodes that already exist, and no node can be changed later to point
back. The `FeatureSet` does not need cycle detection.

#### D2.3 — Key: what determines the output, in canonical form

The key serves deduplication inside a graph and, with the `Panel` fingerprint, the cache of
Phase 3 (0005, D0.3b). Equal keys must imply identical outputs:

```text
key = (qualified class name, version, canonical parameters, keys of the inputs)
```

- **Qualified class name** — module and qualified name
  (`ibexQuant.features.nodes.rolling.RollingSum`), so two classes with the same name in
  different modules never collide.
- **Version** — `version: ClassVar[int] = 1` on every node class. When the output of a node
  changes for the same parameters, its version goes up and old cache entries stop matching.
  The rule covers kernel changes too: the fix of constant windows in `rolling_zscore`
  (Phase 1) changed outputs for unchanged parameters, so every node over a kernel whose
  output changes bumps its version in the same commit.
- **Exact floats, no rounding.** Two kinds of error are possible, with very different costs:

  | Error | Effect | Cost |
  |---|---|---|
  | Two equal nodes with different keys | The same computation runs twice | Small waste, correct result |
  | Two different nodes with the same key | One feature receives the other's result | Wrong, silent result |

  Rounding avoids the first and creates the second, and values near a rounding boundary still
  split. Parameters come from what users write (`20`, `0.94`), so computed floats are rare;
  `alpha_from_span(20) == 2 / 21` holds exactly.
- **Normalized types** — validation returns Python `int` and `float`, so `np.float64(0.94)`
  and `0.94`, or `span=20` and `span=20.0`, produce one key.
- **Equality and hashing come from the key.** `==` means "the same feature". It is never
  overloaded as an element-wise comparison (D2.12).
- The key is a nested tuple: readable and hashable. The disk cache of Phase 3 derives a
  SHA-256 digest from its `repr`, which is deterministic for strings, integers and floats;
  the built-in `hash()` is not, because string hashing is randomized per interpreter.

#### D2.4 — Validation at construction, with the kernels' validators

Every node validates its parameters when created, with the validators the kernels use
(`ibexQuant._validation.require_integer`, `require_real`), so that each rule exists in one
place (0008). `RollingSum(x, window=0)` fails on the line that wrote it, not inside a
backtest hours later. Kernels keep validating too, because they are public functions; the
duplicate check costs microseconds.

Inputs must be `Feature` instances. Passing a column name, the habit of the previous design
(`RollingSum("close", 20)`), raises `TypeError` with a message that says so.

What a node cannot know is checked at evaluation: a `Field` name that the `Panel` lacks
raises the `Panel`'s own `KeyError`.

### Node kinds and execution

#### D2.5 — Four kinds of node, as subclasses

The incremental contract of Phase 1 — one state per asset, scalar in, scalar out — fits
time-series kernels. Three kinds of node do not fit it: a field read from the panel, a node
combining several inputs of the same cell, and a cross-sectional node that needs the whole
row and the universe mask.

| Kind | Examples | Inputs | Own lookback | Incremental mode |
|---|---|---|---|---|
| `Field` | `Field("close")` | none | 0 | the bar's value |
| `ElementwiseFeature` | `Div`, `Log`, the Parkinson term | one or more | 0 | `compute` on the bar's row |
| `TimeSeriesFeature` | `LogReturn`, `Ema`, `Lag` | exactly one | from the kernel | one `IncrementalState` per asset |
| `CrossSectionalFeature` | `CsRank`, `CsZScore` | exactly one | 0 | `compute` on the bar's row, with the mask row |

Only time-series nodes keep a past. The other kinds depend on the current bar alone, so
their incremental mode is their batch `compute` applied to a one-row DataFrame — the rule
0008 already adopted for cross-sectional kernels (amendment of 2026-09-28). Their parity is
one function, tested by requiring row-by-row application to equal whole-frame application.

The kind is the class, not a flag. Each kind has the signature it needs, and mypy checks it:

```python
class TimeSeriesFeature(Feature):
    def compute(self, values: pd.DataFrame) -> pd.DataFrame: ...
    def make_state(self) -> IncrementalState: ...


class ElementwiseFeature(Feature):
    def compute(self, *values: pd.DataFrame) -> pd.DataFrame: ...


class CrossSectionalFeature(Feature):
    def compute(self, values: pd.DataFrame, universe_mask: pd.DataFrame) -> pd.DataFrame: ...
```

A cross-sectional node has no `make_state` to call by mistake, and a time-series node never
receives the mask. `Field` is its own concrete class, the leaf of every graph.

Time-series nodes take exactly one input. Every current kernel has one, and features over
several fields are built by composition: the Parkinson volatility of S002 is an element-wise
term `ln(high / low)` followed by a time-series EWMA. A two-input time-series node (a rolling
correlation) needs a joint observation time — what happens when only one series has a gap —
and is decided when it is first needed.

#### D2.6 — `make_state` is a factory; composition needs no new rule

`TimeSeriesFeature.make_state()` returns a new, empty state on every call; whoever executes
the graph creates one per asset and per time-series node. The states are the Phase 1
classes (`EmaState`, `EwmaVolatilityState`...), unchanged.

Chaining states needs no rule of its own, because of 0008, D1.11: a `NaN` input is not an
observation. In `RollingSum(LogReturn(close), 20)`, the first bar's `NaN` return is not
counted by the rolling sum, as in batch; a gap in `close` leaves both states untouched and
both emit `NaN`; a cross-sectional `NaN` for an asset outside the universe is "no
observation" for any time-series node above it. `NaN` as "not observable" (0003) is what
keeps both modes equal whatever the shape of the graph.

A single composite state for a whole graph is the streaming engine's concern (Phase 7).

#### D2.7 — `evaluate` and the reference incremental evaluation

Phase 3 brings the `FeatureSet` (DAG, cache, `to_matrix`). Before it, the nodes still need
one way to run, for their tests and for S002. Two functions, in
`features/core/evaluation.py`:

```python
def evaluate(feature: Feature, panel: Panel) -> pd.DataFrame: ...


def evaluate_incremental(feature: Feature, panel: Panel) -> pd.DataFrame: ...
```

- **`evaluate`** walks the inputs recursively and computes each node once with its batch
  `compute`. Results are memoized by key **for the duration of one call only**, so a node
  shared inside one graph runs once. There is no cache across calls, no disk and no
  fingerprint: that remains Phase 3. The output has the panel's index and symbols.
- **`evaluate_incremental`** replays the panel bar by bar: inside each bar, nodes run in
  dependency order; time-series nodes update one state per asset; the other kinds apply
  `compute` to the bar's row. All assets of a timestamp are processed together, the
  synchronization requirement already recorded for streaming.

`evaluate_incremental` is slow on purpose. It is a reference implementation, not the
streaming engine: the parity tests use it, a user can run it on real data, and the Phase 7
engine will be tested against it. It lives in `src`, not in the tests, for that reason.

#### D2.8 — The universe mask comes from the `Panel`

`evaluate` and `evaluate_incremental` pass `panel.universe_mask` to cross-sectional nodes;
nodes have no mask parameter. This is the `Panel` contract (0002) and 0004: the mask is
consumed only by cross-sectional nodes and by `to_matrix`, never by time-series nodes.

- The mask is a timestamp × symbol table, so a universe that changes over time — an index
  followed by the effective date of each portfolio (0015) — needs nothing more:
  `B3Dataset.panel(universe="IBOV", ...)` builds it. Time-series features run over each
  asset's whole history, so an asset entering the universe arrives warmed up; a rank at *t*
  includes only the members at *t*.
- A `Panel` built without a mask is all `True`, so "every asset" needs no special case.
- Another universe means another `Panel`, through `Panel.with_universe_mask`. No second mask
  travels through the graph.
- In incremental mode, the mask row of *t* must be known at *t*. The point-in-time universe
  of 0015 guarantees it; the guarantee belongs to DATA.
- A strategy consumes at *d* the value of *d − 1* (D2.17), so a cross-sectional value used on
  the first session of a new index portfolio was computed among the members of the previous
  one. Whether that matters is the strategy's decision; previews are published before the
  effective date.

#### D2.9 — `SessionsSinceLastObservation` is deferred

The node of pending item P2 counts sessions without a price, so it has to see exactly the
`NaN` that every state ignores (D1.11). It runs in calendar time, not observation time: a
fifth kind of node with a contract of its own. S002 does not need it (its universe has a
liquidity filter, and liquid assets rarely have gaps). It is deferred to the first universe
of illiquid assets that needs it, with this design note.

#### D2.10 — Four contract tests for every node

One parametrized list of example nodes, at least one per concrete class, runs four tests.
Each example carries its expected scale behaviour, `invariant` or `level` (D2.17):

1. **Lookback** — on data without gaps, the number of leading `NaN` equals
   `feature.lookback` (D2.1).
2. **No look-ahead** — for several cut points *t*, `evaluate` on the panel truncated at *t*
   gives, on row *t*, the value `evaluate` gives on the full panel, within the tolerance of
   0008 (`rtol = 1e-9`, `atol = 1e-12`). This is the test WO-0009 requires: removing the bars
   after *t* does not change the value at *t*.
3. **Parity** — `evaluate_incremental` equals `evaluate` within the same tolerance (0001, A3).
4. **Scale** — every price field of the panel (`open`, `high`, `low`, `close`) is multiplied
   by a constant *c* (for example 7.3) and the node is evaluated again. *Amended on
   2026-12-17 (R1): one factor per asset, and a third declaration; see Amendments.* An example declared
   `invariant` (returns, z-scores, ranks, F1–F3) gives the same output; one declared `level`
   (F0, `Sma` or `Ema` over a price) gives the output multiplied by *c*; both within the
   tolerance of 0008. This turns the review criterion of 0005, D0.3a into an automatic
   check, without the algebra of units rejected below (D2.17).

A further test fails if a concrete subclass of `Feature` is missing from the list, so a new
node cannot skip the battery.

#### D2.11 — Layout

Following 0001, A8:

```text
src/ibexQuant/features/
├── kernels/            # Phase 1, unchanged
├── core/
│   ├── feature.py      # Feature, the three abstract kinds, operators
│   └── evaluation.py   # evaluate, evaluate_incremental
└── nodes/
    ├── source.py       # Field
    ├── arithmetic.py   # Add, Sub, Mul, Div, Neg, Log
    ├── returns.py      # SimpleReturn, LogReturn
    ├── rolling.py      # RollingSum, RollingStd
    ├── moving_averages.py
    ├── volatility.py
    ├── lags.py
    ├── normalization.py
    ├── cross_sectional.py
    └── compositions.py # named compositions (D2.16)
```

Node modules mirror the kernel modules, so a node and its kernel are found by the same name.

### Ergonomics

#### D2.12 — Arithmetic operators, no comparison operators

`Feature` overloads `+`, `-`, `*`, `/` and unary `-`, returning `Add`, `Sub`, `Mul`, `Div`
and `Neg` nodes. Either operand may be a real number (`2 * x`, `x / 2`); the number is a
parameter of the node, validated as finite, and enters the key together with its position,
so `x / 2` and `2 / x` differ. The explicit classes remain available: the operator only
calls them.

```python
parkinson_term = Log(high / low) / (2 * math.sqrt(math.log(2)))
```

This is the convention of public research frameworks: infix arithmetic, named functions for
anything over time or across assets (Qlib expressions, Zipline's Pipeline factors, the
"101 formulaic alphas" notation). The time-series nodes (`Lag`, `Ema`...) have no operator
and are always written out, which is where look-ahead hides. `repr` shows the explicit tree.

Not overloaded:

- `==`, `!=`, `<`, `<=`, `>`, `>=`: `==` is identity (D2.3), and ordering operators returning
  nodes would break `sorted`, `max` and every container that compares. Comparisons, when
  needed, become named nodes.
- `**`, `abs` and the rest: no feature requires them yet.

#### D2.13 — Undefined cases of element-wise nodes

| Case | Rule | Precedent |
|---|---|---|
| Division by zero (`x / 0`, `x / y` with `y == 0`) | `NaN`, never `inf` | Zero dispersion yields `NaN` in the z-scores (0008); an `inf` breaks any model |
| A literal zero divisor (`Div(x, 0)`) | `ValueError` at construction | D2.4 |
| `Log(x)` with `x <= 0` | `ValueError` at evaluation, in both modes | `log_returns` rejects non-positive prices; it is a data error, and hiding it is worse than failing |
| `NaN` in any input | `NaN` | 0003 |

Failing loudly on `Log(x <= 0)` is right for historical data. Live, a bad value would stop
the pipeline in the middle of a session, so the policy for invalid live data (`NaN` and an
incident, for example) is a requirement of Phase 7 and E3, not of this record.

#### D2.14 — Exponential nodes: one canonical `alpha`, named constructors

Exponential kernels take one `alpha` in the pandas sense (0008, D1.7), but users think in
spans, half-lives and the RiskMetrics decay. Exponential nodes store **one canonical field,
`alpha`**, and offer named constructors:

```python
Ema.from_span(close, 2)  # alpha = 2 / 3
Ema.from_halflife(close, 10)
EwmaVolatility.from_decay(u, 0.94)  # alpha = 0.06
Ema(close, alpha=2 / 3)  # direct
```

- One source of truth for identity: `Ema.from_span(close, 2)` and `Ema(close, alpha=2 / 3)`
  are the same node, with one key.
- The constructor's name makes the decay/alpha confusion of D1.7 impossible.
- `tolerance` is a field, defaulting to `DEFAULT_EXPONENTIAL_TOLERANCE` (1e-3), and enters
  the key: the same EMA with two tolerances has two lookbacks and is two nodes.
- The cost is a `repr` that shows `alpha=0.666...` instead of `span=2`.

#### D2.15 — Names are not part of a node

A node has no name, and its key does not include one. Column names are given when a set of
features is assembled (Phase 3); until then `evaluate` returns one DataFrame and `repr`
describes the node. The key says *what* is computed; a name is a label chosen by whoever
uses it. With the name in the key, the same EMA called `anchor` in one study and `ema2` in
another would be computed and cached twice.

#### D2.16 — Generic compositions in the library, parameters in the research repository

Named features that are compositions of nodes are **functions that return nodes**, not new
classes. Their lookback, key and parity follow from the nodes they build:

```python
def low_excursion(low: Feature, anchor: Feature) -> Feature:
    """ln(low_t / anchor_{t-1}): the day's low against the previous anchor."""
    return Log(low / Lag(anchor, 1))
```

The library holds the generic compositions, with every parameter **required** and no
strategy's values as defaults. Each strategy's parameters (for S002, `span=2` and
`decay=0.94`) live in the private research repository, which imports the library and applies
them. Tests in this repository use common market values as examples.

#### D2.17 — Consumption: timing and scale invariance

**Timing.** A node's value at *t* uses only bars up to *t* (0001, A5), and its observation
time is the close of *t* for daily bars, the bar's timestamp for intraday bars. The lag
between that instant and a decision belongs to the consumer, not to the feature: a strategy
uses at session *d* only values of *d − 1* or earlier, which E1 already encodes by indexing
orders by decision session (0017, B1.17). A feature such as `low_excursion`, which uses the
low of *t*, sits on row *t* and can only inform decisions from *t + 1*.

**Scale invariance — a refinement of 0005, D0.3a.** D0.3a requires every feature computed on
adjusted prices to be scale invariant, because the adjusted level of a past session changes
when a later event rewrites the factor. S002's price anchor is an EMA of the adjusted close:
a price level. It is legitimate in two cases, which this record admits as exceptions:

1. as an **intermediate** of a scale-invariant feature, such as the ratio `low / anchor`;
2. as a **level consumed against the bars of the same panel**, through one of the two exits
   that exist:
   - **E1 on the same panel**, under 0017, B1.20: a level computed at *d − 1* and compared
     with the bars of *d* in one `total_return` panel is on the same scale even on an
     ex-session;
   - **a signal price**, under 0020, SG1.6: the level leaves the feature on the scale of
     the panel it was computed on, and the strategy that produces the signal converts it to
     the raw scale at `decision_time` with DATA's conversion functions. With the panel
     anchored at `decision_time` the ratio is 1, but the conversion is still the producer's
     step, never the feature's.

Outside these cases D0.3a stands, and a level has no other way out. Following D0.3a, each
node states in its docstring whether it is scale invariant, the feature catalogue carries the
same field, and the scale test of D2.10 checks the declaration. 0005 carries a dated
amendment pointing here.

### Catalogue and plan

#### D2.18 — Nodes shipped in Phase 2

| Kind | Nodes |
|---|---|
| Source | `Field` |
| Time-series (one per Phase 1 state) | `SimpleReturn`, `LogReturn`, `RollingSum`, `RollingStd`, `HistoricalVolatility`, `Sma`, `Ema`, `EwmaVolatility`, `Lag`, `RollingZScore` |
| Element-wise | `Add`, `Sub`, `Mul`, `Div`, `Neg` (D2.12), `Log` |
| Cross-sectional | `CsRank`, `CsZScore` |
| Compositions (functions) | `price_anchor`, `parkinson_term`, `parkinson_ewma_volatility`, `low_excursion`, `low_excursion_z` |

The S002 features of priority 1 (WO-0009, amendment 1), with the lookback D2.1 computes:

| Id | Composition | Scale invariant | Lookback |
|---|---|---|---|
| F0 | `price_anchor(close, span)` = `Ema.from_span(close, span)` | No: a level (D2.17) | 7 with `span = 2` |
| F1 | `parkinson_ewma_volatility(high, low, decay)` = `EwmaVolatility.from_decay(parkinson_term(high, low), decay)`, with `parkinson_term(high, low)` = `Log(high / low) / (2 * sqrt(ln 2))` | Yes | 112 with `decay = 0.94` |
| F2 | `low_excursion(low, anchor)` = `Log(low / Lag(anchor, 1))` | Yes | 8 |
| F3 | `low_excursion_z(excursion, volatility)` = `excursion / Lag(volatility, 1)` | Yes | 113 |

F1 applies RiskMetrics (zero mean, 0008, D1.8) to the Parkinson term instead of a return.
F3's first value comes on the 114th observation.

The priority 2 features of S002 and the rolling quantile and median kernels they need are
outside WO-0009.

#### D2.19 — Implementation steps

1. `core/feature.py` (`Feature`, the three abstract kinds, operators), `nodes/source.py`,
   `core/evaluation.py` and the contract battery (D2.10).
2. The ten time-series nodes, with the exponential constructors (D2.14).
3. The element-wise nodes, with the rules of D2.13.
4. `CsRank` and `CsZScore`.
5. `nodes/compositions.py` with F0–F3, and `scripts/check_features.py` on real data from
   `B3Dataset`.
6. The roadmap and pending items in this directory's README.

The feature catalogue and the delivery report go to the private research repository.

## Alternatives considered

- **Plain classes with private attributes and properties**, as `Panel`. Full control, but an
  `__init__` and one property per parameter in 20 nodes. Rejected for frozen dataclasses
  (D2.2).
- **Rounding floats in the key.** Trades a harmless duplicate computation for a possible
  silent collision (D2.3).
- **Node kind as an attribute** (`kind = "cross_sectional"`) checked with `if` in the
  evaluator. Errors would surface at run time instead of in mypy (D2.5).
- **Extending the state contract to several inputs** (`update(*values)`). Element-wise nodes
  have no past, so a state would only wrap one function; the row-wise rule of 0008 already
  covers them (D2.5).
- **A composite state per graph** in Phase 2. That is the streaming engine (Phase 7, D2.6).
- **Keeping `evaluate_incremental` in the tests only.** The Phase 7 engine and checks on real
  data need it too (D2.7).
- **A mask parameter per cross-sectional node**, or **the mask as a boolean node** (a
  liquidity filter computed by features). The first lets two masks travel through one graph;
  the second mixes universe construction, owned by DATA (0015), into feature computation.
  The second remains a possible extension (D2.8).
- **No operators**, writing `Div(Log(Div(high, low)), ...)`. Correct but unlike any public
  research notation, and the arithmetic hides nothing a reader must check (D2.12).
- **Four optional decay parameters** (`span`, `halflife`, `decay`, `alpha`, exactly one set),
  as in pandas and Polars. The same EMA would have keys that depend on how it was written,
  and `repr` would carry three `None` (D2.14). Polars itself stores only `alpha` internally.
- **Names in the node or in the key** (D2.15).
- **Classes for named features**, or **strategy parameters as defaults** in the library
  (D2.16). The first adds code with nothing to test beyond the composition; the second puts
  a strategy's parameters in the public repository.
- **Scale invariance as a computed attribute** — a scale degree per node (prices 1, ratios
  0, `Log` requiring 0). It would catch a MACD in currency automatically, but it is a small
  algebra of units, and F0 is the only exception so far. The scale test of D2.10 verifies
  each declaration at the cost of one more evaluation; the computed degree remains a
  possible extension (D2.17).

## Consequences

- Features are declared, not computed: order, sharing and warm-up follow from the graph, and
  the lookback of any feature is one attribute.
- Every node passes the same four contract tests; a node that is not registered fails the
  suite.
- S002 gets F0–F3 as composed nodes, guaranteed not to look ahead, with batch and incremental
  modes equal.
- The `FeatureSet` of Phase 3 receives acyclic graphs with stable keys and a reference
  incremental evaluation to test against.
- Changing a kernel's output means bumping the version of every node over it.
- Pending item P2 (`SessionsSinceLastObservation`) stays open, for the first illiquid
  universe that needs it (D2.9).
- Phase 7 and E3 need a policy for invalid live data, where failing loudly as in D2.13
  would stop a session.
- Possible extensions, none scheduled: the mask as a node (D2.8), two-input time-series
  nodes with a joint observation time (D2.5), comparison nodes (D2.12), a computed scale
  degree (D2.17), and the composite state of Phase 7 (D2.6).

## Amendments

- **2026-12-17** — Implementation details recorded during WO-0009, none of which changes a
  decision:
  - **`SourceFeature`.** The source kind of D2.5 is an abstract class in
    `features/core/feature.py`, with `read(panel)`; `Field` is its node. The evaluator
    dispatches on the kind, so `features/core` never imports `features/nodes`, which imports
    it.
  - **Operators in step 3.** The operators of D2.12 arrived with the element-wise nodes they
    build, not in step 1 as D2.19 listed. `Feature` imports those nodes inside a helper, the
    one local import the dependency direction requires.
  - **Aligned outputs.** `evaluate` and `evaluate_incremental` reject a node whose output is
    not a DataFrame with the panel's index and symbols, naming the node, instead of letting a
    misaligned result propagate.
  - **Shared bases.** `BinaryFeature` (operands, literal slots in the key) and
    `ExponentialFeature` (canonical `alpha`, `tolerance`, named constructors) are abstract
    bases in `features/nodes`; the contract battery ignores abstract classes.
  - **Contract evidence.** The battery holds 40 cases. `scripts/check_features.py` runs the
    S002 compositions on the IBrX 100 of 2025 with 150 warm-up sessions (109 assets,
    400 sessions): no difference when the panel is cut, a largest incremental–batch
    difference of 7.1e-15, and scale ratios of exactly 7.3 for the level and 1 for the
    invariant features.
- **2026-12-17 (HQ review, R1)** — D2.10, test 4: **one factor per asset**. A common factor
  checks only that a node does not mix scales globally, but the risk of D0.3a is per asset: a
  corporate event rescales one asset's adjusted history and leaves the others untouched. With a
  common factor, a ranking of price levels across assets keeps its order and passes; with one
  factor per asset it changes. The test now multiplies each asset's price fields by its own
  factor (distinct, on both sides of 1), and each case declares one of three behaviours:
  - `invariant` — the output is unchanged;
  - `level` — the output of each asset is multiplied by that asset's factor;
  - `scale_dependent` — the node compares price levels across assets, forbidden on an
    adjusted panel; the test requires the output to change, which shows it catches the case.

  `CsRank(Field("close"))`, declared `invariant` until now, becomes the `scale_dependent`
  example. Cross-sectional nodes are invariant only over inputs that are invariant per asset;
  the docstring of `nodes/cross_sectional.py` says so, and `scripts/check_features.py` uses one
  factor per asset as well. F0–F3 keep their declarations.
