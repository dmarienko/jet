# Jet

A strategy is written as a short scheme of expressions over (time, symbol) and named blocks, evaluated into plain
arrays, and run bar by bar by one numba engine that repeats Qubx's simulator: the same strategy gives the same fills
as a Qubx simulation, in seconds.

## How a run works

1. **In Python**, a strategy's slots (`universe`, `entry`, `size`, `target`, `risk`, ...) are evaluated on the market
   data into arrays per bar and symbol (`jet.simulation.Simulator.inputs`). Values a Qubx strategy reads at its decisions
   (any `ta` indicator, `age`, a symbol's taker imbalance) are computed on each symbol's series as Qubx's context builds
   it: by Qubx's own indicator code, or by a numba plugin that gives the same values.
2. **In numba**, one engine runs bar by bar over those arrays (`jet.engine.core`): Qubx's simulated exchange and
   account (`jet.engine.exchange`) with a tactic placing and cancelling orders on it (`jet.engine.ladder`,
   `jet.engine.market`, `jet.engine.limit`).

The engine repeats Qubx's simulator:
- each bar arrives as four updates (open; low then high, or high then low; close); quotes at +- half a tick;
- resting limits fill at their own price as maker; a limit crossing the quote when placed and market orders fill at
  the quote as taker; a fill at placement is booked before the order call returns, as Qubx delivers it;
- `trade()`'s sizing on lot and tick grids with minimum size and notional; fees, funding (each record at its own
  time) and position booking;
- the universe: a symbol asked to leave while holding a position stays until flat; updates at one time come in the
  order of Qubx's data iterator, rebuilt when a symbol joins (its warmup history first) or leaves; a scheduled event runs
  once the iterator has handed out the next update.

```python
from jet import BySide, Fees, FixedRisk, Funding, Market, MarketCap, Stop, Strategy, Top, Where
from jet import close, load, position, simulate, ta

# - the symbols: every symbol on one of the universe's lists over the period; their 1m bars and funding, the caps
# - and daily bars the universe ranks on, read from Qubx storages (URIs as StorageRegistry takes them) once and kept
# - in ~/.jet/cache (load(..., folder=...) for another place)
top20 = Top(20, by=MarketCap(stamps=7), every="1d at 00:00:30")
data = load(universe=top20, timeframe="1m", funding=True, storage="<bars and funding>", aux="<caps and daily bars>",
            start="2023-01-01", stop="2024-01-01")

# - moving averages crossing: +1 where the fast one crosses over the slow one, -1 where it crosses under, 0 elsewhere
# - (no new target)
# - periods in bars of the data, as Qubx takes them: 6h and 48h of 1m bars
fast, slow = ta.ema(close, 360), ta.ema(close, 2880)
above, was_above = fast > slow, fast.lag("1m") > slow.lag("1m")
cross = Where(above & ~was_above, 1, Where(~above & was_above, -1, 0))

ma_cross = Strategy(
    universe=top20,
    target=cross * FixedRisk(0.01, per_symbol=True),  # - 1 % of equity lost at the stop, split over the symbols
    execution=Market(),
    risk=BySide(long=Stop(price=position.open_price - 0.03 * close), short=Stop(price=position.open_price + 0.03 * close)),
    costs=Fees(maker=0.0002, taker=0.0005) + Funding(),
)
runs = simulate(data, fast_slow=ma_cross, start="2023-01-02", capital=100_000, warmup="1d")
runs["fast_slow"].figures()              # - and .fills, .equity, .curve()
runs["fast_slow"].to_qubx().tearsheet()  # - a Qubx TradingSessionResult: its metrics, reports, tearsheet (Qubx[viz])
```

## Built so far

- Expressions (`jet.expressions`): `Array`, numbers, `+ - * /`, comparisons, `& | ~`, `Where`; `close`, `high`, `low`,
  `ohlc`, `age`; `x.lag(...)`, `x.ret(...)`, `x.median(across="universe")`, `x.true_within(...)`, `InUniverse()`, `Buckets(...)`,
  `strategy.entries`; `Bars(timeframe, symbol)` with `ret`, `lag` and `quantile` on their own grid.
- Indicators (`jet.indicators`), as a Qubx strategy reads them at its decisions, periods in bars as Qubx takes them:
  - `ta.<name>(source, ...)`: any indicator of `qubx.ta.indicators` under its Qubx name, e.g. `ta.rsi(close, 14)`,
    `ta.super_trend(ohlc, 22, 3.0).utl`, `ta.atr(ohlc, 40)[1]`, `ta.ema(ta.rsi(close, 14), 9)`. Qubx's own code, made
    at a symbol's first decision; later bars are added whole. All the Qubx indicators a run reads are computed in one
    pass over each symbol's series, and equal ones once.
  - Numba plugins (`jet.indicators.plugins`) replace Qubx's code with the same values, faster: `ema`, `sma`, `highest`,
    `lowest`, `rsi` and `atr` (smoothed by `ema` or `sma`). A plugin for another indicator is a module in that folder: a
    `NumbaIndicator` subclass named after the Qubx function. Arguments a plugin is not written for run Qubx's code.
  - `TakerImbalance(period)`: the taker imbalance of the last bars, jet's own.
  - `Qubx(function, source, ...)`: the same for any other function that makes a Qubx indicator.
- Universe: `Top(n, by=MarketCap(stamps=...), every=...)` from market caps and a venue's daily bars, rebuilt each day
  n days, weeks, months, quarters or years: `"1d at 00:00:30"`, `"2w on SUN at 00:00"`, `"1mo at 00:00:30"`, `"1q at
  00:00"`, `"1y at 00:00"`. Other spellings raise.
- Decisions at each bar's close, its last second (Qubx's schedule "1Min -1s"); `Strategy(schedule=...)` defaults to the
  data's timeframe. Runs: `simulate(data, strategy, **settings)` gives a Result, `simulate(data, name=strategy, ...)` a Result
  each by name, on one simulator.
- Data: `load(universe=Top(...) or symbols=..., timeframe=..., volumes=..., funding=..., series=[Bars(...)], storage=...,
  aux=..., start=..., stop=..., folder=...)` (`jet.loading.Loader`): the symbols on any of the universe's lists over
  the period (each list from what was known before its day), the bars of the timeframe, volumes and funding when asked,
  other bars from `series_history` before the start; read once and kept in `folder` (~/.jet/cache): one file per table
  with the range it covers, a later load reading from storage only what is not there. Symbols missing are read in
  batches, a year per query. Qubx's logger (at INFO) shows what comes from the cache and what is read. A strategy
  reading what the data lacks raises an error naming the argument.
- Execution: `Ladder` (with `entry` and `size`), `Market` (with a target sized by `FixedRisk` or `InverseVolatility`,
  Qubx's FixedRiskSizer and InverseVolatilitySizer; per symbol: divided by the universe's size at the decision), `Limit`
  (with a `Stagger` target). Limits: `MaxPositions`. Costs: `Fees`, `Funding`.
- Risk: `Take`, `Stop`, `TimeExit`, `Exit`, in `BySide(long=..., short=...)` or outside it (both sides).
  - `Ladder`: `Take` (a price per number of adds), `TimeExit` (with `part=`), `Exit`.
  - `Market`: per side one `Stop` and one `Take` in `BySide` (`position.open_price` -+ a number times one
    volatility expression), `TimeExit`, `Exit`, all closing the whole position.
  - `Limit`: none yet.
  - Anything else raises an error naming it.

## Install

Jet runs on Qubx 5.8.2. Qubx 5.x is not on PyPI (PyPI's `qubx` stops at 0.7.39), so the dependency is the git tag
`v5.8.2` of https://github.com/xLydianSoftware/Qubx (`[tool.uv.sources]` in `pyproject.toml`), with the `connectors`
extra. Jet adds bars whole to Qubx's indicators, which give the same values on whole bars as on the updates that build
them; 5.8.2 is the first release where swings and pivots do. From 5.8.0 on, a read from Qubx's iceberg lake fetches
only the row groups and columns it needs, and bars of 2h to 12h are built from the lake's hourly bars.

```bash
uv sync
```

Extras: `viz` (Qubx's charts and tearsheets, and its `%qubxd` notebook setup) and `iceberg` (Qubx's iceberg storage).
`uv sync` installs both with the dev group, which the notebooks in `demo/` need; a Jupyter kernel for this environment:
`uv run python -m ipykernel install --user --name jet --display-name Jet`.

## Layout

- `src/jet/`: the package; `src/jet/engine/` the engine; `src/jet/indicators/` the indicators, with the numba plugins
  in `src/jet/indicators/plugins/`. `tests/`. `demo/`: example notebooks.

## Tests

```bash
uv sync
uv run pytest
```

Each tactic has a small made-up strategy run on a synthetic panel both by Jet and by a Qubx simulation of the same
strategy, compared fill by fill (time, symbol, signed quantity, price, fee).
