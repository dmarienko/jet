# Jet: Just Expression Tester

A strategy is written as a chain of steps over expressions of (time, symbol), evaluated into plain arrays, and run bar
by bar by one numba engine that repeats Qubx's simulator: the same strategy gives the same fills as a Qubx simulation,
in seconds. `docs/chain.md` describes the chain.

## How a run works

1. **In Python**, a chain's steps (`top`, `entry_by` with its tactic, `exit_by`, ...) are evaluated on the market
   data into arrays per bar and symbol (`jet.simulation.Simulator.inputs`). Values a Qubx strategy reads at its decisions
   (any `ta` indicator, `universe.age`, a symbol's taker imbalance) are computed on each symbol's series as Qubx's context builds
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
from jet import FixedRisk, MarketCap, by_side, costs, entry_by, exchanges, exit_by, funding, iff, load, market
from jet import perps, position, simulate, stop, ta, top

# - the symbols: every symbol on one of the universe's lists over the period; their 1m bars and funding, the caps
# - and daily bars the universe ranks on, read from Qubx storages (URIs as StorageRegistry takes them) once and kept
# - in ~/.jet/cache (load(..., folder=...) for another place)
U = exchanges.perps("BINANCE.UM")   # - the venue's USDT perpetuals; fees are declared on it
top20 = perps("BINANCE.UM") >> top(20, by=MarketCap(stamps=7), every="1d at 00:00:30")
data = load(universe=top20, timeframe="1m", funding=True, storage="<bars and funding>", aux="<caps and daily bars>",
            start="2023-01-01", stop="2024-01-01")

# - moving averages crossing: +1 where the fast one crosses over the slow one, -1 where it crosses under, 0 elsewhere
# - (no new target)
# - periods in bars of the data, as Qubx takes them: 6h and 48h of 1m bars; fields are read off the universe
close = top20.close
fast, slow = ta.ema(close, 360), ta.ema(close, 2880)
above, was_above = fast > slow, fast.lag("1m") > slow.lag("1m")
cross = iff(above & ~was_above, 1, iff(~above & was_above, -1))   # - NaN elsewhere: no signal (0 would close)

ma_cross = (
    top20
    >> entry_by(market(cross * FixedRisk(0.01, per_symbol=True)))  # - 1 % of equity lost at the stop, split over the symbols
    >> exit_by(by_side(long=stop(position.open_price - 0.03 * close), short=stop(position.open_price + 0.03 * close)))
    >> costs(U.fees(maker=0.0002, taker=0.0005) + funding())
)
runs = simulate(data, fast_slow=ma_cross, start="2023-01-02", capital=100_000, warmup="1d")
runs["fast_slow"].figures()  # - and .fills, .equity, .curve()
runs.tearsheet()             # - Qubx's reports (Qubx[viz]): also .monthly_returns_table(), .pnl_by_symbols(), .to_qubx()
```

## Built so far

- Sets of instruments (`jet.sets`): `exchanges.perps(exchange, quoted="USDT")`, `exchanges.stocks(exchange)`,
  `exchanges.cfd(exchange)` from Qubx's instrument lookup (delisted ones included); an exchange the lookup has no
  instruments of takes the data's rows (`MarketData(exchange=, market_type=, quote=, calendar=)`); on daily bars of a
  session calendar ("XNAS", sessions from exchange_calendars) a length in days counts sessions. Narrowed with
  `U["BTCUSDT"]`, `U[[...]]` (unknown names skipped with one warning), `U[condition]`, `U[dated]` (a frame of date and
  symbol, a series of lists by date, or a true / false frame of dates by symbols: each list holds from its date to the
  next); joined with `U + V`, also over several exchanges (`B + H`: the data's rows are then named "EXCHANGE:SYMBOL",
  `U["HYPERLIQUID.F:BTCUSDC"]` or `U["BTCUSDC"]` picks one). A condition over Instrument fields alone is read per row:
  `B[B.symbol == B.base + B.quote]`. `P.select(n, by, join=, stay=, stay_to=, distinct=, ...)`: the n rows chosen each
  day by `by`, with filters to join and to stay (`jet.selection`). A set, or any true / false value over one, is a
  universe: `universe >> entry_by(...)`,
  held at times with `.at(schedule)` (Qubx's schedule format), `.if_has_position_then("wait_for_change")` (the
  default) or `("close")` ("wait_for_close" raises until built); rows delisted within a day of a universe change are
  left out, as Qubx's set_universe does.
- Fields are read only off a set (`jet.marketdata.catalog`, listed by `dir(U)`; a typo raises naming the closest):
  `U.close`, `universe.high`, `universe.age`, `U.base`, `U.quote`, `U.exchange`, `U.listed_at` (the row's Qubx
  Instrument), `U.ohlc()` for
  indicators over whole bars, `U["BTCUSDT"].ohlc("1d").close` for one row's bars of another timeframe. `quote_volume` (load(quote_volume=True)),
  `funding_rate` (the last rate paid, held until the next payment; load(funding=True)), `funding_payment` (the rate on
  the bar of each payment, NaN between) and `capitalization` (per asset,
  the last record before the day; load(caps=True, aux=...)), `funding_interval_hours` (the hours the last payment was
  for), `bid` and `ask` (the store's quote table; with `load(fields=("bid", "ask"), fields_timeframe="1m")` they stay
  on their own 1-minute grid and `x.at("1h")` brings a value over them to the bars). `open_interest` raises when
  evaluated: not read yet.
- Expressions (`jet.expressions`): `Array`, numbers, `+ - * /`, comparisons (`< <= > >= == !=`), `& | ~`,
  `iff(cond, a, b=nan)`; `x.lag(...)`, `x.ret(...)`, `x.diff(...)`, `x.isin([...])`, `x.true_within(...)`,
  `x.at(schedule)`, `x.at(schedule).keep_while(keep)`,
  `InUniverse()`, `Buckets(...)`, `strategy.entries`; `Bars(timeframe, symbol)` with `ret`, `lag` and `quantile` on
  their own grid. Expressions are kept in dicts and sets by identity.
- Methods as pandas names them (`jet.methods`): across the rows of the value's set at each bar,
  `x.median(across="symbols")`, `x.rank(across="symbols", desc=, method=, pct=)`, `x.quantile(q, across="symbols")`,
  `x.corr(y, across="symbols")`, `x.sum / mean / count / max / min / std(across="symbols")`; along time
  per row, `x.sum / mean / count / max / min / std("1d")`, `x.log()`, `x.ceil()`, `x ** y`, `x.notna()`, `x.isna()`, `x.quantile(q, over="30d")`, `x.ffill()`,
  `x.between_time("09:30", "16:00", tz=...)`, `x.clip(lower, upper)`, `x.fillna(value)`, `x.ewm(span= / alpha= /
  halflife=)` (`.std()` on a halflife one); across the set's rows per bar, `x.qcut(q, across="symbols")`,
  `x.winsorize(q, across="symbols")`; both pooled,
  `x.quantile((1/3, 2/3), over="30d", across="symbols", min_count=, min_period="30d")` (a tuple of levels gives a
  tuple of quantiles computed together); `x.groupby("base").max()` (across rows with one Instrument field: all, any,
  count, sum, mean, min, max, median) and `x.groupby("hour").ewm(alpha=, start=)`, `x.groupby("date").max()` (along
  time over the bars with one part of their time, up to each bar); `U.days_until(frame, on=, by="symbol")`.
- Times in Qubx's schedule format (`jet.schedules`): `schedule("1h -1s")`, true only on the bar whose decision is the
  first at or after each time; the `at(...)` step with `after=None` (before the bar's first update, or its last
  second), `after="open"` (after the first update, reading the bar's open) or `after="close"`.
- Values known only during the run (`jet.runvalues`): `portfolio.equity`, `portfolio.equity.lag(...)` and `.at(...)`
  over them in a `limit(...)` target, generated as numba code; `tranches(level, times, price, of_lag, flat_within)`
  (`jet.helpers`) for books each holding its leverage from its own time.
- Stop orders to enter: `stops(long=, short=, active=, per_side=, per=, oco=) * FixedLeverage(...)`, filling at the
  level; `entry_by(..., max_entries=n, per="1d")` for n entries a day.
- Indicators (`jet.indicators`), as a Qubx strategy reads them at its decisions, periods in bars as Qubx takes them:
  - `ta.<name>(source, ...)`: any indicator of `qubx.ta.indicators` under its Qubx name, e.g. `ta.rsi(U.close, 14)`,
    `ta.super_trend(U.ohlc(), 22, 3.0).utl`, `ta.atr(U.ohlc(), 40)[1]`, `ta.ema(ta.rsi(U.close, 14), 9)`. Qubx's own code, made
    at a symbol's first decision; later bars are added whole. All the Qubx indicators a run reads are computed in one
    pass over each symbol's series, and equal ones once.
  - Numba plugins (`jet.indicators.plugins`) replace Qubx's code with the same values, faster: `ema`, `sma`, `highest`,
    `lowest`, `rsi` and `atr` (smoothed by `ema` or `sma`). A plugin for another indicator is a module in that folder: a
    `NumbaIndicator` subclass named after the Qubx function. Arguments a plugin is not written for run Qubx's code.
  - `TakerImbalance(period)`: the taker imbalance of the last bars, jet's own.
  - `Qubx(function, source, ...)`: the same for any other function that makes a Qubx indicator.
- Universe: `top(n, by=MarketCap(stamps=...), every=...)` from market caps and a venue's daily bars, rebuilt each day
  n days, weeks, months, quarters or years: `"1d at 00:00:30"`, `"2w on SUN at 00:00"`, `"1mo at 00:00:30"`, `"1q at
  00:00"`, `"1y at 00:00"`. Other spellings raise.
- Decisions at each bar's close, its last second (Qubx's schedule "1Min -1s"), on the data's timeframe. Runs:
  `simulate(data, chain, **settings)` gives a Result, `simulate(data, name=chain, ...)` or `simulate(data, a, b)` the
  Results, on one simulator: a dict read by name or by position (`runs["name"]`, `runs[0]`), with Qubx's reports over
  all the runs (`tearsheet()`, `monthly_returns_table()`, `pnl_by_symbols()`, `to_qubx()`, `summary()`). A Result has
  the same reports for its run, and shows its period, Qubx's figures of the run (return, CAGR, Sharpe, max drawdown,
  as tearsheet() has them), fills, fees and funding in colour (as text, and as a table in notebooks). Positions are
  valued at each of the four prices Qubx makes per bar, at Qubx's times (on daily bars 00:05:00.1, 11:00, 13:00,
  23:54:59.9).
- An expression on loaded data, as a run reads it: `expr(data)`, a table of the data's bars by symbol, e.g.
  `ta.ema(portfolio.close, 13)(data)` or `portfolio.ohlc(timeframe="1d").close(data)` (each day's close from the
  decision after the day's bar closes). The last bar has no decision, so values read at decisions are NaN there.
- Data: `load(universe=<set, true / false value over sets, top(...)> or a chain with one, or symbols=..., timeframe=..., volumes=..., funding=..., series=[Bars(...)], storage=...,
  aux=..., start=..., stop=..., folder=...)` (`jet.loading.Loader`): the symbols on any of a top's lists over
  the period (each list from what was known before its day), or every instrument the universe's sets may hold in the
  period (on one exchange or several), the bars of the timeframe, volumes, quote volumes, market caps, funding and
  `fields=` when asked (`fields_timeframe=` for fields on a finer grid), `storages={data type: storage}` for a data type
  read from another storage,
  other bars from `series_history` before the start; read once and kept in `folder` (~/.jet/cache): one file per table
  with the range it covers, a later load reading from storage only what is not there. Symbols missing are read in
  batches, a year per query. Qubx's logger (at INFO) shows what comes from the cache and what is read. A strategy
  reading what the data lacks raises an error naming the argument.
- Tactics, in `entry_by(...)` with their own signal and sizing: `ladder(entry, size, ...)` (with `max_entries=n` and
  `rank_by=...`; sized on the starting capital, or on the equity with `compound=True`),
  `market(side * FixedRisk(...))` or `market(side * InverseVolatility(...))` (Qubx's FixedRiskSizer and
  InverseVolatilitySizer; per symbol: divided by the universe's size at the decision), `market(side *
  FixedLeverage(...))` (Qubx's FixedLeverageSizer; `hold_qty=True` keeps a held side's quantity), `market(target,
  band=, to_edge=)` (a no-trade band), `limit(Stagger(...))`, `pairs(side=, enter=, leave=, size=FixedLeverage(...),
  execution="future_spread")` with `entry_by(..., unique_legs=True)` (two legs on two exchanges, the second filled at the
  first plus the spread of the minutes after the decision), `hedge(row, ratio)` after `entry_by`. `at(<schedule spec>,
  ..., after=)` before `entry_by`: entry decisions at set times, just after a bar's open or at its last second. Costs:
  `costs(U.fees(...) + funding())`, or fees per set: `costs(B.fees(...) + H.fees(...) + funding())`. Accounts per
  exchange: `SimulationSettings(capital={"BINANCE.UM": 50_000, "HYPERLIQUID.F": 50_000}, transfers=dict(every="1h",
  imbalance=0.3, min_amount=15))`, the transfers in `run.transfers`.
- Exits, joined with `|` in `exit_by(...)`: `take`, `stop`, `after`, `when`, in `by_side(long=..., short=...)` or
  outside it (both sides).
  - `ladder`: `take` (a price per number of adds over `position.avg_price`, or a price of the market data placed again
    at each decision), `after` (with `part=`), `when`.
  - `market`: per side one `stop` and one `take` in `by_side` (`position.open_price` -+ a number times one
    volatility expression), `after`, `when`, all closing the whole position.
  - `limit`: none yet.
  - Anything else raises an error naming it.

`jet.logo()` prints jet's logo, as `qubx.utils.misc.logo()` prints Qubx's.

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
