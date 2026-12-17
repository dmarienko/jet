# Jet: Just Expression Tester

```text
⠀⠀⠀⠀⠀⣼⣧⠀⠀⠀⠀⠀
⠀⠀⠀⠀⣼⠇⠸⣧⠀⠀⠀⠀ JET ⎜ Just Expression Tester
⠀⠀⣠⣾⣿⡄⢠⣿⣷⣄⠀⠀     ⎜ (c) 2026, ver. 0.1.0
⡠⠾⠿⣿⣿⣷⣾⣿⣿⠿⠷⢄     ⎜
⠀⠀⠀⠘⡿⠋⠙⢿⠃⠀⠀⠀
```

Jet is a backtester for trading strategies over many instruments at once: crypto perpetuals on one exchange or
several, stocks on a session calendar. A strategy is written as a chain of steps over expressions of (time, symbol):

- **which instruments** may trade (a set from Qubx's instrument lookup, a ranked top, a selection day by day);
- **when** decisions happen (each bar's close, or times in Qubx's schedule format);
- **the signal**, from market data, Qubx's indicators and methods along time and across symbols;
- **the size** (fixed leverage, fixed risk at a stop, inverse volatility, weights);
- **how it trades** (market, limit, ladders of bids, entry stops, pairs over two exchanges);
- **how positions close** (takes, stops, time, conditions) and **what it costs** (fees, funding).

The expressions are evaluated on the loaded data into plain arrays, and one numba engine runs bar by bar over them,
repeating Qubx's simulator: the same strategy gives the same fills as a Qubx simulation, in seconds. Each tactic is
checked fill by fill against a Qubx simulation of the same strategy (`tests/`). Market data comes from Qubx's
storages and is kept in a local cache; results are read with Qubx's reports (tearsheet, monthly returns, P&L by
symbol). `docs/chain.md` describes the chain and each design point; `jet.logo()` prints the logo above.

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

`docs/chain.md` has each item's details and the Qubx checks behind it.

### Sets of instruments (`jet.sets`)

| Written | What it is |
|---|---|
| `exchanges.perps("BINANCE.UM", quoted="USDT")` | the exchange's perpetuals from Qubx's instrument lookup, delisted ones included; also `exchanges.stocks(...)` (with `calendar=`, `tick_size=`, `lot_size=`, `min_size=`, `min_notional=` for stocks the lookup lacks), `exchanges.cfd(...)` |
| `U["BTCUSDT"]`, `U[["BTCUSDT", "ETHUSDT"]]` | rows by name (unknown names skipped with one warning) |
| `U[condition]` | the rows where a condition holds at each bar; a condition over Instrument fields alone is read once per row: `B[B.symbol == B.base + B.quote]` |
| `U[dated]` | a frame of date and symbol, a series of lists by date, or a true / false frame of dates by symbols: each list holds from its date to the next |
| `U + V` | both sets; over two exchanges (`B + H`) the data's rows are named "EXCHANGE:SYMBOL": `U["HYPERLIQUID.F:BTCUSDC"]` or `U["BTCUSDC"]` |
| `top(n, by=MarketCap(stamps=...), every="1d at 00:00:30")` | the n largest by market cap, from market caps and a venue's daily bars; rebuilt every n days, weeks (`"2w on SUN at 00:00"`), months, quarters or years |
| `P.select(n, by, join=, stay=, stay_to=, distinct=, ...)` | the n rows chosen each day by `by`, with filters to join and to stay (`jet.selection`) |

- A set, or any true / false value over one, is a universe: `universe >> entry_by(...)`, held at times with
  `.at(schedule)`, with `.if_has_position_then("wait_for_change")` (the default) or `("close")`. Rows delisted within a
  day of a universe change are left out, as Qubx's `set_universe` does.
- An exchange the lookup has no instruments of takes the data's rows (`MarketData(exchange=, market_type=, quote=,
  calendar=)`). On daily bars of a session calendar ("XNAS") a length in days counts sessions. `load` reads such rows
  picked by symbol from a set with their sizes and calendar: `U = exchanges.stocks("NASDAQ", calendar="XNAS",
  tick_size=0.01, lot_size=1, min_size=1, min_notional=1)[nq100]`, `load(universe=U, timeframe="1d", storage="yahoo",
  exchange="YAHOO", ...)` (`exchange=`: the store's name of the universe's exchange).

### Fields

Read only off a set, by name: a column of the data loaded, a field of the row's Qubx Instrument, or `time` / `age` of
the run. jet keeps no list of names: a name the data lacks raises when the expression is evaluated, saying how to
read it.

| Field | Load with | What it is |
|---|---|---|
| `U.open`, `U.high`, `U.low`, `U.close`, `U.volume` | | the bars of the data's timeframe |
| `U.ohlc()`, `U["BTCUSDT"].ohlc("1d").close` | | whole bars, for indicators over bars; one row's bars of another timeframe |
| `U.base`, `U.quote`, `U.exchange`, `U.symbol`, `U.listed_at`, `U.delisted_at`, ... | | any field of the row's Qubx Instrument (times as ns) |
| `U.time`, `U.age` | | the bar's open time; the history the row's series holds at a decision |
| `U.quote_volume` | `quote_volume=True` | |
| `U.funding_rate`, `U.funding_interval_hours` | `funding=True` | the last payment's rate and hours, held until the next |
| `U.funding_payment` | `funding=True` | the rate on the bar of each payment, NaN between |
| `U.capitalization`, `U.total_volume` | `caps=True, aux=...` | per coin, the market cap / the total volume traded (the store's `market_cap` / `total_volume`), the last record stamped before the bar's decision (as Qubx's reader serves them); the row's coins are those Qubx's lookup lists it for (its base, its base without the multiplier: 1000PEPE, PEPE), the larger value read |
| `U.<column>`, e.g. `U.open_interest`, `U.bid_price` | `fields=("open_interest", "bid_price")` | a column of another of the store's tables, by its name there: load finds the table holding it (Qubx's `get_data_types` for a row, each table read over a day); `"table.column"` names the table of a column several hold, e.g. `"quote.bid_price"`; at `fields_timeframe="1m"` on its own 1-minute grid, and `x.at("1h")` brings a value over them to the bars |

### Expressions and methods (`jet.expressions`, `jet.methods`)

- Values: numbers, `Array(...)`, `+ - * / **`, `< <= > >= == !=`, `& | ~`, `iff(cond, a, b=nan)`. Expressions are
  kept in dicts and sets by identity.
- Along time, per row: `x.lag(...)`, `x.ret(...)`, `x.diff(...)`, `x.sum / mean / count / max / min / std("1d")`,
  `x.quantile(q, over="30d")`, `x.ewm(span= / alpha= / halflife=)` (`.std()` on a halflife one), `x.ffill()`,
  `x.fillna(value)`, `x.clip(lower, upper)`, `x.true_within(...)`, `x.between_time("09:30", "16:00", tz=...)`.
- Per value: `x.log()`, `x.ceil()`, `x.notna()`, `x.isna()`, `x.isin([...])`.
- Across the set's rows at each bar: `x.rank(across="symbols", desc=, method=, pct=)`,
  `x.sum / mean / count / max / min / median / std(across="symbols")`, `x.quantile(q, across="symbols")`,
  `x.corr(y, across="symbols")`, `x.qcut(q, across="symbols")`, `x.winsorize(q, across="symbols")`.
- Across every coin of the caps table at each bar: `U.capitalization.quantile(q, across="coins")` (also of
  `U.total_volume`): each coin's last record stamped before the bar's decision, counted when at most 5 days before it.
- Over time and rows together: `x.quantile((1/3, 2/3), over="30d", across="symbols", min_count=, min_period="30d")`
  (a tuple of levels computed together).
- By group: `x.groupby("base").max()` across the rows sharing an Instrument field (all, any, count, sum, mean, min,
  max, median); `x.groupby("hour").ewm(alpha=, start=)`, `x.groupby("date").max()` along time, up to each bar.
- Held from times: `x.at(schedule)`, `x.at(schedule).keep_while(keep)`.
- Others: `InUniverse()`, `Buckets(...)`, `strategy.entries`, `Bars(timeframe, symbol)` (`ret`, `lag`, `quantile` on
  its own grid), `U.days_until(frame, on=, by="symbol")`.

### Times (`jet.schedules`)

- Decisions are at each bar's close, its last second (Qubx's schedule "1Min -1s"), on the data's timeframe.
- `schedule("1h -1s")`, in Qubx's schedule format: true only on the bar whose decision is the first at or after each
  time.
- `at(<schedule>, after=)` before `entry_by`: entry decisions at set times. `after=None`: before the bar's first update
  (or at its last second); `"open"`: after the first update, reading the bar's open; `"close"`.

### Indicators (`jet.indicators`)

As a Qubx strategy reads them at its decisions, periods in bars as Qubx takes them.

- `ta.<name>(source, ...)`: any indicator of `qubx.ta.indicators` under its Qubx name, e.g. `ta.rsi(U.close, 14)`,
  `ta.super_trend(U.ohlc(), 22, 3.0).utl`, `ta.atr(U.ohlc(), 40)[1]`, `ta.ema(ta.rsi(U.close, 14), 9)`. Qubx's own
  code, made at a symbol's first decision; later bars are added whole. The bars of the history it is made on (the
  warmup) hold its values there too, so a value read back from the first decision (`x.lag(...)`, `x.ffill()`) sees the
  state it starts with. All the Qubx indicators a run reads are computed in one pass over each symbol's series, and
  equal ones once.
- Numba plugins (`jet.indicators.plugins`) give the same values as Qubx's code, faster: `ema`, `sma`, `highest`,
  `lowest`, `rsi` and `atr` (smoothed by `ema` or `sma`). A plugin for another indicator is a module in that folder: a
  `NumbaIndicator` subclass named after the Qubx function. Arguments a plugin is not written for run Qubx's code.
- `TakerImbalance(period)`: the taker imbalance of the last bars, jet's own.
- `Qubx(function, source, ...)`: any other function that makes a Qubx indicator.

### Values known only during the run (`jet.runvalues`)

- `portfolio.equity`, `portfolio.equity.lag(...)` and `.at(...)` over them, in a `limit(...)` target, generated as
  numba code.
- `tranches(level, times, price, of_lag, flat_within)` (`jet.helpers`): books each holding its leverage from its own
  time.

### Entries: tactics in `entry_by(...)`

| Written | What it does |
|---|---|
| `ladder(entry, size, ...)` | a resting first bid under the close, then adds below the first fill; with `max_entries=n` and `rank_by=`; sized on the starting capital, or on the equity with `compound=True`; `raise_to_min=True` sends a buy under the venue's minimum at the minimum instead of being refused |
| `market(side * FixedRisk(...))`, `market(side * InverseVolatility(...))` | Qubx's FixedRiskSizer and InverseVolatilitySizer; per symbol: divided by the universe's size at the decision; FixedRisk reads only the side's sign, times \|side\| with `scale_by_signal=True` (Qubx's argument) |
| `market(side * FixedLeverage(...))` | Qubx's FixedLeverageSizer; `hold_qty=True` keeps a held side's quantity |
| `market(target, band=, to_edge=)` | a target within the band of the position is not traded |
| `limit(Stagger(...))`, `limit(target)` | one limit order at each decision for the gap between the target and the position |
| `stops(long=, short=, active=, per_side=, per=, oco=) * FixedLeverage(...)` | stop orders, filling at the level |
| `pairs(side=, enter=, leave=, size=FixedLeverage(...), execution="future_spread")` | two legs on two exchanges, with `entry_by(..., unique_legs=True)`; the second leg filled at the first plus the spread of the minutes after the decision |
| `hedge(row, ratio)` | after `entry_by`: the row holds -ratio x the legs' dollars |
| `hedge(row, ratio=x, at="1h -1s")` | a ratio expression: at each time of `at` the row goes to -x x the legs' dollars then |
| `hedge(row, ratio=x, at=..., per="equity")` | the row goes to -x x the equity then |

`entry_by(..., max_entries=n, per="1d")`: at most n entries a day.

### Exits: joined with `|` in `exit_by(...)`

`take`, `stop`, `after`, `when`, inside `by_side(long=..., short=...)` or outside it (both sides).

- `ladder`: `take` (a price per number of adds over `position.avg_price`, or a price of the market data placed again
  at each decision), `after` (with `part=`), `when`.
- `market`: per side one `stop` and one `take` in `by_side` (`position.open_price` -+ a number times one volatility
  expression), `after`, `when`, all closing the whole position.
- `limit`: none yet.
- Anything else raises an error naming it.

### Costs and accounts

- `costs(U.fees(maker=0.0002, taker=0.0005) + funding())`, or fees per set:
  `costs(B.fees(...) + H.fees(...) + funding())`.
- One account per exchange: `SimulationSettings(capital={"BINANCE.UM": 50_000, "HYPERLIQUID.F": 50_000},
  transfers=dict(every="1h", imbalance=0.3, min_amount=15))`; the transfers are in `run.transfers`.

### Data (`jet.loading.Loader`)

```python
data = load(universe=U, timeframe="1h", funding=True, storage="<bars and funding>", aux="<caps and daily bars>",
            start="2024-01-01", stop="2025-01-01")
```

- `universe=`: a set, a true / false value over sets, `top(...)` or a chain with one; or `symbols=[...]`. Read: the
  symbols on any of a top's lists over the period (each list from what was known before its day), or every instrument
  the universe's sets may hold in the period, on one exchange or several.
- Also when asked: `volumes=`, `quote_volume=`, `caps=`, `funding=`, `fields=` (`fields_timeframe=` for a finer grid),
  `series=[Bars(...)]` (with history before the start from `series_history`); `storages={data type: storage}` reads a
  data type from another storage.
- Read once and kept in `folder` (`~/.jet/cache`), one file per table with the range it covers; a later load reads
  only what is missing, a year per query. Qubx's logger at INFO shows what comes from the cache and what is read.
- A strategy reading what the data lacks raises an error naming the argument.

### Runs and reports

- `simulate(data, chain, **settings)` gives a Result; `simulate(data, name=chain, ...)` or `simulate(data, a, b)` gives
  Results, run on one simulator and read by name or position (`runs["name"]`, `runs[0]`). Runs added give Results:
  `(run_a + run_b).tearsheet()`, a run with no name named by its position.
- Qubx's reports over all the runs or one: `tearsheet()`, `monthly_returns_table()`, `pnl_by_symbols()`, `to_qubx()`,
  `summary()`. A Result shows its period, return, CAGR, Sharpe and max drawdown (as `tearsheet()` has them), fills,
  fees and funding. Their portfolio log has a row every 5 minutes, as Qubx's simulate logs, or one per bar on bars
  longer than that (`to_qubx(freq=...)` for another).
- Positions are valued at each of the four prices Qubx makes per bar, at Qubx's times (on daily bars 00:05:00.1,
  11:00, 13:00, 23:54:59.9).
- `expr(data)`: an expression on loaded data as a run reads it, a table of bars by symbol, e.g.
  `ta.ema(portfolio.close, 13)(data)` or `portfolio.ohlc(timeframe="1d").close(data)`.
  - NaN (false for a true / false value) where the set the value is read off does not hold the row at that bar:
    over `portfolio = (U.quote_volume >= 1e30).at("1d")` the table is empty. The values kept are computed over each
    row's whole series, as a run computes them.
  - The last bar has no decision, so values read at decisions are NaN there.
- `jet.logo()` prints jet's logo, as `qubx.utils.misc.logo()` prints Qubx's.
- In a notebook, `import jet` then `%jet` (or `%jet light`): Qubx's notebook setup (`%qubxd`, or `%qubxl`) without its logo, every name jet
  exports put in the notebook (jet's `simulate` and `ta` over Qubx's), and jet's logo (`jet.notebook`).

## Install

```bash
pip install jetx            # - then `import jet`; extras: jetx[viz] (Qubx's charts and tearsheets), jetx[iceberg]
```

Jet runs on Qubx 5.11.0 (`qubx[connectors]>=5.11.0` from PyPI). Jet adds bars whole to Qubx's indicators, which give
the same values on whole bars as on the updates that build them; 5.8.2 is the first release where swings and pivots do,
5.11.0 the first with `pewma_robust`. From 5.8.0 on, a read from Qubx's iceberg lake fetches only the row groups and
columns it needs, and bars of 2h to 12h are built from the lake's hourly bars. The repo's environment builds Qubx from
its git tag `v5.11.0` (`[tool.uv.sources]` in `pyproject.toml`):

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

## License

GPL-3.0 (`LICENSE`), as Qubx.
