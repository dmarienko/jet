# Trading in jet: chain steps, tactics, sizings, exits, costs, data, runs

## The chain

```python
strategy = universe >> at(...) >> entry_by(tactic, ...) >> hedge(...) >> exit_by(...) >> costs(...)
```

Only `universe` and `entry_by` are needed. A universe is a set, a true / false value over one, `perps(v) >> top(...)`,
or `U.select(...)`.

| Step | Arguments | What |
|---|---|---|
| `at(*times, after=None, tz=None)` | Qubx schedule specs, e.g. `"@00:00:01"`, `"1h +2min"`, `"8h +1s"`, `"30 9 * * * 6"` | entry decisions at these times instead of each bar's last second. A time before a bar's first update reads the bar before; inside the bar needs `after="open"` (reads the bar's open; prices only) or `after="close"` (the bar's last second). `tz=` reads the times on a clock, e.g. `"America/New_York"` |
| `entry_by(tactic, max_entries=None, rank_by=None, per=None, unique_legs=False)` | | how positions open; `max_entries` positions at once and `rank_by` (highest first) for the free places: built for `ladder` (and `pairs`); `stops` takes `max_entries` with `per="1d"`; `market` and `limit` raise on them |
| `hedge(rows, ratio=1.0)` | `U["BTCUSDT"]` | each leg's dollars x ratio the other way on one row, opened and closed with it |
| `hedge(rows, ratio=x, at="1h -1s")` | an expression x, times at a bar's last second | at each time the row goes to -x x the legs' dollars then; NaN leaves it |
| `hedge(rows, ratio=x, at=..., per="equity")` | | the row goes to -x x the equity then (a beta hedge) |
| `exit_by(a \| b \| ...)` | exits | whichever triggers first acts |
| `costs(fees + funding())` | `U.fees(maker=, taker=)`, per set `B.fees(...) + H.fees(...)` | fees per fill, funding on open positions |

## Tactics (in `entry_by`)

| Tactic | Arguments | What |
|---|---|---|
| `market(target, band=0.0, to_edge=False)` | `target = side * sizing` | trades the gap to the target at the market (taker) at each decision with a new target; side 0 closes, NaN does nothing. `band=b`: a target within b average sizes of the position is not traded; `to_edge=True` moves to the band's edge (daily bars) |
| `limit(target, price="close", code=None)` | `Stagger(...)` or a target | one limit order at each decision for the gap; what is left of the last is cancelled first |
| `ladder(entry, size, first_below, adds=(), compound=False)` | `entry` a condition; `size` a fraction of capital; `adds=[(level, multiple), ...]` | a first bid `first_below` under the close where `entry` holds, adds below the first fill; fills as maker when the bar's low reaches them |
| `stops(long=None, short=None, active=True, per_side=None, per=None, oco=False) * sizing` | levels as expressions | stop orders to enter, resting while `active` holds on a flat symbol, filling at the level |
| `pairs(side, enter, leave, size=FixedLeverage(x), execution="future_spread")` | with `entry_by(..., unique_legs=True)` and `at(..., after="open")` | the two rows of one asset on two exchanges, long one and short the other, opened and closed together with the same quantity |

## Sizings (the target is `side * sizing`; side may be a weight)

| Sizing | Arguments | Size |
|---|---|---|
| `FixedLeverage(leverage, per_symbol=False, hold_qty=False, price="quote", capital="after_exits")` | | leverage x equity per unit of side; `per_symbol`: divided by the universe's size; `hold_qty`: a same-side signal keeps the quantity |
| `FixedRisk(risk, per_symbol=False, max_leverage=0.0, scale_by_signal=False)` | needs a `stop` exit in one volatility expression | loses `risk` x equity if the stop is hit; `max_leverage` caps it; only the signal's sign counts, unless `scale_by_signal=True` (size x \|signal\|: -0.01 risks a hundredth of -1); `stops(...)` refuses it |
| `InverseVolatility(target_risk, period=40, smoother="sma", per_universe=False)` | | equity x target_risk / annualized ATR %, / close; 0 when the volatility is unknown |
| `Stagger(books, leverage, flat_within=0.0, of_lag="0s", max_leverage=0.0)` | in `limit(...)` | `books` books, the deciding one picked by the hour, each holding its leverage on its share of equity |

## Exits (in `exit_by`, joined with `|`)

| Exit | Arguments | What |
|---|---|---|
| `after(length, part=1.0)` | `"3d"` | sells at the close (taker) once the position's age (from its first fill) reaches it |
| `when(cond, block=None, part=1.0)` | a true / false value | sells at the close on a bar where it is true; `block="24h"`: no new entry that long after |
| `stop(price, part=1.0)` | `position.open_price - 0.03 * close` | a stop order filled at its price once the quote reaches it |
| `take(price, part=1.0)` | a price, or per number of adds over `position.avg_price` | a resting order filled as maker when the bar reaches it |
| `by_side(long=..., short=..., part=1.0)` | exits per side | e.g. `by_side(long=stop(...), short=stop(...))` |

With `market`: per side one `stop` and one `take` in `by_side` (`position.open_price` -+ a number x one volatility
expression), `after`, `when`, all closing the whole position. With `ladder`: `take`, `after(part=)`, `when`.
`position.open_price`, `.avg_price`, `.qty`, `.age`, `.side` are the open position's values.

## Data: `load(...)`

```python
data = load(universe=universe, timeframe="1h", funding=True, quote_volume=True, storage="<bars and funding>",
            aux="<caps and daily bars>", start="2026-08-20", stop="2026-09-15", folder="~/.jet/cache")
```

| Argument | What |
|---|---|
| `universe=` / `symbols=` | the rows: every instrument the universe may hold in the period (on one exchange or several), or symbols by name (`exchange=`) |
| `timeframe="1m"` | the bars |
| `volumes=`, `quote_volume=`, `funding=`, `caps=` | taker buy volume, quote volume, funding payments, market caps (with `aux=`) |
| `fields=(...)`, `fields_timeframe=` | columns of the store's other tables by their names there (load finds each one's table); on their own finer grid |
| `series=[Bars("1d", "BTCUSDT")]`, `series_history="30d"` | other bars, with history before `start` |
| `storage=`, `aux=`, `storages={"funding_payment": ...}` | where each data type is read (`StorageRegistry` URIs) |
| `exchange="YAHOO"` | with a universe Qubx's lookup lacks (stocks: `exchanges.stocks("NASDAQ", calendar="XNAS", tick_size=0.01, lot_size=1, min_size=1, min_notional=1)[symbols]`), the store's name of its exchange |
| `start=`, `stop=` | the data's period: start early enough for the longest lookback; stop is exclusive |
| `folder=`, `workers=`, `batch=` | the cache (a later load reads only what is missing), parallel reads |

A strategy reading what the data lacks raises an error naming the argument.

## Running: `simulate(...)` and settings

```python
run = simulate(data, strategy, start="2026-09-01", capital=100_000)          # - one run: a Result
runs = simulate(data, a=strategy, b=variant, start="2026-09-01")             # - several on one simulator: Results
```

`SimulationSettings` / `simulate` keywords: `start` (first bar to trade; bars before are history), `stop`,
`capital` (a number, or `{"BINANCE.UM": 50_000, "HYPERLIQUID.F": 50_000}` for one account per exchange),
`transfers=dict(every="1h", imbalance=0.3, min_amount=15)` (between those accounts), `instruments` (symbols in the
universe before its first change), `warmup` (history a joining symbol starts with), `indent="5s"` (a bar's first
update after its open).

## Results

`print(run)`: period, return, CAGR, Sharpe, max drawdown, fills, fees, funding. `run.fills` (time, symbol, qty,
price, fee, taker, tag, level), `run.equity`, `run.transfers`, `run.figures()`, `run.curve()`, `run.tearsheet()`,
`run.monthly_returns_table()`, `run.pnl_by_symbols()`, `run.summary()`, `run.to_qubx(freq="1h")` (a Qubx
TradingSessionResult; its log has a row every 5 minutes, or one per bar on longer bars, unless `freq=` is given).
`runs["a"]`, `runs[0]`, `runs.tearsheet()` over all. Separate runs side by side: `(run_a + run_b).tearsheet()` (Results,
named "0", "1" by position; `runs + run` adds one).
