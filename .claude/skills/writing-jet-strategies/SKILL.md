---
name: writing-jet-strategies
description: Use when writing, running or debugging a trading strategy in the jet library (`from jet import ...`, chains with `>>`, load / simulate, expr(data)), or when jet raises "not built yet", "falls inside a bar after its first update" or "is not in the data".
---

# Writing jet strategies

## Overview

jet runs a strategy written as a chain of steps over expressions of (time, symbol) and gives Qubx's fills. Every
spelling is in the repo's `README.md` ("Built so far"); details and the Qubx checks behind each are in
`docs/chain.md`. Run scripts with `uv run python script.py` from the repo root, or in a kernel named jet.

## A working strategy

Daily momentum on the 30 Binance perps with the largest 3-day quote volume, hourly bars:

```python
from jet import FixedLeverage, after, at, costs, entry_by, exchanges, exit_by, funding, iff, load, market, simulate

U = exchanges.perps("BINANCE.UM", quoted="USDT")             # - a set; fees are declared on it
qv = U.quote_volume.mean("3d")
universe = (qv.rank(across="symbols", desc=True) <= 30).at("@00:00:01")
r7 = universe.close.ret("7d")
side = iff(r7.rank(across="symbols", desc=True) <= 5, 1, iff(r7.rank(across="symbols") <= 5, -1, 0))

strategy = (
    universe
    >> at("@00:00:01")                       # - before the bar's first update: reads closes up to the bar before
    >> entry_by(market(side * FixedLeverage(0.1)))
    >> exit_by(after("3d"))
    >> costs(U.fees(maker=0.0002, taker=0.0005) + funding())
)
data = load(universe=universe, timeframe="1h", funding=True, quote_volume=True, storage="<bars and funding>",
            aux="<caps and daily bars>", start="2026-08-20", stop="2026-09-15")   # - from before start: lookback history
run = simulate(data, strategy, start="2026-09-01", capital=100_000)
print(run)          # - return, CAGR, Sharpe, max DD, fills, fees, funding
r7(data)            # - the expression on the data: bars x symbols, NaN outside the universe's rows
```

## Quick reference

| You hit / need | Do |
|---|---|
| `... falls inside a bar after its first update: write after='open' or after='close'` | `at("@HH:MM:SS", after="open")` reads the bar's open; `after="close"` waits for its last second; a time before the first update (`"@00:00:01"`) reads the bar before |
| `... in a decision at after='open' is not built yet` | after="open" reads prices, lag, arithmetic, comparisons, iff, groupby and values over no price. A rank across symbols or a window over prices: decide at `"@00:00:01"` instead |
| `X is not in the data: load(..., X=True) reads it` | add it to `load`: `quote_volume=`, `funding=`, `volumes=`, `caps=True` with `aux=`, `fields=(...)`. The universe's own fields count |
| Universe by anything but market cap | `top(n, by=MarketCap(...))` ranks by caps only; otherwise `(x.rank(across="symbols", desc=True) <= n).at(schedule)`; join / stay rules: `P.select(n, by, ...)` |
| Text conditions | a string in an expression is a length of time (`"3d"`); compare fields with fields: `B[B.symbol == B.base + B.quote]`, `U.base.isin([...])` |
| Fields | read only off a set or a value over one (`U.close`, `universe.close`); `dir(U)` lists them; the README's fields table says what to `load` for each |
| Funding | `U.funding_payment` (the rate on the bar of each payment, NaN between): a day's sum `U.funding_payment.sum("1d")`; `U.funding_rate` holds the last rate paid |
| Leaving rows out | `P[~P.base.isin(["USDC", "FDUSD"])]`, `P[["BTCUSDT", "ETHUSDT"]]` |
| `expr(data)` | call the expression: `r7(data)`; `r7(data, at="@08:00:01")` gives what a decision at that time reads |
| Sizes | `FixedLeverage(x)`: x x equity per symbol; `FixedRisk` / `InverseVolatility` with `per_symbol=True` divide by the universe's size |
| Cache | `load(folder=...)` keeps read tables (default `~/.jet/cache`); a later load reads only what is missing |
| Signal values | +1 / -1 a side; 0 closes; NaN gives no new target |
| Fees | `market` fills as taker at the quote; the maker fee is charged on resting limits that fill (`ladder`'s bids, `limit`) |
| `after("3d")` | age in bars from the position's first fill; a same-side signal resizes the position to its target (`FixedLeverage(..., hold_qty=True)` keeps the quantity) without restarting the age |
| `simulate(warmup=)` | history a symbol's series starts with when it joins (Qubx indicators, `U.age`), not data: load from an earlier `start` for lookbacks |
| Results | `run.fills` (time, symbol, qty, price, fee, taker, tag, level), `run.equity`, `run.tearsheet()`, `run.to_qubx()` |

## Common mistakes

- Deciding with `after="close"` to get past an after="open" error: it moves the trade to the bar's last second. Use a
  time before the bar's first update.
- Building a ranking by hand to rebuild `top`: rank with `x.rank(across="symbols")` and hold it with `.at(...)`.
- A spelling not in the README: ask before inventing one; jet's names are agreed with its owner.
