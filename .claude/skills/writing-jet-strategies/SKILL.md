---
name: writing-jet-strategies
description: Use when a trading strategy described in English (or pseudo-code, a Qubx strategy, a research idea) has to be written, run or debugged in the jet library (`from jet import ...`, chains with `>>`, load / simulate, expr(data)), or when jet raises "not built yet", "falls inside a bar after its first update" or "is not in the data".
---

# Writing jet strategies

## Overview

A jet strategy is a chain of stages over expressions of (time, symbol): which instruments may trade, when decisions
happen, the signal, its size, how it is traded, how positions close, what it costs. Translate an English description
one stage at a time: each sentence belongs to one stage below. jet evaluates the expressions on loaded data into
(symbol x bar) arrays, then one numba engine runs Qubx's simulator bar by bar, so the fills are the ones Qubx gives.

Reference files next to this one, read them when a stage needs more than the tables here:
- `expressions.md`: every method on values (along time, across symbols, pooled, by group, held at times), fields.
- `indicators.md`: Qubx's `ta.*` indicators, their arguments and outputs, jet's own, the numba plugins.
- `trading.md`: tactics, sizings, exits, costs, accounts, `load(...)`, `simulate(...)` settings, results.

In a notebook, `import jet` then `%jet` puts Qubx's setup and every jet name in it. The repo's `README.md` ("Built so far") lists every spelling; `docs/chain.md` gives details and the Qubx check behind
each. Run scripts with `uv run python script.py` from the repo root, or in a kernel named jet.

## How a run works

```
exchanges.perps(...) / top(...) / select(...)   the set of instruments, and the universe held at times
load(universe=..., timeframe=..., ...)          MarketData: bars, fields, funding, caps on one grid
expressions on fields and indicators            signal per symbol and bar: +1 / -1, a weight, 0 closes, NaN = none
universe >> at(...)                             when decisions happen (default: each bar's last second)
>> entry_by(tactic(signal * sizing))            orders: market, limit, ladder, stops, pairs
>> exit_by(take | stop | after | when)          closes
>> costs(U.fees(...) + funding())               fees, funding
simulate(data, chain, start=, capital=)         Result: fills, equity, Qubx's tearsheet
```

Values are computed for every row and bar before the run; the engine trades only the universe's rows, at decisions.
A decision reads what is known at its time: at a bar's last second, that bar's close; just after a bar's open
(`"@00:00:01"`), the bar before.

## English to jet, stage by stage

**1. Instruments and universe**

| English | jet |
|---|---|
| Binance USDT perpetuals | `U = exchanges.perps("BINANCE.UM", quoted="USDT")` (fees are declared on a set) |
| without stablecoins / these coins | `U[~U.base.isin(["USDC", "FDUSD"])]`; only some: `U[["BTCUSDT", "ETHUSDT"]]` |
| the same coin on Binance and Hyperliquid | `B + H` (rows named "EXCHANGE:SYMBOL"); the partner row through `x.groupby("base")` |
| top 20 by market cap, rebuilt daily | `perps("BINANCE.UM") >> top(20, by=MarketCap(stamps=7), every="1d at 00:00:30")` |
| the 30 most traded over 3 days, each day at 00:01 | `(U.quote_volume.mean("3d").rank(across="symbols", desc=True) <= 30).at("@00:00:01")` |
| 40 largest, newcomers / members with own rules | `U.select(40, by=..., join=..., stay=..., stay_to=50)` |
| listed at least 30 days / not delisting soon | `U.time - U.listed_at >= "30d"`, `~(U.delisted_at <= U.time + "7d")` |
| close positions of coins that leave | `universe.if_has_position_then("close")` (default: kept until flat) |

**2. Data**: everything the strategy reads goes into `load(...)`: `quote_volume=True`, `funding=True`,
`caps=True` with `aux=`, `volumes=True`, `fields=(...)`. Load from before the first trading day for the longest
lookback, and at least one bar past the last one: the data's last bar has no decision, so values read at decisions
(indicators) are NaN there; `simulate(stop=)` ends the decisions (`trading.md`).

**3. Signal**

| English | jet |
|---|---|
| 7-day return / change | `close.ret("7d")`, `x.diff("1d")` |
| EMA, RSI, ATR, any Qubx indicator (periods in bars) | `ta.ema(close, 48)`, `ta.rsi(close, 14)`, `ta.atr(U.ohlc(), 14)`; with `simulate(warmup=)` at least the longest period |
| crosses above / below | `above, was = fast > slow, fast.lag("1h") > slow.lag("1h")`; `iff(above & ~was, 1, iff(~above & was, -1))` |
| z-score over 30 days | `(x - x.mean("30d")) / x.std("30d")` |
| rank / demean / z-score across the universe | `x.rank(across="symbols", desc=True)`, `x - x.mean(across="symbols")` |
| top 5 long, bottom 5 short, others flat | `iff(x.rank(across="symbols", desc=True) <= 5, 1, iff(x.rank(across="symbols") <= 5, -1, 0))` |
| only when RSI is under 30 | `iff(ta.rsi(close, 14) < 30, 1)` (NaN elsewhere: no new target) |
| last day's funding | `U.funding_payment.sum("1d")` |
| a daily value on hourly bars | `x.at("@00:00:01")` (held all day), or `U["BTCUSDT"].ohlc("1d").close` |
| clip outliers / quintiles | `x.winsorize(0.01, across="symbols")`, `x.qcut(5, across="symbols")` |

**4. Size**: the tactic's target is signal x sizing.

| English | jet |
|---|---|
| each position 10 % of equity | `side * FixedLeverage(0.1)` |
| equity split equally over the universe | `side * FixedLeverage(1.0, per_symbol=True)` |
| weights proportional to a score, gross 1 | `w = s / s.abs().sum(across="symbols")`, `w * FixedLeverage(1.0)` |
| risk 1 % of equity at the stop | `side * FixedRisk(0.01)` with a `stop` exit |
| target 25 % annual volatility | `side * InverseVolatility(0.25)` |
| keep the quantity while the side holds | `FixedLeverage(..., hold_qty=True)` |
| do not trade small changes | `market(target, band=1.0, to_edge=True)` (daily bars) |

**5. Trading: when and how**

| English | jet |
|---|---|
| at each bar's close | no `at(...)` |
| each day at 00:01, on the last closes | `>> at("@00:00:01")` (before the bar's first update) |
| every hour at :02 on the hour's open price | `>> at("1h +2min", after="open")` (prices only: no ranks or windows over prices) |
| market orders | `market(...)`; limit at the target: `limit(target)`; dip bids: `ladder(...)`; breakouts: `stops(...)` |
| at most 10 positions, best first | `ladder`: `entry_by(..., max_entries=10, rank_by=score)` (highest first: lowest RSI is `rank_by=-rsi`). `market` / `limit` raise on them: limit the entries in the signal, `iff(cond & (iff(cond, score).rank(across="symbols", desc=True) <= 10), 1)` (it does not count positions already open) |
| hedge every position with BTC | `>> hedge(U["BTCUSDT"], ratio=1.0)` after `entry_by` |

**6. Exits**, joined with `|` in `exit_by(...)`: `after("3d")`, `when(cond)`, and per side
`by_side(long=stop(position.open_price - 0.03 * close), short=stop(position.open_price + 0.03 * close))`;
`take(...)` for profit targets. **7. Costs**: `costs(U.fees(maker=0.0002, taker=0.0005) + funding())`.

## Worked examples (both run)

"Top 20 by market cap, hourly. Long when the 6h EMA crosses above the 48h EMA, short on the cross below; risk 1 %
of equity per trade split over the universe, with a 3 % stop; fees 2 / 5 bps and funding."

```python
from jet import FixedRisk, MarketCap, by_side, costs, entry_by, exchanges, exit_by, funding, iff, load, market
from jet import perps, position, simulate, stop, ta, top

U = exchanges.perps("BINANCE.UM")
top20 = perps("BINANCE.UM") >> top(20, by=MarketCap(stamps=7), every="1d at 00:00:30")
close = top20.close
fast, slow = ta.ema(close, 6), ta.ema(close, 48)
above, was_above = fast > slow, fast.lag("1h") > slow.lag("1h")
cross = iff(above & ~was_above, 1, iff(~above & was_above, -1))
strategy = (
    top20
    >> entry_by(market(cross * FixedRisk(0.01, per_symbol=True)))
    >> exit_by(by_side(long=stop(position.open_price - 0.03 * close), short=stop(position.open_price + 0.03 * close)))
    >> costs(U.fees(maker=0.0002, taker=0.0005) + funding())
)
data = load(universe=top20, timeframe="1h", funding=True, storage="<bars and funding>", aux="<caps and daily bars>",
            start="2026-08-20", stop="2026-09-15")
run = simulate(data, strategy, start="2026-09-01", capital=100_000)
```

"Each day at 00:01 the 30 most traded perps over 3 days; weight each by its 7-day return z-score across them, gross
leverage 1; market orders; fees and funding."

```python
from jet import FixedLeverage, at, costs, entry_by, exchanges, funding, load, market, simulate

U = exchanges.perps("BINANCE.UM", quoted="USDT")
universe = (U.quote_volume.mean("3d").rank(across="symbols", desc=True) <= 30).at("@00:00:01")
r7 = universe.close.ret("7d")
z = (r7 - r7.mean(across="symbols")) / r7.std(across="symbols")
w = z / z.abs().sum(across="symbols")
strategy = universe >> at("@00:00:01") >> entry_by(market(w * FixedLeverage(1.0))) >> costs(U.fees(maker=0.0002, taker=0.0005) + funding())  # fmt: skip
data = load(universe=universe, timeframe="1h", funding=True, quote_volume=True, storage="<bars and funding>",
            aux="<caps and daily bars>", start="2026-08-20", stop="2026-09-15")
run = simulate(data, strategy, start="2026-09-01", capital=100_000)
print(run); w(data)          # - check a value: bars x symbols, NaN outside the universe's rows
```

## Traps

| You hit / need | Do |
|---|---|
| `... falls inside a bar after its first update` | a time before the first update (`"@00:00:01"`), or `after="open"` / `after="close"` |
| `... in a decision at after='open' is not built yet` | ranks, windows and indicators over prices: decide at `"@00:00:01"`, not `after="close"` (59 min later) |
| `X is not in the data: load(..., X=True) reads it` | add it to `load`; the universe's own fields count |
| `~x.lag(...)` raises on a true / false value | `lag` gives numbers (NaN before the data): compare lagged values, `a.lag("1h") > b.lag("1h")` |
| A text condition | a string in an expression is a length of time (`"3d"`); compare fields: `B[B.symbol == B.base + B.quote]` |
| Ranking by anything but market cap | `top` ranks by caps only; rank with `x.rank(across="symbols")` and hold with `.at(...)` |
| Signal values | +1 / -1 or a weight; 0 closes; NaN gives no new target. A signal true on every bar re-targets each bar (a `FixedRisk` size changes with the stop distance): for a size set once, signal only the bar it starts (`(rsi < 30) & (rsi.lag("4h") >= 30)`) and NaN elsewhere, or `FixedLeverage(..., hold_qty=True)` |
| `after("3d")` | age from the first fill; a same-side signal resizes the position without restarting the age |
| Fees | `market` fills as taker; the maker fee only on resting limits that fill (`ladder`'s bids, `limit`) |
| `simulate(warmup=)` | history a symbol's series starts with when it joins: Qubx indicators are built on it, so give at least the longest indicator period (default only 2 bars at 1h and above); the data must start that much earlier |
| `top20.ohlc()` raises | a `perps(...) >> top(...)` chain has fields (`.close`) but no `.ohlc()`: `ta.atr(U.ohlc(), 14)` on the base set |
| `expr(data)` | call the expression: `w(data)`; `w(data, at="@00:00:01")` as a decision at that time reads it |
| A spelling not in the README | ask before inventing one; jet's names are agreed with its owner |
