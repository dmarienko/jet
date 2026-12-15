# Indicators in jet

`ta.<name>(source, ...)` is any indicator of `qubx.ta.indicators` under its Qubx name and arguments, computed as a Qubx
strategy reads it at its decisions: made at the symbol's first decision over the bars held then (its warmup), each
later bar added whole, the value at a decision the indicator's last value. Periods are in bars of the data
(`ta.ema(close, 48)` on 1h bars is 48 hours). A source that is itself an indicator is made on the same series:
`ta.ema(ta.rsi(close, 14), 9)`. All the Qubx indicators a run reads are computed in one pass per symbol, equal ones
once.

```python
from jet import ta
close, bars = universe.close, universe.ohlc()      # - a series, or whole bars for the indicators over bars
ta.rsi(close, 14)
ta.super_trend(bars, 22, 3.0).utl                  # - another output, by its Qubx attribute name
ta.atr(bars, 40)[1]                                # - an earlier value: [1] is the value before the last
ta.cusum_filter(close, ta.std(close, 20))
```

## The list (`dir(ta)`)

| Indicator | Source | Arguments | Main value; other outputs |
|---|---|---|---|
| `sma`, `wma`, `hma`, `rma`, `mcginley` | series | `period` | the average |
| `ema`, `dema`, `tema` | series | `period, init_mean=True` | the average |
| `kama` | series | `period, fast_span=2, slow_span=30` | the average |
| `highest`, `lowest` | series | `period` | highest / lowest of the last `period` |
| `std` | series | `period, ddof=0, min_periods=None` | rolling std |
| `stdema` | series | `period` | exponentially weighted std |
| `zscore` | series | `period=20, smoother="sma"` | (x - average) / std |
| `pct_change` | series | `period=1` | change over `period` bars |
| `rsi` | series | `period=14, smoother="ema"` | RSI (smoothed by an EMA by default; Wilder's is `smoother="rma"`) |
| `macd` | series | `fast=12, slow=26, signal=9, method="ema", signal_method="ema"` | the signal line; `.macd_line_series` |
| `bollinger_bands` | series | `period=20, nstd=2.0, smoother="sma"` | the middle band; `.upper`, `.lower` |
| `fdi` | series | `period=30` | fractal dimension |
| `pewma` | series | `alpha, beta, T=30` | probabilistic EWMA |
| `pewma_outliers_detector` | series | `alpha, beta, T=30, threshold=0.05, dist="normal"` | `.upper`, `.lower` |
| `pewma_robust` | series | `alpha, beta, T=30, threshold=0.05, dist="normal"` (or `"student_t"`, `student_t_df=4.0`), `log_transform=False` | `.upper`, `.lower`, `.std`, `.outliers` (Welford variance, P_t in [0, 1]; Qubx 5.11.0) |
| `cusum_filter` | series | `target` (an indicator, e.g. `ta.std(close, 20)`) | 1 at a bar where the cumulative change passes target x value, else 0 |
| `smooth` | series | `smoother, *args` | the named smoother |
| `atr` | bars | `period=14, smoother="sma", percentage=False` | average true range |
| `adx` | bars | `period=14, smoother="sma"` | ADX |
| `stochastic` | bars | `period=14, smooth_period=3, smoother="sma"` | %K; `.d` (%D) |
| `super_trend` | bars | `length=22, mult=3.0, src="hl2", wicks=True, atr_smoother="sma"` | trend +1 / -1; `.utl`, `.dtl` |
| `psar` | bars | `iaf=0.02, maxaf=0.2` | SAR; `.upper`, `.lower` |
| `vwma` | bars | `period=20, price_source="close"` | volume-weighted average |
| `pivots` | bars | `before=5, after=5` | `.tops`, `.bottoms`, `.tops_detection_lag`, `.bottoms_detection_lag` |
| `swings` | bars | `trend_indicator, **indicator_args` | `.tops`, `.bottoms`, `.middles`, `.deltas`, `.trend` |

"series" is a value (`close`, `ta.rsi(close, 14)`, any expression); "bars" is `U.ohlc()` (or `U.ohlc("4h")` for a
longer timeframe, read from the last bar closed). Smoother names (`smoother=`, `smooth(...)`): `sma`, `ema`, `rma`, `wma`,
`hma`, `kama`, `tema`, `dema`, `mcginley`, `pewma`.

## jet's own and the faster ones

- Numba plugins (`jet.indicators.plugins`) replace Qubx's code with the same values, faster, for the arguments they
  are written for: `ema`, `sma`, `highest`, `lowest`, `rsi`, `atr` (smoothed by `ema` or `sma`). Other arguments run
  Qubx's code. A new plugin is a module there: a `NumbaIndicator` subclass named after the Qubx function.
- `TakerImbalance(period)` / `U.taker_imbalance(period)`: the taker imbalance of the last bars (needs
  `load(volumes=True)`).
- `Qubx(function, source, ...)`: any other function that makes a Qubx indicator, e.g. `Qubx(my_indicator, close, 20)`.
- Plain-math alternatives that need no indicator: `x.ewm(span=)`, `x.mean("30d")`, `x.std("30d")`,
  `x.max("24h")` (lengths of time, not bars; see `expressions.md`).

## Traps

- Periods are bars, lengths in methods are time: `ta.sma(close, 24)` and `close.mean("24h")` agree on 1h bars only.
- An indicator starts at the symbol's first decision with the history it has then: `simulate(..., warmup="15d")` sets
  how much history a joining symbol starts with (default 2 bars at 1h and above, 5 below): give at least the longest
  period, and load the data that much before the first trading day. The history bars hold the indicator's values too
  (bars where the symbol had no decision): a state carried with `ffill()` or read with `lag(...)` at the first decision
  is the one the history gives, as a Qubx strategy's indicator holds it.
- On the data's last bar there is no decision, so indicator values are NaN there: load at least one bar past the last
  trading day.
- Indicators cannot be read by a decision with `after="open"`; decide at `"@HH:MM:01"` (before the bar's first
  update) or at the bar's last second.
