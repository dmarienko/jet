"""
Indicators as a Qubx strategy reads them at its decisions, with periods in bars of the data as Qubx takes them.

What a strategy writes:

  1. ta.<name>(source, ...): any indicator of qubx.ta.indicators under its Qubx name, e.g. ta.ema(close, 48).
     ta.ema and ta.highest with a plain period run jet's numba copy of Qubx's code, with the same values and faster.
     The others run Qubx's own code.
  2. TakerImbalance(period): the taker imbalance of the last bars, jet's own.

How they are computed (SeriesReplay): a symbol's series is built as a Qubx strategy's context builds it, and the
indicators are read on it at the strategy's decisions. In a Qubx simulation each bar arrives as four updates:

  1. The open.
  2. The low for a rising bar, the high for a falling one.
  3. The high for a rising bar, the low for a falling one.
  4. The close, with the volumes.
"""

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
from numba import njit
from qubx.core.series import OHLCV, TimeSeries
from qubx.ta import indicators as qubx_ta

from jet.expressions import Column, Expr, Ohlc


@dataclass(frozen=True, eq=False)
class TakerImbalance(Expr):
    """
    Taker imbalance of the symbol over its last `period` bars, the bar at the decision included.

    Calculated as (taker buy volume - taker sell volume) / volume. Needs load(..., volumes=True).

    Example: TakerImbalance(15)
    """

    period: int  # - number of bars the imbalance is calculated over

    def __post_init__(self) -> None:
        Qubx.check_period(self.period, "TakerImbalance(period)")

    @property
    def numba(self) -> tuple[str, str, int]:
        """
        The numba kernel SeriesReplay.span computes it with: (kernel name, column read, period).
        """
        return "taker_imbalance", "volume", self.period

    def evaluate(self, data: Any) -> Any:
        return data.indicator(self)

    def __repr__(self) -> str:
        return f"TakerImbalance({self.period})"


@dataclass(frozen=True, eq=False, init=False)
class Qubx(Expr):
    """
    Any indicator of qubx.ta.indicators, run with Qubx's own code on the symbol's series.

      1. The function is called with the series and the arguments as given. Periods are in bars.
      2. As in a Qubx strategy, the indicator is made at the symbol's first decision, over the bars held then.
      3. Each later bar is added whole. Swings and pivots get the four updates of each bar instead (PER_UPDATE).
      4. The value at a decision is the indicator's last value then.

    The main output is the expression itself. Other outputs are read by name. An earlier value is read by index, as
    Qubx indexes series: [1] is the value before the last. A source or argument that is itself a Qubx indicator is made
    on the same series.

    Adding bars whole leaves the indicators that keep running sums (sma, std, bollinger_bands, zscore, vwma, adx,
    stochastic) within 2e-9 relative of a Qubx run, which updates each bar four times (measured).

    ta.ema and ta.highest on a column with a plain period, e.g. ta.ema(close, 48), run jet's numba copy instead
    (SeriesReplay.span), which gives the same values.

    Usually written through `ta`, which makes these expressions:
        ta.rsi(close, 14)
        ta.super_trend(ohlc, 22, 3.0).utl
        ta.atr(ohlc, 40)[1]
        ta.ema(ta.rsi(close, 14), 9)
    """

    function: Any  # - indicator function from qubx.ta.indicators, e.g. ta.rsi
    # - input of the indicator: a column (close, high, ...), ohlc for whole bars, or another Qubx indicator
    source: Expr
    args: tuple  # - other positional arguments passed to the function
    kwargs: tuple[tuple[str, Any], ...]  # - keyword arguments passed to the function, as (name, value) pairs
    # - output expressions created so far, keyed by output name (None for the main output) and index
    outputs: dict = field(default_factory=dict, compare=False, repr=False)

    def __init__(self, function: Any, source: Expr, *args: Any, **kwargs: Any) -> None:
        if not callable(function):
            raise TypeError(f"Qubx(function, ...) takes a function of qubx.ta.indicators, e.g. ta.rsi, not {function!r}")  # fmt: skip
        if not isinstance(source, (Column, Ohlc, Qubx, QubxOutput)):
            raise TypeError(f"Qubx(..., source) reads a column (close, high, low, ...), ohlc or another Qubx indicator, not {source!r}")  # fmt: skip
        object.__setattr__(self, "function", function)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "kwargs", tuple(kwargs.items()))
        object.__setattr__(self, "outputs", {})

    def __getattr__(self, name: str) -> "QubxOutput":
        # - only names not found otherwise come here: an output of the indicator, one expression per name and index
        if name.startswith("_"):
            raise AttributeError(name)
        return self.output(name, 0)

    def __getitem__(self, index: int) -> "QubxOutput":
        return self.output(None, index)

    def output(self, name: str | None, index: int) -> "QubxOutput":
        """
        The expression for output `name` (None for the main output) at `index`.

        `index` counts back as Qubx indexes series: 0 is the last value.
        """
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise TypeError(f"{self!r}[{index!r}]: an index is a whole number of bars back, 0 the last")
        if (name, index) not in self.outputs:
            self.outputs[(name, index)] = QubxOutput(self, name, index)
        return self.outputs[(name, index)]

    # - Qubx indicators fed the four updates of each bar, as a Qubx run feeds them (SeriesReplay): swings records a high
    # - reached before the low that turns the trend, and pivots is +-1 after a bar's first update and NaN after the
    # - others
    PER_UPDATE = ("swings", "pivots")

    @property
    def per_update(self) -> bool:
        return any(getattr(n.function, "__name__", "") in self.PER_UPDATE for n in self.nodes() if isinstance(n, Qubx))

    # - Qubx functions with a numba copy, by name, for a column and a period given alone
    NUMBA = ("ema", "highest")

    @property
    def numba(self) -> tuple[str, str, int] | None:
        """
        The numba kernel SeriesReplay.span computes the main output with: (kernel name, column read, period), or None.
        """
        name = getattr(self.function, "__name__", "")
        if name not in self.NUMBA or getattr(qubx_ta, name) is not self.function or self.kwargs:
            return None
        if not isinstance(self.source, Column) or len(self.args) != 1:
            return None
        period = self.args[0]
        if isinstance(period, bool) or not isinstance(period, int) or period < 1:
            return None
        return name, self.source.name, period

    def make(self, series: Any, made: dict | None = None) -> Any:
        """
        The Qubx indicator made on `series` (a Qubx OHLCV).

        The Qubx indicators it reads are made on the same series once each, kept in `made` by id.
        """
        made = {} if made is None else made
        if id(self) not in made:
            on = lambda x: self._on(x, series, made)  # noqa: E731
            made[id(self)] = self.function(on(self.source), *map(on, self.args), **{k: on(v) for k, v in self.kwargs})
        return made[id(self)]

    @staticmethod
    def _on(x: Any, series: Any, made: dict) -> Any:
        # - an argument as the Qubx function takes it: the series or one of its columns, another indicator on it, or
        # - the value as given
        match x:
            case Ohlc():
                return series
            case Column(name=name):
                return getattr(series, name)
            case Qubx():
                return x.make(series, made)
            case QubxOutput(indicator=indicator, name=None, index=0):
                return indicator.make(series, made)
            case QubxOutput(indicator=indicator, name=name, index=0):
                return getattr(indicator.make(series, made), name)
            case QubxOutput():
                raise TypeError(f"{x!r}: an indicator reads another one's series, not one of its earlier values")
            case _:
                return x

    def evaluate(self, data: Any) -> Any:
        return data.qubx(self, None, 0)

    def children(self) -> tuple[Expr, ...]:
        return (self.source, *(x for x in (*self.args, *(v for _, v in self.kwargs)) if isinstance(x, Expr)))

    def __repr__(self) -> str:
        args = [repr(self.source), *map(repr, self.args), *(f"{k}={v!r}" for k, v in self.kwargs)]
        return f"{getattr(self.function, '__name__', self.function)}({', '.join(args)})"

    @staticmethod
    def check_period(period: Any, what: str) -> None:
        if isinstance(period, bool) or not isinstance(period, int) or period < 1:
            raise TypeError(f"{what}: the period is a number of bars, as Qubx takes it (e.g. 48), not {period!r}")


@dataclass(frozen=True, eq=False)
class QubxOutput(Expr):
    """
    An output of a Qubx indicator, read at each decision.

    Examples:
        Qubx(ta.super_trend, ohlc, 22, 3.0).utl
        Qubx(ta.atr, ohlc, 40)[1]
    """

    indicator: Qubx  # - indicator the output belongs to
    name: str | None  # - name of the output, or None for the main output
    index: int = 0  # - how many values back to read, as Qubx indexes series: 0 is the latest value

    def __getitem__(self, index: int) -> "QubxOutput":
        if self.index != 0:
            raise TypeError(f"{self!r} is already indexed")
        return self.indicator.output(self.name, index)

    def evaluate(self, data: Any) -> Any:
        return data.qubx(self.indicator, self.name, self.index)

    def children(self) -> tuple[Expr, ...]:
        return (self.indicator,)

    def __repr__(self) -> str:
        name = "" if self.name is None else f".{self.name}"
        return f"{self.indicator!r}{name}{'' if self.index == 0 else f'[{self.index}]'}"


class QubxFunctions:
    """
    Qubx's indicators (qubx.ta.indicators) called on jet's values: each call gives a Qubx expression.

    Examples:
        ta.ema(close, 48)
        ta.super_trend(ohlc, 22, 3.0).utl
        ta.cusum_filter(close, ta.std(close, 20))
    """

    def __getattr__(self, name: str) -> Any:
        if not self.is_indicator(name):
            raise AttributeError(f"qubx.ta.indicators has no indicator {name!r}")
        return partial(Qubx, getattr(qubx_ta, name))

    def __dir__(self) -> list[str]:
        return sorted(n for n in dir(qubx_ta) if self.is_indicator(n))

    @staticmethod
    def is_indicator(name: str) -> bool:
        """
        True for an indicator function of qubx.ta.indicators: a lowercase function defined in qubx.ta, not a helper
        the module imports or one of its classes.
        """
        f = getattr(qubx_ta, name, None)
        return name.islower() and not name.startswith("_") and callable(f) and not isinstance(f, type) and getattr(f, "__module__", "").startswith("qubx.ta")  # fmt: skip


# - `ta.ema(close, 48)`: Qubx's indicators on jet's values
ta = QubxFunctions()


class SeriesReplay:
    """
    One symbol's series as a Qubx strategy's context builds it, read at the strategy's decisions (traced on Qubx 5.2.1).

    While the symbol is in the universe:

      1. Its bars from `history_from` up to its first decision arrive as history, gaps kept.
      2. From then on, each decision first adds a flat bar at the last close for a minute with no bar
         (qubx.core.mixins.market finalize).
      3. The indicators are created at the symbol's first decision, over the bars held then.
      4. A symbol that leaves loses its series. A symbol that joins again starts a new one.

    The series is built here as whole bars. The numba kernels (written after qubx.ta.indicators) compute the
    indicators on the series at once, since a bar's four updates leave those indicators with the value the whole bar
    gives. `qubx_span` runs Qubx's own indicators on the same series.
    """

    timeframe: str  # - bar timeframe in Qubx's notation, e.g. "1Min"
    bar_ns: int  # - bar length in ns
    offsets: tuple[int, ...]  # - times of a bar's four updates, ns from its open
    decide_at: int  # - time of a bar's decision, ns from its open

    # - column order of the bars passed to span and qubx_span
    COLUMNS = ("open", "high", "low", "close", "volume", "bought_volume")

    def __init__(self, timeframe: str, bar_ns: int, offsets: tuple[int, ...], decide_at: int) -> None:
        self.timeframe = timeframe
        self.bar_ns = bar_ns
        self.offsets = offsets
        self.decide_at = decide_at

    def span(self, times: np.ndarray, values: np.ndarray, joined: int, history_from: int, left: int, indicators: tuple[tuple[str, str, int], ...]) -> dict[str, np.ndarray]:  # fmt: skip
        """
        Values at each decision from the first at or after `joined` to the last before `left`.

        Returns per decision its time, the series' close, the open time of its oldest bar and each indicator's value.

        `times` and `values` are the symbol's bars: open times, and open, high, low and close columns, followed by
        volume and taker buy volume when there are six columns. `indicators` holds one (function, series read, period)
        per indicator, the function being "ema", "highest" or "taker_imbalance" of qubx.ta.indicators.

        "taker_imbalance" over `period` bars is (2 x bought - volume) / volume of the series' last bars. It is NaN with
        fewer bars, a gap among them or no volume.
        """
        empty = dict(time=np.zeros(0, dtype=np.int64), close=np.zeros(0), oldest=np.zeros(0, dtype=np.int64), values=np.zeros((0, len(indicators))))  # fmt: skip
        needed = ["close"] + sorted({source for _, source, _ in indicators} - {"close"})
        if any(fn == "taker_imbalance" for fn, _, _ in indicators):
            needed += [c for c in ("volume", "bought_volume") if c not in needed]
        series_t, series_v, n_hist = self.series(times, values, joined, history_from, left, needed)
        if len(series_t) == 0:
            return empty
        bar = self.bar_ns
        series = {name: series_v[:, j] for j, name in enumerate(needed)}
        at = np.arange(n_hist, len(series_t))
        out = np.full((len(at), len(indicators)), np.nan)
        for j, (fn, source, period) in enumerate(indicators):
            if fn == "ema":
                out[:, j] = self.ema(np.ascontiguousarray(series[source]), period)[at]
            elif fn == "highest":
                out[:, j] = highest_after_qubx(np.ascontiguousarray(series[source]), period)[at]
            elif fn == "taker_imbalance":
                out[:, j] = imbalance_after_qubx(series_t, np.ascontiguousarray(series["volume"]), np.ascontiguousarray(series["bought_volume"]), period, bar)[at]  # fmt: skip
            else:
                raise NotImplementedError(f"{fn}: ema, highest and taker_imbalance are written so far")
        return dict(time=series_t[at] + self.decide_at, close=series["close"][at], oldest=np.full(len(at), series_t[0], dtype=np.int64), values=out)  # fmt: skip

    def qubx_span(self, times: np.ndarray, values: np.ndarray, joined: int, history_from: int, left: int, made: list[tuple[Any, list[tuple[str | None, int]]]]) -> dict[str, np.ndarray]:  # fmt: skip
        """
        Same as `span`, for indicators run with Qubx's own code.

        Returns per decision its time and, for each (indicator, outputs) of `made`, the value of each output after the
        bars up to the decision. An output is (name, index): name None for the main output, and index as Qubx indexes
        it, 0 for the last value.

          1. The indicator is made (`indicator.make(series)`) on the bars held at the symbol's first decision.
          2. Each later bar is added whole.
          3. When an indicator keeps what a bar's first updates showed (`indicator.per_update`), each later bar is added
             as the four updates of a Qubx run instead. A flat bar added at a decision is a single update.

        `values` holds open, high, low, close, volume and taker buy volume per bar, with volumes 0 when not loaded.
        """
        n_out = sum(len(names) for _, names in made)
        series_t, v, n_hist = self.series(times, values, joined, history_from, left, list(self.COLUMNS))
        if len(series_t) == 0:
            return dict(time=np.zeros(0, dtype=np.int64), values=np.zeros((0, n_out)))
        o, h, lo, c, vol, bought = (np.ascontiguousarray(v[:, j]) for j in range(6))
        none = np.zeros(0)
        held = n_hist + 1
        ohlc = OHLCV("jet", self.timeframe)
        ohlc.append_data(series_t[:held], o[:held], h[:held], lo[:held], c[:held], vol[:held], bought[:held], none, none, none)  # fmt: skip
        outputs = [(self._output(ind, ind.make(ohlc), name), k) for ind, names in made for name, k in names]
        out = np.full((len(series_t) - n_hist, n_out), np.nan)
        update = ohlc.update_by_bar
        per_update = any(ind.per_update for ind, _ in made)
        real = np.isin(series_t, times)
        off = self.offsets
        for i in range(n_hist, len(series_t)):
            if i >= held:
                t, oi, hi, li, ci = int(series_t[i]), float(o[i]), float(h[i]), float(lo[i]), float(c[i])
                if per_update and real[i]:
                    update(t + off[0], oi, oi, oi, oi, 0.0, 0.0, 0.0, 0.0, 0)
                    if ci >= oi:
                        update(t + off[1], oi, oi, li, li, 0.0, 0.0, 0.0, 0.0, 0)
                        update(t + off[2], oi, hi, li, hi, 0.0, 0.0, 0.0, 0.0, 0)
                    else:
                        update(t + off[1], oi, hi, oi, hi, 0.0, 0.0, 0.0, 0.0, 0)
                        update(t + off[2], oi, hi, li, li, 0.0, 0.0, 0.0, 0.0, 0)
                    update(t + off[3], oi, hi, li, ci, float(vol[i]), float(bought[i]), 0.0, 0.0, 0)
                else:
                    update(t, oi, hi, li, ci, float(vol[i]), float(bought[i]), 0.0, 0.0, 0)
            row = out[i - n_hist]
            for j, (x, k) in enumerate(outputs):
                if len(x) > k:
                    row[j] = x[k]
        return dict(time=series_t[n_hist:] + self.decide_at, values=out)

    @staticmethod
    def _output(expr: Any, indicator: Any, name: str | None) -> Any:
        if name is None:
            return indicator
        x = getattr(indicator, name, None)
        if not isinstance(x, TimeSeries) or name in ("parent", "series"):
            raise AttributeError(f"{expr!r} has no output {name!r}")
        return x

    def series(self, times: np.ndarray, values: np.ndarray, joined: int, history_from: int, left: int, columns: list[str]) -> tuple[np.ndarray, np.ndarray, int]:  # fmt: skip
        """
        The symbol's series over one span in the universe (see `span`), as whole bars.

        Returns the bars' open times, the `columns` asked, and the number of bars before the first decision's bar.
        """
        bar = self.bar_ns
        lo = int(np.searchsorted(times, history_from, side="left"))
        hi = int(np.searchsorted(times, left, side="left"))
        t, v = times[lo:hi], values[lo:hi]
        first_decision = joined - joined % bar + self.decide_at
        if first_decision < joined:
            first_decision += bar
        start_bar = t[0] - t[0] % bar if len(t) else first_decision - self.decide_at
        first = max(first_decision, start_bar + self.decide_at) - self.decide_at
        # - the minutes of the decisions (a bar arrives before the decision of its own minute) and the columns read
        n_minutes = max(0, -(-(left - self.decide_at - first) // bar))
        cols = np.array([self.COLUMNS.index(c) for c in columns], dtype=np.int64)
        return series_after_qubx(t, np.ascontiguousarray(v), cols, first, n_minutes, bar)

    @staticmethod
    def ema(x: np.ndarray, period: int) -> np.ndarray:
        """
        qubx.ta.indicators.Ema (init_mean) over `x`, each value a new bar.

          1. NaN values are skipped.
          2. The result is NaN until `period` - 1 values are known.
          3. The starting mean is the np.nansum of `period` slots, the first slot left empty, divided by `period`.
          4. Each later result is alpha x value + (1 - alpha) x the last result.
        """
        known = np.flatnonzero(~np.isnan(x))
        out = np.full(len(x), np.nan)
        if period < 2 or len(known) < period - 1:
            return out
        slots = np.full(period, np.nan)
        slots[1:] = x[known[: period - 1]]
        return ema_after_qubx(x, period, int(known[period - 2]), np.nansum(slots) / period)


@njit(cache=True, nogil=True)
def series_after_qubx(t, v, cols, first, n_minutes, bar):
    # - Series a strategy's context holds, built in two parts:
    # -   1. The bars before `first` as they are, gaps kept.
    # -   2. From `first`, one bar per minute: the symbol's bar, or a flat bar at the last close with no volume once a
    # -      bar is held.
    # - Columns `cols` of the bars (open, high, low, close, volume, bought volume). A column past the data's reads 0.
    # - Returns the times, the columns and the number of bars before `first`.
    n_hist = np.searchsorted(t, first)
    st = np.empty(n_hist + n_minutes, dtype=np.int64)
    sv = np.empty((n_hist + n_minutes, len(cols)))
    width = v.shape[1]
    for i in range(n_hist):
        st[i] = t[i]
        for j in range(len(cols)):
            sv[i, j] = v[i, cols[j]] if cols[j] < width else 0.0
    last = v[n_hist - 1, 3] if n_hist > 0 else np.nan
    n = n_hist
    r = n_hist
    for i in range(n_minutes):
        m = first + i * bar
        while r < len(t) and t[r] < m:
            r += 1
        if r < len(t) and t[r] == m:
            st[n] = m
            for j in range(len(cols)):
                sv[n, j] = v[r, cols[j]] if cols[j] < width else 0.0
            last = v[r, 3]
            n += 1
            r += 1
        elif not np.isnan(last):
            st[n] = m
            for j in range(len(cols)):
                sv[n, j] = last if cols[j] < 4 else 0.0
            n += 1
    return st[:n], sv[:n], n_hist


@njit(cache=True, nogil=True)
def ema_after_qubx(x, period, k_mean, mean):
    # - Qubx Ema.calculate from the bar its starting mean is set on. The next known value ends the start. A NaN before
    # - that value gives NaN, and the recursion then carries NaN, as Qubx's does.
    out = np.full(len(x), np.nan)
    alpha = 2.0 / (1.0 + period)
    alpha_1 = 1 - alpha
    out[k_mean] = mean
    starting = True
    for k in range(k_mean + 1, len(x)):
        v = x[k]
        if starting:
            if np.isnan(v):
                continue
            starting = False
        out[k] = alpha * v + alpha_1 * out[k - 1]
    return out


@njit(cache=True, nogil=True)
def highest_after_qubx(x, period):
    # - Qubx Highest: the max of the last `period` known values, NaN until `period` values are known. A NaN value leaves
    # - the window unchanged.
    out = np.full(len(x), np.nan)
    known = np.empty(len(x))
    n = 0
    queue = np.empty(len(x), dtype=np.int64)
    head = 0
    tail = 0
    for k in range(len(x)):
        v = x[k]
        if not np.isnan(v):
            known[n] = v
            while tail > head and known[queue[tail - 1]] <= v:
                tail -= 1
            queue[tail] = n
            tail += 1
            n += 1
            while queue[head] <= n - 1 - period:
                head += 1
        if n >= period:
            out[k] = known[queue[head]]
    return out


@njit(cache=True, nogil=True)
def imbalance_after_qubx(t, volume, bought, n, bar_ns):
    # - (2 x bought - volume) / volume of the last n bars, summed newest first with Python's sum() as the strategy does.
    # - NaN with fewer bars, a gap among them or no volume.
    out = np.full(len(t), np.nan)
    for k in range(n - 1, len(t)):
        if t[k] - t[k - n + 1] != (n - 1) * bar_ns:
            continue
        vol = python_sum(volume, k, n)
        if vol > 0:
            out[k] = (2 * python_sum(bought, k, n) - vol) / vol
    return out


@njit(cache=True, nogil=True)
def python_sum(x, k, n):
    # - sum(x[k], x[k - 1], ..., x[k - n + 1]) as CPython 3.12's sum() adds floats from its int start 0. The first value
    # - is added exactly, the others with Neumaier's compensation, which is added at the end when finite
    # - (Objects/bltinmodule.c).
    f = x[k]
    c = 0.0
    for j in range(1, n):
        v = x[k - j]
        s = f + v
        if abs(f) >= abs(v):
            c += (f - s) + v
        else:
            c += (v - s) + f
        f = s
    if c != 0.0 and np.isfinite(c):
        f += c
    return f
