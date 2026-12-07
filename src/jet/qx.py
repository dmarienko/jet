"""
Qubx indicators on history, with the values a Qubx simulation would have shown a strategy.

A Qubx simulator does not hand a strategy whole bars: each base bar arrives as four updates (open; then low and high
for a rising bar, high and low for a falling one; then the close with the volumes), and every series of the symbol,
higher timeframes included, is updated by each of them. Indicators that keep running state (Sma's running sum, for
one) end a bar with values that depend on those updates, so they are replayed here the same way.
"""

from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from qubx.core.series import OHLCV, TimeSeries


class QubxReplay:
    """
    Feeds base bars, as Qubx's simulator emulates them, into an OHLCV of `timeframe` with features attached first.

    - `timeframe`: of the series the features are computed on (e.g. "1h").
    - `indent_secs`: seconds after a base bar's open of its first update and before its end of its last; a Qubx run
      on 1m bars uses 5 (qubx.backtester.utils: at least 5 for a base timeframe of 1min or more).

    The features are objects with a `calculate(series)` that attaches a Qubx indicator to a series (e.g.
    `Use("close") >> IFeature(Ema, 48)`), so the same Cython code runs here and in a Qubx strategy.

    They are attached after the first update, as in a Qubx simulation: the strategy's on_start runs once the first
    base update has been processed (qubx.core.mixins.processing, _advance_boot), so its indicators meet a series that
    already holds one bar and replay it as a new item (qubx.core.series.Indicator._initial_data_recalculate). That
    starts their warm-up counters one bar ahead of indicators attached to an empty series (Ema's starting mean, for
    one, then sums one value fewer than its period).
    """

    NS = 1_000_000_000

    def __init__(self, timeframe: str, indent_secs: int = 5) -> None:
        self.timeframe = timeframe
        self.indent_secs = indent_secs

    def update_offsets(self, base_ns: int) -> tuple[int, int, int, int]:
        """
        Nanoseconds after a base bar's open of its four updates, as qubx.backtester.simulated_data computes them.
        """
        dt10 = base_ns // 10
        indent = self.indent_secs
        if indent * self.NS >= base_ns // 2 - dt10:
            indent = (base_ns // 2 - 2 * dt10) // self.NS
        return indent * self.NS, base_ns // 2 - dt10, base_ns // 2 + dt10, base_ns - indent * self.NS

    def run(self, bars: pd.DataFrame, features: dict) -> pd.DataFrame:
        """
        `bars`: base bars indexed by open time, with open, high, low, close and the volume columns Qubx reads
        (volume, taker_buy_volume, quote_volume, taker_buy_quote_volume, count). Returns each feature's value at the end
        of every `timeframe` bar, indexed by that bar's open time.
        """
        times = bars.index.values.astype("datetime64[ns]").astype(np.int64)
        base_ns = int(pd.Series(np.diff(times[:100])).mode().iloc[0])
        t_open, t_mid1, t_mid2, t_end = self.update_offsets(base_ns)
        ohlc = OHLCV("replay", self.timeframe)
        attached = None
        o, h, lo, c = (bars[k].to_numpy(np.float64) for k in ("open", "high", "low", "close"))
        vol, bvol, qvol, bqvol = (self._column(bars, k) for k in ("volume", "taker_buy_volume", "quote_volume", "taker_buy_quote_volume"))  # fmt: skip
        count = bars["count"].to_numpy(np.int64) if "count" in bars else np.zeros(len(bars), dtype=np.int64)
        update = ohlc.update_by_bar
        for i in range(len(times)):
            t = int(times[i])
            oi, hi, li, ci = float(o[i]), float(h[i]), float(lo[i]), float(c[i])
            update(t + t_open, oi, oi, oi, oi, 0.0, 0.0, 0.0, 0.0, 0)
            if attached is None:
                attached = {name: f.calculate(ohlc) for name, f in features.items()}
            if ci >= oi:
                update(t + t_mid1, oi, oi, li, li, 0.0, 0.0, 0.0, 0.0, 0)
                update(t + t_mid2, oi, hi, li, hi, 0.0, 0.0, 0.0, 0.0, 0)
            else:
                update(t + t_mid1, oi, hi, oi, hi, 0.0, 0.0, 0.0, 0.0, 0)
                update(t + t_mid2, oi, hi, li, li, 0.0, 0.0, 0.0, 0.0, 0)
            update(t + t_end, oi, hi, li, ci, float(vol[i]), float(bvol[i]), float(qvol[i]), float(bqvol[i]), int(count[i]))  # fmt: skip
        out = pd.DataFrame({name: ind.pd() for name, ind in attached.items()})
        out.index = pd.DatetimeIndex(out.index)
        return out

    @staticmethod
    def _column(bars: pd.DataFrame, name: str) -> np.ndarray:
        # - as qubx's EmulatedBarSequence: NaN read as 0, cast to float64
        if name not in bars:
            return np.zeros(len(bars))
        return np.nan_to_num(bars[name].to_numpy(), nan=0).astype(np.float64, copy=False)


class SeriesReplay:
    """
    One symbol's series as a Qubx strategy's context builds it, read at the strategy's decisions (traced on
    Qubx 5.2.1): while the symbol is in the universe, its bars from `history_from` up to its first decision arrive as
    history, gaps kept; from then on each decision first gives a minute with no bar a flat one at the last close
    (qubx.core.mixins.market finalize); the indicators are created at the symbol's first decision over the bars held
    then; a symbol that leaves loses its series, and one that joins again starts anew.

    The series is built here as whole bars and the indicators computed on it at once (numba kernels written after
    qubx.ta.indicators): a bar's four updates leave Qubx's indicators with the value the whole bar gives.

    - `timeframe`: of the bars (e.g. "1Min"); `bar_ns`; `offsets`: ns after a bar's open of its four updates;
      `decide_at`: ns after a bar's open of the decision that closes it.
    """

    COLUMNS = ("open", "high", "low", "close", "volume", "bought_volume")

    def __init__(self, timeframe: str, bar_ns: int, offsets: tuple[int, ...], decide_at: int) -> None:
        self.timeframe = timeframe
        self.bar_ns = bar_ns
        self.offsets = offsets
        self.decide_at = decide_at

    def span(self, times: np.ndarray, values: np.ndarray, joined: int, history_from: int, left: int, indicators: tuple[tuple[str, str, int], ...]) -> dict[str, np.ndarray]:  # fmt: skip
        """
        Per decision from the first at or after `joined` to the last before `left`: its time, the series' close, the
        open time of its oldest bar, and each indicator's value. `times`, `values`: the symbol's bars (open times; open,
        high, low, close; with six columns, volume and taker buy volume after them); `indicators`: (qubx.ta.indicators
        function: "ema", "highest" or "taker_imbalance", series it reads, period) each; "taker_imbalance" over `period`
        bars is (2 x bought - volume) / volume of the series' last bars, NaN with fewer bars, a gap among them or no
        volume.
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
        As `span`, for indicators of Qubx's own code: per decision its time and, for each (indicator, outputs) of `made`,
        each output (name, None for the main one; index as Qubx indexes it, 0 the last) after the bars up to it. The indicator is made
        (`indicator.make(series)`) on the bars held at the symbol's first decision; each bar after is added whole, or,
        when an indicator of `made` keeps what a bar's first updates showed (`indicator.per_update`), as the four
        updates of a Qubx run (a flat bar added at a decision as its one update). `values`: open, high, low, close,
        volume, taker buy volume per bar (volumes 0 when not loaded).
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
        The symbol's series over one span in the universe (`span`), as whole bars: their open times, the `columns`
        asked, and how many bars come before the first decision's.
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
        qubx.ta.indicators.Ema (init_mean) over `x`, each value a new bar: NaN skipped; NaN until `period` - 1 values
        are known, then their sum (np.nansum of its `period` slots, the first left empty) over `period`, then
        alpha x value + (1 - alpha) x the last value.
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
    # - the series a strategy's context holds: the bars before `first` as they are (gaps kept), then from `first` one per
    # - minute, the symbol's bar or, once a bar is held, a flat one at the last close with no volume; columns `cols` of
    # - the bars (open, high, low, close, volume, bought volume; one past the data's reads 0). Returns its times, its
    # - columns and how many bars came before `first`.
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
    # - qubx Ema.calculate from the bar its starting mean is set on: the next known value ends the start, a NaN before
    # - it gives NaN and the recursion then carries NaN, as Qubx's does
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
    # - qubx Highest: the max of the last `period` known values, NaN until that many are known; a NaN value leaves
    # - them as they were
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
    # - (2 x bought - volume) / volume of the last n bars, summed newest first with Python's sum() as the strategy does;
    # - NaN with fewer bars, a gap among them or no volume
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
    # - sum(x[k], x[k - 1], ..., x[k - n + 1]) as CPython 3.12's sum() adds floats from its int start 0: the first
    # - exactly, the others with Neumaier's compensation, added at the end when finite (Objects/bltinmodule.c)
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
