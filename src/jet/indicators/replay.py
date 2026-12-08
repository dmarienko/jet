"""
A symbol's series as a Qubx strategy's context builds it, and the indicators read on it at the strategy's decisions.
"""

from typing import Any

import numpy as np
from numba import njit
from qubx.core.series import OHLCV, TimeSeries

from jet.indicators.plugins import NumbaIndicator


class SeriesReplay:
    """
    One symbol's series as a Qubx strategy's context builds it, read at the strategy's decisions. Traced on Qubx 5.2.1;
    jet's tests check it against Qubx 5.8.0's simulate.

    While the symbol is in the universe:

      1. Its bars from `history_from` up to its first decision arrive as history, gaps kept.
      2. From then on, each decision first adds a flat bar at the last close for a minute with no bar
         (qubx.core.mixins.market finalize).
      3. The indicators are created at the symbol's first decision, over the bars held then.
      4. A symbol that leaves loses its series. A symbol that joins again starts a new one.

    The series is built here as whole bars. `span` computes the indicators with a numba plugin (NumbaIndicator) on the
    series at once, since a bar's four updates leave those indicators with the value the whole bar gives. `qubx_span`
    runs Qubx's own indicators on the same series.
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

    def span(self, times: np.ndarray, values: np.ndarray, joined: int, history_from: int, left: int, indicators: tuple[tuple[str, str, tuple, int], ...]) -> dict[str, np.ndarray]:  # fmt: skip
        """
        Values at each decision from the first at or after `joined` to the last before `left`.

        Returns per decision its time, the series' close, the open time of its oldest bar and each indicator's value.

        `times` and `values` are the symbol's bars: open times, and open, high, low and close columns, followed by
        volume and taker buy volume when there are six columns. `indicators` holds each indicator as its `numba` gives
        it: (NumbaIndicator name, series read, arguments, values back). An indicator read 1 value back gives its value
        on the bar before, as Qubx indexes series.
        """
        empty = dict(time=np.zeros(0, dtype=np.int64), close=np.zeros(0), oldest=np.zeros(0, dtype=np.int64), values=np.zeros((0, len(indicators))))  # fmt: skip
        read = {c for name, source, _, _ in indicators for c in NumbaIndicator.named(name).columns(source)}
        needed = ["close"] + sorted(read - {"close"})
        series_t, series_v, n_hist = self.series(times, values, joined, history_from, left, needed)
        if len(series_t) == 0:
            return empty
        series = {name: np.ascontiguousarray(series_v[:, j]) for j, name in enumerate(needed)}
        at = np.arange(n_hist, len(series_t))
        out = np.full((len(at), len(indicators)), np.nan)
        computed: dict[tuple, np.ndarray] = {}
        for j, (name, source, arguments, back) in enumerate(indicators):
            key = (name, source, arguments)
            if key not in computed:
                computed[key] = NumbaIndicator.named(name).values(series_t, self.bar_ns, series, source, **dict(arguments))  # fmt: skip
            out[:, j] = np.where(at >= back, computed[key][np.maximum(at - back, 0)], np.nan)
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
        # - the indicators are made on one series: one they share (a source) is made once
        shared: dict = {}
        outputs = [(self._output(ind, ind.make(ohlc, shared), name), k) for ind, names in made for name, k in names]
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
        return self.kernel(t, np.ascontiguousarray(v), cols, first, n_minutes, bar)

    @staticmethod
    @njit(cache=True, nogil=True)
    def kernel(t, v, cols, first, n_minutes, bar):
        """
        The series a strategy's context holds, built in two parts:

          1. The bars before `first` as they are, gaps kept.
          2. From `first`, one bar per minute: the symbol's bar, or a flat bar at the last close with no volume once a
             bar is held.

        Columns `cols` of the bars (open, high, low, close, volume, bought volume). A column past the data's reads 0.
        Returns the times, the columns and the number of bars before `first`.
        """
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
