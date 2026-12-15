"""
Whole-bar replay of a symbol's series and indicators (jet.indicators.SeriesReplay) against Qubx.

The values at a strategy's decisions equal what Qubx gives when its own series and indicators are fed update by
update, as a Qubx simulation does. The data covers history with a gap, minutes with no bar (flat bars), a join inside
a minute, and a span starting after a rejoin.
"""

import numpy as np
from qubx.core.series import OHLCV
from qubx.ta import indicators as ta

from jet import exchanges
from jet import ta as ta_
from jet.engine.exchange import Bars
from jet.indicators import SeriesReplay, TakerImbalance

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals
close, high, low, ohlc = U.close, U.high, U.low, U.ohlc()


class PerUpdate:
    """
    The series as Qubx's context builds it, fed update by update.

      1. Each bar arrives as four updates.
      2. At each decision in a minute with no bar, a flat bar is added.
      3. The indicators are created at the first decision, over the bars held then.
    """

    r: SeriesReplay  # - SeriesReplay being checked, which supplies the timeframe and decision time
    offsets: tuple[int, ...]  # - times of a bar's four updates, ns from its open

    def __init__(self, replay: SeriesReplay, offsets: tuple[int, ...]) -> None:
        self.r = replay
        self.offsets = offsets

    def span(self, times, values, joined, history_from, left, indicators):
        def make(ohlc):
            made = [None if name == "taker_imbalance" else getattr(ta, name)(ohlc if src == "ohlc" else getattr(ohlc, src), **dict(arguments)) for name, src, arguments, _ in indicators]  # fmt: skip
            return lambda: [self.imbalance(ohlc, dict(arguments)["period"]) if m is None else m[back] if len(m) > back else np.nan for m, (_, _, arguments, back) in zip(made, indicators)]  # fmt: skip

        return self.run(times, values, joined, history_from, left, make)

    def run(self, times, values, joined, history_from, left, make):
        """
        Values at each decision: its time, the series' close, the time of its oldest bar, and what `read()` gives.

        `read` is `make(series)`, called at the first decision.
        """
        r, off = self.r, self.offsets
        ohlc = OHLCV("replay", r.timeframe)
        lo, hi = np.searchsorted(times, history_from), np.searchsorted(times, left)
        first_decision = joined - joined % r.bar_ns + r.decide_at
        if first_decision < joined:
            first_decision += r.bar_ns
        start_bar = times[lo] - times[lo] % r.bar_ns if lo < hi else first_decision - r.decide_at
        t_dec, i, read, rows = max(first_decision, start_bar + r.decide_at), lo, None, []
        while t_dec < left:
            while i < hi and times[i] + off[0] < t_dec:
                o, h, low, c, vol, bought = values[i]
                rising = c >= o
                ups = ((o, o, o, o), (o, o, low, low) if rising else (o, h, o, h), (o, h, low, h) if rising else (o, h, low, low), (o, h, low, c))  # fmt: skip
                for u in range(4):
                    if times[i] + off[u] >= t_dec:
                        break
                    v = (vol, bought) if u == 3 else (0.0, 0.0)
                    ohlc.update_by_bar(int(times[i] + off[u]), *ups[u], *v, 0.0, 0.0, 0)
                i += 1
            bar_open = t_dec - r.decide_at
            if len(ohlc) > 0 and ohlc.times[0] < bar_open:
                px = ohlc[0].close
                ohlc.update_by_bar(int(bar_open), px, px, px, px, 0.0, 0.0, 0.0, 0.0, 0)
            if len(ohlc) > 0:
                if read is None:
                    read = make(ohlc)
                rows.append((t_dec, ohlc[0].close, ohlc[len(ohlc) - 1].time, read()))
            t_dec += r.bar_ns
        return rows

    def imbalance(self, ohlc, n):
        if len(ohlc) < n or ohlc[0].time - ohlc[n - 1].time != (n - 1) * self.r.bar_ns:
            return np.nan
        volume = sum(ohlc[k].volume for k in range(n))
        if volume <= 0:
            return np.nan
        return (2 * sum(ohlc[k].bought_volume for k in range(n)) - volume) / volume


class TestSeriesReplay:
    M = 60_000_000_000  # - one minute in ns
    # - indicators to compute, as their `numba` gives them. Smoothed by ema: a Qubx sma keeps a running sum, which four
    # - updates of a bar leave within 2e-9 of one update.
    indicators = tuple(
        x.numba
        for x in (
            ta_.ema(close, 10),
            ta_.highest(high, 7),
            ta_.lowest(low, 7),
            TakerImbalance(5),
            ta_.rsi(close, 6),
            ta_.rsi(close, 6)[1],
            ta_.atr(ohlc, 8, "ema", percentage=True),
        )
    )

    def symbol(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(4)
        minutes = np.arange(400)
        # - missing minutes: one in the history, a run of three later, and single ones
        keep = ~np.isin(minutes, [12, 150, 151, 152, 230, 301])
        times = minutes[keep] * self.M
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(times))))
        open_ = np.concatenate([[100.0], close[:-1]])
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.001, len(times)))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.001, len(times)))
        volume = rng.uniform(0.1, 3.0, len(times))
        bought = volume * rng.uniform(0, 1, len(times))
        return times, np.stack([open_, high, low, close, volume, bought], axis=1)

    def test_equal_to_qubx_fed_update_by_update(self) -> None:
        off = tuple(int(o) for o in Bars.update_offsets(self.M, 5))
        fast = SeriesReplay("1Min", self.M, self.M - 1_000_000_000)
        slow = PerUpdate(fast, off)
        times, values = self.symbol()
        # - (joined, history_from, left): a join inside a minute with history before it, and a later span
        for joined, history_from, left in ((40 * self.M + 30_000_000_000, 0, 260 * self.M), (280 * self.M, 270 * self.M, 400 * self.M)):  # fmt: skip
            got = fast.span(times, values, joined, history_from, left, self.indicators)
            want = slow.span(times, values, joined, history_from, left, self.indicators)
            assert got["time"].tolist() == [w[0] for w in want]
            assert np.array_equal(got["close"], [w[1] for w in want])
            assert got["oldest"].tolist() == [w[2] for w in want]
            assert np.array_equal(got["values"], np.array([w[3] for w in want]), equal_nan=True)


class TestHistoryValues:
    """
    The indicators' values on the history bars before a span's first decision: those of Qubx's indicator made on the
    bars held then (the history, gaps kept), so a value read back from the first decision (x.lag(...), x.ffill())
    sees the state the indicator was made with, as a Qubx strategy's indicator holds it.
    """

    M = TestSeriesReplay.M

    def qubx_on(self, times, values, n):
        # - Qubx's ema(close, 10), rsi(close, 6) and pewma_outliers_detector(close, 0.9, 0.2).upper on the first n bars
        ohlc = OHLCV("q", "1Min")
        none = np.zeros(0)
        v = values[:n]
        ohlc.append_data(times[:n], *(np.ascontiguousarray(v[:, j]) for j in range(6)), none, none, none)
        return ta.ema(ohlc.close, 10), ta.rsi(ohlc.close, 6), ta.pewma_outliers_detector(ohlc.close, 0.9, 0.2).upper

    def test_numba_plugins_on_the_history_bars(self) -> None:
        times, values = TestSeriesReplay().symbol()
        replay = SeriesReplay("1Min", self.M, self.M - 1_000_000_000)
        got = replay.span(times, values, 40 * self.M + 30_000_000_000, 0, 260 * self.M, (ta_.ema(close, 10).numba, ta_.rsi(close, 6)[1].numba))  # fmt: skip
        n = len(got["history_time"])
        assert n == 39 and got["history_time"].tolist() == times[times < 40 * self.M].tolist()   # - minutes 0-39 but 12
        ema, rsi, _ = self.qubx_on(times, values, n)
        np.testing.assert_allclose(got["history"][:, 0], [ema[n - 1 - i] for i in range(n)], rtol=1e-12)
        np.testing.assert_allclose(got["history"][1:, 1], [rsi[n - i] for i in range(1, n)], rtol=1e-12, equal_nan=True)  # fmt: skip
        assert np.isnan(got["history"][0, 1])

    def test_qubx_code_on_the_history_bars(self) -> None:
        times, values = TestSeriesReplay().symbol()
        replay = SeriesReplay("1Min", self.M, self.M - 1_000_000_000)
        detector = ta_.pewma_outliers_detector(close, 0.9, 0.2)
        got = replay.qubx_span(times, values, 40 * self.M + 30_000_000_000, 0, 260 * self.M, [(detector, [("upper", 0), ("upper", 1)])])  # fmt: skip
        n = len(got["history_time"])
        _, _, upper = self.qubx_on(times, values, n)
        np.testing.assert_allclose(got["history"][:, 0], [upper[n - 1 - i] for i in range(n)], rtol=1e-12, equal_nan=True)  # fmt: skip
        np.testing.assert_allclose(got["history"][1:, 1], [upper[n - i] for i in range(1, n)], rtol=1e-12, equal_nan=True)  # fmt: skip
