"""
Qubx's indicators through `Qubx(function, source, ...)`.

  1. Each indicator equals the same indicator made by a Qubx strategy at its first decision and fed the series update
     by update (jet.indicators.SeriesReplay.qubx_span against PerUpdate).
  2. A strategy trading on indicators gives the same fills as a Qubx run of the strategy.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.interfaces import IStrategyContext
from qubx.ta import indicators as ta
from test_market import PlannedSignals
from test_replay import PerUpdate

from jet import Array, BySide, Fees, FixedRisk, Market, Qubx, Stop, Strategy, Take, Where, close, high, low, ohlc
from jet import position
from jet.engine.exchange import Bars
from jet.indicators import SeriesReplay


class TestQubxOnWholeBars:
    M = 60_000_000_000  # - one minute in ns
    # - indicator: (expression, outputs besides the main one)
    cases = {
        "adx": (Qubx(ta.adx, ohlc, 14), ["dim", "dip"]),
        "atr": (Qubx(ta.atr, ohlc, 14), []),
        "bollinger_bands": (Qubx(ta.bollinger_bands, close, 20), ["upper", "lower"]),
        "cusum_filter": (Qubx(ta.cusum_filter, close, Qubx(ta.std, close, 20)), []),
        "dema": (Qubx(ta.dema, close, 20), []),
        "ema": (Qubx(ta.ema, close, 20), []),
        "fdi": (Qubx(ta.fdi, close, 30), []),
        "highest": (Qubx(ta.highest, high, 20), []),
        "hma": (Qubx(ta.hma, close, 20), []),
        "kama": (Qubx(ta.kama, close, 20), []),
        "lowest": (Qubx(ta.lowest, low, 20), []),
        "macd": (Qubx(ta.macd, close), []),
        "mcginley": (Qubx(ta.mcginley, close, 20), []),
        "pct_change": (Qubx(ta.pct_change, close, 5), []),
        "pewma": (Qubx(ta.pewma, close, 0.9, 0.2), ["std"]),
        "pewma_outliers_detector": (
            Qubx(ta.pewma_outliers_detector, close, 0.9, 0.2),
            ["upper", "lower", "std", "outliers"],
        ),  # fmt: skip
        "pivots": (Qubx(ta.pivots, ohlc, 5, 5), ["tops", "bottoms", "tops_detection_lag", "bottoms_detection_lag"]),
        "psar": (Qubx(ta.psar, ohlc), ["upper", "lower"]),
        "rma": (Qubx(ta.rma, close, 20), []),
        "rsi": (Qubx(ta.rsi, close, 14), []),
        "sma": (Qubx(ta.sma, close, 20), []),
        "smooth": (Qubx(ta.smooth, close, "kama", 20), []),
        "std": (Qubx(ta.std, close, 20), []),
        "stdema": (Qubx(ta.stdema, close, 20), []),
        "stochastic": (Qubx(ta.stochastic, ohlc, 14), ["d"]),
        "super_trend": (Qubx(ta.super_trend, ohlc, 22, 3.0), ["utl", "dtl"]),
        "swings": (Qubx(ta.swings, ohlc, ta.psar), ["tops", "bottoms", "middles", "deltas"]),
        "tema": (Qubx(ta.tema, close, 20), []),
        "vwma": (Qubx(ta.vwma, ohlc, 20), []),
        "wma": (Qubx(ta.wma, close, 20), []),
        "zscore": (Qubx(ta.zscore, close, 20), []),
    }
    # - running sums, whose values a bar's four updates leave a few ulps away from the whole bar's
    RUNNING_SUMS = ("adx", "bollinger_bands", "sma", "std", "stochastic", "vwma", "zscore")

    def symbol(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(5)
        minutes = np.arange(3000)
        # - missing minutes: one in the history, runs of three and two, and single ones
        keep = ~np.isin(minutes, [12, 150, 151, 152, 230, 301, 1200, 1201, 2222])
        times = minutes[keep] * self.M
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(times))))
        o = np.concatenate([[100.0], c[:-1]])
        h = np.maximum(o, c) * (1 + rng.uniform(0, 0.002, len(times)))
        lo = np.minimum(o, c) * (1 - rng.uniform(0, 0.002, len(times)))
        v = rng.uniform(0.1, 3.0, len(times))
        return times, np.stack([o, h, lo, c, v, v * rng.uniform(0, 1, len(times))], axis=1)

    @pytest.mark.parametrize("name", list(cases))
    def test_equal_to_qubx_fed_update_by_update(self, name: str) -> None:
        q, outputs = self.cases[name]
        names = [(None, 0), (None, 1), *((n, 0) for n in outputs)]
        off = tuple(int(o) for o in Bars.update_offsets(self.M, 5))
        fast = SeriesReplay("1Min", self.M, off, self.M - 1_000_000_000)
        slow = PerUpdate(fast)
        times, values = self.symbol()

        def make(series):
            ind = q.make(series)
            read = [(ind if n is None else getattr(ind, n), k) for n, k in names]
            return lambda: [x[k] if len(x) > k else np.nan for x, k in read]

        # - (joined, history_from, left): a join inside a minute, and a later span after a rejoin
        for joined, history_from, left in ((40 * self.M + 30_000_000_000, 0, 1500 * self.M), (1600 * self.M, 1580 * self.M, 3000 * self.M)):  # fmt: skip
            got = fast.qubx_span(times, values, joined, history_from, left, [(q, names)])
            want = slow.run(times, values, joined, history_from, left, make)
            assert got["time"].tolist() == [w[0] for w in want]
            g, w = got["values"], np.array([w[3] for w in want], dtype=np.float64)
            assert np.isfinite(w).any()
            if name in self.RUNNING_SUMS:
                assert np.array_equal(np.isnan(g), np.isnan(w))
                np.testing.assert_allclose(g, w, rtol=1e-8, atol=1e-8)
            else:
                assert np.array_equal(g, w, equal_nan=True)


class IndicatorSignals(PlannedSignals):
    """
    Qubx strategy trading on rsi(14) of the close and super_trend(22, 3).

    The strategy goes long where rsi is under 35 while super_trend is up, and short where rsi is over 65 while
    super_trend is down. Both indicators are made at the first decision, on the series the context holds.
    """

    _made: dict  # - rsi and super_trend per instrument, created at the instrument's first decision

    def on_start(self, ctx: IStrategyContext) -> None:
        self._made = {}

    def on_event(self, ctx: IStrategyContext, event):
        out = []
        for i in ctx.instruments:
            if i not in self._made:
                series = ctx.ohlc(i, "1Min")
                self._made[i] = (ta.rsi(series.close, 14), ta.super_trend(series, 22, 3.0))
            rsi, trend = self._made[i]
            r, t = rsi[0], trend[0]
            side = 1 if (r < 35 and t > 0) else -1 if (r > 65 and t < 0) else 0
            if side:
                out.append(i.signal(ctx.time(), side))
        return out


class TestQubxInARun:
    panel = Panel()  # - bars shared by the Jet and Qubx runs
    volatility = {"BTCUSDT": 90.0, "ETHUSDT": 7.0}  # - volatility per symbol (in price) for stops and takes

    def jet_strategy(self) -> Strategy:
        p = self.panel
        rsi, trend = Qubx(ta.rsi, close, 14), Qubx(ta.super_trend, ohlc, 22, 3.0)
        vol = Array(np.array([[self.volatility[s]] * len(p.grid) for s in p.symbols]), "volatility")
        return Strategy(
            target=Where((rsi < 35) & (trend > 0), 1, Where((rsi > 65) & (trend < 0), -1, 0))
            * FixedRisk(0.04, per_symbol=True),  # fmt: skip
            execution=Market(),
            risk=BySide(
                long=Stop(price=position.open_price - 3.0 * vol) + Take(price=position.open_price + 5.0 * vol),
                short=Stop(price=position.open_price + 2.0 * vol) + Take(price=position.open_price - 4.0 * vol),
            ),
            costs=Fees(maker=p.maker, taker=p.taker),
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(IndicatorSignals(volatility=self.volatility))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
