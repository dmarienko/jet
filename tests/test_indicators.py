"""
Qubx's indicators through jet's `ta`, e.g. `ta.rsi(close, 14)`.

  1. Each indicator equals the same indicator made by a Qubx strategy at its first decision and fed the series update
     by update (jet.indicators.SeriesReplay.qubx_span against PerUpdate).
  2. A strategy trading on indicators gives the same fills as a Qubx run of the strategy.
  3. Indicators with a numba plugin (jet.indicators.plugins) equal Qubx's own code at every decision.
"""

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.interfaces import IStrategyContext
from qubx.ta import indicators as qubx_ta
from test_market import PlannedSignals
from test_replay import PerUpdate

from jet import (
    Array,
    Chain,
    FixedRisk,
    SimulationSettings,
    Simulator,
    iff,
    by_side,
    costs,
    entry_by,
    exchanges,
    exit_by,
    market,
    position,
    stop,
    ta,
    take,
)
from jet.engine.exchange import Bars
from jet.indicators import SeriesReplay

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals
close, high, low, ohlc = U.close, U.high, U.low, U.ohlc()


class TestQubxOnWholeBars:
    M = 60_000_000_000  # - one minute in ns
    # - indicator: (expression, outputs besides the main one)
    cases = {
        "adx": (ta.adx(ohlc, 14), ["dim", "dip"]),
        "atr": (ta.atr(ohlc, 14), []),
        "bollinger_bands": (ta.bollinger_bands(close, 20), ["upper", "lower"]),
        "cusum_filter": (ta.cusum_filter(close, ta.std(close, 20)), []),
        "dema": (ta.dema(close, 20), []),
        "ema": (ta.ema(close, 20), []),
        "fdi": (ta.fdi(close, 30), []),
        "highest": (ta.highest(high, 20), []),
        "hma": (ta.hma(close, 20), []),
        "kama": (ta.kama(close, 20), []),
        "lowest": (ta.lowest(low, 20), []),
        "macd": (ta.macd(close), []),
        "mcginley": (ta.mcginley(close, 20), []),
        "pct_change": (ta.pct_change(close, 5), []),
        "pewma": (ta.pewma(close, 0.9, 0.2), ["std"]),
        "pewma_outliers_detector": (
            ta.pewma_outliers_detector(close, 0.9, 0.2),
            ["upper", "lower", "std", "outliers"],
        ),  # fmt: skip
        "pewma_robust": (ta.pewma_robust(close, 0.9, 0.2, dist="student_t"), ["upper", "lower", "std", "outliers"]),
        "pivots": (ta.pivots(ohlc, 5, 5), ["tops", "bottoms", "tops_detection_lag", "bottoms_detection_lag"]),
        "psar": (ta.psar(ohlc), ["upper", "lower"]),
        "rma": (ta.rma(close, 20), []),
        "rsi": (ta.rsi(close, 14), []),
        "sma": (ta.sma(close, 20), []),
        "smooth": (ta.smooth(close, "kama", 20), []),
        "std": (ta.std(close, 20), []),
        "stdema": (ta.stdema(close, 20), []),
        "stochastic": (ta.stochastic(ohlc, 14), ["d"]),
        "super_trend": (ta.super_trend(ohlc, 22, 3.0), ["utl", "dtl"]),
        "swings": (ta.swings(ohlc, qubx_ta.psar), ["tops", "bottoms", "middles", "deltas"]),
        "tema": (ta.tema(close, 20), []),
        "vwma": (ta.vwma(ohlc, 20), []),
        "wma": (ta.wma(close, 20), []),
        "zscore": (ta.zscore(close, 20), []),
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
        fast = SeriesReplay("1Min", self.M, self.M - 1_000_000_000)
        slow = PerUpdate(fast, off)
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
                self._made[i] = (qubx_ta.rsi(series.close, 14), qubx_ta.super_trend(series, 22, 3.0))
            rsi, trend = self._made[i]
            r, t = rsi[0], trend[0]
            side = 1 if (r < 35 and t > 0) else -1 if (r > 65 and t < 0) else 0
            if side:
                out.append(i.signal(ctx.time(), side))
        return out


class TestQubxInARun:
    panel = Panel()  # - bars shared by the Jet and Qubx runs
    volatility = {"BTCUSDT": 90.0, "ETHUSDT": 7.0}  # - volatility per symbol (in price) for stops and takes

    def jet_strategy(self) -> Chain:
        p = self.panel
        rsi, trend = ta.rsi(close, 14), ta.super_trend(ohlc, 22, 3.0)
        vol = Array(np.array([[self.volatility[s]] * len(p.grid) for s in p.symbols]), "volatility")
        side = iff((rsi < 35) & (trend > 0), 1, iff((rsi > 65) & (trend < 0), -1))  # - NaN elsewhere: no signal
        return (
            entry_by(market(side * FixedRisk(0.04, per_symbol=True)))
            >> exit_by(by_side(
                long=stop(position.open_price - 3.0 * vol) | take(position.open_price + 5.0 * vol),
                short=stop(position.open_price + 2.0 * vol) | take(position.open_price - 4.0 * vol),
            ))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )  # fmt: skip

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(IndicatorSignals(volatility=self.volatility))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)


class TestNumbaCopies:
    """
    Indicators with a numba plugin (jet.indicators.plugins) run it, also when read values back. At every decision of
    a run they give what Qubx's own code gives (Evaluation._replay_qubx). Arguments no plugin is written for run Qubx's
    code.
    """

    panel = Panel()  # - bars the run is evaluated on

    @pytest.mark.parametrize(
        "indicator, back",
        [
            (ta.ema(close, 20), 0),
            (ta.sma(close, 20), 1),
            (ta.highest(high, period=30), 0),
            (ta.lowest(low, 30), 1),
            (ta.rsi(close, 3), 0),
            (ta.rsi(close, 14, "sma"), 1),
            (ta.rsi(close), 0),
            (ta.atr(ohlc, 14), 0),
            (ta.atr(ohlc, 60, "sma", percentage=True), 1),
            (ta.atr(ohlc, 10, smoother="ema"), 2),
        ],
    )
    def test_equal_to_qubx_code(self, indicator, back) -> None:
        read = indicator if back == 0 else indicator[back]
        assert read.numba is not None
        p = self.panel
        vol = Array(np.full((len(p.symbols), len(p.grid)), 50.0), "volatility")
        strategy = entry_by(market(iff(read > 0, 1, 0) * FixedRisk(0.01))) >> exit_by(
            by_side(long=stop(position.open_price - 3.0 * vol))
        )
        sim = Simulator(p.market_data(), SimulationSettings(start=p.run_from, capital=p.capital, instruments=p.symbols))
        sim.inputs(strategy)
        ev = sim._ev
        ev._replay_qubx_group([(indicator, [(None, back)])])
        got, want = ev.value(read), ev._qubx[indicator.key][(None, back)]
        assert np.isfinite(want).sum() > 1000
        assert np.array_equal(got, want, equal_nan=True)

    @pytest.mark.parametrize("indicator", [ta.rsi(close, 14, "kama"), ta.atr(ohlc, 14, percentage=1), ta.ema(high, 1.5), ta.ema(close, 20, init_mean=False), ta.ema(ta.rsi(close, 14), 9)])  # fmt: skip
    def test_other_arguments_run_qubx_code(self, indicator) -> None:
        assert indicator.numba is None and indicator[1].numba is None


class TestEarlierValueAsSource:
    """
    An indicator reads another one's series, not one of its earlier values. Written with an earlier value, it raises
    at once.
    """

    @pytest.mark.parametrize(
        "write", [lambda: ta.ema(ta.rsi(close, 14)[1], 9), lambda: ta.cusum_filter(close, ta.std(close, 20)[2])]
    )
    def test_raises_when_written(self, write) -> None:
        with pytest.raises(TypeError, match="not one of its earlier values"):
            write()
