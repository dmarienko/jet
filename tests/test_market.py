"""
Market against Qubx: signals at set minutes, sized by fixed risk, with a stop and a take per side resting at the venue
(Qubx's FixedRiskSizer and AtrRiskTracker per side, controlled on the broker side). The volatility the stops are
measured in is a fixed number per coin.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer
from qubx.trackers.composite import CompositeTrackerPerSide
from qubx.trackers.riskctrl import AtrRiskTracker
from qubx.trackers.sizers import FixedRiskSizer

from jet import Array, BySide, Fees, FixedRisk, Market, Stop, Strategy, Take, position


class FixedVolatility(AtrRiskTracker):
    """
    AtrRiskTracker with a fixed volatility per symbol in place of the ATR.
    """

    def __init__(self, volatility: dict[str, float], **kwargs) -> None:
        self.volatility = volatility
        super().__init__(atr_timeframe="1Min", atr_period=1, **kwargs)

    def _get_volatility(self, ctx: IStrategyContext, instrument: Instrument) -> list[float]:
        v = self.volatility[instrument.symbol]
        return [v, v]


class PlannedSignals(IStrategy):
    """
    Emits the planned signal of each coin at each decision time (a bar's last second), 1m bars.
    """

    plan: dict = {}
    volatility: dict = {}
    risk_pct: float = 4.0
    stops: tuple = (3.0, 2.0)
    takes: tuple = (5.0, 4.0)

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("1Min -1s")

    def on_event(self, ctx: IStrategyContext, event):
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        return [i.signal(ctx.time(), s) for i in ctx.instruments if (s := self.plan.get((now, i.symbol)))]

    def tracker(self, ctx: IStrategyContext):
        sizer = FixedRiskSizer(self.risk_pct, divide_by_symbols=True)
        side = lambda x, purpose: FixedVolatility(  # noqa: E731
            self.volatility, take_target=self.takes[x], stop_risk=self.stops[x], sizer=sizer, purpose=purpose
        )
        return CompositeTrackerPerSide(long_trackers=[side(0, "-LONG")], short_trackers=[side(1, "-SHORT")])


class TestMarket:
    panel = Panel()
    volatility = {"BTCUSDT": 90.0, "ETHUSDT": 7.0}
    # - (hour, minute, symbol, side): longs and shorts, a reversal, a repeated side
    plan = (
        (2, 10, "BTCUSDT", 1), (2, 10, "ETHUSDT", -1), (4, 0, "BTCUSDT", -1), (5, 30, "ETHUSDT", -1),
        (7, 0, "ETHUSDT", 1), (9, 45, "BTCUSDT", 1), (12, 0, "BTCUSDT", 1), (12, 0, "ETHUSDT", -1),
        (16, 20, "ETHUSDT", 1), (20, 0, "BTCUSDT", -1), (25, 0, "ETHUSDT", -1), (28, 0, "BTCUSDT", 1),
    )  # fmt: skip

    def decisions(self) -> dict[tuple[int, str], int]:
        """
        Decision time (the last second of the bar, ns) and symbol to side.
        """
        day = pd.Timestamp(self.panel.start)
        return {(int((day + pd.Timedelta(hours=h, minutes=m, seconds=59)).value), s): x for h, m, s, x in self.plan}

    def jet_strategy(self) -> Strategy:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        signal = np.zeros((len(p.symbols), len(grid)))
        for (t, s), x in self.decisions().items():
            # - the decision in a bar's last second is the bar's
            signal[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        vol = Array(np.array([[self.volatility[s]] * len(grid) for s in p.symbols]), "volatility")
        return Strategy(
            target=Array(signal, "signal") * FixedRisk(0.04, per_symbol=True),
            execution=Market(),
            risk=BySide(
                long=Stop(price=position.open_price - 3.0 * vol) + Take(price=position.open_price + 5.0 * vol),
                short=Stop(price=position.open_price + 2.0 * vol) + Take(price=position.open_price - 4.0 * vol),
            ),
            costs=Fees(maker=p.maker, taker=p.taker),
        )

    def test_as_qubx_result_equal_to_qubx(self) -> None:
        q = self.panel.qubx_result(PlannedSignals(plan=self.decisions(), volatility=self.volatility))
        j = self.panel.jet_result(self.jet_strategy()).to_qubx()
        cols = [c for c in q.portfolio_log.columns if c.rsplit("_", 1)[-1] in ("PnL", "Pos", "Price", "Commissions", "Funding")]  # fmt: skip
        pd.testing.assert_frame_equal(j.portfolio_log[cols], q.portfolio_log[cols], check_dtype=False, check_freq=False)
        for k in ("gain", "sharpe", "mdd_usd", "fees", "execs"):
            assert j.performance()[k] == q.performance()[k], k

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PlannedSignals(plan=self.decisions(), volatility=self.volatility))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
