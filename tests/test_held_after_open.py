"""
A value taken after a bar's first update and held, x.at(schedule, after="open"), against Qubx.

  1. At each hour and half hour, the open of that minute's bar is taken after its first update and kept.
  2. At each quarter hour's last second, each symbol gets a target of 0.3 times the equity (Qubx's FixedLeverageSizer),
     long when the close is above the kept open, else short, traded at the market.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, at, costs, entry_by, exchanges, iff, market

U = exchanges.perps("BINANCE.UM")


class AboveTheHalfHourOpen(IStrategy):
    """
    The strategy above, as a Qubx strategy.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("14,29,44,59 * * * * 59")
        # - 6 seconds in: after the bar's first update (5 s after its open), before its second
        initializer.schedule("0,30 * * * * 6", self._take)

    def on_start(self, ctx: IStrategyContext) -> None:
        self._open: dict = {}

    def _take(self, ctx: IStrategyContext) -> None:
        for i in ctx.instruments:
            self._open[i] = ctx.ohlc(i, "1Min")[0].open

    def on_event(self, ctx: IStrategyContext, event) -> list:
        out = []
        for i in ctx.instruments:
            o = self._open.get(i)
            if o is not None and np.isfinite(o):
                out.append(i.signal(ctx, 0.3 if ctx.ohlc(i, "1Min")[0].close > o else -0.3))
        return out

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class TestHeldAfterOpen:
    panel = Panel(seed=47, hours=12)

    def jet_strategy(self) -> Chain:
        p = self.panel
        o = U.open.at("30min", after="open")
        side = iff(U.close > o, 0.3, iff(o.notna(), -0.3))
        return (
            U[list(p.symbols)]
            >> at("15min -1s")
            >> entry_by(market(side * FixedLeverage(1.0)))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(AboveTheHalfHourOpen())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
