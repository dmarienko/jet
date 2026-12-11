"""
An Exit and a new entry of one symbol at one decision, against Qubx: one order to the entry's target.

  1. At each half hour's last second an Exit's condition holds, closing the position at the market.
  2. At hh:29:59, and at hh:59:59 of even hours, each symbol also gets a target of 0.3 times the equity (Qubx's
     FixedLeverageSizer), long when its bar rose, else short. A Qubx strategy setting one target per symbol sends that
     target alone; the Exit closes only where no entry comes.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Array, Chain, FixedLeverage, at, costs, entry_by, exchanges, exit_by, iff, market, when

U = exchanges.perps("BINANCE.UM")


def enters(t: pd.Timestamp) -> bool:
    return t.minute == 29 or (t.minute == 59 and t.hour % 2 == 0)


class OneTargetPerSymbol(IStrategy):
    """
    The strategy above, as a Qubx strategy: the entry's target where there is one, else 0.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("29,59 * * * * 59")

    def on_event(self, ctx: IStrategyContext, event) -> list:
        now = pd.Timestamp(ctx.time())
        out = []
        for i in ctx.instruments:
            bars = ctx.ohlc(i, "1Min")
            target = (0.3 if bars[0].close > bars[1].close else -0.3) if enters(now) else 0.0
            out.append(i.signal(ctx, target))
        return out

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class TestExitAndEntry:
    panel = Panel(seed=53, hours=12)

    def jet_strategy(self) -> Chain:
        p = self.panel
        c = U.close
        flag = Array(np.array([enters(t) for t in p.grid]), "entry minutes")
        half = Array(np.array([t.minute in (29, 59) for t in p.grid]), "half hours")
        return (
            U[list(p.symbols)]
            >> at("30min -1s")
            >> entry_by(market(iff(flag, iff(c > c.lag("1min"), 0.3, -0.3)) * FixedLeverage(1.0)))
            >> exit_by(when(half))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(OneTargetPerSymbol())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
