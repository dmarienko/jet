"""
Funding paid between a bar's updates, against Qubx: each payment is charged at the quote standing at its time.

  1. Funding is paid every hour, 30 s into the minute on even hours (after the bar's second update) and 40 s into it
     on odd hours (after its third update).
  2. At the first decision each symbol goes long 0.5 times the equity (Qubx's FixedLeverageSizer) and holds it.

Qubx charges each payment at the position's last update price (qubx.core.account_manager.manager
process_market_funding), which is that bar's second or third update here, not the bar before's close.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Array, Chain, FixedLeverage, costs, entry_by, exchanges, funding, iff, market

U = exchanges.perps("BINANCE.UM")


@dataclass
class MidBarFunding(Panel):
    """
    Panel's payments moved 30 s (even hours) or 40 s (odd hours) into their minute.
    """

    def funding(self) -> dict[str, pd.DataFrame]:
        out = {}
        for s, f in super().funding().items():
            into = np.where(f.index.hour % 2 == 0, 30, 40)
            out[s] = f.set_axis(f.index + pd.to_timedelta(into, unit="s"))
        return out


class LongAndHold(IStrategy):
    """
    The strategy above, as a Qubx strategy: a long where the symbol is flat.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("* * * * * 59")

    def on_event(self, ctx: IStrategyContext, event) -> list:
        return [i.signal(ctx, 0.5) for i in ctx.instruments if ctx.positions[i].quantity == 0.0]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class TestFundingBetweenUpdates:
    panel = MidBarFunding(seed=73, hours=8, funding_hours=1)

    def jet_strategy(self) -> Chain:
        p = self.panel
        every = Array(np.ones(len(p.grid), dtype=bool), "every bar")
        return (
            U[list(p.symbols)]
            >> entry_by(market(iff(every, 0.5) * FixedLeverage(1.0, hold_qty=True)))
            >> costs(U.fees(maker=p.maker, taker=p.taker) + funding())
        )

    def test_funding_equal_to_qubx(self) -> None:
        q = self.panel.qubx_result(LongAndHold())
        j = self.panel.jet_result(self.jet_strategy())
        cols = [c for c in q.portfolio_log.columns if c.endswith("_Funding")]
        assert len(cols) == 2 and (q.portfolio_log[cols].iloc[-1] != 0).all()
        pd.testing.assert_frame_equal(j.to_qubx().portfolio_log[cols], q.portfolio_log[cols], check_dtype=False, check_freq=False)  # fmt: skip

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(LongAndHold())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) == 2
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
