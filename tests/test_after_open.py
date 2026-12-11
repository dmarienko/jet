"""
Entries decided just after a bar's first update (at(..., after="open")), against Qubx.

  1. At second 6 of each entry minute (a cron), after the bar's first update at second 5 and before its second at
     second 24, each symbol gets a target of +0.4 times the equity where the bar's open is above the close two bars
     before, else -0.4 (Qubx's FixedLeverageSizer), traded at the market.
  2. At each bar's last second, a position held for `hold` is closed at the market.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, Deal, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Chain, FixedLeverage, after, at, costs, entry_by, exchanges, exit_by, iff, market
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals

MINUTES = (7, 23, 41)  # - minutes of each hour with an entry decision


class OpenAgainstClose(IStrategy):
    """
    The strategy above, as a Qubx strategy.
    """

    hold: str = "20min"  # - time after the opening bar when a position is closed
    _opened: dict  # - open time (ns) of the bar of the deal that opened each position or turned its side

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule(f"{','.join(map(str, MINUTES))} * * * * 6")
        initializer.schedule("* * * * * 59", self._exit)

    def on_start(self, ctx: IStrategyContext) -> None:
        self._opened = {}

    def on_event(self, ctx: IStrategyContext, event) -> list:
        out = []
        for i in ctx.instruments:
            bars = ctx.ohlc(i, "1Min")
            # - the bar after its first update holds its open as its close
            out.append(i.signal(ctx, 0.4 if bars[0].close > bars[2].close else -0.4))
        return out

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        q = ctx.get_position(instrument).quantity
        before = q - deal.amount
        if q == 0:
            self._opened.pop(instrument, None)
        elif before == 0 or np.sign(before) != np.sign(q):
            t = deal.time.astype("datetime64[ns]").astype(np.int64).item()
            self._opened[instrument] = t - t % 60_000_000_000

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))

    def _exit(self, ctx: IStrategyContext) -> None:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        due = [i for i, t in self._opened.items() if now - t >= pd.Timedelta(Length.of(self.hold).ns, "ns").value]
        if due:
            ctx.emit_signal([i.signal(ctx, 0.0) for i in due])


class TestAfterOpen:
    panel = Panel(seed=17, hours=12)

    def jet_strategy(self) -> Chain:
        U = exchanges.perps("BINANCE.UM")
        c = U.close
        side = iff(c > c.lag("2m"), 0.4, -0.4)  # - the made-up bars open at the close before, so lag 1 would be a tie
        return (
            at(*(f"{m} * * * * 6" for m in MINUTES), after="open")
            >> entry_by(market(side * FixedLeverage(1.0)))
            >> exit_by(after("20min"))
            >> costs(U.fees(maker=self.panel.maker, taker=self.panel.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(OpenAgainstClose())
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 50
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
