"""
Entries at set times just after a bar's open, against Qubx.

  1. At each of `hours`' first second (a cron), each planned symbol gets a target of its planned side times the equity
     (Qubx's FixedLeverageSizer), traded at the market. The decision comes before the bar's first update, so it trades
     at the quote of the bar before.
  2. At each bar's last second, a position held for `hold` is closed at the market. Positions outlive the next entry
     time, so a new side there trades the gap to its target.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, Deal, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Array, Chain, FixedLeverage, after, at, costs, entry_by, exit_by, market, exchanges
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals


class PlannedHours(IStrategy):
    """
    The strategy above, as a Qubx strategy, with the sides planned per entry time and symbol.
    """

    plan: dict = {}  # - (entry time in ns, symbol) -> side, as a multiple of the equity
    hours: tuple = ()  # - hours of the day whose first second is an entry time
    hold: str = "90min"  # - time after the opening bar when a position is closed
    _opened: dict  # - open time (ns) of the bar of the deal that opened each position or turned its side

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule(f"0 {','.join(map(str, self.hours))} * * * 1")
        initializer.schedule("* * * * * 59", self._exit)

    def on_start(self, ctx: IStrategyContext) -> None:
        self._opened = {}

    def on_event(self, ctx: IStrategyContext, event) -> list:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        return [i.signal(ctx, self.plan[(now, i.symbol)]) for i in ctx.instruments if (now, i.symbol) in self.plan]

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        # - a position opened, or turned to the other side, starts its age at its deal's bar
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


class TestAt:
    panel = Panel(seed=13)
    hours = tuple(range(24))

    def planned(self) -> dict:
        """
        A side (a multiple of the equity, +-0.2 or +-0.4) for about half the symbols at each entry time.
        """
        rng = np.random.default_rng(5)
        p = self.panel
        times = [t for t in p.grid + pd.Timedelta(1, "s") if t.minute == 0 and t.hour in self.hours]
        times = [t for t in times if t >= pd.Timestamp(p.run_from)]
        plan = {}
        for t in times:
            for s in p.symbols:
                if rng.random() < 0.6:
                    plan[(int(t.value), s)] = float(rng.choice([-0.4, -0.2, 0.2, 0.4]))
        return plan

    def jet_strategy(self) -> Chain:
        p = self.panel
        side = np.full((len(p.symbols), len(p.grid)), np.nan)  # - NaN: no signal
        grid = p.grid.values.astype(np.int64)
        for (t, s), x in self.planned().items():
            # - an open decision reads the bar before the one it falls in
            side[p.symbols.index(s), np.searchsorted(grid, t, side="right") - 2] = x
        return (
            at(*(f"{h:02d}:00:01" for h in self.hours))
            >> entry_by(market(Array(side, "side") * FixedLeverage(1.0)))
            >> exit_by(after("90min"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PlannedHours(plan=self.planned(), hours=self.hours))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 50
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
