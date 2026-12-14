"""
Positions valued at each of a bar's four updates, at Qubx's times, against Qubx's 5-minute portfolio log.

Daily bars of one symbol: Qubx makes a daily bar's updates at 00:05:00.1 (the open), 11:00 and 13:00 (the low and the
high in the bar's order) and 23:54:59.9 (the close), qubx.backtester.simulated_data with a 5-minute indent. The
symbol goes long 0.5 times the equity at the first decision and holds it.

Qubx writes a log row after the first event in each 5-minute interval, labelled with the interval's start
(qubx.core.loggers _BaseIntervalDumper.store, called after each event); jet's sample at a time holds the state just
before it. With one symbol and one event per interval, Qubx's row at t is jet's row at t + 5 minutes.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer, PositionsTracker
from qubx.trackers.sizers import FixedLeverageSizer

from jet import Array, Chain, FixedLeverage, costs, entry_by, exchanges, iff, market

U = exchanges.perps("BINANCE.UM")


class LongAndHold(IStrategy):
    """
    A long of 0.5 times the equity where the symbol is flat, at each daily bar's last second.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1d"])
        initializer.set_event_schedule("1d -1s")

    def on_event(self, ctx: IStrategyContext, event) -> list:
        return [i.signal(ctx, 0.5) for i in ctx.instruments if ctx.positions[i].quantity == 0.0]

    def tracker(self, ctx: IStrategyContext) -> PositionsTracker:
        return PositionsTracker(FixedLeverageSizer(1.0, split_by_symbols=False))


class TestMarksBetweenUpdates:
    panel = Panel(symbols=("BTCUSDT",), prices=(30_000.0,), bar="1d", hours=24 * 14, run_from="2024-03-03", step=0.03, seed=79)  # fmt: skip

    def jet_strategy(self) -> Chain:
        p = self.panel
        every = Array(np.ones(len(p.grid), dtype=bool), "every bar")
        return (
            U[list(p.symbols)]
            >> entry_by(market(iff(every, 0.5) * FixedLeverage(1.0, hold_qty=True)))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_portfolio_log_equal_to_qubx(self) -> None:
        q = self.panel.qubx_result(LongAndHold())
        j = self.panel.jet_result(self.jet_strategy()).to_qubx(freq="5Min")  # - Qubx simulate's log; on daily bars the default is one row per bar
        cols = [c for c in q.portfolio_log.columns if c.rsplit("_", 1)[-1] in ("PnL", "Value")]
        qlog = q.portfolio_log[cols]
        # - the open, the low, the high and the close of each day are all in Qubx's log
        assert qlog.index.strftime("%H:%M").isin(["00:05", "11:00", "13:00", "23:50"]).sum() >= 4 * 10
        jlog = j.portfolio_log[cols].reindex(qlog.index + pd.Timedelta(5, "min")).set_axis(qlog.index)
        pd.testing.assert_frame_equal(jlog, qlog, check_dtype=False, check_freq=False)
        assert j.performance()["mdd_usd"] == q.performance()["mdd_usd"]
