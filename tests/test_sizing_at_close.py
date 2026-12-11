"""
FixedLeverage(price="close", capital="before_exits") against a Qubx strategy sizing itself that way: the target is
leverage x the equity read before the decision's orders / the bar's close, then rounded as Qubx's sizer and gatherer
round a target.

  1. DOGEUSDT enters at every half hour's last second, BTCUSDT at :59:59 only: 0.3 of the equity, long when the bar
     rose, else short; a symbol already held on that side keeps its quantity. DOGEUSDT at about 0.1 with a tick of
     1e-5: half a tick moves a size of about 30,000 by 1.5 units, so the close and the quote size differently.
  2. BTCUSDT's Exit holds at :29:59 of every hour, where only DOGEUSDT enters: the equity before BTCUSDT's close and
     after it differ by the close's fee and spread.
"""

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, Instrument
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer

from jet import Array, Chain, FixedLeverage, at, costs, entry_by, exchanges, exit_by, iff, market, when

U = exchanges.perps("BINANCE.UM")


def enters(t: pd.Timestamp, symbol: str) -> bool:
    return t.minute == 59 or (t.minute == 29 and symbol != "BTCUSDT")


def exits(t: pd.Timestamp, symbol: str) -> bool:
    return t.minute == 29 and symbol == "BTCUSDT"


class SizedAtClose(IStrategy):
    """
    The rules above, every order sent by the strategy: the equity read first, the closes, then each entry sized at the
    bar's close and rounded as Qubx's FixedLeverageSizer and SimplePositionGatherer round it.
    """

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("29,59 * * * * 59")

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = pd.Timestamp(ctx.time())
        capital = ctx.get_total_capital()
        held, side = {}, {}
        for i in ctx.instruments:
            q = ctx.positions[i].quantity
            bars = ctx.ohlc(i, "1Min")
            held[i] = 0 if abs(q) < i.min_size else int(np.sign(q))
            side[i] = 1 if bars[0].close > bars[1].close else -1
            if exits(now, i.symbol) and held[i] != 0 and not enters(now, i.symbol):
                ctx.trade(i, -q)
        for i in ctx.instruments:
            if enters(now, i.symbol) and held[i] != side[i]:
                close = ctx.ohlc(i, "1Min")[0].close
                size = 0.3 * side[i] * 1.0 * capital / (close * 1.0) / 1
                self.trade_to(ctx, i, i.round_size_down(size))

    @staticmethod
    def trade_to(ctx: IStrategyContext, i: Instrument, target: float) -> None:
        to_trade = i.round_size_down(target - ctx.positions[i].quantity)
        if to_trade != 0.0 and abs(to_trade) >= ctx.get_min_size(i, to_trade):
            ctx.trade(i, to_trade)


class TestSizingAtClose:
    panel = Panel(symbols=("BTCUSDT", "DOGEUSDT"), prices=(30_000.0, 0.1), seed=83, hours=12)

    def jet_strategy(self, **sizing: str) -> Chain:
        p = self.panel
        c = U.close
        flag = Array(np.array([[enters(t, s) for t in p.grid] for s in p.symbols]), "entry minutes")
        leave = Array(np.array([[exits(t, s) for t in p.grid] for s in p.symbols]), "exit minutes")
        return (
            U[list(p.symbols)]
            >> at("30min -1s")
            >> entry_by(market(iff(flag, iff(c > c.lag("1min"), 0.3, -0.3)) * FixedLeverage(1.0, hold_qty=True, **sizing)))  # fmt: skip
            >> exit_by(when(leave))
            >> costs(U.fees(maker=self.panel.maker, taker=self.panel.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(SizedAtClose())
        jet = self.panel.jet(self.jet_strategy(price="close", capital="before_exits"))
        assert len(qubx) > 20
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
