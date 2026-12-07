"""
Limit with a staggered target against Qubx: three books, one deciding each hour (the decision's hour, counted round
the books) with a planned leverage, sized on the equity three hours earlier, zeroed inside a flat band and capped; the
gap between the books' total and the position is traded with one limit order at the last price, the last decision's
order cancelled first. Decisions one second before a bar's end.
"""

import bisect

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer

from jet import Array, Fees, Limit, Stagger, Strategy, TimeExit


class PlannedBooks(IStrategy):
    """
    At each decision with a planned leverage for a symbol: the equity is recorded, the deciding book holds the leverage
    (on the equity `lag` earlier, restated on today's, zeroed within `flat_band`, capped at `max_leverage`) of its
    share of today's equity, and the gap to the books' total is sent as a limit at the last close.
    """

    plan: dict = {}
    books: int = 3
    lag: str = "3h"
    flat_band: float = 0.05
    max_leverage: float = 2.0

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("1Min -1s")

    def on_start(self, ctx: IStrategyContext) -> None:
        self._held = {i.symbol: [0.0] * self.books for i in ctx.instruments}
        self._times: list[int] = []
        self._equity: list[float] = []

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = int(ctx.time().astype("datetime64[ns]").astype(np.int64))
        book = (now // 3_600_000_000_000) % self.books
        for i in ctx.instruments:
            level = self.plan.get((now, i.symbol))
            if level is None:
                continue
            equity = ctx.get_total_capital()
            self._times.append(now)
            self._equity.append(equity)
            j = bisect.bisect_right(self._times, now - pd.Timedelta(self.lag).value) - 1
            leverage = level * self._equity[max(j, 0)] / equity
            if abs(leverage) <= self.flat_band:
                leverage = 0.0
            else:
                leverage = max(-self.max_leverage, min(self.max_leverage, leverage))
            price = ctx.ohlc(i, "1Min")[0].close
            self._held[i.symbol][book] = leverage * (equity / self.books) / price
            ctx.cancel_orders(i)
            diff = sum(self._held[i.symbol]) - ctx.get_position(i).quantity
            size = i.round_size_down(abs(diff))
            if size < i.min_size:
                continue
            ctx.trade(i, float(np.sign(diff)) * size, price=price)


class TestLimit:
    # - with bars at one price, an order can rest until the next decision, which cancels it
    panel = Panel(seed=11, flat=0.6)
    # - decision minutes of each hour (one second before the bar's end); leverages drawn per symbol, some left out
    minutes = (29, 58, 59)
    hours = range(2, 34)

    def decisions(self) -> dict[tuple[int, str], float]:
        """
        Decision time (ns) and symbol to the deciding book's leverage.
        """
        rng = np.random.default_rng(3)
        day = pd.Timestamp(self.panel.start)
        out = {}
        for h in self.hours:
            for m in self.minutes:
                t = int((day + pd.Timedelta(hours=h, minutes=m, seconds=59)).value)
                for s in self.panel.symbols:
                    if rng.random() < 0.8:
                        out[(t, s)] = float(rng.uniform(-2.5, 2.5))
        return out

    def jet_strategy(self) -> Strategy:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        leverage = np.full((len(p.symbols), len(grid)), np.nan)
        for (t, s), x in self.decisions().items():
            leverage[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        return Strategy(
            target=Stagger(
                books=3, leverage=Array(leverage, "leverage"), flat_within=0.05, of_lag="3h", max_leverage=2.0
            ),  # fmt: skip
            execution=Limit(),
            costs=Fees(maker=p.maker, taker=p.taker),
        )

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PlannedBooks(plan=self.decisions()))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 50
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_risk_blocks_named_in_the_error(self) -> None:
        with pytest.raises(NotImplementedError, match="Limit reads no risk blocks so far, not TimeExit"):
            self.panel.jet_result(self.jet_strategy().replace(risk=TimeExit("5d")))
