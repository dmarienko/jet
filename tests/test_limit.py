"""
Limit with a staggered target against Qubx.

Three books share the target, and one book decides each hour (the decision's hour, cycling through the books). At
each decision with a planned leverage:

  1. The leverage is sized on the equity three hours earlier.
  2. A leverage inside the flat band is set to 0, and a larger one is capped.
  3. The last decision's order is cancelled.
  4. The gap between the books' total and the position is traded with one limit order at the last price.

Decisions are one second before a bar's end.
"""

import bisect

import numpy as np
import pandas as pd
import pytest
from panel import Panel
from qubx.core.basics import DataType
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer

from jet import Array, Chain, Stagger, after, costs, entry_by, exit_by, limit, exchanges
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals


class PlannedBooks(IStrategy):
    """
    Qubx strategy holding a leverage target in books.

    At each decision with a planned leverage for a symbol:

      1. The equity is recorded.
      2. The deciding book is chosen by the hour, cycling through the books.
      3. The leverage is rescaled from the equity `lag` earlier to today's equity.
      4. The leverage is set to 0 below `flat_band` and capped at `max_leverage`.
      5. The deciding book holds the leverage on its share of the equity.
      6. The gap between the books' total and the position is sent as a limit order at the last close.
    """

    plan: dict = {}  # - planned leverage by decision time (ns) and symbol
    books: int = 3  # - number of books the position is split into
    lag: str = "3h"  # - how far back the equity used to rescale a leverage is taken
    flat_band: float = 0.05  # - threshold below which a leverage is set to 0
    max_leverage: float = 2.0  # - cap on each book's leverage, long or short
    _held: dict  # - each book's position, by symbol
    _times: list[int]  # - times (ns) when the equity was recorded
    _equity: list[float]  # - equity recorded at each time in `_times`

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
            j = bisect.bisect_right(self._times, now - pd.Timedelta(Length.of(self.lag).ns, "ns").value) - 1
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
    # - bars shared by both runs. 60% of bars stay flat, so a limit order can rest until the next decision cancels
    # - the order.
    panel = Panel(seed=11, flat=0.6)
    # - decision minutes of each hour, one second before the bar's end. Leverages are drawn per symbol, some left out.
    minutes = (29, 58, 59)
    hours = range(2, 34)  # - hours of the plan, from the start of the panel

    def decisions(self) -> dict[tuple[int, str], float]:
        """
        Leverage of the deciding book per decision time (ns) and symbol.
        """
        rng = np.random.default_rng(3)
        day = pd.Timestamp(self.panel.start)
        out = {}
        for h in self.hours:
            for m in self.minutes:
                t = int((day + pd.Timedelta(3600 * h + 60 * m + 59, "s")).value)
                for s in self.panel.symbols:
                    if rng.random() < 0.8:
                        out[(t, s)] = float(rng.uniform(-2.5, 2.5))
        return out

    def jet_strategy(self) -> Chain:
        p = self.panel
        grid = p.grid.values.astype(np.int64)
        leverage = np.full((len(p.symbols), len(grid)), np.nan)
        for (t, s), x in self.decisions().items():
            leverage[p.symbols.index(s), np.searchsorted(grid, t) - 1] = x
        return entry_by(
            limit(
                Stagger(books=3, leverage=Array(leverage, "leverage"), flat_within=0.05, of_lag="3h", max_leverage=2.0)
            )
        ) >> costs(U.fees(maker=p.maker, taker=p.taker))

    def test_fills_equal_to_qubx(self) -> None:
        qubx = self.panel.qubx(PlannedBooks(plan=self.decisions()))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 50
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)

    def test_risk_blocks_named_in_the_error(self) -> None:
        with pytest.raises(NotImplementedError, match="limit reads no exits so far, not after"):
            self.panel.jet_result(entry_by(self.jet_strategy().limit) >> exit_by(after("5d")))
