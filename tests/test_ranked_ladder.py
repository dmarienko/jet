"""
A ladder with no adds, ranked entries and a take at a price of the market data, against Qubx.

At each decision (one second before a bar's end), in order:

  1. A planned exit sells the whole position at the market.
  2. A position held for `hold` is sold at the market. Else its take is cancelled and placed again at the close times
     `take_above`.
  3. First bids are placed for the free places only (max_positions less the positions open), on the planned symbols of
     the highest rank first. Each bid rests its planned distance under the close, sized `size` times the equity.
  4. First bids not placed again at this decision are cancelled.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from panel import Panel
from qubx.core.basics import DataType, Deal, Instrument, Order
from qubx.core.interfaces import IStrategy, IStrategyContext, IStrategyInitializer

from jet import Array, Chain, after, costs, entry_by, exchanges, exit_by, ladder, take, when
from jet.lengths import Length

U = exchanges.perps("BINANCE.UM")  # - the rows the tests read: Binance USD-M perpetuals
close = U.close


@dataclass
class Holding:
    """
    One symbol's state: its first bid, its position and its take.
    """

    on: bool = False  # - True while a position is open (first bid filled, not yet sold)
    started: int = 0  # - open time (ns) of the bar where the first bid filled
    entry_made: bool = False  # - True once a first bid has been placed
    first: Order | None = None  # - resting first bid (None if none)
    take: Order | None = None  # - resting take (None if none)


class PlannedRanked(IStrategy):
    """
    The strategy above, as a Qubx strategy, with the entries, their ranks and distances, and the exits planned per
    decision time and symbol.
    """

    plan: dict = {}  # - (decision time in ns, symbol) -> (distance of the first bid under the close, rank)
    exits: set = set()  # - (decision time in ns, symbol) where the position is sold
    size: float = 0.4  # - first bid size as a share of the equity at the decision
    take_above: float = 1.003  # - take price as a multiple of the decision's close
    hold: str = "45min"  # - time after the first fill when the position is sold
    max_positions: int = 2  # - most positions open at once
    _symbols: dict  # - state per instrument

    def on_init(self, initializer: IStrategyInitializer) -> None:
        initializer.set_base_subscription(DataType.OHLC["1Min"])
        initializer.set_event_schedule("1Min -1s")

    def on_start(self, ctx: IStrategyContext) -> None:
        self._symbols = {i: Holding() for i in ctx.instruments}

    def on_event(self, ctx: IStrategyContext, event) -> None:
        now = ctx.time().astype("datetime64[ns]").astype(np.int64).item()
        for i, x in self._symbols.items():
            if x.on and (now, i.symbol) in self.exits:
                ctx.cancel_orders(i)
                ctx.trade(i, -ctx.get_position(i).quantity)
        for i, x in self._symbols.items():
            if not x.on:
                continue
            if now - x.started >= pd.Timedelta(Length.of(self.hold).ns, "ns").value:
                ctx.cancel_orders(i)
                ctx.trade(i, -ctx.get_position(i).quantity)
                continue
            self._cancel(ctx, i, x.take)
            q = ctx.get_position(i).quantity
            if q >= i.min_size:
                x.take = ctx.trade(i, -q, price=ctx.ohlc(i, "1Min")[0].close * self.take_above)
        free = self.max_positions - self._opened()
        equity = ctx.get_total_capital()
        can = [i for i, x in self._symbols.items() if (now, i.symbol) in self.plan and not x.on and not self._others(ctx, i, x)]  # fmt: skip
        entered = set()
        for i in sorted(can, key=lambda i: -self.plan[(now, i.symbol)][1])[: max(free, 0)]:
            entered.add(i)
            below = self.plan[(now, i.symbol)][0]
            self._first_bid(ctx, i, self._symbols[i], ctx.ohlc(i, "1Min")[0].close * (1 - below), self.size * equity)
        for i, x in self._symbols.items():
            if x.first is None or i in entered or x.on:
                continue
            self._cancel(ctx, i, x.first)
            x.first = None

    def on_execution(self, ctx: IStrategyContext, instrument: Instrument, deal: Deal) -> None:
        x = self._symbols[instrument]
        if deal.amount > 0 and not x.on and x.entry_made:
            t = deal.time.astype("datetime64[ns]").astype(np.int64).item()
            x.on, x.started = True, t - t % 60_000_000_000
            if self._opened() >= self.max_positions:
                for o, y in self._symbols.items():
                    if not y.on:
                        self._cancel(ctx, o, y.first)
        elif deal.amount < 0 and x.on and abs(ctx.get_position(instrument).quantity) < instrument.min_size:
            ctx.cancel_orders(instrument)
            x.on = False
        if deal.amount > 0:
            self._cancel(ctx, instrument, x.take)

    def _first_bid(self, ctx: IStrategyContext, i: Instrument, x: Holding, price: float, notional: float) -> None:
        self._cancel(ctx, i, x.first)
        x.entry_made = True
        x.first = ctx.trade(i, notional / price, price=price)

    def _others(self, ctx: IStrategyContext, i: Instrument, x: Holding) -> bool:
        # - orders other than the first bid
        first = x.first.client_order_id if x.first is not None else None
        return any(o.client_order_id != first for o in ctx.get_orders(i).values())

    def _opened(self) -> int:
        return sum(x.on for x in self._symbols.values())

    @staticmethod
    def _cancel(ctx: IStrategyContext, i: Instrument, order: Order | None) -> None:
        if order is not None and any(o.client_order_id == order.client_order_id for o in ctx.get_orders(i).values()):
            ctx.cancel_order(client_order_id=order.client_order_id)


class TestRankedLadder:
    panel = Panel(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"), prices=(30_000.0, 2_000.0, 100.0), seed=11)

    def planned(self) -> tuple[dict, set]:
        """
        The entries (with a distance and a rank) and the exits, at random decisions after the run's start.
        """
        rng = np.random.default_rng(3)
        p = self.panel
        decided = p.grid + pd.Timedelta(59, "s")
        start = decided >= pd.Timestamp(p.run_from)
        plan, exits = {}, set()
        for s in p.symbols:
            for t in decided[start & (rng.random(len(decided)) < 0.08)]:
                plan[(int(t.value), s)] = (float(rng.uniform(0.0003, 0.002)), float(rng.random()))
            for t in decided[start & (rng.random(len(decided)) < 0.01)]:
                exits.add((int(t.value), s))
        return plan, exits

    def jet_strategy(self) -> Chain:
        p = self.panel
        plan, exits = self.planned()
        shape = (len(p.symbols), len(p.grid))
        entry, below, rank, sell = np.zeros(shape, dtype=bool), np.zeros(shape), np.full(shape, np.nan), np.zeros(shape, dtype=bool)  # fmt: skip
        grid = p.grid.values.astype(np.int64)
        for (t, s), (b, r) in plan.items():
            j, k = p.symbols.index(s), np.searchsorted(grid, t) - 1
            entry[j, k], below[j, k], rank[j, k] = True, b, r
        for t, s in exits:
            sell[p.symbols.index(s), np.searchsorted(grid, t) - 1] = True
        tactic = ladder(Array(entry, "entry"), size=0.4, first_below=Array(below, "below"), compound=True)
        return (
            entry_by(tactic, max_entries=2, rank_by=Array(rank, "rank"))
            >> exit_by(when(Array(sell, "sell")) | take(close * 1.003) | after("45min"))
            >> costs(U.fees(maker=p.maker, taker=p.taker))
        )

    def test_fills_equal_to_qubx(self) -> None:
        plan, exits = self.planned()
        qubx = self.panel.qubx(PlannedRanked(plan=plan, exits=exits))
        jet = self.panel.jet(self.jet_strategy())
        assert len(qubx) > 100
        pd.testing.assert_frame_equal(jet, qubx, check_exact=True)
