"""
Execution tactics: how a strategy's decisions become orders.

Each tactic takes plain numbers and is written once per engine. A tactic class holds everything Strategy and Simulator
need from it (Tactic), so adding a tactic means adding one class and its numba module.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from jet.engine import ladder, limit, market
from jet.engine.ladder import LadderRules, Ladders
from jet.engine.limit import Books, LimitRules
from jet.engine.market import MarketRules, Trackers
from jet.expressions import Binary, Const, Expr, PositionValue, close
from jet.lengths import Length
from jet.risk import Exit, Stop, Take, TimeExit
from jet.targets import FixedRisk, InverseVolatility, SizedTarget, Stagger


class Tactic:
    """
    An execution tactic as Strategy and Simulator read it.

      1. `check(strategy)` raises an error when the strategy lacks a slot the tactic reads, or fills one it does not.
      2. `expressions(strategy)` gives the expressions of the slots the tactic reads.
      3. `rules(sim, strategy)` builds the tactic's rules for the engine, from the strategy evaluated on a Simulator.
      4. `acts_on(rules)` gives the bars the tactic's decision can change something on (True: every bar).
      5. `module` is the tactic's numba module (jet.engine.ladder, ...) and `state(rules, n)` its empty state for n
         symbols.
    """

    module: Any = None  # - numba module with on_join, on_leave, on_fill, decide and the Tag of the tactic's orders

    def check(self, strategy: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} has no check")

    def expressions(self, strategy: Any) -> list[Expr]:
        raise NotImplementedError(f"{type(self).__name__} has no expressions")

    def rules(self, sim: Any, strategy: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} has no rules")

    def acts_on(self, rules: Any) -> np.ndarray | bool:
        return True

    def state(self, rules: Any, n: int) -> Any:
        raise NotImplementedError(f"{type(self).__name__} has no state")


@dataclass(frozen=True)
class Ladder(Tactic):
    """
    A resting first bid under the close, followed by adds below the first fill.

      1. On a bar where `entry` is true, a first bid rests `first_below` under the close for `first_lives`.
      2. Once the first bid fills, adds rest at `add_levels` from the first fill's price, each sized `add_sizes` times
         the first buy.
      3. A bid is placed only on a symbol with no position, while fewer than the position limit are open. Bids that
         could fill on the same bar fill in the symbols' order until the limit is reached. The rest are dropped.
      4. The first bid and the adds fill as maker when the bar's low reaches them. Several adds can fill on one bar.
      5. After a risk block closes part of the position, the adds still to come shrink by the same fraction.

    Used with the `entry` and `size` slots. Risk: one Take, TimeExit (with part=) and Exit.
    """

    first_below: float  # - distance of the first bid below the close, as a fraction of the close
    first_lives: Length = "1min"  # - how long the first bid rests, e.g. "1min"
    # - levels of the adds: each add's price as a fraction from the first fill's price, e.g. -0.0225 for a price 2.25 %
    # - under the first fill's price
    add_levels: tuple[float, ...] = ()
    add_sizes: tuple[float, ...] = ()  # - size of each add, as a multiple of the first buy's notional

    module = ladder

    def __post_init__(self) -> None:
        object.__setattr__(self, "first_lives", Length.of(self.first_lives))
        object.__setattr__(self, "add_levels", tuple(float(x) for x in self.add_levels))
        object.__setattr__(self, "add_sizes", tuple(float(x) for x in self.add_sizes))
        if len(self.add_levels) != len(self.add_sizes):
            raise ValueError(f"Ladder: {len(self.add_levels)} add levels but {len(self.add_sizes)} add sizes")

    def check(self, strategy: Any) -> None:
        if strategy.entry is None or strategy.size is None:
            raise ValueError("a Ladder needs the `entry` and `size` slots")
        if strategy.target is not None:
            raise ValueError("a Ladder reads `entry` and `size`. `target` is for the other tactics")

    def expressions(self, strategy: Any) -> list[Expr]:
        return [strategy.entry, strategy.size]

    def rules(self, sim: Any, strategy: Any) -> LadderRules:
        data, capital = sim.data, sim.settings.capital
        if self.first_lives.bars(data.bar_ns) != 1:
            raise NotImplementedError("Ladder(first_lives=...): a first bid living one bar is built so far")
        takes = [b for b in strategy.risk.blocks if isinstance(b, Take)]
        times = [b for b in strategy.risk.blocks if isinstance(b, TimeExit)]
        exits = [b for b in strategy.risk.blocks if isinstance(b, Exit)]
        if len(takes) + len(times) + len(exits) != len(strategy.risk.blocks):
            raise NotImplementedError("a Ladder reads Take, TimeExit and Exit so far")
        if len(takes) > 1 or any(b.part != 1.0 for b in takes + exits):
            raise NotImplementedError("one Take, and Take and Exit closing all of the position, are built so far")
        notional = self.times_capital(strategy.size, capital)
        return LadderRules(
            first_below=float(self.first_below),
            add_levels=np.array(self.add_levels, dtype=np.float64),
            add_sizes=np.array(self.add_sizes, dtype=np.float64),
            take_by_adds=self.take_by_adds(sim, takes[0]) if takes else np.zeros(0),
            **sim.exit_arrays(strategy.risk.sides()),
            max_positions=strategy.limits.n if strategy.limits else data.n_symbols,
            entry=sim.cached("entry", (strategy.entry,), lambda: sim.full(strategy.entry, np.bool_).T.copy()),
            notional=sim.cached("size", (strategy.size,), lambda: sim.full(notional, np.float64).T.copy()),
            universe=sim.universe_rows(strategy),
            bar_ns=data.bar_ns,
        )

    def state(self, rules: LadderRules, n: int) -> Ladders:
        return Ladders.empty(n, len(rules.add_levels), len(rules.time_after))

    @staticmethod
    def times_capital(size: Expr, capital: float) -> Expr:
        """
        Notional of the first bid: the capital times the leftmost number of `size`, then the rest.

        A Qubx strategy computes first_buy * capital * multiplier in that order, so the cash amounts are equal to the
        last bit.
        """
        if isinstance(size, Const):
            return Const(capital * size.value)
        if isinstance(size, Binary) and size.op == "*":
            return Binary("*", Ladder.times_capital(size.left, capital), size.right)
        return Binary("*", Const(capital), size)

    def take_by_adds(self, sim: Any, block: Take) -> np.ndarray:
        """
        Take prices written as position.avg_price times a number, one per number of adds filled.

        The last one also serves more adds.
        """
        n_adds = len(self.add_levels)
        prices = block.prices()
        if len(prices) > n_adds + 1:
            raise ValueError(f"Take has {len(prices)} prices, but a ladder with {n_adds} adds reads at most {n_adds + 1}")  # fmt: skip
        table = np.ones(n_adds + 1)
        for k in range(n_adds + 1):
            value, factor = self.position_times(sim, prices[min(k, len(prices) - 1)])
            if value.name != "avg_price":
                raise NotImplementedError(f"Take(price=position.{value.name} ...): position.avg_price is built so far")
            table[k] = factor
        return table

    @staticmethod
    def position_times(sim: Any, price: Expr) -> tuple[PositionValue, float]:
        """
        Splits a price written as a position value, or a position value times a number, into (the value, the number).
        """
        if isinstance(price, PositionValue):
            return price, 1.0
        if isinstance(price, Binary) and price.op == "*":
            for value, factor in ((price.left, price.right), (price.right, price.left)):
                if isinstance(value, PositionValue) and not any(isinstance(n, PositionValue) for n in factor.nodes()):
                    v = factor.evaluate(sim.data)
                    if np.ndim(v) != 0:
                        raise NotImplementedError(f"Take(price={price!r}): multipliers that vary by symbol or bar are not built yet")  # fmt: skip
                    return value, float(v)
        raise NotImplementedError(f"Take(price={price!r}): only a position value times a number is built yet")


@dataclass(frozen=True)
class Market(Tactic):
    """
    Trades the gap between the `target` and the position at the market, at each decision with a new target.

    Used with the `target` slot, a side sized by FixedRisk or InverseVolatility. Risk:

      1. Per side, at most one Stop and one Take, written in BySide as position.open_price -+ a number times one
         volatility expression. FixedRisk needs the Stop.
      2. TimeExit and Exit blocks, in BySide or outside it. Outside BySide, a block applies to both sides.
      3. Every block closes the whole position.
    """

    module = market

    def check(self, strategy: Any) -> None:
        if not isinstance(strategy.target, SizedTarget):
            raise ValueError("Market reads a sized `target`, e.g. side * FixedRisk(0.04)")

    def expressions(self, strategy: Any) -> list[Expr]:
        return [strategy.target.side]

    def rules(self, sim: Any, strategy: Any) -> MarketRules:
        data, target = sim.data, strategy.target
        mults = {"stop": np.zeros(2), "take": np.zeros(2)}
        vols = set()
        for block, sides in strategy.risk.sides():
            if block.part != 1.0:
                raise NotImplementedError(f"{block.label()}: part= with Market is not built (Qubx's stop and take orders keep the whole position's quantity after a partial close)")  # fmt: skip
            match block:
                case TimeExit() | Exit():
                    continue
                case Stop() | Take():
                    kind = "stop" if isinstance(block, Stop) else "take"
                    if sides == (1, 1):
                        raise NotImplementedError(f"Market reads {block.label()} inside BySide(long=..., short=...) so far: its price is below a long's entry and above a short's, or the reverse")  # fmt: skip
                    side = sides.index(1)
                    if mults[kind][side] != 0 or (kind == "take" and len(block.prices()) != 1):
                        raise NotImplementedError(f"Market reads one {block.label()} with one price per side so far")
                    price = block.price if kind == "stop" else block.prices()[0]
                    mults[kind][side], vol = self.open_price_offset(price, side, kind)
                    vols.add(vol)
                case _:
                    raise NotImplementedError(f"Market reads Stop, Take, TimeExit and Exit so far, not {block.label()}")
        sizer = target.sizer
        if isinstance(sizer, FixedRisk) and len(vols) != 1:
            raise NotImplementedError("FixedRisk sizes by the stop's distance: Market reads a Stop (and a Take) measured in one volatility expression")  # fmt: skip
        if len(vols) > 1:
            raise NotImplementedError("the stops and takes of Market must be measured in one volatility expression")
        vol = next(iter(vols), None)
        inverse = isinstance(sizer, InverseVolatility)
        none = np.zeros((0, 0))
        return MarketRules(
            signal=sim.cached("signal", (target.side,), lambda: sim.full(target.side, np.float64).T.copy()),
            vol=none if vol is None else sim.cached("vol", (vol,), lambda: sim.full(vol, np.float64).T.copy()),
            sizing=1 if inverse else 0,
            risk=sizer.target_risk if inverse else sizer.risk,
            divide=sizer.per_universe if inverse else sizer.per_symbol,
            volatility=sim.cached(
                "volatility", (sizer,), lambda: sim.full(sizer.volatility(data.timeframe), np.float64).T.copy()
            )
            if inverse
            else none,  # fmt: skip
            price=sim.cached("close", (close,), lambda: sim.full(close, np.float64).T.copy()) if inverse else none,
            stop_mult=mults["stop"],
            take_mult=mults["take"],
            **sim.exit_arrays(strategy.risk.sides()),
            universe=sim.universe_rows(strategy),
            bar_ns=data.bar_ns,
        )

    def acts_on(self, rules: MarketRules) -> np.ndarray | bool:
        # - bars with a signal, or every bar when a TimeExit or an Exit can act
        if len(rules.time_after) or rules.exit_when.shape[0]:
            return True
        return (rules.signal != 0).any(axis=1)

    def state(self, rules: MarketRules, n: int) -> Trackers:
        return Trackers.empty(n, len(rules.time_after))

    @staticmethod
    def open_price_offset(price: Expr, side: int, kind: str) -> tuple[float, Expr]:
        """
        Splits a price written as position.open_price - or + a number times an expression into (the number, the
        expression).

        For a long, a stop is below and a take above. For a short it is the reverse.
        """
        below = (side == 0) == (kind == "stop")
        if isinstance(price, Binary) and price.op == ("-" if below else "+"):
            value, offset = price.left, price.right
            if isinstance(value, PositionValue) and value.name == "open_price" and isinstance(offset, Binary) and offset.op == "*":  # fmt: skip
                for number, vol in ((offset.left, offset.right), (offset.right, offset.left)):
                    if isinstance(number, Const):
                        return float(number.value), vol
        raise NotImplementedError(f"{kind}(price={price!r}): position.open_price {'-' if below else '+'} n * volatility is built so far")  # fmt: skip


@dataclass(frozen=True)
class Limit(Tactic):
    """
    Trades the gap between the `target` and the position with one limit order at each decision.

    What is left of the previous order is cancelled first. Used with the `target` slot, a Stagger. The deciding book is
    the decision's hour, counted round the books. Risk blocks are not read yet.
    """

    price: str = "close"  # - "close" for an order at the symbol's last close

    module = limit

    def __post_init__(self) -> None:
        if self.price != "close":
            raise NotImplementedError("Limit(price=...): the last close is built so far")

    def check(self, strategy: Any) -> None:
        if not isinstance(strategy.target, Stagger):
            raise NotImplementedError("Limit reads a Stagger target so far")

    def expressions(self, strategy: Any) -> list[Expr]:
        return [strategy.target.leverage]

    def rules(self, sim: Any, strategy: Any) -> LimitRules:
        data, target = sim.data, strategy.target
        if strategy.risk.blocks:
            raise NotImplementedError(f"Limit reads no risk blocks so far, not {', '.join(b.label() for b in strategy.risk.blocks)}")  # fmt: skip
        decided_at = data.grid + sim.decide_at()
        return LimitRules(
            leverage=sim.cached("leverage", (target.leverage,), lambda: sim.full(target.leverage, np.float64).T.copy()),
            book=((decided_at // (3600 * 1_000_000_000)) % target.books).astype(np.int64),
            books=target.books,
            lag=target.of_lag.ns,
            flat_band=target.flat_within,
            max_leverage=target.max_leverage,
            universe=sim.universe_rows(strategy),
        )

    def acts_on(self, rules: LimitRules) -> np.ndarray | bool:
        # - bars with a leverage
        return np.isfinite(rules.leverage).any(axis=1)

    def state(self, rules: LimitRules, n: int) -> Books:
        return Books.empty(n, rules.books, int(np.isfinite(rules.leverage).sum()))
