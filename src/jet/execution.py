"""
Execution tactics: how a strategy's decisions become orders. A chain's `entry_by(...)` holds one.

Each tactic holds its own signal and sizing, and is written once per engine. A tactic class holds everything Slots and
Simulator need from it (Tactic), so adding a tactic means adding one class and its numba module.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from jet.engine import ladder, limit, market, pairs, stops
from jet.engine.ladder import LadderRules, Ladders
from jet.engine.limit import Books, LimitRules
from jet.engine.market import MarketRules, Trackers
from jet.engine.pairs import PairsRules, PairsState
from jet.engine.stops import StopsRules, StopsState
from jet.engine.target import TargetRules, TargetState
from jet.expressions import Binary, Const, Expr, PositionValue
from jet.risk import Exit, Stop, Take, TimeExit
from jet.runvalues import TargetCode
from jet.lengths import Length
from jet.targets import FixedLeverage, FixedRisk, InverseVolatility, SizedTarget, Stagger

if TYPE_CHECKING:
    from jet.simulation import Simulator
    from jet.slots import Slots


class Tactic(ABC):
    """
    An execution tactic as Slots and Simulator read it, held by a chain's `entry_by(...)`.

      1. `called`: the name a chain writes it with, e.g. "ladder".
      2. `expressions()` gives the expressions the tactic reads before a position exists: its signal and its sizing.
      3. `rules(sim, strategy)` builds the tactic's rules for the engine, from the strategy evaluated on a Simulator.
      4. `acts_on(rules)` gives the bars the tactic's decision can change something on (True: every bar).
      5. `module` is the tactic's numba module (jet.engine.ladder, ...) and `state(rules, n)` its empty state for n
         symbols.
      6. `hedges`: whether the tactic trades a chain's hedge(...).
    """

    module: ModuleType  # - numba module with on_join, on_leave, on_fill, decide and the Tag of the tactic's orders
    called: ClassVar[str]
    hedges: ClassVar[bool] = False

    @abstractmethod
    def expressions(self) -> list[Expr]: ...

    @abstractmethod
    def rules(self, sim: "Simulator", strategy: "Slots") -> Any: ...

    def acts_on(self, rules: Any) -> np.ndarray | bool:
        return True

    @abstractmethod
    def state(self, rules: Any, n: int) -> Any: ...


@dataclass(eq=False)
class Ladder(Tactic):
    """
    A resting first bid under the close where the entry condition holds, followed by adds below the first fill. Written
    `ladder(dip, size=0.004, first_below=0.002, adds=[(-0.03, 1.0)])`.

      1. On a bar where `entry` is true, a first bid of `size` times the starting capital (times the equity at the
         decision with `compound`) rests `first_below` under the close. It is moved to the new price at each decision
         where `entry` holds, and cancelled at the first decision where it does not: it rests one bar at a time.
      2. Once the first bid fills, adds rest at each level of `adds` from the first fill's price, each sized its
         multiple of the first buy.
      3. A bid is placed only on a symbol with no position, while fewer than the position limit are open. Bids that
         could fill on the same bar fill in the symbols' order until the limit is reached. The rest are dropped. With
         entry_by's `rank_by`, bids are placed only for the free places, highest rank first.
      4. The first bid and the adds fill as maker when the bar's low reaches them. Several adds can fill on one bar.
      5. After a risk block closes part of the position, the adds still to come shrink by the same fraction.
      6. With `raise_to_min`, a first bid or an add under the venue's minimum (the larger of its minimum size and its
         minimum notional at the mid price, Qubx's get_min_size) is sent at that minimum, rounded up to the lot, instead
         of being refused. The adds keep their sizes from the first bid's notional, not from the raised bid.

    Risk: one take, after (with part=) and when. The take's price is over position.avg_price (by number of adds), or
    a price of the market data, re-placed at each decision (e.g. take(close + 0.5 * atr)).
    """

    entry: Any  # - condition for opening a position, e.g. dip & (age >= "24h")
    size: Any  # - size of the first buy as a fraction of the capital, a number or an expression
    first_below: (
        Any  # - distance of the first bid below the close, as a fraction of the close: a number or an expression
    )
    # - the adds as (level, size) pairs: the add's price as a fraction from the first fill's price (e.g. -0.0225 for
    # - 2.25 % under it), and its size as a multiple of the first buy's notional
    adds: tuple[tuple[float, float], ...] = ()
    compound: bool = False  # - True: `size` is a fraction of the equity at the decision, not of the starting capital
    raise_to_min: bool = False  # - True: a buy under the venue's minimum is sent at the minimum instead of refused

    module = ladder
    called = "ladder"

    def __post_init__(self) -> None:
        self.entry = Expr.wrap(self.entry)
        self.size = Expr.wrap(self.size)
        self.first_below = Expr.wrap(self.first_below)
        PositionValue.refuse(self.entry, "ladder's entry")
        PositionValue.refuse(self.size, "ladder(size=...)")
        PositionValue.refuse(self.first_below, "ladder(first_below=...)")
        self.adds = tuple((float(level), float(size)) for level, size in self.adds)

    @property
    def add_levels(self) -> tuple[float, ...]:
        return tuple(level for level, _ in self.adds)

    @property
    def add_sizes(self) -> tuple[float, ...]:
        return tuple(size for _, size in self.adds)

    def expressions(self) -> list[Expr]:
        return [self.entry, self.size, self.first_below]

    def rules(self, sim: "Simulator", strategy: "Slots") -> LadderRules:
        data, capital = sim.data, sim.settings.total_capital
        if strategy.per is not None:
            raise NotImplementedError("entry_by(ladder(...), per=...): max_entries counts positions at once for a ladder")  # fmt: skip
        takes = [b for b in strategy.risk.blocks if isinstance(b, Take)]
        times = [b for b in strategy.risk.blocks if isinstance(b, TimeExit)]
        exits = [b for b in strategy.risk.blocks if isinstance(b, Exit)]
        if len(takes) + len(times) + len(exits) != len(strategy.risk.blocks):
            raise NotImplementedError("a ladder reads take, after and when so far")
        if len(takes) > 1 or any(b.part != 1.0 for b in takes + exits):
            raise NotImplementedError("one take, and take and when closing all of the position, are built so far")
        # - with compound, the engine multiplies the size by the equity at each decision
        notional = self.size if self.compound else self.times_capital(self.size, capital)
        rank = strategy.rank_by
        return LadderRules(
            first_below=self.per_bar(sim, "first_below", self.first_below),
            add_levels=np.array(self.add_levels, dtype=np.float64),
            add_sizes=np.array(self.add_sizes, dtype=np.float64),
            **self.take_rules(sim, takes[0] if takes else None),
            **sim.exit_arrays(strategy.risk.sides()),
            max_positions=data.n_symbols if strategy.max_entries is None else strategy.max_entries,
            entry=sim.cached("entry", (self.entry,), lambda: sim.full(self.entry, np.bool_).T.copy()),
            notional=sim.cached(
                "share" if self.compound else "size", (self.size,), lambda: sim.full(notional, np.float64).T.copy()
            ),  # fmt: skip
            compound=self.compound,
            raise_to_min=self.raise_to_min,
            rank=np.zeros((0, 0))
            if rank is None
            else sim.cached("rank", (rank,), lambda: sim.full(rank, np.float64).T.copy()),  # fmt: skip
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

    @staticmethod
    def per_bar(sim: "Simulator", kind: str, value: Expr) -> np.ndarray:
        """
        A value as the engine reads it at decision k and symbol c: (bars, symbols), or (1, 1) for a number.
        """
        match value:
            case Const(value=number):
                return np.array([[float(number)]])
            case _:
                return sim.cached(kind, (value,), lambda: sim.full(value, np.float64).T.copy())

    def take_rules(self, sim: "Simulator", block: Take | None) -> dict[str, np.ndarray]:
        """
        The take's fields of LadderRules: `take_by_adds` for prices over position.avg_price, or `take_price` for a price
        of the market data, re-placed at each decision.
        """
        none = dict(take_by_adds=np.zeros(0), take_price=np.zeros((0, 0)))
        if block is None:
            return none
        prices = block.prices()
        if any(isinstance(n, PositionValue) for p in prices for n in p.nodes()):
            return none | dict(take_by_adds=self.take_by_adds(sim, block))
        if len(prices) > 1:
            raise NotImplementedError("take([...]) by number of adds is read over position.avg_price so far")
        price = prices[0]
        return none | dict(take_price=sim.cached("take", (price,), lambda: sim.full(price, np.float64).T.copy()))

    def take_by_adds(self, sim: "Simulator", block: Take) -> np.ndarray:
        """
        Take prices written as position.avg_price times a number, one per number of adds filled.

        The last one also serves more adds.
        """
        n_adds = len(self.add_levels)
        prices = block.prices()
        if len(prices) > n_adds + 1:
            raise ValueError(f"take has {len(prices)} prices, but a ladder with {n_adds} adds reads at most {n_adds + 1}")  # fmt: skip
        table = np.ones(n_adds + 1)
        for k in range(n_adds + 1):
            value, factor = self.position_times(sim, prices[min(k, len(prices) - 1)])
            if value.name != "avg_price":
                raise NotImplementedError(f"take(position.{value.name} ...): position.avg_price is built so far")
            table[k] = factor
        return table

    @staticmethod
    def position_times(sim: "Simulator", price: Expr) -> tuple[PositionValue, float]:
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
                        raise NotImplementedError(f"take({price!r}): multipliers that vary by symbol or bar are not built yet")  # fmt: skip
                    return value, float(v)
        raise NotImplementedError(f"take({price!r}): only a position value times a number is built yet")


@dataclass(eq=False)
class Market(Tactic):
    """
    Trades the gap between the target and the position at the market, at each decision with a new target. Written
    `market(side * FixedRisk(0.01))`.

    The target is a side (+1 long, -1 short, 0 for a target of 0, which closes; NaN for no new target) times its sizing:
    FixedRisk, InverseVolatility or FixedLeverage.
    Risk:

      1. Per side, at most one Stop and one Take, written in BySide as position.open_price -+ a number times one
         volatility expression. FixedRisk needs the Stop.
      2. TimeExit and Exit blocks, in BySide or outside it. Outside BySide, a block applies to both sides. An Exit
         may compare an expression with the open price: `when(close >= 1.3 * position.open_price)`.
      3. Every block closes the whole position.

    With a chain's hedge(row, ratio), each leg's target holds -ratio times its dollars on the row, and the row is traded
    to the sum over the legs held at each decision. With a ratio expression, the row is traded to -ratio times the legs'
    dollars at that time (with per="equity", -ratio times the equity), at each time of the hedge's `at` (every decision
    without it).
    """

    target: SizedTarget  # - side times its sizing, e.g. cross * FixedRisk(0.04, per_symbol=True)
    # - no-trade band in average sizes, quantkit's BufferedPositionsTracker (0: none), e.g. band=1.0
    band: float = 0.0
    to_edge: bool = False  # - outside the band, trade only to its edge (else to the target)

    module = market
    called = "market"
    hedges = True

    def __post_init__(self) -> None:
        match self.target:
            case SizedTarget(side=side):
                PositionValue.refuse(side, "market(...)")
            case _:
                raise TypeError(f"market reads a side times its sizing, e.g. market(side * FixedRisk(0.01)), not {type(self.target).__name__}")  # fmt: skip
        if self.band < 0 or (self.to_edge and self.band == 0):
            raise ValueError(f"market(band={self.band}, to_edge={self.to_edge}): a band of 0 or more, to_edge with a band")  # fmt: skip

    def expressions(self) -> list[Expr]:
        return [self.target.side]

    def rules(self, sim: "Simulator", strategy: "Slots") -> MarketRules:
        data, side = sim.data, self.target.side
        if strategy.max_entries is not None or strategy.rank_by is not None:
            raise NotImplementedError("entry_by(market(...), max_entries=..., rank_by=...): built for ladder so far")
        mults = {"stop": np.zeros(2), "take": np.zeros(2)}
        factors = {"stop": np.full(2, np.nan), "take": np.full(2, np.nan)}
        vols = set()
        for block, sides in strategy.risk.sides():
            if block.part != 1.0:
                raise NotImplementedError(f"{block.label()}: part= with market is not built (Qubx's stop and take orders keep the whole position's quantity after a partial close)")  # fmt: skip
            match block:
                case TimeExit() | Exit():
                    continue
                case Stop():
                    vols.add(self.per_side(mults["stop"], factors["stop"], block, block.price, sides, "stop"))
                case Take():
                    if len(block.prices()) != 1:
                        raise NotImplementedError(f"market reads one {block.label()} with one price per side so far")
                    vols.add(self.per_side(mults["take"], factors["take"], block, block.prices()[0], sides, "take"))
                case _:
                    raise NotImplementedError(f"market reads stop, take, after and when so far, not {block.label()}")
        vols.discard(None)
        if isinstance(self.target.sizer, FixedRisk) and not vols and np.isnan(factors["stop"]).any():
            raise NotImplementedError("FixedRisk sizes by the stop's distance: give each side a stop, position.open_price -+ n * volatility or position.open_price * factor")  # fmt: skip
        if len(vols) > 1:
            raise NotImplementedError("the stops and takes of market must be measured in one volatility expression")
        vol = next(iter(vols), None)
        none = np.zeros((0, 0))
        return MarketRules(
            signal=sim.cached("signal", (side,), lambda: sim.full(side, np.float64).T.copy()),
            vol=none if vol is None else sim.cached("vol", (vol,), lambda: sim.full(vol, np.float64).T.copy()),
            **self.target.sizer.market_rules(sim, vols),
            stop_mult=mults["stop"],
            take_mult=mults["take"],
            stop_factor=factors["stop"],
            take_factor=factors["take"],
            **sim.exit_arrays(strategy.risk.sides(), positions=True),
            **sim.position_exits(strategy.risk.sides()),
            **self.hedge_rules(sim, strategy),
            **self.band_rules(sim),
            universe=sim.universe_rows(strategy),
            bar_ns=data.bar_ns,
        )

    def band_rules(self, sim: "Simulator") -> dict[str, Any]:
        """
        The band's fields of Market's rules: its width, whether to trade to its edge, and the annual volatility its
        average size reads (quantkit's BufferedPositionsTracker: ATR(10, sma) in % of the daily bars, the bar before),
        on each symbol's whole history: the tracker fetches 12 daily bars whenever the symbol joined.
        """
        if self.band == 0:
            return {}
        if sim.data.bar_ns != Length.of("1d").ns:
            raise NotImplementedError(f"market(band=...) reads a daily ATR, as quantkit's BufferedPositionsTracker: built on daily bars so far, not {sim.data.timeframe}")  # fmt: skip
        vol = InverseVolatility(1.0, period=10, smoother="sma").volatility(sim.data.timeframe)
        return dict(band=self.band, band_edge=int(self.to_edge), band_vol=np.ascontiguousarray(sim.full_history(vol, np.float64).T))  # fmt: skip

    @staticmethod
    def hedge_rules(sim: "Simulator", strategy: "Slots") -> dict[str, Any]:
        # - the hedge's row and ratio (none: row -1); a ratio expression on the row's whole history, as a tracker reads
        # - its indicators; the bars whose last second is one of `at`'s times
        h = strategy.hedge
        if h is None:
            return {}
        row = sim.data.symbols.index(h.symbol())
        out: dict[str, Any] = dict(hedge_row=row, hedge_ratio=0.0 if h.varying() else float(h.ratio), hedge_per=int(h.per == "equity"))  # fmt: skip
        if h.varying():
            out["hedge_x"] = np.ascontiguousarray(sim.full_history(h.ratio, np.float64)[row])
        if h.at is not None:
            out["hedge_on"] = sim.last_second_bars(h.at, "hedge(at=...)").astype(np.int64)
        return out

    def acts_on(self, rules: MarketRules) -> np.ndarray | bool:
        # - bars with a signal, or every bar when a TimeExit or an Exit can act; and the bars a hedge trades on
        if len(rules.time_after) or rules.exit_when.shape[0] or rules.pos_x.shape[0]:
            return True
        # - a signal is any number, 0 included (it closes); NaN is none
        on = (~np.isnan(rules.signal)).any(axis=1)
        return on | (rules.hedge_on == 1) if rules.hedge_on.shape[0] else on

    def state(self, rules: MarketRules, n: int) -> Trackers:
        return Trackers.empty(n, len(rules.time_after))

    def per_side(self, mults: np.ndarray, factors: np.ndarray, block: Stop | Take, price: Expr, sides: tuple[int, int], kind: str) -> Expr | None:  # fmt: skip
        """
        Puts a stop's or take's measure at its side and gives the volatility expression it is measured in:

          1. position.open_price -+ n * volatility (Qubx's AtrRiskTracker): n in `mults`, the volatility returned.
          2. position.open_price * factor (Qubx's StopTakePositionTracker): the factor in `factors`, None returned.

        The block must be in BySide, one per side.
        """
        if sides == (1, 1):
            raise NotImplementedError(f"market reads {block.label()} inside by_side(long=..., short=...) so far: its price is below a long's entry and above a short's, or the reverse")  # fmt: skip
        side = sides.index(1)
        if mults[side] != 0 or not np.isnan(factors[side]):
            raise NotImplementedError(f"market reads one {block.label()} with one price per side so far")
        factor = self.open_price_factor(price, side, kind)
        if factor is not None:
            factors[side] = factor
            return None
        mults[side], vol = self.open_price_offset(price, side, kind)
        return vol

    @staticmethod
    def open_price_factor(price: Expr, side: int, kind: str) -> float | None:
        """
        The factor of a price written as position.open_price * factor (or factor * position.open_price), None for
        another form. A factor on the wrong side of 1 (a long's stop above its entry, ...) raises an error.
        """
        if not (isinstance(price, Binary) and price.op == "*"):
            return None
        for value, number in ((price.left, price.right), (price.right, price.left)):
            if isinstance(value, PositionValue) and value.name == "open_price" and isinstance(number, Const):
                factor = float(number.value)
                below = (side == 0) == (kind == "stop")
                if (factor < 1) != below or factor <= 0:
                    raise ValueError(f"{kind}({price!r}) on the {'long' if side == 0 else 'short'} side: the factor must be {'below' if below else 'above'} 1")  # fmt: skip
                return factor
        return None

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
        raise NotImplementedError(f"{kind}({price!r}): position.open_price {'-' if below else '+'} n * volatility is built so far")  # fmt: skip


@dataclass(eq=False)
class Stops(Tactic):
    """
    Stop orders to enter: a buy stop at `long` and a sell stop at `short`, resting while `active` holds on a flat symbol
    (jet.engine.stops). Written `stops(long=hi, short=lo, active=win, per_side=1, per="1d", oco=True) * FixedLeverage(1)`.

      1. At each entry decision the stops are cancelled and placed again at that decision's levels, on a flat symbol
         where `active` holds and the side has fills left in the period (`per_side` fills per `per`).
      2. A stop fills at its level, as Qubx's accurate_stop_orders_execution; one the quote has reached when placed is
         not placed, as Qubx's simulated exchange refuses it.
      3. With `oco`, a fill cancels the other side's stop.
      4. Sized at the level by FixedLeverage (leverage x equity / level), or by FixedRisk from the distance to the exit
         stop (Qubx's FixedRiskSizer; `max_leverage` caps it).

    Exits: `stop(level)` (or by side), a stop order placed at the entry's fill at the level taken at its decision;
    `after` and `when`, closing the whole position at the market.
    """

    long: Any = None  # - level of the buy stop (None: no long side)
    short: Any = None  # - level of the sell stop (None: no short side)
    active: Any = True  # - where the stops may rest
    per_side: int | None = None  # - fills of one side per period (None: no limit)
    per: Any = None  # - the period the fills are counted in, e.g. "1d" (None: the whole run)
    oco: bool = False  # - True: a fill cancels the other side's stop
    sizing: Any = None  # - FixedLeverage(...) or FixedRisk(...), given with `*`

    module = stops
    called = "stops"

    def __post_init__(self) -> None:
        for name in ("long", "short", "active"):
            x = getattr(self, name)
            if x is not None:
                setattr(self, name, Expr.wrap(x))
                PositionValue.refuse(getattr(self, name), f"stops({name}=...)")
        self.per = Length.of(self.per)

    def __mul__(self, sizing: Any) -> "Stops":
        import dataclasses

        if not isinstance(sizing, (FixedLeverage, FixedRisk)):
            raise NotImplementedError(f"stops(...) * {type(sizing).__name__}: FixedLeverage and FixedRisk are built so far")  # fmt: skip
        return dataclasses.replace(self, sizing=sizing)

    def expressions(self) -> list[Expr]:
        return [x for x in (self.long, self.short, self.active) if x is not None]

    def rules(self, sim: "Simulator", strategy: "Slots") -> StopsRules:
        data = sim.data
        if self.sizing is None:
            raise ValueError("stops(...) needs its sizing: stops(...) * FixedLeverage(1.0)")
        if strategy.rank_by is not None:
            raise NotImplementedError("entry_by(stops(...), rank_by=...) is not built yet")
        if strategy.max_entries is not None and strategy.per is None:
            raise NotImplementedError("entry_by(stops(...), max_entries=n) counts entries per period: give per=, e.g. per='1d'")  # fmt: skip
        none = np.full((data.bars, data.n_symbols), np.nan)
        stop_levels = np.stack([none, none])
        for block, sides in strategy.risk.sides():
            match block:
                case Stop(price=price, part=1.0) if not any(isinstance(n, PositionValue) for n in price.nodes()):
                    level = sim.full(price, np.float64).T
                    for x in (0, 1):
                        if sides[x]:
                            stop_levels[x] = level
                case TimeExit(part=1.0) | Exit(part=1.0):
                    pass
                case _:
                    raise NotImplementedError(f"stops(...) reads stop(level), after and when closing the whole position so far, not {block.label()}")  # fmt: skip
        match self.sizing:
            case FixedRisk(scale_by_signal=True):
                raise NotImplementedError("stops(...) * FixedRisk(..., scale_by_signal=True): stops have levels, no signal to scale by")  # fmt: skip
            case FixedRisk(risk=risk, max_leverage=cap):
                if np.isnan(stop_levels).all():
                    raise ValueError("stops(...) * FixedRisk sizes by the distance to the exit stop: give exit_by(stop(level))")  # fmt: skip
                sizing, leverage = 1, 0.0
            case FixedLeverage(leverage=leverage):
                sizing, risk, cap = 0, 0.0, 0.0
        levels = np.stack([none if x is None else sim.full(x, np.float64).T for x in (self.long, self.short)])
        active = sim.full(self.active, np.bool_).T.astype(np.int8)
        return StopsRules(
            levels=np.ascontiguousarray(levels), active=np.ascontiguousarray(active),
            sizing=sizing, leverage=leverage, risk=risk, max_leverage=cap,
            stop_levels=np.ascontiguousarray(stop_levels), divide=int(self.sizing.per_symbol),
            per_side=-1 if self.per_side is None else int(self.per_side),
            period=-1 if self.per is None else self.per.ns, oco=int(self.oco),
            max_entries=-1 if strategy.max_entries is None else int(strategy.max_entries),
            entries_period=-1 if strategy.per is None else strategy.per.ns,
            **sim.exit_arrays(strategy.risk.sides()), universe=sim.universe_rows(strategy), bar_ns=data.bar_ns,
        )  # fmt: skip

    def state(self, rules: StopsRules, n: int) -> StopsState:
        return StopsState.empty(n, len(rules.time_after))


@dataclass(eq=False)
class Limit(Tactic):
    """
    Trades the gap between the target and the position with one limit order at each decision. Written
    `limit(Stagger(...))` or `limit(target)`.

    What is left of the previous order is cancelled first. Risk blocks are not read yet. The target is one of:

      1. A Stagger. The deciding book is the decision's hour, counted round the books.
      2. An expression giving each symbol's target quantity, which may read run values (jet.runvalues): its decision
         is generated as numba code (jet.runvalues.TargetCode). It decides at its `.at(...)` schedules, or at every
         bar when it has none. A target that is not a number does nothing.
    """

    target: Any  # - a Stagger, or each symbol's target quantity as an expression
    price: str = "close"  # - "close" for an order at the symbol's last close
    # - the decision generated from a target expression, made at the first run and kept (None for a Stagger)
    code: TargetCode | None = field(default=None, init=False, repr=False)

    module = limit
    called = "limit"

    def __post_init__(self) -> None:
        match self.target:
            case Stagger(leverage=leverage):
                PositionValue.refuse(leverage, "limit(...)")
            case Expr():
                PositionValue.refuse(self.target, "limit(...)")
            case _:
                raise NotImplementedError("limit reads a Stagger or a target expression so far")
        if self.price != "close":
            raise NotImplementedError("limit(price=...): the last close is built so far")

    def expressions(self) -> list[Expr]:
        match self.target:
            case Stagger(leverage=leverage):
                return [leverage]
            case _:
                return [self.target]

    def rules(self, sim: "Simulator", strategy: "Slots") -> LimitRules | TargetRules:
        data, target = sim.data, self.target
        if strategy.max_entries is not None or strategy.rank_by is not None:
            raise NotImplementedError("entry_by(limit(...), max_entries=..., rank_by=...): built for ladder so far")
        if strategy.risk.blocks:
            raise NotImplementedError(f"limit reads no exits so far, not {', '.join(b.label() for b in strategy.risk.blocks)}")  # fmt: skip
        if not isinstance(target, Stagger):
            # - the decision generated from the expression, with its own module, once: numba compiles it at the first run
            if self.code is None:
                self.code = TargetCode(target)
                self.module = self.code.module()
            return self.code.rules(sim, strategy)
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

    def acts_on(self, rules: LimitRules | TargetRules) -> np.ndarray | bool:
        match rules:
            case TargetRules():
                # - bars where a held value is taken, or every bar when there is none
                masks = rules.masks
                return True if masks.shape[0] == 0 else masks.any(axis=0)
            case _:
                # - bars with a leverage
                return np.isfinite(rules.leverage).any(axis=1)

    def state(self, rules: LimitRules | TargetRules, n: int) -> Books | TargetState:
        match rules:
            case TargetRules():
                return self.code.state(n, rules.masks.shape[1])
            case _:
                return Books.empty(n, rules.books, int(np.isfinite(rules.leverage).sum()))


class PairsSize(ABC):
    """
    A size of pairs(...) that decides the pairs' sizes with its own engine code, in place of jet.engine.pairs (which
    runs FixedLeverage): `module` its numba module (on_join, on_leave, on_fill, decide and the Tag of its orders),
    `expressions()` what it reads, `rules(sim, strategy, base)` its rules for the engine from pairs' own (`base`:
    side, enter, leave, rank, spreads, partner, universe as jet.engine.pairs.PairsRules), `state(rules, n)` its empty
    state.
    """

    module: ModuleType

    def expressions(self) -> list[Expr]:
        return []

    @abstractmethod
    def rules(self, sim: "Simulator", strategy: "Slots", base: PairsRules) -> Any: ...

    @abstractmethod
    def state(self, rules: Any, n: int) -> Any: ...


@dataclass(eq=False)
class Pairs(Tactic):
    """
    Pairs of the two rows of one asset on two venues, long one and short the other, opened and closed together with the
    same quantity, as a funding-arbitrage strategy's Qubx backtest runs them. Written `pairs(side=leg, enter=enter, leave=leave,
    size=FixedLeverage(0.1), execution="future_spread")` in `entry_by(..., max_entries=5, rank_by=ev,
    unique_legs=True)`, after `at("1h +2min", after="open")`.

      1. `side`: +1 where the row may be the long leg of its pair; its partner, the other row of its asset (`base`),
         is short.
      2. `enter`: where the pair long the row may open; `leave`: where a held pair long the row closes. The best
         `rank_by` first, at most `max_entries` pairs held, no row in two pairs.
      3. `size`: FixedLeverage(leverage), each row's notional as a fraction of the equity before the decision's fills,
         at the mean of the two rows' quote mids; the same quantity on both rows (jet.engine.pairs). Or a PairsSize,
         which decides the pairs' sizes with its own engine code.
      4. `execution` "future_spread": both legs fill at the decision
         with taker fees, the long row at its quote, the short row at that price plus the mean of the next 30
         one-minute quote spreads x the mean of the two mids. Reads the rows' bid and ask on a 1-minute grid,
         the store's quote table, load(..., fields=("bid_price", "ask_price"), fields_timeframe="1m").

    Decides only at the chain's at(...) times.
    """

    side: Any  # - +1 where the row may be the long leg of its pair
    enter: Any  # - true where the pair long the row may open
    leave: Any  # - true where a held pair long the row closes
    size: Any  # - FixedLeverage(leverage): each row's notional as a fraction of the equity; or a PairsSize
    execution: str = "future_spread"  # - how the legs fill (with FixedLeverage)

    module = pairs
    called = "pairs"

    EXECUTIONS = ("future_spread",)
    WINDOW = 30  # - one-minute rows the future spread averages, from the first at or after the decision's hour
    QUOTES = ("bid_price", "ask_price")  # - the store's quote table's columns the future spreads are read from

    def __post_init__(self) -> None:
        self.side, self.enter, self.leave = (Expr.wrap(x) for x in (self.side, self.enter, self.leave))
        for x in (self.side, self.enter, self.leave):
            PositionValue.refuse(x, "pairs(...)")
        if isinstance(self.size, PairsSize):
            # - the size's own engine code decides the pairs
            self.module = self.size.module
        elif not isinstance(self.size, FixedLeverage):
            raise TypeError(f"pairs(size=...) takes FixedLeverage(leverage) or a PairsSize, not {type(self.size).__name__}")  # fmt: skip
        if self.execution not in self.EXECUTIONS:
            raise ValueError(f"pairs(execution={self.execution!r}): one of {', '.join(self.EXECUTIONS)}")

    def expressions(self) -> list[Expr]:
        own = self.size.expressions() if isinstance(self.size, PairsSize) else []
        return [self.side, self.enter, self.leave, *own]

    def acts_on(self, rules: PairsRules) -> np.ndarray | bool:
        # - no decision at the bars' last second: pairs decide at the chain's at(...) times only
        return False

    def rules(self, sim: "Simulator", strategy: "Slots") -> PairsRules:
        if strategy.at is None:
            raise NotImplementedError('pairs(...) decides at the chain\'s at(...) times: give at(...), e.g. at("1h +2min", after="open")')  # fmt: skip
        if not strategy.unique_legs:
            raise NotImplementedError("pairs(...) with a row in two pairs is not built: entry_by(..., unique_legs=True)")
        data = sim.data
        n = data.n_symbols
        rank = np.zeros((data.bars, n)) if strategy.rank_by is None else sim.full(strategy.rank_by, np.float64).T.copy()
        sized = isinstance(self.size, PairsSize)
        if sized and not self.spreads_known(data):
            # - a PairsSize fills as its own code says: the future spreads only when the data holds them
            spread_in = spread_out = np.full((data.bars, n), np.nan)
        else:
            spread_in, spread_out = sim.cached("future_spread", (), lambda: self.future_spreads(data))
        as_one = lambda x: (np.nan_to_num(sim.full(x, np.float64), nan=0.0) != 0).astype(np.float64).T.copy()  # noqa: E731
        base = PairsRules(
            side=sim.full(self.side, np.float64).T.copy(),
            enter=as_one(self.enter),
            leave=as_one(self.leave),
            rank=rank,
            spread_in=spread_in,
            spread_out=spread_out,
            partner=self.partners(data),
            leverage=0.0 if sized else self.size.leverage,
            max_pairs=n if strategy.max_entries is None else strategy.max_entries,
            universe=np.ascontiguousarray(sim.universe_rows(strategy), dtype=np.int64),
        )
        return self.size.rules(sim, strategy, base) if sized else base

    def state(self, rules: Any, n: int) -> Any:
        return self.size.state(rules, n) if isinstance(self.size, PairsSize) else PairsState.empty(n)

    def spreads_known(self, data: Any) -> bool:
        """
        The data holds the rows' one-minute quotes the future spreads are read from.
        """
        fine = data.fine
        return fine is not None and set(self.QUOTES) <= set(fine.tables)

    @staticmethod
    def partners(data: Any) -> np.ndarray:
        """
        Each row's partner: the one other row of its asset (Instrument base) on another exchange (-1: none).
        """
        bases = [None if i is None else (i.base, i.exchange) for i in data.instruments()]
        out = np.full(len(bases), -1, dtype=np.int64)
        for c, bc in enumerate(bases):
            if bc is None:
                continue
            others = [j for j, bj in enumerate(bases) if bj is not None and bj[0] == bc[0] and bj[1] != bc[1]]
            if len(others) == 1:
                out[c] = others[0]
        return out

    def future_spreads(self, data: Any) -> tuple[np.ndarray, np.ndarray]:
        """
        Per bar and long row, the short row's entry and exit price over the long row's, in mids: the mean over the
        WINDOW one-minute rows both venues quote, from the first at or after the bar's open, of (short bid - long bid)
        and of (short ask - long ask) over the mean of the two mids. NaN where fewer rows follow.
        """
        fine = data.fine
        if not self.spreads_known(data):
            raise ValueError(f"pairs(execution='future_spread') reads the rows' one-minute quotes: load(..., fields={self.QUOTES!r}, fields_timeframe='1m')")  # fmt: skip
        bid, ask = (fine.tables[c] for c in self.QUOTES)
        partner = self.partners(data)
        w = self.WINDOW
        out_in, out_out = np.full((data.bars, data.n_symbols), np.nan), np.full((data.bars, data.n_symbols), np.nan)
        for c, p in enumerate(partner):
            if p < 0:
                continue
            rows = np.flatnonzero(~(np.isnan(bid[c]) | np.isnan(ask[c]) | np.isnan(bid[p]) | np.isnan(ask[p])))
            if len(rows) < w:
                continue
            mid = ((bid[c, rows] + ask[c, rows]) / 2 + (bid[p, rows] + ask[p, rows]) / 2) / 2
            first = np.searchsorted(fine.grid[rows], data.grid)
            ok = first + w <= len(rows)
            for side, out in (((bid[p, rows] - bid[c, rows]) / mid, out_in), ((ask[p, rows] - ask[c, rows]) / mid, out_out)):
                sums = np.concatenate([[0.0], np.cumsum(side)])
                out[ok, c] = (sums[first[ok] + w] - sums[first[ok]]) / w
        return out_in, out_out
