"""
Runs strategies. A strategy's expressions are evaluated on the data into plain arrays, then the engine runs bar by
bar.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from qubx.utils.time import convert_tf_str_td64

from jet.data import MarketData
from jet.engine.core import Engine, RunInputs
from jet.engine.exchange import Bars, FundingRecords, Venue
from jet.engine.ladder import LadderRules
from jet.engine.limit import LimitRules
from jet.engine.market import MarketRules
from jet.execution import Ladder, Limit, Market
from jet.evaluation import Evaluation
from jet.expressions import Age, Binary, Const, Expr, PositionValue, close
from jet.indicators import Qubx, QubxIndicator, QubxOutput
from jet.qx import QubxReplay
from jet.result import Result
from jet.risk import BySide, Exit, Stop, Take, TimeExit
from jet.sizing import FixedRisk, InverseVolatility
from jet.strategy import Strategy
from jet.universe import Top


@dataclass(frozen=True)
class SimulationSettings:
    """
    Settings of a simulation run.

    Bars before `start` serve only as history. The universe's first change applies at the run's first update, as Qubx's
    fit at boot does.

    Example: SimulationSettings(start="2023-01-02", capital=100_000, warmup="1d")
    """

    start: str | None = None  # - first bar to trade, UTC (None: the data's first bar)
    stop: str | None = None  # - no decisions on bars opening at or after stop, UTC (None: run to the end)
    capital: float = 1_000_000.0  # - starting cash
    # - symbols in the universe at the start, before its first change (Qubx's simulate(instruments=...))
    instruments: tuple[str, ...] = ()
    # - history a symbol's series starts with when the symbol joins the universe (None: Qubx's default, 5 bars below 1h,
    # - else 2)
    warmup: str | None = None
    # - delay of a bar's first update after its open, and of its last update before its end (Qubx uses 5s on 1m bars)
    indent: str = "5s"


class Simulator:
    """
    Runs strategies on one MarketData.

    Values a strategy shares with an earlier run on the same simulator are evaluated once. Shared values come from the
    same expression objects, as strategy.replace(...) keeps them.
    """

    data: MarketData  # - market data shared by all runs
    settings: SimulationSettings  # - start, stop, capital and the other run settings
    engine: Engine  # - numba engine the runs go through
    _ev: Evaluation | None  # - evaluation of the strategy being run (None before the first run)
    # - computed values keyed by the ids of their sources, which are kept so no id is reused
    _cache: dict[tuple, tuple[tuple, Any]]

    SECOND = 1_000_000_000  # - one second in ns

    def __init__(self, data: MarketData, settings: SimulationSettings | None = None) -> None:
        self.data = data
        self.settings = settings or SimulationSettings()
        self.engine = Engine()
        self._ev = None
        self._cache = {}

    def run(self, strategy: Strategy) -> Result:
        x = self.inputs(strategy)
        return Result(self.data, self.engine.run(x), x.capital, x.bars.first, x.venue.maker, x.venue.taker)

    @classmethod
    def simulate(
        cls, data: MarketData, *strategies: Strategy, **named: Any
    ) -> Result | list[Result] | dict[str, Result]:
        """
        Runs strategies on one new Simulator of the data with these settings, so values they share are evaluated once.

          1. `simulate(data, strategy, **settings)` returns the strategy's Result.
          2. `simulate(data, strategy, variant, ...)` returns a list of Results.
          3. `simulate(data, a=strategy, b=variant, ...)` returns a dict of Results by name.

        The other arguments are SimulationSettings fields. To share values across calls, keep a
        `Simulator(data, SimulationSettings(...))` and call its `run`.
        """
        by_name = {k: v for k, v in named.items() if isinstance(v, Strategy)}
        if strategies and by_name:
            raise TypeError("give the strategies either all by position or all by name")
        settings = SimulationSettings(**{k: v for k, v in named.items() if k not in by_name})
        sim = cls(data, settings)
        if by_name:
            return {name: sim.run(s) for name, s in by_name.items()}
        runs = [sim.run(s) for s in strategies]
        return runs[0] if len(runs) == 1 else runs

    def inputs(self, strategy: Strategy) -> RunInputs:
        """
        Evaluates the strategy on the data into the inputs the engine reads.
        """
        data, s = self.data, self.settings
        if strategy.schedule is not None and self._length_ns(strategy.schedule) != data.bar_ns:
            raise NotImplementedError(
                f"schedule {strategy.schedule!r} differs from the data's bars; only equal is built"
            )
        offsets = np.array(QubxReplay("", self._length_ns(s.indent) // self.SECOND).update_offsets(data.bar_ns), dtype=np.int64)  # fmt: skip
        first = 0 if s.start is None else data.position_of(self._time(s.start))
        self._ev = self._evaluation(strategy, offsets, first)
        if isinstance(strategy.execution, Ladder):
            rules = self._ladder_rules(strategy)
        elif isinstance(strategy.execution, Market):
            rules = self._market_rules(strategy)
        elif isinstance(strategy.execution, Limit):
            rules = self._limit_rules(strategy)
        else:
            raise NotImplementedError(f"the engine runs Ladder, Market and Limit, not {type(strategy.execution).__name__}")  # fmt: skip
        stop = data.grid[-1] + 1 if s.stop is None else self._time(s.stop)
        costs = strategy.costs
        if costs.funding and data.funding is None:
            raise ValueError(
                "costs include Funding but the data has no funding rates (load(..., funding=True) reads them)"
            )
        none = np.zeros(0, dtype=np.int64)
        funding = self._funding() if costs.funding else FundingRecords(none, none, none, np.zeros(0))
        return RunInputs(
            bars=Bars(
                data.grid, *(self._rows(k, getattr(data, k)) for k in ("open", "high", "low", "close")), offsets, first
            ),  # fmt: skip
            venue=Venue.of(
                data.tick_size, data.lot_size, data.min_size, data.min_notional, costs.fees.maker, costs.fees.taker
            ),
            funding=funding,
            rules=rules,
            capital=s.capital,
            start_symbols=np.array([data.symbols.index(c) for c in s.instruments], dtype=np.int64),
            universe_slot=int((offsets <= self._universe_at(strategy)).sum()),
            universe_changes=np.concatenate([[True], (rules.universe[1:] != rules.universe[:-1]).any(axis=1)]),
            warmup=self._warmup_ns(),
            decide_at=self._decide_at(),
            decide_on=(data.grid < stop) & self._acts_on(rules),
        )

    @staticmethod
    def _acts_on(rules) -> np.ndarray | bool:
        """
        Bars the tactic can act on. On the other bars its decision changes nothing.

          1. Market: bars with a signal, or every bar when there is a TimeExit or an Exit.
          2. Limit: bars with a leverage.
          3. Ladder: every bar.
        """
        if isinstance(rules, MarketRules):
            if len(rules.time_after) or rules.exit_when.shape[0]:
                return True
            return (rules.signal != 0).any(axis=1)
        if isinstance(rules, LimitRules):
            return np.isfinite(rules.leverage).any(axis=1)
        return True

    def _ladder_rules(self, strategy: Strategy) -> LadderRules:
        data, s = self.data, self.settings
        ladder = strategy.execution
        if self._bars(ladder.first_lives) != 1:
            raise NotImplementedError("Ladder(first_lives=...): a first bid living one bar is built so far")
        takes = [b for b in strategy.risk.blocks if isinstance(b, Take)]
        times = sorted((b for b in strategy.risk.blocks if isinstance(b, TimeExit)), key=lambda b: b.part >= 1.0)
        exits = [b for b in strategy.risk.blocks if isinstance(b, Exit)]
        if len(takes) + len(times) + len(exits) != len(strategy.risk.blocks):
            raise NotImplementedError("a Ladder reads Take, TimeExit and Exit so far")
        if len(takes) > 1 or any(b.part != 1.0 for b in takes + exits):
            raise NotImplementedError("one Take, and Take and Exit closing all of the position, are built so far")
        return LadderRules(
            first_below=float(ladder.first_below),
            add_levels=np.array(ladder.add_levels, dtype=np.float64),
            add_sizes=np.array(ladder.add_sizes, dtype=np.float64),
            take_by_adds=self._take_by_adds(takes[0], len(ladder.add_levels)) if takes else np.zeros(0),
            time_after=np.array([self._length_ns(b.after) for b in times], dtype=np.int64),
            time_part=np.array([b.part for b in times], dtype=np.float64),
            exit_when=np.array([self._exit_condition(b) for b in exits], dtype=np.bool_).reshape(
                len(exits), data.bars, data.n_symbols
            ),  # fmt: skip
            exit_block=np.array(
                [0 if b.block_entry is None else self._length_ns(b.block_entry) for b in exits], dtype=np.int64
            ),  # fmt: skip
            max_positions=strategy.limits.n if strategy.limits else data.n_symbols,
            entry=self._cached("entry", (strategy.entry,), lambda: self._full(strategy.entry, np.bool_).T.copy()),
            notional=self._cached(
                "size",
                (strategy.size,),
                lambda: self._full(self._times_capital(strategy.size, s.capital), np.float64).T.copy(),
            ),
            universe=self._universe_rows(strategy),
            bar_ns=data.bar_ns,
        )

    def _market_rules(self, strategy: Strategy) -> MarketRules:
        """
        Rules of Market with a FixedRisk or an InverseVolatility target.

          1. Per side, at most one Stop and one Take, written in BySide as position.open_price -+ a number times one
             volatility expression. FixedRisk needs the Stop.
          2. TimeExit and Exit blocks, in BySide or outside it. Outside BySide, a block applies to both sides.
          3. Every block closes the whole position.
        """
        data, target = self.data, strategy.target
        mults = {"stop": np.zeros(2), "take": np.zeros(2)}
        vols, times, exits = set(), [], []
        for block, sides in self._by_side(strategy.risk.blocks):
            if block.part != 1.0:
                raise NotImplementedError(f"{block.label()}: part= with Market is not built (Qubx's stop and take orders keep the whole position's quantity after a partial close)")  # fmt: skip
            if isinstance(block, TimeExit):
                times.append((self._length_ns(block.after), sides))
            elif isinstance(block, Exit):
                exits.append((block, sides))
            elif isinstance(block, (Stop, Take)):
                kind = "stop" if isinstance(block, Stop) else "take"
                if sides == (1, 1):
                    raise NotImplementedError(f"Market reads {block.label()} inside BySide(long=..., short=...) so far: its price is below a long's entry and above a short's, or the reverse")  # fmt: skip
                side = sides.index(1)
                if mults[kind][side] != 0 or (kind == "take" and len(block.prices()) != 1):
                    raise NotImplementedError(f"Market reads one {block.label()} with one price per side so far")
                price = block.price if kind == "stop" else block.prices()[0]
                mults[kind][side], vol = self._open_price_offset(price, side, kind)
                vols.add(vol)
            else:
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
            signal=self._cached("signal", (target.side,), lambda: self._full(target.side, np.float64).T.copy()),
            vol=none if vol is None else self._cached("vol", (vol,), lambda: self._full(vol, np.float64).T.copy()),
            sizing=1 if inverse else 0,
            risk=sizer.target_risk if inverse else sizer.risk,
            divide=sizer.per_universe if inverse else sizer.per_symbol,
            volatility=self._cached(
                "volatility", (sizer,), lambda: self._full(sizer.volatility(data.timeframe), np.float64).T.copy()
            )
            if inverse
            else none,  # fmt: skip
            price=self._cached("close", (close,), lambda: self._full(close, np.float64).T.copy()) if inverse else none,
            stop_mult=mults["stop"],
            take_mult=mults["take"],
            time_after=np.array([after for after, _ in times], dtype=np.int64),
            time_side=np.array([sides for _, sides in times], dtype=np.int64).reshape(len(times), 2),
            exit_when=np.array([self._exit_condition(b) for b, _ in exits], dtype=np.bool_).reshape(
                len(exits), data.bars, data.n_symbols
            ),  # fmt: skip
            exit_block=np.array(
                [0 if b.block_entry is None else self._length_ns(b.block_entry) for b, _ in exits], dtype=np.int64
            ),  # fmt: skip
            exit_side=np.array([sides for _, sides in exits], dtype=np.int64).reshape(len(exits), 2),
            universe=self._universe_rows(strategy),
            bar_ns=data.bar_ns,
        )

    @staticmethod
    def _by_side(blocks: tuple) -> list[tuple[Any, tuple[int, int]]]:
        """
        Risk blocks in the order written, each with the sides it applies to as (long, short). A BySide's long blocks get
        (1, 0), its short blocks (0, 1), and the other blocks (1, 1).
        """
        out = []
        for block in blocks:
            if isinstance(block, BySide):
                out += [(b, (1, 0)) for b in block.long.blocks] + [(b, (0, 1)) for b in block.short.blocks]
            else:
                out.append((block, (1, 1)))
        return out

    def _limit_rules(self, strategy: Strategy) -> LimitRules:
        """
        Rules of Limit at the last close with a Stagger target. The deciding book is the decision's hour, counted round
        the books.
        """
        data, target = self.data, strategy.target
        if strategy.risk.blocks:
            raise NotImplementedError(f"Limit reads no risk blocks so far, not {', '.join(b.label() for b in strategy.risk.blocks)}")  # fmt: skip
        decided_at = data.grid + self._decide_at()
        return LimitRules(
            leverage=self._cached(
                "leverage", (target.leverage,), lambda: self._full(target.leverage, np.float64).T.copy()
            ),  # fmt: skip
            book=((decided_at // (3600 * self.SECOND)) % target.books).astype(np.int64),
            books=target.books,
            lag=self._length_ns(target.of_lag),
            flat_band=target.flat_within,
            max_leverage=target.max_leverage,
            universe=self._universe_rows(strategy),
        )

    @staticmethod
    def _open_price_offset(price: Expr, side: int, kind: str) -> tuple[float, Expr]:
        """
        Splits a price written as position.open_price - or + a number times an expression into (the number, the
        expression). For a long, a stop is below and a take above. For a short it is the reverse.
        """
        below = (side == 0) == (kind == "stop")
        if isinstance(price, Binary) and price.op == ("-" if below else "+"):
            value, offset = price.left, price.right
            if isinstance(value, PositionValue) and value.name == "open_price" and isinstance(offset, Binary) and offset.op == "*":  # fmt: skip
                for number, vol in ((offset.left, offset.right), (offset.right, offset.left)):
                    if isinstance(number, Const):
                        return float(number.value), vol
        raise NotImplementedError(f"{kind}(price={price!r}): position.open_price {'-' if below else '+'} n * volatility is built so far")  # fmt: skip

    def _universe_rows(self, strategy: Strategy) -> np.ndarray:
        return self._cached("universe", (strategy.universe,), lambda: self._universe(strategy.universe).T.copy())

    def _warmup_ns(self) -> int:
        # - Qubx's default when none is given (qubx.backtester.utils._get_default_warmup_period)
        w = self.settings.warmup
        if w is not None:
            return self._length_ns(w)
        bar = self.data.bar_ns
        return (5 if bar < 3600 * self.SECOND else 2) * bar

    def _decide_at(self) -> int:
        # - a decision falls at the last second of its bar, as Qubx's schedule "<timeframe> -1s" fires
        return self.data.bar_ns - self.SECOND

    def _universe_at(self, strategy: Strategy) -> int:
        """
        Time into a bar (ns) when a change of the universe applies. A Top's lists change at its time of day.
        """
        if strategy.universe is None:
            return 0
        tops = {n.at_ns for n in strategy.universe.nodes() if isinstance(n, Top)}
        if len(tops) > 1:
            raise NotImplementedError("a universe of Tops rebuilt at different times of day is not built")
        return tops.pop() % self.data.bar_ns if tops else 0

    def _funding(self) -> FundingRecords:
        """
        Funding records of the data with the bar each falls in. Records before the first bar are dropped.
        """
        f = self.data.funding
        bar = np.searchsorted(self.data.grid, f.time, side="right") - 1
        keep = bar >= 0
        return FundingRecords(bar[keep].astype(np.int64), f.time[keep], f.symbol[keep], f.rate[keep])

    def _universe(self, universe: Expr | None) -> np.ndarray:
        # - evaluated once, with the strategy's Evaluation
        return self._ev.universe.astype(np.int8)

    @staticmethod
    def _times_capital(size: Expr, capital: float) -> Expr:
        """
        Notional of the first bid: the capital times the leftmost number of `size`, then the rest. A Qubx strategy
        computes first_buy * capital * multiplier in that order, so the cash amounts are equal to the last bit.
        """
        if isinstance(size, Const):
            return Const(capital * size.value)
        if isinstance(size, Binary) and size.op == "*":
            return Binary("*", Simulator._times_capital(size.left, capital), size.right)
        return Binary("*", Const(capital), size)

    def _exit_condition(self, block: Exit) -> np.ndarray:
        """
        An Exit's `when`, read only on the last bar of each `every` period.
        """
        if any(isinstance(n, PositionValue) for n in block.when.nodes()):
            raise NotImplementedError(f"{block.label()}(when=...) over position values is not built in the engine yet")

        def compute() -> np.ndarray:
            cond = self._full(block.when, np.bool_)
            if block.every is not None:
                cond = cond & self.data.closes_of(self._length_ns(block.every))[None, :]
            return np.ascontiguousarray(cond.T)

        return self._cached("exit", (block,), compute)

    def _take_by_adds(self, block: Take, n_adds: int) -> np.ndarray:
        """
        Take prices written as position.avg_price times a number, one per number of adds filled. The last one also
        serves more adds.
        """
        prices = block.prices()
        if len(prices) > n_adds + 1:
            raise ValueError(f"Take has {len(prices)} prices, but a ladder with {n_adds} adds reads at most {n_adds + 1}")  # fmt: skip
        table = np.ones(n_adds + 1)
        for k in range(n_adds + 1):
            value, factor = self._position_times(prices[min(k, len(prices) - 1)])
            if value.name != "avg_price":
                raise NotImplementedError(f"Take(price=position.{value.name} ...): position.avg_price is built so far")
            table[k] = factor
        return table

    def _position_times(self, price: Expr) -> tuple[PositionValue, float]:
        """
        Splits a price written as a position value, or a position value times a number, into (the value, the number).
        """
        if isinstance(price, PositionValue):
            return price, 1.0
        if isinstance(price, Binary) and price.op == "*":
            for value, factor in ((price.left, price.right), (price.right, price.left)):
                if isinstance(value, PositionValue) and not any(isinstance(n, PositionValue) for n in factor.nodes()):
                    v = factor.evaluate(self.data)
                    if np.ndim(v) != 0:
                        raise NotImplementedError(f"Take(price={price!r}): multipliers that vary by symbol or bar are not built yet")  # fmt: skip
                    return value, float(v)
        raise NotImplementedError(f"Take(price={price!r}): only a position value times a number is built yet")

    def _rows(self, name: str, a: np.ndarray) -> np.ndarray:
        """
        A (symbols, bars) array of the data laid out as the engine reads it: (bars, symbols), with a bar's symbols side
        by side in memory.
        """
        return self._cached(name, (a,), lambda: np.ascontiguousarray(a.T))

    def _evaluation(self, strategy: Strategy, offsets: np.ndarray, first: int) -> Evaluation:
        """
        What the strategy's expressions are evaluated on. One Evaluation is made per universe and decision time and
        kept. A strategy on an Evaluation already made adds its indicators to it.
        """
        s = self.settings
        indicators = tuple({id(n): n for e in strategy.expressions() for n in e.nodes() if isinstance(n, (QubxIndicator, Qubx, QubxOutput))}.values())  # fmt: skip
        if strategy.universe is not None and any(
            isinstance(n, (QubxIndicator, Qubx, Age)) for n in strategy.universe.nodes()
        ):
            raise NotImplementedError("a universe over values read at decisions is not built yet")
        key = ("evaluation", id(strategy.universe))
        if key in self._cache:
            sources, ev = self._cache[key]
            ev.need(indicators)
            self._cache[key] = ((*sources, *indicators), ev)
        else:
            universe = np.ones((self.data.n_symbols, self.data.bars), dtype=np.bool_)
            if strategy.universe is not None:
                universe = np.broadcast_to(np.asarray(strategy.universe.evaluate(self.data), dtype=np.bool_), universe.shape)  # fmt: skip
            ev = Evaluation(
                self.data, universe, first, tuple(self.data.symbols.index(c) for c in s.instruments), offsets,
                self._universe_at(strategy), self._warmup_ns(), self._decide_at(), indicators,
            )  # fmt: skip
            self._cache[key] = ((strategy.universe, *indicators), ev)
        return self._cache[key][1]

    def _cached(self, kind: str, sources: tuple, compute) -> np.ndarray:
        # - keyed by the ids of the source objects and of the evaluation. The sources are stored with the value, so no
        # - id is reused.
        key = (kind, id(self._ev), *(id(x) for x in sources))
        if key not in self._cache:
            self._cache[key] = (sources, compute())
        return self._cache[key][1]

    def _full(self, expr: Expr, dtype: Any) -> np.ndarray:
        """
        Evaluates an expression into a (symbols, bars) array of `dtype`.
        """
        value = np.asarray(self._ev.value(expr, keep=True))
        if value.dtype != dtype:
            if dtype == np.bool_ and value.dtype != np.bool_:
                raise TypeError(f"{expr!r} gives {value.dtype}, a true / false value is needed")
            value = value.astype(dtype)
        shape = (self.data.n_symbols, self.data.bars)
        return np.ascontiguousarray(np.broadcast_to(value, shape))

    def _bars(self, length: str) -> int:
        """
        Converts a length of time into a whole number of the data's bars.
        """
        n, rest = divmod(self._length_ns(length), self.data.bar_ns)
        if rest:
            raise ValueError(f"{length!r} is not a whole number of the data's bars")
        return int(n)

    @staticmethod
    def _length_ns(length: str) -> int:
        """
        Converts a length of time in Qubx's timeframe notation ("5s", "1min", "72h", "5d") into ns.
        """
        ns = int(convert_tf_str_td64(length) // np.timedelta64(1, "ns"))
        if ns < 0 or (ns == 0 and not length.strip().startswith("0")):
            raise ValueError(f"cannot read the length of time {length!r}: write it as Qubx does, e.g. '72h'")
        return ns

    @staticmethod
    def _time(when: str) -> int:
        return int(pd.Timestamp(when).value)
