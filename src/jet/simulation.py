"""
Runs strategies. A strategy's expressions are evaluated on the data into plain arrays, then the engine runs bar by
bar.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from jet.data import MarketData
from jet.engine.core import Engine, RunInputs
from jet.engine.exchange import Bars, FundingRecords, Venue
from jet.evaluation import Evaluation
from jet.expressions import Age, Expr, PositionValue
from jet.indicators import Qubx, QubxOutput, TakerImbalance
from jet.lengths import Length
from jet.result import Result
from jet.risk import Exit, TimeExit
from jet.strategy import Strategy
from jet.universe import Top


@dataclass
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
    warmup: Length | None = None
    # - delay of a bar's first update after its open, and of its last update before its end (Qubx uses 5s on 1m bars)
    indent: Length = "5s"

    def __post_init__(self) -> None:
        self.warmup = Length.of(self.warmup)
        self.indent = Length.of(self.indent)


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
        # - each strategy's indicators are registered before the first run, so the values they share are computed in
        # - one pass
        for strategy in by_name.values() if by_name else strategies:
            sim.evaluation(strategy)
        if by_name:
            return {name: sim.run(s) for name, s in by_name.items()}
        runs = [sim.run(s) for s in strategies]
        return runs[0] if len(runs) == 1 else runs

    def inputs(self, strategy: Strategy) -> RunInputs:
        """
        Evaluates the strategy on the data into the inputs the engine reads.
        """
        data, s = self.data, self.settings
        if strategy.schedule is not None and strategy.schedule.ns != data.bar_ns:
            raise NotImplementedError(
                f"schedule {strategy.schedule!r} differs from the data's bars; only equal is built"
            )
        self._ev = self.evaluation(strategy)
        tactic = strategy.execution
        if tactic is None:
            raise ValueError("the strategy has no `execution`: Ladder, Market or Limit")
        rules = tactic.rules(self, strategy)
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
                data.grid,
                *(self._rows(k, getattr(data, k)) for k in ("open", "high", "low", "close")),
                self._ev.offsets,
                self._ev.first,
            ),  # fmt: skip
            venue=Venue.of(
                data.tick_size, data.lot_size, data.min_size, data.min_notional, costs.fees.maker, costs.fees.taker
            ),
            funding=funding,
            tactic=tactic,
            rules=rules,
            capital=s.capital,
            start_symbols=np.array([data.symbols.index(c) for c in s.instruments], dtype=np.int64),
            universe_slot=int((self._ev.offsets <= self._universe_at(strategy)).sum()),
            universe_changes=np.concatenate([[True], (rules.universe[1:] != rules.universe[:-1]).any(axis=1)]),
            warmup=self._warmup_ns(),
            decide_at=self.decide_at(),
            decide_on=(data.grid < stop) & tactic.acts_on(rules),
        )

    def exit_arrays(self, blocks: list[tuple[Any, tuple[int, int]]]) -> dict[str, np.ndarray]:
        """
        TimeExit and Exit blocks of `blocks` as the arrays the engine's risk checks read (jet.engine.risk).

          1. `blocks` are risk blocks with their sides, as `Risk.sides` gives them. Other kinds of block are left out.
          2. TimeExit blocks closing part of the position come first, then those closing all of it, each in the order
             written.
        """
        data = self.data
        times = sorted(((b, x) for b, x in blocks if isinstance(b, TimeExit)), key=lambda bx: bx[0].part >= 1.0)
        exits = [(b, x) for b, x in blocks if isinstance(b, Exit)]
        return dict(
            time_after=np.array([b.after.ns for b, _ in times], dtype=np.int64),
            time_part=np.array([b.part for b, _ in times], dtype=np.float64),
            time_side=np.array([x for _, x in times], dtype=np.int64).reshape(len(times), 2),
            exit_when=np.array([self._exit_condition(b) for b, _ in exits], dtype=np.bool_).reshape(
                len(exits), data.bars, data.n_symbols
            ),  # fmt: skip
            exit_block=np.array([0 if b.block_entry is None else b.block_entry.ns for b, _ in exits], dtype=np.int64),
            exit_side=np.array([x for _, x in exits], dtype=np.int64).reshape(len(exits), 2),
        )

    def universe_rows(self, strategy: Strategy) -> np.ndarray:
        return self.cached("universe", (strategy.universe,), lambda: self._universe(strategy.universe).T.copy())

    def _warmup_ns(self) -> int:
        # - Qubx's default when none is given (qubx.backtester.utils._get_default_warmup_period)
        w = self.settings.warmup
        if w is not None:
            return w.ns
        bar = self.data.bar_ns
        return (5 if bar < 3600 * self.SECOND else 2) * bar

    def decide_at(self) -> int:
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

    def _exit_condition(self, block: Exit) -> np.ndarray:
        """
        An Exit's `when`, read only on the last bar of each `every` period.
        """
        if any(isinstance(n, PositionValue) for n in block.when.nodes()):
            raise NotImplementedError(f"{block.label()}(when=...) over position values is not built in the engine yet")

        def compute() -> np.ndarray:
            cond = self.full(block.when, np.bool_)
            if block.every is not None:
                cond = cond & self.data.closes_of(block.every.ns)[None, :]
            return np.ascontiguousarray(cond.T)

        return self.cached("exit", (block,), compute)

    def _rows(self, name: str, a: np.ndarray) -> np.ndarray:
        """
        A (symbols, bars) array of the data laid out as the engine reads it: (bars, symbols), with a bar's symbols side
        by side in memory.
        """
        return self.cached(name, (a,), lambda: np.ascontiguousarray(a.T))

    def evaluation(self, strategy: Strategy) -> Evaluation:
        """
        What the strategy's expressions are evaluated on. One Evaluation is made per universe and decision time and
        kept. A strategy on an Evaluation already made adds its indicators to it.
        """
        s, data = self.settings, self.data
        offsets = np.array(Bars.update_offsets(data.bar_ns, s.indent.ns // self.SECOND), dtype=np.int64)
        first = 0 if s.start is None else data.position_of(self._time(s.start))
        indicators = tuple({id(n): n for e in strategy.expressions() for n in e.nodes() if isinstance(n, (Qubx, QubxOutput, TakerImbalance))}.values())  # fmt: skip
        if strategy.universe is not None and any(
            isinstance(n, (Qubx, TakerImbalance, Age)) for n in strategy.universe.nodes()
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
                self._universe_at(strategy), self._warmup_ns(), self.decide_at(), indicators,
            )  # fmt: skip
            self._cache[key] = ((strategy.universe, *indicators), ev)
        return self._cache[key][1]

    def cached(self, kind: str, sources: tuple, compute) -> np.ndarray:
        # - keyed by the ids of the source objects and of the evaluation. The sources are stored with the value, so no
        # - id is reused.
        key = (kind, id(self._ev), *(id(x) for x in sources))
        if key not in self._cache:
            self._cache[key] = (sources, compute())
        return self._cache[key][1]

    def full(self, expr: Expr, dtype: Any) -> np.ndarray:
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

    @staticmethod
    def _time(when: str) -> int:
        return int(pd.Timestamp(when).value)
