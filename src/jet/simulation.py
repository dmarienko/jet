"""
Runs strategies. A strategy's expressions are evaluated on the data into plain arrays, then the engine runs bar by
bar.
"""

import dataclasses
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from jet.chain import Chain
from jet.data import MarketData
from jet.engine.core import Engine, EngineOutput, RunInputs
from jet.engine.exchange import Bars, Fill, FundingRecords, Venue
from jet.evaluation import BeforeOpenView, Evaluation, OpenView
from jet.expressions import Age, Binary, Const, Expr, IfHasPosition, PositionValue
from jet.indicators import Qubx, QubxOutput, TakerImbalance
from jet.lengths import Length
from jet.result import Result, Results
from jet.risk import Exit, TimeExit
from jet.runvalues import Held
from jet.schedules import Times
from jet.sets import Dated, Instruments
from jet.slots import Slots
from jet.steps import Step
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
    # - starting cash: one account, or one account per exchange of the rows, e.g. {"BINANCE.UM": 50_000,
    # - "HYPERLIQUID.F": 50_000}, each row's fees and funding booked to its exchange's account
    capital: float | dict[str, float] = 1_000_000.0
    # - symbols in the universe at the start, before its first change (Qubx's simulate(instruments=...))
    instruments: tuple[str, ...] = ()
    # - history a symbol's series starts with when the symbol joins the universe (None: Qubx's default, 5 bars below 1h,
    # - else 2)
    warmup: Length | None = None
    # - delay of a bar's first update after its open, and of its last update before its end (Qubx uses 5s on 1m bars)
    indent: Length = "5s"
    # - transfers between the accounts of a capital per exchange, as a strategy's Qubx backtest makes them:
    # - dict(every="1h", imbalance=0.3, min_amount=15) (None: none)
    transfers: dict | None = None

    TRANSFER_KEYS = ("every", "imbalance", "min_amount")

    def __post_init__(self) -> None:
        self.warmup = Length.of(self.warmup)
        self.indent = Length.of(self.indent)
        if self.transfers is not None:
            if not isinstance(self.capital, dict):
                raise ValueError("SimulationSettings(transfers=...) moves cash between accounts: give capital per exchange, e.g. capital={'BINANCE.UM': 50_000, 'HYPERLIQUID.F': 50_000}")  # fmt: skip
            if set(self.transfers) != set(self.TRANSFER_KEYS):
                raise ValueError(f"SimulationSettings(transfers=...) takes {', '.join(self.TRANSFER_KEYS)}, e.g. dict(every='1h', imbalance=0.3, min_amount=15); got {sorted(self.transfers)}")  # fmt: skip

    @property
    def total_capital(self) -> float:
        """
        The starting cash of all accounts.
        """
        return float(sum(self.capital.values())) if isinstance(self.capital, dict) else float(self.capital)

    def accounts(self, data: Any) -> tuple[np.ndarray, np.ndarray | None]:
        """
        The starting cash of each account and each row's account (None: one account for every row).
        """
        if not isinstance(self.capital, dict):
            return np.array([float(self.capital)]), None
        names = list(self.capital)
        venues = [e for e, _ in data.row_pairs()]
        missing = sorted({str(e) for e in venues if e not in self.capital})
        if missing:
            raise ValueError(f"SimulationSettings(capital=...) has no account for the rows' exchanges {missing}")
        return np.array([float(self.capital[e]) for e in names]), np.array([names.index(e) for e in venues], dtype=np.int64)  # fmt: skip


class Simulator:
    """
    Runs strategies on one MarketData.

    Values a strategy shares with an earlier run on the same simulator are evaluated once. Shared values come from the
    same expression objects, as strategy.replace(...) keeps them.

    On daily bars of rows with a session calendar (stocks on "XNAS"), the runs read the sessions laid end to end, so
    that a length in days counts sessions and no decision falls on a day without a session:

      1. Bar i of the runs is the i-th session of the data, stamped `first session + i days`.
      2. `start` and `stop` are read as the first session on or after them.
      3. Results are on the data's own bars: fills on their session's date, equity held over days with no session.
      4. Lengths other than days, and values read at times or dates, raise an error there (`_session_checks`).
    """

    data: MarketData  # - market data the runs read: the data given, or its sessions laid end to end (below)
    real: MarketData  # - the data as given; results are on its bars
    # - on daily bars of a session calendar (MarketData.sessions): the index in `real` of each bar of `data`, else None
    at_sessions: np.ndarray | None
    settings: SimulationSettings  # - start, stop, capital and the other run settings
    engine: Engine  # - numba engine the runs go through
    _ev: Evaluation | None  # - evaluation of the strategy being run (None before the first run)
    # - computed values keyed by the ids of their sources, which are kept so no id is reused
    _cache: dict[tuple, tuple[tuple, Any]]

    SECOND = 1_000_000_000  # - one second in ns

    def __init__(self, data: MarketData, settings: SimulationSettings | None = None) -> None:
        self.real, self.data, self.at_sessions = data, data, None
        if data.sessions() is not None:
            self.data, self.at_sessions = data.on_sessions()
        self.settings = settings or SimulationSettings()
        self.engine = Engine()
        self._ev = None
        self._cache = {}

    def run(self, strategy: Chain | Step | Slots) -> Result:
        x = self.inputs(strategy)
        out, first = self.engine.run(x), x.bars.first
        if self.at_sessions is not None:
            out, first = self._on_real_bars(out), int(self.at_sessions[first])
        accounts = list(self.settings.capital) if isinstance(self.settings.capital, dict) else None
        return Result(self.real, out, self.settings.total_capital, first, x.venue.maker, x.venue.taker, x.bars.offsets, accounts)  # fmt: skip

    @classmethod
    def simulate(cls, data: MarketData, *strategies: Chain | Step, **named: Any) -> Result | Results:
        """
        Runs strategies (chains) on one new Simulator of the data with these settings, so values they share are
        evaluated once.

          1. `simulate(data, chain, **settings)` returns the strategy's Result.
          2. `simulate(data, chain, variant, ...)` returns the Results by position: runs[0], runs[1], ...
          3. `simulate(data, a=chain, b=variant, ...)` returns the Results by name: a dict with Qubx's reports over
             all of them (`tearsheet()`, `monthly_returns_table()`, `pnl_by_symbols()`, `to_qubx()`).

        The other arguments are SimulationSettings fields. To share values across calls, keep a
        `Simulator(data, SimulationSettings(...))` and call its `run`.
        """
        by_name = {k: v for k, v in named.items() if isinstance(v, (Chain, Step))}
        if strategies and by_name:
            raise TypeError("give the strategies either all by position or all by name")
        settings = SimulationSettings(**{k: v for k, v in named.items() if k not in by_name})
        sim = cls(data, settings)
        # - each strategy's indicators are registered before the first run, so the values they share are computed in
        # - one pass
        for strategy in by_name.values() if by_name else strategies:
            sim.evaluation(strategy)
        if by_name:
            return Results({name: sim.run(s) for name, s in by_name.items()})
        runs = [sim.run(s) for s in strategies]
        return runs[0] if len(runs) == 1 else Results({str(i): run for i, run in enumerate(runs)})

    def inputs(self, strategy: Chain | Step | Slots) -> RunInputs:
        """
        Evaluates the strategy (a chain, or the slots it gives) on the data into the inputs the engine reads.
        """
        strategy = self.slots_of(strategy)
        data, s = self.data, self.settings
        if strategy.schedule is not None and strategy.schedule.ns != data.bar_ns:
            raise NotImplementedError(
                f"schedule {strategy.schedule!r} differs from the data's bars; only equal is built"
            )
        self._calendar_days(strategy)
        self._session_checks(strategy)
        self._ev = self.evaluation(strategy)
        tactic = strategy.execution
        if tactic is None:
            raise ValueError("the strategy has no `execution`: Ladder, Market or Limit")
        if strategy.hedge is not None and not tactic.hedges:
            raise NotImplementedError(f"hedge(...) is built with market(...) so far, not {tactic.called}(...)")
        rules = tactic.rules(self, strategy)
        stop = data.grid[-1] + 1 if s.stop is None else self._time(s.stop)
        open_at, open_on, enter_on, after_at, after_on = self._entry_decisions(strategy, stop)
        open_rules = rules
        view = BeforeOpenView(self._ev, open_at)
        if open_on.any() and any(view.differs(e) for e in strategy.expressions()):
            # - the same rules on values as a decision just after a bar's open reads them: records, held values and sets
            # - as of its time
            whole, self._ev = self._ev, view
            try:
                open_rules = tactic.rules(self, strategy)
            finally:
                self._ev = whole
        if after_on.any():
            # - the same rules on values as a decision just after a bar's first update reads them
            whole, self._ev = self._ev, OpenView(self._ev, after_at)
            try:
                open_rules = tactic.rules(self, strategy)
            finally:
                self._ev = whole
        costs = strategy.costs
        if costs.funding and data.funding is None:
            raise ValueError(
                "costs include Funding but the data has no funding rates (load(..., funding=True) reads them)"
            )
        none = np.zeros(0, dtype=np.int64)
        funding = self._funding() if costs.funding else FundingRecords(none, none, none, np.zeros(0))
        decide_on = (data.grid < stop) & tactic.acts_on(rules)
        return RunInputs(
            bars=Bars(
                data.grid,
                *(self._rows(k, getattr(data, k)) for k in ("open", "high", "low", "close")),
                self._ev.offsets,
                self._ev.first,
            ),  # fmt: skip
            venue=Venue.of(data.tick_size, data.lot_size, data.min_size, data.min_notional, *costs.rates(data)),
            funding=funding,
            tactic=tactic,
            rules=rules,
            capital=self.settings.accounts(data)[0],
            account=self.settings.accounts(data)[1],
            transfer_every=0 if s.transfers is None else Length.of(s.transfers["every"]).ns,
            imbalance=0.0 if s.transfers is None else float(s.transfers["imbalance"]),
            min_amount=0.0 if s.transfers is None else float(s.transfers["min_amount"]),
            start_symbols=np.array([data.symbols.index(c) for c in s.instruments], dtype=np.int64),
            universe_slot=int((self._ev.offsets <= self._universe_at(strategy)).sum()),
            universe_at=self._universe_at(strategy),
            universe_changes=np.concatenate([[True], (rules.universe[1:] != rules.universe[:-1]).any(axis=1)]),
            warmup=self._warmup_ns(),
            decide_at=self.decide_at(),
            decide_on=decide_on,
            enter_on=enter_on,
            open_at=open_at,
            open_on=open_on,
            after_at=after_at,
            after_on=after_on,
            open_rules=open_rules,
            close_leaving=int(
                any(
                    isinstance(n, IfHasPosition) and n.policy == "close"
                    for n in (strategy.universe.nodes() if strategy.universe is not None else ())
                )
            ),
        )

    def _calendar_days(self, strategy: Slots) -> None:
        """
        Raises an error for a length in days on intraday rows with a session calendar: "d" there is to count sessions,
        which is not built yet, and would be read as 24 h.
        """
        data = self.data
        if data.bar_ns >= MarketData.DAY_NS:
            return
        rows = [s for s, i in zip(data.symbols, data.instruments()) if i is not None and i.calendar]
        if not rows:
            return
        found = [f"{where}={x.text!r}" for where, x in self._lengths(strategy) if "d" in re.findall(r"[a-z]+", x.text.lower())]  # fmt: skip
        if found:
            raise NotImplementedError(f"{', '.join(sorted(set(found)))}: a length in days on {data.timeframe} bars of rows with a session calendar ({', '.join(rows[:5])}{' ...' if len(rows) > 5 else ''}). Days counted as sessions are not built yet; write the length in hours")  # fmt: skip

    def _lengths(self, strategy: Slots) -> list[tuple[str, Length]]:
        """
        Every Length in the strategy's parts and the parts inside them (by_side's blocks, ...), with where it is
        ("TimeExit.after"), and the warmup setting.
        """
        found, seen = [], set()

        def walk(part: Any) -> None:
            if id(part) in seen:
                return
            seen.add(id(part))
            if isinstance(part, (tuple, list)):
                for x in part:
                    walk(x)
            elif dataclasses.is_dataclass(part) and not isinstance(part, type):
                for f in dataclasses.fields(part):
                    v = getattr(part, f.name, None)
                    if isinstance(v, Length):
                        found.append((f"{type(part).__name__}.{f.name}", v))
                    else:
                        walk(v)

        walk([*(n for e in strategy.expressions() for n in e.nodes()), strategy.execution, strategy.risk])
        if self.settings.warmup is not None:
            found.append(("warmup", self.settings.warmup))
        return found

    def _entry_decisions(self, strategy: Slots, stop: int) -> tuple[int, np.ndarray, np.ndarray, int, np.ndarray]:
        """
        Where entries act, from the chain's `at(...)` (jet.chain.At): (the open decisions' time into the bar, the bars
        with an open decision, the bars whose last-second decision places entries, the after-open decisions' time into
        the bar, the bars with an after-open decision).

          1. Without `at`, entries act at every bar's decision, and there are no open decisions.
          2. after="close": a time marks the last-second decision of the bar it falls in.
          3. after=None: a time at a bar's last second marks that bar's decision; a time before the bar's first update
             marks an open decision on that bar. All such times must fall at one time into the bar.
          4. after="open": a time before the bar's second update marks an after-open decision, right after the first
             update (at the time, or at the first update when the time comes before it).
        """
        data, n = self.data, self.data.bars
        at = strategy.at
        after_at, after_on = -1, np.zeros(n, dtype=np.bool_)
        if at is None:
            return -1, np.zeros(n, dtype=np.bool_), np.ones(n, dtype=np.bool_), after_at, after_on
        first, last = int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1
        fires = np.unique(np.concatenate([Times.between(t, first, last, at.tz) for t in at.times]))
        k = (fires - data.grid[0]) // data.bar_ns
        into = fires - data.grid[k]
        open_at, open_on, enter_on = -1, np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_)
        match at.after:
            case "close":
                enter_on[k] = True
            case "open":
                offsets = self._ev.offsets
                if (into >= offsets[1]).any():
                    raise NotImplementedError(f"at(..., after='open'): {pd.Timestamp(int(fires[into >= offsets[1]][0])).strftime('%H:%M:%S')} comes after the bar's second update; a time before it is built")  # fmt: skip
                at_ = np.maximum(into, offsets[0])
                if len(set(at_.tolist())) > 1:
                    raise NotImplementedError("at(..., after='open'): times at different delays after a bar's open are not built")  # fmt: skip
                if len(at_):
                    after_at = int(at_[0])
                    after_on[k[(fires < stop) & (k > 0)]] = True
            case _:
                enter_on[k[into == self.decide_at()]] = True
                early = into < self._ev.offsets[0]
                if len(set(into[early].tolist())) > 1:
                    raise NotImplementedError("at(...): times at different delays after a bar's open are not built")
                late = ~early & (into != self.decide_at())
                if late.any():
                    raise NotImplementedError(f"at(...): {pd.Timestamp(int(fires[late][0])).strftime('%H:%M:%S')} falls inside a bar after its first update: write after='open' or after='close'")  # fmt: skip
                if early.any():
                    open_at = int(into[early][0])
                    open_on[k[early & (fires < stop)]] = True
        return open_at, open_on, enter_on, after_at, after_on

    def exit_arrays(self, blocks: list[tuple[Any, tuple[int, int]]], positions: bool = False) -> dict[str, np.ndarray]:
        """
        TimeExit and Exit blocks of `blocks` as the arrays the engine's risk checks read (jet.engine.risk).

          1. `blocks` are risk blocks with their sides, as `Risk.sides` gives them. Other kinds of block are left out.
          2. TimeExit blocks closing part of the position come first, then those closing all of it, each in the order
             written.
          3. With `positions`, Exit blocks over position values are left out: the tactic reads them from
             `position_exits`.
        """
        data = self.data
        times = sorted(((b, x) for b, x in blocks if isinstance(b, TimeExit)), key=lambda bx: bx[0].part >= 1.0)
        exits = [(b, x) for b, x in blocks if isinstance(b, Exit) and not (positions and self.reads_position(b.when))]
        return dict(
            time_after=np.array([b.after.ns for b, _ in times], dtype=np.int64),
            time_part=np.array([b.part for b, _ in times], dtype=np.float64),
            time_side=np.array([x for _, x in times], dtype=np.int64).reshape(len(times), 2),
            exit_when=np.array([self._exit_condition(b) for b, _ in exits], dtype=np.bool_).reshape(
                len(exits), data.bars, data.n_symbols
            ),  # fmt: skip
            # - -1 for no block: an entry at the decision where the condition held stays allowed
            exit_block=np.array([-1 if b.block is None else b.block.ns for b, _ in exits], dtype=np.int64),
            exit_side=np.array([x for _, x in exits], dtype=np.int64).reshape(len(exits), 2),
        )

    # - comparisons as position_exits codes them, and each one's mirror (x op y is y mirror x)
    COMPARISONS = {">=": 0, ">": 1, "<=": 2, "<": 3}
    MIRRORED = {">=": "<=", ">": "<", "<=": ">=", "<": ">"}

    def position_exits(self, blocks: list[tuple[Any, tuple[int, int]]]) -> dict[str, np.ndarray]:
        """
        The Exit blocks of `blocks` over position values, as the arrays of Market's rules (jet.engine.market).

        Each is written `x op factor * position.open_price` (or the two sides the other way round), op one of >=, >, <=,
        <, the factor a number, x an expression over market data. Gives x (blocks, bars, symbols), the comparison, the
        factor, the block time and the sides.
        """
        data = self.data
        parts = [(*self._position_condition(b), b, x) for b, x in blocks if isinstance(b, Exit) and self.reads_position(b.when)]  # fmt: skip
        xs = [self.cached("position_x", (x,), lambda x=x: np.ascontiguousarray(self.full(x, np.float64).T)) for x, *_ in parts]  # fmt: skip
        return dict(
            pos_x=np.array(xs, dtype=np.float64).reshape(len(parts), data.bars, data.n_symbols),
            pos_op=np.array([self.COMPARISONS[op] for _, op, *_ in parts], dtype=np.int64),
            pos_factor=np.array([f for _, _, f, *_ in parts], dtype=np.float64),
            pos_block=np.array([-1 if b.block is None else b.block.ns for *_, b, _ in parts], dtype=np.int64),
            pos_side=np.array([x for *_, x in parts], dtype=np.int64).reshape(len(parts), 2),
        )

    def _position_condition(self, block: Exit) -> tuple[Expr, str, float]:
        """
        An Exit's `when` over the open price split into (x, op, factor), read as `x op factor * position.open_price`.
        """
        match block.when:
            case Binary(op=op, left=left, right=right) if op in self.COMPARISONS:
                if (f := self.open_price_factor(right)) is not None and not self.reads_position(left):
                    return left, op, f
                if (f := self.open_price_factor(left)) is not None and not self.reads_position(right):
                    return right, self.MIRRORED[op], f
        raise NotImplementedError(f"{block.label()}({block.when!r}): over position values, x >= factor * position.open_price (or >, <=, <) is built so far")  # fmt: skip

    @staticmethod
    def open_price_factor(e: Expr) -> float | None:
        # - f for `f * position.open_price`, `position.open_price * f` or `position.open_price` (1.0)
        match e:
            case PositionValue(name="open_price"):
                return 1.0
            case Binary(op="*", left=PositionValue(name="open_price"), right=Const(value=f)):
                return float(f)
            case Binary(op="*", left=Const(value=f), right=PositionValue(name="open_price")):
                return float(f)
        return None

    @staticmethod
    def reads_position(e: Expr) -> bool:
        return any(isinstance(n, PositionValue) for n in e.nodes())

    def universe_rows(self, strategy: Slots) -> np.ndarray:
        return self.cached("universe", (strategy.universe,), lambda: self._universe(strategy.universe).T.copy())

    def _warmup_ns(self) -> int:
        # - Qubx's default when none is given (qubx.backtester.utils._get_default_warmup_period)
        w = self.settings.warmup
        if w is not None:
            return w.ns
        bar = self.data.bar_ns
        return (5 if bar < 3600 * self.SECOND else 2) * bar

    def last_second_bars(self, spec: str, called: str) -> np.ndarray:
        """
        The bars whose last-second decision is a time of `spec` (Qubx's schedule format), as true / false per bar. A
        time inside a bar raises: decisions at other times into a bar are not built here.
        """
        data = self.data
        first, last = int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1
        fires = Times.between(spec, first, last)
        k = (fires - data.grid[0]) // data.bar_ns
        inside = fires - data.grid[k] != self.decide_at()
        if inside.any():
            t = pd.Timestamp(int(fires[inside][0])).strftime("%H:%M:%S")
            raise NotImplementedError(f"{called} {spec!r}: {t} falls inside a {data.timeframe} bar; times at a bar's last second are built so far")  # fmt: skip
        on = np.zeros(data.bars, dtype=np.bool_)
        on[k] = True
        return on

    def decide_at(self) -> int:
        # - a decision falls at the last second of its bar, as Qubx's schedule "<timeframe> -1s" fires
        return self.data.bar_ns - self.SECOND

    def _without_delisting(self, strategy: Slots, mask: np.ndarray, first: int) -> np.ndarray:
        """
        The universe without the rows delisted within a day of each universe change, as Qubx's set_universe leaves them
        out (DelistingDetector, delisting_check_days=1).

          1. The changes: the times of the universe's .at(...) schedules, a Top's rebuilds and a dated set's dates, else
             the run's first bar.
          2. A change at time T applies from the bar T falls in until the next change. A row delisted at or before
             T + 1 day is out under it.
          3. Rows with no Instrument, or not delisted, are kept.
        """
        data = self.data
        delisted = np.array([np.nan if i is None or i.delisted_at is None else float(self._ns(i.delisted_at)) for i in data.instruments()])  # fmt: skip
        if np.isnan(delisted).all():
            return mask
        times: list[int] = []
        for n in strategy.universe.nodes():
            match n:
                case Held():
                    times += n.fires(int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1).tolist()
                case Top():
                    times += [t.value for t in n.lists]
                case Dated():
                    times += list(n.times)
        changes = np.unique(np.array(times or [int(data.grid[first])], dtype=np.int64))
        j = np.searchsorted(changes, data.grid + data.bar_ns, side="left") - 1
        when = changes[np.maximum(j, 0)]
        out = ~(delisted[:, None] <= (when + MarketData.DAY_NS)[None, :])
        return np.asarray(mask, dtype=np.bool_) & out

    @staticmethod
    def _ns(t: Any) -> int:
        ts = pd.Timestamp(t)
        return (ts.tz_convert(None) if ts.tzinfo else ts).value

    def _universe_at(self, strategy: Slots) -> int:
        """
        Time into a bar (ns) when a change of the universe applies: a Top's time of day, the time into the bar of an
        .at(schedule), else the bar's open.
        """
        if strategy.universe is None:
            return 0
        times = set()
        for n in strategy.universe.nodes():
            match n:
                case Top():
                    times.add(n.at_ns % self.data.bar_ns)
                case Held():
                    times |= n.offsets(self.data)
        if len(times) > 1:
            raise NotImplementedError("a universe changing at different times into a bar is not built")
        return times.pop() if times else 0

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
        An Exit's `when`, as (bars, symbols).
        """
        if self.reads_position(block.when):
            raise NotImplementedError(f"{block.label()}(when=...) over position values is built with market(...) so far")  # fmt: skip

        def compute() -> np.ndarray:
            return np.ascontiguousarray(self.full(block.when, np.bool_).T)

        return self.cached("exit", (block,), compute)

    def _rows(self, name: str, a: np.ndarray) -> np.ndarray:
        """
        A (symbols, bars) array of the data laid out as the engine reads it: (bars, symbols), with a bar's symbols side
        by side in memory.
        """
        return self.cached(name, (a,), lambda: np.ascontiguousarray(a.T))

    @staticmethod
    def slots_of(strategy: Chain | Step | Slots) -> Slots:
        match strategy:
            case Chain():
                return strategy.slots
            case Step():
                return Chain((strategy,)).slots
            case Slots():
                return strategy
            case _:
                raise TypeError(f"{type(strategy).__name__} is not a strategy: write it as a chain, e.g. top(...) >> entry_by(...) >> ...")  # fmt: skip

    def evaluation(self, strategy: Chain | Step | Slots) -> Evaluation:
        """
        What the strategy's expressions are evaluated on. One Evaluation is made per universe and decision time and
        kept. A strategy on an Evaluation already made adds its indicators to it.
        """
        strategy = self.slots_of(strategy)
        s, data = self.settings, self.data
        offsets = np.array(Bars.update_offsets(data.bar_ns, s.indent.ns // self.SECOND), dtype=np.int64)
        first = 0 if s.start is None else data.position_of(self._time(s.start))
        indicators = tuple({id(n): n for e in strategy.expressions() for n in e.nodes() if isinstance(n, (Qubx, QubxOutput, TakerImbalance))}.values())  # fmt: skip
        if strategy.universe is not None and any(
            isinstance(n, (Qubx, TakerImbalance, Age)) for n in strategy.universe.nodes()
        ):
            raise NotImplementedError("a universe over values read at decisions is not built yet")
        for n in () if strategy.universe is None else strategy.universe.nodes():
            if isinstance(n, IfHasPosition) and n.policy == "wait_for_close":
                raise NotImplementedError("if_has_position_then('wait_for_close') is not built in the engine: 'wait_for_change' (the default) and 'close' are")  # fmt: skip
        key = ("evaluation", id(strategy.universe))
        if key in self._cache:
            sources, ev = self._cache[key]
            ev.need(indicators)
            self._cache[key] = ((*sources, *indicators), ev)
        else:
            universe = np.ones((self.data.n_symbols, self.data.bars), dtype=np.bool_)
            if strategy.universe is not None:
                universe = self._without_delisting(strategy, Instruments.mask_of(self.data, strategy.universe), first)
            ev = Evaluation(
                self.data, universe, first, tuple(self.data.symbols.index(c) for c in s.instruments), offsets,
                self._universe_at(strategy), self._warmup_ns(), self.decide_at(), indicators,
            )  # fmt: skip
            if strategy.universe is not None:
                ev.hold(strategy.universe, universe)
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

    def full_history(self, expr: Expr, dtype: Any) -> np.ndarray:
        """
        As `full`, on each symbol's whole history in the data, not its series from when it joins the universe: a
        Qubx tracker's ctx.ohlc(..., length=n) fetches the bars a series lacks. Read at the decisions the current
        evaluation reads (just after the open, after the first update, or the whole bar).
        """
        key = ("history", id(self.data))
        if key not in self._cache:
            self._cache[key] = ((), Simulator(self.data, SimulationSettings()).evaluation(Slots()))
        whole: Evaluation = self._cache[key][1]
        whole.need(tuple({id(n): n for n in expr.nodes() if isinstance(n, (Qubx, QubxOutput, TakerImbalance))}.values()))  # fmt: skip
        match self._ev:
            case BeforeOpenView():
                view = BeforeOpenView(whole, self._ev.at)
            case OpenView():
                view = OpenView(whole, self._ev.at)
            case _:
                view = whole
        value = np.asarray(view.value(expr), dtype=dtype)
        return np.ascontiguousarray(np.broadcast_to(value, (self.data.n_symbols, self.data.bars)))

    def _time(self, when: str) -> int:
        # - on sessions laid end to end, the first session opening at or after `when`
        t = int(pd.Timestamp(when).value)
        if self.at_sessions is None:
            return t
        i = int(np.searchsorted(self.real.grid[self.at_sessions], t))
        return int(self.data.grid[0] + i * self.data.bar_ns)

    def _real_times(self, t: np.ndarray) -> np.ndarray:
        # - times on sessions laid end to end, on their session's date
        i = (t - self.data.grid[0]) // self.data.bar_ns
        return self.real.grid[self.at_sessions[i]] + (t - self.data.grid[i])

    def _on_real_bars(self, out: EngineOutput) -> EngineOutput:
        """
        A run on sessions laid end to end, on the data's own bars: fill and payment times on their session's date, and
        equity on every bar, held over the days with no session.
        """
        fills, paid = out.fills.copy(), out.funding.copy()
        fills[:, Fill.TIME] = self._real_times(fills[:, Fill.TIME].astype(np.int64))
        paid[:, 0] = self._real_times(paid[:, 0].astype(np.int64))
        equity = np.full(self.real.bars, np.nan)
        equity[self.at_sessions] = out.equity
        equity = pd.Series(equity).ffill().to_numpy()
        return dataclasses.replace(out, fills=fills, funding=paid, equity=equity)

    def _session_checks(self, strategy: Slots) -> None:
        """
        On sessions laid end to end, raises an error for what is not built there: lengths in units other than days, and
        values read at times or dates (schedules and .at(...), at(...) decisions, dated sets, Top, time fields,
        groupings by time, other timeframes, funding and market caps).
        """
        from jet.expressions import Bars as OneSeries
        from jet.expressions import Buckets, Column, Ohlc, Time
        from jet.methods import AlongGroups, BetweenTime, DaysUntil, Quantile
        from jet.schedules import Schedule
        from jet.sets import Dated

        if self.at_sessions is None:
            return
        data, found = self.data, []
        timed = (Held, Schedule, Dated, Top, Time, Buckets, BetweenTime, AlongGroups, DaysUntil, OneSeries)
        for n in {id(n): n for e in strategy.expressions() for n in e.nodes()}.values():
            match n:
                case _ if isinstance(n, timed):
                    found.append(type(n).__name__)
                case Quantile() if n.min_period is not None:
                    found.append("quantile(min_period=...)")
                case Column() | Ohlc() if n.timeframe is not None and Length.of(n.timeframe).ns != data.bar_ns:
                    found.append(f"{n!r}")
                case Column() if n.name in BeforeOpenView.RECORDS:
                    found.append(n.name)
        if strategy.at is not None:
            found.append("at(...)")
        found += [f"{where}={x.text!r}" for where, x in self._lengths(strategy) if x.ns > 0 and set(re.findall(r"[a-z]+", x.text.lower())) != {"d"}]  # fmt: skip
        if found:
            raise NotImplementedError(f"{', '.join(dict.fromkeys(found))}: not built on daily bars of a session calendar ({self.real.calendar_of_rows()}), where lengths are written in days and count sessions")  # fmt: skip
