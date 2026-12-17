"""
A strategy is a chain of steps joined by `>>`, read left to right. It is the only way to write one.

Example:
    universe = exchanges.perps("BINANCE.UM")[["BTCUSDT", "ETHUSDT"]]
    c = universe.close
    universe >> entry_by(market(cross * FixedRisk(0.01)))
    >> exit_by(by_side(long=stop(position.open_price - 0.03 * c), short=stop(position.open_price + 0.03 * c)))
    >> costs(universe.fees(maker=0.0002, taker=0.0005) + funding())

The chain gives the slots the engine reads (jet.slots.Slots). docs/chain.md lists the steps and the order they come in.
"""

import dataclasses
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from jet.lengths import Length
from jet.execution import Ladder, Limit, Market, Pairs, Stops, Tactic
from jet.expressions import Expr, PositionValue
from jet.portfolio import Costs, Funding
from jet.risk import BySide, Exit, Risk, Stop, Take, TimeExit
from jet.schedules import Times
from jet.sets import Instruments
from jet.slots import Slots
from jet.steps import Step
from jet.universe import Top


@dataclass(eq=False)
class Perps(Step):
    """
    The venue's perpetuals quoted in `quote`: the symbols a `top` ranks. Written `perps("BINANCE.UM")`.

    Without a `top`, the strategy trades every symbol of the data.
    """

    venue: str  # - exchange as named in Qubx's lookup, e.g. "BINANCE.UM"
    quote: str = "USDT"  # - quote currency of the perpetuals

    called = "perps"
    stage = Step.VENUE


@dataclass(eq=False)
class Universe(Step):
    """
    The rows the strategy trades: a set of instruments or a true / false value over one, e.g. U[["BTCUSDT"]] or
    (cap.rank(desc=True) <= 10).at("@00:00:30"). Starts a chain: `universe >> entry_by(...)`.
    """

    rows: Expr  # - the set, or a true / false value over a set

    called = "universe"
    stage = Step.UNIVERSE


@dataclass(eq=False)
class At(Step):
    """
    Times of the entry decisions, in Qubx's schedule format. Written `at("8h +1s")`, `at("@00:00:01", "@08:00:01")`
    (several specs for irregular times: Qubx's process_schedule_spec keeps only the last time of a list).

    Where a time falls in its bar, by `after`:

      1. None: just after the bar's open, before its first update (Qubx's 5 s delay by default), after the bar's
         funding records up to that time. It reads the bar before, the last one finished. A time at a bar's last
         second is that bar's own decision. Other times raise.
      2. "open": after the bar's first update, reading that bar's open.
      3. "close": at the bar's last second, reading the whole bar.

    Without `at`, entries act at every bar's decision. The exits keep deciding at every bar's last second.

    With `tz`, the times are read on that clock: `at("@07:00:00", tz="America/New_York")`, or a zone shifted by whole
    hours, `tz="America/New_York+7h"` (jet.schedules.Times.zone).
    """

    times: tuple[str, ...]  # - schedule specs, e.g. "8h +1s", "@09:30", "00:00:01" (UTC unless tz is given)
    after: str | None = None  # - None, "open" or "close": where in its bar a time is decided
    tz: str | None = None  # - the clock the times are read on, e.g. "America/New_York" (None: UTC)

    called = "at"
    stage = Step.AT

    AFTER = (None, "open", "close")  # - the points in a bar a decision can be at

    def __post_init__(self) -> None:
        from jet.schedules import Times

        self.times = tuple(self.times)
        for t in self.times:
            Times.cron(t)
        if self.after not in self.AFTER:
            raise ValueError(f"at(..., after={self.after!r}): None, 'open' or 'close'")
        if self.tz is not None:
            Times.zone(self.tz)

    @classmethod
    def of(cls, *times: str, after: str | None = None, tz: str | None = None) -> "At":
        return cls(times, after, tz)


@dataclass(eq=False)
class EntryBy(Step):
    """
    How positions are opened: an execution tactic, holding its own signal and sizing. Written
    `entry_by(market(cross * FixedRisk(0.01)))` or `entry_by(ladder(dip, size=0.004, ...), max_entries=4)`.

    With `rank_by`, when more symbols may enter than there are free places, those of the highest rank enter first.
    """

    tactic: Tactic  # - ladder(...), market(...), limit(...) or stops(...)
    # - most symbols held at once (None for no limit); with `per`, most entries in each period (stops so far)
    max_entries: int | None = None
    rank_by: Any = None  # - order in which symbols take the free places, highest first, e.g. atr / close
    per: Any = None  # - with max_entries, the period entries are counted in, e.g. "1d" (None: positions at once)
    unique_legs: bool = False  # - pairs(...): no row in two pairs (canvas E36)

    called = "entry_by"
    stage = Step.ENTRY

    def __post_init__(self) -> None:
        if not isinstance(self.tactic, Tactic):
            raise TypeError(f"entry_by reads ladder(...), market(...) or limit(...), not {type(self.tactic).__name__}")  # fmt: skip
        self.per = Length.of(self.per)
        if self.per is not None and self.max_entries is None:
            raise ValueError("entry_by(..., per=...) counts max_entries per period: give max_entries= too")
        if self.rank_by is not None:
            self.rank_by = Expr.wrap(self.rank_by)
            PositionValue.refuse(self.rank_by, "entry_by(rank_by=...)")


@dataclass(eq=False)
class Hedge(Step):
    """
    A hedge of every leg the entries open: the same dollars times `ratio` the other way on one row, opened with the leg
    and closed with it. Written `hedge(U["BTCUSDT"], ratio=1.0)` after entry_by.

      1. When an entry sets a leg's target, the leg's hedge is -ratio x the target's dollars at the entry's quote / the
         row's quote mid, kept until the leg closes or gets a new target.
      2. At each decision the row is traded to the sum of the legs' hedges, in one market order after the legs', as
         Qubx's set_target_position sends it.
      3. The row itself is left out of the entries and the exits.

    With a ratio that is an expression, `hedge(U["BTCUSDT"], ratio=x, at="1h -1s")`: at each time of `at` the row is
    traded to -x x the legs' dollars now (each leg's quantity x its quote mid) / the row's quote mid, after the legs'
    orders; x is read on the row at that decision, and where it is NaN the row is left as it is. With `at`, the row is
    traded only at its times (each must be a bar's last second); without it, at every decision. With `per="equity"`, the
    row goes to -x x the equity at that time / its quote mid instead (a number ratio is then read as a constant x).

    Built with market(...).
    """

    rows: Any  # - the row hedging the legs, a set of one symbol, e.g. U["BTCUSDT"]
    # - the hedge's dollars per dollar of a leg: a number, fixed for each leg at its entry; or an expression, read at
    # - each time the row is traded and applied to the legs' dollars then
    ratio: Any = 1.0
    at: str | None = None  # - the times the row is traded, in Qubx's schedule format (None: every decision)
    per: str = "legs"  # - what the ratio multiplies: "legs", the legs' dollars; "equity", the equity

    called = "hedge"
    stage = Step.HEDGE

    def __post_init__(self) -> None:
        if self.per not in ("legs", "equity"):
            raise ValueError(f"hedge(per={self.per!r}): \"legs\" (the legs' dollars) or \"equity\"")
        if not isinstance(self.ratio, (int, float)) or self.per == "equity":
            self.ratio = Expr.wrap(self.ratio)
            PositionValue.refuse(self.ratio, "hedge(ratio=...)")
        if self.at is not None:
            Times.cron(self.at)

    def varying(self) -> bool:
        """
        True when the ratio is an expression, read at each time the row is traded.
        """
        return isinstance(self.ratio, Expr)

    def symbol(self) -> str:
        names = self.rows.known() if isinstance(self.rows, Instruments) else None
        if not names or len(names) != 1:
            raise ValueError(f"hedge({self.rows!r}): one row, e.g. U[\"BTCUSDT\"]")
        return next(iter(names))


@dataclass(eq=False)
class ExitBy(Step):
    """
    The exits that close open positions, joined with `|`: whichever triggers first acts. Written
    `exit_by(take(...) | after("5d"))`.
    """

    exits: Any  # - one exit, or several joined with |

    called = "exit_by"
    stage = Step.EXIT

    def __post_init__(self) -> None:
        self.exits = Risk.of(self.exits)


@dataclass(eq=False)
class CostsStep(Step):
    """
    The fees and funding charged to the strategy. Written `costs(U.fees(maker=0.0002, taker=0.0005) + funding())`.
    """

    costs: Any  # - Fees, Funding or both added

    called = "costs"
    stage = Step.COSTS

    def __post_init__(self) -> None:
        self.costs = Costs.of(self.costs)


@dataclass(eq=False)
class Chain:
    """
    A strategy as steps in order.

      1. `a >> b` adds step `b`. A step that can't come there raises an error naming the order.
      2. `with_(...)` gives a variant with steps, the tactic or their arguments changed, e.g. `chain.with_(size=...)`.
      3. A step, the tactic, or an argument of one of them is read as an attribute: `chain.top`, `chain.ladder`,
         `chain.size` for the ladder's size.
      4. `entries`: where a ladder's entry condition may open a position (Slots.entries).
    """

    steps: tuple[Step, ...]  # - the steps, in the order written

    def __rshift__(self, step: Step) -> "Chain":
        order = ", ".join(s.called for s in sorted(Step.__subclasses__(), key=lambda s: s.stage))
        if not isinstance(step, Step):
            raise TypeError(f"{step!r} is not a step of a chain: {order}")
        last = self.steps[-1]
        if step.stage <= last.stage:
            raise TypeError(f"{step.called} can't follow {last.called}: a chain goes {order}, each once")
        if step.stage > Step.ENTRY and not any(s.stage == Step.ENTRY for s in self.steps):
            raise TypeError(f"{step.called} comes after entry_by(...)")
        match step:
            case Top():
                step = self._on_venue(step)
        return Chain(self.steps + (step,))

    def with_(self, **changes: Any) -> "Chain":
        """
        A variant of the chain.

          1. A step's or the tactic's name replaces it, e.g. `with_(top=top(20, by=MarketCap(stamps=7)))`.
          2. Any other name is an argument of the one step or tactic that has it, e.g. `with_(size=0.005)`.

        The steps not changed are the same objects, so a variant shares their values with the chain.
        """
        steps = list(self.steps)
        for name, value in changes.items():
            part = Chain(tuple(steps))._part(name)
            new = value if part.called == name else dataclasses.replace(part, **{name: value})
            match part:
                case Tactic():
                    i = next(i for i, s in enumerate(steps) if isinstance(s, EntryBy))
                    steps[i] = dataclasses.replace(steps[i], tactic=new)
                case _:
                    # - by identity: a Top is an expression, whose == builds a comparison
                    steps[next(i for i, s in enumerate(steps) if s is part)] = new
        chain = Chain((steps[0],))
        for step in steps[1:]:
            chain = chain >> step
        return chain

    def __getattr__(self, name: str) -> Any:
        # - a step or the tactic by its name (chain.top, chain.ladder), or an argument of the one that has it (chain.size)
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            part = self._part(name)
        except AttributeError:
            # - a field read off the chain's universe: chain.close
            universe = self.slots_universe()
            if universe is not None:
                return getattr(universe, name)
            raise
        return part if part.called == name else getattr(part, name)

    def slots_universe(self) -> Expr | None:
        """
        The chain's universe: its top or universe step's rows (None without one).
        """
        for s in self.steps:
            match s:
                case Top():
                    return s
                case Universe(rows=rows):
                    return rows
        return None

    @property
    def entries(self) -> Expr:
        return self.slots.entries

    @cached_property
    def slots(self) -> Slots:
        """
        The slots the engine reads.
        """
        steps = {s.called: s for s in self.steps}
        if "entry_by" not in steps:
            raise ValueError("a chain needs entry_by(ladder(...), market(...) or limit(...))")
        return Slots(
            universe=self.slots_universe(),
            at=steps.get("at"),
            execution=steps["entry_by"].tactic,
            risk=steps["exit_by"].exits if "exit_by" in steps else None,
            max_entries=steps["entry_by"].max_entries,
            rank_by=steps["entry_by"].rank_by,
            per=steps["entry_by"].per,
            unique_legs=steps["entry_by"].unique_legs,
            costs=steps["costs"].costs if "costs" in steps else None,
            hedge=steps.get("hedge"),
        )

    def _part(self, name: str) -> Step | Tactic:
        # - the step or tactic called `name`, else the one with an argument named `name`
        parts = [*self.steps, *(s.tactic for s in self.steps if isinstance(s, EntryBy))]
        named = [p for p in parts if p.called == name]
        if named:
            return named[0]
        found = [p for p in parts if any(f.name == name and f.init for f in dataclasses.fields(p))]
        if len(found) != 1:
            where = ", ".join(p.called for p in found) or "no step"
            raise AttributeError(f"{name!r} is an argument of {where}: name the step instead, e.g. with_({found[0].called if found else 'top'}=...)")  # fmt: skip
        return found[0]

    def _on_venue(self, step: Top) -> Top:
        # - a top ranks the perpetuals of the chain's perps
        venue = next((s for s in self.steps if isinstance(s, Perps)), None)
        if venue is None or (step.venue, step.quote) == (venue.venue, venue.quote):
            return step
        return dataclasses.replace(step, venue=venue.venue, quote=venue.quote)


# - the names a chain is written with
perps, top, at, entry_by, hedge, exit_by, costs = Perps, Top, At.of, EntryBy, Hedge, ExitBy, CostsStep
ladder, market, limit, stops, pairs = Ladder, Market, Limit, Stops, Pairs
take, stop, after, when, by_side = Take, Stop, TimeExit, Exit, BySide
funding = Funding
