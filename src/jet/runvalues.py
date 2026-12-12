"""
Values known only while a run goes (the equity, its past values), in expressions with market data, and the code that
computes such an expression at the engine's decisions.

Example (a target held by 24 books, one deciding each hour at :44:59):

    eq, eq_lag = portfolio.equity, portfolio.equity.lag("7d")
    lev = level * eq_lag / eq
    qty = iff(abs(lev) <= 0.4, 0.0, lev) * (eq / 24) / close
    target = sum(qty.at(f"@{h:02d}:44:59", start=0.0) for h in range(24))
    entry_by(limit(target))
"""

import types
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numba import njit

from jet.engine import target as engine
from jet.engine.exchange import equity, set_quotes
from jet.expressions import Binary, Const, Expr, Iff, Unary
from jet.lengths import Length
from jet.schedules import Times

if TYPE_CHECKING:
    from jet.simulation import Simulator
    from jet.slots import Slots


@dataclass(eq=False)
class RunValue(Expr):
    """
    A value of the account at the decision, e.g. portfolio.equity. Not market data: it exists only during a run.
    """

    name: str  # - which value: "equity"

    def evaluate(self, data: Any) -> np.ndarray:
        raise TypeError(f"portfolio.{self.name} is known only during a run: use it in a target, e.g. limit(target)")

    def lag(self, length: str) -> "RunLag":
        return RunLag(self, length)

    def __repr__(self) -> str:
        return f"portfolio.{self.name}"


@dataclass(eq=False)
class RunLag(Expr):
    """
    A run value at the last decision at or before `length` earlier. Before any such decision, its first value.
    """

    x: RunValue  # - the run value
    length: Length  # - how long before the decision, e.g. "7d"

    def __post_init__(self) -> None:
        self.length = Length.of(self.length)

    def evaluate(self, data: Any) -> np.ndarray:
        raise TypeError(f"{self!r} is known only during a run: use it in a target, e.g. limit(target)")

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def __repr__(self) -> str:
        return f"{self.x!r}.lag({self.length.text!r})"


@dataclass(eq=False)
class Held(Expr):
    """
    A value taken at the decisions of a schedule and held between them.

      1. At a decision of `schedule` (Qubx's schedule format, e.g. "@05:44:59" or "1h +44min +59s"), the value is
         taken. A value that is not a number gives no value at that decision, and the last one is kept for later.
      2. Between those decisions it is the last value taken, `start` before the first.
      3. With after="open", a time is taken after its bar's first update, reading that bar's open: the open of the
         09:30 bar, `U.open.at("@09:30", after="open")`.
    """

    x: Expr  # - the value taken
    schedule: str  # - when it is taken, in Qubx's schedule format
    start: float = np.nan  # - the value before the first one taken
    after: str | None = None  # - None: from the last bar closed; "open": after its own bar's first update

    SECOND = 1_000_000_000  # - one second in ns

    def evaluate(self, data: Any) -> np.ndarray:
        """
        The held value over market data alone, on the data's bars:

          1. At a time of the schedule inside bar k, the value is read from the last bar closed by then: bar k when
             the time is the bar's last second (its decision), else bar k - 1. With after="open", from bar k as a
             decision after its first update reads it (jet.evaluation.OpenView: the bar's prices are its open).
          2. From bar k on, the value read is held. A value that is not a number keeps the one before.
          3. Before the first time: `start`, or false for a true / false value.
        """
        v, boolean = self.taken(data)
        held = pd.DataFrame(v.T).ffill().to_numpy().T
        if boolean:
            return np.nan_to_num(held, nan=0.0) != 0
        return np.where(np.isnan(held), self.start, held)

    def taken(self, data: Any) -> tuple[np.ndarray, bool]:
        """
        The values taken at the schedule's times, at the bars they are held from, NaN at the other bars (rows, bars),
        and whether the value is true / false. Methods along time over a held value step at these bars only
        (jet.methods.AlongGroups).
        """
        if TargetCode._reads_run(self.x):
            raise TypeError(f"{self!r} over a run value is computed during a run: use it in a target")
        if self.reads_fine(data):
            return self.taken_fine(data)
        fires = self.fires(int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1)
        since = fires - data.grid[0]
        k = since // data.bar_ns
        read = k if self.after == "open" else np.where(since % data.bar_ns == data.bar_ns - self.SECOND, k, k - 1)
        # - the last time of the schedule inside each bar is the one that counts
        k, read = k[::-1], read[::-1]
        k, first = np.unique(k, return_index=True)
        read = read[first]
        inside = (read >= 0) & (k < data.bars)
        k, read = k[inside], read[inside]
        # - the value only at the bars read (a pooled quantile is costly at every bar)
        v = np.asarray(self.x.values_at(self.opened(data) if self.after == "open" else data, read))
        boolean = v.dtype == np.bool_
        taken = np.full((v.shape[0], data.bars), np.nan)
        taken[:, k] = v
        return taken, boolean

    def reads_fine(self, data: Any) -> bool:
        """
        True when the value reads fields of the data's finer grid (MarketData.fine).
        """
        from jet.expressions import Column

        fine = getattr(data, "fine", None)
        if fine is None:
            return False
        return any(isinstance(n, Column) and n.name in fine.tables for n in self.x.nodes())

    def taken_fine(self, data: Any) -> tuple[np.ndarray, bool]:
        """
        As taken(), for a value over the finer grid's fields: at each time of the schedule, the value over the finer
        grid's rows stamped before it (at 12:00 on 1-minute rows, through the row of 11:59), held from the bar of the
        data the time falls in. Computed once per Evaluation (Evaluation.fine_taken).
        """
        taken, boolean = data.fine_taken(self, lambda: self._taken_fine(data))
        # - a copy: a reader may write into it (KeepWhile.taken)
        return taken.copy(), boolean

    def _taken_fine(self, data: Any) -> tuple[np.ndarray, bool]:
        if self.after is not None:
            raise NotImplementedError(f"{self!r}: after= over fields of a finer grid is not built")
        fine = data.fine
        fires = self.fires(int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1)
        k = (fires - data.grid[0]) // data.bar_ns
        # - an evaluated field at a bar of the finer grid is its row before (what that bar's decision reads)
        j = (fires - fine.grid[0]) // fine.bar_ns
        # - the last time of the schedule inside each bar is the one that counts
        k, j = k[::-1], j[::-1]
        k, first = np.unique(k, return_index=True)
        j = j[first]
        inside = (j >= 0) & (j < fine.bars) & (k < data.bars)
        k, j = k[inside], j[inside]
        v = data.fine_value(self.x)
        boolean = v.dtype == np.bool_
        taken = np.full((v.shape[0], data.bars), np.nan)
        taken[:, k] = v[:, j]
        return taken, boolean

    @staticmethod
    def opened(data: Any) -> Any:
        """
        The data as a decision after a bar's first update reads it (jet.evaluation.OpenView).
        """
        from jet.evaluation import BeforeOpenView, OpenView

        match data:
            case OpenView():
                return data
            case BeforeOpenView():
                return OpenView(data.ev, data.at)
            case _:
                return OpenView(data)

    def offsets(self, data: Any) -> set[int]:
        """
        Times into a bar (ns from its open) at which the schedule falls on the data's bars.
        """
        fires = self.fires(int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1)
        return {int(t) for t in np.unique((fires - data.grid[0]) % data.bar_ns)}

    def children(self) -> tuple[Expr, ...]:
        return (self.x,)

    def fires(self, first: int, last: int) -> np.ndarray:
        """
        Times of the schedule from `first` to `last` (ns, both included).
        """
        return Times.between(self.schedule, first, last)

    def decisions(self, times: np.ndarray, step: int) -> np.ndarray:
        """
        True at the decision times (ns, one every `step` ns from times[0]) that fall on the schedule.
        """
        since = self.fires(int(times[0]), int(times[-1])) - times[0]
        mask = np.zeros(len(times), dtype=np.bool_)
        mask[since[since % step == 0] // step] = True
        return mask

    def keep_while(self, keep: Any) -> "KeepWhile":
        """
        A true / false value that, once true at a decision of the schedule, stays true at the next ones while `keep`
        holds there: e.g. (rank <= 40).at("@00:00:00").keep_while(rank <= 50), a member stays until its rank is over 50.
        """
        return KeepWhile(self.x, self.schedule, self.start, self.after, Expr.wrap(keep))

    def __repr__(self) -> str:
        return f"{self.x!r}.at({self.schedule!r})"


@dataclass(eq=False)
class KeepWhile(Held):
    """
    A held true / false value with a condition to stay: at each decision of the schedule, true where `x` is true, or
    where it was true at the decision before and `keep` is true now (both read as Held reads its value). Between the
    decisions it is held, false before the first.
    """

    keep: Expr = None  # - condition under which a true value stays true

    def __post_init__(self) -> None:
        for e in (self.x, self.keep):
            if TargetCode._reads_run(e):
                raise TypeError(f"{e!r} in keep_while reads a run value: keep_while is over market data")

    def taken(self, data: Any) -> tuple[np.ndarray, bool]:
        v, boolean = super().taken(data)
        if not boolean:
            raise TypeError(f"{self!r}: keep_while takes a true / false value")
        w, _ = Held(self.keep, self.schedule, after=self.after).taken(data)
        bars = np.flatnonzero(~np.isnan(v).all(axis=0))
        prev = np.zeros(v.shape[0], dtype=np.bool_)
        for k in bars:
            prev = (v[:, k] == 1.0) | (prev & (w[:, k] == 1.0))
            v[:, k] = prev
        return v, True

    def children(self) -> tuple[Expr, ...]:
        return (self.x, self.keep)

    def __repr__(self) -> str:
        return f"{self.x!r}.at({self.schedule!r}).keep_while({self.keep!r})"


class Portfolio:
    """
    The account's values at a decision, read in expressions: portfolio.equity.
    """

    @property
    def equity(self) -> RunValue:
        return RunValue("equity")


class TargetCode:
    """
    The decision of a target that reads run values, generated as numba code.

      1. Every part of the expression without a run value is evaluated on the data into an array.
      2. `portfolio.equity` is the equity at the decision, recorded at each decision. Its `.lag(...)` reads that record.
      3. Each `.at(...)` is a value per symbol, taken at its schedule's decisions and kept between them.
      4. At a decision, each symbol in the universe whose target is a number gets one limit order at its last price for
         the gap to the target (jet.engine.target.trade_to).
    """

    target: Expr  # - the target quantity of each symbol
    inputs: list[Expr]  # - the parts without run values, in the order of the generated code
    held: list[Held]  # - the `.at(...)` parts, inner ones first
    held_code: list[str]  # - code of each held part's value
    lags: list[RunLag]  # - the lagged run values
    code: str  # - code of the target

    def __init__(self, target: Expr) -> None:
        self.target = target
        self.inputs, self.held, self.held_code, self.lags = [], [], [], []
        self.code = self._code(target)

    def rules(self, sim: "Simulator", strategy: "Slots") -> engine.TargetRules:
        times, step = sim.data.grid + sim.decide_at(), sim.data.bar_ns
        rows = [sim.cached("at", (h,), lambda h=h: h.decisions(times, step)) for h in self.held]
        masks = np.array(rows, dtype=np.bool_).reshape(len(self.held), len(times))
        arrays = tuple(sim.cached("input", (x,), lambda x=x: sim.full(x, np.float64).T.copy()) for x in self.inputs)
        lags = np.array([lag.length.ns for lag in self.lags], dtype=np.int64)
        return engine.TargetRules(arrays, masks, lags, sim.universe_rows(strategy))

    def state(self, n: int, bars: int) -> engine.TargetState:
        return engine.TargetState.empty(n, np.array([h.start for h in self.held], dtype=np.float64), bars)

    def module(self) -> types.SimpleNamespace:
        """
        The tactic's module for the engine: on_join, on_leave and on_fill of jet.engine.target, and the generated decide.
        """
        scope = dict(np=np, equity=equity, set_quotes=set_quotes, lagged_equity=engine.lagged_equity, trade_to=engine.trade_to)  # fmt: skip
        exec(compile(self.source(), "<jet target>", "exec"), scope)
        return types.SimpleNamespace(
            decide=njit(scope["decide"]), on_join=engine.on_join, on_leave=engine.on_leave, on_fill=engine.on_fill,
            Tag=engine.Tag,
        )  # fmt: skip

    def source(self) -> str:
        lines = [
            "def decide(ex, v, st, r, k, t, enter):",
            "    set_quotes(ex, v)",
            "    if not enter:",
            "        return",
            "    eq = equity(ex)",
            "    n = st.n_hist[0]",
            "    st.hist_time[n] = t",
            "    st.hist_equity[n] = eq",
            "    st.n_hist[0] = n + 1",
            *(f"    lag{j} = lagged_equity(st, n + 1, t - r.lags[{j}])" for j in range(len(self.lags))),
            "    for c in range(len(ex.qty)):",
            "        if ex.member[c] == 0:",
            "            continue",
        ]
        for j, code in enumerate(self.held_code):
            lines += [
                f"        if r.masks[{j}, k]:",
                f"            x = {code}",
                "            if np.isfinite(x):",
                f"                st.held[{j}, c] = x",
                f"            h{j} = x",
                "        else:",
                f"            h{j} = st.held[{j}, c]",
            ]
        lines += [f"        total = {self.code}", "        if np.isfinite(total):", "            trade_to(ex, v, c, total, ex.last[c], t)"]  # fmt: skip
        return "\n".join(lines) + "\n"

    def _code(self, node: Expr) -> str:
        # - the code of a node; parts without run values become inputs, read at the decision's bar and symbol
        match node:
            case Const(value=value):
                return repr(value) if isinstance(value, bool) else repr(float(value))
            case RunValue(name="equity"):
                return "eq"
            case RunLag(x=RunValue(name="equity")):
                return f"lag{self._index(self.lags, node)}"
            case KeepWhile():
                # - over market data alone (refused otherwise when written): an input like any other
                return f"r.inputs[{self._index(self.inputs, node)}][k, c]"
            case Held():
                if not any(node is h for h in self.held):
                    code = self._code(node.x)
                    self.held.append(node)
                    self.held_code.append(code)
                return f"h{self._index(self.held, node)}"
            case _ if not self._reads_run(node):
                return f"r.inputs[{self._index(self.inputs, node)}][k, c]"
            case Binary(op=op, left=left, right=right):
                return f"({self._code(left)} {op} {self._code(right)})"
            case Unary(op="-", operand=x):
                return f"(-{self._code(x)})"
            case Unary(op="abs", operand=x):
                return f"abs({self._code(x)})"
            case Iff(condition=cond, a=a, b=b):
                return f"({self._code(a)} if {self._code(cond)} else {self._code(b)})"
            case _:
                raise NotImplementedError(f"{node!r} over run values is not generated yet")

    @staticmethod
    def _reads_run(node: Expr) -> bool:
        # - a value held at times (Held) is a run value only when it holds one: over market data alone it is an array
        return any(isinstance(n, (RunValue, RunLag)) for n in node.nodes())

    @staticmethod
    def _index(items: list, node: Expr) -> int:
        # - by identity, appended when new
        for i, x in enumerate(items):
            if x is node:
                return i
        items.append(node)
        return len(items) - 1


portfolio = Portfolio()
