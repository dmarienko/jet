"""
A universe chosen day by day from a set's rows: the `n` largest by a value, a filter to join and one to stay, held
names kept while ranked within `stay_to`, and near-duplicates of a larger name left out. Written
`P.select(40, by=cap, join=newcomer, stay=incumbent, stay_to=50, distinct=0.5)`.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Expr
from jet.lengths import Length
from jet.sets import Dated, Instruments


@dataclass(eq=False, repr=False)
class Selection(Dated):
    """
    The members of each decision, chosen from the rows of `of` that have a close in the data, as the decision at
    `read_at` (just after each bar's open) reads the values, the bar before's:

      1. Rank the rows by `by`, largest first, keeping those that pass `join`, or `stay` for a row held the day before.
      2. With `distinct`, among the first 3n: leave out a row whose correlation of `returns` over `over` with a larger
         row kept is over `distinct` (on returns less each row's beta to their equal-weight mean, when `residual`),
         from `after` into the data.
      3. Rows held the day before keep their seat while ranked within `stay_to`; the rest of the n seats go by rank.

    The list of a decision applies from its bar on, as a dated set's (jet.sets.Dated). It is chosen when a run first
    evaluates the set, from that run's data. Ties in `by` are ranked as numpy's argsort ranks them over the rows in
    name order, as the code it was checked against does.
    """

    n: int = 0  # - number of members
    by: Expr = None  # - value the rows are ranked by, largest first, e.g. P.capitalization
    join: Expr = None  # - true where a row not held may join (None: every row with a value of `by`)
    stay: Expr = None  # - true where a row held the day before may stay (None: `join`)
    stay_to: int | None = None  # - rank a held row keeps its seat within (None: n)
    distinct: float | None = None  # - largest correlation with a larger row kept (None: no row left out)
    over: Any = "60d"  # - time the correlation is taken over
    residual: bool = True  # - correlate returns less each row's beta to their equal-weight mean
    after: Any = "30d"  # - time from the first ranked bar before rows are left out as near-duplicates
    returns: Expr = None  # - returns correlated (None: the rows' one-bar return of the close)
    read_at: str = "@00:01"  # - time of the decision the values are read at, just after each bar's open
    chosen: dict = field(default_factory=dict, compare=False)  # - lists already chosen, by the data's id

    def __post_init__(self) -> None:
        self.over, self.after = Length.of(self.over), Length.of(self.after)

    def evaluate(self, data: Any) -> np.ndarray:
        self.times, self.lists = self._chosen(data)
        return super().evaluate(data)

    def on(self, data: Any) -> Dated:
        """
        The members chosen on `data` as a dated set, for a run on other data: e.g. chosen across every perp, traded
        on the loaded bars and fields of the ones ever chosen. Each call gives a set of its own; the choice is made once.
        """
        times, lists = self._chosen(data)
        return Dated(self.of, times, lists)

    def _chosen(self, data: Any) -> tuple[tuple[int, ...], tuple[tuple[str, ...], ...]]:
        # - kept with the data it was chosen on, so the id is not reused while the entry lives
        if id(data) not in self.chosen:
            members = self.members(data)
            dated = Dated.read(self.of, members.loc[:, members.any()])
            self.chosen[id(data)] = (data, dated.times, dated.lists)
        return self.chosen[id(data)][1:]

    def members(self, data: Any) -> pd.DataFrame:
        """
        True / False by decision bar and symbol: the members each decision has, on `data`.
        """
        from jet.expressions import Column

        returns = self.returns if self.returns is not None else Column("close", self.of).ret(data.timeframe.text)
        frames = {name: x(data, at=self.read_at) for name, x in (("by", self.by), ("join", self.join), ("stay", self.stay), ("returns", returns)) if x is not None}  # fmt: skip
        held_in = np.asarray(Instruments.mask_of(data, self.of)).any(axis=1) & ~np.isnan(np.asarray(data.close)).all(axis=1)  # fmt: skip
        columns = sorted(s for s, h in zip(data.symbols, held_in) if h)
        by = frames["by"]
        by = by.loc[by[columns].notna().any(axis=1).idxmax():, columns]
        rank = by.to_numpy()
        ok_join = (frames["join"].loc[by.index, columns] == 1).to_numpy() if "join" in frames else ~np.isnan(rank)
        ok_stay = (frames["stay"].loc[by.index, columns] == 1).to_numpy() if "stay" in frames else ok_join
        r = frames["returns"].loc[by.index, columns].to_numpy()
        window, after = self.over.bars(data.bar_ns), self.after.bars(data.bar_ns)
        member = np.zeros(rank.shape, dtype=np.bool_)
        for t in range(len(rank)):
            held = member[t - 1] if t else member[0]
            ok = np.where(held, ok_stay[t], ok_join[t]) & ~np.isnan(rank[t])
            order = [j for j in np.argsort(-np.nan_to_num(rank[t], nan=-np.inf)) if ok[j]]
            if self.distinct is not None and t >= after and order:
                top = order[: 3 * self.n]
                part = r[max(0, t - window + 1) : t + 1][:, top]
                order = [top[i] for i in self._kept(np.where(np.isnan(part), 0.0, part))] + order[3 * self.n :]
            member[t, self._seats(order, held)] = True
        return pd.DataFrame(member, index=by.index, columns=columns)

    def _kept(self, returns: np.ndarray) -> list[int]:
        # - positions of the columns kept, largest first: one is left out when its correlation with a larger one kept is
        # - over `distinct`
        if self.residual:
            m = returns.mean(axis=1)
            v = m.var()
            beta = ((returns - returns.mean(axis=0)) * (m - m.mean())[:, None]).mean(axis=0) / v if v > 0 else np.zeros(returns.shape[1])  # fmt: skip
            returns = returns - np.outer(m, beta)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(returns, rowvar=False) if returns.shape[1] > 1 else np.ones((1, 1))
        c = np.nan_to_num(np.atleast_2d(c), nan=0.0)
        kept: list[int] = []
        for i in range(returns.shape[1]):
            if all(c[i, k] <= self.distinct for k in kept):
                kept.append(i)
        return kept

    def _seats(self, order: list[int], held: np.ndarray) -> list[int]:
        # - held rows keep their seat while ranked within stay_to; the rest of the n seats by rank
        stay_to = self.stay_to if self.stay_to is not None else self.n
        rank = {j: r for r, j in enumerate(order, start=1)}
        stay = [j for j in order if held[j] and rank[j] <= stay_to][: self.n]
        taken = set(stay)
        return stay + [j for j in order if j not in taken][: self.n - len(stay)]

    def children(self) -> tuple[Expr, ...]:
        return tuple(x for x in (self.of, self.by, self.join, self.stay, self.returns) if x is not None)

    def __repr__(self) -> str:
        return f"{self.of!r}.select({self.n}, by={self.by!r})"
