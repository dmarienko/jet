"""
What a strategy's expressions are evaluated on. That is the market data and, for the values a Qubx strategy reads at
its decisions, when each symbol is in the universe and when the decisions are.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from numba import njit
import pandas as pd

from jet.data import MarketData
from jet.expressions import AcrossMedian, Buckets, Every, Expr, Lag, TrueWithin
from jet.indicators import Qubx, QubxOutput, SeriesReplay, TakerImbalance


class Evaluation:
    """
    Evaluates a strategy's expressions on market data and keeps the values its runs and variants share.

    A symbol's series exists while the symbol is in the universe:

      1. The series starts at the join: the run's start for a start symbol, the run's first update for a symbol joining
         at the boot, otherwise `universe_at` into the bar.
      2. The series begins with the bars from `warmup` before the symbol's first live update.
      3. The series ends when the symbol leaves.

    Indicators with a numba kernel are computed in one pass. A Qubx indicator is computed once, with all the outputs the strategies
    read.
    """

    data: MarketData  # - market data the expressions are evaluated on
    universe: np.ndarray  # - (symbols, bars) mask, True while a symbol is in the universe
    first: int  # - index of the first bar run
    start_symbols: tuple[int, ...]  # - indices of the symbols in the universe at the start
    offsets: np.ndarray  # - times of a bar's four updates, ns from its open
    universe_at: int  # - time a universe change applies, ns from the bar's open
    warmup: int  # - history a joining symbol's series starts with (ns)
    decide_at: int  # - time of a bar's decision, ns from its open
    indicators: tuple[Expr, ...]  # - indicator expressions the strategies read (Qubx, QubxOutput, TakerImbalance)
    _columns: dict[str, np.ndarray]  # - forward-filled data columns, by name
    _values: dict[int, np.ndarray]  # - (symbols, bars) values of each indicator a numba kernel computes, by expression id
    # - values of each Qubx indicator by id: the indicator and its outputs by (name, index), None naming the main output
    _qubx: dict[int, tuple[Qubx, dict[tuple[str | None, int], np.ndarray]]]
    # - kept expression values by id, stored with the expression so the id is not reused
    _kept: dict[int, tuple[Expr, Any]]
    # - (symbols, bars) history of each series at each decision in ns, NaN elsewhere (None until computed)
    _age: np.ndarray | None

    def __init__(
        self,
        data: MarketData,
        universe: np.ndarray,
        first: int,
        start_symbols: tuple[int, ...],
        offsets: np.ndarray,
        universe_at: int,
        warmup: int,
        decide_at: int,
        indicators: tuple[Expr, ...],
    ) -> None:
        self.data = data
        self.universe = universe
        self.first = first
        self.start_symbols = start_symbols
        self.offsets = offsets
        self.universe_at = universe_at
        self.warmup = warmup
        self.decide_at = decide_at
        self.indicators = indicators
        self._columns = {}
        self._values = {}
        self._qubx = {}
        self._kept = {}
        self._age = None

    @property
    def bars(self) -> int:
        return self.data.bars

    @property
    def n_symbols(self) -> int:
        return self.data.n_symbols

    @property
    def grid(self) -> np.ndarray:
        return self.data.grid

    @property
    def symbols(self) -> list[str]:
        return self.data.symbols

    def column(self, name: str) -> np.ndarray:
        if name not in self._columns:
            self._columns[name] = forward_filled(np.ascontiguousarray(getattr(self.data, name)))
        return self._columns[name]

    def bars_in(self, length: str) -> int:
        return self._periods(length)

    def series_frame(self, bars) -> pd.DataFrame:
        key = (bars.symbol, bars.timeframe)
        if key not in self.data.series:
            raise KeyError(
                f"the data has no {bars.timeframe} bars of {bars.symbol} (load(..., series=[Bars(...)]) reads it)"
            )
        return self.data.series[key]

    def series_bars_in(self, bars, length: str) -> int:
        from qubx.utils.time import convert_tf_str_td64

        ns = lambda x: int(convert_tf_str_td64(x) // np.timedelta64(1, "ns"))  # noqa: E731
        n, rest = divmod(ns(length), ns(bars.timeframe))
        if rest:
            raise ValueError(f"{length!r} is not a whole number of {bars.timeframe} bars")
        return int(n)

    def as_of(self, bars, values: np.ndarray) -> np.ndarray:
        """
        Reads a value per bar of `bars`' grid at each decision of the data's grid. The value read is that of the last
        bar finished by then, whose open plus length is at or before the decision. NaN before the first such bar.
        """
        from qubx.utils.time import convert_tf_str_td64

        opens = self.series_frame(bars).index.values.astype("datetime64[ns]").astype(np.int64)
        closes = opens + int(convert_tf_str_td64(bars.timeframe) // np.timedelta64(1, "ns"))
        i = np.searchsorted(closes, self.data.grid + self.decide_at, side="right") - 1
        out = np.where(i >= 0, values[np.maximum(i, 0)], np.nan)
        return out[None, :]

    # - expressions whose values are kept for the evaluation's life: costly ones a strategy and its variants share
    KEPT = (Lag, AcrossMedian, Every, TrueWithin, Buckets)

    def value(self, expr: Expr, keep: bool = False) -> Any:
        """
        Value of an expression. The value is kept for later reads when the expression is one of KEPT or `keep` is True
        (a strategy's slots).
        """
        hit = self._kept.get(id(expr))
        if hit is not None:
            return hit[1]
        value = expr.evaluate(self)
        if keep or isinstance(expr, self.KEPT):
            self._kept[id(expr)] = (expr, value)
        return value

    def need(self, indicators: tuple[Expr, ...]) -> None:
        """
        Adds indicators to compute, such as those of another strategy on the same universe. Indicators already computed
        are kept.
        """
        known = {id(x) for x in self.indicators}
        self.indicators = self.indicators + tuple(x for x in indicators if id(x) not in known)

    def indicator(self, node: Qubx | TakerImbalance) -> np.ndarray:
        """
        Values at each decision of an indicator computed by a numba kernel (its `numba`), NaN elsewhere.
        """
        if id(node) not in self._values:
            self.need((node,))
        self._replay()
        return self._values[id(node)]

    def qubx(self, node: Qubx, name: str | None, index: int) -> np.ndarray:
        """
        Output `name` (None: the main output) at `index` (0: the last value) of a Qubx indicator at each decision, NaN
        elsewhere. Computed together with the indicator's other outputs the strategies read.
        """
        if name is None and index == 0 and node.numba is not None:
            return self.indicator(node)
        held = self._qubx.get(id(node))
        if held is None or (name, index) not in held[1]:
            asked = {(None, 0), (name, index)} | {(x.name, x.index) for x in self.indicators if isinstance(x, QubxOutput) and x.indicator is node}  # fmt: skip
            self._qubx[id(node)] = (node, self._replay_qubx(node, sorted(asked, key=lambda x: ("" if x[0] is None else x[0], x[1]))))  # fmt: skip
        return self._qubx[id(node)][1][(name, index)]

    def age(self) -> np.ndarray:
        self._replay()
        return self._age

    def spans(self, c: int) -> list[tuple[int, int, int]]:
        """
        Spans of the symbol in the universe, as (joined, first bar of its history, left) in ns.
        """
        grid, off = self.data.grid, self.offsets
        inside = np.concatenate([[False], self.universe[c, self.first :], [False]])
        edges = np.flatnonzero(inside[1:] != inside[:-1])
        out = []
        for k0, k1 in zip(edges[::2] + self.first, edges[1::2] + self.first):
            if k0 == self.first and c in self.start_symbols:
                joined = history_from = int(grid[k0])
                history_from -= self.warmup
            else:
                joined = int(grid[k0] + (off[0] if k0 == self.first else self.universe_at))
                live = next((int(grid[k0] + o) for o in off if grid[k0] + o >= joined), int(grid[k0] + self.data.bar_ns + off[0]))  # fmt: skip
                history_from = live - self.warmup
            # - a decision runs only once a later record arrives: the last is the last bar's last update
            left = int(grid[k1] + self.universe_at) if k1 < len(grid) else int(grid[-1] + off[3])
            out.append((joined, history_from, left))
        return out

    def _replay(self) -> None:
        """
        Computes the indicators not computed yet, per symbol over its spans (jet.indicators.SeriesReplay). Indicators read from
        prices and those read from volumes are computed apart. The series' age is computed with the first group.
        """
        todo = [x for x in self.indicators if self._numba(x) is not None and id(x) not in self._values]
        if self._age is not None and not todo:
            return
        data = self.data
        n, bars = data.n_symbols, data.bars
        groups = [[x for x in todo if x.numba[1] != "volume"], [x for x in todo if x.numba[1] == "volume"]]
        for g, nodes in enumerate(groups):
            if not nodes and (g == 1 or self._age is not None):
                continue
            if g == 1 and (data.volume is None or data.bought_volume is None):
                raise ValueError(f"{nodes[0]!r} reads volumes and the data has none (load(..., volumes=True) reads them)")  # fmt: skip
            results = self._replay_group(nodes, with_volume=g == 1)
            values = np.full((len(nodes), n, bars), np.nan)
            for c, r in enumerate(results):
                k = (r["time"] - self.decide_at - data.grid[0]) // data.bar_ns
                values[:, c, k] = r["values"].T
                if g == 0:
                    if self._age is None:
                        self._age = np.full((n, bars), np.nan)
                    self._age[c, k] = r["time"] - r["oldest"]
            self._values |= {id(node): values[i] for i, node in enumerate(nodes)}

    @staticmethod
    def _numba(x: Expr) -> tuple[str, str, int] | None:
        # - the numba kernel of an indicator computed by one (Qubx with a numba copy, TakerImbalance), or None
        return x.numba if isinstance(x, (Qubx, TakerImbalance)) else None

    def _replay_group(self, nodes: list[Qubx | TakerImbalance], with_volume: bool) -> list[dict[str, np.ndarray]]:
        data = self.data
        specs = tuple(x.numba for x in nodes)
        replay = SeriesReplay(f"{data.bar_ns // 60_000_000_000}Min", data.bar_ns, tuple(int(o) for o in self.offsets), self.decide_at)  # fmt: skip

        def symbol(c: int) -> dict[str, np.ndarray]:
            ok = ~np.isnan(data.open[c])
            columns = [data.open[c, ok], data.high[c, ok], data.low[c, ok], data.close[c, ok]]
            if with_volume:
                columns += [data.volume[c, ok], data.bought_volume[c, ok]]
            times, values = data.grid[ok], np.stack(columns, axis=1)
            parts = [replay.span(times, values, *s, specs) for s in self.spans(c)]
            if not parts:
                parts = [dict(time=np.zeros(0, dtype=np.int64), close=np.zeros(0), oldest=np.zeros(0, dtype=np.int64), values=np.zeros((0, len(specs))))]  # fmt: skip
            return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

        # - symbols in threads: the kernels and numpy's work on long arrays run without Python's lock
        with ThreadPoolExecutor(max_workers=min(8, data.n_symbols)) as pool:
            return list(pool.map(symbol, range(data.n_symbols)))

    def _replay_qubx(self, node: Qubx, names: list[tuple[str | None, int]]) -> dict[tuple[str | None, int], np.ndarray]:
        """
        Outputs `names` of a Qubx indicator per symbol over its spans (jet.indicators.SeriesReplay.qubx_span). Symbols are done
        one by one, since Qubx's code holds Python's lock.
        """
        data = self.data
        replay = SeriesReplay(f"{data.bar_ns // 60_000_000_000}Min", data.bar_ns, tuple(int(o) for o in self.offsets), self.decide_at)  # fmt: skip
        values = np.full((len(names), data.n_symbols, data.bars), np.nan)
        volumes = data.volume is not None and data.bought_volume is not None
        for c in range(data.n_symbols):
            ok = ~np.isnan(data.open[c])
            columns = [data.open[c, ok], data.high[c, ok], data.low[c, ok], data.close[c, ok]]
            if volumes:
                columns += [data.volume[c, ok], data.bought_volume[c, ok]]
            times, rows = data.grid[ok], np.stack(columns, axis=1)
            for span in self.spans(c):
                r = replay.qubx_span(times, rows, *span, [(node, names)])
                k = (r["time"] - self.decide_at - data.grid[0]) // data.bar_ns
                values[:, c, k] = r["values"].T
        return dict(zip(names, values))

    def _periods(self, length: str) -> int:
        from qubx.utils.time import convert_tf_str_td64

        n, rest = divmod(int(convert_tf_str_td64(length) // np.timedelta64(1, "ns")), self.data.bar_ns)
        if rest:
            raise ValueError(f"{length!r} is not a whole number of the data's bars")
        return int(n)


@njit(cache=True)
def forward_filled(x):
    """
    Each row of `x`, with a NaN replaced by the last known value before it in the row (NaN before the first).
    """
    out = np.empty_like(x)
    for c in range(x.shape[0]):
        last = np.nan
        for k in range(x.shape[1]):
            v = x[c, k]
            if not np.isnan(v):
                last = v
            out[c, k] = last
    return out
