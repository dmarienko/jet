"""
What a strategy's expressions are evaluated on: the market data and, for values a Qubx strategy reads at its decisions,
when each symbol is in the universe and when the decisions are.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from jet.across import forward_filled
from jet.data import MarketData
from jet.expressions import AcrossMedian, Buckets, Every, Expr, Lag, TrueWithin
from jet.indicators import Qubx, QubxIndicator, QubxOutput
from jet.qx import SeriesReplay


class Evaluation:
    """
    - `data`; `universe` (symbols x bars, bool): the symbols in the universe at each bar; `first`: the first bar run;
      `start_symbols`: the symbols in it before its first change, which applies at the first record.
    - `offsets`: ns after a bar's open of its four updates; `universe_at`: ns into a bar a change of the universe
      applies; `warmup`: the history a joining symbol's series starts with; `decide_at`: ns after a bar's open of its
      decision.
    - `indicators`: the indicator expressions (QubxIndicator, Qubx and its outputs); the QubxIndicators are computed
      together, each Qubx with all its outputs asked.

    A symbol's series exists while it is in the universe: from its join (the start for a start symbol, the first record for
    one joining at the boot, else `universe_at` into the bar) with the bars from `warmup` before its first live update,
    up to its leaving.
    """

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
        self._columns: dict[str, np.ndarray] = {}
        self._values: dict[int, np.ndarray] = {}
        # - id of a Qubx -> (the Qubx, its values by output name, None for the main one)
        self._qubx: dict[int, tuple[Qubx, dict[tuple[str | None, int], np.ndarray]]] = {}
        # - id -> (expression, value): the expression is held so its id is not reused
        self._kept: dict[int, tuple[Expr, Any]] = {}
        self._age: np.ndarray | None = None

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
        A value per bar of `bars`' grid read at each decision of the data's grid: the last bar finished by then (its
        open plus its length at or before the decision); NaN before the first.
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
        An expression's value; kept for later reads when it is one of KEPT or `keep` (a strategy's slots).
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
        Adds indicators to compute (those of another strategy on the same universe); the ones computed stay.
        """
        known = {id(x) for x in self.indicators}
        self.indicators = self.indicators + tuple(x for x in indicators if id(x) not in known)

    def indicator(self, node: QubxIndicator) -> np.ndarray:
        self._replay()
        return self._values[id(node)]

    def qubx(self, node: Qubx, name: str | None, index: int) -> np.ndarray:
        """
        A Qubx indicator's output `name` (None: its main one) at `index` (0: the last value) at each decision, NaN
        elsewhere; computed with the other outputs of it the strategies ask for.
        """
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
        The symbol's spans in the universe: (joined, first bar of its history, left), ns.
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
        The indicators not computed yet, per symbol over its spans (jet.qx.SeriesReplay), those read from prices and those
        read from volumes apart; the series' age with the first time.
        """
        todo = [x for x in self.indicators if isinstance(x, QubxIndicator) and id(x) not in self._values]
        if self._age is not None and not todo:
            return
        data = self.data
        n, bars = data.n_symbols, data.bars
        groups = [[x for x in todo if x.source.name != "volume"], [x for x in todo if x.source.name == "volume"]]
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

    def _replay_group(self, nodes: list[QubxIndicator], with_volume: bool) -> list[dict[str, np.ndarray]]:
        data = self.data
        specs = tuple((x.function, x.source.name, x.period) for x in nodes)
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
        The outputs `names` of a Qubx indicator per symbol over its spans (jet.qx.SeriesReplay.qubx_span), symbol by
        symbol: Qubx's code holds Python's lock.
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
