"""
What a strategy's expressions are evaluated on. That is the market data and, for the values a Qubx strategy reads at
its decisions, when each symbol is in the universe and when the decisions are.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from numba import njit
import pandas as pd

from jet.data import MarketData
from jet.expressions import AcrossMedian, Buckets, Expr, Lag, TrueWithin
from jet.indicators import NumbaIndicator, Qubx, QubxOutput, SeriesReplay, TakerImbalance
from jet.lengths import Length


class Evaluation:
    """
    Evaluates a strategy's expressions on market data and keeps the values its runs and variants share.

    A symbol's series exists while the symbol is in the universe:

      1. The series starts at the join: the run's start for a start symbol, the run's first update for a symbol joining
         at the boot, otherwise `universe_at` into the bar.
      2. The series begins with the bars from `warmup` before the symbol's first live update.
      3. The series ends when the symbol leaves.

    Indicators with a numba plugin (jet.indicators.plugins) are computed in one pass, and those run with Qubx's code
    in one run of each symbol's series. Equal indicators are computed once.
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
    # - (symbols, bars) values of each indicator a numba plugin computes, by its `numba`: equal indicators share them
    _values: dict[tuple, np.ndarray]
    # - values of each Qubx indicator run with Qubx's code, by its `key`: its outputs by (name, index), None naming the
    # - main output
    _qubx: dict[tuple, dict[tuple[str | None, int], np.ndarray]]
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
        self._values = {}
        self._qubx = {}
        self._kept = {}
        # - while one expression is evaluated: the values of the nodes inside it that more than one node uses
        self._shared: dict[int, Any] | None = None
        self._uses: dict[int, int] | None = None
        self._age = None
        self._coarse = {}
        # - Held.taken_fine's values by the held value (fine_taken)
        self._fine_taken: dict[int, tuple[Expr, Any]] = {}
        # - (timeframe ns, symbol) of the bars this Evaluation is for, when it is one made by coarse(); None otherwise
        self.series_of: tuple | None = None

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
    def bar_ns(self) -> int:
        return self.data.bar_ns

    @property
    def laid_from(self) -> tuple[int, np.ndarray] | None:
        return self.data.laid_from

    @property
    def symbols(self) -> list[str]:
        return self.data.symbols

    @property
    def aux(self) -> dict:
        return self.data.aux

    @property
    def exchange(self) -> str | None:
        return self.data.exchange

    @property
    def exchanges(self) -> tuple[str, ...] | None:
        return self.data.exchanges

    @property
    def fine(self) -> Any:
        return self.data.fine

    def fine_value(self, x: Expr) -> np.ndarray:
        """
        A value over fields of the data's finer grid (MarketData.fine), (rows, the finer grid's bars), evaluated as
        expr(data) evaluates it on that data.
        """
        if getattr(self, "_fine_ev", None) is None:
            from jet.simulation import SimulationSettings, Simulator
            from jet.slots import Slots

            self._fine_ev = Simulator(self.data.fine, SimulationSettings()).evaluation(Slots())
        return np.broadcast_to(np.asarray(self._fine_ev.value(x)), (self.data.fine.n_symbols, self.data.fine.bars))

    def fine_taken(self, held: Expr, compute: Callable[[], Any]) -> Any:
        """
        A held value over the finer grid's fields as taken on the bars (Held.taken_fine): computed once for this
        Evaluation and its views, which read the same bars.
        """
        if id(held) not in self._fine_taken:
            # - the held value is kept with its value, so its id is not reused
            self._fine_taken[id(held)] = (held, compute())
        return self._fine_taken[id(held)][1]

    def row_pairs(self) -> list[tuple[str | None, str]]:
        return self.data.row_pairs()

    def instruments(self) -> list:
        return self.data.instruments()

    def column(self, name: str) -> np.ndarray:
        # - a row of the store's feature tables covers its whole bar and is known at the bar's close: a decision in the
        # - bar's last second reads the bar before
        if name in self.data.tables:
            return self.data.closed_column(name)
        return self.data.column(name)

    def coins(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Every coin's value of a field of the coins' records on the days the bars read (MarketData.coins).
        """
        return self.data.coins(name)

    def series_frame(self, bars) -> pd.DataFrame:
        key = (bars.symbol, bars.timeframe.text)
        if key not in self.data.series:
            raise KeyError(
                f"the data has no {bars.timeframe} bars of {bars.symbol} (load(..., series=[Bars(...)]) reads it)"
            )
        return self.data.series[key]

    def as_of(self, bars, values: np.ndarray) -> np.ndarray:
        """
        Reads a value per bar of `bars`' grid at each decision of the data's grid. The value read is that of the last
        bar finished by then, whose open plus length is at or before the decision. NaN before the first such bar.
        """
        opens = self.series_frame(bars).index.values.astype("datetime64[ns]").astype(np.int64)
        closes = opens + bars.timeframe.ns
        i = np.searchsorted(closes, self.data.grid + self.decide_at, side="right") - 1
        out = np.where(i >= 0, values[np.maximum(i, 0)], np.nan)
        return out[None, :]

    # - expressions whose values are kept for the evaluation's life: costly ones a strategy and its variants share
    KEPT = (Lag, AcrossMedian, TrueWithin, Buckets)

    def hold(self, expr: Expr, value: Any) -> None:
        """
        Keeps `value` as the expression's value: the strategy's universe as the run applies it (rows delisted within a
        day of a change left out), so that methods across its rows work over the rows the run trades, as a Qubx
        strategy's ctx.instruments.
        """
        self._kept[id(expr)] = (expr, value)

    def value(self, expr: Expr, keep: bool = False) -> Any:
        """
        Value of an expression. The value is kept for later reads when the expression is one of KEPT or `keep` is True
        (a strategy's slots).
        """
        hit = self._kept.get(id(expr))
        if hit is not None:
            return hit[1]
        if self._shared is None:
            # - a top-level read: a node used by several others is computed once for it, then let go
            self._shared, self._uses = {}, Evaluation._uses_of(expr)
            try:
                return self.value(expr, keep)
            finally:
                self._shared = self._uses = None
        if id(expr) in self._shared:
            return self._shared[id(expr)]
        key = self.timeframe_of(expr)
        own = key is not None and (key[0].ns, key[1]) == self.series_of
        if key is not None and not own and (key[0].ns != self.data.bar_ns or key[1] is not None):
            coarse = self.coarse(*key)
            value = self.as_of_closed(coarse.value(expr), coarse)
            if key[1] is not None:
                value = np.broadcast_to(value, (self.data.n_symbols, self.data.bars))
        else:
            value = expr.evaluate(self)
        if keep or isinstance(expr, self.KEPT):
            self._kept[id(expr)] = (expr, value)
        elif self._uses.get(id(expr), 0) > 1:
            self._shared[id(expr)] = value
        return value

    @staticmethod
    def _uses_of(expr: Expr) -> dict[int, int]:
        """
        For each node inside `expr`, the number of nodes that have it as a child.
        """
        uses: dict[int, int] = {}
        for node in expr.nodes():
            for child in node.children():
                uses[id(child)] = uses.get(id(child), 0) + 1
        return uses

    @staticmethod
    def timeframe_of(expr: Expr) -> Any:
        """
        (timeframe, symbol) of the bars an expression reads when it reads only bars of one timeframe other than the
        data's (U.ohlc("1h").close on 1m data), or one symbol's bars (Bars), and nothing else of the data's grid; else
        None. The symbol is None for every row's own bars.
        """
        from jet.expressions import Binary, Column, Const, Iff, Lag, Ohlc, Unary
        from jet.indicators import QubxOutput
        from jet.methods import Aggregate, Clip, Ewm, FFill

        found: dict[tuple, Any] = {}
        other = False

        def walk(n: Expr) -> None:
            nonlocal other
            match n:
                case Column() | Ohlc():
                    if n.timeframe is None:
                        other = True
                    else:
                        tf = Length.of(n.timeframe)
                        symbol = getattr(n, "symbol", None) if isinstance(n, Column) else None
                        found[(tf.ns, symbol)] = (tf, symbol)
                case Const():
                    pass
                case (
                    Binary() | Unary() | Iff() | Lag() | Aggregate() | Clip() | FFill() | Ewm() | Qubx() | QubxOutput()
                ):
                    if isinstance(n, Aggregate) and n.across is not None:
                        other = True
                    for child in n.children():
                        walk(child)
                case _:
                    other = True

        walk(expr)
        return next(iter(found.values())) if len(found) == 1 and not other else None

    def coarse(self, tf: Any, symbol: str | None = None) -> "Evaluation":
        """
        The Evaluation of bars of `tf`: every row's own bars aggregated from the data's (MarketData.coarse), or with
        `symbol` that one symbol's bars, its series loaded with the data if any, else its row aggregated. Each series
        from its first bar, a decision at each bar's last second. Kept once made.
        """
        key = (tf.ns, symbol)
        if key not in self._coarse:
            from jet.engine.exchange import Bars

            data = self.data.coarse(tf) if symbol is None else self.data.one_series(symbol, tf)
            universe = np.ones((data.n_symbols, data.bars), dtype=np.bool_)
            offsets = np.array(Bars.update_offsets(data.bar_ns, int(self.offsets[0] // 1_000_000_000)), dtype=np.int64)  # fmt: skip
            ev = Evaluation(data, universe, 0, tuple(range(data.n_symbols)), offsets, 0, 0, data.bar_ns - 1_000_000_000, ())  # fmt: skip
            ev.series_of = key
            self._coarse[key] = ev
        return self._coarse[key]

    def as_of_closed(self, v: Any, ev: "Evaluation") -> np.ndarray:
        """
        Values on the bars of `ev` (Evaluation.coarse) read on the data's bars: at each decision, the value of the last
        of those bars closed by then (NaN before the first).
        """
        coarse = ev.data
        v = np.asarray(v, dtype=np.float64)
        v = np.broadcast_to(v, (v.shape[0] if v.ndim == 2 else 1, coarse.bars))
        j = np.searchsorted(coarse.grid + coarse.bar_ns, self.data.grid + self.decide_at, side="right") - 1
        out = np.full((v.shape[0], self.data.bars), np.nan)
        out[:, j >= 0] = v[:, j[j >= 0]]
        return out

    def need(self, indicators: tuple[Expr, ...]) -> None:
        """
        Adds indicators to compute, such as those of another strategy on the same universe. Indicators already computed
        are kept.
        """
        known = {id(x) for x in self.indicators}
        self.indicators = self.indicators + tuple(x for x in indicators if id(x) not in known)

    def indicator(self, node: Qubx | QubxOutput | TakerImbalance) -> np.ndarray:
        """
        Values at each decision of an indicator computed by a numba plugin (its `numba`), NaN elsewhere.
        """
        if node.numba not in self._values:
            self.need((node,))
        self._replay()
        return self._values[node.numba]

    def qubx(self, node: Qubx, name: str | None, index: int) -> np.ndarray:
        """
        Output `name` (None: the main output) at `index` (0: the last value) of a Qubx indicator at each decision, NaN
        elsewhere.

        The outputs of all Qubx indicators the strategies read and not computed yet are computed together, in one run
        of each symbol's series.
        """
        if name is None and node.numba is not None:
            return self.indicator(node if index == 0 else node.output(None, index))
        if (name, index) not in self._qubx.get(node.key, {}):
            self._replay_qubx(node, (name, index))
        return self._qubx[node.key][(name, index)]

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
        Computes the indicators not computed yet, per symbol over its spans (jet.indicators.SeriesReplay).

        Indicators read from prices and those read from volumes are computed apart. The series' age is computed with
        the first group.
        """
        todo = list({x.numba: x for x in self.indicators if self._numba(x) is not None and x.numba not in self._values}.values())  # fmt: skip
        if self._age is not None and not todo:
            return
        data = self.data
        n, bars = data.n_symbols, data.bars
        groups = [[x for x in todo if not self._reads_volume(x)], [x for x in todo if self._reads_volume(x)]]
        for g, nodes in enumerate(groups):
            if not nodes and (g == 1 or self._age is not None):
                continue
            for x in nodes if g == 1 else ():
                name, source, _, _ = x.numba
                for col in NumbaIndicator.named(name).columns(source):
                    if col not in ("open", "high", "low", "close") and getattr(data, col) is None:
                        reads = "quote_volume=True" if col == "quote_volume" else "volumes=True"
                        raise ValueError(f"{x!r} reads {col} and the data has none (load(..., {reads}) reads it)")
            results = self._replay_group(nodes, with_volume=g == 1)
            values = np.full((len(nodes), n, bars), np.nan)
            for c, r in enumerate(results):
                k = (r["time"] - self.decide_at - data.grid[0]) // data.bar_ns
                values[:, c, k] = r["values"].T
                self._history(values, c, k, r)
                if g == 0:
                    if self._age is None:
                        self._age = np.full((n, bars), np.nan)
                    self._age[c, k] = r["time"] - r["oldest"]
            self._values |= {node.numba: values[i] for i, node in enumerate(nodes)}

    def _history(self, values: np.ndarray, c: int, decided: np.ndarray, r: dict[str, np.ndarray]) -> None:
        """
        Writes the indicators' values on the history bars before a span's first decision (SeriesReplay's `history`),
        as the indicators made then hold them, on symbol c's bars with no decision (`decided`): a value a decision read
        is kept. Of two spans' histories on one bar, the later span's is kept.
        """
        k = (r["history_time"] - self.data.grid[0]) // self.data.bar_ns
        free = ~np.isin(k, decided)
        values[:, c, k[free]] = r["history"][free].T

    @staticmethod
    def _reads_volume(x: Expr) -> bool:
        # - reads a column beyond the prices: volume, bought_volume or quote_volume
        name, source, _, _ = x.numba
        return any(c not in ("open", "high", "low", "close") for c in NumbaIndicator.named(name).columns(source))

    def _volume_columns(self, c: int, ok: np.ndarray) -> list[np.ndarray]:
        # - volume, bought volume and quote volume of symbol c on the bars `ok`, in SeriesReplay.COLUMNS' order; a
        # - column the data lacks reads 0
        data = self.data
        return [np.zeros(int(ok.sum())) if a is None else a[c, ok] for a in (data.volume, data.bought_volume, data.quote_volume)]  # fmt: skip

    @staticmethod
    def _numba(x: Expr) -> tuple[str, str, tuple, int] | None:
        # - how a numba plugin computes an indicator (Qubx with a plugin, its main output read back, or
        # - TakerImbalance), or None
        return x.numba if isinstance(x, (Qubx, QubxOutput, TakerImbalance)) else None

    def _replay_group(self, nodes: list[Qubx | QubxOutput | TakerImbalance], with_volume: bool) -> list[dict[str, np.ndarray]]:  # fmt: skip
        data = self.data
        specs = tuple(x.numba for x in nodes)
        replay = SeriesReplay(f"{data.bar_ns // 60_000_000_000}Min", data.bar_ns, self.decide_at)  # fmt: skip

        def symbol(c: int) -> dict[str, np.ndarray]:
            ok = ~np.isnan(data.open[c])
            columns = [data.open[c, ok], data.high[c, ok], data.low[c, ok], data.close[c, ok]]
            if with_volume:
                columns += self._volume_columns(c, ok)
            times, values = data.grid[ok], np.stack(columns, axis=1)
            parts = [replay.span(times, values, *s, specs) for s in self.spans(c)]
            if not parts:
                parts = [dict(time=np.zeros(0, dtype=np.int64), close=np.zeros(0), oldest=np.zeros(0, dtype=np.int64), values=np.zeros((0, len(specs))), history_time=np.zeros(0, dtype=np.int64), history=np.zeros((0, len(specs))))]  # fmt: skip
            return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

        # - symbols in threads: the kernels and numpy's work on long arrays run without Python's lock
        with ThreadPoolExecutor(max_workers=min(8, data.n_symbols)) as pool:
            return list(pool.map(symbol, range(data.n_symbols)))

    def _replay_qubx(self, node: Qubx, output: tuple[str | None, int]) -> None:
        """
        Computes `output` of `node` and every output of a Qubx indicator the strategies read that is not computed yet
        (jet.indicators.SeriesReplay.qubx_span).

          1. Each symbol's series is run once over each of its spans, with all these indicators made on it.
          2. Symbols are done one by one, since Qubx's code holds Python's lock.
        """
        asked: dict[tuple, tuple[Qubx, set]] = {node.key: (node, {output})}
        for x in self.indicators:
            if isinstance(x, (Qubx, QubxOutput)) and x.numba is None:
                ind, out = (x, (None, 0)) if isinstance(x, Qubx) else (x.indicator, (x.name, x.index))
                asked.setdefault(ind.key, (ind, set()))[1].add(out)
        todo = [(ind, sorted(outs - set(self._qubx.get(key, {})), key=lambda o: ("" if o[0] is None else o[0], o[1]))) for key, (ind, outs) in asked.items()]  # fmt: skip
        todo = [(ind, outs) for ind, outs in todo if outs]
        if todo:
            self._replay_qubx_group(todo)

    def _replay_qubx_group(self, made: list[tuple[Qubx, list[tuple[str | None, int]]]]) -> None:
        data = self.data
        replay = SeriesReplay(f"{data.bar_ns // 60_000_000_000}Min", data.bar_ns, self.decide_at)  # fmt: skip
        n_out = sum(len(outs) for _, outs in made)
        values = np.full((n_out, data.n_symbols, data.bars), np.nan)
        volumes = data.volume is not None and data.bought_volume is not None
        for c in range(data.n_symbols):
            ok = ~np.isnan(data.open[c])
            columns = [data.open[c, ok], data.high[c, ok], data.low[c, ok], data.close[c, ok]]
            if volumes:
                columns += [data.volume[c, ok], data.bought_volume[c, ok]]
            times, rows = data.grid[ok], np.stack(columns, axis=1)
            spans = [replay.qubx_span(times, rows, *span, made) for span in self.spans(c)]
            decided = []
            for r in spans:
                k = (r["time"] - self.decide_at - data.grid[0]) // data.bar_ns
                values[:, c, k] = r["values"].T
                decided.append(k)
            for r in spans:
                self._history(values, c, np.concatenate(decided), r)
        j = 0
        for ind, outs in made:
            held = self._qubx.setdefault(ind.key, {})
            for out in outs:
                held[out] = values[j]
                j += 1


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


class BeforeOpenView:
    """
    Values as a decision just after a bar's open, before its first update, reads them (at(...) with after=None): the
    bar before's values, except what changes at its own times, read as of the decision's time, `at` into the bar:

      1. Fields from records (funding, market caps). A funding payment at 00:00:00.05 is seen by a decision at
         00:00:01, as in Qubx. Fields of the store's feature tables: the bar before's row, known at its close.
      2. Values held from a schedule's times (x.at(...)), dated sets and a top's rows, when they change at or before
         the decision's time into the bar. A universe set at 06:00:00 is the one a decision at 06:00:01 sums across,
         as the engine applies it first (Qubx runs both in time order).

    Expressions that read none of those are the whole-bar Evaluation's own values (computed once).
    """

    RECORDS = ("funding_rate", "funding_payment", "capitalization", "total_volume", "funding_interval_hours")  # - fields from records with their own times

    def __init__(self, ev: Evaluation, at: int) -> None:
        self.ev, self.at = ev, at
        self._columns: dict[str, np.ndarray] = {}
        self._kept: dict[int, tuple[Expr, Any]] = {}
        self._seen: dict[int, np.ndarray | None] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.ev, name)

    def column(self, name: str) -> np.ndarray:
        if name in self.ev.data.tables:
            # - the decision reads the bar before, whose row is known at its close
            return self.ev.data.column(name)
        if name not in self.RECORDS:
            return self.ev.column(name)
        if name not in self._columns:
            raw = getattr(self.ev.data, name)(self.at)
            # - as Evaluation.column: payments stay NaN between, held fields are carried over bars with no value
            self._columns[name] = raw if name == "funding_payment" else forward_filled(np.ascontiguousarray(raw))
        return self._columns[name]

    def coins(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.ev.data.coins(name, self.at)

    def value(self, expr: Expr, keep: bool = False) -> Any:
        if not self.differs(expr):
            return self.ev.value(expr, keep)
        hit = self._kept.get(id(expr))
        if hit is None:
            seen = self.changes_seen(expr)
            if seen is None:
                hit = (expr, expr.evaluate(self))
            else:
                # - at bar k - 1, which the decision in bar k reads: bar k's value where it changed by the decision
                whole = expr.evaluate(self) if any(self.differs(c) for c in expr.children()) else self.ev.value(expr)
                out = np.array(np.broadcast_to(whole, np.shape(whole)))
                k = np.flatnonzero(seen)
                out[..., k - 1] = out[..., k]
                hit = (expr, out)
            self._kept[id(expr)] = hit
        return hit[1]

    def differs(self, expr: Expr) -> bool:
        """
        Whether the expression reads a record field, or a value or set changing at or before the decision's time.
        """
        from jet.expressions import Column

        tables = self.ev.data.tables
        return any(
            (isinstance(n, Column) and (n.name in self.RECORDS or n.name in tables)) or self.changes_seen(n) is not None
            for n in expr.nodes()
        )

    def changes_seen(self, node: Expr) -> np.ndarray | None:
        """
        For a held value, a dated set or a top: True at the bars k (k >= 1) where it changes at or before the
        decision's time into bar k. None for other expressions, and when it never does.
        """
        from jet.runvalues import Held
        from jet.sets import Dated
        from jet.universe import Top

        if id(node) in self._seen:
            return self._seen[id(node)]
        data = self.ev.data
        out = None
        match node:
            # - one taken after its bar's first update is not known to a decision before that update
            case Held() if node.after != "open":
                since = node.fires(int(data.grid[0]), int(data.grid[-1]) + data.bar_ns - 1) - data.grid[0]
                k = since[since % data.bar_ns <= self.at] // data.bar_ns
                out = np.zeros(data.bars, dtype=np.bool_)
                out[k[(k >= 1) & (k < data.bars)]] = True
            case Dated():
                # - a dated list applies from the first bar opening at or after its date
                out = np.ones(data.bars, dtype=np.bool_)
            case Top() if node.at_ns % data.bar_ns <= self.at:
                out = np.ones(data.bars, dtype=np.bool_)
        if out is not None:
            out[0] = False
            if not out.any():
                out = None
        self._seen[id(node)] = out
        return out


class OpenView:
    """
    Values as a decision just after a bar's first update reads them (at(..., after="open")): the bar holds only its
    open, the bars before it are whole.

      1. A price column (open, high, low, close) at a bar is the bar's open, or the last close before it where the bar
         has no open.
      2. x.lag(...) reads the whole bars before.
      3. Arithmetic, comparisons, iff, numbers, arrays, sets, Instrument fields, schedule(...) and values grouped across
         rows (groupby) are computed from those.
      4. A value reading none of the bar's prices, given the decision's time into the bar (`at`), is the one a decision
         at that time just before the bar's first update reads (BeforeOpenView): the bar before's whole values,
         records, held values and sets as of that time.
      5. Anything else (indicators and windows of time over the bar's open) raises: not built for these decisions yet.

    Everything else (the universe, the bars, the offsets) is the whole-bar Evaluation's.
    """

    PRICES = ("open", "high", "low", "close")  # - columns a bar holding only its open has

    def __init__(self, ev: Evaluation, at: int | None = None) -> None:
        self.ev = ev
        self.at = at  # - the decision's time into its bar (ns), None when not known
        self._columns: dict[str, np.ndarray] = {}
        self._before: BeforeOpenView | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.ev, name)

    def column(self, name: str) -> np.ndarray:
        if name not in self.PRICES:
            raise NotImplementedError(f"{name} in a decision at after='open': a bar holding only its open has prices only")  # fmt: skip
        if "open" not in self._columns:
            close = self.ev.column("close")
            before = np.concatenate([np.full((close.shape[0], 1), np.nan), close[:, :-1]], axis=1)
            self._columns["open"] = np.where(np.isnan(self.ev.data.open), before, self.ev.data.open)
        return self._columns["open"]

    def value(self, expr: Expr, keep: bool = False) -> Any:
        from jet.expressions import Array, Binary, Column, Const, Iff, IfHasPosition, InstrumentField, InUniverse, IsIn, Time, Unary  # fmt: skip
        from jet.methods import AcrossGroups
        from jet.schedules import Schedule
        from jet.sets import Instruments

        from jet.runvalues import Held

        match expr:
            case Lag():
                return Lag(expr.x, expr.length).evaluate(self.ev)
            case Held(after="open"):
                # - taken after its bar's first update: the whole-bar values are already the ones known then
                return self.ev.value(expr)
        direct = (Binary, Unary, Iff, Const, Array, IsIn, InstrumentField, InUniverse, Instruments, Schedule, IfHasPosition, Time, AcrossGroups, Lag)  # fmt: skip
        nodes = expr.nodes()
        handled = all(isinstance(n, direct) or (isinstance(n, Column) and n.name in self.PRICES) or isinstance(n, Held) and n.after == "open" for n in nodes)  # fmt: skip
        if self.at is not None and not handled and not any(isinstance(n, Column) and n.name in self.PRICES for n in nodes):  # fmt: skip
            if self._before is None:
                self._before = BeforeOpenView(self.ev, self.at)
            # - index k - 1 of the view is the decision of bar k
            v = np.asarray(self._before.value(expr))
            if v.ndim == 0 or v.shape[-1] != self.ev.data.bars:
                return v
            out = np.zeros(v.shape, dtype=np.bool_) if v.dtype == np.bool_ else np.full(v.shape, np.nan)
            out[..., 1:] = v[..., :-1]
            return out
        match expr:
            case Column() | Binary() | Unary() | Iff() | Const() | Array() | IsIn() | InstrumentField() | InUniverse() | Instruments() | Schedule() | IfHasPosition() | Time() | AcrossGroups():  # fmt: skip
                return expr.evaluate(self)
        raise NotImplementedError(f"{expr!r} in a decision at after='open' is not built yet: prices, lag, arithmetic, comparisons, iff, groupby and values over no price of the bar are")  # fmt: skip
