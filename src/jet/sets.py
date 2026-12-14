"""
Sets of instruments: the rows a strategy reads and trades.

A set is built from an exchange's instruments in Qubx's lookup and narrowed or joined:

    U = exchanges.perps("BINANCE.UM", quoted="USDT")
    U["BTCUSDT"], U[["BTCUSDT", "ETHUSDT"]]      # - rows by symbol
    U[~U.base.isin(["USDC", "FDUSD"])]           # - rows where a condition holds
    U[frame]                                     # - rows that change at the frame's dates
    B + H                                        # - the rows of both sets

Fields are read off a set: U.close, U.base, universe.close (a column of the data, or of the row's Qubx Instrument). A set evaluates to a (symbols,
bars) mask, True where the row is in the set at that bar, so any true / false expression over rows can be a universe.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Binary, Const, Expr, InstrumentField, IsIn, Unary, instrument_fields


class Instruments(Expr):
    """
    Base of the sets of instruments.

      1. `listed()`: the Qubx Instruments the set may hold at any time, what a load reads.
      2. `evaluate(data)`: (symbols, bars) mask of the data's rows in the set at each bar.
    """

    def listed(self) -> list[Any]:
        raise NotImplementedError

    def exchanges(self) -> set[str]:
        return {i.exchange for i in self.listed()}

    def known(self) -> set[str] | None:
        """
        Symbols the set may hold, each also as "EXCHANGE:SYMBOL", None when its rows come from the data (an exchange
        with no instruments in Qubx's lookup, exchanges.stocks("NASDAQ")).
        """
        listed = self.listed()
        return {i.symbol for i in listed} | {f"{i.exchange}:{i.symbol}" for i in listed} or None

    def __getitem__(self, key: Any) -> "Instruments":
        """
        Rows of the set picked by `key`:

          1. A symbol: that row. A symbol the set does not hold raises an error.
          2. A list of symbols: those rows. Symbols the set does not hold are skipped, with one warning naming them.
             On a set whose rows come from the data, the symbols are taken as given.
          3. A frame or series of dated lists: rows that change at the dates (Dated.read).
          4. An expression: rows where it is true at each bar.
        """
        match key:
            case str():
                return Named.pick(self, (key,), strict=True)
            case list() | tuple() | set() | frozenset() | np.ndarray() | pd.Index():
                return Named.pick(self, tuple(key))
            case pd.DataFrame() | pd.Series():
                return Dated.read(self, key)
            case Expr():
                return Selected(self, key)
        raise TypeError(f"a set is indexed by a symbol, a list of symbols, a dated frame or an expression, not {type(key).__name__}")  # fmt: skip

    def __add__(self, other: Any) -> "Instruments":
        if not isinstance(other, Instruments):
            raise TypeError(f"a set is added only to another set (the rows of both), not to {type(other).__name__}")
        return Union(self, other)

    def __radd__(self, other: Any) -> "Instruments":
        if not isinstance(other, Instruments):
            raise TypeError(f"a set is added only to another set (the rows of both), not to {type(other).__name__}")
        return Union(other, self)

    def select(self, n: int, by: Any, **options: Any) -> "Instruments":
        """
        The `n` rows chosen each day by `by`, largest first, with filters to join and to stay, held rows kept while
        ranked within `stay_to`, and near-duplicates left out (jet.selection.Selection), e.g.
        P.select(40, by=P.capitalization, join=newcomer, stay=incumbent, stay_to=50, distinct=0.5).
        """
        from jet.selection import Selection

        return Selection(self, (), (), n=n, by=Expr.wrap(by), **options)

    def fees(self, maker: float, taker: float) -> Any:
        """
        Fee rates of this set's instruments: costs(U.fees(maker=0.0002, taker=0.0005) + funding()). A set over more
        than one exchange, quote or market type raises: the rates would not say which instruments they are for.
        """
        from jet.portfolio import Fees

        listed = self.listed()
        for what, values in (
            ("exchange", self.exchanges()),
            ("quote", {i.quote for i in listed}),
            ("market type", {i.market_type.name for i in listed}),
        ):
            if len(values) > 1:
                raise ValueError(f"{self!r}.fees(...): the set holds more than one {what} ({', '.join(sorted(map(str, values)))}); declare fees on a set of one, e.g. exchanges.perps(exchange, quoted=...)")  # fmt: skip
        return Fees(maker, taker, self)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return Expr.field(name, self)

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *instrument_fields(), "time", "age"})

    @staticmethod
    def mask_of(data: Any, x: Any) -> np.ndarray:
        """
        (symbols, bars) mask of a true / false value on `data`: NaN and 0 are false. A value read off a set is false
        outside that set's rows: (U[cond].close > 0) holds no row U[cond] leaves out.
        """
        v = np.asarray(data.value(x) if isinstance(x, Expr) else x)
        if v.dtype != np.bool_:
            v = np.nan_to_num(v.astype(np.float64), nan=0.0) != 0
        mask = np.broadcast_to(v, (data.n_symbols, data.bars))
        rows = Expr.rows_of(x) if isinstance(x, Expr) and not isinstance(x, Instruments) else None
        return mask if rows is None else mask & Instruments.mask_of(data, rows)

    @staticmethod
    def outermost(x: Expr) -> list["Instruments"]:
        """
        The sets an expression reads, not those inside them: for U[cond], U[cond] alone.
        """
        out: list[Instruments] = []

        def walk(node: Expr) -> None:
            if isinstance(node, Instruments):
                if not any(node is s for s in out):
                    out.append(node)
                return
            for child in node.children():
                walk(child)

        walk(x)
        return out

    @staticmethod
    def listed_in(x: Expr) -> list[Any]:
        """
        The Qubx Instruments an expression's sets may hold, each once, by (exchange, symbol).
        """
        seen: dict[tuple[str, str], Any] = {}
        for s in Instruments.outermost(x):
            for i in s.listed():
                seen.setdefault((i.exchange, i.symbol), i)
        return list(seen.values())

    @staticmethod
    def named_in(x: Expr) -> dict[tuple[str, str], "Listed"]:
        """
        The rows an expression's sets pick by symbol from a set with no instruments in Qubx's lookup, e.g.
        exchanges.stocks("NASDAQ", ...)[["AAPL", "MSFT"]], as (exchange, symbol) -> the exchange's set they are picked
        from (its sizes and calendar): the rows a load reads for them.
        """
        seen: dict[tuple[str, str], Listed] = {}
        for node in x.nodes():
            if not isinstance(node, (Named, Dated)) or node.of.known() is not None:
                continue
            names = node.names if isinstance(node, Named) else [s for names in node.lists for s in names]
            bases = [n for n in node.of.nodes() if isinstance(n, Listed)]
            if len(bases) != 1:
                raise ValueError(f"{node!r}: symbols picked from sets of several exchanges with no instruments in Qubx's lookup name no exchange")  # fmt: skip
            for s in names:
                seen[(bases[0]._exchange, s)] = bases[0]
        return seen

    @staticmethod
    def market_types_in(x: Expr) -> set[str]:
        """
        The Qubx market types of the exchanges' sets an expression reads, e.g. {"STOCK"} for exchanges.stocks(...).
        """
        return {node._market_type for node in x.nodes() if isinstance(node, Listed)}

    def _data_rows(self, data: Any, names: set[str]) -> np.ndarray:
        # - rows of the data whose symbol is in `names`, on the data's exchange (any when the data names none); on data
        # - over several exchanges, the rows of the set's instruments named in `names` by symbol or "EXCHANGE:SYMBOL"
        if getattr(data, "exchanges", None) is not None:
            known = self.known()
            if known is None:
                return np.array([s in names for s in data.symbols], dtype=np.bool_)
            wanted = {(i.exchange, i.symbol) for i in self.listed() if i.symbol in names or f"{i.exchange}:{i.symbol}" in names}  # fmt: skip
            return np.array([p in wanted for p in data.row_pairs()], dtype=np.bool_)
        ex = getattr(data, "exchange", None)
        hit = np.array([s in names for s in data.symbols], dtype=np.bool_)
        if ex is not None and ex not in self.exchanges():
            hit[:] = False
        return hit


@dataclass(eq=False, repr=False)
class Listed(Instruments):
    """
    The instruments of one exchange and market type in Qubx's lookup, delisted ones included.

    When the lookup holds none (stocks, CFDs), the rows are the data's, on data naming this exchange and market type
    (MarketData.exchange, .market_type), with Instruments made from the data (MarketData.instruments). A load reads
    the rows picked from the set by symbol, with the set's sizes and calendar.

    Written `exchanges.perps("BINANCE.UM", quoted="USDT")`, `exchanges.stocks("NASDAQ", calendar="XNAS", ...)`.
    """

    # - private, so that U.exchange, U.market_type and U.quote read the rows' Instrument fields as other sets do
    _exchange: str  # - exchange as Qubx names it, e.g. "BINANCE.UM"
    _market_type: str  # - Qubx MarketType name, e.g. "SWAP"
    _quote: str | None = None  # - quote currency (None: any)
    _listed: list | None = field(default=None, compare=False)  # - instruments read from the lookup, kept once read
    # - for rows the lookup lacks: tick, lot, minimum size and minimum notional (None: not given), session calendar
    _sizes: tuple[float, float, float, float] | None = None
    _calendar: str | None = None

    def listed(self) -> list[Any]:
        if self._listed is None:
            from qubx.core.lookups import lookup

            self._listed = [
                i
                for i in lookup.get_listings()
                if i.exchange == self._exchange
                and i.market_type.name == self._market_type
                and (self._quote is None or i.quote == self._quote)
            ]
        return self._listed

    def exchanges(self) -> set[str]:
        return {self._exchange}

    def evaluate(self, data: Any) -> np.ndarray:
        known = self.known()
        if known is not None:
            return np.broadcast_to(self._data_rows(data, known)[:, None], (data.n_symbols, data.bars))
        ex, mt = getattr(data, "exchange", None), getattr(data, "market_type", None)
        if (ex, mt) != (self._exchange, self._market_type):
            raise ValueError(f"Qubx's instrument lookup has no {self._market_type} instruments of {self._exchange}, so {self!r} takes the data's rows: the data names exchange={ex!r}, market_type={mt!r}")  # fmt: skip
        return np.ones((data.n_symbols, data.bars), dtype=np.bool_)

    def __repr__(self) -> str:
        what = {"SWAP": "perps", "STOCK": "stocks", "CFD": "cfd"}.get(self._market_type, self._market_type.lower())
        quoted = "" if self._quote is None else f", quoted={self._quote!r}"
        calendar = "" if self._calendar is None else f", calendar={self._calendar!r}"
        sizes = "" if self._sizes is None else ", " + ", ".join(f"{n}={v:g}" for n, v in zip(("tick_size", "lot_size", "min_size", "min_notional"), self._sizes))  # fmt: skip
        return f"exchanges.{what}({self._exchange!r}{quoted}{calendar}{sizes})"


@dataclass(eq=False, repr=False)
class Named(Instruments):
    """
    Rows of a set picked by symbol: U["BTCUSDT"] or U[["BTCUSDT", "ETHUSDT"]].
    """

    of: Instruments  # - set the rows are picked from
    names: tuple[str, ...]  # - symbols picked

    @classmethod
    def pick(cls, of: Instruments, names: tuple[str, ...], strict: bool = False) -> "Named":
        known = of.known()
        missing = [] if known is None else [s for s in names if s not in known]
        if missing and strict:
            raise KeyError(f"{of!r} holds no {missing[0]!r}")
        if missing:
            warnings.warn(f"{of!r}: skipped {len(missing)} symbols with no instrument: {', '.join(missing)}", stacklevel=3)  # fmt: skip
        return cls(of, tuple(s for s in dict.fromkeys(names) if s not in missing))

    def listed(self) -> list[Any]:
        names = set(self.names)
        return [i for i in self.of.listed() if i.symbol in names or f"{i.exchange}:{i.symbol}" in names]

    def known(self) -> set[str] | None:
        return None if self.of.known() is None else set(self.names)

    def exchanges(self) -> set[str]:
        return self.of.exchanges()

    def evaluate(self, data: Any) -> np.ndarray:
        return self.mask_of(data, self.of) & self._data_rows(data, set(self.names))[:, None]

    def ohlc(self, timeframe: str | None = None) -> Any:
        """
        Bars of the rows. One row's bars of another timeframe than the data's are read as their own series
        (jet.expressions.Bars), e.g. U["BTCUSDT"].ohlc("1d").close.
        """
        if timeframe is not None and len(self.names) == 1:
            from jet.expressions import Bars

            return Bars(timeframe, self.names[0])
        return super().ohlc(timeframe)

    def children(self) -> tuple[Expr, ...]:
        return (self.of,)

    def __repr__(self) -> str:
        return f"{self.of!r}[{self.names[0]!r}]" if len(self.names) == 1 else f"{self.of!r}[{list(self.names)!r}]"


@dataclass(eq=False, repr=False)
class Dated(Instruments):
    """
    Rows of a set that change at given dates: the list dated D holds from D on, until the next date.

    Before the first date the set is empty. Symbols the set does not hold are skipped, with one warning naming them.
    """

    of: Instruments  # - set the rows are picked from
    times: tuple[int, ...]  # - dates the lists apply from, in ns, ascending
    lists: tuple[tuple[str, ...], ...]  # - symbols of each date

    @classmethod
    def read(cls, of: Instruments, frame: pd.DataFrame | pd.Series) -> "Dated":
        """
        Dated lists from one of:

          1. A frame with columns date and symbol, one row per symbol per date.
          2. A series of lists with dates as its index.
          3. A true / false frame with times as its index and symbols as its columns.
        """
        match frame:
            case pd.DataFrame() if {"date", "symbol"} <= set(frame.columns):
                by = frame.groupby(pd.to_datetime(frame["date"]))["symbol"].apply(list)
            case pd.Series():
                by = frame.copy()
                by.index = pd.to_datetime(by.index)
                by = by.apply(list)
            case pd.DataFrame() if all(frame[c].dtype == np.bool_ for c in frame.columns):
                by = frame.apply(lambda row: [c for c, v in row.items() if v], axis=1)
                by.index = pd.to_datetime(by.index)
            case _:
                raise TypeError("a dated set is read from a frame with columns date and symbol, a series of lists with dates as its index, or a true / false frame of times by symbols")  # fmt: skip
        by = by.sort_index()
        known = of.known()
        missing = [] if known is None else sorted({s for names in by for s in names if s not in known})
        if missing:
            warnings.warn(f"{of!r}: skipped {len(missing)} symbols with no instrument: {', '.join(missing)}", stacklevel=3)  # fmt: skip
        index = pd.DatetimeIndex(by.index)
        times = tuple(int(t) for t in (index.tz_convert(None) if index.tz is not None else index).asi8)
        return cls(of, times, tuple(tuple(s for s in dict.fromkeys(names) if s not in missing) for names in by))

    def listed(self) -> list[Any]:
        names = {s for names in self.lists for s in names}
        return [i for i in self.of.listed() if i.symbol in names]

    def known(self) -> set[str] | None:
        return None if self.of.known() is None else {s for names in self.lists for s in names}

    def exchanges(self) -> set[str]:
        return self.of.exchanges()

    def evaluate(self, data: Any) -> np.ndarray:
        out = np.zeros((data.n_symbols, data.bars), dtype=np.bool_)
        starts = np.searchsorted(data.grid, np.array(self.times, dtype=np.int64), side="left")
        for k0, k1, names in zip(starts, [*starts[1:], data.bars], self.lists):
            out[self._data_rows(data, set(names)), k0:k1] = True
        return out & self.mask_of(data, self.of)

    def children(self) -> tuple[Expr, ...]:
        return (self.of,)

    def __repr__(self) -> str:
        return f"{self.of!r}[<{len(self.times)} dated lists>]"


@dataclass(eq=False, repr=False)
class Selected(Instruments):
    """
    Rows of a set where a condition holds at each bar: U[~U.base.isin([...])].
    """

    of: Instruments  # - set the rows are picked from
    condition: Expr  # - true / false value over the rows

    def listed(self) -> list[Any]:
        rows = self.of.listed()
        if not self._static():
            return rows
        keep = Instruments.mask_of(Rows(rows), self.condition)[:, 0]
        return [i for i, k in zip(rows, keep) if k]

    def exchanges(self) -> set[str]:
        return self.of.exchanges()

    def evaluate(self, data: Any) -> np.ndarray:
        return self.mask_of(data, self.of) & self.mask_of(data, self.condition)

    def _static(self) -> bool:
        # - True when the condition reads only Instrument fields, so the rows are known without market data
        def walk(node: Expr) -> bool:
            if isinstance(node, InstrumentField):
                return True
            if isinstance(node, Instruments):
                return True
            if not isinstance(node, (Binary, Unary, Const, IsIn)):
                return False
            return all(walk(c) for c in node.children())

        return walk(self.condition)

    def children(self) -> tuple[Expr, ...]:
        return (self.of, self.condition)

    def __repr__(self) -> str:
        return f"{self.of!r}[{self.condition!r}]"


@dataclass(eq=False, repr=False)
class Union(Instruments):
    """
    The rows of two sets: B + H.
    """

    a: Instruments  # - first set
    b: Instruments  # - second set

    def listed(self) -> list[Any]:
        seen: dict[tuple[str, str], Any] = {}
        for i in (*self.a.listed(), *self.b.listed()):
            seen.setdefault((i.exchange, i.symbol), i)
        return list(seen.values())

    def exchanges(self) -> set[str]:
        return self.a.exchanges() | self.b.exchanges()

    def evaluate(self, data: Any) -> np.ndarray:
        return self.mask_of(data, self.a) | self.mask_of(data, self.b)

    def children(self) -> tuple[Expr, ...]:
        return (self.a, self.b)

    def __repr__(self) -> str:
        return f"({self.a!r} + {self.b!r})"


class Rows:
    """
    Instruments as rows with no bars, to evaluate a condition over Instrument fields alone (Selected.listed).
    """

    bars = 1
    laid_from = None  # - as MarketData.laid_from: not laid out by sessions

    def __init__(self, instruments: list[Any]) -> None:
        self._instruments = instruments
        self.symbols = [i.symbol for i in instruments]
        self.exchange = None
        self.grid = np.zeros(1, dtype=np.int64)

    @property
    def n_symbols(self) -> int:
        return len(self._instruments)

    def instruments(self) -> list[Any]:
        return self._instruments

    def value(self, expr: Any) -> Any:
        return expr.evaluate(self)

    def column(self, name: str) -> np.ndarray:
        raise ValueError(f"a condition over {name} needs market data: the rows it picks are known only during a run")


class Exchanges:
    """
    The sets of an exchange's instruments in Qubx's lookup. Written `exchanges.perps("BINANCE.UM", quoted="USDT")`.
    """

    def perps(self, exchange: str, quoted: str | None = "USDT") -> Listed:
        """
        Perpetual swaps of `exchange` quoted in `quoted` (None: any quote).
        """
        return Listed(exchange, "SWAP", quoted)

    def stocks(self, exchange: str, calendar: str | None = None, tick_size: float | None = None, lot_size: float | None = None, min_size: float | None = None, min_notional: float | None = None) -> Listed:  # fmt: skip
        """
        Stocks of `exchange`. Qubx's lookup holds none: a load reads the rows picked by symbol,
        exchanges.stocks("NASDAQ", ...)[symbols], with these sizes (the same for each) and session calendar, e.g. "XNAS".
        """
        sizes = (tick_size, lot_size, min_size, min_notional)
        if any(v is None for v in sizes) and any(v is not None for v in sizes):
            raise ValueError("exchanges.stocks(...): give all four sizes, tick_size, lot_size, min_size and min_notional, or none")  # fmt: skip
        return Listed(exchange, "STOCK", _sizes=None if tick_size is None else tuple(float(v) for v in sizes), _calendar=calendar)  # fmt: skip

    def cfd(self, exchange: str) -> Listed:
        """
        Contracts for difference of `exchange`.
        """
        return Listed(exchange, "CFD")


exchanges = Exchanges()
