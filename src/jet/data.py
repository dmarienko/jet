"""
Market data a run reads: bars of several symbols on one time grid.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from jet.lengths import Length


@dataclass
class Funding:
    """
    Funding payments, sorted by time and then by symbol.

    A venue can record one payment twice a few milliseconds apart. Qubx books both, so both are kept.
    """

    time: np.ndarray  # - payment times (ns)
    symbol: np.ndarray  # - index of each payment's symbol in MarketData.symbols
    rate: np.ndarray  # - funding rate applied to the position held at payment time

    @classmethod
    def of(cls, records: list[tuple[np.ndarray, int, np.ndarray]]) -> "Funding":
        """
        Builds the payments from (times, symbol index, rates), one tuple per symbol.
        """
        if not records:
            return cls(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
        time = np.concatenate([np.asarray(t, dtype=np.int64) for t, _, _ in records])
        symbol = np.concatenate([np.full(len(t), c, dtype=np.int64) for t, c, _ in records])
        rate = np.concatenate([np.asarray(r, dtype=np.float64) for _, _, r in records])
        order = np.lexsort((symbol, time))
        return cls(time[order], symbol[order], rate[order])


@dataclass(eq=False, repr=False)
class MarketData:
    """
    Bars of several symbols on one time grid, with each symbol's trading rules at its venue.

    Bar arrays are (symbols, bars), one row per symbol in the order of `symbols`. Trading rules come from Qubx's
    instrument lookup.

    Example: MarketData("2024-03-01", "1m", ["BTCUSDT"], open, high, low, close, tick_size, lot_size, min_size,
    min_notional)
    """

    start: Any  # - open time of the first bar (anything pd.Timestamp reads)
    timeframe: Length  # - bar length, e.g. "1m" or "1h"
    symbols: list[str]  # - symbols in the order of the array rows
    open: np.ndarray  # - (symbols, bars) open prices, NaN where a symbol has no bar (the engine then gets no update)
    high: np.ndarray  # - (symbols, bars) high prices
    low: np.ndarray  # - (symbols, bars) low prices
    close: np.ndarray  # - (symbols, bars) close prices
    tick_size: np.ndarray  # - price step per symbol
    lot_size: np.ndarray  # - quantity step per symbol
    min_size: np.ndarray  # - smallest order quantity per symbol
    min_notional: np.ndarray  # - smallest order value per symbol, in the quote currency
    volume: np.ndarray | None = None  # - (symbols, bars) volume (None: not loaded)
    bought_volume: np.ndarray | None = None  # - (symbols, bars) taker buy volume (None: not loaded)
    quote_volume: np.ndarray | None = None  # - (symbols, bars) value traded, in the quote currency (None: not loaded)
    funding: Funding | None = None  # - funding payments (None: not loaded)
    # - extra bars by (symbol, timeframe), each a frame indexed by bar open time
    series: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)
    # - extra tables by name, e.g. "caps" and "daily_bars" for a universe
    aux: dict[str, pd.DataFrame] = field(default_factory=dict)
    exchange: str | None = None  # - exchange of the rows as Qubx names it (None: not named)
    # - Qubx MarketType name of the rows, e.g. "SWAP" or "STOCK"; with exchange, it names the rows of a set whose
    # - exchange has no instruments in Qubx's lookup (exchanges.stocks("NASDAQ"))
    market_type: str | None = None
    quote: str | None = None  # - quote currency of the rows not in Qubx's lookup
    calendar: str | None = None  # - trading calendar of the rows not in Qubx's lookup, e.g. "XNAS" (None: 24/7)
    grid: np.ndarray = field(init=False)  # - bar open times in ns, derived from start and timeframe
    bar_ns: int = field(init=False)  # - bar length in ns
    _instruments: list | None = field(default=None, init=False)  # - each row's Instrument, kept once looked up

    DAY_NS = 86_400 * 1_000_000_000  # - one day in ns

    def __post_init__(self) -> None:
        self.timeframe = Length.of(self.timeframe)
        self.bar_ns = self.timeframe.ns
        self.symbols = list(self.symbols)
        self.grid = pd.Timestamp(self.start).value + np.arange(np.shape(self.open)[-1], dtype=np.int64) * self.bar_ns
        shape = (len(self.symbols), len(self.grid))
        for name in ("open", "high", "low", "close", "volume", "bought_volume", "quote_volume"):
            a = getattr(self, name)
            if a is None:
                continue
            if np.shape(a) != shape:
                raise ValueError(f"{name} has shape {np.shape(a)}, expected (symbols, bars) = {shape}")
            setattr(self, name, np.ascontiguousarray(a, dtype=np.float64))
        for name in ("tick_size", "lot_size", "min_size", "min_notional"):
            a = np.asarray(getattr(self, name), dtype=np.float64)
            if a.shape != (len(self.symbols),):
                raise ValueError(f"{name} has shape {a.shape}, expected one value per symbol ({len(self.symbols)},)")
            setattr(self, name, a)

    def __repr__(self) -> str:
        return f"MarketData({self.timeframe}, {self.n_symbols} symbols, {self.bars:,} bars from {pd.Timestamp(self.start)})"  # fmt: skip

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def bars(self) -> int:
        return len(self.grid)

    def value(self, expr: Any) -> Any:
        """
        Evaluates an expression on this data.
        """
        return expr.evaluate(self)

    def instruments(self) -> list[Any]:
        """
        Each row's Qubx Instrument:

          1. The one Qubx's lookup holds on `exchange`.
          2. When the lookup holds none and `market_type` is named, one made from the data: the row's symbol as its
             base, `quote`, `calendar`, and the row's tick, lot and minimum sizes.
          3. Otherwise None.
        """
        if self._instruments is None:
            from qubx.core.basics import Instrument, MarketType
            from qubx.core.lookups import lookup

            out = []
            for c, s in enumerate(self.symbols):
                i = None if self.exchange is None else lookup.find_symbol(self.exchange, s)
                if i is None and self.exchange is not None and self.market_type is not None:
                    q = self.quote or ""
                    i = Instrument(
                        s, MarketType[self.market_type], self.exchange, s, q, q, s, float(self.tick_size[c]),
                        float(self.lot_size[c]), float(self.min_size[c]), float(self.min_notional[c]),
                        calendar=self.calendar,
                    )  # fmt: skip
                out.append(i)
            self._instruments = out
        return self._instruments

    def funding_rate(self) -> np.ndarray:
        """
        (symbols, bars) the last funding rate paid, held on every bar until the next payment, from the bar the payment
        falls in; NaN before the first (Dmitry, 2026-12-10).
        """
        return pd.DataFrame(self.funding_payment().T).ffill().to_numpy().T

    def funding_payment(self) -> np.ndarray:
        """
        (symbols, bars) the funding rate of each payment on the bar the payment falls in, NaN on the other bars.
        """
        if self.funding is None:
            raise ValueError("funding_rate reads the funding payments: load(..., funding=True)")
        f = self.funding
        out = np.full((self.n_symbols, self.bars), np.nan)
        k = np.searchsorted(self.grid, f.time, side="right") - 1
        inside = (k >= 0) & (k < self.bars)
        # - records are in time order, so a later payment in the same bar is written last
        out[f.symbol[inside], k[inside]] = f.rate[inside]
        return out

    def capitalization(self) -> np.ndarray:
        """
        (symbols, bars) each row's asset's market cap: on every bar of a day, the last record before the day starts
        (as Top ranks), the asset being the Instrument's underlying (PEPE for 1000PEPEUSDT). Read from aux "caps".
        """
        caps = self.aux.get("caps")
        if caps is None:
            raise ValueError("capitalization reads the market caps: load(..., caps=True, aux=<storage>)")
        day_start = self.grid - self.grid % self.DAY_NS
        out = np.full((self.n_symbols, self.bars), np.nan)
        by_asset = {a: g for a, g in caps.groupby("asset")}
        for c, i in enumerate(self.instruments()):
            asset = None if i is None else (i.underlying.code if i.underlying is not None else i.base)
            g = by_asset.get(asset)
            if g is None:
                continue
            g = g.sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last")
            times = g["timestamp"].values.astype("datetime64[ns]").astype(np.int64)
            j = np.searchsorted(times, day_start, side="left") - 1
            ok = j >= 0
            out[c, ok] = g["value"].to_numpy(np.float64)[j[ok]]
        return out

    def closes_of(self, period_ns: int) -> np.ndarray:
        """
        Marks the bars whose close ends a whole period (UTC). With one hour, the last bar of each hour is marked.
        """
        return (self.grid + self.bar_ns) % period_ns == 0

    def position_of(self, time_ns: int) -> int:
        """
        Index of the first bar opening at or after `time_ns`.
        """
        return int(np.searchsorted(self.grid, time_ns))
