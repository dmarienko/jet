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
    # - hours between payments each record was paid for (the store's funding_interval_hours; None: not read)
    interval: np.ndarray | None = None

    @classmethod
    def of(cls, records: list[tuple]) -> "Funding":
        """
        Builds the payments from (times, symbol index, rates), or (times, symbol index, rates, intervals), one tuple
        per symbol.
        """
        if not records:
            return cls(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
        time = np.concatenate([np.asarray(r[0], dtype=np.int64) for r in records])
        symbol = np.concatenate([np.full(len(r[0]), r[1], dtype=np.int64) for r in records])
        rate = np.concatenate([np.asarray(r[2], dtype=np.float64) for r in records])
        order = np.lexsort((symbol, time))
        if all(len(r) > 3 for r in records):
            interval = np.concatenate([np.asarray(r[3], dtype=np.float64) for r in records])
            return cls(time[order], symbol[order], rate[order], interval[order])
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
    # - (symbols, bars) values of the fields read from the store's feature tables, by field name (load(fields=...))
    tables: dict[str, np.ndarray] = field(default_factory=dict)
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
    # - each row's exchange when the rows span several exchanges (None: the rows are on `exchange`); the rows are then
    # - named "EXCHANGE:SYMBOL", as Qubx's portfolio log names them, and `exchange` is None
    exchanges: tuple[str, ...] | None = None
    # - fields read at a finer timeframe than the bars (load(..., fields_timeframe=...)), on their own grid: data of the
    # - same rows whose tables hold them (None: none)
    fine: Any = None
    grid: np.ndarray = field(init=False)  # - bar open times in ns, derived from start and timeframe
    bar_ns: int = field(init=False)  # - bar length in ns
    _instruments: list | None = field(default=None, init=False)  # - each row's Instrument, kept once looked up
    _columns: dict = field(default_factory=dict, init=False)  # - columns as expressions read them, kept once made
    _coarse: dict = field(default_factory=dict, init=False)  # - the data's bars aggregated by timeframe, kept once made
    _sessions: list = field(default_factory=list, init=False)  # - sessions() once made, as its one element
    # - data laid out one bar per session (on_sessions): the number of bars of the data it was made from, and the index
    # - there of each of its bars (None: not laid out)
    laid_from: tuple[int, np.ndarray] | None = field(default=None, init=False)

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
        if self.exchanges is not None:
            self.exchanges = tuple(self.exchanges)
            if len(self.exchanges) != len(self.symbols) or self.exchange is not None:
                raise ValueError(f"exchanges names one exchange per row ({len(self.symbols)}), with exchange None; got {len(self.exchanges)} and exchange={self.exchange!r}")  # fmt: skip

    @staticmethod
    def row_name(exchange: str, symbol: str, several: bool) -> str:
        """
        A row's name: its symbol, or "EXCHANGE:SYMBOL" when the data's rows span several exchanges.
        """
        return f"{exchange}:{symbol}" if several else symbol

    def row_pairs(self) -> list[tuple[str | None, str]]:
        """
        Each row's (exchange, symbol): from `exchanges` and the row names, or the data's exchange and the row names.
        """
        if self.exchanges is None:
            return [(self.exchange, s) for s in self.symbols]
        return [(e, s.split(":", 1)[1]) for e, s in zip(self.exchanges, self.symbols)]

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

    def coarse(self, timeframe: Any) -> "MarketData":
        """
        The data's bars aggregated into bars of `timeframe`, a whole number of the data's bars, as Qubx's simulator
        builds a strategy's longer bars from the data's: open the first, high the highest, low the lowest, close the
        last, volumes summed; NaN where no bar of the data falls in. Kept once made.
        """
        tf = Length.of(timeframe)
        tf.bars(self.bar_ns)
        if tf.ns not in self._coarse:
            start = int(self.grid[0] - self.grid[0] % tf.ns)
            idx = (self.grid - start) // tf.ns
            n = int(idx[-1]) + 1

            def agg(a: np.ndarray | None, how: str) -> np.ndarray | None:
                if a is None:
                    return None
                g = pd.DataFrame(a.T).groupby(idx)
                r = g.sum(min_count=1) if how == "sum" else getattr(g, how)()
                out = np.full((self.n_symbols, n), np.nan)
                out[:, r.index.to_numpy()] = r.to_numpy().T
                return out

            self._coarse[tf.ns] = MarketData(
                pd.Timestamp(start), tf.text, self.symbols, agg(self.open, "first"), agg(self.high, "max"),
                agg(self.low, "min"), agg(self.close, "last"), self.tick_size, self.lot_size, self.min_size,
                self.min_notional, volume=agg(self.volume, "sum"), bought_volume=agg(self.bought_volume, "sum"),
                quote_volume=agg(self.quote_volume, "sum"), aux=self.aux, exchange=self.exchange,
                market_type=self.market_type, quote=self.quote, calendar=self.calendar, exchanges=self.exchanges,
            )  # fmt: skip
        return self._coarse[tf.ns]

    def one_series(self, symbol: str, timeframe: Any) -> "MarketData":
        """
        One symbol's bars of `timeframe` as data of one row: its series loaded with the data (`series`), with its own
        history, else the data's row of the symbol aggregated (coarse).
        """
        tf = Length.of(timeframe)
        frame = self.series.get((symbol, tf.text))
        if frame is None:
            if symbol not in self.symbols:
                raise KeyError(f"Bars({tf.text!r}, {symbol!r}): no such series in the data and no row of {symbol} to make it from")  # fmt: skip
            whole, c = self.coarse(tf), self.symbols.index(symbol)
            ex, plain = self.row_pairs()[c]
            pick = lambda a: None if a is None else a[c : c + 1]  # noqa: E731
            return MarketData(
                pd.Timestamp(int(whole.grid[0])), tf.text, [plain], pick(whole.open), pick(whole.high), pick(whole.low),
                pick(whole.close), whole.tick_size[c : c + 1], whole.lot_size[c : c + 1], whole.min_size[c : c + 1],
                whole.min_notional[c : c + 1], volume=pick(whole.volume), bought_volume=pick(whole.bought_volume),
                quote_volume=pick(whole.quote_volume), exchange=ex,
            )  # fmt: skip
        times = pd.DatetimeIndex(frame.index)
        grid = pd.date_range(times[0], times[-1], freq=pd.Timedelta(tf.ns, "ns"))
        f = frame.reindex(grid)
        col = lambda k: None if k not in f else f[k].to_numpy(np.float64)[None, :]  # noqa: E731
        one = np.ones(1)
        return MarketData(grid[0], tf.text, [symbol], col("open"), col("high"), col("low"), col("close"), one, one, one, one, volume=col("volume"), quote_volume=col("quote_volume"))  # fmt: skip

    def calendar_of_rows(self) -> str | None:
        """
        The session calendar of the rows (their Instruments' `calendar`, e.g. "XNAS"), or None when they trade every
        day. Rows of two calendars, or of a calendar and every day, raise an error: not built.
        """
        names = {(None if i is None or not i.calendar or i.calendar == "24/7" else i.calendar) for i in self.instruments()}  # fmt: skip
        if len(names) > 1:
            raise NotImplementedError(f"rows of several calendars in one data ({', '.join(sorted(str(n) for n in names))}): not built")  # fmt: skip
        return names.pop() if names else None

    def sessions(self) -> np.ndarray | None:
        """
        On daily bars of rows with a session calendar: True at the bars of its sessions (exchange_calendars), whose dates
        are the bars' open dates. None on other bars, and for rows trading every day. Kept once made.
        """
        if not self._sessions:
            name = self.calendar_of_rows() if self.bar_ns == self.DAY_NS else None
            mask = None
            if name is not None:
                import exchange_calendars

                first, last = pd.Timestamp(int(self.grid[0])), pd.Timestamp(int(self.grid[-1]))
                days = exchange_calendars.get_calendar(name, start=first, end=last).sessions_in_range(first, last)
                mask = np.isin(self.grid, pd.DatetimeIndex(days).tz_localize(None).asi8)
            self._sessions.append(mask)
        return self._sessions[0]

    def on_sessions(self) -> tuple["MarketData", np.ndarray]:
        """
        The data laid out one bar per session (sessions()), bar i stamped `first session + i days`, so that lengths in
        days count sessions; and the index in this data of each of its bars. Funding and extra series raise an error:
        not built on sessions.
        """
        mask = self.sessions()
        if mask is None or not mask.any():
            raise ValueError(
                "the data has no sessions: daily bars of rows with a session calendar, opening on the sessions' dates, have"
            )
        if self.funding is not None or self.series:
            raise NotImplementedError("funding or extra series on daily bars of a session calendar: not built")
        at = np.flatnonzero(mask)
        pick = lambda a: None if a is None else a[:, at]  # noqa: E731
        out = MarketData(
            pd.Timestamp(int(self.grid[at[0]])), self.timeframe.text, self.symbols, pick(self.open), pick(self.high),
            pick(self.low), pick(self.close), self.tick_size, self.lot_size, self.min_size, self.min_notional,
            volume=pick(self.volume), bought_volume=pick(self.bought_volume), quote_volume=pick(self.quote_volume),
            aux=self.aux, exchange=self.exchange, market_type=self.market_type, quote=self.quote, calendar=self.calendar,
            exchanges=self.exchanges,
        )  # fmt: skip
        out._instruments = self.instruments()
        out.laid_from = (self.bars, at)
        return out, at

    def column(self, name: str) -> np.ndarray:
        """
        (symbols, bars) a field as expressions read it: a column of a store table load(fields=...) read, NaN on a bar
        with no record; a bar column (open, high, low, close, volumes), NaN where the row has no bar, as in a pandas
        panel; from the funding payments, funding_rate and funding_interval_hours held from the last payment and
        funding_payment the rate on each payment's bar, NaN between; capitalization and total_volume held from their
        last record. Kept once made.
        """
        if name in self._columns:
            return self._columns[name]
        from jet.evaluation import forward_filled

        if name in self.tables:
            self._columns[name] = np.ascontiguousarray(self.tables[name], dtype=np.float64)
            return self._columns[name]
        if self.fine is not None and name in self.fine.tables:
            raise TypeError(f"{name} is read on its own {self.fine.timeframe} rows (load(..., fields_timeframe=...)): bring a value over it to the bars with .at(...), e.g. x.at('1h')")  # fmt: skip
        if name == "funding_payment":
            self._columns[name] = self.funding_payment()
            return self._columns[name]
        if name in ("funding_rate", "capitalization", "total_volume", "funding_interval_hours"):
            self._columns[name] = forward_filled(np.ascontiguousarray(getattr(self, name)()))
            return self._columns[name]
        raw = self.__dict__.get(name)
        if not (isinstance(raw, np.ndarray) and raw.shape == (self.n_symbols, self.bars)):
            # - bars read as fields only (load(..., fields_timeframe=...)) have no prices
            if name in ("open", "high", "low", "close") and self.open is None:
                raise ValueError(f"{name}: this data holds only fields read at their own {self.timeframe} (load(..., fields_timeframe=...)), not bars")  # fmt: skip
            raise ValueError(f"{name} is not in the data: a column of one of the store's tables is read with load(..., fields=({name!r},)); the bars' volumes with volumes=True or quote_volume=True, funding with funding=True")  # fmt: skip
        self._columns[name] = np.ascontiguousarray(raw, dtype=np.float64)
        return self._columns[name]

    def closed_column(self, name: str) -> np.ndarray:
        """
        A field of the store's feature tables as a decision in a bar's last second reads it: the bar before's row (NaN
        at the first bar), each row being known at its bar's close. Kept once made.
        """
        key = (name, "closed")
        if key not in self._columns:
            raw = self.column(name)
            self._columns[key] = np.concatenate([np.full((raw.shape[0], 1), np.nan), raw[:, :-1]], axis=1)
        return self._columns[key]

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
            for c, (ex, s) in enumerate(self.row_pairs()):
                i = None if ex is None else lookup.find_symbol(ex, s)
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

    def funding_rate(self, at: int | None = None) -> np.ndarray:
        """
        (symbols, bars) the last funding rate paid, held on every bar until the next payment, from the bar the payment
        falls in; NaN before the first. With `at`, as funding_payment(at).
        """
        return pd.DataFrame(self.funding_payment(at).T).ffill().to_numpy().T

    def funding_interval_hours(self, at: int | None = None) -> np.ndarray:
        """
        (symbols, bars) the hours between payments the last funding payment was paid for (the store's
        funding_interval_hours), held as funding_rate.
        """
        if self.funding is None or self.funding.interval is None:
            raise ValueError("funding_interval_hours reads the funding payments' intervals: load(..., funding=True) from a store whose funding_payment table has funding_interval_hours")  # fmt: skip
        return pd.DataFrame(self.funding_payment(at, values=self.funding.interval).T).ffill().to_numpy().T

    def funding_payment(self, at: int | None = None, values: np.ndarray | None = None) -> np.ndarray:
        """
        (symbols, bars) the funding rate of each payment on the bar the payment falls in, NaN on the other bars.

        With `at` (ns into a bar), as a decision `at` into the next bar reads them (at(...) just after a bar's open):
        index j holds the payments after grid[j] + at, up to grid[j + 1] + at.
        """
        if self.funding is None:
            raise ValueError("funding_rate reads the funding payments: load(..., funding=True)")
        f = self.funding
        out = np.full((self.n_symbols, self.bars), np.nan)
        if at is None:
            k = np.searchsorted(self.grid, f.time, side="right") - 1
        else:
            k = np.searchsorted(self.grid + self.bar_ns + at, f.time, side="left")
        inside = (k >= 0) & (k < self.bars)
        # - records are in time order, so a later payment in the same bar is written last
        out[f.symbol[inside], k[inside]] = (f.rate if values is None else values)[inside]
        return out

    def capitalization(self, at: int | None = None) -> np.ndarray:
        """
        (symbols, bars) each row's coin's market cap: the last record stamped before the bar's decision (in its last
        second), as Qubx's reader serves the records stamped before the current time. A record stamped at 00:00 of a
        day is the day's value, read from that time on: a refit at Sunday 00:00 reads the record stamped Saturday.

        A row's coins are those Qubx's lookup lists it for (find_instruments(base=coin)): the coin named by its base
        and the one named by its base without the multiplier (Instrument.asset: PEPE for 1000PEPEUSDT). With both in
        the table, the row reads the larger value, as quantkit's pickers take coins largest first and keep a row at the
        first coin listing it. Read from aux "caps". With `at`, index j holds the value as of grid[j + 1] + at, as a
        decision then reads it.
        """
        return self.coin_field("capitalization", at)

    def total_volume(self, at: int | None = None) -> np.ndarray:
        """
        (symbols, bars) each row's coin's total volume traded (the store's total_volume, in USD), read and matched
        to the row as capitalization. Read from aux "total_volume".
        """
        return self.coin_field("total_volume", at)

    # - fields of the coins' own records -> the aux table holding them and the message when it is not loaded
    COINS = {
        "capitalization": ("caps", "capitalization reads the market caps: load(..., caps=True, aux=<storage>)"),
        "total_volume": ("total_volume", "total_volume reads the coins' total volumes: load(..., caps=True, aux=<storage>)"),
    }  # fmt: skip
    COIN_DAYS = 5  # - across coins, a coin counts while its last record is stamped at most this many days before
    SECOND = 1_000_000_000  # - one second in ns

    def coin_records(self, name: str) -> pd.DataFrame:
        """
        Records (timestamp, asset, value) of a field of the coins (COINS), in time order, the last of equal times kept.
        """
        table, missing = self.COINS[name]
        records = self.aux.get(table)
        if records is None:
            raise ValueError(missing)
        return records.sort_values("timestamp", kind="stable").drop_duplicates(["timestamp", "asset"], keep="last")

    def read_times(self, at: int | None = None) -> np.ndarray:
        """
        Time (ns) each bar reads the coins' records as of: its decision in the bar's last second, or with `at`,
        grid[j + 1] + at.
        """
        return self.grid + self.bar_ns - self.SECOND if at is None else self.grid + self.bar_ns + at

    def coin_field(self, name: str, at: int | None = None) -> np.ndarray:
        """
        (symbols, bars) a field of the coins (COINS) per row: the record of the row's coin last stamped before the time
        the bar reads it (read_times; capitalization says which coin).
        """
        records = self.coin_records(name)
        when = self.read_times(at)
        out = np.full((self.n_symbols, self.bars), np.nan)
        by_asset = {a: g for a, g in records.groupby("asset")}
        for c, i in enumerate(self.instruments()):
            if i is None:
                continue
            for coin in {i.base, i.asset}:
                g = by_asset.get(coin)
                if g is None:
                    continue
                times = g["timestamp"].values.astype("datetime64[ns]").astype(np.int64)
                j = np.searchsorted(times, when, side="left") - 1
                ok = j >= 0
                value = np.full(self.bars, np.nan)
                value[ok] = g["value"].to_numpy(np.float64)[j[ok]]
                out[c] = np.fmax(out[c], value)
        return out

    def coins(self, name: str, at: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Every coin of a field's table as the bars read it (read_times): each bar's index into the groups of bars that
        see the same records, and (coins, groups) each coin's last record stamped before the time, NaN when stamped
        more than COIN_DAYS days before it or the coin has none. Kept once made.
        """
        key = ("coins", name, at)
        if key not in self._columns:
            records = self.coin_records(name)
            records = records[records["value"].notna()]
            times = records["timestamp"].values.astype("datetime64[ns]").astype(np.int64)
            values = records["value"].to_numpy(np.float64)
            _, coin = np.unique(records["asset"].astype(str).to_numpy(), return_inverse=True)
            # - bars seeing the same records, and the same records within COIN_DAYS, read the same values
            when = self.read_times(at)
            oldest = when - self.COIN_DAYS * self.DAY_NS
            stamps = np.unique(times)
            seen = np.searchsorted(stamps, when, side="left") * (len(stamps) + 1) + np.searchsorted(stamps, oldest, side="left")  # fmt: skip
            _, first, of_bar = np.unique(seen, return_index=True, return_inverse=True)
            when, oldest = when[first], oldest[first]
            out = np.full((int(coin.max()) + 1 if len(coin) else 0, len(first)), np.nan)
            for c in range(out.shape[0]):
                mine = np.flatnonzero(coin == c)
                j = np.searchsorted(times[mine], when, side="left") - 1
                ok = j >= 0
                ok[ok] = times[mine][j[ok]] >= oldest[ok]
                out[c, ok] = values[mine][j[ok]]
            self._columns[key] = (of_bar, out)
        return self._columns[key]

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
