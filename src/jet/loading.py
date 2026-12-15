"""
Reads market data from storage into MarketData. Every argument is given explicitly. Read tables are kept on disk, so
a later session reads local files.

Example: data = load(universe=top(...), timeframe="1m", storage=..., aux=..., start=..., stop=...)
"""

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from jet.chain import Chain
from jet.data import Funding, MarketData
from jet.expressions import Bars, Expr
from jet.lengths import Length
from jet.sets import Instruments
from jet.universe import Top


@dataclass
class Kept:
    """
    Table kept on disk with the time range it covers.

    The range [since, stop) is stored in the parquet file's metadata. A read inside the range is sliced from the file. A
    read beyond the range reads only the missing part from storage and widens the range.
    """

    path: Path  # - parquet file the table is kept in

    KEY = b"jet.range"  # - parquet metadata key holding the covered range as "since/stop"

    def range(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        if not self.path.exists():
            return None
        raw = (pq.read_schema(self.path).metadata or {}).get(self.KEY)
        if raw is None:
            return None
        since, stop = raw.decode().split("/")
        return pd.Timestamp(since), pd.Timestamp(stop)

    def read(self) -> pd.DataFrame:
        return pd.read_parquet(self.path)

    def columns(self) -> list[str]:
        return pq.read_schema(self.path).names

    def write(self, frame: pd.DataFrame, since: pd.Timestamp, stop: pd.Timestamp) -> None:
        table = pa.Table.from_pandas(frame)
        meta = dict(table.schema.metadata or {})
        meta[self.KEY] = f"{since.isoformat()}/{stop.isoformat()}".encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.replace_schema_metadata(meta), self.path)


class Loader:
    """
    Reads market data for a period into MarketData.

      1. With a universe, read its market caps and daily bars from `aux` and build its lists for the period.
      2. Read the bars of the universe's symbols and of `symbols`, with volumes and funding when asked.
      3. Read the extra `series`.

    Read tables are kept in `folder` and reused by later loads. A run's warmup comes from bars after `start`.

    Example: load(universe=top(20, by=MarketCap()), timeframe="1h", storage=..., aux=..., start="2023-01-01",
    stop="2024-01-01")
    """

    VOLUMES = ("volume", "taker_buy_volume")  # - volume columns read when volumes is True
    OPTIONAL = ("funding_interval_hours",)  # - columns a store may lack, read as NaN
    OHLC = ("open", "high", "low", "close")  # - price columns read for every bar

    def __init__(
        self,
        storage: Any,
        start: str,
        stop: str,
        universe: Any = None,
        symbols: tuple[str, ...] = (),
        timeframe: Any = "1m",
        volumes: bool = False,
        funding: bool = False,
        caps: bool = False,
        quote_volume: bool = False,
        fields: tuple[str, ...] = (),
        fields_timeframe: Any = None,
        series: tuple[Bars, ...] = (),
        series_history: Any = "0d",
        aux: Any = None,
        storages: dict[str, Any] | None = None,
        exchange: str | None = None,
        market: str | None = None,
        folder: str | None = "~/.jet/cache",
        workers: int = 1,
        batch: int = 50,
        caps_source: tuple[str, str] = ("COINGECKO", "FUNDAMENTAL"),
    ) -> None:
        """
          - storage: Qubx storage with bars, funding and series (a StorageRegistry URI or an IStorage)
          - start, stop: the first bar to read and the end of the period (excluded)
          - universe: a set of instruments, a true / false value over sets, a top, or a chain with one of them, whose
            symbols are read (None: only `symbols`); symbols: symbols to read besides the universe's
          - timeframe: of the bars; volumes: volume and taker buy volume too; funding: funding payments too; caps:
            the coins' market caps and total volumes from `aux` too (capitalization, total_volume; a Top's universe
            reads the caps anyway); quote_volume: the bars' quote volume too
          - fields: columns of the store's other tables to read at the bars' timeframe, by their names in the store,
            e.g. ("open_interest",): each is looked up among the tables the store holds for the rows; "table.column"
            names the table of a column several hold, e.g. "quote.bid_price" (the field is still bid_price)
          - fields_timeframe: a timeframe finer than the bars' for `fields`, e.g. "1m": they go on their own grid
            (MarketData.fine), and a value over them is brought to the bars with .at(...) (None: the bars')
          - series: extra bars to read, e.g. Bars("1d", symbol="BTCUSDT"); series_history: history read for them,
            counted back from the midnight of start
          - aux: Qubx storage with market caps and daily bars, needed for a universe
          - storages: a storage per Qubx data type, read instead of `storage` for that type, e.g.
            {"funding_payment": "<storage URI>"}; its tables are kept apart from the default storage's in the cache
          - exchange: without a universe, the rows' exchange as Qubx names it; with a universe on one exchange, the
            exchange the store keeps its bars under when it names it otherwise, e.g. "YAHOO" for
            exchanges.stocks("NASDAQ") (None: the universe's)
          - market: market type, e.g. "SWAP" (None: the universe's sets', else "SWAP")
          - folder: where read tables are kept (None: nowhere); workers: storage queries run at once; batch: symbols
            per query; caps_source: (exchange, market type) of the market caps in aux
        """
        self.storage, self.start, self.stop, self.universe, self.symbols = storage, start, stop, universe, symbols
        self.volumes, self.funding, self.caps, self.quote_volume = volumes, funding, caps, quote_volume
        self.fields, self.series, self.aux, self.storages = tuple(fields), series, aux, storages
        self.exchange, self.market, self.folder, self.workers, self.batch = exchange, market, folder, workers, batch
        self._read_as: dict[str, str] = {}  # - a rows' exchange -> the one the store names, when they differ
        self.caps_source = caps_source
        self.timeframe = Length.of(timeframe)
        self.series_history = Length.of(series_history)
        self.fields_timeframe = None if fields_timeframe is None else Length.of(fields_timeframe)
        if self.fields_timeframe is not None:
            if not self.fields or self.timeframe.ns % self.fields_timeframe.ns != 0 or self.fields_timeframe.ns == self.timeframe.ns:
                raise ValueError(f"load(fields_timeframe={self.fields_timeframe.text!r}): a timeframe dividing the bars' {self.timeframe.text} and finer, for the fields given")  # fmt: skip
        match self.universe:
            case Chain():
                universe = self.universe.slots_universe()
                if universe is None:
                    raise ValueError("load(universe=chain): the chain has no universe. Give load(..., symbols=...) instead")  # fmt: skip
                self.universe = universe
        if self.market is None:
            types = Instruments.market_types_in(self.universe) if isinstance(self.universe, Expr) else set()
            self.market = types.pop() if len(types) == 1 else "SWAP"

    @classmethod
    def load(cls, **settings: Any) -> MarketData:
        """
        Same as `Loader(**settings).data()`.
        """
        return cls(**settings).data()

    def data(self) -> MarketData:
        """
        Reads the bars of the timeframe for the symbols, with volumes and funding when asked, the series and a
        universe's tables.
        """
        from qubx.core.lookups import lookup

        venues = self._exchanges()
        several = len(venues) > 1
        exchange = venues[0]
        start, stop = pd.Timestamp(self.start), pd.Timestamp(self.stop)
        where = "nowhere" if self.folder is None else Path(self.folder).expanduser()
        self._say(
            f"<c>{' + '.join(venues)}</c> <c>{self.timeframe}</c> bars, {self._range(start, stop)}, from <c>{self._name(self.storage)}</c>, cache <m>{where}</m>"
        )
        # - rows as (exchange, symbol); symbols given by name are on the one exchange, or named "EXCHANGE:SYMBOL"
        aux, pairs = {}, {tuple(s.split(":", 1)) if several else (exchange, s) for s in self.symbols}
        picked: dict = {}  # - rows picked by symbol from a set the lookup lacks -> that set
        if self.caps and not isinstance(self.universe, Top):
            if self.aux is None:
                raise ValueError("load(..., caps=True) reads the market caps from aux: give aux=<storage>")
            aux |= self._coins(start - pd.Timedelta(40, "D"))
        if self.universe is not None and not isinstance(self.universe, Top):
            # - every instrument the universe's sets may hold, listed before the period's end and not delisted before it
            listed = [
                i for i in Instruments.listed_in(self.universe)
                if (i.listed_at is None or pd.Timestamp(i.listed_at).tz_localize(None) < stop)
                and (i.delisted_at is None or pd.Timestamp(i.delisted_at).tz_localize(None) > start)
            ]  # fmt: skip
            pairs |= {(i.exchange, i.symbol) for i in listed}
            picked = Instruments.named_in(self.universe)
            pairs |= set(picked)
            self._say(f"universe: <g>{len(listed) + len(picked)}</g> symbols its sets may hold in the period")
        elif self.universe is not None:
            if self.aux is None:
                raise ValueError("a Top universe ranks on market caps and daily bars: give load(..., aux=<storage>)")
            since = self.universe.reads_from(start.value)
            aux = {"caps": self._caps(since), "daily_bars": self._daily_bars(exchange, since)}
            lists = self.universe.lists_between(aux["caps"], aux["daily_bars"], start.value, stop.value - 1)
            pairs |= {(exchange, s) for chosen in lists.values() for s in chosen}
            times = list(lists)
            self._say(f"universe: <g>{len(lists)}</g> lists rebuilt from {times[0]} to {times[-1]}, <g>{len(pairs)}</g> symbols on them")  # fmt: skip
        if not pairs:
            raise ValueError("no symbols to load: give load(..., universe=top(...)) or load(..., symbols=...)")
        if unknown := sorted({e for e, _ in pairs} - set(venues)):
            raise ValueError(f"symbols on {unknown}, which the universe does not hold: load(..., symbols=...) names a row 'EXCHANGE:SYMBOL' of the universe's exchanges {venues}")  # fmt: skip
        named = sorted((MarketData.row_name(e, s, several), e, s) for e, s in pairs)
        symbols = [n for n, _, _ in named]
        # - each exchange's symbols and the rows they fill
        by_venue = {v: ([s for _, e, s in named if e == v], [j for j, (_, e, _) in enumerate(named) if e == v]) for v in venues}  # fmt: skip

        def each(dtype: str, since: pd.Timestamp, columns: tuple[str, ...]) -> Iterator[tuple[int, pd.DataFrame]]:
            for v, (names, rows_at) in by_venue.items():
                if names:
                    for j, frame in self._each(v, dtype, names, since, stop, columns):
                        yield rows_at[j], frame

        bar_ns = self.timeframe.ns
        columns = self.OHLC + (self.VOLUMES if self.volumes else ()) + (("quote_volume",) if self.quote_volume else ())
        grid = np.arange(start.value, stop.value, bar_ns, dtype=np.int64)
        rows = {c: np.full((len(symbols), len(grid)), np.nan) for c in columns}
        # - each symbol's table is copied into the arrays as it comes and then dropped
        for j, frame in each(self._ohlc(self.timeframe), start, columns):
            k = (frame.index.values.astype("datetime64[ns]").astype(np.int64) - grid[0]) // bar_ns
            inside = (k >= 0) & (k < len(grid))
            for c in columns:
                rows[c][j, k[inside]] = frame[c].to_numpy(np.float64)[inside]
        funding = None
        if self.funding:
            records = each("funding_payment", start, ("funding_rate", "funding_interval_hours"))
            funding = Funding.of([(f.index.values.astype("datetime64[ns]").astype(np.int64), j, f["funding_rate"].to_numpy(np.float64), f["funding_interval_hours"].to_numpy(np.float64)) for j, f in records])  # fmt: skip
        tables = {}
        tf = self.fields_timeframe or self.timeframe
        f_grid = np.arange(start.value, stop.value, tf.ns, dtype=np.int64)
        for source, names in self._tables(by_venue, start, stop, tf).items():
            values = {n: np.full((len(symbols), len(f_grid)), np.nan) for n in names}
            for j, frame in each(f"{source}({tf.text})", start, names):
                k = (frame.index.values.astype("datetime64[ns]").astype(np.int64) - f_grid[0]) // tf.ns
                inside = (k >= 0) & (k < len(f_grid))
                for n in names:
                    values[n][j, k[inside]] = frame[n].to_numpy(np.float64)[inside]
            tables |= values
        fine = None
        if self.fields_timeframe is not None:
            # - the fields' own data: the same rows on the finer grid, with no bar prices
            first = next(iter(tables.values()))
            fine = MarketData(
                start, tf, symbols, first, first, first, first, np.ones(len(symbols)), np.ones(len(symbols)),
                np.ones(len(symbols)), np.ones(len(symbols)), tables=tables,
                exchange=None if several else exchange, exchanges=tuple(e for _, e, _ in named) if several else None,
            )  # fmt: skip
            fine.open = fine.high = fine.low = fine.close = None
            tables = {}
        since = (start - pd.Timedelta(self.series_history.ns, "ns")).normalize()
        series = {}
        for b in self.series:
            v, s = b.symbol.split(":", 1) if several else (exchange, b.symbol)
            series[(b.symbol, b.timeframe.text)] = next(self._each(v, self._ohlc(b.timeframe), [s], since, stop, self.OHLC))[1]  # fmt: skip
        venue = [lookup.find_symbol(e, s) for _, e, s in named]
        # - rows the lookup lacks take the sizes and calendar of the set they are picked from
        made = [picked.get((e, s)) if v is None else None for (_, e, s), v in zip(named, venue)]
        lacking = [n for (n, _, _), v, m in zip(named, venue, made) if v is None and (m is None or m._sizes is None)]
        if lacking:
            raise ValueError(f"no instrument in Qubx's lookup for {lacking}: pick them by symbol from a set with their sizes, e.g. exchanges.stocks(exchange, calendar=, tick_size=, lot_size=, min_size=, min_notional=)[symbols]")  # fmt: skip
        calendars = {m._calendar for m in made if m is not None}
        if len(calendars) > 1 or (calendars and several):
            raise NotImplementedError(f"rows the lookup lacks on several calendars or exchanges ({sorted(map(str, calendars))}): not built")  # fmt: skip
        sizes = np.array([(v.tick_size, v.lot_size, v.min_size, v.min_notional) if v is not None else m._sizes for v, m in zip(venue, made)], dtype=np.float64).reshape(len(venue), 4)  # fmt: skip
        lacking = any(m is not None for m in made)
        return MarketData(
            start, self.timeframe, symbols, rows["open"], rows["high"], rows["low"], rows["close"],
            tick_size=sizes[:, 0], lot_size=sizes[:, 1], min_size=sizes[:, 2], min_notional=sizes[:, 3],
            volume=rows.get("volume"), bought_volume=rows.get("taker_buy_volume"), quote_volume=rows.get("quote_volume"),
            funding=funding, series=series, tables=tables, aux=aux,
            exchange=None if several else exchange, exchanges=tuple(e for _, e, _ in named) if several else None,
            market_type=self.market if lacking else None, calendar=calendars.pop() if lacking else None, fine=fine,
        )  # fmt: skip

    def _tables(self, by_venue: dict, start: pd.Timestamp, stop: pd.Timestamp, tf: Length) -> dict[str, tuple[str, ...]]:  # fmt: skip
        """
        The store table (a Qubx data type without its timeframe) each of `fields` is a column of, among the tables the
        store holds for one row (Qubx's get_data_types), each read over the period's last day at `tf`.
        """
        if not self.fields:
            return {}
        venue = next(v for v, (names, _) in by_venue.items() if names)
        symbol = by_venue[venue][0][0]
        reader = self._storage(self.storage)[self._read_as.get(venue, venue), self.market]
        found: dict[str, list[str]] = {}
        for t in reader.get_data_types(symbol):
            base = str(t).partition("(")[0]
            if base in found:
                continue
            columns: list[str] = []
            for a, b in ((stop - pd.Timedelta("1d"), stop), (start, start + pd.Timedelta("1d"))):
                try:
                    sample = reader.read([symbol], f"{base}({tf.text})", str(a), str(b)).to_pd(True)
                except Exception:  # noqa: BLE001 - a table the store cannot give at this timeframe holds no field here
                    break
                columns = [str(c) for c in sample.columns]
                if len(sample):
                    break
            found[base] = columns
        out: dict[str, list[str]] = {}
        for asked in self.fields:
            # - "table.column" names the table of a column several tables hold
            table, _, name = asked.rpartition(".")
            holders = [base for base, columns in found.items() if name in columns and table in ("", base)]
            if len(holders) != 1:
                what = "is in no table" if not holders else f"is in several tables ({', '.join(holders)}): name one, e.g. {holders[0] + '.' + name!r},"  # fmt: skip
                listed = "; ".join(f"{base}: {', '.join(c)}" for base, c in found.items())
                raise ValueError(f"load(fields=({asked!r},)): {name!r} {what} of those the store holds for {venue}:{symbol} ({listed})")  # fmt: skip
            out.setdefault(holders[0], []).append(name)
        return {k: tuple(v) for k, v in out.items()}

    def _exchanges(self) -> list[str]:
        """
        The exchanges the rows are on, sorted: the universe's (one for a Top), or the one given.
        """
        match self.universe:
            case None:
                found = set()
            case Top():
                found = {self.universe.venue}
            case _:
                found = {e for x in Instruments.outermost(self.universe) for e in x.exchanges()}
        if self.exchange is not None:
            if found and found != {self.exchange}:
                if len(found) > 1:
                    raise ValueError(f"exchange {self.exchange!r}: the store's name of a universe on one exchange; this one is on {sorted(found)}")  # fmt: skip
                self._read_as = {next(iter(found)): self.exchange}
                return sorted(found)
            return [self.exchange]
        if not found:
            raise ValueError("give load(..., exchange=...): there is no universe to name the venue")
        return sorted(found)

    def _each(self, exchange: str, dtype: str, symbols: list[str], since: pd.Timestamp, stop: pd.Timestamp, columns: tuple[str, ...]) -> Iterator[tuple[int, pd.DataFrame]]:  # fmt: skip
        """
        Yields (index in `symbols`, table of `dtype` from `since` to `stop`) per symbol, one symbol at a time.

          1. Read back what a kept table covers.
          2. Read the rest from storage, `batch` symbols per query. Symbols missing the same spans are read together.
          3. Each query covers at most a year, and `workers` queries run at once.
          4. Keep the tables read.

        A lake that stores all symbols of a day in one file then reads each file once per batch.
        """
        exchange = self._read_as.get(exchange, exchange)
        place = f"{exchange}.{self.market}"
        store = self._store_of(dtype)
        kind = dtype if store is self.storage else f"{dtype}@{self._name(store).replace(':', '_').replace('/', '_')}"
        plans = {c: self._plan(self._path(place, kind, c), since, stop, columns) for c in symbols}
        by_spans: dict[tuple, list[int]] = {}
        for j, c in enumerate(symbols):
            if plans[c][1]:
                by_spans.setdefault(tuple(plans[c][1]), []).append(j)
        self._say_plan(dtype, symbols, plans, by_spans, since, stop)
        for j, c in enumerate(symbols):
            if not plans[c][1]:
                yield j, self._slice(Kept(self._path(place, kind, c)).read()[list(columns)], since, stop)
        reader = self._storage(store)[exchange, self.market] if by_spans else None
        for spans, todo in by_spans.items():
            for g in range(0, len(todo), self.batch):
                group = todo[g : g + self.batch]
                read = self._read_many(reader, [symbols[j] for j in group], dtype, list(spans), columns)
                for j in group:
                    symbol = symbols[j]
                    reuse, _, (lo, hi) = plans[symbol]
                    path = self._path(place, kind, symbol)
                    frame = self._join(read.pop(symbol), Kept(path).read() if reuse else None, spans)
                    frame = self._columns(frame, columns, exchange, symbol, dtype)
                    self._keep(path, frame, lo, hi)
                    yield j, self._slice(frame[list(columns)], since, stop)
            if self.folder is not None:
                self._say(f"<c>{dtype}</c>: <g>{len(todo)}</g> tables written to the cache <m>{Path(self.folder).expanduser() / place / kind}</m>")  # fmt: skip

    def _read_many(self, reader: Any, group: list[str], dtype: str, spans: list[tuple], columns: tuple[str, ...]) -> dict[str, list[pd.DataFrame]]:  # fmt: skip
        """
        Rows of each span per symbol of `group`, as a list with one table per span, in the order of the spans.
        """
        jobs = [(i, a, b) for i, span in enumerate(spans) for a, b in self._years(*span)]

        def year(job: tuple) -> tuple[int, pd.DataFrame]:
            i, a, b = job
            t0 = time.perf_counter()
            part = reader.read(group, dtype, str(a), str(b), columns=list(columns)).to_pd(True)
            if len(part):
                when = part.index.get_level_values(0)
                part = part[(when >= a) & (when < b)]
            self._say(f"  read <c>{dtype}</c>, {self._range(a, b)}: {len(group)} symbols, <g>{len(part):,}</g> rows in {time.perf_counter() - t0:.0f} s")  # fmt: skip
            return i, part

        pieces: dict[str, list[list[pd.DataFrame]]] = {c: [[] for _ in spans] for c in group}
        with ThreadPoolExecutor(max_workers=max(1, self.workers)) as pool:
            for i, part in pool.map(year, jobs):
                if len(part):
                    for symbol, piece in part.groupby(level=1, sort=False):
                        if symbol in pieces:
                            pieces[symbol][i].append(piece.droplevel(1))
        return {c: [pd.concat(p) if p else pd.DataFrame(columns=list(columns)) for p in pieces[c]] for c in group}

    def _plan(self, path: Path | None, since: pd.Timestamp, stop: pd.Timestamp, columns: tuple[str, ...] = ()) -> tuple[bool, list[tuple], tuple]:  # fmt: skip
        """
        What a kept table gives for [since, stop), from its metadata alone.

        Returns three things:

          1. Whether the table's rows are used.
          2. The spans still to read from storage, before and after the table.
          3. The range the table covers once those spans are added.

        A table that lacks one of `columns` is read again in full.
        """
        have = None if path is None else Kept(path).range()
        if have is None:
            return False, [(since, stop)], (since, stop)
        lo, hi = min(since, have[0]), max(stop, have[1])
        if not all(c in Kept(path).columns() for c in columns):
            return False, [(lo, hi)], (lo, hi)
        spans = ([(since, have[0])] if since < have[0] else []) + ([(have[1], stop)] if stop > have[1] else [])
        return True, spans, (lo, hi)

    @staticmethod
    def _say(text: str) -> None:
        # - Qubx's logger, which reads <g>...</g> as colour tags: the values put in the messages hold no "<"
        from qubx import logger

        logger.info("[<y>load</y>] :: " + text)

    @staticmethod
    def _name(storage: Any) -> str:
        # - a storage as the messages name it: its URI, or its class
        return storage if isinstance(storage, str) else type(storage).__name__

    @staticmethod
    def _range(since: pd.Timestamp, stop: pd.Timestamp) -> str:
        when = lambda t: str(t.date()) if t == t.normalize() else str(t)  # noqa: E731
        return f"{when(since)} to {when(stop)}"

    def _say_table(self, what: str, since: pd.Timestamp, stop: pd.Timestamp, reuse: bool, spans: list, storage: Any) -> None:  # fmt: skip
        """
        Prints where one table comes from: the cache, the storage, or both.
        """
        missing = " and ".join(self._range(a, b) for a, b in spans)
        if not spans:
            self._say(f"{what}, {self._range(since, stop)}: <g>all from the cache</g>")
        elif reuse:
            self._say(f"{what}, {self._range(since, stop)}: <g>from the cache</g>, and <r>{missing}</r> to read from <c>{storage}</c>")  # fmt: skip
        else:
            self._say(f"{what}, {self._range(since, stop)}: <r>{missing}</r> to read from <c>{storage}</c>")

    def _say_plan(self, dtype: str, symbols: list[str], plans: dict, by_spans: dict, since: pd.Timestamp, stop: pd.Timestamp) -> None:  # fmt: skip
        """
        Prints what a read of `dtype` takes from the cache and what it reads from storage.

          1. One line with the counts: symbols all from the cache, symbols with something to read.
          2. Then one line per group of symbols missing the same spans: the spans, the symbols, and whether the rest
             of each comes from the cache.
        """
        cached = sum(1 for c in symbols if not plans[c][1])
        self._say(f"<c>{dtype}</c> for {len(symbols)} symbols, {self._range(since, stop)}: <g>{cached}</g> all from the cache, <r>{len(symbols) - cached}</r> to read from <c>{self._name(self._store_of(dtype))}</c>")  # fmt: skip
        for spans, todo in by_spans.items():
            names = [symbols[j] for j in todo]
            partly = sum(1 for c in names if plans[c][0])
            shown = ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")
            rest = f", {partly} of them with the rest from the cache" if partly else ""
            self._say(
                f"  <r>{' and '.join(self._range(a, b) for a, b in spans)}</r>: {len(names)} symbols{rest} (<g>{shown}</g>)"
            )

    @staticmethod
    def _join(read: list[pd.DataFrame], old: pd.DataFrame | None, spans: tuple) -> pd.DataFrame:
        """
        Rows read for the spans and the rows of a kept table, in time order. A span before the kept table comes first.
        """
        if old is None:
            parts = list(read)
        else:
            old_at = old.index.get_level_values(0) if isinstance(old.index, pd.MultiIndex) else old.index
            first = old_at.min() if len(old) else None
            before = [r for r, (a, _) in zip(read, spans) if first is not None and a < first]
            after = [r for r, (a, _) in zip(read, spans) if first is None or a >= first]
            parts = before + [old] + after
        parts = [p for p in parts if len(p)]
        return pd.concat(parts) if parts else read[0]

    def _columns(self, frame: pd.DataFrame, columns: tuple[str, ...], exchange: str, symbol: str, dtype: str) -> pd.DataFrame:  # fmt: skip
        missing = [c for c in columns if c not in frame.columns and c not in self.OPTIONAL]
        if missing and len(frame):
            raise KeyError(f"{exchange} {symbol} {dtype} has no {missing} in {self.storage}. Its columns: {list(frame.columns)}")  # fmt: skip
        if not len(frame):
            # - no rows in the period: an empty table on a time index, so it slices and joins as one with rows
            return pd.DataFrame({c: pd.Series(dtype=np.float64) for c in columns}, index=pd.DatetimeIndex([], name=frame.index.name))  # fmt: skip
        return frame.reindex(columns=list(columns)) if any(c not in frame.columns for c in columns) else frame

    @staticmethod
    def _years(since: pd.Timestamp, stop: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        # - a year per query: a store can abort a query over years of 1m bars
        edges = sorted({since, *pd.date_range(since, stop, freq="YS"), stop})
        return list(zip(edges[:-1], edges[1:]))

    @staticmethod
    def _slice(frame: pd.DataFrame, since: pd.Timestamp, stop: pd.Timestamp, column: str | None = None) -> pd.DataFrame:
        if column is not None:
            when = frame[column]
        elif isinstance(frame.index, pd.MultiIndex):
            when = frame.index.get_level_values(0)
        else:
            when = frame.index
        if not len(frame):
            return frame
        return frame[(when >= since) & (when < stop)]

    def _caps(self, since: pd.Timestamp) -> pd.DataFrame:
        """
        Market caps (timestamp, asset, value) recorded from `since` to `stop`.
        """
        return self._coins(since)["caps"]

    METRICS = {"caps": "market_cap", "total_volume": "total_volume"}  # - aux table -> the store's metric it holds

    def _coins(self, since: pd.Timestamp) -> dict[str, pd.DataFrame]:
        """
        The coins' records from `since` to `stop` by aux table (METRICS): market caps and total volumes (timestamp,
        asset, metric, value), read together.
        """
        stop = pd.Timestamp(self.stop)
        path = self._path(".".join(self.caps_source), "market_cap+total_volume", "coins")
        reuse, spans, (lo, hi) = self._plan(path, since, stop)
        self._say_table(f"market caps and total volumes ({'.'.join(self.caps_source)})", since, stop, reuse, spans, self._name(self.aux))  # fmt: skip
        old = Kept(path).read() if reuse else None
        if spans:
            reader = self._storage(self.aux)[self.caps_source]
            read = []
            for a, b in spans:
                part = self._read(reader, [], "fundamental", a, b, symbol_in_index=True).reset_index()
                read.append(part[part["metric"].isin(list(self.METRICS.values()))] if len(part) else part)
            old = self._join_rows(read, old, spans, "timestamp")
            self._keep(path, old, lo, hi)
        rows = self._slice(old, since, stop, "timestamp").reset_index(drop=True)
        if "metric" not in rows:
            rows = pd.DataFrame(columns=["timestamp", "asset", "metric", "value"])
        return {table: rows[rows["metric"] == metric].reset_index(drop=True) for table, metric in self.METRICS.items()}

    def _daily_bars(self, exchange: str, since: pd.Timestamp) -> pd.DataFrame:
        """
        Daily bars of every perpetual the venue lists in the universe's quote currency (Qubx's lookup), from `since` to
        `stop`, indexed by (time, symbol).
        """
        from qubx.core.basics import MarketType
        from qubx.core.lookups import lookup

        stop = pd.Timestamp(self.stop)
        quote = self.universe.quote
        path = self._path(f"{exchange}.{self.market}", "ohlc(1d)", f"daily_bars.{quote}")
        reuse, spans, (lo, hi) = self._plan(path, since, stop)
        self._say_table(f"daily bars of the {quote} perpetuals", since, stop, reuse, spans, self._name(self.aux))
        old = Kept(path).read() if reuse else None
        if spans:
            symbols = sorted({i.symbol for i in lookup.find_instruments(exchange, quote=quote, market_type=MarketType(self.market))})  # fmt: skip
            reader = self._storage(self.aux)[exchange, self.market]
            read = [self._read(reader, symbols, "ohlc(1d)", a, b, symbol_in_index=True) for a, b in spans]
            old = self._join(read, old, tuple(spans))
            self._keep(path, old, lo, hi)
        return self._slice(old, since, stop)

    @staticmethod
    def _join_rows(read: list[pd.DataFrame], old: pd.DataFrame | None, spans: list[tuple], column: str) -> pd.DataFrame:
        """
        Same as _join, for tables whose time is the column `column`.
        """
        if old is None:
            parts = list(read)
        else:
            first = old[column].min() if len(old) else None
            before = [r for r, (a, _) in zip(read, spans) if first is not None and a < first]
            after = [r for r, (a, _) in zip(read, spans) if first is None or a >= first]
            parts = before + [old] + after
        parts = [p for p in parts if len(p)]
        return pd.concat(parts, ignore_index=True) if parts else read[0]

    @staticmethod
    def _read(reader: Any, symbols: Any, dtype: str, since: pd.Timestamp, stop: pd.Timestamp, symbol_in_index: bool = False) -> pd.DataFrame:  # fmt: skip
        parts = []
        for a, b in Loader._years(since, stop):
            t0 = time.perf_counter()
            part = reader.read(symbols, dtype, str(a), str(b)).to_pd(symbol_in_index)
            Loader._say(f"  read <c>{dtype}</c>, {Loader._range(a, b)}: <g>{len(part):,}</g> rows in {time.perf_counter() - t0:.0f} s")  # fmt: skip
            if len(part):
                when = part.index.get_level_values(0) if symbol_in_index else part.index
                parts.append(part[(when >= a) & (when < b)])
        if not parts:
            return pd.DataFrame()
        # - the chunks do not overlap and come in time order: every row the store gives is kept, in its order (a
        # - fundamental table has a row per metric at one time and asset)
        return pd.concat(parts)

    def _path(self, place: str, kind: str, name: str) -> Path | None:
        if self.folder is None:
            return None
        return Path(self.folder).expanduser() / place / kind / f"{name}.parquet"

    @staticmethod
    def _keep(path: Path | None, frame: pd.DataFrame, since: pd.Timestamp, stop: pd.Timestamp) -> None:
        if path is not None:
            Kept(path).write(frame, since, stop)

    def _store_of(self, dtype: str) -> Any:
        """
        The storage `dtype` is read from: the one `storages` names for it, else `storage`. A key's timeframe may be
        written as jet or Qubx writes it: "ohlc(1m)" or "ohlc(1min)".
        """
        want = self._typed(dtype)
        for key, store in (self.storages or {}).items():
            if self._typed(key) == want:
                return store
        return self.storage

    @staticmethod
    def _typed(dtype: str) -> tuple:
        # - a data type as (name, timeframe in ns), e.g. "ohlc(1min)" -> ("ohlc", 60e9); one with no timeframe as itself
        name, _, rest = dtype.partition("(")
        if not rest.endswith(")"):
            return (dtype,)
        try:
            return (name, Length.of(rest[:-1]).ns)
        except (ValueError, TypeError):
            return (dtype,)

    @staticmethod
    def _storage(storage: Any) -> Any:
        from qubx.data.registry import StorageRegistry

        return StorageRegistry.get(storage) if isinstance(storage, str) else storage

    @staticmethod
    def _ohlc(timeframe: Length) -> str:
        # - as Qubx's data pump names bars ("ohlc(1min)", "ohlc(1d)"), which every storage reads
        from qubx.core.utils import time_delta_to_str

        return f"ohlc({time_delta_to_str(timeframe.ns).lower()})"
