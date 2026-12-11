"""
Universes built from data other than the bars, such as the perpetuals of a venue's largest assets by market cap.
"""

import datetime
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from jet.expressions import Expr
from jet.lengths import Length
from jet.steps import Step


_DEFAULT_BLACKLIST = (
    "USDT",
    "USDC",
    "DAI",
    "BUSD",
    "UST",
    "USTC",
    "TUSD",
    "FDUSD",
    "USDE",
    "USDS",
    "USDD",
    "PYUSD",
    "USD1",
    "USDP",
    "GUSD",
    "FRAX",
    "SUSDE",
    "SUSDS",
    "BSC-USD",
    "USDT0",
    "WBTC",
    "WETH",
    "STETH",
    "WSTETH",
    "WBETH",
    "WEETH",
    "CBBTC",
    "BTCB",
    "RETH",
    "BNSOL",
    "JITOSOL",
    "LBTC",
    "SOLVBTC",
    "WBNB",
    "HBTC",
    "RENBTC",
)


@dataclass
class MarketCap:
    """
    Market capitalization used by Top to rank assets.

    Calculated for each asset on each day, from its cap records (data.aux["caps"]) before that day:

      1. Long-term median: median of the last `clean_stamps` records.
      2. Take the last `stamps` records and drop those more than `clean_factor` times above or below
         the long-term median.
      3. Capitalization: median of the records left, or the long-term median if none are left.

    An asset with no record at the latest record time before the day is not ranked.

    Example: MarketCap(stamps=7)
    """

    stamps: int = 7  # - number of recent records for calculating median capitalization
    clean_stamps: int = 30  # - number of recent records for the long-term median (0: no records dropped)
    clean_factor: float = 2.0  # - records more than clean_factor times away from the long-term median are dropped
    lookback_days: int = 10  # - minimal number of days of records loaded before the day
    margin_days: int = 3  # - extra days of records loaded beyond max(stamps, clean_stamps)

    @property
    def span(self) -> pd.Timedelta:
        """
        How far before a day the cap records are read.
        """
        return pd.Timedelta(max(self.lookback_days, max(self.stamps, self.clean_stamps) + self.margin_days), "D")

    def table(self, caps: pd.DataFrame) -> pd.DataFrame:
        """
        Cap records (timestamp, asset, value) as one table, with a row per timestamp and a column per asset. Several values
        of one asset at one timestamp keep the last.
        """
        return caps.pivot_table(index="timestamp", columns="asset", values="value", aggfunc="last").sort_index()

    def ranked(self, table: pd.DataFrame, before: pd.Timestamp) -> dict[str, float] | None:
        """
        Capitalization of each asset from the records of `table` (MarketCap.table) before `before`. Returns None when there
        are no records.
        """
        start = before - self.span
        a, b = table.index.searchsorted(start, side="left"), table.index.searchsorted(before, side="left")
        if a == b:
            return None
        # - an asset with no stamp here has only NaN in these rows and is left out below, as a pivot of these rows
        # - leaves it out
        wide = table.to_numpy()[a:b]
        recent = wide[-max(self.stamps, 1) :]
        if self.clean_stamps > 0:
            usual = self._median(wide[-self.clean_stamps :])
            kept = (recent >= usual / self.clean_factor) & (recent <= usual * self.clean_factor)
            median = self._median(np.where(kept, recent, np.nan))
            median = np.where(np.isnan(median), usual, median)
        else:
            median = self._median(recent)
        assets = table.columns
        return {assets[j]: float(median[j]) for j in np.flatnonzero(~np.isnan(wide[-1]) & ~np.isnan(median))}

    @staticmethod
    def _median(x: np.ndarray) -> np.ndarray:
        """
        Median of each column's known values, NaN for a column with none. Gives the middle value, or the two middle values
        added and halved, as pandas' median (numpy's nanmedian) does.
        """
        n = (~np.isnan(x)).sum(axis=0)
        s = np.sort(x, axis=0)
        out = np.full(x.shape[1], np.nan)
        cols = np.flatnonzero(n > 0)
        h = n[cols] // 2
        mid = s[h, cols]
        out[cols] = np.where(n[cols] % 2 == 1, mid, (s[np.maximum(h - 1, 0), cols] + mid) / 2)
        return out


@dataclass
class RebuildTimes:
    """
    When Top rebuilds its list, parsed from Top's `every`.

    Accepted spellings, with n a whole number from 1 up:

      1. "<n>d at HH:MM": every n days.
      2. "<n>w on SUN at HH:MM": every n weeks on that day (MON to SUN).
      3. "<n>mo at HH:MM": on the first day of every n-th month.
      4. "<n>q at HH:MM": on the first day of every n-th quarter (January, April, July, October).
      5. "<n>y at HH:MM": on 1 January of every n-th year.

    The time can also be written HH:MM:SS. Periods are counted from 1 January 1970.
    So "3mo" and "1q" rebuild in January, April, July and October, and "2d" every other day from 1 January 1970.
    Any other spelling raises an error, "1M" included: tools read "1M" either as months or as minutes.

    Example: RebuildTimes.of("1w on SUN at 00:00:30")
    """

    count: int  # - number of units between rebuilds
    unit: str  # - unit of the period: "d" (days), "w" (weeks), "mo" (months), "q" (quarters) or "y" (years)
    at_ns: int  # - time of day of the rebuild, in ns from midnight
    weekday: int = 0  # - day of the weekly rebuild, 0 for Monday to 6 for Sunday

    MONTHS = {"mo": 1, "q": 3, "y": 12}  # - number of months in each unit counted in months
    UNITS = ("d", "w", *MONTHS)  # - accepted units of the period
    DAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")  # - day names accepted after "on"
    EPOCH = pd.Timestamp("1970-01-01")  # - day the periods are counted from

    @classmethod
    def of(cls, every: str) -> "RebuildTimes":
        words = every.lower().split()
        try:
            match words:
                case [period, "at", time]:
                    day = None
                case [period, "on", day, "at", time]:
                    day = day.upper()
                case _:
                    raise ValueError
            unit = period.lstrip("0123456789")
            count = int(period[: len(period) - len(unit)])
            at = datetime.time.fromisoformat(time)
            if count < 1 or unit not in cls.UNITS or (unit == "w") != (day is not None):
                raise ValueError
            weekday = 0 if day is None else cls.DAYS.index(day)
        except ValueError:
            raise ValueError(f"every={every!r}: write '<n>d at HH:MM', '<n>w on SUN at HH:MM' (MON to SUN), '<n>mo at HH:MM', '<n>q at HH:MM' or '<n>y at HH:MM', with n = 1, 2, ...") from None  # fmt: skip
        seconds = (at.hour * 60 + at.minute) * 60 + at.second
        return cls(count, unit, seconds * 1_000_000_000 + at.microsecond * 1_000, weekday)

    def period_of(self, day: pd.Timestamp) -> pd.Timestamp:
        """
        First day of the period that holds `day` (a midnight).
        """
        match self.unit:
            case "d":
                return day - pd.Timedelta((day - self.EPOCH).days % self.count, "D")
            case "w":
                # - week 0 starts on the first rebuild day on or after EPOCH
                first = self.EPOCH + pd.Timedelta((self.weekday - self.EPOCH.weekday()) % 7, "D")
                weeks = (day - first).days // 7
                return first + pd.Timedelta(weeks - weeks % self.count, "W")
            case _:
                months = (day.year - self.EPOCH.year) * 12 + day.month - 1
                months -= months % (self.count * self.MONTHS[self.unit])
                return pd.Timestamp(year=self.EPOCH.year + months // 12, month=months % 12 + 1, day=1)

    def times(self, first: int, last: int) -> list[pd.Timestamp]:
        """
        Rebuild times from the period holding `first` (ns) to the last period starting at or before `last`.

        The first rebuild time can come before `first`. Its list then applies from `first` on.
        """
        start = self.period_of(pd.Timestamp(first).normalize())
        match self.unit:
            case "d":
                step = pd.Timedelta(self.count, "D")
            case "w":
                step = pd.Timedelta(self.count, "W")
            case _:
                step = pd.DateOffset(months=self.count * self.MONTHS[self.unit])
        out = []
        while start.value <= last:
            out.append(start + pd.Timedelta(self.at_ns, "ns"))
            start = start + step
        return out


@dataclass(eq=False)
class Top(Expr, Step):
    """
    Universe of the `n` largest assets by market capitalization, traded as perpetuals.

    At each rebuild time given by `every`:

      1. Rank the assets by `by`, from market caps recorded before the rebuild day.
      2. Take the venue's perpetuals quoted in `quote` and listed at the rebuild, one per asset: of PEPEUSDT and
         1000PEPEUSDT, PEPEUSDT.
      3. Leave out stablecoins (USD twice in the symbol) and the symbols that fail the filters below.
      4. Keep the first `n`.

    A list applies from the bar its rebuild falls in until the bar of the next rebuild. The list of the period the data
    starts in applies from the first bar. Evaluates to a (symbols, bars) mask.

    Written in a chain as `top(20, by=MarketCap(stamps=7), every="1mo at 00:00:30")`, after `perps(...)`, whose venue
    and quote it takes.
    """

    n: int  # - number of assets in the universe
    by: MarketCap  # - measure the assets are ranked by, largest first
    venue: str = "BINANCE.UM"  # - exchange whose perpetuals are used, as named in Qubx's lookup
    quote: str = "USDT"  # - quote currency of the perpetuals
    # - when the list is rebuilt, e.g. "1d at 00:00:30", "2w on SUN at 00:00:30", "3mo at 00:00:30" (RebuildTimes)
    every: str = "1d at 00:00:30"
    history: Length = "5d"  # - period before the rebuild in which a symbol must have a daily bar
    stale: Length = "2d"  # - symbols whose daily bars over the last stale are all at one price are excluded
    min_age: Length = "30d"  # - minimal time since listing for a symbol to be included
    # - assets never included (stablecoins, wrapped and staked tokens by default)
    blacklist: tuple[str, ...] = _DEFAULT_BLACKLIST
    excluded_prefixes: tuple[str, ...] = ()  # - name prefixes of assets to exclude
    # - symbol prefix of assets quoted per thousand units, e.g. "1000" in 1000PEPEUSDT (None: no such symbols)
    per_thousand: str | None = None
    lists: dict = field(default_factory=dict, compare=False, repr=False)  # - cache of built lists, by rebuild time
    # - caps and daily bars the cached lists were built from
    tables: list = field(default_factory=list, compare=False, repr=False)

    called = "top"
    stage = Step.UNIVERSE

    def __post_init__(self) -> None:
        self.rebuilds
        for name in ("history", "stale", "min_age"):
            setattr(self, name, Length.of(getattr(self, name)))

    @cached_property
    def rebuilds(self) -> RebuildTimes:
        return RebuildTimes.of(self.every)

    @property
    def at_ns(self) -> int:
        """
        Time of day of the rebuild, in ns from midnight.
        """
        return self.rebuilds.at_ns

    def evaluate(self, data: Any) -> np.ndarray:
        if "caps" not in data.aux or "daily_bars" not in data.aux:
            raise KeyError("Top ranks on the market caps and the venue's daily bars: the data has no aux 'caps' or 'daily_bars' (load(..., aux=...) reads them)")  # fmt: skip
        out = np.zeros((data.n_symbols, data.bars), dtype=np.bool_)
        pos = {c: j for j, c in enumerate(data.symbols)}
        lists = self.lists_between(data.aux["caps"], data.aux["daily_bars"], int(data.grid[0]), int(data.grid[-1]))
        # - a rebuild after the last bar's end is not reached
        times = [t for t in lists if t.value < data.grid[-1] + data.bar_ns]
        starts = [max(int(np.searchsorted(data.grid, t.value, side="right")) - 1, 0) for t in times]
        for t, k0, k1 in zip(times, starts, starts[1:] + [data.bars]):
            for s in lists[t]:
                if s in pos:
                    out[pos[s], k0:k1] = True
        return out

    def lists_between(self, caps: pd.DataFrame, daily_bars: pd.DataFrame, first: int, last: int) -> dict[pd.Timestamp, list[str]]:  # fmt: skip
        """
        Lists at the rebuild times (RebuildTimes.times) from the period holding `first` (ns) to the last one starting at or
        before `last`, each with the largest asset first.

          1. At each rebuild time, pick the list.
          2. When no cap is recorded before the rebuild day, keep the previous list.

        The lists are kept in `lists` for these two tables. Asked again on the same tables (load, then a run), the kept
        lists are returned.
        """

        times = self.rebuilds.times(first, last)
        if len(self.tables) == 2 and self.tables[0] is caps and self.tables[1] is daily_bars and all(t in self.lists for t in times):  # fmt: skip
            return {t: self.lists[t] for t in times}
        self.lists.clear()
        self.tables[:] = [caps, daily_bars]
        daily = self._daily(daily_bars)
        table = self.by.table(caps)
        out: dict[pd.Timestamp, list[str]] = {}
        chosen: list[str] = []
        for t in times:
            picked = self.pick(table, daily, t.normalize(), t)
            if picked is not None:
                chosen = picked
            out[t] = self.lists[t] = list(chosen)
        return out

    def reads_from(self, first: int) -> pd.Timestamp:
        """
        Earliest time the caps and daily bars are read from, for the lists from `first` (ns) on. The time lies before the
        rebuild day of the period `first` falls in.
        """
        day = self.rebuilds.times(first, first)[0].normalize()
        return day - max(self.by.span, pd.Timedelta(self.history.ns, "ns"))

    def pick(self, table: pd.DataFrame, daily: dict[str, tuple[np.ndarray, np.ndarray]], day: pd.Timestamp, now: pd.Timestamp) -> list[str] | None:  # fmt: skip
        """
        List rebuilt at `now` on `day`, as symbols with the largest asset first. Returns None when no cap is recorded before
        the day.
        """
        from qubx.core.basics import MarketType
        from qubx.core.lookups import lookup

        by_cap = self.by.ranked(table, day)
        if by_cap is None:
            return None
        by_asset: dict[str, list] = {}
        for i in lookup.find_instruments(self.venue, quote=self.quote, market_type=MarketType.SWAP, as_of=now):
            if not (i.venue_attributes or {}).get("dex"):
                by_asset.setdefault(self._asset(i.base), []).append(i)
        ranked = sorted(by_cap.items(), key=lambda kv: -kv[1])
        prefixes = tuple(self.excluded_prefixes)
        out = []
        for asset, _ in ranked:
            if asset not in by_asset or asset.startswith(prefixes):
                continue
            i = min(by_asset[asset], key=lambda x: (x.base != asset, x.symbol))
            if not self._has_history(daily.get(i.symbol), now):
                continue
            if i.listed_at is not None and pd.Timestamp(i.listed_at).tz_localize(None) > now - pd.Timedelta(self.min_age.ns, "ns"):  # fmt: skip
                continue
            if i.symbol.upper().count("USD") >= 2 or i.asset.upper() in self.blacklist:
                continue
            out.append(i.symbol)
            if len(out) == self.n:
                break
        return out

    def _asset(self, base: str) -> str:
        p = self.per_thousand
        if p and base.startswith(p) and base[len(p) :].isupper():
            return base[len(p) :]
        return base

    def _has_history(self, bars: tuple[np.ndarray, np.ndarray] | None, now: pd.Timestamp) -> bool:
        # - a symbol needs a daily bar in [now - history, now], and its daily bars since now - stale must not all be
        # - at one price
        if bars is None:
            return False
        times, ohlc = bars
        t = now.value
        inside = (times >= t - self.history.ns) & (times <= t)
        if not inside.any():
            return False
        recent = ohlc[(times >= t - self.stale.ns) & (times <= t)]
        if len(recent) > 1 and (recent == recent[0, 0]).all():
            return False
        return True

    @staticmethod
    def _daily(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        f = frame.reset_index()
        tcol, scol = f.columns[0], f.columns[1]
        for sym, part in f.groupby(scol):
            out[sym] = (part[tcol].values.astype("datetime64[ns]").astype(np.int64), part[["open", "high", "low", "close"]].to_numpy(np.float64))  # fmt: skip
        return out

    def __repr__(self) -> str:
        return f"top({self.n}, by={self.by}, every={self.every!r})"
