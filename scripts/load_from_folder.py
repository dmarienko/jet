"""
Loads a Top universe's data from a load(...) folder, with every storage read refused.

The script fails if the folder lacks anything the load needs. Otherwise the script prints the time taken and what was
loaded.

uv run python scripts/load_from_folder.py [FOLDER] --top 10 --start 2023-01-01 --stop 2024-01-01
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from jet import Bars, MarketCap, Top, load


class Refuse:
    """
    A storage that fails on every read.
    """

    def __getitem__(self, key):
        raise AssertionError(f"the folder lacks something: a storage read for {key}")


@dataclass(frozen=True)
class LoadFromFolder:
    """
    A load(...) of a Top universe from a folder only, where any read from storage fails.

    The universe ranks by MarketCap(stamps=7), is rebuilt daily at 00:00:30 and skips symbols quoted per thousand
    ("1000...").
    """

    folder: Path  # - folder written by an earlier load(...)
    top: int = 10  # - number of symbols in the universe
    start: str = ""  # - start of the period to load
    stop: str = ""  # - end of the period to load (exclusive)
    series: tuple[str, ...] = ()  # - symbols whose daily bars are loaded as well
    series_history: str = "0d"  # - how far before `start` the daily bars are loaded

    def run(self) -> None:
        universe = Top(
            self.top, by=MarketCap(stamps=7), every="1d at 00:00:30", excluded_prefixes=("1000",), per_thousand="1000"
        )
        t0 = time.perf_counter()
        data = load(
            universe=universe, timeframe="1m", volumes=True, funding=True, series=tuple(Bars("1d", symbol=c) for c in self.series),
            series_history=self.series_history, storage=Refuse(), aux=Refuse(), start=self.start, stop=self.stop,
            folder=str(self.folder),
        )  # fmt: skip
        print(f"top {self.top}: {time.perf_counter() - t0:.0f} s from {self.folder}, {len(data.symbols)} symbols, {data.bars:,} bars, {len(data.funding.time):,} funding records")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", default=Path("~/.jet/cache"))
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--start", required=True)
    ap.add_argument("--stop", required=True)
    ap.add_argument("--series", nargs="*", default=(), help="symbols whose daily bars are read too")
    ap.add_argument("--series-history", default="0d")
    a = ap.parse_args()
    LoadFromFolder(a.folder.expanduser(), a.top, a.start, a.stop, tuple(a.series), a.series_history).run()
