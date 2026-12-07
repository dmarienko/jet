"""
Loads a Top universe's data from a load(...) folder with every storage read refused: fails if the folder lacks
anything the load needs, else prints the time and what was loaded.

uv run python scripts/load_from_folder.py [FOLDER] --top 10 --start 2023-01-01 --stop 2024-01-01
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from jet import Bars, MarketCap, Top, load


class Refuse:
    """
    A storage every read of which fails.
    """

    def __getitem__(self, key):
        raise AssertionError(f"the folder lacks something: a storage read for {key}")


@dataclass(frozen=True)
class LoadFromFolder:
    """
    - `folder`; `top`: the universe's size (MarketCap of 7 stamps, symbols quoted per thousand named "1000..." left out);
    - `start`, `stop`; `series`: symbols whose daily bars are read, from `series_history` before `start`.
    """

    folder: Path
    top: int = 10
    start: str = ""
    stop: str = ""
    series: tuple[str, ...] = ()
    series_history: str = "0d"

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
