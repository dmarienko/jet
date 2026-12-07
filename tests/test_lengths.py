"""
Lengths of time: parsed once, when the object holding them is made.

  1. Qubx's spellings are read as Qubx reads them.
  2. Text Qubx would misread ("1.5h" as 5 hours, "-1s" as 1 second, "abc" as 0) raises.
  3. Every object that takes a length raises on a bad one when it is made, not when a run reads it.
"""

import pytest

from jet import BySide, Exit, FixedRisk, Ladder, Loader, Market, MarketCap, SimulationSettings, Stagger, Stop, Strategy
from jet import TimeExit, Top, close, position
from jet.expressions import Bars, Buckets, Every, Lag, TrueWithin
from jet.lengths import Length


class TestLength:
    @pytest.mark.parametrize("text, ns", [("1m", 60), ("1Min", 60), ("24h", 86_400), ("5d", 432_000), ("1h30m", 5_400), ("0s", 0), ("1w", 604_800)])  # fmt: skip
    def test_read_as_qubx_reads_it(self, text: str, ns: int) -> None:
        assert Length(text).ns == ns * 1_000_000_000

    @pytest.mark.parametrize("text", ["1.5h", "-1s", "abc", "", "h", "24x", "1h-"])
    def test_misread_spellings_raise(self, text: str) -> None:
        with pytest.raises(ValueError, match="not a length of time"):
            Length(text)

    def test_bars_of_a_whole_number_only(self) -> None:
        assert Length("24h").bars(60_000_000_000) == 1440
        with pytest.raises(ValueError, match="not a whole number of bars"):
            Length("90s").bars(60_000_000_000)


class TestBadLengthAtConstruction:
    @pytest.mark.parametrize(
        "make",
        [
            lambda: Lag(close, "1.5h"),
            lambda: close.lag("-1h"),
            lambda: Every(close > 0, "abc"),
            lambda: TrueWithin(close > 0, "1.5d"),
            lambda: Buckets(close, among=close > 0, over="30x", at=(0.5,), values=(0.0, 1.0)),
            lambda: Bars("1.5d", symbol="BTCUSDT"),
            lambda: close > "1.5h",
            lambda: TimeExit("abc"),
            lambda: Exit(when=close > 0, every="-1h"),
            lambda: Exit(when=close > 0, block_entry="1.5d"),
            lambda: Ladder(first_below=0.001, first_lives="soon"),
            lambda: Stagger(books=2, leverage=close, of_lag="7x"),
            lambda: Top(10, by=MarketCap(), history="5x"),
            lambda: SimulationSettings(warmup="1.5d"),
            lambda: Loader(storage=None, start="2024-01-01", stop="2024-02-01", timeframe="4x"),
            lambda: Strategy(
                schedule="1.5h",
                target=(close > 0) * FixedRisk(0.01),
                execution=Market(),
                risk=BySide(long=Stop(price=position.open_price - 3.0 * close)),
            ),  # fmt: skip
        ],
    )
    def test_raises_when_made(self, make) -> None:
        with pytest.raises(ValueError, match="not a length of time"):
            make()


class TestLengthsInARun:
    """
    Lag, TrueWithin and Every read their lengths in bars of the run's data.
    """

    def test_values_on_the_bars(self) -> None:
        import numpy as np
        from panel import Panel

        from jet import Array, SimulationSettings, Simulator, Where

        p = Panel()
        data = p.market_data()
        lagged, within, every = close.lag("3m"), (close > close.lag("1m")).true_within("2m"), Every(close > 0, "1h")
        vol = Array(np.full((len(p.symbols), len(p.grid)), 50.0), "volatility")
        strategy = Strategy(
            target=Where(lagged > 0, 1, 0) * FixedRisk(0.01),
            execution=Market(),
            risk=BySide(long=Stop(price=position.open_price - 3.0 * vol)),
        )
        sim = Simulator(data, SimulationSettings(start=p.run_from, capital=p.capital, instruments=p.symbols))
        sim.inputs(strategy)
        ev = sim._ev
        c = ev.value(close)
        assert np.array_equal(ev.value(lagged)[:, 3:], c[:, :-3], equal_nan=True)
        up = c[:, 1:] > c[:, :-1]
        want = up[:, 2:] | up[:, 1:-1] | up[:, :-2]
        assert np.array_equal(ev.value(within)[:, 3:], want)
        assert ev.value(every).sum(axis=1).tolist() == [p.hours] * len(p.symbols)
