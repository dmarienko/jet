"""
Made-up bars (1m unless asked) for the parity tests.

Each symbol is a random walk on its venue's tick grid. The same bars run through Jet and through a Qubx simulation,
and the fills of the two runs are compared one by one.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from qubx.backtester.simulator import simulate
from qubx.core.basics import Instrument
from qubx.core.lookups import lookup
from qubx.data.storages.handy import HandyStorage

from jet import Chain, MarketData, SimulationSettings, Simulator
from jet.data import Funding
from jet.lengths import Length


@dataclass
class Panel:
    """
    Made-up bars for a few symbols, run through Jet and through Qubx's simulate.

    A Qubx strategy sets its own warmup, with initializer.set_subscription_warmup.
    """

    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")  # - Binance USD-M perpetuals to simulate
    prices: tuple[float, ...] = (30_000.0, 2_000.0)  # - first open price of each symbol
    exchange: str = "BINANCE.UM"  # - exchange the symbols are looked up on
    start: str = "2024-03-01"  # - time of the first bar
    hours: int = 36  # - number of hours of bars to generate
    run_from: str = "2024-03-01 02:00"  # - time both runs start trading from
    step: float = 0.0012  # - standard deviation of the log returns from one bar to the next
    flat: float = 0.0  # - share of bars with no price move from the previous close
    seed: int = 7  # - random seed for the generated prices
    capital: float = 10_000.0  # - starting cash for both runs
    maker: float = 0.0002  # - maker fee as a fraction (0.0002 is 0.02%)
    taker: float = 0.0005  # - taker fee as a fraction
    warmup: str | None = None  # - history Jet loads before a symbol joins (None for Qubx's default)
    funding_hours: int | None = None  # - hours between made-up funding payments (None: no funding)
    bar: str = "1min"  # - bar length; `hours` of bars are made either way, e.g. 240 for ten daily bars

    @property
    def instruments(self) -> list[Instrument]:
        return [lookup.find_symbol(self.exchange, s) for s in self.symbols]

    @property
    def grid(self) -> pd.DatetimeIndex:
        step = pd.Timedelta(Length.of(self.bar).ns, "ns")
        return pd.date_range(self.start, periods=int(pd.Timedelta(self.hours, "h") / step), freq=step)

    def frames(self) -> dict[str, pd.DataFrame]:
        """
        Bars per symbol: open, high, low, close and volume, indexed by open time.

        Prices are on the symbol's tick grid.
        """
        rng = np.random.default_rng(self.seed)
        n = len(self.grid)
        out = {}
        for sym, p0, i in zip(self.symbols, self.prices, self.instruments):
            tick = i.tick_size
            moves = rng.random(n) >= self.flat
            close = p0 * np.exp(np.cumsum(rng.normal(0.0, self.step, n) * moves))
            open_ = np.concatenate([[p0], close[:-1]])
            reach = np.abs(rng.normal(0.0, self.step / 2, (2, n))) * moves
            high = np.maximum(open_, close) * (1 + reach[0])
            low = np.minimum(open_, close) * (1 - reach[1])
            on_grid = lambda x: np.round(x / tick) * tick  # noqa: E731
            frame = pd.DataFrame(
                {"open": on_grid(open_), "high": on_grid(high), "low": on_grid(low), "close": on_grid(close)},
                index=self.grid,
            )
            frame["volume"] = 1.0
            frame.index.name = "timestamp"
            out[sym] = frame
        return out

    def funding(self) -> dict[str, pd.DataFrame]:
        """
        Made-up funding payments per symbol, every `funding_hours` from the start, each 20 ms after the hour as venues
        record them: funding_rate and funding_interval_hours, indexed by payment time.
        """
        if self.funding_hours is None:
            return {}
        rng = np.random.default_rng(self.seed + 1)
        times = pd.date_range(self.start, periods=self.hours // self.funding_hours + 1, freq=f"{self.funding_hours}h")
        times = times[times <= self.grid[-1]] + pd.Timedelta(20, "ms")
        return {
            s: pd.DataFrame(
                {
                    "funding_rate": rng.normal(0.0, 0.0003, len(times)).round(6),
                    "funding_interval_hours": self.funding_hours,
                },
                index=times,
            )  # fmt: skip
            for s in self.symbols
        }

    def market_data(self) -> MarketData:
        frames = self.frames()
        rows = lambda name: np.array([frames[s][name].to_numpy(np.float64) for s in self.symbols])  # noqa: E731
        ins = self.instruments
        return MarketData(
            self.start, self.bar, list(self.symbols), rows("open"), rows("high"), rows("low"),
            rows("close"), tick_size=np.array([i.tick_size for i in ins]), lot_size=np.array([i.lot_size for i in ins]),
            min_size=np.array([i.min_size for i in ins]), min_notional=np.array([i.min_notional for i in ins]),
            funding=Funding.of([(f.index.values.astype("datetime64[ns]").astype(np.int64), j, f["funding_rate"].to_numpy()) for j, f in enumerate(self.funding().values())]) if self.funding_hours else None,
            exchange=self.exchange,
        )  # fmt: skip

    def jet_result(self, strategy: Chain):
        settings = SimulationSettings(start=self.run_from, capital=self.capital, instruments=self.symbols, warmup=self.warmup)  # fmt: skip
        return Simulator(self.market_data(), settings).run(strategy)

    def jet(self, strategy: Chain) -> pd.DataFrame:
        """
        Jet's fills of `strategy`: time, symbol, signed quantity, price and fee.
        """
        fills = self.jet_result(strategy).fills.rename(columns={"symbol": "symbol"})
        return self._sorted(fills[["time", "symbol", "qty", "price", "fee"]])

    def qubx_result(self, strategy, **options):
        """
        A Qubx simulation of `strategy` on the same bars, as its TradingSessionResult.
        """
        storage = HandyStorage({f"{self.exchange}:SWAP:{s}": f for s, f in self.frames().items()})
        for s, f in self.funding().items():
            # - funding payments as Qubx's funding_payment records (HandyStorage reads a funding_rate column as another type)
            storage._get_or_create_reader(self.exchange, "SWAP").add(s, "funding_payment", f.rename_axis("timestamp"))
        stop = self.grid[-1] + pd.Timedelta(Length.of(self.bar).ns, "ns")
        result = simulate(
            strategy, data=storage, capital=self.capital, instruments=[f"{self.exchange}:SWAP:{s}" for s in self.symbols],
            commissions=f"maker={self.maker * 100},taker={self.taker * 100}", start=self.run_from, stop=str(stop),
            debug="WARNING", silent=True, enable_funding=self.funding_hours is not None, **options,
        )  # fmt: skip
        return result[0] if isinstance(result, list) else result

    def qubx(self, strategy, **options) -> pd.DataFrame:
        """
        Fills of a Qubx simulation of `strategy` on the same bars: time, symbol, signed quantity, price and fee.
        """
        e = self.qubx_result(strategy, **options).executions_log
        out = pd.DataFrame(
            {
                "time": e.index.values.astype("datetime64[ns]"),
                "symbol": e["symbol"].to_numpy(),
                "qty": e["filled_qty"].to_numpy(np.float64),
                "price": e["price"].to_numpy(np.float64),
                "fee": e["commissions"].to_numpy(np.float64),
            }
        )
        return self._sorted(out)

    @staticmethod
    def _sorted(fills: pd.DataFrame) -> pd.DataFrame:
        return fills.sort_values(["time", "symbol", "qty", "price"], kind="stable").reset_index(drop=True)
