"""
The fields read off a set of instruments, e.g. U.close or U.base: where each comes from and what it measures.

A field is read only off a set (U.close, universe.close, U["BTCUSDT"].ohlc("1d").close). `dir(U)` lists the fields, so
U.<tab> completes them, and a name not in the catalog raises an error naming the closest ones.
"""

import difflib
from dataclasses import dataclass


@dataclass(frozen=True)
class Field:
    """
    One field of the catalog.

    Example: Field("close", "ohlc", "instrument", "quote currency", "last price of the bar")
    """

    name: str  # - the attribute a set is read with, e.g. "close"
    source: str  # - where it is read from: a Qubx data type ("ohlc", "funding_payment", ...), "lookup" or "run"
    # - "instrument": one value per row; "asset": one value per base, shared by the rows of that base
    key: str
    units: str  # - units of the values
    doc: str  # - what the field measures
    read: bool = True  # - False: in the catalog, not read by jet yet (reading it raises an error)


class Catalog:
    """
    The fields a set can be read with, by name.

      1. Market fields (`market`): values over (time, instrument), read from storage or computed during a run.
      2. Instrument fields (`instrument`): one value per row, from the row's Qubx Instrument.
    """

    market: dict[str, Field]  # - fields with a value at each bar
    instrument: dict[str, Field]  # - fields of the row's Qubx Instrument

    def __init__(self, fields: tuple[Field, ...]) -> None:
        self.market = {f.name: f for f in fields if f.source != "lookup"}
        self.instrument = {f.name: f for f in fields if f.source == "lookup"}

    def names(self) -> list[str]:
        return sorted([*self.market, *self.instrument])

    def has(self, name: str) -> bool:
        return name in self.market or name in self.instrument

    def unknown(self, name: str, of: str) -> AttributeError:
        """
        The error for a name that is not in the catalog, naming the closest fields.
        """
        close = difflib.get_close_matches(name, self.names(), n=3, cutoff=0.6)
        hint = f" Closest: {', '.join(close)}." if close else ""
        return AttributeError(f"{of} has no field {name!r}.{hint} The fields are listed by dir(), or jet.marketdata.catalog.names()")  # fmt: skip

    def unread(self, name: str) -> NotImplementedError:
        f = self.market[name]
        return NotImplementedError(f"{name} ({f.doc}, from {f.source}) is in the catalog but jet does not read it yet")


catalog = Catalog(
    (
        Field("open", "ohlc", "instrument", "quote currency", "first price of the bar"),
        Field("high", "ohlc", "instrument", "quote currency", "highest price of the bar"),
        Field("low", "ohlc", "instrument", "quote currency", "lowest price of the bar"),
        Field("close", "ohlc", "instrument", "quote currency", "last price of the bar"),
        Field("volume", "ohlc", "instrument", "base units", "volume traded in the bar"),
        Field("bought_volume", "ohlc", "instrument", "base units", "volume of the bar bought by takers"),
        Field("quote_volume", "ohlc", "instrument", "quote currency", "value traded in the bar"),
        Field(
            "funding_rate",
            "funding_payment",
            "instrument",
            "fraction",
            "last funding rate paid, held until the next payment",
        ),
        Field(
            "funding_payment",
            "funding_payment",
            "instrument",
            "fraction",
            "rate of each payment on its bar, NaN between",
        ),
        Field("open_interest", "open_interest", "instrument", "base units", "open contracts", read=False),
        Field(
            "capitalization", "fundamental", "asset", "USD", "market cap of the base, the last record before the day"
        ),
        Field("age", "run", "instrument", "ns", "history the row's series holds at a decision"),
        Field("time", "run", "instrument", "ns", "open time of the bar"),
        Field("symbol", "lookup", "instrument", "", "symbol at its exchange, e.g. BTCUSDT"),
        Field("base", "lookup", "instrument", "", "asset traded, e.g. BTC"),
        Field("quote", "lookup", "instrument", "", "currency prices are in, e.g. USDT"),
        Field("settle", "lookup", "instrument", "", "currency profits are paid in"),
        Field("exchange", "lookup", "instrument", "", "exchange as Qubx names it, e.g. BINANCE.UM"),
        Field("market_type", "lookup", "instrument", "", "Qubx MarketType name, e.g. SWAP, SPOT"),
        Field("listed_at", "lookup", "instrument", "time", "time the instrument was listed"),
        Field("delisted_at", "lookup", "instrument", "time", "time the instrument was delisted (None: listed)"),
        Field("calendar", "lookup", "instrument", "", "trading calendar, e.g. XNAS (None: 24/7)"),
        Field("tick_size", "lookup", "instrument", "quote currency", "price step"),
        Field("lot_size", "lookup", "instrument", "base units", "quantity step"),
        Field("min_size", "lookup", "instrument", "base units", "smallest order quantity"),
        Field("min_notional", "lookup", "instrument", "quote currency", "smallest order value"),
        Field("contract_size", "lookup", "instrument", "base units", "base units per contract"),
    )
)
