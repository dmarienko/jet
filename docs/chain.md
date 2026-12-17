# Strategies as chains

A strategy is written as a chain of steps joined by `>>`, read left to right. It is the only way to write one. The
chain gives the slots the engine reads (`jet.slots.Slots`, internal), so the engine and its results are as before.

```python
top20 >> entry_by(market(cross * FixedRisk(0.01))) >> exit_by(stop(...) | after("7d")) >> costs(U.fees(...) + funding())
```

## The chain's shape

1. The shape `top20 >> entry_by(...) >> exit_by(...) >> costs(...)`: `>>` between steps.
2. A tactic holds its own signal and sizing: `market(cross * FixedRisk(0.01))`, `ladder(dip, size=0.004, ...)`,
   `limit(Stagger(...))`. `entry_by(...)` holds one tactic, and the most symbols held at once: `max_entries=4`.
3. `|` joins exits inside `exit_by(...)`: whichever triggers first acts. Python's `or` can't be redefined, so `or` and
   `and` between exits raise an error instead of dropping one.
4. Costs are one step, the fees and funding added: `costs(U.fees(...) + funding())`.
5. `at("00:00:01", ...)`: the times of the entry decisions, a step before `entry_by` (Qubx's schedule format since phase 3).

## Sets of instruments and their fields

This is what jet has of the rules agreed for the chain's shape (phase 1).

```python
U = exchanges.perps("BINANCE.UM", quoted="USDT")      # - rows from Qubx's lookup, delisted ones included
U["BTCUSDT"], U[["BTCUSDT", "ETHUSDT"]]                # - by symbol; unknown names in a list: skipped, one warning
U[~U.base.isin(["USDC", "FDUSD"])]                     # - by a condition (Instrument fields or market data)
U[frame]                                               # - dated lists: each holds from its date to the next
B + H                                                  # - the rows of both
universe = U[...].at("@00:00:30")                      # - a set, or a true / false value over one, held at times
universe.close, universe.age, U.base, U.ohlc()         # - fields only off a set; dir(U) lists them
universe >> entry_by(...)                              # - a universe starts a chain
```

1. A field read off a set says which rows `median(across="symbols")` works over: `universe.close.median(...)` over the
   universe's rows at each bar, `U.close.median(...)` over all of U's. A true / false value read off a set holds none
   of the rows the set leaves out: `(V.quote_volume.mean("24h") >= 1e6).at("1h")` with `V = U[~U.base.isin(...)]`
   never holds the bases V drops.
2. Rows of an exchange the lookup has no instruments of (stocks, CFDs) come from the data: the data names its
   `exchange` and `market_type`, and the rows' Instruments are made from its tick, lot and minimum sizes. `load` reads
   them for a pick by symbol (see "Rows Qubx's lookup lacks, read by load" below).
3. `.if_has_position_then(policy)`: "wait_for_change" (the default; a leaving symbol goes once its position is
   closed, whatever closed it, as Qubx's on_alter_position; the reference Qubx runs use it and match;
   tests/test_universe_order.py) and "close" (at the change, the symbol's orders are cancelled and
   its position closed at the market, at the change's own time; checked against Qubx, tests/test_leaving.py).
   "wait_for_close" raises until built. At each universe change, rows delisted within a day of it are left out, as
   Qubx's set_universe does. A change and an open decision of one bar run in time order: a
   change on the hour comes before a decision at the hour's first second, which sees the symbols that just joined,
   at their last close (their warmup history's), and not those that just left. Such a decision reads the bar before's
   market data, and the sets and `.at(...)` values as they stand at its time: `x.sum(across="symbols")` over a
   universe set at 06:00:00 sums over that universe at 06:00:01 (tests/test_universe_order.py).
   Methods across the universe's rows (`x.rank(across="symbols")`, `count`, `median`, ...) work over the universe as
   the run applies it, the rows delisted within a day of a change left out, as a Qubx strategy's ctx.instruments
   (jet.evaluation.Evaluation.hold; tests/test_universe_delisting_rows.py).
   With `market(...)`, any signal to a symbol waiting to leave closes its position and the symbol leaves, as Qubx's
   "wait_for_change" does (tests/test_universe_order.py). The other tactics are not checked for
   it.
4. `.at(schedule)` over market data: at a time inside bar k, the value of the last bar closed by then (bar k at its
   last second, else bar k - 1), held from bar k on; a non-number keeps the value before.
5. Read since 2026-12-10: `quote_volume` (`load(..., quote_volume=True)`), `funding_rate` (the last rate paid, held on every
   bar until the next payment, from the bar the payment falls in) and `capitalization` (per coin, the last record
   stamped before the bar's decision, as Qubx's reader serves records; `load(..., caps=True)`; the row's coin below).
   `funding_payment` (the rate on the bar of each payment, NaN between, Qubx's data type name), so a day's
   payments are `U.funding_payment.sum("1d")` on any bar length and venue cadence. `x.sum("1d")`, `x.mean("90d")` and
   `x.count("24h")`, `x.max / min / std("24h")` along time per row; the same with `across="symbols"` per bar across the
   set's rows (NaN skipped, as pandas; a count of nothing is 0; std with ddof=1). `x.log()`, `x.ceil()`, `x ** y`,
   `x.notna()`, `x.isna()`. `U.time` is the bar's open time in ns; `U.listed_at`, `U.delisted_at`
   read as ns, so `U.time - U.listed_at >= "90d"`. A row's coins (`capitalization`, `total_volume`) are those Qubx's
   lookup lists it for (`find_instruments(base=coin)`): the coin named by its base and the one named by its base
   without the multiplier (`Instrument.asset`: PEPE for 1000PEPEUSDT). With both in the table the row reads the larger
   value, as quantkit's pickers take coins largest first and keep a row at the first coin listing it. PAXGUSDT is
   PAXG, not its underlying XAU (tests/test_fields.py). `open_interest` raises when evaluated: not read yet. The reference cap-ranked universe keeps `top(...)` (its filters are open).

## Expression methods

```python
iff(cond, a)                                           # - a where cond holds, NaN (no signal) elsewhere; replaces Where
x == 2, x != 0                                         # - comparisons, as < and > (== builds a comparison)
x.rank(desc=True, across="symbols", method="dense")    # - across the rows of x's set at each bar, as pandas' rank
lo, hi = x.quantile((1/3, 2/3), over="30d", across="symbols", min_period="30d").at("@00:00:00")
x.corr(y, across="symbols"), x.clip(lo, hi), x.ffill(), x.between_time("07:00", "19:45", tz="America/New_York")
U.groupby("base").count(), x.groupby("base").max()     # - across the rows sharing an Instrument field
x.groupby("hour").ewm(alpha=0.8, start=0.0)            # - along time, over the bars of one hour of the day
x.groupby("date").max()                                # - along time, that day's bars up to the bar
U.days_until(events, on="entry", by="symbol") == 0     # - days to the row's next date in a frame
```

1. `quantile`: across="symbols" alone per bar; `over` alone per row over the last `over` of bars (from the first bar,
   with at least `min_count` values); both pooled over every row's values in the window. `min_period`: no value until
   it has passed since the first value, counted in dates when it is whole days (as Buckets' warm-up). A pooled
   quantile under `.at(...)` is computed only at the bars `.at` reads.
2. A pooled quantile held at midnight gives Buckets' thirds: checked bar for bar on made-up data
   (tests/test_methods.py), and the reference model2 run with it gives the same fills. Buckets checks the upper cut
   first when a value is at both: `iff(x >= hi, 1.5, iff(x <= lo, 0.5, 1.0))` repeats it.
3. A NaN condition in `iff` is false.
4. Not built from the canvas, not on phase 2's list: `notna`, `ceil`, `std(window)`, `sum(window)`, `sum(across=)`,
   `ewm` without `groupby`, `between_time`'s shifted clock (`tz="America/New_York+7h"`).

## Times of decisions

```python
schedule("1h -1s")                          # - true on the bar whose decision is at hh:59:59; replaces Every / every=
when((rel_24h <= -0.15) & schedule("1h -1s"), block="24h")
at("8h +1s")                                # - entry decisions in Qubx's schedule format; several specs for odd times
at("@09:30", after="close")                 # - at the last second of the bar the time falls in
at("30 9 * * * 6", after="open")            # - right after the bar's first update, reading the bar's open
```

1. A time falls on the bar whose decision (its last second) is the first at or after it.
2. `at(...)`, after=None: a time before a bar's first update is an open decision (reads the bar before); a time at a
   bar's last second is that bar's decision; a time inside the bar raises, naming after="open" and after="close".
3. after="open": a time before the bar's second update gives a decision after every symbol's first update, before the
   second ones, as Qubx runs a scheduled event at that time. It reads the bar's open as the bar's prices
   (jet.evaluation.OpenView): prices, lag, arithmetic, comparisons, iff, sets, Instrument fields and schedule(...) are
   built; indicators, windows of time and across-symbol methods raise for now. Checked against a Qubx strategy
   reading ohlc[0].close at second 6 (tests/test_after_open.py).
4. A decision just after a bar's open (after=None, before the first update) reads the bar before, except the fields
   from records (`funding_rate`, `funding_payment`, `capitalization`, `total_volume`), which it reads as of its own time
   (jet.evaluation.BeforeOpenView): at 00:00:01 it sees the payment made at 00:00:00, as a Qubx strategy does.
   Checked against Qubx with funding payments every 4 hours (tests/test_funding_open.py).
5. "d" on the row's calendar (sessions): built for daily bars (below). On intraday
   bars "d" is 24 h, and raises on rows with a session calendar.


## Signals and fees

1. In `market(side * sizing)`, a side of 0 is a target of 0 and closes the position, as Qubx's sizers turn an emitted 0
   into target 0; NaN is no signal and does nothing. Checked against Qubx with planned 0 signals (tests/test_market.py).
   A crossing written `iff(up, 1, iff(down, -1))` leaves NaN between crossings; `iff(up, 1, iff(down, -1, 0))` would
   close at every bar without a crossing.
2. Fees are a set method: `U.fees(maker=, taker=)`, raising on a set over more than one exchange, quote or market type;
   no bare `fees(...)`. A top-ranked strategy declares them on its venue's set, `exchanges.perps("BINANCE.UM").fees(...)`.
3. A length in days on intraday rows with a session calendar raises, naming the length and the rows, instead of
   reading "1d" as 24 h. Daily rows: below.


## Entry stops sized by risk, exit stops, decisions on a clock, values taken after the open

1. `stops(...) * FixedRisk(risk, max_leverage=)`: each entry stop is sized from the distance between its level and the
   exit stop's level at its decision, as Qubx's FixedRiskSizer: min(equity x risk / |stop / level - 1|, max_leverage x
   equity) / level, the cap as the sizer's max_allowed_position; no exit stop, no entry. `market(side *
   FixedRisk(..., max_leverage=))` caps the same way (canvas E30; tests/test_market.py, test_leverage_cap_equal_to_qubx).
2. `exit_by(stop(level))` with `stops(...)`, `level` an expression over market data (or by side): a stop order closing
   the position, placed at the entry's fill at the level taken at the entry's decision, unless the quote has already
   reached it; `after` / `when` closing first cancel it. Checked against Qubx (tests/test_stops.py, TestRiskStops: 24
   entries, 21 closed by the stop, 3 by time; without the cap jet's fills differ).
3. `at(..., tz=)`: the entry decisions' times read on a time zone's clock, or one shifted by whole hours
   (`tz="America/New_York+7h"`, canvas E27's clock); a time a daylight-saving jump skips moves to the first time after
   it. Checked against Qubx over the US change of 2024-03-10 (tests/test_at_tz.py).
4. `x.at(schedule, after="open")`: taken after its bar's first update, reading that bar's open (an after-open
   decision's view); a decision before the first update does not see it. Checked against Qubx (tests/test_held_after_open.py;
   without `after="open"` the fills differ).

Not built from those nodes (open questions): `schedule(..., tz=)` and `between_time` on a shifted clock,
`groupby("date")` on a clock, `stop(position.open_price * f)` with `stops(...)`, `U.fees(points=)`, 1-minute bars on a
session calendar (4a's ATR on daily session bars and its "09:30" in the row's calendar).

## A hedge row, holding a quantity, exits over the open price

```python
universe >> at("@23:59:59") >> entry_by(market(iff(short, -1) * FixedLeverage(0.05, hold_qty=True)))
         >> hedge(U["BTCUSDT"], ratio=1.0)
         >> exit_by(when(unlocked) | when(c >= 1.30 * position.open_price))
```

1. `hedge(row, ratio)`: when an entry sets a leg's target, the leg holds -ratio x the target's dollars (at the entry's
   quote) / the row's quote mid on the row, until the leg closes or gets a new target. At each decision the row is
   traded to the sum over the legs in one market order, after the legs' orders, as Qubx's `set_target_position` sends
   it (the gap checked against the minimum size before the order rounds it). The row is left out of the entries and
   exits. Checked against a Qubx strategy sending the same orders (tests/test_hold_and_hedge.py, TestHedge; with ratio
   0.4 in jet the fills differ).
2. `FixedLeverage(leverage, hold_qty=True)`: above. Checked against a Qubx strategy that emits no signal on a side
   already held (TestHoldQty; without `hold_qty` jet's fills differ).
3. `when(x op f * position.open_price)` with market: above. Checked against a Qubx strategy closing at 0.2 % from the
   opening fill each minute (TestOpenPriceExit; at 0.15 %, 0.25 % or 0.3 % in jet the fills differ).

## A hedge whose ratio changes over time

```python
L = ...                                                     # - an expression on the hedge row, e.g. a trend rule's leverage
universe >> at("@23:59:59") >> entry_by(market(iff(short, -1) * FixedLeverage(0.05, hold_qty=True)))
         >> hedge(U["BTCUSDT"], ratio=L, at="1h -1s")       # - the row re-traded each hour to -L x the legs' dollars
```

1. `hedge(row, ratio=x)` with an expression: at each time the row is traded, it goes to -x x the legs' dollars at that
   time (each leg's quantity x its quote mid) / the row's quote mid, in one market order after the legs' orders, as
   Qubx's `set_target_position` sends it. x is read on the row at that decision (its whole history, as a tracker reads
   indicators); where it is NaN the row is left as it is. The legs are every other row with a position. A number keeps
   the fixed hedge above: each leg's dollars at its entry.
2. `at=`: the times the row is traded, in Qubx's schedule format; each must be a bar's last second (another time
   raises, naming it), and those bars get a decision. Without `at`, the row is traded at every decision.
2b. `per="equity"`: the row goes to -x x the equity at that time / its quote mid (a hedge sized on the account, e.g. a
   rolling beta); a number ratio is read as a constant. Default `per="legs"`, the legs' dollars as in 1. Checked against
   a Qubx strategy setting the row to -ratio x ctx.get_total_capital() / its mid (TestVaryingHedge
   test_equity_fills_equal_to_qubx, check_exact).
3. Checked against a Qubx strategy that sets the row at :19:59, :39:59 and :59:59 to -ratio x the legs' dollars, the
   ratio changing every 20 minutes, of both signs, with a NaN among them, while the legs trade at :29:59 and :59:59
   (tests/test_hold_and_hedge.py, TestVaryingHedge; the fills are equal, check_exact).

## Keeping universe members, halflife smoothing, the no-trade band

```python
universe = (r <= 40).at("@00:00:00").keep_while(r <= 50)       # - a member stays until its rank is over 50
wts      = [1 / ic.ewm(halflife="90d").std() for ic in ics]
universe >> entry_by(market(w * FixedLeverage(1.0), band=1.0, to_edge=True))
```

1. `x.at(schedule).keep_while(keep)`: at each time of the schedule, true where `x` is true, or where it was true at the
   time before and `keep` is true now; held between (jet.runvalues.KeepWhile). Checked against a Qubx strategy
   keeping the same members (tests/test_keep_while.py; with keep rank 1, i.e. no staying, the fills differ). Not the
   case 9 reference's rule: its screened universe keeps incumbents within the
   keep rank first, then fills with newcomers to exactly n; this one can hold more than n. Open question.
2. `x.ewm(halflife="90d")`: pandas' ewm(halflife=..., adjust=True) mean, the halflife in the data's bars; `.std()` on
   it is pandas' ewm std (bias=False), as the reference computes the IC volatility
   (`s.ewm(halflife=..., min_periods=halflife // 4).std()`; its min_periods is not in the spelling).
   `ewm(span=)` / `ewm(alpha=)` stay pandas' adjust=False. tests/test_methods.py.
3. `market(target, band=b, to_edge=False)`: quantkit's BufferedPositionsTracker as the case 9 reference runs it. The average size is
   the equity x (1 / annual volatility) / the universe's size / the close, the volatility ATR(10, sma) in % of the
   daily bars at the bar before x sqrt(365); a target within b average sizes of the position is not traded (numpy's
   isclose); outside, the position goes to the target, or with to_edge=True to the band's edge on its side
   (the reference's edge mode). A target under one lot closes; a sign change does not skip the band.
   Daily bars only so far. tests/test_band.py (to the target and to the edge; another width or the other mode in jet
   gives other fills).

## Rows Qubx's lookup lacks, read by load

```python
U = exchanges.stocks("NASDAQ", calendar="XNAS", tick_size=0.01, lot_size=1, min_size=1, min_notional=1)[nq100]
data = load(universe=U, timeframe="1d", storage="yahoo", exchange="YAHOO", start="2004-01-02", stop="2026-10-13")
```

1. The set describes the instruments the lookup lacks: `exchanges.stocks(exchange, calendar=, tick_size=, lot_size=,
   min_size=, min_notional=)`, the sizes the same for each row (all four or none), the calendar their sessions ("Days
   on daily bars of a session calendar" below). load only reads bars.
2. Rows picked by symbol from such a set give load its rows (`Instruments.named_in`); a bare
   `exchanges.stocks("NASDAQ")` names none. Rows picked from a set with no sizes raise, naming them.
3. `exchange=` with a universe on one exchange names the exchange the store keeps the bars under, when it differs
   ("YAHOO" for NASDAQ's rows): the rows keep the universe's exchange, reads and the cache use the store's.
4. `market=` defaults to the universe's sets' market type ("STOCK" for `exchanges.stocks`), else "SWAP".
5. Check: case 1's 101 Nasdaq-100 stocks read this way and through the case's own bars builder (DailyBars, the same
   sizes and calendar) on the same Yahoo bars give the same 2,610 fills and equity. Yahoo's bars read later differ from
   the case's saved ones by a constant ratio per symbol (dividends and splits adjusted since: 57 of 101 symbols, e.g.
   0.125 for an 8-for-1 split), so that read gives 1,306 trades, not 1,311. tests/test_loading.py
   (TestRowsTheLookupLacks).

## The coins' total volumes, quantiles over every coin

```python
P = exchanges.perps("BINANCE.UM", quoted="USDT")
big = P.capitalization >= P.capitalization.quantile(0.5, across="coins")
pick = iff(big, P.total_volume.mean("3d")).rank(across="symbols", desc=True) <= 20
```

The fields a universe by market cap and turnover ranks on (a Qubx universe picking the 20 most traded over 3 days
among the coins in the top half by market cap).

1. `U.total_volume`: the store's `total_volume` of the row's coin, read as `capitalization` (the last record stamped
   before the bar's decision). `load(caps=True, aux=...)` reads both metrics in one read of the store's fundamental
   table.
2. `x.quantile(q, across="coins")`, x being `capitalization` or `total_volume` read off a set: per bar, the quantile
   (np.quantile's linear method) over every coin of the table, not only the set's rows. Each coin's value is its last
   record stamped before the bar's decision, counted when stamped at most 5 days before it. The Qubx picker reads the
   records of the last 5 days up to its time and takes pandas' quantile of each coin's last one. A decision just after
   a bar's open reads as of its own time (BeforeOpenView). Other values raise.
3. When a record is read: Qubx's store serves the records stamped before the current time (the time excluded) and
   stamps the coins' records at 00:00, so a record stamped Saturday is Saturday's value, read from then on: a weekly
   refit at Sunday 00:00 reads it (agreed as correct: Saturday's data is out after Sunday 00:00). jet reads, for a
   bar's value, the last record stamped before its decision in the bar's last second, so `.at("SUN @ 00:00")` reads
   Saturday's record too, and a 3-day mean over the bars before it reads Thursday's to Saturday's, as the turnover
   picker's records of the last 3 days. Reading records from the next day instead changed the universe at 208 of 330
   Sunday refits of a weekly cap-and-turnover universe against its Qubx run (2 with this rule).
4. Check: against pandas' `groupby("asset").last().quantile(q)` over each bar's 5-day window up to its decision, with
   coins outside the rows, a record within 5 days on one day and not on the next, and one stamped at 08:00
   (tests/test_fields.py, TestAcrossCoins); capitalization and total volume as of each bar's decision (TestFields).

## Indicator values on the warmup bars

1. A Qubx indicator (`ta.*`) is made at a symbol's first decision on the bars held then. Those history bars now hold the
   indicator's values as it was made with them (the numba plugins' values over the history, or the Qubx indicator's
   own series), on the bars where the symbol had no decision: a value a decision read is never changed. Of two spans'
   histories on one bar, the later span's is kept.
2. Why: a state carried over bars (`trend = iff(c > bands.upper[1], 1, iff(c < bands.lower[1], -1)).ffill()`) started
   at 0 at each join, so the first band crossing after a symbol joined gave a signal, while a Qubx strategy's detector
   holds the state its warmup gives. On a weekly cap-and-turnover universe this made 104 entries (171 fills) a Qubx
   run does not have; with the values on the warmup bars, 9,717 of the Qubx run's 9,994 fills are at the same time
   and symbol (9,316 before), and the runs trade the same symbols.
3. Check: tests/test_replay.py TestHistoryValues (the numba plugins and Qubx's code against Qubx's indicator made on the
   history bars). The parity check is unchanged (the strategies it runs read indicators only at decisions).
4. Open: a symbol that leaves the universe while holding a position (wait_for_change) has no indicator values after
   it leaves, while a Qubx strategy keeps the symbol and its indicators until the position changes; most of the
   remaining differences of that universe's run are on such symbols.

## FixedRisk scaled by the signal

Agreed: Qubx's argument name, `FixedRisk(risk, per_symbol=..., scale_by_signal=True)`.

1. Qubx's FixedRiskSizer sizes `sign(signal) x min(capital x risk / stop distance, max position) / entry / n symbols`,
   times `|signal|` only with `scale_by_signal=True` (default False). jet's FixedRisk did the first alone, so a side of
   -0.01 traded the same short as -1. With `scale_by_signal=True` the size is multiplied by `|signal|` after Qubx's
   other operations, in its order.
2. Only `market(...)`: `stops(...)` has levels and no signal, and raises with it.
3. Check: tests/test_market.py `test_scale_by_signal_equal_to_qubx` (a plan with sides 0.5, 2.0 and -0.01 against
   Qubx's FixedRiskSizer(scale_by_signal=True): fills equal; without the argument the same plan trades as with sides
   of 1 and -1); tests/test_stops.py `test_scale_by_signal_raises`.

## Runs added

`(run_a + run_b).tearsheet()` (agreed, the operator `+`): a Result plus a Result or Results gives Results,
the runs in that order. A run with no name is named by its position, as `simulate(data, a, b)` names them; a name
taken already gives the run its position (or the next one free). tests/test_results.py `test_runs_added`.

## Buys raised to the venue's minimum

`ladder(..., raise_to_min=True)` (agreed: the name is Dmitry's choice of the proposed one). A first bid or an add whose
size is under the venue's minimum, the larger of the minimum size and the minimum notional at the mid price (Qubx's
get_min_size, jet.engine.exchange least_size), is sent at that minimum rounded up to the lot (Instrument.round_size_up)
instead of being refused; an add's remainder under the minimum size is raised too, not skipped. The adds keep their
sizes from the first bid's notional, not from a raised first bid. Qubx's own sizing already rounds an order up by one
lot when that reaches the minimum (_adjust_size); raise_to_min matters for a buy short of it by more. Sales are not
raised: a reducing order on a derivative only needs a lot. Checked against a Qubx strategy sizing its buys the same way
at a capital of 150, where every first bid is more than a lot under the minimums (tests/test_ladder.py
`TestLadderRaisedToMinimum`; without it no ladder starts).

## Days on daily bars of a session calendar

Daily bars on real dates, rows with a session calendar (the Instrument's `calendar`, e.g. `MarketData(...,
calendar="XNAS")`; sessions from exchange_calendars). A day with no session holds no bar.

1. A length in days counts sessions: `c.lag("2d")` on a Monday is Thursday's close, `after("2d")` from a Thursday
   decision exits on Monday (tests/test_sessions.py).
2. No decision falls on a day without a session. Results are on the data's dates: fills on their session's date,
   equity held over the days with no session.
3. How: the simulator lays the sessions end to end (jet.data.MarketData.on_sessions, jet.simulation.Simulator), bar i
   the i-th session; `start` / `stop` are read as the first session on or after them; arrays given on the data's bars
   (`Array`) are read on the sessions.
4. Not built there, and raising with their names: lengths in other units (h, min, w, mo), schedules and `.at(...)`,
   `at(...)` decisions, dated sets, Top, time fields and groupings by time, other timeframes, funding and market caps;
   rows of several calendars in one data.
5. Check: case 1 (101 Nasdaq-100 stocks, 2004-2026) on real dates, 8,320 days of which 5,730 XNAS sessions: 1,311
   trades, Sharpe 0.71, +166.1 %, max drawdown 11.5 %, CAGR 4.61 %, as with its sessions laid out by hand; every fill on
   a session date.


## Values known only during the run

```python
level = target.at("1h +44min +59s").groupby("hour").ewm(alpha=0.8, start=0.0)   # - 24 books in one series
held = tranches(level, times=[f"@{h:02d}:44:59" for h in range(24)], price=U.close, of_lag="7d", flat_within=0.4)
U >> entry_by(limit(held, price="close")) >> costs(U.fees(maker=0.0002, taker=0.0002) + funding())
```

1. `portfolio.equity` and `portfolio.equity.lag(...)` in a target: the parts that read them are generated as numba code
   (option (a)), with the three rules: a non-number at a scheduled time is no signal and keeps the last value; the
   equity is recorded at every decision of the target; a lag before the first record reads the first record.
2. `tranches(level, times, price, of_lag, flat_within)` (jet.helpers): the books written from those methods.
3. A method along time grouped by a part of the time, over a value held at times (`x.at(...)`), steps only at the bars
   where a value is taken: on 1m bars `groupby("hour").ewm(...)` steps each hour's book once a day. A non-number
   taken there does not step it.
4. Checked on the reference run with 24 hourly books: the books written this way equal the precomputed levels at all 59,736
   decisions that have one, and the run gives the same 18,194 fills.


## Resting orders

```python
buy = stops(long=hi, short=lo, active=win, per_side=1, per="1d", oco=True) * FixedLeverage(1.0)
U >> entry_by(buy, max_entries=1, per="1d") >> exit_by(after("20min") | when(...)) >> costs(U.fees(...))
```

1. `stops(...)` (jet.engine.stops): at each entry decision the entry stops are cancelled and placed again at that
   decision's levels, on a flat symbol where `active` holds and the side has fills left (`per_side` per `per`). A stop
   fills at its level (Qubx's accurate_stop_orders_execution); one the quote has already reached is not placed, as
   Qubx's simulated exchange refuses it. `oco`: a fill cancels the other side's stop. Sized by FixedLeverage at the
   level. Exits: `after` and `when`.
2. `entry_by(..., max_entries=n, per="1d")`: at most n entries of the strategy in each period; the entry that uses the
   last one cancels every other entry stop (stops so far; a ladder's max_entries stays positions at once).
3. Checked against Qubx strategies placing their own stop orders (tests/test_stops.py).
4. Ladder has no `active=` (no variants that change executions): its first bid is moved at each
   decision where the entry holds and cancelled at the first where it does not; `first_lives` is gone.
5. Not built from the canvas: FixedRisk sizing of stops (4a, 4b), a `stop(...)` exit at a level for stops,
   `max_leverage=`, at(..., tz=), `.at(..., after=)`.

## Chosen, not yet agreed

1. Variants: `chain.with_(size=...)` (instead of building each variant from shared parts).
2. The names inside the steps: `ladder`, `market`, `limit`, `take`, `stop`, `after`, `when`, `by_side`, `fees`,
   `funding`; and `perps`, `top`.
3. Choices of this implementation, where it differs from the design sketch:
   - Expressions keep their names: `ta.ema(close, 900)` (periods in bars, as Qubx takes them), `Bars`, `Buckets`,
     `TakerImbalance`, `MarketCap`, `position.avg_price`. The sketch's `ema(close, "15h")`, `cap(...)`, `bars(...)`,
     `thirds(...)` and `avg_price` would be a separate renaming.
   - `ladder(adds=[(level, size), ...])` takes the adds as pairs, and `take([...])` its prices by number of adds as a
     list (the sketch's `by_adds(...)` is not built).
   - `when(..., block="24h")`, the time new positions stay blocked, was `block_entry`.
   - `perps` takes the venue as Qubx's lookup names it: `perps("BINANCE.UM")`.
   - `top` keeps its arguments: `blacklist=` (the sketch wrote `without=`).
   - `limit(Stagger(...))`, the staggered books, is a tactic the sketch did not have.
4. `FixedLeverage(leverage, price="close", capital="before_exits")` (proposed for case 6; such a sizing is
   agreed, this spelling not yet): the size at the bar's close (the quote's mid) instead of the
   ask / bid, on the equity read before the decision's orders instead of after its closes. The defaults,
   `price="quote"` and `capital="after_exits"`, are Qubx's FixedLeverageSizer. Checked against a Qubx strategy sizing
   itself so (tests/test_sizing_at_close.py; with either default in jet the fills differ).
5. For case 9's members (2026-12-11), as pandas names them:
   - `min_count=` on `sum / mean / max / min / std / median(over=...)` and on `ewm(halflife=...)`: a window or a
     smoothing with fewer values is NaN (pandas' min_periods). `median(over=...)` along time is new; `median(across=)`
     is as before.
   - `x.qcut(q, across="symbols")`: per bar, pandas' qcut(row, q, labels=False, duplicates="drop").
   - `x.fillna(value)`: a NaN replaced by a number or an expression, as pandas' fillna (a shorter
     `iff(x.isna(), 0.0, x)`; the name is pandas').
   - Lake fields: `imbalance_bps_200_avg` and `imbalance_ratio_bps_200_avg` (table `l2_imbalance_bps`), read by
     their names in the store (see "Fields by name, from the data").
   - `x.winsorize(q, across="symbols")`: per bar, values clipped at their q and 1 - q quantiles across the set's rows.
   - `x.diff(length)`: as pandas' diff, the length a time as for `lag`; pandas' pct_change is
     `x.ret(length)`.
   - `expr(data, at="@00:01")`: the value as the decision at that time just after each bar's open reads it (the bar
     before's values, records and sets as of then), a row per decision's bar from the data's second bar to the bar
     after its last. Without `at`, as before: the whole bar's values.
6. A bar's value (open, high, low, close, volumes) is NaN on a bar where the symbol has no data, as in a pandas panel;
   `x.ffill()` carries the last one. The funding rate and the market cap hold their last record. Until 2026-12-11 jet
   carried every field's last value over such bars. Without the carry
   no reference run moves (the parity runs and cases 1, 2, 3, 6), and case 9's weights equal its reference's
   (tests/test_no_bar.py).
7. `P.select(n, by, join=, stay=, stay_to=, distinct=, over="60d", residual=True, after="30d", returns=,
   read_at="@00:01")` (a selector separate from `top`, with filters given by the user): a dated set chosen day by day from P's rows, as case 9's reference
   chooses its universe. Each decision ranks the rows by `by`, largest first, among those passing `join` (or `stay`
   for a row held the day before); with `distinct`, a row among the first 3n whose correlation of returns over `over`
   (less each row's beta to the equal-weight mean, when `residual`) with a larger row kept is over `distinct` is left
   out, from `after` into the data; held rows keep their seat while ranked within `stay_to`, the rest go by rank.
   Values are read as the decision at `read_at` reads them (the bar before's). `rule.on(data)` gives the members
   chosen on `data` as a dated set, to trade on other data (case 9 chooses across every perp and loads the fields of
   the ones ever chosen). Case 9: equal to its reference's choice on all 2,934 days (tests/test_select.py).
8. A set inside an expression as a condition, `iff(S, x)`, is not a set the expression's values are read off or
   ranked across: `iff(S, x).rank(across="symbols")` ranks across x's set (tests/test_methods.py
   TestSetAsCondition).

## Operators

| operator | meaning | example |
|---|---|---|
| `>>` | then: the next step | `universe >> entry_by(...)`, `perps("BINANCE.UM") >> top(10, by=MarketCap(stamps=7))` |
| `&` `\|` `~` | and, or, not of conditions | `dip & (universe.age >= "24h")` |
| `\|` between exits | whichever triggers first | `take(...) \| after("5d")` |
| `*` | scales a size or a side; a side times a sizing is market's target | `cross * FixedRisk(0.01)` |
| `+` between costs | both charged | `U.fees(...) + funding()` |

## Steps

A chain goes in this order, each step once. Steps in brackets are optional.

| step | what it gives the engine |
|---|---|
| `[universe]` | a set or a true / false value over one, starting the chain: the symbols traded at each time |
| `[perps(venue, quote="USDT")]` | the perpetuals a `top` ranks: its venue and quote |
| `[top(n, by=MarketCap(...), every=...)]` | the symbols traded at each time (no universe or top: every symbol of the data) |
| `[at("HH:MM:SS", ...)]` | the times of day of the entry decisions (none: every bar's decision) |
| `entry_by(tactic, max_entries=None, rank_by=None)` | the tactic, with its own signal and sizing; the most symbols held at once, and the order in which symbols take free places (ladder only so far) |
| `[hedge(row, ratio=1.0, at=None, per="legs")]` | one row held the other way against every leg the entries open, `ratio` times the leg's dollars (market only so far); a ratio expression is read at each time of `at` and applied to the legs' dollars then, or to the equity with `per="equity"` |
| `[exit_by(a \| b \| ...)]` | the exits that close open positions |
| `[costs(U.fees(...) + funding())]` | the fees and funding charged |

1. A step that can't come where it is written raises an error naming the order, when the chain is written.
2. Position values (`position.avg_price`, ...) are read inside `exit_by` only. In a tactic's signal or size they raise
   an error when written.

The tactics, inside `entry_by(...)`:

- `ladder(entry, size, first_below, adds=[(level, size), ...], compound=False, raise_to_min=False)`: on a bar where `entry` is true, a
  first bid of `size` times the starting capital (times the equity at the decision with `compound=True)`,
  `first_below` under the close (a number or an expression), moved at each decision where `entry` holds and cancelled
  at the first where it does not (no `active=`: only spellings that keep the reference
  executions), then adds at each level from the first
  fill's price, each its multiple of the first buy. With entry_by's `rank_by`, first bids are placed only for the free
  places, on the symbols of the highest rank first, and a resting first bid holds its place.
- `market(side * FixedRisk(...))`, `market(side * InverseVolatility(...))` or `market(side * FixedLeverage(...))`: the
  side (+1 long, -1 short, 0 for no new target) times the sizing is the target. Trades the gap between the target and
  the position at the market. FixedLeverage is Qubx's FixedLeverageSizer: side x leverage x equity / price. With
  `FixedLeverage(leverage, hold_qty=True)` a position keeps its quantity to its exit: a signal on the side already held
  sets no target, except at a decision where an exit's `when` holds (the signal's target replaces the exit there).
- `limit(Stagger(books, leverage, ...))`: one limit order per decision towards the books' target.

The exits, joined with `|` inside `exit_by(...)`:

- `take(price)`, or `take([price, ...])` by number of adds for a ladder: a resting order filled as maker. A ladder's
  take over `position.avg_price` rests until filled. A take at a price of the market data (e.g. `close + 0.5 * atr`)
  is placed again at each decision, at that decision's price.
- `stop(price)`: a stop order, filled at its price.
- `after("5d", part=1.0)`: sells at the close once the position is that old. With market, an entry of the symbol at
  that decision replaces the close (one order to its target) and the position's age restarts at it
  (tests/test_market.py TestMarketExits).
- `when(condition, block=None)`: sells at the close where the condition holds; checked only at some times with
  `& schedule(...)`, e.g. `when(cond & schedule("1h -1s"))` at each hour's last bar. New positions stay blocked for `block` after it held, the decision where it held included. With no `block`,
  a new position may open at that decision. With market, the condition may compare an expression with the open price:
  `when(close >= 1.3 * position.open_price)` (also `>`, `<=`, `<`, the factor a number), the open price being the
  price of the fill that opened the position, or of the entry that replaced an exit.
- `by_side(long=..., short=...)`: exits for each side. Market reads one stop and one take per side here.

The costs, added with `+` inside `costs(...)`: `U.fees(maker=..., taker=...)` (a set method; a set over more than one exchange, quote or market type raises), `funding()`: each payment charged on the position at the quote standing at its time, also between a bar's updates on bars longer than the payments' spacing, as Qubx charges it at the position's last update price (tests/test_funding_between_updates.py).

The entry decisions' times, `at(...)`:

- A time just after a bar's open (before its first update, 5 s by default): the decision runs after the bar's funding
  records up to that time and before its first update, where Qubx's schedule fires. It reads the bar before, the last
  one finished, and trades at its quote. E.g. `at("00:00:01", "08:00:01", "16:00:01")` on 1h bars enters after each
  funding settlement.
- A time at a bar's last second: that bar's own decision.
- Exits keep deciding at every bar's last second. Other times raise an error.

## Examples (made up)

A moving-average crossing on the top 20, sized by a fixed risk with a stop per side:

```python
from jet import FixedRisk, MarketCap, by_side, costs, entry_by, exchanges, exit_by, funding, iff, market, perps
from jet import position, stop, ta, top

U = exchanges.perps("BINANCE.UM")
top20 = perps("BINANCE.UM") >> top(20, by=MarketCap(stamps=7), every="1d at 00:00:30")
close = top20.close
fast, slow = ta.ema(close, 360), ta.ema(close, 2880)
above, was_above = fast > slow, fast.lag("1m") > slow.lag("1m")
cross = iff(above & ~was_above, 1, iff(~above & was_above, -1))   # - NaN elsewhere: no signal (0 would close)

crossing = (
    top20
    >> entry_by(market(cross * FixedRisk(0.01, per_symbol=True)))
    >> exit_by(by_side(long=stop(position.open_price - 0.03 * close), short=stop(position.open_price + 0.03 * close)))
    >> costs(U.fees(maker=0.0002, taker=0.0005) + funding())
)
```

A ladder buying an oversold RSI, with takes by number of adds and a time exit:

```python
from jet import after, exchanges, ladder, take

universe = exchanges.perps("BINANCE.UM")[["BTCUSDT", "ETHUSDT", "SOLUSDT"]]
oversold = ta.rsi(universe.close, 14) < 25
rsi_ladder = (
    universe
    >> entry_by(ladder(oversold, size=0.005, first_below=0.002, adds=[(-0.03, 1.0), (-0.06, 2.0)]), max_entries=3)
    >> exit_by(take([position.avg_price * x for x in (1.008, 1.01, 1.012)]) | after("3d"))
    >> costs(U.fees(maker=0.0002, taker=0.0005))
)
```

Staggered books on one symbol's data, one limit order per decision:

```python
from jet import Stagger, limit

books = entry_by(limit(Stagger(books=3, leverage=signal, flat_within=0.05, of_lag="3h", max_leverage=2.0))) >> costs(
    U.fees(maker=0.0002, taker=0.0002)
)
```

## Variants and reading a chain

1. `chain.with_(size=0.004)` replaces an argument of the one step or tactic that has it, e.g. `with_(max_entries=5)`,
   `with_(target=cross * InverseVolatility(0.15))`. `chain.with_(top=top(...))` or `with_(ladder=ladder(...))` replaces
   a step or the tactic by its name. An argument two of them have raises an error asking for the name.
2. The steps not changed are the same objects, so a variant and its chain share their values: run together, an
   indicator they both read is computed once.
3. `chain.top`, `chain.ladder`, `chain.size`: a step or the tactic by its name, or an argument of the one that has it.
4. `chain.entries`: where a ladder's entry condition may open a position, a symbol in the universe outside the `block`
   time of a `when`. For sizes that read past entries, e.g. `Buckets(..., among=chain.entries, ...)`.

```python
rsi = ta.rsi(universe.close, 14)
deeper = rsi_ladder.with_(size=rsi_ladder.size * Buckets(rsi, among=rsi_ladder.entries, over="60d", at=(0.5,), values=(1.5, 1.0)))
runs = simulate(data, base=rsi_ladder, deeper=deeper, start="2023-01-02", capital=100_000, warmup="1d")
runs.tearsheet()  # - and runs.monthly_returns_table(), runs.pnl_by_symbols(), runs.to_qubx(), runs["base"].fills
```

## Planned: several market types together (first version agreed, not built)

The 2026-12-09 sets replace this section's `venue(...)` and `.of(...)`: legs are rows of `B + H` with Instrument fields
(`U.market_type`, `U.base`), grouped with `groupby("base")` (phase 2).

Built for case 8 (2026-12-12):

- Data over several exchanges: `load(universe=B + H, ...)` reads each exchange's bars, funding and fields into one
  MarketData. Its rows are named "EXCHANGE:SYMBOL" when they span several exchanges, as Qubx's portfolio log names
  them; data over one exchange keeps plain symbols. Each row's Instrument comes from its own
  exchange (`MarketData.exchanges`), a set holds only its own exchange's rows, and `U["HYPERLIQUID.F:BTCUSDC"]` or
  `U["BTCUSDC"]` picks a row (tests/test_venues.py).
- `U.bid_price`, `U.ask_price` (canvas E35): the store's `quote` table, `load(..., fields=("bid_price", "ask_price"))`. A
  1-minute row stamped t is the quote at t; an hourly row stamped T is the hour's last 1-minute quote.
- Fees per set: `costs(B.fees(...) + H.fees(...) + funding())`, each row charged its set's rates; one `fees(...)` still
  charges every row (Costs.rates).
- Accounts per exchange: `SimulationSettings(capital={"BINANCE.UM": 50_000, "HYPERLIQUID.F": 50_000},
  transfers=dict(every="1h", imbalance=0.3, min_amount=15))`: each row's fees and funding go to
  its exchange's account, the equity is their sum, and on the hour the richer account moves min(richest - mean,
  mean - poorest) to the poorer when they are `imbalance` or more apart (as the reference's Qubx backtest does), before the
  bar's funding. `run.transfers` lists them.
- Fields at a finer timeframe: `load(..., fields=("bid_price", "ask_price"), fields_timeframe="1m")` puts
  them on their own grid (MarketData.fine). Values over them stay on the minute rows; `x.at("1h")` brings them to the
  bars, as of each hour (through the row stamped one minute before). Read on the bars directly, they raise.
- `U.funding_interval_hours`: the hours the last funding payment was paid for (the store's column), held as
  `funding_rate`.
- `pairs(side=, enter=, leave=, size=FixedLeverage(...), execution="future_spread")` with
  `entry_by(..., max_entries=, rank_by=, unique_legs=True)` and `at(..., after="open")` (canvas E36): jet.execution.Pairs, jet.engine.pairs. Not maker-taker: both legs fill at the
  decision as the reference's Qubx backtest fills them.
- A storage per data type: `load(..., storages={"funding_payment": "<storage URI>"})`, read instead
  of `storage` for that type, its tables kept apart in the cache; a key's timeframe as jet or Qubx writes it.
- `to_qubx` over several exchanges: columns "<exchange>:<symbol>_...", each row's instrument, commissions and
  executions from its own exchange (tests/test_venues.py TestQubxSessionOverExchanges).
- The portfolio log of `to_qubx()`, `tearsheet()` and a Result's figures: a row every 5 minutes (Qubx simulate's log)
  on bars up to 5 minutes, one row per bar on longer bars, ending with the state after the last bar; `freq=` sets
  another. Check, case 1 (101 stocks, daily, 2005-2026): the 5-minute log has 2,290,464 rows x 1,010 columns (18.5 GB,
  about 41 GB at peak; tearsheet 25.5 s to build it plus 67.9 s in Qubx's metrics); one row per day has 7,954 rows,
  tearsheet 4.2 s, 1.06 GB at peak. Same gain (167,854.31, the run's final equity), CAGR 4.6251 % vs 4.6257 %, Sharpe
  0.7180 vs 0.7178; max drawdown 11.37 % vs 13.10 %, as rows a day apart miss the marks inside a day.
- A set over the store's listing (`perps(...)`) answers `.exchange`, `.market_type`, `.base`, `.quote`, `.symbol` with
  each row's Instrument field, as other sets do. Text fields compare and join row by row:
  `B[B.symbol == B.base + B.quote]` keeps the rows whose symbol is base plus quote (on Hyperliquid it drops the
  dex-prefixed markets such as XYZ-STXUSDC). A string literal in an expression is still read as a length of time
  (`Expr.wrap`), so compare a field with another field, not with "BTC".

## Notebook setup: `%jet`

`import jet` then `%jet` in a notebook: Qubx's notebook setup first (its imports and
the plots' theme, dark as `%qubxd`, or light with `%jet light`; Qubx's logo is not shown), then every name in `jet.__all__` put in the notebook,
so jet's `simulate` and `ta` replace Qubx's, then `jet.logo()`. The magic is registered when jet is imported under
IPython (`jet.notebook.JetMagics`); a script that does not load IPython does not load it for jet
(tests/test_notebook.py).

## Fields by name, from the data

jet keeps no list of field names. A name read off a set (`U.<name>`) is, in this order: `time` or `age` of the run; a
field of the row's Qubx Instrument (Instrument's dataclass fields, read at run time: times as ns, enums by name); else
a column of the data, resolved when the expression is evaluated: a column of a store table `load(fields=...)` read,
a bar column (open, high, low, close, volume, quote_volume, ...), or the funding / caps fields `funding=True` and
`caps=True` read. A name the data lacks raises then, saying how to read it.

`load(fields=(...))` takes names as the store names its columns (`open_interest`, `bid_price`, `ask_price`): for each,
the loader lists the store's tables for one row (Qubx's `get_data_types`), reads each over the period's last day at
the fields' timeframe, and reads the field from the one table holding a column of that name; a name no table holds,
or several do, raises naming the tables and their columns; `"table.column"` names the table of a column several
hold (`fields=("quote.bid_price", "quote.ask_price")`; the fields are still `bid_price`, `ask_price`). The preprocessed spread files and their names are gone:
`pairs(execution="future_spread")` reads the rows' one-minute `bid_price` and `ask_price`. `Loader` is a plain class
(tests/test_loading.py TestTableFields, tests/test_sets.py).

One strategy holding each asset on several legs, of any market type Qubx's lookup has (SPOT, MARGIN, SWAP, FUTURE,
...), e.g. long spot and short perp. The names are proposals.

```python
spot, perp = venue("BINANCE", "SPOT"), venue("BINANCE.UM", "SWAP")   # - perps("BINANCE.UM") is venue(..., "SWAP")
basis = close.of(perp) / close.of(spot) - 1                          # - an expression reads one leg with .of(...)

carry = (
    (spot & perp) >> top(20, by=MarketCap(stamps=7))                 # - ranks assets, trades each on both legs
    >> entry_by(market(iff(basis > 0.002, 1, 0) * legs({spot: +1, perp: -1}) * FixedRisk(0.01)))
    >> exit_by(when(basis < 0.0005) | after("14d"))
    >> costs(U.fees(maker=0.0001, taker=0.0001, on=spot) + U.fees(maker=0.0002, taker=0.0005, on=perp) + funding())
)
```

What it needs:

1. A row of the data is a Qubx Instrument from Qubx's lookup, one per leg of each asset. What the engine does on a row
   comes from the Instrument's fields: `market_type`, `contract_size`, `inverse`, `expiry`, `margin_tradable`,
   `calendar`, and the tick, lot and minimum sizes. `venue(exchange, market_type)` only says which Instruments to look
   up. Today a row is a symbol on one exchange and market type, and the loader keeps only the Instrument's tick, lot and
   minimum sizes.
2. Fees per leg in the engine. Today one maker / taker pair covers every row. Funding is already per row, from its
   records, and rows without funding records pay none.
3. `legs(...)`: the target split into a signed weight per leg. Market trades each leg as its own row.
4. The Qubx session (`jet.metrics.QubxSession`) per row's exchange and market type.
5. The check against Qubx: its `simulate` takes instruments by exchange and commissions per exchange.
6. Dated futures need a roll at the Instrument's `expiry`. Options need more than bars, and are not in the first
   version.

To check against a Qubx run when built: a spot sale below zero (the account keeps a spot holding as the asset's
balance; the Instrument has `margin_tradable`).

## Extending

What an extension is depends on what it reads:

1. Market data only (features, model predictions, regime labels, cut-offs refitted over time): a new expression.
2. The strategy's own positions (an order type, an exit, a sizer reading equity): a tactic or a risk block with its numba
   module. A tactic is a `jet.execution.Tactic` subclass, held by `entry_by`: it sets `called` (its name in a chain)
   and gives its expressions, its rules for the engine and its empty state.
3. Trained on the strategy's own trades: two runs, the first simulated, a model fitted on its trades, the second
   simulated with the model as a condition. Not built yet.

## Internal

`jet.slots.Slots` is the form the engine reads: universe, execution (the tactic), risk, max_entries and costs. A chain
makes it (`chain.slots`). It is not exported, and the engine's tests build it by hand only to check that a chain gives
it.
