"""
Times in Qubx's schedule format ("1h -1s", "@09:30", "8h +1s", "00:00:01"), as Qubx's process_schedule_spec reads
them, and where they fall on a run's bars.

    schedule("1h -1s")        # - true on the bar whose decision is at hh:59:59, false on the others
    x.at("@00:00:30")         # - x taken at those times and held (jet.runvalues.Held)
    at("8h +1s", after=None)  # - the times of the entry decisions (jet.chain.At)
"""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
from croniter import croniter

from jet.expressions import Expr

SECOND = 1_000_000_000  # - one second in ns


class Times:
    """
    The times of a schedule spec.
    """

    @staticmethod
    def cron(spec: str) -> str:
        """
        The cron line Qubx makes of `spec`. A spec Qubx does not read raises an error.
        """
        from qubx.core.helpers import process_schedule_spec

        try:
            cron = process_schedule_spec(spec).get("schedule")
        except ValueError:
            cron = None
        if not cron:
            raise ValueError(f"{spec!r} is not a schedule Qubx reads: write e.g. '1h -1s', '@09:30', '8h +1s', '00:00:01'")  # fmt: skip
        return cron

    @staticmethod
    def zone(tz: str) -> tuple[str, int]:
        """
        A clock as `tz=` reads it: a time zone name ("America/New_York"), with an optional shift in whole hours
        ("America/New_York+7h": New York's time plus 7 hours, a strategy's own clock). Returns the zone and the shift.
        """
        name, shift = tz, 0
        if (m := re.fullmatch(r"(.+?)([+-]\d+)h", tz)) is not None:
            name, shift = m.group(1), int(m.group(2))
        try:
            ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"tz={tz!r}: a time zone name, e.g. 'America/New_York', with an optional shift, e.g. '+7h'") from e  # fmt: skip
        return name, shift

    @staticmethod
    def between(spec: str, first: int, last: int, tz: str | None = None) -> np.ndarray:
        """
        Times of `spec` from `first` to `last` (ns, both included), in ns. With `tz`, the spec's times are read on that
        clock (Times.zone); a time the clock skips (a daylight-saving jump) moves to the first time after it, and a time
        it passes twice is taken the first time.
        """
        cron = Times.cron(spec)
        # - whole seconds inside [first, last]: first rounded up, last down
        a, b = (datetime.fromtimestamp(s, tz=timezone.utc) for s in (-(-int(first) // SECOND), int(last) // SECOND))
        if tz is None:
            out, it = [], croniter(cron, a - timedelta(seconds=1))
            while (at := it.get_next(datetime)) <= b:
                out.append(int(at.timestamp()) * SECOND)
            return np.array(out, dtype=np.int64)
        name, shift = Times.zone(tz)
        zone, step = ZoneInfo(name), timedelta(hours=shift)
        # - the clock's own times, without a zone; one day either side covers a daylight-saving jump
        a_local, b_local = ((x.astimezone(zone) + step).replace(tzinfo=None) for x in (a, b))
        local, it = [], croniter(cron, a_local - timedelta(days=1))
        while (at := it.get_next(datetime)) <= b_local + timedelta(days=1):
            local.append(at - step)
        if not local:
            return np.zeros(0, dtype=np.int64)
        utc = pd.DatetimeIndex(local).tz_localize(name, ambiguous=np.ones(len(local), dtype=bool), nonexistent="shift_forward")  # fmt: skip
        out = np.unique(utc.tz_convert("UTC").tz_localize(None).asi8)
        return out[(out >= -(-int(first) // SECOND) * SECOND) & (out <= int(last) // SECOND * SECOND)]


@dataclass(eq=False)
class Schedule(Expr):
    """
    True at the bars whose decision is the first one at or after a time of the schedule, false at the others.

    A decision is at a bar's last second, so schedule("1h -1s") is true on the bar ending at hh:59:59, and
    schedule("1h") on the bar after the hour's open (its decision at hh:00:59 on 1m bars).

    Example: when((rel_24h <= -0.15) & schedule("1h -1s"))
    """

    spec: str  # - the times, in Qubx's schedule format

    def __post_init__(self) -> None:
        Times.cron(self.spec)

    def evaluate(self, data: Any) -> np.ndarray:
        decisions = data.grid + data.bar_ns - SECOND
        fires = Times.between(self.spec, int(decisions[0]) - data.bar_ns + 1, int(decisions[-1]))
        k = np.searchsorted(decisions, fires, side="left")
        out = np.zeros((1, data.bars), dtype=np.bool_)
        out[0, k[k < data.bars]] = True
        return out

    def __repr__(self) -> str:
        return f"schedule({self.spec!r})"


schedule = Schedule  # - schedule(spec), the spelling a strategy writes
