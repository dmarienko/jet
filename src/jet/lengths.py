"""
Lengths of time, written as strings ("1m", "24h", "5d") and parsed once, when the object that holds them is made.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from qubx.utils.time import convert_tf_str_td64


@dataclass
class Length:
    """
    A length of time as the user writes it, e.g. "24h", parsed once into ns.

      1. The text is one or more parts, each a whole number and a unit Qubx reads, e.g. "24h", "1h30m", "5d", "0s".
      2. Qubx's notation gives the length in ns (qubx.utils.time.convert_tf_str_td64).
      3. Any other text raises an error. Qubx alone would read "abc" as 0, "-1s" as 1 second and "1.5h" as 5 hours.

    Example: Length("24h").bars(60_000_000_000) is 1440.
    """

    text: str  # - the length as written, e.g. "24h"
    ns: int = field(init=False, compare=False)  # - the length in ns

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self._readable(self.text):
            raise ValueError(f"{self.text!r} is not a length of time: write it as Qubx does, e.g. '1m', '24h', '5d'")
        self.ns = self._ns(self.text)

    @classmethod
    def of(cls, value: Any) -> "Length | None":
        """
        `value` as a Length: a string is parsed, a Length is kept, None stays None.
        """
        match value:
            case None:
                return None
            case Length():
                return value
            case str():
                return cls(value)
            case _:
                raise TypeError(f"{value!r} is not a length of time: write it as a string, e.g. '24h'")

    def bars(self, bar_ns: int) -> int:
        """
        Number of bars of `bar_ns` the length spans. A length that is not a whole number of bars raises an error.
        """
        n, rest = divmod(self.ns, bar_ns)
        if rest:
            raise ValueError(f"{self.text!r} is not a whole number of bars of {bar_ns / 1e9:g} s")
        return int(n)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return repr(self.text)

    @staticmethod
    def _ns(text: str) -> int:
        with warnings.catch_warnings():
            # - Qubx sums the parts from a bare 0, which numpy 2.5 deprecates; the sum is the same
            warnings.simplefilter("ignore", DeprecationWarning)
            return int(convert_tf_str_td64(text) // np.timedelta64(1, "ns"))

    @classmethod
    def _readable(cls, text: str) -> bool:
        # - parts of digits then letters, each unit one Qubx reads as a positive length
        i = 0
        while i < len(text):
            j = i
            while j < len(text) and text[j].isdigit():
                j += 1
            k = j
            while k < len(text) and text[k].isalpha():
                k += 1
            if j == i or k == j:
                return False
            try:
                if cls._ns("1" + text[j:k]) <= 0:
                    return False
            except (TypeError, ValueError):
                return False
            i = k
        return len(text) > 0
