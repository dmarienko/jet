"""
Numba versions of indicators, run in place of Qubx's code for the arguments they are written for.

Each module here holds a NumbaIndicator subclass named after the indicator it computes (its `name`). Every module of
this folder is imported with the package, which registers its classes: a numba plugin for another Qubx indicator is a
new module here, with nothing else to change.
"""

import importlib
import pkgutil

from jet.indicators.plugins.base import NumbaIndicator, NumbaSmoother

for _module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_module.name}")

__all__ = ["NumbaIndicator", "NumbaSmoother"]
