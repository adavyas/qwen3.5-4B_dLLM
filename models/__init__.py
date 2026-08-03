from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from .sampling import *


if _TYPE_CHECKING:
    from .sdar import SDARConfig, SDARForCausalLM, SDARModel


_SDAR_EXPORTS = {"SDARConfig", "SDARForCausalLM", "SDARModel"}


def __getattr__(name):
    if name not in _SDAR_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(_import_module(".sdar", __name__), name)
    globals()[name] = value
    return value
