"""NetLab: in-process model runs and metrics on run records."""

from importlib.metadata import PackageNotFoundError, version

from .artifacts import _capture_installation
from .study import check_row, compare, measure, readings

_IMPORTED_RECORDS = _capture_installation()

try:
    __version__ = version("netlab")
except PackageNotFoundError:
    __version__ = "0.0.0.dev"  # Package metadata is unavailable before installation.

__all__ = ["__version__", "check_row", "compare", "measure", "readings"]
