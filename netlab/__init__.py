"""Solve models, read named outcomes and compare planned designs."""

from importlib.metadata import PackageNotFoundError, version

from .artifacts import _capture_installation
from .jobs import ModelJob, run_jobs
from .run_record import read_run
from .simulation import run
from .study import check_row, compare, measure, readings

_IMPORTED_RECORDS = _capture_installation()

try:
    __version__ = version("netlab")
except PackageNotFoundError:
    __version__ = "0.0.0.dev"  # Package metadata is unavailable before installation.

__all__ = [
    "ModelJob",
    "__version__",
    "check_row",
    "compare",
    "measure",
    "read_run",
    "readings",
    "run",
    "run_jobs",
]
