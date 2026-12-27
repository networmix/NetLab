"""Solve models, read named outcomes and compare planned designs."""

from importlib.metadata import PackageNotFoundError, version

from ._diff import diff
from ._failure_over_time import (
    QuestionTime,
    TimeQuestion,
    check_failure_over_time,
    failure_over_time,
)
from ._losses import LossBreakdown, LossRow, losses
from ._preview import PreviewStep
from .artifacts import _capture_installation
from .jobs import JobEvent, ModelJob, run_jobs
from .metrics.model import StaticStudy
from .pipeline import InputError, builtin_steps, preview
from .plan import StudyPlan, read_plan, write_plan
from .results import (
    Batch,
    Case,
    Delay,
    Issue,
    Leaf,
    LoadLoss,
    LoadPeriod,
    LoadReading,
    LspPlan,
    Outcome,
    Pair,
    Place,
    Quantity,
    Run,
    StaticSelection,
    TableCapture,
    TimeDelivery,
    TimeLoads,
    TimeRun,
    TimeSelection,
    TimeStudy,
    warnings,
)
from .run_record import PublicationError, read_run
from .simulation import run
from .study import (
    StudyClaim,
    StudyReadings,
    StudyReport,
    check_row,
    compare,
    measure,
    readings,
)
from .topology import Topology, topology

_IMPORTED_RECORDS = _capture_installation()

try:
    __version__ = version("netlab")
except PackageNotFoundError:
    __version__ = "0.0.0.dev"  # Package metadata is unavailable before installation.

__all__ = [
    "Batch",
    "Case",
    "Delay",
    "InputError",
    "Issue",
    "JobEvent",
    "Leaf",
    "LspPlan",
    "LoadLoss",
    "LoadPeriod",
    "LoadReading",
    "LossBreakdown",
    "LossRow",
    "ModelJob",
    "Outcome",
    "Pair",
    "Place",
    "PreviewStep",
    "PublicationError",
    "Quantity",
    "QuestionTime",
    "Run",
    "StaticSelection",
    "StaticStudy",
    "StudyClaim",
    "StudyPlan",
    "StudyReadings",
    "StudyReport",
    "TableCapture",
    "TimeDelivery",
    "TimeLoads",
    "TimeQuestion",
    "TimeRun",
    "TimeSelection",
    "TimeStudy",
    "Topology",
    "__version__",
    "builtin_steps",
    "check_failure_over_time",
    "check_row",
    "compare",
    "diff",
    "failure_over_time",
    "losses",
    "measure",
    "preview",
    "read_plan",
    "read_run",
    "readings",
    "run",
    "run_jobs",
    "topology",
    "warnings",
    "write_plan",
]
