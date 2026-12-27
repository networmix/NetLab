"""Solve models, read named outcomes and compare planned designs."""

from importlib.metadata import PackageNotFoundError, version

from ._cable_routes import CableRoute, cable_routes
from ._diff import diff
from ._losses import LossBreakdown, LossRow, losses
from ._preview import PreviewStep
from ._study_records import StudyRecord, StudyRecords, read_study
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
from .run_record import PublicationError, RecordError, RunHeader, read_header, read_run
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
    "CableRoute",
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
    "RecordError",
    "Run",
    "RunHeader",
    "StaticSelection",
    "StaticStudy",
    "StudyClaim",
    "StudyPlan",
    "StudyReadings",
    "StudyRecord",
    "StudyRecords",
    "StudyReport",
    "TableCapture",
    "TimeDelivery",
    "TimeLoads",
    "TimeRun",
    "TimeSelection",
    "TimeStudy",
    "Topology",
    "__version__",
    "builtin_steps",
    "cable_routes",
    "check_row",
    "compare",
    "diff",
    "losses",
    "measure",
    "preview",
    "read_header",
    "read_plan",
    "read_run",
    "read_study",
    "readings",
    "run",
    "run_jobs",
    "topology",
    "warnings",
    "write_plan",
]
