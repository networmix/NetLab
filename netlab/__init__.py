"""Solve models, read named outcomes and compare planned designs."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from ._cable_routes import CableRoute, cable_routes
from ._combined import CombinedReading, PartReading, ReadingGap, combine_readings
from ._failure_over_time import (
    QuestionTime,
    TimeQuestion,
    check_failure_over_time,
    failure_over_time,
)
from ._losses import LossBreakdown, LossRow, losses
from ._preview import PreviewStep
from ._recovery import (
    ControllerInstallation,
    NextHop,
    Recovery,
    RecoveryPath,
    RecoveryStep,
    Route,
    RouteTunnel,
    RoutingChange,
)
from ._run_course import ConvergencePeriod, DirectionPeak, TrafficPeriod
from ._source_changes import model_text_changes
from ._view_summary import answer_readings
from .artifacts import _capture_installation
from .metrics.model import StaticStudy
from .results import (
    Batch,
    Case,
    CaseCause,
    CaseRef,
    Delay,
    Fullest,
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
    Removed,
    RemovedElements,
    Run,
    ScaleOffer,
    StaticSelection,
    TableCapture,
    TimeDelivery,
    TimeFullest,
    TimeLoads,
    TimeRun,
    TimeSelection,
    TimeStudy,
    warnings,
)
from .run_record import (
    PublicationError,
    RecordError,
    RunHeader,
    read_header,
    read_run,
    record_error_files,
)
from .simulation import run
from .topology import Topology, topology

if TYPE_CHECKING:
    from ._diff import diff
    from ._study_records import StudyRecord, StudyRecords, read_study
    from .jobs import JobEvent, ModelJob, run_jobs
    from .pipeline import InputError, builtin_steps, census_available, preview
    from .plan import StudyPlan, read_plan, write_plan
    from .study import (
        StudyClaim,
        StudyReadings,
        StudyReport,
        check_row,
        compare,
        measure,
        readings,
        study_changes,
    )
    from .study_file import compare_report_selections

_IMPORTED_RECORDS = _capture_installation()

try:
    __version__ = version("netlab")
except PackageNotFoundError:
    __version__ = "0.0.0.dev"  # Package metadata is unavailable before installation.

__all__ = [
    "Batch",
    "CableRoute",
    "Case",
    "CaseCause",
    "CaseRef",
    "CombinedReading",
    "ConvergencePeriod",
    "Delay",
    "DirectionPeak",
    "Fullest",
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
    "NextHop",
    "Outcome",
    "Pair",
    "PartReading",
    "Place",
    "PreviewStep",
    "PublicationError",
    "Quantity",
    "QuestionTime",
    "ReadingGap",
    "RecordError",
    "Recovery",
    "RecoveryPath",
    "RecoveryStep",
    "Removed",
    "RemovedElements",
    "Route",
    "RouteTunnel",
    "RoutingChange",
    "ControllerInstallation",
    "Run",
    "RunHeader",
    "ScaleOffer",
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
    "TimeFullest",
    "TimeLoads",
    "TimeQuestion",
    "TimeRun",
    "TimeSelection",
    "TimeStudy",
    "TrafficPeriod",
    "Topology",
    "__version__",
    "builtin_steps",
    "cable_routes",
    "census_available",
    "check_failure_over_time",
    "check_row",
    "answer_readings",
    "combine_readings",
    "compare",
    "compare_report_selections",
    "diff",
    "failure_over_time",
    "losses",
    "measure",
    "preview",
    "read_header",
    "model_text_changes",
    "read_plan",
    "read_run",
    "read_study",
    "readings",
    "record_error_files",
    "run",
    "run_jobs",
    "study_changes",
    "topology",
    "warnings",
    "write_plan",
]


_LAZY = {
    name: module
    for module, names in {
        "._diff": ("diff",),
        "._study_records": ("StudyRecord", "StudyRecords", "read_study"),
        ".jobs": ("JobEvent", "ModelJob", "run_jobs"),
        ".pipeline": ("InputError", "builtin_steps", "census_available", "preview"),
        ".plan": ("StudyPlan", "read_plan", "write_plan"),
        ".study": (
            "StudyClaim",
            "StudyReadings",
            "StudyReport",
            "check_row",
            "compare",
            "measure",
            "readings",
            "study_changes",
        ),
        ".study_file": ("compare_report_selections",),
    }.items()
    for name in names
}


def __getattr__(name: str):
    if (module := _LAZY.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(globals().keys() | _LAZY.keys())
