"""Time evidence shown in Case, using the checked run's events and observations."""

from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from ._screen_data import Object
from ._view_summary import _element_text, _instant_text, tunnel_texts
from .results import TimeRun
from .views import _number, _time_reason, _unit_text, json_value

_TASK_EVENTS = {
    "task_start": "Maintenance starts",
    "task_wait": "Maintenance waits",
    "task_end": "Maintenance ends",
    "task_never_started": "Maintenance did not start",
    "task_still_running": "Maintenance still running",
}
_FAILURE_EVENTS = {
    "outage_start": "Outage starts",
    "outage_end": "Outage ends",
    "failed": "Failure starts",
    "repaired": "Failure ends",
}
_BOUNDS = {
    "max_loss": "loss",
    "max_loss_ratio": "lost share",
    "max_utilization": "utilization",
    "max_delay": "delay",
}


def _gate_details(
    reason: Any, rate_unit: str, decision: str, task: str = ""
) -> list[str]:
    if not isinstance(reason, Mapping) or reason.get("kind") != "gate":
        return []
    details = []
    for check in _time_reason(reason, rate_unit)["checks"]:
        target = f" for {task}" if task else ""
        lead = f"Maintenance gate {check['question']} {decision}{target}"
        if check.get("message"):
            details.append(f"{lead}. {check['message']}")
        for witness in check.get("violations", ()):
            observed, limit = witness["value"], witness["limit"]
            unit = f" {_unit_text(observed['unit'])}" if observed["unit"] else ""
            bound = _BOUNDS[witness["bound"]]
            subject = witness.get("demands")
            at = f" for {subject}" if subject else ""
            details.append(
                f"{lead}. Observed {bound}{at} {_number(Fraction(observed['exact']))}{unit}, "
                f"limit {_number(Fraction(limit['exact']))}{unit}."
            )
    return list(dict.fromkeys(details))


def _task_text(event: Mapping[str, Any]) -> str:
    name, _, target = event["element"]["task"]
    where = _element_text(target) if isinstance(target, dict) else target
    return f"{name} on {where}"


def _event_text(event: Mapping[str, Any]) -> str | None:
    kind = event["kind"]
    if kind in _TASK_EVENTS:
        return f"{_TASK_EVENTS[kind]} for {_task_text(event)}"
    if kind in _FAILURE_EVENTS:
        cause = (
            event.get("cause", {}).get("cause", {})
            if kind.startswith("outage_")
            else {}
        )
        target = cause.get("element", event["element"])
        return f"{_FAILURE_EVENTS[kind]} for {_element_text(target)}"
    if kind == "tunnel_down":
        tunnel = tunnel_texts(event)["text"]["tunnel"]
        return f"Tunnel breaks on {_element_text(event['cause'])}. {tunnel}"
    if kind == "tunnels_installed":
        domain = event["element"]["domain"]
        return (
            f"Controller cycle {event['cycle']} installed in {domain}. "
            f"Read at {_instant_text(event['read'])}, "
            f"{len(event['removed'])} tunnels removed and {len(event['added'])} added"
        )
    return None


def timeline_facts(run: TimeRun) -> tuple[list[Object], list[str]]:
    """Project dated events and the run-level explanations from recorded facts."""
    details = _gate_details(run.reason, run.rate_unit, "refused")
    events = []
    for event in run.events:
        text = _event_text(event)
        if text is None:
            continue
        if event["kind"] == "task_wait":
            gate = _gate_details(
                event.get("reason"), run.rate_unit, "held", _task_text(event)
            )
            details.extend(gate)
        events.append(
            dict(kind=event["kind"], instant=json_value(event["instant"]), text=text)
        )
    if (stable := run.convergence) is not None:
        details.append(f"Certified stable from {_instant_text(stable)}")
    if not run.complete:
        start, stop = run.covered
        status = run.status.replace("_", " ")
        details.append(
            f"Incomplete window. Covered [{_number(start.amount)}, {_number(stop.amount)}) "
            f"{run.time_unit} of {_instant_text(run.horizon)} ({status})."
        )
    return events, list(dict.fromkeys(details))
