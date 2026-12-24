"""Render only fields carried by the between-run report."""

from __future__ import annotations

import json
from fractions import Fraction

from ._view_summary import _rounded


def _show(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _quantity(value) -> str:
    if value is not None:
        unit = value["unit"]
        if isinstance(unit, list):
            unit = "·".join(unit)
        return _rounded(Fraction(value["exact"]), 9) + (f" {unit}" if unit else "")
    return "unavailable"


def _details(data) -> str:
    return " ".join(
        f"{key}={_quantity(value) if key == 'horizon' else _show(value)}"
        for key, value in data.items()
        if value is not None
    )


def _edits(changes):
    for edit in changes:
        path = ".".join(map(str, edit["path"]))
        yield f"{edit['change']} {path}  {_show(edit['before'])} → {_show(edit['after'])}"


def _readings(metrics):
    for name, item in metrics.items():
        first, second = item["before"], item["after"]
        values = " → ".join(_quantity(v) for v in (first, second))
        delta = item["delta"]
        if delta is None:
            result = f"no delta, {item['reason']}"
        else:
            result = ("+" if Fraction(delta["exact"]) > 0 else "") + _quantity(delta)
        basis = f" relative to {item['basis']}" if "basis" in item else ""
        yield f"{name}{basis}  {values} ({result})"


def _source(info):
    progress = "unfinished, expected count unknown, " if info["unfinished"] else ""
    return f"{info['source']['path']} ({progress}{info['count']} records)"


def _lines(report):
    for change in ("added", "removed"):
        for info in report[change]:
            yield f"{change} source  {_source(info)}"
    for group in report["groups"]:
        first, second = group["before"], group["after"]
        yield f"{_source(first)} → {_source(second)}"
        yield f"{len(group['pairs'])} rows compared"
        for label in ("source", "plan", "report"):
            if first[label] != second[label]:
                yield f"{label}  {_show(first[label])} → {_show(second[label])}"
        yield from _edits(group["changes"])
        for change in ("added", "removed"):
            for row in group[change]:
                side = "before" if change == "removed" else "after"
                yield f"Only {side}  {_details(row)}"
        for pair in group["pairs"]:
            yield f"{_details(pair['before'])} → {_details(pair['after'])}"
            for warning in pair["warnings"]:
                yield f"  Warning: {warning}"
            for line in (*_edits(pair["changes"]), *_readings(pair["equipment"])):
                yield f"  {line}"
            for answer in pair["answers"]:
                yield f"  {answer['question']} ({answer['type']}) study={_show(answer['study'])} state={_show(answer['state'])}"
                yield f"    {_details(answer['before'])} → {_details(answer['after'])}"
                if answer["reason"]:
                    yield f"    No comparison: {answer['reason']}"
                for warning in answer["warnings"]:
                    yield f"    Warning: {warning}"
                for line in _readings(answer["metrics"]):
                    yield f"    {line}"
        for entry in group["coverage"]:
            if entry["usable"] != entry["paired"]:
                yield f"Comparable in {entry['usable']} of {entry['paired']} pairs  {entry['question']} ({entry['type']}) study={_show(entry['study'])} state={_show(entry['state'])} {entry['metric']}"
        for pair in group["pairs"]:
            for answer in pair["answers"]:
                if answer["cases"]:
                    yield f"Cases for {pair['before']['row']} → {pair['after']['row']}  {answer['question']} ({answer['type']}) study={_show(answer['study'])} state={_show(answer['state'])}"
                for case in answer["cases"]:
                    failures = [case[k] for k in ("before_failure", "after_failure")]
                    message = f"  failures={_show(failures)}" if any(failures) else ""
                    yield f"    case {_show(case['causes'])}{message}  " + " · ".join(
                        _readings(case["metrics"])
                    )


def diff_text(report: dict) -> str:
    return "\n".join(_lines(report))
