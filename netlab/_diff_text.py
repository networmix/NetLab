"""Render only fields carried by the between-run report."""

from __future__ import annotations

import json

from netlab_model import read_fraction

from ._traffic import quanta_text
from ._view_summary import _in_order, calm_label
from .views import _is_long, _time_text, _unit_text


def _show(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _quantities(*values) -> list[str]:
    """Write amounts of one unit that a reader compares."""
    amounts = [read_fraction(value["exact"]) for value in values if value is not None]
    texts = iter(_in_order(amounts, 9))

    def text(value) -> str:
        if value is None:
            return "unavailable"
        amount, written, unit = (
            read_fraction(value["exact"]),
            next(texts),
            value["unit"],
        )
        if isinstance(unit, list):
            unit = _unit_text(tuple(unit))
        if unit in ("s", "ms") and _is_long(abs(amount), unit):
            shown = ("-" if amount < 0 else "") + _time_text(abs(amount), unit)
        else:
            shown = written + (f" {unit}" if unit else "")
        return f"at least {shown}" if "bound" in value else shown

    return [text(value) for value in values]


def _quantity(value) -> str:
    return _quantities(value)[0]


def _details(data) -> str:
    return " ".join(
        f"{key}={_quantity(value) if key in ('horizon', 'bound') else _show(value)}"
        for key, value in data.items()
        if value is not None
    )


def _edits(changes):
    for edit in changes:
        path = ".".join(map(str, edit["path"]))
        yield f"{edit['change']} {path}  {_show(edit['before'])} → {_show(edit['after'])}"


def _incomplete(item):
    """Say why a side is unknown or only a bound, unless the reason says it."""
    sides = item.get("incomplete", {})
    if len(sides) == 2 and len(set(sides.values())) == 1:
        sides = {"both": sides["before"]}
    return [f"{side}: {why}" for side, why in sides.items() if why != item["reason"]]


def _readings(metrics):
    for name, item in metrics.items():
        first, second = item["before"], item["after"]
        values = " → ".join(_quantities(first, second))
        delta = item["delta"]
        if delta is None:
            result = "; ".join([f"no delta, {item['reason']}", *_incomplete(item)])
        else:
            result = ("+" if read_fraction(delta["exact"]) > 0 else "") + _quantity(
                delta
            )
        basis = f" relative to {item['basis']}" if "basis" in item else ""
        yield f"{name}{basis}  {values} ({result})"


def _source(info):
    count, planned = info["count"], info["planned"]
    if info["unfinished"] and planned is not None:
        records = f"unfinished, {count} of {planned} records"
    else:
        records = f"{count} record{'' if count == 1 else 's'}"
        if info["unfinished"]:
            records = f"plan missing, expected count unknown, {records}"
    return f"{info['source']['path']} ({records})"


_INVENTORY = ("forwarding links", "capex")
_HIGHLIGHTS = (
    "scale",
    "mean.lost",
    "worst.lost",
    "mean.loss",
    "worst.loss",
    "finish_by.in_time",
    "finish_by.most_late",
)
_DRAW_READINGS = ("loss_probability", "lost_volume_ratio", "violation_rate")


# Those of a named part of a time question, shown first only if they changed.
_PART_HIGHLIGHTS = {
    "campaign": ("finished", "closed", "mean_affected"),
    "plan": ("mean_left",),
    "policy": ("mean_broken", "mean_unhealthy"),
}


def _is_highlight(name):
    """Whether a reading stands in the first lines of an answer."""
    part, reading = name.partition(" ")[0], name.rpartition(".")[2]
    return (
        name in _HIGHLIGHTS
        or name.endswith(_DRAW_READINGS)
        or (" " in name and reading in _PART_HIGHLIGHTS.get(part, ()))
    )


def _title(answer):
    title = answer["question"]
    if answer["study"]:
        title += f" / {answer['study']}"
    if answer["state"]:
        title += f" {_show(answer['state'])}"
    return title


def _context(answer):
    first, second = answer["before"], answer["after"]
    # The draws offer other traffic than the matrix of the healthy case.
    drawn = first.get("uncertain_demand") or second.get("uncertain_demand")
    for field in dict.fromkeys((*first, *second)):
        a, b = first.get(field), second.get(field)
        if (
            field == "candidates"
            or (field == "outages" and not a and not b)
            or (a is None and b is None)
        ):
            continue
        if field in ("outages", "random_failures"):
            label = (
                "outage details" if field == "outages" else "random failure processes"
            )
            yield f"same {label}" if a == b else f"changed {label}"
        elif field in ("failure_law", "demand_matrix"):
            label = (
                "failure law settings"
                if field == "failure_law"
                else "mean demand matrix"
                if drawn
                else "demand matrix"
            )
            if field == "demand_matrix" and a != b and answer["rounding"]:
                yield f"{label} rounded by {quanta_text(answer['rounding'])}"
            elif a == b:
                total = (
                    f" ({_quantity(a['total'])})" if field == "demand_matrix" else ""
                )
                yield f"same {label}{total}"
            elif a and b:
                yield f"changed {label}"
        elif a == b:
            if a != {}:
                yield _details({field: a})
        else:
            show = _quantity if field in ("horizon", "bound") else _show
            yield f"{field}={show(a)} → {show(b)}"


def _magnitude(item):
    delta = item.get("delta")
    return abs(read_fraction(delta["exact"])) if delta else -1


def _case_summary(case):
    metrics = case["metrics"]
    # Show the loss, or the largest changed flow between endpoints.
    lost = ("lost", "during.lost", "end.lost")
    values = {k: v for k, v in metrics.items() if k in lost or k.startswith("[")}
    focus = max(values, key=lambda k: _magnitude(values[k]), default=None)
    weight = metrics.get("weight", {})
    rank = (_magnitude(values[focus]) if focus else -1, _magnitude(weight))
    selected = {focus: values[focus]} if focus else {}
    if weight:
        selected["weight"] = weight
    return rank, case, selected


def _cases(cases):
    ranked = sorted(map(_case_summary, cases), key=lambda x: x[0], reverse=True)
    for _, case, selected in ranked[:3]:
        failures = [case[k] for k in ("before_failure", "after_failure")]
        message = f"  failures={_show(failures)}" if any(failures) else ""
        draw = "" if case["draw"] is None else f"draw {case['draw']} "
        yield f"    case {draw}{_show(case['causes'])}{message}  " + " · ".join(
            _readings(selected)
        )
    if len(cases) > 3:
        yield f"    {len(cases) - 3} more cases. Use --json for all cases and readings."


def _loss_label(answer):
    sides = "before", "after"
    if answer["study"] or any(answer[side].get("draws") for side in sides):
        return "mean loss"
    answered = [side for side in sides if answer[side].get("status") == "answered"]
    healthy = answer["metrics"].get("healthy.lost", {})
    if not all(healthy.get(side) for side in answered):
        return "loss"
    if answer["state"] and len(answered) == 2:
        return f"loss {calm_label(answer['state'])}"
    # With one side alone, the other can have another work or none. The title has the work.
    return "loss without failures"


def _highlights(answer):
    metrics = answer["metrics"]
    offered = metrics.get("healthy.offered")
    if offered and offered["before"] != offered["after"]:
        yield from _readings({"healthy.offered": offered})
    first, second = (answer[side].get("verdict") for side in ("before", "after"))
    if first != second:
        yield f"verdict {first or 'unavailable'} → {second or 'unavailable'}"
    yield from _readings({k: metrics[k] for k in _HIGHLIGHTS if k in metrics})
    yield from _readings(
        {
            k: v
            for k, v in metrics.items()
            if _is_highlight(k) and k not in _HIGHLIGHTS and v["before"] != v["after"]
        }
    )
    changes = [
        (name, item)
        for name, item in answer["lost_by_demand"].items()
        if item["before"] != item["after"]
    ]
    changes.sort(key=lambda pair: _magnitude(pair[1]), reverse=True)
    label = _loss_label(answer)
    shown = changes if len(changes) <= 3 else changes[:1]
    for name, item in shown:
        (line,) = _readings({f"demand {name} {label}": item})
        if len(changes) > len(shown):
            line += f" · {len(changes) - len(shown)} more in --json"
        yield line


def _lines(report):
    for change in ("added", "removed"):
        for info in report[change]:
            yield f"{change} source  {_source(info)}"
    for group in report["groups"]:
        first, second = group["before"], group["after"]
        yield f"{_source(first)} → {_source(second)}"
        count = len(group["pairs"])
        changed = (
            " · source changed (see --json)"
            if first["source"] != second["source"]
            else ""
        )
        yield f"{count} {'row' if count == 1 else 'rows'} compared{changed}"
        yield from _edits(group["changes"])
        for pair in group["pairs"]:
            left, right = pair["before"], pair["after"]
            points = [_show(row["coordinates"]) for row in (left, right)]
            yield f"{left['row']} → {right['row']}  {' → '.join(dict.fromkeys(points))}"
            for row in (left, right):
                if row["status"] != "completed":
                    yield f"  {_details(row)}"
            for edit in _edits(pair["changes"]):
                yield f"  {edit}"
            equipment = pair["equipment"]
            summary = {k: equipment[k] for k in _INVENTORY if k in equipment}
            for line in _readings(summary):
                yield f"  {line}"
            for answer in pair["answers"]:
                for line in _highlights(answer):
                    yield f"  {_title(answer)}  {line}"
            for warning in pair["warnings"]:
                yield f"  Warning: {warning}"
        for pair in group["pairs"]:
            for answer in pair["answers"]:
                if answer["cases"]:
                    yield f"Cases for {pair['before']['row']} → {pair['after']['row']}  {_title(answer)}"
                    yield from _cases(answer["cases"])
        for label in ("plan", "report"):
            if first[label] != second[label]:
                yield f"{label}  {_show(first[label])} → {_show(second[label])}"
        for change in ("added", "removed"):
            for row in group[change]:
                side = "before" if change == "removed" else "after"
                yield f"Only {side}  {_details(row)}"
        for pair in group["pairs"]:
            yield f"Details for {pair['before']['row']} → {pair['after']['row']}"
            for line in _readings(
                {k: v for k, v in pair["equipment"].items() if k not in _INVENTORY}
            ):
                yield f"  {line}"
            for answer in pair["answers"]:
                yield f"  {_title(answer)} ({answer['type']})  " + " · ".join(
                    _context(answer)
                )
                if answer["reason"]:
                    known, total = answer["compared_cases"].values()
                    what = (
                        f"{known} of {total} cases compared"
                        if known
                        else "No comparison"
                    )
                    yield f"    {what}: {answer['reason']}"
                if answer["rounding"]:
                    yield f"    Note: {answer['rounding']['text']}"
                for warning in answer["warnings"]:
                    yield f"    Warning: {warning}"
                for line in _readings(
                    {
                        k: v
                        for k, v in answer["metrics"].items()
                        if not (
                            k in _HIGHLIGHTS
                            or (_is_highlight(k) and v["before"] != v["after"])
                        )
                        and not (k == "healthy.offered" and v["before"] != v["after"])
                    }
                ):
                    yield f"    {line}"
        coverage = {}
        for entry in group["coverage"]:
            if entry["usable"] != entry["paired"]:
                key = (_title(entry), entry["usable"], entry["paired"])
                coverage.setdefault(key, []).append(entry["metric"])
        for (title, usable, paired), names in coverage.items():
            yield f"Comparable in {usable} of {paired} pairs  {title}  {', '.join(names)}"


def diff_text(report: dict) -> str:
    return "\n".join(_lines(report))
