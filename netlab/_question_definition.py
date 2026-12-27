"""Effective question inputs that can be compared without solving a question."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Container, Iterable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, cast

from netlab_model import fraction_text, model_number

from ._failure_laws import failure_spread
from ._planned import demand_reference
from .jobs import _plain

if TYPE_CHECKING:
    from netlab_model import Model

    from .results import Case, Outcome

Object = dict[str, Any]
_FAILURE_KINDS = ("nodes", "links", "physical", "domains")
_OPTIONS = {
    "placement": (
        "at",
        "forwarding",
        "scale",
        "max_loss",
        "max_loss_ratio",
        "max_excused",
        "max_utilization",
        "max_delay",
        "delay_percentile",
    ),
    "max_flow": ("mode", "group_mode", "exclude"),
    "max_scale": ("at", "resolution", "up_to"),
    "loss_over_time": (
        "horizon",
        "quiet_time",
        "finish_by",
        "controller_phase",
    ),
}
_HEALTH_OPTIONS = ("require", "for", "phases", "hold", "counts", "order")


def _key(value: Any) -> Any:
    if type(value) in (int, float, Fraction):
        return {"number": fraction_text(model_number(value))}
    if isinstance(value, Mapping):
        return {key: _key(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_key(item) for item in value]
    return _plain(value)


def _members(model: Model, kind: str, rows: Iterable) -> dict[str, None]:
    if kind == "links":
        return dict.fromkeys(model.links.identity(int(row)) for row in rows)
    addresses = model.tables()[kind].addresses
    return dict.fromkeys(addresses[int(row)] for row in rows)


def _select(model: Model, selection: Any) -> tuple[str, dict[str, None]]:
    from netlab_model import select

    selected = select(model, _plain(selection))
    return selected.kind, _members(model, selected.kind, selected.rows)


def definition(
    model: Model,
    outcome: Outcome,
    inventories: Object,
    *,
    dependencies: Mapping[str, tuple[str, ...]] | None = None,
    studies: Container[str | None] | None = None,
) -> Object | None:
    """Read resolved options and the membership of each selection.

    Policy references in FIELDS.json are questions' failures, forwarding.from,
    scale, maintenance, campaigns and outages.failures, maintenance.gate,
    failures.modes.failures and health.respect_limits. The campaign reader also
    binds healthy, via and rollback.via, including the stage overrides.
    """
    from netlab_model import question_dependencies

    if dependencies is None:
        dependencies = question_dependencies(model)
    flow_case = None
    if outcome.type == "max_flow":
        flow_case = next((case for case in outcome.cases if case.failure is None), None)
        if flow_case is None:
            return None
    return _definition(
        model, outcome.name, inventories, dependencies, outcome, flow_case, studies
    )


def _definition(
    model: Model,
    name: str,
    inventories: Object,
    dependencies: Mapping[str, tuple[str, ...]],
    outcome: Outcome | None = None,
    flow_case: Case | None = None,
    studies: Container[str | None] | None = None,
) -> Object:
    from netlab_model import State, failure_policy

    table = model.questions
    row = table.row(name)
    kind = cast(str, table.value("type", row))
    options = {
        key: _key(table.value(key, row)) for key in ("iterations", *_OPTIONS[kind])
    }
    options.update(type=kind)
    if kind == "loss_over_time" or table.value("at", row) is not None:
        options["time_unit"] = model.units.effective_time
    selected: Object = {}
    expanded_groups = []

    def inventory(section: str) -> None:
        if section not in inventories:
            inventories[section] = list(
                _members(model, section, range(len(model.tables()[section])))
            )

    def add(label, section, members):
        selected[label] = {"kind": section, "members": members}
        inventory(section)

    def question_options(address: str, slot: str) -> Object:
        found = _definition(model, address, inventories, dependencies)
        selected.update(
            (f"{slot}:{label}", detail) for label, detail in found["selected"].items()
        )
        expanded_groups.extend(found["groups"])
        return cast(Object, found["options"])

    for i, address in enumerate(dependencies.get(name, ())):
        options.setdefault("dependencies", []).append(
            [address, question_options(address, f"question:{i}")]
        )

    def failure_law(name: str, slot: str, follows: bool = False) -> list:
        failures = model.failures
        at = failures.row(name)
        expand = bool(failures.value("expand_groups", at))
        groups: Object = {}
        sources: list[tuple[str, int]] = []

        def pool(label, section, rows):
            add(label, section, _members(model, section, rows))
            if expand:
                sources.extend((section, int(row)) for row in rows)

        if failures.value("modes", at) is None:
            ((section, rows),) = [
                (section, relation.targets_at(at))
                for section in _FAILURE_KINDS
                if (relation := failures.relation(section)).state[at] == State.STATED
            ]
            pool(slot, section, rows)
            law = {
                key: _key(failures.value(key, at))
                for key in ("any", "probability", "weight_by", "from", "effect")
            }
            if follows:
                law["match"] = _key(failures.value("match", at))
        else:
            law = []
            declared = cast(Sequence[Mapping], failures.value("modes", at))
            for i, (mode, then) in enumerate(
                zip(failure_policy(model, name), declared, strict=True)
            ):
                sets = []
                for j, (item, written) in enumerate(
                    zip(mode.failures, then.get("failures", ()), strict=True)
                ):
                    section, rows = item.members.kind, item.members.rows
                    pool(f"{slot}:{i}:{j}", section, rows)
                    inputs = (
                        {
                            field: failures.value(field, failures.row(item.name))
                            for field in ("weight_by", "from")
                        }
                        if item.name is not None
                        else {
                            field: written.get(field) for field in ("weight_by", "from")
                        }
                    )
                    sets.append(
                        [item.pick, _key(item.amount), item.effect, _key(inputs)]
                    )
                law.append([fraction_text(mode.weight), mode.effect, sets])
        if sources:
            for (section, address), spread in failure_spread(
                model, sources, expand, together=False
            ).items():
                by_kind: Object = {}
                for side, member in spread["group"]:
                    inventory(side)
                    by_kind.setdefault(side, []).append(member)
                groups[f"{section}:{address}"] = {
                    side: sorted(members) for side, members in by_kind.items()
                }
        expanded_groups.append(groups)
        return [expand, law]

    def failure_names(address: str) -> list[str]:
        failures = model.failures
        address = address.removeprefix("/")
        if failures.value("failure_kind", failures.row(address)) != "group":
            return [address]
        return [
            member
            for i, member in enumerate(failures.addresses)
            if member.startswith(f"{address}/")
            and failures.value("failure_kind", i) != "group"
        ]

    if outcome is None:
        written = cast("str | Sequence[str] | None", table.value("failures", row))
        names = dict.fromkeys(
            address
            for item in ((written,) if isinstance(written, str) else written or ())
            for address in failure_names(item)
        )
    else:
        names = dict.fromkeys(
            study.name
            for study in (*outcome.static_studies, *outcome.time_studies)
            if study.name is not None and (studies is None or study.name in studies)
        )
    options["failures"] = [
        failure_law(name, f"failure:{i}") for i, name in enumerate(names)
    ]

    def health_options(name: str, slot: str) -> Object:
        body = model.health
        at = body.row(name)
        for section in ("nodes", "links", "domains"):
            relation = body.get_relation(section)
            if relation is not None and relation.state[at] == State.STATED:
                add(slot, section, _members(model, section, relation.targets_at(at)))
        options = {key: _key(body.value(key, at)) for key in _HEALTH_OPTIONS}
        if limits := body.value("respect_limits", at):
            section, members = _select(model, {"domains": limits})
            add(f"{slot}:limits", section, members)
            options["limits"] = {
                address: _key(
                    model.domains.value("max_unavailable", model.domains.row(address))
                )
                for address in members
            }
        return options

    def gate_options(name: str, slot: str) -> Object:
        address = name.removeprefix("/")
        if address in model.health.addresses:
            return {"health": health_options(address, slot)}
        return {
            "questions": {
                member: question_options(member, f"{slot}:{i}")
                for i, member in enumerate(table.addresses)
                if member.startswith(f"{address}/") and not table.value("is_group", i)
            }
        }

    def task_options(name: str, slot: str) -> Object:
        at = model.maintenance.row(name)
        target = model.maintenance.value("select", at)
        if target is not None:
            section, members = _select(model, target)
            add(slot, section, members)
        options = {
            key: _key(model.maintenance.value(key, at))
            for key in (
                "duration",
                "order",
                "phases",
                "windows",
                "gate",
                "require",
                "max_parallel",
            )
        }
        if gates := options["gate"]:
            options["gate"] = [
                [gate, gate_options(gate, f"{slot}:gate:{i}")]
                for i, gate in enumerate(gates)
            ]
        return options

    work = table.value("maintenance", row)
    if work:
        options["work_mode"] = (
            [_key(value) for value in work.values()]
            if isinstance(work, Mapping)
            else None
        )
        names = (
            cast(Sequence[str], work) if not isinstance(work, Mapping) else tuple(work)
        )
        options["work"] = [
            task_options(name, f"work:{i}") for i, name in enumerate(names)
        ]
    if kind == "loss_over_time":
        # Health policies with phases can change forwarding without a gate or campaign.
        options["health"] = {
            address: health_options(address, f"health:{address}")
            for i, address in enumerate(model.health.addresses)
            if model.health.value("phases", i)
        }
        campaigns = cast(Sequence[str], table.value("campaigns", row) or ())
        options["campaigns"] = []
        for i, at in enumerate(model.campaigns.rows(campaigns)) if campaigns else ():
            body = model.campaigns
            at = int(at)
            section, members = _select(model, body.value("select", at))
            add(f"campaign:{i}", section, members)
            schedule = {
                key: body.value(key, at)
                for key in ("set", "start", "healthy", "done", "hold")
            }
            if healthy := cast("Sequence[str] | None", schedule["healthy"]):
                schedule["healthy"] = [
                    [name, health_options(name, f"campaign:{i}:health:{j}")]
                    for j, name in enumerate(healthy)
                ]
            default = {key: body.value(key, at) for key in ("via", "rollback")}
            schedule["stages"] = []
            stages = cast(Sequence[Mapping], body.value("stages", at))
            for j, stage in enumerate(stages):
                settings: Object = default | dict(stage)
                if (target := settings.pop("select", None)) is not None:
                    _, chosen = _select(model, target)
                    add(
                        f"campaign:{i}:{j}",
                        section,
                        dict.fromkeys(members.keys() & chosen.keys()),
                    )
                via = settings.pop("via")
                settings["work"] = [
                    task_options(name, f"work:{i}:{j}:{k}")
                    for k, name in enumerate(via or ())
                ]
                if (
                    isinstance(back := settings.get("rollback"), Mapping)
                    and "via" in back
                ):
                    settings["rollback"] = {
                        **back,
                        "via": [
                            task_options(name, f"work:rollback:{i}:{j}:{k}")
                            for k, name in enumerate(back["via"])
                        ],
                    }
                cast(list, schedule["stages"]).append(settings)
            options["campaigns"].append(_key(schedule))
        if (random := table.value("random_failures", row)) is not None:
            section, members = _select(model, random)
            add("random", section, members)
        outages = cast(Sequence[Mapping], table.value("outages", row) or ())
        options["outages"] = []
        for i, outage in enumerate(outages):
            name = cast(str, outage["failures"]).removeprefix("/")
            options["outages"].append(
                [
                    _key(
                        {
                            key: value
                            for key, value in outage.items()
                            if key != "failures"
                        }
                    ),
                    [
                        failure_law(
                            item,
                            f"failure:outage:{i}:{j}",
                            follows=any(
                                key in outage
                                for key in ("while", "after", "time_to_repair")
                            ),
                        )
                        for j, item in enumerate(failure_names(name))
                    ],
                ]
            )
    elif kind == "max_flow":
        grouped: Object = {}
        pairs = () if flow_case is None else flow_case.pairs
        for end, groups in (
            ("source", [pair.sources for pair in pairs]),
            ("destination", [pair.destinations for pair in pairs]),
        ):
            members = dict.fromkeys(node for group in groups for node in group)
            add(end, "nodes", members)
            for group in groups:
                for node in group:
                    grouped[f"{end}:{node}"] = {"nodes": sorted(group)}
        expanded_groups.append(grouped)
    else:
        if kind == "placement":
            for key in ("max_loss", "max_loss_ratio", "max_excused", "max_delay"):
                bounds = table.value(key, row)
                if isinstance(bounds, (list, tuple)):
                    options[key] = []
                    for i, bound in enumerate(bounds):
                        if isinstance(bound, Mapping) and "demands" in bound:
                            section, members = _select(
                                model, {"demands": bound["demands"]}
                            )
                            add(f"limit:{key}:{i}", section, members)
                            bound = {
                                field: value
                                for field, value in bound.items()
                                if field != "demands"
                            }
                        options[key].append(_key(bound))
        relation = table.get_relation("demands")
        if relation is not None:
            add(
                "demands",
                "demands",
                _members(model, "demands", relation.targets_at(row)),
            )
    return {"options": options, "selected": selected, "groups": expanded_groups}


def same_definition(left: Object, right: Object, first: Object, second: Object) -> bool:
    """A changed selection on shared equipment changes the question."""
    if left["options"] != right["options"]:
        return False
    before, after = left["selected"], right["selected"]
    if before.keys() != after.keys():
        return False
    for name, old in before.items():
        new = after[name]
        section = old["kind"]
        if section != new["kind"]:
            return False
        a, b = old["members"].keys(), new["members"].keys()
        if a != b and (
            not a & b
            or (a - b).intersection(second[section])
            or (b - a).intersection(first[section])
        ):
            return False
    if left["groups"] != right["groups"]:
        for old, new in zip(left["groups"], right["groups"], strict=True):
            for source in old.keys() & new.keys():
                a, b = old[source], new[source]
                for section in a.keys() | b.keys():
                    before_group = set(a.get(section, ()))
                    after_group = set(b.get(section, ()))
                    if (before_group - after_group).intersection(
                        second.get(section, ())
                    ) or (after_group - before_group).intersection(
                        first.get(section, ())
                    ):
                        return False
    return True


def demand_facts(
    model: Model,
    outcome: Outcome,
    report: Mapping,
    *,
    studies: Container[str | None] | None = None,
) -> Object | None:
    """Keep the groups and loads the question actually offers."""
    from netlab_model import planned_demands

    from ._draws import _mean_steps, _offers, demand_draws, run_demand
    from ._screen_data import Reading

    if outcome.status != "answered" or outcome.type == "max_flow":
        return None
    unit = outcome.rate_unit
    scale = {"b/s": 1, "kb/s": 10**3, "Mb/s": 10**6, "Gb/s": 10**9, "Tb/s": 10**12}
    factor = scale.get(unit or "", 1)
    if outcome.type == "loss_over_time":
        planned = planned_demands(model, outcome.name)
        demands = planned.demands
        nodes = model.nodes.addresses

        def groups(relation, labels, i):
            found = defaultdict(list)
            for at, row in enumerate(relation.targets_at(i)):
                value = None if not labels or labels[i] is None else labels[i][at]
                found[str(value)].append(nodes[int(row)])
            return sorted(sorted(group) for group in found.values())

        ends = [
            [
                groups(demands.source, demands.source_labels, i),
                groups(demands.destination, demands.destination_labels, i),
            ]
            for i in range(len(demands.rows))
        ]
        steps = _mean_steps(planned)
        rates = sorted(
            [
                [
                    ends[i],
                    str(demands.priority.value_at(i)),
                    fraction_text(Fraction(rate) * factor),
                    steps[i] if steps else [],
                ]
                for i, rate in enumerate(planned.rates)
            ],
            key=str,
        )
        timed = next(
            (
                item
                for item in outcome.time_studies
                if studies is None or item.name in studies
            ),
            None,
        )
        draws = (
            None
            if timed is None
            else run_demand(model, outcome.name, timed.runs, timed.seed)
        )
        total = sum(map(Fraction, planned.rates), Fraction())
    else:
        available = outcome.static_studies
        if studies is not None:
            study = next((item for item in available if item.name in studies), None)
        else:
            study = next(
                (
                    item
                    for item in available
                    if item.name == report.get("failure_study")
                ),
                next(iter(available), None),
            )
        cases = () if study is None else study.judged_cases
        case = demand_reference(cases)
        offers = [
            item
            for pool in _offers(outcome, case, authored=True).values()
            for item in pool
        ]
        ends = [item[0] for item in offers]
        rates = sorted(
            [
                [group, priority, fraction_text(Fraction(rate) * factor)]
                for group, priority, rate in offers
            ],
            key=str,
        )
        draws = (
            demand_draws(outcome, cases, authored=True)
            if study is not None and study.iterations
            else None
        )
        total = sum((Fraction(item[2]) for item in offers), Fraction())
    return {
        "ends": _plain(sorted(ends, key=str)),
        "rates": _plain(rates),
        "draws": draws if isinstance(draws, (list, tuple)) else None,
        "total": Reading(total, unit).view(),
    }
