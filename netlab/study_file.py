"""Read one model with optional recipe and study settings."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from itertools import product
from json import dumps
from math import prod
from pathlib import Path
from typing import Any, NamedTuple, Never, cast

from netlab_model import (
    Document,
    Index,
    MissingInput,
    Model,
    Place,
    Refusal,
    Refused,
    State,
    ask,
    bind_sections,
    build_model,
    model_document,
    read_document,
    valid_name,
)
from netlab_topogen import Origins, Step, add

from .inputs import _AccessError, _Fact, _Grant, _Inputs, _located
from .jobs import Coordinate, ModelJob, _plain
from .pipeline import (
    _MAPPING_SOURCE,
    _MISSING,
    InputError,
    _check_recipe,
    _field,
    _map_recipe_files,
    preview,
)
from .results import Issue, StaticSelection, TimeSelection, _issue
from .run_record import _digest, _row_limit, _same_typed
from .study import (
    _NAMED,
    _PART_METRIC,
    _REQUIRED,
    _STUDY,
    StudyReport,
    _check_shared_evidence,
    _coordinate,
    _levels,
    _names,
    _pair_key,
    _probability,
    _Trace,
    _validate,
)

_Path = tuple[str | int | float | Index, ...]
_Axis = list[tuple[Coordinate, dict, _Path]]


def _point(axis: str, value: Coordinate) -> str:
    return f"{axis}={value if isinstance(value, str) else dumps(value)}"


def coordinates_label(coordinates: Mapping[str, Coordinate]) -> str:
    return ", ".join(_point(key, value) for key, value in coordinates.items())


def _place(doc: Document, path: _Path) -> Place:
    # A model may expand a dotted field or put a compound variable at its use.
    while path:
        try:
            return doc.place(*path)
        except KeyError:
            path = path[:-1]
    return doc.place()


def _fail(
    doc: Document, message: str, *paths: _Path, rule: str = "invalid-study"
) -> Never:
    raise Refused((Refusal(rule, message, tuple(_place(doc, p) for p in paths)),))


def _mapping(doc: Document, path: _Path, value: object) -> dict:
    if not isinstance(value, dict):
        _fail(doc, "Expected a mapping", path)
    for name in value:
        if not isinstance(name, str) or not name.strip():
            _fail(doc, "Expected a nonempty name", (*path, name))
    return value


def _variables(doc: Document, path: _Path, value: object) -> dict:
    variables = _mapping(doc, path, value)
    for name in variables:
        if not valid_name(name):
            _fail(doc, f"Invalid variable name {name!r}", (*path, name))
    return variables


def _axes(
    doc: Document, value: object, defaults: dict
) -> tuple[dict[str, _Axis], dict[str, _Path]]:
    axes: dict[str, _Axis] = {}
    owners: dict[str, _Path] = {}
    root = ("study", "vars")
    for name, options in _mapping(doc, root, value).items():
        path = (*root, name)
        if not options or not isinstance(options, (list, dict)):
            _fail(doc, f"Axis {name!r} needs a nonempty list or mapping", path)
        axis: _Axis = []
        assigned: dict[str, _Path] = {}
        if isinstance(options, list):
            if not valid_name(name):
                _fail(doc, f"Invalid variable name {name!r}", path)
            assigned[name] = path
            seen = {}
            for i, item in enumerate(options):
                here = (*path, Index(i))
                try:
                    kind, number = _coordinate(item, name)
                    # Compare numeric values exactly, keeping booleans distinct.
                    key = (int if kind is float else kind, number)
                except ValueError as exc:
                    _fail(doc, str(exc), here)
                if key in seen:
                    _fail(
                        doc,
                        f"Repeated coordinate {_point(name, item)}",
                        seen[key],
                        here,
                    )
                seen[key] = here
                axis.append((item, {name: item}, here))
        else:
            for variant, values in _mapping(doc, path, options).items():
                here = (*path, variant)
                values = _variables(doc, here, values)
                axis.append((variant, values, here))
                for key in values:
                    assigned.setdefault(key, (*here, key))
        for key, source in assigned.items():
            if key in owners:
                _fail(doc, f"Two axes assign ${key}", owners[key], source)
            owners[key] = source
        for variant, values, here in axis:
            for key in assigned:
                if key not in values and key not in defaults:
                    _fail(
                        doc,
                        f"{_point(name, variant)} has no value for ${key}",
                        here,
                        assigned[key],
                    )
        axes[name] = axis
    return axes, owners


def _whole_values(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _whole_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _whole_values(item)
    elif isinstance(value, str) and value.startswith("$") and valid_name(value[1:]):
        yield value[1:]


def _check_reads(
    doc: Document,
    owners: dict[str, _Path],
    root: dict,
    recipe: list,
    steps: Mapping[str, Step],
    patterns: set[str],
) -> None:
    # Every variant binds the same names (possibly through defaults). Model
    # forbids references inside a definition and substitution is one pass,
    # so the read sites are fixed. Model itself identifies address patterns.
    used = patterns.union(_whole_values(root))
    external = False
    for entry in recipe:
        ((name, params),) = entry.items()
        if steps[name] is add:
            external |= "file" in params
            params = {k: v for k, v in params.items() if k != "vars"}
        used.update(_whole_values(params))
    for key, path in owners.items():
        if key not in used:
            hint = ". An add file reads only its own `vars`" if external else ""
            variant = f"{path[2]}={path[3]}: " if len(path) == 5 else ""
            message = f"{variant}Unused study variable ${key}{hint}"
            raise Refused(
                (Refusal("unused-study-variable", message, (doc.place(*path),)),)
            )


def _substitute(doc: Document, path: _Path, value: Any, values: dict) -> Any:
    if isinstance(value, dict):
        return {k: _substitute(doc, (*path, k), v, values) for k, v in value.items()}
    if isinstance(value, list):
        return [
            _substitute(doc, (*path, Index(i)), v, values) for i, v in enumerate(value)
        ]
    if isinstance(value, str) and value.startswith("$"):
        if value.startswith("$$") and valid_name(value.lstrip("$")):
            return value[1:]
        name = value[1:]
        if valid_name(name):
            if name not in values:
                _fail(doc, f"No value for {value}", path)
            return deepcopy(values[name])
    return value


@contextmanager
def _section_places(doc: Document, path: _Path, sources: dict) -> Iterator[None]:
    try:
        yield
    except Refused as exc:

        def located(place: Place) -> Place:
            key = place.key_path
            if len(key) >= 2 and key[0] == "vars" and key[1] in sources:
                return _place(doc, (*sources[key[1]], *key[2:]))
            return _place(doc, (*path, *key))

        raise Refused(
            tuple(
                replace(r, places=tuple(map(located, r.places)) or (doc.place(*path),))
                for r in exc.refusals
            )
        ) from exc


def _expand(
    doc: Document,
    root: dict,
    recipe: list,
    steps: Mapping[str, Step],
    binding: _Inputs,
    values: dict,
    sources: dict,
    limit: int | None,
    owners: dict[str, _Path] | None,
) -> tuple[dict, list, dict[tuple[int, str], str]]:
    with _section_places(doc, (), sources):
        start = bind_sections({**root, "vars": values})
    introduced = set(cast(dict[str, object], start.get("vars", {})))
    available = dict(values)
    entries = []
    for i, entry in enumerate(recipe):
        ((name, params),) = entry.items()
        path = ("recipe", Index(i), name)
        if steps[name] is add:
            # Inline sections reach the model grammar before the step runs.
            with _section_places(doc, path, sources):
                add.check_options(name, params)
        if steps[name] is add and "file" not in params:
            for key, value in _variables(
                doc, (*path, "vars"), params.get("vars", {})
            ).items():
                here = (*path, "vars", key)
                if key in sources:
                    _fail(doc, f"vars.{key} already declared", sources[key], here)
                sources[key] = here
                available[key] = value
            with _section_places(doc, path, sources):
                params = bind_sections({**params, "vars": available})
            # Pattern definitions already in the current model remain in scope.
            needed = {
                k: v
                for k, v in cast(dict, params.pop("vars", {})).items()
                if k not in introduced
            }
            if needed:
                params["vars"] = needed
                introduced.update(needed)
        else:
            params = _substitute(doc, path, params, values)
        for key in steps[name].files:
            if key in params and (not isinstance(params[key], str) or not params[key]):
                from .pipeline import _bad_entry

                raise _bad_entry(
                    i,
                    name,
                    f"parameter {key!r} requires a path",
                    _place(doc, (*path, key)),
                )
        if steps[name] is add and "file" in params and len(params) > 1:
            _fail(doc, "add file cannot be combined with sections", (*path, "file"))
        entries.append({name: params})

    if owners:
        _check_reads(doc, owners, root, recipe, steps, introduced)
    with _section_places(doc, (), sources):
        build_model(start, **_row_limit(limit))

    written_paths: dict[tuple[int, str], str] = {}

    def reference(index: int, key: str, value: str) -> str:
        written_paths[index, key] = value
        target = Path(doc.place().source).parent / value
        try:
            return str(binding.require(target))
        except _AccessError as exc:
            raise Refused(
                (
                    Refusal(
                        "input-access",
                        str(exc),
                        (
                            _place(
                                doc,
                                (
                                    "recipe",
                                    Index(index),
                                    next(iter(recipe[index])),
                                    key,
                                ),
                            ),
                            Place(str(target), 1, 1),
                        ),
                    ),
                )
            ) from exc

    resolved = _map_recipe_files(entries, steps, reference)
    return start, resolved, written_paths


def _settings(
    doc: Document, study: dict, axes: dict[str, _Axis], recipe: list
) -> tuple[dict, dict]:
    settings = dict(study)
    for key in settings:
        if key == "axis" or key not in StudyReport.__annotations__:
            _fail(doc, f"Unknown study field {key!r}", ("study", key))
    points = set()
    if "baseline" in settings:
        path = ("study", "baseline")
        baseline = _mapping(doc, path, settings["baseline"])
        if len(baseline) != 1:
            _fail(doc, "Baseline must name one axis and coordinate", path)
        ((axis, value),) = baseline.items()
        points = {_coordinate(item, axis) for item, _, _ in axes.get(axis, ())}
        if len(points) < 2 or not any(
            type(value) is kind and value == item for kind, item in points
        ):
            _fail(
                doc,
                f"Baseline {_point(axis, value)} requires an existing coordinate and at least one variant",
                (*path, axis),
            )
        settings.update(axis=axis, baseline=value)
    if (
        recipe
        and "baseline" in settings
        and "metrics" in settings
        and "shared_through" not in settings
    ):
        base = _point(settings["axis"], settings["baseline"])
        _fail(
            doc,
            f"Generated pairs with baseline {base} require shared_through. Use shared_through: start to share only the initial model",
            ("study", "baseline"),
        )
    if "shared_through" in settings:
        boundary = settings["shared_through"]
        if recipe and boundary == "start":
            settings["shared_through"] = None
        else:
            if isinstance(boundary, dict) and boundary.keys() == {"step"}:
                boundary = settings["shared_through"] = boundary["step"]
            matches = [
                next(iter(s)) for s in recipe if isinstance(s, dict) and len(s) == 1
            ].count(boundary)
            if matches != 1:
                found = f"{matches} steps" if matches else "no step"
                _fail(
                    doc,
                    f"shared_through names {boundary!r}. The recipe has {found} with that name",
                    ("study", "shared_through"),
                )
    for key, cls in (("outputs", StaticSelection), ("time_outputs", TimeSelection)):
        if settings.get(key) is not None:
            try:
                settings[key] = cls(**_mapping(doc, ("study", key), settings[key]))
            except (TypeError, ValueError) as exc:
                _fail(doc, str(exc), ("study", key))
    formal = [k for k in ("claims", "family", "significance") if k in settings]
    field = "metrics"
    try:
        metrics = _names(settings.get("metrics", ()), field)
        if "metrics" in settings and not metrics:
            raise ValueError("Expected at least one metric")
        for metric in metrics:
            if metric not in _REQUIRED:
                raise ValueError(f"Unknown metric {metric!r}")
        field = "bw_levels"
        _levels(settings.get(field, ()))
        if field in settings and not {"bac", "draw_losses"} & set(metrics):
            raise ValueError("bw_levels requires the bac or draw_losses metric")
        field = "reliable_bw_level"
        if field in settings:
            _probability(settings[field], field)
        for field in (*_STUDY, *_STUDY.values(), *_PART_METRIC):
            if field in settings and (
                not isinstance(settings[field], str) or not settings[field].strip()
            ):
                raise ValueError(f"Expected a name for {field}")
        for field, metric in _PART_METRIC.items():
            if field in settings and metric not in metrics:
                raise ValueError(f"{field} requires the {metric} metric")
        if not metrics:
            if formal:
                _fail(
                    doc,
                    "Claims and significance require selected metrics",
                    ("study", formal[0]),
                )
            return settings, {
                k: settings[k] for k in ("outputs", "time_outputs") if k in settings
            }
        try:
            selected, _ = _validate(cast(StudyReport, settings), automatic=True)
        except ValueError as exc:
            related = formal or (
                ["shared_through"]
                if "shared_through" in settings and "baseline" not in settings
                else ["metrics"]
            )
            message = str(exc)
            if "baseline" in settings:
                base = _point(settings["axis"], settings["baseline"])
                message = f"Baseline {base}: {message}"
            _fail(doc, message, *(("study", key) for key in related))
        for name, claim in settings.get("claims", {}).items():
            if _coordinate(claim["variant"], name) not in points:
                _fail(
                    doc,
                    f"Unplanned {_point(settings['axis'], claim['variant'])} in {name!r}",
                    ("study", "claims", name, "variant"),
                )
        return settings, dict(selected)
    except Refused:
        raise
    except ValueError as exc:
        _fail(doc, str(exc), ("study", field))


@dataclass(frozen=True)
class StudyFile:
    """One captured input, its study settings and the jobs in coordinate order."""

    document: Document
    sha256: str
    steps: Mapping[str, Step]
    settings: dict[str, Any]
    _rows: Callable[[], Iterator[ModelJob]]
    _inputs: _Grant | None
    _input_max_bytes: int | None
    _source: bytes
    _recipe_partial: bool = False
    _study: dict[str, Any] | None = dataclass_field(
        default=None, repr=False, compare=False
    )

    @property
    def jobs(self) -> Iterator[ModelJob]:
        """Expand rows on demand, without allocating the Cartesian product."""
        return self._rows()

    def preview(self, job: ModelJob) -> Model:
        """Preview a row with this file's grants and translate declaration places."""
        try:
            return preview(
                job,
                steps=self.steps,
                inputs=self._inputs,
                input_max_bytes=self._input_max_bytes,
                source=self._source if isinstance(job.model, Path) else None,
                _locate_coordinates=False,
            )
        except InputError as error:
            _locate(self.document, job, error.issues)
            raise InputError(error.issues) from error

    def report_for(self, model: Model) -> StudyReport | None:
        """Resolve omitted question and failure names on a finished model."""
        return _resolve_report(self.document, self.settings, model)


def _single(items: list) -> list[bool]:
    """Tell of each item whether no other one equals it."""
    # Equal items have the same characters in their text, whatever the order of keys.
    groups: dict[str, list] = {}
    alike = [groups.setdefault("".join(sorted(repr(item))), []) for item in items]
    for item, group in zip(items, alike, strict=True):
        group.append(item)
    return [
        sum(_same_typed(item, one) for one in group) == 1
        for item, group in zip(items, alike, strict=True)
    ]


def _kept(value: object, final: object, path: _Path = ()) -> Iterator[_Path]:
    """List the paths of a value that are unchanged in another document."""
    same = value is final or _same_typed(value, final)
    if same:
        yield path
        final = value
    if isinstance(value, dict) and isinstance(final, dict):
        for key in value.keys() & final.keys():
            yield from _kept(value[key], final[key], (*path, key))
    elif isinstance(value, list) and isinstance(final, list):
        # Entries have no names, so of two equal ones nobody knows which has gone.
        appended = _same_typed(value, final[: len(value)])
        single = [True] * len(value) if appended else _single(value)
        for index, (item, other) in enumerate(zip(value, final, strict=False)):
            if single[index] and _same_typed(item, other):
                yield from _kept(item, item, (*path, Index(index)))


def _records(document: Mapping) -> Iterator[tuple[_Path, object]]:
    """List the named records and the rules of a model with their paths."""
    for section, table in document.items():
        if section == "network":
            for kind, records in table.items():
                for name, record in records.items():
                    yield (section, kind, name), record
        elif section == "rules":
            for index, rule in enumerate(table):
                yield (section, Index(index)), rule
        elif isinstance(table, dict):
            for name, record in table.items():
                yield (section, name), record


class _Origin(NamedTuple):
    """Where a record of the model comes from.

    `source` is the file or the step that declared it, or None for the start. `path` is
    the record in that file or in the recipe, or None if a step made it. `kept` has the
    paths in the record that no later step has changed, or None if that is all of them.
    """

    source: Place | Document | None
    path: _Path | None
    kept: frozenset[_Path] | None = None


class _StudyOrigins(Origins):
    """Recover the declarations of added records, in errors and in the final model.

    What a step changes or removes has no known place from then on, also if a later
    step writes the same value again. A recipe given as Python steps has no document.
    Only records that its steps add from a file have a line then.
    """

    def __init__(self, start: Model, doc: Document | None):
        super().__init__(start)
        self.doc = doc
        # The model after the last step, and the origin of each record in it.
        self.current: Mapping | None = None
        self.known: dict[tuple, _Origin] = {}

    def copy(self) -> _StudyOrigins:
        other = cast(_StudyOrigins, super().copy())
        other.known = self.known.copy()
        return other

    def remember(
        self, before: Mapping, after: Mapping, step: Place, file: object
    ) -> None:
        super().remember(before, after, step, file)
        earlier = dict(_records(before))
        if self.current is None:
            self.known = {path: _Origin(None, path) for path in earlier}
        self.current = after
        rules, later = before.get("rules", []), after.get("rules", [])
        appended = _same_typed(rules, later[: len(rules)])
        steady = {path for path in _kept(rules, later) if len(path) == 1}
        added = step.key_path[-1] == "add"
        known = {}
        for path, record in _records(after):
            origin, was = self.known.get(path), earlier.get(path, _MISSING)
            here = path
            if isinstance(path[1], Index):
                if path[1:] in steady:
                    if origin is not None:
                        known[path] = origin
                    continue
                if not appended:
                    continue
                here = ("rules", Index(path[1].position - len(rules)))
                was = _MISSING
            if was is _MISSING:
                if not added:
                    known[path] = _Origin(step, None)
                elif isinstance(file, Document):
                    known[path] = _Origin(file, here)
                else:
                    known[path] = _Origin(step, (*step.key_path, *here))
            elif origin is not None:
                if not _same_typed(was, record):
                    kept = frozenset(_kept(was, record))
                    if origin.kept is not None:
                        kept &= origin.kept
                    origin = _Origin(origin.source, origin.path, kept)
                known[path] = origin
        self.known = known

    def declared(self, model: Model) -> Iterator[tuple[_Path, Place]]:
        """Pair paths of the final model with the declarations that added them.

        A value that a later step changed has no declaration.
        """
        if all(one.source is None or one.path is None for one in self.known.values()):
            return
        final = dict(_records(model_document(model)))
        for key, (source, path, kept) in self.known.items():
            if source is None or path is None:
                continue
            doc = source if isinstance(source, Document) else self.doc
            if doc is None:
                continue
            for rest in _kept(final[key], final[key]) if kept is None else kept:
                yield (*key, *rest), _place(doc, (*path, *rest))

    def _original(self, path: _Path, current: Place, rules: int) -> Place | None:
        """Where a refused model has a path from, or None if that is unknown.

        `current` is the place that the recipe knows: the step that was refused, or
        the earlier step that wrote the value.
        """
        doc = self.doc
        assert doc is not None
        n = 3 if path[0] == "network" else 2
        record, rest = path[:n], path[n:]
        if self.current is None:
            origin = _Origin(None, record)
        elif isinstance(record[1], Index) and record[1].position < rules:
            origin = self.known.get(record)
        elif (origin := self.known.get(record)) is None:
            return current
        if origin is None:
            return None
        if (
            rest
            and origin.kept is not None
            and rest not in origin.kept
            and _field(self.current, path) is not _MISSING
        ):
            return current
        if isinstance(origin.source, Document):
            assert origin.path is not None
            return origin.source.place(*origin.path)
        if origin.source is None:
            try:
                return doc.place(*path)
            except KeyError:
                return current
        if origin.path is None:
            return _place(doc, origin.source.key_path)
        return _place(doc, (*origin.path, *rest))

    def locate(
        self, error: Refused, step: Place, file: object, skip_rules: int
    ) -> Refused:
        located = super().locate(error, step, file, skip_rules)
        if self.doc is None:
            return located
        issues = []
        for raw, issue in zip(error.refusals, located.refusals, strict=True):
            places = tuple(
                place
                for a, b in zip(raw.places, issue.places, strict=True)
                if (
                    place := self._original(a.key_path, b, skip_rules)
                    if a.source == _MAPPING_SOURCE and len(a.key_path) >= 2
                    else b
                )
            )
            message = issue.message
            if isinstance(file, Document) and issue.rule == "unbound-variable":
                message += ". An add file reads only its own `vars`"
            issues.append(replace(issue, places=places, message=message))
        return Refused(tuple(issues))


def _locate(doc: Document, job: ModelJob, issues, *, coordinates: bool = True) -> None:
    label = (
        coordinates_label(job.coordinates) if coordinates and job.coordinates else ""
    )
    for issue in issues:
        if label:
            issue["message"] = f"{label}: {issue.get('message') or issue['rule']}"
        for place in issue.get("places", ()):
            if place["source"] in (
                "<recipe>",
                _MAPPING_SOURCE,
                f"<job:{job.row}>",
            ):
                path = tuple(
                    Index(k["position"]) if isinstance(k, dict) else k
                    for k in place["key_path"]
                )
                if place["source"] == _MAPPING_SOURCE:
                    try:
                        original = doc.place(*path)
                    except KeyError:
                        # A step can write a field that the source does not have.
                        # Without steps the record itself lacks it.
                        if job.recipe:
                            continue
                        original = replace(_place(doc, path), key_path=path)
                else:
                    original = _place(doc, path)
                place.update(_plain(original))


def _expansion(start: object, recipe: object) -> str:
    return _digest(
        dumps([start, recipe], allow_nan=False, separators=(",", ":")).encode()
    )


class _FilePairs:
    """Check each pair on its second build, in either completion order."""

    def __init__(self, settings: Mapping):
        self.axis = settings["axis"]
        self.baseline = _coordinate(settings["baseline"], self.axis)
        self.boundary = settings["shared_through"]
        self.bases: dict[tuple, str] = {}
        self.waiting: dict[tuple, list[str]] = {}
        self.traces: dict[str, _Trace] = {}

    def check(self, job: ModelJob, trace: _Trace) -> None:
        point, group = _pair_key(job.coordinates, self.axis)
        self.traces[job.row] = trace
        if point == self.baseline:
            base = self.bases[group] = job.row
            variants = self.waiting.pop(group, [])
        elif group in self.bases:
            base = self.bases[group]
            variants = [job.row]
        else:
            # A row that was put back into the queue is built once more.
            if job.row not in (names := self.waiting.setdefault(group, [])):
                names.append(job.row)
            return
        try:
            _check_shared_evidence(
                self.traces, ((base, name) for name in variants), self.boundary
            )
        except ValueError as exc:
            _fail(_study_document(job), str(exc), ("study", "shared_through"))
        for name in variants:
            del self.traces[name]


def _study_document(job: ModelJob) -> Document:
    if job._document is not None:
        return job._document
    assert job._inputs is not None and job._study is not None
    path = Path(job._study["path"])
    return read_document(job._inputs.read(path), name=str(path))


def record_loads(job: ModelJob) -> ModelJob:
    """Have a row record its delivery and the loads of all links over time.

    The report of a study states what its rows record, so its settings change too.
    """
    from .results import TimeSelection, _normalize_time_outputs, _time_settings

    stated = _normalize_time_outputs(job.time_outputs)
    outputs = TimeSelection(
        delivery=True,
        tables_at=stated.tables_at if stated else (),
        loads=True,
        recovery=stated.recovery if stated else False,
        fullest=stated.fullest if stated else False,
    )
    study = job._study
    if study is not None and "metrics" in study["settings"]:
        settings = {**study["settings"], "time_outputs": _time_settings(outputs)}
        study = {**study, "settings": settings}
    return replace(job, time_outputs=outputs, _study=study)


def _model_report(job: ModelJob, model: Model) -> dict | None:
    if job._study is None:
        return None
    if "metrics" not in job._study["settings"]:
        # No metric reads a question, so there is no name to complete.
        return deepcopy(job._study["settings"])
    from .plan import _read_report, _report_record

    doc = _study_document(job)
    report = _resolve_report(doc, _read_report(job._study["settings"]), model)
    assert report is not None
    return _report_record(report)


def _checks_inferred_report(settings: Mapping) -> bool:
    if "metrics" not in settings:
        return False
    required = {key for metric in settings["metrics"] for key in _REQUIRED[metric]}
    return any(
        (kind in required or kind in settings or field in settings)
        and (kind not in settings or field not in settings)
        for kind, field in _STUDY.items()
    )


def _check_report_selection(
    selected: Mapping[str, object],
    reference: Mapping[str, object],
    row: str,
    coordinates: Mapping,
    document: Callable[[], Document],
) -> None:
    if _same_typed(selected, reference):
        return
    message = f"Row {row!r} selects different questions or failure studies. "
    message += "Use the same question names in every variant. To vary a failure study, "
    message += "keep one failure study name and vary its contents with vars."
    doc = document()
    _, _, axes, _ = _study_axes(doc, cast(dict, doc.data()))
    paths = tuple(
        path
        for name, options in axes.items()
        for coordinate, _, path in options
        if name in coordinates and _same_typed(coordinate, coordinates[name])
    )
    _fail(
        doc, message, *(paths or (("study", "metrics"),)), rule="study-report-selection"
    )


def compare_report_selections(
    selected: Mapping[str, object],
    reference: Mapping[str, object],
    *,
    row: str,
    coordinates: Mapping[str, Coordinate],
    source: bytes,
    source_name: str,
) -> Issue | None:
    """Return the issue for differing resolved reports from two rows of one study.

    For a mismatch, use the study source and the selected row's coordinates to
    locate the issue. Matching selections return ``None`` without reading the source.
    """
    try:
        _check_report_selection(
            selected,
            reference,
            row,
            coordinates,
            lambda: read_document(source, name=source_name),
        )
    except Refused as error:
        return _issue(error.refusals[0])
    return None


def _question_candidates(model: Model, kind: str) -> dict[str, list[str]]:
    questions = model.questions
    failures = model.question_studies
    types = questions.column("type")
    return {
        name: []
        if failures is None
        else [model.failures.addresses[int(j)] for j in failures.targets_at(i)]
        for i, name in enumerate(questions.addresses)
        if types.state[i] == State.STATED and types.value_at(i) == kind
    }


def _resolve_report(
    doc: Document,
    settings: Mapping,
    model: Model,
    *,
    questions: dict[str, dict[str, list[str]]] | None = None,
) -> StudyReport | None:
    if "metrics" not in settings:
        return None
    report = dict(settings)
    required = {key for m in report.get("metrics", ()) for key in _REQUIRED[m]}
    for kind, field in _STUDY.items():
        if kind not in required and kind not in report and field not in report:
            continue
        found = (
            _question_candidates(model, kind) if questions is None else questions[kind]
        )
        if kind in report:
            name = report[kind].removeprefix("/")
            choices = found.get(name)
            if choices is None or field in required and not choices:
                _fail(
                    doc,
                    f"Unknown {kind} question {name!r} for these metrics",
                    ("study", kind),
                )
            candidates = {name: choices}
        else:
            candidates = {
                name: choices
                for name, choices in found.items()
                if choices or field not in required
            }
        if field in report:
            candidates = {n: v for n, v in candidates.items() if report[field] in v}
            if not candidates:
                _fail(
                    doc,
                    f"No matching {kind} question selects {field}={report[field]}",
                    ("study", field),
                )
        if len(candidates) != 1:
            message = f"Select one {kind} question from {list(candidates)}"
            if candidates:
                message += f" in study: {{{kind}: ...}}"
            _fail(doc, message, ("study", kind))
        ((question, choices),) = candidates.items()
        report.setdefault(kind, question)
        if field not in report and choices:
            if len(choices) != 1:
                _fail(
                    doc,
                    f"Select {field} from {choices}",
                    ("study", field),
                )
            report[field] = choices[0]
    _check_parts(doc, report, model)
    return cast(StudyReport, report)


def _metric_choices(doc: Document, model: Model, report: Mapping) -> dict:
    """Offer the same question and failure bindings that a study accepts."""
    from netlab_model import installed_equipment, model_cost

    from .study import _metric_question

    questions = model.questions
    iterations = questions.get_column("iterations")
    sampled = {
        name
        for i, name in enumerate(questions.addresses)
        if iterations is not None
        and iterations.state[i] == State.STATED
        and cast(int, iterations.value_at(i)) > 0
    }
    candidates = {kind: _question_candidates(model, kind) for kind in _STUDY}
    priced = False
    if sampled and candidates["placement"] and any(installed_equipment(model)):
        try:
            model_cost(model)
        except (Refused, ValueError):
            pass
        else:
            priced = True
    result = {}
    for metric in _REQUIRED:
        kind = _metric_question(metric)
        field = _STUDY[kind]
        choices = []
        defaults = []
        for name, failures in candidates[kind].items():
            # A row can infer its sole failure study. The resolved selection
            # must be the same in every row of the study.
            for failure in [*failures, None]:
                settings = {"metrics": [metric], kind: name}
                if failure is not None:
                    settings[field] = failure
                settings.update(
                    (key, value)
                    for key, value in report.items()
                    if _PART_METRIC.get(key) == metric
                )
                try:
                    _resolve_report(doc, settings, model, questions=candidates)
                except Refused:
                    continue
                choice = (name, failure)
                choices.append(choice)
                if metric in {"alpha_star", "time_metrics"} or (
                    name in sampled
                    and failures
                    and (
                        metric in {"bac", "draw_losses"}
                        or metric == "cost_power"
                        and priced
                    )
                ):
                    defaults.append(choice)
        result[metric] = {
            "question": kind,
            "failure": field,
            "choices": choices,
            "defaults": defaults,
        }
    return result


def _check_parts(doc: Document, report: Mapping, model: Model) -> None:
    """Refuse a metric of one part of a question that has several and names none."""
    chosen = [metric for metric in report["metrics"] if metric in _NAMED]
    if not chosen:
        return
    question = report["loss_over_time"].removeprefix("/")
    try:
        time = ask(model, question).time
    except (Refused, MissingInput):
        return  # The run reports why the question itself has no answer.
    assert time is not None
    if "finish_by" in chosen and time.finish_by is None:
        _fail(
            doc,
            f"Question {question!r} has no finish_by to measure against",
            ("study", "metrics"),
        )
    parts = {
        "campaign": [item.name for item in time.campaigns],
        "campaign_field": [item.name for item in time.fields],
        "maintenance_plan": [item.name for item in time.maintenance if item.tasks],
        "health_policy": [item.name for item in time.health],
    }
    for metric in chosen:
        for key in _NAMED[metric][2]:
            names = list(dict.fromkeys(parts[key]))
            if key not in report and len(names) > 1:
                _fail(
                    doc,
                    f"Metric {metric} reads one {key.replace('_', ' ')}, and question "
                    f"{question!r} has {', '.join(names)}. Name one in study, for "
                    f"example {key}: {names[0]}",
                    ("study", "metrics"),
                )


def recipe_input_names(source: bytes, *, name: str = "recipe.yaml") -> tuple[str, ...]:
    """Return file arguments named by built-in recipe steps, including study variants.

    The names are as written after variable substitution. This call does not read
    the files or validate the recipe. A model without a recipe has no such inputs.
    """
    from .pipeline import builtin_steps

    try:
        doc = read_document(source, name=name)
        root = doc.data()
        if not isinstance(root, dict):
            return ()
        recipe = root.get("recipe")
        if not isinstance(recipe, list):
            return ()
        defaults = _variables(doc, ("vars",), root.get("vars", {}))
        study = _mapping(doc, ("study",), root.get("study", {}))
        axes, owners = _axes(doc, study.get("vars", {}), defaults)
    except Refused:
        return ()
    values: dict[str, list[object]] = {
        key: [one] for key, one in defaults.items() if key not in owners
    }
    for axis in axes.values():
        keys = set().union(*(assigned.keys() for _, assigned, _ in axis))
        for key in keys:
            values[key] = [
                assigned.get(key, defaults.get(key)) for _, assigned, _ in axis
            ]
    names: dict[str, None] = {}

    def record(_index: int, _field: str, argument: str | Path) -> str | Path:
        if isinstance(argument, str):
            if argument.startswith("$$") and valid_name(argument.lstrip("$")):
                candidates = [argument[1:]]
            elif argument.startswith("$") and valid_name(argument[1:]):
                candidates = values.get(argument[1:], [])
            else:
                candidates = [argument]
            for candidate in candidates:
                if isinstance(candidate, str):
                    names.setdefault(candidate, None)
        return argument

    _map_recipe_files(recipe, builtin_steps(), record)
    return tuple(names)


def _study_axes(
    doc: Document, root: dict
) -> tuple[dict, dict, dict[str, _Axis], dict[str, _Path]]:
    study = dict(_mapping(doc, ("study",), root.get("study", {})))
    defaults = _variables(doc, ("vars",), root.get("vars", {}))
    axes, owners = _axes(doc, study.pop("vars", {}), defaults)
    return study, defaults, axes, owners


def _study_variants(
    name: str, axes: dict[str, _Axis]
) -> Iterator[tuple[int, str, dict[str, Coordinate], tuple]]:
    for number, choices in enumerate(product(*axes.values()), 1):
        coordinates = {
            axis: choice[0] for axis, choice in zip(axes, choices, strict=True)
        }
        yield number, f"{name}-{number}" if axes else name, coordinates, choices


def read_study_file(
    path: Path,
    *,
    output_dir: Path,
    steps: Mapping[str, Step] | None = None,
    inputs: _Grant | None = None,
    input_max_bytes: int | None = None,
    max_rows: int | None = None,
    source: bytes | None = None,
    _binding: _Inputs | None = None,
    _facts: list[_Fact] | None = None,
    _recipe_upto: int | None = None,
    _without_report: bool = False,
) -> StudyFile:
    """Capture a study and prepare its rows. Pass the same grants to the executor."""
    from .pipeline import builtin_steps

    binding = _binding or _Inputs.from_paths(inputs, max_bytes=input_max_bytes)
    try:
        data = binding.read(path) if source is None else binding.overlay(path, source)
    except _AccessError as exc:
        raise _located(path, "input-access", str(exc)) from exc
    doc = read_document(data, name=str(path))
    root = cast(dict, doc.data())
    definitions = builtin_steps() if steps is None else dict(steps)
    plain = "recipe" not in root and "study" not in root
    if _facts is not None and isinstance(root.get("recipe"), list):
        # Even a malformed step can name a protected input. Capture the literal
        # paths for refusal preflight. Variables are checked after expansion.
        def declare(index: int, key: str, arg: str) -> str:
            if not arg.startswith("$") and (
                _recipe_upto is None or index < _recipe_upto
            ):
                target = binding.require(path.parent / arg)
                _facts.append(
                    {
                        "kind": "step",
                        "step": index,
                        "parameter": key,
                        "path": str(target),
                        "written_path": arg,
                    }
                )
            return arg

        _map_recipe_files(root["recipe"], definitions, declare)
    if "model" in root:
        _fail(doc, "Unknown model section 'model'", ("model",))
    if "recipe" in root and (
        not isinstance(root["recipe"], list) or not root["recipe"]
    ):
        raise Refused(
            (
                Refusal(
                    "invalid-recipe",
                    "Expected a nonempty recipe list",
                    (doc.place("recipe"),),
                ),
            )
        )
    full_recipe = root.pop("recipe", [])
    if _recipe_upto is not None and _recipe_upto > len(full_recipe):
        raise ValueError(
            f"Step {_recipe_upto} is beyond this {len(full_recipe)}-step recipe"
        )
    partial = _recipe_upto is not None and _recipe_upto < len(full_recipe)
    recipe = full_recipe[:_recipe_upto]
    _check_recipe(doc, path.stem, recipe, definitions)
    if plain:
        study, defaults, axes, owners = {}, {}, {}, {}
    else:
        study, defaults, axes, owners = _study_axes(doc, root)
        root.pop("study", None)
        root.pop("vars", None)
    settings, options = _settings(
        doc, {} if _without_report else study, axes, full_recipe
    )

    from .plan import _report_record

    source_settings = _report_record(cast(StudyReport, settings))
    sha = _digest(data)
    definition = {
        "rows": prod(map(len, axes.values())),
        "axes": [
            [
                name,
                _expansion(
                    [(value, assignments) for value, assignments, _ in axis], []
                ),
            ]
            for name, axis in axes.items()
        ],
        "vars": {name: _expansion(value, []) for name, value in defaults.items()},
    }
    study_record = (
        None
        if plain
        else {"sha256": sha, "settings": source_settings, "definition": definition}
    )

    def rows() -> Iterator[ModelJob]:
        for number, row, coordinates, choices in _study_variants(path.stem, axes):
            sources: dict[str, _Path] = {key: ("vars", key) for key in defaults}
            values = dict(defaults)
            for _, assigned, here in choices:
                values.update(assigned)
                for key in assigned:
                    sources[key] = here if isinstance(here[-1], Index) else (*here, key)
            try:
                if plain:
                    start, entries, written_paths = path, [], {}
                else:
                    start, entries, written_paths = _expand(
                        doc,
                        root,
                        recipe,
                        definitions,
                        binding,
                        values,
                        sources,
                        max_rows,
                        owners if number == 1 and not partial else None,
                    )
            except Refused as exc:
                if not coordinates or any(
                    r.rule == "unused-study-variable" for r in exc.refusals
                ):
                    raise
                label = coordinates_label(coordinates)
                raise Refused(
                    tuple(
                        replace(r, message=f"{label}: {r.message}")
                        for r in exc.refusals
                    )
                ) from exc
            yield ModelJob(
                row,
                start,
                output_dir / f"{row}.run.json",
                coordinates=coordinates,
                recipe=tuple(entries),
                max_rows=max_rows,
                _document=None if plain else doc,
                _study_text=None if plain else data,
                _written_step_paths=written_paths,
                _study=None
                if study_record is None
                else {
                    **study_record,
                    "path": str(path),
                    "settings": deepcopy(source_settings),
                    "coordinates": dict(coordinates),
                    "expansion": _expansion(start, entries),
                },
                **deepcopy(options),
            )

    return StudyFile(
        doc,
        sha,
        definitions,
        settings,
        rows,
        inputs,
        input_max_bytes,
        data,
        partial,
        _study=study_record,
    )
