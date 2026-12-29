"""The Study screen: distributions, shares past a limit and links to the rows."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from hashlib import sha256
from operator import eq, ge, gt, le, lt, ne
from typing import Any, NoReturn

from ._losses import Participation
from ._screen_data import (
    DISPLAY,
    METRICS,
    CaseRef,
    Object,
    Observation,
    Reading,
    ScreenRow,
    Unit,
    _reading_reason,
    runs_view,
    shared_source,
    source_view,
    summarize,
    time_part,
    unpack_summary,
    valid_inputs,
)
from ._screen_groups import (
    caption,
    cause_address,
    cause_label,
    combination_groups,
    combinations,
    failure_kind_labels,
    failure_populations,
    inline_rule,
    member_label,
    object_key,
    population_stats,
    size_note,
)
from .metrics.distributions import (
    common_points,
    curve_edge,
    middle_value,
    reached_level,
    weighted_median,
)
from .results import Quantity, Run

OPERATORS = {"eq": eq, "ne": ne, "lt": lt, "le": le, "gt": gt, "ge": ge}
OPPOSITE = {"eq": "ne", "ne": "eq", "lt": "ge", "le": "gt", "gt": "le", "ge": "lt"}
_HIGHER_IS_BETTER = frozenset({"delivery", "scale"})


def _compare_reading(
    value: Fraction, op: str, limit: Fraction, *, lower_bound: bool
) -> bool | None:
    result = OPERATORS[op](value, limit)
    if not lower_bound:
        return result
    if op in ("eq", "ne"):
        return op == "ne" if value > limit else None
    if result == (op in ("gt", "ge")):
        return result
    return None


def _loss_reading(row: Observation) -> tuple[Reading | None, bool]:
    """The timed loss useful for a threshold, and whether it is only a minimum."""
    if not row.ref.timed:
        return row.readings.get("loss"), False
    part, reason = time_part(row, "loss")
    if isinstance(part.value, Quantity):
        return Reading(part.value.amount, part.value.unit), part.gap is not None
    if part.value is not None:
        return Reading(Fraction(part.value)), part.gap is not None
    return Reading(None, reason=reason), False


def _no_traffic(row: Observation) -> bool:
    # Completed timed observations can store a numerical zero with this reason.
    return row.ref.timed and (
        (reading := row.readings.get("loss_share")) is not None
        and reading.reason == "no-offered-traffic"
    )


def _key(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _coordinate_selection(selection: Mapping[str, Any]) -> dict[str, tuple[type, Any]]:
    """The exact, typed value that the screen selects for each secondary axis."""
    values = selection.get("coordinate_values")
    if not values:
        return {}
    from .views import decode_coordinates

    return {
        name: (type(value), value) for name, value in decode_coordinates(values).items()
    }


def _in_coordinates(
    row: Mapping[str, Any], selection: Mapping[str, tuple[type, Any]]
) -> bool:
    return all(
        name in row and (type(row[name]), row[name]) == value
        for name, value in selection.items()
    )


def _quantity(value: Fraction | int, unit: Unit = None) -> Object:
    from netlab_model import read_fraction

    return Reading(read_fraction(value), unit).view()


def screen_snapshot(
    expected: Sequence[str], revisions: Sequence[str], report: Mapping[str, Any]
) -> str:
    """Name a state of the study by its planned rows, ready records and settings."""
    from .jobs import _plain

    return sha256(
        _key([list(expected), list(revisions), _plain(report)]).encode()
    ).hexdigest()


def check_snapshot(requested: str | None, current: str) -> None:
    """Refuse a request made for another snapshot of the study."""
    if requested is not None and requested != current:
        raise ScreenConflict("Study records changed; open the current snapshot again")


def screen_report(
    report: Mapping[str, Any],
    *,
    title: str | None = None,
    coordinates: Mapping[str, Mapping[str, Any]] | None = None,
) -> Object:
    """Select the study settings used by the screens and attach plan labels."""
    settings = {
        key: report[key]
        for key in (
            "metrics",
            "axis",
            "baseline",
            "placement",
            "failure_study",
            "bw_levels",
            "max_scale",
            "max_scale_study",
            "reliable_bw_level",
            "loss_over_time",
            "time_study",
            "campaign",
            "campaign_field",
            "maintenance_plan",
            "health_policy",
            "claims",
            "family",
            "significance",
        )
        if key in report
    }
    if title is not None:
        settings["title"] = title
    if coordinates is not None:
        settings["coordinates"] = coordinates
    return settings


def screen_title(
    report: Mapping[str, Any], question: str | None, rows: Sequence[str]
) -> str:
    return report.get("title") or (rows[0] if len(rows) == 1 else question or "Study")


def screen_variant(row: str, coordinates: Mapping[str, Any], axis: str | None) -> Any:
    if axis is not None:
        return coordinates[axis] if axis in coordinates else ["row", row]
    return {key: value for key, value in coordinates.items() if key != "seed"} or row


def variant_label(variant: Any) -> str:
    if isinstance(variant, list) and len(variant) == 2 and variant[0] == "row":
        return variant[1]
    if isinstance(variant, dict):
        return " · ".join(f"{key} {value}" for key, value in variant.items())
    return str(variant)


def _spelled(value: Any) -> str:
    """A variant with its types, for a name that another variant has as well."""
    if isinstance(value, dict):
        return " · ".join(
            f"{key if key.isidentifier() else json.dumps(key, ensure_ascii=False)} "
            f"{json.dumps(item, ensure_ascii=False)}"
            for key, item in value.items()
        )
    kinds = {str: "text", bool: "true or false", type(None): "null", list: "row"}
    return f"{variant_label(value)} ({kinds.get(type(value), 'number')})"


def only_variant(selection: Mapping[str, Any], variant: Any) -> Object:
    """A selection of one variant. Its key keeps the type that JSON loses in a browser."""
    return {**selection, "variants": [], "variant_keys": [_key(variant)]}


def variant_names(variants: Iterable[Any]) -> dict[str, str]:
    """Name every variant by its key. Names that coincide show their types.

    A name with its type can coincide with another variant as well, so the names are
    compared again until each is the name of one variant.
    """
    found = {_key(variant): variant for variant in variants}
    names = {key: variant_label(variant) for key, variant in found.items()}
    while True:
        counts = Counter(names.values())
        typed = {
            key: _spelled(found[key]) for key, name in names.items() if counts[name] > 1
        }
        if typed.items() <= names.items():
            return names
        names |= typed


def differing_coordinates(points: Iterable[Mapping[str, Any]]) -> list[str]:
    """The coordinates that do not have one value at all points."""
    points = list(points)
    return [
        name
        for name in dict.fromkeys(name for point in points for name in point)
        if len({_key(p[name]) if name in p else None for p in points}) > 1
    ]


def points_word(points: Iterable[Mapping[str, Any]]) -> str:
    """What the points of a variant are called when a number takes them together."""
    return "points" if set(differing_coordinates(points)) - {"seed"} else "seeds"


def point_labels(points: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Name the point of each row by the coordinates that differ among the points."""
    kept = differing_coordinates(points.values())
    differing = {
        row: {name: point.get(name, "–") for name in kept}
        for row, point in points.items()
    }
    names = variant_names(differing.values())
    return {row: names[_key(point)] for row, point in differing.items()}


class ScreenConflict(ValueError):
    """The request was made for records that the study no longer has."""


class ScreenReading(ValueError):
    """Rows that are still being read could supply the requested data."""

    def __init__(self) -> None:
        super().__init__("The published records are still being read.")


def page_start(cursor: object, tag: str, message: str) -> int:
    if cursor is None:
        return 0
    mark, _, number = cursor.partition(":") if isinstance(cursor, str) else ("", "", "")
    if (
        mark != tag
        or not number.isascii()
        or not number.isdecimal()
        or len(number) > 12
    ):
        raise ScreenConflict(message)
    return int(number)


class ScreenRecordConflict(ValueError):
    """The selected records cannot stand together in one study."""


def _record_label(record: Mapping[str, Any]) -> str:
    label = repr(record["row"])
    if path := record.get("publication"):
        label += f" ({path})"
    if revision := record.get("revision"):
        label += f" revision {revision[:12]}"
    if source := record.get("source"):
        if source.get("kind") == "study":
            label += f" from {source['path']!r} ({source['sha256']})"
    return label


def _require_study_receipts(
    first: Mapping[str, Any], other: Mapping[str, Any], reason: str
) -> NoReturn:
    raise ScreenRecordConflict(
        f"Records {_record_label(first)} and {_record_label(other)} {reason}. "
        "Use --plan or open a plan in the workspace with all publication receipts."
    )


def _check_declared_sources(
    records: Sequence[Mapping[str, Any]], receipts: Mapping[str, str | None] | None
) -> None:
    if len(records) < 2:
        return
    first = next((row for row in records if row["identity"]["kind"] == "study"), None)
    if first is None or (
        receipts
        and all(
            row["revision"] is not None and receipts.get(row["row"]) == row["revision"]
            for row in records
        )
    ):
        return
    paths: dict[tuple, tuple[str, Mapping[str, Any]]] = {}
    written_paths: dict[tuple, tuple[str, Mapping[str, Any]]] = {}
    for row in records:
        if row["identity"]["kind"] != "study":
            _require_study_receipts(
                first,
                row,
                "cannot be combined because only one belongs to a declared study",
            )
        source = row["source"]
        if source is None or first["source"] is None:
            _require_study_receipts(first, row, "lack the source of a declared study")
        if first["source"]["sha256"] != source["sha256"]:
            _require_study_receipts(
                first,
                row,
                "come from different versions or sources of a declared study",
            )
        for fact in row["identity"]["inputs"]:
            path, digest = fact["path"], fact["sha256"]
            slot = (
                fact["kind"],
                fact.get("step"),
                fact.get("parameter"),
                fact.get("input"),
            )
            previous_sha, previous_row = paths.setdefault((*slot, path), (digest, row))
            if previous_sha != digest:
                _require_study_receipts(
                    previous_row, row, f"have different sealed inputs at {path!r}"
                )
            if fact["kind"] != "step":
                continue

            written = fact["written_path"]
            previous_sha, previous_row = written_paths.setdefault(
                (*slot, written), (digest, row)
            )
            if previous_sha != digest:
                _require_study_receipts(
                    previous_row, row, f"have different sealed inputs at {written!r}"
                )


def check_screen_records(
    rows: Iterable[Mapping[str, Any]],
    *,
    plan_receipts: Mapping[str, str | None] | None = None,
    coordinates: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Check record identities before grouping the rows of a study."""
    names: dict[str, Mapping[str, Any]] = {}
    published_points: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    planned_points: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    publications = []
    for row in rows:
        name, revision = row["row"], row["revision"]
        published = row["coordinates"]
        point = published if coordinates is None else coordinates.get(name, published)
        if (previous := names.get(name)) is not None:
            if revision is not None and revision == previous["revision"]:
                continue
            raise ScreenRecordConflict(
                f"Records {_record_label(previous)} and {_record_label(row)} "
                "have the same row name and different publications."
            )
        names[name] = row
        identity = row.get("identity")
        if identity is None:
            # Workspace summaries can be pending or contain a read refusal.
            continue
        if not valid_inputs(identity):
            raise ScreenRecordConflict(f"Record {name!r} has incomplete input paths.")
        publications.append(row)
        address_sets = ((published, published_points),)
        if coordinates is not None:
            address_sets += ((point, planned_points),)
        for address, points in address_sets:
            if not address:
                continue
            key = _key(address)
            questions = identity["questions"]
            for other in points[key]:
                known = other["identity"]
                if not identity["model"] or identity["model"] != known["model"]:
                    reason = "different effective models"
                elif questions is None or known["questions"] is None:
                    reason = "unavailable requested questions"
                elif overlap := set(questions).intersection(known["questions"]):
                    reason = (
                        f"overlapping requested questions {', '.join(sorted(overlap))}"
                    )
                else:
                    continue
                raise ScreenRecordConflict(
                    f"Records {_record_label(other)} and {_record_label(row)} "
                    f"have the same coordinates {key} and {reason}."
                )
            points[key].append(row)
    _check_declared_sources(publications, plan_receipts)


def _record_header(row: ScreenRow) -> Object:
    return dict(
        row=row.row,
        revision=row.revision,
        coordinates=row.coordinates,
        source=row.source,
        identity=row.identity,
    )


@dataclass(frozen=True, slots=True)
class ScreenStudy:
    """The checked rows of a study in order, as the screens read them."""

    rows: tuple[ScreenRow, ...]
    expected: tuple[str, ...]
    report: Mapping[str, Any]
    snapshot: str
    running: bool
    # Why a planned row has no summary: its reason, message and args, if they are known.
    unavailable: Mapping[str, Object] = field(default_factory=dict, compare=False)
    _records: Mapping[str, Run] = field(default_factory=dict, repr=False, compare=False)
    # Whether a comparison adds the baseline to variants and coordinates without it.
    baseline_beside: bool = field(default=True, compare=False)

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[ScreenRow],
        *,
        expected: Sequence[str] | None = None,
        report: Mapping[str, Any] | None = None,
        plan_receipts: Mapping[str, str | None] | None = None,
        running: bool = False,
        unavailable: Mapping[str, Object] | None = None,
    ) -> ScreenStudy:
        headers = [_record_header(row) for row in rows]
        ready = {row.row: row for row in rows}
        order = tuple(expected) if expected is not None else tuple(ready)
        if len(set(order)) != len(order) or ready.keys() - set(order):
            raise ValueError("Snapshot requires distinct planned row addresses")
        ordered = tuple(ready[name] for name in order if name in ready)
        report = {} if report is None else dict(report)
        check_screen_records(
            headers,
            plan_receipts=plan_receipts,
            coordinates=report.get("coordinates"),
        )
        revision = screen_snapshot(order, [row.revision for row in ordered], report)
        return cls(ordered, order, report, revision, running, dict(unavailable or {}))

    @classmethod
    def from_summaries(
        cls,
        summaries: Iterable[Object],
        *,
        expected: Sequence[str] | None = None,
        report: Mapping[str, Any] | None = None,
        plan_receipts: Mapping[str, str | None] | None = None,
        running: bool = False,
        failure_group: str | None = None,
        unavailable: Mapping[str, Object] | None = None,
    ) -> ScreenStudy:
        """Read summaries returned by screen_summary, including after a JSON round trip.

        Set failure_group for a study request that only pages that group's members
        or composition. Such a study omits readings and other groups.

        unavailable says for a planned row without a summary why it has none: its
        reason, message and args.
        """
        return cls.from_rows(
            tuple(unpack_summary(row, group=failure_group) for row in summaries),
            expected=expected,
            report=report,
            plan_receipts=plan_receipts,
            running=running,
            unavailable=unavailable,
        )

    @classmethod
    def from_runs(
        cls,
        runs: Iterable[Run],
        *,
        expected: Sequence[str] | None = None,
        report: Mapping[str, Any] | None = None,
        plan_receipts: Mapping[str, str | None] | None = None,
        running: bool = False,
        keep_records: bool = True,
    ) -> ScreenStudy:
        """Prepare data for a study from checked run records in plan order.

        With keep_records=False, stream the records into summaries and provide a
        loader to views that need the original record. Matching plan_receipts
        establish study membership even if a publication uses an older source.
        """
        records = {}
        rows = []
        for run in runs:
            row = summarize(run, report=report)
            rows.append(row)
            if keep_records and run.content_sha256:
                records[run.content_sha256] = run
        study = cls.from_rows(
            rows,
            expected=expected,
            report=report,
            plan_receipts=plan_receipts,
            running=running,
        )
        return replace(study, _records=records)

    def planned_runs(
        self, selection: Mapping[str, Any], axis: str | None, *, baseline: bool = True
    ) -> Counter[str]:
        """How many runs the study plans for each variant, whether or not they are ready."""
        return Counter(
            _key(variant)
            for _, _, _, variant, _ in self.selected_rows(
                selection, axis, baseline=baseline
            )
        )

    def missing(self, message: str, error: type[ValueError] = ValueError) -> ValueError:
        """Refuse a selection whose answer can depend on unread rows."""
        if self.running and len(self.rows) < len(self.expected):
            return ScreenReading()
        return error(message)

    def verify(self, snapshot: str | None) -> None:
        check_snapshot(snapshot, self.snapshot)

    @property
    def progress(self) -> Object:
        return {
            "ready": len(self.rows),
            "total": len(self.expected),
            "running": self.running,
        }

    @property
    def source(self) -> Object | None:
        return source_view(shared_source([row.source for row in self.rows]))

    @property
    def axes(self) -> list[Object]:
        values: dict[str, dict[str, object]] = {}
        for row in self.rows:
            for name, value in row.coordinates.items():
                values.setdefault(name, {}).setdefault(_key(value), value)
        return [
            {
                "key": name,
                "label": name.replace("_", " ").capitalize(),
                "values": list(items.values()),
            }
            for name, items in values.items()
        ]

    def axis(self, axis: str | None) -> str | None:
        return axis if axis is not None else self.report.get("axis")

    def observation_selection(self, selection: Object) -> tuple[Object, list[Object]]:
        """List available questions and choose the report's question by default."""
        choices = {}
        for row in self.rows:
            for observation in row.observations:
                question = observation.ref.question
                key = _key([question, observation.study, observation.state])
                choices.setdefault(
                    key,
                    dict(
                        question=question,
                        study=observation.study,
                        state=observation.state,
                        label=f"{question} · {observation.study}"
                        if observation.study
                        else question,
                    ),
                )
        options = list(choices.values())
        if not options or "question" in selection:
            return selection, options
        default = next(
            (
                choice
                for choice in options
                if choice["question"] == self.report.get("placement")
                and choice["study"] == self.report.get("failure_study")
            ),
            options[0],
        )
        return (
            {
                **{key: default[key] for key in ("question", "study", "state")},
                **selection,
            },
            options,
        )

    def variant(self, row: ScreenRow, axis: str | None) -> Any:
        return screen_variant(row.row, row.coordinates, axis)

    def is_baseline(self, variant: Any) -> bool:
        # 1 and true are different variants, although Python calls them equal.
        return "baseline" in self.report and _key(variant) == _key(
            self.report["baseline"]
        )

    def variant_names(self, axis: str | None) -> dict[str, str]:
        """The name of every planned variant by its key, whatever the page selects."""
        return variant_names(
            variant for _, _, _, variant, _ in self.selected_rows({}, axis)
        )

    def coordinate_names(self, axis: str | None) -> dict[str, dict[str, str]]:
        """The name of every planned value of each coordinate, whatever is selected."""
        found: dict[str, list[Any]] = {}
        for _, _, coordinates, _, _ in self.selected_rows({}, axis):
            for name, value in coordinates.items():
                found.setdefault(name, []).append(value)
        return {name: variant_names(values) for name, values in found.items()}

    @staticmethod
    def shared(coordinates: Mapping[str, Any], axis: str | None) -> Object:
        """Coordinates of one point apart from its variant."""
        return {
            key: value
            for key, value in coordinates.items()
            if (key == "seed" if axis is None else key != axis)
        }

    def points(
        self, selection: Mapping[str, Any], axis: str | None
    ) -> dict[str, Object]:
        """The coordinates of each row beside its variant, in the selected slice.

        The selected variants, seeds and records do not limit the slice, so the names
        of its points stay the same on the page that a link opens.
        """
        scope = {
            key: selection[key]
            for key in ("coordinates", "coordinate_values")
            if selection.get(key)
        }
        return {
            name: self.shared(coordinates, axis)
            for name, _, coordinates, _, _ in self.selected_rows(scope, axis)
        }

    def point_names(
        self, selection: Mapping[str, Any], axis: str | None
    ) -> dict[str, str]:
        """What to say beside the variant of a number of one row, or an empty text.

        It has every coordinate that tells the row from the others, with the seed.
        """
        return point_labels(self.points(selection, axis))

    def selected_rows(
        self, selection: Mapping[str, Any], axis: str | None, *, baseline: bool = False
    ):
        variants = {
            *map(_key, selection.get("variants", ())),
            *selection.get("variant_keys", ()),
        }
        seeds = {
            *map(_key, selection.get("seeds", ())),
            *selection.get("seed_keys", ()),
        }
        choices = {
            key: set(map(_key, values))
            for key, values in selection.get("coordinates", {}).items()
        }
        coordinates_asked = _coordinate_selection(selection)
        records: set[str] = set(selection.get("records", ()))
        if not records <= {row.revision for row in self.rows}:
            raise self.missing("The study does not have this record", ScreenConflict)
        ready = {row.row: row for row in self.rows}
        planned = self.report.get("coordinates", {})
        for name in self.expected:
            row = ready.get(name)
            if records and (row is None or row.revision not in records):
                continue
            coordinates = planned.get(name, row.coordinates if row is not None else {})
            variant = screen_variant(name, coordinates, axis)
            seed = coordinates.get("seed")
            is_baseline = (
                baseline and self.baseline_beside and self.is_baseline(variant)
            )
            if variants and _key(variant) not in variants and not is_baseline:
                continue
            if seeds and _key(seed) not in seeds:
                continue
            if not _in_coordinates(coordinates, coordinates_asked):
                continue
            if not is_baseline and any(
                _key(coordinates.get(key)) not in values
                for key, values in choices.items()
            ):
                continue
            yield name, row, coordinates, variant, seed

    def select(
        self, selection: Mapping[str, Any], axis: str | None, *, baseline: bool = False
    ):
        question = selection.get("question")
        for _, row, _, variant, seed in self.selected_rows(
            selection, axis, baseline=baseline
        ):
            if row is None:
                continue
            for observation in row.observations:
                if (
                    (question is None or observation.ref.question == question)
                    and (
                        "study" not in selection
                        or observation.study == selection["study"]
                    )
                    and (
                        "state" not in selection
                        or observation.state == selection["state"]
                    )
                ):
                    yield row, variant, seed, observation


@dataclass(frozen=True, slots=True)
class Limit:
    metric: str
    operator: str
    value: Fraction
    unit: Unit

    @classmethod
    def parse(cls, row: Mapping[str, Any]) -> Limit:
        from netlab_model import read_fraction

        metric, op = row.get("metric"), row.get("op")
        if metric not in METRICS or op not in OPERATORS:
            raise ValueError("Choose a known metric and comparison operator")
        unit = row.get("unit")
        if isinstance(unit, list):
            unit = tuple(unit)
        exact = row.get("exact")
        if not isinstance(exact, str):
            raise ValueError("Expected an exact threshold as text")
        try:
            return cls(metric, op, read_fraction(exact), unit)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError("Expected an exact threshold as text") from error

    def test(self, row: Observation) -> bool | None:
        reading, lower_bound = (
            _loss_reading(row)
            if self.metric == "loss"
            else (row.readings.get(self.metric), False)
        )
        if reading is None or reading.value is None:
            return None
        if reading.unit != self.unit:
            raise ValueError(
                f"{self.metric} uses {reading.unit!r}, threshold uses {self.unit!r}"
            )
        return _compare_reading(
            reading.value, self.operator, self.value, lower_bound=lower_bound
        )

    def view(self, counted: str) -> Object:
        from netlab_model import number_display

        from .views import _rational_text

        quantity = _quantity(self.value, self.unit)
        value = (
            self.value * 100 if DISPLAY.get(self.metric) == "percent" else self.value
        )
        entered = number_display(value)
        return dict(
            metric=self.metric,
            op=self.operator,
            exact=quantity["exact"],
            unit=quantity["unit"],
            approx=quantity["approx"],
            label=self.label(counted),
            input=entered.text if entered.exact else _rational_text(value),
        )

    def label(self, counted: str, *, formatted: str | None = None) -> str:
        """The limit as a text. ``counted`` is what the shares are of: draws or cases."""
        from netlab_model import fraction_text

        from ._view_summary import _in_order

        operators = {"eq": "=", "ne": "≠", "lt": "<", "le": "≤", "gt": ">", "ge": "≥"}
        if formatted is None:
            value = self.value * 100 if self.metric == "delivery" else self.value
            approx = _quantity(value)["approx"]
            if approx is None:
                formatted = fraction_text(value)
            elif self.metric == "delivery":
                formatted = _in_order([value, 0, 100], 6)[0]
            else:
                formatted = f"{approx:.6g}"
        comparison = f"{operators[self.operator]} {formatted}"
        if self.metric == "delivery":
            return f"{counted} delivering {comparison}%"
        if self.metric == "p99":
            return f"{counted} with p99 stretch {comparison}×"
        return f"{counted} with {METRICS[self.metric].lower()} {comparison}"

    def filter(self, *, past: bool = True) -> Object:
        quantity = _quantity(self.value, self.unit)
        return {
            "key": self.metric,
            "op": OPPOSITE[self.operator] if past else self.operator,
            "value": {"exact": quantity["exact"], "unit": quantity["unit"]},
        }


def _judgment(observation: Observation, limits: Sequence[Limit]) -> bool | None:
    match = [limit.test(observation) for limit in limits]
    if False in match:
        return False
    return None if None in match else True


def _jump(
    snapshot: str,
    selection: Object,
    observations: list[Observation],
    filters: list[Object],
) -> Object:
    # Each Study link describes one measurement basis.
    if observations:
        filters = [
            *filters,
            dict(key="weight_kind", op="eq", value=observations[0].weight_kind),
        ]
    return {
        "snapshot": snapshot,
        "table": "runs" if any(o.ref.timed for o in observations) else "cases",
        "selection": selection,
        "filters": filters,
    }


def _count(observations: list[Observation], limits: Sequence[Limit]) -> Object:
    weights: dict[bool | None, Fraction] = defaultdict(Fraction)
    for row in observations:
        if any(limit.metric == "loss" for limit in limits) and _no_traffic(row):
            continue
        weights[_judgment(row, limits)] += row.weight
    total = sum(weights.values(), Fraction())
    judged = total - weights[None]
    return {
        "within": _quantity(weights[True]),
        "past": _quantity(weights[False]),
        "unmeasured": _quantity(weights[None]),
        "within_share": _judged_share(weights[True], judged, total),
        "past_share": _judged_share(weights[False], judged, total),
    }


def _share(part: Fraction, total: Fraction | int) -> Object:
    return (
        _quantity(part / total) if total else Reading(None, reason="no-weight").view()
    )


def _judged_share(part: Fraction, judged: Fraction, total: Fraction) -> Object:
    if total and not judged:
        return Reading(None, reason="no-measured-draws").view()
    return _share(part, total)


def _past_share(part: Fraction, total: Fraction, unresolved: Fraction) -> Object:
    if not unresolved:
        return _share(part, total)
    reading = (
        _share(part, total)
        if part
        else Reading(None, reason="threshold-undecided").view()
    )
    return {**reading, "bound": "at_least" if part else None}


def _within(
    snapshot: str, selection: Object, rows: list[Observation], limits: Sequence[Limit]
) -> Object:
    return dict(
        share=_count(rows, limits)["within_share"],
        table_query=_jump(
            snapshot, selection, rows, [limit.filter(past=False) for limit in limits]
        ),
    )


def _loss_bounds(
    exact: Mapping[Fraction, Fraction],
    minima: Mapping[Fraction, Fraction],
    total: Fraction,
    unit: Unit,
    limits: Sequence[Limit],
) -> list[Object]:
    """The possible share at or below each volume, over all eligible case weight."""
    if not total:
        return []
    volumes = {Fraction(), *exact, *minima}
    volumes.update(limit.value for limit in limits if limit.value >= 0)
    within = Fraction()
    possible = (
        total - sum(exact.values(), Fraction()) - sum(minima.values(), Fraction())
    )
    points = []
    for volume in sorted(volumes):
        weight = exact.get(volume, Fraction())
        within += weight
        possible += weight + minima.get(volume, Fraction())
        points.append(
            dict(
                value=_quantity(volume, unit),
                lower=_share(within, total),
                upper=_share(possible, total),
            )
        )
    return points


def _steps(
    weights: Mapping[Fraction, Fraction], higher_is_better: bool
) -> list[list[float]]:
    """The curve ``[cases, value]`` from the best case to the edge of the drawing.

    A value holds from the step before to ``cases``.
    """
    edge, total = curve_edge(), sum(weights.values(), Fraction())
    seen, steps = Fraction(), []
    for value in sorted(weights, reverse=higher_is_better):
        seen += weights[value]
        share = seen / total
        cases = min(edge, reached_level(share.numerator, share.denominator))
        steps.append([cases, float(value)])
        if cases == edge:
            break
    return steps


def _series(
    snapshot: str,
    selection: Object,
    metric: str,
    limits: Sequence[Limit],
    observations: list[Observation],
    kind: str,
    planned: int | None,
    *,
    timed_loss: bool,
) -> Object:
    with_traffic = [
        row for row in observations if metric != "loss" or not _no_traffic(row)
    ]
    total = sum((row.weight for row in with_traffic), Fraction())
    without_traffic = sum((row.weight for row in observations), Fraction()) - total
    points: dict[Unit, defaultdict[Fraction, Fraction]] = defaultdict(
        lambda: defaultdict(Fraction)
    )
    minima: dict[Unit, defaultdict[Fraction, Fraction]] = defaultdict(
        lambda: defaultdict(Fraction)
    )
    loss_units: set[Unit] = set()
    measured_runs: set[str] = set()
    for row in with_traffic:
        if not row.weight:
            continue
        reading, minimum = (
            _loss_reading(row) if timed_loss else (row.readings.get(metric), False)
        )
        if timed_loss and (stored := row.readings.get("loss")) is not None:
            loss_units.add(stored.unit)
        if reading is None or reading.value is None:
            continue
        if minimum:
            minima[reading.unit][reading.value] += row.weight
        else:
            points[reading.unit][reading.value] += row.weight
            measured_runs.add(row.ref.record_revision)
    units = points.keys() | minima.keys() or loss_units
    if len(units) > 1:
        raise ValueError(f"{metric} has more than one unit; select comparable records")
    unit = next(iter(units), None)
    weights = points[unit]
    measured = sum(weights.values(), Fraction())
    descending = metric in _HIGHER_IS_BETTER
    result = []
    remaining = Fraction(measured)
    for value, weight in sorted(weights.items()) if not timed_loss else ():
        result.append(
            dict(
                value=_quantity(value, unit),
                weight=_quantity(weight),
                curve_share=_share(
                    remaining if descending else measured - remaining + weight, measured
                ),
            )
        )
        remaining -= weight
    if timed_loss and units:
        result = _loss_bounds(weights, minima[unit], total, unit, limits)
    judgments: dict[bool | None, Fraction] = defaultdict(Fraction)
    # A decision contributes even when the case has only a recorded minimum.
    decided_runs: set[str] = set()
    for row in with_traffic:
        past = _past(row, limits)
        judgments[past] += row.weight
        if row.weight and past is not None:
            decided_runs.add(row.ref.record_revision)
    unresolved = judgments[None]
    share = _past_share(judgments[True], total, unresolved)
    if unresolved and not any(row.ref.timed for row in observations):
        share = _judged_share(judgments[True], total - unresolved, total)
        if "exact" in share:
            share["bound"] = "at_least"
    return dict(
        weight_kind=kind,
        total_weight=_quantity(total),
        no_traffic_share=_share(without_traffic, total + without_traffic),
        **(
            {"no_traffic_state": _reading_reason("no-offered-traffic")}
            if without_traffic
            else {}
        ),
        measured_weight=_quantity(measured),
        unmeasured_weight=_quantity(total - measured),
        unmeasured_share=_share(total - measured, total),
        **(
            {
                "unmeasured_state": _reading_reason(
                    "loss-volume-unmeasured" if timed_loss else "series-unmeasured"
                )
            }
            if total > measured
            else {}
        ),
        points=result,
        steps=[] if timed_loss else _steps(weights, descending),
        **(
            {"runs": runs_view(len(measured_runs), planned)}
            if planned is not None
            else {}
        ),
        past=dict(
            weight=_quantity(judgments[True]),
            unmeasured_weight=_quantity(judgments[None]),
            unmeasured_share=_share(judgments[None], total),
            **(
                {"unmeasured_state": _reading_reason("threshold-undecided")}
                if unresolved
                else {}
            ),
            share=share,
            missing_cause=_reading_reason("failure-share-unrecorded"),
            **(
                {"runs": runs_view(len(decided_runs), planned)}
                if planned is not None
                else {}
            ),
            table_query=_jump(
                snapshot, selection, observations, _past_filters(observations, limits)
            ),
        ),
    )


def _failure_label(
    kinds: Sequence[str], labels: Mapping[str, str], states: Iterable[Sequence[Any]]
) -> str:
    """Name what failed, or the ``states`` of the cases in which nothing did."""
    from ._view_summary import calm_name

    return " + ".join(labels.get(kind, kind) for kind in kinds) or calm_name(*states)


def _past(row: Observation, limits: Sequence[Limit]) -> bool | None:
    if limits:
        result = _judgment(row, limits)
        return None if result is None else not result
    loss, lower_bound = _loss_reading(row)
    if loss is None or loss.value is None:
        return None
    return _compare_reading(loss.value, "gt", Fraction(), lower_bound=lower_bound)


def _past_filters(rows: list[Observation], limits: Sequence[Limit]) -> list[Object]:
    if limits:
        return [{"any": [limit.filter() for limit in limits]}]
    units = {
        loss.unit for row in rows if (loss := row.readings.get("loss")) is not None
    }
    return [
        {
            "any": [
                Limit("loss", "le", Fraction(), unit).filter()
                for unit in sorted(units, key=_key)
            ]
        }
    ]


def _attribution(
    snapshot: str,
    selection: Object,
    variant: Any,
    rows: list[Observation],
    limits: Sequence[Limit],
    metric: str,
    focus: Object | None,
    labels: Mapping[str, str],
    facts: Mapping[str, Object] | None = None,
) -> tuple[list[Object], Object, Fraction]:
    from netlab_model import read_fraction

    groups: dict[tuple[str, ...], Fraction] = defaultdict(Fraction)
    unresolved_groups: dict[tuple[str, ...], Fraction] = defaultdict(Fraction)
    unknown = Fraction()
    unresolved_cause = Fraction()
    calm: dict[str, list[Any]] = {}
    causes: dict[str, Object] = {}
    beyond_limits, exposed, unresolved = (
        Participation(),
        Participation(),
        Participation(),
    )
    uncertain: set[str] = set()
    uncertain_all = False
    worst: dict[str, tuple[Reading, CaseRef]] = {}
    worse = lt if metric in _HIGHER_IS_BETTER else gt
    total = sum(
        (row.weight for row in rows if metric != "loss" or not _no_traffic(row)),
        Fraction(),
    )
    weight_kind = rows[0].weight_kind
    filters = _past_filters(rows, limits)
    focus_kinds = None if focus is None else focus["kinds"]
    unavailable = Reading(None, reason="cause-weights-unpublished").view()
    for row in rows:
        if not row.weight or (metric == "loss" and _no_traffic(row)):
            continue
        past = _past(row, limits)
        if row.cause_weights is None:
            if past:
                unknown += row.weight
            elif past is None:
                unresolved_cause += row.weight
            if focus_kinds is not None:
                if row.causes:
                    uncertain.update(
                        combination_groups(row, tuple(range(len(row.causes))))
                    )
                elif not row.healthy:
                    uncertain_all = True
            continue
        for _, kinds, combination, weight in combinations(row):
            if not kinds:
                calm.setdefault(str(row.state), row.state)
            if past:
                groups[tuple(kinds)] += weight
            elif past is None:
                unresolved_groups[tuple(kinds)] += weight
            if focus_kinds is None:
                continue
            exposed.add(combination, weight)
            if kinds != focus_kinds or past is False:
                continue
            (beyond_limits if past else unresolved).add(combination, weight)
            for key, cause in combination.items():
                causes.setdefault(key, cause)
                reading = row.readings.get(metric)
                if not past or reading is None or reading.value is None:
                    continue
                previous = worst.get(key)
                previous_value = None if previous is None else previous[0].value
                if previous_value is None or worse(reading.value, previous_value):
                    worst[key] = reading, row.ref
    part_rows = []
    for key, cause in causes.items():
        weight = beyond_limits.whole.get(key, Fraction())
        alone = beyond_limits.alone.get(key, Fraction())
        parts = {"alone": alone, "with_others": weight - alone, "past": weight}
        pending = unresolved.whole.get(key, Fraction())
        pending_alone = unresolved.alone.get(key, Fraction())
        undecided = {
            "alone": pending_alone,
            "with_others": pending - pending_alone,
            "past": pending,
        }
        reading, ref = worst.get(key, (None, None))
        group = (facts or {}).get(key)
        members = {} if group is None else group["members"]
        failed = max(1, len(members))
        complete = not uncertain_all and key not in uncertain
        present = [dict(key="failure_group", op="eq", value=key)]
        beyond = [
            *filters,
            *present,
            dict(key="failure_kinds", op="eq", value=focus_kinds),
        ]
        part_rows.append(
            {
                "key": key,
                "cause": cause,
                "label": cause_label(cause) if group is None else caption(group),
                "address": cause_address(cause) if failed == 1 else None,
                "failed_count": failed,
                "note": size_note((), None, failed) if failed > 1 else None,
                "member_count": None,
                "member_count_range": None,
                "length": None,
                **{name: _quantity(part) for name, part in parts.items()},
                "shares": {
                    **{
                        name: _past_share(part, total, undecided[name])
                        for name, part in parts.items()
                    },
                    "exposed": _share(exposed.whole[key], total)
                    if complete
                    else unavailable,
                },
                "exposed": _quantity(exposed.whole[key]) if complete else unavailable,
                "past_share": _past_share(weight, exposed.whole[key], pending)
                if complete
                else unavailable,
                "table_query": _jump(snapshot, selection, rows, beyond),
                "alone_query": _jump(
                    snapshot,
                    selection,
                    rows,
                    [
                        *beyond,
                        dict(key="failure_group_alone", op="eq", value=True),
                    ],
                ),
                "with_others_query": _jump(
                    snapshot,
                    selection,
                    rows,
                    [
                        *beyond,
                        dict(key="failure_group_alone", op="eq", value=False),
                    ],
                ),
                "exposed_query": _jump(snapshot, selection, rows, present)
                if complete
                else None,
                "worst": {
                    "label": METRICS[metric],
                    "value": reading.view(),
                    "case_ref": ref.view(),
                    "case_query": dict(
                        snapshot=snapshot, ref=ref.view(), failure_group=key
                    ),
                }
                if reading is not None and ref is not None
                else None,
            }
        )
    part_rows.sort(key=lambda row: (-read_fraction(row["past"]["exact"]), row["label"]))

    def cell(
        kinds: tuple[str, ...] | None, weight: Fraction, pending: Fraction
    ) -> Object:
        keys = None if kinds is None else list(kinds)
        return dict(
            variant=variant,
            variant_key=_key(variant),
            kinds=keys,
            weight_kind=weight_kind,
            label="Cause not recorded"
            if kinds is None
            else _failure_label(kinds, labels, calm.values()),
            failure_address=", ".join(
                kind for kind in kinds or () if inline_rule(kind)
            ),
            weight=_quantity(weight),
            share=_past_share(weight, total, pending),
            table_query=_jump(
                snapshot,
                selection,
                rows,
                [*filters, dict(key="failure_kinds", op="eq", value=keys)],
            ),
        )

    cells = [
        cell(kinds, groups[kinds], unresolved_groups[kinds])
        for kinds in sorted(groups.keys() | unresolved_groups.keys())
    ]
    if unknown or unresolved_cause:
        cells.append(cell(None, unknown, unresolved_cause))
    focused = {}
    if focus is not None:
        if focus["kinds"] is None:
            focused = dict(
                cell(None, unknown, unresolved_cause),
                status="unavailable",
                **_reading_reason(unavailable["reason"]),
                focus=focus,
                total_weight=_quantity(total),
                rows=[],
            )
        else:
            kinds = tuple(focus["kinds"])
            focused = dict(
                cell(kinds, groups[kinds], unresolved_groups[kinds]),
                focus=focus,
                total_weight=_quantity(total),
                rows=part_rows,
            )
            focused["status"] = "ready"
            if not part_rows and unresolved_groups[kinds]:
                focused.update(_reading_reason("threshold-undecided"))
    return cells, focused, unknown


_METRIC_NOTES = {
    "delivery": "Delivery as a share of offered traffic",
    "p99": "Delivered traffic weighted by path stretch from the shortest path without failures",
    "loss": "Traffic lost in a case or across the complete run horizon",
    "scale": "Largest feasible demand multiplier",
}


def _median_p99(observations: list[Observation]) -> Object:
    """The median over the cases that deliver traffic, as ``latency_stretch`` has it."""
    measured = []
    for row in observations:
        reading = row.readings.get("p99")
        if not row.weight or reading is None:
            continue
        if reading.value is not None:
            measured.append((reading.value, row.weight))
        elif reading.reason != "no-delivered-paths":
            return Reading(None, reason=reading.reason).view()
    return _quantity(weighted_median(measured))


def _variant_values(
    snapshot: str, selected: Object, observations: list[Observation]
) -> Object:
    values: Object = {}
    query = _jump(snapshot, selected, observations, [])
    for key in METRICS:
        measured = [
            (reading, amount, row.weight)
            for row in observations
            if row.weight
            and (reading := row.readings.get(key)) is not None
            and (amount := reading.value) is not None
        ]
        if not measured:
            if key == "scale":
                reasons = {
                    reading.reason
                    for row in observations
                    if row.weight and (reading := row.readings.get(key)) is not None
                }
                if reasons:
                    reason = (
                        reasons.pop() if len(reasons) == 1 else "readings-unavailable"
                    )
                    values[key] = dict(
                        value=Reading(None, reason=reason).view(), table_query=query
                    )
            continue
        first = measured[0][0]
        if any(reading.unit != first.unit for reading, _, _ in measured):
            value = Reading(None, reason="different-units").view()
        elif any(reading.horizon != first.horizon for reading, _, _ in measured):
            value = Reading(None, reason="different-horizons").view()
        else:
            if key == "p99":
                value = _median_p99(observations)
            else:
                total = sum(
                    (amount * weight for _, amount, weight in measured), Fraction()
                )
                weight = sum((weight for _, _, weight in measured), Fraction())
                value = _quantity(total / weight, first.unit)
            if first.horizon is not None:
                value["horizon"] = first.horizon
        values[key] = dict(value=value, table_query=query)
    if "scale" in values:
        cases = [row for row in observations if row.weight]
        included = [
            row
            for row in cases
            if (reading := row.readings.get("scale")) is not None
            and reading.value is not None
        ]
        scale = values["scale"]
        scale["case_coverage"] = [
            dict(
                used=len(included),
                total=len(cases),
                weight_share=_quantity(
                    sum((row.weight for row in included), Fraction())
                    / sum((row.weight for row in cases), Fraction())
                ),
                value=scale["value"],
            )
        ]
    return values


class StudyPoints:
    """Identify and name the same points across variants, including missing rows."""

    def __init__(self, coordinates: Mapping[str, Object]):
        self.keys = {row: _key(point) for row, point in coordinates.items()}
        self.labels = point_labels(coordinates)
        self.total = len(set(self.keys.values()))
        self.label = points_word(coordinates.values())

    @property
    def median(self) -> str:
        return f"median of {self.label}" if self.total > 1 else ""

    def note(self, used: int) -> str | None:
        if self.total <= 1:
            return None
        return f"{used} of {self.total} {self.label} · {self.total - used} excluded"

    def counts(self, used: int) -> Object:
        return dict(used=used, total=self.total, note=self.note(used))


def point_medians(
    values: Mapping[str, Mapping[str, Fraction | float]], selected: StudyPoints
) -> dict[str, Object]:
    """The median of each variant over the points that all variants of a column have."""
    shared = common_points(values.values())
    result = {}
    for key, points in values.items():
        if not points:
            continue
        value = (
            _quantity(Fraction(middle_value([points[p] for p in shared])))
            if shared
            else Reading(None, reason="no-common-points").view()
        )
        result[key] = {"value": value}
        if selected.total > 1:
            result[key]["points"] = selected.counts(len(shared))
    return result


_WEIGHED = {"occurrences": "by draws", "chance": "by probability"}
"""How the cases of a study count in a mean or a median."""


def _scale_note(observations: list[Observation], median: str, weighed: str) -> str:
    """How the scale combines cases within a point and points within a variant."""
    cases = Counter(
        row.ref.record_revision
        for row in observations
        if row.weight and row.basis != "control" and "scale" in row.readings
    )
    several = max(cases.values(), default=0) > 1
    if median:
        return f"mean, {median}" if several else median
    return f"mean {weighed}".strip() if several else _METRIC_NOTES["scale"]


def _same_scale(values: Object) -> bool:
    """Whether the cases of the question and the plan give a variant one scale."""
    ours, planned = (
        (cell.get("value", {}).get("exact"), cell.get("points"))
        for cell in (values.get("scale", {}), values.get("alpha_star", {}))
    )
    return ours == planned


def _group_facts(study: ScreenStudy, observations: list[Observation]) -> Object:
    revisions = {row.ref.record_revision for row in observations}
    facts: Object = {}
    for summary in study.rows:
        if summary.revision not in revisions:
            continue
        for key, group in summary.failure_groups.items():
            first = facts.setdefault(key, {**group, "members": {}})
            for member_key, member in group["members"].items():
                saved = first["members"].setdefault(member_key, member)
                if saved["length_km"] != member["length_km"]:
                    first["members"][member_key] = {**saved, "length_km": None}
    return facts


def _composition(
    group: str,
    facts: Object,
    models: dict,
    populations: Object,
    seeds: Mapping[str, Any],
) -> Object:
    from netlab_model import read_fraction

    parts = []
    present = set()
    for revision, contexts in models.items():
        data = populations.get(revision)
        if not data:
            parts.clear()
            break
        by_context = data["contexts"]
        overlap = data["overlaps"].get(group, {})
        selected = [object_key(context) for context in contexts]
        if sum(context in overlap for context in selected) > 1:
            members = {
                member: length
                for context in selected
                for member, length in overlap.get(context, {}).items()
            }
            parts.append(population_stats(members))
        else:
            part = next(
                (
                    by_context[context][group]
                    for context in selected
                    if group in by_context.get(context, {})
                ),
                None,
            )
            if part is None:
                continue
            parts.append(part)
        present.add(revision)
    sizes = [item[0] for item in parts]
    uniform = bool(parts) and all(part[2] == parts[0][2] for part in parts)
    length = read_fraction(parts[0][1]) if uniform and parts[0][1] is not None else None
    failed = len(facts["members"])
    note = size_note(sizes, length, failed, varies=bool(sizes) and not uniform)
    if parts and models.keys() <= seeds.keys():
        total_seeds = len({_key(seeds[revision]) for revision in models})
        present_seeds = len({_key(seeds[revision]) for revision in present})
        if present_seeds < total_seeds:
            note += f", present in {present_seeds} of {total_seeds} seeds"
    return dict(
        group=group,
        status="ready" if parts else "unavailable",
        member_count=sizes[0] if uniform else None,
        member_count_range=[min(sizes), max(sizes)] if parts and not uniform else None,
        length=None if length is None else _quantity(length, "km"),
        note=note,
    )


def failure_contexts(
    observations: Sequence[Observation],
) -> dict[tuple[str, str | None], set[str]]:
    contexts: dict[tuple[str, str | None], set[str]] = defaultdict(set)
    for row in observations:
        contexts[row.ref.question, row.study].update(row.group_keys)
    return contexts


def _member_page(
    snapshot: str,
    selection: Object,
    focus: Object | None,
    options: Object,
    facts: Object,
) -> Object:
    from netlab_model import read_fraction

    if (
        not isinstance(options, dict)
        or set(options) - {"block", "group", "limit", "cursor"}
        or options.get("block") != "failure_members"
        or not isinstance(options.get("group"), str)
    ):
        raise ValueError("Choose a failure group to page")
    group = options["group"]
    size = options.get("limit", 20)
    if type(size) is not int or not 1 <= size <= 500:
        raise ValueError("Choose a member page size from 1 to 500")
    members = facts["members"]
    tag = sha256(
        _key([snapshot, selection, focus, group, sorted(members)]).encode()
    ).hexdigest()
    offset = page_start(
        options.get("cursor"), tag, "This cursor belongs to another failure group"
    )
    stop = offset + size
    keys = sorted(members, key=lambda key: (member_label(members[key]), key))
    return dict(
        group=group,
        total=len(members),
        next=f"{tag}:{stop}" if stop < len(members) else None,
        rows=[
            dict(
                key=key,
                label=member_label(members[key]),
                address=cause_address(members[key]["cause"]),
                cause=members[key]["cause"],
                length=_quantity(read_fraction(length), "km")
                if (length := members[key]["length_km"]) is not None
                else None,
            )
            for key in keys[offset:stop]
        ],
    )


def failure_page(
    study: ScreenStudy,
    selection: Object,
    page: Object,
    *,
    axis: str | None,
    focus: Object | None,
    load: Callable[[str], Run] | None = None,
    populations: Callable[[set[str]], Object] | None = None,
) -> Object:
    if not isinstance(page, dict) or not isinstance(group := page.get("group"), str):
        raise ValueError("Choose a failure group to page")
    observations = [
        entry
        for _, variant, _, entry in study.select(selection, axis, baseline=True)
        if entry.basis != "control"
        and (
            focus is None
            or (
                focus["variant_key"] == _key(variant)
                and focus.get("weight_kind", entry.weight_kind) == entry.weight_kind
            )
        )
    ]
    facts = _group_facts(study, observations).get(group)
    if facts is None:
        raise study.missing("The selected failure group changed", ScreenConflict)
    reply = dict(snapshot=study.snapshot, progress=study.progress)
    if page.get("block") != "failure_composition":
        return {
            **reply,
            "failure_members": _member_page(
                study.snapshot, selection, focus, page, facts
            ),
        }
    if set(page) != {"block", "group"}:
        raise ValueError("Choose a failure group for composition")
    models: dict[str, set[tuple[str, str | None]]] = defaultdict(set)
    for entry in observations:
        models[entry.ref.record_revision].add((entry.ref.question, entry.study))
    if populations is None:
        data = {}
        for row in study.rows:
            if row.revision not in models:
                continue
            run = (
                load(row.revision)
                if load is not None
                else study._records.get(row.revision)
            )
            if run is not None:
                if run.content_sha256 != row.revision:
                    raise ScreenConflict("The selected record changed")
                data[row.revision] = failure_populations(
                    run.model, row.failure_groups, failure_contexts(row.observations)
                )
    else:
        data = populations(set(models))
    seeds = {
        row.revision: row.coordinates["seed"]
        for row in study.rows
        if row.coordinates.get("seed") is not None
    }
    return {
        **reply,
        "failure_composition": _composition(group, facts, models, data, seeds),
    }


def study_view(
    study: ScreenStudy,
    *,
    selection: Object,
    snapshot: str | None = None,
    axis: str | None = None,
    metric: str | None = None,
    limits: Sequence[Object] | None = None,
    focus: Object | None = None,
    limit: int | None = None,
    pair: Object | None = None,
    page: Object | None = None,
    load: Callable[[str], Run] | None = None,
    populations: Callable[[set[str]], Object] | None = None,
) -> Object:
    """Build the answer of the Study screen for one selection."""
    from netlab_model import read_fraction

    from ._screen_capacity import capacity_view
    from ._screen_claims import apply_plan_claims, apply_value_ratios
    from ._screen_cost import cost_view
    from ._screen_losses import draws_vary, losses_block
    from ._screen_offers import apply_offers, bottleneck_view

    study.verify(snapshot)
    axis = study.axis(axis if axis is not None else selection.get("axis"))
    if focus is not None:
        if not isinstance(focus, dict) or not focus.keys() & {"variant", "variant_key"}:
            raise ValueError("Choose a variant for the failure selection")
        if "variant_key" not in focus:
            focus = {**focus, "variant_key": _key(focus["variant"])}
        if "weight_kind" in focus and focus["weight_kind"] not in (
            "chance",
            "occurrences",
        ):
            raise ValueError("Choose chance or occurrences for the failure selection")
        kinds = focus.get("kinds")
        if kinds is not None:
            if not isinstance(kinds, list) or not all(
                isinstance(kind, str) for kind in kinds
            ):
                raise ValueError("Choose a set of failure kinds")
            focus = {**focus, "kinds": sorted(set(kinds))}
    if page is not None:
        selected = {"variants": [], "seeds": [], **selection}
        if axis is not None:
            selected["axis"] = axis
        return failure_page(
            study,
            selected,
            page,
            axis=axis,
            focus=focus,
            load=load,
            populations=populations,
        )
    selection = dict(selection)
    if axis is not None:
        selection["axis"] = axis
    selection, choices = study.observation_selection(selection)
    selection = {"variants": [], "seeds": [], **selection}

    selected = list(study.select(selection, axis, baseline=True))
    observations = [row for _, _, _, row in selected if row.basis != "control"]
    open_case = None
    if len(study.expected) == 1 and len(study.rows) == 1 and selected:
        question = selected[0][3].ref.question
        siblings = [
            row for row in study.rows[0].observations if row.ref.question == question
        ]
        if len(siblings) == 1 and not (siblings[0].causes or siblings[0].study):
            open_case = siblings[0].ref.view()
    drawn_only = {row.weight_kind for row in observations} == {"occurrences"}
    counted = "Draws" if drawn_only else "Cases"
    timed = bool(observations and all(row.ref.timed for row in observations))
    available = {key for row in observations for key in row.readings}
    if metric is None:
        metric = next(
            (key for key in ("delivery", "loss", "scale", "p99") if key in available),
            "delivery",
        )
    metric = {"area": "delivery"}.get(metric, metric)
    if metric not in (*METRICS, "capex", "power", "alpha_star"):
        raise ValueError("Unknown screen metric")
    distributed = metric in METRICS
    timed_loss = timed and metric == "loss"
    if limits is None:
        levels = study.report.get("bw_levels", ()) if "delivery" in available else ()
        requested = tuple(
            Limit("delivery", "ge", read_fraction(str(level)), None) for level in levels
        )
    else:
        requested = tuple(map(Limit.parse, limits))
    if limit is not None:
        message = "Choose a limit from the returned list"
        if type(limit) is not int or limit < 0:
            raise ValueError(message)
        if limit >= len(requested):
            if limits is None and limit < len(study.report.get("bw_levels", ())):
                raise study.missing(message)
            raise ValueError(message)
    if distributed:
        if limit is None:
            limit = next(
                (
                    index
                    for index, threshold in enumerate(requested)
                    if threshold.metric == metric
                ),
                None,
            )
        elif requested[limit].metric != metric:
            raise ValueError("Choose a limit for the active metric")
    else:
        limit = None
    active_limits = () if limit is None else (requested[limit],)
    cohorts: dict[tuple[str, str, str], list[Observation]] = defaultdict(list)
    metadata = {}
    variants: dict[str, Object] = {}
    selected_rows = tuple(study.selected_rows(selection, axis, baseline=True))
    shared = {}
    called = study.variant_names(axis)
    for name, row, coordinates, variant, _ in selected_rows:
        key = _key(variant)
        shared[name] = study.shared(coordinates, axis)
        variants.setdefault(
            key,
            dict(
                key=variant,
                variant_key=key,
                label=called[key],
                baseline=study.is_baseline(variant),
                coordinates={
                    key: value for key, value in coordinates.items() if key != "seed"
                },
                statuses=[],
                revisions=[],
                warnings=[],
                issues=[],
            ),
        )
        variants[key]["statuses"].append(None if row is None else row.status)
        if row is not None:
            variants[key]["revisions"].append(row.revision)
            variants[key]["warnings"].extend(row.warnings)
            variants[key]["issues"].extend(row.issues)

    per_variant: dict[tuple[str, str], list[Observation]] = defaultdict(list)
    per_run: dict[str, dict[str, list[Observation]]] = defaultdict(
        lambda: defaultdict(list)
    )
    points = StudyPoints(shared)
    by_point: dict[tuple[str, str, str], list[Observation]] = defaultdict(list)
    for run, variant, seed, row in selected:
        if row.basis == "control":
            continue
        tag = _key(variant)
        per_variant[tag, row.weight_kind].append(row)
        if points.total > 1:
            by_point[row.weight_kind, tag, points.keys[run.row]].append(row)
        if axis is not None and "baseline" in study.report:
            per_run[run.row][row.weight_kind].append(row)
        for group, coordinate in (
            (("variant", None), ("seed", seed))
            if seed is not None
            else (("variant", None),)
        ):
            key = tag, _key([group, coordinate]), row.weight_kind
            cohorts[key].append(row)
            metadata[key] = variant, coordinate
    readings_by_point: dict[tuple[str, str], dict[str, dict[str, Fraction]]] = (
        defaultdict(lambda: defaultdict(dict))
    )
    point_names = {key: points.labels[row] for row, key in points.keys.items()}
    scale_coverage: dict[tuple[str, str], list[Object]] = defaultdict(list)
    for (kind, tag, point), rows in by_point.items():
        for name, cell in _variant_values(study.snapshot, {}, rows).items():
            if name == "scale":
                (coverage,) = cell["case_coverage"]
                scale_coverage[kind, tag].append(
                    dict(coverage, label=point_names[point])
                )
            if name in {"delivery", "scale", "p99"} and "exact" in cell["value"]:
                readings_by_point[kind, name][tag][point] = read_fraction(
                    cell["value"]["exact"]
                )
    medians = {
        key: point_medians(entries, points)
        for key, entries in readings_by_point.items()
    }
    distribution = []
    planned = study.planned_runs(selection, axis)
    for key, rows in cohorts.items() if distributed else ():
        variant, seed = metadata[key]
        narrowed = {
            **only_variant(selection, variant),
            **({"seeds": [seed]} if seed is not None else {}),
        }
        if study.is_baseline(variant):
            narrowed["coordinates"] = {}
        distribution.append(
            dict(
                variant=variant,
                variant_key=_key(variant),
                seed=seed,
                **_series(
                    study.snapshot,
                    narrowed,
                    metric,
                    active_limits,
                    rows,
                    key[-1],
                    planned[key[0]] if seed is None else None,
                    timed_loss=timed_loss,
                ),
            )
        )
    groups = []
    participants: Object = {
        "status": "unavailable",
        **_reading_reason("choose-failure-kinds"),
        "rows": [],
    }
    attributed = {}
    group_facts: Object = {}
    labels = (
        failure_kind_labels(
            [row.failure_kind_facts for row in study.rows],
            {cause["failure"] for row in observations for cause in row.causes},
        )
        if distributed
        else {}
    )
    for key, variant in variants.items():
        narrowed = only_variant(selection, variant["key"])
        if variant["baseline"]:
            narrowed = {**narrowed, "coordinates": {}}
        statuses = variant.pop("statuses")
        ready = sum(status == "completed" for status in statuses)
        variant["status"] = (
            "completed"
            if ready == len(statuses)
            else "partial"
            if ready
            else "unavailable"
        )
        revisions = sorted(variant.pop("revisions"))
        variant["rows"] = dict(
            ready=ready,
            total=len(statuses),
            key=sha256(_key(revisions).encode()).hexdigest(),
        )
        by_kind: dict[str, Object] = {}
        variant["values_by_weight_kind"] = by_kind
        variant["within"] = []
        for (tag, kind), group in per_variant.items():
            if tag != key:
                continue
            values = _variant_values(study.snapshot, narrowed, group)
            by_kind[kind] = values
            if "scale" in values and points.total > 1:
                values["scale"]["case_coverage"] = scale_coverage[kind, tag]
            for name in values.keys() & {"delivery", "scale", "p99"}:
                if cell := medians.get((kind, name), {}).get(tag):
                    values[name].update(cell)
            if "delivery" in values:
                values["area"] = values.pop("delivery")
            variant["within"].append(
                dict(
                    weight_kind=kind,
                    limits=[
                        _within(study.snapshot, narrowed, group, (item,))
                        for item in requested
                    ],
                    **(
                        {"joint": _within(study.snapshot, narrowed, group, requested)}
                        if requested
                        else {}
                    ),
                )
            )
            if distributed:
                breakdown, _, _ = _attribution(
                    study.snapshot,
                    narrowed,
                    variant["key"],
                    group,
                    active_limits,
                    metric,
                    None,
                    labels,
                )
                groups.extend(breakdown)
                attributed[key, kind] = narrowed, group
        variant["values"] = (
            dict(next(iter(by_kind.values())))
            if len(by_kind) == 1
            else {
                metric: dict(value=Reading(None, reason="mixed-weight-kinds").view())
                for values in by_kind.values()
                for metric in values
            }
        )

    if distributed:
        candidates = [
            cell
            for cell in groups
            if (focus is None or cell["variant_key"] == focus["variant_key"])
            and (
                focus is None
                or focus.get("weight_kind", cell["weight_kind"]) == cell["weight_kind"]
            )
            and (
                focus is None or "kinds" not in focus or cell["kinds"] == focus["kinds"]
            )
        ]
        cell = None
        if candidates:
            kind = candidates[0]["weight_kind"]
            cell = max(
                (row for row in candidates if row["weight_kind"] == kind),
                key=lambda row: read_fraction(row["share"].get("exact", "0/1")),
            )
        if cell is not None:
            narrowed, group = attributed[cell["variant_key"], cell["weight_kind"]]
            group_facts = _group_facts(study, group)
            _, participants, _ = _attribution(
                study.snapshot,
                narrowed,
                cell["variant"],
                group,
                active_limits,
                metric,
                {
                    key: cell[key]
                    for key in ("variant", "variant_key", "kinds", "weight_kind")
                },
                labels,
                group_facts,
            )
            for entry in participants["rows"]:
                if entry["worst"] is not None and axis != study.report.get("axis"):
                    entry["worst"]["case_query"]["axis"] = axis
                entry["members_query"] = dict(
                    snapshot=study.snapshot,
                    selection=narrowed,
                    metric=metric,
                    limits=[item.view(counted) for item in requested],
                    limit=limit,
                    focus=participants["focus"],
                    page={"block": "failure_members", "group": entry["key"]},
                )
                entry["composition_query"] = {
                    **entry["members_query"],
                    "page": {"block": "failure_composition", "group": entry["key"]},
                }

    pooled = f"all {points.label} together" if points.total > 1 else None
    status = (
        "partial"
        if any(row is None for _, row, _, _, _ in selected_rows)
        or (
            observations
            and any(variant["status"] != "completed" for variant in variants.values())
        )
        or (distributed and any(row.weight and row.failure for row in observations))
        else "ready"
        if observations
        else "unavailable"
    )
    drawn, failing = draws_vary(study, selection, axis)
    delivered = "Delivered under failures"
    if drawn:
        delivered += " and uncertain demand"
        if not failing:
            delivered = "Delivered under uncertain demand"

    def note(key: str, rows: list[Observation], weighed: str) -> str:
        """How a metric combines the cases and the points of these rows."""
        match key:
            case "delivery" if pooled or drawn:
                mean = f"mean {weighed}".strip() if drawn else "mean"
                return f"{mean}, {points.median}" if pooled else mean
            case "loss" if timed:
                return "mean of runs"
            case "loss" | "p99":
                middle = f"{'median' if key == 'p99' else 'mean'} {weighed}".strip()
                return f"{middle}, {pooled}" if pooled else middle
            case "scale":
                return _scale_note(rows, points.median, weighed)
        return _METRIC_NOTES[key]

    kinds = sorted({kind for _, kind in per_variant})
    weighed = _WEIGHED[kinds[0]] if len(kinds) == 1 else ""
    metrics = []
    for key in ("delivery", "p99", "loss", "scale"):
        if key not in available:
            continue
        units = {row.readings[key].unit for row in observations if key in row.readings}
        unit = next(iter(units)) if len(units) == 1 else None
        notes = {}
        for kind in kinds:
            rows = [row for row in observations if row.weight_kind == kind]
            text, by = note(key, rows, _WEIGHED[kind]), _WEIGHED[kind]
            notes[kind] = text if by in text else f"{text}, {by}"
        metrics.append(
            dict(
                key="area" if key == "delivery" else key,
                label=delivered if key == "delivery" else METRICS[key],
                unit=list(unit) if isinstance(unit, tuple) else unit,
                distribution=key,
                display=DISPLAY.get(key, "number"),
                note=note(key, observations, weighed),
                notes_by_weight_kind=notes,
            )
        )
    chosen = next((item for item in metrics if item["distribution"] == metric), None)
    threshold = None if limit is None else requested[limit]
    if threshold is None:
        past_labels = {
            "label": "" if metric == "scale" else f"{counted} losing traffic"
        }
    else:
        op = OPPOSITE[threshold.operator]
        past = Limit(threshold.metric, op, threshold.value, threshold.unit)
        past_labels = {"label": past.label(counted)}
        if timed_loss:
            past_labels["label_template"] = past.label(counted, formatted="{amount}")
    draw_losses = losses_block(study, selection, axis, points)
    # Beside a choice of the priority, the curve and the failures stay those of all.
    split = draw_losses is not None and len(draw_losses["priorities"]) > 1
    traffic = ", all demands" if split else ""
    cost_selection = dict(
        selection, cost_metric="power" if metric == "power" else "capex"
    )
    if "cost_power" in study.report.get("metrics", ()):
        cost_selection["cost_normalization"] = "healthy_delivery"
    readings = {
        name: {
            "area" if key == "delivery" else key: {
                **entry["value"],
                "weight_kind": kind,
            }
            for key, entry in _variant_values(study.snapshot, {}, rows).items()
        }
        for name, kinds in per_run.items()
        if len(kinds) == 1
        for kind, rows in kinds.items()
    }
    cost = cost_view(study, cost_selection, points)
    if cost["status"] == "ready":
        for key, label in (("capex", "CAPEX"), ("power", "Power")):
            priced = (
                cost
                if key == cost["metric"]
                else cost_view(study, {**cost_selection, "cost_metric": key}, points)
            )
            by_key = {_key(item["variant"]): item for item in priced["variants"]}
            for item in priced["runs"]:
                readings.setdefault(item["row"], {})[key] = item["total"]
            unit = next((item["total"].get("unit") for item in by_key.values()), None)
            metrics.append(
                dict(
                    key=key,
                    label=label,
                    unit=unit,
                    distribution=None,
                    display="number",
                    note=points.median,
                )
            )
            for entry_key, variant in variants.items():
                if entry_key in by_key:
                    item = by_key[entry_key]
                    cell = dict(
                        value=item["total"],
                        bounds=item["bounds"],
                        table_query=item["bounds"][0]["table_query"],
                    )
                elif any(
                    _key(run["variant"]) == entry_key and "exact" in run["total"]
                    for run in priced["runs"]
                ):
                    cell = dict(value=Reading(None, reason="no-common-points").view())
                else:
                    continue
                if points.total > 1:
                    cell["points"] = points.counts(priced["common_points"])
                variant["values"][key] = cell
    claims = apply_plan_claims(study, variants, selection, axis, readings, points)
    apply_value_ratios(study, variants, axis, readings)
    load_comparison = apply_offers(study, variants, selection, axis, claims)
    if any("alpha_star" in item["values"] for item in variants.values()):
        named = dict(key="alpha_star", label="Scale α*")
        if (
            selection.get("question") == study.report.get("max_scale")
            and all(row.healthy and not row.state for row in observations)
            and all(_same_scale(item["values"]) for item in variants.values())
            and (shown := [item for item in metrics if item["key"] == "scale"])
        ):
            # The question has no case but the one that the plan reads.
            shown[0].update(named)
        else:
            metrics.append(
                dict(
                    named,
                    unit=None,
                    distribution=None,
                    display="ratio",
                    note=points.median,
                )
            )
    return dict(
        status=status,
        snapshot=study.snapshot,
        source=study.source,
        title=screen_title(study.report, selection.get("question"), study.expected),
        selection=selection,
        choices=choices,
        open_case=open_case,
        progress=study.progress,
        axes=study.axes,
        axis_label=axis.replace("_", " ").capitalize() if axis else "Variant",
        pooled=pooled,
        metrics=metrics,
        limits=[limit.view(counted) for limit in requested],
        variants=list(variants.values()),
        distribution=dict(
            metric=metric,
            label=_METRIC_NOTES[metric] + traffic,
            display=DISPLAY.get(metric, "number"),
            curve="loss_bounds"
            if timed_loss
            else "at_or_above"
            if metric in _HIGHER_IS_BETTER
            else "above",
            unit=chosen["unit"] if chosen else None,
            limit=limit,
            past={
                key: label + traffic if label else label
                for key, label in past_labels.items()
            },
            series=distribution,
            basis="run" if timed else "case",
        )
        if distributed
        else None,
        failure_kinds=groups,
        participants=participants,
        cost=cost,
        claims=claims,
        load_comparison=load_comparison,
        bottleneck=bottleneck_view(study, selection, axis),
        draw_losses=draw_losses,
        extra_capacity=capacity_view(study, selection, axis, pair),
    )
