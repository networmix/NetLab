"""One check of the fields of a screen request, for the command and the server."""

import json
from collections.abc import Callable, Container, Mapping
from difflib import get_close_matches
from typing import Any

Check = Callable[[Any, str], None]


def _typed(expected: str, *types: type) -> Check:
    def check(value: Any, path: str) -> None:
        # A JSON true is no number, although Python counts bool as int.
        if type(value) not in types:
            raise ValueError(f"{path}: expected {expected}")

    return check


_ANY: Check = lambda _value, _path: None  # noqa: E731
_TEXT = _typed("text", str)
_WHOLE = _typed("a whole number", int)
_FLAG = _typed("true or false", bool)
_MAP = _typed("an object", dict)


def _optional(check: Check) -> Check:
    """Accept null where it means that the field is not set."""
    return lambda value, path: None if value is None else check(value, path)


def _choice(*names: str) -> Check:
    def check(value: Any, path: str) -> None:
        if value not in names:
            raise ValueError(f"{path}: expected one of {', '.join(names)}")

    return check


def _list(check: Check = _ANY) -> Check:
    def checked(value: Any, path: str) -> None:
        if not isinstance(value, list):
            raise ValueError(f"{path}: expected a list")
        for index, item in enumerate(value):
            check(item, f"{path}[{index}]")

    return checked


def _map_of(check: Check) -> Check:
    def checked(value: Any, path: str) -> None:
        _MAP(value, path)
        for name, item in value.items():
            check(item, _join(path, name))

    return checked


def _join(path: str, name: str) -> str:
    shown = name if name.isidentifier() else json.dumps(name)
    shown = shown if len(shown) <= 80 else shown[:77] + "..."
    return f"{path}.{shown}" if path else shown


def _object(fields: Mapping[str, Check], required: Container[str] = ()) -> Check:
    def checked(value: Any, path: str) -> None:
        if not isinstance(value, dict):
            raise ValueError(f"{path or 'The request'}: expected an object")
        for name in value:
            if name not in fields:
                close = get_close_matches(name[:80], fields, 1)
                hint = (
                    f"Did you mean {close[0]}?"
                    if close
                    else f"Known fields: {', '.join(fields)}"
                )
                raise ValueError(f"{_join(path, name)}: unknown field. {hint}")
        for name, check in fields.items():
            if name in value:
                check(value[name], _join(path, name))
            elif name in required:
                raise ValueError(f"{_join(path, name)}: missing required field")

    return checked


_OPERATORS = _choice("eq", "ne", "lt", "le", "gt", "ge")
_WEIGHT_KIND = _choice("chance", "occurrences")
_UNIT = _optional(_typed("text or a list", str, list))

_COORDINATE = _object(dict(type=_TEXT, value=_ANY), {"type", "value"})

_SELECTION = _object(
    dict(
        question=_optional(_TEXT),
        study=_optional(_TEXT),
        state=_list(),
        variants=_list(),
        variant_keys=_list(_TEXT),
        seeds=_list(),
        seed_keys=_list(_TEXT),
        records=_list(_TEXT),
        coordinates=_map_of(_list()),
        coordinate_values=_map_of(_COORDINATE),
        axis=_optional(_TEXT),
        cost_metric=_choice("capex", "power"),
        cost_normalization=_choice("total", "healthy_delivery"),
    )
)

_REFERENCE = _object(
    dict(
        record_revision=_TEXT,
        question=_TEXT,
        study_index=_WHOLE,
        case_index=_WHOLE,
        run_index=_WHOLE,
        interval=_WHOLE,
    ),
    {"record_revision", "question", "study_index"},
)


def _case_reference(value: Any, path: str) -> None:
    _REFERENCE(value, path)
    if ("case_index" in value) == ("run_index" in value):
        raise ValueError(f"{path}: give either case_index or run_index")


# Answers repeat a threshold and a filter with their labels, and both can be sent back.
_LIMIT = _object(
    dict(
        metric=_TEXT,
        op=_OPERATORS,
        exact=_TEXT,
        unit=_UNIT,
        label=_TEXT,
        approx=_ANY,
        input=_TEXT,
    ),
    {"metric", "op", "exact"},
)
_FILTER_FIELDS = dict(
    key=_TEXT,
    op=_choice("eq", "ne", "lt", "le", "gt", "ge", "contains"),
    value=_ANY,
    typed=_TEXT,
    text=_TEXT,
    label=_TEXT,
)
_ONE_FILTER = _object(_FILTER_FIELDS, {"key"})
_ANY_FILTER = _object(dict(any=_list(_ONE_FILTER), text=_TEXT, label=_TEXT))


def _filter(value: Any, path: str) -> None:
    either = isinstance(value, dict) and "any" in value
    (_ANY_FILTER if either else _ONE_FILTER)(value, path)


_PAIR = _object(dict(before=_ANY, after=_ANY), {"before", "after"})

_FOCUS = _object(
    dict(
        variant=_ANY,
        variant_key=_TEXT,
        kinds=_optional(_list(_TEXT)),
        weight_kind=_WEIGHT_KIND,
    )
)


def _focus(value: Any, path: str) -> None:
    """A variant is given by its key or by its value."""
    _FOCUS(value, path)
    if not value.keys() & {"variant_key", "variant"}:
        raise ValueError(f"{_join(path, 'variant_key')}: missing required field")


_REQUESTS = {
    "study": _object(
        dict(
            selection=_SELECTION,
            axis=_optional(_TEXT),
            metric=_optional(_TEXT),
            limits=_optional(_list(_LIMIT)),
            limit=_optional(_WHOLE),
            focus=_optional(_focus),
            pair=_optional(_PAIR),
            page=_optional(
                _object(
                    dict(
                        block=_choice("failure_members", "failure_composition"),
                        group=_TEXT,
                        limit=_WHOLE,
                        cursor=_optional(_TEXT),
                    ),
                    {"block", "group"},
                )
            ),
            snapshot=_optional(_TEXT),
        ),
        {"selection"},
    ),
    "variants": _object(
        dict(
            axis=_optional(_TEXT),
            baseline=_optional(_COORDINATE),
            coordinates=_optional(_map_of(_list())),
            coordinate_values=_optional(_map_of(_COORDINATE)),
            seed_keys=_list(_TEXT),
            question=_optional(_TEXT),
            failures=_optional(_TEXT),
            cost_normalization=_choice("total", "healthy_delivery"),
            use_study_question=_FLAG,
            pair=_optional(
                _object(dict(before=_COORDINATE, after=_COORDINATE), {"after"})
            ),
            other=_optional(_TEXT),
            answer_question=_optional(_TEXT),
            other_question=_optional(_TEXT),
            other_scope=_optional(
                _object(
                    dict(question=_TEXT, study=_optional(_TEXT)), {"question", "study"}
                )
            ),
            other_variant=_optional(_TEXT),
            steps=_WHOLE,
            sources=_WHOLE,
            snapshot=_optional(_TEXT),
        )
    ),
    "table": _object(
        dict(
            selection=_SELECTION,
            table=_optional(_TEXT),
            filters=_list(_filter),
            sort=_list(_object(dict(key=_TEXT, order=_choice("asc", "desc")), {"key"})),
            group_by=_list(_TEXT),
            pivot=_optional(_TEXT),
            value=_optional(_TEXT),
            limit=_WHOLE,
            cursor=_optional(_TEXT),
            format=_choice("json", "csv"),
            load_ref=_optional(_case_reference),
            snapshot=_optional(_TEXT),
            include_axes=_FLAG,
        ),
        {"selection"},
    ),
    "case": _object(
        dict(
            ref=_case_reference,
            axis=_optional(_TEXT),
            demand=_optional(_TEXT),
            map=_FLAG,
            loads=_FLAG,
            opened=_optional(_list(_MAP)),
            page=_optional(
                _object(
                    dict(
                        block=_choice("cases", "losses", "objects"),
                        limit=_WHOLE,
                        cursor=_optional(_TEXT),
                        sites=_optional(_list()),
                        route=_optional(_WHOLE),
                        through=_optional(_MAP),
                        down=_FLAG,
                        failed=_FLAG,
                        query=_TEXT,
                    )
                )
            ),
            failure_group=_optional(_TEXT),
            snapshot=_optional(_TEXT),
        ),
        {"ref"},
    ),
}


def check_request(screen: str, request: Any) -> dict:
    """Return a request whose fields the screen reads, or name the wrong field."""
    _REQUESTS[screen](request, "")
    return request
