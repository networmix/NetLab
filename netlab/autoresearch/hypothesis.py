"""Read research parameter templates and validate proposed values."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional, cast

from netlab_model import Document, read_document

from ._documents import is_number, refusal

_SPEC_KEYS = {
    "int": {"type", "range", "step", "default", "description"},
    "float": {"type", "range", "step", "default", "description"},
    "enum": {"type", "values", "default", "description"},
}


@dataclass
class ParamDef:
    name: str
    type: Literal["int", "float", "enum"]
    range: Optional[tuple[float, float]] = None  # for int/float; ints for int
    step: Optional[float] = None  # for int/float; an int for int
    values: Optional[list[str | int | float]] = None  # for enum
    default: Any = None
    description: str = ""


class HypothesisTemplate:
    """Load parameter types, ranges, and defaults from hypothesis_template.yml.

    The file is read under the model language's reading rules. It holds one
    ``params`` map; each parameter is ``int``, ``float`` or ``enum``. An int
    parameter's bounds and step are written as integers.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._params: dict[str, ParamDef] = {}
        self._parse(path)

    def _parse(self, path: Path) -> None:
        document = read_document(path.read_bytes(), name=str(path))
        data = document.data()
        assert isinstance(data, dict)
        if set(data) != {"params"}:
            unknown = sorted(map(str, data.keys() - {"params"}))
            if unknown:
                raise refusal(document, f"unknown keys: {', '.join(unknown)}")
            raise refusal(document, "needs params")
        params = data["params"]
        if not isinstance(params, dict):
            raise refusal(document, "params must be a map", "params")
        for name, spec in params.items():
            self._params[str(name)] = _param(document, name, spec)

    @property
    def params(self) -> dict[str, ParamDef]:
        return dict(self._params)

    def validate_hypothesis(self, params: dict[str, Any]) -> list[str]:
        """Returns list of error messages. Empty = valid."""
        errors: list[str] = []

        for name in params:
            if name not in self._params:
                errors.append(f"Unrecognized parameter: {name}")

        for name, _pdef in self._params.items():
            if name not in params:
                errors.append(f"Missing required parameter: {name}")

        for name, value in params.items():
            if name in self._params:
                error = _value_error(self._params[name], value)
                if error:
                    errors.append(f"Parameter {name}: {error}")

        return errors


def _value_error(pdef: ParamDef, value: object) -> str | None:
    """Why a value is not one the parameter takes, or None."""
    if pdef.type == "enum":
        if not any(type(value) is type(v) and value == v for v in pdef.values or []):
            return f"value {value!r} not in allowed values {pdef.values}"
        return None
    if not is_number(value) or (pdef.type == "int" and type(value) is not int):
        if pdef.type == "float" and isinstance(value, float):
            return "value must be finite"
        return f"expected type {pdef.type}, got {type(value).__name__}"
    assert isinstance(value, (int, float))
    if pdef.range is not None:
        low, high = pdef.range
        if value < low or value > high:
            return f"value {value} out of range [{low}, {high}]"
    return None


def _param(document: Document, name: str | int | float, spec: object) -> ParamDef:
    """One parameter definition; refuse a field it does not take or cannot read.

    A default must be a value the parameter takes.
    """
    definition = _definition(document, name, spec)
    assert isinstance(spec, dict)
    if "default" in spec:
        error = _value_error(definition, spec["default"])
        if error:
            raise refusal(
                document,
                f"Parameter {name}: default: {error}",
                "params",
                name,
                "default",
            )
    return definition


def _definition(document: Document, name: str | int | float, spec: object) -> ParamDef:
    """One parameter definition; refuse a field it does not take or cannot read."""
    label = f"Parameter {name}"

    def refused(message: str, *field: str) -> ValueError:
        return refusal(document, f"{label}: {message}", "params", name, *field)

    if not isinstance(name, str):
        raise refused("a parameter name is text")
    if not isinstance(spec, dict):
        raise refused("a parameter is a map")
    ptype = spec.get("type")
    if ptype not in ("int", "float", "enum"):
        raise refused(f"unsupported type {ptype!r}; types: int, float, enum")
    unknown = sorted(map(str, spec.keys() - _SPEC_KEYS[ptype]))
    if unknown:
        raise refused(f"a {ptype} parameter takes no {', '.join(unknown)}")
    description = spec.get("description", "")
    if not isinstance(description, str):
        raise refused("description must be text", "description")
    definition = ParamDef(
        name=name, type=ptype, default=spec.get("default"), description=description
    )
    if ptype == "enum":
        if not isinstance(spec.get("values"), list) or not spec["values"]:
            field = ("values",) if "values" in spec else ()
            raise refused("enum values must be a nonempty list", *field)
        values = spec["values"]
        if not all(is_number(v) or (type(v) is str and "\n" not in v) for v in values):
            raise refused(
                "enum values must be finite numbers or single-line strings", "values"
            )
        if len({(type(v), v) for v in values}) != len(values):
            raise refused("enum values must be distinct", "values")
        definition.values = values
        return definition
    whole = ptype == "int"
    kind = "an integer" if whole else "a finite number"

    def number(value: object) -> bool:
        if not is_number(value):
            return False
        if whole:
            return type(value) is int
        # A float parameter's bounds become floats: a larger integer has none.
        return abs(cast(float, value)) <= sys.float_info.max

    if "range" in spec:
        bounds = spec["range"]
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not all(map(number, bounds))
        ):
            raise refused(f"range must be two bounds, each {kind}", "range")
        low, high = bounds
        if low > high:
            raise refused("range must not decrease", "range")
        definition.range = (low, high) if whole else (float(low), float(high))
    if "step" in spec:
        step = spec["step"]
        if not number(step) or step <= 0:
            raise refused(f"step must be {kind} above zero", "step")
        definition.step = step if whole else float(step)
    return definition


class Hypothesis:
    """Parameter values with template validation and a stable hash."""

    def __init__(self, params: Mapping[str, Any], template: HypothesisTemplate) -> None:
        self._params = dict(params)
        self._template = template

    @property
    def params(self) -> dict[str, Any]:
        return dict(self._params)

    @property
    def params_hash(self) -> str:
        """Hash parameter values independently of dictionary key order."""
        normalized = json.dumps(self._params, sort_keys=True, allow_nan=False)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def validate(self) -> list[str]:
        """Returns list of error messages. Empty = valid."""
        return self._template.validate_hypothesis(self._params)
