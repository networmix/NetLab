"""Keep exact answer fields on the shared text conversion path."""

import ast
from fractions import Fraction
from pathlib import Path

from netlab._comparison import ScalarReading, pack_scalar, unpack_scalar
from netlab.results import Quantity


def test_long_quantities_keep_exact_values_across_worker_transport():
    denominator = 10**6000 + 1
    quantity = Quantity(Fraction(denominator - 1, 3 * denominator), "s")
    reading = ScalarReading(quantity.amount, "s", horizon=quantity)
    assert unpack_scalar(pack_scalar(reading)) == reading
    assert "about 0.333333333333" in repr(quantity)


def _literal_exact(node):
    return isinstance(node, ast.Constant) and node.value == "exact"


def _from_text(node):
    if isinstance(node, ast.Subscript):
        return _literal_exact(node.slice)
    if isinstance(node, ast.Call):
        return (isinstance(node.func, ast.Name) and node.func.id == "str") or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and bool(node.args)
            and _literal_exact(node.args[0])
        )
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _exact_value(node):
    return (
        isinstance(node, ast.Attribute)
        and node.attr in {"amount", "denominator", "numerator"}
    ) or (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Fraction"
    )


def test_direct_exact_literals_and_fields_use_the_shared_codec():
    root = Path(__file__).resolve().parents[1]
    failures = []
    for package in ("netlab", "netlab_ui"):
        for path in sorted((root / package).rglob("*.py")):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    name = node.func.id
                    if len(node.args) != 1:
                        continue
                    (value,) = node.args
                    if (name == "Fraction" and _from_text(value)) or (
                        name in {"str", "repr"} and _exact_value(value)
                    ):
                        failures.append(f"{path.relative_to(root)}:{node.lineno}")
                if isinstance(node, ast.FormattedValue) and _exact_value(node.value):
                    failures.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not failures, (
        "Use read_fraction, fraction_text or display_number:\n" + "\n".join(failures)
    )
