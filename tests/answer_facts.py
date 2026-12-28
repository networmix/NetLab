"""Compare what a page shows of an answer with the line that the terminal prints."""

import re
from collections.abc import Iterator
from fractions import Fraction

_NUMBER = r"(?<![\w.-])\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![\w-])"
_SECONDS = {"d": 86400, "h": 3600, "min": 60, "s": 1, "ms": Fraction(1, 1000)}
_TIME = r"(?<![\w.-])(?:\d+(?:\.\d+)? (?:d|h|min|s|ms)\b ?)+"


def _values(found: object) -> Iterator[tuple[Fraction, object]]:
    """Every number of the facts with its unit, and none that stands only in a text."""
    if isinstance(found, dict):
        if (exact := found.get("exact")) is not None:
            yield Fraction(exact), found["unit"]
        elif found.get("approx") is not None:
            yield Fraction(found["approx"]), found["unit"]
        for name, value in found.items():
            if name not in {"exact", "approx", "unit", "text", "label", "message"}:
                yield from _values(value)
    elif isinstance(found, list):
        for value in found:
            yield from _values(value)
    elif isinstance(found, int) and not isinstance(found, bool):
        yield Fraction(found), None


def numbers_left_out(line: dict) -> list[str]:
    """The numbers of a line of an answer that its facts do not give as numbers."""
    values = list(_values(line["facts"]))
    # A share reads as a percent in one place and as a fraction in another.
    known = [value * scale for value, _ in values for scale in (1, 100)]
    times = [
        value * _SECONDS[unit]
        for value, unit in values
        if isinstance(unit, str) and unit in _SECONDS
    ]
    # The names of a boundary and of a failure count what they leave out.
    text, missing = re.sub(r"and \d+ more\b", "", line["text"]), []

    def told(shown: str, value: Fraction, among: list[Fraction]) -> None:
        places = len(shown.split()[0].partition(".")[2])
        if not any(abs(value - one) <= Fraction(1, 10**places) for one in among):
            missing.append(shown)

    for span in re.findall(_TIME, text):
        parts = re.findall(r"([\d.]+) (\w+)", span)
        value = sum(Fraction(amount) * _SECONDS[unit] for amount, unit in parts)
        told(span.strip(), value, times)
    for shown in re.findall(_NUMBER, re.sub(_TIME, "", text)):
        told(shown, Fraction(shown), known)
    return missing


def answer_line_items(answer: dict) -> list[dict]:
    """The lines of an answer, those of its studies and those about broken limits."""
    studies = [line for study in answer["studies"] for line in study["text"]]
    return [*answer["text"], *studies, *answer.get("broken", [])]
