"""Split the tests into parts of similar length and check that all of them passed.

files 2/3             print the test files of the second of three parts
check PYTHON SUITE RESULT...
                      compare the results of one Python version, such as 3.12,
                      with the output of pytest --collect-only -q
times RESULT...       write the seconds of each test file to dev/suite_times.json

A RESULT is a file written by pytest --junitxml.
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ElementTree
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import mean
from typing import NamedTuple

CHECKOUT = Path(__file__).resolve().parents[1]
TIMES = CHECKOUT / "dev/suite_times.json"


def suite_files() -> list[str]:
    tests = CHECKOUT / "tests"
    return sorted(
        path.relative_to(CHECKOUT).as_posix() for path in tests.rglob("test_*.py")
    )


def split(
    files: Iterable[str], times: Mapping[str, float], count: int
) -> list[list[str]]:
    """Give each file, longest first, to the part that is shortest so far.

    A file without a measured time counts as an average one.
    """
    average = mean(times.values())
    seconds = {file: times.get(file, average) for file in files}
    parts: list[list[str]] = [[] for _ in range(count)]
    lengths = [0.0] * count
    for file in sorted(seconds, key=lambda file: (-seconds[file], file)):
        shortest = lengths.index(min(lengths))
        parts[shortest].append(file)
        lengths[shortest] += seconds[file]
    return [sorted(part) for part in parts]


def junit_name(node: str) -> str:
    """The name of a collected test as a results file spells it."""
    address, bracket, parameters = node.partition("[")
    file, *names = address.split("::")
    module = file.removesuffix(".py").replace("/", ".")
    return ".".join([module, *names]) + bracket + parameters


class Case(NamedTuple):
    name: str
    outcome: str  # passed, failure, error or skipped; an expected failure is skipped
    seconds: float


class Result(NamedTuple):
    python: str | None  # the version that ran the tests
    cases: list[Case]


def read_result(path: Path) -> Result:
    root = ElementTree.parse(path).getroot()
    python = root.find("testsuite/properties/property[@name='python']")
    cases = []
    for case in root.iter("testcase"):
        outcomes = [
            child.tag for child in case if child.tag in ("failure", "error", "skipped")
        ]
        cases.append(
            Case(
                f"{case.get('classname')}.{case.get('name')}",
                outcomes[0] if outcomes else "passed",
                float(case.get("time", 0)),
            )
        )
    return Result(None if python is None else python.get("value"), cases)


def find_gaps(
    python: str, suite: Iterable[str], results: Mapping[str, Result]
) -> list[str]:
    """Say what keeps the results from showing that the suite passed on this Python.

    Each test must have passed in exactly one result.
    """
    expected = Counter(map(junit_name, suite))
    if not expected:
        return ["the suite is empty"]
    problems = []
    places = defaultdict(list)
    for name, result in results.items():
        if result.python != python:
            problems.append(f"Python {result.python}, expected {python}: {name}")
        for case in result.cases:
            places[case.name].append(name)
            if case.outcome != "passed":
                problems.append(f"{case.outcome}: {case.name} ({name})")
    for name in expected.keys() | places.keys():
        if len(places[name]) != expected[name]:
            problems.append(
                f"ran {len(places[name])} times, expected {expected[name]}: {name} "
                f"({', '.join(places[name])})"
            )
    return sorted(problems)


def part_number(text: str) -> tuple[int, int]:
    number, _, count = text.partition("/")
    if not 1 <= int(number) <= int(count):
        raise ValueError(text)
    return int(number), int(count)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    files = commands.add_parser("files")
    files.add_argument("part", type=part_number, metavar="NUMBER/COUNT")
    check = commands.add_parser("check")
    check.add_argument("python")
    check.add_argument("suite", type=Path)
    check.add_argument("results", type=Path, nargs="+")
    times = commands.add_parser("times")
    times.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "files":
        number, count = args.part
        print(*split(suite_files(), json.loads(TIMES.read_text()), count)[number - 1])
        return

    if missing := [str(path) for path in args.results if not path.is_file()]:
        sys.exit(f"no results: {', '.join(missing)}")
    results = {str(path): read_result(path) for path in args.results}
    if args.command == "check":
        suite = [line for line in args.suite.read_text().splitlines() if "::" in line]
        if problems := find_gaps(args.python, suite, results):
            sys.exit("\n".join(problems))
        print(
            f"{len(suite)} tests, each passed in exactly one of {len(results)} results"
        )
        return

    seconds = {}
    for file in suite_files():
        module = junit_name(file) + "."
        spent = [
            case.seconds
            for result in results.values()
            for case in result.cases
            if case.name.startswith(module)
        ]
        if spent:
            seconds[file] = round(sum(spent), 1)
    TIMES.write_text(json.dumps(seconds, indent=2) + "\n")


if __name__ == "__main__":
    main()
