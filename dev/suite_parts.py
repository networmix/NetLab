"""Split the tests into parts of similar length and check that nothing was left out.

files 2/3             print the test files of the second of three parts
check SUITE RESULT... compare the results with the output of pytest --collect-only -q
times RESULT...       write the seconds of each test file to dev/suite_times.json

A RESULT is a file written by pytest --junitxml.
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import mean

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


def read_results(path: Path) -> dict[str, float]:
    """Seconds spent on each test of a results file."""
    seconds: dict[str, float] = {}
    for case in ElementTree.parse(path).getroot().iter("testcase"):
        name = f"{case.get('classname')}.{case.get('name')}"
        seconds[name] = seconds.get(name, 0) + float(case.get("time", 0))
    return seconds


def find_gaps(suite: Iterable[str], results: Mapping[str, Iterable[str]]) -> list[str]:
    """Say which tests of the suite did not run in exactly one of the results."""
    expected = {junit_name(node): node for node in suite}
    if not expected:
        return ["the suite is empty"]
    ran: dict[str, str] = {}
    problems = []
    for result, names in results.items():
        for name in names:
            if name not in expected:
                problems.append(f"not in the suite: {name} ({result})")
            elif name in ran:
                problems.append(f"ran twice: {expected[name]} ({ran[name]}, {result})")
            ran[name] = result
    problems += [
        f"did not run: {node}" for name, node in expected.items() if name not in ran
    ]
    return problems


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
    check.add_argument("suite", type=Path)
    check.add_argument("results", type=Path, nargs="+")
    times = commands.add_parser("times")
    times.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "files":
        number, count = args.part
        print(*split(suite_files(), json.loads(TIMES.read_text()), count)[number - 1])
        return

    results = {str(path): read_results(path) for path in args.results}
    if args.command == "check":
        suite = [line for line in args.suite.read_text().splitlines() if "::" in line]
        if problems := find_gaps(suite, results):
            sys.exit("\n".join(problems))
        print(f"{len(suite)} tests, each ran in exactly one of {len(results)} results")
        return

    seconds = {}
    for file in suite_files():
        module = junit_name(file) + "."
        spent = [
            time
            for result in results.values()
            for name, time in result.items()
            if name.startswith(module)
        ]
        if spent:
            seconds[file] = round(sum(spent), 1)
    TIMES.write_text(json.dumps(seconds, indent=2) + "\n")


if __name__ == "__main__":
    main()
