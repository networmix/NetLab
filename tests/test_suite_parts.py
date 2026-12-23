"""The parts of the suite cover it, and a gap is reported."""

import json
import shutil
import subprocess
import sys

import pytest

from dev import suite_parts


@pytest.mark.parametrize("count", [1, 3, 4, 7])
def test_every_file_is_in_exactly_one_part(count):
    files = suite_parts.suite_files()
    times = json.loads(suite_parts.TIMES.read_text())

    parts = suite_parts.split(files, times, count)

    assert sorted(file for part in parts for file in part) == files
    assert len(parts) == count and all(parts)


def test_files_are_divided_by_time_and_an_unknown_file_counts_as_average():
    times = {"long": 9, "short": 3, "deleted": 6}

    parts = suite_parts.split(["long", "new", "short"], times, 2)

    assert parts == [["long"], ["new", "short"]]


SUITE = [
    "tests/metrics/test_a.py::TestOne::test_x[a::b/c.py]",
    "tests/test_b.py::test_y",
]


@pytest.fixture
def results(tmp_path):
    """Write a results file for each name and read all of them back."""

    def read(python="3.12", **files):
        read = {}
        for name, cases in files.items():
            path = tmp_path / f"{name}.xml"
            path.write_text(
                "<testsuites><testsuite><properties>"
                f'<property name="python" value="{python}"/></properties>'
                f"{cases}</testsuite></testsuites>"
            )
            read[name] = suite_parts.read_result(path)
        return read

    return read


def _case(module, name, outcome=""):
    return f'<testcase classname="{module}" name="{name}" time="1">{outcome}</testcase>'


X = _case("tests.metrics.test_a.TestOne", "test_x[a::b/c.py]")
Y = _case("tests.test_b", "test_y")


def test_a_suite_that_passed_in_separate_results_has_no_gaps(results):
    assert suite_parts.find_gaps("3.12", SUITE, results(one=X, two=Y)) == []


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        ({"one": X}, "ran 0 times, expected 1: tests.test_b.test_y ()"),
        (
            {"one": X, "two": Y, "three": Y},
            "ran 2 times, expected 1: tests.test_b.test_y (two, three)",
        ),
        (
            {"one": X, "two": Y + Y},
            "ran 2 times, expected 1: tests.test_b.test_y (two, two)",
        ),
        (
            {"one": X, "two": Y + _case("tests.test_b", "test_z")},
            "ran 1 times, expected 0: tests.test_b.test_z (two)",
        ),
    ],
)
def test_a_test_that_did_not_run_once_is_reported(results, files, problem):
    assert suite_parts.find_gaps("3.12", SUITE, results(**files)) == [problem]


def test_a_result_of_another_python_is_reported(results):
    read = results(one=X) | results(python="3.13", two=Y)

    assert suite_parts.find_gaps("3.12", SUITE, read) == [
        "Python 3.13, expected 3.12: two"
    ]


def test_an_empty_suite_is_reported():
    assert suite_parts.find_gaps("3.12", [], {}) == ["the suite is empty"]


def test_only_a_passed_test_counts(tmp_path, monkeypatch):
    """The results come from pytest itself, so the check follows its spelling."""
    shutil.copy(suite_parts.CHECKOUT / "conftest.py", tmp_path)
    (tmp_path / "test_outcomes.py").write_text(
        """
import pytest

@pytest.fixture
def broken():
    raise ValueError

def test_passes(): pass
def test_fails(): assert False
def test_errors(broken): pass
def test_skips(): pytest.skip("no Node.js")
@pytest.mark.xfail
def test_fails_as_expected(): assert False
@pytest.mark.xfail(run=False)
def test_is_not_run(): pass
"""
    )
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    collected = subprocess.run(
        [*command, "--collect-only"], cwd=tmp_path, capture_output=True, text=True
    )
    subprocess.run(
        [*command, "--junitxml=junit.xml"], cwd=tmp_path, capture_output=True
    )
    suite = [line for line in collected.stdout.splitlines() if "::" in line]

    result = suite_parts.read_result(tmp_path / "junit.xml")
    problems = suite_parts.find_gaps(
        "{}.{}".format(*sys.version_info), suite, {"r": result}
    )

    assert len(suite) == 6
    assert problems == [
        "error: test_outcomes.test_errors (r)",
        "failure: test_outcomes.test_fails (r)",
        "skipped: test_outcomes.test_fails_as_expected (r)",
        "skipped: test_outcomes.test_is_not_run (r)",
        "skipped: test_outcomes.test_skips (r)",
    ]
