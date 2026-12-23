"""The parts of the suite cover it, and a gap is reported."""

import json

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


def test_a_gap_between_the_suite_and_the_results_is_reported(tmp_path):
    suite = [
        "tests/metrics/test_a.py::TestOne::test_x[a::b/c.py]",
        "tests/test_b.py::test_y",
        "tests/test_b.py::test_z",
    ]
    xml = '<testsuites><testsuite><testcase classname="{}" name="{}" time="1"/>'
    end = "</testsuite></testsuites>"
    first, second = tmp_path / "first.xml", tmp_path / "second.xml"
    first.write_text(
        xml.format("tests.metrics.test_a.TestOne", "test_x[a::b/c.py]") + end
    )
    second.write_text(xml.format("tests.test_b", "test_y") + end)
    one, two = map(suite_parts.read_results, (first, second))

    assert suite_parts.find_gaps(suite[:2], {"1": one, "2": two}) == []
    assert suite_parts.find_gaps(suite, {"1": one, "2": two}) == [
        "did not run: tests/test_b.py::test_z"
    ]
    assert suite_parts.find_gaps(suite[:2], {"1": one, "2": two, "3": two}) == [
        "ran twice: tests/test_b.py::test_y (2, 3)"
    ]
    assert suite_parts.find_gaps(suite[:1], {"1": one, "2": two}) == [
        "not in the suite: tests.test_b.test_y (2)"
    ]
    assert suite_parts.find_gaps([], {}) == ["the suite is empty"]
