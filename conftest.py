"""Shared by all tests of the repository."""

import sys

import pytest


@pytest.fixture(scope="session", autouse=True)
def _record_python(record_testsuite_property):
    """Name the running Python in the results file. dev/suite_parts.py checks it."""
    record_testsuite_property("python", "{}.{}".format(*sys.version_info))
