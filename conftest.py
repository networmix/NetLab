"""Shared by all tests of the repository."""

import sys

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolate_netlab_cache(tmp_path_factory):
    """Keep the test process and its workers in a temporary cache."""
    cache_home = tmp_path_factory.mktemp("netlab-home")
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("HOME", str(cache_home))
        environment.setenv("XDG_CACHE_HOME", str(cache_home / ".cache"))
        yield


@pytest.fixture(scope="session", autouse=True)
def _record_python(record_testsuite_property):
    """Name the running Python in the results file. dev/suite_parts.py checks it."""
    record_testsuite_property("python", "{}.{}".format(*sys.version_info))
