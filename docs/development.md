# Develop NetLab

From the root of a clean checkout, use Python 3.11–3.13 to install the same
dependencies as CI. This requires Git to fetch the pinned sources and a
C++20 toolchain to build NetGraph-Core. Optional PNG rendering and its
tests need native Cairo (`libcairo2` on Ubuntu).

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r dev/requirements-ci.txt '.[dev,sim]'
make check-ci
```

On macOS, if `cairocffi` cannot find an installed Homebrew Cairo, use the
following command. The library path applies only to Python processes
launched by this check.

```bash
make PYTHON="env DYLD_FALLBACK_LIBRARY_PATH=$(brew --prefix cairo)/lib venv/bin/python" check-ci
```

The [CI requirements file](../dev/requirements-ci.txt) pins the sibling
projects for source-checkout verification. [pyproject.toml](../pyproject.toml)
defines the supported versions. The `dev` extra includes visualization and
TopoGen's geography dependencies. The `sim` extra supplies NetLab-Sim for
time tests and type checking.

`make check-ci` checks formatting, lint, types, model runs and metrics from
published records. After editing a core command or the code it calls,
repeat the install before running the suite so subprocess tests use your
changes. For an editable verification install, replace the last pip
command with `python -m pip install -r dev/requirements-ci.txt -e '.[dev,sim]'`.
`make dev` assumes that pip can already resolve compatible sibling packages.

See also the [fixture inventory](../tests/data/README.md)
and [metric verification guide](../dev/METRICS_VERIFICATION.md).

To set up pre-commit hooks, run `python -m pre_commit install --install-hooks`.
In Superset, the Run button executes `make check-ci`.

## What CI runs

[CI](../.github/workflows/python-test.yml) builds the packages once for each
Python version. These jobs then install them and run at the same time, and a
failed job does not stop the others:

- lint and types;
- three parts of the tests, with coverage;
- the archives, live metrics and UI tests against the installed wheel;
- the UI in Chromium, on Python 3.12 only.

The last job, "All checks", passes only if every other job succeeded. For each
Python version it also compares the results with the list of all collected
tests: each test must have passed in exactly one job, on that version. A
skipped test or an expected failure does not count. The job prints the
coverage of the three parts together.

`make test PART=2/3` runs the second part. The parts are made of whole test
files: [suite_parts.py](../dev/suite_parts.py) takes the files from the longest
to the shortest and gives each to the part that is shortest so far. The times
are in [suite_times.json](../dev/suite_times.json). A file that is not there
counts as an average one, so a new file needs no entry. When the parts drift
apart, download the `results-3.13-part-*` artifacts of a CI run and update the
times from them:

```bash
python dev/suite_parts.py times results-3.13-part-*/junit.xml
```

## Check local engine and generator changes

Pass the paths of your NetGraph, NetGraph-Core and NetLab-TopoGen checkouts
to the integration script.

```bash
bash dev/check_ngraph_integration.sh /path/to/NetGraph /path/to/NetGraph-Core /path/to/NetLab-TopoGen
```

The script builds Core and installs
`.[dev,sim]` with the selected NetGraph checkout. The temporary environment
installs the selected TopoGen checkout with its `geography` extra and
installs NetLab-Sim for type checking and time questions. The script saves
source revisions, dependency versions and results under `build/ngraph-integration/`.
