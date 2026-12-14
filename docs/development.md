# Develop NetLab

From the root of a clean checkout, use Python 3.11–3.13 to install the same
dependencies as CI. This requires Git to fetch the pinned sources and a C++
toolchain to build NetGraph-Core.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r dev/requirements-ci.txt '.[dev,sim]'
make check-ci
```

The [CI requirements file](../dev/requirements-ci.txt) pins the sibling
projects to GitHub commits. [pyproject.toml](../pyproject.toml) defines the
supported versions. The `dev` extra includes TopoGen's geography dependencies,
and the `sim` extra supplies NetLab-Sim for time tests and type checking.

`make check-ci` checks formatting, lint, types, model runs and metrics from
published records. See the [fixture inventory](../tests/data/README.md) and
[metric verification guide](../dev/METRICS_VERIFICATION.md).

To set up pre-commit hooks, run `python -m pre_commit install --install-hooks`.
In Superset, the Run button executes `make check-ci`.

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
