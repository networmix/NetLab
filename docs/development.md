# Develop NetLab

From the NetLab source tree, run `make dev` to install `.[dev,sim]`
in `venv` and set up pre-commit hooks. The `dev` extra includes TopoGen's
geography dependencies for the hose traffic test. The `sim` extra supplies
NetLab-Sim for time questions and type checks.
Supported dependency versions are listed in [pyproject.toml](../pyproject.toml).

Activate the environment for the guide examples.

```bash
source venv/bin/activate
```

```bash
make check-ci
```

This checks formatting, lint, types, model runs and metrics from published
records. CI installs `.[dev,sim]` so Pyright can resolve NetLab-Sim and
the time tests run. See the [fixture inventory](../tests/data/README.md) and
[metric verification guide](../dev/METRICS_VERIFICATION.md).

In Superset, `bash .superset/workspace.sh setup` installs the same extras
and copies missing untracked `.env` files from the root checkout. The Run
button executes `make check-ci`.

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
