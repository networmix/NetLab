---
name: netlab
description: Check and run local NetLab models and TopoGen recipes, inspect the cause and effects of a failure, and verify a design comparison from saved evidence.
metadata:
  version: "1.0.0"
---

# NetLab

Use the NetLab CLI for machine JSON and the public Python SDK to declare studies or work with typed results. Use the existing NetLab-Model questions. Open saved runs and plans through NetLab's readers.

## Check, run and inspect

Start in a fresh project directory with a compatible NetLab build. Create the three shared-duct models from the NetLab README under `plans/`. Use `shared.yaml`, `upgraded.yaml` and `rerouted.yaml`.

```sh
netlab --json check plans/shared.yaml
netlab --json run plans --output-dir records
netlab --json inspect records/shared.run.json --question /duct-cut --case 1
```

For another run, omit `--output-dir` to create `results/plans-1`, then
`results/plans-2` and so on. Use the directory printed on stderr.
An explicit directory requires unused record and plan names. Python
`run_jobs` and `write_plan` also refuse replacement by default.

`--json` writes one `netlab-cli/1` object to stdout with `command`, `ok`, `data` and `issues`. Start with `summary` in each row of `run` and in the `data` of `inspect` and `compare`: it gives the healthy delivery, the worst case, BAC and loss with exact numbers. Read progress and diagnostics on stderr and check exit status. Exit 2 indicates a usage, validation or artifact error. Exit 1 from run or build indicates an execution or publication failure, an unsuccessful row or incomplete answers. Exit 130 indicates interruption. Inspect a published refusal for its reason and source location. Correct an authorized input or prerequisite and publish a new run before using it as evidence.

A violated bound is a completed answer. Inspect its actual case and compare the same question after a change. Case offsets are zero-based positions in the checked outcome. For this example, the cut of `duct` takes down links `a` and `b` in the shared and upgraded designs, leaving 0 Gb/s of the 80 Gb/s offer. The bypass leaves link `b` up and delivers all 80 Gb/s. All three deliver 80 Gb/s when healthy and when only `a` is down.

## Build a recipe

In the project directory, save `metro.yaml` with a 60 Gb/s traffic demand.

```yaml
units: {rate: Gb/s}
network: {nodes: {DC1: {}, DC2: {}}}
demands: {sync: {source: DC1, destination: DC2, rate: 60}}
```

Copy `plans/shared.yaml` to `metro.yml` and append these lines. The starting
model and its recipe share the same root. Check the generated model without
solving, then build it and inspect `records/metro.run.json`.

```yaml
recipe:
  - traffic: {file: metro.yaml}
```

```sh
netlab --json check metro.yml --input metro.yaml
netlab --json build metro.yml --input metro.yaml --output-dir records
```

`check` can read the named file and the paths explicitly granted by `--input`. Grant each recipe dependency, including files next to the recipe. Resolve dependency references relative to the recipe. `build` applies the same file restrictions when given `--input`. Reserve `build` without `--input` for trusted recipes with unrestricted access. For restricted SDK calls, pass authorized paths as `inputs`, or map each path to the SHA-256 of its selected revision. Keep destinations separate from inputs.

## Compare two saved runs

Repeat `netlab run` without `--output-dir` after an edit and use the suggested
`netlab diff BEFORE AFTER` command. BEFORE and AFTER can also be two run records,
such as two rows of one study. Read `--json` for the edit paths, coordinate
pairs, unpaired rows and reasons for missing deltas. Check the healthy delivery
behind BAC and the offered load behind loss shares. A changed failure population
or a new draw can shift an answer even if the failure law looks the same.
Use `compare` for a study against its pinned baseline.

## Reopen a comparison

Save this as `study.py`. Declare the question, metrics and claim before dispatch. The first invocation creates a fresh `study/` directory. Keep the SHA-256 it prints separately from the project and supply that value for `DIGEST` after restart.

```python
import json
import sys
from pathlib import Path

from netlab import ModelJob, compare, measure, read_plan, read_run, readings, run_jobs, topology, write_plan

if __name__ == "__main__":
    names = ("shared", "upgraded", "rerouted")
    files = [Path("plans", f"{name}.yaml") for name in names]
    output = Path("study")
    if len(sys.argv) == 1:
        report = dict(metrics=["delivered", "bac"], placement="duct-cut", failure_study="duct-down",
                      bw_levels=[1], axis="design", baseline="shared",
                      claims={"gain": dict(variant="rerouted", metric="bac.area", normalization="difference")},
                      family=["gain"], significance=0.05)
        output.mkdir()
        jobs = [ModelJob(name, source, output / f"{name}.run.json", coordinates={"design": name},
                         workers=1, **readings(report)) for name, source in zip(names, files, strict=True)]
        batch = run_jobs(jobs, report=report, inputs=files)
        assert batch.study is not None
        print(write_plan(output / "plan.json", batch.study))
    else:
        _, digest = sys.argv
        plan = read_plan(output / "plan.json", inputs=files, expected_sha256=digest)
        runs = {name: read_run(output / f"{name}.run.json") for name in names}
        claim = compare(plan, runs)["claims"]["gain"]
        row = runs["shared"]
        healthy = measure(row, report=dict(metrics=["delivered"], placement="duct-cut"))["delivered"]["value"]
        cut = row["duct-cut"].cases[1]
        delivery = cut.delivered["sync"]
        print(json.dumps({
            "gain": {key: claim[key] for key in ("estimate", "conclusion")},
            "healthy": [str(healthy["amount"]), healthy["rate_unit"]],
            "after_cut": [str(delivery.amount), delivery.unit],
            "wires_over_duct": topology(cut.model, case=cut).wires_over("duct"),
        }))
```

```sh
python study.py
python study.py DIGEST
netlab --json compare study/plan.json study/shared.run.json study/upgraded.run.json study/rerouted.run.json --plan-sha256 DIGEST --input plans/shared.yaml --input plans/upgraded.yaml --input plans/rerouted.yaml
```

The paired estimate is a gain of `1.0` in bandwidth availability area. With one usable pair, the claim remains `not established` and has no p-value. Report the estimate and the limit of the evidence. Use the selected failure case to explain the repair. `measure` here gives the healthy reference.

Hand off the original input paths and bytes, the plan, the checked runs and the independently retained digest. `read_plan("study/plan.json")` opens the plan's structure alone. To verify a comparison, supply the producer's digest and explicit grants for every original input. The digest binds the saved plan's bytes, and NetLab checks the authorized input revisions and publication receipts when comparing. Keep the original declared plan even when a run fails. If the digest is unavailable or the inputs have changed, inspect the plan and saved runs individually. Declare and run a new study for a new revision.
