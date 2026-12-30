---
name: netlab
description: Check and run local NetLab models and TopoGen recipes, inspect the cause and effects of a failure, and verify a design comparison from saved evidence.
metadata:
  version: "1.0.0"
---

# NetLab

NetLab answers questions about a network model: what a failure takes down, how much traffic it costs, and how designs compare. Use the `netlab` command with `--json` for machine-readable answers, and the Python SDK to declare studies or work with typed results. Ask the questions that NetLab-Model already has rather than computing answers from the model yourself, and open saved runs and plans with NetLab's readers, which check them.

## Check, run and inspect

Start in a fresh project directory with NetLab installed. Create the three shared-duct models of the NetLab README as `plans/shared.yaml`, `plans/upgraded.yaml` and `plans/rerouted.yaml`.

```sh
netlab --json check plans/shared.yaml
netlab --json run plans --output-dir records
netlab --json inspect records/shared.run.json --question /duct-cut --case 1
```

For another run, omit `--output-dir`: NetLab creates `results/plans-1`, then `results/plans-2` and so on, and prints the directory on stderr. In a directory that you name, the names of the records and plans must be unused. `run_jobs` and `write_plan` in Python also refuse to replace files by default.

For commands other than `ui`, `--json` writes one `netlab-cli/1` object to stdout with `command`, `ok`, `data` and `issues`. Progress and diagnostics go to stderr. Start with `summary` in each row of `run` and in the `data` of `inspect` and `compare`: it gives the healthy delivery, the worst case, BAC and loss with exact numbers.

Check the exit status:

- 0: the command completed. This includes inspecting a refused run or comparing designs with an unestablished claim.
- 1: execution or publication failed, or `run` or `build` had an unsuccessful row, an unanswered question or a time run that did not cover its whole window.
- 2: the usage, the input or a record is invalid.
- 130: the command was interrupted.

A published refusal gives the reason and, when available, a location in the source. If validation or publication fails before a record is written, read `issues` in the reply. Correct the input or the missing prerequisite, if you are authorized to change it, and publish a new run before you use the result as evidence.

A violated bound is a completed answer. Inspect the case that violates it and compare the same question after a change. Case offsets are zero-based positions in the checked outcome. In this example the cut of `duct` takes down links `a` and `b` in the shared and upgraded designs, which leaves 0 Gb/s of the 80 Gb/s offer. The bypass keeps link `b` up and delivers all 80 Gb/s. All three designs deliver 80 Gb/s when healthy and when only `a` is down.

## Build a recipe

A recipe changes a starting model in steps before it is solved. This one adds a demand from a second file. In the project directory, save the 60 Gb/s demand as `metro.yaml`.

```yaml
units: {rate: Gb/s}
network: {nodes: {DC1: {}, DC2: {}}}
demands: {sync: {source: DC1, destination: DC2, rate: 60}}
```

Copy `plans/shared.yaml` to `metro.yml` and append these lines, since a starting model and its recipe can share one file.

```yaml
recipe:
  - traffic: {file: metro.yaml}
```

Check the generated model without solving it, then build it and inspect `records/metro.run.json`.

```sh
netlab --json check metro.yml --input metro.yaml
netlab --json build metro.yml --input metro.yaml --output-dir records
```

`check` reads only the file you name and the paths you grant with `--input`. Grant every file that the recipe reads, including those next to it. A recipe names these files relative to its own directory, but `--input` takes a path relative to the directory where you run the command, or an absolute one. For `recipes/metro.yml` that reads `metro.yaml`, the grant is therefore `--input recipes/metro.yaml`. With at least one `--input`, `build` and `run` apply the same restriction. Without one they can read any file, so use that form only for recipes you trust. In Python, pass the authorized paths as `inputs`, or map each path to the SHA-256 of the revision you selected. Keep output files separate from inputs.

## Compare two saved runs

After an edit, repeat `netlab run` without `--output-dir` and use the `netlab diff BEFORE AFTER` command that it suggests. BEFORE and AFTER can also be two run records, such as two rows of one study. With `--json` the answer has the paths of the edits, the pairs of coordinates, the rows without a pair and the reasons for missing differences.

`BW@90` and `BAC` compare delivery with the healthy network, counting excused traffic as missing. `max_loss` excuses a flow if all its sources or all its destinations are down. The weights behind BW and BAC describe the cases in the question. Interpret them as shares of time only when the cases represent network states at a random instant, as with `probability: steady_state` for all failures. Draws give estimates.

Before you report a difference, check the delivery without failures behind BAC and the offered load behind shares of loss. A changed set of elements that can fail, or a new draw, can shift an answer even if the failure law looks the same. To judge a study against its pinned baseline, use `compare` instead.

## Reopen a comparison

A comparison is evidence only if its question, metrics and claim were declared before the run. Save this as `study.py`. The first call creates the directory `study/`, runs the rows and prints the SHA-256 of the plan. Keep that value separately from the project, and give it as `DIGEST` in the later calls.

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

The paired estimate is a gain of `1.0` in bandwidth availability area. With one usable pair the claim remains `not established` and has no p-value, so report the estimate together with this limit of the evidence. Use the selected failure case to explain what the repair changes. `measure` in this script gives the healthy reference.

To hand the comparison over, give the original input files at their paths, the plan, the checked runs and, separately, the digest. `read_plan("study/plan.json")` alone opens only the structure of the plan. Verifying the comparison takes the digest from the producer and an explicit grant for every original input: the digest binds the bytes of the plan, and NetLab checks the inputs and the publication receipts when it compares.

Keep the declared plan even if a run fails. If the digest is unavailable or the inputs have changed, inspect the plan and the saved runs individually, and declare and run a new study for the new revision.
