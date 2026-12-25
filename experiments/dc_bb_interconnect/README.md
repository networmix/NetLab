# Compare two backbone designs

This study asks what a larger secondary capacity buys in a backbone with two
planes. Two data centers connect through both planes, and each plane has two
parallel wires between the sites. The first wire carries 100 Gb/s in each
direction. The designs differ only in the second one, `wan-b`, which carries 50
or 100 Gb/s. Each design carries traffic at its own healthy maximum scale,
found from a demand of 100 Gb/s in each direction.

## Run the study

Install NetLab with the renderer of this experiment from the root of a NetLab
checkout:

```bash
python -m pip install '.[visualization]'
```

Save the example as a Python script and run it from the same directory, where
Python finds the `experiments` package. It publishes one run record for each
design, opens and checks the records, and prints the capacity of the secondary
wires, the maximum scale and the worst case of a plane outage. It also draws
the topology as SVG without solving again.

```python
from pathlib import Path

from experiments.dc_bb_interconnect.study import plan, report
from netlab import run_jobs

if __name__ == "__main__":
    output = Path("build/dc-bb-study")
    rows = plan(output)
    run_jobs(rows, overwrite=True)
    results = report(rows)
    for name, result in results.items():
        worst = result.failures["one-plane"].worst
        assert worst is not None
        wire = result.topology.graph["bb-a1"]["bb-b1"]["wan-b1"]
        print(name, f"wan-b={wire['capacity']} Gb/s", result.scale,
              worst.delivered, result.rate_unit, worst.delivery_ratio)
    results["path-b-50"].topology.render_svg(output / "topology.svg", png=False)
```

A second run replaces the two records in `build/dc-bb-study`. Choose another
directory to keep the earlier ones.

PNG output also needs the native Cairo library, on macOS with Homebrew from
`brew install cairo`. After running the example, this command opens the saved
records and writes `build/dc-bb-study/topology.png`. The variable at its start
tells the process where Homebrew keeps the library.

```bash
DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix cairo)/lib" python - <<'PY'
from pathlib import Path

from experiments.dc_bb_interconnect.study import plan, report

output = Path("build/dc-bb-study")
results = report(plan(output))
results["path-b-50"].topology.render_svg(output / "topology.svg", png=True)
PY
```

## Read the results

The first design places 600 Gb/s when healthy and delivers 300 Gb/s after the
loss of one plane. The second places 800 Gb/s and delivers 400 Gb/s under the
same failure. Both deliver half of what they offer, so the ratio alone does not
show the 100 Gb/s between them.

| Study | Failure | Delivery at 50 / 100 Gb/s secondary capacity |
| --- | --- | --- |
| `one-wire` | One 100 Gb/s wire is down in both directions | 400 / 600 Gb/s |
| `one-plane` | Both wires of one plane are down | 300 / 400 Gb/s |
| `eastbound-wire` | Only the eastbound direction of one 100 Gb/s wire is down | 500 / 700 Gb/s |

Each failure study has one row for every case with a positive weight. The
delivery ratio of a case is its delivered traffic divided by its own offered
traffic. It is zero if traffic is offered but no path is left, and there is no
ratio if nothing is offered. Traffic that a case excuses is shown separately.
`worst` is the first case with the lowest ratio, or `None` if no case has one.
The mean is weighted by the chances or by the numbers of draws, and is
unavailable if a case with positive weight has no ratio.

The directional area is another measure: availability relative to the healthy
**delivered** traffic in each direction. For the eastbound cut in the 50 Gb/s
design it is 2/3 eastbound and 1 westbound.

The drawing shows the healthy topology, which both designs share, from the
effective model of the 50 Gb/s design. Dashed WAN lines are the secondary
wires, and parallel wires are drawn separately. `backbone_attachment_counts()`
of the layout gives the number of data center wires at each backbone device.
