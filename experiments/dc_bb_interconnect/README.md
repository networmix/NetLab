# Compare two backbone designs

Two data centers connect through two backbone planes. Each plane has two
parallel wires between sites. The first carries 100 Gb/s in each direction.
The designs differ only in the capacity of the secondary wires (`wan-b`):
50 or 100 Gb/s in each plane. Each design places traffic at its own healthy
maximum scale, starting from 100 Gb/s of demand in each direction.

From the root of a NetLab checkout, run
`python -m pip install '.[visualization]'` to install NetLab with this
experiment's renderer. SVG uses NetworkX for layout. Install native Cairo for PNG.
Save the example as a Python script and run it from the checkout root,
where the `experiments` package is available. The jobs publish two
`netlab-run/3` records. The report reopens and checks the published runs.
It shows each variant's secondary-wire capacity and draws one SVG of the
shared topology without solving again. Repeating the example replaces its two
records in `build/dc-bb-study`. Use a fresh directory to keep an earlier run.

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

On macOS with Homebrew, install Cairo with `brew install cairo`. After
running the example, use the same Python environment from the checkout
root to export `build/dc-bb-study/topology.png`. This opens the two saved
runs and sets the Cairo library path for the rendering process.

```bash
DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix cairo)/lib" python - <<'PY'
from pathlib import Path

from experiments.dc_bb_interconnect.study import plan, report

output = Path("build/dc-bb-study")
results = report(plan(output))
results["path-b-50"].topology.render_svg(output / "topology.svg", png=True)
PY
```

The first design places 600 Gb/s while healthy and delivers 300 Gb/s after
losing one plane. The second places 800 Gb/s and delivers 400 Gb/s under
the same failure. Both deliver half of their own offered demand.

| Study | Failure | Delivery at 50 / 100 Gb/s secondary capacity |
| --- | --- | --- |
| `one-wire` | One 100 Gb/s wire is down in both directions | 400 / 600 Gb/s |
| `one-plane` | Both wires of one plane are down | 300 / 400 Gb/s |
| `eastbound-wire` | Only the eastbound direction of one 100 Gb/s wire is down | 500 / 700 Gb/s |

Each failure study keeps one row per positive-weight case. A case's delivery
ratio divides its delivered traffic by its own offered traffic. An unreachable
path with positive offer can measure zero. A case with no offer has no ratio,
and any excused traffic is shown separately. `worst` is the first case with
the lowest established ratio, or `None` if no case has a ratio. The mean is
weighted by chances or draw counts, and is unavailable if any positive-weight
case lacks a ratio. The directional area instead measures availability against
the healthy **delivered** traffic in each direction. For the directional
cut in the 50 Gb/s design that area is 2/3 eastbound and 1 westbound.

The SVG and PNG draw the shared healthy topology from the effective model
of the 50 Gb/s design. Dashed WAN lines identify the secondary wires
(`wan-b`) in either variant. Parallel wires remain separate. Use
`backbone_attachment_counts()` on the layout to inspect the number of DC
wires per backbone device.
