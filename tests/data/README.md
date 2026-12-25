# Test models

The tests run the NetLab-Model files in `models/` and compare the answers, both
of runs in the same process and of published records, with values derived by
hand. The networks are small enough for that, and several files explain the
derivation in their opening comment.

Static questions:

| Fixture | Used for |
| --- | --- |
| `models/placement_diamond.yaml` | Two equal paths: healthy placement, a cut with forwarding recomputed or kept, and readings that one question refuses |
| `models/failover.yaml` | Three single-homed sites: placement verdicts, exact cases, draws, maximum scale and maximum flow, also with a failed source |
| `models/backup_path.yaml` | One demand with a backup path and independent link failures: a placement limit and the least scale over the failure sets |
| `models/delay_bound.yaml` | One demand over three cable routes of different delay: delay readings of each case, worst groups, draws and a healthy reference without weight |
| `models/question_group.yaml` | A placement and a maximum-scale question inside a named group |
| `models/square_mesh.yaml` | Pairwise traffic whose maximum scale is set by two thin links |
| `models/mini_dcbb.yaml` | Two backbone planes with two paths each, and a variable for the capacity of the second path |
| `models/uncertain_demand.yaml` | A study of three capacities under a drawn demand, with a limit on the share of loss |

Questions of loss over time, which need NetLab-Sim:

| Fixture | Used for |
| --- | --- |
| `models/timed_outage.yaml` | One link that fails and returns at stated times, beside a static question |
| `models/timed_loads.yaml` | A cut link in a diamond, with the traffic and capacity of the links over time |
| `models/drawn_time.yaml` | A time question that draws the failed link |
| `models/diamond_repair.yaml` | Two equal paths without a stated `local_repair`, which the time question needs |
| `models/bgp_exits.yaml` | BGP over an IGP, with the loss of one of two exits |
| `models/bgp_fabric.yaml` | A leaf–spine fabric that runs BGP on every link |
| `models/backbone_tunnels.yaml` | Tunnel meshes placed by a controller, beside traffic that follows the IGP |
| `models/gated_upgrade.yaml` | Maintenance that waits until the network can stand one more failure |
| `models/rollout.yaml` | Maintenance in nightly windows together with a health policy and an outage |
| `models/release.yaml` | A staged release that breaks one router and is rolled back |

`dev/regenerate_fixtures.py` makes a run record from the placement diamond. Its
recipe sets the bandwidth quantum to `1/4096` and adds the maximum-scale
question `bound` with a grid step of `0.01`. It publishes the record only if
every question has an answer. To run it, save this script in the root of the
repository and start it there:

```python
from pathlib import Path

from dev.regenerate_fixtures import regenerate_fixtures

if __name__ == "__main__":
    print(regenerate_fixtures(Path("build/fixtures")))
```

The script prints `build/fixtures/placement_diamond.run.json`. In that record,
which `read_run` opens, the healthy maximum scale of `bound` is `11/5`, and
`11/10` with link `bd` down.
