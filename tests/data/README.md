# Saved networks

Tests run authored NetLab-Model inputs and check both local and published
answers. The placement diamond runs through `run` and `run_jobs`.

| Fixture | Used for |
| --- | --- |
| `models/placement_diamond.yaml` | Healthy placement, recomputed and kept forwarding, and partial diagnostic results |
| `models/failover.yaml` | Three single-homed sites: placement verdicts, exact cases, draws and maximum scale with a failed source |
| `models/backup_path.yaml` | One demand with a backup path and independent link failures: a placement bound and the least scale of each failure set |
| `models/delay_bound.yaml` | One demand over three cable routes of different delay: per-case delay readings, worst groups, draws and a zero-weight reference |
| `models/question_group.yaml` | A placement and a maximum-scale question inside a named group |
| `models/square_mesh.yaml` | Pairwise traffic and the capacity limit of one thin link |
| `models/mini_dcbb.yaml` | Two backbone planes with two paths per plane and an authored change in path capacity |

To regenerate the diamond fixture, save this script in the repository
root and run it there. The recipe sets the bandwidth quantum to `1/4096`
and adds the maximum-scale question `bound` with grid step `0.01`.
It publishes only a complete record.

```python
from pathlib import Path

from dev.regenerate_fixtures import regenerate_fixtures

if __name__ == "__main__":
    print(regenerate_fixtures(Path("build/fixtures")))
```

The program prints `build/fixtures/placement_diamond.run.json`. Open the
file with `read_run` and look up `bound` by name. Its healthy maximum scale
is `11/5`. With link `bd` down it is `11/10`.
