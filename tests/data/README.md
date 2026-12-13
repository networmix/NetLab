# Saved networks

Tests run authored NetLab-Model inputs and check the published observations.
The placement diamond is an input for both run APIs.

| Fixture | Used for |
| --- | --- |
| `models/placement_diamond.yaml` | Healthy, recomputed and kept forwarding through `run_model` and model jobs |
| `models/failover.yaml` | Three single-homed sites: verdict lines, bound shares, worst cases and disconnected pairs |
| `models/backup_path.yaml` | One demand with a backup path and independent link failures: a headroom share, the scale at a probability and the least scale of each failure set |
| `models/delay_bound.yaml` | One demand over three cable routes of different delay: delay counts per case, the worst delay case, delay shares by chance and by draws, and a weight-0 reference |
| `models/question_group.yaml` | A placement and a maximum-scale question inside a named group |
| `models/square_mesh.yaml`, `models/mini_dcbb.yaml` | Research base models whose capacity reads a `vars` value; their hand-derived largest scales are in the file comments |

To regenerate a live model-job fixture, run this Python program from the
repository root. The recipe adds a maximum-scale question to the authored
diamond. It publishes only a complete record.

```python
from pathlib import Path

from dev.regenerate_fixtures import regenerate_fixtures

if __name__ == "__main__":
    print(regenerate_fixtures(Path("build/fixtures")))
```

The program prints `build/fixtures/placement_diamond.run.json`. Its healthy
maximum scale is `11/5`.
