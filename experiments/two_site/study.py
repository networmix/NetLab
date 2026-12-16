"""Compare two WAN designs on the same demand and single-link cuts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from netlab_model import Model, build_model, model_document
from netlab_topogen import Step

from netlab import ModelJob, readings, run_jobs

if TYPE_CHECKING:
    from netlab.results import Batch


def _set_wan(model: Model, *, capacity: int) -> Model:
    document = cast(dict[str, Any], model_document(model))
    links = document["network"]["links"]
    for name in ("wan1", "wan2"):
        links[name]["capacity"] = capacity
    return build_model(document)


def run_experiment(output_dir: Path, *, processes: int = 2) -> Batch:
    """Build and run the 10- and 20-unit WAN variants from the same model."""
    source = Path(__file__).with_name("network.yaml")
    rows = (
        ModelJob(
            f"wan-{c}",
            source,
            output_dir / f"wan-{c}.run.json",
            workers=1,
            coordinates={"wan": c},
            recipe=({"wan": {"capacity": c}},),
            **readings({"metrics": ["delivered"], "placement": "fit"}),
        )
        for c in (10, 20)
    )
    return run_jobs(
        rows,
        steps={
            "wan": Step(_set_wan, reads=("network.links",), writes=("network.links",))
        },
        processes=processes,
    )
