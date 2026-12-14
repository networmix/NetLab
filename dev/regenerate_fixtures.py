"""Generate a checked model-job fixture without changing saved measurements."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any, cast

from netlab_model import Model, build_model, model_document
from netlab_topogen import Step

from netlab import ModelJob, run_jobs
from netlab.artifacts import atomic_path


def _scale_question(model: Model) -> Model:
    document = cast(dict[str, Any], model_document(model))
    document["units"]["resolution"] = 1 / 4096
    document["questions"]["bound"] = {
        "type": "max_scale",
        "resolution": 0.01,
        "demands": "d",
        "failures": ["cut-bd"],
    }
    return build_model(document)


def regenerate_fixtures(output_dir: Path) -> Path:
    """Publish the diamond fixture only after all of its questions answer."""
    model = (
        Path(__file__).resolve().parents[1] / "tests/data/models/placement_diamond.yaml"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "placement_diamond.run.json"
    if target.resolve() == model.resolve():
        raise ValueError("The fixture output must not overlap its model source")
    with TemporaryDirectory(dir=output_dir) as stage:
        candidate = Path(stage) / target.name
        job = ModelJob(
            "diamond",
            model,
            candidate,
            workers=1,
            recipe=({"scale_question": {}},),
        )
        result = run_jobs(
            [job],
            steps={
                "scale_question": Step(_scale_question, writes=("units", "questions"))
            },
        )[job.row]
        if result.status != "completed":
            raise RuntimeError(
                f"Cannot regenerate the diamond fixture: {result.reason}"
            )
        for name in result:
            outcome = result[name]
            if outcome.status != "answered":
                raise RuntimeError(
                    f"Cannot regenerate the diamond fixture: {name}: {outcome.reason}"
                )
        with atomic_path(target) as temporary:
            copyfile(candidate, temporary)
    return target
