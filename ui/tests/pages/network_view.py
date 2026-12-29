"""Answer the tests of the browser modules: does NetLab accept a text, and which network is it?

Reads one JSON text per line and writes one JSON answer per line, as the workspace gives
it for drawing. For a pair of texts, the answer is what NetLab-Model finds changed between
their models.
"""

import json
import sys
from collections.abc import Mapping
from dataclasses import asdict, fields
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import netlab_model
from netlab_model import build_model, changes, read_document
from netlab_topogen import builtin_steps
from netlab_topogen import run as build

from netlab import ModelJob, cable_routes, run
from netlab.study_file import read_study_file
from netlab.views import study_metric_choices_view
from netlab_ui._drawing import drawing
from netlab_ui._inspection import _draft_model


@lru_cache(maxsize=64)
def built(text):
    """The model of a text. The tests make many edits of one text and compare each with it."""
    return build_model(read_document(text or "{}", name="model.yaml"))


def changed(before, after):
    return [
        {field.name: getattr(change, field.name) for field in fields(change)}
        for change in changes(built(before), built(after))
    ]


def generated(text):
    """The network that the steps of a recipe make of the rest of its text."""
    data = read_document(text, name="model.yaml").data()
    recipe = data.pop("recipe")
    model, _ = build(recipe, steps=builtin_steps(), start=build_model(data))
    return drawing(model)


def studied(text):
    """The coordinates of the rows that a study file declares."""
    with TemporaryDirectory() as folder:
        path = Path(folder, "study.yaml")
        path.write_text(text, encoding="utf-8")
        study = read_study_file(path, output_dir=Path(folder))
        rows = [dict(job.coordinates) for job in study.jobs]
        for job in study.jobs:
            study.report_for(study.preview(job))
    return {"rows": rows}


def delivered(text):
    """What the first question of a study delivers in each of its rows."""
    found = []
    with TemporaryDirectory() as folder:
        path = Path(folder, "study.yaml")
        path.write_text(text, encoding="utf-8")
        study = read_study_file(path, output_dir=Path(folder))
        for job in study.jobs:
            [result] = run(study.preview(job), workers=1).values()
            found += result.answer.studies[0].leaf_value("delivered", 0)
    return [float(rate) for rate in found]


def report_choices(text):
    with TemporaryDirectory() as folder:
        path = Path(folder, "study.yaml")
        path.touch()
        return study_metric_choices_view(
            ModelJob("study", path, Path(folder, "study.run.json")),
            inputs=None,
            source=text.encode(),
            prepare=lambda job, source: _draft_model(
                job, None, source, None, None, None
            ),
        )


def joined(text, files):
    """The drawing of a recipe or a study beside the files that it adds."""
    with TemporaryDirectory() as folder:
        for name, said in {"model.yaml": text, **files}.items():
            Path(folder, name).write_text(said, encoding="utf-8")
        path, added = Path(folder, "model.yaml"), {}
        job = next(iter(read_study_file(path, output_dir=Path(folder)).jobs))
        model = _draft_model(job, None, None, None, None, None, added)
        return drawing(model, added=added)


def routes(question):
    model = built(question["text"])
    found = cable_routes(model, question["source"], question["destination"])
    return [route.cables for route in found]


def census():
    """The parameters of the Census step, and the description of its settings."""
    step = builtin_steps()["geography_from_census"]
    settings = files("netlab_topogen").joinpath("schemas", "geography_settings.json")
    schema = json.loads(settings.read_text(encoding="utf-8"))
    return {"files": step.files, "options": step.option_names(), "settings": schema}


def answer(question):
    if isinstance(question, str):
        return drawing(built(question))
    if isinstance(question, dict) and "source" in question:
        return routes(question)
    if question == {"fields": True}:
        return [asdict(one) for one in netlab_model.fields()]
    if question == {"census": True}:
        return census()
    if "study" in question:
        return studied(question["study"])
    if "delivered" in question:
        return delivered(question["delivered"])
    if "reportChoices" in question:
        return report_choices(question["reportChoices"])
    if "files" in question:
        return joined(question["text"], question["files"])
    if "recipe" in question:
        return generated(question["recipe"])
    return changed(*question)


def plain(value):
    return dict(value) if isinstance(value, Mapping) else str(value)


for line in sys.stdin:
    try:
        said = answer(json.loads(line))
    except ValueError as error:
        reasons = getattr(error, "refusals", ())
        said = {"refused": [one.message for one in reasons] or [str(error)]}
    print(json.dumps(said, default=plain), flush=True)
