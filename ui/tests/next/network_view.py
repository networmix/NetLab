"""Answer the tests of the browser modules: does NetLab accept a text, and which network is it?

Reads one JSON text per line and writes one JSON answer per line, as the workspace gives
it for drawing. For a pair of texts, the answer is what NetLab-Model finds changed between
their models.
"""

import json
import sys
from collections.abc import Mapping
from dataclasses import asdict, fields

import netlab_model
from netlab_model import Refused, build_model, changes, read_document

from netlab import cable_routes
from netlab_ui._drawing import drawing


def built(text):
    return build_model(read_document(text or "{}", name="model.yaml"))


def changed(before, after):
    return [
        {field.name: getattr(change, field.name) for field in fields(change)}
        for change in changes(built(before), built(after))
    ]


def routes(question):
    model = built(question["text"])
    found = cable_routes(model, question["source"], question["destination"])
    return [route.cables for route in found]


def answer(question):
    if isinstance(question, str):
        return drawing(built(question))
    if isinstance(question, dict) and "source" in question:
        return routes(question)
    if question == {"fields": True}:
        return [asdict(one) for one in netlab_model.fields()]
    return changed(*question)


def plain(value):
    return dict(value) if isinstance(value, Mapping) else str(value)


for line in sys.stdin:
    try:
        said = answer(json.loads(line))
    except Refused as error:
        said = {"refused": [one.message for one in error.refusals]}
    print(json.dumps(said, default=plain), flush=True)
