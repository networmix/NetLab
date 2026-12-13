"""One research candidate: a model document, or a starting model and a recipe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Candidate:
    """A model to run, given directly or built by TopoGen steps.

    ``model`` is a NetLab-Model document mapping, or a model file. With a
    nonempty ``recipe``, it is the starting model of TopoGen steps that the
    project's ``steps`` define; their result is the model that runs.
    """

    model: Mapping[str, object] | Path
    recipe: tuple[Mapping[str, Mapping[str, object]], ...] = ()
