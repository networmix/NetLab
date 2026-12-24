"""Search small random networks for an answer that a second count contradicts.

There are two parts. ``failures`` asks what fails and what is lost, in cases and in
time, with ``netlab diff`` and prices: ``networks`` writes the documents, ``reference``
counts from the document alone and ``checks`` compares. ``limits`` asks for the largest
scale, what holds it and the largest flow: ``limits`` writes, ``cuts`` counts what must
cross every group of nodes, ``limit_checks`` compares.

``worker`` runs the checks in one watched process, ``shrink`` makes a failing case
small, and ``fields`` lists what no document writes. Search longer than the suite does
with::

    python -m tests.nets limits --first 100000 --cases 5000

A failing case is saved in the output directory, as it was found (``.full.json``) and
made small. The small one fails the same check of the same question for the same
reason. The count refuses a document that lost a fact it relies on, such as the unit,
so what is left still shows an error of the packages. Its document and the counted value become a test in the repository that has the
defect. A seed repeats a case only with the same version of the part, so keep the
document and not the seed.

The search does not find:

- what needs more than the sizes in ``networks.LIMITS`` and ``limits.LIMITS``, such as
  a search that gives up after 1500 pairs, or a boundary among many places;
- what needs a special number, except capacities and rates that differ by one near
  2**52, 2**53, 5 * 10**15 and 10**16;
- an error that needs fields of both parts, such as a largest scale after a failure;
- a scale that is wrong in the same way as a placement: the count itself knows the
  scale only of one demand on any paths, or of flows that each have one shortest path.
  Elsewhere cuts bound it from above, and NetLab's own placement has to deliver all at
  the scale and to lose something at the next step;
- a boundary called ruled out without a proof, when it is true that there is none. A
  boundary left open counts as right only if the nearest cut is almost full;
- a saved answer that somebody changed: the documents vary here, not the answers;
- errors in fields that ``fields.NOT_WRITTEN`` names;
- an error that the count shares. It reads the same language description.

More capacity is not always better, and other names can change an answer: shortest
paths, tunnels and several priorities allow both. ``limits`` asks each network again
with the names of its nodes in the opposite order. Both answers have to be right, and
those whose scales differ are counted, not failed.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

from . import networks
from .fields import written
from .shrink import shrink
from .worker import Worker

Object = dict[str, Any]


@dataclass
class Found:
    """What a search has covered, and the first case that failed."""

    cases: int = 0
    counts: Counter[str] = field(default_factory=Counter)
    fields: set[str] = field(default_factory=set)
    pairs: set[tuple[str, str]] = field(default_factory=set)
    failure: Object | None = None

    def apart(self) -> list[tuple[str, str]]:
        """The written fields that no document has together."""
        return sorted(set(combinations(sorted(self.fields), 2)) - self.pairs)

    def summary(self) -> Object:
        found: Object = {"cases": self.cases, **dict(sorted(self.counts.items()))}
        found["fields"] = len(self.fields)
        found["pairs of fields never together"] = len(self.apart())
        return found | ({"failure": self.failure} if self.failure else {})


def _save(path: Path, case: Object) -> None:
    path.write_text(json.dumps(case, indent=2) + "\n")


def _same(result: Object) -> Object:
    """What names a failure: the check, and the question and the reason if it has them."""
    facts = result.get("facts", {})
    return {
        **{name: result.get(name) for name in ("status", "check")},
        **{name: facts.get(name) for name in ("question", "reason", "error")},
    }


def explore(
    part: str,
    first: int,
    cases: int,
    seconds: float,
    output: Path,
    *,
    shorten: bool = False,
) -> Found:
    """Run cases one by one until one fails or the time has passed."""
    found, end = Found(), time.monotonic() + seconds
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{part}-{first}.json"
    with Worker(part) as worker:
        for seed in range(first, first + cases):
            if time.monotonic() > end:
                break
            case = networks.PARTS[part](random.Random(f"{part}:{seed}"))
            _save(path, case)  # A case that stops the machine is then known.
            result = worker.run(case)
            found.cases += 1
            found.counts[result["status"]] += 1
            found.counts.update(f"compared {x}" for x in result.get("compared", ()))
            for document in (x for x in case.values() if isinstance(x, dict)):
                fields = written(document)
                found.fields |= fields
                found.pairs |= set(combinations(sorted(fields), 2))
            if result["status"] not in ("ok", "refused"):
                _save(path.with_suffix(".full.json"), case)
                found.failure = {"seed": seed, "case": str(path), **result}
                if shorten:
                    wanted = _same(result)

                    def fails(smaller: Object, wanted: Object = wanted) -> bool:
                        _save(path, smaller)
                        return _same(worker.run(smaller)) == wanted

                    case = shrink(case, fails, follow=networks.follow)
                    found.failure["shortened"] = worker.run(case)
                _save(path, case)
                return found
    path.unlink(missing_ok=True)
    return found
