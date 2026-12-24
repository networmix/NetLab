"""Search one part for a failing case: ``python -m tests.nets failures --cases 1000``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import explore


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.nets", description=__doc__)
    parser.add_argument("part")
    parser.add_argument("--first", type=int, default=0, help="the first seed")
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--output", type=Path, default=Path("build/nets"))
    parser.add_argument(
        "--pairs", action="store_true", help="list fields never together"
    )
    asked = parser.parse_args()
    found = explore(
        asked.part, asked.first, asked.cases, asked.seconds, asked.output, shorten=True
    )
    print(json.dumps(found.summary(), indent=2))
    for pair in found.apart() if asked.pairs else ():
        print(" + ".join(pair))
    return 1 if found.failure else 0


if __name__ == "__main__":
    sys.exit(main())
