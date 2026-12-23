"""Rows for a network, or a part of one, that has no place on a map."""

from __future__ import annotations

from collections.abc import Collection, Iterable


def rows(
    count: int, pairs: Iterable[tuple[int, int]], ends: Collection[int]
) -> list[tuple[int, int | None]]:
    """Give each part the network it belongs to, and its row in the drawing.

    ``pairs`` are the parts that links join. A row is the number of links from
    the nearest of ``ends``, where demands start or end, so racks, planes and
    spines stand in rows of their own. A network whose parts would all stand in
    one row has none.
    """
    joined: list[list[int]] = [[] for _ in range(count)]
    for a, b in pairs:
        joined[a].append(b)
        joined[b].append(a)
    network = [-1] * count
    row: list[int | None] = [None] * count
    networks = 0
    for start in range(count):
        if network[start] >= 0:
            continue
        network[start] = networks
        members = [start]
        for part in members:
            for other in joined[part]:
                if network[other] < 0:
                    network[other] = networks
                    members.append(other)
        networks += 1
        near = [part for part in sorted(members) if part in ends]
        if len(near) == len(members):
            continue
        for part in near:
            row[part] = 0
        for part in near:
            for other in joined[part]:
                if row[other] is None:
                    row[other] = row[part] + 1  # type: ignore[operator]
                    near.append(other)
    return list(zip(network, row, strict=True))
