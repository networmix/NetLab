"""Names of links for display, using the resolved endpoints of the wire."""

from collections.abc import Sequence
from typing import Literal
from urllib.parse import quote


def link_label(
    address: str,
    ends: Sequence[str],
    *,
    form: Literal["name", "wire", "direction", "object"] = "name",
) -> str:
    """Replace endpoint tokens in a generated address with the actual endpoints.

    TopoGen writes the two escaped, sorted addresses after `link:` and after
    the source name in `port:`. Keep the other steps and any route or port
    number. The caller retains the full address for selections and filters.
    """
    if len(ends) != 2:
        return address
    first, last = ends
    name = []
    repeated = False
    steps = address.split("/")
    if any(step.startswith(("link:", "port:")) for step in steps):
        pair = [quote(end, safe="") for end in sorted(ends)]
        for step in steps:
            parts = step.split(":")
            if parts[0] == "link" and parts[1:3] == pair:
                repeated = True
                if len(parts) > 3:
                    name.append(":".join(parts[3:]))
            elif parts[0] == "port" and parts[2:4] == pair:
                repeated = True
                name.append(":".join([*parts[:2], *parts[4:]]))
            else:
                name.append(step)
    if not repeated and form == "name":
        return address
    between = f"{first} {'→' if form == 'direction' else '↔'} {last}"
    member = "/".join(name) if repeated else address
    if not member:
        return between
    if not repeated and form == "object":
        return f"{member} ({between})"
    return f"{member} · {between}"
