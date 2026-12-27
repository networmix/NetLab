"""Names of links for display, using the resolved endpoints of the wire."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast
from urllib.parse import quote

if TYPE_CHECKING:
    from netlab_model import Model

_Form = Literal["name", "wire", "direction", "object"]
_FORMS: tuple[_Form, ...] = ("name", "wire", "direction", "object")


def _member(address: str, ends: tuple[str, str]) -> str | None:
    """Find a possible abbreviation from the endpoint tokens in an address."""
    if "link:" not in address and "port:" not in address:
        return None
    pair = [quote(end, safe="") for end in ends]
    name = []
    repeated = False
    for step in address.split("/"):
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
    return "/".join(name) if repeated else None


def link_label(
    address: str,
    ends: Sequence[str],
    *,
    form: _Form = "name",
    member: str | None = None,
) -> str:
    """Format a full address or an abbreviation checked against its parallel links."""
    if len(ends) != 2 or member is None and form == "name":
        return address
    first, last = ends
    between = f"{first} {'→' if form == 'direction' else '↔'} {last}"
    if member is not None:
        return f"{member} · {between}" if member else between
    if form == "object":
        return f"{address} ({between})"
    return f"{address} · {between}"


def _pair(first: str, last: str) -> tuple[str, str]:
    return (first, last) if first <= last else (last, first)


class LinkLabels:
    """Check all links of each unordered endpoint pair once for a checked model."""

    def __init__(self, model: Model | None) -> None:
        self._members: dict[tuple[str, str, str], str] = {}
        self._blocked: set[tuple[str, str]] = set()
        self._parallel: set[tuple[str, str]] = set()
        if model is None:
            return

        from netlab_model import ReferenceColumn

        links, nodes = model.links, model.nodes.addresses
        a, b = (
            cast(list[int], cast(ReferenceColumn, links.column(field)).targets.tolist())
            for field in ("end_a", "end_b")
        )
        pairs: dict[tuple[str, str], set[str]] = defaultdict(set)
        for address, first, last in zip(links.addresses, a, b, strict=True):
            if first >= 0 and last >= 0:
                pairs[_pair(nodes[first], nodes[last])].add(address)

        self._parallel = {
            ends for ends, addresses in pairs.items() if len(addresses) > 1
        }
        for ends, parallel in pairs.items():
            candidates = {address: _member(address, ends) for address in parallel}
            if (
                len(parallel) > 1
                and any(member is not None for member in candidates.values())
                and any(
                    len(
                        {
                            link_label(address, order, form=form, member=member)
                            for address, member in candidates.items()
                        }
                    )
                    != len(parallel)
                    for order in (ends, ends[::-1])
                    for form in _FORMS
                )
            ):
                self._blocked.add(ends)
                continue
            self._members.update(
                ((address, *ends), member)
                for address, member in candidates.items()
                if member is not None
            )

    def parallel(self, first: str, last: str) -> bool:
        return _pair(first, last) in self._parallel

    def blocked(self, first: str, last: str) -> bool:
        return _pair(first, last) in self._blocked

    def member(self, address: str, first: str, last: str) -> str | None:
        return self._members.get((address, *_pair(first, last)))

    def label(self, address: str, ends: Sequence[str], *, form: _Form = "name") -> str:
        member = self.member(address, ends[0], ends[1]) if len(ends) == 2 else None
        return link_label(address, ends, form=form, member=member)
