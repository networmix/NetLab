"""The whole network by site, with the loss of one case."""

from fractions import Fraction

import pytest

from netlab import ModelJob, read_run, run_jobs
from netlab import _view_sites as site_module
from netlab.views import RunExplorer

# Two sites share the point of their city; the depot has no coordinates.
MODEL = """\
units: {rate: Gb/s}
physical:
  city: {attrs: {lat: 40, lon: -74}, physical: {a: {}, b: {}}}
  far: {attrs: {lat: 48, lon: -122}}
  depot: {}
network:
  nodes:
    a: {count: 2, location: /city/a}
    b: {location: /city/b}
    f: {location: /far}
    d: {location: /depot}
    free: {}
  links:
    ab: {ends: [a, b], capacity: 100}
    aa: {ends: ['a[1]', 'a[2]'], capacity: 100}
    bf: {ends: [b, f], capacity: 100}
    bd: {ends: [b, d], capacity: 100}
    dx: {ends: [d, free], capacity: 100}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  long: {source: 'a[1]', destination: f, rate: 40}
  short: {source: b, destination: d, rate: 20}
failures:
  one: {links: [bf, bd], any: 1}
  half: {links: 'ab', any: 1}
questions:
  q: {type: placement, demands: [long, short], failures: [one, half]}
  most: {type: max_scale, demands: short, resolution: 0.1}
"""


@pytest.fixture(scope="module")
def explorer(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sites")
    source, path = folder / "sites.yaml", folder / "sites.run.json"
    source.write_text(MODEL, encoding="utf-8")
    run_jobs((ModelJob("sites", source, path, names=("q", "most"), workers=1),))
    return RunExplorer(read_run(path))


def _view(explorer, *causes):
    """The site view of the case in which exactly these things fail."""
    for row in explorer.case_rows("q", order="case")["items"]:
        if row["names"] == list(causes):
            offset = row["ref"]["offset"]
            return explorer.sites("q", offset), explorer.case("q", offset)
    raise AssertionError(causes)


def _lines(view):
    names = [site["name"] for site in view["sites"]]
    return {tuple(names[end] for end in line["ends"]): line for line in view["lines"]}


def test_sites_carry_their_place_and_the_loss_of_their_demands(explorer):
    view, case = _view(explorer, "bf")
    assert view["ref"] == case["ref"]
    assert "map" not in view
    assert view["text"][0] == "delivered 20 of 60 Gb/s (lost 67%)"
    sites = {site["name"]: site for site in view["sites"]}
    assert set(sites) == {"city/a", "city/b", "far", "depot", "free"}
    assert [city["name"] for city in view["cities"]] == ["city", "far"]
    assert sites["city/a"]["city"] == sites["city/b"]["city"] == 0
    assert (sites["city/a"]["source"], sites["far"]["source"]) == (
        "inherited",
        "stated",
    )
    assert sites["depot"]["city"] is sites["free"]["city"] is None
    assert sites["depot"]["source"] is None
    assert sites["free"]["ref"] == {"kind": "node", "id": "free"}
    lost = {
        name: Fraction(site["delivery"]["lost"]["exact"])
        for name, site in sites.items()
        if site["loses_traffic"]
    }
    assert lost == {"city/a": 40, "far": 40}
    assert sites["city/a"]["text"] == [
        "2 nodes",
        "1 link, inside the site",
        "demands that end here: delivered 0 of 40 Gb/s (lost 100%)",
    ]
    (loss,) = view["losses"]["items"]
    assert (loss["demand"], loss["from"], loss["to"]) == ("long", ["city/a"], ["far"])
    assert view["losses"]["text"] == "1 of 2 demands loses traffic"
    # The case view states the same delivery for the demand.
    (reading,) = [row for row in case["demands"]["value"] if row["demand"] == "long"]
    assert loss["delivery"]["offered"]["exact"] == reading["offered"]["exact"]
    assert loss["delivery"]["delivered"]["exact"] == reading["delivered"]["exact"]


def test_a_line_joins_the_links_of_two_sites_and_names_their_ends(explorer):
    lines = _lines(_view(explorer, "bf")[0])
    down = {pair: line["text"] for pair, line in lines.items() if line["state"] != "up"}
    assert down == {("city/b", "far"): ["1 link, 1 down"]}
    (row,) = lines["city/b", "far"]["objects"]
    assert row["name"] == "bf · b ↔ f"
    assert row["ref"] == {"kind": "wire", "id": ["bf", "b", "f"]}
    assert ("city/a", "city/a") not in lines

    healthy = explorer.sites("q", 0)
    assert {line["state"] for line in healthy["lines"]} == {"up"}
    assert _lines(healthy)["city/a", "city/b"]["text"] == ["2 links"]


def test_a_question_without_delivery_claims_no_loss(explorer):
    view = explorer.sites("most", 0)
    assert view["losses"] is None
    assert not any(site["loses_traffic"] for site in view["sites"])


def test_a_bounded_view_keeps_what_the_case_reached(explorer, monkeypatch):
    monkeypatch.setattr(site_module, "_MAX_LINES", 1)
    view, _ = _view(explorer, "bd")
    assert list(_lines(view)) == [("city/b", "depot")]
    assert view["omitted"] == {"sites": 0, "lines": 3}
    monkeypatch.setattr(site_module, "_MAX_SITES", 2)
    view, _ = _view(explorer, "bd")
    assert [site["name"] for site in view["sites"]] == ["city/b", "depot"]
    assert view["omitted"] == {"sites": 3, "lines": 3}
