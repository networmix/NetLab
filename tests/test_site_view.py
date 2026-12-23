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


def test_sites_carry_their_place_and_the_loss_of_the_demands_to_them(explorer):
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
    # A loss counts once, where the demand goes.
    assert lost == {"far": 40}
    assert sites["city/a"]["text"] == ["2 nodes", "1 link, inside the site"]
    text = "delivered 0 of 40 Gb/s (lost 100%)"
    assert sites["far"]["text"] == ["1 node", f"demands to this site: {text}"]
    assert [city["text"] for city in view["cities"]] == [
        [],
        [f"demands to this city: {text}"],
    ]
    (loss,) = view["losses"]["items"]
    assert loss["demand"] == "long"
    ends = [
        [(end["ref"]["kind"], end["name"]) for end in loss[to]] for to in ("from", "to")
    ]
    assert ends == [[("physical", "city/a")], [("physical", "far")]]
    assert view["losses"]["text"] == "1 of 2 demands loses traffic: no path"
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
    assert {city["delivery"] for city in view["cities"]} == {None}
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


# Two sites of one city and a town receive; one demand goes to all of them at once.
RECEIVERS = """\
units: {rate: Gb/s}
physical:
  hub: {attrs: {lat: 40, lon: -100}}
  city: {attrs: {lat: 42, lon: -90}, physical: {one: {}, two: {}}}
  town: {attrs: {lat: 38, lon: -90}}
network:
  nodes:
    h: {location: /hub}
    s: {location: /hub}
    one: {location: /city/one}
    two: {location: /city/two}
    t: {location: /town}
  links:
    main: {ends: [h, one], capacity: 30}
    sh: {ends: [s, h], capacity: 1000}
    pair: {ends: [one, two], capacity: 1000}
    ht: {ends: [h, t], capacity: 1000}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  each: {source: [h, s], destination: [one, two, t], rate: 60, mode: pairwise}
  any: {source: h, destination: [two, t], rate: 8, mode: combine}
  back: {source: one, destination: h, rate: 4}
failures:
  cut: {links: [main, ht], any: 1}
  site: {nodes: [t], any: 1}
questions:
  q: {type: placement, demands: '**', failures: [cut, site]}
  less: {type: placement, demands: [back], failures: [cut]}
"""


@pytest.fixture(scope="module")
def receivers(tmp_path_factory):
    folder = tmp_path_factory.mktemp("receivers")
    source, path = folder / "receivers.yaml", folder / "receivers.run.json"
    source.write_text(RECEIVERS, encoding="utf-8")
    run_jobs((ModelJob("receivers", source, path, workers=1),))
    run = read_run(path)
    return RunExplorer(run), run


def _amounts(rows):
    return {
        row["name"]: Fraction(row["delivery"]["lost"]["exact"])
        for row in rows
        if row["delivery"] is not None
    }


def test_the_losses_of_all_receivers_add_up_to_the_loss_of_the_case(receivers):
    explorer, run = receivers
    most = []
    for offset, case in enumerate(run["q"].cases):
        view = explorer.sites("q", offset)
        cities, sites = _amounts(view["cities"]), _amounts(view["sites"])
        several = Fraction(view["losses"]["several"]["lost"]["exact"])
        total = sum(
            case.offered[name].amount - case.delivered[name].amount
            for name in case.offered
        )
        assert sum(cities.values()) + several == total
        assert sum(sites.values()) + several == total
        assert cities["city"] == sites["city/one"] + sites["city/two"]
        assert {city["several"] for city in view["cities"]} == {None}
        assert Fraction(view["losses"]["delivery"]["lost"]["exact"]) == total
        most.append(max(cities.values()))
    assert max(most) == 40
    # One scale serves every case and question of the run.
    for question in ("q", "less"):
        scale = explorer.sites(question, 0)["losses"]["scale"]
        assert (Fraction(scale["exact"]), scale["unit"]) == (40, "Gb/s")


def test_a_demand_to_several_cities_at_once_belongs_to_none(receivers):
    explorer, _ = receivers
    for row in explorer.case_rows("q", order="case")["items"]:
        if row["names"] == ["main"]:
            view = explorer.sites("q", row["ref"]["offset"])
    assert _amounts(view["cities"]) == {"city": 40, "town": 0, "hub": 4}
    assert view["losses"]["several"]["offered"]["exact"] == "8/1"
    assert not any("several" in line for line in view["text"])
    assert explorer.sites("less", 0)["losses"]["several"] is None


def test_a_loss_names_its_cause(receivers):
    explorer, run = receivers
    causes = {}
    for offset, case in enumerate(run["q"].cases):
        losses = explorer.sites("q", offset)["losses"]
        for item in [losses, *losses["items"]]:
            parts = [Fraction(item[n]["exact"]) for n in ("lost_path", "lost_capacity")]
            assert sum(parts) == Fraction(item["delivery"]["lost"]["exact"])
        for item in losses["items"]:
            name = item["demand"]
            assert Fraction(item["lost_path"]["exact"]) == case.lost_path[name].amount
        causes[offset] = (
            losses["cause"],
            {i["demand"]: i["cause"] for i in losses["items"]},
        )
    room, path = "not enough capacity", "no path"
    # Without h–t, the town has no path, and what is for the city asks 48 of the link of 30.
    town = "20 Gb/s without a path"
    assert causes == {
        0: (room, {"each": room}),
        1: (
            f"{town}, 18 Gb/s for lack of capacity",
            {"each": f"{town}, 15 Gb/s for lack of capacity", "any": room},
        ),
        2: (path, {"each": path, "back": path}),
        3: (room, {"each": room}),
        4: (room, {"each": room, "any": room}),
    }


def test_a_loss_at_several_cities_alone_has_no_place(tmp_path):
    source, path = tmp_path / "any.yaml", tmp_path / "any.run.json"
    text = RECEIVERS.replace("demands: '**'", "demands: [any]")
    # The shortest way to either receiver is the link of 1000 to the town.
    source.write_text(text.replace("rate: 8", "rate: 1100"), encoding="utf-8")
    run_jobs((ModelJob("any", source, path, names="q", workers=1),))
    view = RunExplorer(read_run(path)).sites("q", 0)
    lost = view["losses"]["several"]
    assert lost == view["losses"]["delivery"]
    assert lost["lost"]["exact"] == "100/1"
    assert view["losses"]["scale"]["exact"] == "0/1"
    assert {city["delivery"] for city in view["cities"]} == {None}
    assert view["text"][1] == (
        "demands to several cities at once: delivered 1000 of 1100 Gb/s (lost 9%)"
    )


def test_a_city_keeps_what_goes_to_several_of_its_sites_at_once(tmp_path):
    source, path = tmp_path / "both.yaml", tmp_path / "both.run.json"
    text = RECEIVERS.replace("[two, t], rate: 8", "[one, two], rate: 1100")
    source.write_text(text, encoding="utf-8")
    run_jobs((ModelJob("both", source, path, names="q", workers=1),))
    explorer = RunExplorer(read_run(path))
    for offset in range(5):
        view = explorer.sites("q", offset)
        (city,) = [city for city in view["cities"] if city["several"]]
        apart, sites = city["several"], _amounts(view["sites"])
        assert city["name"] == "city" and apart["offered"]["exact"] == "1100/1"
        whole, shared = (
            Fraction(item["lost"]["exact"]) for item in (city["delivery"], apart)
        )
        assert shared > 0
        assert whole == shared + sites["city/one"] + sites["city/two"]
        assert city["text"][1].startswith("of these, to several of its sites at once")
        assert view["losses"]["several"] is None


def test_a_city_with_a_failure_inside_is_open_at_once(explorer):
    offset = _view(explorer, "ab · a[1] ↔ b")[0]["ref"]["offset"]
    view = explorer.sites("q", offset, with_map=True, demand="long")
    (inset,) = view["insets"]
    assert view["insets_total"] == 1
    assert view["unit"] == "Gb/s"
    assert (inset["ref"], inset["name"]) == ({"kind": "city", "id": 0}, "city")
    assert [part["label"] for part in inset["parts"]] == ["a", "b"]
    (bundle,) = inset["bundles"]
    assert (bundle["ends"], bundle["state"]) == ([0, 1], "reduced")
    assert (bundle["links"], bundle["capacity"]) == (2, 200)
    # The demand starts in the site a, and its ends are named although it is healthy.
    assert [part["ends"] for part in inset["parts"]] == [["from"], []]
    assert [end["name"] for end in view["demand"]["from"]] == ["city/a"]
    assert [end["name"] for end in view["demand"]["to"]] == ["far"]
    quiet = explorer.sites("q", _view(explorer, "bf")[0]["ref"]["offset"])
    assert (quiet["insets"], quiet["insets_total"], quiet["demand"]) == ([], 0, None)


def test_a_request_opens_a_site_down_to_its_nodes(explorer):
    site = {"kind": "physical", "id": "city/a"}
    offset = _view(explorer, "bf")[0]["ref"]["offset"]
    (inset,) = explorer.sites("q", offset, opened=[site])["insets"]
    assert inset["city"] == 0
    assert [part["name"] for part in inset["parts"]] == ["a[1]", "a[2]"]
    assert inset["text"] == ["1 link"]
    assert (
        explorer.sites(
            "q", _view(explorer, "ab · a[1] ↔ b")[0]["ref"]["offset"], opened=[]
        )["insets"]
        == []
    )
    for wrong in ([{"kind": "city", "id": 9}], [{"kind": "node", "id": "none"}], "a"):
        with pytest.raises(ValueError, match="open"):
            explorer.sites("q", offset, opened=wrong)
    with pytest.raises(ValueError, match="no demand 'none'"):
        explorer.sites("q", offset, demand="none")


def test_objects_say_what_the_case_did_to_them(explorer):
    offset = _view(explorer, "bf")[0]["ref"]["offset"]
    (row,) = explorer.objects("q", offset, down=True)["items"]
    assert row["text"] == ["down"]
    rows = explorer.objects("q", offset, kind="wire")["items"]
    assert sum(bool(row["text"]) for row in rows) == 1


FABRICS = """\
units: {rate: Gb/s}
network:
  nodes:
    left: {nodes: {rack: {count: 3}, plane: {count: 2}, spine: {}}}
    right: {nodes: {rack: {count: 2}, plane: {}}}
  links:
    a: {ends: [/left/rack, /left/plane], capacity: 100}
    b: {ends: [/left/plane, /left/spine], capacity: 100}
    c: {ends: [/right/rack, /right/plane], capacity: 100}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  l: {source: '/left/rack[1]', destination: '/left/rack[2]', rate: 10}
  r: {source: '/right/rack[1]', destination: '/right/rack[2]', rate: 10}
questions:
  q: {type: placement, demands: l}
"""


def test_a_network_without_coordinates_stands_in_rows(tmp_path):
    source, path = tmp_path / "fabrics.yaml", tmp_path / "fabrics.run.json"
    source.write_text(FABRICS, encoding="utf-8")
    run_jobs((ModelJob("fabrics", source, path, workers=1),))
    view = RunExplorer(read_run(path)).sites("q", 0, with_map=True)
    # The question asks nothing of the right fabric, so only the left one is drawn.
    names = [site["name"] for site in view["sites"]]
    if names == ["left"]:
        (inset,) = view["insets"]
        rows = {part["label"]: part["row"] for part in inset["parts"]}
    else:
        rows = {
            name.split("/")[-1]: site["row"]
            for name, site in zip(names, view["sites"], strict=True)
        }
    assert rows == {
        "rack[1]": 0,
        "rack[2]": 0,
        "rack[3]": 2,
        "plane[1]": 1,
        "plane[2]": 1,
        "spine": 2,
    }
    assert "of other networks, without its demands" in view["text"][-1]


def test_a_bounded_drawing_keeps_the_links_of_the_demand_ends(tmp_path, monkeypatch):
    model = """\
units: {rate: Gb/s}
network:
  nodes: {a: {}, b: {}, c: {}, d: {}, z: {}}
  links:
    ab: {ends: [a, b], capacity: 10}
    bc: {ends: [b, c], capacity: 10}
    cd: {ends: [c, d], capacity: 10}
    dz: {ends: [d, z], capacity: 10}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  only: {source: d, destination: z, rate: 1}
failures:
  cut: {links: ab, any: 1}
questions:
  q: {type: placement, demands: only, failures: cut}
"""
    source, path = tmp_path / "chain.yaml", tmp_path / "chain.run.json"
    source.write_text(model, encoding="utf-8")
    run_jobs((ModelJob("chain", source, path, workers=1),))
    explorer = RunExplorer(read_run(path))
    monkeypatch.setattr(site_module, "_MAX_LINES", 2)
    assert set(_lines(explorer.sites("q", 0))) == {("c", "d"), ("d", "z")}
    monkeypatch.setattr(site_module, "_MAX_LINES", 3)
    assert set(_lines(explorer.sites("q", 1))) == {("a", "b"), ("c", "d"), ("d", "z")}
