"""A drawing uses the same quantities and source facts as its model."""

from netlab_model import build_model, read_document

from netlab.views import topology_view


def test_topology_shows_units_sources_and_directional_values():
    model = build_model(
        read_document(
            """
network:
  nodes:
    A: {location: site, attrs: {lat: 45, lon: -1}}
    B: {location: site}
  links:
    link: {ends: [A, B], capacity: {A: 7, B: 11}, delay: 0.02}
    undelayed: {ends: [A, B], capacity: 1}
physical:
  site: {attrs: {lat: 46, lon: -2}}
units:
  rate: Mb/s
""",
            name="network.yaml",
        )
    )
    view = topology_view(model)
    assert view["units"]["time"] == {"effective": "s", "stated": None}
    a, b = view["nodes"]
    assert a["geo_location"]["latitude"] == 45
    assert a["geo_location"]["source"] == "own"
    assert b["geo_location"]["source"] == "place"
    for direction, amount in zip(view["wires"][0]["directions"], (7, 11), strict=True):
        assert direction["capacity"]["unit"] == "Mb/s"
        assert direction["capacity"]["approx"] == amount
        assert direction["capacity_status"] == "stated"
        assert direction["delay"]["unit"] == "s"
        assert direction["delay_status"] == "stated"
    assert view["wires"][1]["directions"][0]["delay_status"] == "unknown"
    path = view["wires"][0]["fields"]["delay"]["places"][0]["key_path"]
    assert path == ["network", "links", "link", "delay"]


def test_topology_separates_named_values_from_uses_and_tracks_copied_attrs():
    model = build_model(
        read_document(
            """vars:
  speed: 10
network:
  nodes:
    A: {count: 2, attrs: {lat: 42, lon: 9, role: leaf}}
    B: {}
  links:
    x: {ends: [A, B], capacity: $speed}
    y: {ends: ['A[1]', B], capacity: $speed}
""",
            name="vars.yaml",
        )
    )
    view = topology_view(model)
    for node in view["nodes"][:2]:
        for field in ("attrs.lat", "attrs.lon", "attrs.role"):
            evidence = node["fields"][field]
            assert evidence["places"][0]["key_path"] == [
                "network",
                "nodes",
                "A",
                "attrs",
                field[6:],
            ]
            assert evidence["other_objects"] == 1
    for wire in view["wires"]:
        evidence = wire["fields"]["capacity"]
        assert evidence["places"][0]["key_path"] == [
            "network",
            "links",
            wire["identity"][0],
            "capacity",
        ]
        assert evidence["other_objects"] == (1 if wire["identity"][0] == "x" else 0)
        origin = evidence["values_from"]
        assert origin["places"][0]["key_path"] == ["vars", "speed"]
        assert origin["other_objects"] == 2
