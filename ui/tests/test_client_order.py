"""The page keeps what a person chose, whatever they do before the reply arrives."""

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

import netlab
import netlab_ui
from netlab.views import RunExplorer
from netlab_ui.examples import make_example
from netlab_ui.workspace import open_workspace

STATIC = Path(netlab_ui.__file__).parent / "static"
TESTS = Path(__file__).parent
# Drawing needs a browser; the order of actions and replies does not.
DRAWINGS = {
    "topology.js": """
export * from "./topology-drawn.js";
export function mountTopology() {
  return new Proxy({}, { get: () => () => ({ status: "clear" }) });
}""",
}
EVIDENCE = [
    [path, {}]
    for path in (
        "/rows/r1",
        "/run-summary",
        "/cases",
        "/case",
        "/sites",
        "/objects",
        "/facts",
    )
    + ("/time", "/focus", "/preview/objects", "/preview/facts")
] + [["/preview", {"focus": {"kind": "node", "id": "A"}}]]
STATE = [
    [path, {}]
    for path in ("/source", "/input", "/preview", "/compare", "/save", "/files")
]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Run a script against the client modules and the replies of one record."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js runs the client modules, and it is not installed")
    folder = tmp_path_factory.mktemp("order")
    make_example("shared", folder)
    record = folder / "shared.run.json"
    netlab.run_jobs(
        [netlab.ModelJob("shared", folder / "shared.yaml", record, names="/duct-cut")]
    )
    workspace = open_workspace(folder)
    try:
        files = workspace.project_view()["files"]
        (listed,) = [file for file in files if file["name"] == record.name]
        project = workspace.open_file({"id": listed["id"]})
        row = workspace.row_view(project["selection"]["row_id"])
        asked = {"row_id": row["id"], "question": "duct-cut"}
        cases = workspace.cases_view(asked)
        offsets = [item["ref"]["offset"] for item in cases["items"][:2]]
        at = {**asked, "case_index": offsets[0]}
        replies = {
            "project": project,
            "row": row,
            "cases": cases,
            "opened": workspace.case_view(at),
            "views": {
                offset: workspace.sites_view(
                    {**asked, "case_index": offset, "with_map": True}
                )
                for offset in offsets
            },
        }
    finally:
        workspace.close()
    modules = folder / "modules"
    shutil.copytree(STATIC, modules)
    (modules / "package.json").write_text('{"type": "module"}')
    (modules / "topology.js").rename(modules / "topology-drawn.js")
    for name, text in DRAWINGS.items():
        (modules / name).write_text(text)
    recorded = folder / "replies.json"
    recorded.write_text(json.dumps(replies))

    def play(script, steps):
        done = subprocess.run(
            [node, TESTS / script, modules, recorded, json.dumps(steps)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return play, offsets


@pytest.fixture(scope="module")
def played(client):
    play, _ = client
    return play("client_order.mjs", EVIDENCE + STATE)


@pytest.mark.parametrize("picked", ["case", "run"])
def test_a_case_opens_when_it_is_picked_again_before_its_reply(played, picked):
    assert "Unable" not in played[picked]["shown"]
    assert "delivered" in played[picked]["shown"]
    assert played[picked]["reads"] == 1


@pytest.mark.parametrize("read", EVIDENCE, ids=lambda read: read[0])
def test_a_later_action_leaves_a_read_of_evidence(played, read):
    key = json.dumps(read, separators=(",", ":"))
    assert played["orders"]["command"][key] == f"reply {read[0]}"
    assert played["orders"]["leave"][key] == "AbortError"


@pytest.mark.parametrize("read", STATE, ids=lambda read: read[0])
def test_a_later_action_replaces_a_request_about_the_project(played, read):
    key = json.dumps(read, separators=(",", ":"))
    assert played["orders"]["command"][key] == "superseded"


def test_the_site_map_never_shows_one_case_beside_another(client):
    play, (first, second) = client
    lost, kept = ["run", first], ["run", second]
    seen = play(
        "client_sites.mjs",
        {
            "case": [lost, "reply", kept, "click", "reply"],
            "run": [lost, "reply", ["other", first], "reply"],
            "return": [lost, "reply", kept, lost, "reply"],
            "clear": [lost, "reply", "clear", lost, "reply"],
            "fail": [lost, "reply", kept, "fail", lost, "reply"],
            "same": [lost, "reply", lost],
        },
    )
    empty = {"facts": "", "buttons": 0, "choices": 0, "drawn": 0}
    empty |= {"label": "Network by site", "waiting": True}
    whole = seen["case"]["shown"][1]
    assert (
        "1 demand loses traffic" in whole["facts"]
        and whole["buttons"]
        and whole["choices"]
    )
    assert not whole["waiting"]
    # While a reply is on its way, nothing of the former case is left to read or open.
    assert seen["case"]["shown"][2:4] == [empty, empty]
    assert seen["case"]["shown"][4]["facts"] not in ("", whole["facts"])
    for name in ("run", "return", "clear", "fail"):
        steps = seen[name]["shown"]
        assert steps[0] == steps[-2] == empty, name
        assert steps[-1] == whole, name
    assert seen["clear"]["shown"][2] == {**empty, "waiting": False}
    assert seen["fail"]["shown"][3] == empty
    assert seen["same"]["shown"][1:] == [whole, whole]
    # The map under the network is read once for a run.
    asked = {name: [ask[2] for ask in item["asked"]] for name, item in seen.items()}
    assert asked == {
        "case": [True, False],
        "run": [True, True],
        "return": [True, False, False],
        "clear": [True, False],
        "fail": [True, False, False],
        "same": [True],
    }


# One demand goes to both sites of a city at once and loses 50, one to each loses less.
CITY = """\
units: {rate: Gb/s}
physical:
  west: {attrs: {lat: 40, lon: -100}}
  city: {attrs: {lat: 42, lon: -90}, physical: {one: {}, two: {}}}
  south: {attrs: {lat: 30, lon: -95}}
network:
  nodes:
    w: {location: /west}
    one: {location: /city/one}
    two: {location: /city/two}
    s: {location: /south}
  links:
    a: {ends: [w, one], capacity: 50}
    b: {ends: [w, two], capacity: 50}
    c: {ends: [w, s], capacity: 100}
    d: {ends: [s, two], capacity: 100}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  both: {source: w, destination: [one, two], rate: 150, mode: combine}
failures:
  cuts: {links: '**', any: 1}
questions:
  q: {type: placement, demands: '**', failures: cuts}
"""


@pytest.fixture(scope="module")
def cities(tmp_path_factory):
    """The site views of two records with the same sites and other links."""
    folder = tmp_path_factory.mktemp("cities")
    fewer = "".join(line for line in CITY.splitlines(True) if "d: {" not in line)
    views = []
    for name, text in {"whole": CITY, "fewer": fewer}.items():
        source, record = folder / f"{name}.yaml", folder / f"{name}.run.json"
        source.write_text(text, encoding="utf-8")
        netlab.run_jobs((netlab.ModelJob(name, source, record, workers=1),))
        run = netlab.read_run(record)
        explorer = RunExplorer(run)
        listed = []
        for offset in range(len(run["q"].cases)):
            view = explorer.sites("q", offset, with_map=True)
            view["map"]["outline"] = None
            listed.append(view)
        views.append(listed)
    assert len(views[1][0]["map"]["routes"]) < len(views[0][0]["map"]["routes"])
    return views


def _play_marks(client, *plays):
    return client[0](
        "client_marks.mjs",
        [{"views": views, "steps": steps} for views, steps in plays],
    )


def test_an_open_city_keeps_the_loss_that_has_no_single_site(client, cities):
    view = cities[0][0]
    (city,) = (city for city in view["cities"] if city["several"])
    index = view["cities"].index(city)
    sites = [site for site in view["sites"] if site["city"] == index]
    assert Fraction(city["several"]["lost"]["exact"]) > 0
    assert {site["delivery"] for site in sites} == {None}
    (steps,) = _play_marks(
        client,
        ([view], [["present", 0], ["click", f"city:{index}"], ["width", 130]]),
    )
    (mark,), (closed,) = steps[0]["lost"], steps[2]["lost"]
    assert mark["name"].startswith("city\n") and "at once" in mark["name"]
    assert mark["radius"] == closed["radius"] > 0
    assert "to several of its sites at once" in steps[1]["facts"]


def test_a_selection_belongs_to_a_part_of_one_record(client, cities):
    whole, fewer = cities
    last = len(whole[0]["map"]["routes"]) - 1
    # A bounded view of the next case leaves out the first site and its lines.
    less = json.loads(json.dumps(whole[1]))
    del less["sites"][0]
    less["lines"] = [
        {**line, "ends": [end - 1 for end in line["ends"]]}
        for line in less["lines"]
        if 0 not in line["ends"]
    ]
    views = [whole[0], fewer[0], less]
    kept = [site["name"] for site in whole[0]["sites"]][2]
    line = less["lines"][0]
    pair = " ↔ ".join(less["sites"][end]["name"] for end in line["ends"])
    route, first, site, joined, demand, edited = _play_marks(
        client,
        (views, [["show", 0, "A"], ["click", f"route:{last}"], ["show", 1, "B"]]),
        (views, [["show", 0, "A"], ["click", "route:0"], ["show", 1, "B"]]),
        (views, [["show", 0, "A"], ["choose", kept], ["show", 2, "A"]]),
        (views, [["show", 0, "A"], ["choose", pair], ["show", 2, "A"]]),
        (views, [["show", 0, "A"], ["demand", 0], ["show", 1, "B"]]),
        (views, [["present", 0], ["click", "route:0"], ["present", 1]]),
    )
    for steps in (route, first, edited):
        assert steps[1]["facts"] != steps[0]["facts"]
    for steps in (route, first, demand, edited):
        assert steps[2]["facts"].startswith(fewer[0]["text"][0])
        assert steps[2]["picked"] == [] and not steps[2]["waiting"]
    assert site[1]["picked"] == site[2]["picked"] == [kept]
    assert joined[1]["facts"].startswith(pair) and joined[2]["facts"].startswith(pair)


def test_a_demand_stays_selected_in_all_cases_of_a_record(client, cities):
    whole, _ = cities
    kept = [i for i, view in enumerate(whole) if view["losses"]["items"]]
    quiet = json.loads(json.dumps(whole[kept[1]]))
    quiet["losses"]["items"] = []
    views = [whole[kept[0]], whole[kept[1]], quiet]
    steps = [["show", 0, "A"], ["demand", 0], ["show", 1, "A"], ["show", 2, "A"]]
    (shown,) = _play_marks(client, (views, [*steps, ["show", 0, "A"]]))
    assert [bool(step["demands"]) for step in shown] == [False, True, True, False, True]


# The node x stands far from the place x, where the node a is.
NAMESAKES = """\
units: {rate: Gb/s}
physical:
  home: {attrs: {lat: 0, lon: 0}}
  x: {attrs: {lat: 0, lon: 6}}
network:
  nodes: {h: {location: /home}, a: {location: /x}, x: {attrs: {lat: 0, lon: 9}}}
  links: {a: {ends: [h, a], capacity: 1}, x: {ends: [h, x], capacity: 1}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {far: {source: h, destination: x, rate: 20}}
questions: {q: {type: placement, demands: '**'}}
"""


def test_a_demand_leads_to_its_own_site_among_namesakes(client, tmp_path):
    source, record = tmp_path / "names.yaml", tmp_path / "names.run.json"
    source.write_text(NAMESAKES, encoding="utf-8")
    netlab.run_jobs((netlab.ModelJob("names", source, record, workers=1),))
    view = RunExplorer(netlab.read_run(record)).sites("q", 0, with_map=True)
    (item,) = view["losses"]["items"]
    assert [end["ref"]["kind"] for end in (*item["from"], *item["to"])] == [
        "physical",
        "node",
    ]
    (steps,) = _play_marks(client, ([view], [["show", 0, "A"], ["demand", 0]]))
    (circle,), (demand,) = steps[1]["lost"], steps[1]["demands"]
    assert demand.endswith(f" {circle['at']}")


def test_a_drawing_shown_in_full_stands_above_the_closed_site_map(played):
    assert played["case"]["leads"] is False


def test_the_status_line_names_the_file_until_it_is_open(client):
    play, _ = client
    shown = play("client_opening.mjs", [])
    for kind in ("model", "run"):
        name = f"Opening late.{kind}…"
        assert shown[kind] == [name, f"{name} 1 s", "Opening cancelled."]
    assert shown["opened"] == ""
