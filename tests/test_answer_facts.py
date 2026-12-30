"""A page shows the facts of an answer, and they have every number of its line."""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from netlab_model import build_model

import netlab
from netlab import ModelJob, StaticSelection, TimeSelection, read_run, run_jobs
from netlab._view_summary import answer_text, broken_limits
from netlab.results import Case
from netlab.views import RunExplorer, summary_view

from .answer_facts import answer_line_items, numbers_left_out

pytest.importorskip("netlab_sim")
MODELS = Path(__file__).parent / "data/models"
REPORT = {"significance": 0.05}


def _model(name):
    model = yaml.safe_load((MODELS / f"{name}.yaml").read_text())
    model.pop("study", None)
    return model


def _answers(model, report=REPORT, **options):
    """Each question of the model that has an answer: its type and its lines."""
    outcomes = netlab.run(build_model(model), workers=1, **options)
    return {
        name: (
            outcome.type,
            answer_line_items(
                {**answer_text(outcome, report), "broken": broken_limits(outcome)}
            ),
        )
        for name, outcome in outcomes.items()
        if outcome.status == "answered"
    }


def _lines(model, report=REPORT, **options):
    answers = _answers(model, report, **options)
    return {name: lines for name, (_, lines) in answers.items()}


def _compare(lines):
    assert lines
    assert [name for name, answer in lines.items() if not answer] == []
    left_out = {
        line["text"]: missing
        for answer in lines.values()
        for line in answer
        if (missing := numbers_left_out(line)) or not line["facts"]
    }
    assert left_out == {}


# The engines refuse the only question of `diamond_repair`.
@pytest.mark.parametrize(
    "name", sorted({path.stem for path in MODELS.glob("*.yaml")} - {"diamond_repair"})
)
def test_the_facts_have_every_number_of_the_answers(name):
    answers = _answers(_model(name))
    _compare({question: lines for question, (_, lines) in answers.items()})
    # A new type of question needs an example with its pairs below.
    assert {kind for kind, _ in answers.values()} <= {kind for kind, *_ in EXAMPLES}


def test_an_answer_without_lines_or_facts_is_found():
    line = {"text": "no loss", "name": None, "capitalize": True, "facts": []}
    for lines in ([], [line]):
        with pytest.raises(AssertionError):
            _compare({"asked": lines})


@pytest.mark.parametrize("finish_by", [87000, 87600, 90000, 172800])
def test_the_facts_of_a_deadline_have_every_number(finish_by):
    model = _model("rollout")
    model["questions"]["nights"]["finish_by"] = finish_by
    lines = _lines(model)
    _compare(lines)
    # With several runs the answer is a share of them.
    del model["questions"]["nights"]["outages"]
    model["questions"]["nights"]["failures"] = "one-more"
    several = _lines(model)
    assert any(" of runs" in line["text"] for line in several["nights"])
    _compare(several)


def _detour(**questions):
    """A sends 8 to D over B, and over C if that fails, where 6 fit."""
    ways = {"ab": ("A", "B"), "bd": ("B", "D"), "ac": ("A", "C"), "cd": ("C", "D")}
    slow = {"detection_time": 1, "fib_update_time": 1, "local_repair": False}
    big = {"source": "A", "destination": "D", "rate": 8}
    drawn = {"mean": 1, "distribution": "lognormal", "sigma": 1.0}
    return {
        "units": {"rate": "Gb/s", "time": "s", "resolution": 2**-10},
        "network": {
            "nodes": {name: {} for name in "ABCD"},
            "links": {
                name: {
                    "ends": list(ends),
                    "capacity": 6 if "C" in ends else 10,
                    "metric": 5 if "C" in ends else 1,
                    "delay": 0,
                }
                for name, ends in ways.items()
            },
        },
        "rules": [{"nodes": "**", "set": slow}],
        "domains": {
            "all": {
                "nodes": "**",
                "spf_delay": 1,
                "forwarding": {"routing": "shortest_paths", "admission": "none"},
            }
        },
        "demands": {"big": big, "variable": {**big, "scale": drawn}},
        "failures": {
            "one-link": {"links": "**", "any": 1},
            "first": {"links": "ab"},
            "second": {"links": "bd"},
        },
        "questions": {
            name: {"demands": "big", **question} for name, question in questions.items()
        },
    }


def _two_heads():
    """Two heads ask for 12 and 8, and two paths of 10 have room for 20, or for 10."""
    ends = {"s1": ["S1", "A"], "s2": ["S2", "A"]}
    paths = {"short": ["A", "T"], "long1": ["A", "M"], "long2": ["M", "T"]}
    mesh = {"demands": "**", "routing": "centralized_te", "count": 8}
    return {
        "units": {"resolution": 1},
        "network": {
            "nodes": {name: {} for name in ("S1", "S2", "A", "M", "T")},
            "links": {
                name: {"ends": pair, "capacity": 100 if name in ends else 10}
                for name, pair in {**ends, **paths}.items()
            },
        },
        "demands": {
            "one": {"source": "S1", "destination": "T", "rate": 12},
            "two": {"source": "S2", "destination": "T", "rate": 8},
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {"routing": "shortest_paths"},
                "meshes": {"gold": mesh},
            }
        },
        "failures": {"cut": {"links": "short", "effect": "down"}},
        "questions": {"fit": {"type": "placement", "demands": "**", "failures": "cut"}},
    }


def test_the_facts_of_lsp_plans_have_every_number():
    lines = _lines(_two_heads(), outputs=StaticSelection(plan=True))
    assert any("LSPs up" in line["text"] for line in lines["fit"])
    _compare(lines)


def test_the_facts_of_each_priority_have_every_number():
    model = _two_heads()
    del model["domains"]["net"]["meshes"]
    for priority, name in enumerate(model["demands"]):
        model["demands"][name]["priority"] = priority
    lines = _lines(model)
    assert any("priority" in str(line["facts"]).lower() for line in lines["fit"])
    _compare(lines)


def test_a_number_that_the_facts_lose_is_found():
    for line in _lines(_model("failover"))["sampled_links"]:
        assert numbers_left_out(line) == []
        words = [{**fact, "value": str(fact["value"])} for fact in line["facts"]]
        assert numbers_left_out({**line, "facts": words})
    limits, *_ = _lines(_model("delay_bound"))["ny-chi-10ms"]
    for fact in limits["facts"]:
        if fact["label"] in ("max_delay for ny-chi", "Needed in time"):
            rest = [one for one in limits["facts"] if one is not fact]
            assert numbers_left_out({**limits, "facts": rest})


def test_a_share_of_draws_has_their_number_and_its_interval():
    answers = _lines(_model("failover"))
    share = answers["sampled_links"][1]["facts"][0]
    assert share["metric"] == "loss_probability"
    assert share["count"] == {"count": 11, "total": 16, "kind": "draws"}
    interval = share["interval"]
    assert interval["level"]["exact"] == "19/20"
    assert interval["low"]["approx"] == pytest.approx(0.4134, abs=1e-4)
    assert interval["high"]["approx"] == pytest.approx(0.8898, abs=1e-4)
    # Without a significance there is no level, and an exact chance counts no draws.
    (_, plain, *_) = _lines(_model("failover"), {})["sampled_links"]
    assert plain["facts"][0]["interval"] is None
    exact = answers["exact_links"][1]["facts"]
    assert {(one["count"], one["interval"]) for one in exact} == {(None, None)}


def _unsettled(**question):
    """The two heads beside routes whose losses do not settle without a duct.

    Of the cases with one failure, those of ``short`` and ``e1`` have an answer, and
    those of the two ducts have none.
    """
    model, beside = _model("crossing_tunnels"), _two_heads()
    model["domains"]["net"]["nodes"] = [f"n{i}" for i in range(6)]
    model["domains"]["heads"] = beside["domains"]["net"] | {
        "nodes": list(beside["network"]["nodes"])
    }
    model["domains"]["heads"]["meshes"]["gold"]["demands"] = ["one", "two"]
    for part in ("nodes", "links"):
        model["network"][part] |= beside["network"][part]
    model["demands"]["d"]["priority"] = 0
    for name, demand in beside["demands"].items():
        model["demands"][name] = {**demand, "priority": 1}
    failed = [{"physical": "first"}, {"links": "short"}, {"links": "e1"}]
    model["failures"] = {
        "some": {
            "modes": [
                {"weight": 1, "failures": [one]}
                for one in (*failed, {"physical": "second"})
            ]
        }
    }
    asked = {"type": "placement", "demands": "**", "failures": "some"}
    model["questions"] = {"fit": {**asked, **question}}
    return model


_PLACED = {"type": "placement", "failures": "one-link"}
_TIMED = {"type": "loss_over_time", "failures": "one-link", "horizon": 20}
_VOLUME = ["Gb/s", "s"]

# The type of a question, its model, its name in it, and by line what the page shows:
# name, value, unit and bound. The whole of a value, its share and its count follow it.
EXAMPLES = [
    (
        "placement",
        lambda: _detour(asked={**_PLACED, "max_loss": 0}),
        "asked",
        [
            [
                ("Limits", "Violated", None, None),
                ("Limits: count", "2 of 5", "cases", None),
                ("max_loss", "0", "Gb/s", None),
                ("Delivered without failures", "8", "Gb/s", None),
                ("loss_healthy", "0", None, None),
                ("Largest loss", "2", "Gb/s", "exact"),
                ("Largest loss: share", "1/4", None, None),
                ("Largest loss: case", "1", None, None),
                ("Delivered in this case", "6", "Gb/s", None),
                ("Delivered in this case: of", "8", "Gb/s", None),
                ("BW@90", "3/4", None, None),
                ("BAC", "7/8", None, None),
            ],
            [
                ("loss_probability", "1/2", None, None),
                ("lost_volume_ratio", "1/8", None, None),
                ("Delivered with chance 90%", "3/4", None, "at_least"),
            ],
            [
                ("max_loss", "0", "Gb/s", None),
                ("Violated", "1/2", None, None),
            ],
            [
                ("None", "Violated", None, None),
                ("None: count", "2 of 5", "cases", None),
                ("max_loss", "0", "Gb/s", None),
            ],
        ],
    ),
    (
        "placement",
        lambda: _model("failover"),
        "sampled_links",
        [
            [
                ("Limits", "Violated", None, None),
                ("Limits: count", "11 of 16", "draws", None),
                ("max_loss", "0", "Gb/s", None),
                ("Delivered without failures", "100", "Gb/s", None),
                ("loss_healthy", "0", None, None),
                ("Largest loss", "90", "Gb/s", "exact"),
                ("Largest loss: share", "9/10", None, None),
                ("Largest loss: case", "4", None, None),
                ("Delivered in this case", "10", "Gb/s", None),
                ("Delivered in this case: of", "100", "Gb/s", None),
                ("BW@90", "2/5", None, None),
                ("BW@90: count", "16", "draws", None),
                ("BAC", "7/10", None, None),
                ("BAC: count", "16", "draws", None),
            ],
            [
                ("loss_probability", "11/16", None, None),
                ("loss_probability: count", "11 of 16", "draws", None),
                ("loss_probability: interval", "19/20", None, None),
                ("lost_volume_ratio", "3/10", None, None),
                ("lost_volume_ratio: count", "16", "draws", None),
                ("Delivered in 90% of draws", "2/5", None, "at_least"),
                ("Delivered in 90% of draws: count", "16", "draws with demand", None),
            ],
            [
                ("max_loss", "0", "Gb/s", None),
                ("Violated", "11/16", None, None),
                ("Violated: count", "11 of 16", "draws", None),
                ("Violated: interval", "19/20", None, None),
            ],
            [
                ("None", "Violated", None, None),
                ("None: count", "11 of 16", "draws", None),
                ("max_loss", "0", "Gb/s", None),
            ],
        ],
    ),
    (
        "placement",
        lambda: _model("delay_bound"),
        "two_sets",
        [
            [
                ("Limits", "Violated", None, None),
                ("Limits: count", "1 of 2", "cases", None),
                ("max_delay", "10", "ms", None),
                ("Needed in time", "19/20", None, "at_least"),
                ("Least in time", "1/2", None, "exact"),
                ("Least in time: case", "1", None, None),
                ("In time in this case", "40", "Gb/s", None),
                ("In time in this case: of", "80", "Gb/s", None),
                ("Delivered without failures", "80", "Gb/s", None),
                ("loss_healthy", "0", None, None),
                ("Largest loss", "0", "Gb/s", None),
                ("BW@90", "1", None, None),
                ("BAC", "1", None, None),
            ],
        ],
    ),
    (
        "placement",
        _two_heads,
        "fit",
        [
            [
                ("Delivered without failures", "20", "Gb/s", None),
                ("loss_healthy", "0", None, None),
                ("Largest loss", "10", "Gb/s", "exact"),
                ("Largest loss: share", "1/2", None, None),
                ("Largest loss: case", "1", None, None),
                ("Delivered in this case", "10", "Gb/s", None),
                ("Delivered in this case: of", "20", "Gb/s", None),
                ("BW@90", "1/2", None, None),
                ("BAC", "1/2", None, None),
            ],
            [
                ("LSP plans below demand", "2", None, None),
                ("LSP plans below demand: case", "1", None, None),
                ("Planned in this case for one", "6", "Gb/s", None),
                ("Planned in this case for one: of", "12", "Gb/s", None),
                ("Up in this case: count", "6 of 8", "LSPs", None),
            ],
        ],
    ),
    (
        "placement",
        _unsettled,
        "fit",
        [
            [
                ("Delivered in the control", "22", "Gb/s", None),
                ("Delivered in the control: of", "23", "Gb/s", None),
                ("loss_healthy", "1/23", None, None),
                ("Largest loss", "11", "Gb/s", "at_least"),
                ("Largest loss: share", "11/23", None, None),
                ("Largest loss: count", "2 of 4", "cases answered", None),
                ("Largest loss: case", "4", None, None),
                ("Delivered in this case", "12", "Gb/s", None),
                ("Delivered in this case: of", "23", "Gb/s", None),
                ("BAC", "Not calculated", None, None),
            ],
            [
                ("LSP plans below demand", "2", None, None),
                ("LSP plans below demand: count", "2 of 4", "cases answered", None),
                ("LSP plans below demand: case", "4", None, None),
                ("Planned in this case for one", "6", "Gb/s", None),
                ("Planned in this case for one: of", "12", "Gb/s", None),
                ("Up in this case: count", "6 of 8", "LSPs", None),
            ],
        ],
    ),
    (
        "max_scale",
        lambda: _detour(asked={"type": "max_scale", "resolution": 0.25}),
        "asked",
        [
            [
                ("Largest scale", "5/4", None, None),
                ("Bottleneck", "Not established", None, None),
                ("Nearest boundary", "A, out", None, None),
                ("Capacity", "16", "Gb/s", None),
                ("Scale across the boundary", "2", None, "at_most"),
                ("Needed at scale 1.25", "10", "Gb/s", None),
            ],
        ],
    ),
    (
        "max_scale",
        lambda: _model("failover"),
        "margin_m3",
        [
            [
                ("Largest scale", "11/10", None, None),
                ("Largest scale: case", "0", None, None),
                ("Boundary proving the limit", "M1, out", None, None),
                ("Boundary proving the limit: count", "1", "corridors", None),
                ("Capacity", "66", "Gb/s", None),
                ("Needed at scale 1.11", "8525/128", "Gb/s", None),
            ],
        ],
    ),
    (
        "max_flow",
        lambda: _model("failover"),
        "flow_cut",
        [
            [
                ("Least flow without failures", "33", "Gb/s", None),
                ("Least flow without failures: count", "3", "pairs", None),
                ("Least flow in the worst case", "0", "Gb/s", "exact"),
                ("Least flow in the worst case: case", "1", None, None),
            ],
        ],
    ),
    (
        "loss_over_time",
        lambda: _detour(asked=_TIMED),
        "asked",
        [
            [
                # All 8 for 3 s, and then the 2 that find no room.
                ("Largest lost volume", "58", _VOLUME, "exact"),
                ("Largest lost volume: case", "1", None, None),
                ("Stable in this case from", "3", "s", None),
            ],
            [
                ("loss_time", "20", "s", "exact"),
                ("loss_time: case", "1", None, None),
                ("Highest loss in this case", "8", "Gb/s", "exact"),
            ],
        ],
    ),
    (
        "loss_over_time",
        lambda: _model("backbone_tunnels"),
        "timed",
        [
            [
                ("lost_volume", "621800", ["Gb/s", "ms"], "exact"),
                ("Stable from", "31050", "ms", None),
            ],
            [
                ("Demands with loss", "2", None, None),
                ("Longest loss, gold", "31050", "ms", "exact"),
            ],
        ],
    ),
    (
        "loss_over_time",
        lambda: _late(),
        "nights",
        [
            [
                ("lost_volume", "3600", _VOLUME, "exact"),
                ("Stable from", "87600", "s", None),
            ],
            [
                ("loss_time", "600", "s", "exact"),
            ],
            *2
            * [
                [
                    ("finish_by", "87000", "s", None),
                    ("None", "Late", None, None),
                    ("Late by", "600", "s", None),
                ],
            ],
        ],
    ),
]


def _late():
    model = _model("rollout")
    model["questions"]["nights"]["finish_by"] = 87000
    return model


def _pairs(line):
    """The name, value, unit and bound of each fact, and of what stands beside it."""

    def number(value):
        return str(Fraction(value["exact"])), value["unit"]

    rows = []
    for fact in line["facts"]:
        name, value = str(fact["metric"] or fact["label"]), fact["value"]
        if isinstance(value, dict):
            rows.append((name, *number(value), fact["bound"]))
        elif value is not None:
            rows.append((name, str(value), None, fact["bound"]))
        for part in ("of", "share"):
            if fact[part] is not None:
                rows.append((f"{name}: {part}", *number(fact[part]), None))
        if (count := fact["count"]) is not None:
            told = [str(n) for n in (count["count"], count["total"]) if n is not None]
            rows.append((f"{name}: count", " of ".join(told), count["kind"], None))
        if fact["interval"] is not None:
            level = number(fact["interval"]["level"])
            rows.append((f"{name}: interval", *level, None))
        if fact["case"] is not None:
            rows.append((f"{name}: case", str(fact["case"]["number"]), None, None))
    return rows


@pytest.mark.parametrize(
    ("kind", "model", "question", "expected"),
    EXAMPLES,
    ids=[f"{kind}-{question}-{n}" for n, (kind, _, question, _) in enumerate(EXAMPLES)],
)
def test_each_name_has_its_value_unit_and_bound(kind, model, question, expected):
    options = {}
    if question == "fit":
        options["outputs"] = StaticSelection(plan=True)
    if (kind, question) == ("loss_over_time", "asked"):
        options["time_outputs"] = TimeSelection(delivery=True)
    found, lines = _answers(model(), names=question, **options)[question]
    assert found == kind
    assert [_pairs(line) for line in lines][: len(expected)] == expected


def test_the_largest_loss_is_not_the_least_delivery_of_drawn_demand():
    question = {"demands": "variable", "iterations": 12, "seed": 3}
    model = build_model(_detour(asked={**_PLACED, **question}))
    outcome = netlab.run(model, workers=1)["asked"]
    (study,) = outcome.static_studies
    cases = [case for case in study.judged_cases if case.weight]
    delivered = {
        case.index: sum(rate.amount for rate in case.delivered.values())
        for case in cases
    }
    placed = answer_text(outcome, REPORT)["studies"][0]["text"][0]
    facts = {fact["label"]: fact for fact in placed["facts"]}
    largest, here = facts["Largest loss"], facts["Delivered in this case"]
    index = largest["case"]["case"]
    assert Fraction(here["value"]["exact"]) == delivered[index]
    # Another draw loses less and delivers less, so no fact calls this the least.
    assert min(delivered.values()) < delivered[index]
    assert numbers_left_out(placed) == []


def test_the_number_of_a_case_opens_the_case_with_the_value(tmp_path):
    grown = {"type": "max_scale", "resolution": 0.25, "failures": ["first", "second"]}
    model = _detour(
        exact=_PLACED,
        both={**_PLACED, "failures": ["first", "second"]},
        timed=_TIMED,
        grown=grown,
    )
    path = tmp_path / "detour.run.json"
    options = {"time_outputs": TimeSelection(delivery=True)}
    run_jobs([ModelJob("detour", model, path, workers=1, **options)])
    explorer, opened = RunExplorer(read_run(path)), {}
    view = explorer.failures()
    # The runs of `timed` stand in the lists of the placements and open all the same.
    assert "timed" not in {one["question"] for one in view["lists"]}
    for question in view["questions"]:
        for line in answer_line_items(question):
            for fact in line["facts"]:
                if (place := fact["case"]) is None:
                    continue
                at = {name: place[name] for name in ("study", "case", "run")}
                shown = explorer.failure(question["name"], **at)
                causes = [cause["address"] for cause in shown["row"]["causes"]]
                opened.setdefault(question["name"], set()).add((*at.values(), *causes))
                if fact["label"] == "Largest loss":
                    lost = shown["row"]["after"]
                    assert lost["share"] == fact["share"]["approx"]
    assert opened == {
        "exact": {(0, 1, None, "ab")},
        "both": {(0, 1, None, "ab"), (1, 1, None, "bd")},
        "timed": {(0, None, 1, "ab")},
        "grown": {(0, 1, None, "ab")},
    }


def test_a_record_with_cases_without_an_answer_bounds_the_largest_loss(tmp_path):
    path = tmp_path / "part.run.json"
    run_jobs([ModelJob("part", _unsettled(), path, workers=1)])
    record = read_run(path)
    cases = record["fit"].static_studies[0].judged_cases
    assert [case.failure is None for case in cases] == [True, False, False, True, True]
    (question,) = RunExplorer(record).failures()["questions"]
    placed = question["studies"][0]["text"][0]
    assert "worst answered 12 (lost 48%), case 4" in placed["text"]
    (largest,) = [one for one in placed["facts"] if one["label"] == "Largest loss"]
    assert (largest["value"]["exact"], largest["bound"]) == ("11/1", "at_least")
    assert largest["count"] == {"count": 2, "total": 4, "kind": "cases answered"}
    # What the case with this loss delivered is no bound.
    (here,) = [
        one for one in placed["facts"] if one["label"] == "Delivered in this case"
    ]
    assert (here["value"]["exact"], here["bound"]) == ("12/1", None)
    assert numbers_left_out(placed) == []


@pytest.mark.parametrize(
    "question",
    [
        {"max_loss": 23},
        {"max_delay": 1},
        {"type": "max_scale", "resolution": 0.25},
    ],
    ids=["max_loss", "max_delay", "max_scale"],
)
def test_a_limit_or_a_scale_needs_an_answer_in_every_case(question):
    model = _unsettled(**question)
    model["units"]["time"] = "ms"
    for link in model["network"]["links"].values():
        link["delay"] = 1
    outcome = netlab.run(build_model(model), workers=1)["fit"]
    assert outcome.status == "refused"
    assert "did not settle" in outcome.issues[0]["message"]


def test_the_least_share_in_time_of_the_answered_cases_is_a_bound(
    tmp_path, monkeypatch
):
    """NetLab refuses such an answer today, so two cases of a record lose theirs here."""
    name, path = "ny-chi-10ms", tmp_path / "delay.run.json"
    run_jobs([ModelJob("delay", _model("delay_bound"), path, names=name, workers=1)])

    def placed():
        outcome = read_run(path)[name]
        line = answer_text(outcome, REPORT)["studies"][0]["text"][0]
        facts = {fact["label"]: fact for fact in line["facts"]}
        return line, facts["Least in time for ny-chi"], facts["In time in this case"]

    line, least, _ = placed()
    assert (least["value"]["exact"], least["bound"]) == ("0/1", "exact")
    assert least["count"] is None and "(worst: case 3, " in line["text"]

    failure = SimpleNamespace(message="no route")
    lost = property(lambda case: failure if case.index in (3, 6) else None)
    monkeypatch.setattr(Case, "failure", lost)
    line, least, here = placed()
    assert (least["value"]["exact"], least["bound"]) == ("1/2", "at_most")
    assert least["count"] == {"count": 6, "total": 8, "kind": "cases answered"}
    assert least["case"]["number"] == 5
    assert (here["value"]["exact"], here["of"]["exact"]) == ("40/1", "80/1")
    assert here["bound"] is None
    assert "(worst answered: case 5, " in line["text"]
    assert "40 of 80 Gb/s for ny-chi within 10 ms" in line["text"]


def test_a_record_keeps_the_plans_beside_a_demand_without_lsps(tmp_path):
    path, plans = tmp_path / "part.run.json", StaticSelection(plan=True)
    live = netlab.run(build_model(_unsettled()), workers=1, outputs=plans)
    run_jobs([ModelJob("part", _unsettled(), path, workers=1, outputs=plans)])
    record = read_run(path)
    for result in (live, record):
        _, short = answer_text(result["fit"], REPORT)["studies"][0]["text"]
        assert short["text"].startswith("plan below demand: one, ")
        reference = result["fit"].static_studies[0].judged_cases[0]
        assert [plan.demand for plan in reference.lsp_plans] == ["one", "two"]


def test_a_record_without_an_answer_in_any_case_with_a_failure_says_so(tmp_path):
    path = tmp_path / "none.run.json"
    run_jobs([ModelJob("none", _model("crossing_tunnels"), path, workers=1)])
    record = read_run(path)
    line = answer_text(record["fit"], REPORT)["studies"][0]["text"][0]
    assert line["text"].startswith("control 2 of 3 Gb/s · 0 of 2 cases answered · no")
    (study,) = summary_view(record)["questions"][0]["studies"]
    assert (study["complete"], study["worst"]) == (False, None)
    (largest,) = [fact for fact in line["facts"] if fact["label"] == "Largest loss"]
    assert largest["value"] == "Not calculated"
    assert largest["count"] == {"count": 0, "total": 2, "kind": "cases answered"}


@pytest.mark.parametrize(
    ("lost", "said", "value", "bound", "count"),
    [
        ((1,), "worst answered 0, case 2", "0/1", "at_most", 2),
        ((1, 2, 3), "0 of 3 cases answered", None, None, 0),
    ],
    ids=["one", "all"],
)
def test_a_flow_tells_how_many_cases_have_an_answer(
    monkeypatch, lost, said, value, bound, count
):
    """No calculation of a flow fails in one case today, so the cases lose it here."""
    model = _model("failover")
    question = model["questions"]["flow_cut"]
    model["failures"] = {"each": {"links": list(model["network"]["links"])[:3]}}
    model["failures"]["each"]["any"] = 1
    model["questions"] = {"flow": {**question, "failures": "each"}}
    outcome = netlab.run(build_model(model), workers=1)["flow"]
    failure = SimpleNamespace(message="no route")
    given = property(lambda case: failure if case.index in lost else None)
    monkeypatch.setattr(Case, "failure", given)
    (line,) = answer_text(outcome, REPORT)["text"]
    assert line["text"] == f"least of 3 pairs: healthy 33 Gb/s · {said}"
    *_, worst = line["facts"]
    assert worst["label"] == "Least flow in the worst case"
    shown = worst["value"]
    assert (shown["exact"] if value else shown) == (value or "Not calculated")
    assert worst["bound"] == bound
    assert worst["count"] == {"count": count, "total": 3, "kind": "cases answered"}


def test_the_summary_and_the_list_count_the_same_cases(tmp_path):
    """Also if the healthy reference, which has no weight, has no answer itself."""
    model = _unsettled()
    model["network"]["links"]["e0"] |= {"capacity": 1, "via": {"first": 1}}
    failed = ({"physical": "first"}, {"links": "e1"}, {"links": "s1"})
    model["failures"]["some"]["modes"] = [
        {"weight": 1, "failures": [one]} for one in (*failed, {"links": "short"})
    ]
    path = tmp_path / "reference.run.json"
    run_jobs([ModelJob("reference", model, path, workers=1)])
    record = read_run(path)
    cases = record["fit"].static_studies[0].judged_cases
    assert [(case.weight > 0, case.failure is None) for case in cases] == [
        (False, False),
        (True, True),
        (True, True),
        (True, False),
        (True, False),
    ]
    view = RunExplorer(record).failures()
    facts = view["questions"][0]["studies"][0]["text"][0]["facts"]
    (largest,) = [fact for fact in facts if fact["label"] == "Largest loss"]
    listed = view["lists"][0]["summary"]["after"]
    assert (listed["known"], listed["total"]) == (2, 4)
    assert (largest["count"]["count"], largest["count"]["total"]) == (2, 4)
    assert largest["bound"] == listed["bound"] == "at_least"
    # That the healthy reference has no answer stands in a line of its own.
    (healthy,) = [fact for fact in facts if fact["metric"] == "loss_healthy"]
    assert healthy["value"] == "Not calculated"
