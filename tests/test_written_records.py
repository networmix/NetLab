"""What a model has under a built address is found where its document writes it."""

from netlab_model import build_model

from netlab import ModelJob, run_jobs, topology
from netlab._question_choice import written_questions
from netlab.views import topology_view, written_fields


def _document(**sections):
    return {
        "units": {"resolution": 1},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 10}},
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": 5}},
        **sections,
    }


def test_questions_of_a_family_keep_their_place_in_the_file(tmp_path):
    asked = {"type": "placement", "demands": "d"}
    questions = {
        "z": asked,
        "m": {"count": 2},
        "m[$p]": asked,
        "g": {"questions": {"b": asked, "a": asked}},
        "c": asked,
    }
    job = ModelJob("r", _document(questions=questions), tmp_path / "r.run.json")
    names = written_questions(run_jobs([job])["r"])
    assert names == ("z", "m[1]", "m[2]", "g/b", "g/a", "c")


def test_domains_say_which_record_writes_each_part():
    routing = {"routing": "shortest_paths"}
    document = _document(
        domains={
            "net": {"count": 1, "forwarding": routing},
            "net[$p]": {"nodes": "**"},
            "g": {"domains": {"in": {"blueprint": "part"}}},
        },
        blueprints={"part": {"nodes": "A"}},
    )
    records = {
        domain["address"]: domain["records"]
        for domain in topology_view(topology(build_model(document)))["domains"]
    }
    net = ["domains", "net"]
    assert records["net[1]"] == {
        "nodes": ["domains", "net[$p]"],
        "forwarding": net,
        "meshes": net,
    }
    inside = ["domains", "g", "domains", "in"]
    assert records["g/in"] == dict.fromkeys(("nodes", "forwarding", "meshes"), inside)


def test_written_fields_keep_the_words_of_the_document():
    demands = {
        "d": {"count": 2, "source": "A", "destination": ["B"]},
        "d[$p]": {"rate": "$load"},
    }
    model = build_model(_document(demands=demands, vars={"load": 3}))
    fields = ("source", "destination", "rate", "scale")
    assert written_fields(model, "demands", ["d[2]"], fields) == {
        "d[2]": {"source": "A", "destination": ["B"], "rate": "$load"}
    }
