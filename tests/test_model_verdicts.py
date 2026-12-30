"""Verdicts read from model answers, each against a hand-derived value."""

from __future__ import annotations

import json
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

import netlab_model as nm
import pytest
import yaml

from netlab import ModelJob, answer_readings, read_run, run_jobs
from netlab._view_summary import _study_label, row_label
from netlab.artifacts import fingerprint
from netlab.cli import main
from netlab.metrics import model
from netlab.metrics.model import (
    WorstCase,
    max_scale_factor,
    placement_bandwidth,
    scale_worst_case,
)
from netlab.views import summary_text, summary_view
from tests.record_samples import answer_of, answer_text, verdicts

MODELS = Path(__file__).parent / "data/models"
FAILOVER = MODELS / "failover.yaml"
BACKUP = MODELS / "backup_path.yaml"
DIAMOND = MODELS / "placement_diamond.yaml"


def _completed(records):
    for record in records.values():
        assert record.status == "completed", record.issues
    return records


@pytest.fixture(scope="module")
def failover_file(tmp_path_factory):
    out = tmp_path_factory.mktemp("failover")
    job = ModelJob("failover", FAILOVER, out / "failover.json", workers=1)
    _completed(run_jobs([job]))
    return job.output


@pytest.fixture(scope="module")
def failover(failover_file):
    return read_run(failover_file)


@pytest.fixture(scope="module")
def backup(tmp_path_factory):
    out = tmp_path_factory.mktemp("backup")
    job = ModelJob("backup", BACKUP, out / "backup.json", workers=1)
    return _completed(run_jobs([job]))["backup"]


@pytest.fixture(scope="module")
def diamonds(tmp_path_factory):
    out = tmp_path_factory.mktemp("diamonds")
    base = yaml.safe_load(DIAMOND.read_text())
    base["failures"]["bd-down"] = {"links": "bd", "probability": 0.25}

    margin = deepcopy(base)
    margin["failures"]["one-link"] = {"links": "**", "any": 1}
    margin["questions"] = {
        "margin": {
            "type": "max_scale",
            "resolution": 0.01,
            "demands": "d",
            "failures": ["cut-bd"],
        },
        "ties": {
            "type": "max_scale",
            "resolution": 0.01,
            "demands": "d",
            "failures": ["one-link"],
        },
        "two_sets": {
            "type": "max_scale",
            "resolution": 0.01,
            "demands": "d",
            "failures": ["cut-bd", "bd-down"],
        },
    }

    both = deepcopy(base)
    both["questions"] = {
        "both": {
            "type": "placement",
            "demands": "d",
            "failures": ["bd-down"],
            "scale": 1.2,
            "max_loss": 0,
            "max_utilization": 0.9,
        }
    }

    states = deepcopy(base)
    states["network"]["links"]["ac"]["capacity"] = 5
    states["network"]["links"]["cd"]["capacity"] = 5
    states["domains"]["net"]["drain"] = {"hard": "exclude"}
    states["maintenance"] = {
        "upgrade": {"select": {"nodes": ["B", "C"]}, "phases": [{"drain": "hard"}]}
    }
    one_at_a_time = {"upgrade": {"any": 1}}
    states["questions"] = {
        "kept": {
            "type": "placement",
            "demands": "d",
            "failures": ["bd-down"],
            "max_loss": 0,
            "maintenance": one_at_a_time,
        },
        "flows": {
            "type": "max_flow",
            "source": "A",
            "destination": ["B", "D"],
            "mode": "pairwise",
            "maintenance": one_at_a_time,
        },
    }
    jobs = [
        ModelJob("margin", margin, out / "margin.json", workers=1),
        ModelJob("both", both, out / "both.json", workers=1),
        ModelJob("states", states, out / "states.json", workers=1),
    ]
    return _completed(run_jobs(jobs))


def test_cli_guide_shows_the_multi_study_scale_line(backup):
    guide = (Path(__file__).resolve().parents[1] / "docs/cli.md").read_text()
    lines = guide.splitlines()
    (start,) = [i for i, text in enumerate(lines) if text.startswith("  two_sets  ")]
    shown = [text[len("  two_sets  ") :] for text in lines[start : start + 6]]
    assert shown == answer_text(backup, "two_sets")
    # A question where every multiple fits is refused.
    assert answer_text(backup, "margin_zero")[0].startswith("refused: ")


# Selecting a study and a question


def _two_studies(tmp_path, order):
    document = {
        "units": {"resolution": 1},
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 10}},
        },
        "domains": {
            "net": {
                "nodes": "**",
                "forwarding": {
                    "routing": "centralized_te",
                    "admission": "controlled",
                    "source_allocation": "optimized",
                },
            }
        },
        "demands": {"d": {"source": "A", "destination": "B", "rate": 10}},
        "failures": {
            "cut": {"links": "ab", "any": 1},
            "partial": {"links": "ab", "probability": 0.25},
        },
        "questions": {
            "placed": {"type": "placement", "demands": "d", "failures": list(order)}
        },
    }
    name = "-".join(order)
    job = ModelJob(name, document, tmp_path / f"{name}.json", workers=1)
    return _completed(run_jobs([job]))[name]


@pytest.mark.parametrize("order", [("cut", "partial"), ("partial", "cut")])
def test_a_placement_reading_reads_the_named_study_in_any_order(tmp_path, order):
    # Cutting ab always delivers nothing (area 0); a quarter chance of the cut
    # keeps 3/4. The order of the question's failures changes no reading.
    record = _two_studies(tmp_path, order)
    assert (
        placement_bandwidth(record, "placed", study="cut", probabilities=()).area == 0
    )
    partial = placement_bandwidth(record, "placed", study="partial", probabilities=())
    assert partial.area == Fraction(3, 4)
    first, second = order
    with pytest.raises(
        ValueError,
        match=f"'placed' has studies {first!r}, {second!r}; name the one to read",
    ):
        placement_bandwidth(record, "placed", probabilities=())
    with pytest.raises(ValueError, match="'placed' has no study 'drawn'"):
        placement_bandwidth(record, "placed", study="drawn", probabilities=())


def test_a_study_name_in_several_maintenance_states_selects_none(diamonds):
    # "kept" runs bd-down once with B drained and once with C drained.
    record = diamonds["states"]
    with pytest.raises(
        ValueError, match="'kept' has study 'bd-down' in several maintenance states"
    ):
        placement_bandwidth(record, "kept", study="bd-down", probabilities=())


def test_readings_refuse_raw_input_and_a_question_the_record_lacks(
    tmp_path, failover_file
):
    other = json.loads(failover_file.read_text())
    for read in (
        lambda record: placement_bandwidth(record, "exact_links", probabilities=()),
        lambda record: scale_worst_case(record, "margin_m3"),
        lambda record: max_scale_factor(record, "margin_m3"),
    ):
        with pytest.raises(ValueError, match="requires a published Run"):
            read(other)
    job = ModelJob("selected", FAILOVER, tmp_path / "selected.json", names="margin_m3")
    selected = run_jobs([job])[job.row]
    with pytest.raises(ValueError, match="The record has no question 'under_cut'"):
        placement_bandwidth(selected, "under_cut", probabilities=())
    with pytest.raises(ValueError, match="'drwan' names no record"):
        scale_worst_case(selected, "drwan")
    assert max_scale_factor(selected, "margin_m3") == Fraction(11, 10)


# Worst case and maximum scale


def test_worst_case_is_the_least_scale_of_the_diamond(diamonds):
    # Two paths of 11 carry 22 for an offer of 10 (11/5); with bd down one
    # path carries 11 (11/10). Both are multiples of the resolution 1/100.
    worst = scale_worst_case(diamonds["margin"], "margin")
    assert worst == WorstCase(
        "cut-bd",
        [],
        1,
        [{"failure": "cut-bd", "effect": "down", "element": {"link": "bd"}}],
        Fraction(11, 10),
        "resolution",
    )
    assert max_scale_factor(diamonds["margin"], "margin") == Fraction(11, 10)
    healthy = diamonds["margin"]["margin"].cases[0]
    assert healthy.scale == Fraction(11, 5)


def test_a_failed_source_is_excused_in_the_margin(failover):
    # With M3 down its 10 Gb/s is excused, as placement excuses it. M1 then
    # carries up to 66/60 and M2 up to 33/30: a physical limit of 11/10, a
    # multiple of 1/100. The healthy case reads 11/10 too, and the first case
    # wins the tie.
    assert [case.scale for case in failover["margin_m3"].cases] == [
        Fraction(11, 10)
    ] * 2
    assert scale_worst_case(failover, "margin_m3") == WorstCase(
        "m3", [], 0, [], Fraction(11, 10), "resolution"
    )
    assert max_scale_factor(failover, "margin_m3") == Fraction(11, 10)


def test_a_case_where_no_scale_fits_is_the_worst(backup):
    # With mb and cb down, M reaches C but not B: no scale fits, though the
    # other cases fit 5/4 or 28/25. It is the first such case.
    worst = scale_worst_case(backup, "margin")
    assert (worst.case, worst.scale) == (2, None)
    assert [cause["element"] for cause in worst.causes] == [
        {"link": "cb"},
        {"link": "mb"},
    ]
    assert max_scale_factor(backup, "margin") is None


def test_ties_go_to_the_first_case(diamonds, failover):
    # Any one link of the diamond down leaves one path of 11 for 10: four
    # cases at 11/10. The first, ab down, is the worst.
    worst = scale_worst_case(diamonds["margin"], "ties")
    assert (worst.case, worst.scale) == (1, Fraction(11, 10))
    assert [cause["element"] for cause in worst.causes] == [{"link": "ab"}]
    # Cutting m2 cuts M2 off (study cut, case 1); so does every single-link
    # cut of one-link. The first study's case is the worst.
    worst = scale_worst_case(failover, "margin_two")
    assert (worst.study, worst.case, worst.scale) == ("cut", 1, None)


def test_each_study_has_its_least_scale(backup):
    # mb down (1/100) leaves the path through C: 90 for 80 is 9/8, and the
    # largest multiple of 1/100 that fits is 28/25. mc down leaves mb: 100
    # for 80, 5/4, as with nothing down.
    worst = scale_worst_case(backup, "two_sets")
    assert (worst.study, worst.case, worst.scale) == (
        "mb-down",
        1,
        Fraction(28, 25),
    )
    studies = backup["two_sets"].static_studies
    first, second = studies
    least, other = first.worst_scale_case, second.worst_scale_case
    assert first.name == "mb-down" and least is not None
    assert (least.index, least.scale) == (1, Fraction(28, 25))
    assert other is not None and second.name == other.study == "mc-down"
    assert (other.index, other.scale) == (0, Fraction(5, 4))
    assert model.worst_scale_case(studies) is least


def test_a_question_where_every_scale_fits_is_refused(failover, backup):
    # A zero-rate demand fits every multiple in every case; with no up_to the
    # grid has no largest one, and NetLab-Model refuses the question at itself.
    for record in (failover, backup):
        outcome = record["margin_zero"]
        assert outcome.status == "refused"
        (issue,) = outcome.issues
        assert (issue["rule"], issue["message"]) == (
            "invalid-question",
            "question 'margin_zero': every multiple of resolution fits in each "
            "case it judges, so there is no largest scale; write up_to to bound it",
        )
        assert [place["key_path"] for place in issue["places"]] == [
            ["questions", "margin_zero"]
        ]
        assert scale_worst_case(record, "margin_zero") is None
        assert max_scale_factor(record, "margin_zero") is None


def test_worst_case_refuses_another_question_type(tmp_path, failover):
    with pytest.raises(ValueError, match="is not a max_scale question"):
        scale_worst_case(failover, "under_cut")
    with pytest.raises(ValueError, match="'absent' names no record"):
        scale_worst_case(failover, "absent")
    job = ModelJob("refused", FAILOVER, tmp_path / "refused.json", names="absent")
    refused = run_jobs([job])[job.row]
    assert refused.status == "refused"
    assert scale_worst_case(refused, "margin_m3") is None


def _damaged(record: dict, question: str, change, *, reseal: bool) -> dict:
    """The record with the question's answer changed, resealed or not."""
    damaged = deepcopy(record)
    (outcome,) = [q for q in damaged["questions"] if q["name"] == question]
    document = outcome["observation"]["document"]
    change(document["answers"][0]["result"])
    if reseal:
        outcome["expected"]["answer_sha256"] = fingerprint(document)
    return damaged


@pytest.mark.parametrize("question", ["under_cut", "margin_two", "flow_cut"])
@pytest.mark.parametrize(
    "damage",
    [
        lambda result: result.pop("studies"),
        lambda result: result["studies"][0]["cases"].pop(),
        lambda result: result["studies"][0].update(cases=[]),
    ],
    ids=["absent", "case", "empty"],
)
def test_open_refuses_a_record_whose_other_answer_was_changed(
    tmp_path, failover_file, question, damage
):
    # Unsealed, NetLab-Model refuses the document or the request digest no
    # longer matches it; resealed, the change leaves a document NetLab-Model
    # refuses.
    assert read_run(failover_file)["healthy"].status == "answered"
    original = json.loads(failover_file.read_text())
    path = tmp_path / "damaged.json"
    for reseal in (False, True):
        path.write_text(json.dumps(_damaged(original, question, damage, reseal=reseal)))
        with pytest.raises(ValueError, match=f"Question '{question}': answers "):
            read_run(path)["healthy"]


def test_the_record_binds_each_answer_to_its_question_view_and_versions(
    tmp_path, failover_file
):
    failover = json.loads(failover_file.read_text())
    assert read_run(failover_file)["margin_m3"].status == "answered"

    def bind(change):
        damaged = deepcopy(failover)
        (outcome,) = [q for q in damaged["questions"] if q["name"] == "margin_m3"]
        document = outcome["observation"]["document"]
        change(document, outcome)
        outcome["expected"]["answer_sha256"] = fingerprint(document)
        return damaged

    other = answer_of(failover, "under_cut")
    one = "observation.document does not hold one max_scale answer to this question"
    for change, message in (
        (
            lambda doc, _: doc["answers"][0].update(question="margin_none"),
            "answers /answers/0/result/studies/0/name: differs",
        ),
        (
            lambda doc, _: doc["provenance"].update(view_digest="sha256:" + "0" * 64),
            "answers /provenance/view_digest: the answers are for another network",
        ),
        (
            lambda doc, _: doc["provenance"]["versions"].update(ngraph="0.0.0"),
            "observation.document names other package versions than the record",
        ),
        # NetLab-Model refuses a second answer to one question.
        (lambda doc, _: doc["answers"].append(deepcopy(doc["answers"][0])), "answers "),
        (
            lambda doc, outcome: outcome["observation"].update(kind="placement"),
            "observation.kind expected model question type",
        ),
        (lambda doc, _: doc["answers"].__setitem__(0, deepcopy(other)), one),
    ):
        path = tmp_path / "damaged.json"
        path.write_text(json.dumps(bind(change)))
        with pytest.raises(ValueError, match=f"Question 'margin_m3': {message}"):
            read_run(path)


# Lines on netlab run and netlab build


def test_lines_name_the_study_and_the_worst_case(diamonds, failover, backup):
    assert answer_text(diamonds["margin"], "margin") == [
        "scale 1.1 (worst: case 1, link bd down)",
        "healthy scale 2.2 · bottleneck proof: A, out, 2 corridors",
        "22 Gb/s of capacity, 23 needed at 2.21",
    ]
    # Each failure set and maintenance state gets its least scale.
    assert answer_text(backup, "two_sets") == [
        "scale 1.12 (worst: case 1 under mb-down, link mb down)",
        "healthy scale 1.25 · bottleneck not established: "
        "no boundary between places rules out the next step",
        "nearest: M, out: 190 Gb/s of capacity allow 2.37",
        "at 1.25: 100 Gb/s must cross, 100 Gb/s cross",
        "under mb-down: scale 1.12",
        "under mc-down: scale 1.25",
    ]
    assert answer_text(failover, "margin_two") == [
        "No scale fits at this resolution (worst: case 1 under cut, link m2 down)",
        "healthy scale 1.1 · bottleneck proof: M1, out, 1 corridor",
        "66 Gb/s of capacity, 66.6016 needed at 1.11",
        "under cut: No scale fits at this resolution",
        "under one-link: No scale fits at this resolution",
    ]
    assert verdicts(diamonds["states"], "kept") == [
        "under bd-down during upgrade of B: violated in 2 of 2 cases: max_loss 0 Gb/s",
        "under bd-down during upgrade of B: traffic lost with chance 100%, "
        "50.0% of the offered volume",
        "under bd-down during upgrade of B: max_loss 0 Gb/s broken with chance 100%",
        "under bd-down during upgrade of C: violated in 1 of 2 cases: max_loss 0 Gb/s",
        "under bd-down during upgrade of C: traffic lost with chance 25.0%, "
        "25.0% of the offered volume",
        "under bd-down during upgrade of C: max_loss 0 Gb/s broken with chance 25.0%",
    ]
    assert answer_text(failover, "flow_cut") == [
        "least of 3 pairs: healthy 33 Gb/s · worst 0, case 1"
    ]
    assert answer_text(failover, "healthy") == ["healthy 100 Gb/s"]
    # A list of maintenance records also asks with none of them done.
    assert _study_label(None, []) == " with no maintenance"
    # Two variants whose values look alike are told apart by their types.
    assert row_label("r", {"release": 1, "seed": 3}) == "r release=1 seed=3"
    assert row_label("r", {"release": "1", "cut": "a b"}) == 'r release="1" cut=a b'


def test_a_line_checks_the_answer_once(tmp_path):
    # Sixteen failure sets each cut the only link: every study's case 1 has
    # no fitting scale, and the first study's is the worst. One line checks
    # the question's answers document once, not once per study.
    names = [f"loss-{i:02}" for i in range(16)]
    document = {
        "network": {
            "nodes": {"A": {}, "B": {}},
            "links": {"ab": {"ends": ["A", "B"], "capacity": 11}},
        },
        "domains": {
            "net": {"nodes": "**", "forwarding": {"routing": "shortest_paths"}}
        },
        "demands": {"tm": {"source": "A", "destination": "B", "rate": 10}},
        "failures": {name: {"links": "ab", "any": 1} for name in names},
        "questions": {
            "many": {
                "type": "max_scale",
                "resolution": 0.01,
                "demands": "tm",
                "failures": names,
            }
        },
    }
    job = ModelJob("many", document, tmp_path / "many.json", workers=1)
    batch = _completed(run_jobs([job]))
    # Count NetLab-Model's check of the answers document.
    visits = Mock(wraps=nm.build_answers)
    with patch.object(nm, "build_answers", visits):
        record = read_run(job.output)
        lines = answer_text(record, "many")
        assert visits.call_count == 1
        # Displaying the published run and reading it again from memory reuse its check.
        visits.reset_mock()
        assert summary_text(summary_view(batch["many"]))
        assert max_scale_factor(record, "many") is None
        assert visits.call_count == 0
    assert lines == [
        "No scale fits at this resolution (worst: case 1 under loss-00, link ab down)",
        "healthy scale 1.1 · bottleneck proof: A, out, 1 corridor",
        "11 Gb/s of capacity, 11.1016 needed at 1.11",
        *(f"under {name}: No scale fits at this resolution" for name in names),
    ]


def test_a_drawn_line_states_the_verdict_apart_from_its_draws(failover):
    # The verdict follows the module's violating cases. The control
    # is judged even when no draw lands on it.
    for name, verdict in (
        (
            "reference_lost",
            "violated in the control (all 4 draws held): max_loss 0 Gb/s",
        ),
        (
            "no_draws_lost",
            "violated in the control (0 draws): max_loss 0 Gb/s",
        ),
        ("no_draws", "held in the healthy reference (0 draws)"),
        ("drawn", "held in 4 of 4 draws"),
        ("sampled_links", "violated in 11 of 16 draws: max_loss 0 Gb/s"),
    ):
        assert verdicts(failover, name)[0] == verdict


def test_most_excused_names_its_own_case(tmp_path):
    document = yaml.safe_load(FAILOVER.read_text())
    document["network"]["links"]["m2"]["capacity"] = 20
    document["failures"]["site"] = {"nodes": ["M2", "M3"], "any": 1}
    document["questions"] = {
        "sites": {"type": "placement", "demands": "tm", "failures": "site"}
    }
    source = tmp_path / "sites.yaml"
    source.write_text(yaml.safe_dump(document))
    job = ModelJob("sites", source, tmp_path / "sites.run.json", workers=1)
    result = _completed(run_jobs([job]))["sites"]
    outcome = result["sites"]
    (study,) = summary_view(result)["questions"][0]["studies"]
    largest = study["largest_excused"]
    (_, worst, excused) = answer_readings(outcome)
    assert worst["values"]["lost"]["exact"] == "10/1"
    assert largest["ref"]["index"] == excused["case"] != worst["case"]
    assert largest["value"] == {"exact": "30/1", "approx": 30.0, "unit": "Gb/s"}
    assert excused["basis"] == "most_excused"
    assert excused["values"]["excused"] == {**largest["value"], "bound": "exact"}
    assert (
        f"most excused 30 of 100 Gb/s, case {largest['ref']['offset']}"
        in answer_text(result, "sites")[0]
    )


def test_run_and_build_print_the_reference_verdict(tmp_path, capsys):
    document = yaml.safe_load(FAILOVER.read_text())
    document["questions"] = {
        name: document["questions"][name]
        for name in ("reference_lost", "no_draws", "no_draws_lost")
    }
    (tmp_path / "drawn.yaml").write_text(yaml.safe_dump(document))
    (tmp_path / "metro.yaml").write_text("physical: {M1: {attrs.kind: metro}}\n")
    (tmp_path / "drawn.yml").write_text(
        yaml.safe_dump(document) + "recipe:\n  - geography: {file: metro.yaml}\n"
    )
    empty = "no BAC: Failure study has no positively weighted cases"
    lines = [
        "drawn",
        f"  no_draws        held in the healthy reference (0 draws) · healthy 100 Gb/s · {empty}",
        "  no_draws_lost   violated in the control (0 draws): "
        f"max_loss 0 Gb/s · control 100 of 104 Gb/s · {empty}",
        "  reference_lost  violated in the control (all 4 draws held): "
        "max_loss 0 Gb/s · control 100 of 104 Gb/s · no case loses offered traffic"
        " · most excused 104 of 104 Gb/s, case 1 · BW@90 0.000 · BAC 0.000",
        "                  traffic lost in 0% of draws",
        "                  max_loss 0 Gb/s broken in 0% of draws",
    ]
    main(["run", str(tmp_path / "drawn.yaml"), "--output-dir", str(tmp_path / "run")])
    assert capsys.readouterr().out.splitlines() == [
        *lines,
        f"  {tmp_path / 'run' / 'drawn.run.json'}",
    ]
    built = tmp_path / "build"
    main(["build", str(tmp_path / "drawn.yml"), "--output-dir", str(built)])
    assert capsys.readouterr().out.splitlines() == [
        *lines,
        f"  {built / 'drawn.run.json'}",
    ]


def test_run_prints_verdict_lines_and_keeps_exit_codes(tmp_path, capsys):
    questions = (
        "none",
        "under_m3",
        "under_cut",
        "drawn",
        "sampled_links",
        "healthy",
        "margin_none",
        "margin_m3",
        "flow_cut",
    )
    argv = ["run", str(FAILOVER), "--output-dir", str(tmp_path)]
    for name in questions:
        argv += ["--question", name]
    main(argv)  # A violated bound is an answer: no exit status.
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" · ")[0] for line in lines] == [
        "failover",
        "  drawn          held in 4 of 4 draws",
        "                 traffic lost in 0% of draws",
        "                 max_loss 0 Gb/s broken in 0% of draws",
        "  flow_cut       least of 3 pairs: healthy 33 Gb/s",
        "  healthy        healthy 100 Gb/s",
        "  margin_m3      scale 1.1 (worst: case 0, no failure)",
        "                 66 Gb/s of capacity, 66.6016 needed at 1.11",
        "                 most excused 10 of 100 Gb/s at scale 1, case 1",
        "  margin_none    scale 1.1",
        "                 66 Gb/s of capacity, 66.6016 needed at 1.11",
        "  none           held",
        "  sampled_links  violated in 11 of 16 draws: max_loss 0 Gb/s",
        # 11 of 16 draws is 68.75%.
        "                 traffic lost in 68.8% of draws, 30.0% of the offered volume",
        "                 max_loss 0 Gb/s broken in 68.8% of draws",
        "  under_cut      violated in 1 of 2 cases: max_loss 0 Gb/s",
        "                 traffic lost with chance 100%, 30.0% of the offered volume",
        "                 max_loss 0 Gb/s broken with chance 100%",
        "  under_m3       held in 2 of 2 cases",
        f"  {tmp_path / 'failover.run.json'}",
    ]

    bad = tmp_path / "bad.yaml"
    bad.write_text(FAILOVER.read_text().replace("capacity: 66", "capacity: -1"))
    with pytest.raises(SystemExit) as exit_status:
        main(["run", str(bad), "--output-dir", str(tmp_path)])
    assert exit_status.value.code == 1
    captured = capsys.readouterr()
    first, refusal, output = captured.out.splitlines()
    assert (first, output) == ("bad", f"  {tmp_path / 'bad.run.json'}")
    assert refusal.startswith("  refused: link ")
    assert "capacity must be a nonnegative number" in captured.err
