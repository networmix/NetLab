"""The failures of one run beside the same failures of another."""

import json

import pytest

import netlab
from netlab import ModelJob, StaticSelection, TimeSelection, read_run, run_jobs
from netlab._diff import compare_projected, project
from netlab._diff_answers import _lacking
from netlab._diff_text import _context
from netlab._draws import compare_draws, demand_draws, read_draws
from netlab._question_definition import demand_facts
from netlab._screen_questions import demand_difference, demand_rounding
from netlab.views import RunExplorer, compared_failures
from tests.test_failure_views import _MODEL

pytest.importorskip("netlab_sim")
_WIDER = ("{ends: [A, C], capacity: 6,", "{ends: [A, C], capacity: 7,")
_LIGHTER = ("rate: 8", "rate: 7")
_LONGER = (
    "    cd: {ends",
    "    ad: {ends: [A, D], capacity: 1, metric: 90, delay: 0}\n    cd: {ends",
)
_RENAMED = ("  static: {type", "  other: {type")


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("compared")
    jobs = []
    for name, edit in {
        "first": ("", ""),
        "wider": _WIDER,
        "lighter": _LIGHTER,
        "longer": _LONGER,
        "renamed": _RENAMED,
    }.items():
        source = folder / f"{name}.yaml"
        source.write_text(_MODEL.replace(*edit) if edit[0] else _MODEL)
        jobs.append(
            ModelJob(
                name,
                source,
                folder / f"{name}.run.json",
                outputs=StaticSelection(loads=True),
                time_outputs=TimeSelection(delivery=True),
                workers=1,
            )
        )
    run_jobs(jobs)
    return {job.row: folder / f"{job.row}.run.json" for job in jobs}


@pytest.fixture(scope="module")
def runs(files):
    return {name: read_run(path) for name, path in files.items()}


def _exact(item):
    return [item[side] and item[side]["exact"] for side in ("before", "after", "delta")]


def _rows(run, found):
    """The compared rows by the link that failed, in the list of the page."""
    (listed,) = found["lists"]
    names = {
        row["case"]: row["causes"][0]["address"]
        for row in RunExplorer(run).failures()["list"]["rows"]
    }
    return {names[row["case"]]: row for row in listed["rows"] if row["case"] in names}


def test_the_fullest_link_of_the_other_run_stands_also_where_it_lost_traffic(answered):
    light = _MODEL.replace("rate: 8", "rate: 6")
    first, other = answered(light), answered(_MODEL)
    listed = {
        name: RunExplorer(run).failures() for name, run in (("6", first), ("8", other))
    }
    summary = {name: one["lists"][0]["summary"] for name, one in listed.items()}
    assert not summary["6"]["after"]["losing"] and summary["8"]["after"]["losing"]
    (found,) = [
        one
        for one in compared_failures(first, other)["lists"]
        if one["question"] == "static"
    ]
    cases = {case.index: case for case in other["static"].cases}
    rows = {row["case"]: row for row in found["rows"]}
    for index in range(1, len(cases)):
        share = cases[index].fullest.share
        assert (
            rows[index]["fullest"]["after"]["exact"]
            == f"{share.numerator}/{share.denominator}"
        )
        # The page compares it with the reading of this run, so both are exact.
        assert rows[index]["their_fullest"]["value"] == rows[index]["fullest"]["after"]
    most = max(case.fullest.share for index, case in cases.items() if index)
    assert found["theirs"]["fullest"]["value"]["approx"] == float(most)
    assert found["metrics"]["fullest"]["after"]["approx"] == float(most)


def test_the_fullest_link_of_a_row_is_as_exact_as_that_of_the_other_run(answered):
    # Without a run over time nothing is lost here, and the rows show the fullest links.
    timed = next(row for row in _MODEL.splitlines(True) if "loss_over_time" in row)
    calm = _MODEL.replace(timed, "")
    first = answered(calm.replace("rate: 8", "rate: 6"))
    (listed,) = compared_failures(first, answered(calm))["lists"]
    compared = {row["case"]: row for row in listed["rows"]}
    rows = RunExplorer(first).failures()["list"]["rows"]
    assert len(rows) == 4
    for row in rows:
        own = row["readings"]["utilization"]["value"]
        assert own == compared[row["case"]]["fullest"]["before"]
        assert own["approx"] == row["fullest"]["share"] > 0


def test_a_failure_stands_beside_the_same_failure_of_the_other_run(runs):
    first, other = runs["first"], runs["wider"]
    found = compared_failures(first, other)
    (listed,) = found["lists"]
    assert (listed["question"], listed["study"], listed["reason"]) == (
        "static",
        0,
        None,
    )
    # C has room for 6 of 8 through A, and then for 7 there but still for 6 to D.
    assert _exact(listed["metrics"]["after"]) == ["1/4", "1/4", "0/1"]
    # Nothing arrives for the 3 s in which routes change.
    assert _exact(listed["metrics"]["during"]) == ["1/1", "1/1", "0/1"]
    assert _exact(listed["metrics"]["convergence"]) == ["3/1", "3/1", "0/1"]
    rows = _rows(first, found)
    assert rows.keys() == {"ab", "bd", "ac", "cd"}
    assert _exact(rows["ab"]["after"]) == ["1/4", "1/4", "0/1"]
    assert _exact(rows["ab"]["during"]) == ["1/1", "1/1", "0/1"]
    assert _exact(rows["ac"]["after"]) == ["0/1", "0/1", "0/1"]
    assert listed["added"] == 0
    assert [one["path"] for one in found["changes"]] == [
        ["network", "links", "ac", "capacity"]
    ]


def test_another_offer_keeps_both_readings_and_says_why_they_have_no_difference(runs):
    found = compared_failures(runs["first"], runs["lighter"])
    (listed,) = found["lists"]
    for item in (
        listed["metrics"]["after"],
        _rows(runs["first"], found)["ab"]["after"],
    ):
        assert _exact(item) == ["1/4", "1/7", None]
        assert "offered traffic" in item["reason"]


def test_a_failure_that_only_the_other_run_has_is_counted(runs):
    (listed,) = compared_failures(runs["first"], runs["longer"])["lists"]
    assert listed["added"] == 1
    back = compared_failures(runs["longer"], runs["first"])
    rows = _rows(runs["longer"], back)
    assert back["lists"][0]["added"] == 0
    # The other run has no link `ad`, so nothing stands beside its failure.
    assert _exact(rows["ad"]["after"]) == ["0/1", None, None]


def test_a_run_without_an_answer_is_named_with_the_reason(runs, tmp_path):
    def solved(name, text):
        source = tmp_path / f"{name}.yaml"
        source.write_text(text)
        target = tmp_path / f"{name}.run.json"
        run_jobs([ModelJob(name, source, target, workers=1)])
        return read_run(target)

    broken = solved("broken", _MODEL + "\n  : [")
    assert broken.status == "refused" and broken.reason
    found = compared_failures(runs["first"], broken)
    assert found["warnings"] == []
    for listed in found["lists"]:
        lacks = {"run": "after", "lacks": "answers", "reason": broken.reason}
        assert listed["unanswered"] == [lacks]
        assert listed["reason"].startswith("the second run has no answers: ")

    healthy = _MODEL.replace("demands: big, failures: one-link}", "demands: big}", 1)
    other = solved("other", healthy)
    (listed,) = compared_failures(runs["first"], other)["lists"]
    assert listed["unanswered"] == [{"run": "after", "lacks": "study", "reason": None}]
    assert "only for other failures or states" in listed["reason"]
    assert (
        compared_failures(runs["first"], runs["wider"])["lists"][0]["unanswered"] == []
    )


def test_a_question_that_the_other_run_lacks_has_no_comparison(runs):
    (listed,) = compared_failures(runs["first"], runs["renamed"])["lists"]
    assert listed["reason"] == "the second run does not ask this question"
    assert listed["unanswered"] == [
        {"run": "after", "lacks": "question", "reason": None}
    ]
    assert _exact(listed["metrics"]["after"]) == ["1/4", None, None]
    # The run over time has the same name in both.
    assert _exact(listed["metrics"]["during"])[2] == "0/1"


def test_records_with_any_name_compare_as_the_open_runs_do(runs, files, tmp_path):
    paths = []
    for number, name in enumerate(("first", "lighter")):
        paths.append(tmp_path / f"{number}.run.json")
        paths[-1].write_bytes(files[name].read_bytes())
    (group,) = netlab.diff(*paths)["groups"]
    (pair,) = group["pairs"]
    answers = {one["question"]: one for one in pair["answers"]}
    listed = compared_failures(runs["first"], runs["lighter"])["lists"][0]
    assert (
        answers["static"]["metrics"]["largest.lost_share"] == listed["metrics"]["after"]
    )
    timed = answers["timed"]
    assert timed["metrics"]["largest.during.lost_share"] == listed["metrics"]["during"]
    assert len(timed["cases"]) == 4
    json.dumps(group)


def _edited(*edits):
    model = _MODEL
    for old, new in edits:
        assert model.count(old) == 1, old
        model = model.replace(old, new)
    return model


def _sites(d, c, group_mode):
    """A demand of 8 that ``group_mode`` splits over two pairs of the sites."""
    ends = [f"{{nodes: [{pair}], group_by: attrs.site}}" for pair in ("A, B", "C, D")]
    return _edited(
        (
            "{A: {}, B: {}, C: {}, D: {}}",
            "{A: {attrs: {site: 1}}, B: {attrs: {site: 2}}, "
            f"C: {{attrs: {{site: {c}}}}}, D: {{attrs: {{site: {d}}}}}}}",
        ),
        (
            "{source: A, destination: D",
            f"{{source: {ends[0]}, destination: {ends[1]}, mode: pairwise, "
            f"group_mode: {group_mode}",
        ),
    )


_STATIC = "static: {type: placement, demands: big, failures: one-link}"
_TIMED = "timed: {type: loss_over_time, demands: big, failures: one-link, horizon: 20}"
_ONE = (("one-link: {links", "one: {links: ac}\n  one-link: {links"),)
_ONE += ((_STATIC, _STATIC.replace("one-link", "one")),)


def _drawn(question, seed):
    return question, question.replace("}", f", iterations: 12, seed: {seed}}}")


def _night(rate):
    """A demand that begins after 10 s, with nothing before."""
    return _edited(("rate: 8", f"rate: {rate}, scale: {{values: [0, 1], every: 10}}"))


@pytest.fixture(scope="module")
def answered(tmp_path_factory):
    """Give the run of a model, which is made when it is first asked for."""
    folder, known = tmp_path_factory.mktemp("answered"), {}

    def run(model):
        if model not in known:
            source = folder / f"{len(known)}.yaml"
            source.write_text(model)
            job = ModelJob(
                "row",
                source,
                source.with_suffix(".run.json"),
                time_outputs=TimeSelection(delivery=True)
                if "loss_over_time" in model
                else None,
                workers=1,
            )
            (one,) = run_jobs((job,)).values()
            assert one.status == "completed", one.issues
            known[model] = read_run(job.output)
        return known[model]

    return run


_CROSS, _INSIDE = _sites(2, 1, "group_pairwise"), _sites(2, 1, "per_group")
_SHARES = ("after", "during")


@pytest.mark.parametrize(
    ("before", "after", "same"),
    [
        # A sends to D and B to C, or A to C and B to D.
        (_CROSS, _INSIDE, False),
        # Only the groups of C and D change places.
        (_INSIDE, _sites(1, 2, "per_group"), False),
        # Another mode, and other groups, but the same pairs.
        (_CROSS, _sites(1, 2, "per_group"), True),
        # Nothing is sent when these runs start.
        (_night(8), _night(7), False),
        (_night(8), _night("8.0"), True),
    ],
    ids=["group_mode", "groups", "pairs", "later", "equal"],
)
def test_loss_is_subtracted_only_if_the_same_pairs_offer_the_same(
    answered, before, after, same
):
    first, other = answered(before), answered(after)
    if "values:" in before:
        # A placement needs a moment for this demand, so only the run over time answers.
        assert first["static"].status != "answered"
    (listed,) = compared_failures(first, other)["lists"]
    items = [listed["metrics"][name] for name in _SHARES if name in listed["metrics"]]
    items += [
        row[name] for row in listed["rows"][1:] for name in _SHARES if name in row
    ]
    # Before the first traffic there is no share of it.
    items = [item for item in items if (item["before"], item["after"]) != (None, None)]
    assert len(items) > 4
    for item in items:
        assert None not in (item["before"], item["after"])
        assert (item["delta"] is not None) == same
        assert same or "offered traffic" in item["reason"] or "demand" in item["reason"]
    # A study compares two of its rows by the same rule.
    facts = [demand_facts(run.model, run["timed"], {}) for run in (first, other)]
    assert (demand_difference(*({"demand": one} for one in facts)) is None) == same


def test_the_largest_reading_is_that_of_the_listed_failures(answered):
    # The question over time follows four links, and the placement asks about one.
    one = answered(_edited(*_ONE))
    listed = compared_failures(one, one)["lists"][0]
    assert listed["question"] == "static"
    assert _exact(listed["metrics"]["during"]) == ["0/1", "0/1", "0/1"]
    assert _exact(listed["metrics"]["simulated"]) == ["0/1", "0/1", "0/1"]
    # B notices its failures later, and `ac` does not touch it.
    rule = '{nodes: "**", set: {detection_time: 1, fib_update_time: 1, local_repair: false}}'
    late = rule.replace('"**"', "B").replace("detection_time: 1", "detection_time: 4")
    others = rule.replace('"**"', "[A, C, D]")
    slow = _edited(*_ONE, (rule, f"{others}\n  - {late}"))
    after = compared_failures(one, answered(slow))["lists"]
    assert _exact(after[0]["metrics"]["convergence"]) == ["3/1", "3/1", "0/1"]


def _split(b, c, d, scale="1"):
    """A sends 4 to each site of B, C and D, and equal shares to the nodes of a site."""
    sites = ", ".join(
        f"{node}: {{attrs: {{site: {site}}}}}"
        for node, site in (("B", b), ("C", c), ("D", d))
    )
    # One more question takes its scale from a search, so a record alone cannot ask it.
    asked = "scaled: {type: placement, demands: big, scale: growth}"
    return _edited(
        ("{A: {}, B: {}, C: {}, D: {}}", f"{{A: {{}}, {sites}}}"),
        (
            "destination: D, rate: 8",
            "destination: {nodes: [B, C, D], group_by: attrs.site}, "
            f"mode: pairwise, rate: 8, scale: {scale}",
        ),
        (f"  {_STATIC}\n", f"  {_STATIC}\n  {asked}\n"),
    )


def _whole(model, q, rate=8, profile="1"):
    """The model with a stated quantum and another rate."""
    edits = (
        ("resolution: 0.0009765625", f"resolution: {q}"),
        ("rate: 8, scale: 1", f"rate: {rate}, scale: {profile}"),
    )
    for old, new in edits:
        assert model.count(old) == 1, old
        model = model.replace(old, new)
    return model


def _facts(run, question):
    assert run[question].status == "answered", run[question].reason
    return {"demand": demand_facts(run.model, run[question], {})}


_OTHER = "The runs offer different demand"
_ASKED = ("static", "timed", "growth", "scaled")


@pytest.mark.parametrize(
    ("before", "after", "same"),
    [
        # B is alone in one model, and D in the other: 4, 2, 2 and 2, 2, 4.
        (_split(1, 2, 2), _split(1, 1, 2), ()),
        # Only the names of the groups differ. Their order can matter at another scale.
        (_split(1, 2, 2), _split(3, 1, 1), ("static", "timed")),
        # The groups have other names and keep their order.
        (_split(1, 2, 2), _split(2, 3, 3), _ASKED),
        # Of 5 units the first group gets 3: 3, 1, 1 and 2, 2, 1.
        (_whole(_split(1, 2, 2), 1, 5), _whole(_split(3, 1, 1), 1, 5), ()),
        # Quarters divide 5 without a rest: 5/2, 5/4, 5/4.
        (
            _whole(_split(1, 2, 2), 0.25, 5),
            _whole(_split(3, 1, 1), 0.25, 5),
            ("static", "timed"),
        ),
        # The offer is 4 and later 5, so the rest appears during the run.
        (
            _whole(_split(1, 2, 2), 1, 1, "{values: [4, 5], every: 10}"),
            _whole(_split(3, 1, 1), 1, 1, "{values: [4, 5], every: 10}"),
            (),
        ),
    ],
    ids=["shares", "names", "order", "rest", "quarters", "later"],
)
def test_two_answers_compare_if_they_offered_the_same(answered, before, after, same):
    first, other = answered(before), answered(after)
    asked = ("timed",) if "values" in before else _ASKED
    for question in asked:
        pair = _facts(first, question), _facts(other, question)
        reason = demand_difference(*pair)
        assert reason == (None if question in same else _OTHER), question
    for listed in compared_failures(first, other)["lists"]:
        items = [
            listed["metrics"][name]
            for name in ("during", "after")
            if name in listed["metrics"]
        ]
        items += [row["after"] for row in listed["rows"][1:]]
        for item in items:
            assert None not in (item["before"], item["after"])
            kept = listed["question"] in same
            if listed["question"] == "scaled":
                # Here both sides have found their scale, so its offers are known.
                continue
            assert (item["delta"] is not None) == kept, listed["question"]


def _thirds(spare, q="auto", wire=6, order=(1, 2, 3), question=_STATIC):
    """A sends 10 to B, C and D. ``spare`` is a line to E, which gets no traffic."""
    model = _split(*order).replace("rate: 8,", "rate: 10,")
    model = model.replace("resolution: 0.0009765625", f"resolution: {q}")
    model = model.replace(f"  {_TIMED}\n", "").replace(
        "capacity: 6", f"capacity: {wire}"
    )
    model = model.replace(f"  {_STATIC}\n", f"  {question}\n")
    model = model.replace("{A: {}, B", "{E: {}, A: {}, B")
    line = f"    ae: {{ends: [A, E], capacity: {spare}, metric: 1, delay: 0}}\n"
    return model.replace("    cd: {ends", f"{line}    cd: {{ends")


def _rounded(first, other, question):
    """The rounding that Study gives for two answers, and the one of `diff`."""
    facts = _facts(first, question), _facts(other, question)
    assert demand_difference(*facts) is None
    group = compare_projected(project(first), project(other))
    (answer,) = (
        one for one in group["pairs"][0]["answers"] if one["question"] == question
    )
    found = demand_rounding(*facts)
    assert found == answer["rounding"]
    return found, answer, " · ".join(_context(answer))


def _quanta(found):
    return [one["exact"] for one in found["quantum"]]


def test_an_automatic_quantum_is_the_same_one_written_out(answered):
    first = answered(_thirds(1))
    stated = answered(_thirds(1, float(first["static"].q)))
    for question in ("static", "growth", "scaled"):
        found, answer, text = _rounded(first, stated, question)
        assert found is None and answer["reason"] is None
    assert "same demand matrix (" in text


def test_another_quantum_keeps_the_difference_and_says_what_it_moved(answered):
    first, wide = answered(_thirds(1)), answered(_thirds(200))
    small, large = first["static"].q, wide["static"].q
    assert small < large
    found, answer, text = _rounded(first, wide, "static")
    assert _quanta(found) == [
        f"{one.numerator}/{one.denominator}" for one in (small, large)
    ]

    def offered(run):
        case = run["static"].cases[0]
        return {tuple(leaf.destinations): leaf.offered.amount for leaf in case.leaves}

    before, after = offered(first), offered(wide)
    moved = sum(abs(before[end] - after[end]) for end in before) / 2
    assert moved and found["moved"]["exact"] == f"{moved.numerator}/{moved.denominator}"
    assert answer["metrics"]["worst.lost_share"]["delta"] is not None
    assert "same demand matrix" not in text and "demand matrix rounded by" in text
    (listed,) = (
        one
        for one in compared_failures(first, wide)["lists"]
        if one["question"] == "static"
    )
    assert listed["rounding"] == found
    assert listed["metrics"]["after"]["delta"] is not None
    # The scale of the search moves, so the amounts have no difference of their own.
    found, answer, _ = _rounded(first, wide, "growth")
    assert found["moved"] is None and answer["metrics"]["scale"]["delta"] is not None
    # Another order of the groups is other traffic, whatever the quantum.
    other = answered(_thirds(200, order=(3, 2, 1)))
    for question in ("static", "growth", "scaled"):
        facts = _facts(first, question), _facts(other, question)
        assert demand_difference(*facts) == _OTHER
        assert demand_rounding(*facts) is None


def test_a_real_difference_stands_beside_a_moved_unit(answered):
    first, wider = answered(_thirds(1, 0.25)), answered(_thirds(1, 1, wire=7))
    found, answer, _ = _rounded(first, wider, "static")
    assert _quanta(found) == ["1/4", "1/1"]
    # 3.5, 3.25, 3.25 and 4, 3, 3.
    assert found["moved"]["exact"] == "1/2"
    delta = answer["metrics"]["worst.delivered"]["delta"]
    assert abs(delta["approx"]) > found["moved"]["approx"]


def test_equal_offers_name_other_quanta_and_have_moved_nothing(answered):
    # A demand of one pair takes no part in a split, and 8 is whole in both.
    first, other = (answered(_edited(("0.0009765625", q))) for q in ("0.5", "0.25"))
    found, answer, text = _rounded(first, other, "static")
    assert _quanta(found) == ["1/2", "1/4"] and found["moved"]["exact"] == "0/1"
    assert answer["reason"] is None and "same demand matrix" in text


def test_draws_with_another_rounding_keep_their_difference(answered):
    law = "{mean: 1, distribution: lognormal, sigma: 0.2}"
    _, question = _drawn(_STATIC, 3)
    question = question.removeprefix("  ").removesuffix("\n")

    def draws(q):
        run = answered(
            _thirds(1, q, question=question).replace("scale: 1", f"scale: {law}")
        )
        outcome = run["static"]
        return run, read_draws(outcome, outcome.static_studies[0].judged_cases)

    (first, before), (other, after) = draws(0.25), draws(0.5)
    found = compare_draws(before, after)
    assert (found.demand, found.rounded) == (0, found.draws)
    noted, answer, _ = _rounded(first, other, "static")
    assert _quanta(noted) == ["1/4", "1/2"] and noted["moved"] is None
    for case in answer["cases"]:
        assert case["metrics"]["lost"]["delta"] is not None


def test_draws_of_equal_pairs_with_another_split_differ(answered):
    law = "{mean: 1, distribution: lognormal, sigma: 0.2}"

    def draws(*sites):
        model = _split(*sites, scale=law)
        old, new = _drawn(_STATIC, 3)
        outcome = answered(model.replace(old, new))["static"]
        return demand_draws(outcome, outcome.static_studies[0].judged_cases)

    first, other = draws(1, 2, 2), draws(1, 1, 2)
    assert first == draws(2, 3, 3)
    assert len(first["key"]) == 12 and not {*first["key"]} & {*other["key"]}
    # A drawn rate leaves a rest, and the first group gets it.
    assert not {*first["key"]} & {*draws(3, 1, 1)["key"]}


def _causes(run):
    return {
        one["case"]: [cause["address"] for cause in one["causes"]]
        for one in RunExplorer(run).failures(question="static")["list"]["rows"]
    }


def test_a_draw_stands_beside_the_other_only_with_the_same_failure(answered):
    scale = (
        "rate: 8",
        "rate: 8, scale: {mean: 1, distribution: lognormal, sigma: 0.2}",
    )
    first, other = (
        answered(_edited(scale, _drawn(_STATIC, seed), _drawn(_TIMED, seed)))
        for seed in (3, 5)
    )
    listed = compared_failures(first, other)["lists"][0]
    before, after = _causes(first), _causes(other)
    rows = {row["case"]: row for row in listed["rows"]}
    same = {case for case in before if before[case] == after.get(case)}
    assert same and before.keys() - same
    for case in before:
        assert (rows[case]["after"]["after"] is not None) == (case in same)
        what = "demand" if case in same else "failures"
        assert rows[case]["after"]["delta"] is None
        assert rows[case]["after"]["reason"] == f"different {what} in this draw"
    assert listed["added"] == len(after.keys() - same)


def test_sampled_failures_of_one_demand_are_matched_by_their_causes(answered):
    first, other = (
        answered(_edited((f"  {_STATIC}\n", ""), _drawn(_TIMED, seed)))
        for seed in (3, 5)
    )
    for after in (first, other):
        listed = compared_failures(first, after)["lists"][0]
        rows = [row for row in listed["rows"] if row["case"]]
        assert len(rows) == 4
        for row in rows:
            assert _exact(row["after"])[2] == _exact(row["during"])[2] == "0/1"
        assert listed["added"] == 0


@pytest.mark.parametrize("study", [None, "one-link"])
def test_a_question_without_an_answer_says_why_whatever_its_failures(study):
    refused = {"details": {"status": "not_answered", "reason": "too many cases"}}
    run = {"answers": {("static", "placement", None, "[]"): refused}, "reason": None}
    missing = {"details": {"status": "missing"}}
    answer = missing if study else refused
    assert _lacking(run, ("static", "placement", study, "[]"), answer) == {
        "lacks": "answer",
        "reason": "too many cases",
    }
