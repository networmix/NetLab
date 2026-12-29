"""A CLI invocation owns its new directory, never previous publications."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from netlab import diff
from netlab.cli import main
from tests.test_cli_model_batch import DIAMOND, _cli


def test_concurrent_runs_reserve_separate_directories(tmp_path):
    source = tmp_path / "my model.yaml"
    source.write_bytes(DIAMOND.read_bytes())
    (tmp_path / "results/my model-9").mkdir(parents=True)
    (tmp_path / "results/my model-2").mkdir()
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(_cli, tmp_path, "run", source) for _ in range(2)]
        replies = [future.result() for future in futures]
    for reply in replies:
        assert reply.returncode == 0, reply.stderr
    for number in [10, 11]:
        folder = Path(f"results/my model-{number}")
        assert (tmp_path / folder / "my model.run.json").exists()
        assert sum(reply.stderr.count(str(folder)) >= 2 for reply in replies) == 1
    assert not list(tmp_path.glob("*.run.json"))


@pytest.mark.parametrize("occupied", ["b.plan.json", "b.run.json"])
def test_name_taken_before_any_solve(tmp_path, monkeypatch, capsys, occupied):
    monkeypatch.chdir(tmp_path)
    sources = Path("models")
    sources.mkdir()
    (sources / "a.yaml").write_bytes(DIAMOND.read_bytes())
    (sources / "b.yaml").write_text(
        DIAMOND.read_text()
        + (
            "study:\n  vars: {cap: [8, 10]}\n  metrics: [delivered]\n"
            if occupied.endswith(".plan.json")
            else ""
        )
    )
    if occupied.endswith(".plan.json"):
        path = sources / "b.yaml"
        path.write_text(path.read_text().replace("capacity: 11", "capacity: $cap"))
    target = tmp_path / occupied
    target.write_bytes(b"old")
    monkeypatch.setattr("netlab.jobs.run_jobs", lambda *a, **k: pytest.fail("solving"))
    with pytest.raises(SystemExit) as exc:
        main(["run", "models", "--output-dir", "."])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert occupied in error and "--output-dir" in error
    assert target.read_bytes() == b"old"
    assert not Path("results").exists()


def test_cancel_before_publication_removes_only_new_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["run", str(DIAMOND)])
    first = Path("results/placement_diamond-1/placement_diamond.run.json")
    saved = first.read_bytes()

    def cancel(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("netlab.jobs.run_jobs", cancel)
    Path("explicit").mkdir()
    for args in [[], ["--output-dir", "explicit"]]:
        with pytest.raises(SystemExit) as exc:
            main(["run", str(DIAMOND), *args])
        assert exc.value.code == 130
    assert first.read_bytes() == saved
    assert list(Path("results").iterdir()) == [first.parent]
    assert Path("explicit").is_dir()


def test_interrupted_study_keeps_only_committed_rows(tmp_path, monkeypatch, capsys):
    import netlab.jobs as jobs

    source = DIAMOND.parents[3] / "docs/examples/study/capacity.yaml"
    monkeypatch.chdir(tmp_path)
    main(["run", str(source)])
    first = Path("results/capacity-1")
    previous = {p.name: p.read_bytes() for p in first.iterdir()}
    assert len(previous) == 4
    capsys.readouterr()
    submit = jobs.run_jobs

    def stop_after_commit(*args, on_event, **kwargs):
        def stop(event):
            on_event(event)
            if event.kind == "published":
                raise KeyboardInterrupt

        return submit(*args, on_event=stop, **kwargs)

    monkeypatch.setattr(jobs, "run_jobs", stop_after_commit)
    with pytest.raises(SystemExit) as exc:
        main(["run", str(source), "--jobs", "1"])
    assert exc.value.code == 130
    reply = capsys.readouterr()
    assert not reply.out and "compare started" not in reply.err
    assert {p.name: p.read_bytes() for p in first.iterdir()} == previous
    second = Path("results/capacity-2")
    assert {p.name for p in second.iterdir()} == {
        "capacity-1.run.json",
        "capacity.plan.json",
    }
    (group,) = diff(first, second)["groups"]
    assert group["after"]["unfinished"] and len(group["pairs"]) == 1
    main(["diff", str(first), str(second)])
    assert "(unfinished, 1 of 3 records)" in capsys.readouterr().out
