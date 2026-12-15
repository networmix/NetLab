"""Smoke-test the installed UI and SDK from outside the checkout.

Run with python -IB after installing both wheels, the UI sim extra,
Python Playwright, and its Chromium browser.
"""

import hashlib
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from fractions import Fraction
from importlib import import_module, metadata
from importlib.resources import files as package_files
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urlsplit

from playwright.sync_api import (  # pyright: ignore[reportMissingImports]
    Browser,
    ConsoleMessage,
    Locator,
    Page,
    Request,
    Response,
    Route,
    expect,
    sync_playwright,
)

from netlab import ModelJob, StaticSelection, compare, read_plan, read_run, run_jobs
from netlab.results import Quantity, Run

WAIT = 15_000
JOB_WAIT = 90_000
VARIANTS = {
    "shared": (0, ("a", "b")),
    "upgraded": (0, ("a", "b")),
    "rerouted": (80, ("a",)),
}
INTERVALS = ((0, 1, 2), (1, 3, 0), (3, 4, 2))
CAPTURES = (Fraction(1, 2), Fraction(3))
MODEL = """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links:
    wire: {ends: [A, B], capacity: 10, metric: 1}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  trial: {source: A, destination: B, rate: 3}
questions:
  delivery: {type: placement, demands: trial, max_loss: 0}
"""


def installed_entrypoint() -> Path:
    assert sys.flags.isolated, "Run this script with the selected Python and -I"
    assert sys.prefix != sys.base_prefix, "Use a virtual environment with both wheels"
    prefix = Path(sys.prefix).resolve()
    for package, module in (("netlab", "netlab"), ("netlab-ui", "netlab_ui")):
        filename = import_module(module).__file__
        assert filename is not None, f"{module} needs a wheel-installed module file"
        origin = Path(filename).resolve()
        dist = metadata.distribution(package)
        assert dist.read_text("WHEEL"), f"{package} has no wheel metadata"
        assert origin.is_relative_to(prefix), f"{module} is outside the venv"
        member = f"{module}/__init__.py"
        installed = Path(str(dist.locate_file(member))).resolve()
        recorded = any(str(file) == member for file in dist.files or ())
        assert recorded and origin == installed, f"{module} did not load from its wheel"
    return Path(sysconfig.get_path("scripts")) / "netlab-ui"


def launch_url(server: subprocess.Popen[bytes]) -> str:
    assert server.stdout is not None
    data = b""
    deadline = monotonic() + 30
    while b"\n" not in data and len(data) < 4096:
        remaining = max(0, deadline - monotonic())
        readable, _, _ = select.select([server.stdout], [], [], remaining)
        if not readable:
            break
        chunk = os.read(server.stdout.fileno(), 4096 - len(data))
        if not chunk:
            break
        data += chunk
    match = re.fullmatch(rb"http://127\.0\.0\.1:(\d{1,5})/#([A-Za-z0-9_-]+)\r?\n", data)
    assert match and 0 < int(match[1]) <= 65535, (
        f"Expected a loopback launch URL on stdout (server exit: {server.poll()})"
    )
    return data.decode("ascii").strip()


def clean_error(error: Exception, token: str = "") -> str:
    message = str(error).replace(token, "[redacted]") if token else str(error)
    return re.sub(r"https?://[^\s]+", "[URL]", message)[:3500]


@contextmanager
def workspace(
    browser: Browser,
    entrypoint: Path,
    directory: Path,
    project: Path | None = None,
    refusals: tuple[str, ...] = (),
) -> Iterator[Page]:
    home = directory / "home"
    home.mkdir(parents=True, mode=0o700)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PYTHON", "NETLAB", "XDG_"))
        and not key.lower().endswith("_proxy")
    }
    env.update(HOME=str(home), TMPDIR=str(directory))
    args = [sys.executable, "-IB", str(entrypoint), "--no-browser"]
    if project is not None:
        args.append(str(project))
    with subprocess.Popen(
        args,
        cwd=directory,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as server:
        token = ""
        try:
            url = launch_url(server)
            origin, _, token = url.partition("/#")
            errors: list[str] = []
            rejected: list[str] = []
            with closing(browser.new_context(service_workers="block")) as context:
                context.set_default_timeout(WAIT)

                def route_request(route: Route) -> None:
                    target = urlsplit(route.request.url)
                    if f"{target.scheme}://{target.netloc}" == origin:
                        route.continue_()
                    else:
                        errors.append("Browser attempted an off-origin request")
                        route.abort()

                context.route("**/*", route_request)
                page = context.new_page()

                def response_seen(response: Response) -> None:
                    path = urlsplit(response.url).path
                    status = response.status
                    if 400 <= status < 500 and path in refusals:
                        rejected.append(path)
                    elif status >= 400 and (path, status) != ("/favicon.ico", 404):
                        errors.append(f"HTTP {status} for {path}")

                def console_seen(message: ConsoleMessage) -> None:
                    # Check Chromium's HTTP diagnostics through response_seen.
                    if message.type == "error" and not message.text.startswith(
                        "Failed to load resource: the server responded with a status of"
                    ):
                        errors.append(message.text)

                context.on("response", response_seen)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("websocket", lambda _: errors.append("Unexpected WebSocket"))
                page.on("console", console_seen)
                page.goto(url, wait_until="domcontentloaded")
                expect(page).to_have_url(origin + "/")
                yield page
            assert sorted(rejected) == sorted(refusals), f"Refused requests: {rejected}"
            assert not errors, "\n".join(errors)
        except Exception as error:
            raise RuntimeError(clean_error(error, token)) from None
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=5)
                    raise RuntimeError("The UI server needed forced shutdown") from None


def view(page: Page, name: str) -> Locator:
    page.get_by_role("navigation", name="Workspace", exact=True).get_by_role(
        "button", name=name, exact=True
    ).click()
    return page.get_by_role("main").get_by_role("region", name=name, exact=True)


def fact(scope: Locator, term: str) -> Locator:
    label = json.dumps(term, ensure_ascii=False)
    return scope.locator(f"dt:text-is({label}) + dd")


def demand_detail(page: Page, name: str, offered: int, delivered: int) -> None:
    details = page.get_by_role("complementary", name="Case details").locator("section")
    demand = details.filter(has=page.get_by_role("heading", name=name, exact=True))
    amounts = {"Offered": offered, "Delivered": delivered, "Excused": 0}
    for label, amount in amounts.items():
        expect(fact(demand, label)).to_have_text(f"{amount} Gb/s", timeout=JOB_WAIT)


def selected_option(select_box: Locator, name: str | re.Pattern[str]) -> None:
    expect(select_box.locator("option:checked")).to_have_text(name, timeout=JOB_WAIT)


def glyph(page: Page, layer: str, *identity: str) -> Locator:
    value = json.dumps(json.dumps(identity, separators=(",", ":")))
    return page.locator(f'figure[data-layer="{layer}"] [data-object-id={value}]')


def shared_cases(page: Page) -> None:
    variant = page.get_by_role("combobox", name="Run variant", exact=True)
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    evidence = explorer.get_by_role("complementary", name="Questions and cases")
    question = evidence.get_by_role("combobox", name="Question", exact=True)
    cases = evidence.get_by_role("group", name="Case", exact=True)
    cause = explorer.locator(".case-cause-row")
    details = explorer.get_by_role("complementary", name="Case details")
    objects = details.get_by_role("combobox", name="Topology objects", exact=True)

    for name, (delivered, down) in VARIANTS.items():
        if name != "shared":
            variant.select_option(label=name)
        selected_option(variant, name)
        selected_option(question, "duct-cut")
        cut = cases.get_by_role("radio", name="Case 1 · duct", exact=True)
        expect(cut).to_be_checked(timeout=JOB_WAIT)
        demand_detail(page, "sync", 80, delivered)
        expect(cause.get_by_text(re.compile(r"\bduct-down\b"))).to_be_visible()
        buttons = cause.get_by_role("button")
        expect(buttons).to_have_count(1 + len(down))
        assert set(buttons.all_text_contents()) == {"duct", *down}

        if name == "shared":
            objects.select_option(label="duct")
            duct = glyph(page, "physical", "physical", "duct")
            expect(duct).to_have_attribute("data-selected", "")
            for link, end in (("a", "PoP1"), ("b", "PoP2")):
                wire = glyph(page, "logical", "wire", link, "DC1", end)
                expect(wire).to_have_attribute("data-related", "")
            using_duct = details.locator("section").filter(
                has=page.get_by_role(
                    "heading", name="Links using this route", exact=True
                )
            )
            using_duct.get_by_role("button", name="b", exact=True).click()
            wire = glyph(page, "logical", "wire", "b", "DC1", "PoP2")
            expect(wire).to_have_attribute("data-selected", "")
            expect(duct).to_have_attribute("data-related", "")

    objects.select_option(label="b")
    direction = details.locator("div.wire-direction").filter(
        has=page.get_by_role("heading", name="DC1 → PoP2", exact=True)
    )
    expect(fact(direction, "Load · domain / wan")).to_have_text("80 Gb/s")
    expect(fact(direction, "Capacity")).to_have_text("100 Gb/s")
    expect(glyph(page, "physical", "physical", "bypass")).to_have_attribute(
        "data-related", ""
    )

    healthy = cases.get_by_role("radio", name="Case 0 · No failure", exact=True)
    healthy.press("Space")
    expect(healthy).to_be_checked()
    demand_detail(page, "sync", 80, 80)
    expect(cause).to_have_count(0)
    question.select_option(label="single-link")

    page.set_viewport_size({"width": 360, "height": 800})
    case = evidence.get_by_role("combobox", name="Case", exact=True)
    expect(case).to_be_visible()
    case.select_option(label="Case 1 · a")
    selected_option(case, "Case 1 · a")
    demand_detail(page, "sync", 80, 80)
    expect(cause.get_by_role("button", name="a", exact=True).first).to_be_visible()
    expect(cause.get_by_text(re.compile(r"\ba-down\b"))).to_be_visible()

    physical = explorer.get_by_role("group", name="Topology layer").get_by_role(
        "button", name="Physical", exact=True
    )
    for _ in range(40):
        page.keyboard.press("Tab")
        if physical.evaluate("(button) => button === document.activeElement"):
            break
    expect(physical).to_be_focused()
    page.keyboard.press("Enter")
    expect(physical).to_have_attribute("aria-pressed", "true")
    diagram = page.get_by_role("img", name=re.compile(r"^Physical topology"))
    expect(diagram).to_be_visible()
    page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})


def project_files(page: Page) -> Locator:
    return view(page, "Project").get_by_role("complementary", name="Files", exact=True)


def open_disclosure(scope: Locator, name: str) -> Locator:
    label = json.dumps(name, ensure_ascii=False)
    disclosure = scope.locator(f"details:has(> summary:text-is({label}))")
    summary = disclosure.locator(":scope > summary")
    expect(summary).to_be_visible()
    if disclosure.get_attribute("open") is None:
        summary.click()
    return disclosure


def directory_input(scope: Locator, name: str, root: Path) -> Path:
    path = scope.get_by_role("textbox", name=name, exact=True)
    expect(path).to_have_value(re.compile(rf"^{re.escape(str(root))}/"))
    directory = Path(path.input_value()).resolve(strict=True)
    assert directory.is_relative_to(root) and directory.is_dir()
    return directory


def project_directory(files: Locator, root: Path) -> Path:
    location = open_disclosure(files, "Project location")
    return directory_input(location, "Project path", root)


def records_at(paths: list[Path], names: set[str]) -> dict[str, Run]:
    records: dict[str, Run] = {}
    for path in paths:
        record = read_run(path)
        row = record.row
        assert row is not None and row in names and row not in records, (
            f"Unexpected row in {path.name}"
        )
        records[row] = record
    assert records.keys() == names, f"Expected rows {names}, got {records.keys()}"
    assert all(record.status == "completed" for record in records.values())
    return records


def check_shared_records(records: dict[str, Run]) -> None:
    for name, (delivered, down) in VARIANTS.items():
        run = records[name]
        healthy, cut = run["duct-cut"].cases
        assert not healthy.causes
        assert healthy.delivered["sync"] == Quantity(Fraction(80), "Gb/s")
        assert cut.causes == (
            {"failure": "duct-down", "effect": "down", "element": {"physical": "duct"}},
        )
        assert tuple(link["link"] for link in cut.down["links"]) == down
        assert cut.offered["sync"] == Quantity(Fraction(80), "Gb/s")
        assert cut.delivered["sync"] == Quantity(Fraction(delivered), "Gb/s")
        assert cut.excused["sync"] == Quantity(Fraction(0), "Gb/s")
        assert run["duct-cut"].verdict == ("held" if delivered else "violated")
        _, single = run["single-link"].cases
        assert single.causes[0]["failure"] == "a-down"
        assert single.delivered["sync"] == Quantity(Fraction(80), "Gb/s")
    _, bypass = records["rerouted"]["duct-cut"].cases
    loads = bypass.loads[("domain", "wan")]
    assert loads[("b", "DC1", None)] == Quantity(Fraction(80), "Gb/s")


def timed_outage(page: Page, root: Path) -> None:
    files = project_files(page)
    files.get_by_role("combobox", name="Examples", exact=True).select_option(
        label="Timed outage"
    )
    files.get_by_role("button", name="Open example", exact=True).click()
    timeline = page.get_by_role("region", name="Timeline", exact=True)
    intervals = timeline.get_by_role("region", name="Delivery intervals", exact=True)
    expect(intervals).to_be_visible(timeout=JOB_WAIT)
    selected_option(
        timeline.get_by_role("combobox", name="Question", exact=True), "timed"
    )
    expect(fact(timeline, "Covered")).to_have_text("[0, 4) s")
    loss = re.compile(r"^4 Gb/s\s*[×·]\s*s$")
    expect(fact(timeline, "Covered loss")).to_have_text(loss)
    expect(fact(timeline, "Certified stable from")).to_have_text("3 s")
    for start, end, rate in INTERVALS:
        row = intervals.get_by_role("row").filter(
            has=page.get_by_role("rowheader", name=f"[{start}, {end}) s", exact=True)
        )
        expect(row.get_by_role("cell").nth(1)).to_have_text(f"{rate} Gb/s")
    captures = timeline.get_by_role("region", name="Forwarding captures", exact=True)
    for instant in CAPTURES:
        row = captures.get_by_role("row").filter(
            has=page.get_by_role("rowheader", name=f"{instant} s", exact=True)
        )
        expect(row.get_by_role("cell", name="recorded", exact=True)).to_be_visible()

    project = project_directory(project_files(page), root)
    records = records_at(list(project.glob("*/*.run.json")), {"timed"})
    (study,) = records["timed"]["timed"].time_studies
    (observed,) = study.runs
    assert observed.covered == (Quantity(Fraction(0), "s"), Quantity(Fraction(4), "s"))
    assert observed.lost == Quantity(Fraction(4), ("Gb/s", "s"))
    assert observed.convergence == Quantity(Fraction(3), "s")
    assert observed.delivery is not None and observed.tables_at is not None
    assert (
        tuple(
            (row.interval[0].amount, row.interval[1].amount, row.delivered.amount)
            for row in observed.delivery
        )
        == INTERVALS
    )
    assert [(row.instant.amount, row.status) for row in observed.tables_at] == [
        (instant, "recorded") for instant in CAPTURES
    ]


def compare_reopened(
    page: Page, project: Path, plan_path: Path, paths: list[Path], receipt: str
) -> None:
    files = project_files(page)
    files.get_by_role("button", name=plan_path.parent.name, exact=True).click()
    files.get_by_role("button", name=plan_path.name, exact=True).click()
    opened = page.get_by_role("region", name="Project", exact=True).get_by_role(
        "heading", name="Study plan", exact=True
    )
    expect(opened).to_be_visible()
    panel = view(page, "Compare")
    setup = open_disclosure(panel, "Comparison setup")
    setup.get_by_role("combobox", name="Study plan", exact=True).select_option(
        label=plan_path.relative_to(project).as_posix()
    )
    sources = [project / f"{name}.yaml" for name in VARIANTS]
    for group, selected in (("Run records", paths), ("Original inputs", sources)):
        fields = setup.get_by_role("group", name=group, exact=True)
        for path in selected:
            label = path.relative_to(project).as_posix()
            fields.get_by_role("checkbox", name=label, exact=True).check()
    submit = panel.get_by_role("button", name="Compare selected files", exact=True)
    result = panel.get_by_role("region", name="Comparison result", exact=True)
    refused = result.get_by_role("alert")
    study = result.get_by_role("heading", name="Study comparison", exact=True)
    digest = setup.get_by_role("textbox", name="Independent plan SHA-256", exact=True)

    expect(digest).to_have_value("")
    submit.click()
    expect(refused).to_contain_text(re.compile(r"trust|digest|SHA-?256", re.I))
    expect(study).to_have_count(0)
    digest.fill(receipt)
    submit.click()
    expect(study).to_be_visible(timeout=JOB_WAIT)
    expect(fact(result, "Axis")).to_have_text("design")
    expect(fact(result, "Baseline")).to_have_text(re.compile(r"^shared\b"))
    delivery_rate = re.compile(r"(?:^|\s)80 Gb/s(?:\s|$)")
    for name, area in (("upgraded", 0), ("rerouted", 1)):
        pair = result.locator("section").filter(
            has=page.get_by_role("heading", name=f"shared → {name}", exact=True)
        )
        expect(pair.get_by_role("heading")).to_be_visible()
        delivered = pair.get_by_role("row").filter(
            has=page.get_by_role("rowheader", name="Healthy delivered", exact=True)
        )
        expect(delivered.get_by_role("cell")).to_have_text(
            [delivery_rate, delivery_rate], use_inner_text=True
        )
        expect(fact(pair, "Area")).to_have_text(["0", str(area)])
    claim = result.get_by_role("article").filter(
        has=page.get_by_role("heading", name="gain", exact=True)
    )
    expect(claim.get_by_text("not established", exact=True)).to_be_visible()
    expect(fact(claim, "Planned pairs")).to_have_text("1")
    expect(claim.get_by_text("Usable pairs", exact=True)).to_have_count(0)

    open_disclosure(panel, "Comparison setup")
    expect(digest).to_have_value(receipt)
    source = sources[0]
    content = source.read_bytes()
    try:
        source.write_bytes(content + b"\n# Original input identity changed.\n")
        submit.click()
        expect(refused).to_contain_text(re.compile(r"chang|match|differ", re.I))
        expect(study).to_have_count(0)
        expect(claim).to_have_count(0)
    finally:
        source.write_bytes(content)
    submit.click()
    expect(study).to_be_visible(timeout=JOB_WAIT)

    comparison = compare(
        read_plan(plan_path, inputs=sources, expected_sha256=receipt),
        records_at(paths, set(VARIANTS)),
    )
    assert comparison["pairs"] == (("shared", "upgraded"), ("shared", "rerouted"))
    for name, area in (("shared", 0), ("upgraded", 0), ("rerouted", 1)):
        row = comparison["rows"][name]
        assert row["delivered"]["value"] == {"amount": 80, "rate_unit": "Gb/s"}
        assert row["bac"]["value"]["area"] == area
    assert comparison["claims"]["gain"]["status"] == "not established"
    assert comparison["claims"]["gain"]["n"] == 1


def edit_run_reopen(page: Page, project: Path) -> Path:
    panel = view(page, "Project")
    files = panel.get_by_role("complementary", name="Files", exact=True)
    expect(panel.get_by_role("region", name="Run results", exact=True)).to_have_count(0)
    files.get_by_role("button", name="New model", exact=True).click()
    source = project / "trial.yaml"
    prefix = str(project) + os.sep
    name = panel.get_by_role("textbox", name="File name", exact=True)
    name.fill(source.name)
    location = open_disclosure(panel, "Save location")
    expect(location.get_by_text(str(source), exact=True)).to_be_visible()
    location.locator(":scope > summary").press("Enter")
    editor = panel.get_by_role("textbox", name="Source text", exact=True)
    save = panel.get_by_role("button", name="Save", exact=True)
    preview = panel.get_by_role("button", name="Preview", exact=True)
    starts: list[Request] = []

    def observe_start(request: Request) -> None:
        if request.method == "POST" and urlsplit(request.url).path == "/api/v1/jobs":
            starts.append(request)

    page.on("request", observe_start)
    line = len(MODEL.splitlines()) + 1
    editor.fill(MODEL + "invalid: [}\n")
    with page.expect_response(
        lambda response: inspection_reply(response, "save", name=source.name)
    ) as refused:
        save.click()
    assert refused.value.status == 400
    assert refused.value.request.post_data_json["new_model_prefix"] == prefix
    alert = panel.get_by_role("alert").filter(has_text="Save failed")
    alert.get_by_role("button", name=f"Line {line}, column 11", exact=True).press(
        "Enter"
    )
    expect(editor).to_be_focused()
    assert not source.exists()
    name.fill("renamed.yaml")
    expect(alert).to_have_count(0)
    name.fill(source.name)
    editor.fill(MODEL)

    attempts: list[dict] = []

    def simulate_destination_failure(route: Route) -> None:
        attempts.append(route.request.post_data_json)
        if len(attempts) == 2:
            route.fulfill(
                json={
                    "id": "unrelated",
                    "revision": "unrelated",
                    "name": source.name,
                    "source": str(project / "other" / source.name),
                    "kind": "model",
                    "text": MODEL,
                }
            )
        else:
            route.fulfill(
                status=409,
                json={
                    "error": {
                        "code": "conflict",
                        "message": "The destination folder changed. Return to the intended folder and try again.",
                    }
                },
            )

    validation = panel.get_by_role("status", name="Source validation", exact=True)
    version = validation.get_attribute("data-draft-version") or ""
    page.route("**/api/v1/save", simulate_destination_failure)
    for message in (
        "The destination folder changed. Return to the intended folder and try again.",
        "The save response does not match the requested destination.",
    ):
        save.press("Enter")
        expect(panel.get_by_role("alert").filter(has_text=message)).to_be_visible()
        expect(editor).to_be_editable()
        expect(name).to_have_value(source.name)
        expect(validation).to_have_attribute("data-draft-version", version)
        expect(validation).to_have_attribute("data-source-id", "")
        assert not source.exists()
    page.unroute("**/api/v1/save", simulate_destination_failure)
    assert (
        attempts
        == [{"name": source.name, "text": MODEL, "new_model_prefix": prefix}] * 2
    )
    save.click()
    expect(files.get_by_role("button", name=source.name, exact=True)).to_be_visible()
    expect(panel.get_by_role("button", name="Split", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )

    editor.fill(MODEL + "invalid: [}\n")
    preview.click()
    alert = panel.get_by_role("alert").filter(has_text="Preview failed")
    alert.get_by_role("button", name=f"Line {line}, column 11", exact=True).click()
    expect(editor).to_be_focused()
    assert source.read_text(encoding="utf-8") == MODEL

    edited = MODEL.replace("rate: 3", "rate: 7")
    editor.fill(edited)
    preview.click()
    checked_preview = panel.locator(".project-preview")
    expect(
        checked_preview.get_by_role("heading", name="Preview", exact=True)
    ).to_be_visible()
    expect(checked_preview.get_by_text("delivery", exact=True)).to_be_visible()
    with page.expect_response(
        lambda response: urlsplit(response.url).path == "/api/v1/save"
        and response.request.method == "POST"
    ) as saved:
        save.click()
    assert saved.value.ok, "Updated source could not be saved"
    assert "new_model_prefix" not in saved.value.request.post_data_json
    files.get_by_role("checkbox", name=f"Run {source.name}", exact=True).check()
    panel.get_by_role("textbox", name="Row name", exact=True).fill("trial")
    panel.get_by_role("button", name="Run batch", exact=True).click()
    progress = panel.get_by_role("region", name="Batch progress", exact=True)
    status = progress.get_by_role("status")
    expect(status.locator(":scope > .project-status-mark")).to_have_text(
        "completed", timeout=JOB_WAIT
    )
    expect(status.locator(":scope > .project-job-count")).to_have_text(
        "1 of 1 published"
    )
    batch = open_disclosure(progress, "Batch details")
    expect(batch.get_by_role("listitem").filter(has_text="trial")).to_contain_text(
        "published"
    )

    output = directory_input(batch, "Results folder", project)
    (publication,) = output.glob("*.run.json")
    page.reload(wait_until="domcontentloaded")
    files = project_files(page)
    files.get_by_role("button", name=publication.parent.name, exact=True).click()
    files.get_by_role("button", name=publication.name, exact=True).click()
    results = panel.get_by_role("region", name="Run results", exact=True)
    trial = results.get_by_role("row").filter(
        has=page.get_by_role("button", name="trial", exact=True)
    )
    checked = panel.locator(".project-inspection")
    evidence = open_disclosure(checked, "Evidence")
    trial.get_by_role("button", name="delivery", exact=True).click()
    selected_option(
        checked.get_by_role("combobox", name="Case", exact=True),
        re.compile(r"^Case 0\b"),
    )
    expect(evidence).to_have_attribute("open", "")
    expect(
        checked.get_by_role("status", name="Run provenance", exact=True)
    ).to_be_visible()
    checked.get_by_role("button", name="Open case", exact=True).click()
    demand_detail(page, "trial", 7, 7)

    record = read_run(publication)
    (healthy,) = record["delivery"].cases
    assert record.row == "trial" and record.status == "completed" and not healthy.causes
    seven = Quantity(Fraction(7), "Gb/s")
    assert healthy.offered["trial"] == healthy.delivered["trial"] == seven
    assert source.read_text(encoding="utf-8") == edited
    sha256 = "sha256:" + hashlib.sha256(edited.encode("utf-8")).hexdigest()
    assert record.input_files == (
        {"kind": "model", "path": str(source), "sha256": sha256},
    ), "The published row must identify the edited source"
    assert len(starts) == 1, "Only the explicit Run batch may start a job"
    page.remove_listener("request", observe_start)
    return publication


def workbench_boundaries(page: Page, duct: Path, publication: Path) -> None:
    panel = view(page, "Project")
    files = panel.get_by_role("complementary", name="Files", exact=True)
    validation = panel.get_by_role("status", name="Source validation", exact=True)
    editor = panel.get_by_role("textbox", name="Source text", exact=True)
    graph = panel.get_by_role("region", name="Source preview", exact=True)
    selected = graph.get_by_role("region", name="Selected topology object", exact=True)
    search = graph.get_by_role("searchbox", name="Find topology objects", exact=True)
    picker = graph.get_by_role("combobox", name="Topology object", exact=True)
    original = duct.read_text(encoding="utf-8")
    rerouted = original.replace("via: $south-via", "via: bypass")
    requests: list[dict] = []
    held: list[Route] = []
    hold_texts: set[str] = set()

    def button(name: str) -> Locator:
        return panel.get_by_role("button", name=name, exact=True)

    def watch_preview(route: Route) -> None:
        body = route.request.post_data_json
        requests.append(body)
        if body["text"] in hold_texts:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/v1/preview", watch_preview)
    button(duct.name).press("Enter")
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    expect(validation).to_have_attribute("data-source-id", requests[0]["id"])
    search.fill("PoP2")
    picker.select_option(label="Link b · DC1 ↔ PoP2")
    wire = glyph(page, "logical", "wire", "b", "DC1", "PoP2")
    expect(wire).to_have_attribute("data-selected", "")
    expect(wire.locator(".topology-wire").first).to_have_css("stroke-width", "4px")
    expect(selected).to_have_attribute(
        "data-object-ref", '{"kind":"wire","id":["b","DC1","PoP2"]}'
    )

    invalid = rerouted + "invalid: [}\n"
    with page.expect_response(
        lambda response: inspection_reply(response, "preview", text=invalid)
    ) as refusal:
        editor.fill(invalid)
    assert refusal.value.status == 400
    expect(validation).to_have_attribute("data-preview-state", "refused")
    expect(graph.locator("[data-count]:visible")).to_have_count(0)
    button("Line 35, column 11").press("Enter")
    expect(editor).to_be_focused()
    editor.fill(original)
    expect(validation).to_have_attribute("data-preview-state", "accepted")

    search_version = validation.get_attribute("data-draft-version") or ""
    button("Fold all").press("Enter")
    find = panel.get_by_role("textbox", name="Find", exact=True)
    button("Find in text").press("Enter")
    expect(find).to_be_focused()
    page.keyboard.type("$south-via")
    expect(find).to_have_value("$south-via")
    expect(validation).to_have_attribute("data-draft-version", search_version)
    find.press("Enter")
    expect(panel.locator(".model-editor-find output").first).to_have_text("1 of 1")
    expect(editor).to_contain_text("$south-via")
    expect(search).to_have_value("PoP2")
    selected_option(picker, "Link b · DC1 ↔ PoP2")
    button("Close search").press("Enter")
    expect(find).to_have_count(0)
    expect(editor).to_be_focused()
    page.keyboard.press("ControlOrMeta+f")
    expect(find).to_be_focused()
    find.fill("$south-via")
    find.press("Enter")
    expect(panel.locator(".model-editor-find output").first).to_have_text("1 of 1")
    button("Close search").press("Enter")
    expect(find).to_have_count(0)
    expect(editor).to_be_focused()
    expect(validation).to_have_attribute("data-draft-version", search_version)
    selected.get_by_role("button", name="Go to via", exact=True).press("Enter")
    expect(editor).to_be_focused()
    before = len(requests)
    with page.expect_response(
        lambda response: inspection_reply(response, "preview", text=rerouted)
    ):
        page.keyboard.insert_text("bypass")
        button("Network").press("Enter")
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    expect(selected.locator("[data-route-change]")).to_contain_text(
        "south-route → bypass"
    )
    expect(graph.locator('[data-count="wires"]')).to_have_attribute("data-value", "4")
    expect(graph.locator('[data-count="wires"]')).to_have_attribute("data-delta", "0")
    assert len(requests) == before + 1
    button("Physical").press("Enter")
    expect(glyph(page, "physical", "physical", "bypass")).to_have_attribute(
        "data-related", ""
    )
    expect(button("Unplaced node DC2")).to_be_visible()
    button("Logical").press("Enter")

    page.set_viewport_size({"width": 320, "height": 760})
    expect(panel.locator(".project-files-disclosure")).not_to_have_attribute("open", "")
    page.evaluate("window.scrollTo(0, 0)")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    canvas = graph.get_by_role("img", name=re.compile(r"^Logical topology\."))
    assert canvas.evaluate("(svg) => svg.getBoundingClientRect().top") < 600
    selected.get_by_role("button", name="Go to via", exact=True).focus()
    page.keyboard.press("Tab")
    expect(button("Logical")).to_be_focused()
    button("Split").press("Enter")
    if button("Show source").is_visible():
        button("Show source").press("Enter")
    expect(editor).to_be_visible()
    page.set_viewport_size({"width": 1280, "height": 820})
    expect(editor).to_be_visible()
    expect(selected).to_have_attribute(
        "data-object-ref", '{"kind":"wire","id":["b","DC1","PoP2"]}'
    )

    # Repeat the same buffer before the old response arrives.
    hold_texts.add(rerouted)
    with page.expect_request("**/api/v1/preview"):
        button("Preview").press("Enter")
    expect(validation).to_have_attribute("data-preview-state", "checking")
    previous_request = validation.get_attribute("data-preview-request")
    draft_version = validation.get_attribute("data-draft-version")
    button("Preview").press("Enter")
    expect(validation).to_have_attribute("data-preview-state", "pending")
    expect(validation).to_have_attribute("data-draft-version", draft_version or "")
    assert validation.get_attribute("data-preview-request") != previous_request
    expect(graph.locator("[data-count]:visible")).to_have_count(0)
    with page.expect_request("**/api/v1/preview"):
        held.pop(0).continue_()
    expect(validation).to_have_attribute("data-preview-state", "checking")
    expect(graph.locator("[data-count]:visible")).to_have_count(0)
    hold_texts.clear()
    held.pop(0).continue_()
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    assert requests[-1] == requests[-2]

    # Move the same bytes from Libraries to Table inputs while a check is in flight.
    library = open_disclosure(panel, "Libraries").get_by_role(
        "checkbox", name="library.yaml", exact=True
    )
    results = open_disclosure(panel, "Table inputs").get_by_role(
        "checkbox", name="library.yaml", exact=True
    )
    with page.expect_response(
        lambda response: inspection_reply(response, "preview", text=rerouted)
    ) as accepted:
        library.check()
    assert accepted.value.ok
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    grant = requests[-1]["libraries"]
    assert len(grant) == 1 and requests[-1]["results"] == []
    hold_texts.add(rerouted)
    with page.expect_request("**/api/v1/preview"):
        button("Preview").press("Enter")
    library.uncheck()
    results.check()
    expect(validation).to_have_attribute("data-preview-state", "pending")
    expect(graph.locator("[data-count]:visible")).to_have_count(0)
    hold_texts.clear()
    held.pop(0).continue_()
    expect(validation).to_have_attribute("data-preview-state", "refused")
    assert requests[-1]["libraries"] == [] and requests[-1]["results"] == grant

    # A refused response from the previous source cannot appear in the opened file.
    trial_text = MODEL.replace("rate: 3", "rate: 7")
    hold_texts.update((rerouted, trial_text))
    with page.expect_request("**/api/v1/preview"):
        button("Preview").press("Enter")
    old_id = validation.get_attribute("data-source-id")
    page.once("dialog", lambda dialog: dialog.accept())
    button("trial.yaml").press("Enter")
    expect(validation).not_to_have_attribute("data-source-id", old_id or "")
    with page.expect_request("**/api/v1/preview"):
        held.pop(0).continue_()
    expect(panel.get_by_role("alert").filter(has_text="Preview failed")).to_have_count(
        0
    )
    expect(validation).to_have_attribute("data-preview-state", "checking")
    hold_texts.clear()
    held.pop(0).continue_()
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    expect(panel.get_by_role("alert").filter(has_text="Preview failed")).to_have_count(
        0
    )
    assert requests[-1]["text"] == trial_text
    assert duct.read_text(encoding="utf-8") == original

    revised = MODEL.replace("rate: 3", "rate: 5")
    editor.fill(revised)
    with page.expect_response(
        lambda response: inspection_reply(response, "save", text=revised)
    ) as save:
        button("Save").press("Enter")
    assert save.value.ok
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    files.get_by_role("checkbox", name="Run trial.yaml", exact=True).check()

    def refuse_run(route: Route) -> None:
        route.fulfill(
            status=409,
            json={
                "error": {
                    "code": "conflict",
                    "message": "The selected source changed.",
                    "issues": [],
                }
            },
        )

    page.route("**/api/v1/jobs", refuse_run)
    button("Run batch").press("Enter")
    expect(
        panel.get_by_role("alert").filter(has_text="The selected source changed.")
    ).to_be_visible()
    assert list(duct.parent.glob("*/*.run.json")) == [publication]
    button(publication.parent.name).press("Enter")
    button(publication.name).press("Enter")
    checked = panel.locator(".project-inspection")
    button_in_record = checked.get_by_role("button", name="Open case", exact=True)
    button_in_record.press("Enter")
    run = page.get_by_role("status", name="Run provenance", exact=True)
    expect(run).to_have_attribute("data-relationship", "different")
    expect(run).to_have_attribute(
        "data-content-sha256", read_run(publication).content_sha256
    )
    demand_detail(page, "trial", 7, 7)

    view(page, "Project")
    button("Parent folder").press("Enter")
    button("trial.yaml").press("Enter")
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    hold_texts.add(revised)
    with page.expect_request("**/api/v1/preview"):
        button("Preview").press("Enter")
    abandoned = revised + "# Pending workbench preview\n"
    page.clock.install()
    editor.fill(abandoned)
    expect(validation).to_have_attribute("data-preview-state", "pending")
    page.clock.fast_forward(500)
    page.once("dialog", lambda dialog: dialog.accept())
    view(page, "Case explorer")
    hold_texts.clear()
    held.pop(0).continue_()
    demand_detail(page, "trial", 7, 7)
    assert all(request["text"] != abandoned for request in requests)


def workbench_record_transitions(page: Page, model: Path, publication: Path) -> None:
    panel = view(page, "Project")
    files = panel.get_by_role("complementary", name="Files", exact=True)
    source = panel.get_by_role("region", name="Source workbench", exact=True)
    editor = source.get_by_role("textbox", name="Source text", exact=True)
    validation = source.get_by_role("status", name="Source validation", exact=True)
    provenance = panel.locator(".project-inspection").get_by_role(
        "status", name="Run provenance", exact=True
    )
    digest = read_run(publication).content_sha256
    original = model.read_text(encoding="utf-8")

    def button(scope: Locator, name: str) -> Locator:
        return scope.get_by_role("button", name=name, exact=True)

    def library(scope: Locator) -> Locator:
        return open_disclosure(scope, "Libraries").get_by_role(
            "checkbox", name="library.yaml", exact=True
        )

    def artifact() -> Locator:
        menu = page.get_by_role("banner").locator(".project-menu")
        if menu.get_attribute("open") is None:
            menu.locator(":scope > summary").press("Enter")
        return button(menu, publication.name)

    def check_preview() -> None:
        expect(validation).to_have_attribute("data-preview-state", "accepted")

    button(files, publication.name).press("Enter")
    expect(provenance).to_have_attribute("data-content-sha256", digest)
    button(files, model.name).press("Enter")
    check_preview()
    files.get_by_role("checkbox", name=f"Run {model.name}", exact=True).check()
    files.get_by_role("checkbox", name="Run shared.yaml", exact=True).check()
    local = library(source)
    batch = library(panel.get_by_role("group", name=model.name, exact=True))
    sibling = library(panel.get_by_role("group", name="shared.yaml", exact=True))
    sibling.check()
    expect(local).to_be_enabled()
    expect(sibling).to_be_checked()
    for changed, other, selected in (
        (local, batch, True),
        (batch, local, False),
        (batch, local, True),
        (local, batch, False),
    ):
        with page.expect_response("**/api/v1/preview") as preview:
            changed.press("Space")
        assert preview.value.ok
        assert bool(preview.value.request.post_data_json["libraries"]) is selected
        expect(changed).to_be_checked(checked=selected)
        expect(other).to_be_checked(checked=selected)
        expect(changed).to_be_focused()
        expect(sibling).to_be_checked()

    commented = original + "# Same model document\n"
    editor.fill(commented)
    check_preview()
    with page.expect_response(
        lambda response: inspection_reply(response, "save", text=commented)
    ) as saved:
        button(panel, "Save").press("Enter")
    assert saved.value.ok and saved.value.request.post_data_json["libraries"] == []
    check_preview()
    expect(provenance).to_have_attribute("data-document", "match")
    expect(provenance).to_have_attribute("data-inputs", "different")
    expect(provenance).to_contain_text("Different source or inputs")

    def refuse_job(route: Route) -> None:
        route.fulfill(
            status=409,
            json={
                "error": {"code": "conflict", "message": "Run refused for this source."}
            },
        )

    page.route("**/api/v1/jobs", refuse_job)
    with page.expect_response("**/api/v1/jobs") as refused:
        button(panel, "Run batch").press("Enter")
    sent = {
        row["name"]: row["libraries"]
        for row in refused.value.request.post_data_json["rows"]
    }
    assert (
        refused.value.status == 409
        and sent[model.name] == []
        and len(sent["shared.yaml"]) == 1
    )
    expect(
        panel.get_by_role("alert").filter(has_text="Run refused for this source.")
    ).to_be_visible()
    expect(provenance).to_have_attribute("data-content-sha256", digest)
    expect(provenance).to_have_attribute("data-document", "match")

    dirty = commented.replace("rate: 7", "rate: 6")
    editor.fill(dirty)
    check_preview()
    expect(provenance).to_have_attribute("data-document", "different")
    version = validation.get_attribute("data-draft-version") or ""
    page.once("dialog", lambda dialog: dialog.dismiss())
    artifact().press("Enter")
    expect(editor).to_be_editable()
    expect(validation).to_have_attribute("data-draft-version", version)

    held: list[Route] = []

    def hold_open(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/open", hold_open)
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_request("**/api/v1/open"):
        artifact().press("Enter")
    expect(editor).not_to_be_editable()
    held.pop().fulfill(
        status=409,
        json={"error": {"code": "conflict", "message": "The artifact could not open."}},
    )
    expect(
        page.get_by_role("banner").get_by_text(
            "The artifact could not open.", exact=True
        )
    ).to_be_visible()
    expect(editor).to_be_editable()
    expect(validation).to_have_attribute("data-draft-version", version)
    expect(editor).to_contain_text("rate: 6")
    page.unroute("**/api/v1/open", hold_open)

    page.once("dialog", lambda dialog: dialog.accept())
    button(files, publication.name).press("Enter")
    expect(editor).to_have_count(0)
    expect(provenance).to_have_attribute("data-document", "unknown")
    expect(provenance).to_have_attribute("data-content-sha256", digest)

    button(files, model.name).press("Enter")
    check_preview()
    editor.fill(dirty)
    check_preview()
    page.once("dialog", lambda dialog: dialog.accept())
    artifact().press("Enter")
    record = page.get_by_role("status", name="Run provenance", exact=True)
    expect(record).to_have_attribute("data-document", "unknown")
    expect(record).to_have_attribute("data-content-sha256", digest)
    demand_detail(page, "trial", 7, 7)
    assert model.read_text(encoding="utf-8") == commented


def keyboard_line_edits(browser: Browser, entrypoint: Path, root: Path) -> None:
    project = root / "keyboard-lines"
    project.mkdir()
    model = "network: {nodes: {A: {}}}"
    cases = (
        (
            "mixed.yaml",
            f"# top\r# mid\n{model}\n",
            "Enter",
            (f"# top\r\r# mid\n{model}\n", f"# top\r\r\n# mid\n{model}\n"),
        ),
        (
            "crlf.yaml",
            f"# one\r\n# two\r\n# three\r\n{model}\r\n",
            "Alt+ArrowUp",
            (f"# two\r\n# one\r\n# three\r\n{model}\r\n",),
        ),
    )
    for name, original, _, _ in cases:
        (project / name).write_bytes(original.encode())
    block = project / "block.yaml"
    original_block = f"vars:\n  note: |\n    header\r    prior\n\n    tail\n{model}"
    block.write_bytes(original_block.encode())

    with workspace(browser, entrypoint, root / "keyboard-lines-ui", project) as page:
        panel = view(page, "Project")
        status = panel.get_by_role("status", name="Source validation", exact=True)
        editor = panel.get_by_role("textbox", name="Source text", exact=True)

        def preview_after(control: Locator, key: str) -> str:
            with page.expect_response(
                lambda response: inspection_reply(response, "preview")
            ) as preview:
                control.press(key)
            assert preview.value.ok
            expect(status).to_have_attribute("data-preview-state", "accepted")
            return preview.value.request.post_data_json["text"]

        def caret_position() -> list[int] | None:
            return editor.evaluate("""host => {
                const selection = host.ownerDocument.getSelection();
                const {anchorNode, anchorOffset} = selection;
                if (!selection.isCollapsed || !host.contains(anchorNode)) return null;
                const line = (anchorNode.nodeType === Node.TEXT_NODE
                    ? anchorNode.parentElement : anchorNode).closest(".cm-line");
                if (!line) return null;
                const range = host.ownerDocument.createRange();
                range.setStart(line, 0);
                range.setEnd(anchorNode, anchorOffset);
                return [1 + [...host.querySelectorAll(".cm-line")].indexOf(line), range.toString().length];
            }""")

        mismatches = []
        for name, original, key, expected in cases:
            source = panel.get_by_role("button", name=name, exact=True)
            assert preview_after(source, "Enter") == original
            editor.press("ControlOrMeta+Home")
            editor.press("ArrowDown")
            assert caret_position() == [2, 0]
            edited = preview_after(editor, key)
            if edited not in expected:
                mismatches.append(
                    f"{key} in {name}: {edited!r}, expected one of {expected!r}"
                )
            elif key == "Enter":
                assert caret_position() == [3, 0]
            assert preview_after(editor, "ControlOrMeta+z") == original
            assert (project / name).read_bytes() == original.encode()
        assert not mismatches, "\n".join(mismatches)

        assert (
            preview_after(
                panel.get_by_role("button", name=block.name, exact=True), "Enter"
            )
            == original_block
        )
        editor.press("ControlOrMeta+Home")
        for _ in range(4):
            editor.press("ArrowDown")
        assert caret_position() == [5, 0]
        editor.press("Shift+ArrowDown")
        editor.press("Shift+End")
        assert (
            editor.evaluate("host => host.ownerDocument.getSelection().toString()")
            == "\n    tail"
        )
        moved = preview_after(editor, "Alt+ArrowUp")
        assert preview_after(editor, "ControlOrMeta+z") == original_block
        assert block.read_bytes() == original_block.encode()
        logical = re.sub(r"\r\n?", "\n", moved)
        assert (
            logical == f"vars:\n  note: |\n    header\n\n    tail\n    prior\n{model}"
        ), repr(moved)
        print("PASS keyboard line commands and Undo preserve line endings", flush=True)


def publish_dense_fabric(project: Path) -> Path:
    project.mkdir()
    original = package_files("netlab_ui").joinpath("examples", "fabric.yaml")
    authored = original.read_text(encoding="utf-8")
    for before, after in (
        ("count: 64", "count: 256"),
        ("count: 8", "count: 16"),
        ("leaf[64]", "leaf[256]"),
    ):
        assert authored.count(before) == 1, f"Fabric example changed at {before}"
        authored = authored.replace(before, after)
    source = project / "fabric.yaml"
    source.write_text(authored, encoding="utf-8")
    publication = project / "fabric.run.json"
    job = ModelJob("dense-fabric", source, publication, workers=1, timeout=30)
    run_jobs((job,), inputs=(source,))

    record = read_run(publication)
    assert record.status == "completed" and record.row == "dense-fabric"
    assert record.model is not None
    assert len(record.model.nodes) == 272 and len(record.model.links) == 4096
    healthy, cut = record["replication"].cases
    assert not healthy.causes
    assert cut.causes == (
        {"failure": "spine-cut", "effect": "down", "element": {"node": "spine[1]"}},
    )
    eighty = Quantity(Fraction(80), "Gb/s")
    assert cut.offered["replication"] == cut.delivered["replication"] == eighty
    return publication


def inspection_reply(response: Response, route: str, **selection: object) -> bool:
    if (
        response.request.method != "POST"
        or urlsplit(response.url).path != f"/api/v1/{route}"
    ):
        return False
    body = response.request.post_data_json
    return all(body.get(field) == value for field, value in selection.items())


def publish_paged_duct(project: Path) -> Path:
    project.mkdir()
    original = package_files("netlab_ui").joinpath("examples", "shared.yaml")
    before, separator, after = original.read_text(encoding="utf-8").partition(
        "\ndomains:\n"
    )
    assert separator, "The shared example must declare the domains after the links"
    # High-metric cross-links add load readings without carrying the demand.
    reserves = "".join(
        f"\n    reserve{i}: {{ends: [PoP1, PoP2], metric: 100, capacity: 100}}"
        for i in range(4, 33)
    )
    source = project / "shared.yaml"
    source.write_text(before + reserves + separator + after, encoding="utf-8")
    publication = project / "shared.run.json"
    job = ModelJob(
        "paged-duct",
        source,
        publication,
        names="/duct-cut",
        outputs=StaticSelection(loads=True),
        workers=1,
        timeout=30,
    )
    run_jobs((job,), inputs=(source,))
    record = read_run(publication)
    assert record.status == "completed" and record.model is not None
    assert len(record.model.links) == 33
    assert len(record["duct-cut"].cases[1].loads[("domain", "wan")]) == 66
    return publication


def paged_duct_marker(page: Page) -> None:
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    demand_detail(page, "sync", 80, 80)
    cut = explorer.get_by_role("radio", name="Case 1 · duct", exact=True)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", question="duct-cut", case_index=1)
    ) as selected:
        cut.press("Space")
    expect(cut).to_be_checked()
    case = selected.value.json()
    assert case["ref"]["offset"] == 1
    omitted = case["navigation"]["omitted"]
    assert omitted["load_directions"] > 0
    assert not any(
        omitted.get(kind, 0) for kind in ("physical", "nodes", "wires", "demands")
    )
    assert sorted(wire[0] for wire in case["topology"]["effects"]["down"]["wires"]) == [
        "a",
        "b",
    ]
    expect(explorer.locator(".case-cause-row")).to_contain_text("duct-down · down")
    expect(explorer.locator(".case-measure")).to_have_text("0 of 80 Gb/s delivered")
    duct = glyph(page, "physical", "physical", "duct")
    expect(duct).to_have_attribute("data-tone", "failed")
    cut_marker = duct.locator(".topology-cut")
    expect(cut_marker).to_have_count(1)
    expect(cut_marker).to_be_visible()


def visible_object_page(results: Locator, subject: str, page: dict) -> int:
    offset, total, size = page["offset"], page["total"], len(page["items"])
    assert 0 < size <= 64
    expect(results.get_by_role("status")).to_have_text(
        f"{subject} {offset + 1}–{offset + size} of {total}"
    )
    expect(results.get_by_role("listitem")).to_have_count(size)
    return size


def dense_record(page: Page, publication: Path, replacement: Path) -> None:
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    evidence = explorer.get_by_role(
        "complementary", name="Questions and cases", exact=True
    )
    question = evidence.get_by_role("combobox", name="Question", exact=True)
    selected_option(question, "replication")
    cases = evidence.get_by_role("group", name="Case", exact=True)
    demand_detail(page, "replication", 80, 80)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", case_index=1)
    ) as cut_reply:
        cases.get_by_role("radio", name="Case 1 · spine[1]", exact=True).press("Space")
    case = cut_reply.value.json()
    overview = case["navigation"]
    assert overview["counts"] == {
        "physical": 0,
        "nodes": 272,
        "wires": 4096,
        "demands": 1,
    }
    wires = len(case["topology"]["wires"])
    assert 0 < wires <= 128 and wires + overview["omitted"]["wires"] == 4096
    assert overview["affected_wires"] == 256
    cause = explorer.locator(".case-cause-row")
    expect(cause.get_by_role("button", name="spine[1]", exact=True)).to_be_visible()
    outage = cause.get_by_text("Links with an outage: 256", exact=True)
    expect(outage).to_be_visible()
    expect(explorer.locator(".topology-coverage")).to_contain_text(
        f"{4096 - wires} wires omitted"
    )
    demand_detail(page, "replication", 80, 80)

    spine = {"kind": "node", "id": "spine[16]"}
    browser = explorer.locator(".object-browser")
    results = explorer.locator(".object-results")
    find = browser.get_by_role("searchbox", name="Find topology objects", exact=True)
    kind = browser.get_by_role("combobox", name="Object type", exact=True)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "objects", query="spine[16]")
    ) as matches:
        find.fill("spine[16]")
        find.press("Enter")
    matching = matches.value.json()
    assert matching["offset"] == 0 and matching["total"] == 257
    visible_object_page(results, "Objects", matching)
    spine_label = "Node: spine[16]"
    assert matching["items"][0] == {"ref": spine, "label": spine_label}
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", focus=spine)
    ):
        results.get_by_role("button", name=spine_label, exact=True).press("Enter")
    details = explorer.get_by_role("complementary", name="Case details", exact=True)
    expect(details.get_by_role("heading", name="spine[16]", exact=True)).to_be_visible()

    with page.expect_response(
        lambda reply: inspection_reply(
            reply, "objects", focus=spine, kind="wire", query="", offset=0
        )
    ) as related:
        browser.get_by_role("button", name="Related objects", exact=True).press("Enter")
    expect(find).to_have_value("")
    expect(kind).to_have_value("wire")
    first = related.value.json()
    assert first["offset"] == 0 and first["total"] == 256
    size = visible_object_page(results, "Related objects", first)
    assert all(item["ref"]["kind"] == "wire" for item in first["items"])
    with page.expect_response(
        lambda reply: inspection_reply(
            reply, "objects", focus=spine, kind="wire", query="", offset=size
        )
    ) as continued:
        results.get_by_role("button", name="Next objects", exact=True).press("Enter")
    second = continued.value.json()
    assert second["offset"] == size and second["total"] == 256
    visible_object_page(results, "Related objects", second)
    assert all(item["ref"]["kind"] == "wire" for item in second["items"])
    wire = second["items"][0]
    link, left, right = wire["ref"]["id"]
    assert link == "fabric"
    assert "spine[16]" in (left, right)
    assert wire["ref"] not in [item["ref"] for item in first["items"]]
    wire_label = f"fabric ({left} ↔ {right})"
    assert wire["label"] == wire_label
    results.get_by_role("button", name=wire_label, exact=True).press("Enter")
    direction = details.locator(".wire-direction").filter(
        has=page.get_by_role("heading", name=f"{left} → {right}", exact=True)
    )
    expect(fact(direction, "Capacity")).to_have_text("100 Gb/s")
    details.get_by_role("button", name="Return to case", exact=True).press("Enter")
    expect(direction).to_have_count(0)
    expect(outage).to_be_visible()
    expect(find).to_have_value("spine[16]")
    expect(kind).to_have_value("all")
    visible_object_page(results, "Objects", matching)

    incoming = publication.with_name("replacement.part")
    shutil.copyfile(replacement, incoming)
    incoming.replace(publication)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", case_index=0)
    ) as stale:
        cases.get_by_role("radio", name="Case 0 · No failure", exact=True).press(
            "Space"
        )
    assert stale.value.status == 409
    expect(explorer.get_by_text(re.compile(r"record changed", re.I))).to_be_visible()
    expect(
        details.get_by_role("heading", name="replication", exact=True)
    ).to_have_count(0)

    files = project_files(page)
    files.get_by_role("button", name=publication.name, exact=True).click()
    checked = page.get_by_role("region", name="Project", exact=True).locator(
        ".project-inspection"
    )
    selected_option(
        checked.get_by_role("combobox", name="Question", exact=True), "delivery"
    )
    checked.get_by_role("button", name="Open case", exact=True).click()
    demand_detail(page, "trial", 7, 7)


def main() -> None:
    for key in ("DEBUG", "PWDEBUG", "NODE_DEBUG"):
        os.environ.pop(key, None)
    entrypoint = installed_entrypoint()
    expect.set_options(timeout=WAIT)
    with (
        TemporaryDirectory(prefix="netlab-ui-smoke-") as temporary,
        sync_playwright() as pw,
        closing(pw.chromium.launch()) as browser,
    ):
        root = Path(temporary).resolve()
        with workspace(browser, entrypoint, root / "demo") as page:
            with closing(page.context.new_page()) as anonymous:
                anonymous.goto(page.url, wait_until="domcontentloaded")
                gate = anonymous.get_by_role("heading", name="Launch NetLab")
                expect(gate).to_be_visible()
            shared_cases(page)
            files = project_files(page)
            project = project_directory(files, root)
            receipt = page.get_by_role(
                "region", name="Project", exact=True
            ).get_by_role("textbox", name="Plan SHA-256", exact=True)
            expect(receipt).to_have_value(re.compile(r"^[0-9a-f]{64}$"))
            original_digest = receipt.input_value()
            (plan,) = project.glob("*/plan.json")
            records = sorted(plan.parent.glob("*.run.json"))
            check_shared_records(records_at(records, set(VARIANTS)))
            print("PASS shared duct and keyboard navigation", flush=True)
            timed_outage(page, root)
        print("PASS timed outage and checked publications", flush=True)

        with workspace(
            browser,
            entrypoint,
            root / "reopened",
            project,
            refusals=("/api/v1/compare", "/api/v1/compare"),
        ) as page:
            compare_reopened(page, project, plan, records, original_digest)
        print("PASS comparison after restart with original inputs", flush=True)

        fresh = root / "fresh-project"
        fresh.mkdir()
        with workspace(
            browser,
            entrypoint,
            root / "editor",
            fresh,
            refusals=("/api/v1/save", "/api/v1/save", "/api/v1/preview"),
        ) as page:
            replacement = edit_run_reopen(page, fresh)
        print("PASS source edit, publication and reopening", flush=True)
        duct = fresh / "shared.yaml"
        duct.write_bytes(
            package_files("netlab_ui").joinpath("examples/shared.yaml").read_bytes()
        )
        (fresh / "library.yaml").write_text(
            "blueprints: {duct-wire: {capacity: 90, metric: 2}}\n", encoding="utf-8"
        )
        with workspace(
            browser,
            entrypoint,
            root / "workbench",
            fresh,
            refusals=(
                "/api/v1/preview",
                "/api/v1/preview",
                "/api/v1/preview",
                "/api/v1/jobs",
            ),
        ) as page:
            workbench_boundaries(page, duct, replacement)
        print(
            "PASS workbench modes, exact selection, late replies, input roles and refused run",
            flush=True,
        )
        earlier = fresh / "earlier.run.json"
        shutil.copyfile(replacement, earlier)
        trial = fresh / "trial.yaml"
        trial.write_text(MODEL.replace("rate: 3", "rate: 7"), encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / "transitions",
            fresh,
            refusals=("/api/v1/jobs", "/api/v1/open"),
        ) as page:
            workbench_record_transitions(page, trial, earlier)
        print(
            "PASS both record entry points, synchronized inputs and comment-only provenance",
            flush=True,
        )

        keyboard_line_edits(browser, entrypoint, root)

        publication = publish_dense_fabric(root / "dense-project")
        with workspace(
            browser, entrypoint, root / "dense", publication, refusals=("/api/v1/case",)
        ) as page:
            dense_record(page, publication, replacement)
        print(
            "PASS dense saved record, bounded search, paging and replacement",
            flush=True,
        )

        paged_duct = publish_paged_duct(root / "paged-duct-project")
        with workspace(browser, entrypoint, root / "paged-duct", paged_duct) as page:
            paged_duct_marker(page)
        print("PASS compact duct cut with paged load facts", flush=True)
    print("PASS installed NetLab UI browser smoke", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(clean_error(error)) from None
