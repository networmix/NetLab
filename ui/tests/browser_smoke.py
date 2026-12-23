"""Smoke-test the installed UI and SDK from outside the checkout.

Run with python -IB after installing the NetLab wheel with the sim extra,
Python Playwright, and its Chromium browser.
"""

import hashlib
import json
import math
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
from traceback import extract_tb
from urllib.parse import urlsplit

from playwright.sync_api import (  # pyright: ignore[reportMissingImports]
    Browser,
    ConsoleMessage,
    Dialog,
    Locator,
    Page,
    Request,
    Response,
    Route,
    expect,
    sync_playwright,
)

from netlab import (
    ModelJob,
    StaticSelection,
    TimeSelection,
    compare,
    read_plan,
    read_run,
    run_jobs,
)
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
    assert sys.prefix != sys.base_prefix, (
        "Use a virtual environment with the NetLab wheel"
    )
    prefix = Path(sys.prefix).resolve()
    dist = metadata.distribution("netlab")
    assert dist.read_text("WHEEL"), "NetLab has no wheel metadata"
    for module in ("netlab", "netlab_ui"):
        filename = import_module(module).__file__
        assert filename is not None, f"{module} needs a wheel-installed module file"
        origin = Path(filename).resolve()
        assert origin.is_relative_to(prefix), f"{module} is outside the venv"
        member = f"{module}/__init__.py"
        installed = Path(str(dist.locate_file(member))).resolve()
        recorded = any(str(file) == member for file in dist.files or ())
        assert recorded and origin == installed, f"{module} did not load from its wheel"
    return Path(sysconfig.get_path("scripts")) / "netlab"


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
    # A bare assertion has no text, so name the failed line of this script.
    script = Path(__file__).name
    lines = [
        step.lineno
        for step in extract_tb(error.__traceback__)
        if Path(step.filename).name == script
    ]
    message = str(error) or f"{type(error).__name__} at line {lines[-1]}"
    if token:
        message = message.replace(token, "[redacted]")
    return re.sub(r"https?://[^\s]+", "[URL]", message)[:3500]


@contextmanager
def workspace(
    browser: Browser,
    entrypoint: Path,
    directory: Path,
    project: Path | None = None,
    refusals: tuple[str, ...] = (),
    *,
    touch: bool = False,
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
    args = [sys.executable, "-IB", str(entrypoint), "ui", "--no-browser"]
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
            with closing(
                browser.new_context(service_workers="block", has_touch=touch)
            ) as context:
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


def open_healthy(page: Page) -> None:
    """Leave the case that a question opens on, its greatest loss."""
    healthy = page.get_by_role("radio", name="Case 0 · No failure", exact=True)
    expect(healthy).not_to_be_checked()
    healthy.press("Space")
    expect(healthy).to_be_checked()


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


# A point where the browser finds the object itself, in whole CSS px: the pointer
# area of its wire or disc, with half its stroke, within the visible part of its
# viewport, from the middle outwards; the first such point ends the search.
OBJECT_POINT = """group => {
    const hit = group.querySelector(":scope > .topology-hit, :scope > .topology-node-hit");
    hit.scrollIntoView({ block: "nearest", inline: "nearest" });
    const m = hit.getScreenCTM();
    const pad = parseFloat(getComputedStyle(hit).strokeWidth) *
        Math.max(Math.hypot(m.a, m.b), Math.hypot(m.c, m.d)) / 2;
    const shape = hit.getBoundingClientRect();
    const view = group.closest(".topology-viewport").getBoundingClientRect();
    const outward = (low, high) => {
        const from = Math.ceil(low), to = Math.floor(high), middle = (from + to) / 2;
        return Array.from({ length: Math.max(0, to - from + 1) }, (_, i) => from + i)
            .sort((a, b) => Math.abs(a - middle) - Math.abs(b - middle));
    };
    const xs = outward(Math.max(shape.left - pad, view.left, 0),
        Math.min(shape.right + pad, view.right, innerWidth - 1));
    for (const y of outward(Math.max(shape.top - pad, view.top, 0),
        Math.min(shape.bottom + pad, view.bottom, innerHeight - 1))) {
        for (const x of xs) {
            if (document.elementFromPoint(x, y)?.closest("[data-object-id]") === group) {
                return { x, y };
            }
        }
    }
    return null;
}"""


def hover_object(page: Page, item: Locator) -> None:
    """The pointer reaches the object itself, so the browser shows its title."""
    point = item.evaluate(OBJECT_POINT)
    assert point, f"No point of {item} reaches the object"
    page.mouse.move(point["x"], point["y"])
    assert item.evaluate("group => group.matches(':hover')"), item
    page.mouse.move(0, 0)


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
        buttons = (
            cause.locator(".case-answer-part")
            .filter(has_text=re.compile(r"^(Cause|Affected links)"))
            .get_by_role("button")
        )
        expect(buttons).to_have_count(1 + len(down))
        assert set(buttons.all_text_contents()) == {"duct", *down}

        if name == "shared":
            duct = glyph(page, "physical", "physical", "duct")
            # Its text is its whole address, yet the unselected wire keeps its name
            # for hover, which stays when the text is hidden.
            expect(duct.locator(":scope > title")).to_have_text("duct")
            hover_object(page, duct)
            objects.select_option(label="duct")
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
    # The answer retains S, D and measured load when the failure and its effects clear.
    expect(cause.locator(".case-answer-part > strong")).to_have_text(
        ["S", "D", "Peak in frame"]
    )
    expect(cause.locator("summary")).to_have_count(0)
    expect(cause).not_to_contain_text("duct-down")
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
    diagram = page.get_by_role("group", name=re.compile(r"^Physical topology"))
    expect(diagram).to_be_visible()
    page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})


def source_beside_views(page: Page) -> None:
    """An unsaved source and its selection stay while the view beside it changes."""
    navigation = page.get_by_role("navigation", name="Workspace", exact=True)
    panel = page.get_by_role("main").get_by_role("region", name="Project", exact=True)
    explorer = page.get_by_role("main").get_by_role(
        "region", name="Case explorer", exact=True
    )
    editor = panel.get_by_role("textbox", name="Source text", exact=True)
    state = panel.get_by_role("status", name="Source validation", exact=True)
    graph = panel.get_by_role("region", name="Source preview", exact=True)
    selected = graph.get_by_role("region", name="Selected topology object", exact=True)
    results = panel.get_by_role("region", name="Run results", exact=True)
    separator = page.get_by_role("separator", name="Resize source and view", exact=True)
    wire_b = '{"kind":"wire","id":["b","DC1","PoP2"]}'

    def tab(name: str) -> Locator:
        return navigation.get_by_role("button", name=name, exact=True)

    def unchanged(version: str, preview: bool = True) -> None:
        expect(editor).to_be_visible()
        expect(editor).to_contain_text("# kept across views")
        expect(state).to_have_attribute("data-draft-version", version)
        expect(state).to_have_attribute("data-preview-state", "accepted")
        if preview:
            expect(selected).to_have_attribute("data-object-ref", wire_b)

    dialogs: list[str] = []

    def refuse_dialog(dialog: Dialog) -> None:
        dialogs.append(dialog.message)
        dialog.dismiss()

    page.on("dialog", refuse_dialog)
    project_files(page).get_by_role("button", name="shared.yaml", exact=True).click()
    expect(state).to_have_attribute("data-preview-state", "accepted")
    graph.get_by_role("searchbox", name="Find topology objects", exact=True).fill("b")
    graph.get_by_role("combobox", name="Topology object", exact=True).select_option(
        label="Link b · DC1 ↔ PoP2"
    )
    expect(selected).to_have_attribute("data-object-ref", wire_b)
    editor.press("ControlOrMeta+End")
    with page.expect_response(lambda response: inspection_reply(response, "preview")):
        page.keyboard.insert_text("# kept across views\n")
    expect(state).to_have_attribute("data-preview-state", "accepted")
    expect(panel.locator('[data-unsaved="true"]')).to_have_text("Unsaved")
    version = state.get_attribute("data-draft-version") or ""

    # Keyboard: from Network preview to Case and back.
    tab("Network preview").focus()
    page.keyboard.press("Tab")
    expect(tab("Case explorer")).to_be_focused()
    page.keyboard.press("Enter")
    expect(tab("Case explorer")).to_have_attribute("aria-current", "page")
    expect(explorer.get_by_role("complementary", name="Case details")).to_be_visible()
    expect(graph).to_be_hidden()
    unchanged_text = editor.inner_text()
    expect(state).to_have_attribute("data-draft-version", version)
    tab("Case explorer").focus()
    page.keyboard.press("Shift+Tab")
    expect(tab("Network preview")).to_be_focused()
    page.keyboard.press("Enter")
    expect(tab("Network preview")).to_have_attribute("aria-pressed", "true")
    expect(explorer).to_have_count(0)
    unchanged(version)
    assert editor.inner_text() == unchanged_text

    tab("Results").click()
    expect(tab("Results")).to_have_attribute("aria-pressed", "true")
    expect(results.get_by_role("button", name="shared", exact=True)).to_be_visible()
    expect(graph).to_be_hidden()
    unchanged(version, preview=False)
    # Network mode shows this draft's preview in place of Results, with the same object.
    panel.get_by_role("button", name="Network", exact=True).press("Enter")
    expect(tab("Network preview")).to_have_attribute("aria-pressed", "true")
    expect(tab("Results")).to_have_attribute("aria-pressed", "false")
    expect(results).to_be_hidden()
    expect(graph).to_be_visible()
    expect(editor).to_be_hidden()
    expect(selected).to_have_attribute("data-object-ref", wire_b)
    panel.get_by_role("button", name="Split", exact=True).press("Enter")
    unchanged(version)

    # The separator moves by keyboard and by pointer and keeps its place across views.
    expect(separator).to_have_attribute("aria-valuenow", "43")
    separator.focus()
    page.keyboard.press("ArrowRight")
    expect(separator).to_have_attribute("aria-valuenow", "45")
    page.keyboard.press("End")
    expect(separator).to_have_attribute("aria-valuenow", "75")
    page.keyboard.press("Home")
    expect(separator).to_have_attribute("aria-valuenow", "25")
    area = page.locator("#workspace-main").bounding_box()
    grip = separator.bounding_box()
    assert area and grip
    page.mouse.move(grip["x"] + grip["width"] / 2, grip["y"] + grip["height"] / 2)
    page.mouse.down()
    page.mouse.move(area["x"] + area["width"] * 0.6, grip["y"] + 40, steps=4)
    page.mouse.up()
    expect(separator).to_have_attribute("aria-valuenow", "60")
    text_box = editor.bounding_box()
    assert (
        text_box and abs(text_box["x"] + text_box["width"] - area["width"] * 0.6) < 40
    )
    tab("Timeline").click()
    expect(separator).to_have_attribute("aria-valuenow", "60")
    tab("Network preview").click()
    unchanged(version)

    # A view beside Model brings back Split.
    panel.get_by_role("button", name="Model", exact=True).press("Enter")
    expect(graph).to_be_hidden()
    tab("Case explorer").click()
    expect(panel.get_by_role("button", name="Split", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    expect(explorer.get_by_role("complementary", name="Case details")).to_be_visible()
    # From Case too, Network mode brings this draft's preview.
    panel.get_by_role("button", name="Network", exact=True).click()
    expect(explorer).to_have_count(0)
    expect(graph).to_be_visible()
    expect(selected).to_have_attribute("data-object-ref", wire_b)
    panel.get_by_role("button", name="Split", exact=True).click()
    unchanged(version)

    # Up to 768 px one panel shows at a time; the toggle reaches the other side.
    page.set_viewport_size({"width": 375, "height": 812})
    expect(separator).to_be_hidden()
    tab("Case explorer").click()
    toggle = panel.get_by_role("button", name="Show source", exact=True)
    expect(explorer).to_be_visible()
    expect(editor).to_be_hidden()
    toggle.press("Enter")
    expect(editor).to_be_visible()
    expect(explorer).to_be_hidden()
    panel.get_by_role("button", name="Show case", exact=True).press("Enter")
    expect(explorer).to_be_visible()
    expect(editor).to_be_hidden()
    page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})
    tab("Network preview").click()
    unchanged(version)
    assert not dialogs, dialogs
    page.remove_listener("dialog", refuse_dialog)
    # Undo the edit so the next example opens without a question.
    editor.press("ControlOrMeta+z")
    expect(panel.locator('[data-unsaved="false"]')).to_have_text("Saved")


def project_files(page: Page) -> Locator:
    tab = page.get_by_role("navigation", name="Workspace", exact=True).get_by_role(
        "button", name="Project", exact=True
    )
    if tab.get_attribute("aria-current") != "page":
        tab.click()
    panel = page.get_by_role("main").get_by_role("region", name="Project", exact=True)
    disclosure = open_disclosure(panel, "Project files")
    return disclosure.get_by_role("complementary", name="Files", exact=True)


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


def copy_case_focus(page: Page, focus: Locator) -> str:
    copy = focus.get_by_role("button", name="Copy focus", exact=True)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "focus", operation="restore")
    ) as checked:
        copy.press("Enter")
    text = focus.get_by_role("textbox", name="Focus text", exact=True)
    expect(text).to_be_focused()
    assert text.get_attribute("readonly") is not None
    raw = text.input_value()
    assert json.loads(raw) == checked.value.json()["selection"]
    assert text.evaluate(
        "e => e.selectionStart === 0 && e.selectionEnd === e.value.length"
    )
    text.press("Escape")
    expect(copy).to_be_focused()
    return raw


def static_and_timed_cut(page: Page, root: Path) -> tuple[Path, str]:
    files = project_files(page)
    files.get_by_role("combobox", name="Examples", exact=True).select_option(
        label="Static and timed cut"
    )
    files.get_by_role("button", name="Open example", exact=True).click()
    case = page.get_by_role("region", name="Case explorer", exact=True)
    focus = case.get_by_role("region", name="Case focus", exact=True)
    cut = case.get_by_role("radio", name="Case 1 · duct", exact=True)
    expect(cut).to_be_checked(timeout=JOB_WAIT)
    variant = page.get_by_role("combobox", name="Run variant", exact=True)
    objects = case.get_by_role("combobox", name="Topology objects", exact=True)
    instant = focus.get_by_role("textbox", name="Time instant", exact=True)
    selected_option(variant, "shared")
    objects.select_option(label="b")
    instant.fill("1.1")
    instant.press("Enter")
    expect(fact(focus, "Static delivery")).to_have_text("0 / 80 Gb/s")
    expect(fact(focus, "At 1.1 s")).to_have_text("0 / 80 Gb/s")
    expect(fact(focus, "Loss over window")).to_have_text("172 Gb · [0, 4) s")
    open_disclosure(focus, "Comparison details")
    expect(fact(focus, "Loss during matched conditions")).to_have_text(
        "160 Gb · [1, 3) s"
    )
    expect(fact(focus, "Loss in following unaffected period")).to_have_text(
        "12 Gb · [3, 4) s"
    )

    variant.select_option(label="rerouted")
    expect(cut).to_be_checked()
    demand_detail(page, "sync", 80, 80)
    objects.select_option(label="b")
    expect(
        focus.get_by_text("Link b · DC1 ↔ PoP2 · carrier bypass", exact=True)
    ).to_be_visible()
    for value, interval, delivered in (
        ("1.09999999999999999", "[1, 1.1) s", 40),
        ("1.24999999999999999", "[1.1, 1.25) s", 40),
        ("1.25", "[1.25, 3) s", 80),
    ):
        instant.fill(value)
        expect(
            focus.get_by_role("heading", name="Static case", exact=True)
        ).to_be_visible()
        with page.expect_response(
            lambda reply: inspection_reply(reply, "focus", operation="find_time")
        ) as found:
            instant.press("Enter")
        assert (
            found.value.request.post_data_json["selection"]["instant"] == f"{value} s"
        )
        assert found.value.json()["comparison"]["observed"]["delivered"]["exact"] == (
            f"{delivered}/1"
        )
        expect(fact(focus, "Recorded interval")).to_have_text(interval)

    page.set_viewport_size({"width": 375, "height": 780})
    instant.fill("")
    instant.press("Enter")
    observation = focus.get_by_role("combobox", name="Recorded observation", exact=True)
    expect(observation).to_be_focused()
    expect(observation).to_have_value("")
    expect(observation.locator("option")).to_have_count(4)
    expect(fact(focus, "Static delivery")).to_have_count(0)
    descriptions = open_disclosure(focus, "Observation descriptions")
    expect(
        descriptions.get_by_role("listitem").filter(
            has_text="At 1.1 s · matched conditions [1, 3) s · recorded "
            "[1.1, 1.25) s · duct-timeline"
        )
    ).to_be_visible()
    for width in (320, 375):
        page.set_viewport_size({"width": width, "height": 780})
        assert page.evaluate("document.documentElement.scrollWidth") == width
    option = observation.locator("option").filter(has_text="[1.1, 1.25) s")
    value = option.get_attribute("value")
    assert value is not None
    observation.select_option(value=value)
    expect(fact(focus, "Recorded interval")).to_have_text("[1.1, 1.25) s")
    expect(fact(focus, "At 1.1 s")).to_have_text("40 / 80 Gb/s")
    expect(fact(focus, "Difference")).to_have_text("-40 Gb/s")
    expect(fact(focus, "Delivery at this level")).to_have_text("[1, 1.25) s · 250 ms")
    expect(fact(focus, "Recorded recovery")).to_have_text("80 Gb/s from 1.25 s")
    expect(fact(focus, "Loss over window")).to_have_text("10 Gb · [0, 4) s")

    for label in ("Physical", "Isometric"):
        control = case.get_by_role("button", name=label, exact=True)
        control.press("Enter")
        expect(control).to_have_attribute("aria-pressed", "true")
    raw = copy_case_focus(page, focus)
    project = project_directory(project_files(page), root)
    paths = sorted(project.glob("*/*.run.json"))
    records = records_at(paths, {"shared", "rerouted"})
    assert json.loads(raw) == {
        "row": "rerouted",
        "content_sha256": records["rerouted"].content_sha256,
        "case_question": "duct-cut",
        "case": {"study": "duct-down", "state": [], "index": 1, "offset": 1},
        "object": {"kind": "wire", "id": ["b", "DC1", "PoP2"]},
        "flow": {"demand": "sync", "expansion": 0},
        "time_question": "duct-timeline",
        "time": {"study_index": 0, "run_index": 0, "instant": "11/10 s"},
        "view": {"layer": "physical", "projection": "isometric"},
    }
    return next(path for path in paths if read_run(path).row == "rerouted"), raw


def resume_timed_cut(page: Page, publication: Path, raw: str) -> None:
    page.set_viewport_size({"width": 375, "height": 780})
    case = page.get_by_role("region", name="Case explorer", exact=True)
    focus = case.get_by_role("region", name="Case focus", exact=True)
    restore = focus.get_by_role("button", name="Restore focus", exact=True)
    text = focus.get_by_role("textbox", name="Focus text", exact=True)
    apply = focus.get_by_role("button", name="Apply focus", exact=True)
    question = case.get_by_role("combobox", name="Question", exact=True)
    question.select_option(label="duct-timeline")
    expect(focus.get_by_role("heading", name="Saved focus", exact=True)).to_be_visible()
    refused = json.dumps({**json.loads(raw), "content_sha256": "0" * 64})
    for index, candidate in enumerate((refused, raw, refused)):
        restore.press("Enter")
        expect(text).to_be_focused()
        text.fill(candidate)
        with page.expect_response(
            lambda reply: inspection_reply(reply, "focus", operation="restore")
        ) as checked:
            apply.press("Enter")
        assert checked.value.request.post_data_json["selection"] == candidate
        if candidate == raw:
            expect(focus.get_by_role("status")).to_have_text("Focus restored.")
            expect(restore).to_be_focused()
            expect(
                focus.get_by_text("Link b · DC1 ↔ PoP2 · carrier bypass", exact=True)
            ).to_be_in_viewport()
            expect(focus.get_by_text("Static delivery", exact=True)).to_be_in_viewport()
            expect(fact(focus, "Static delivery")).to_have_text("80 / 80 Gb/s")
            expect(fact(focus, "At 1.1 s")).to_be_in_viewport()
            print_fitted_frame(page, "0cm")
            # Restoring a focus can select a healthy wire without pinning it.
            assert (
                printed_objects(page)['["wire","b","DC1","PoP2"]'] == "b · DC1 ↔ PoP2"
            )
        else:
            assert checked.value.json()["field"] == "content_sha256"
            expect(focus.get_by_role("status")).to_contain_text("content_sha256")
            expect(apply).to_be_focused()
            selected_option(question, "duct-cut" if index == 2 else "duct-timeline")
            if index == 2:
                expect(fact(focus, "At 1.1 s")).to_have_text("40 / 80 Gb/s")
            text.press("Escape")
            expect(restore).to_be_focused()
    for label in ("Physical", "Isometric"):
        expect(case.get_by_role("button", name=label, exact=True)).to_have_attribute(
            "aria-pressed", "true"
        )

    open_time = focus.get_by_role("button", name="Open full timeline", exact=True)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "time", study_index=0, run_index=0)
    ):
        open_time.press("Enter")
    timeline = page.get_by_role("region", name="Timeline", exact=True)
    selected_option(
        timeline.get_by_role("combobox", name="Question", exact=True), "duct-timeline"
    )
    selected_option(
        timeline.get_by_role("combobox", name="Demand expansion", exact=True),
        "sync · expansion 0",
    )
    expect(timeline.get_by_text(re.compile(r"Selected instant 1\.1 s"))).to_be_visible()
    expect(fact(timeline, "Covered")).to_have_text("[0, 4) s")
    plot = timeline.get_by_role("region", name="Time plot", exact=True)
    expect(plot).to_be_visible()
    expect(plot.locator(".focus-time-marker")).to_have_count(1)
    marker = plot.evaluate("""region => {
        const [left, right] = Array.from(region.querySelectorAll(".timeline-boundary"),
            line => line.x1.baseVal.value);
        const line = region.querySelector(".focus-time-marker");
        const band = region.querySelector(".focus-time-interval");
        const stroke = getComputedStyle(line), fill = getComputedStyle(band);
        const time = x => 4 * (x - left) / (right - left);
        const visible = node => node.checkVisibility({
            opacityProperty: true, visibilityProperty: true
        });
        return {
            point: time(line.x1.baseVal.value),
            end: time(line.x2.baseVal.value),
            from: time(band.x.baseVal.value),
            to: time(band.x.baseVal.value + band.width.baseVal.value),
            height: line.getBoundingClientRect().height,
            stroke: visible(line) && stroke.stroke !== "none" &&
                parseFloat(stroke.strokeWidth) > 0 && parseFloat(stroke.strokeOpacity) > 0,
            fill: visible(band) && fill.fill !== "none" && parseFloat(fill.fillOpacity) > 0
        };
    }""")
    assert marker["height"] > 50 and marker["stroke"] and marker["fill"], marker
    for key, value in (("point", 1.1), ("end", 1.1), ("from", 1.1), ("to", 1.25)):
        assert abs(marker[key] - value) < 1e-6, marker
    intervals = timeline.get_by_role("region", name="Delivery intervals", exact=True)
    sample = intervals.get_by_role("row").filter(has_text="selected observation")
    expect(sample).to_have_count(1)
    expect(sample.get_by_role("rowheader")).to_have_text(
        "[11/10, 5/4) s · selected observation"
    )
    expect(sample.get_by_role("cell").nth(1)).to_have_text("40 Gb/s")
    timeline.get_by_role("button", name="Back to case", exact=True).press("Enter")
    expect(open_time).to_be_focused()
    expect(fact(focus, "Recorded interval")).to_have_text("[1.1, 1.25) s")

    held: list[Route] = []

    def hold_focus(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/focus", hold_focus, times=1)
    restore.press("Enter")
    text.fill(raw)
    with page.expect_request("**/api/v1/focus"):
        apply.press("Enter")
    expect(focus).to_have_attribute("aria-busy", "true")
    expect(focus.get_by_role("status")).to_have_text("Checking focus…")
    status = focus.locator(".focus-status")
    plan = case.get_by_role("button", name="Plan", exact=True)
    plan.press("Enter")
    expect(status).to_be_empty()
    expect(status).to_be_hidden()
    expect(focus).not_to_have_attribute("aria-busy", re.compile(r".*"))

    late_reads: list[str] = []

    def observe_late_reads(request: Request) -> None:
        path = urlsplit(request.url).path
        if path in {"/api/v1/case", "/api/v1/cases"}:
            late_reads.append(path)

    page.on("request", observe_late_reads)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "focus", operation="restore")
    ) as obsolete:
        held.pop().continue_()
    checked_focus = obsolete.value.json()
    assert checked_focus["status"] == "accepted"
    assert checked_focus["selection"] == json.loads(raw)
    expect(status).to_be_empty()
    expect(status).to_be_hidden()
    expect(focus).not_to_have_attribute("aria-busy", re.compile(r".*"))
    expect(text).to_be_visible()
    expect(plan).to_have_attribute("aria-pressed", "true")
    expect(plan).to_be_focused()
    text.press("Escape")
    expect(restore).to_be_focused()
    switched = json.loads(raw)
    switched["view"]["projection"] = "plan"
    assert json.loads(copy_case_focus(page, focus)) == switched
    page.remove_listener("request", observe_late_reads)
    assert not late_reads, late_reads

    publication.write_bytes(publication.read_bytes() + b"\n")
    with page.expect_response(
        lambda reply: inspection_reply(reply, "focus", operation="restore")
    ) as lost:
        focus.get_by_role("button", name="Copy focus", exact=True).press("Enter")
    assert lost.value.status == 409
    assert lost.value.json()["error"]["code"] == "invalid_run"
    assert lost.value.json()["error"]["opening_lost"] is True
    expect(focus).not_to_be_visible()
    expect(case.get_by_role("heading", name="Run no longer available")).to_be_focused()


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
    panel.get_by_role("combobox", name="Study plan", exact=True).select_option(
        label=plan_path.relative_to(project).as_posix()
    )
    sources = [project / f"{name}.yaml" for name in VARIANTS]
    submit = panel.get_by_role("button", name="Compare study", exact=True)
    result = panel.get_by_role("region", name="Comparison result", exact=True)
    refused = result.get_by_role("alert")
    study = result.get_by_role("heading", name="Study comparison", exact=True)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "compare")
    ) as automatic:
        submit.click()
    expect(study).to_be_visible(timeout=JOB_WAIT)
    assert automatic.value.ok
    response = automatic.value.json()
    assert (response["record_count"], response["input_count"]) == (3, 3)
    assert result.locator("pre.compare-summary").text_content() == response["text"]
    card = panel.locator(".compare-plan-card")
    expect(fact(card, "Files consistent with this plan")).to_have_text("Confirmed")
    expect(fact(card, "Independent SHA-256")).to_have_text("Unchecked")
    expect(fact(result, "Axis")).to_have_text("design")
    expect(fact(result, "Baseline")).to_have_text(re.compile(r"^shared\b"))
    delivery_rate = re.compile(r"(?:^|\s)80 Gb/s(?:\s|$)")

    def metric_row(scope: Locator, name: str) -> Locator:
        return scope.get_by_role("row").filter(
            has=page.get_by_role("rowheader", name=name, exact=True)
        )

    readings = result.get_by_role("region", name="Measurements", exact=True)
    expect(metric_row(readings, "Healthy delivered").get_by_role("cell")).to_have_text(
        [delivery_rate] * 3, use_inner_text=True
    )
    expect(fact(readings, "Area")).to_have_text(["0", "0", "1"])
    for name, area in (("upgraded", 0), ("rerouted", 1)):
        pair = result.locator("section").filter(
            has=page.get_by_role("heading", name=f"shared → {name}", exact=True)
        )
        expect(pair.get_by_role("heading")).to_be_visible()
        values = pair.get_by_role("region", name="Paired values", exact=True)
        expect(
            metric_row(values, "Healthy delivered").get_by_role("cell")
        ).to_have_text(
            [delivery_rate, delivery_rate, "0 Gb/s", "Usable"], use_inner_text=True
        )
        expect(
            metric_row(values, "Bandwidth availability · Area").get_by_role("cell")
        ).to_have_text(["0", str(area), str(area), "Usable"], use_inner_text=True)
        expect(fact(pair, "Pair for claim gain")).to_have_text(
            ["Usable"] if name == "rerouted" else []
        )
    claim = result.get_by_role("article").filter(
        has=page.get_by_role("heading", name="gain", exact=True)
    )
    expect(claim.get_by_text("not established", exact=True)).to_be_visible()
    expect(fact(claim, "Planned pairs")).to_have_text("1")
    expect(fact(claim, "Pairs with usable values")).to_have_text("1")
    expect(claim.get_by_text("Usable pairs", exact=True)).to_have_count(0)

    open_disclosure(panel, "Verify a plan received from elsewhere")
    digest = panel.get_by_role("textbox", name="Independent plan SHA-256", exact=True)
    expect(digest).to_have_value("")
    digest.fill("0" * 64)
    submit.click()
    expect(refused).to_contain_text(re.compile(r"digest|SHA-?256", re.I))
    expect(study).to_have_count(0)
    expect(fact(card, "Files consistent with this plan")).to_have_text("Unconfirmed")
    expect(fact(card, "Independent SHA-256")).to_have_text("Mismatch")
    digest.fill(receipt)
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
    expect(fact(card, "Files consistent with this plan")).to_have_text("Confirmed")
    expect(fact(card, "Independent SHA-256")).to_have_text("Matched")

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
    expect(panel.get_by_role("button", name="Split", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    files = project_files(page)
    expect(files.get_by_role("button", name=source.name, exact=True)).to_be_visible()
    page.keyboard.press("Escape")
    expect(files).to_be_hidden()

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
    project_files(page).get_by_role(
        "checkbox", name=f"Run {source.name}", exact=True
    ).check()
    page.keyboard.press("Escape")
    view(page, "Results")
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
    # The status line repeats the batch state and leads back to its progress.
    footer = page.get_by_role("contentinfo")
    view(page, "Network preview")
    expect(progress).to_be_hidden()
    footer.get_by_role(
        "button", name="Batch · completed · 1 of 1 published", exact=True
    ).press("Enter")
    expect(progress.get_by_role("heading", name="Batch progress")).to_be_focused()

    output = directory_input(batch, "Results folder", project)
    (publication,) = output.glob("*.run.json")
    # The Results tab was a command, so the saved draft is checked again; let it finish.
    expect(validation).to_have_attribute("data-preview-state", "accepted")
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

    pinned = graph.get_by_role("list", name="Pinned objects").get_by_role("listitem")
    expect(pinned).to_have_count(1)
    expect(pinned).to_contain_text("DC1 → PoP2")
    expect(pinned).to_contain_text("No load data")
    pinned.locator(".object-link").focus()
    expect(wire).to_have_attribute("data-inspected", "")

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
    canvas = graph.get_by_role("group", name=re.compile(r"^Logical topology\."))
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
    files = project_files(page)
    page.once("dialog", lambda dialog: dialog.accept())
    files.get_by_role("button", name="trial.yaml", exact=True).press("Enter")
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
    # A view change waits for the save, so its reply cannot be lost.
    saves: list[Route] = []
    page.route("**/api/v1/save", lambda route: saves.append(route), times=1)
    with page.expect_request("**/api/v1/save"):
        button("Save").press("Enter")
    navigation = page.get_by_role("navigation", name="Workspace", exact=True)
    navigation.get_by_role("button", name="Case explorer", exact=True).click()
    navigation.get_by_role("button", name="Results", exact=True).press("Enter")
    expect(
        navigation.get_by_role("button", name="Project", exact=True)
    ).to_have_attribute("aria-current", "page")
    expect(
        navigation.get_by_role("button", name="Network preview", exact=True)
    ).to_have_attribute("aria-pressed", "true")
    expect(
        navigation.get_by_role("button", name="Results", exact=True)
    ).to_have_attribute("aria-pressed", "false")
    with page.expect_response(
        lambda response: inspection_reply(response, "save", text=revised)
    ) as save:
        saves.pop().continue_()
    assert save.value.ok
    expect(panel.locator('[data-unsaved="false"]')).to_have_text("Saved")
    expect(panel.get_by_role("alert").filter(has_text="Save failed")).to_have_count(0)
    assert (duct.parent / "trial.yaml").read_text(encoding="utf-8") == revised
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    files = project_files(page)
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
    # Changing the view keeps this draft; opening another source replaces it.
    trial_id = validation.get_attribute("data-source-id") or ""
    files = project_files(page)
    page.once("dialog", lambda dialog: dialog.accept())
    files.get_by_role("button", name=duct.name, exact=True).press("Enter")
    expect(validation).not_to_have_attribute("data-source-id", trial_id)
    hold_texts.clear()
    held.pop(0).continue_()
    page.clock.fast_forward(500)
    # The duct keeps library.yaml as a table input, so its own check is refused.
    expect(validation).to_have_attribute("data-preview-state", "refused")
    assert requests[-1]["text"] == original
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
    files = project_files(page)
    files.get_by_role("checkbox", name=f"Run {model.name}", exact=True).check()
    view(page, "Results")
    held_inputs: list[Route] = []
    page.route("**/api/v1/input", lambda route: held_inputs.append(route), times=1)
    with page.expect_request("**/api/v1/input"):
        files.get_by_role("checkbox", name="Run shared.yaml", exact=True).check()
    panel.locator(".project-files-disclosure > summary").click()
    local = library(source)
    batch = library(panel.get_by_role("group", name=model.name, exact=True))
    with page.expect_response("**/api/v1/input") as revision:
        held_inputs.pop().continue_()
    assert revision.value.ok
    sibling = library(panel.get_by_role("group", name="shared.yaml", exact=True))
    expect(batch).to_be_visible()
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

    files = project_files(page)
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
            source = project_files(page).get_by_role("button", name=name, exact=True)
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
                project_files(page).get_by_role("button", name=block.name, exact=True),
                "Enter",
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


def project_reads(page: Page) -> list[Request]:
    reads: list[Request] = []

    def seen(request: Request) -> None:
        if request.method == "GET" and urlsplit(request.url).path == "/api/v1/project":
            reads.append(request)

    page.on("request", seen)
    return reads


def refused_read(page: Page, reads: list[Request]) -> None:
    banner = page.locator("body > .workspace-open-error")
    expect(banner.get_by_role("button", name="Refresh", exact=True)).to_be_visible()
    expect(page.get_by_text("Connection lost")).to_have_count(0)
    assert len(reads) == 1


def draft_and_recovery(browser: Browser, entrypoint: Path, root: Path) -> None:
    project = root / "guarded-project"
    project.mkdir()
    first, second, library = (
        project / name for name in ("first.yaml", "second.yaml", "selected.yaml")
    )
    first.write_text("network: {}\n", encoding="utf-8")
    second.write_text("# second\nnetwork: {}\n", encoding="utf-8")
    library.write_text("{}\n", encoding="utf-8")
    refusals = ("/api/v1/preview", "/api/v1/source", "/api/v1/input")
    with workspace(
        browser, entrypoint, root / "guarded", project, refusals=refusals
    ) as page:
        files = project_files(page)
        panel = page.get_by_role("region", name="Project", exact=True)
        state = panel.get_by_role("status", name="Source validation", exact=True)
        body = panel.get_by_role("textbox", name="Source text", exact=True)
        reads = project_reads(page)
        files.get_by_role("button", name=first.name, exact=True).click()
        expect(state).to_have_attribute("data-preview-state", "accepted")
        draft = body.inner_text()
        first.write_text("# changed elsewhere\nnetwork: {}\n", encoding="utf-8")
        with page.expect_response("**/api/v1/preview") as conflict:
            panel.get_by_role("button", name="Preview", exact=True).click()
        assert conflict.value.status == 409
        expect(state).to_have_attribute("data-preview-state", "conflict")
        held: list[Route] = []
        page.route("**/api/v1/source", lambda route: held.append(route), times=1)
        with page.expect_request("**/api/v1/source"):
            panel.get_by_role("button", name="Reopen source", exact=True).click()
        files = project_files(page)
        navigation = page.get_by_role("navigation", name="Workspace", exact=True)
        for control in (
            files.get_by_role("button", name=second.name, exact=True),
            files.get_by_role("button", name="New model", exact=True),
            navigation.get_by_role("button", name="Case explorer", exact=True),
        ):
            expect(control).to_be_disabled()
        expect(body).not_to_be_editable()
        first.unlink()
        reads.clear()
        with page.expect_response("**/api/v1/project") as reread:
            with page.expect_response("**/api/v1/source") as missing:
                held.pop().continue_()
        assert missing.value.status == 404
        expect(
            panel.get_by_text("Could not reopen the source.", exact=True)
        ).to_be_visible()
        names = [file["name"] for file in reread.value.json()["files"]]
        expect(files.locator(".project-file-name")).to_have_text(names)
        expect(body).to_be_editable()
        assert body.inner_text() == draft
        refused_read(page, reads)

        files.get_by_role("button", name=second.name, exact=True).click()
        expect(state).to_have_attribute("data-preview-state", "accepted")
        inputs = panel.locator(".project-source-inputs")
        pick = open_disclosure(inputs, "Libraries").get_by_role(
            "checkbox", name=library.name, exact=True
        )
        library.unlink()
        reads.clear()
        with page.expect_response("**/api/v1/project"):
            with page.expect_response("**/api/v1/input") as missing:
                pick.click()
        assert missing.value.status == 404
        expect(pick).not_to_be_checked()
        expect(inputs.get_by_role("alert")).to_have_text(
            missing.value.json()["error"]["message"]
        )
        expect(state).to_have_attribute("data-preview-state", "unverified")
        refused_read(page, reads)
    print("PASS one open at a time and refused reads with one project read", flush=True)

    project = root / "lost-project"
    project.mkdir()
    shared = project / "shared.yaml"
    shared.write_bytes(
        package_files("netlab_ui").joinpath("examples/shared.yaml").read_bytes()
    )
    (project / "other.yaml").write_text("network: {}\n", encoding="utf-8")
    with workspace(browser, entrypoint, root / "lost", project) as page:
        files = project_files(page)
        panel = page.get_by_role("region", name="Project", exact=True)
        state = panel.get_by_role("status", name="Source validation", exact=True)
        body = panel.get_by_role("textbox", name="Source text", exact=True)
        counts = panel.get_by_role("region", name="Source preview", exact=True).locator(
            "[data-count]:visible"
        )
        files.get_by_role("button", name=shared.name, exact=True).click()
        expect(state).to_have_attribute("data-preview-state", "accepted")
        expect(counts).to_have_count(4)
        draft = body.inner_text()
        reads = project_reads(page)
        revisions: list[Request] = []
        page.on(
            "request",
            lambda request: revisions.append(request)
            if urlsplit(request.url).path == "/api/v1/input"
            else None,
        )
        held: list[Route] = []
        page.route("**/api/v1/project", lambda route: held.append(route), times=1)

        def cut(route: Route) -> None:
            # The server answers in full; the reply breaks off on its way back.
            reply = route.fetch()
            text = reply.text()
            route.fulfill(response=reply, body=text[: len(text) // 2])

        page.route("**/api/v1/input", cut, times=1)
        files = project_files(page)
        with page.expect_request("**/api/v1/project"):
            files.get_by_role("checkbox", name="Run other.yaml", exact=True).click()
        banner = page.locator("body > .workspace-open-error")
        expect(banner).to_have_text("Connection lost — Refresh")
        expect(state).to_have_attribute("data-preview-state", "unverified")
        expect(counts).to_have_count(0)
        # Another client adds a model meanwhile, so only the new snapshot lists it.
        added = page.evaluate(
            """async prefix => (await fetch("/api/v1/save", {
              method: "POST",
              headers: {
                Authorization: `Bearer ${localStorage.getItem("netlab-ui-token")}`,
                "Content-Type": "application/json",
              },
              body: JSON.stringify(
                { name: "added.yaml", text: "network: {}\\n", new_model_prefix: prefix }),
            })).status""",
            os.path.join(str(project.resolve()), ""),
        )
        assert added == 200
        expect(
            files.get_by_role("button", name="added.yaml", exact=True)
        ).to_have_count(0)
        with page.expect_response("**/api/v1/project") as reply:
            held.pop().continue_()
        names = [file["name"] for file in reply.value.json()["files"]]
        assert "added.yaml" in names
        expect(files.locator(".project-file-name")).to_have_text(names)
        expect(banner).to_have_text("")
        expect(
            files.get_by_role("checkbox", name="Run other.yaml", exact=True)
        ).not_to_be_checked()
        assert body.inner_text() == draft
        assert len(reads) == 1 and len(revisions) == 1
    print(
        "PASS lost read reply with one project read and no repeated request", flush=True
    )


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


def publish_scoped_loads(project: Path) -> Path:
    """Seventeen forwarding scopes, one wire and demand each, in a neighborhood frame."""
    project.mkdir()
    count = range(17)
    lines = [
        "units: {rate: Gb/s, resolution: 1}",
        "physical: {block: {count: 1025}}",
        "network:",
        "  nodes:",
        "    end: {}",
        *(f"    a{i}: {{}}" for i in count),
        "  links:",
        *(f"    wire{i}: {{ends: [a{i}, end], capacity: 20}}" for i in count),
        "domains:",
        *(
            f"  scope{i}: {{nodes: [a{i}, end], forwarding: {{routing: shortest_paths}}}}"
            for i in count
        ),
        "demands:",
        *(f"  need{i}: {{source: a{i}, destination: end, rate: 17}}" for i in count),
        "questions:",
        f"  spread: {{type: placement, demands: [{', '.join(f'need{i}' for i in count)}]}}",
    ]
    source = project / "scopes.yaml"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    publication = project / "scopes.run.json"
    job = ModelJob(
        "scoped-loads",
        source,
        publication,
        outputs=StaticSelection(loads=True),
        workers=1,
        timeout=30,
    )
    run_jobs((job,), inputs=(source,))
    record = read_run(publication)
    assert record.status == "completed"
    loads = record["spread"].cases[0].loads
    # Scopes sort by address, so scope9 is the seventeenth.
    assert list(loads)[16] == ("domain", "scope9")
    assert loads[("domain", "scope9")][("wire9", "a9", None)] == Quantity(
        Fraction(17), "Gb/s"
    )
    assert loads[("domain", "scope9")][("wire9", "end", None)] == Quantity(
        Fraction(0), "Gb/s"
    )
    return publication


TIERS = {"top": (1, 2), "mid": (19, 3), "low": (10**9, 2), "edge": (2**53 + 1, 2)}


def publish_declared_tiers(project: Path) -> Path:
    """Four declared tiers, two complete blocks between neighbours and one sparse pair."""
    project.mkdir()
    lines = [
        "units: {rate: Gb/s, resolution: 1}",
        "network:",
        "  nodes:",
        *(
            f"    {name}: {{count: {count}, attrs: {{tier: {tier}}}}}"
            for name, (tier, count) in TIERS.items()
        ),
        "  links:",
        "    upper: {ends: [top, mid], capacity: 10}",
        "    lower: {ends: [mid, low], capacity: 10}",
        "    tail: {ends: ['low[1]', 'edge[1]'], capacity: 10}",
        "domains:",
        "  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}",
        "demands:",
        "  across: {source: 'top[1]', destination: 'edge[1]', rate: 1}",
        "questions:",
        "  reach: {type: placement, demands: across}",
    ]
    source = project / "tiers.yaml"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    publication = project / "tiers.run.json"
    job = ModelJob("declared-tiers", source, publication, workers=1, timeout=30)
    run_jobs((job,), inputs=(source,))
    record = read_run(publication)
    assert record.status == "completed" and record.model is not None
    assert len(record.model.links) == 6 + 6 + 1
    return publication


def declared_rows(page: Page) -> None:
    """Declared tiers draw as rows: column order, frames, bands opened by attribute."""
    figure = page.locator('figure[data-layer="logical"]')
    expect(figure.locator(".topology-viewport[data-rows]")).to_have_count(1)
    # Columns follow the tiers exactly, past 2^53 included.
    columns = [
        glyph(page, "logical", "node", f"{name}[1]")
        .locator("circle.topology-node")
        .bounding_box()
        for name in TIERS
    ]
    assert all(columns)
    xs = [box["x"] for box in columns if box]
    assert xs == sorted(xs) and len(set(xs)) == len(xs), xs
    for name, (_, count) in TIERS.items():
        expect(
            figure.locator(".topology-heading").filter(has_text=f"{name} ({count})")
        ).to_be_visible()
    expect(figure.locator(".topology-frame")).to_have_count(len(TIERS))
    # Two complete blocks become bands; the single tail wire stays drawn.
    bands = figure.locator(".topology-band")
    expect(bands).to_have_count(2)
    # The caption states the block from the data; its full text is also the title.
    expect(bands.locator("title")).to_have_text(
        [re.compile(r"^2 × 3, all 6 pairs · "), re.compile(r"^3 × 2, all 6 pairs · ")]
    )
    tail = figure.locator(".topology-object[data-object-id*='\"tail\"']")
    expect(tail).to_have_count(1)
    expect(tail).not_to_have_attribute("data-band-hidden", "")
    hidden = figure.locator(".topology-object[data-band-hidden]")
    assert hidden.count() > 0
    # Only this canvas holds controls; each band has its own, named by its rows.
    expect(
        figure.get_by_role("group", name=re.compile(r"^Logical topology\."))
    ).to_be_visible()
    upper, lower = (band_control(figure, *block) for block in BLOCKS)
    for control in (upper, lower):
        expect(control).to_have_attribute("aria-expanded", "false")
    plane = figure.locator('g[data-plane="logical"]')
    fitted = plane.get_attribute("transform")
    # The pointer on the control opens one band alone: the other keeps its wires. The
    # control spans only the text it shows, the whole caption and then its first line.
    control_shows(upper)
    upper.click()
    expect(upper).to_have_attribute("aria-expanded", "true")
    control_shows(upper, 1)
    expect(lower).to_have_attribute("aria-expanded", "false")
    assert banded_wires(figure) == block_wires(figure, BLOCKS[1])
    # A click on the fill of the other opens it too; the camera stays.
    bands.nth(1).locator(".topology-band-fill").click()
    expect(lower).to_have_attribute("aria-expanded", "true")
    expect(plane).to_have_attribute("transform", fitted or "")
    fit = figure.get_by_role("button", name="Fit topology", exact=True)
    fit.click()
    expect(hidden).to_have_count(0)
    # The pointer has left the canvas for Fit, so no block stays marked; the pointer on a
    # control marks its own block alone, and leaving it clears the mark again.
    unmarked(figure)
    upper.hover()
    expect(band_mark(figure, 0)).to_be_visible()
    expect(band_mark(figure, 1)).to_be_hidden()
    fit.hover()
    unmarked(figure)
    expect(figure.locator(".topology-key-list, [class$='-leader']")).to_have_count(0)


# The complete blocks of publish_declared_tiers, which close into bands.
BLOCKS = (("top", "mid"), ("mid", "low"))


def band_control(figure: Locator, a: str, b: str) -> Locator:
    """The control of the band between tiers a and b, found by the rows its name gives."""
    rows = " ↔ ".join(f"{name}[1] … {name}[{TIERS[name][1]}]" for name in (a, b))
    return figure.get_by_role(
        "button", name=re.compile(f"^Link band {re.escape(rows)}: ")
    )


def band_mark(figure: Locator, index: int) -> Locator:
    """The outline that marks a band's block for the pointer or the focus."""
    return figure.locator(".topology-band-mark").nth(index)


def unmarked(figure: Locator) -> None:
    """Every band is open and none shows its fill or the outline of its block."""
    for index in range(len(BLOCKS)):
        expect(figure.locator(".topology-band-fill").nth(index)).to_be_hidden()
        expect(band_mark(figure, index)).to_be_hidden()


# The box of a band control and of the texts it holds, in CSS px.
SHOWN_BOXES = """control => {
    const box = item => {
        const { left, top, right, bottom } = item.getBoundingClientRect();
        return [left, top, right, bottom];
    };
    const texts = [...control.querySelectorAll("text")].map(box);
    return [box(control), [
        Math.min(...texts.map(b => b[0])), Math.min(...texts.map(b => b[1])),
        Math.max(...texts.map(b => b[2])), Math.max(...texts.map(b => b[3])),
    ]];
}"""


def control_shows(control: Locator, lines: int | None = None) -> None:
    """The control holds only the lines it shows, so its box is theirs."""
    if lines is not None:
        expect(control.locator("text")).to_have_count(lines)
    own, shown = control.evaluate(SHOWN_BOXES)
    assert all(abs(a - b) < 0.5 for a, b in zip(own, shown, strict=True)), (own, shown)


def block_wires(figure: Locator, block: tuple[str, str]) -> set[str]:
    """The wires of one complete block, by the families of their ends."""
    wires = set()
    for item, _, _ in figure.evaluate(OBJECT_NAMES):
        kind, _, *ends = json.loads(item)
        if kind == "wire" and {end.partition("[")[0] for end in ends} == set(block):
            wires.add(item)
    return wires


def banded_wires(figure: Locator) -> set[str]:
    """The wires hidden under closed bands."""
    return {item for item, _, hidden in figure.evaluate(OBJECT_NAMES) if hidden}


SETTLE = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"

# Every text of the figure in document order with its owner, its letters and whether
# it is hidden, and the objects under closed bands.
COMPOSITION = """figure => ({
    texts: [...figure.querySelectorAll(".topology-label")].map(text => [
        text.closest("[data-object-id]")?.dataset.objectId ?? null,
        text.firstChild.nodeValue,
        text.hasAttribute("data-label-hidden"),
    ]),
    banded: [...figure.querySelectorAll("[data-band-hidden]")]
        .map(group => group.dataset.objectId).sort(),
})"""

OBJECT_NAMES = """figure => [...figure.querySelectorAll("[data-object-id]")].map(group => [
    group.dataset.objectId,
    group.querySelector(":scope > title")?.textContent ?? null,
    group.hasAttribute("data-band-hidden"),
])"""

FRAME_MEMBERS = """figure => {
    const box = item => {
        const { left, top, right, bottom } = item.getBoundingClientRect();
        return [left, top, right, bottom];
    };
    return {
        frames: [...figure.querySelectorAll(".topology-frame")].map(box),
        nodes: [...figure.querySelectorAll("[data-object-id]")]
            .filter(group => group.querySelector(":scope > circle.topology-node"))
            .map(group => [JSON.parse(group.dataset.objectId)[1],
                box(group.querySelector(":scope > circle.topology-node"))]),
        headings: [...figure.querySelectorAll(".topology-heading")].map(text => [
            text.firstChild.nodeValue, text.hasAttribute("data-label-hidden"), box(text)]),
    };
}"""


def composition(page: Page, figure: Locator) -> dict:
    page.evaluate(SETTLE)
    return figure.evaluate(COMPOSITION)


def frames_hold_members(figure: Locator) -> None:
    """Each frame holds exactly its tier's nodes; its whole heading meets it and no other."""
    found = figure.evaluate(FRAME_MEMBERS)

    def inside(box: list[float], frame: list[float]) -> bool:
        x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return frame[0] < x < frame[2] and frame[1] < y < frame[3]

    def meets(a: list[float], b: list[float]) -> bool:
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    members = [
        {name for name, box in found["nodes"] if inside(box, f)}
        for f in found["frames"]
    ]
    expected = {
        name: {f"{name}[{index + 1}]" for index in range(count)}
        for name, (_, count) in TIERS.items()
    }
    assert sorted(map(sorted, members)) == sorted(map(sorted, expected.values())), (
        members
    )
    headings = sorted(found["headings"])
    assert [text for text, _, _ in headings] == sorted(
        f"{name} ({count})" for name, (_, count) in TIERS.items()
    ), headings
    for text, hidden, box in headings:
        assert not hidden, text
        name = text.partition(" (")[0]
        own = members.index(expected[name])
        touched = [index for index, f in enumerate(found["frames"]) if meets(box, f)]
        assert touched == [own], (text, touched)


def tier_names(page: Page, figure: Locator, banded: set[str]) -> None:
    """Each drawn object keeps its name in its title and once in the object list, by ref.

    Only the wires of the complete blocks hide under closed bands; text hidden for
    lack of room leaves its object drawn.
    """
    drawn = figure.evaluate(OBJECT_NAMES)
    ids = [item for item, _, _ in drawn]
    assert len(ids) == len(set(ids)), ids
    assert {item for item, _, hidden in drawn if hidden} == banded
    picker = page.get_by_role("combobox", name="Topology objects", exact=True)
    options = picker.evaluate(
        "select => [...select.options].filter(option => option.value)"
        ".map(option => [option.value, option.text, option.parentElement.label])"
    )
    listed = [
        (value, text) for value, text, kind in options if kind in {"Node", "Link"}
    ]
    assert sorted(value for value, _ in listed) == sorted(ids), listed
    kinds = {"node": "Node", "wire": "Link"}
    for item, title, hidden in drawn:
        ref = json.loads(item)
        assert [(text, kind) for value, text, kind in options if value == item] == [
            (title, kinds[ref[0]])
        ], (item, title)
        # A node is named by its address, a wire starts with its own.
        if ref[0] == "node":
            assert title == ref[1], (item, title)
        else:
            assert title.startswith(ref[1]), (item, title)
        group = figure.locator(f"[data-object-id={json.dumps(item)}]")
        if hidden:
            expect(group).to_be_hidden()
        else:
            expect(group).to_be_visible()


# Whether some of a focused control stands in the window of its diagram.
IN_WINDOW = """control => {
    const own = control.getBoundingClientRect();
    const view = control.closest(".topology-viewport").getBoundingClientRect();
    return own.width > 0 && own.height > 0 && own.left < view.right && own.right > view.left &&
        own.top < view.bottom && own.bottom > view.top;
}"""


# How far to scroll a diagram to put a control just past its top, and how far it goes.
SCROLL_PAST = """control => {
    const view = control.closest(".topology-viewport");
    const past = control.getBoundingClientRect().bottom - view.getBoundingClientRect().top;
    return [Math.ceil(past) + 2, view.scrollHeight - view.clientHeight - view.scrollTop];
}"""


def wheel_diagram(page: Page, figure: Locator, distance: int) -> None:
    """Turn the wheel over the diagram, wherever the page has moved it."""
    viewport = figure.locator(".topology-viewport")
    viewport.scroll_into_view_if_needed()
    box = viewport.bounding_box()
    assert box
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, distance)


def tab_visits(page: Page, figure: Locator, controls: list[Locator]) -> None:
    """Tab from the canvas visits these controls in order, each in sight, and no other."""
    canvas = figure.get_by_role("group", name=re.compile(r"^Logical topology\."))
    canvas.evaluate("canvas => canvas.focus({ preventScroll: true })")
    for control in controls:
        page.keyboard.press("Tab")
        expect(control).to_be_focused()
        page.evaluate(SETTLE)
        assert control.evaluate(IN_WINDOW)
    page.keyboard.press("Tab")
    expect(figure.locator(".topology-band-control:focus")).to_have_count(0)


def band_tab_order(page: Page) -> None:
    """Tab passes a control moved or scrolled out of the window and finds it on return.

    Starts where declared_rows ends, every band open after Fit, and ends there too.
    """
    figure = page.locator('figure[data-layer="logical"]')
    canvas = figure.get_by_role("group", name=re.compile(r"^Logical topology\."))
    zoom = figure.get_by_role("button", name="Zoom in", exact=True)
    fit = figure.get_by_role("button", name="Fit topology", exact=True)
    upper, lower = (band_control(figure, *block) for block in BLOCKS)
    opened = composition(page, figure)
    tab_visits(page, figure, [upper, lower])

    # Zooming in moves the caption row of the upper block past the top of the canvas and
    # the block itself past the bottom, while the lower one keeps a place for its control.
    # A control that is not shown has no role, so it is not found.
    for _ in range(10):
        zoom.click()
        if lower.is_visible() and not upper.is_visible():
            break
    expect(upper).to_have_count(0)
    expect(lower).to_be_visible()
    tab_visits(page, figure, [lower])

    # The arrows pan that caption row back into the window, and Tab reaches it again.
    canvas.focus()
    for _ in range(60):
        page.keyboard.press("ArrowUp")
        if upper.is_visible():
            break
    expect(upper).to_be_visible()
    tab_visits(page, figure, [item for item in (upper, lower) if item.is_visible()])

    # Panned away while focused, it leaves the focus to the canvas.
    upper.focus()
    for _ in range(60):
        page.keyboard.press("ArrowDown")
        if not upper.is_visible():
            break
    expect(upper).to_have_count(0)
    expect(canvas).to_be_focused()

    fit.click()
    assert composition(page, figure) == opened
    tab_visits(page, figure, [upper, lower])

    # In a low window the diagram scrolls. Scrolled past the upper control, Tab goes to
    # the lower one alone; scrolled back, it stops at both.
    size = page.viewport_size
    assert size
    page.set_viewport_size({"width": size["width"], "height": 400})
    fit.click()
    page.evaluate(SETTLE)
    # Fit brings both ends into view, even when the upper band is above them.
    ends = figure.locator("[data-demand-end] .topology-node-label")
    expect(ends).to_have_count(2)
    assert ends.evaluate_all("""labels => labels.every(label => {
        const view = label.closest(".topology-viewport").getBoundingClientRect();
        const box = label.getBoundingClientRect();
        return box.width > 0 && box.left >= view.left && box.top >= view.top &&
            box.right <= view.right && box.bottom <= view.bottom;
    })""")
    distance = figure.locator(".topology-viewport").evaluate("view => view.scrollTop")
    if distance:
        wheel_diagram(page, figure, -distance)
    expect(upper).to_have_attribute("tabindex", "0")
    past, room = upper.evaluate(SCROLL_PAST)
    assert 0 < past <= room, (past, room)
    wheel_diagram(page, figure, past)
    expect(upper).to_have_attribute("tabindex", "-1")
    expect(lower).to_have_attribute("tabindex", "0")
    tab_visits(page, figure, [lower])
    wheel_diagram(page, figure, -past)
    expect(upper).to_have_attribute("tabindex", "0")
    tab_visits(page, figure, [upper, lower])
    page.set_viewport_size(size)
    fit.click()
    assert composition(page, figure) == opened


def label_clearance(page: Page) -> None:
    """An edge name has room after a near tie. A wire cannot use a node name's place."""
    result = page.evaluate("""async () => {
        const { rowPlacer } = await import("/static/topology-rows.js");
        const { clipWire } = await import("/static/topology.js");
        const obstacles = [{disc:[50,50,4], node:true, owner:"a"},
            {disc:[70.025,50,4], node:true, owner:"b"}];
        const placer = rowPlacer({width:200, height:100, obstacles, frames:[], fills:[],
            lines:[{id:"w", points:[[70,50],[150,50]], highlighted:true}]});
        const ink = {left:-3, right:3, top:-4, bottom:4};
        const name = placer.place({kind:"node", owner:"a", center:[50,50], ink,
            end:true, slots:[[60,50],[35,50]]});
        const wire = placer.place({kind:"wire", id:"w", required:true, ink,
            slots:[[85,44],[110,32]]});
        const peak = rowPlacer({width:200, height:100, obstacles, frames:[], fills:[],
            lines:[{id:"w", points:[[45,68],[150,68]]}]});
        const percent = peak.place({kind:"wire", id:"w", peak:{from:"start", to:"end"},
            required:true, ink, slots:[[70,37],[90,50],[120,44]]});
        const {paths} = clipWire([[0,0],[32,0],[64,0],[96,0]], [.5], .5);
        return [name.x, wire.x, percent.x, (paths[1][0][0] - paths[0].at(-1)[0]) * .5];
    }""")
    name, wire, percent, gap = result
    assert percent == 120, percent
    assert (name, wire) == (35, 110)
    assert gap >= 11.99


def peak_labels(page: Page) -> None:
    """Compare exact shares before rounding. A tie keeps the first direction."""
    result = page.evaluate("""async () => {
        const { projectDrawing } = await import("/static/topology.js");
        const direction = ["link", "b", "a"], wire = ["link", "a", "b"];
        const view = { nodes: [], physical: [], wires: [{ identity: wire,
            directions: [wire, direction].map(identity => ({identity})) }] };
        const peak = (...values) => projectDrawing(view, null, {status:"observed",
            value: values.map((exact, i) => ({ direction: i ? wire : direction, wire,
                utilization: {status:"observed", value: {exact}}, amount: {exact} }))
        }).logical.peak;
        return [peak(), peak("0/1"), peak("1/3", "2/6"),
            peak("1/2", "50000000000000001/100000000000000000")];
    }""")
    zero, empty, tied, close = result
    assert zero is empty is None
    assert tied["ties"] == 2 and tied["direction"] == ["link", "b", "a"]
    assert tied["percent"] == "33.3%"
    assert close["ties"] == 1 and close["direction"] == ["link", "a", "b"]


def publish_dense_rows(project: Path) -> Path:
    """All 72 wires between two tiers, each affected in the one failure case."""
    project.mkdir()
    lines = [
        "units: {rate: Gb/s, resolution: 1}",
        "network:",
        "  nodes:",
        "    u: {count: 9, attrs: {tier: 2}}",
        "    v: {count: 8, attrs: {tier: 1}}",
        "  links:",
        "    line: {ends: [u, v], capacity: 20}",
        "domains:",
        "  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}",
        "demands:",
        "  across: {source: 'u[1]', destination: 'v[1]', rate: 3}",
        "failures:",
        "  cut: {links: line, effect: drop, any: all}",
        "questions:",
        "  reach: {type: placement, demands: across, failures: cut}",
    ]
    source = project / "dense.yaml"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    publication = project / "dense.run.json"
    job = ModelJob("dense-rows", source, publication, workers=1, timeout=30)
    run_jobs((job,), inputs=(source,))
    assert read_run(publication).status == "completed"
    return publication


# Each wire with its full name, the text it shows on the canvas or null, and whether it
# is drawn as selected.
WIRE_TEXTS = """figure => {
    const canvas = figure.querySelector(".topology-canvas").getBoundingClientRect();
    return [...figure.querySelectorAll("[data-object-id^='[\\"wire\\"']")].map(group => {
        const text = group.querySelector(".topology-label");
        const box = text.getBoundingClientRect();
        const shown = !text.hasAttribute("data-label-hidden") && box.width > 0 &&
            box.left >= canvas.left && box.right <= canvas.right &&
            box.top >= canvas.top && box.bottom <= canvas.bottom;
        return [group.dataset.objectId, group.querySelector(":scope > title").textContent,
            shown ? text.textContent : null, group.hasAttribute("data-selected")];
    });
}"""


def selected_wire_names(page: Page) -> None:
    """A tight wire keeps its tone, leads to both ends and is named below the diagram."""
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    figure = explorer.locator('figure[data-layer="logical"]')
    picker = page.get_by_role("combobox", name="Topology objects", exact=True)

    def names() -> dict[str, tuple[str, str | None, bool]]:
        page.evaluate(SETTLE)
        return {item: tuple(rest) for item, *rest in figure.evaluate(WIRE_TEXTS)}

    # Drop affects every wire. No direction is down and there are over eight causes.
    cut = explorer.get_by_role("radio", name=re.compile(r"^Case 1 · "))
    cut.press("Space")
    expect(cut).to_be_checked()
    for width, height in ((1440, 900), (1024, 768)):
        page.set_viewport_size({"width": width, "height": height})
        explorer.get_by_role("button", name="All nodes", exact=True).click()
        figure.get_by_role("button", name="Fit topology", exact=True).click()
        # The selection from the previous width survives Fit. Start each check on a node.
        picker.select_option(value='["node","u[1]"]')
        plain = names()
        unnamed = [item for item, (name, text, _) in plain.items() if name != text]
        assert len(plain) == len(unnamed) == 72, (width, unnamed)
        expect(figure.locator(".topology-cut")).to_have_count(0)
        expect(figure.locator('[data-tone="failed"] .topology-hit')).to_have_count(72)
        answer = explorer.locator(".case-cause-row")
        expect(answer.locator("summary")).to_have_text(
            ["72 causes", "Affected links · 72 with other effects"]
        )
        expect(
            figure.get_by_text("both directions · 72 other · 72 causes", exact=True)
        ).to_be_visible()
        choice = explorer.locator(".topology-choice")
        before = figure.locator(".topology-node").evaluate_all(
            "nodes => nodes.map(n => [n.cx.baseVal.value, n.cy.baseVal.value])"
        )
        for item in (*unnamed[:4], unnamed[35], unnamed[-1], unnamed[0]):
            picker.select_option(value=item)
            wire = figure.locator(f"[data-object-id={json.dumps(item)}]")
            expect(wire).to_have_attribute("data-selected", "")
            found = names()
            name, text, _ = found[item]
            if item in (unnamed[0], unnamed[-1]):
                assert text == name, (width, name, text)
            elif item == unnamed[35]:
                assert text is None, (width, name, text)
            expect(choice).to_be_visible()
            expect(choice).to_have_attribute("data-ref", item)
            expect(choice).to_have_text(name)
            assert wire.evaluate("""group => {
                const shown = group.querySelector(".topology-wire");
                const clear = group.querySelector(".topology-clearance");
                const other = group.parentNode.querySelector("[data-tone=failed]:not([data-selected]) .topology-wire");
                return clear && clear.getAttribute("d") === shown.getAttribute("d") &&
                    parseFloat(getComputedStyle(clear).strokeWidth) > parseFloat(getComputedStyle(shown).strokeWidth) &&
                    getComputedStyle(shown).stroke === getComputedStyle(other).stroke &&
                    getComputedStyle(shown).opacity === "1" &&
                    ![...group.parentNode.querySelectorAll(".topology-hit")].some(
                        line => !group.contains(line) && (group.compareDocumentPosition(line) & 4));
            }""")
            ends = figure.locator("[data-picked-end] > title").all_text_contents()
            assert sorted(ends) == sorted(json.loads(item)[2:])
            assert before == figure.locator(".topology-node").evaluate_all(
                "nodes => nodes.map(n => [n.cx.baseVal.value, n.cy.baseVal.value])"
            )
            assert [key for key, (_, _, chosen) in found.items() if chosen] == [item]


def declared_rows_names(page: Page) -> None:
    """Names stay reachable, frames keep their members and labels return on a new show.

    Starts where declared_rows ends, every band open after Fit, and ends there too.
    """
    figure = page.locator('figure[data-layer="logical"]')
    fit = figure.get_by_role("button", name="Fit topology", exact=True)
    opened = composition(page, figure)
    assert opened["texts"] and not opened["banded"], opened
    tier_names(page, figure, set())
    frames_hold_members(figure)

    # The wires of each complete block, by the families of their ends.
    banded = set().union(*(block_wires(figure, block) for block in BLOCKS))
    assert len(banded) == sum(TIERS[a][1] * TIERS[b][1] for a, b in BLOCKS), banded

    # The keyboard closes both: Tab reaches each control after the canvas, Enter and
    # Space close it again and the focus stays on it.
    upper, lower = (band_control(figure, *block) for block in BLOCKS)
    figure.get_by_role("group", name=re.compile(r"^Logical topology\.")).focus()
    for control, key in ((upper, "Enter"), (lower, " ")):
        page.keyboard.press("Tab")
        expect(control).to_be_focused()
        for index, other in enumerate((upper, lower)):
            expect(band_mark(figure, index)).to_be_visible(visible=other is control)
        page.keyboard.press(key)
        expect(control).to_have_attribute("aria-expanded", "false")
        expect(control).to_be_focused()
    fit.click()
    closed = composition(page, figure)
    assert set(closed["banded"]) == banded, closed["banded"]
    tier_names(page, figure, banded)
    frames_hold_members(figure)

    # A new show after a zoom repeats the placement; Fit brings back the same labels.
    plane = figure.locator('g[data-plane="logical"]')
    fitted = plane.get_attribute("transform")
    figure.get_by_role("button", name="Zoom in", exact=True).click()
    expect(plane).not_to_have_attribute("transform", fitted or "")
    fit.click()
    expect(plane).to_have_attribute("transform", fitted or "")
    assert composition(page, figure) == closed

    # The pointer and Enter open them again to the same composition.
    upper.click()
    lower.focus()
    page.keyboard.press("Enter")
    expect(lower).to_be_focused()
    for control in (upper, lower):
        expect(control).to_have_attribute("aria-expanded", "true")
    fit.click()
    assert composition(page, figure) == opened
    # Last, since reaching an object may scroll the page: every drawn wire and node,
    # its text shown or hidden, takes the pointer itself.
    for item, _, _ in figure.evaluate(OBJECT_NAMES):
        hover_object(page, figure.locator(f"[data-object-id={json.dumps(item)}]"))


def band_actions(page: Page) -> None:
    """A drag from a fill pans, a selected node keeps its wires over its closed band and
    a focused control keeps the focus across a new width.

    Starts where declared_rows_names ends, every band open.
    """
    figure = page.locator('figure[data-layer="logical"]')
    fit = figure.get_by_role("button", name="Fit topology", exact=True)
    plane = figure.locator('g[data-plane="logical"]')
    upper = band_control(figure, *BLOCKS[0])
    upper.focus()
    page.keyboard.press("Enter")
    expect(upper).to_have_attribute("aria-expanded", "false")

    # A drag that starts on the closed fill moves the camera and leaves the band closed.
    fitted = plane.get_attribute("transform")
    box = figure.locator(".topology-band-fill").first.bounding_box()
    assert box
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 40, y, steps=4)
    page.mouse.up()
    expect(plane).not_to_have_attribute("transform", fitted or "")
    expect(upper).to_have_attribute("aria-expanded", "false")
    fit.click()
    expect(plane).to_have_attribute("transform", fitted or "")

    # The selected node keeps its own wires of the closed block drawn; the rest hide.
    node = glyph(page, "logical", "node", "top[1]")
    point = node.evaluate(OBJECT_POINT)
    assert point
    page.mouse.click(point["x"], point["y"])
    expect(node).to_have_attribute("data-selected", "")
    block = block_wires(figure, BLOCKS[0])
    own = {item for item in block if "top[1]" in json.loads(item)[2:]}
    assert len(own) == TIERS["mid"][1], own
    assert banded_wires(figure) == block - own
    # The control opens and, pressed again where it now shows its first line, closes the
    # band; the selection and the same wires stay.
    upper.click()
    expect(upper).to_have_attribute("aria-expanded", "true")
    assert not banded_wires(figure)
    control_shows(upper, 1)
    upper.click()
    expect(upper).to_have_attribute("aria-expanded", "false")
    expect(node).to_have_attribute("data-selected", "")
    assert banded_wires(figure) == block - own

    # A new width lays the rows out again (1280 px wide at the start, then 1024): the
    # control drawn anew takes the focus back with its state, and Enter still opens it.
    upper.focus()
    drawn = upper.element_handle()
    size = page.viewport_size
    assert size and size["width"] == 1280, size
    page.set_viewport_size({"width": 1024, "height": size["height"]})
    page.wait_for_function("control => !control.isConnected", arg=drawn)
    expect(upper).to_be_focused()
    expect(upper).to_have_attribute("aria-expanded", "false")
    expect(node).to_have_attribute("data-selected", "")
    page.keyboard.press("Enter")
    expect(upper).to_have_attribute("aria-expanded", "true")
    page.set_viewport_size(size)


PODS, PLANES = 4, 2


def publish_spine_failure(project: Path) -> Path:
    """Two planes. One loses a spine beside the busiest surviving link."""
    project.mkdir()
    source = project / "spine.yaml"
    source.write_text(
        """units: {rate: Gb/s, resolution: 1}
network:
  nodes:
    plane:
      count: 2
      nodes:
        leaf: {count: 4, attrs: {role: leaf}}
        spine: {count: 2, attrs: {role: spine}}
      links:
        fabric: {ends: [leaf, spine], capacity: 200}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  a: {source: 'plane[1]/leaf[1]', destination: 'plane[1]/leaf[4]', rate: 400}
  b: {source: 'plane[2]/leaf[1]', destination: 'plane[2]/leaf[4]', rate: 400}
failures:
  cut: {nodes: 'plane[1]/spine[1]'}
questions:
  reach: {type: placement, demands: '**', failures: cut}
""",
        encoding="utf-8",
    )
    publication = project / "spine.run.json"
    job = ModelJob(
        "spine",
        source,
        publication,
        outputs=StaticSelection(loads=True),
        workers=1,
        timeout=30,
    )
    run_jobs((job,), inputs=(source,))
    assert read_run(publication).status == "completed"
    return publication


def visible_cuts(page: Page) -> None:
    """No later white stroke may cover a cross on another wire."""
    cut = page.get_by_role("radio", name=re.compile(r"^Case 1 · "))
    cut.press("Space")
    expect(cut).to_be_checked()
    figure = page.locator('figure[data-layer="logical"]')
    expect(figure.locator(".topology-cut")).to_have_count(4)
    for width, height in ((1440, 900), (1024, 768)):
        page.set_viewport_size({"width": width, "height": height})
        figure.get_by_role("button", name="Fit topology", exact=True).click()
        page.evaluate(SETTLE)
        expect(
            figure.locator("[data-answer-line] .topology-wire").first
        ).to_be_visible()
        covered = figure.evaluate("""figure => {
            const cuts = [...figure.querySelectorAll(".topology-cut")];
            for (const stroke of figure.querySelectorAll(".topology-clearance")) {
                const matrix = stroke.getScreenCTM();
                for (const cross of cuts) {
                    if (stroke.closest("[data-object-id]").contains(cross) ||
                        !(cross.compareDocumentPosition(stroke) & Node.DOCUMENT_POSITION_FOLLOWING)) continue;
                    const {x,y,width,height} = cross.getBoundingClientRect();
                    for (let i = 0, end = stroke.getTotalLength(); i <= end; i += 1 / Math.hypot(matrix.a, matrix.b)) {
                        const p = stroke.getPointAtLength(i).matrixTransform(matrix);
                        if (Math.hypot(p.x - x - width / 2, p.y - y - height / 2) < 6)
                            return cross.closest("[data-object-id]").dataset.objectId;
                    }
                }
            }
        }""")
        assert covered is None, (width, covered)


def print_fitted_frame(page: Page, margin: str) -> None:
    """Cross the responsive breakpoint on paper without redrawing the fitted scene."""
    page.evaluate(SETTLE)
    page.evaluate("""() => {
        function drawing(printing = false) {
            return [...document.querySelectorAll(".topology-canvas")].filter(c => c.clientWidth).map(c => {
                const {x, y, width, height} = c.firstElementChild.getBBox();
                const box = printing ? c.viewBox.baseVal : {width: c.clientWidth, height: c.clientHeight};
                const planes = [...c.querySelectorAll("[data-plane]")].map(g => g.dataset.plane);
                return [planes, box.width, box.height, x, y, x + width, y + height];
            });
        }
        window.screenFrame = drawing();
        window.paperFrame = null;
        matchMedia("print").addEventListener("change", () => {
            window.paperFrame = drawing(true);
        }, {once: true});
        window.addEventListener("afterprint", () => {
            window.restoredFrame = drawing();
        }, {once: true});
    }""")
    page.pdf(format="A4", margin={"left": margin, "right": margin})
    screen, paper, restored = page.evaluate("[screenFrame, paperFrame, restoredFrame]")
    assert paper and [p[:3] for p in paper] == [s[:3] for s in screen], (screen, paper)
    for layer, width, height, left, top, right, bottom in paper:
        assert 0 <= left < right <= width and 0 <= top < bottom <= height, (
            layer,
            paper,
        )
    assert restored == screen


def printed_objects(page: Page) -> dict[str, str]:
    """Collect full names during Chromium printing and check the screen is restored."""
    pins = page.get_by_role("list", name="Pinned objects")
    before = pins.inner_text()
    page.evaluate("""() => window.addEventListener("beforeprint", () => {
        window.printedRows = [...document.querySelectorAll(".topology-print li")].map(
            row => [row.dataset.ref, row.querySelector("strong").textContent]);
    }, {once: true})""")
    page.pdf(format="A4")
    rows = page.evaluate("window.printedRows")
    assert len(rows) == len(dict(rows))
    expect(page.locator(".topology-print, .topology-canvas[viewBox]")).to_have_count(0)
    assert pins.inner_text() == before
    return dict(rows)


def pinned_objects(page: Page) -> None:
    """Start on the spine failure. Names are shared, so the ends identify a wire."""
    panel = page.get_by_role("region", name="Case explorer", exact=True)
    figure = panel.locator('figure[data-layer="logical"]')
    canvas = figure.locator("svg.topology-canvas")
    pins = panel.get_by_role("list", name="Pinned objects")
    rows = pins.get_by_role("listitem")
    tip = panel.get_by_role("tooltip")
    ends = ("plane[1]/leaf[2]", "plane[1]/spine[1]")
    identity = ("wire", "plane[1]/fabric", *ends)
    key = json.dumps(identity, separators=(",", ":"))
    wire = glyph(page, "logical", *identity)
    left = panel.locator(f".case-cause-row [data-ref={json.dumps(key)}]").first
    geometry = """figure => [...figure.querySelectorAll(".topology-node")].map(
        node => [node.cx.baseVal.value, node.cy.baseVal.value])"""
    page.set_viewport_size({"width": 1440, "height": 900})
    page.evaluate(SETTLE)
    before = figure.evaluate(geometry)
    left.hover()
    expect(wire).to_have_attribute("data-inspected", "")
    expect(tip).to_contain_text("domain / net")
    expect(tip).to_contain_text("0 Gb/s")
    for end in ends:
        expect(tip).to_contain_text(end)
    page.mouse.move(0, 0)
    canvas.press("Enter")
    objects = figure.locator("[data-object-id]:not([data-band-hidden])")
    for _ in range(objects.count()):
        if wire.evaluate("g => g === document.activeElement"):
            break
        page.keyboard.press("ArrowRight")
    expect(wire).to_be_focused()
    expect(left).to_have_attribute("data-inspected", "")
    expect(tip).to_contain_text("down")
    page.keyboard.press("Escape")
    expect(canvas).to_be_focused()
    expect(tip).to_be_hidden()
    wire.press("Enter")
    expect(rows).to_have_count(1)
    expect(rows.first).to_have_attribute("data-ref", key)
    expect(rows.first).to_contain_text("down")
    assert before == figure.evaluate(geometry)
    canvas.press("Enter")
    expect(wire).to_be_focused()
    page.keyboard.press("Escape")
    expect(canvas).to_be_focused()
    expect(wire).to_have_attribute("data-selected", "")
    # A pointer over a healthy line must leave every failure opaque.
    peak = glyph(
        page, "logical", "wire", identity[1], "plane[1]/leaf[1]", "plane[1]/spine[2]"
    )
    point = peak.evaluate(OBJECT_POINT)
    assert point
    page.mouse.move(point["x"], point["y"])
    expect(peak).to_have_attribute("data-inspected", "")
    expect(wire.locator(".topology-wire").first).to_have_css("opacity", "1")
    assert before == figure.evaluate(geometry)
    page.mouse.move(0, 0)

    healthy = panel.get_by_role("radio", name="Case 0 · No failure", exact=True)
    healthy.press("Space")
    expect(healthy).to_be_checked()
    expect(rows.first).to_have_attribute("data-ref", key)
    expect(rows.first).to_contain_text("up")
    expect(rows.first).not_to_contain_text("down")
    search = panel.get_by_role("searchbox", name="Find topology objects", exact=True)
    picker = panel.get_by_role("combobox", name="Topology objects", exact=True)
    for term in identity[1:]:
        search.fill(term)
        assert key in picker.evaluate("s => [...s.options].map(o => o.value)")
    picker.select_option(value=key)
    expect(wire).to_have_attribute("data-selected", "")
    expect(rows).to_have_count(1)
    for i in range(1, 5):
        node = glyph(page, "logical", "node", f"plane[1]/leaf[{i}]")
        node.locator("circle.topology-node").tap()
        expect(rows.first).to_contain_text(f"plane[1]/leaf[{i}]")
    expect(rows).to_have_count(5)
    page.evaluate(SETTLE)
    assert pins.evaluate("""list => {
        const height = [...list.children].slice(0,3).reduce((n,item) => n + item.offsetHeight, 0);
        return Math.abs(list.clientHeight - height) < 2 && list.scrollHeight > list.clientHeight;
    }""")
    saved = printed_objects(page)
    assert len(saved) == 5 and saved[key] == "plane[1]/fabric · " + " ↔ ".join(ends)
    cut = panel.get_by_role("radio", name=re.compile(r"^Case 1 · "))
    cut.press("Space")
    expect(rows.last).to_contain_text("down")
    affected = printed_objects(page)
    assert len(affected) == 9
    assert affected.items() >= saved.items()
    assert affected['["node","plane[1]/spine[1]"]'] == "plane[1]/spine[1]"
    for i in range(1, 5):
        leaf = f"plane[1]/leaf[{i}]"
        ref = json.dumps([*identity[:2], leaf, ends[1]], separators=(",", ":"))
        assert affected[ref] == f"{identity[1]} · {leaf} ↔ {ends[1]}"
    healthy.press("Space")
    expect(rows.last).to_contain_text("up")
    rows.first.locator(".action").click()
    expect(rows).to_have_count(4)
    rows.last.locator(".object-link").click()
    expect(wire).to_have_attribute("data-selected", "")
    expect(rows.first).to_have_attribute("data-ref", key)
    expect(rows).to_have_count(4)


def scroll_to_object(page: Page) -> None:
    """An arrow that scrolls the viewport must not dismiss the new tooltip."""
    page.set_viewport_size({"width": 1024, "height": 400})
    figure = page.locator('figure[data-layer="logical"]')
    viewport = figure.locator(".topology-viewport")
    figure.locator("svg.topology-canvas").press("Enter")
    page.evaluate(SETTLE)
    for _ in range(figure.locator("[data-object-id]").count()):
        before = viewport.evaluate("v => v.scrollTop")
        page.keyboard.press("ArrowRight")
        page.evaluate(SETTLE)
        if viewport.evaluate("v => v.scrollTop") != before:
            obj = figure.locator("[data-object-id]:focus")
            expect(obj).to_have_attribute("data-inspected", "")
            expect(page.get_by_role("tooltip")).to_have_text(
                obj.get_attribute("aria-description") or ""
            )
            page.keyboard.press("Escape")
            return
    raise AssertionError("Arrow keys did not scroll the diagram")


def inspect_dense_wire(page: Page) -> None:
    """An ordinary wire at Fit must stand out when its row is hovered."""
    page.set_viewport_size({"width": 1440, "height": 900})
    picker = page.get_by_role("combobox", name="Topology objects", exact=True)
    picker.select_option(value='["wire","uplink","hub","spoke[9]"]')
    picker.select_option(value='["node","spoke[14]"]')
    wire = glyph(page, "logical", "wire", "uplink", "hub", "spoke[9]")
    stroke = wire.locator(".topology-wire").first
    expect(stroke).to_have_css("stroke-width", "1px")
    row = page.locator(".topology-pins li").filter(has_text="spoke[9]")
    row.scroll_into_view_if_needed()
    page.evaluate(SETTLE)
    row.hover()
    expect(stroke).to_have_css("stroke-width", "5px")
    expect(stroke).to_have_css("opacity", "1")
    page.mouse.move(0, 0)


def publish_circuits(project: Path) -> Path:
    """Loss of two circuits leaves the third one up."""
    project.mkdir()
    source = project / "circuits.yaml"
    source.write_text(
        """units: {rate: Gb/s, resolution: 1}
physical:
  West: {}
  East: {}
  red: {ends: [West, East]}
  blue: {ends: [West, East]}
network:
  nodes: {A: {location: West}, B: {location: East}}
  links: {wire: {ends: [A, B], capacity: 9, via: {red: 2, blue: 1}}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  d: {source: A, destination: B, rate: 1}
failures:
  cut: {physical: red}
questions:
  probe: {type: placement, demands: d, failures: cut}
""",
        encoding="utf-8",
    )
    publication = project / "circuits.run.json"
    job = ModelJob("circuits", source, publication, workers=1, timeout=30)
    run_jobs((job,), inputs=(source,))
    assert read_run(publication).status == "completed"
    return publication


def inspect_circuits(page: Page) -> None:
    page.get_by_role("radio", name=re.compile(r"^Case 1 · ")).press("Space")
    wire = glyph(page, "logical", "wire", "wire", "A", "B")
    expect(wire).to_have_attribute("data-tone", "failed")
    wire.focus()
    tip = page.get_by_role("tooltip")
    expect(tip).to_contain_text("up")
    expect(tip).to_contain_text("Circuits down · red · 2")
    wire.press("Enter")
    expect(page.get_by_role("list", name="Pinned objects")).to_contain_text(
        "Circuits down · red · 2"
    )
    print_fitted_frame(page, "1cm")
    assert printed_objects(page) == {
        '["wire","wire","A","B"]': "wire · A ↔ B",
        '["physical","red"]': "red · West ↔ East",
    }


def publish_group_overview(project: Path) -> Path:
    """Four pods and two planes in two places: 64 links, shown in full as an overview."""
    project.mkdir()
    lines = [
        "units: {rate: Gb/s, resolution: 1}",
        "physical: {hall: {}, core: {}}",
        "network:",
        "  nodes:",
        "    pod:",
        f"      count: {PODS}",
        "      nodes:",
        "        leaf: {count: 4, attrs: {role: leaf, tier: 1}}",
        "        spine: {count: 2, attrs: {role: spine, tier: 2}}",
        "      links:",
        "        fabric: {ends: [leaf, spine], capacity: 100}",
        "    plane:",
        f"      count: {PLANES}",
        "      nodes:",
        "        super: {count: 4, attrs: {role: super, tier: 3}}",
        "  links:",
        *(
            f"    up{plane}: {{ends: ['pod/spine[{plane}]', 'plane[{plane}]/super'], "
            "capacity: 100}"
            for plane in range(1, PLANES + 1)
        ),
        "rules:",
        "  - {nodes: pod, set: {location: /hall}}",
        "  - {nodes: plane, set: {location: /core}}",
        "domains:",
        "  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}",
        "demands:",
        "  across: {source: 'pod[1]/leaf[1]', destination: 'pod[4]/leaf[4]', rate: 1}",
        "failures:",
        "  cut: {nodes: 'pod[1]/spine[1]'}",
        "questions:",
        "  reach: {type: placement, demands: across, failures: cut}",
    ]
    source = project / "pods.yaml"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    publication = project / "pods.run.json"
    job = ModelJob("group-overview", source, publication, workers=1, timeout=30)
    run_jobs((job,), inputs=(source,))
    record = read_run(publication)
    assert record.status == "completed" and record.model is not None
    assert len(record.model.links) == 64
    return publication


# The camera of the drawing and the outlines of its signs, in document order.
PLATES = """figure => [
    figure.querySelector('g[data-plane="logical"]').getAttribute("transform"),
    ...[...figure.querySelectorAll(".topology-plate")].map(plate => plate.getAttribute("d")),
]"""


# The signs higher than their rows of 16 px, the texts and one of dots, with 4 px over and
# under them. A text is 15 px high, which gives the scale of the drawing.
LOOSE_SIGNS = """figure => [...figure.querySelectorAll(".topology-sign")].filter(sign => {
    const texts = [...sign.querySelectorAll('text:not([data-tone="mark"])')];
    const unit = texts[0].getBoundingClientRect().height / 15;
    const plate = sign.querySelector(".topology-plate").getBoundingClientRect();
    return plate.height > ((texts.length + 1) * 16 + 8 + 4) * unit;
}).map(sign => sign.textContent)"""


# The captions of summary lines that do not stand nearest their own line.
STRAY_CAPTIONS = """figure => {
    const drawn = [...figure.querySelectorAll(".topology-line")];
    const lines = drawn.map(line => {
        const path = line.querySelector(".topology-hit"), matrix = path.getScreenCTM();
        const length = path.getTotalLength();
        const points = Array.from({ length: 201 }, (_, i) =>
            path.getPointAtLength(length * i / 200).matrixTransform(matrix));
        const box = line.querySelector(".topology-line-text").getBoundingClientRect();
        return { name: line.getAttribute("aria-label"), points, box };
    });
    const gap = (box, points) => Math.min(...points.map(({ x, y }) => Math.hypot(
        Math.max(0, box.left - x, x - box.right), Math.max(0, box.top - y, y - box.bottom))));
    return lines.filter(({ box, points }) => lines.some(other =>
        other.points !== points && gap(box, other.points) <= gap(box, points)))
        .map(({ name }) => name);
}"""


def sign_button(figure: Locator, name: str) -> Locator:
    """The part of a sign that opens its list; its name starts with the heading."""
    return figure.get_by_role("button", name=re.compile(f"^{re.escape(name)}, "))


def shown_links(figure: Locator) -> int:
    """The links that the signs, the lines or their closed band and the wires stand for."""
    texts = figure.locator(".topology-sign").all_text_contents()
    inside = [re.search(r"(\d+) links? inside", text) for text in texts]
    closed = figure.get_by_role("button", name=re.compile(r"^Show lines: "))
    if closed.count():
        # Every line of this model is in the one band, those drawn over it included.
        says = figure.get_by_role("button", name=re.compile(r"^Group band: "))
        lines = [says.get_attribute("aria-label") or ""]
        between = [re.search(r", (\d+) links(?:,|$)", text) for text in lines]
    else:
        lines = figure.locator(".topology-line-text").all_text_contents()
        between = [re.search(r"(\d+) links?", text) for text in lines]
    assert all(inside) and all(between), (texts, lines)
    drawn = [
        item
        for item, _, _ in figure.evaluate(OBJECT_NAMES)
        if json.loads(item)[0] == "wire"
    ]
    return sum(int(found[1]) for found in [*inside, *between] if found) + len(drawn)


def group_overview(page: Page) -> None:
    """A full frame of 64 links opens as signs with lists, and opens and folds in place."""
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    details = explorer.get_by_role("complementary", name="Case details", exact=True)
    figure = page.locator('figure[data-layer="logical"]')
    canvas = figure.get_by_role("group", name=re.compile(r"^Logical topology\."))
    signs = figure.locator(".topology-sign")
    nodes = figure.locator("circle.topology-node")
    heading = "pod[2] (6)"
    groups = PODS + PLANES
    open_healthy(page)
    expect(signs).to_have_count(groups)
    expect(nodes).to_have_count(0)
    # Four links join every pod and plane, so one band stands for the eight lines, which
    # are not drawn and take no room: a sign is as high as its own texts and dots.
    lines = figure.locator(".topology-line")
    expect(lines).to_have_count(0)
    expect(
        figure.get_by_role("button", name=re.compile(r"^Group band: "))
    ).to_have_attribute(
        "aria-label",
        f"Group band: {PODS} × {PLANES} groups, all 8 pairs, 4 links each, 32 links, "
        "load not requested",
    )
    assert shown_links(figure) == 64
    assert figure.evaluate(LOOSE_SIGNS) == []
    expect(sign_button(figure, "pod[1] (6)")).to_have_attribute(
        "aria-label", re.compile(r", S\b")
    )
    expect(sign_button(figure, "pod[4] (6)")).to_have_attribute(
        "aria-label", re.compile(r", D\b")
    )
    # From here on, only the choice of a case reads one.
    cases: list[Request] = []
    page.on(
        "request",
        lambda request: cases.append(request)
        if urlsplit(request.url).path == "/api/v1/case"
        else None,
    )

    # The cut of a spine takes its links down: the groups stay folded and the line with
    # an effect is drawn over the band.
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", case_index=1)
    ):
        explorer.get_by_role("group", name="Case", exact=True).get_by_role(
            "radio", name=re.compile(r"^Case 1 ")
        ).press("Space")
    expect(sign_button(figure, "pod[1] (6)")).to_have_attribute(
        "aria-label", re.compile(r"4 links down, 1 node down, .*cause 1")
    )
    expect(signs).to_have_count(groups)
    expect(lines).to_have_count(1)
    expect(lines).to_have_attribute(
        "aria-label", re.compile(r"^plane\[1\] \(4\) ↔ pod\[1\] \(6\): 4 links, 4 down")
    )
    assert shown_links(figure) == 64
    title = sign_button(figure, "pod[1] (6)").locator("title")
    about = title.evaluate("title => title.textContent")
    assert "leaf 4, spine 2 · tiers 1–2 · tier 1: 4, tier 2: 2" in about, about
    closed = figure.evaluate(PLATES)
    toggle = figure.get_by_role("button", name=re.compile(r"^Show lines: "))
    toggle.press("Enter")
    expect(lines).to_have_count(PODS * PLANES)
    expect(lines.locator(".topology-line-text")).to_have_text(
        [re.compile(r"^4 links(, 4 down)?$")] * (PODS * PLANES)
    )
    assert shown_links(figure) == 64
    assert figure.evaluate(STRAY_CAPTIONS) == []
    # A line whose band closes under its open list leaves the focus to that band.
    listed = explorer.get_by_role("region", name="Diagram list", exact=True)
    pair = figure.get_by_role(
        "button", name=re.compile(r"^plane\[2\] \(4\) ↔ pod\[3\] \(6\): ")
    )
    pair.press("Enter")
    expect(listed).to_be_visible()
    toggle = figure.get_by_role("button", name=re.compile(r"^Hide lines: "))
    toggle.press("Enter")
    expect(lines).to_have_count(1)
    assert figure.evaluate(PLATES) == closed
    expect(
        figure.get_by_role("button", name=re.compile(r"^Show lines: "))
    ).to_be_focused()
    listed.get_by_role("button", name="Close list", exact=True).press("Escape")
    expect(listed).to_be_hidden()
    expect(figure.locator('[role="button"][data-list^="band:"]')).to_be_focused()

    # Tab from the canvas reaches every control once, each in sight.
    controls = canvas.locator('[role="button"][tabindex="0"]')
    names = controls.evaluate_all("all => all.map(e => e.getAttribute('aria-label'))")
    # Two controls of each sign, two of the band and the one drawn line.
    assert len(names) == 2 * groups + 2 + 1, names
    canvas.focus()
    for name in names:
        page.keyboard.press("Tab")
        focused = page.locator(":focus")
        expect(focused).to_have_attribute("aria-label", name)
        page.evaluate(SETTLE)
        assert focused.evaluate(IN_WINDOW), name

    # Enter on a sign opens the list of its nodes and links beside the unmoved diagram;
    # the filter reads it again and Escape returns to the sign.
    pod1 = {"holder": "pod[1]", "family": None, "site": "hall"}
    folded = figure.evaluate(PLATES)
    sign = sign_button(figure, "pod[1] (6)")
    with page.expect_response(
        lambda reply: inspection_reply(reply, "objects", group=pod1, offset=0)
    ) as members:
        sign.press("Enter")
    assert members.value.json()["total"] == 6
    expect(listed.get_by_role("heading", name="pod[1] (6)", exact=True)).to_be_focused()
    expect(
        listed.get_by_role("list", name="Nodes", exact=True).get_by_role("listitem")
    ).to_have_count(6)
    inside = listed.get_by_role("list", name="Links inside", exact=True)
    expect(inside.get_by_role("listitem")).to_have_count(8)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "objects", ends=[pod1, pod1], down=True)
    ):
        listed.get_by_role("button", name="Down links", exact=True).press("Enter")
    expect(inside.get_by_role("listitem")).to_have_count(4)
    assert figure.evaluate(PLATES) == folded
    # The list also opens and folds its whole group.
    whole = listed.get_by_role("button", name="Expand group pod[1] (6)", exact=True)
    whole.press("Enter")
    expect(signs).to_have_count(groups - 1)
    whole = listed.get_by_role("button", name="Collapse group pod[1] (6)", exact=True)
    expect(whole).to_be_focused()
    whole.press("Enter")
    expect(signs).to_have_count(groups)
    assert figure.evaluate(PLATES) == folded
    page.keyboard.press("Escape")
    expect(listed).to_be_hidden()
    expect(sign).to_be_focused()

    # The control of a sign opens it in place and folds it back to the same drawing.
    figure.get_by_role("button", name=f"Expand {heading}", exact=True).press("Enter")
    collapse = figure.get_by_role("button", name=f"Collapse {heading}", exact=True)
    expect(collapse).to_be_focused()
    page.evaluate(SETTLE)
    assert collapse.evaluate(IN_WINDOW)
    expect(collapse).to_have_attribute("aria-expanded", "true")
    expect(signs).to_have_count(groups - 1)
    expect(nodes).to_have_count(6)
    expect(figure.locator(".topology-frame")).to_have_count(1)
    assert shown_links(figure) == 64
    collapse.press("Space")
    expect(signs).to_have_count(groups)
    assert figure.evaluate(PLATES) == folded

    # A node chosen in the list opens its group, which stays open while it is selected.
    sign_button(figure, "pod[3] (6)").click()
    leaf = {"kind": "node", "id": "pod[3]/leaf[2]"}
    listed.get_by_role("button", name=f"Node: {leaf['id']}", exact=True).press("Enter")
    expect(details.get_by_role("heading", name=leaf["id"], exact=True)).to_be_visible()
    expect(glyph(page, "logical", "node", leaf["id"])).to_have_attribute(
        "data-selected", ""
    )
    expect(signs).to_have_count(groups - 1)
    expect(
        figure.get_by_role("button", name="Collapse pod[3] (6)", exact=True)
    ).to_have_count(0)
    focus = explorer.get_by_role("region", name="Case focus", exact=True)
    raw = copy_case_focus(page, focus)
    assert json.loads(raw)["object"] == leaf
    listed.get_by_role("button", name="Close list", exact=True).click()
    expect(listed).to_be_hidden()
    details.get_by_role("button", name="Clear object selection", exact=True).click()
    expect(signs).to_have_count(groups)

    # All nodes of the same frame and the overview again, then the isometric view, where
    # every sign is joined to its place.
    switch = explorer.get_by_role("group", name="Topology groups", exact=True)
    switch.get_by_role("button", name="All nodes", exact=True).click()
    expect(signs).to_have_count(0)
    expect(nodes).to_have_count(PODS * 6 + PLANES * 4)
    switch.get_by_role("button", name="Group overview", exact=True).click()
    expect(signs).to_have_count(groups)
    assert figure.evaluate(PLATES) == folded
    explorer.get_by_role("button", name="Isometric", exact=True).click()
    connectors = page.locator("figure:not([hidden]) .topology-connector")
    expect(connectors.first).to_be_attached()
    joined = connectors.evaluate_all("all => all.map(line => line.dataset.node)")
    assert len(set(joined)) == groups, joined
    assert len(cases) == 1, [request.url for request in cases]

    # A restored object is the focus of the request: its group stays open once the
    # selection is cleared, and rows are read for the same frame.
    explorer.get_by_role("button", name="Plan", exact=True).click()
    focus.get_by_role("button", name="Restore focus", exact=True).press("Enter")
    focus.get_by_role("textbox", name="Focus text", exact=True).fill(raw)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", focus=leaf)
    ):
        focus.get_by_role("button", name="Apply focus", exact=True).press("Enter")
    expect(focus.get_by_role("status")).to_have_text("Focus restored.")
    expect(signs).to_have_count(groups - 1)
    details.get_by_role("button", name="Clear object selection", exact=True).click()
    expect(details.get_by_role("heading", name=leaf["id"], exact=True)).to_have_count(0)
    expect(signs).to_have_count(groups - 1)
    with page.expect_response(
        lambda reply: inspection_reply(reply, "objects", group=pod1, frame_focus=leaf)
    ):
        sign_button(figure, "pod[1] (6)").press("Enter")


SPOKES = 32
TWINS = ("parallel-ab-1", "parallel-ab-2")


def publish_star(project: Path, *, placed: bool = False) -> Path:
    """One hub with 32 spokes and no tiers, so nothing declares rows.

    A placed star puts the hub and every spoke on a site of its own.
    """
    project.mkdir()
    sites: list[str] = []
    nodes = ["  nodes: {hub: {}, spoke: {count: 32}}"]
    if placed:
        sites = ["physical: {site: {}, branch: {count: 32}}"]
        nodes = [
            "  nodes:",
            "    hub: {location: site}",
            "    spoke: {count: 32}",
            *(
                f"    spoke[{index}]: {{location: '/branch[{index}]'}}"
                for index in range(1, SPOKES + 1)
            ),
        ]
    lines = [
        "units: {rate: Gb/s, resolution: 1}",
        *sites,
        "network:",
        *nodes,
        "  links:",
        "    uplink: {ends: [hub, spoke], capacity: 10}",
        "domains:",
        "  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}",
        "demands:",
        "  across: {source: 'spoke[1]', destination: 'spoke[20]', rate: 1}",
        "questions:",
        "  reach: {type: placement, demands: across}",
    ]
    source = project / "star.yaml"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    publication = project / "star.run.json"
    run_jobs(
        (ModelJob("star", source, publication, workers=1, timeout=30),),
        inputs=(source,),
    )
    record = read_run(publication)
    assert record.status == "completed" and record.model is not None
    assert len(record.model.links) == SPOKES
    return publication


# Unrequested names may be absent. All nodes keep their titles, and the selected node
# and demand ends have their own labels. Check all visible texts against the canvas.
NODE_TEXTS = """figure => {
    const canvas = figure.querySelector(".topology-canvas").getBoundingClientRect();
    let nodes = 0;
    const faults = [], texts = [];
    for (const group of figure.querySelectorAll("[data-object-id]")) {
        const [kind, name] = JSON.parse(group.dataset.objectId);
        if (kind !== "node") continue;
        const text = group.querySelector("text:not([data-label-hidden])");
        nodes++;
        const disc = group.querySelector(".topology-node").getBoundingClientRect();
        if (disc.width < 7.999) faults.push([name, "small", disc.width]);
        if (group.querySelector(":scope > title").textContent !== name) faults.push([name, "title"]);
        if (!text) {
            if (group.matches("[data-demand-end], [data-selected]")) faults.push([name, "missing"]);
            continue;
        }
        if (!text.textContent.endsWith(name)) faults.push([name, text.textContent]);
        const box = text.getBoundingClientRect();
        const cx = disc.x + disc.width / 2, cy = disc.y + disc.height / 2;
        if (Math.hypot(Math.max(box.left - cx, cx - box.right, 0),
            Math.max(box.top - cy, cy - box.bottom, 0)) < disc.width / 2) faults.push([name, "on node"]);
        if (box.left < canvas.left || box.right > canvas.right || box.top < canvas.top ||
            box.bottom > canvas.bottom) faults.push([name, "off canvas"]);
        for (const [other, at] of texts) if (box.left < at.right && at.left < box.right &&
            box.top < at.bottom && at.top < box.bottom) faults.push([name, other]);
        texts.push([name, box]);
    }
    return { faults, nodes };
}"""


def check_star_names(page: Page, figure: Locator, where: object) -> None:
    page.evaluate(SETTLE)
    figure.scroll_into_view_if_needed()
    texts = figure.evaluate(NODE_TEXTS)
    assert texts == {"faults": [], "nodes": SPOKES + 1}, (where, texts)
    expect(figure.locator(".topology-key-list, [class$='-leader']")).to_have_count(0)


def star_names(page: Page, *, placed: bool) -> None:
    """A selected hub and the demand ends keep their labels at both sizes.

    A star without sites has only the plan and no choice of a view.
    """
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    picker = page.get_by_role("combobox", name="Topology objects", exact=True)
    picker.select_option(value='["node","hub"]')
    expect(glyph(page, "logical", "node", "hub")).to_have_attribute("data-selected", "")
    isometric = explorer.get_by_role("button", name="Isometric", exact=True)
    plan = explorer.get_by_role("button", name="Plan", exact=True)
    if not placed:
        expect(isometric).to_have_count(0)

    def check(layer: str) -> None:
        shown = explorer.locator(f'figure[data-layer="{layer}"]:not([hidden])')
        check_star_names(page, shown, (placed, width, layer))
        if placed:
            # One family, even though its leaves are at different sites.
            named = shown.locator(
                ".topology-object:has(.topology-node-label:not([data-label-hidden])) > title"
            ).all_text_contents()
            for begin in (1, 17):
                family = [f"spoke[{i}]" for i in range(begin, begin + 16)]
                have = set(named).intersection(family)
                ends = {family[0], family[-1]} | set(family).intersection({"spoke[20]"})
                assert have in (set(family), ends), (width, layer, have)

    for width, height in ((1440, 900), (1024, 768)):
        page.set_viewport_size({"width": width, "height": height})
        if placed:
            isometric.click()
            check("isometric")
            plan.click()
        check("logical")


def tailed_star(project: Path) -> Path:
    """The placed star with a physical tail from the hub's site to that of each spoke.

    Beside it, pairs.yaml holds nine pairs of nodes without a link between the pairs,
    twins.yaml two parallel links of one pair, and ring.yaml a ring of twelve sites with
    three chords, one of them written from its far end. In spares.yaml two hops of that
    ring have eight links each, every other one written from its far end.
    """
    project.mkdir()
    lines = [
        "units: {rate: Gb/s, resolution: 1}",
        "physical:",
        "  hub-site: {}",
        f"  branch-site: {{count: {SPOKES}}}",
        f"  tail: {{count: {SPOKES}}}",
        "  tail[$i]: {ends: [hub-site, 'branch-site[$i]']}",
        "network:",
        "  nodes:",
        "    hub: {location: hub-site}",
        f"    spoke: {{count: {SPOKES}}}",
        "    spoke[$i]: {location: '/branch-site[$i]'}",
        "  links:",
        "    uplink: {ends: [hub, spoke], capacity: 10}",
        "rules:",
        "- links: uplink",
        f"  expand: {{vars: [{{i: {list(range(1, SPOKES + 1))}}}]}}",
        "  match: {ends: [hub, 'spoke[$i]']}",
        "  set: {via: '/tail[$i]'}",
        "domains:",
        "  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}",
        "demands:",
        "  across: {source: 'spoke[1]', destination: 'spoke[17]', rate: 1}",
        "questions:",
        "  reach: {type: placement, demands: across}",
    ]
    (project / "star.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pairs = [
        "units: {rate: Gb/s, resolution: 1}",
        "physical: {site: {}}",
        "network:",
        "  nodes:",
        "    a: {count: 9, location: site}",
        "    b: {count: 9, location: site}",
        "  links:",
        *(
            f"    pair-{index}: {{ends: ['a[{index}]', 'b[{index}]'], capacity: 10}}"
            for index in range(1, 10)
        ),
    ]
    (project / "pairs.yaml").write_text("\n".join(pairs) + "\n", encoding="utf-8")
    twins = [
        "units: {rate: Gb/s, resolution: 1}",
        "network:",
        "  nodes: {a: {}, b: {}}",
        "  links:",
        *(f"    {name}: {{ends: [a, b], capacity: 10}}" for name in TWINS),
    ]
    (project / "twins.yaml").write_text("\n".join(twins) + "\n", encoding="utf-8")
    hops = [(index, index % 12 + 1) for index in range(1, 13)]
    hops += [(1, 7), (9, 3), (5, 11)]
    ring = [
        "units: {rate: Gb/s, resolution: 1}",
        "physical:",
        "  site: {count: 12}",
        *(f"  duct-{a}-{b}: {{ends: ['site[{a}]', 'site[{b}]']}}" for a, b in hops),
        "network:",
        "  nodes:",
        "    router: {count: 12}",
        "    router[$i]: {location: '/site[$i]'}",
        "  links:",
        *(
            f"    link-{a}-{b}: {{ends: ['router[{a}]', 'router[{b}]'], "
            f"via: duct-{a}-{b}, capacity: 10}}"
            for a, b in hops
        ),
    ]
    (project / "ring.yaml").write_text("\n".join(ring) + "\n", encoding="utf-8")
    for index in range(1, 8):
        for a, b in ((4, 5), (9, 10)):
            ends = f"'router[{a}]', 'router[{b}]'"
            if index % 2:
                ends = f"'router[{b}]', 'router[{a}]'"
            ring.append(
                f"    spare-{index}-{a}-{b}: {{ends: [{ends}], "
                f"via: duct-{a}-{b}, capacity: 10}}"
            )
    (project / "spares.yaml").write_text("\n".join(ring) + "\n", encoding="utf-8")
    return project


def star_preview_names(page: Page) -> None:
    """The physical plan opened first does not cost the isometric view a name.

    In a preview the canvases of the two views differ in proportion. A page keeps its
    layouts, so this one is new.
    """
    page.set_viewport_size({"width": 1024, "height": 768})
    project_files(page).get_by_role("button", name="star.yaml", exact=True).click()
    preview = page.get_by_role("region", name="Source preview", exact=True)
    picker = preview.get_by_role("combobox", name="Topology object", exact=True)
    picker.select_option(value='["node","hub"]')
    for name in ("Physical", "Isometric"):
        preview.get_by_role("button", name=name, exact=True).click()
        figure = preview.locator(f'figure[data-layer="{name.lower()}"]')
        expect(figure).to_be_visible()
        page.evaluate(SETTLE)
    check_star_names(page, figure, "first view")
    figure.get_by_role("button", name="Fit topology", exact=True).click()
    check_star_names(page, figure, "Fit")
    assert printed_objects(page) == {'["node","hub"]': "hub"}


# The places of the logical nodes on the drawing, relative to the first one.
NODE_PLACES = """(figure, isometric) => {
    const at = [...figure.querySelectorAll('[data-plane="logical"] .topology-node')]
        .map(node => [node.cx.baseVal.value, node.cy.baseVal.value])
        .map(([x, y]) => isometric ? [x, y]
            : [Math.sqrt(3) / 2 * (x - y), (x + y) / 2]);
    return at.map(([x, y]) => [x - at[0][0], y - at[0][1]]);
}"""


def sparse_preview_planes(page: Page) -> None:
    """A sparse scene opened in the isometric view is the plan, projected."""
    project_files(page).get_by_role("button", name="pairs.yaml", exact=True).click()
    preview = page.get_by_role("region", name="Source preview", exact=True)
    places = []
    for name, layer in (("Isometric", "isometric"), ("Plan", "logical")):
        preview.get_by_role("button", name=name, exact=True).click()
        if layer == "logical":
            preview.get_by_role("button", name="Logical", exact=True).click()
        figure = preview.locator(f'figure[data-layer="{layer}"]')
        nodes = figure.locator('[data-plane="logical"] .topology-node')
        expect(nodes).to_have_count(18)
        places.append(figure.evaluate(NODE_PLACES, layer == "isometric"))
    for projected, planned in zip(*places, strict=True):
        assert math.dist(projected, planned) < 0.01, places


# The links drawn on each plane and the pairs of them that leave one node in the same
# direction, where one covers the other.
SHARED_RAYS = """figure => [...figure.querySelectorAll("[data-plane]")].map(plane => {
    const links = [...plane.querySelectorAll("[data-object-id]")].flatMap(group => {
        const line = group.querySelector(".topology-wire:not(.topology-arrow)");
        if (!line) return [];
        const ends = [0, line.getTotalLength()].map(at => line.getPointAtLength(at));
        return [{ id: group.dataset.objectId, ways: [ends, ends.toReversed()] }];
    });
    const along = ([a, b], [c, d]) => {
        const [ux, uy, vx, vy] = [b.x - a.x, b.y - a.y, d.x - c.x, d.y - c.y];
        return Math.hypot(a.x - c.x, a.y - c.y) < 0.01 && ux * vx + uy * vy > 0 &&
            Math.abs(ux * vy - uy * vx) < 1e-3 * Math.hypot(ux, uy) * Math.hypot(vx, vy);
    };
    const shared = links.flatMap((p, index) => links.slice(index + 1)
        .filter(q => p.ways.some(a => q.ways.some(b => along(a, b))))
        .map(q => [p.id, q.id]));
    return { links: links.length, shared };
})"""

# The names shown on the physical plan and those of them a line crosses or a leader joins.
SITE_NAMES = """figure => {
    const lines = [...figure.querySelectorAll(".topology-wire:not(.topology-arrow)")]
        .map(line => {
            const matrix = line.getScreenCTM(), length = line.getTotalLength();
            return Array.from({ length: 1001 }, (_, i) =>
                line.getPointAtLength(length * i / 1000).matrixTransform(matrix));
        });
    const names = [...figure.querySelectorAll(".topology-node-label")]
        .filter(text => !text.hasAttribute("data-label-hidden"));
    const faults = names.filter(text => {
        const box = text.getBoundingClientRect();
        const leader = text.parentNode.querySelector(".topology-row-leader:not([hidden])");
        return leader || lines.some(points => points.some(({ x, y }) =>
            x > box.left && x < box.right && y > box.top && y < box.bottom));
    });
    return { names: names.length, faults: faults.map(text => text.textContent) };
}"""


def star_site_names(page: Page) -> None:
    """With nothing selected no line crosses the name of a site, and enough sites have one."""
    page.set_viewport_size({"width": 1024, "height": 768})
    project_files(page).get_by_role("button", name="star.yaml", exact=True).click()
    preview = page.get_by_role("region", name="Source preview", exact=True)
    preview.get_by_role("button", name="Physical", exact=True).click()
    figure = preview.locator('figure[data-layer="physical"]')
    expect(figure).to_be_visible()
    page.evaluate(SETTLE)
    shown = figure.evaluate(SITE_NAMES)
    assert shown["faults"] == [] and shown["names"] >= 10, shown


def star_branches(page: Page) -> None:
    """Each branch has its own direction. Only the selected tail has a wire name."""
    page.set_viewport_size({"width": 1024, "height": 768})
    project_files(page).get_by_role("button", name="star.yaml", exact=True).click()
    preview = page.get_by_role("region", name="Source preview", exact=True)
    preview.get_by_role("button", name="Isometric", exact=True).click()
    figure = preview.locator('figure[data-layer="isometric"]')
    expect(figure).to_be_visible()
    page.evaluate(SETTLE)
    planes = figure.evaluate(SHARED_RAYS)
    assert planes == [{"links": SPOKES, "shared": []}] * 2, planes
    picker = preview.get_by_role("combobox", name="Topology object", exact=True)
    for index in range(4, SPOKES + 1, 7):
        picker.select_option(value=f'["physical","tail[{index}]"]')
        check_star_names(page, figure, index)
        faults = figure.evaluate(LINE_NAMES, [f'["physical","tail[{index}]"]'])
        assert faults == [], (index, faults)


# The selected line owns its label. Other wires in this preview have none.
LINE_NAMES = r"""(figure, ids) => {
    const lines = new Map();
    for (const group of figure.querySelectorAll("[data-object-id]")) {
        const parts = [...group.querySelectorAll(".topology-wire:not(.topology-arrow)")];
        if (!parts.length) continue;
        const points = parts.flatMap(part => {
            const matrix = part.getScreenCTM(), length = part.getTotalLength();
            return Array.from({ length: 2001 }, (_, i) =>
                part.getPointAtLength(length * i / 2000).matrixTransform(matrix));
        });
        lines.set(group.dataset.objectId, { group, points });
    }
    const gap = (points, box) => Math.min(...points.map(({ x, y }) => Math.hypot(
        Math.max(box.left - x, 0, x - box.right), Math.max(box.top - y, 0, y - box.bottom))));
    const faults = [];
    for (const [id, { group, points }] of lines) {
        const text = group.querySelector("text:not([data-label-hidden])");
        if (!ids.includes(id)) {
            if (text) faults.push([id, "unexpected text"]);
            continue;
        }
        const choice = figure.closest(".topology-panels").parentElement.querySelector(".topology-choice:not([hidden])");
        const [kind, name, a, b] = JSON.parse(id);
        const site = name.match(/^tail\[(\d+)\]$/);
        const expected = kind === "physical"
            ? name + " · hub-site ↔ branch-site[" + site[1] + "]" : name + " · " + a + " ↔ " + b;
        if (choice?.dataset.ref !== id || choice.textContent !== expected ||
            !group.querySelector(".topology-clearance") || figure.querySelectorAll("[data-picked-end]").length !== 2)
            faults.push([id, "selection", choice?.textContent]);
        if (!text) continue;
        const box = text.getBoundingClientRect(), own = gap(points, box);
        const nearer = [...lines].filter(([other, line]) =>
            other !== id && gap(line.points, box) <= own).map(([other]) => other);
        if (nearer.length) faults.push([id, "nearer", nearer]);
    }
    for (const id of ids) if (!lines.has(id)) faults.push([id, "no line"]);
    return faults;
}"""


def line_names(page: Page) -> None:
    """A selected line is named at its own axis."""
    page.set_viewport_size({"width": 1024, "height": 768})
    preview = page.get_by_role("region", name="Source preview", exact=True)
    picker = preview.get_by_role("combobox", name="Topology object", exact=True)
    project_files(page).get_by_role("button", name="twins.yaml", exact=True).click()
    figure = preview.locator('figure[data-layer="logical"]')
    expect(figure).to_be_visible()
    twins = [f'["wire","{name}","a","b"]' for name in TWINS]
    for chosen in ('["node","a"]', *twins):
        picker.select_option(value=chosen)
        page.evaluate(SETTLE)
        faults = figure.evaluate(LINE_NAMES, [chosen] if chosen in twins else [])
        assert faults == [], (chosen, faults)
    project_files(page).get_by_role("button", name="star.yaml", exact=True).click()
    for name, buttons in (
        ("isometric", ("Isometric",)),
        ("physical", ("Plan", "Physical")),
    ):
        for button in buttons:
            preview.get_by_role("button", name=button, exact=True).click()
        figure = preview.locator(f'figure[data-layer="{name}"]')
        expect(figure).to_be_visible()
        for index in range(4, SPOKES + 1, 7):
            tail = f'["physical","tail[{index}]"]'
            picker.select_option(value=tail)
            page.evaluate(SETTLE)
            faults = figure.evaluate(LINE_NAMES, [tail])
            assert faults == [], (name, index, faults)


# The wires on each plane whose whole line, also under a sign, comes nearer to a node they
# do not end at than its disc, half the widest stroke and 1 px, or bends more than twice,
# and the parallel wires that are nowhere 2 px apart. The paths are returned to compare
# them between states.
WIRE_GAPS = """figure => {
    const faults = [], paths = {};
    let wires = 0;
    for (const plane of figure.querySelectorAll("[data-plane]")) {
        const nodes = [...plane.querySelectorAll(".topology-node")].map(node => {
            const box = node.getBoundingClientRect();
            return { x: box.x + box.width / 2, y: box.y + box.height / 2, r: box.width / 2 };
        });
        const lines = [];
        for (const group of plane.querySelectorAll("[data-object-id]")) {
            if (!group.querySelector(".topology-wire")) continue;
            const line = group.querySelector(".topology-hit"), id = group.dataset.objectId;
            const matrix = line.getScreenCTM(), length = line.getTotalLength();
            const points = Array.from({ length: 1001 }, (_, i) =>
                line.getPointAtLength(length * i / 1000).matrixTransform(matrix));
            const near = ({ x, y }) => points.reduce((least, point) =>
                Math.min(least, Math.hypot(point.x - x, point.y - y)), Infinity);
            wires++;
            paths[id] = line.getAttribute("d");
            // A start and three points for each piece between two bends.
            const pieces = (paths[id].match(/[-+.\\de]+/g).length / 2 - 1) / 3;
            if (![1, 2, 3].includes(pieces)) faults.push([id, "bends", pieces - 1]);
            const ends = nodes.filter(node => [points[0], points.at(-1)].some(end =>
                Math.hypot(end.x - node.x, end.y - node.y) < 1));
            if (ends.length !== 2) faults.push([id, "ends", ends.length]);
            for (const node of nodes) {
                const gap = near(node) - node.r - 3.5;
                if (!ends.includes(node) && gap < 0) faults.push([id, "node", gap]);
            }
            for (const other of lines) {
                if (!ends.every(node => other.ends.includes(node))) continue;
                const apart = Math.max(...other.points.filter((_, i) => i % 10 === 0).map(near));
                if (apart < 2) faults.push([id, other.id, apart]);
            }
            lines.push({ id, ends, points });
        }
    }
    return { faults, paths, wires };
}"""


def wires_clear_nodes(page: Page) -> None:
    """After Fit no wire touches a foreign node, even with the stroke of a pointed wire.

    Neither a selection nor the pointer moves a wire.
    """
    preview = page.get_by_role("region", name="Source preview", exact=True)
    picker = preview.get_by_role("combobox", name="Topology object", exact=True)
    chord = '["wire","link-1-7","router[1]","router[7]"]'
    views = (
        ("logical", ("Plan", "Logical"), 15),
        ("physical", ("Plan", "Physical"), 15),
        ("isometric", ("Isometric",), 30),
    )
    spare = '["wire","spare-2-4-5","router[4]","router[5]"]'
    spares = (views[0][:2] + (29,), views[2][:2] + (44,))
    for width, height in ((1024, 768), (1440, 900)):
        page.set_viewport_size({"width": width, "height": height})
        for source, chosen, shown in (
            ("ring.yaml", chord, views),
            ("spares.yaml", spare, spares),
            ("star.yaml", '["node","hub"]', (("isometric", ("Isometric",), 64),)),
        ):
            project_files(page).get_by_role("button", name=source, exact=True).click()
            for layer, buttons, wires in shown:
                for name in buttons:
                    preview.get_by_role("button", name=name, exact=True).click()
                figure = preview.locator(f'figure[data-layer="{layer}"]')
                expect(figure).to_be_visible()
                figure.get_by_role("button", name="Fit topology", exact=True).click()
                page.evaluate(SETTLE)
                plain = figure.evaluate(WIRE_GAPS)
                where = (width, source, layer)
                assert plain["wires"] == wires, (where, plain["wires"])
                assert plain["faults"] == [], (where, plain["faults"])
                if layer == "physical":
                    continue
                picker.select_option(value=chosen)
                page.evaluate(SETTLE)
                assert figure.evaluate(WIRE_GAPS) == plain, (where, "selected")
                if source == "ring.yaml":
                    hover_object(page, glyph(page, layer, *json.loads(chord)))
                    page.evaluate(SETTLE)
                    assert figure.evaluate(WIRE_GAPS) == plain, (where, "pointed")


def scoped_loads(page: Page) -> None:
    """Choose the seventeenth scope, read one wire there and keep frame and demand."""
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    details = explorer.get_by_role("complementary", name="Case details", exact=True)
    focus = explorer.get_by_role("region", name="Case focus", exact=True)
    loads = details.locator("section").filter(
        has=page.get_by_role("heading", name="Link loads", exact=True)
    )
    scope = loads.get_by_role("combobox", name="Load scope", exact=True)
    options = scope.locator("option")
    selected_option(scope, "Choose a scope")
    expect(options).to_have_count(17)
    expect(loads).to_contain_text(
        "16 of 17 scopes listed · 1 more in More case evidence → Load scopes"
    )
    demand = focus.get_by_role("combobox", name="Demand", exact=True)
    expect(demand).to_have_value("need0")
    more = explorer.get_by_text("More case evidence", exact=True)
    # The scope page repeats the automatic frame as a null focus.
    with page.expect_response(
        lambda reply: inspection_reply(reply, "facts", section="load_scopes", offset=16)
    ) as listed:
        more.press("Enter")
    body = listed.value.request.post_data_json
    assert "focus" in body and body["focus"] is None
    assert listed.value.json() == {
        "offset": 16,
        "total": 17,
        "items": [{"scope": {"kind": "domain", "address": "scope9"}, "nonzero": 0}],
    }
    scope9 = {"kind": "domain", "address": "scope9"}
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", scope=scope9)
    ) as chosen:
        explorer.get_by_role(
            "button", name="Read loads in domain / scope9", exact=True
        ).press("Enter")
    assert "focus" not in chosen.value.request.post_data_json
    reply = chosen.value.json()
    assert reply["navigation"]["focus"] == {"kind": "node", "id": "a0"}
    assert reply["loads"]["scope"] == scope9
    expect(scope).to_be_focused()
    selected_option(scope, "domain / scope9")
    expect(options).to_have_count(17)
    expect(loads).to_contain_text(
        "17 of 17 scopes listed · counts for domain / scope9 in More case evidence"
    )
    expect(demand).to_have_value("need0")
    expect(loads).to_contain_text("Directions in the frame: 2 · received 2")

    find = explorer.get_by_role("searchbox", name="Find topology objects", exact=True)
    results = explorer.locator(".object-results")
    with page.expect_response(
        lambda reply: inspection_reply(
            reply, "objects", query="wire9", frame_focus=None
        )
    ):
        find.fill("wire9")
        find.press("Enter")
    row = results.get_by_role("listitem").filter(
        has=page.get_by_role("button", name="wire9 (a9 ↔ end)", exact=True)
    )
    expect(row).to_contain_text("Outside the frame")
    wire9 = {"kind": "wire", "id": ["wire9", "a9", "end"]}
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", focus=wire9, scope=scope9)
    ):
        row.get_by_role("button").press("Enter")
    expect(
        details.get_by_role("heading", name="wire9 · a9 ↔ end", exact=True)
    ).to_be_focused()
    selected_option(scope, "domain / scope9")
    expect(demand).to_have_value("need0")
    for sender, receiver, amount, share in (
        ("a9", "end", "17 Gb/s", "0.85 of configured 20 Gb/s"),
        ("end", "a9", "0 Gb/s", "0 of configured 20 Gb/s"),
    ):
        direction = details.locator(".wire-direction").filter(
            has=page.get_by_role("heading", name=f"{sender} → {receiver}", exact=True)
        )
        expect(fact(direction, "Load · domain / scope9")).to_have_text(amount)
        expect(fact(direction, "Utilization · domain / scope9")).to_have_text(share)
    with page.expect_response(
        lambda reply: inspection_reply(
            reply, "facts", section="load_scopes", focus=wire9, offset=16
        )
    ) as framed:
        more.press("Enter")
    assert framed.value.json()["items"] == [{"scope": scope9, "nonzero": 1}]
    expect(
        details.get_by_text(
            re.compile(r"Directions with load in this frame 1 · Selected$")
        )
    ).to_be_visible()
    copied = json.loads(copy_case_focus(page, focus))
    assert copied["object"] == wire9 and "scope" not in copied
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", scope=scope9)
    ) as returned:
        details.get_by_role("button", name="Return to case", exact=True).press("Enter")
    assert "focus" not in returned.value.request.post_data_json
    selected_option(scope, "domain / scope9")
    expect(demand).to_have_value("need0")
    scope0 = {"kind": "domain", "address": "scope0"}
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", scope=scope0)
    ):
        scope.select_option(
            label="domain / scope0 · 1 direction with load in this frame"
        )
    expect(options).to_have_count(16)
    expect(loads).to_contain_text(
        "16 of 17 scopes listed · 1 more in More case evidence → Load scopes"
    )
    # The scope page still continues with the seventeenth scope and its frame count.
    with page.expect_response(
        lambda reply: inspection_reply(reply, "facts", section="load_scopes", offset=16)
    ) as tail:
        more.press("Enter")
    assert tail.value.json()["items"] == [{"scope": scope9, "nonzero": 0}]
    expect(
        explorer.get_by_role("button", name="Read loads in domain / scope9", exact=True)
    ).to_be_visible()


def publish_paged_timed_cut(project: Path) -> Path:
    project.mkdir()
    example = package_files("netlab_ui").joinpath("examples/static-timed-cut.yaml")
    authored = example.read_text(encoding="utf-8")
    for before, after in (
        ("south-via: south-route", "south-via: bypass"),
        ("\nnetwork:\n  nodes:\n", "\nnetwork:\n  nodes:\n    reserve: {count: 12}\n"),
        ("\nfailures:\n", "\nfailures:\n  spares: {nodes: reserve, any: 2}\n"),
        (
            "failures: duct-down, max_loss: 0",
            "failures: [duct-down, spares], max_loss: 0",
        ),
        (
            "\n  duct-timeline:\n",
            "\n  timed-cut: {type: loss_over_time, demands: sync, horizon: 4,"
            " failures: duct-down}\n  duct-timeline:\n",
        ),
    ):
        assert authored.count(before) == 1, f"Timed cut example changed at {before}"
        authored = authored.replace(before, after)
    source = project / "timed-cut.yaml"
    source.write_text(authored, encoding="utf-8")
    publication = project / "timed-cut.run.json"
    job = ModelJob(
        "paged-timed-cut",
        source,
        publication,
        workers=1,
        timeout=30,
        time_outputs=TimeSelection(delivery=True, loads=True),
    )
    run_jobs((job,), inputs=(source,))
    record = read_run(publication)
    assert record["duct-cut"].status == record["duct-timeline"].status == "answered"
    assert len(record["duct-cut"].cases) == 69
    return publication


def publish_study(project: Path) -> Path:
    """Three sites with coordinates, one without, and cuts that lose traffic."""
    project.mkdir()
    source = project / "study.yaml"
    source.write_text(
        """\
units: {rate: Gb/s}
physical:
  west: {attrs: {lat: 47.6, lon: -122.3}}
  mid: {attrs: {lat: 41.9, lon: -87.6}}
  east: {attrs: {lat: 25.8, lon: -80.2}}
  depot: {}
network:
  nodes:
    w: {location: west}
    m: {location: mid}
    e: {location: east}
    d: {location: depot}
  links:
    wm: {ends: [w, m], capacity: 100}
    me: {ends: [m, e], capacity: 100}
    md: {ends: [m, d], capacity: 40}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  far: {source: w, destination: e, rate: 60}
  near: {source: m, destination: d, rate: 10}
failures:
  cuts: {links: [md, wm], any: 1}
questions:
  placed: {type: placement, demands: [far, near], failures: cuts}
""",
        encoding="utf-8",
    )
    publication = project / "study.run.json"
    run_jobs(
        (ModelJob("study", source, publication, workers=1, timeout=30),),
        inputs=(source,),
    )
    return publication


def study_answers(page: Page, publication: Path) -> None:
    """From the summary of a record to its worst case and the place of the loss."""
    files = project_files(page)
    late = publication.with_name("late.run.json")
    shutil.copyfile(publication, late)
    refresh = files.get_by_role("button", name="Refresh files", exact=True)
    expect(files.get_by_role("button", name=late.name, exact=True)).to_have_count(0)
    refresh.click()
    record = files.get_by_role("button", name=late.name, exact=True)
    expect(record).to_be_enabled()
    expect(refresh).to_be_focused()

    held: list[Route] = []

    def hold_open(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/open", hold_open)
    with page.expect_request("**/api/v1/open"):
        record.click()
    progress = page.locator("#workspace-status").filter(
        has_text=f"Opening {late.name}…"
    )
    expect(progress).to_be_visible()
    expect(progress).to_contain_text(re.compile(r"\d s$"))
    held.pop().continue_()
    page.unroute("**/api/v1/open", hold_open)
    expect(progress).to_have_count(0)

    run = read_run(late)
    cases = run["placed"].cases
    worst = min(
        range(len(cases)),
        key=lambda i: sum(rate.amount for rate in cases[i].delivered.values()),
    )
    panel = page.get_by_role("main").get_by_role("region", name="Project", exact=True)
    expect(panel).to_contain_text("worst 10 (lost 86%)")
    panel.get_by_role("button", name=re.compile(rf"^Open case {worst} of ")).click()
    case = page.get_by_role("region", name="Case explorer", exact=True)
    rail = case.get_by_role("complementary", name="Questions and cases", exact=True)
    # The list opens on the greatest loss, which is the chosen case.
    first = rail.get_by_role("radio").first
    expect(first).to_have_accessible_name(f"Case {worst} · wm")
    expect(first).to_be_checked()
    expect(first).to_have_accessible_description(re.compile(r"\(lost 86%\)"))

    sites = open_disclosure(case, "Network by site")
    canvas = sites.get_by_role("img", name=re.compile("^Network by site"))
    expect(canvas).to_have_accessible_name(re.compile("delivered 10 of 70"))
    expect(sites).to_contain_text("1 of 2 demands loses traffic: no path")
    expect(sites).to_contain_text("Sites in the row below the map have no place.")
    expect(sites).to_contain_text("3 with coordinates")
    # The failed link is red along its route, on the outline of the land.
    expect(canvas.locator(".site-break")).to_have_count(1)
    expect(canvas.locator(".site-cross")).to_have_count(1)
    expect(canvas.locator('.site-route[data-state="reduced"]')).to_have_count(1)
    assert canvas.locator(".site-land").bounding_box(), "The outline is missing."
    expect(canvas.locator(".site-label").filter(has_text=" km")).to_have_count(1)
    expect(canvas.locator(".site-lost")).to_have_count(1)
    points = canvas.evaluate("""svg => Object.fromEntries(
        [...svg.querySelectorAll(".site-place")].map(place => {
            const { x, y } = place.querySelector(".site-dot").getBoundingClientRect();
            return [place.querySelector("title").textContent.split("\\n")[0], [x, y]];
        }))""")
    # West stands to the left of east, north above south, and the depot below them.
    assert points["west"][0] < points["mid"][0] < points["east"][0], points
    assert points["west"][1] < points["mid"][1] < points["east"][1], points
    assert points["depot"][1] > points["east"][1], points
    sites.get_by_role("button", name="west → east", exact=True).click()
    expect(canvas.locator(".site-loss")).to_have_count(1)
    sites.get_by_role("combobox", name="Site or connection").select_option(
        label="mid ↔ west · 1 link, 1 down"
    )
    sites.get_by_role("button", name="wm · m ↔ w", exact=True).click()
    details = case.get_by_role("complementary", name="Case details")
    expect(details).to_contain_text("wm · m ↔ w")


def paged_disclosure_priority(page: Page) -> None:
    case = page.get_by_role("region", name="Case explorer", exact=True)
    rail = case.get_by_role("complementary", name="Questions and cases", exact=True)
    focus = case.get_by_role("region", name="Case focus", exact=True)
    offset = rail.get_by_role("spinbutton", name="Case offset", exact=True)
    next_page = rail.get_by_role("button", name="Next cases", exact=True)
    order = rail.get_by_role("combobox", name="Order", exact=True)
    options = rail.get_by_role("radio")
    # No case loses traffic, and the healthy one has no weight, so the cut leads.
    expect(options.first).to_have_accessible_name("Case 1 · duct")
    expect(options.first).to_have_accessible_description(re.compile("80 Gb/s"))
    expect(options.first).to_be_checked()
    with page.expect_response(
        lambda reply: inspection_reply(reply, "cases", order="case")
    ):
        order.select_option(label="Case number")
    expect(options.first).to_have_accessible_name("Case 0 · No failure")
    options.nth(1).press("Space")
    expect(offset).to_have_value("1")
    expect(rail).to_contain_text("Cases 1–32 of 69")
    case.get_by_role("combobox", name="Topology objects", exact=True).select_option(
        label="b"
    )
    instant = focus.get_by_role("textbox", name="Time instant", exact=True)
    instant.fill("1.1")
    instant.press("Enter")
    expect(fact(focus, "Static delivery")).to_have_text("80 / 80 Gb/s")
    expect(fact(focus, "At 1.1 s")).to_have_text("40 / 80 Gb/s")
    summary = focus.locator("summary").filter(
        has_text=re.compile(r"^Comparison details$")
    )
    loss = fact(focus, "Loss during matched conditions")
    held: list[Route] = []

    def hold_page(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/cases", hold_page)
    with page.expect_request("**/api/v1/cases"):
        next_page.press("Enter")
    expect(rail).to_have_attribute("aria-busy", "true")
    summary.press("Enter")
    expect(rail).not_to_have_attribute("aria-busy", "true")
    expect(loss).to_be_visible()
    with page.expect_response(
        lambda reply: inspection_reply(reply, "cases", offset=32)
    ) as obsolete:
        held.pop(0).continue_()
    assert obsolete.value.json()["offset"] == 32
    expect(offset).to_have_value("1")
    expect(summary).to_be_focused()
    expect(loss).to_have_text("10 Gb · [1, 3) s")
    copied = json.loads(copy_case_focus(page, focus))
    assert copied["case"]["offset"] == 1 and copied["time"]["instant"] == "11/10 s"

    summary.evaluate("el => el.parentElement.open = false")
    with page.expect_request("**/api/v1/cases"):
        next_page.press("Enter")
    expect(rail).to_have_attribute("aria-busy", "true")
    summary.evaluate("el => el.parentElement.open = true")
    expect(loss).to_be_visible()
    expect(rail).to_have_attribute("aria-busy", "true")
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", case_index=32)
    ):
        held.pop(0).continue_()
    page.unroute("**/api/v1/cases", hold_page)
    expect(rail).not_to_have_attribute("aria-busy", "true")
    expect(offset).to_have_value("32")
    expect(focus.get_by_role("heading", name="Static case", exact=True)).to_be_visible()
    expect(next_page).to_be_focused()


def places_of_loss(page: Page) -> None:
    timeline = view(page, "Timeline")
    timeline.get_by_role("button", name="Link load", exact=True).click()
    places = timeline.get_by_role("region", name="Places of loss", exact=True)
    row = places.get_by_role("row").nth(1)
    expect(row.get_by_role("cell")).to_have_text(["10 Gb/s·s", "down", "0"])
    place = row.get_by_role("button", name="out a from DC1 to PoP1", exact=True)
    place.click()
    expect(place).to_have_attribute("aria-pressed", "true")
    panel = timeline.get_by_role("region", name="Link a, DC1 → PoP1", exact=True)
    # The load may cover the steps of the loss, but nothing covers its strip.
    # The panel can be redrawn meanwhile, so each try finds the strip again.
    expect(panel.locator(".timeline-load-loss-strip")).to_be_visible()
    page.wait_for_function("""() => {
        const node = document.querySelector(".timeline-load-loss-strip");
        node?.scrollIntoView({ block: "center" });
        const { x, y, width, height } = node?.getBoundingClientRect() ?? {};
        return node && document.elementFromPoint(x + width / 2, y + height / 2) === node;
    }""")
    moment = timeline.get_by_role("textbox", name=re.compile(r"^Moment"))
    for instant, loss in (("1.2", "40 Gb/s · out down"), ("1.25", "None")):
        moment.fill(instant)
        moment.press("Enter")
        expect(fact(panel, "Loss")).to_have_text(loss)


def greatest_loss_first(page: Page) -> None:
    """A time question opens on its greatest loss, not on its control run."""
    timeline = view(page, "Timeline")
    timeline.get_by_role("combobox", name="Question", exact=True).select_option(
        label="timed-cut"
    )
    run = timeline.get_by_role("combobox", name="Time run", exact=True)
    selected_option(run, "Run 2 · case 1")
    expect(fact(timeline, "Covered loss")).not_to_have_text(re.compile("^0 "))
    run.select_option(label="Run 1 · case 0 · control")
    expect(fact(timeline, "Covered loss")).to_have_text(re.compile("^0 "))


def paged_duct_marker(page: Page, publication: Path) -> None:
    explorer = page.get_by_role("region", name="Case explorer", exact=True)
    open_healthy(page)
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
    # Every direction of the one scope fits; evidence pages still list them.
    assert case["loads"]["coverage"] == {"shown": 66, "received": 66, "not_received": 0}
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
    more = explorer.get_by_text("More case evidence", exact=True)
    held: list[Route] = []

    def hold_facts(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/facts", hold_facts, times=1)
    with page.expect_request("**/api/v1/facts"):
        more.press("Enter")
    more.press("Enter")
    expect(
        explorer.get_by_role("combobox", name="Evidence section", exact=True)
    ).to_be_hidden()
    publication.write_bytes(publication.read_bytes() + b"\n")
    with page.expect_response(
        lambda reply: inspection_reply(reply, "facts", case_index=1)
    ) as lost:
        held.pop().continue_()
    assert lost.value.status == 409
    error = lost.value.json()["error"]
    assert error["code"] == "conflict" and error["opening_lost"] is True
    expect(explorer.locator(".case-measure")).to_have_count(0)
    expect(explorer.get_by_role("button", name="Copy focus", exact=True)).to_be_hidden()
    expect(
        explorer.get_by_role("heading", name="Run no longer available", exact=True)
    ).to_be_focused()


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
    open_healthy(page)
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
    effects = overview["effects"]
    assert effects["down"]["total"] + effects["partial"]["total"] == 256
    cause = explorer.locator(".case-cause-row")
    expect(cause.get_by_role("button", name="spine[1]", exact=True)).to_be_visible()
    # Each effect states its frame boundary from the whole-model counts.
    labels = {
        "down": "Links down",
        "partial": "Links down in one direction",
        "circuit_loss": "Links with circuit loss",
        "nodes_down": "Nodes down",
    }
    boundary = [
        f"{label}: {count['total']} · {count['shown']} in frame · {count['outside']} outside"
        for name, label in labels.items()
        if (count := effects[name])["total"]
    ]
    for text in boundary:
        expect(cause.get_by_text(text, exact=True)).to_be_visible()
    outage = cause.get_by_text(boundary[0], exact=True)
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
        lambda reply: inspection_reply(
            reply, "objects", query="spine[16]", frame_focus=None
        )
    ) as matches:
        find.fill("spine[16]")
        find.press("Enter")
    matching = matches.value.json()
    assert matching["offset"] == 0 and matching["total"] == 257
    visible_object_page(results, "Objects", matching)
    spine_label = "Node: spine[16]"
    # Rows report membership in the initial frame, whose focus is the cut spine.
    framed_nodes = {node["address"] for node in case["topology"]["nodes"]}
    framed_wires = [wire["identity"] for wire in case["topology"]["wires"]]
    assert overview["focus"] == {"kind": "node", "id": "spine[1]"}
    assert "spine[16]" not in framed_nodes
    assert matching["items"][0] == {
        "ref": spine,
        "label": spine_label,
        "ends": None,
        "state": None,
        "effects": None,
        "text": [],
        "in_frame": False,
    }
    expect(results.get_by_role("listitem").first).to_contain_text("Outside the frame")
    with page.expect_response(
        lambda reply: inspection_reply(reply, "case", focus=spine)
    ) as spine_reply:
        results.get_by_role("button", name=spine_label, exact=True).press("Enter")
    spine_wires = [
        wire["identity"] for wire in spine_reply.value.json()["topology"]["wires"]
    ]
    assert spine_wires
    details = explorer.get_by_role("complementary", name="Case details", exact=True)
    expect(details.get_by_role("heading", name="spine[16]", exact=True)).to_be_visible()

    # Rows now report membership in the drawn frame of spine[16].
    with page.expect_response(
        lambda reply: inspection_reply(
            reply,
            "objects",
            focus=spine,
            frame_focus=spine,
            kind="wire",
            query="",
            offset=0,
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
            reply,
            "objects",
            focus=spine,
            frame_focus=spine,
            kind="wire",
            query="",
            offset=size,
        )
    ) as continued:
        results.get_by_role("button", name="Next objects", exact=True).press("Enter")
    second = continued.value.json()
    assert second["offset"] == size and second["total"] == 256
    visible_object_page(results, "Related objects", second)
    assert all(item["ref"]["kind"] == "wire" for item in second["items"])
    # The cut spine[1] leaves every wire of spine[16] up and outside its frame.
    related_rows = first["items"] + second["items"]
    for item in related_rows:
        assert item["ends"] == item["ref"]["id"][1:]
        assert (item["state"], item["in_frame"]) == (
            "up",
            item["ref"]["id"] in spine_wires,
        )
        assert item["ref"]["id"] not in framed_wires
    wire = second["items"][0]
    link, left, right = wire["ref"]["id"]
    assert link == "fabric"
    assert "spine[16]" in (left, right)
    assert wire["ref"] not in [item["ref"] for item in first["items"]]
    wire_label = f"fabric ({left} ↔ {right})"
    assert wire == {
        "ref": wire["ref"],
        "label": wire_label,
        "ends": [left, right],
        "state": "up",
        "effects": [[], []],
        "text": [],
        "in_frame": wire["ref"]["id"] in spine_wires,
    }
    results.get_by_role("button", name=wire_label, exact=True).press("Enter")
    heading = details.get_by_role(
        "heading", name=f"fabric · {left} ↔ {right}", exact=True
    )
    expect(heading).to_be_focused()
    expect(heading).to_be_in_viewport()
    back = details.get_by_role("button", name="Return to case", exact=True)
    page.keyboard.press("Tab")
    expect(back).to_be_focused()
    direction = details.locator(".wire-direction").filter(
        has=page.get_by_role("heading", name=f"{left} → {right}", exact=True)
    )
    expect(fact(direction, "Capacity")).to_have_text("100 Gb/s")
    viewport = page.viewport_size
    assert viewport is not None
    page.set_viewport_size({"width": 320, "height": viewport["height"]})
    assert page.evaluate("document.documentElement.scrollWidth") == 320
    focus = explorer.get_by_role("region", name="Case focus", exact=True)
    expect(
        focus.get_by_text("This record has no time question.", exact=True)
    ).to_be_visible()
    expect(
        focus.get_by_role("button", name="Compare with time", exact=True)
    ).to_have_count(0)
    demand = focus.get_by_label("Demand", exact=True)
    expect(focus.get_by_role("combobox", name="Demand", exact=True)).to_have_value(
        "replication"
    )
    demand.select_option(label="No demand")
    expect(details.get_by_text("No demand selected.", exact=True)).to_be_visible()
    static = json.loads(copy_case_focus(page, focus))
    assert static["object"] == wire["ref"]
    assert not {"flow", "time", "time_question"}.intersection(static)
    page.set_viewport_size(viewport)
    back.press("Enter")
    expect(find).to_be_focused()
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


STUDY = """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {a: {}, b: {}, c: {}}
  links:
    ab: {ends: [a, b], capacity: $cap}
    ac: {ends: [a, c], capacity: $cap}
    bc: {ends: [b, c], capacity: $cap}
domains:
  net:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands:
  east: {source: a, destination: c, rate: 10}
  west: {source: b, destination: c, rate: 4}
failures:
  works:
    modes:
      - {weight: 3, failures: [{links: ab}]}
      - {weight: 1, failures: [{links: [ab, bc], any: all}]}
      - {weight: 2, failures: [{links: ac}]}
questions:
  placed: {type: placement, demands: '*', failures: works}
study:
  vars: {cap: [6, 9, 14]}
  metrics: [delivered, bac]
  bw_levels: [0.9, 0.99]
  baseline: {cap: 6}
  significance: 0.05
  family: [gain]
  claims:
    gain: {variant: 14, metric: bac.area, normalization: ratio}
"""
OUTAGE_STUDY = """\
units: {time: s, rate: Gb/s, resolution: 1}
network:
  nodes:
    A: {detection_time: 0, fib_update_time: 0}
    B: {detection_time: 0, fib_update_time: 0}
  links:
    wire: {ends: [A, B], capacity: 10, metric: 1}
    spare: {ends: [A, B], capacity: $spare, metric: 5}
domains:
  net:
    nodes: '**'
    spf_delay: 0
    forwarding: {routing: shortest_paths, admission: none}
demands:
  gold: {source: A, destination: B, rate: 2}
failures:
  cut: {links: wire}
questions:
  timed:
    type: loss_over_time
    demands: gold
    horizon: 4
    outages:
      - {failures: cut, start: 1, end: 3}
study:
  vars: {spare: [1, 2]}
  time_outputs: {delivery: true}
"""


def run_study(page: Page, name: str, rows: int) -> None:
    """Run every row of a study file from the editor and open its answer."""
    project_files(page).get_by_role("button", name=name, exact=True).click()
    panel = page.get_by_role("main").get_by_role("region", name="Project", exact=True)
    state = panel.get_by_role("status", name="Source validation", exact=True)
    expect(state).to_have_attribute("data-preview-state", "accepted", timeout=JOB_WAIT)
    expect(
        panel.get_by_role("combobox", name="Previewed row", exact=True).locator(
            "option"
        )
    ).to_have_count(rows)
    panel.get_by_role("button", name="Run study", exact=True).click()
    expect(panel.get_by_text(f"{rows} of {rows} published", exact=True)).to_be_visible(
        timeout=JOB_WAIT
    )
    panel.get_by_role("link", name="Open study", exact=True).click()
    settled(page)


def settled(page: Page) -> None:
    """The screen shows the answer of its link."""
    expect(page.locator("#workspace-main")).to_have_attribute(
        "aria-busy", "false", timeout=JOB_WAIT
    )


def table_row(table: Locator, name: str | re.Pattern[str]) -> Locator:
    return table.get_by_role("row").filter(
        has=table.page.get_by_role("rowheader", name=name)
    )


def fits(page: Page) -> None:
    """A narrow window scrolls no page sideways, and paper gets the whole answer."""
    size = page.viewport_size
    assert size is not None
    for width in (320, 375):
        page.set_viewport_size({"width": width, "height": 780})
        assert page.evaluate("document.documentElement.scrollWidth") == width
    page.set_viewport_size(size)
    page.emulate_media(media="print")
    cut = page.evaluate("""() => [document.body, ...document.querySelectorAll(
        "#workspace-main, .screen-scroll")].filter(node =>
        getComputedStyle(node).overflowY !== "visible").map(node => node.className)""")
    assert cut == [], cut
    page.emulate_media(media="screen")


def study_screen(page: Page) -> str:
    """From the variants to the limit, the kinds of failure and what took part."""
    summary = page.get_by_role("table", name="Variants", exact=True)
    for name, delivered, within in (
        ("6 · baseline", "57.14%", "0%"),
        ("9", "78.57%", "50.00%"),
        ("14", "95.24%", "83.33%"),
    ):
        cells = table_row(summary, re.compile(rf"^{name}$")).get_by_role("cell")
        expect(cells.first).to_contain_text(delivered)
        expect(cells.filter(has_text=re.compile(rf"^{within}$")).first).to_be_visible()
    expect(table_row(summary, re.compile("^14$"))).to_contain_text("×1.667")
    claims = page.get_by_role("list", name="Claims", exact=True)
    expect(claims.get_by_role("listitem")).to_have_count(1)
    expect(claims).to_contain_text(re.compile("^gain .*not established"))

    kinds = page.get_by_role("region", name="Failure kinds", exact=True)
    total = kinds.locator("tfoot").get_by_role("cell")
    expect(kinds.get_by_role("heading")).to_have_text("Draws delivering < 90%")
    expect(total).to_have_text(["100%", "50.00%", "16.67%"])
    limit = page.get_by_role("textbox", name=re.compile("^Limit"))
    limit.fill("70")
    limit.press("Enter")
    expect(kinds.get_by_role("heading")).to_have_text("Draws delivering < 70%")
    settled(page)
    # The answer to the moved limit leaves the person where they were.
    expect(limit).to_be_focused()
    expect(total).to_have_text(["50.00%", "50.00%", "0%"])
    line = page.get_by_role("slider", name=re.compile("^Limit on "))
    line.press("ArrowRight")
    expect(kinds.get_by_role("heading")).to_have_text("Draws delivering < 70.5%")
    settled(page)
    expect(line).to_be_focused()
    limit.fill("70")
    limit.press("Enter")
    expect(kinds.get_by_role("heading")).to_have_text("Draws delivering < 70%")
    settled(page)

    # Both links of the double cut fail with another one in each of its draws.
    cell = kinds.get_by_role("button", name=re.compile(r"modes.\[1\].*, 9: 16\.67%$"))
    cell.click()
    expect(cell).to_have_attribute("aria-pressed", "true")
    involved = page.get_by_role("table", name="Failures involved", exact=True)
    for link in ("ab", "bc"):
        expect(
            table_row(involved, re.compile(rf"\b{link}$")).get_by_role("cell").nth(1)
        ).to_have_text("0%")
    fits(page)

    # The link alone brings the same answer to another tab of this session.
    link = page.url
    with closing(page.context.new_page()) as other:
        other.goto(link, wait_until="domcontentloaded")
        settled(other)
        expect(other.get_by_role("table", name="Variants", exact=True)).to_have_text(
            summary.inner_text(), use_inner_text=True
        )
        expect(
            other.get_by_role("table", name="Failures involved", exact=True)
        ).to_have_text(involved.inner_text(), use_inner_text=True)
    details = open_disclosure(page.get_by_role("main"), "Details")
    expect(details).to_contain_text(re.compile(r"Plan SHA-256 [0-9a-f]{64}"))
    return link


def table_screen(page: Page) -> str:
    """The rows behind a number, then filters, groups and a CSV of the same rows."""
    involved = page.get_by_role("region", name="Failures involved", exact=True).first
    involved.get_by_role("link", name=re.compile("16.67% of the probability")).click()
    settled(page)
    count = page.get_by_role("main").get_by_role("status").first
    expect(count).to_have_text(re.compile("^1 row from 1 of "))
    page.go_back()
    settled(page)
    page.get_by_role("banner").get_by_role("link", name="Tables", exact=True).click()
    settled(page)
    expect(count).to_have_text("12 rows from 12 of 12")
    link = page.url
    cases = page.get_by_role("table", name="Cases", exact=True)
    delivered = cases.get_by_role("textbox", name="Filter Delivery", exact=True)
    delivered.fill("<50%")
    delivered.press("Enter")
    expect(count).to_have_text("2 rows from 2 of 12")
    expect(delivered).to_be_focused()
    expect(cases.locator("tbody").get_by_role("row")).to_have_count(2)

    # A filter that cannot be read says so and leaves the rows in place.
    delivered.fill("few")
    delivered.press("Enter")
    expect(page.get_by_role("main").get_by_role("alert")).not_to_be_empty()
    expect(cases.locator("tbody").get_by_role("row")).to_have_count(2)
    page.go_back()
    settled(page)
    page.get_by_role("button", name="Clear filters", exact=True).click()
    expect(count).to_have_text("12 rows from 12 of 12")

    with page.expect_download() as saved:
        page.get_by_role("button", name="CSV", exact=True).click()
    assert saved.value.suggested_filename == "cases.csv"
    lines = saved.value.path().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 13, lines

    page.get_by_role("group", name="Group by", exact=True).get_by_role(
        "checkbox", name="Cap", exact=True
    ).check()
    expect(count).to_have_text("3 rows from 12 of 12")
    expect(table_row(cases, re.compile("^14$"))).to_contain_text("95.24%")
    fits(page)
    return link


def case_screen(page: Page, link: str) -> None:
    """From the worst failure of a study to its case and back."""
    page.goto(link, wait_until="domcontentloaded")
    settled(page)
    kinds = page.get_by_role("region", name="Failure kinds", exact=True)
    cell = kinds.get_by_role("button", name=re.compile(r"modes.\[1\].*, 6: 16\.67%$"))
    cell.click()
    expect(cell).to_have_attribute("aria-pressed", "true")
    involved = page.get_by_role("table", name="Failures involved", exact=True)
    involved.get_by_role("link").first.click()
    settled(page)
    main = page.get_by_role("main")
    statement = main.get_by_role("heading", level=2).first
    expect(statement).to_contain_text("8 of 14 Gb/s lost")
    losses = main.get_by_role("region", name="Demands that lose traffic", exact=True)
    expect(losses.get_by_role("button", name="b → c", exact=True)).to_be_visible()
    losses.get_by_role("button", name="a → c", exact=True).click()
    settled(page)

    # The demand stays chosen in the case without a failure, where it loses nothing.
    case = page.get_by_role("combobox", name="Case", exact=True)
    case.select_option(label="No failure")
    settled(page)
    expect(losses.get_by_role("button", name="a → c", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    fits(page)
    page.go_back()
    settled(page)
    expect(statement).to_contain_text("8 of 14 Gb/s lost")
    path = page.get_by_role("navigation", name="Path", exact=True)
    path.get_by_role("link").first.click()
    settled(page)
    expect(page.get_by_role("table", name="Variants", exact=True)).to_be_visible()


def edited_study(page: Page) -> None:
    """The answer of the last run stays beside the source, signed with its version."""
    page.get_by_role("banner").get_by_role("link", name="Edit study").click()
    panel = page.get_by_role("main").get_by_role("region", name="Project", exact=True)
    state = panel.get_by_role("status", name="Source validation", exact=True)
    expect(state).to_have_attribute("data-preview-state", "accepted", timeout=JOB_WAIT)
    panel.get_by_role("button", name="Previous answer", exact=True).click()
    label = panel.get_by_text(re.compile(r"^Answer of triangle\.yaml, version \w{8}\."))
    expect(label).to_be_visible()
    expect(panel.get_by_role("table", name="Variants", exact=True)).to_be_visible()
    editor = panel.get_by_role("textbox", name="Source text", exact=True)
    editor.press("ControlOrMeta+End")
    page.keyboard.insert_text("# note\n")
    expect(label).to_contain_text("The draft has unsaved changes.")
    editor.press("ControlOrMeta+z")
    expect(panel.locator('[data-unsaved="false"]')).to_have_text("Saved")


def recomputed_loads(page: Page) -> None:
    """Loads measured on request reach their table, its groups and its file."""
    case = page.get_by_role("combobox", name="Case", exact=True)
    main = page.get_by_role("main")
    measure = main.get_by_role("button", name="Recompute link loads", exact=True)
    for option in case.locator("option").all_inner_texts():
        case.select_option(label=option)
        settled(page)
        if measure.count():
            break
    measure.click()
    main.get_by_role("link", name="Link loads, recomputed", exact=True).click()
    settled(page)
    count = main.get_by_role("status").first
    expect(count).to_have_text(re.compile(r"^[1-9]\d* rows from "))
    table = page.get_by_role("table", name="Link loads", exact=True)
    shown = table.locator("tbody").get_by_role("row").count()
    with page.expect_download() as saved:
        page.get_by_role("button", name="CSV", exact=True).click()
    lines = saved.value.path().read_text(encoding="utf-8").splitlines()
    assert len(lines) == shown + 1, lines
    page.get_by_role("group", name="Group by", exact=True).get_by_role(
        "checkbox"
    ).first.check()
    settled(page)
    expect(table.locator("tbody").get_by_role("row").first).to_be_visible()


def later_runs(page: Page) -> None:
    """A link keeps its answer after the next run, and leads on after one more."""
    # A finished answer names its snapshot in the address.
    finished = re.compile("snapshot")
    run_study(page, "triangle.yaml", rows=3)
    expect(page).to_have_url(finished, timeout=JOB_WAIT)
    main = page.get_by_role("main")
    summary = page.get_by_role("table", name="Variants", exact=True)
    study, first = page.url, summary.inner_text()
    page.get_by_role("banner").get_by_role("link", name="Tables", exact=True).click()
    settled(page)
    cases = page.get_by_role("table", name="Cases", exact=True)
    cases.locator("tbody").get_by_role("link").first.click()
    settled(page)
    statement = main.locator(".case-statement")
    expect(statement).to_be_visible()
    case = page.url
    recomputed_loads(page)

    origin = page.url.partition("#")[0]
    page.goto("about:blank")
    page.goto(origin, wait_until="domcontentloaded")
    run_study(page, "lighter.yaml", rows=3)
    expect(page).to_have_url(finished, timeout=JOB_WAIT)
    second = summary.inner_text()
    assert second != first
    page.goto(study, wait_until="domcontentloaded")
    settled(page)
    expect(summary).to_have_text(first, use_inner_text=True)
    page.goto(case, wait_until="domcontentloaded")
    settled(page)
    expect(statement).to_be_visible()

    page.goto("about:blank")
    page.goto(origin, wait_until="domcontentloaded")
    run_study(page, "lightest.yaml", rows=3)
    expect(page).to_have_url(finished, timeout=JOB_WAIT)
    third = summary.inner_text()
    page.goto(case, wait_until="domcontentloaded")
    alert = main.get_by_role("alert")
    expect(alert).to_contain_text("The records changed", timeout=JOB_WAIT)
    expect(statement).to_be_hidden()
    expect(page.get_by_role("combobox", name="Case", exact=True)).to_be_hidden()
    alert.get_by_role("button", name="Show current records", exact=True).click()
    settled(page)
    expect(alert).to_be_empty()
    expect(summary).to_have_text(third, use_inner_text=True)


def incomplete_study(page: Page, project: Path) -> None:
    """The tables of a study say which record they lack."""
    newest = max(project.rglob("*.run.json"), key=lambda path: path.stat().st_mtime_ns)
    newest.unlink()
    # Without a snapshot the address leads to the current records.
    page.goto(page.url.partition("#")[0] + "#/tables", wait_until="domcontentloaded")
    missing = page.get_by_role("main").locator(".tables-missing")
    expect(missing.locator("summary")).to_have_text(
        "Incomplete: 1 result is missing", timeout=JOB_WAIT
    )
    expect(missing.get_by_role("listitem")).to_have_count(1)
    expect(missing.get_by_role("listitem")).to_contain_text("is unavailable")
    table = page.get_by_role("table", name="Cases", exact=True)
    expect(table.locator("tbody").get_by_role("row")).to_have_count(8)


def changed_record(page: Page, link: str, project: Path) -> None:
    """A link to records that have changed since says so and offers the current ones."""
    record = min(project.rglob("*.run.json"))
    record.write_bytes(record.read_bytes() + b"\n")
    page.goto(link, wait_until="domcontentloaded")
    alert = page.get_by_role("main").get_by_role("alert")
    expect(alert).to_contain_text("The records changed", timeout=JOB_WAIT)
    alert.get_by_role("button", name="Show current records", exact=True).click()
    settled(page)
    expect(alert).to_be_empty()


def outage_study(page: Page) -> None:
    """Each variant of a time question loses traffic over the horizon, a case in time."""
    summary = page.get_by_role("table", name="Variants", exact=True)
    expect(table_row(summary, re.compile(r"\b1$")).get_by_role("cell")).to_have_text(
        "2"
    )
    expect(table_row(summary, re.compile(r"\b2$")).get_by_role("cell")).to_have_text(
        "0"
    )
    kinds = page.get_by_role("region", name="Failure kinds", exact=True)
    expect(kinds).to_contain_text("cut")
    page.get_by_role("banner").get_by_role("link", name="Tables", exact=True).click()
    settled(page)
    runs = page.get_by_role("table", name="Runs", exact=True)
    runs.locator("tbody").get_by_role("link").first.click()
    settled(page)
    time = page.get_by_role("main").get_by_role("group", name="Time", exact=True)
    expect(
        time.get_by_role("button", name=re.compile(r"^\[1, 3\) s, 1 Gb.s lost$"))
    ).to_have_attribute("aria-pressed", "true")
    drawing = page.get_by_role("img", name=re.compile("^Network"))
    expect(drawing).to_have_accessible_name(re.compile(r"2 links, 1 down"))
    time.get_by_role("button", name=re.compile(r"^\[0, 1\) s, 0 ")).click()
    settled(page)
    expect(drawing).not_to_have_accessible_name(re.compile("down"))
    fits(page)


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
        studies = root / "studies"
        studies.mkdir()
        (studies / "triangle.yaml").write_text(STUDY, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / "screens",
            studies,
            refusals=("/api/v1/screens/table", "/api/v1/screens/table"),
        ) as page:
            run_study(page, "triangle.yaml", rows=3)
            link = study_screen(page)
            table = table_screen(page)
            case_screen(page, link)
            edited_study(page)
            changed_record(page, table, studies)
        print("PASS study, tables, case and the previous answer", flush=True)
        runs = root / "runs"
        runs.mkdir()
        for name, rate in (("triangle", 10), ("lighter", 8), ("lightest", 7)):
            text = STUDY.replace("rate: 10", f"rate: {rate}")
            (runs / f"{name}.yaml").write_text(text, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / "later-runs",
            runs,
            refusals=("/api/v1/screens/case",),
        ) as page:
            later_runs(page)
            incomplete_study(page, runs)
        print("PASS links after later runs and recomputed link loads", flush=True)
        outages = root / "outages"
        outages.mkdir()
        (outages / "outage.yaml").write_text(OUTAGE_STUDY, encoding="utf-8")
        with workspace(browser, entrypoint, root / "outage-screens", outages) as page:
            run_study(page, "outage.yaml", rows=2)
            outage_study(page)
        print("PASS study of a time question to its interval", flush=True)

        with workspace(browser, entrypoint, root / "demo") as page:
            # Tabs of one profile share the key, so a stranger has another profile.
            with closing(browser.new_context()) as stranger:
                anonymous = stranger.new_page()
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
            source_beside_views(page)
            print(
                "PASS unsaved source and selection kept beside Case, Results and Timeline",
                flush=True,
            )
            timed_outage(page, root)
        print("PASS timed outage and checked publications", flush=True)

        with workspace(browser, entrypoint, root / "focus-source") as page:
            timed, block = static_and_timed_cut(page, root)
        transferred = root / "transferred.run.json"
        shutil.copyfile(timed, transferred)
        with workspace(
            browser,
            entrypoint,
            root / "focus-recipient",
            transferred,
            refusals=("/api/v1/focus",),
        ) as page:
            resume_timed_cut(page, transferred, block)
        print(
            "PASS static and timed cut, portable focus and record revocation",
            flush=True,
        )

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
                "/api/v1/preview",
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
        draft_and_recovery(browser, entrypoint, root)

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
        with workspace(
            browser,
            entrypoint,
            root / "paged-duct",
            paged_duct,
            refusals=("/api/v1/facts",),
        ) as page:
            paged_duct_marker(page, paged_duct)
        print("PASS compact duct cut with paged load facts", flush=True)

        scoped = publish_scoped_loads(root / "scoped-loads-project")
        with workspace(browser, entrypoint, root / "scoped-loads", scoped) as page:
            scoped_loads(page)
        print("PASS seventeenth load scope kept across frames", flush=True)

        tiers = publish_declared_tiers(root / "declared-tiers-project")
        with workspace(browser, entrypoint, root / "declared-tiers", tiers) as page:
            declared_rows(page)
            band_tab_order(page)
            declared_rows_names(page)
            band_actions(page)
            peak_labels(page)
            label_clearance(page)
        print("PASS declared tiers as rows with bands opened by pointer", flush=True)
        print("PASS Tab passes band controls out of sight", flush=True)
        print("PASS declared tiers keep names, frame members and labels", flush=True)
        print("PASS band controls keep selection, camera and focus", flush=True)
        print("PASS peak share uses exact values and reply order", flush=True)

        dense_rows = publish_dense_rows(root / "dense-rows-project")
        with workspace(browser, entrypoint, root / "dense-rows", dense_rows) as page:
            selected_wire_names(page)
        print("PASS tight wires keep their names and highlighted endpoints", flush=True)

        spine = publish_spine_failure(root / "spine-project")
        with workspace(browser, entrypoint, root / "spine", spine, touch=True) as page:
            scroll_to_object(page)
            visible_cuts(page)
            pinned_objects(page)
        print("PASS failed links retain their crosses beside the peak", flush=True)

        circuits = publish_circuits(root / "circuits-project")
        with workspace(browser, entrypoint, root / "circuits", circuits) as page:
            inspect_circuits(page)
        print("PASS a surviving link reports its lost circuits", flush=True)

        pods = publish_group_overview(root / "group-overview-project")
        with workspace(browser, entrypoint, root / "group-overview", pods) as page:
            group_overview(page)
        print("PASS group overview with lists, folding and selection", flush=True)

        star = publish_star(root / "star-project")
        with workspace(browser, entrypoint, root / "star", star) as page:
            star_names(page, placed=False)
        print("PASS plan of a star without sites labels the answer", flush=True)

        placed_star = publish_star(root / "placed-star-project", placed=True)
        with workspace(browser, entrypoint, root / "placed-star", placed_star) as page:
            star_names(page, placed=True)
            inspect_dense_wire(page)
        print("PASS both views of a placed star label the answer", flush=True)

        tails = tailed_star(root / "tailed-star-project")
        with workspace(browser, entrypoint, root / "tailed-star", tails) as page:
            star_preview_names(page)
            sparse_preview_planes(page)
        with workspace(browser, entrypoint, root / "star-branches", tails) as page:
            star_site_names(page)
            star_branches(page)
        with workspace(browser, entrypoint, root / "line-names", tails) as page:
            line_names(page)
        with workspace(browser, entrypoint, root / "clear-wires", tails) as page:
            wires_clear_nodes(page)
        print("PASS preview of a star with tails after its physical plan", flush=True)
        print("PASS isometric view of a sparse network keeps its plan", flush=True)
        print("PASS site names of a star clear of its lines", flush=True)
        print("PASS branches of a star apart, with the selected tail named", flush=True)
        print("PASS selected lines named on their own axes", flush=True)
        print("PASS wires go round the nodes they do not end at", flush=True)

        study = publish_study(root / "study-project")
        with workspace(browser, entrypoint, root / "study", study.parent) as page:
            study_answers(page, study)
        print("PASS summary, worst case, network by site and file refresh", flush=True)

        paged_time = publish_paged_timed_cut(root / "paged-timed-cut-project")
        with workspace(
            browser, entrypoint, root / "paged-timed-cut", paged_time
        ) as page:
            paged_disclosure_priority(page)
            places_of_loss(page)
            greatest_loss_first(page)
        print("PASS manual disclosure and page priority on a timed cut", flush=True)
        print("PASS places of loss select their link on the Timeline", flush=True)
        print("PASS Timeline opens on the greatest loss of a question", flush=True)
    print("PASS installed NetLab UI browser smoke", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(clean_error(error)) from None
