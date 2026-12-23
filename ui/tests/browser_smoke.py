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
    read_run,
    run_jobs,
)
from netlab.results import Quantity

WAIT = 15_000
JOB_WAIT = 90_000
VARIANTS = {
    "shared": (0, ("a", "b")),
    "upgraded": (0, ("a", "b")),
    "rerouted": (80, ("a",)),
}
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
                # The address keeps no key: a copied link opens in this session only.
                expect(page).to_have_url(
                    re.compile(rf"^{re.escape(origin)}/(#/study)?$")
                )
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


def project_panel(page: Page) -> Locator:
    return page.get_by_role("main").get_by_role("region", name="Project", exact=True)


def panel_tab(page: Page, name: str) -> Locator:
    return page.get_by_role("navigation", name="Workspace", exact=True).get_by_role(
        "button", name=name, exact=True
    )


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


def source_beside_views(page: Page) -> None:
    """An unsaved source and its selection stay while the panel beside it changes."""
    panel = project_panel(page)
    batch = panel.get_by_role("group", name="shared.yaml", exact=True)
    editor = panel.get_by_role("textbox", name="Source text", exact=True)
    state = panel.get_by_role("status", name="Source validation", exact=True)
    graph = panel.get_by_role("region", name="Source preview", exact=True)
    selected = graph.get_by_role("region", name="Selected topology object", exact=True)
    separator = page.get_by_role("separator", name="Resize source and view", exact=True)
    wire_b = '{"kind":"wire","id":["b","DC1","PoP2"]}'

    def unchanged(version: str, preview: bool = True) -> None:
        expect(editor).to_be_visible()
        expect(editor).to_contain_text("# kept across panels")
        expect(state).to_have_attribute("data-draft-version", version)
        expect(state).to_have_attribute("data-preview-state", "accepted")
        if preview:
            expect(selected).to_have_attribute("data-object-ref", wire_b)

    dialogs: list[str] = []

    def refuse_dialog(dialog: Dialog) -> None:
        dialogs.append(dialog.message)
        dialog.dismiss()

    page.on("dialog", refuse_dialog)
    files = project_files(page)
    files.get_by_role("checkbox", name="Run shared.yaml", exact=True).check()
    files.get_by_role("button", name="shared.yaml", exact=True).click()
    expect(state).to_have_attribute("data-preview-state", "accepted")
    graph.get_by_role("searchbox", name="Find topology objects", exact=True).fill("b")
    graph.get_by_role("combobox", name="Topology object", exact=True).select_option(
        label="Link b · DC1 ↔ PoP2"
    )
    expect(selected).to_have_attribute("data-object-ref", wire_b)
    editor.press("ControlOrMeta+End")
    with page.expect_response(lambda response: inspection_reply(response, "preview")):
        page.keyboard.insert_text("# kept across panels\n")
    expect(state).to_have_attribute("data-preview-state", "accepted")
    expect(panel.locator('[data-unsaved="true"]')).to_have_text("Unsaved")
    version = state.get_attribute("data-draft-version") or ""

    # Keyboard: from the network to the run and back.
    panel_tab(page, "Network preview").focus()
    page.keyboard.press("Tab")
    expect(panel_tab(page, "Run")).to_be_focused()
    page.keyboard.press("Enter")
    expect(panel_tab(page, "Run")).to_have_attribute("aria-pressed", "true")
    expect(batch).to_be_visible()
    expect(graph).to_be_hidden()
    unchanged(version, preview=False)
    # Network mode shows this draft's preview in place of the run, with the same object.
    panel.get_by_role("button", name="Network", exact=True).press("Enter")
    expect(panel_tab(page, "Network preview")).to_have_attribute("aria-pressed", "true")
    expect(panel_tab(page, "Run")).to_have_attribute("aria-pressed", "false")
    expect(batch).to_be_hidden()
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
    panel_tab(page, "Run").click()
    expect(separator).to_have_attribute("aria-valuenow", "60")

    # A panel beside Model brings back Split.
    panel.get_by_role("button", name="Model", exact=True).press("Enter")
    expect(batch).to_be_hidden()
    panel_tab(page, "Network preview").click()
    expect(panel.get_by_role("button", name="Split", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    unchanged(version)

    # Up to 768 px one panel shows at a time; the toggle reaches the other side.
    page.set_viewport_size({"width": 375, "height": 812})
    expect(separator).to_be_hidden()
    panel_tab(page, "Run").click()
    expect(batch).to_be_visible()
    expect(editor).to_be_hidden()
    panel.get_by_role("button", name="Show source", exact=True).press("Enter")
    expect(editor).to_be_visible()
    expect(batch).to_be_hidden()
    panel.get_by_role("button", name="Show run", exact=True).press("Enter")
    expect(batch).to_be_visible()
    expect(editor).to_be_hidden()
    page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")
    page.set_viewport_size({"width": 1280, "height": 900})
    panel_tab(page, "Network preview").click()
    unchanged(version)
    assert not dialogs, dialogs
    page.remove_listener("dialog", refuse_dialog)
    # Undo the edit so the next example opens without a question.
    editor.press("ControlOrMeta+z")
    expect(panel.locator('[data-unsaved="false"]')).to_have_text("Saved")


def project_files(page: Page) -> Locator:
    disclosure = open_disclosure(project_panel(page), "Project files")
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


def edit_run_reopen(page: Page, project: Path) -> Path:
    panel = project_panel(page)
    files = panel.get_by_role("complementary", name="Files", exact=True)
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
    panel_tab(page, "Run").click()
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
    panel_tab(page, "Network preview").click()
    expect(progress).to_be_hidden()
    footer.get_by_role(
        "button", name="Batch · completed · 1 of 1 published", exact=True
    ).press("Enter")
    expect(progress.get_by_role("heading", name="Batch progress")).to_be_focused()

    output = directory_input(batch, "Results folder", project)
    (publication,) = output.glob("*.run.json")
    # The Run tab was a command, so the saved draft is checked again; let it finish.
    expect(validation).to_have_attribute("data-preview-state", "accepted")
    progress.get_by_role("link", name="Open study", exact=True).click()
    settled(page)
    # One run without a failure study opens as its only case.
    main = page.get_by_role("main")
    expect(main.get_by_role("heading", level=2).first).to_have_text(
        "No traffic is lost"
    )
    # The one file of these records opens from their answer.
    page.get_by_role("banner").get_by_role("link", name="Edit study").click()
    expect(panel.get_by_role("heading", name=source.name, exact=True)).to_be_visible()
    expect(editor).to_contain_text("rate: 7")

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
    panel = project_panel(page)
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
    # A change of the panel waits for the save, so its reply cannot be lost.
    saves: list[Route] = []
    page.route("**/api/v1/save", lambda route: saves.append(route), times=1)
    with page.expect_request("**/api/v1/save"):
        button("Save").press("Enter")
    panel_tab(page, "Run").press("Enter")
    expect(panel_tab(page, "Network preview")).to_have_attribute("aria-pressed", "true")
    expect(panel_tab(page, "Run")).to_have_attribute("aria-pressed", "false")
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
    hold_texts.add(revised)
    with page.expect_request("**/api/v1/preview"):
        button("Preview").press("Enter")
    abandoned = revised + "# Pending workbench preview\n"
    page.clock.install()
    editor.fill(abandoned)
    expect(validation).to_have_attribute("data-preview-state", "pending")
    page.clock.fast_forward(500)
    # Opening another source replaces this draft.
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


def workbench_inputs_and_records(page: Page, model: Path, publication: Path) -> None:
    """One choice of inputs for the draft and its run, and a draft kept until released."""
    panel = project_panel(page)
    files = panel.get_by_role("complementary", name="Files", exact=True)
    source = panel.get_by_role("region", name="Source workbench", exact=True)
    editor = source.get_by_role("textbox", name="Source text", exact=True)
    validation = source.get_by_role("status", name="Source validation", exact=True)
    original = model.read_text(encoding="utf-8")

    def button(scope: Locator, name: str) -> Locator:
        return scope.get_by_role("button", name=name, exact=True)

    def library(scope: Locator) -> Locator:
        return open_disclosure(scope, "Libraries").get_by_role(
            "checkbox", name="library.yaml", exact=True
        )

    def check_preview() -> None:
        expect(validation).to_have_attribute("data-preview-state", "accepted")

    button(files, model.name).press("Enter")
    check_preview()
    files = project_files(page)
    files.get_by_role("checkbox", name=f"Run {model.name}", exact=True).check()
    panel_tab(page, "Run").click()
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

    # A refused question and a refused open both leave the draft as it was.
    dirty = commented.replace("rate: 7", "rate: 6")
    editor.fill(dirty)
    check_preview()
    version = validation.get_attribute("data-draft-version") or ""
    record = button(project_files(page), publication.name)
    page.once("dialog", lambda dialog: dialog.dismiss())
    record.press("Enter")
    expect(editor).to_be_editable()
    expect(validation).to_have_attribute("data-draft-version", version)

    held: list[Route] = []

    def hold_open(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/open", hold_open)
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_request("**/api/v1/open"):
        record.press("Enter")
    expect(editor).not_to_be_editable()
    held.pop().fulfill(
        status=409,
        json={"error": {"code": "conflict", "message": "The artifact could not open."}},
    )
    expect(
        panel.get_by_role("alert").filter(has_text="The artifact could not open.")
    ).to_be_visible()
    expect(editor).to_be_editable()
    expect(validation).to_have_attribute("data-draft-version", version)
    expect(editor).to_contain_text("rate: 6")
    page.unroute("**/api/v1/open", hold_open)

    # Released once, the draft gives way to the record without a second question.
    page.once("dialog", lambda dialog: dialog.accept())
    record.press("Enter")
    settled(page)
    expect(page.get_by_role("main").get_by_role("heading", level=2).first).to_have_text(
        "No traffic is lost"
    )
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
        panel = project_panel(page)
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
        for control in (
            files.get_by_role("button", name=second.name, exact=True),
            files.get_by_role("button", name="New model", exact=True),
            panel_tab(page, "Run"),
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


def inspection_reply(response: Response, route: str, **selection: object) -> bool:
    if (
        response.request.method != "POST"
        or urlsplit(response.url).path != f"/api/v1/{route}"
    ):
        return False
    body = response.request.post_data_json
    return all(body.get(field) == value for field, value in selection.items())


SETTLE = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"


PODS, PLANES = 4, 2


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


SPOKES = 32
TWINS = ("parallel-ab-1", "parallel-ab-2")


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


def refreshed_files(page: Page, publication: Path) -> None:
    """A file added meanwhile is listed on request, and its slow opening is told."""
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

    settled(page)
    statement = page.get_by_role("main").get_by_role("heading", level=2).first
    expect(page.get_by_role("table", name="Variants", exact=True)).to_be_visible()
    page.get_by_role("table", name="Failures involved", exact=True).get_by_role(
        "link"
    ).first.click()
    expect(statement).to_contain_text(re.compile(r"^\d0 of 70 Gb/s lost"))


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

    files = page.url.partition("#")[0] + "#edit"
    page.goto("about:blank")
    page.goto(files, wait_until="domcontentloaded")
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
    page.goto(files, wait_until="domcontentloaded")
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


def demo_study(page: Page) -> None:
    """Without a project NetLab runs its first example and shows the answer grow."""
    settled(page)
    summary = page.get_by_role("table", name="Variants", exact=True)
    for name in VARIANTS:
        expect(summary.get_by_role("rowheader", name=re.compile(name))).to_be_visible(
            timeout=JOB_WAIT
        )
    # Its records come from three models, so the way back is the list of files.
    page.get_by_role("banner").get_by_role("link", name="Files", exact=True).click()
    files = project_files(page)
    for name in VARIANTS:
        expect(
            files.get_by_role("button", name=f"{name}.yaml", exact=True)
        ).to_be_visible()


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
            # Another browser has no key of this session, even with the same link.
            with closing(browser.new_context(service_workers="block")) as stranger:
                anonymous = stranger.new_page()
                anonymous.goto(page.url, wait_until="domcontentloaded")
                gate = anonymous.get_by_role("heading", name="Launch NetLab")
                expect(gate).to_be_visible(timeout=WAIT)
            demo_study(page)
        print("PASS the first launch opens the study it runs", flush=True)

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
            source_beside_views(page)
        print("PASS unsaved source and selection kept beside each panel", flush=True)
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
            workbench_inputs_and_records(page, trial, earlier)
        print("PASS synchronized inputs and a draft kept until released", flush=True)

        keyboard_line_edits(browser, entrypoint, root)
        draft_and_recovery(browser, entrypoint, root)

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
            refreshed_files(page, study)
        print("PASS refreshed files and a slow opening", flush=True)
    print("PASS installed NetLab UI browser smoke", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(clean_error(error)) from None
