"""Smoke-test the installed UI and SDK from outside the checkout.

Run with python -IB after installing the NetLab wheel with the sim extra,
Python Playwright, and its Chromium browser. Use --section to run one independent section
(repeat it for several sections). Use --single-process if Chromium cannot
start its renderer subprocesses.
"""

import argparse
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
from contextlib import closing, contextmanager, nullcontext, suppress
from fractions import Fraction
from importlib import import_module, metadata
from importlib.resources import files as package_files
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from traceback import extract_tb
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import (  # pyright: ignore[reportMissingImports]
    Browser,
    BrowserContext,
    BrowserType,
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
    TimeSelection,
    read_run,
    readings,
    run_jobs,
    write_plan,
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


def cancelled_preview(response: Response) -> bool:
    """The editor gave up this preview for another file. A busy reader is an error."""
    return (
        urlsplit(response.url).path == "/api/v1/preview"
        and response.status == 409
        and response.json()["error"]["code"] == "cancelled"
    )


@contextmanager
def browser_context(
    browser: Browser | BrowserType, *, touch: bool = False
) -> Iterator[BrowserContext]:
    if isinstance(browser, BrowserType):
        # Single-process Chromium can exit when its context closes. Give each
        # context its own browser and close the browser directly.
        with closing(browser.launch(args=["--single-process"])) as single:
            yield single.new_context(service_workers="block", has_touch=touch)
    else:
        with closing(
            browser.new_context(service_workers="block", has_touch=touch)
        ) as context:
            yield context


@contextmanager
def workspace(
    browser: Browser | BrowserType,
    entrypoint: Path,
    directory: Path,
    project: Path | None = None,
    refusals: tuple[str, ...] = (),
    *,
    touch: bool = False,
    address: str | None = None,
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
            with browser_context(browser, touch=touch) as context:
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
                    elif (
                        status >= 400
                        and (path, status) != ("/favicon.ico", 404)
                        and not cancelled_preview(response)
                    ):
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
                if address is None:
                    page.goto(url, wait_until="domcontentloaded")
                    # The address keeps no key: a copied link opens in this session only.
                    expect(page).to_have_url(
                        re.compile(rf"^{re.escape(origin)}/(#/study)?$")
                    )
                else:
                    context.add_init_script(
                        f"localStorage.setItem('netlab-ui-token', {json.dumps(token)})"
                    )
                    page.goto(origin + address, wait_until="domcontentloaded")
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


def find_object(graph: Locator, query: str, label: str) -> None:
    search = graph.get_by_role("searchbox", name="Find topology objects", exact=True)
    search.fill(query)
    search.press("Enter")
    graph.get_by_role("button", name=label, exact=True).click()


def duct_links(scope: Locator, text: str) -> None:
    """Two links of the shared example run through one duct."""
    through = scope.get_by_role("region", name="Links through the object", exact=True)
    expect(through.get_by_role("heading")).to_have_text("Links through duct")
    expect(through).to_contain_text(text)
    expect(through.get_by_role("listitem")).to_contain_text(
        ["a (DC1 ↔ PoP1)", "b (DC1 ↔ PoP2)"]
    )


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
    find_object(graph, "PoP2", "b (DC1 ↔ PoP2)")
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
    # The card of a duct lists the links through it, and each leads to its own.
    search = graph.get_by_role("searchbox", name="Find topology objects", exact=True)
    search.fill("duct")
    search.press("Enter")
    duct_links(graph, "2 links · capacity 200 Gb/s")
    graph.get_by_role("button", name="a (DC1 ↔ PoP1)", exact=True).click()
    expect(selected.get_by_role("heading")).to_have_text("Link a · DC1 ↔ PoP1")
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


def press(control: Locator, key: str = "Enter") -> None:
    """A key does not wait for its control to be enabled, as a click does."""
    expect(control).to_be_enabled()
    control.press(key)


def replace_source(editor: Locator, text: str) -> None:
    """Replace the whole source as a person does, with the keys.

    fill() selects the text and inserts the new one in two calls. The editor can put
    its cursor back between them, and the old text stays.
    """
    expect(editor).to_be_editable()
    editor.press("ControlOrMeta+A")
    editor.page.keyboard.insert_text(text)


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
    replace_source(editor, MODEL)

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
        "The reply names another file than the one you saved. Check the files before you save again.",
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
    invalid = MODEL + "invalid: [}\n"
    replace_source(editor, invalid)
    with page.expect_response(
        lambda response: inspection_reply(response, "save", name=source.name)
    ) as saved_draft:
        save.click()
    assert saved_draft.value.status == 200
    assert saved_draft.value.request.post_data_json["new_model_prefix"] == prefix
    assert saved_draft.value.json()["text"] == invalid
    assert source.read_text(encoding="utf-8") == invalid
    expect(validation).to_have_text("Draft saved with source errors.")
    expect(panel.get_by_role("button", name="Split", exact=True)).to_have_attribute(
        "aria-pressed", "true"
    )
    files = project_files(page)
    expect(files.get_by_role("button", name=source.name, exact=True)).to_be_visible()
    page.keyboard.press("Escape")
    expect(files).to_be_hidden()
    panel.get_by_role("alert").filter(has_text="Check failed").get_by_role(
        "button", name=f"Line {line}, column 11", exact=True
    ).press("Enter")
    expect(editor).to_be_focused()

    preview.click()
    alert = panel.get_by_role("alert").filter(has_text="Preview failed")
    alert.get_by_role("button", name=f"Line {line}, column 11", exact=True).click()
    expect(editor).to_be_focused()
    assert source.read_text(encoding="utf-8") == invalid

    edited = MODEL.replace("rate: 3", "rate: 7")
    replace_source(editor, edited)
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
    source_link(page).click()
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
    status = graph.get_by_role("status", name="Preview status", exact=True)
    lines = graph.locator(".net-canvas .net-line")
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
    expect(status).to_be_hidden()
    expect(lines).to_have_count(4)
    find_object(graph, "PoP2", "b (DC1 ↔ PoP2)")
    expect(graph.locator(".net-line[data-picked] title")).to_contain_text(
        "West ↔ South"
    )
    expect(selected).to_have_attribute(
        "data-object-ref", '{"kind":"wire","id":["b","DC1","PoP2"]}'
    )

    invalid = rerouted + "invalid: [}\n"
    with page.expect_response(
        lambda response: inspection_reply(response, "preview", text=invalid)
    ) as refusal:
        replace_source(editor, invalid)
    assert refusal.value.status == 400
    expect(validation).to_have_attribute("data-preview-state", "refused")
    # The last valid network stays, marked, without the facts of its draft.
    expect(status).to_have_text(
        "Last valid network. Fix line 35 to update the preview."
    )
    expect(lines).to_have_count(4)
    expect(graph.locator("[data-count]:visible")).to_have_count(0)
    button("Line 35, column 11").press("Enter")
    expect(editor).to_be_focused()
    replace_source(editor, original)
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
    page.set_viewport_size({"width": 320, "height": 760})
    expect(panel.locator(".project-files-disclosure")).not_to_have_attribute("open", "")
    page.evaluate("window.scrollTo(0, 0)")
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    canvas = graph.locator(".net-canvas")
    assert canvas.evaluate("(svg) => svg.getBoundingClientRect().top") < 600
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
    press(files.get_by_role("button", name="trial.yaml", exact=True))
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
    replace_source(editor, revised)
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
    press(button("Run batch"))
    expect(
        panel.get_by_role("alert").filter(has_text="The selected source changed.")
    ).to_be_visible()
    assert list(duct.parent.glob("*/*.run.json")) == [publication]
    hold_texts.add(revised)
    with page.expect_request("**/api/v1/preview"):
        button("Preview").press("Enter")
    abandoned = revised + "# Pending workbench preview\n"
    page.clock.install()
    replace_source(editor, abandoned)
    expect(validation).to_have_attribute("data-preview-state", "pending")
    page.clock.fast_forward(500)
    # Opening another source replaces this draft.
    trial_id = validation.get_attribute("data-source-id") or ""
    files = project_files(page)
    page.once("dialog", lambda dialog: dialog.accept())
    press(files.get_by_role("button", name=duct.name, exact=True))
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

    press(button(files, model.name))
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
            press(changed, "Space")
        assert preview.value.ok
        assert bool(preview.value.request.post_data_json["libraries"]) is selected
        expect(changed).to_be_checked(checked=selected)
        expect(other).to_be_checked(checked=selected)
        expect(changed).to_be_focused()
        expect(sibling).to_be_checked()

    commented = original + "# Same model document\n"
    replace_source(editor, commented)
    check_preview()
    with page.expect_response(
        lambda response: inspection_reply(response, "save", text=commented)
    ) as saved:
        press(button(panel, "Save"))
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
        press(button(panel, "Run batch"))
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
    replace_source(editor, dirty)
    check_preview()
    version = validation.get_attribute("data-draft-version") or ""
    record = button(project_files(page), publication.name)
    page.once("dialog", lambda dialog: dialog.dismiss())
    press(record)
    expect(editor).to_be_editable()
    expect(validation).to_have_attribute("data-draft-version", version)

    held: list[Route] = []

    def hold_open(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/open", hold_open)
    page.once("dialog", lambda dialog: dialog.accept())
    with page.expect_request("**/api/v1/open"):
        press(record)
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
    press(record)
    settled(page)
    expect(page.get_by_role("main").get_by_role("heading", level=2).first).to_have_text(
        "No traffic is lost"
    )
    assert model.read_text(encoding="utf-8") == commented


def keyboard_line_edits(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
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
                press(control, key)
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


# Three cities, one of two sites; the links ab and ac share the way from a to j.
MAPPED = """\
physical:
  a: {attrs: {lat: 40, lon: -100}, physical: {one: {}, two: {}}}
  b: {attrs: {lat: 44, lon: -90}}
  c: {attrs: {lat: 36, lon: -90}}
  j: {attrs: {lat: 40, lon: -94}}
  aj: {ends: [a, j], length: 1}
  jb: {ends: [j, b]}
  jc: {ends: [j, c]}
  ab: {ends: [a, b], segments: [aj, jb]}
  ac: {ends: [a, c], segments: [aj, jc]}
network:
  nodes: {a: {location: /a/one}, z: {location: /a/two}, b: {location: /b}, c: {location: /c}}
  links:
    ab: {ends: [a, b], capacity: 100, via: ab}
    ac: {ends: [a, c], capacity: 300, via: ac}
    az: {ends: [a, z], capacity: 10}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {d: {source: b, destination: c, rate: 10}}
"""


def draft_map(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    """The map of a draft leads to its text and stays, marked, while the draft is wrong."""
    project = root / "map-project"
    project.mkdir()
    (project / "map.yaml").write_text(MAPPED, encoding="utf-8")
    (project / "wrong.yaml").write_text("network: [}\n", encoding="utf-8")
    refusals = ("/api/v1/preview", "/api/v1/preview")
    with workspace(browser, entrypoint, root / "map", project, refusals) as page:
        project_files(page).get_by_role("button", name="map.yaml", exact=True).click()
        panel = project_panel(page)
        editor = panel.get_by_role("textbox", name="Source text", exact=True)
        graph = panel.get_by_role("region", name="Source preview", exact=True)
        status = graph.get_by_role("status", name="Preview status", exact=True)
        selected = graph.get_by_role("region", name="Selected topology object")
        found = graph.get_by_role("region", name="Topology objects", exact=True)
        routes = graph.locator(".net-ground .net-route")
        expect(routes).to_have_count(3)
        expect(graph).to_contain_text("3 links · 4 sites and 3 connections between")
        expect(graph).to_contain_text("1 elements are shorter than the distance")

        # A city opens; the one link between its sites is chosen without a list.
        graph.locator(".net-place", has_text="2 sites").click()
        expect(graph.locator(".net-inset .net-place")).to_have_count(2)
        expect(found.get_by_role("button", name="a/two", exact=True)).to_be_visible()
        graph.locator(".net-inset .net-line").dispatch_event("click")
        expect(selected.get_by_role("heading")).to_have_text("Link az · a ↔ z")
        graph.locator(".net-close").dispatch_event("click")
        expect(graph.locator(".net-inset")).to_have_count(0)
        expect(graph.locator(".net-place[data-picked]")).to_contain_text("2 sites")

        # The shared way lists its connections, and a link of it leads to its text.
        routes.filter(has_text="2 links").dispatch_event("click")
        expect(found).to_contain_text("Shared route")
        found.get_by_role("button", name="ab (a ↔ b)", exact=True).click()
        expect(graph.locator(".net-route[data-picked]")).to_have_count(2)
        selected.get_by_role("button", name="Go to capacity", exact=True).click()
        expect(editor).to_be_focused()
        page.keyboard.insert_text("[}")
        expect(status).to_have_text(re.compile(r"^Last valid network\. Fix line 14 "))
        expect(routes).to_have_count(3)
        expect(selected).to_be_hidden()
        page.keyboard.press("ControlOrMeta+z")
        selected.get_by_role("button", name="Go to capacity", exact=True).click()
        page.keyboard.insert_text("40")
        expect(selected).to_contain_text("a → b · 40")
        expect(graph).to_contain_text("a → b capacity: 100 Gb/s → 40 Gb/s")
        expect(status).to_be_hidden()

        # A demand shows its ends, and the layers show the links above the routes.
        search = graph.get_by_role("searchbox", name="Find topology objects")
        search.fill("d")
        search.press("Enter")
        expect(selected).to_have_attribute(
            "data-object-ref", '{"kind":"demand","id":"d"}'
        )
        expect(graph.locator(".net-canvas .net-demand")).to_have_count(1)
        graph.get_by_role("button", name="Layers", exact=True).click()
        expect(graph.locator(".net-plane-name")).to_have_text(["Links", "Routes"])
        graph.get_by_role("button", name="Back to map", exact=True).click()

        # Another file has no network of its own yet, so nothing stands in for it.
        files = project_files(page)
        page.once("dialog", lambda dialog: dialog.accept())
        files.get_by_role("button", name="wrong.yaml", exact=True).click()
        expect(status).to_have_text(re.compile("^Fix line 1 "))
        expect(graph.locator(".net-canvas")).to_be_hidden()


def draft_and_recovery(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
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


PODS, PLANES = 4, 2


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
    involved = page.get_by_role("table", name="Failures involved", exact=True)
    involved.locator("tbody tr").first.get_by_role("link").last.click()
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

# The second of its three rows draws failures until its deadline, so a run of this study
# stays unfinished for as long as that deadline, with one row ready and one still to come.
HELD_STUDY = """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {a: {}, b: {}, c: {}}
  links:
    ab: {ends: [a, b], capacity: 6}
    ac: {ends: [a, c], capacity: 6}
    bc: {ends: [b, c], capacity: 6}
domains:
  net:
    nodes: '**'
    forwarding: {routing: shortest_paths}
demands:
  east: {source: a, destination: c, rate: 10}
  west: {source: b, destination: c, rate: 4}
failures:
  one: {links: '**', any: 1}
questions:
  placed: {type: placement, demands: '*', failures: one, seed: 1, iterations: $draws}
study:
  vars: {draws: [20, 1000000000, 30]}
  metrics: [delivered, bac]
  bw_levels: [0.5, 0.9]
  baseline: {draws: 20}
  significance: 0.05
  family: per_metric
  claims:
    area: {variant: 1000000000, metric: bac.area, normalization: difference}
    half: {variant: 1000000000, metric: bac.bw_at_50, normalization: difference}
    ready: {variant: 30, metric: bac.area, normalization: difference}
"""

# Two cuts at once among six pieces of three routes: 15 equal pairs. The pieces of one route
# take down the same link, so three pieces, two pieces and one piece make three groups.
# Four links between two sites are held by one, which fails whole or from one end.
BUNDLED_STUDY = """\
units: {rate: Gb/s}
physical:
  Denver: {attrs: {lat: 39.7, lon: -105.0}}
  Omaha: {attrs: {lat: 41.3, lon: -95.9}}
  Topeka: {attrs: {lat: 39.0, lon: -95.7}}
network:
  nodes:
    d: {location: /Denver, nodes: {r: {count: 2}}}
    o: {location: /Omaha, nodes: {r: {count: 2}}}
    t: {location: /Topeka}
  links:
    side: {ends: ['d/r[1]', t], capacity: 5}
    trunk: {ends: [d, o], links: {wire: {ends: [d/r, o/r], capacity: $cap}}}
domains:
  net:
    nodes: '**'
    forwarding: {routing: shortest_paths, admission: controlled}
demands:
  east: {source: 'd/r[1]', destination: 'o/r[1]', rate: 4}
  west: {source: 'o/r[1]', destination: 'd/r[1]', rate: 3}
failures:
  cut:
    modes:
      - {weight: 2, failures: [{links: trunk}]}
      - {weight: 1, failures: [{links: trunk, from: d}]}
questions:
  placed: {type: placement, demands: '*', failures: cut}
study:
  vars:
    design: {small: {cap: 5}, large: {cap: 10}}
  metrics: [delivered]
"""

# Two seeds of one variant, each with one certain cut: together the cut is still certain.
POOLED_STUDY = """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links: {L: {ends: [A, B], capacity: $seed}}
domains:
  net:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands: {d: {source: A, destination: B, rate: $rate}}
failures: {cut: {links: L}}
questions: {probe: {type: placement, demands: d, failures: [cut]}}
study:
  vars:
    seed: [10, 20]
    design: {V: {rate: 5}}
  metrics: [delivered]
"""

# One variant whose first seed weighs its failures by probability and whose second draws them.
MIXED_STUDY = """\
units: {rate: Gb/s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links: {L: {ends: [A, B], capacity: 80}}
domains:
  net:
    nodes: '**'
    forwarding: {routing: centralized_te, admission: controlled, source_allocation: optimized}
demands: {d: {source: A, destination: B, rate: $rate}}
failures: {cut: {links: L}}
questions: {probe: $probe}
study:
  vars:
    seed:
      one:
        probe: {type: placement, demands: d, failures: [cut]}
      two:
        probe: {type: placement, demands: d, failures: [cut], iterations: 7, seed: 2}
    design: {V: {rate: 5}}
  metrics: [delivered]
"""

GROUPED_STUDY = """\
units: {rate: Gb/s, length: km}
physical:
  Denver: {attrs: {lat: 39.7, lon: -105.0}}
  Omaha: {attrs: {lat: 41.3, lon: -95.9}}
  Topeka: {attrs: {lat: 39.0, lon: -95.7}}
  east1: {}
  east2: {}
  north1: {}
  e1: {ends: [Denver, east1], length: 300}
  e2: {ends: [east1, east2], length: 300}
  e3: {ends: [east2, Topeka], length: $last}
  n1: {ends: [Denver, north1], length: 400}
  n2: {ends: [north1, Omaha], length: 450}
  k1: {ends: [Topeka, Omaha], length: 270}
  east: {ends: [Denver, Topeka], segments: [e1, e2, e3]}
  north: {ends: [Denver, Omaha], segments: [n1, n2]}
network:
  nodes: {d: {location: /Denver}, o: {location: /Omaha}, t: {location: /Topeka}}
  links:
    dt: {ends: [d, t], capacity: $cap, via: east}
    do: {ends: [d, o], capacity: $cap, via: north}
    to: {ends: [t, o], capacity: 4, via: k1}
domains:
  net:
    nodes: '**'
    forwarding: {routing: shortest_paths, admission: controlled}
demands:
  east: {source: d, destination: t, rate: 8}
  north: {source: d, destination: o, rate: 3}
failures:
  cut: {physical: [e1, e2, e3, n1, n2, k1], any: 2}
questions:
  placed: {type: placement, demands: '*', failures: cut}
study:
  vars:
    design:
      small: {cap: 10, last: 100}
      large: {cap: 40, last: 300}
  metrics: [delivered, bac]
  bw_levels: [0.9]
  baseline: {design: small}
"""


def run_study(page: Page, name: str, rows: int) -> None:
    """Run every row of a study file from the editor and open its answer."""
    project_files(page).get_by_role("button", name=name, exact=True).click()
    panel = page.get_by_role("main").get_by_role("region", name="Project", exact=True)
    expect(panel.get_by_role("heading", name=name, exact=True)).to_be_visible()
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
    # Machines differ in the width of their letters. Those of a typewriter are
    # wider than in the usual fonts and about the same on every machine.
    for font in (None, '"Courier New", monospace'):
        if font:
            page.evaluate(
                """font => {
                    const sheet = new CSSStyleSheet();
                    sheet.replaceSync(`* { font-family: ${font} !important; }`);
                    document.adoptedStyleSheets.push(sheet);
                }""",
                font,
            )
        for width in (320, 375):
            page.set_viewport_size({"width": width, "height": 780})
            taken = page.evaluate("document.documentElement.scrollWidth")
            where = urlsplit(page.url).fragment.partition("?")[0]
            assert taken == width, f"{where} is {taken}px in {width}px, font: {font}"
    page.evaluate("document.adoptedStyleSheets.pop()")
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
    cell = kinds.get_by_role(
        "button", name=re.compile(r"^links ab and bc.*, 9: 16\.67%$")
    )
    # The kind is named by what it fails, and the rule is there on hover.
    expect(
        kinds.get_by_role("rowheader", name=re.compile("^links ab and bc"))
    ).to_have_attribute("title", "works/modes/[1]/failures/[0]")
    cell.click()
    expect(cell).to_have_attribute("aria-pressed", "true")
    involved = page.get_by_role("table", name="Failures involved", exact=True)
    for link in ("a – b", "b – c"):
        expect(table_row(involved, link).get_by_role("cell").nth(1)).to_have_text("0%")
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
    cell = kinds.get_by_role(
        "button", name=re.compile(r"^links ab and bc.*, 6: 16\.67%$")
    )
    cell.click()
    expect(cell).to_have_attribute("aria-pressed", "true")
    involved = page.get_by_role("table", name="Failures involved", exact=True)
    drawing: list[Route] = []

    def hold_drawing(route: Route) -> None:
        if (route.request.post_data_json or {}).get("map"):
            drawing.append(route)
        else:
            route.fallback()

    page.route("**/api/v1/screens/case", hold_drawing)
    involved.locator("tbody tr").first.get_by_role("link").last.click()
    main = page.get_by_role("main")
    statement = main.get_by_role("heading", level=2).first
    # What is lost, and between which places, is told before the network is drawn.
    expect(statement).to_contain_text("8 of 14 Gb/s lost")
    losses = main.get_by_role("region", name="Demands that lose traffic", exact=True)
    expect(losses.get_by_role("button", name="b → c", exact=True)).to_be_visible()
    expect(main).to_contain_text("Drawing the network…")
    drawing.pop().continue_()
    page.unroute("**/api/v1/screens/case", hold_drawing)
    settled(page)
    expect(main).not_to_contain_text("Drawing the network…")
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


def source_link(page: Page) -> Locator:
    """The link to the editor, once it leads to the one file of the records."""
    link = page.get_by_role("banner").get_by_role("link", name="Files", exact=True)
    expect(link).to_have_attribute("href", re.compile("#edit=."))
    return link


def edited_study(page: Page) -> None:
    """The answer of the last run stays beside the source, signed with its version."""
    reading: list[Route] = []
    page.route("**/api/v1/source", lambda route: reading.append(route), times=1)
    with page.expect_request("**/api/v1/source"):
        source_link(page).click()
    panel = page.get_by_role("main").get_by_role("region", name="Project", exact=True)
    # The list of files is closed. Opened while the study is read, it stays open.
    files = panel.get_by_role("complementary", name="Files", exact=True)
    expect(panel.get_by_text("Project files", exact=True)).to_be_visible()
    expect(files).to_be_hidden()
    project_files(page)
    expect(files).to_be_visible()
    reading.pop().continue_()
    expect(
        panel.get_by_role("heading", name="triangle.yaml", exact=True)
    ).to_be_visible()
    expect(
        files.get_by_role("button", name="triangle.yaml", exact=True)
    ).to_be_enabled()
    page.keyboard.press("Escape")
    expect(files).to_be_hidden()
    state = panel.get_by_role("status", name="Source validation", exact=True)
    expect(state).to_have_attribute("data-preview-state", "accepted", timeout=JOB_WAIT)
    panel.get_by_role("button", name="Previous answer", exact=True).click()
    label = panel.get_by_text(re.compile(r"^Answer of triangle\.yaml, version \w{8}\."))
    expect(label).to_be_visible()
    expect(panel.get_by_role("table", name="Variants", exact=True)).to_be_visible()
    # A group of failures unfolds here as on its own screen.
    involved = panel.get_by_role("table", name="Failures involved", exact=True)
    involved.locator("tbody").get_by_role("button").first.click()
    expect(involved.get_by_role("listitem")).to_have_count(1)
    expect(involved).not_to_contain_text("Reading the whole group…")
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


def running_study(page: Page) -> None:
    """Tables and a case opened during a run follow it and keep what the person did."""
    project_files(page).get_by_role(
        "checkbox", name="Run held.yaml", exact=True
    ).check()
    page.keyboard.press("Escape")
    panel_tab(page, "Run").click()
    panel = project_panel(page)
    panel.get_by_role("textbox", name="Solve deadline (s)", exact=True).fill("25")
    panel.get_by_role("button", name="Run study", exact=True).click()
    expect(panel.get_by_text("1 of 3 published", exact=True)).to_be_visible(
        timeout=JOB_WAIT
    )
    panel.get_by_role("link", name="Open study", exact=True).click()
    # No verdict stands on rows that are still to come.
    main = page.get_by_role("main")
    expect(main).to_contain_text("1 of 3 rows ready so far")
    claims = main.get_by_role("list", name="Claims", exact=True)
    expect(claims).to_have_count(0)
    # Each variant has a row of its own from the start, with the readings of its own rows.
    variants = main.get_by_role("table", name="Variants", exact=True)
    expect(variants.locator("tbody").get_by_role("rowheader")).to_have_text(
        [
            re.compile(r"^20 · baseline$"),
            re.compile("^1000000000.*0 of 1 rows$"),
            re.compile("^30.*0 of 1 rows$"),
        ]
    )
    ready = table_row(variants, re.compile("^20 · baseline$")).get_by_role("cell")
    expect(ready.first).to_contain_text("54.29%")

    # The screen asks for its answer again and again. The group is read once meanwhile.
    held: list[Route] = []

    def hold_composition(route: Route) -> None:
        if "failure_composition" in (route.request.post_data or ""):
            held.append(route)
        else:
            route.fallback()

    page.route("**/api/v1/screens/study", hold_composition)
    involved = main.get_by_role("table", name="Failures involved", exact=True)
    involved.locator("tbody").get_by_role("button").first.click()
    expect(involved.get_by_role("listitem")).to_have_count(1)
    for _ in range(2):
        with page.expect_response("**/api/v1/screens/study"):
            pass
    expect(involved).to_contain_text("Reading the whole group…")
    assert len(held) == 1, held
    held.pop().continue_()
    expect(involved).not_to_contain_text("Reading the whole group…")
    expect(main).to_contain_text("1 of 3 rows ready so far")
    page.unroute("**/api/v1/screens/study", hold_composition)
    page.get_by_role("banner").get_by_role("link", name="Tables", exact=True).click()
    cases = page.get_by_role("table", name="Cases", exact=True)
    rows = cases.locator("tbody").get_by_role("row")
    missing = page.locator(".tables-missing summary")
    # The first row is ready, the second takes all its time and the third waits for it.
    expect(rows).to_have_count(4)
    expect(missing).to_have_text("Incomplete: 2 results are missing")
    pinned = re.compile("snapshot")
    expect(page).not_to_have_url(pinned)
    link = cases.locator("tbody").get_by_role("link").last.get_attribute("href")
    assert link is not None and "snapshot" not in link
    delivered = cases.get_by_role("textbox", name="Filter Delivery", exact=True)
    delivered.fill("<50%")
    delivered.press("Enter")
    expect(rows).to_have_count(2)
    cases.get_by_role("button", name=re.compile("^Weight")).click()
    order = cases.get_by_role("columnheader", name=re.compile("^Weight"))
    expect(order).to_have_attribute("aria-sort", "descending")
    size = page.viewport_size
    assert size is not None
    page.set_viewport_size({"width": 480, "height": size["height"]})
    region = page.get_by_role("region", name="Cases", exact=True)
    region.evaluate("region => { region.scrollLeft = 90; }")

    with closing(page.context.new_page()) as case:
        case.goto(page.url.partition("#")[0] + link, wait_until="domcontentloaded")
        losses = case.get_by_role("region", name="Demands that lose traffic")
        demand = losses.get_by_role("button", name="a → c", exact=True)
        demand.click()
        expect(demand).to_have_attribute("aria-pressed", "true")
        search = case.get_by_role("textbox", name="Find a link, node or demand")
        search.fill("b")
        expect(case).not_to_have_url(pinned)
        expect(missing).to_have_text("Incomplete: 2 results are missing")

        expect(rows).to_have_count(4, timeout=JOB_WAIT)
        expect(missing).to_have_text("Incomplete: 1 result is missing")
        expect(page).to_have_url(pinned)
        expect(delivered).to_have_value("<50%")
        expect(order).to_have_attribute("aria-sort", "descending")
        assert region.evaluate("region => region.scrollLeft") == 90
        page.set_viewport_size(size)

        expect(case).to_have_url(pinned, timeout=JOB_WAIT)
        expect(case.get_by_role("main").get_by_role("alert")).to_be_empty()
        expect(demand).to_have_attribute("aria-pressed", "true")
        expect(search).to_have_value("b")

    # Claims without a verdict for one reason are one line, which has each of them.
    page.goto(page.url.partition("#")[0] + "#/study", wait_until="domcontentloaded")
    expect(claims.locator(":scope > li")).to_have_count(2)
    common = claims.locator("summary")
    expect(common).to_have_text(
        "2 claims not established · Some planned pairs are unavailable in this selection."
    )
    common.click()
    expect(claims.locator("details").get_by_role("listitem")).to_have_text(
        [re.compile("^area .*0 of 1 pairs"), re.compile("^half .*0 of 1 pairs")]
    )


def grouped_failures(page: Page) -> None:
    """From a group of failures to its cases, to one of them on the map, and back."""
    run_study(page, "grouped.yaml", rows=2)
    involved = page.get_by_role("table", name="Failures involved", exact=True)
    groups = involved.locator("tbody").get_by_role("row")
    expect(groups).to_have_count(3)
    # Of 15 pairs, 12 cut a piece of the east route: 3 of them two pieces of it, once each.
    expect(groups.nth(0)).to_have_text(
        re.compile(r"Denver – Topeka.*3 failed.*80.*20.*60.*100%.*of 80", re.DOTALL)
    )
    expect(groups.nth(1)).to_contain_text("Denver – Omaha")
    # One piece failed, and the row still says what fell.
    expect(groups.nth(2)).to_contain_text("Omaha – Topeka")
    unfold = groups.nth(0).get_by_role("button", name="Denver – Topeka", exact=True)
    held: list[Route] = []

    def hold_composition(route: Route) -> None:
        if "failure_composition" in (route.request.post_data or ""):
            held.append(route)
        else:
            route.fallback()

    page.route("**/api/v1/screens/study", hold_composition)
    unfold.click()
    expect(unfold).to_have_attribute("aria-expanded", "true")
    elements = involved.get_by_role("list", name="Failed elements of Denver – Topeka")
    expect(elements.get_by_role("listitem")).to_have_count(3)
    expect(elements).to_contain_text("e2 · 300 km")
    # The full address is there on hover: of each element, and of a group of one.
    second = elements.get_by_role("listitem").filter(has_text="e2")
    expect(second).to_have_attribute("title", re.compile(r"\be2$"))
    single = involved.get_by_role("button", name="Omaha – Topeka", exact=True)
    expect(single).to_have_attribute("title", re.compile(r"\bk1$"))
    # The elements are there before the whole group is read. Leaving gives up the reading.
    expect(involved).to_contain_text("Reading the whole group…")
    source_link(page)
    assert len(held) == 1, held
    with page.expect_event("requestfailed", lambda request: request == held[0].request):
        groups.nth(0).get_by_role("cell").last.get_by_role("link").click()
    settled(page)
    # The case stays: a reading that was given up draws nothing.
    details = page.get_by_role("region", name="Details", exact=True)
    expect(details.get_by_role("heading", level=2)).to_have_text("Denver – Topeka")
    held[0].abort()
    page.unroute("**/api/v1/screens/study", hold_composition)
    page.go_back()
    expect(involved).to_contain_text("3 elements, 700 km, 3 failed")

    # The same group of another variant has a length of its own, never the one read before.
    kinds = page.get_by_role("region", name="Failure kinds", exact=True)
    held.clear()
    page.route("**/api/v1/screens/study", hold_composition)
    kinds.get_by_role("button", name=re.compile("^cut, large")).click()
    expect(elements).to_contain_text("e3 · 300 km")
    expect(involved).to_contain_text("Reading the whole group…")
    expect(involved).not_to_contain_text("700 km")
    held.pop().continue_()
    page.unroute("**/api/v1/screens/study", hold_composition)
    expect(involved).to_contain_text("3 elements, 900 km, 3 failed")

    count = page.get_by_role("main").get_by_role("status").first
    for number, rows in ((0, 12), (1, 3), (2, 9)):
        groups.nth(0).get_by_role("cell").nth(number).get_by_role("link").click()
        expect(count).to_have_text(re.compile(f"^{rows} rows from {rows} of "))
        named = page.get_by_role("textbox", name="Filter Failure group", exact=True)
        expect(named).to_have_value("= Denver – Topeka")
        page.go_back()
        expect(elements).to_be_visible()

    groups.nth(0).get_by_role("cell").last.get_by_role("link").click()
    expect(details.get_by_role("heading", level=2)).to_have_text("Denver – Topeka")
    expect(details).to_contain_text("3 elements, 900 km")
    links = details.get_by_role("region", name="Links through the object", exact=True)
    expect(links).to_contain_text("1 link, 1 down")
    stretch = page.locator(".net-route[data-picked]")
    expect(stretch).to_have_count(1)
    # Another object is looked at and left, and the group is shown again until it is closed.
    search = page.get_by_role("textbox", name="Find a link, node or demand")
    search.fill("k1")
    search.press("Enter")
    expect(stretch).to_have_count(0)
    details.get_by_role("button", name="Close", exact=True).click()
    expect(stretch).to_have_count(1)
    fits(page)
    page.go_back()
    expect(elements).to_be_visible()


def bundled_failures(page: Page) -> None:
    """A failed bundle of links opens from the study and from its table of cases."""
    run_study(page, "bundled.yaml", rows=2)
    main = page.get_by_role("main")
    kinds = page.get_by_role("region", name="Failure kinds", exact=True)
    involved = page.get_by_role("table", name="Failures involved", exact=True)
    row = involved.locator("tbody").get_by_role("row")
    cases = page.get_by_role("table", name="Cases", exact=True)
    details = page.get_by_role("region", name="Details", exact=True)
    for mode, lost, name, state in (
        (0, "7 of 7 Gb/s lost", "Denver – Omaha down", "down"),
        (1, "4 of 7 Gb/s lost", "Denver – Omaha down from d", "down from d/r"),
    ):
        cell = kinds.get_by_role("button", name=re.compile(rf"modes.\[{mode}\].*small"))
        cell.click()
        expect(cell).to_have_attribute("aria-pressed", "true")
        expect(row).to_have_count(1)
        expect(row).to_contain_text("Denver – Omaha")
        for table in (involved, cases):
            if table is cases:
                row.get_by_role("cell").first.get_by_role("link").click()
                expect(cases.locator("tbody").get_by_role("row")).to_have_count(1)
                expect(cases).to_contain_text("trunk")
            table.locator("tbody").get_by_role("link").last.click()
            settled(page)
            expect(main.get_by_role("alert")).to_be_empty()
            expect(main).to_contain_text(lost)
            # The case says which bundle failed, and in which direction.
            cause = main.locator(".case-statement p[title]")
            expect(cause).to_have_text(name)
            expect(cause).to_have_attribute("title", re.compile(r"^trunk"))
            # Its links are one line of the drawing. The other line stays plain.
            expect(page.locator(".net-route")).to_have_count(2)
            expect(page.locator(".net-route[data-picked]")).to_have_count(1)
            expect(details.get_by_role("heading", level=2)).to_have_text(
                "Denver – Omaha"
            )
            main.get_by_role("button", name="All failed links", exact=True).click()
            expect(details.get_by_role("heading", level=2)).to_have_text("Failed links")
            links = details.get_by_role("listitem")
            expect(links).to_have_count(4)
            for link in links.all():
                expect(link).to_contain_text("trunk/wire")
                expect(link).to_contain_text(state)
            fits(page)
            page.go_back()
            if table is cases:
                page.go_back()
            expect(row).to_have_count(1)


def weighed_failures(page: Page) -> None:
    """Weights of several seeds make one share, and draws never add up with probabilities."""
    involved = page.get_by_role("region", name="Failures involved", exact=True).first
    row = involved.locator("tbody tr").first
    count = page.get_by_role("main").get_by_role("status").first
    run_study(page, "pooled.yaml", rows=2)
    expect(involved).to_contain_text("100% of the probability")
    expect(row).to_have_text(re.compile("100%.*100%.*0%.*100%.*of 100%", re.DOTALL))
    involved.get_by_role("link").first.click()
    expect(count).to_have_text(re.compile("^2 rows from 2 of "))

    source_link(page).click()
    run_study(page, "mixed.yaml", rows=2)
    # Their means stand apart as well.
    variants = page.get_by_role("table", name="Variants", exact=True)
    for unit in ("by probability", "by draws"):
        expect(
            variants.get_by_role("button", name=re.compile(f"^Delivered.*{unit}"))
        ).to_be_visible()
    kinds = page.get_by_role("region", name="Failure kinds", exact=True)
    cells = kinds.get_by_role("button", name=re.compile("^cut, .*: 100%$"))
    expect(cells).to_have_count(2)
    for unit, weight, numbers in (
        ("Probability", "100% of the probability", "100%.*100%.*0%.*100%.*of 100%"),
        ("Share of draws", "7 draws", "7.*7.*0.*100%.*of 7"),
    ):
        part = kinds.locator("div").filter(
            has=page.get_by_role("heading", name=unit, exact=True)
        )
        cell = part.last.get_by_role("button", name=re.compile("^cut, "))
        cell.click()
        expect(cell).to_have_attribute("aria-pressed", "true")
        expect(involved).to_contain_text(weight)
        expect(row).to_have_text(re.compile(numbers, re.DOTALL))
        for link in (involved, row):
            link.get_by_role("link").first.click()
            expect(count).to_have_text(re.compile("^1 row from 1 of "))
            page.go_back()
            expect(involved).to_contain_text(weight)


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
    # The duct that failed says which links it took down.
    page.get_by_role("banner").get_by_role("link", name="Tables", exact=True).click()
    settled(page)
    cases = page.get_by_role("table", name="Cases", exact=True).get_by_role("row")
    failed = cases.filter(has_text="shared").filter(has_text="duct-down")
    failed.get_by_role("link").click()
    settled(page)
    find = page.get_by_role("textbox", name="Find a link, node or demand", exact=True)
    find.fill("duct")
    find.press("Enter")
    details = page.get_by_role("region", name="Details", exact=True)
    details.get_by_role("button", name="Physical: duct", exact=True).click()
    duct_links(details, "2 links, 2 down · capacity 200 Gb/s")
    fits(page)
    path = page.get_by_role("navigation", name="Path", exact=True)
    path.get_by_role("link").first.click()
    settled(page)
    # Its records come from three models, so the way back is the list of files.
    page.get_by_role("banner").get_by_role("link", name="Files", exact=True).click()
    files = project_files(page)
    for name in VARIANTS:
        expect(
            files.get_by_role("button", name=f"{name}.yaml", exact=True)
        ).to_be_visible()


def check_studies(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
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


def check_tables_address(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "tables"
    records = project / "records"
    records.mkdir(parents=True)
    source = project / "model.yaml"
    source.write_text(MODEL, encoding="utf-8")
    report = {
        "metrics": ["delivered"],
        "placement": "delivery",
        "axis": "design",
        "baseline": "design-00",
    }
    jobs = [
        ModelJob(
            name,
            source,
            records / f"{name}.run.json",
            workers=1,
            coordinates={"design": name},
            **readings(report),
        )
        for name in (f"design-{i:02}" for i in range(20))
    ]
    batch = run_jobs(jobs, report=report, processes=2)
    assert batch.study and all(batch[job.row].status == "completed" for job in jobs)
    plan = project / "batch.plan.json"
    write_plan(plan, batch.study)
    shutil.copyfile(plan, records / plan.name)
    address = "/next#/tables?record=records/batch.plan.json&table=runs"
    for width in (1280, 390):
        with workspace(
            browser, entrypoint, root / f"tables-{width}", project, address=address
        ) as page:
            page.set_viewport_size({"width": width, "height": 900})
            runs = page.get_by_role("table", name="Runs", exact=True)
            expect(page.get_by_text("20 of 20 source rows match")).to_be_visible(
                timeout=JOB_WAIT
            )
            expect(runs.locator("tbody tr")).to_have_count(20)
            expect(
                runs.locator("tbody").get_by_role("link", name=jobs[0].row)
            ).to_have_attribute(
                "href", re.compile(r"record=records/design-00\.run\.json")
            )
            page.goto(page.url.split("#", 1)[0] + "#/tables?record=batch.plan.json")
            page.get_by_text("Missing results (20)", exact=True).click()
            expect(page.locator(".tables-missing li")).to_have_count(20)
            expect(page.locator(".tables-missing li").first).to_have_text(
                f"design-00 · Record not found at {project / 'design-00.run.json'}."
            )
    print(
        "PASS direct Tables address and missing paths for twenty records at 1280 and 390 px",
        flush=True,
    )


ACTIONS_MODEL = """\
network: {nodes: {pod: {blueprint: Pod}}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {d: {source: pod/leaf, destination: pod/spine, rate: 3, mode: combine}}
failures: {cut: {links: pod/up, any: 1}}
questions: {q: {type: placement, demands: d}}
"""
ACTIONS_LIBRARY = """\
blueprints:
  Pod:
    nodes: {leaf: {count: 2}, spine: {}}
    links: {up: {ends: [leaf, spine], capacity: 10}}
"""

ACTIONS_OTHER = "network: {nodes: {a: {}}}\n"
ACTIONS_NAMES = "network: {nodes: {a: {}, b: {}}}\n"
ACTIONS_STEPS = """network: {nodes: {a: {}, b: {}}, links: {ab: {ends: [a, b], capacity: 10}}}
recipe:
  - add: {demands: {alpha: {source: a, destination: b, rate: 2}}}
  - add: {demands: {beta: {source: b, destination: a, rate: 2}}}
"""


def check_model_actions(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Run waits for the check of what the page shows, and Save needs only its text."""
    for width in (1280, 390):
        project = root / f"model-actions-{width}"
        project.mkdir()
        (project / "m.yaml").write_text(ACTIONS_MODEL, encoding="utf-8")
        (project / "lib.yaml").write_text(ACTIONS_LIBRARY, encoding="utf-8")
        (project / "other.yaml").write_text(ACTIONS_OTHER, encoding="utf-8")
        (project / "names.yaml").write_text(ACTIONS_NAMES, encoding="utf-8")
        (project / "steps.yaml").write_text(ACTIONS_STEPS, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"model-actions-{width}-home",
            project,
            # A check that a save overtakes names the version before it.
            refusals=("/api/v1/save", *["/api/v1/preview/drawing"] * 2),
            address="/next#/model?file=m.yaml&libraries=lib.yaml&left=yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_actions(page, project)
        with workspace(
            browser,
            entrypoint,
            root / f"model-names-{width}-home",
            project,
            address="/next#/model?file=names.yaml&left=none&select=node:a",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            page_styles(page)
            model_names(page, project / "names.yaml")
            model_history(page, project / "steps.yaml")
    print("PASS actions of the model page at 1280 and 390 px", flush=True)


def page_styles(page: Page) -> None:
    """Another page leaves the look of the model page as it was."""

    def boxes() -> object:
        names = [".bar", ".views", ".finder", ".drawing-host", ".side", ".side input"]
        return page.evaluate(
            "names => names.map(name => {"
            " const { x, y, width, height } ="
            " document.querySelector(`.model ${name}`).getBoundingClientRect();"
            " return [name, x, y, width, height]; })",
            names,
        )

    model = page.evaluate("location.hash")
    expect(page.locator(".side input").first).to_be_visible()
    before = boxes()
    for other in ("results", "case", "study", "tables"):
        page.evaluate(f"location.hash = '#/{other}'")
        expect(page.locator(f"main .page.{other}, .page.{other}").first).to_be_visible()
    page.evaluate("hash => { location.hash = hash; }", model)
    expect(page.locator(".model .side input").first).to_be_visible()
    assert boxes() == before


def model_names(page: Page, file: Path) -> None:
    """A card goes on under the new name of its object with what was typed since."""
    held: list[Route] = []
    holding = False

    def keep(route: Route) -> None:
        if holding:
            held.append(route)
        else:
            route.continue_()

    def wait_held() -> None:
        for _ in range(WAIT // 50):
            if held:
                return
            page.wait_for_timeout(50)
        raise AssertionError("The page did not ask for a check")

    page.route("**/api/v1/preview/drawing", keep)
    save = page.locator("[data-action=save]")
    status = page.locator("footer.status")
    name = page.locator(".side").get_by_label("Name", exact=True)
    marked = page.locator(".side .entry")
    old = "a"
    # The next name is typed while NetLab checks the change, or the text after it, and
    # the answer comes after Tab or before it.
    for new, changed, tab in (
        ("c", False, True),
        ("d", True, True),
        ("e", True, False),
    ):
        expect(name).to_have_value(old)
        expect(status).not_to_contain_text("Checking")
        holding = True
        name.fill(new)
        name.press("Tab")
        wait_held()
        if changed:
            held.pop(0).continue_()
            wait_held()
        name.fill("b")
        if tab:
            name.press("Tab")
            expect(save).to_be_disabled()
        holding = False
        while held:
            held.pop(0).continue_()
        expect(status).not_to_contain_text("Checking")
        expect(name).to_have_value("b")
        if not tab:
            name.press("Tab")
        expect(marked).to_contain_text("b already exists.")
        expect(save).to_be_disabled()
        marked.get_by_role("button", name="Restore", exact=True).click()
        expect(name).to_have_value(new)
        # The check of a new text starts a moment after the change.
        page.wait_for_timeout(300)
        expect(status).not_to_contain_text("Checking")
        with page.expect_response("**/api/v1/save"):
            save.click()
        expect(status).to_contain_text("Saved")
        assert file.read_text(encoding="utf-8") == ACTIONS_NAMES.replace(
            "a:", f"{new}:"
        )
        old = new


def model_history(page: Page, file: Path) -> None:
    """Undo first takes back what is not finished, so that no other record gets it."""
    page.evaluate(
        "location.hash = '#/model?file=steps.yaml&left=none&select=record:recipe/1'"
    )
    value = page.locator(".side textarea")
    marked = page.locator(".side .entry")
    undo = page.locator("[data-action=undo]")
    status = page.locator("footer.status")
    expect(value).to_have_value(re.compile("beta"))
    unfinished = value.input_value().replace("beta", "gamma") + " {"
    value.fill(unfinished)
    value.press("Tab")
    expect(marked).to_have_count(1)
    page.get_by_role("button", name="Earlier", exact=True).click()
    expect(page).to_have_url(re.compile("recipe/0$"))
    expect(value).to_have_value(unfinished)
    undo.click()
    expect(marked).to_have_count(0)
    expect(value).to_have_value(re.compile("beta"))
    expect(status).to_contain_text("Not saved")
    undo.click()
    expect(value).to_have_value(re.compile("alpha"))
    expect(marked).to_have_count(0)
    expect(status).not_to_contain_text("Not saved")
    assert file.read_text(encoding="utf-8") == ACTIONS_STEPS

    # A file that is read again can have other records at the same addresses.
    value.fill(unfinished)
    value.press("Tab")
    expect(marked).to_have_count(1)
    page.locator("[data-action=file]").click()
    page.get_by_role("menuitem", name="steps.yaml", exact=True).click()
    expect(page.get_by_text("What you typed in")).to_be_visible()
    expect(marked).to_have_count(0)


def model_actions(page: Page, project: Path) -> None:
    held: list[Route] = []
    holding: set[str] = set()
    sent: list[str] = []

    def keep(route: Route) -> None:
        if urlsplit(route.request.url).path in holding:
            held.append(route)
        else:
            route.continue_()

    def note(request: Request) -> None:
        if urlsplit(request.url).path in {"/api/v1/save", "/api/v1/jobs"}:
            sent.append(request.url.rsplit("/", 1)[-1])

    page.route("**/api/v1/**", keep)
    page.on("request", note)
    drawing = "/api/v1/preview/drawing"
    actions = {name: page.locator(f"[data-action={name}]") for name in ("run", "save")}
    status = page.locator("footer.status")

    def hold(path: str) -> None:
        holding.add(path)

    def wait_held(count: int = 1) -> None:
        for _ in range(WAIT // 50):
            if len(held) >= count:
                return
            page.wait_for_timeout(50)
        raise AssertionError("The page did not ask for a check")

    def release() -> None:
        holding.clear()
        while held:
            held.pop(0).continue_()

    def press_nothing() -> None:
        """Press Run while the check is held, and release its answer."""
        wait_held()
        before = len(sent)
        expect(actions["run"]).to_be_disabled()
        actions["run"].evaluate("node => node.click()")
        expect(actions["save"]).to_be_enabled()
        page.locator("[data-action=file]").click()
        expect(
            page.get_by_role("menuitem", name="Save a copy", exact=True)
        ).to_be_enabled()
        page.keyboard.press("Escape")
        release()
        expect(status).not_to_contain_text("Checking")
        for action in actions.values():
            expect(action).to_be_enabled()
        page.wait_for_timeout(300)
        assert len(sent) == before, sent[before:]

    expect(actions["run"]).to_be_enabled(timeout=JOB_WAIT)
    hold(drawing)
    editor = page.locator(".cm-content")
    editor.click()
    page.keyboard.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# one\n")
    press_nothing()

    # Save writes the text of the page while its check is held.
    file, other = project / "m.yaml", project / "other.yaml"
    before = len(sent)
    hold(drawing)
    editor.click()
    page.keyboard.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# two\n")
    wait_held()
    with page.expect_response("**/api/v1/save"):
        actions["save"].click()
    written = "# two\n# one\n" + ACTIONS_MODEL
    assert file.read_text(encoding="utf-8") == written
    expect(status).to_contain_text("Saved")
    expect(status).to_contain_text("Checking")
    expect(actions["run"]).to_be_disabled()
    editor.click()
    page.keyboard.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# [\n")
    with page.expect_response("**/api/v1/save"):
        page.keyboard.press("ControlOrMeta+s")
    written = "# [\n# two\n# one\n" + ACTIONS_MODEL
    assert file.read_text(encoding="utf-8") == written
    page.evaluate(
        """() => {
          window.errorsShown = [];
          new MutationObserver(() => {
            const said = document.querySelector(".issues").textContent;
            if (said) window.errorsShown.push(said);
          }).observe(document.querySelector(".issues"), { childList: true });
        }"""
    )
    release()
    expect(actions["run"]).to_be_enabled()
    # The held check named the version of the file before the save, and the page asks
    # again without showing that refusal.
    assert page.evaluate("() => window.errorsShown") == []
    assert sent[before:] == ["save", "save"], sent[before:]

    # Another file is being opened: nothing is saved, neither there nor here.
    editor.click()
    page.keyboard.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# three\n")
    expect(actions["save"]).to_be_enabled()
    hold("/api/v1/source")
    page.evaluate("() => { location.hash = '#/model?file=other.yaml&left=yaml'; }")
    page.get_by_role("button", name="Discard them", exact=True).click()
    wait_held()
    expect(actions["save"]).to_be_disabled()
    actions["save"].evaluate("node => node.click()")
    page.keyboard.press("ControlOrMeta+s")
    release()
    expect(editor).to_contain_text("nodes: {a: {}}")
    expect(status).to_contain_text("1 node")
    page.wait_for_timeout(300)
    assert sent[before:] == ["save", "save"], sent[before:]
    assert file.read_text(encoding="utf-8") == written
    assert other.read_text(encoding="utf-8") == ACTIONS_OTHER
    file.write_text(ACTIONS_MODEL, encoding="utf-8")

    base = page.url.split("#", 1)[0]
    page.evaluate(
        "address => { location.hash = address; }",
        "#/model?file=m.yaml&libraries=lib.yaml&left=none&select=record:failures/cut",
    )
    expect(page.locator(".side").get_by_label("Names", exact=True)).to_have_value(
        "pod/up"
    )
    page.evaluate(
        "address => { location.hash = address; }",
        "#/model?file=m.yaml&libraries=lib.yaml&left=none&select=record:demands/d",
    )
    rate = page.locator('.side [data-field$="/rate"] input').first
    expect(rate).to_have_value("3")
    expect(actions["run"]).to_be_enabled()
    rate.fill("4")
    expect(actions["run"]).to_be_disabled()
    hold(drawing)
    rate.press("Tab")
    press_nothing()
    # Save takes the value of the field that is open.
    rate.fill("6")
    hold(drawing)
    hold("/api/v1/save")
    page.keyboard.press("ControlOrMeta+s")
    wait_held(2)
    with page.expect_response("**/api/v1/save"):
        held.pop(0).continue_()
    assert "rate: 6" in file.read_text(encoding="utf-8")
    release()
    expect(actions["run"]).to_be_enabled()
    rate.fill("4")
    rate.press("Tab")
    expect(actions["run"]).to_be_enabled()

    # A value that cannot be used stays in its field and holds Save, also when the
    # panel is drawn again, until the person corrects it or takes it back.
    written, before = file.read_text(encoding="utf-8"), len(sent)
    marked = page.locator(".side .entry")
    for back in ("Restore", "Escape"):
        hold(drawing)
        rate.fill("7")
        rate.press("Tab")
        wait_held()
        rate.fill("1e")
        if back == "Restore":
            actions["save"].click()
        page.keyboard.press("ControlOrMeta+s")
        expect(marked).to_be_visible()
        expect(rate).to_have_value("1e")
        release()
        expect(status).not_to_contain_text("Checking")
        expect(rate).to_have_value("1e")
        expect(marked).to_be_visible()
        for action in actions.values():
            expect(action).to_be_disabled()
        page.locator("[data-action=file]").click()
        expect(
            page.get_by_role("menuitem", name="Save a copy", exact=True)
        ).to_be_disabled()
        page.keyboard.press("Escape")
        assert len(sent) == before, sent[before:]
        if back == "Restore":
            marked.get_by_role("button", name=back, exact=True).click()
        else:
            rate.press(back)
        expect(rate).to_have_value("7")
        expect(marked).to_have_count(0)
        expect(actions["save"]).to_be_enabled()
        rate.fill("4")
        rate.press("Tab")
        expect(actions["run"]).to_be_enabled()
    assert file.read_text(encoding="utf-8") == written

    hold(drawing)
    changed = ACTIONS_LIBRARY.replace("count: 2", "count: 1")
    (project / "lib.yaml").write_text(changed, encoding="utf-8")
    page.evaluate("() => window.dispatchEvent(new Event('focus'))")
    wait_held()
    expect(status).to_contain_text("3 nodes")
    press_nothing()
    expect(status).to_contain_text("2 nodes")

    # The library changes and the page has not noticed: the server refuses the run.
    written = file.read_text(encoding="utf-8")
    (project / "lib.yaml").write_text(ACTIONS_LIBRARY, encoding="utf-8")
    hold(drawing)
    actions["run"].click()
    expect(page.locator(".notice")).to_contain_text("lib.yaml changed")
    assert file.read_text(encoding="utf-8") == written
    press_nothing()

    # The text changes while Run saves it.
    before = len(sent)
    hold("/api/v1/save")
    actions["run"].click()
    wait_held()
    rate = page.locator('.side [data-field$="/rate"] input').first
    with page.expect_response("**/api/v1/input"):
        rate.fill("5")
        rate.press("Tab")
    # The check of the new text ends before the save does.
    expect(status).not_to_contain_text("Checking")
    release()
    expect(page.locator(".notice")).to_contain_text("has changed")
    expect(actions["run"]).to_be_enabled()
    expect(actions["save"]).to_be_enabled()
    page.wait_for_timeout(300)
    assert sent[before:] == ["save"], sent[before:]

    # A copy whose dialog is closed before the answer is made, and this file stays open.
    written, copy = file.read_text(encoding="utf-8"), project / "copy.yaml"
    page.locator("[data-action=file]").click()
    page.get_by_role("menuitem", name="Save a copy", exact=True).click()
    dialog = page.get_by_role("dialog", name="Save a copy", exact=True)
    dialog.get_by_role("textbox").fill(copy.name)
    hold("/api/v1/save")
    dialog.get_by_role("button", name="Save", exact=True).click()
    wait_held()
    if page.viewport_size["width"] > 1000:
        page.keyboard.press("Escape")
    else:
        dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(dialog).to_have_count(0)
    release()
    expect(page.locator(".notice")).to_contain_text("copy.yaml is saved")
    expect(page).to_have_title(re.compile("^m.yaml"))
    copied = copy.read_text(encoding="utf-8")
    with page.expect_response("**/api/v1/save"):
        actions["save"].click()
    assert file.read_text(encoding="utf-8") == copied != written
    rate.fill("8")
    rate.press("Tab")
    with page.expect_response("**/api/v1/save"):
        page.keyboard.press("ControlOrMeta+s")
    assert "rate: 8" in file.read_text(encoding="utf-8")
    assert copy.read_text(encoding="utf-8") == copied
    copy.unlink()
    expect(actions["run"]).to_be_enabled()
    rate.fill("9")
    rate.press("Tab")
    expect(actions["run"]).to_be_enabled()

    before = len(sent)
    actions["run"].evaluate("node => { node.click(); node.click(); }")
    expect(page).to_have_url(
        re.compile(re.escape(base) + "#/results"), timeout=JOB_WAIT
    )
    assert sent[before:] == ["save", "jobs"], sent[before:]


def check_later_runs(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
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


def check_outages(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    outages = root / "outages"
    outages.mkdir()
    (outages / "outage.yaml").write_text(OUTAGE_STUDY, encoding="utf-8")
    with workspace(browser, entrypoint, root / "outage-screens", outages) as page:
        run_study(page, "outage.yaml", rows=2)
        outage_study(page)
    print("PASS study of a time question to its interval", flush=True)


def run_map_participant(page: Page, width: int, record: str) -> None:
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(urljoin(page.url, f"/next#/run?record={record}&by=element"))
    breakdown = page.get_by_role("table", name="Loss by participant")
    breakdown.get_by_role("link", name="link a", exact=True).click()
    all_traffic = page.get_by_role("link", name="All traffic", exact=True)
    expect(all_traffic).to_be_visible()
    pinned = page.url
    loss = page.get_by_role("group", name="Lost volume", exact=True).get_by_role(
        "status"
    )
    expect(loss).to_have_text("32 Gb")
    wire = page.locator('.wire[aria-label*="Lost volume · 16 Gb"]')
    label = wire.get_attribute("aria-label")
    key = wire.get_attribute("data-key")
    assert label is not None and key is not None
    expect(wire.locator("title")).to_contain_text("Lost volume · 16 Gb")
    chosen = page.locator(".wire.chosen")
    original = chosen.get_attribute("data-key")
    assert original is not None and key != original

    def choose(mark: Locator) -> None:
        if width == 390:
            mark.tap()
        else:
            mark.press("Enter")

    choose(wire)
    expect(page).to_have_url(pinned)
    expect(chosen).to_have_attribute("data-key", original)
    expect(wire).to_have_attribute("aria-label", label)
    expect(loss).to_have_text("32 Gb")

    all_traffic.click()
    expect(loss).to_have_text("48 Gb")
    other = page.locator(f'.wire[data-key="{key}"]')
    expect(other.locator("title")).to_contain_text("Lost volume · 32 Gb")
    with page.expect_response("**/screens/run") as reply:
        choose(other)
    assert reply.value.json()["breakdown"]["participant"] == {"link": "b"}
    expect(loss).to_have_text("32 Gb")


def check_run_map(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    project = root / "run-map"
    project.mkdir()
    source = project / "overlap.yaml"
    source.write_text(
        """\
units: {time: s, rate: Gb/s, resolution: 1}
network:
  nodes:
    A: {detection_time: 0, fib_update_time: 0, local_repair: false}
    X: {detection_time: 0, fib_update_time: 0, local_repair: false}
    T: {detection_time: 0, fib_update_time: 0, local_repair: false}
  links:
    a: {ends: [A, X], capacity: 10, delay: 0}
    b: {ends: [X, T], capacity: 10, delay: 0}
domains:
  net: {nodes: '**', spf_delay: 0, forwarding: {routing: shortest_paths, admission: none}}
demands:
  demand: {source: A, destination: T, rate: 8}
failures:
  a: {links: a, effect: down}
  b: {links: b, effect: down}
questions:
  time:
    type: loss_over_time
    demands: '**'
    horizon: 8
    outages:
      - {failures: a, start: 1, end: 5}
      - {failures: b, start: 3, end: 7}
""",
        encoding="utf-8",
    )
    record = project / "overlap.run.json"
    job = ModelJob(
        "timed",
        source,
        record,
        names=("time",),
        workers=1,
        time_outputs=TimeSelection(delivery=True, recovery=True),
    )
    run = run_jobs([job])[job.row]
    assert run.status == "completed", run.reason
    for width in (1280, 390):
        with workspace(
            browser, entrypoint, root / f"run-map-{width}", project, touch=width == 390
        ) as page:
            run_map_participant(page, width, record.name)
    print(
        "PASS Run map keeps its measured labels and selection until All traffic",
        flush=True,
    )


def record_with_cables(page: Page, record: str) -> None:
    """The pages of a failure and of a run draw a network that lies on cables."""
    address = page.url.partition("#")[0]
    demand = page.get_by_role("link", name="DC1 → DC2", exact=True)
    for width in (1280, 390):
        page.set_viewport_size({"width": width, "height": 844})
        page.goto(f"{address}#/case?record={record}&question=duct-cut&case=1")
        expect(page.get_by_role("heading", name="duct fails")).to_be_visible()
        expect(page.locator(".map-room .wire.failed")).to_have_count(2)
        # The record of a placement has no paths, and the map marks the ends.
        demand.click()
        expect(page).to_have_url(re.compile("demand=sync"))
        expect(page.locator("tr.chosen")).to_contain_text("DC1 → DC2")
        expect(page.locator(".map-room .way-end")).to_have_count(2)
        page.goto(f"{address}#/run?record={record}&question=duct-timeline&run=0")
        loss = page.get_by_role("group", name="Lost volume", exact=True)
        expect(loss.get_by_role("status")).to_have_text("172 Gb")
        expect(page.locator(".run-map .wire").first).to_be_visible()
        page.goto(f"{address}#/case?record={record}&question=duct-timeline&run=0&at=1")
        expect(page.locator(".map-room .wire.failed")).to_have_count(2)


def check_record_with_cables(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "cables"
    project.mkdir()
    name = "static-timed-cut"
    example = package_files("netlab_ui").joinpath("examples", f"{name}.yaml")
    source = project / f"{name}.yaml"
    source.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    record = project / f"{name}.run.json"
    run = run_jobs([ModelJob("cut", source, record, workers=1)])["cut"]
    assert run.status == "completed", run.reason
    with workspace(
        browser, entrypoint, root / "cables-run", project, address="/next"
    ) as page:
        record_with_cables(page, record.name)
    print("PASS a failure and a run of a network on cables", flush=True)


def check_held_run(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    held = root / "held"
    held.mkdir()
    (held / "held.yaml").write_text(HELD_STUDY, encoding="utf-8")
    with workspace(browser, entrypoint, root / "held-run", held) as page:
        running_study(page)
    print("PASS tables and a case opened during a run follow it", flush=True)


def check_failure_groups(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    grouped = root / "grouped"
    grouped.mkdir()
    for name, text in (
        ("grouped.yaml", GROUPED_STUDY),
        ("bundled.yaml", BUNDLED_STUDY),
    ):
        (grouped / name).write_text(text, encoding="utf-8")
    with workspace(browser, entrypoint, root / "grouped-run", grouped) as page:
        grouped_failures(page)
        source_link(page).click()
        bundled_failures(page)
    print("PASS groups of failures, their cases and their stretch", flush=True)


def check_failure_weights(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    weighed = root / "weighed"
    weighed.mkdir()
    for name, text in (
        ("pooled.yaml", POOLED_STUDY),
        ("mixed.yaml", MIXED_STUDY),
    ):
        (weighed / name).write_text(text, encoding="utf-8")
    with workspace(browser, entrypoint, root / "weighed-run", weighed) as page:
        weighed_failures(page)
    print("PASS shares of several seeds and of draws and probabilities", flush=True)


def check_launch(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    with workspace(browser, entrypoint, root / "demo") as page:
        # Another browser has no key of this session, even with the same link.
        with browser_context(browser) as stranger:
            anonymous = stranger.new_page()
            anonymous.goto(page.url, wait_until="domcontentloaded")
            gate = anonymous.get_by_role("heading", name="Launch NetLab")
            expect(gate).to_be_visible(timeout=WAIT)
        demo_study(page)
    print("PASS the first launch opens the study it runs", flush=True)


def check_workbench(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    fresh = root / "fresh-project"
    fresh.mkdir()
    with workspace(
        browser,
        entrypoint,
        root / "editor",
        fresh,
        refusals=("/api/v1/save", "/api/v1/preview"),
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
    with workspace(browser, entrypoint, root / "beside", fresh) as page:
        source_beside_views(page)
    print("PASS unsaved source and selection kept beside each panel", flush=True)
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


def check_map(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    draft_map(browser, entrypoint, root)
    print("PASS map of a draft, its last valid network and layers", flush=True)


def check_refresh(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    study = publish_study(root / "study-project")
    with workspace(browser, entrypoint, root / "study", study.parent) as page:
        refreshed_files(page, study)
    print("PASS refreshed files and a slow opening", flush=True)


SECTIONS = {
    "studies": check_studies,
    "tables-address": check_tables_address,
    "model-actions": check_model_actions,
    "later-runs": check_later_runs,
    "outages": check_outages,
    "run-map": check_run_map,
    "cables": check_record_with_cables,
    "held-run": check_held_run,
    "failure-groups": check_failure_groups,
    "failure-weights": check_failure_weights,
    "launch": check_launch,
    "workbench": check_workbench,
    "keyboard": keyboard_line_edits,
    "draft-recovery": draft_and_recovery,
    "map": check_map,
    "refresh": check_refresh,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        action="append",
        choices=SECTIONS,
        help="run a named section (repeat to select several, default: all)",
    )
    parser.add_argument(
        "--single-process",
        action="store_true",
        help="launch a separate single-process Chromium for each context",
    )
    options = parser.parse_args()
    for key in ("DEBUG", "PWDEBUG", "NODE_DEBUG"):
        os.environ.pop(key, None)
    entrypoint = installed_entrypoint()
    expect.set_options(timeout=WAIT)
    with (
        TemporaryDirectory(prefix="netlab-ui-smoke-") as temporary,
        sync_playwright() as pw,
    ):
        root = Path(temporary).resolve()
        with (
            nullcontext(pw.chromium)
            if options.single_process
            else closing(pw.chromium.launch())
        ) as browser:
            for name, section in SECTIONS.items():
                if options.section is None or name in options.section:
                    print(f"RUN {name}", flush=True)
                    section(browser, entrypoint, root)
    if options.section is None:
        print("PASS installed NetLab UI browser smoke", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(clean_error(error)) from None
