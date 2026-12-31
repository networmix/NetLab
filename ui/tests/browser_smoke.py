"""Smoke-test the installed UI and SDK from outside the checkout.

Run with python -IB after installing the NetLab wheel,
Python Playwright, and its Chromium browser. Use --section to run one independent section
(repeat it for several sections), or --part K/N to run one part of the full suite.
Use --single-process if Chromium cannot
start its renderer subprocesses.
"""

import argparse
import csv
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
from collections.abc import Callable, Iterator
from contextlib import (
    AbstractContextManager,
    closing,
    contextmanager,
    nullcontext,
    suppress,
)
from functools import partial
from importlib import import_module, metadata
from importlib.resources import files as package_files
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from traceback import extract_tb
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlsplit

from playwright.sync_api import (  # pyright: ignore[reportMissingImports]
    APIResponse,
    Browser,
    BrowserContext,
    BrowserType,
    ConsoleMessage,
    Error,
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
    census_available,
    readings,
    run_jobs,
    write_plan,
)

WAIT = 15_000
JOB_WAIT = 90_000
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


DRAFT_CHECKS = {
    "/api/v1/preview/drawing",
    "/api/v1/preview/row",
    "/api/v1/preview/variants",
}


class OvertakenChecks:
    """Tell a draft check that a save of the same page overtook from any other conflict.

    Such a check names the version of the model file that the save has replaced, and the
    page asks again. The answer about the save can come after the refusal of the check,
    so the refusals are judged at the end.
    """

    def __init__(self) -> None:
        self._replaced: dict[tuple[object, str, str], str] = {}
        self._refused: list[tuple[tuple[object, str, str], str, str]] = []

    def saved(self, page: object, sent: dict, answer: dict) -> None:
        """Note a save that gave the file another version."""
        if sent.get("id") == answer["id"] and sent["revision"] != answer["revision"]:
            self._replaced[page, sent["id"], sent["revision"]] = answer["source"]

    def refused(self, page: object, sent: dict, body: str, said: str) -> None:
        """Keep the conflict of a check, with the words to report it in."""
        self._refused.append(((page, sent["id"], sent["revision"]), body, said))

    def others(self) -> list[str]:
        """The conflicts that no save of the same page explains."""
        return [
            said
            for version, body, said in self._refused
            if version not in self._replaced
            or not self._about_the_file(body, self._replaced[version])
        ]

    @staticmethod
    def _about_the_file(body: str, source: str) -> bool:
        """Whether the server refused the model file itself. It names any other file."""
        error = json.loads(body)["error"]
        message = error["message"]
        return not error["issues"] and (
            message == "The source changed. Reopen it before continuing."
            or message.startswith((f"{source}: ", f"The source {source} changed"))
        )


def cancelled_reading(path: str, body: str) -> bool:
    """The page left what it was reading, or foreground work stopped a background row."""
    return (
        path
        in {
            "/api/v1/preview/drawing",
            "/api/v1/preview/file",
            "/api/v1/preview/row",
            "/api/v1/preview/routes",
            "/api/v1/preview/over-time/check",
            "/api/v1/source",
        }
        and error_code(body) == "cancelled"
    )


def incomplete_keyboard_demand(path: str, status: int, body: str) -> bool:
    """A demand added before the first drawing has no nodes to take its ends from."""
    if path != "/api/v1/preview/drawing" or status != 400:
        return False
    try:
        error = json.loads(body)["error"]
        found = [
            (issue["rule"], tuple(place["key_path"]))
            for issue in error["issues"]
            for place in issue["places"]
        ]
        return (
            error["code"] == "invalid"
            and len(error["issues"]) == 2
            and sorted(found)
            == [
                ("type", ("demands", "demand", "destination")),
                ("type", ("demands", "demand", "source")),
            ]
        )
    except (ValueError, KeyError, TypeError):
        return False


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


def give_to(
    page: Page, url: str, handler: Callable[[Route], object]
) -> Callable[[], None]:
    """Give the requests to `url` to `handler` until the returned function is called.

    That one waits for the handlers under way. When a route is taken away or its page
    closes, Playwright gives up the request that a handler still works on, and the page
    waits for an answer that never comes.
    """
    given, running = True, 0

    def take(route: Route) -> None:
        nonlocal running
        if not given:
            route.fallback()
            return
        running += 1
        try:
            handler(route)
        finally:
            running -= 1

    def end() -> None:
        nonlocal given
        given = False
        deadline = monotonic() + WAIT / 1000
        while running:
            assert monotonic() < deadline, f"The answer of {url} did not come"
            page.wait_for_timeout(20)

    page.route(url, take)
    return end


@contextmanager
def changed_answers(
    page: Page, url: str, change: Callable[[Route], None]
) -> Iterator[None]:
    """Let `change` answer the requests to `url` up to the end of the block."""
    end = give_to(page, url, change)
    yield
    end()


def keep_answer(page: Page, url: str) -> list[tuple[Route, APIResponse]]:
    """Let the server answer the next request to `url`, and keep the answer from the page."""
    kept: list[tuple[Route, APIResponse]] = []
    page.route(url, lambda route: kept.append((route, route.fetch())), times=1)
    return kept


def scroll_to(target: Locator) -> None:
    """Scroll as far as needed, also when the page draws the target anew meanwhile."""
    deadline = monotonic() + WAIT / 1000
    while True:
        try:
            target.scroll_into_view_if_needed()
            return
        except Error as error:
            if "not attached" not in str(error) or monotonic() > deadline:
                raise


def error_code(body: str) -> str | None:
    try:
        return json.loads(body)["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return None


def page_state(page: Page, errors: list[str]) -> str:
    """What a failed check does not say itself: the address, the notice and the refusals."""
    state = [f"Address: {urlsplit(page.url).fragment}"]
    with suppress(Exception):
        notice = page.locator(".notice")
        state.append(
            f"Notice: {notice.inner_text() if notice.is_visible() else 'none'}"
        )
    return "\n".join([*state, *errors])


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
    allow_refusal: Callable[[str, int, str], bool] | None = None,
    cancelled_requests: set[Request] | None = None,
    prepare: Callable[[Page], None] | None = None,
    options: tuple[str, ...] = (),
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
    args = [sys.executable, "-IB", str(entrypoint), "ui", "--no-browser", *options]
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
            left: set[str] = set()
            overtaken = OvertakenChecks()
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

                def request_seen(request: Request) -> None:
                    if urlsplit(request.url).path == "/api/v1/inspection/cancel":
                        left.add(request.post_data_json["id"])

                def response_seen(response: Response) -> None:
                    path = urlsplit(response.url).path
                    status = response.status
                    if path == "/api/v1/save" and response.ok:
                        # Without its answer a save explains no conflict.
                        with suppress(Error):
                            overtaken.saved(
                                response.frame.page,
                                response.request.post_data_json,
                                response.json(),
                            )
                    if status < 400 or (path, status) == ("/favicon.ico", 404):
                        return
                    detail = ""
                    if status < 500:
                        try:
                            body = response.text()
                        except Exception as error:
                            # The browser drops the body of a request that the page
                            # has left, or with the page that asked. Whoever still
                            # needs the answer asks anew.
                            dropped = (
                                re.search(
                                    "No (resource with|data found for resource with) "
                                    "given identifier",
                                    str(error),
                                )
                                or "Target page, context or browser has been closed"
                                in str(error)
                            )
                            if (
                                status == 409
                                and path not in refusals
                                and dropped
                                and (
                                    cancelled_requests is None or path != "/api/v1/open"
                                )
                            ):
                                return
                            detail = f"\nCould not read the response body: {error}"
                        else:
                            if (
                                status == 409
                                and cancelled_requests is not None
                                and response.request in cancelled_requests
                                and error_code(body) == "cancelled"
                            ):
                                cancelled_requests.remove(response.request)
                                return
                            if (
                                status == 409
                                and path in DRAFT_CHECKS
                                and path not in refusals
                                and error_code(body) == "conflict"
                                and not (
                                    allow_refusal and allow_refusal(path, status, body)
                                )
                                and response.request.post_data_json.get("id")
                            ):
                                overtaken.refused(
                                    response.frame.page,
                                    response.request.post_data_json,
                                    body,
                                    f"HTTP {status} for {path}\n{body}",
                                )
                                return
                            # Whoever leaves a model that is still being opened
                            # cancels exactly that opening.
                            if (
                                status == 409
                                and cancelled_requests is None
                                and path == "/api/v1/open"
                                and error_code(body) == "cancelled"
                                and response.request.post_data_json.get("operation")
                                in left
                            ):
                                return
                            # The page asks again by itself. If it does not, the
                            # section misses what it expects to see.
                            if status == 409 and (
                                error_code(body) in ("busy", "record-reading")
                                or cancelled_reading(path, body)
                            ):
                                return
                            if allow_refusal and allow_refusal(path, status, body):
                                return
                            detail = f"\n{body[:2400]}"
                        if path in refusals:
                            rejected.append(path)
                            return
                    errors.append(f"HTTP {status} for {path}{detail}")

                def console_seen(message: ConsoleMessage) -> None:
                    # Check Chromium's HTTP diagnostics through response_seen.
                    if message.type == "error" and not message.text.startswith(
                        "Failed to load resource: the server responded with a status of"
                    ):
                        errors.append(message.text)

                context.on("request", request_seen)
                context.on("response", response_seen)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("websocket", lambda _: errors.append("Unexpected WebSocket"))
                page.on("console", console_seen)
                if prepare:
                    prepare(page)
                if address is None:
                    page.goto(url, wait_until="domcontentloaded")
                    # The address keeps no key: a copied link opens in this session only.
                    expect(page).to_have_url(
                        re.compile(rf"^{re.escape(origin)}/(#[^#]*)?$")
                    )
                else:
                    context.add_init_script(
                        f"localStorage.setItem('netlab-ui-token', {json.dumps(token)})"
                    )
                    page.goto(origin + address, wait_until="domcontentloaded")
                try:
                    yield page
                except Exception as error:
                    said = clean_error(error, token)
                    raise RuntimeError(f"{said}\n{page_state(page, errors)}") from error
            assert sorted(rejected) == sorted(refusals), f"Refused requests: {rejected}"
            errors += overtaken.others()
            assert not errors, "\n".join(errors)
            assert not cancelled_requests, "Expected cancellation did not arrive"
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


def press(control: Locator, key: str = "Enter") -> None:
    """A key does not wait for its control to be enabled, as a click does."""
    expect(control).to_be_enabled()
    control.press(key)


def model_outline(page: Page) -> Locator:
    tab = page.locator("header").get_by_role("link", name="Outline", exact=True)
    return tab if tab.count() else button(page, "Outline")


def open_yaml(page: Page) -> None:
    yaml = button(page, "YAML")
    if not yaml.is_visible():
        press(model_outline(page))
    press(yaml)


def replace_source(editor: Locator, text: str) -> None:
    """Replace the whole source as a person does, with the keys.

    fill() selects the text and inserts the new one in two calls. The editor can put
    its cursor back between them, and the old text stays.
    """
    expect(editor).to_be_editable()
    editor.press("ControlOrMeta+A")
    editor.page.keyboard.insert_text(text)


# Three cities, one of two sites; the links ab and ac share the way from a to j.


def inspection_reply(response: Response, route: str, **selection: object) -> bool:
    if (
        response.request.method != "POST"
        or urlsplit(response.url).path != f"/api/v1/{route}"
    ):
        return False
    body = response.request.post_data_json
    return all(body.get(field) == value for field, value in selection.items())


PODS, PLANES = 4, 2


# The second of its three rows draws failures until its deadline, so a run of this study
# stays unfinished for as long as that deadline, with one row ready and one still to come.

# Two cuts at once among six pieces of three routes: 15 equal pairs. The pieces of one route
# take down the same link, so three pieces, two pieces and one piece make three groups.
# Four links between two sites are held by one, which fails whole or from one end.

# Two seeds of one variant, each with one certain cut: together the cut is still certain.

# One variant whose first seed weighs its failures by probability and whose second draws them.


FAILED_MODEL = (
    MODEL.replace("nodes: {A: {}, B: {}}", "nodes: {A: {}, B: {}, C: {}}")
    .replace(
        "  links:\n",
        "  links:\n    a: {ends: [A, C], capacity: 10, metric: 2}\n    b: {ends: [B, C], capacity: 10, metric: 2}\n",
    )
    .replace("questions:", "failures: {cuts: {links: [wire], any: 1}}\nquestions:")
    .replace("max_loss: 0", "max_loss: 0, failures: cuts")
)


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


# The variants state no source of the map, one, two, and a long word. A number is none.
CREDITS_STUDY = """\
units: {rate: Gb/s, resolution: 1}
physical:
  West: {attrs: {lat: 47.6, lon: -122.3, data_source: $west}}
  North: {attrs: {lat: 41.9, lon: -87.6, data_source: $north}}
  South: {attrs: {lat: 32.8, lon: -96.8}}
network:
  nodes: {a: {location: West}, b: {location: North}, c: {location: South}}
  links:
    ab: {ends: [a, b], capacity: 100}
    bc: {ends: [b, c], capacity: 100}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {d: {source: a, destination: c, rate: 80}}
failures: {cut: {links: '**', any: 1}}
questions: {probe: {type: placement, demands: d, failures: cut}}
study:
  vars:
    data:
      none: {west: 0, north: 0}
      one: {west: "Example Survey, Road Atlas", north: 0}
      two: {west: "Example Survey, Road Atlas", north: "Cable Office, Routes"}
      long: {west: "Example Survey, LONG", north: 0}
  metrics: [delivered]
""".replace("LONG", "V" * 80)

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


RESULTS_MODEL = """\
units: {rate: Gb/s}
network:
  nodes: {A: {}, B: {}, C: {}}
  links:
    ab: {ends: [A, B], capacity: 10}
    ac: {ends: [A, C], capacity: 10}
    bc: {ends: [B, C], capacity: 10}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}
demands:
  wide: {source: A, destination: B, rate: 8}
  thin: {source: A, destination: C, rate: 6}
  last: {source: B, destination: C, rate: 1}
failures:
  one-link: {links: '**', any: 1}
  one-node: {nodes: '**', any: 1}
questions:
  by-link: {type: placement, demands: '**', failures: one-link, max_loss: 0}
  by-node: {type: placement, demands: '**', failures: one-node}
  cut: {type: max_flow, source: A, destination: B}
  late: {type: max_scale, demands: '**'}
"""


# Each link fails, and at 150 ms the link B – C too, after the routes came to rest.
TWO_EVENTS_MODEL = """\
units: {rate: Gb/s, time: ms, resolution: 1}
network:
  nodes: {A: {}, B: {}, C: {}}
  links:
    ab: {ends: [A, B], capacity: 10}
    ac: {ends: [A, C], capacity: 10}
    bc: {ends: [B, C], capacity: 10}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}, spf_delay: 20}
rules:
  - {nodes: '**', set: {detection_time: 10, fib_update_time: 20, local_repair: false}}
demands:
  wide: {source: A, destination: B, rate: 8}
failures:
  one-link: {links: '**', any: 1}
  hub: {links: bc}
questions:
  timed:
    type: loss_over_time
    demands: '**'
    failures: one-link
    horizon: 300
    outages: [{failures: hub, start: 150}]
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
    address = "/#/tables?record=records/batch.plan.json&table=runs"
    for width in (1280, 390):
        with workspace(
            browser, entrypoint, root / f"tables-{width}", project, address=address
        ) as page:
            page.set_viewport_size({"width": width, "height": 900})
            runs = page.get_by_role("table", name="Runs", exact=True)
            expect(page.get_by_text("Source rows · 20 of 20")).to_be_visible(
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
            missing = page.locator(".tables-missing li").first
            expect(missing).to_have_text("design-00 · Not recorded")
            missing.get_by_text("Not recorded", exact=True).click()
            expect(page.get_by_role("tooltip")).to_have_text(
                f"Record not found at {project / 'design-00.run.json'}."
            )
    print(
        "PASS direct Tables address and missing paths for twenty records at 1280 and 390 px",
        flush=True,
    )


def check_tables_opening(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    # A record over time opens on Runs, which has no column Case. That is known once the record is read.
    project = root / "tables-opening"
    project.mkdir()
    late = project / "late.yaml"
    late.write_text(TWO_EVENTS_MODEL, encoding="utf-8")
    run_jobs([ModelJob("late", late, project / "late.run.json", workers=1)])
    order = quote('[{"key":"case","order":"asc"}]')
    wrong_direction = quote('[{"key":"row","order":"down"}]')
    for width in (1280, 390):
        asked: list[Route] = []
        read: list[bool] = []

        def answer(route: Route, _: Request, asked=asked, read=read) -> None:
            asked.append(route)
            if read or len(asked) == 1:
                route.continue_()

        with workspace(
            browser,
            entrypoint,
            root / f"tables-late-{width}",
            project,
            address="/#/tables?record=late.run.json",
            allow_refusal=lambda path, status, body: (
                path == "/api/v1/screens/table"
                and (
                    "visible table column" in body
                    or "sort[0].order: expected one of asc, desc" in body
                )
            ),
            prepare=lambda page, answer=answer: page.route(
                "**/api/v1/screens/table", answer
            ),
        ) as page:
            page.set_viewport_size({"width": width, "height": 900})
            for _ in range(WAIT // 100):
                if len(asked) > 1:
                    break
                page.wait_for_timeout(100)
            assert len(asked) == 2, "the first answer has the record already"
            main = page.get_by_role("main")
            expect(main).to_contain_text("Reading results…")
            expect(main.get_by_role("columnheader")).to_have_count(0)
            read.append(True)
            asked[1].continue_()
            runs = page.get_by_role("table", name="Runs", exact=True)
            expect(runs.locator("tbody tr")).to_have_count(3, timeout=JOB_WAIT)
            screen(page, f"tables?record=late.run.json&sort={order}")
            expect(page).not_to_have_url(re.compile("sort="))
            expect(runs.locator("tbody tr")).to_have_count(3)
            expect(page.locator(".tables-problem")).to_have_count(0)
            reset = page.get_by_text("Sort reset", exact=True)
            expect(reset).to_be_visible()
            reset.click()
            expect(page.get_by_role("tooltip")).to_have_text(
                "Choose a column and sort direction in this table."
            )
            header = runs.get_by_role("columnheader").filter(
                has_text=re.compile(r"^Run")
            )
            button(header, re.compile(r"^Run")).click()
            expect(header).to_have_attribute("aria-sort", "ascending")
            expect(reset).to_be_hidden()
            button(header, re.compile(r"^Run")).click()
            expect(header).to_have_attribute("aria-sort", "descending")
            expect(reset).to_be_hidden()

            screen(page, f"tables?record=late.run.json&sort={wrong_direction}")
            expect(page).not_to_have_url(re.compile("sort="))
            reset.click()
            expect(page.get_by_role("tooltip")).to_have_text(
                "Choose a column and sort direction in this table."
            )
            link(page.locator(".page.tables:visible"), "‹ Results").click()
            expect(page).to_have_url(re.compile(r"#/results(?:\?|$)"))
            expect(reset).to_be_hidden()
            for view, state, guidance in (
                (
                    "tables",
                    "No table chosen",
                    "Open a run record or study plan to see its tables.",
                ),
                ("run", "No run chosen", "Choose a timed run in Results."),
            ):
                screen(page, view)
                current = page.locator(f".page.{view}:visible")
                current.get_by_text(state, exact=True).click()
                expect(page.get_by_role("tooltip")).to_have_text(guidance)
                back = current.locator("a.up")
                expect(back).to_be_visible()
                back.click()
                expect(page).to_have_url(re.compile(r"#/results(?:\?|$)"))
    print("PASS Tables offer columns once the record is read", flush=True)


def check_demands_paging(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    def hold_page(current: Locator, waiting: list):
        def hold(route: Route) -> None:
            try:
                if route.request.post_data_json.get("cursor") and not waiting:
                    waiting.append(
                        current.evaluate("""node => new Promise(done => {
                        requestAnimationFrame(() => requestAnimationFrame(() => done([
                            node.scrollTop,
                            !node.querySelector('.study-list tbody tr, .screen-table tbody:not([data-old]) tr'),
                        ])));
                    })""")
                    )
            finally:
                route.continue_()

        return hold

    demands = "\n".join(
        f"  demand{i:03}: {{source: A, destination: B, rate: 3}}" for i in range(211)
    )
    model = MODEL.replace("  trial: {source: A, destination: B, rate: 3}", demands)
    model = model.replace("demands: trial", "demands: '**'").replace(
        "capacity: 10", "capacity: $capacity"
    )
    plan = publish_study(
        entrypoint,
        root / "demands-paging",
        model + "study:\n  vars: {capacity: [1000, 1001]}\n",
    )
    for width in WIDTHS:
        for owner, params, count in (
            ("study", "tab=demands", 50),
            ("tables", "table=demands", 100),
        ):
            address = f"/#/{owner}?record={plan.name}&{params}"
            with workspace(
                browser,
                entrypoint,
                root / f"demands-{owner}-{width}",
                plan.parent,
                address=address,
            ) as page:
                page.set_viewport_size({"width": width, "height": 844})
                current = page.locator(f".page.{owner}")
                rows = current.locator(
                    ".study-list tbody tr"
                    if owner == "study"
                    else ".screen-table tbody tr"
                )
                next_page = button(current, "Next")
                previous = button(current, "Previous")
                expect(rows).to_have_count(count)
                expect(next_page).to_be_enabled()
                old = rows.first.inner_text()
                next_page.evaluate(
                    "(el, block) => el.scrollIntoView({block})",
                    "center" if owner == "study" else "start",
                )
                top = current.evaluate("el => el.scrollTop")
                assert top > 0, (owner, width, top)
                waiting = []

                page.route("**/api/v1/screens/table", hold_page(current, waiting))
                next_page.click()
                expect(previous).to_be_enabled()
                expect(rows.first).not_to_have_text(old)
                expect(rows.first).to_be_visible()
                expect(next_page).to_be_focused()
                expect(next_page).to_be_in_viewport()
                after, max_top = current.evaluate(
                    "el => [el.scrollTop, el.scrollHeight - el.clientHeight]"
                )
                assert abs(after - min(top, max_top)) <= 1, (owner, width, top, after)
                assert waiting == [[top, True]], (owner, width, top, waiting, after)
                print(
                    f"PASS {owner} Demands Next at {width} px: {top} → {waiting[0][0]} → {after}",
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
            # An overtaken check names the old revision. The test also queues a broken draft.
            refusals=("/api/v1/save", *["/api/v1/preview/drawing"] * 3),
            address="/#/model?file=m.yaml&libraries=lib.yaml&left=yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_actions(page, project)
        with workspace(
            browser,
            entrypoint,
            root / f"model-first-save-{width}-home",
            project,
            address="/#/model?left=yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_actions(page, project, new_draft=True)
            print(f"PASS queued Run through first Save at {width} px", flush=True)
        with workspace(
            browser,
            entrypoint,
            root / f"model-names-{width}-home",
            project,
            address="/#/model?file=names.yaml&left=none&select=node:a",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            page_styles(page)
            expect(button(page, "Diagram")).to_have_attribute("aria-pressed", "true")
            expect(button(page, "Map")).to_be_disabled()
            button(page, "Settings").click()
            expect(page.locator(".model .settings")).to_be_visible()
            button(page, "Diagram").click()
            model_names(page, project / "names.yaml")
            model_outline(page).click()
            outline = page.locator(".model .outline")
            expect(outline.locator("section h3").first).to_have_text("Generation")
            expect(
                outline.get_by_role("button", name="Add to Generation")
            ).to_be_visible()
            if width == 1280:
                outline_bounds = outline.bounding_box()
                toolbar_bounds = page.locator(".model .left-tools").bounding_box()
                views_bounds = page.locator(".model .views").bounding_box()
                assert outline_bounds and toolbar_bounds and views_bounds
                assert toolbar_bounds["x"] == outline_bounds["x"] < views_bounds["x"]
                assert toolbar_bounds["y"] < outline_bounds["y"]
            model_history(page, project / "steps.yaml")
    print("PASS actions of the model page at 1280 and 390 px", flush=True)


WORDS_MODEL = """study: {vars: {design: {thin: {width: 1}, wide: {width: 2}}}}
vars: {width: 1}
units: {rate: Gb/s}
physical:
  W: {attrs: {kind: metro, lat: 40, lon: -100}}
  E: {attrs: {kind: metro, lat: 40, lon: -90}}
  way: {ends: [W, E], length: 900, attrs.kind: fibre}
network:
  nodes:
    a: {location: W, attrs.role: leaf}
    b: {location: W, attrs.role: leaf}
    c: {location: E, attrs.role: core}
  links: {ab: {ends: [a, b], capacity: 10}, bc: {ends: [b, c], capacity: $width}}
domains: {net: {nodes: "**", forwarding: {routing: shortest_paths, admission: none}}}
demands: {all: {source: "**", destination: c, rate: 1200, mode: pairwise}}
failures:
  duct: {physical: "**", match: {attrs.kind: fibre}, any: 1}
  long: {physical: "**", match: {attrs.kind: fibre}, any: 1, weight_by: length}
  few: {nodes: [a, c], match: {attrs.role: leaf}, any: 1}
questions: {lost: {type: placement, demands: all, failures: duct}}
components: {Big: {capex: 650000, power: 900, attrs.capex: 7}}
"""


def check_model_words(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """The outline, the cards and the settings say in words what is chosen."""
    for width in (1280, 390):
        project = root / f"model-words-{width}"
        project.mkdir()
        (project / "m.yaml").write_text(WORDS_MODEL, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"model-words-{width}-home",
            project,
            address="/#/model?file=m.yaml&left=outline",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_words(page, width)
    print("PASS words of the model page at 1280 and 390 px", flush=True)


def check_model_issue_sources(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "issue-sources"
    project.mkdir()
    model = ACTIONS_MODEL.replace("failures:", "model_problem: {}\nfailures:", 1)
    both_model = model + "\n# With a library\n"
    library = "# Library\n# Definitions\n\nlibrary_problem: {}\n" + ACTIONS_LIBRARY
    for name, source in (
        ("m.yaml", ACTIONS_MODEL),
        ("local.yaml", model),
        ("both.yaml", both_model),
        ("lib.yaml", library),
        ("good.yaml", ACTIONS_LIBRARY),
    ):
        (project / name).write_text(source, encoding="utf-8")

    def expected_refusal(path: str, status: int, body: str) -> bool:
        return (
            path == "/api/v1/preview/drawing"
            and status == 400
            and error_code(body) == "invalid"
        )

    def check(page: Page) -> None:
        base = page.url.split("#", 1)[0]
        expect(page.locator("footer")).to_contain_text("No errors")
        strip = page.locator(".issues")
        editor = page.get_by_role("textbox", name="Model", exact=True)
        preview = "**/api/v1/preview/drawing"

        def open_errors(file: str, library: str, source: str) -> dict[str, dict]:
            with page.expect_response(
                lambda reply: reply.url.endswith("/preview/drawing")
                and reply.status == 400
                and reply.request.post_data_json["text"] == source
            ) as response:
                page.goto(f"{base}#/model?file={file}&left=none&libraries={library}")
            expect(strip).to_be_visible()
            return {
                Path(place["source"]).name: place
                for issue in response.value.json()["error"]["issues"]
                for place in issue["places"]
            }

        def jump(
            file: str, place: dict, field: str, *, remote: bool, keyboard: bool
        ) -> None:
            line = place["line"]
            target = button(
                strip, f"{file} · Line {line}" if remote else f"Line {line}"
            )
            expect(target).to_be_visible()
            if keyboard:
                tab_to(page, target)
                page.keyboard.press("Enter")
            else:
                target.click()
            expect(button(page, file)).to_be_visible()
            expect(
                editor, f"Focus after opening {file} at {line} with keyboard={keyboard}"
            ).to_be_focused()
            expect(page.locator(".cm-activeLine")).to_contain_text(field)
            expect(page.locator(".cm-lineNumbers .cm-activeLineGutter")).to_have_text(
                str(line)
            )
            column = page.evaluate("""() => {
                const selection = window.getSelection(), range = selection.getRangeAt(0).cloneRange();
                range.setStart(selection.anchorNode.parentElement.closest(".cm-line"), 0);
                return range.toString().length + 1;
            }""")
            assert column == place["column"], (column, place)

        for keyboard in (False, True):
            external = open_errors("m.yaml", "lib.yaml", ACTIONS_MODEL)
            assert set(external) == {"lib.yaml"}, external
            jump(
                "lib.yaml",
                external["lib.yaml"],
                "library_problem",
                remote=True,
                keyboard=keyboard,
            )

            local = open_errors("local.yaml", "good.yaml", model)
            assert set(local) == {"local.yaml"}, local
            jump(
                "local.yaml",
                local["local.yaml"],
                "model_problem",
                remote=False,
                keyboard=keyboard,
            )

            both = open_errors("both.yaml", "lib.yaml", both_model)
            assert set(both) == {"both.yaml", "lib.yaml"}, both
            expect(strip).to_contain_text("library_problem")
            expect(strip).to_contain_text("model_problem")
            jump(
                "both.yaml",
                both["both.yaml"],
                "model_problem",
                remote=False,
                keyboard=keyboard,
            )
            jump(
                "lib.yaml",
                both["lib.yaml"],
                "library_problem",
                remote=True,
                keyboard=keyboard,
            )

        def unavailable(route: Route) -> None:
            response = route.fetch()
            answer = response.json()
            # The check of the model that was open before can still come here.
            if response.status == 400:
                answer["error"]["issues"][0]["places"][0]["source"] = str(
                    root / "closed.yaml"
                )
            route.fulfill(response=response, json=answer)

        with changed_answers(page, preview, unavailable):
            open_errors("m.yaml", "lib.yaml", ACTIONS_MODEL)
            expect(
                strip.get_by_text("closed.yaml · Line 4", exact=True)
            ).to_be_visible()
            expect(strip.get_by_role("button")).to_have_count(0)

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"issue-sources-{width}",
            project,
            touch=width == 390,
            address="/#/model?file=m.yaml&left=none&libraries=good.yaml",
            allow_refusal=expected_refusal,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            check(page)
            print(
                f"PASS diagnostic source and cursor by mouse and keyboard at {width} px",
                flush=True,
            )


def check_model_issue_click(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    source = root / "model.yaml"
    source.write_text(
        IMMEDIATE_MODEL.replace("capacity: $cap", "capacity: 400")
        .replace(
            "nodes: {A: {}, B: {}}",
            "nodes: {A: {attrs.lat: 48.86, attrs.lon: 2.35}, B: {attrs.lat: 40.42, attrs.lon: -3.70}}",
        )
        .replace("rate: 10", "rate: $cap")
        .replace("placement: delivery", "placement: missing"),
        encoding="utf-8",
    )
    with workspace(
        browser,
        entrypoint,
        root / "issue-click",
        source,
        address="/#/model?file=model.yaml&left=none",
        allow_refusal=lambda path, status, body: path == "/api/v1/preview/row"
        and status == 400
        and "Unknown placement question 'missing'" in body,
    ) as page:
        page.set_viewport_size({"width": 1280, "height": 844})
        strip = page.locator(".model .issues")
        jump = button(strip, re.compile(r"^Line \d+$"))
        expect(jump).to_be_visible()
        # A reason of several lines, as that of a map from Census data, leaves the button its room.
        assert jump.evaluate("""node => {
            const said = node.closest("p").firstElementChild, before = said.textContent;
            const width = node.offsetWidth;
            said.textContent = `${before} `.repeat(12);
            const same = node.offsetWidth === width;
            said.textContent = before;
            return same;
        }""")
        page.locator(".model .drawing-host .wire").click()
        capacity = page.locator(".model .side").get_by_role("textbox", name="Capacity")
        capacity.fill("800")
        box = jump.bounding_box()
        assert box
        jump.evaluate("""node => {
            document.addEventListener('pointerup', () => {
                window.issueSurvived = node.isConnected;
            }, { once: true });
        }""")
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        with page.expect_response(
            lambda reply: reply.url.endswith("/preview/row")
            and reply.status == 400
            and "capacity: 800" in reply.request.post_data_json["text"]
        ) as refused:
            with page.expect_response(
                lambda reply: reply.url.endswith("/preview/drawing")
                and "capacity: 800" in reply.request.post_data_json["text"]
            ):
                page.mouse.down()
            expect(page.locator("footer.status")).not_to_contain_text("Checking")
            page.mouse.up()
        assert "Unknown placement question 'missing'" in refused.value.text()
        assert "capacity: 800" in model_text(page)
        assert page.evaluate("window.issueSurvived"), (
            "The strip replaced the pressed button"
        )
        expect(page.get_by_role("textbox", name="Model", exact=True)).to_be_focused()
        expect(page.locator(".cm-activeLine")).to_contain_text("placement: missing")
    print("PASS one click commits the link capacity and jumps to the error", flush=True)


def check_model_short_cable(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "model-short-cable"
    project.mkdir()
    (project / "cable.yaml").write_text(
        """\
units: {length: km}
physical:
  West: {attrs.lat: 40.0, attrs.lon: -75.0}
  Junction: {}
  South: {attrs.lat: 41.0, attrs.lon: -80.0}
  duct: {ends: [West, Junction], length: 3}
  tail: {ends: [Junction, South], length: 22}
  route: {ends: [West, South], segments: [duct, tail]}
network:
  nodes: {A: {location: West}, B: {location: South}}
  links: {ab: {ends: [A, B], via: route, capacity: $cap}}
study:
  vars:
    design: {Near: {cap: 10}, Mid: {cap: 20}, Far: {cap: 30}}
""",
        encoding="utf-8",
    )
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"model-short-cable-{width}",
            project,
            touch=width == 390,
            address="/#/model?file=cable.yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            expect(page.locator("footer")).to_contain_text("No errors")
            button(page, "To check: 1").click()
            warning = page.get_by_role("dialog", name="To check").get_by_role(
                "listitem"
            )
            expect(warning).to_have_count(1)
            expect(warning).to_contain_text(
                "length 25 km, but its ends are 437.074 km apart"
            )
            expect(warning).to_contain_text("Near, Mid, Far")
    print(
        "PASS all three variants share the short-cable warning at both widths",
        flush=True,
    )


def check_model_optic_price(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "model-optic-price"
    project.mkdir()
    (project / "optic.yaml").write_text(
        """\
units: {rate: Gb/s}
network:
  nodes: {A: {attrs.role: pop}, B: {attrs.role: pop}}
  links: {ab: {ends: [A, B], capacity: $cap, attrs.kind: inter_metro_corridor}}
recipe:
  - wiring: {pop: clos_l16_s4}
  - equipment: {}
  - add:
      domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
      demands: {flow: {source: 'A/leaf[1]', destination: 'B/leaf[1]', rate: 10}}
      questions: {delivery: {type: placement, demands: flow}}
study:
  metrics: [delivered]
  placement: delivery
  vars:
    design: {Small: {cap: 3200}, Large: {cap: 6400}}
""",
        encoding="utf-8",
    )
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"model-optic-price-{width}",
            project,
            touch=width == 390,
            address="/#/model?file=optic.yaml&select=record:recipe/1",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            change = button(page.locator(".optic-prices"), "Change 800G-DR4")
            change.click()
            price = page.locator('.side [data-field="components/800G-DR4/capex"] input')
            expect(price).to_be_visible()
            expect(price).to_have_value(re.compile(r"^3,?000$"))
            expect(price).to_be_focused()
    print(
        "PASS Change opens the optic price and keeps its focus at both widths",
        flush=True,
    )


IMMEDIATE_MODEL = """\
units: {rate: Gb/s}
network:
  nodes: {A: {}, B: {}}
  links: {ab: {ends: [A, B], capacity: $cap}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {flow: {source: A, destination: B, rate: 10}}
failures:
  mix:
    modes:
      - {weight: 50, failures: [{links: ab}]}
      - {weight: 50, failures: [{nodes: B}]}
      - {weight: 25, failures: [{nodes: A}]}
questions:
  delivery: {type: placement, demands: flow, failures: mix, iterations: 3, seed: 1}
components:
  Spare: {capex: 42, power: 2}
study:
  metrics: [delivered]
  placement: delivery
  vars:
    design: {Small: {cap: 100}, Large: {cap: 200}}
"""


def model_text(page: Page) -> str:
    return page.evaluate("""async () => {
        const {EditorView} = await import('/static/editor-deps.js');
        const {sourceText} = await import('/static/editor-line-endings.js');
        const state = EditorView.findFromDOM(document.querySelector('.cm-editor')).state;
        return sourceText(state, state.doc.toString());
    }""")


def check_model_immediate_edit(
    browser: Browser | BrowserType, entrypoint: Path, root: Path, action: str
) -> None:
    project = root / f"immediate-{action}"
    project.mkdir()
    model = IMMEDIATE_MODEL
    if action == "undo-typing":
        model = model.replace(
            "components:\n",
            "  backup: {type: placement, demands: flow}\n"
            "  reserve: {type: placement, demands: flow}\ncomponents:\n",
        )
    original = "".join(
        line.replace("\n", "\r\n") if number % 2 == 0 else line
        for number, line in enumerate(model.splitlines(keepends=True))
    ).rstrip("\r\n")
    file = project / "model.yaml"
    address = {"kinds": "failures/mix", "undo-typing": "questions/delivery"}.get(
        action, "components/Spare"
    )
    pattern = "**/api/v1/preview/drawing"

    def expected_refusal(path: str, status: int, body: str) -> bool:
        return (
            path == "/api/v1/preview/drawing"
            and status == 409
            and error_code(body) == "conflict"
        ) or (
            action == "undo-typing"
            and path == "/api/v1/preview/row"
            and status == 400
            and "Select one placement question" in body
        )

    for width in WIDTHS:
        file.write_bytes(original.encode("utf-8"))
        with workspace(
            browser,
            entrypoint,
            root / f"immediate-{action}-{width}",
            project,
            touch=width == 390,
            allow_refusal=expected_refusal,
            address=f"/#/model?file=model.yaml&left=none&select=record:{address}",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            status, card = page.locator("footer.status"), page.locator(".model .side")
            undo, redo = button(page, "Undo"), button(page, "Redo")
            expect(status).to_contain_text("No errors")
            assert model_text(page) == original

            def delete_kind(name: str, card: Locator = card) -> None:
                kind = card.get_by_role("group", name=re.compile(rf": {name}$"))
                kind.get_by_role("button", name=re.compile(rf": {name}$")).click()
                button(kind, "Delete this kind").click()

            def duplicate(card: Locator = card) -> None:
                button(card, "Actions").click()
                page.get_by_role("menuitem", name="Duplicate", exact=True).click()

            if action == "kinds":
                delete_kind("ab")
                first = model_text(page)
                assert "failures: [{links: ab}]" not in first
                assert "failures: [{nodes: B}]" in first
                delete_kind("B")
                edited = model_text(page)
                assert "failures: [{nodes: B}]" not in edited
                assert "failures: [{nodes: A}]" in edited
                expect(card.locator(".mode")).to_have_count(1)
            elif action == "undo-typing":
                button(card, "Actions").click()
                page.get_by_role(
                    "menuitem", name=re.compile("^Delete question")
                ).click()
                notice = page.locator(".notice")
                expect(notice).to_contain_text("delivery deleted")
                first = model_text(page)
                assert "delivery:" not in first and "placement: delivery" not in first
                notice.get_by_role("link", name="study: placement").click()
                editor = page.locator(".cm-content")
                expect(page.locator(".cm-activeLine")).to_contain_text("study:")
                editor.press("ControlOrMeta+End")
                page.keyboard.insert_text("\n# temporary comment")
                edited = model_text(page)
                assert "# temporary comment" in edited
                expect(notice).to_be_hidden()
            else:
                held: list[Route] = []
                if action in ("undo", "save"):
                    page.route(
                        pattern, lambda route, _request, held=held: held.append(route)
                    )
                duplicate()
                first = model_text(page)
                assert "Spare-2:" in first
                if action in ("undo", "save"):
                    for _ in range(WAIT // 50):
                        if held:
                            break
                        page.wait_for_timeout(50)
                    assert held and held[0].request.post_data_json["text"] == first
                    pending = held.pop(0)
                    expect(status).to_contain_text("Checking")
                    if action == "undo":
                        undo.click()
                        assert model_text(page) == original
                        pending.continue_()
                        page.unroute(pattern)
                        # A later check may have come while this one was held.
                        for route in held:
                            route.continue_()
                        expect(status).not_to_contain_text("Checking")
                        expect(page.locator(".model .issues")).to_be_hidden()
                        expect(page.locator("[data-action=run]")).to_be_enabled()
                        assert model_text(page) == original
                        redo.click()
                        expect(status).not_to_contain_text("Checking")
                        expect(page.locator(".model .issues")).to_be_hidden()
                        expect(page.locator("[data-action=run]")).to_be_enabled()
                        assert model_text(page) == first
                    else:
                        expect(button(page, "Save")).to_be_enabled()
                        page.locator("[data-action=file]").click()
                        expect(
                            page.get_by_role("menuitem", name="Save a copy", exact=True)
                        ).to_be_enabled()
                        page.keyboard.press("Escape")
                        reply = pending.fetch()
                        assert reply.ok
                        with page.expect_response("**/api/v1/save") as saved:
                            button(page, "Save").click()
                        assert saved.value.ok
                        assert file.read_bytes() == first.encode("utf-8")
                        pending.fulfill(response=reply)
                        page.unroute(pattern)
                        # A later check may have come while this one was held.
                        for route in held:
                            route.continue_()
                        expect(status).not_to_contain_text("Checking")
                        expect(page.locator(".model .issues")).to_be_hidden()
                        expect(page.locator("[data-action=run]")).to_be_enabled()
                        expect(status.get_by_text("Saved", exact=True)).to_be_visible()
                        assert model_text(page) == first
                    print(
                        f"PASS immediate {action} with exact YAML at {width} px",
                        flush=True,
                    )
                    continue
                page.evaluate(
                    "location.hash = location.hash.replace('Spare-2', 'Spare')"
                )
                expect(
                    card.get_by_role("textbox", name="Name", exact=True)
                ).to_have_value("Spare")
                duplicate()
                edited = model_text(page)
                assert "Spare-2:" in edited and "Spare-3:" in edited

            expect(status).not_to_contain_text("Checking")
            assert model_text(page) == edited
            undo.click()
            assert model_text(page) == first
            undo.click()
            assert model_text(page) == original
            redo.click()
            assert model_text(page) == first
            redo.click()
            assert model_text(page) == edited
            if action == "undo-typing":
                expect(page.locator(".model .issues")).to_contain_text(
                    "Select one placement"
                )
                button(page, "Outline").click()
                page.locator('.outline [data-address="metrics"]').click()
                button(card, "Repair binding for Delivered traffic").click()
                dialog = page.get_by_role(
                    "dialog", name="Choose a question for Delivered traffic"
                )
                dialog.get_by_role("combobox").select_option(label="reserve")
                button(dialog, "Apply binding").click()
                expect(page.locator(".model .issues")).to_be_hidden()
                assert "placement: reserve" in model_text(page)
                with page.expect_response(
                    lambda reply, edited=edited: reply.url.endswith("/preview/row")
                    and reply.status == 400
                    and reply.request.post_data_json["text"] == edited
                ) as refused:
                    undo.click()
                assert "Select one placement question" in refused.value.text()
                assert model_text(page) == edited
            print(
                f"PASS immediate {action} with exact Undo and Redo at {width} px",
                flush=True,
            )


def check_model_metric_choices(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "model-metric-choices"
    project.mkdir()
    original = IMMEDIATE_MODEL.replace(
        "questions:\n",
        "  far: {modes: [{weight: 1, failures: [{nodes: B}]}]}\n"
        "questions:\n  aplain: {type: placement, demands: flow}\n",
    ).replace("failures: mix, iterations:", "failures: $events, iterations:")
    original = original.replace(
        "  metrics: [delivered]\n  placement: delivery\n", ""
    ).replace(
        "Small: {cap: 100}, Large: {cap: 200}",
        "Small: {cap: 100, events: mix}, Large: {cap: 200, events: far}",
    )

    def refused(path: str, status: int, body: str) -> bool:
        return (
            path in {"/api/v1/preview/row", "/api/v1/preview/drawing"}
            and status == 400
            and ("mix" in body or "study-report-selection" in body)
        ) or (
            path == "/api/v1/preview/drawing"
            and status == 408
            and "Build timed out." in body
        )

    for width in WIDTHS:
        file = project / "model.yaml"
        file.write_text(original, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"model-metric-choices-{width}",
            project,
            touch=width == 390,
            address="/#/model?file=model.yaml&left=none&select=record:metrics",
            allow_refusal=refused,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            seen: list[Request] = []
            page.on("request", lambda request, seen=seen: seen.append(request))
            card, status = page.locator(".model .side"), page.locator("footer.status")
            variants = page.get_by_role("combobox", name="Variant", exact=True)
            bac = card.get_by_role("checkbox", name="Available bandwidth", exact=True)
            losses = page.get_by_role(
                "checkbox", name="Loss probability and lost traffic", exact=True
            )
            undo, run = button(page, "Undo"), page.locator("[data-action=run]")
            all_metrics = button(card, "Use suggested metrics")
            expect(all_metrics).to_be_visible()
            expect(status).to_contain_text("No errors")
            expect(bac).not_to_be_checked()
            expect(page.locator("header [data-action=undo]")).to_be_disabled()
            expect(run).to_be_enabled()
            assert model_text(page) == original

            binding = card.locator(".ticks > div").filter(has=losses).locator(".note")
            expect(binding).to_have_text("delivery")
            losses.click()
            expect(losses).to_be_checked()
            expect(bac).not_to_be_checked()
            bound = model_text(page)
            assert "placement: delivery" in bound and "failure_study:" not in bound
            undo.click()
            expect(losses).not_to_be_checked()
            expect(all_metrics).to_be_visible()
            assert model_text(page) == original

            expect(status).to_contain_text("No errors")
            all_metrics.click()
            other = button(status, "Error in Large")
            expect(other).to_have_attribute(
                "title", re.compile("failure study name.*vars")
            )
            expect(run).to_be_disabled()
            assert not any(
                urlsplit(request.url).path == "/api/v1/jobs" for request in seen
            )
            expect(bac).to_be_checked()
            expect(losses).to_be_checked()
            expect(binding).to_have_text("delivery")
            bulk = model_text(page)
            assert "draw_losses" in bulk and "placement: delivery" in bulk, bulk
            assert "failure_study:" not in bulk
            other.click()
            issues = page.locator(".model .issues")
            expect(issues).to_contain_text("one failure study name")
            expect(button(issues, re.compile(r"Line \d+"))).to_be_visible()
            expect(run).to_be_disabled()
            variants.select_option("0")
            expect(other).to_be_visible()

            # An explicit failure name works in Small and can be removed there.
            button(card, "+ Add a field").click()
            button(card, "Failures").click()
            failures = card.get_by_role("combobox", name="Failures", exact=True)
            failures.select_option(label="mix")
            expect(other).to_be_visible()
            expect(other).to_have_attribute("title", re.compile("mix"))
            expect(failures.locator("option:checked")).to_have_text("mix")
            failures.select_option(label="Not set")
            expect(other).to_have_attribute(
                "title", re.compile("failure study name.*vars")
            )
            expect(run).to_be_disabled()
            assert "failure_study:" not in model_text(page)
            undo.click()
            expect(other).to_be_visible()
            with page.expect_response(
                lambda response: urlsplit(response.url).path
                == "/api/v1/preview/drawing"
                and response.request.post_data_json["row"] == 1
            ):
                variants.select_option("1")
            expect(issues).to_contain_text("mix")
            expect(button(issues, re.compile(r"Line \d+"))).to_be_visible()
            expect(run).to_be_disabled()
            button(card, "Repair binding for Available bandwidth").click()
            dialog = page.get_by_role(
                "dialog", name="Choose a question for Available bandwidth"
            )
            expect(
                dialog.get_by_role("option", name="delivery", exact=True)
            ).to_have_count(1)
            button(dialog, "Apply binding").click()
            expect(bac).to_be_checked()
            expect(issues).to_contain_text("one failure study name")
            repaired = model_text(page)
            assert "failure_study:" not in repaired

            # An absent full answer must leave the edited source untouched.
            page.route(
                "**/api/v1/preview/drawing",
                lambda route: route.fulfill(
                    status=408,
                    json={"error": {"code": "timeout", "message": "Build timed out."}},
                ),
                times=1,
            )
            variants.select_option("0")
            expect(issues).to_contain_text("Build timed out.")
            expect(run).to_be_disabled()
            assert model_text(page) == repaired
            undo.click()
            expect(bac).to_be_checked()
            expect(run).to_be_enabled()
            undo.click()
            expect(other).to_have_attribute(
                "title", re.compile("failure study name.*vars")
            )
            expect(bac).to_be_checked()
            undo.click()
            expect(bac).not_to_be_checked()
            expect(all_metrics).to_be_visible()
            assert model_text(page) == original
            assert file.read_text(encoding="utf-8") == original
            with page.expect_response("**/api/v1/jobs") as started:
                run.click()
            assert started.value.ok
            expect(page).to_have_url(re.compile(r"#/study"), timeout=JOB_WAIT)
            assert file.read_text(encoding="utf-8") == original
            assert not any(
                urlsplit(request.url).path == "/api/v1/preview/metrics"
                for request in seen
            )
            print(
                f"PASS explicit metrics, repair, timeout and default Study at {width} px",
                flush=True,
            )


def check_model_background_rows(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    source = (
        IMMEDIATE_MODEL.replace(
            "questions:\n",
            "  far: {modes: [{weight: 1, failures: [{nodes: B}]}]}\nquestions:\n",
        )
        .replace("failures: mix, iterations:", "failures: $events, iterations:")
        .replace("metrics: [delivered]", "metrics: [bac]\n  bw_levels: [0.95]")
        .replace(
            "Small: {cap: 100}, Large: {cap: 200}",
            "Small: {cap: 100, events: mix}, Large: {cap: 200, events: far}",
        )
    )
    for width in WIDTHS:
        for scenario in ("pending", "lost"):
            directory = root / f"model-background-{width}-{scenario}"
            project = directory / "project"
            project.mkdir(parents=True)
            (project / "model.yaml").write_text(source, encoding="utf-8")
            held: list[Route] = []

            def hold(route: Route, _request: Request, held=held) -> None:
                held.append(route)

            def prepare(page: Page, scenario=scenario, hold=hold) -> None:
                if scenario == "pending":
                    page.route("**/api/v1/preview/row", hold, times=1)
                else:
                    page.add_init_script("""(() => {
                      const request = window.fetch;
                      window.attempts = 0;
                      window.fetch = (url, options) => {
                        if (new URL(url, location.href).pathname === '/api/v1/preview/row') {
                          window.attempts += 1;
                          if (window.attempts <= 2) throw new TypeError('Connection lost');
                        }
                        return request(url, options);
                      };
                    })();""")

            with workspace(
                browser,
                entrypoint,
                directory,
                project,
                touch=width == 390,
                address="/#/model?file=model.yaml",
                prepare=prepare,
                # Rows side by side would be refused before the first result is there.
                options=("--rows-at-once", "1") if scenario == "lost" else (),
            ) as page:
                page.set_viewport_size({"width": width, "height": 844})
                run = page.locator("[data-action=run]")
                status = page.locator("footer.status")
                if scenario == "pending":
                    for _ in range(WAIT // 50):
                        if held:
                            break
                        page.wait_for_timeout(50)
                    assert held, "Study did not ask about Large"
                else:
                    for _ in range(WAIT // 50):
                        if page.evaluate("window.attempts") == 2:
                            break
                        page.wait_for_timeout(50)
                    assert page.evaluate("window.attempts") == 2
                expect(status).to_contain_text("Checked 1 of 2 runs")
                expect(run).to_be_enabled()
                if scenario == "lost":
                    # Keep Study on the live job while the first result is being opened.
                    page.route("**/api/v1/results", hold, times=1)
                try:
                    with page.expect_response("**/api/v1/jobs") as started:
                        run.click()
                    assert started.value.ok
                    for _ in range(JOB_WAIT // 250):
                        job = page.evaluate("""async () => {
                          const token = localStorage.getItem('netlab-ui-token');
                          const response = await fetch('/api/v1/project', {
                            headers: { Authorization: `Bearer ${token}` },
                          });
                          return (await response.json()).job;
                        }""")
                        if job and job["status"] in {"completed", "failed"}:
                            break
                        page.wait_for_timeout(250)
                    reason = "selects different questions or failure studies"
                    assert job["status"] == "failed" and reason in job["reason"], job
                    if scenario == "lost":
                        expect(page.locator(".notice")).to_contain_text(reason)
                        assert page.evaluate("window.attempts") == 2
                    else:
                        expect(page.get_by_text(reason).first).to_be_visible()
                finally:
                    if held:
                        held.pop().continue_()
                print(f"PASS Run with the {scenario} check at {width} px", flush=True)


def check_model_warning_places(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "model-warning-places"
    project.mkdir()
    (project / "variant-places.yaml").write_text(
        """\
units: {rate: Gb/s}
components:
  Core: {capex: 90, attrs: {capacity: 50, ports: 2}}
  Edge: {capex: 90, attrs: {capacity: 50, ports: 2}}
  SpineRouter: {capex: 10, attrs: {capacity: 200, ports: 2}}
  Common: {power: 7, power_max: 6}
network:
  nodes:
    A: {hardware: {component: $platform}, attrs.role: spine}
    B: {hardware: {component: SpineRouter}, attrs.role: leaf}
  links:
    ab: {ends: [A, B], capacity: 100}
domains: {transport: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {flow: {source: A, destination: B, rate: $rate}}
questions: {busy: {type: placement, demands: flow}}
study:
  vars:
    design:
      Alpha: {platform: Core, rate: 110}
      Beta: {platform: Edge, rate: 120}
""",
        encoding="utf-8",
    )
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"model-warning-places-{width}",
            project,
            touch=width == 390,
            address="/#/model?file=variant-places.yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            badge = button(page, re.compile(r"^To check: [45]$"))
            expect(badge).to_have_text("To check: 5")
            badge.click()
            dialog = page.get_by_role("dialog", name="To check")
            lines = dialog.get_by_role("listitem")
            expect(lines).to_have_count(5)
            expect(lines.filter(has_text="Component 'Common'")).to_contain_text(
                "Alpha, Beta"
            )
            expect(lines.filter(has_text="110 Gb/s")).to_contain_text("Alpha")
            expect(lines.filter(has_text="120 Gb/s")).to_contain_text("Beta")
            small = lines.filter(has_text="above its platform capacity of 50 Gb/s")
            expect(small).to_have_count(2)
            expect(small.filter(has_text="Alpha")).to_contain_text("components.Core")
            expect(small.filter(has_text="Beta")).to_contain_text("components.Edge")
            print(
                f"PASS warning locations distinguish Alpha and Beta at {width} px",
                flush=True,
            )


SLIP_MODEL = """\
units: {rate: Gb/s}
components:
  Core: {capex: 90, power: 7, power_max: 6, attrs: {capacity: 200, ports: 4}}
  SpineRouter: {capex: 10, attrs: {capacity: 200, ports: 4}}
network:
  nodes:
    A: {hardware: {component: Core}, attrs.role: spine}
    B: {hardware: {component: Core}, attrs.role: spine}
  links:
    ab: {ends: [A, B], capacity: $cap}
domains: {net: {nodes: '**', forwarding: {routing: open_r, admission: none}}}
demands: {flow: {source: A, destination: B, rate: 10}}
questions: {busy: {type: placement, demands: flow}}
study: {vars: {cap: [100, 110]}}
"""


def check_model_slips(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """A likely slip is said beside the model, and a dear platform is none. BGP brings the colors of AS."""
    project = root / "model-slips"
    project.mkdir()
    (project / "slip.yaml").write_text(SLIP_MODEL, encoding="utf-8")
    (project / "dear.yaml").write_text(
        SLIP_MODEL.replace("power_max: 6", "power_max: 8"), encoding="utf-8"
    )
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"model-slips-{width}",
            project,
            touch=width == 390,
            address="/#/model?file=slip.yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            expect(page.locator("footer")).to_contain_text("No errors")
            count = page.locator("footer").get_by_role("button", name="To check: 1")
            expect(count).to_be_visible()
            if width == 390:
                model_outline(page).click()
            card = page.locator(".model .slips")
            expect(card).to_have_text(
                re.compile("typical power 7 W above maximum 6 W.*Show")
            )
            fits(page)
            button(card, "Show").click()
            field = page.locator('.side [data-field="components/Core/power_max"] input')
            expect(field).to_be_focused()
            if width == 390:
                model_outline(page).click()
            button(card, "Close").click()
            expect(card).to_be_hidden()
            expect(count).to_be_visible()
            open_yaml(page)
            expect(card).to_be_hidden()

            page.goto(page.url.split("#")[0] + "#/model?file=dear.yaml")
            expect(page.locator("footer")).to_contain_text("No errors")
            expect(page.locator("footer")).not_to_contain_text("To check")
            expect(card).to_be_hidden()
            legend = page.locator(".network .legend")
            expect(button(legend, "+ New AS")).to_have_count(0)
            page.goto(
                page.url.split("#")[0]
                + "#/model?file=dear.yaml&select=record:domains/net"
            )
            page.locator(
                '.side [data-field="domains/net/forwarding/routing"] select'
            ).select_option(label="BGP")
            expect(button(legend, "AS 65000")).to_contain_text("2")
            expect(button(legend, "+ New AS")).to_be_visible()
            expect(page.locator(".canvas .wire.as-1")).to_have_count(1)
            fits(page)
    print(
        "PASS a likely slip is said once and BGP shows its AS at both widths",
        flush=True,
    )


COPIES_MODEL = """\
units: {rate: Gb/s}
blueprints:
  Site:
    params: {up.capacity: 100}
    nodes: {core: {count: 3}, edge: {}}
    links: {up: {ends: [edge, core]}}
network:
  nodes:
    north: {blueprint: Site}
    south: {blueprint: Site}
    west: {blueprint: Site}
"""

CABLE_MODEL = """\
units: {rate: Gb/s, time: ms, length: km}
physical:
  Boston: {attrs.lat: 42.36, attrs.lon: -71.06}
  NewYork: {attrs.lat: 40.71, attrs.lon: -74.01}
  Chicago: {attrs.lat: 41.88, attrs.lon: -87.63}
  east: {ends: [Boston, NewYork], length: 306, attrs.kind: fibre}
  west: {ends: [NewYork, Chicago], length: 1145, attrs.kind: fibre}
  whole: {segments: [east, west]}
network:
  nodes: {b: {location: Boston}, c: {location: Chicago}}
  links: {b-c: {ends: [b, c], capacity: 100, via: whole}}
"""


def check_model_link_card(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """A change in copies says how many links it reaches. A phone shows the card of a link without scrolling."""
    project = root / "model-link-card"
    project.mkdir()
    (project / "copies.yaml").write_text(COPIES_MODEL, encoding="utf-8")
    (project / "cable.yaml").write_text(CABLE_MODEL, encoding="utf-8")

    def open_link(page: Page) -> None:
        wire = page.locator("svg.drawing .wire")
        expect(wire).to_have_count(1)
        wire.press("Enter")

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"model-link-card-{width}",
            project,
            touch=width == 390,
            address="/#/model",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_file(page, "copies.yaml")
            south = page.locator(".drawing [data-key]").filter(
                has=page.locator("title", has_text="south")
            )
            south.dblclick()
            side, form = page.locator(".side"), page.locator(".map-card")

            def change(name: str, value: int, side: Locator = side) -> None:
                box = side.get_by_label(name, exact=True)
                box.fill(str(value))
                box.press("Tab")

            open_link(page)
            change("Capacity", 400)
            expect(form.locator("h2, h3")).to_have_text("Change capacity")
            expect(form.locator(".choice")).to_have_text(
                ["All 3 copies · 9 links", "Only south · 3 links"]
            )
            fits(page)
            form.get_by_label("Only south").check()
            button(form, "Change").click()
            expect(page.locator("footer")).to_contain_text("No errors")
            change("Capacity", 200)
            expect(form.locator(".choice").first).to_have_text(
                re.compile("^All 3 copies · 6 links.*south")
            )
            explains(
                form.get_by_text("Not changed: south"),
                "These copies have a value of their own.",
                width == 390,
            )
            button(form, "Cancel").click()
            change("Delay", 5)
            expect(form.locator("h2, h3")).to_have_text("Change delay")
            button(form, "Cancel").click()

            address = page.url.split("#")[0]
            page = page.context.new_page()
            page.set_viewport_size({"width": width, "height": 844})
            page.goto(f"{address}#/model?file=cable.yaml")
            side = page.locator(".side")
            open_link(page)
            route = side.get_by_label("Route")
            expect(route.locator("option:checked")).to_contain_text("NewYork")
            for height in (844, 667) if width == 390 else (844,):
                page.set_viewport_size({"width": width, "height": height})
                fits(page)
                frame = side.bounding_box()
                assert frame
                # A low phone shows the delay beside the capacity, and the route after scrolling.
                second = route if height == 844 else side.get_by_label("Delay")
                for field in (side.get_by_label("Capacity", exact=True), second):
                    box = field.bounding_box()
                    assert box and frame["y"] <= box["y"], (height, frame, box)
                    end = box["y"] + box["height"]
                    assert end <= frame["y"] + frame["height"], (height, frame, box)
                canvas = page.locator(".network .canvas").bounding_box()
                assert canvas and canvas["height"] >= 60, (height, canvas)
    print(
        "PASS the card of a link says what a change reaches and fits a phone",
        flush=True,
    )


def check_model_early_choice(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """What a person chooses before NetLab has answered about the text waits for the answer."""
    project = root / "model-early-choice"
    project.mkdir()
    (project / "early.yaml").write_text(MODEL, encoding="utf-8")
    systems = "A: {asn: 65000}, B: {asn: 65000}, C: {asn: 65010}, D: {asn: 65020}"
    (project / "four.yaml").write_text(
        MODEL.replace("A: {}, B: {}", systems), encoding="utf-8"
    )
    drawing = "**/api/v1/preview/drawing"
    held: list[Route] = []

    def hold(route: Route, _request) -> None:
        held.append(route)

    def wait_held(page: Page) -> None:
        for _ in range(WAIT // 50):
            if held:
                return
            page.wait_for_timeout(50)
        raise AssertionError("Model did not ask for a drawing")

    def answer() -> None:
        held.pop().continue_()

    def routing(page: Page) -> Locator:
        return page.locator(
            '.side [data-field="domains/net/forwarding/routing"] select'
        )

    def system(page: Page, asn: int) -> Locator:
        return button(page.locator(".network .legend"), f"AS {asn}")

    def good(page: Page) -> None:
        expect(page.locator("footer")).to_contain_text("No errors")

    def close(page: Page) -> None:
        button(page.locator(".side"), "Close").click()

    def reopen(page: Page) -> None:
        """Opens the routing of the file by its address."""
        page.evaluate("location.hash += '&select=record:domains/net'")

    def routing_of(page: Page, label: str) -> None:
        close(page)
        reopen(page)
        routing(page).select_option(label=label)

    def node(page: Page, name: str) -> Locator:
        return page.locator(".drawing [data-key]").filter(
            has=page.locator("title", has_text=re.compile(f"^{name}$"))
        )

    def as_choice(page: Page) -> Locator:
        return page.locator(".side select").filter(has_text="New AS")

    def put(page: Page, name: str, asn: int) -> None:
        """Chooses the AS of a node on its card."""
        node(page, name).click()
        as_choice(page).select_option(label=f"AS {asn}")

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"model-early-choice-{width}",
            project,
            touch=width == 390,
            address="/#/model",
        ) as first:
            errors: list[str] = []

            def fresh(
                name: str,
                handler: Callable | None = hold,
                first: Page = first,
                width: int = width,
                errors: list[str] = errors,
            ) -> Page:
                """A page of its own with the routing of a file open. `handler` gets the first request of the drawing."""
                page = first.context.new_page()
                page.set_viewport_size({"width": width, "height": 844})
                page.on("pageerror", lambda error: errors.append(str(error)))
                if handler:
                    page.route(drawing, handler, times=1)
                at = f"{name}.yaml&select=record:domains/net"
                page.goto(f"{first.url.split('#')[0]}#/model?file={at}")
                return page

            # BGP needs the nodes of its domain, for their AS. It does not need its panel.
            page = fresh("early")
            routing(page).select_option(label="BGP")
            wait_held(page)
            expect(routing(page).locator("option:checked")).to_have_text("BGP")
            expect(page.locator("[data-action=save]")).to_be_disabled()
            close(page)
            answer()
            expect(system(page, 65000)).to_contain_text("2")
            good(page)
            text = model_text(page)
            assert "routing: bgp" in text and "igp: shortest_paths" in text, text
            assert text.count("asn: 65000") == 2, text
            page.get_by_role("button", name="Undo", exact=True).click()
            expect(page.locator(".cm-content")).not_to_contain_text("bgp")
            assert model_text(page) == MODEL, "One choice is one Undo"

            # Undo takes a waiting choice back.
            page = fresh("early")
            routing(page).select_option(label="BGP")
            wait_held(page)
            close(page)
            page.get_by_role("button", name="Undo", exact=True).click()
            expect(page.locator("[data-action=undo]:enabled")).to_have_count(0)
            answer()
            good(page)
            assert model_text(page) == MODEL

            # A panel that is opened again has the waiting value, and Undo takes it from there too.
            page = fresh("early")
            routing(page).select_option(label="BGP")
            wait_held(page)
            chosen = routing(page).locator("option:checked")
            for back in ("Shortest paths", "BGP"):
                close(page)
                expect(routing(page)).to_have_count(0)
                reopen(page)
                expect(chosen).to_have_text("BGP")
                if back == "BGP":
                    break
                page.get_by_role("button", name="Undo", exact=True).click()
                expect(chosen).to_have_text(back)
                routing(page).select_option(label="BGP")
            answer()
            expect(system(page, 65000)).to_contain_text("2")
            assert model_text(page).count("asn: 65000") == 2, model_text(page)

            # A person who thinks better of it leaves nothing of the first choice.
            page = fresh("early")
            routing(page).select_option(label="BGP")
            wait_held(page)
            routing(page).select_option(label="Shortest paths")
            answer()
            good(page)
            assert model_text(page) == MODEL

            # A request that broke off is no answer. The choice waits for the next one.
            page = fresh("early", None)
            end = give_to(page, drawing, lambda route: route.abort())
            page.reload()
            expect(page.locator(".model .issues")).to_be_visible()
            routing(page).select_option(label="BGP")
            page.wait_for_timeout(500)
            expect(routing(page).locator("option:checked")).to_have_text("BGP")
            end()
            close(page)
            expect(system(page, 65000)).to_contain_text("2")
            assert model_text(page).count("asn: 65000") == 2, model_text(page)

            # Two nodes while NetLab checks an edit. The second waits for what NetLab says about the first.
            page = fresh("four", None)
            expect(system(page, 65000)).to_contain_text("2")
            good(page)
            page.route(drawing, hold, times=1)
            routing(page).select_option(label="Open/R")
            wait_held(page)
            for name in ("A", "B"):
                close(page)
                put(page, name, 65010)
            answer()
            expect(system(page, 65010)).to_contain_text("3")
            good(page)

            # One Undo takes back the last of two choices only, also with the card open again.
            page.route(drawing, hold, times=1)
            routing_of(page, "Shortest paths")
            wait_held(page)
            for name in ("A", "B"):
                close(page)
                put(page, name, 65020)
            close(page)
            page.get_by_role("button", name="Undo", exact=True).click()
            for name, asn in (("A", 65020), ("B", 65010)):
                node(page, name).click()
                expect(as_choice(page).locator("option:checked")).to_have_text(
                    f"AS {asn}"
                )
                close(page)
            answer()
            expect(system(page, 65020)).to_contain_text("2")
            expect(system(page, 65010)).to_contain_text("2")
            good(page)
            page.get_by_role("button", name="Undo", exact=True).click()
            expect(system(page, 65010)).to_contain_text("3")
            good(page)

            # The same while NetLab looks at the first choice itself.
            page.route(drawing, hold, times=1)
            put(page, "A", 65020)
            close(page)
            put(page, "B", 65020)
            wait_held(page)
            answer()
            expect(system(page, 65020)).to_contain_text("3")
            good(page)
            assert not errors, errors
    print("PASS a choice made before the answer is kept at both widths", flush=True)


# Three places with two nodes each, one that keeps its AS, and a mix of two kinds of failure.
PRESS_MODEL = """\
physical:
  Central: {attrs: {kind: metro, lat: 39, lon: -95}}
  East: {attrs: {kind: metro, lat: 40, lon: -75}}
  West: {attrs: {kind: metro, lat: 38, lon: -120}}
  North: {attrs: {kind: metro, lat: 47, lon: -97}}
network:
  nodes:
    a: {location: Central, asn: 64510}
    b: {location: Central, asn: 64511}
    c: {location: East}
    d: {location: East}
    e: {location: West}
    g: {location: West}
    n: {location: North, asn: 64999}
  links:
    ac: {ends: [a, c], capacity: 10}
    ae: {ends: [a, e], capacity: 10}
    bd: {ends: [b, d], capacity: 10}
    bg: {ends: [b, g], capacity: 10}
    an: {ends: [a, n], capacity: 10}
failures:
  mix:
    modes:
      - {weight: 2, failures: [{links: "**", any: 1}]}
      - {weight: 3, failures: [{nodes: "**", any: 1}]}
"""


def check_model_frame(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "model-frame"
    project.mkdir()
    model = MODEL.replace("A: {}, B: {}", "A: {asn: 65000}, B: {asn: 65010}")
    (project / "as.yaml").write_text(model, encoding="utf-8")
    (project / "compare.yaml").write_text(
        model.replace("capacity: 10", "capacity: $cap")
        + "study: {vars: {cap: [10, 20]}}\n",
        encoding="utf-8",
    )
    for width in (1280, 390):
        with workspace(
            browser, entrypoint, root / f"model-frame-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_file(page, "as.yaml")
            expect(page.locator("footer")).to_contain_text("No errors")
            if width == 390:
                model_outline(page).click()
            outline = page.locator(".model .outline")
            expect(outline.get_by_text("Questions", exact=True)).to_be_visible()
            expect(outline.get_by_text("Metrics", exact=True)).to_have_count(0)
            if width == 390:
                link(page.locator("header nav.tabs"), "Model").click()
            legend = page.locator(".network .legend")
            button(legend, "+ New AS").click()
            form = page.locator(".canvas form.popup")
            form.get_by_label("AS number").fill("65020")
            button(form, "Add").click()
            expect(form).to_be_hidden()
            expect(button(legend, "AS 65020")).to_contain_text("0")
            expect(button(legend, "Done")).to_be_focused()
            page.locator(".drawing [data-key]").filter(
                has=page.locator("title", has_text=re.compile("^A$"))
            ).click()
            expect(button(legend, "AS 65020")).to_contain_text("1")
            button(legend, "Done").click()
            expect(button(legend, "Done")).to_have_count(0)
            expect(button(legend, "Assign nodes")).to_have_count(0)
            expect(button(legend, "AS 65010")).to_be_visible()
            expect(button(legend, "AS 65000")).to_have_count(0)
            open_yaml(page)
            expect(page.locator(".cm-content")).to_contain_text("asn: 65020")
            page.once("dialog", lambda dialog: dialog.accept())
            page.get_by_role("button", name="Undo", exact=True).click()
            expect(page.locator(".cm-content")).to_contain_text("asn: 65000")
            model_file(page, "compare.yaml")
            if width == 390:
                model_outline(page).click()
            expect(outline.get_by_text("Metrics", exact=True)).to_be_visible()
    print(
        "PASS creating an AS from the legend and showing Metrics with Compare",
        flush=True,
    )


def check_model_presses(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Each press on the map is one Undo, and a table of failures keeps a refused value."""
    project = root / "model-presses"
    project.mkdir()
    (project / "press.yaml").write_text(PRESS_MODEL, encoding="utf-8")
    for width in (1280, 390):
        with workspace(
            browser, entrypoint, root / f"model-presses-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_file(page, "press.yaml")
            expect(page.locator("footer")).to_contain_text("No errors")
            picked_nodes(page)
            refused_shares(page, width)
    print("PASS one Undo for each press, and refused shares stay in sight", flush=True)


def picked_nodes(page: Page) -> None:
    legend = page.locator(".network .legend")

    def pick(place: str) -> None:
        page.locator(".drawing .mark").filter(
            has=page.locator("title", has_text=re.compile(rf"^{place}\b"))
        ).click()

    def in_as(count: int) -> None:
        expect(button(legend, "AS 64510")).to_have_text(f"AS 64510{count}")

    hint = "Click nodes or places on the map to put them in AS 64510."
    button(legend, "AS 64510").click()
    explains(button(legend, "Assign nodes"), hint, touch=False)
    button(legend, "Assign nodes").click()
    explains(button(legend, "Done"), hint, touch=False)
    held: list[Route] = []
    holding = True

    def keep(route: Route) -> None:
        if holding:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/v1/preview/drawing", keep)
    pick("Central")
    for _ in range(WAIT // 50):
        if held:
            break
        page.wait_for_timeout(50)
    assert held, "The page did not ask for a check"
    # Two more presses while NetLab checks the first one.
    pick("East")
    pick("West")
    holding = False
    while held:
        held.pop(0).continue_()
    in_as(6)
    button(legend, "Done").click()
    page.on("dialog", lambda dialog: dialog.accept())
    # The two nodes of a place are one step.
    for left in (4, 2, 1):
        button(page, "Undo").click()
        in_as(left)
    undo = page.get_by_role("button", name="Undo", exact=True, disabled=False)
    expect(undo).to_have_count(0)


def refused_shares(page: Page, width: int) -> None:
    if width == 390:
        model_outline(page).click()
    page.locator('.outline .part[data-address="failures/mix"]').click()
    side = page.locator(".model .side")
    rows, add = side.locator(".mode-name"), button(side, "+ Add a kind of failure")
    link_share = side.get_by_label("Share: 1 × links", exact=True)
    many = side.get_by_label("How many at once", exact=True)

    def opened(*rows_open: str) -> None:
        for row, state in enumerate(rows_open):
            expect(rows.nth(row)).to_have_attribute("aria-expanded", state)
        expect(rows).to_have_count(len(rows_open))

    rows.first.click()
    opened("true", "false")
    for field, before in ((link_share, "2"), (many, "1")):
        expect(field).to_have_value(before)
        for leave in (rows.nth(1), rows.first, add):
            field.fill("-1")
            field.press("Tab")
            leave.click()
            expect(field).to_be_focused()
            expect(field).to_have_value("-1")
            opened("true", "false")
        # The controls of each variant would take the place of a refused field.
        field.fill("-1")
        field.press("Tab")
        button(side, "Vary between runs").press("Enter")
        expect(page.get_by_role("dialog")).to_have_count(0)
        expect(field).to_be_focused()
        expect(field).to_have_value("-1")
        opened("true", "false")
        field.fill(before)
        field.press("Tab")
    button(side, "Vary between runs").press("Enter")
    expect(page.get_by_role("dialog")).to_be_visible()
    button(page.get_by_role("dialog"), "Cancel").click()
    # The share of a closed row is in sight as well.
    other = side.get_by_label("Share: 1 × nodes", exact=True)
    other.fill("-1")
    other.press("Tab")
    for leave in (rows.first, add, button(side, "Delete this kind")):
        leave.press("Enter")
        expect(other).to_be_focused()
        expect(other).to_have_value("-1")
        opened("true", "false")
    other.fill("3")
    other.press("Tab")
    # What is refused in a row goes away with the row.
    many.fill("-1")
    many.press("Tab")
    button(side, "Delete this kind").press("Enter")
    opened("false")
    add.press("Enter")
    opened("false", "true")


def model_words(page: Page, width: int) -> None:
    def part(address: str) -> Locator:
        return page.locator(f'.outline .part[data-address="{address}"] small')

    def show_outline() -> None:
        outline = link(page.locator("header nav.tabs"), "Outline")
        if width == 390 and outline.get_attribute("aria-current") != "page":
            outline.click()

    def show(address: str) -> None:
        show_outline()
        page.locator(f'.outline .part[data-address="{address}"]').click()

    side = page.locator(".model .side")
    expect(part("failures/duct")).to_have_text("1 × cables and places: fibre")
    expect(part("failures/long")).to_have_text(
        "1 × cables and places: fibre, by length"
    )
    expect(part("domains/net")).to_have_text("Shortest paths, no admission")
    expect(part("demands/all")).to_have_text("1,200")
    expect(part("components/Big")).to_have_text("650,000")
    expect(part("compare/design")).to_have_text("2 variants")
    expect(page.locator(".outline [data-section=compare] .head small")).to_have_text(
        "2 runs"
    )
    show("demands/all")
    source = side.locator('[data-field="demands/all/source"]')
    expect(source.locator(".found-count")).to_have_text("3 nodes")
    name, box = source.locator(".name").bounding_box(), source.locator("input")
    field = box.bounding_box()
    assert name and field
    beside = name["x"] + name["width"] <= field["x"]
    above = name["y"] + name["height"] <= field["y"]
    assert (beside, above) == ((True, False) if width > 840 else (False, True))
    show("questions/lost")
    expect(side.get_by_text("Random cases", exact=True)).to_be_visible()
    expect(side.locator('[data-field="questions/lost/scale"] input')).to_have_attribute(
        "placeholder", "1"
    )
    expect(
        side.locator('[data-field="questions/lost/demands"] .found-count')
    ).to_have_text("1 demand")
    # Names and a condition stand together, and a change of one keeps the other.
    show("failures/few")
    which, few = (
        side.get_by_label("Which of them", exact=True),
        side.get_by_label("Names", exact=True),
    )
    expect(few).to_have_value("a, c")
    assert few.bounding_box()["width"] > 100
    expect(side.locator(".found-count")).to_have_text("1 node")
    expect(side.locator(".chip")).to_have_text(["leaf", "core"])
    side.locator(".chip", has_text="core").click()
    expect(side.locator(".found-count")).to_have_text("2 nodes")
    which.select_option(label="Names")
    expect(side.locator(".chip")).to_have_count(0)
    expect(few).to_have_value("a, c")
    show_outline()
    expect(part("failures/few")).to_have_text("1 × nodes: a, c")
    if width == 390:
        show("failures/few")
    # Beside names an attribute only opens its values, and the text waits for a click.
    which.select_option(label="By role")
    expect(side.locator(".chip")).to_have_text(["leaf", "core"])
    expect(side.locator(".chip[aria-pressed=true]")).to_have_count(0)
    expect(side.locator(".note")).to_have_text("Choose a value")
    explains(
        side.locator(".note [data-tip]"), "It adds a condition to the names.", False
    )
    expect(side.locator(".found-count")).to_have_text("2 nodes")
    side.locator(".chip", has_text="core").click()
    expect(side.locator(".note")).to_have_count(0)
    expect(side.locator(".found-count")).to_have_text("1 node")
    show_outline()
    expect(part("failures/few")).to_have_text("1 × nodes: a, c; core")
    # A failure is chosen by the kind of its elements, and the text gets the condition.
    show("failures/duct")
    chips = side.get_by_role("group", name="By kind", exact=True)
    expect(side.locator(".found-count")).to_have_text("1 cable or place")
    expect(chips.get_by_role("button", pressed=True)).to_have_text("fibre1")
    # The first click after the choice of an attribute replaces its value, but only there.
    chips.get_by_role("button", name="metro").click()
    expect(side.locator(".found-count")).to_have_text("3 cables and places")
    show_outline()
    expect(part("failures/duct")).to_have_text(re.compile("metro.*fibre|fibre.*metro"))
    if width == 390:
        show("failures/duct")
    side.get_by_role("button", name="Actions", exact=True).click()
    expect(page.get_by_role("menuitem")).to_have_text(
        ["Show in YAML", "Duplicate", "Delete failure, 1 question"]
    )
    page.keyboard.press("Escape")
    side.get_by_role("button", name="Close", exact=True).click()
    if width == 390:
        link(page.locator("header nav.tabs"), "Model").click()
    page.get_by_role("button", name="Settings", exact=True).click()
    settings = page.locator(".model .settings")
    expect(settings).to_contain_text("1 × cables and places: ")
    expect(settings.locator("table th[scope=col]")).to_have_text(
        ["Cost", "Power, typical W", "Power, maximum W", "Capex (attribute)"]
    )
    expect(settings.locator("table tbody tr")).to_have_text("Big650,000900–7")
    expect(settings).not_to_contain_text(re.compile(r"[{}\[\]]|attrs\."))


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


TUNNELS_MODEL = """\
network:
  nodes: {a: {}, b: {}, c: {}}
  links:
    ab: {ends: [a, b], capacity: 10, delay: 0.01}
    bc: {ends: [b, c], capacity: 10, delay: 0.01}
rules: [{nodes: a, set: {switchover: true}}]
domains:
  net:
    nodes: '**'
    forwarding: {routing: shortest_paths}
    meshes: {gold: {demands: d, count: 2, routing: centralized_te}}
demands: {d: {source: a, destination: c, rate: 4}}
failures: {one: {links: '**', any: 1}}
questions: {lost: {type: placement, demands: d}}
"""


def check_model_short_texts(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """What a simulation changes besides its times is a row, and its reason a tooltip by mouse, touch and key."""
    project = root / "model-short-texts"
    project.mkdir()
    (project / "tunnels.yaml").write_text(TUNNELS_MODEL, encoding="utf-8")

    for width in WIDTHS:
        phone = width == 390
        with workspace(
            browser,
            entrypoint,
            root / f"model-short-texts-{width}",
            project,
            touch=phone,
            address="/#/model",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_file(page, "tunnels.yaml")
            expect(page.locator("footer")).to_contain_text("No errors")
            tooltip = page.get_by_role("tooltip")

            page.goto(page.url.split("#")[0] + "#/model?view=settings")
            failures = page.locator(".settings dt").filter(has_text="Failures")
            unset = failures.locator("xpath=following-sibling::dd[1]//span")
            expect(unset).to_have_text("Not set")
            explains(unset, "Default the healthy case only", phone)
            page.goto(page.url.split("#")[0] + "#/model?left=outline")
            page.locator("[data-section=recipe] .plus").press("Enter")
            step = page.get_by_role("menuitem", name="Sites", exact=True)
            step.focus()
            sites = "Places PoPs in every metro and a data centre in the chosen ones."
            expect(page.get_by_role("tooltip")).to_have_text(sites)
            if not phone:
                step.press("ArrowDown")
                explains(step, sites, touch=False)
            page.keyboard.press("Escape")
            expect(page.get_by_role("menu")).to_have_count(0)
            expect(page.get_by_role("tooltip")).to_have_count(0)
            page.locator("[data-section=questions] .plus").click()
            page.get_by_role("menuitem", name="Lost traffic over time").click()
            card, rows = page.locator(".times-card"), page.locator(".change-row")
            switchover = page.locator("[data-change=switchover]")
            admission = page.locator("[data-change=admission]")
            expect(switchover).to_have_text(
                [re.compile("a.*on → off$"), re.compile("b, c.*not set → off$")]
            )
            expect(admission).to_have_text(
                re.compile("^Admission.*net, net / gold.*not set → none$")
            )
            expect(rows.filter(has_text="Rate resolution")).to_contain_text(
                "not set → 0.0009765625"
            )
            expect(page.locator("[data-change=questions]")).to_have_text(
                re.compile("^Question.*added$")
            )
            heads = "Tunnel heads do not switch over by themselves in a simulation."
            explains(switchover.first.locator("[data-tip]"), heads, phone)
            explains(
                admission.locator("[data-tip]"),
                "Traffic that does not fit is dropped at the full link, "
                "so answers without time can change too.",
                phone,
            )
            # A name inside a label explains itself to a finger and does not lead to the field.
            example = card.locator(".time-row small [data-tip]").last
            entered = (
                "An example for what the model does not state, so enter your own value."
            )
            explains(example, entered, phone)
            admission.locator("[data-tip]").focus()
            page.keyboard.press("Shift+Tab")
            expect(tooltip).to_have_text(heads)
            fits(page)
            detection = card.get_by_label("Failure detection")
            detection.fill("x")
            expect(rows).to_have_count(0)
            detection.fill("2")
            expect(switchover).to_have_count(2)
            button(card, "Use").click()
            expect(page.locator("footer")).to_contain_text("No errors")
            expect(page.locator("[data-section=questions]")).to_contain_text(
                "Lost traffic over time"
            )
            # The form of the question has the same name for its type.
            page.locator('[data-address="questions/time-one"]').click()
            form = page.locator(".model .side")
            expect(form).to_contain_text("Lost traffic over time")
            expect(form).not_to_contain_text("during convergence")
    print("PASS changes beside the times are rows that explain themselves", flush=True)


TOOLTIP_PLACES = """\
units: {rate: Gb/s, length: km}
physical:
  Boston: {attrs.lat: 42.36, attrs.lon: -71.06}
  Chicago: {attrs.lat: 41.88, attrs.lon: -87.63}
network:
  nodes:
    b1: {location: Boston, asn: 65010}
    c1: {location: Chicago, asn: 65020}
  links: {bc: {ends: [b1, c1], capacity: 10}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {d: {source: b1, destination: c1, rate: 4}}
failures: {few: {nodes: '*', any: 1}}
questions: {lost: {type: placement, demands: d, failures: few}}
"""

TOOLTIP_STEPS = """\
recipe:
  - add: {file: part.yaml}
"""

TOOLTIP_PART = """\
units: {rate: Gb/s, time: s}
network: {nodes: {a: {}, b: {}}, links: {ab: {ends: [a, b], capacity: 10, delay: 0.01}}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}, spf_delay: 7}}
demands: {d: {source: a, destination: b, rate: 4}}
failures: {one: {links: '**', any: 1}}
"""

TOOLTIP_OPTICS = """\
units: {rate: Gb/s, length: km}
physical:
  A: {attrs: {kind: metro, lat: 40, lon: -100}}
  B: {attrs: {kind: metro, lat: 41, lon: -95}}
  ab: {ends: [A, B], length: 430, attrs.kind: segment}
  corridor-ab: {segments: [ab], attrs.kind: corridor}
recipe:
  - sites: {pops: 1, dc_at: []}
  - site_links: {intra_metro: 800, dc_to_pop: 800, inter_metro_corridor: 800}
  - wiring: {pop: $pop}
  - equipment: {}
study:
  vars: {pop: [single_router, clos_l16_s4]}
"""

TOOLTIP_VARIANTS = """\
network: {nodes: {a: {}, b: {}}, links: {ab: {ends: [a, b], capacity: $rate}}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {d: {source: a, destination: b, rate: 4}}
questions: {lost: {type: placement, demands: d}}
study: {vars: {rate: [10, 20]}}
"""


def check_model_tooltips(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """The tooltips hold what the sentences on the page said before."""
    project = root / "model-tooltips"
    project.mkdir()
    for name, text in (
        ("places", TOOLTIP_PLACES),
        ("steps", TOOLTIP_STEPS),
        ("part", TOOLTIP_PART),
        ("optics", TOOLTIP_OPTICS),
        ("variants", TOOLTIP_VARIANTS),
        (
            "copies",
            COPIES_MODEL + "failures: {some: {nodes: '**/edge', any: 1}}\n"
            "demands: {d: {source: south/edge, destination: north/edge, rate: 1}}\n",
        ),
    ):
        (project / f"{name}.yaml").write_text(text, encoding="utf-8")
    alone = root / "model-tooltips-alone"
    alone.mkdir()
    (alone / "places.yaml").write_text(TOOLTIP_PLACES, encoding="utf-8")
    draw = "Find a city or click the map, and drag between two places to connect them."
    libraries = "Libraries and results…"
    for width in WIDTHS:
        phone = width == 390
        with workspace(
            browser,
            entrypoint,
            root / f"model-tooltips-{width}",
            project,
            touch=phone,
            address="/#/model?file=places.yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            status, side = page.locator("footer.status"), page.locator(".model .side")
            sheet, card = page.locator("dialog"), page.locator(".map-card")

            def show(address: str, page: Page = page) -> None:
                page.evaluate("to => { location.hash = to; }", f"#/model?{address}")

            expect(status).to_contain_text("No errors")
            # A touch presses a button at once, so only the mouse and the keyboard open its tooltip.
            if not phone:
                explains(button(page, "Map"), draw, touch=False)

            show("file=places.yaml&select=physical:Boston")
            button(side, "Copy").click()
            explains(
                card.get_by_role("heading", name="Copy Boston"),
                "Links to other places are not copied.",
                phone,
            )
            explains(
                card.get_by_text("b1 → Boston/b1", exact=True),
                "Each node gets the name of its copy in front.",
                phone,
            )
            explains(
                card.get_by_text("Check line 12", exact=True),
                "A name with * may select other nodes after the copy.",
                phone,
            )
            button(card, "Cancel").click()

            page.locator("[data-action=options]").first.click()
            explains(
                sheet.get_by_text("Keep in the results", exact=True),
                re.compile("^For large networks and long runs, .* the record larger"),
                phone,
            )
            button(sheet, "Cancel").click()

            page.locator("button[data-action=file]").click()
            page.get_by_role("menuitem", name=libraries).click()
            for name, said in (
                (
                    "Libraries",
                    "Files with blueprints and equipment that this model uses.",
                ),
                ("Results", "Files with forwarding tables that this model uses."),
            ):
                explains(sheet.locator("legend").get_by_text(name), said, phone)
            button(sheet, "Cancel").click()

            # The saved file has two designs, and the draft adds a third.
            show("file=variants.yaml&left=yaml")
            expect(status).to_contain_text("No errors")
            editor = page.get_by_role("textbox", name="Model", exact=True)
            replace_source(editor, TOOLTIP_VARIANTS.replace("[10, 20]", "[10, 20, 30]"))
            expect(status).to_contain_text("Not saved")
            expect(status).to_contain_text("No errors")
            checks: list[Route] = []

            def later(route: Route, held=checks) -> None:
                held.append(route)

            end = give_to(page, "**/api/v1/preview/row", later)
            show("file=variants.yaml&row=2")
            expect(status).to_contain_text("Checked 1 of 3 runs")
            changed = button(status, "Changes")
            if not phone:
                explains(changed, "What differs from the saved file.", touch=False)
            # Each answer draws the status line again. The tooltip stays with the mouse.
            for said in ("Checked 2 of 3 runs", "No errors"):
                for _ in range(WAIT // 50):
                    if checks:
                        break
                    page.wait_for_timeout(50)
                assert checks, "The page did not ask for the other variant"
                checks.pop().continue_()
                expect(status).to_contain_text(said)
                if not phone:
                    assert page.get_by_role("tooltip").count() == 1, said
            end()
            press_in_status(status, "Changes")
            explains(
                sheet.get_by_text("Not in the saved file"),
                "The saved file does not have this variant.",
                phone,
            )
            button(sheet, "Close").last.click()
            show("file=copies.yaml")
            button(sheet, "Discard them").click()
            drawn = page.locator(".drawing [data-key]")
            drawn.filter(has=page.locator("title", has_text="south")).dblclick()
            drawn.filter(has=page.locator("title", has_text="edge")).last.press("Enter")
            button(side, re.compile("^Delete ")).click()
            explains(
                card.get_by_text("Also changed", exact=True),
                "These lines name what you are deleting.",
                phone,
            )
            card.get_by_label("Only south").check()
            explains(
                card.get_by_text("Made separate", exact=True),
                "Later changes to the other copies will not reach south.",
                phone,
            )
            button(card, "Cancel").click()

            def cut(route: Route) -> None:
                reply = route.fetch()
                answer = reply.json()
                answer["omitted"] = {**answer["omitted"], "physical": 5, "nodes": 7}
                route.fulfill(response=reply, json=answer)

            page.route("**/api/v1/preview/drawing", cut, times=1)
            show("file=places.yaml&select=record:list/places")
            explains(
                side.get_by_text("5 cables and places not listed", exact=True),
                "The model is too large to list all of its objects.",
                phone,
            )

            show("file=steps.yaml&left=outline")
            expect(status).to_contain_text("No errors")
            page.locator("[data-section=questions] .plus").click()
            page.get_by_role("menuitem", name="Lost traffic over time").click()
            explains(
                card.get_by_text("From the recipe (part.yaml)", exact=True),
                "Change it in the recipe (part.yaml).",
                phone,
            )
            button(card, "Cancel").click()

            held: list[Route] = []

            def hold(route: Route, _request: Request, held=held) -> None:
                held.append(route)

            page.route("**/api/v1/preview/row", hold, times=1)
            show("file=optics.yaml&select=record:recipe/3")
            note = side.locator("small.note")
            expect(note).to_contain_text("1 of 2 variants")
            explains(
                note.get_by_text("1 of 2 variants"),
                "The optics of the other variants are added when NetLab has checked them.",
                phone,
            )
            explains(
                note.get_by_text("None in single_router"),
                "This variant has no optics inside a PoP.",
                phone,
            )
            assert held, "The page did not ask for the other variant"
            held.pop().continue_()
            expect(note).to_have_text("None in single_router")
            show("file=optics.yaml&row=1&select=record:recipe/3")
            expect(note).to_have_text("Shown for clos_l16_s4")
            expect(status).not_to_contain_text("Check")
            explains(
                note.get_by_text("Shown for clos_l16_s4"),
                "The links inside the PoPs of this variant have these optics.",
                phone,
            )

        with workspace(
            browser,
            entrypoint,
            root / f"model-tooltips-alone-{width}",
            alone,
            touch=phone,
            address="/#/model?file=places.yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            expect(page.locator("footer.status")).to_contain_text("No errors")
            page.locator("button[data-action=file]").click()
            page.get_by_role("menuitem", name=libraries).click()
            explains(
                page.locator("dialog").get_by_text("No other models"),
                "Libraries and results are other models in the folder of this one.",
                phone,
            )
    print("PASS tooltips of Model hold what its sentences said", flush=True)


def check_simulate_rows(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Every setting that is saved with the times has a row, also one that the draft had changed before."""
    lost = "lost: {type: placement, demands: d}"
    model = TUNNELS_MODEL.replace(lost, lost.replace("d}", "d, failures: one}"))
    unset = model.replace("rules: [{nodes: a, set: {switchover: true}}]\n", "")
    assert lost not in model and "rules" not in unset
    bare = re.sub(r"domains:\n(  .*\n)+", "", unset)
    bare = re.sub(r"questions: .*\n", "", bare)
    question = "{type: loss_over_time, demands: d, failures: one, horizon: 60}"
    shared = unset.replace(
        "questions: {", f"questions: {{time-a: {question}, time-b: {question}, "
    )
    # Another file has the network and the switchover of one node, and in `whole` also the domain.
    whole_part = "units: {time: s}\n" + re.sub(r"questions: .*\n", "", model)
    domain = re.search(r"domains:\n(  .*\n)+", model)
    assert domain is not None
    part = whole_part.replace(domain[0], "")
    asked = "questions: {lost: {type: placement, demands: d, failures: one}}\n"
    whole = f"recipe:\n  - add: {{file: whole-part.yaml}}\n  - add:\n      {asked}"
    main = f"recipe:\n  - add: {{file: part.yaml}}\n  - add:\n      {asked}"
    main += (
        domain[0].replace("domains:", "      domains:").replace("\n  ", "\n        ")
    )
    # Five places get the same setting.
    gold = "gold: {demands: d, count: 2, routing: centralized_te}"
    names = ("gold", "silver", "bronze", "iron")
    meshes = unset.replace(gold, ", ".join(gold.replace("gold", one) for one in names))
    heads, admission = "[data-change=switchover]", "[data-change=admission]"

    def add_times(page: Page) -> None:
        page.goto(page.url.split("#")[0] + "#/model?left=outline")
        page.locator("[data-section=questions] .plus").click()
        page.get_by_role("menuitem", name="Lost traffic over time").click()

    for width in WIDTHS:
        project = root / f"simulate-rows-{width}"
        project.mkdir()
        for name, text in (
            ("draft", model),
            ("unset", unset),
            ("bare", bare),
            ("shared", shared),
            ("part", part),
            ("main", main),
            ("whole-part", whole_part),
            ("whole", whole),
            ("meshes", meshes),
        ):
            (project / f"{name}.yaml").write_text(text, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"simulate-rows-ui-{width}",
            project,
            touch=width == 390,
            allow_refusal=lambda path, status, body: error_code(body) == "cancelled",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            footer, card = page.locator("footer"), page.locator(".times-card")
            simulate = button(
                page.get_by_role(
                    "group", name="Lost traffic during convergence", exact=True
                ),
                "Simulate",
            )
            dialog = page.get_by_role("dialog")
            save = button(dialog, "Save and simulate")

            # A model without a domain gets its first one.
            model_file(page, "bare.yaml")
            expect(footer).to_contain_text("No errors")
            add_times(page)
            expect(card.locator(admission)).to_contain_text("not set → none")
            expect(card.locator("[data-change=routing]")).to_contain_text(
                "not set → shortest_paths"
            )
            button(card, "Cancel").click()

            # The field names every question that gets its simulated time.
            model_file(page, "shared.yaml")
            expect(footer).to_contain_text("No errors")
            page.goto(page.url.split("#")[0] + "#/model?select=record:questions/time-b")
            button(page.locator(".model .side"), "Times…").click()
            horizon = card.locator(".time-row").filter(has_text="Simulated time")
            expect(horizon).to_contain_text("From the model · time-a, time-b")
            explains(
                horizon.locator("small [data-tip]"),
                "These questions get this time: time-a, time-b",
                width == 390,
            )
            horizon.locator("input").fill("90")
            expect(horizon).to_contain_text("60 in the model · time-a, time-b")
            expect(card.locator(".yaml-changes")).to_contain_text("horizon: 90")
            expect(card.locator("h3").last).to_have_text("Changes to the draft")
            button(card, "Cancel").click()

            # More than three changes of a setting open, and each place has its values.
            model_file(page, "meshes.yaml")
            expect(footer).to_contain_text("No errors")
            add_times(page)
            row = card.locator(admission)
            expect(row.locator("summary")).to_have_text(
                re.compile("Admission.*5 changes")
            )
            expect(row.locator(".change-row")).to_have_count(0)
            row.locator("summary").click()
            places = ["net", *(f"net / {name}" for name in names)]
            each = [re.compile(f"^{re.escape(one)}not set → none$") for one in places]
            expect(row.locator(".change-row")).to_have_text(each)
            fits(page)
            if width == 1280:
                explains(
                    row.locator("summary"),
                    re.compile("^Traffic that does not fit is dropped"),
                    touch=False,
                )
            explains(
                row.locator(".change-row [data-tip]").last,
                re.compile("^Traffic that does not fit is dropped"),
                width == 390,
            )
            # It stays open when another value draws the list again.
            card.get_by_label("Failure detection").fill("2")
            expect(row.locator(".change-row")).to_have_text(each)
            button(card, "Cancel").click()

            # What the file of another node says is not told of these.
            model_file(page, "main.yaml")
            expect(footer).to_contain_text("No errors")
            add_times(page)
            expect(card.locator(heads)).to_have_text(
                re.compile("^Tunnel head switchover.*b, c.*not set → off$")
            )
            button(card, "Cancel").click()

            # Nothing is written that the other file states, and the routing in the rule is explained.
            model_file(page, "whole.yaml")
            expect(footer).to_contain_text("No errors")
            add_times(page)
            changed = card.locator(".yaml-changes")
            expect(changed).to_contain_text("resolution: 0.0009765625")
            expect(changed).not_to_contain_text("time: s")
            explains(
                card.locator(admission).first.locator("[data-tip]").first,
                re.compile(
                    "NetLab asks for the routing beside it, which stays as it is"
                ),
                width == 390,
            )
            button(card, "Cancel").click()

            # No node states the switchover.
            run_model(page, "unset.yaml")
            expect(simulate).to_be_enabled(timeout=JOB_WAIT)
            simulate.click()
            expect(dialog.locator(heads)).to_contain_text("not set → off")
            expect(dialog.locator(admission)).to_contain_text("not set → none")
            expect(dialog.locator("h3").last).to_have_text("Changes to the saved file")
            fits(page)
            # The first Escape closes an open tooltip, and the panel stays. Without one it closes the panel.
            tooltip = page.get_by_role("tooltip")
            page.mouse.move(0, 0)
            dialog.locator(heads).locator("[data-tip]").first.focus()
            page.keyboard.press("Shift+Tab")
            page.keyboard.press("Tab")
            expect(tooltip).to_be_visible()
            page.keyboard.press("Escape")
            expect(tooltip).to_have_count(0)
            expect(dialog).to_be_visible()
            page.keyboard.press("Escape")
            expect(dialog).to_have_count(0)
            simulate.click()
            expect(dialog).to_be_visible()
            expect(dialog.locator("input").first).to_be_focused()
            page.mouse.move(0, 0)
            expect(tooltip).to_have_count(0)
            page.keyboard.press("Escape")
            expect(dialog).to_have_count(0)
            add_times(page)
            expect(card.locator(heads)).to_contain_text("not set → off")
            button(card, "Cancel").click()

            # Times changes the draft, and Simulate is what saves it.
            file = project / "draft.yaml"
            run_model(page, file.name)
            expect(simulate).to_be_enabled(timeout=JOB_WAIT)
            results = page.url.split("#")[1]
            add_times(page)
            button(card, "Use").click()
            expect(footer).to_contain_text("Not saved")
            expect(footer).to_contain_text("No errors")
            # Results stays as it was while its run is read again, and Simulate works there.
            late = keep_answer(page, "**/api/v1/screens/record")
            page.evaluate("to => { location.hash = to; }", results)
            wait_until(page, late.__len__)
            simulate.click()
            expect(dialog.locator(heads)).to_have_text(
                [re.compile("a.*on → off$"), re.compile("b, c.*→ off$")]
            )
            for route, reply in late:
                route.fulfill(response=reply)
            # The end of the check draws the rows again, so a tooltip is opened after it.
            expect(save).to_be_enabled(timeout=JOB_WAIT)
            expect(dialog.locator(admission)).to_contain_text("→ none")
            expect(dialog.locator("[data-change=detection_time]")).to_contain_text("1")
            explains(
                dialog.locator(heads).first.locator("[data-tip]").first,
                "Tunnel heads do not switch over by themselves in a simulation.",
                width == 390,
            )
            explains(
                dialog.locator(heads).last.locator("[data-tip]").first,
                re.compile("Another rule or file can state the value before"),
                width == 390,
            )
            spf = dialog.locator("[data-change=spf_delay]")
            explains(
                spf.locator("[data-tip]").first,
                "The draft has this change, and it is not saved yet.",
                width == 390,
            )
            times = dialog.get_by_role("group", name="Times of the simulation")
            expect(times.get_by_text("From the draft")).to_have_count(6)
            explains(
                times.get_by_text("From the draft").first,
                "The draft has changes that are not saved.",
                width == 390,
            )
            expect(times).not_to_contain_text("From the model")
            assert file.read_text(encoding="utf-8") == model
            expect(save).to_be_enabled(timeout=JOB_WAIT)
            expect(dialog.locator("[data-change=questions]")).to_contain_text("added")
            with page.expect_response("**/api/v1/save") as saved:
                save.click()
            assert saved.value.ok
            assert "switchover: true" not in file.read_text(encoding="utf-8")
    print("PASS every setting that Simulate saves has a row", flush=True)


def check_show_whole_network(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "bad-recipe"
    project.mkdir()
    model = project / "steps.yaml"
    model.write_text(
        ACTIONS_STEPS.replace(
            "destination: a, rate: 2", "destination: missing, rate: 2"
        ),
        encoding="utf-8",
    )

    def bad_later_step(path: str, status: int, body: str) -> bool:
        return (
            path == "/api/v1/preview/row"
            and status == 400
            and "demand 'beta' destination: 'missing' names no record" in body
        )

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"bad-recipe-{width}",
            project,
            address="/#/model?file=steps.yaml&left=none&select=record:recipe/0",
            allow_refusal=bad_later_step,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            step = page.locator(".map-step")
            expect(step).to_contain_text("After: Other parts of the model")
            whole = button(step, "Show the whole network")
            expect(whole).to_be_disabled()
            reason = re.compile(r"Step 2.*demand 'beta' destination: 'missing'")
            if width == 390:
                # A touch opens no tooltip of a button, so the press says the reason.
                whole.tap(force=True)
                expect(page.locator(".notice")).to_contain_text(reason)
                button(page.locator(".notice"), "Close").click()
            else:
                explains(whole, reason, touch=False)
            expect(page).to_have_url(re.compile(r"select=record:recipe/0$"))
            open_yaml(page)
            editor = page.get_by_role("textbox", name="Model", exact=True)
            replace_source(editor, ACTIONS_STEPS)
            if width == 390:
                link(page.locator("header"), "Model").click()
            expect(whole).to_be_enabled()
            whole.click()
            expect(step).to_be_hidden()
            expect(page.locator("footer.status")).to_contain_text("No errors")
            print(
                f"PASS whole network returns after fixing step 2 at {width} px",
                flush=True,
            )


def model_history(page: Page, file: Path) -> None:
    """Undo first takes back what is not finished, so that no other record gets it."""
    address = "#/model?file=steps.yaml&left=none&select=record:recipe/1"
    page.evaluate("address => { location.hash = address; }", address)
    step = page.locator(".drawing-host .map-step")
    expect(step).to_contain_text("After: Other parts of the model")
    step.get_by_role("button", name="Show the whole network").click()
    expect(step).to_be_hidden()
    assert "recipe/1" not in page.url
    page.evaluate("address => { location.hash = address; }", address)
    value = page.locator(".side textarea")
    marked = page.locator(".side .entry")
    undo = page.locator("[data-action=undo]")
    status = page.locator("footer.status")
    expect(value).to_have_value(re.compile("beta"))
    unfinished = value.input_value().replace("beta", "gamma") + " {"
    value.fill(unfinished)
    value.press("Tab")
    expect(marked).to_have_count(1)
    page.get_by_role("button", name="Actions", exact=True).click()
    page.get_by_role("menuitem", name="Earlier", exact=True).click()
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
    expect(page.get_by_text("Not taken: ")).to_be_visible()
    expect(marked).to_have_count(0)


def check_deletion_notice(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "deletion-notice"
    project.mkdir()
    original = """\
units: {rate: Gb/s}
physical:
  West: {attrs.lat: 40, attrs.lon: -75}
  East: {attrs.lat: 41, attrs.lon: -74}
network:
  nodes: {A: {location: West}, B: {location: East}, C: {location: East}}
  links: {ab: {ends: [A, B], capacity: 100}, bc: {ends: [B, C], capacity: 100}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands:
  one: {source: A, destination: C, rate: 1}
  many: {source: [A, B], destination: C, rate: 4, mode: combine}
failures:
  mix:
    modes:
      - {weight: 1, failures: [{nodes: A}]}
      - {weight: 2, failures: [{links: bc}]}
  pair: {nodes: [A, B], any: 1}
questions:
  delivery: {type: placement, demands: many}
rules:
  - {nodes: [A, B], set: {attrs.core: true}}
"""
    (project / "model.yaml").write_text(original)
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"deletion-notice-{width}",
            project,
            address="/#/model?file=model.yaml&left=none&select=physical:West",
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            card = page.locator(".model .side")
            notice = page.locator(".notice")
            expect(page.locator("[data-action=run]")).to_be_enabled()
            button(card, "Delete place, 1 node, 1 link, 1 demand").click()
            expect(notice).to_contain_text(
                "West deleted · Also changed: many, mix, pair and 1 more"
            )
            expect(notice.get_by_role("link")).to_have_count(3)
            # The end of the check draws the page again.
            expect(page.locator("footer.status")).not_to_contain_text("Checking")
            explains(notice.get_by_text("and 1 more"), "Rule 1", width == 390)
            link(notice, "many").click()
            expect(page.locator(".cm-activeLine")).to_contain_text("many: {source: [B]")
            link(notice, "mix").click()
            expect(page.locator(".cm-activeLine")).to_have_text("  mix:")
            link(page, "Results").click()
            expect(page.locator(".page.results")).to_be_visible()
            expect(notice).to_be_hidden()
            link(page, "Model").click()
            expect(button(page, "Undo")).to_be_enabled()
            button(page, "Undo").click()
            expect(button(page, "Redo")).to_be_enabled()
            expect(page.locator("footer.status")).to_contain_text("Saved")
            expect(notice).to_be_hidden()
            print(
                f"PASS deletion consequences, YAML links and Undo after Results at {width} px",
                flush=True,
            )


def check_recipe_card(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "recipe-card"
    project.mkdir()
    model = """\
units: {rate: Gb/s}
components: {Basic: {capex: 10}}
physical: {West: {attrs.lat: 40, attrs.lon: -75}, East: {attrs.lat: 41, attrs.lon: -74}}
network:
  nodes: {A: {location: West}, B: {location: East}}
  links: {ab: {ends: [A, B], capacity: 100}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
recipe:
  - ports: {ports_per_card: {}}
  - equipment: {}
  - add: {demands: {flow: {source: A, destination: B, rate: $rate}}, questions: {delivery: {type: placement, demands: flow}}}
study:
  vars: {design: {Small: {rate: 10}, Large: {rate: 20}}}
  baseline: {design: Small}
  shared_through: equipment
  placement: delivery
  metrics: [delivered]
"""

    def edit(page: Page, action: str, shared: str) -> str:
        button(page.locator(".model .side"), "Actions").click()
        with page.expect_request("**/api/v1/preview/drawing") as asked:
            page.get_by_role("menuitem", name=action, exact=True).click()
        sent = asked.value.post_data_json["text"]
        assert f"shared_through: {shared}\n" in sent
        expect(page.locator("[data-action=run]")).to_be_enabled()
        return sent

    for width in WIDTHS:
        (project / "model.yaml").write_text(model, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"recipe-card-{width}",
            project,
            address="/#/model?file=model.yaml&left=none&select=record:recipe/1",
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            card = page.locator(".model .side")
            chip = page.locator(".model .map-step")
            notice = page.locator(".notice")
            run = page.locator("[data-action=run]")
            expect(chip).to_contain_text("After: Platforms and optics")
            expect(run).to_be_enabled()

            edit(page, "Earlier", "equipment")
            edit(page, "Later", "equipment")
            sent = edit(page, "Delete", "ports")
            assert "equipment:" not in sent
            expect(card).to_be_hidden()
            expect(chip).to_contain_text("After: Other parts of the model")
            expect(notice).to_contain_text("Platforms and optics deleted")
            button(notice, "Undo deletion").click()
            expect(notice).to_be_hidden()
            expect(chip).to_contain_text("After: Platforms and optics")
            expect(run).to_be_enabled()
            print(f"PASS recipe boundary and card Undo at {width} px", flush=True)

        file = project / "model.yaml"
        without_metrics = (
            model.replace(
                "vars: {design: {Small: {rate: 10}, Large: {rate: 20}}}",
                "vars: {rate: [10, 20]}",
            )
            .replace("baseline: {design: Small}", "baseline: {rate: 10}")
            .replace(
                "shared_through: equipment",
                "shared_through: {step: ports} # chosen by hand",
            )
            .replace("  metrics: [delivered]\n", "")
        )
        file.write_text(without_metrics, encoding="utf-8")
        after_deletion = without_metrics.replace("  - equipment: {}\n", "")

        def checked_last_variant(
            response: Response, expected: str = after_deletion
        ) -> bool:
            if urlsplit(response.url).path != "/api/v1/preview/row":
                return False
            asked = response.request.post_data_json
            return asked["row"] == 1 and asked["text"] == expected

        with workspace(
            browser,
            entrypoint,
            root / f"recipe-card-without-metrics-{width}",
            project,
            address="/#/model?file=model.yaml&left=none&select=record:recipe/1",
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            chip = page.locator(".model .map-step")
            expect(chip).to_contain_text("After: Platforms and optics")
            expect(page.locator("[data-action=run]")).to_be_enabled()
            button(page.locator(".model .side"), "Actions").click()
            # This scenario checks the saved boundary. A separate scenario saves
            # during a check and verifies that the page retries with the new revision.
            with page.expect_response(checked_last_variant) as checked:
                page.get_by_role("menuitem", name="Delete", exact=True).click()
            assert checked.value.ok
            expect(chip).to_contain_text("After: Other parts of the model")
            with page.expect_response("**/api/v1/save") as saved:
                button(page, "Save").click()
            assert saved.value.ok
            assert file.read_text(encoding="utf-8") == after_deletion
            print(
                f"PASS authored recipe boundary without metrics at {width} px",
                flush=True,
            )


def check_model_outline_draft(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    original = """\
units: {rate: Gb/s}
network:
  nodes: {A: {}, B: {}, C: {}}
  links: {ab: {ends: [A, B], capacity: 7}, bc: {ends: [B, C], capacity: 10}}
domains: {net: {nodes: '**', forwarding: {routing: shortest_paths}}}
demands: {gold: {source: A, destination: C, rate: 6}}
"""
    invalid = original.replace("destination: C, rate: 6", "destination: Zed, rate: 9")
    repaired = invalid.replace("destination: Zed", "destination: C").replace(
        "capacity: 10", "capacity: 12"
    )
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    for width in WIDTHS:
        project = root / f"model-outline-draft-{width}"
        project.mkdir()
        (project / "model.yaml").write_text(original, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"model-outline-draft-home-{width}",
            project,
            address="/#/model?file=model.yaml&left=outline",
            touch=width == 390,
            allow_refusal=lambda path, status, body: path == "/api/v1/preview/drawing"
            and status == 400
            and "Zed" in body,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            outline = page.locator(".model .outline")
            links = outline.locator('[data-address="list/links"]')
            gold = outline.locator('[data-address="demands/gold"]')
            network = outline.locator('[data-section="network"] .head')
            side = page.locator(".model .side")
            toolbar = page.locator(".model .left-tools")
            editor = page.locator(".cm-content")
            expect(links.locator("small")).to_have_text("2")
            expect(gold.locator("small")).to_have_text("6")

            page.route("**/api/v1/preview/drawing", hold, times=1)
            button(toolbar, "YAML").click()
            replace_source(editor, invalid)
            button(toolbar, "Outline").click()
            expect(gold.locator("small")).to_have_text("9")
            expect(links.locator("small")).to_have_count(0)
            expect(network).to_contain_text("Checking this draft")
            links.click()
            expect(side).to_contain_text("Checking this draft")
            expect(side.locator(".menu-list")).to_have_count(0)
            for _ in range(WAIT // 50):
                if held:
                    break
                page.wait_for_timeout(50)
            assert held, "The draft did not ask for a drawing"
            held.pop(0).continue_()
            expect(page.locator("footer.status")).to_contain_text("Previous drawing")
            expect(links.locator("small")).to_have_count(0)
            expect(side).to_contain_text("Unavailable for this draft")
            expect(side.locator(".menu-list")).to_have_count(0)
            expect(gold.locator("small")).to_have_text("9")

            button(page, "Undo").click()
            expect(side.locator(".menu-list")).to_contain_text("10 Gb/s")
            side.locator(".close").click()
            expect(outline).to_be_visible()
            expect(links.locator("small")).to_have_text("2")

            button(toolbar, "YAML").click()
            replace_source(editor, repaired)
            button(toolbar, "Outline").click()
            links.click()
            expect(side.locator(".menu-list")).to_contain_text("12 Gb/s")
            expect(side.locator(".menu-list")).not_to_contain_text("10 Gb/s")
            print(
                f"PASS Model outline uses the checked draft at {width} px", flush=True
            )


def model_actions(page: Page, project: Path, *, new_draft: bool = False) -> None:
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

    def ready_to_run() -> None:
        expect(status).not_to_contain_text("Checking")
        expect(actions["run"]).to_be_enabled()

    def cancel_run() -> None:
        """Press Run twice while the check is held, then release its answer."""
        wait_held()
        before = len(sent)
        expect(status.locator(".model-status-state")).to_have_text(
            re.compile(r"^Checking, \d+ s$"), use_inner_text=True
        )
        expect(actions["run"]).to_be_enabled()
        label = actions["run"].inner_text()
        actions["run"].click()
        expect(actions["run"]).to_have_text("Run after check")
        actions["run"].click()
        expect(actions["run"]).to_have_text(label)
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

    if new_draft:
        # The first save gives the unchanged draft a name and a new check.
        editor = page.locator(".cm-content")
        hold(drawing)
        unnamed = IMMEDIATE_MODEL.split("study:", 1)[0].replace("$cap", "100")
        replace_source(editor, unnamed)
        wait_held()
        before = len(sent)
        actions["run"].click()
        actions["save"].click()
        dialog = page.get_by_role("dialog", name="Save the model")
        expect(dialog).to_be_visible()
        release()
        expect(status).not_to_contain_text("Checking")
        expect(actions["run"]).to_have_text("Run after check")
        assert len(sent) == before
        dialog.get_by_role("textbox", name="File name").fill("first")
        hold(drawing)
        with page.expect_response("**/api/v1/save") as saved:
            button(dialog, "Save").click()
        expect(dialog).to_be_hidden()
        wait_held()
        assert held[0].request.post_data_json["text"] == unnamed
        assert sent[before:] == ["save"], sent[before:]
        with page.expect_request("**/api/v1/jobs") as started:
            release()
        assert (project / "first.yaml").read_text(encoding="utf-8") == unnamed
        assert (
            started.value.post_data_json["model"]["revision"]
            == saved.value.json()["revision"]
        )
        assert sent[before:] == ["save", "jobs"], sent[before:]
        return

    expect(status).to_contain_text("3 nodes", timeout=JOB_WAIT)
    hold(drawing)
    editor = page.locator(".cm-content")
    editor.click()
    page.keyboard.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# one\n")
    cancel_run()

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
    actions["run"].click()
    expect(actions["run"]).to_have_text("Run after check")
    editor.click()
    page.keyboard.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# [\n")
    expect(actions["run"]).to_have_text("Run")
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
    ready_to_run()
    # The held check named the version of the file before the save, and the page asks
    # again without showing that refusal.
    assert page.evaluate("() => window.errorsShown") == []
    assert sent[before:] == ["save", "save"], sent[before:]

    # An open discard question cancels Run before the answer to the check arrives.
    hold(drawing)
    editor.click()
    page.keyboard.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# three\n")
    wait_held()
    actions["run"].click()
    expect(actions["run"]).to_have_text("Run after check")
    expect(actions["save"]).to_be_enabled()
    page.evaluate("() => { location.hash = '#/model?file=other.yaml&left=yaml'; }")
    discard = page.get_by_role("button", name="Discard them", exact=True)
    expect(discard).to_be_visible()
    release()
    expect(status).not_to_contain_text("Checking")
    expect(actions["run"]).to_have_text("Run")
    assert sent[before:] == ["save", "save"], sent[before:]
    hold("/api/v1/source")
    discard.click()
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
    ready_to_run()
    rate.fill("4")
    expect(actions["run"]).to_be_disabled()
    hold(drawing)
    rate.press("Tab")
    cancel_run()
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
    ready_to_run()
    rate.fill("4")
    rate.press("Tab")
    ready_to_run()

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
        ready_to_run()
    assert file.read_text(encoding="utf-8") == written

    hold(drawing)
    changed = ACTIONS_LIBRARY.replace("count: 2", "count: 1")
    (project / "lib.yaml").write_text(changed, encoding="utf-8")
    page.evaluate("() => window.dispatchEvent(new Event('focus'))")
    wait_held()
    expect(status).not_to_contain_text("3 nodes")
    cancel_run()
    expect(status).to_contain_text("2 nodes")
    expect(status).not_to_contain_text("Total traffic 7 → 4 Gb/s")

    # The library changes and the page has not noticed: the server refuses the run.
    written = file.read_text(encoding="utf-8")
    (project / "lib.yaml").write_text(ACTIONS_LIBRARY, encoding="utf-8")
    hold(drawing)
    actions["run"].click()
    expect(page.locator(".notice")).to_contain_text("lib.yaml changed")
    assert file.read_text(encoding="utf-8") == written
    cancel_run()

    # The text changes while Run saves it.
    before = len(sent)
    hold("/api/v1/save")
    actions["run"].click()
    wait_held()
    rate = page.locator('.side [data-field$="/rate"] input').first

    def checked_rate(value: int) -> AbstractContextManager[object]:
        """The check of the text with this rate starts a moment after the change."""
        return page.expect_response(
            lambda response: (
                urlsplit(response.url).path == drawing
                and f"rate: {value}" in response.request.post_data_json["text"]
            )
        )

    # The check of the new text ends before the save does.
    with checked_rate(5):
        rate.fill("5")
        rate.press("Tab")
    expect(status).not_to_contain_text("Checking")
    release()
    expect(page.locator(".notice")).to_contain_text("has changed")
    ready_to_run()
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
    with checked_rate(8):
        rate.fill("8")
        rate.press("Tab")
    with page.expect_response("**/api/v1/save"):
        page.keyboard.press("ControlOrMeta+s")
    assert "rate: 8" in file.read_text(encoding="utf-8")
    assert copy.read_text(encoding="utf-8") == copied
    copy.unlink()
    ready_to_run()
    page.evaluate(
        "address => { location.hash = address; }",
        "#/model?file=m.yaml&libraries=lib.yaml&left=yaml",
    )
    expect(editor).to_be_visible()
    hold(drawing)
    editor.press("ControlOrMeta+Home")
    page.keyboard.insert_text("broken: [\n")
    wait_held()
    actions["run"].click()
    expect(actions["run"]).to_have_text("Run after check")
    before = len(sent)
    release()
    expect(page.locator(".issues")).to_be_visible()
    expect(actions["run"]).to_be_disabled()
    expect(actions["run"]).to_have_text("Run")
    assert len(sent) == before

    hold(drawing)
    editor.press("ControlOrMeta+z")
    editor.press("ControlOrMeta+Home")
    page.keyboard.insert_text("# Run this draft\n")
    wait_held()
    checked = held[0].request.post_data_json["text"]
    assert checked.startswith("# Run this draft\n") and "broken:" not in checked
    actions["run"].click()
    expect(actions["run"]).to_have_text("Run after check")
    if page.viewport_size["width"] > 1000:
        actions["run"].hover()
        expect(page.get_by_role("tooltip")).to_contain_text("Press again to cancel")
    assert len(sent) == before
    hold("/api/v1/save")
    actions["save"].click()
    wait_held(2)
    held.pop(0).continue_()
    expect(status).not_to_contain_text("Checking")
    expect(actions["run"]).to_have_text("Run after check")
    assert sent[before:] == ["save"], sent[before:]
    with (
        page.expect_response("**/api/v1/save") as saved,
        page.expect_request("**/api/v1/jobs") as started,
    ):
        release()
    assert file.read_text(encoding="utf-8") == checked
    assert (
        started.value.post_data_json["model"]["revision"]
        == saved.value.json()["revision"]
    )
    expect(page.get_by_role("tooltip")).to_have_count(0)
    expect(page).to_have_url(
        re.compile(re.escape(base) + "#/results"), timeout=JOB_WAIT
    )
    assert sent[before:] == ["save", "jobs"], sent[before:]


def run_map_participant(page: Page, width: int, record: str) -> None:
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(urljoin(page.url, f"/#/run?record={record}&question=time&by=element"))
    breakdown = page.get_by_role("region", name="Lost volume by")
    breakdown.get_by_role("link", name="A – X", exact=True).click()
    all_traffic = page.get_by_role("link", name="All traffic", exact=True)
    expect(all_traffic).to_be_visible()
    loss = page.get_by_role("group", name="Lost volume", exact=True).get_by_role(
        "status"
    )
    expect(loss).to_have_text("32 Gb")
    wire = page.locator('.wire[aria-label*="Lost while down · 16 Gb"]')
    label = wire.get_attribute("aria-label")
    key = wire.get_attribute("data-key")
    assert label is not None and key is not None
    expect(wire.locator("title")).to_contain_text("Lost while down · 16 Gb")
    chosen = page.locator(".wire.chosen")
    original = chosen.get_attribute("data-key")
    assert original is not None and key != original

    def choose(mark: Locator) -> None:
        if width == 390:
            scroll_to(page.locator(".run-map"))
            point = mark.locator("path.reach").evaluate("""
                path => {
                    const midpoint = path.getPointAtLength(path.getTotalLength() / 2);
                    const { x, y } = midpoint.matrixTransform(path.getScreenCTM());
                    return { x, y };
                }
            """)
            page.touchscreen.tap(point["x"], point["y"])
        else:
            mark.press("Enter")

    with page.expect_response("**/screens/run") as reply:
        choose(wire)
    assert reply.value.json()["breakdown"]["participant"] == {"link": "b"}
    expect(loss).to_have_text("32 Gb")
    expect(chosen).to_have_attribute("data-key", key)
    expect(breakdown.get_by_role("link", name="T – X", exact=True)).to_have_attribute(
        "aria-current", "true"
    )
    button(page, "Demands").click()
    expect(breakdown.get_by_role("link", name="A → T", exact=True)).to_be_visible()
    expect(loss).to_have_text("32 Gb")
    expect(chosen).to_have_attribute("data-key", key)
    expect(page.locator(".run-map-legend")).to_contain_text("Lost while down")

    all_traffic.click()
    expect(loss).to_have_text("48 Gb")
    escaped_key = page.evaluate("key => CSS.escape(key)", key)
    other = page.locator(f".wire[data-key={escaped_key}]")
    expect(other.locator("title")).to_contain_text("Lost while down · 32 Gb")


def run_map_without_loss(page: Page, record: str) -> None:
    asked = []

    def alternative_zero(route: Route) -> None:
        request = route.request.post_data_json
        map_only = request.get("map_losses_only", False)
        asked.append(map_only)
        if map_only:
            route.continue_()
        else:
            reply = route.fetch()
            if reply.status != 200:
                route.fulfill(response=reply)
                return
            data = reply.json()
            assert data["chart"]["volume"]["approx"] == 0
            data["chart"]["volume"]["exact"] = "0"
            route.fulfill(response=reply, json=data)

    with changed_answers(page, "**/api/v1/screens/run", alternative_zero):
        page.goto(urljoin(page.url, f"/#/run?record={record}&question=quiet&run=0"))
        expect(page.locator(".run-map svg.drawing")).to_be_visible()
        expect(page.locator(".run-map .wire").first).to_be_attached()
        breakdown = page.get_by_role("region", name="Lost volume by")
        spare = breakdown.get_by_role("link", name="spare", exact=True)
        expect(spare.locator(".run-participant-lost")).to_have_text("0 Gb")
        page.wait_for_load_state("networkidle")
    assert asked and not any(asked), asked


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
    spare: {detection_time: 0, fib_update_time: 0, local_repair: false}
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
  idle: {nodes: spare}
questions:
  time:
    type: loss_over_time
    demands: '**'
    horizon: 8
    outages:
      - {failures: a, start: 1, end: 5}
      - {failures: b, start: 3, end: 7}
  quiet:
    type: loss_over_time
    demands: '**'
    horizon: 8
    outages:
      - {failures: idle, start: 1, end: 5}
""",
        encoding="utf-8",
    )
    record = project / "overlap.run.json"
    job = ModelJob(
        "timed",
        source,
        record,
        names=("time", "quiet"),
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
            run_map_without_loss(page, record.name)
    print(
        "PASS Run map and rows change the shared loss scope",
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
        # The map draws the cable that failed, and the others only when Layers shows them. The legend names what is drawn.
        lines, legend = (
            page.locator(".map-room .cable"),
            page.locator(".map-room .legend"),
        )
        expect(lines).to_have_count(1)
        expect(lines).to_have_class(re.compile(r"\bfailed\b"))
        expect(legend).to_contain_text("Failed cable")
        expect(legend).not_to_contain_text("Cables")
        for choice in ("show=cables", None):
            button(page, "Layers").click()
            page.get_by_role("checkbox", name="Cables", exact=True).click()
            if choice:
                expect(page).to_have_url(re.compile(choice))
                expect(legend).to_contain_text("Cables")
                assert lines.count() > 1
            else:
                expect(page).not_to_have_url(re.compile("show="))
                expect(lines).to_have_count(1)
        parts = page.get_by_role("navigation", name="Parts of the case")
        link(parts, "Loss").click()
        # The record of a placement has no paths, and the map marks the ends.
        demand.click()
        expect(page).to_have_url(re.compile("demand=sync"))
        expect(page.locator("tr.chosen")).to_contain_text("DC1 → DC2")
        expect(page.locator(".map-room .way-end")).to_have_count(2)
        # Any object of the network can be found, and a cable lists its links.
        finder = page.get_by_role("searchbox", name="Find a link, node or demand")
        finder.fill("duct")
        page.locator(".case-finder").get_by_role("button", name="duct Cable").click()
        through = page.get_by_role("table", name="Links through it (2)")
        expect(through.locator("tr")).to_have_text(
            [re.compile("PoP1.*Failed"), re.compile("PoP2.*Failed")]
        )
        page.goto(f"{address}#/run?record={record}&question=duct-timeline&run=0")
        loss = page.get_by_role("group", name="Lost volume", exact=True)
        expect(loss.get_by_role("status")).to_have_text("172 Gb")
        expect(page.locator(".run-map .wire").first).to_be_visible()
        page.goto(f"{address}#/case?record={record}&question=duct-timeline&run=0&at=1")
        expect(page.locator(".map-room .wire.failed")).to_have_count(2)


def moments_with_cables(page: Page, record: str) -> None:
    """What failed is drawn for itself at each moment, and the points of a road go with its cables."""
    case, run = page.locator(".map-room"), page.locator(".run-map")
    for width in (1280, 390):
        page.set_viewport_size({"width": width, "height": 844})
        for choice, sound in (("", 0), ("&show=cables", 1)):
            screen(page, f"case?record={record}&question=duct-cut&case=1{choice}")
            expect(case.locator(".cable.failed title")).to_have_text(
                re.compile("1 cable\\nduct: Failed$")
            )
            expect(case.locator(".legend")).to_contain_text("Failed cable")
            expect(case.locator(".broken")).to_have_count(3)
            expect(
                case.locator(".cable:not(.failed)").filter(has_text="spare-duct")
            ).to_have_count(sound)
        for at, failed in (
            ("699/1", 0),
            ("7000000001/10000000", 1),
            ("7000000002/10000000", 0),
        ):
            screen(page, f"run?record={record}&question=duct-timeline&run=0&at={at}")
            all_read(page)
            expect(run.locator(".wire.failed")).to_have_count(2 * failed)
            expect(run.locator(".cable")).to_have_count(failed)
            expect(run.locator(".cable.failed")).to_have_count(failed)
            expect(run.locator(".mark.bend")).to_have_count(failed)
            expect(run.locator(".mark:not(.bend)")).to_have_count(3)
        # A tooltip has the exact time where the clock and rounded seconds read alike.
        page.locator(".run-event-time").get_by_text(
            "0:11:40.0000001", exact=True
        ).first.hover()
        expect(page.get_by_role("tooltip")).to_have_text(
            "700.0000001 s – 700.0000002 s"
        )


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
    roads = project / "roads.yaml"
    model = source.read_text(encoding="utf-8")
    # The junction has a point on the map and no name, and a second cable lies beside the one that fails.
    for place, lat, lon in (("West", 40, -105), ("North", 41, -96), ("South", 36, -97)):
        model = model.replace(
            f"  {place}: {{}}\n",
            f"  {place}: {{attrs: {{name: {place}, lat: {lat}, lon: {lon}}}}}\n",
        )
    model = model.replace(
        "  Junction: {}\n",
        "  Junction: {attrs: {lat: 39, lon: -101}}\n"
        "  spare-duct: {ends: [West, Junction], length: 3}\n",
    ).replace(
        "horizon: 4\n    outages:\n      - {failures: duct-down, start: 1, end: 3}",
        "horizon: 1000\n    outages:\n"
        "      - {failures: duct-down, start: 700.0000001, end: 700.0000002}",
    )
    roads.write_text(model, encoding="utf-8")
    run = run_jobs(
        [
            ModelJob(
                "roads",
                roads,
                project / "roads.run.json",
                workers=1,
                time_outputs=TimeSelection(delivery=True, recovery=True),
            )
        ]
    )["roads"]
    assert run.status == "completed", run.reason
    with workspace(
        browser, entrypoint, root / "cables-run", project, address="/"
    ) as page:
        record_with_cables(page, record.name)
    # A page that is left ends the reading that it began.
    with workspace(
        browser,
        entrypoint,
        root / "roads-run",
        project,
        address="/",
        allow_refusal=lambda path, status, body: '"cancelled"' in body,
    ) as page:
        moments_with_cables(page, "roads.run.json")
    print("PASS a failure and a run of a network on cables", flush=True)


WIDTHS = (1280, 390)


def screen(page: Page, address: str) -> None:
    page.goto(urljoin(page.url, f"/#/{address}"), wait_until="domcontentloaded")


def all_read(page: Page) -> None:
    """Wait until the page has followed its address and has read all that it shows."""
    page.evaluate(
        "() => new Promise(done => requestAnimationFrame(() => setTimeout(done)))"
    )
    # Before its first page the frame has neither tabs nor a word about the reading.
    expect(page.locator("header nav.tabs")).to_be_attached()
    status = page.locator("footer.status")
    expect(status.locator(".waiting")).to_have_count(0)
    expect(status).not_to_contain_text("Loading")


def opened_record(page: Page) -> str:
    return parse_qs(urlsplit(page.url).fragment.partition("?")[2])["record"][0]


def button(page: Page | Locator, name: str | re.Pattern[str]) -> Locator:
    return page.get_by_role("button", name=name, exact=True)


def table(page: Page | Locator, name: str | re.Pattern[str]) -> Locator:
    return page.get_by_role("table", name=name, exact=True)


def link(page: Page | Locator, name: str | re.Pattern[str]) -> Locator:
    return page.get_by_role("link", name=name, exact=True)


def open_study_view(page: Page, name: str) -> None:
    study = page.locator(".page.study:not([hidden])")
    view = link(study.locator(".study-detail-links"), name)
    if not view.is_visible() and "all" not in parse_qs(
        urlsplit(page.url).fragment.partition("?")[2]
    ).get("metrics", ()):
        overview = link(study.locator(".study-navigation"), "Overview")
        if overview.get_attribute("aria-current") != "true":
            overview.click()
        button(study, "More metrics").click()
    view.click()


def open_file(page: Page, name: str) -> None:
    page.locator("button[data-action=file]").click()
    menu = page.get_by_role("menu", name="Files")
    menu.get_by_title(name, exact=True).or_(
        menu.get_by_role("menuitem", name=name, exact=True)
    ).click()


def model_file(page: Page, name: str) -> None:
    open_file(page, name)
    expect(button(page, name)).to_be_visible()


def run_model(page: Page, name: str) -> None:
    model_file(page, name)
    button(page, "Run").click()


def answers(page: Page) -> Locator:
    """Open the values of all answers, which are closed below the results."""
    page.get_by_text("All answers", exact=True).click(timeout=JOB_WAIT)
    return table(page, "Questions")


def progress(page: Page, value: str) -> None:
    status = page.get_by_role("status", name="Study progress")
    completed = re.fullmatch(r"(\d+) of \1 runs finished", value)
    if completed:
        study = page.locator(".page.study:not([hidden])")
        expect(study.locator('nav[data-running="false"]')).to_have_attribute(
            "data-completed", completed[1], timeout=JOB_WAIT
        )
        expect(status).to_have_count(0)
    else:
        expect(status).to_have_text(value, timeout=JOB_WAIT)


def publish_study(
    entrypoint: Path, project: Path, source_text: str, *, exit_code: int = 0
) -> Path:
    project.mkdir()
    source = project / "study.yaml"
    source.write_text(source_text, encoding="utf-8")
    plan = project / "study.plan.json"
    run = subprocess.run(
        [
            sys.executable,
            "-IB",
            str(entrypoint),
            "run",
            str(source),
            "--output-dir",
            str(project),
        ],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == exit_code and plan.is_file(), clean_error(
        RuntimeError(run.stderr)
    )
    return plan


def delivery_limit(page: Page, limit: str = "50") -> None:
    open_study_view(page, "Distribution")
    box = page.get_by_role("textbox", name="Limit", exact=True)
    box.fill(limit)
    box.press("Tab")


def press_in_status(status: Locator, name: str) -> None:
    """Press a button of the status line. A narrow page can have it in the menu there.

    It depends on the widths of the fonts whether the button has room in the line.
    """
    shown, more = button(status, name), button(status, "More model status")
    expect(shown.or_(more).first).to_be_visible()
    if shown.count():
        shown.click()
    else:
        more.click()
        status.page.get_by_role("menuitem", name=name, exact=True).click()


def explains(name: Locator, reason: str | re.Pattern[str], touch: bool) -> None:
    """The tooltip of a name says the reason, by touch or by mouse."""
    tooltip = name.page.get_by_role("tooltip")
    # What is drawn late can move the name away from the mouse, and nobody points again.
    all_read(name.page)
    # The tooltip of the name before may lie over this one.
    if not touch:
        name.page.mouse.move(0, 0)
    elif tooltip.count():
        name.page.keyboard.press("Escape")
        expect(tooltip).to_have_count(0)
    if touch:
        # The buttons at the end of a panel stay in view and may lie over its last visible row.
        name.evaluate("node => node.scrollIntoView({ block: 'center' })")
        # Playwright takes a name in the label of a field that cannot change for disabled.
        name.tap(force=True)
    else:
        name.hover()
    expect(tooltip).to_have_text(reason)


# The page shows names, values, units and short labels. Explanations are in tooltips and Help.
LONGEST_LABEL = 6
# What is not a label: explanations, what the page marks as an error, and the YAML of a model.
NOT_LABELS = (
    "[role=tooltip], .help, [role=alert], .problem, .cm-editor, .yaml-changes, textarea"
)
# Every longer text that stays: the element that holds it, the text and the reason.
LONG_LABELS: tuple[tuple[str, str, str], ...] = (
    (
        "div.settings dd",
        r"(?:(?:Available bandwidth|Loss probability and lost traffic|Loss over time|"
        r"Traffic growth limit|Cost and power|Path stretch|Delivered traffic|"
        r"Software campaigns|Planned work|Health of groups|Work done in time)(?:, |$))+",
        "Settings lists the metrics that the study computes by their names",
    ),
    (
        "div.settings dd, svg text.name",
        r"(?:(?:St\. )?[^.;,]+, [A-Z]{2}(?:–[A-Z]{2})*(?:; |$))+",
        "the names that the Census gives to metro areas",
    ),
    (
        "div.slips",
        r".+: length \S+ km, but its ends are \S+ km apart(?:, .+)?",
        "a card of To check: a likely slip in the person's own model, with its numbers",
    ),
    (
        "table.study-rows",
        r"Loss prob\.",
        "a column of the demands on a phone: the word is cut short, not a sentence",
    ),
)
# Where the pages write the names of files and of the parts of a model: only there a name
# is no word of the page.
NAMED = (
    "button.file, button.part, .study-selection, .page.case tr.opens td, .page.case h1"
)
LINES_ON_PAGE = r"""([skipped, places, named]) => {
  const lines = [], skip = `${skipped}, script, style, template, noscript, svg title, svg desc`;
  // A gap in a line up to this part of the size of its letters is a space between words, and a wider one parts two values.
  const space = 0.75, near = "span, b, strong, em, i, small, mark, code, time, abbr, sub, sup, bdi";
  const styleOf = node => getComputedStyle(node), pieces = "text tspan, text textPath";
  const inline = node => node.matches("svg, svg *") ? node.matches(pieces) : /^(inline|contents|ruby)$/.test(styleOf(node).display);
  const drawn = node => {
    while (styleOf(node).display === "contents" && node.parentElement) node = node.parentElement;
    if (!node.checkVisibility({ visibilityProperty: true, opacityProperty: true })) return false;
    // Words for a screen reader alone stand in a box of one pixel.
    for (let at = node; at && at !== document.body; at = at.parentElement) {
      const { width, height } = at.getBoundingClientRect();
      if (width <= 1 && height <= 1 && styleOf(at).display !== "contents") return false;
    }
    return true;
  };
  const place = node => {
    const page = node.closest("section.page, dialog, [role=menu], header, footer"), named = one => one.tagName.toLowerCase() + [...one.classList].map(name => `.${name}`).join("");
    const holder = node.closest("[class]");
    return [page, holder === page ? null : holder, holder === node ? null : node].filter(Boolean).map(named).join(" ");
  };
  // The element that holds each character of a line, for who looks at a part of it next.
  const holders = window.shortLabelHolders = [];
  const owners = (line, at, pieces) => {
    const found = [];
    let gap = true;
    for (const one of line) {
      const space = /\s/.test(one);
      if (!space) found.push(pieces.find(piece => piece.start <= at && at < piece.end)?.node.parentElement);
      else if (!gap) found.push(null);
      gap = space;
      at += one.length;
    }
    return found;
  };
  const add = (text, node, kind, pieces = []) => {
    const held = places.flatMap((one, i) => node.closest(one) ? [i] : []), names = node.closest(named) !== null;
    let at = 0;
    // Between two values that share a line the pages write " · ".
    for (const line of text.split(/(\n| · )/)) {
      const said = line.replace(/\s+/g, " ").trim();
      if (said && said !== "·") {
        lines.push({ text: said, where: place(node), kind, held, names, at: holders.length });
        holders.push(owners(line, at, pieces));
      }
      at += line.length;
    }
  };
  const blocks = new Map(), walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    const parent = node.parentElement;
    if (!node.data.trim() || parent.closest(`${skip}, select`) || !drawn(parent)) continue;
    let block = parent;
    // A flex row makes blocks of its spans, but a person reads them as one line.
    while (block !== document.body && (inline(block) || block.matches(near) && /flex|grid/.test(styleOf(block.parentElement).display))) block = block.parentElement;
    if (!blocks.has(block)) blocks.set(block, []);
    blocks.get(block).push(node);
  }
  const boxes = node => { const range = document.createRange(); range.selectNodeContents(node); return [...range.getClientRects()].filter(one => one.width); };
  const between = (last, node) => {
    const range = document.createRange();
    range.setStartAfter(last);
    range.setEndBefore(node);
    if (range.cloneContents().querySelector("br, div, p, ul, ol, table, svg, button, select, input")) return "\n";
    const from = boxes(last).at(-1), to = boxes(node)[0];
    if (!from || !to || last.parentElement === node.parentElement) return "";
    const size = parseFloat(styleOf(node.parentElement).fontSize), gap = to.left - from.right;
    // The next piece can stand below, where the line is full. In a flex column or grid it is a value of its own.
    if (to.top >= from.bottom - 1) return inline(node.parentElement) ? " " : "\n";
    return gap > space * size ? "\n" : gap > 1 ? " " : "";
  };
  for (const [block, nodes] of blocks) {
    let text = "", last = null;
    const pieces = [];
    for (const node of nodes) {
      text += last ? between(last, node) : "";
      const start = text.length;
      text += node.data.replace(/\s+/g, " ");
      if (node.data.trim()) pieces.push({ node, start, end: text.length });
      last = node;
    }
    add(text, block, "text", pieces);
  }
  for (const select of document.querySelectorAll("select")) {
    if (!select.closest(skip) && drawn(select)) for (const option of select.options) add(option.label, select, "choice");
  }
  for (const input of document.querySelectorAll("input[placeholder]")) {
    if (!input.closest(skip) && drawn(input) && !input.value) add(input.placeholder, input, "placeholder");
  }
  return lines;
}"""
UNITS_ON_PAGE = frozenset(
    "ns us µs ms s min h d w y b kb Mb Gb Tb Pb B kB MB GB TB km m W kW MW dB pp "
    "Jan Feb Mar Apr May Jun Jul Aug Sep Sept Oct Nov Dec".split()
)


def names_in(project: Path) -> tuple[str, ...]:
    """The files of a project, and the names of the parts of its models.

    A name in lower-case letters without a space is one word at most and stays a word.
    """
    import yaml

    names = {one.name for one in project.rglob("*") if one.is_file()}

    def take(value: object) -> None:
        if isinstance(value, dict):
            names.update(str(key) for key in value)
            if isinstance(value.get("name"), str):
                names.add(value["name"])
            for below in value.values():
                take(below)
        elif isinstance(value, list):
            for one in value:
                take(one)

    for file in project.rglob("*.yaml"):
        with suppress(yaml.YAMLError, UnicodeDecodeError):
            take(yaml.safe_load(file.read_text(encoding="utf-8")))
    return tuple(
        name for name in names if len(name) > 1 and re.search(r"[A-Z\s]", name)
    )


def label_words(line: str, names: tuple[str, ...] = ()) -> list[str]:
    """The words of a line without its numbers, units and names from the model."""
    # A bound belongs to its number.
    line = re.sub(r"\b(?:up to|at least|about) (?=[\d.]*\d)", " ", line)
    for name in sorted(names, key=len, reverse=True):
        line = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", " ", line)
    words = (part.strip(".,:;!?()[]{}«»\"'“”‹›×~±→–—-") for part in line.split())
    return [
        word
        for word in words
        if word not in UNITS_ON_PAGE
        and any(letter.isalpha() for letter in word)
        and not any(letter.isdigit() or letter in "/_[]*$=" for letter in word)
    ]


def is_long(line: dict, names: tuple[str, ...] = ()) -> bool:
    """Whether a line is a sentence and not a label, and is not one that stays in its place."""
    text = line["text"]
    words = label_words(text, names if line["names"] else ())
    sentence = words and re.search(r"[^\W\d_]{2,}[)\"'”]?[.!](?:\s|$)", text)
    return bool(sentence or len(words) > LONGEST_LABEL) and not any(
        re.fullmatch(LONG_LABELS[one][1], text) for one in line["held"]
    )


def lines_on(page: Page) -> list[dict]:
    """Every line that a person can read now, with its place."""
    return page.evaluate(
        LINES_ON_PAGE, [NOT_LABELS, [one for one, *_ in LONG_LABELS], NAMED]
    )


def long_labels(page: Page, names: tuple[str, ...] = ()) -> list[dict]:
    """The lines on the page that are sentences and not labels."""
    return [line for line in lines_on(page) if is_long(line, names)]


# What can explain a line: its own elements, else the heads of its column and its row.
# A refusal says its reason beside the word. `window.explains` keeps the elements.
EXPLAINS_LINE = r"""([at, start, end]) => {
  // Only the elements of these characters: a neighbour in the line explains something else.
  const held = [...new Set(window.shortLabelHolders[at].slice(start, end))].filter(Boolean);
  const cell = held[0].closest("td, th"), table = cell?.closest("table");
  const heads = cell ? [...[...table.tHead?.rows ?? []].map(row => row.cells[cell.cellIndex]), cell.parentElement.querySelector("th")] : [];
  const own = held.map(one => one.closest("[data-tip]"));
  const above = heads.filter(Boolean).flatMap(one => [one, ...one.querySelectorAll("[data-tip]")]).filter(one => one.matches("[data-tip]"));
  window.explains = [...new Set([...own, ...above])].filter(Boolean);
  const told = held[0].parentElement.querySelector(":scope > [role=alert], :scope > .problem") !== null;
  return { by: window.explains.map(one => own.includes(one) ? "itself" : "heading"), told };
}"""
# A person comes with the keyboard from what stands before: a stop is put there, and the
# keys do the rest. `row` puts it at the start of the row, where the arrows go on.
STOP_BEFORE = """([i, row]) => {
  const node = window.explains[i], line = node.closest("tr, [data-metric]"), stop = document.createElement("span");
  if (row && !line) return false;
  stop.tabIndex = 0;
  stop.className = "stop-before";
  if (row) (line.matches("tr") ? line.cells[0] : line).prepend(stop); else node.before(stop);
  stop.focus({ preventScroll: true });
  return true;
}"""
# "there" with a tooltip that says something, "silent" without one, else where the focus is.
FOCUS_AT = """i => {
  const node = window.explains[i], active = document.activeElement;
  if (active !== node) return node.closest("tr, [data-metric]")?.contains(active) ? "in the row" : "elsewhere";
  const tip = document.getElementById(node.getAttribute("aria-describedby"));
  return tip?.matches("[role=tooltip]") && tip.textContent.trim() ? "there" : "silent";
}"""


def reached_by_keys(page: Page, which: int) -> bool:
    """Whether Tab, or Tab and the arrows of a row, open the explanation."""
    for row in (False, True):
        if not page.evaluate(STOP_BEFORE, [which, row]):
            return False
        page.keyboard.press("Tab")
        page.evaluate("document.querySelector('.stop-before').remove()")
        at = page.evaluate(FOCUS_AT, which)
        for key in ("Tab", "ArrowRight") if row else ():
            for _ in range(40):
                before = page.evaluate_handle("document.activeElement")
                if at != "in the row":
                    break
                if key == "Tab" and page.evaluate(
                    "document.activeElement.matches('[data-tip]')"
                ):
                    break
                page.keyboard.press(key)
                if page.evaluate("was => was === document.activeElement", before):
                    break
                at = page.evaluate(FOCUS_AT, which)
        if at in ("there", "silent"):
            return at == "there"
    return False


def state_words() -> list[str]:
    """The short states that the screens share, as netlab.views.ScreenReason gives them."""
    reasons = import_module("netlab._screen_data")._READING_REASONS
    return sorted({state for state, _ in reasons.values()}, key=len, reverse=True)


def states_on(page: Page, words: list[str]) -> list[dict]:
    """Every state word on the page, and what explains it to a person with a keyboard."""
    found = []
    # A number or another label can stand beside the word: Loss Not recorded 3%.
    states = re.compile(
        rf"(?<![^ (])({'|'.join(map(re.escape, words))})(?=$|[^\w ]| [^a-z])"
    )
    for line in lines_on(page):
        if line["kind"] != "text":
            continue
        for match in states.finditer(line["text"]):
            explains = page.evaluate(EXPLAINS_LINE, [line["at"], *match.span(1)])
            by = next(
                (
                    how
                    for i, how in enumerate(explains["by"])
                    if reached_by_keys(page, i)
                ),
                "refusal" if explains["told"] else "",
            )
            found.append({"word": match[1], "where": line["where"], "by": by})
    return found


def fits(page: Page) -> None:
    width, content = page.evaluate("[innerWidth, document.documentElement.scrollWidth]")
    assert content <= width, f"Document is {content}px wide at {width}px"


def check_census_choice(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "census-choice"
    project.mkdir()

    def without_geography(route: Route) -> None:
        reply = route.fetch()
        route.fulfill(response=reply, json={**reply.json(), "census_available": False})

    available = census_available()
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"census-choice-{width}",
            project,
            address="/#/model",
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            without = (
                changed_answers(page, "**/api/v1/project", without_geography)
                if available
                else nullcontext()
            )
            with without:
                if width == 1280:
                    explains(
                        button(page, "Draw on the map"),
                        re.compile(
                            "^Find a city or click the map, and drag between two"
                        ),
                        touch=False,
                    )
                button(page, "Generate in steps").click()
                page.get_by_role("menuitem", name="Map from Census data").click()
                notice = page.locator(".notice")
                expect(notice).to_contain_text("pip install 'netlab[geography]'")
                expect(button(page, "Build the map")).to_be_hidden()
                expect(page.get_by_text("Urban areas", exact=True)).to_be_hidden()
                expect(button(page, "Generate in steps")).to_be_visible()
            if available:
                notice.get_by_role("button", name="Close", exact=True).click()
                button(page, "Generate in steps").click()
                page.get_by_role("menuitem", name="Map from Census data").click()
                expect(page.get_by_text("Urban areas", exact=True)).to_be_visible()
    print(
        f"PASS Census menu at both widths (installed geography: {available})",
        flush=True,
    )


def check_study_growth(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    from netlab_ui.examples import make_example

    project = root / "growth"
    project.mkdir()
    example = make_example("shared", project)
    batch = run_jobs(example.jobs, inputs=example.inputs, report=example.report)
    assert batch.study and all(
        batch[job.row].status == "completed" for job in example.jobs
    )
    plan = project / "shared.plan.json"
    write_plan(plan, batch.study)
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"growth-{width}",
            project,
            address=f"/#/study?record={plan.name}",
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            progress(page, "3 of 3 runs finished")
            open_study_view(page, "Distribution")
            expect(
                page.get_by_role("textbox", name="Limit", exact=True)
            ).to_be_visible()
            open_study_view(page, "Loss")
            expect(
                page.get_by_role("heading", name="Lost traffic by failure")
            ).to_be_visible()
            expect(link(page, "Equipment")).to_be_hidden()
            open_study_view(page, "Growth")
            expect(page.get_by_text("Added mean delivery", exact=True)).to_be_visible()
            expect(page.get_by_text("Added limit", exact=True)).to_be_hidden()
            expect(
                page.get_by_text(re.compile("CAPEX per .* of added limit"))
            ).to_be_hidden()
            fits(page)
    print(
        "PASS Shared duct Growth shows its measured delivery at both widths", flush=True
    )


def check_results_words(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    import yaml

    from netlab.views import RunExplorer, summary_view

    project = root / "results-words"
    project.mkdir()
    fixture = Path(__file__).resolve().parents[2] / "tests/data/models/rollout.yaml"
    model = yaml.safe_load(fixture.read_text())
    model["units"]["rate"] = "Gb/s"
    model["failures"]["cuts"] = model["failures"].pop("one-more")
    del model["maintenance"]["os"]["gate"]
    nights = model["questions"]["nights"]
    nights.update(finish_by=90000, failures=["cuts", "dark"])
    del nights["outages"]
    model["questions"]["operating"] = {
        "type": "placement",
        "demands": "gold",
        "failures": ["cuts", "dark"],
    }
    job = ModelJob("nights", model, project / "nights.run.json", workers=1)
    run = run_jobs([job])[job.row]
    assert run.status == "completed", run.issues
    cli = {item["name"]: item["text"] for item in summary_view(run)["questions"]}
    assert cli["nights"][0].startswith("lost 14400 Gb"), cli["nights"]
    assert any(
        line.startswith("under cuts: healthy 18 Gb/s") for line in cli["operating"]
    )

    questions = {
        item["name"]: item for item in RunExplorer(run).failures()["questions"]
    }

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"results-words-{width}",
            project,
            address=f"/#/results?record={job.output.name}",
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            timed = answers(page).get_by_role("row").filter(has_text="nights")
            lost = timed.get_by_text(re.compile("^Largest lost volume 14\\.4 Tb"))
            expect(lost).to_be_visible()
            for name in ("cuts", "dark"):
                (line,) = [
                    item for item in questions["nights"]["text"] if item["name"] == name
                ]
                assert line["text"].startswith("finish_by ")
                deadline = f"{name}: {line['text']}"
                assert deadline in cli["nights"]
                due, met = line["facts"][:2]
                if not isinstance(said := met["value"], str):
                    said = f"Met {100 * said['approx']:.1f}% ({met['count']['total']} runs)"
                begins = f"{name}: finish_by {due['value']['text']} · {said}"
                shown = timed.get_by_text(re.compile(f"^{re.escape(begins)}"))
                expect(shown).to_be_visible()
                # The words of the terminal are the tooltip.
                if width == 390:
                    shown.tap()
                else:
                    shown.hover()
                expect(page.locator("#tip")).to_have_text(deadline)
            expect(
                page.get_by_role("heading", name="Under cuts", exact=True)
            ).to_be_visible()
            healthy = page.get_by_text(re.compile("Lost traffic without failures 0%"))
            expect(healthy).to_have_count(2)
            fits(page)
    print("PASS Results capitals and exact deadline names at both widths", flush=True)


def before_inputs_of_the_second(page: Page, work: Callable[[], None]) -> None:
    """Loads a comparison again, and does the work between it and the question about the inputs of its second run."""
    expect(page).to_have_url(re.compile("versus_revision=[0-9a-f]{64}"))
    match = re.search("versus_revision=([0-9a-f]{64})", page.url)
    assert match
    second, inputs = match[1], "**/api/v1/screens/inputs"
    page.reload(wait_until="commit")
    held: list[Route] | None = []

    def hold(route: Route) -> None:
        if held is None or route.request.post_data_json["revision"] != second:
            route.continue_()
        else:
            held.append(route)

    page.route(inputs, hold)
    deadline = monotonic() + WAIT / 1000
    while not held:
        assert monotonic() < deadline, "Nothing asks about the inputs of the second run"
        page.wait_for_timeout(20)
    work()
    stopped, held = held, None
    for route in stopped:
        route.continue_()


def hold_comparisons(page: Page) -> list[Route]:
    """Keeps the answers of comparisons back until the route is taken away and they go on."""
    held: list[Route] = []

    def hold(route: Route) -> None:
        held.append(route)

    page.route("**/api/v1/screens/compare", hold)
    return held


def check_results(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    """The first screen of the results, and the results of a folder after a restart."""
    project = root / "results"
    project.mkdir()
    (project / "net.yaml").write_text(RESULTS_MODEL, encoding="utf-8")
    kinds = ["One link fails (3)", "One node fails (3)", "Maximum flow"]
    cancelled: set[Request] = set()

    def tabs(page: Page) -> Locator:
        return page.get_by_role("group", name="Failures", exact=True)

    def hold_first(page: Page, pattern: str) -> list[Route]:
        held: list[Route] = []

        def hold(route: Route) -> None:
            if held:
                route.fallback()
            else:
                held.append(route)

        page.route(pattern, hold)
        return held

    def reopen(page: Page, width: int) -> list[Route] | None:
        results = link(page, "Results")
        if width == 390:
            results.click()
            return None
        pattern = "**/api/v1/screens/inputs"
        inputs = hold_first(page, pattern)
        with page.expect_request(pattern):
            results.click()
        return inputs

    def back_to_first(page: Page) -> None:
        record = opened_record(page)
        pattern = "**/api/v1/open"
        held = hold_first(page, pattern)
        with page.expect_request(pattern) as first_back:
            page.go_back()
        opening = first_back.value
        operation = opening.post_data_json["operation"]
        assert parse_qs(urlsplit(page.url).fragment.partition("?")[2])["question"] == [
            "by-node"
        ]

        # Leave the node question while its record is still being opened.
        with page.expect_response(
            lambda reply: reply.url.endswith("/api/v1/inspection/cancel")
            and reply.request.post_data_json == {"id": operation}
        ) as cancellation:
            page.go_back()
        assert cancellation.value.status == 200
        cancelled.add(opening)
        with (
            page.expect_response(
                lambda reply: reply.url == opening.url
                and reply.status == 200
                and reply.request.post_data_json["operation"] != operation
            ) as reopened,
            page.expect_response(lambda reply: reply.request == opening) as abandoned,
        ):
            (pending,) = held
            pending.continue_()
        assert abandoned.value.status == 409
        assert abandoned.value.json()["error"]["code"] == "cancelled"
        assert (
            reopened.value.request.post_data_json["id"] == opening.post_data_json["id"]
        )
        assert opened_record(page) == record
        expect(tabs(page).locator("[aria-pressed=true]")).to_have_text(kinds[0])

    def first_screen(page: Page, width: int, inputs: list[Route] | None = None) -> None:
        expect(tabs(page).get_by_role("button")).to_have_text(kinds)
        # Only the failure of a link loses traffic here.
        expect(tabs(page).locator("[aria-pressed=true]")).to_have_text(kinds[0])
        expect(tabs(page).locator("[aria-pressed=true]")).to_be_in_viewport(ratio=0.9)
        if width > 390:
            tabs(page).get_by_role("button").nth(1).hover()
            tooltip = page.get_by_role("tooltip")
            expect(tooltip).to_have_text("Question by-node")
            if inputs is not None:
                # Reading the inputs redraws the header and restores focus to
                # Results. The pointer is still over the same question.
                results = link(page, "Results")
                expect(results).to_be_focused()
                old = results.element_handle()
                (request,) = inputs
                request.continue_()
                page.wait_for_function("old => !old.isConnected", arg=old)
                expect(results).to_be_focused()
                expect(tooltip).to_have_text("Question by-node")
            page.mouse.move(0, 400)
        top = page.get_by_text("Broken limits", exact=True)
        expect(top).to_be_in_viewport()
        expect(page.get_by_text(re.compile(r"^by-link: Violated \("))).to_be_visible()
        expect(page.get_by_text(re.compile("^late: "))).to_be_visible()
        expect(table(page, "Questions")).to_have_count(0)
        rows = table(page, "Any one link (3)").locator("tbody tr")
        expect(rows).to_have_count(3)
        box = rows.first.locator("svg.bar").bounding_box()
        assert box is not None and box["width"] >= 60, box
        expect(rows.first).to_be_in_viewport()
        fits(page)
        button(tabs(page), kinds[1]).click()
        expect(table(page, "Any one node (3)").locator("tbody tr")).to_have_count(3)
        button(tabs(page), kinds[2]).click()
        expect(
            page.get_by_text(re.compile("^Flow without failures 20 Gb/s")).first
        ).to_be_visible()
        back_to_first(page)
        expect(rows).to_have_count(3)
        expect(rows.first).to_be_visible()

    def case_tip(record: str) -> None:
        held: dict[str, Route] = {}

        def hold(route: Route) -> None:
            view = route.request.post_data_json["view"]
            if view in ("failure_moment", "record_map") and view not in held:
                held[view] = route
            else:
                route.continue_()

        def prepare(page: Page) -> None:
            page.set_viewport_size({"width": 390, "height": 844})
            page.route("**/api/v1/screens/record", hold)

        def request(page: Page, view: str) -> Route:
            deadline = monotonic() + WAIT / 1000
            while view not in held and monotonic() < deadline:
                page.wait_for_timeout(20)
            assert view in held, f"Case did not ask for {view}"
            return held[view]

        with workspace(
            browser,
            entrypoint,
            root / "case-tip",
            project,
            touch=True,
            address=f"/#/case?record={record}&question=by-link&case=0",
            prepare=prepare,
        ) as page:
            moment = request(page, "failure_moment")
            name = page.locator("main .figures").get_by_text(
                "Lost traffic without failures", exact=True
            )
            old = name.element_handle()
            name.tap()
            tooltip = page.get_by_role("tooltip")
            expect(tooltip).to_contain_text("lost when nothing has failed")
            moment.continue_()
            drawing = request(page, "record_map")
            try:
                # The moment replaces the name before the map has been read.
                page.wait_for_function("old => !old.isConnected", arg=old)
                expect(name).to_be_visible()
                expect(tooltip).to_have_count(0)
            finally:
                drawing.continue_()

    with workspace(
        browser,
        entrypoint,
        root / "results-first",
        project,
        cancelled_requests=cancelled,
    ) as page:
        model_file(page, "net.yaml")
        link(page, "Results").click()
        expect(page.get_by_text("No results", exact=True)).to_be_visible()
        link(page, "Model").click()
        button(page, "Run").click()
        expect(tabs(page)).to_be_visible(timeout=JOB_WAIT)
        first = opened_record(page)
        expect(page.get_by_label("Saved results", exact=True)).to_have_count(0)
        link(page, "Model").click()
        button(page, "Run").click()
        page.wait_for_function(
            "one => location.hash.includes('record=') && !location.hash.includes(one)",
            arg=first,
            timeout=JOB_WAIT,
        )
        second = opened_record(page)
        first_screen(page, WIDTHS[0])
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"results-{width}",
            project,
            touch=width == 390,
            cancelled_requests=cancelled,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            # Before a model is open, the results of the whole folder are listed.
            link(page, "Results").click()
            saved = page.get_by_role("main").get_by_role("link", name="net.yaml")
            expect(saved).to_have_count(2)
            link(page, "Model").click()
            model_file(page, "net.yaml")
            inputs = reopen(page, width)
            expect(tabs(page)).to_be_visible()
            assert opened_record(page) == second
            first_screen(page, width, inputs)
            runs = page.get_by_label("Saved results", exact=True)
            expect(runs.locator("option")).to_have_text(
                [re.compile(": as the model is now$")] * 2
            )
            assert len(set(runs.locator("option").all_inner_texts())) == 2
            runs.select_option(first)
            expect(tabs(page)).to_be_visible()
            expect(runs).to_have_value(first)
            assert opened_record(page) == first
            words = answers(page)
            expect(
                words.get_by_text(re.compile(r"^Limits Violated \(2 of 4 cases\)"))
            ).to_be_visible()
            fits(page)
    case_tip(first)
    print("PASS Results open with failures, and after a restart the newest", flush=True)

    # Two models of one name each keep their own results, and a third one has none.
    several = root / "results-several"
    records = {}
    for name, rate in (("a", 8), ("b", 7), ("c", 8)):
        (several / name).mkdir(parents=True)
        source = several / name / "net.yaml"
        source.write_text(RESULTS_MODEL.replace("rate: 8", f"rate: {rate}"))
        if name != "c":
            records[name] = f"{name}/net.run.json"
            run_jobs([ModelJob("net", source, several / records[name], workers=1)])
    older = several / "a/older.run.json"
    run_jobs([ModelJob("older", several / "a/net.yaml", older, workers=1)])
    os.utime(older, (1000, 1000))
    for width in WIDTHS:
        # On the narrow screen the person goes on before the model is read.
        with workspace(
            browser,
            entrypoint,
            root / f"results-several-{width}",
            several,
            cancelled_requests=cancelled,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})

            def choose(name: str, step: int, read: bool) -> None:
                page.locator("header button[data-action=file]").click()
                if step:
                    page.get_by_role("menuitem", name="../", exact=True).click()
                page.get_by_role("menuitem", name=f"{name}/", exact=True).click()
                page.get_by_role("menuitem", name="net.yaml", exact=True).click()
                expect(page).to_have_url(re.compile(f"file={name}(/|%2F)net.yaml"))
                if read:
                    expect(page.locator("footer").get_by_text("Saved")).to_be_visible()

            for step, name in enumerate("abca"):
                choose(name, step, width > 390)
                link(page, "Results").click()
                if name == "c":
                    expect(page.get_by_text("No results", exact=True)).to_be_visible()
                    expect(page.get_by_role("main").get_by_role("link")).to_have_count(
                        0
                    )
                else:
                    expect(tabs(page)).to_be_visible()
                    assert opened_record(page) == records[name]
                    # The tab returns to the same record of the same model.
                    link(page, "Model").click()
                    link(page, "Results").click()
                    expect(tabs(page)).to_be_visible()
                    assert opened_record(page) == records[name]
                link(page, "Model").click()
            # After Back the tab keeps to the record that is shown, not to the editor.
            link(page, "Results").click()
            runs = page.get_by_label("Saved results", exact=True)
            runs.select_option("a/older.run.json")
            expect(page).to_have_url(re.compile("older.run.json"))
            expect(tabs(page)).to_be_visible()
            choose("b", 1, True)
            link(page, "Results").click()
            expect(page).to_have_url(re.compile(f"record={records['b']}"))
            expect(tabs(page)).to_be_visible()
            page.go_back()
            expect(page).to_have_url(re.compile(r"#/model\?.*file=b(/|%2F)net\.yaml"))
            expect(page.locator("footer").get_by_text("Saved")).to_be_visible()
            page.go_back()
            expect(page).to_have_url(re.compile("older.run.json"))
            expect(tabs(page)).to_be_visible()
            shown = page.url
            link(page, "Results").click()
            page.wait_for_timeout(300)
            expect(page).to_have_url(shown)
            expect(runs).to_have_value("a/older.run.json")
    print("PASS Results belong to the model that is open", flush=True)

    # Another run stands beside the shown one, and the address keeps both versions.
    beside = root / "results-beside"
    beside.mkdir()
    for name in ("net", "more"):
        (beside / f"{name}.yaml").write_text(RESULTS_MODEL)

    def publish(name: str, record: str, rate: int, at: int) -> None:
        source = beside / f"{name}.yaml"
        source.write_text(RESULTS_MODEL.replace("rate: 8", f"rate: {rate}"))
        path = beside / record
        run_jobs([ModelJob(name, source, path, workers=1)], overwrite=True)
        os.utime(path, (at, at))

    publish("net", "old.run.json", 8, 1000)
    publish("net", "new.run.json", 8, 2000)
    for width in WIDTHS:
        publish("more", "more.run.json", 7, 1500)
        with workspace(
            browser,
            entrypoint,
            root / f"results-beside-{width}",
            beside,
            # The page offers the current records for both, and the section opens them.
            allow_refusal=lambda path, status, body: (
                error_code(body) in ("comparison_changed", "record_changed")
            ),
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            page.evaluate("location.hash = '#/results?record=new.run.json'")
            chooser = page.get_by_label("Compare with", exact=True)
            lost = page.get_by_role(
                "group", name="Lost traffic after convergence", exact=True
            )
            column = page.locator(".losses td.other")
            chooser.select_option("old.run.json")
            expect(lost.get_by_text(re.compile("^other run: "))).to_be_visible()
            expect(column).to_have_count(3)
            chooser.select_option("more.run.json")
            expect(lost.get_by_text(re.compile("^more: "))).to_be_visible()
            difference = page.get_by_text("Not compared", exact=True)
            expect(difference).to_be_visible()
            difference.click()
            tooltip = page.get_by_role("tooltip")
            expect(tooltip).to_contain_text("No comparison")
            expect(tooltip).to_contain_text("offered traffic")
            page.keyboard.press("Escape")
            page.get_by_text("1 change in the model", exact=True).click()
            expect(
                page.get_by_text("demands.wide.rate · 8 → 7", exact=True)
            ).to_be_visible()
            fits(page)
            wide = "one => [one.clientWidth, one.scrollWidth]"
            room, taken = page.locator(".results .scroll").evaluate(wide)
            assert taken <= room, (taken, room)
            expect(page).to_have_url(re.compile("versus_revision=[0-9a-f]{64}"))
            shown = column.all_inner_texts()
            page.reload()
            expect(chooser).to_have_value("more.run.json")
            expect(column).to_have_text(shown)
            # So do a failure of the list and both ways back from it.
            for back in ("All failures", "Escape"):
                page.locator(".losses tbody a").first.click()
                page.get_by_role("link", name="Next failure").click()
                expect(page).to_have_url(re.compile("#/case.*versus_revision="))
                up = link(page, re.compile("All failures"))
                expect(up).to_be_visible()
                if back == "Escape":
                    page.keyboard.press("Escape")
                else:
                    up.click()
                expect(chooser).to_have_value("more.run.json")
                expect(column).to_have_text(shown)
            # A tab of other failures keeps the second run.
            button(tabs(page), re.compile("^One node")).click()
            expect(lost.get_by_text(re.compile("^more: "))).to_be_visible()
            page.go_back()
            expect(column).to_have_text(shown)
            publish("more", "more.run.json", 5, 1600)
            page.reload()
            page.get_by_text("Results changed", exact=True).click()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "The results have changed since this link was made."
            )
            button(page, "Show new results").click()
            expect(lost.get_by_text(re.compile("^more: "))).to_be_visible()
            expect(column).not_to_have_text(shown)
            # The same when it is published after the answer and before the question about its inputs.
            shown = column.all_inner_texts()
            before_inputs_of_the_second(
                page, lambda: publish("more", "more.run.json", 6, 1700)
            )
            # The numbers of before go at once, however long the new ones take.
            held = hold_comparisons(page)
            button(page, "Show new results").click()
            expect(page.get_by_text("Comparing…", exact=True)).to_be_visible()
            expect(column).to_have_count(0)
            expect(lost.get_by_text(re.compile("^more: "))).to_have_count(0)
            page.unroute("**/api/v1/screens/compare")
            for route in held:
                route.continue_()
            expect(lost.get_by_text(re.compile("^more: "))).to_be_visible()
            expect(column).not_to_have_text(shown)
            chooser.select_option("")
            expect(column).to_have_count(0)
            publish("more", "more.run.json", 7, 1800)
            model, moved = beside / "more.yaml", beside / "moved.yaml"
            model.rename(moved)
            try:
                screen(page, "results?record=new.run.json&versus=more.run.json")
                versions = page.get_by_role("region", name="Recorded input versions")
                unavailable = versions.get_by_text("Unavailable", exact=True)
                unavailable.click()
                expect(page.get_by_role("tooltip")).to_contain_text(
                    "open its results on their own to use the saved model"
                )
                page.keyboard.press("Escape")
                if width == 390:
                    button(versions, "What to do").click()
                    actions = page.get_by_role("menuitem")
                else:
                    actions = versions.get_by_role("button")
                expect(actions).to_have_text(
                    ["Open compared results", "Input versions"]
                )
                actions.filter(has_text=re.compile(r"^Open compared results$")).click()
                expect(page).to_have_url(
                    re.compile(r"#/results\?record=more\.run\.json")
                )
                expect(page).not_to_have_url(re.compile(r"[?&]versus="))
                if width == 390:
                    button(versions, "What to do").click()
                    restore = page.get_by_role(
                        "menuitem", name="Use the model of this run"
                    )
                else:
                    restore = button(versions, "Use the model of this run")
                restore.click()
                editor = page.get_by_role("textbox", name="Model", exact=True)
                expect(editor).to_contain_text(
                    "wide: {source: A, destination: B, rate: 7}"
                )
                assert "wide: {source: A, destination: B, rate: 8}" not in model_text(
                    page
                )
                print(
                    f"PASS the compared record restores wide.rate = 7 at {width} px",
                    flush=True,
                )
            finally:
                moved.rename(model)
    print("PASS Results stand beside those of another run", flush=True)

    changed = root / "results-changed"
    changed.mkdir()
    file = changed / "arpanet.yaml"
    file.write_text(RESULTS_MODEL, encoding="utf-8")
    with workspace(
        browser,
        entrypoint,
        root / "results-changed-ui",
        changed,
        allow_refusal=lambda path, status, body: (
            path == "/api/v1/jobs"
            and error_code(body) == "conflict"
            or path != "/api/v1/open"
            and error_code(body) == "cancelled"
        ),
    ) as page:
        run_model(page, file.name)
        during = page.get_by_role(
            "group", name="Lost traffic during convergence", exact=True
        )
        simulate = button(during, "Simulate")
        expect(simulate).to_be_enabled(timeout=JOB_WAIT)
        form = page.get_by_role("dialog")
        save = button(form, "Save and simulate")
        header_run = page.locator("header button[data-action=run]")
        notice = page.locator(".notice")

        def runs(text: str) -> None:
            """Run in the header gives another record, of this text."""
            before = opened_record(page)
            expect(header_run).to_be_enabled(timeout=JOB_WAIT)
            header_run.click()
            expect(page).not_to_have_url(
                re.compile(re.escape(quote(before, safe="/"))), timeout=JOB_WAIT
            )
            expect(simulate).to_be_enabled(timeout=JOB_WAIT)
            record = json.loads((changed / opened_record(page)).read_text())
            (source,) = [
                one["sha256"].removeprefix("sha256:")
                for one in record["provenance"]["input_files"]
                if one["kind"] == "model"
            ]
            assert source == hashlib.sha256(text.encode()).hexdigest(), source

        # The form reads the file that has changed meanwhile, and Run in the header runs the text that it has now.
        texts = [RESULTS_MODEL.replace("rate: 8", f"rate: {n}") for n in (7, 6, 5, 4)]
        file.write_text(texts[0], encoding="utf-8")
        simulate.click()
        expect(save).to_be_enabled(timeout=JOB_WAIT)
        runs(texts[0])
        # It changes once more under the form that is ready: a run is refused once, with the reason, and then goes on.
        # The pages of all failures and of one have the same form.
        for text, place, width, again in (
            (texts[1], "results", 1280, False),
            (texts[2], "results", 390, True),
            (texts[3], "case", 1280, True),
        ):
            page.set_viewport_size({"width": width, "height": 844})
            if place == "case":
                record = opened_record(page)
                screen(page, f"case?record={record}&question=by-link&study=0&case=1")
            button(page.get_by_role("main"), "Simulate").first.click(timeout=JOB_WAIT)
            expect(save).to_be_enabled(timeout=JOB_WAIT)
            expect(header_run).to_be_enabled(timeout=JOB_WAIT)
            typed = form.get_by_role("textbox").first
            if again:
                typed.fill("4")
                expect(form.locator(".yaml-changes")).to_contain_text(
                    "detection_time: 4"
                )
                expect(save).to_be_enabled(timeout=JOB_WAIT)
            file.write_text(text, encoding="utf-8")
            before = opened_record(page)
            expect(header_run).to_be_enabled(timeout=JOB_WAIT)
            header_run.click()
            expect(notice).to_contain_text(
                "arpanet.yaml changed, so press Run again to use the current file."
            )
            expect(form).to_contain_text("The model has changed since this form")
            expect(save).to_be_disabled()
            assert opened_record(page) == before
            if again:
                button(form, "Check again").click()
                expect(save).to_be_enabled(timeout=JOB_WAIT)
                expect(typed).to_have_value("4")
                expect(form.locator(".yaml-changes")).to_contain_text(
                    "detection_time: 4"
                )
            runs(text)
            assert file.read_text(encoding="utf-8") == text
    print("PASS Run beside the form takes the file as it is now", flush=True)

    timed = root / "results-timed"
    timed.mkdir()
    (timed / "arpanet.yaml").write_text(RESULTS_MODEL, encoding="utf-8")
    with workspace(browser, entrypoint, root / "results-timed-ui", timed) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        run_model(page, "arpanet.yaml")
        during = page.get_by_role(
            "group", name="Lost traffic during convergence", exact=True
        )
        expect(during.get_by_text("3 failures", exact=True)).to_be_visible(
            timeout=JOB_WAIT
        )
        button(during, "Simulate").click()
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_text("Simulate 3 failures", exact=True)).to_be_visible()
        save = button(dialog, "Save and simulate")
        expect(save).to_be_enabled(timeout=JOB_WAIT)
        # The panel stands beside the page, which stays in use and keeps its status.
        assert dialog.evaluate("node => !node.matches(':modal')")
        times = dialog.get_by_role("group", name="Times of the simulation")
        expect(times.locator(".time-row").first).to_contain_text("Quiet time")
        expect(page.locator("footer")).to_contain_text("No errors")
        expect(page.locator("footer")).not_to_contain_text("Possible when")
        page.keyboard.press("Escape")
        expect(dialog).to_have_count(0)
        expect(button(during, "Simulate")).to_be_focused()
        button(during, "Simulate").click()
        expect(save).to_be_enabled(timeout=JOB_WAIT)
        # The page hears of the end of the run only when these go on.
        held: list[Route] | None = []
        page.route(
            "**/api/v1/jobs/*/events",
            lambda route: route.continue_() if held is None else held.append(route),
        )
        save.click()
        busy = tabs(page).get_by_role("button", name=re.compile("· simulating$"))
        expect(busy).to_have_text("One link fails (3) · simulating")
        expect(button(during, "Simulate")).to_be_disabled()
        stopped, held = held, None
        for route in stopped:
            route.continue_()
        # The results of the whole question open again, now with both losses.
        expect(page).to_have_url(
            re.compile(r"#/results\?.*question=by-link"), timeout=JOB_WAIT
        )
        expect(during.get_by_text(re.compile("^up to "))).to_be_visible()
        expect(button(during, "Simulate")).to_have_count(0)
        expect(busy).to_have_count(0)
        rows = table(page, "Any one link (3)").locator("tbody tr")
        expect(rows.first.locator("td.number")).to_have_text(
            [re.compile(r"^[\d.]+%$")] * 2
        )
        assert "by-link-over-time" in (timed / "arpanet.yaml").read_text(
            encoding="utf-8"
        )
        saved = page.locator(".notice").filter(has_text="arpanet.yaml saved")
        undo = button(saved, "Undo")
        expect(undo).to_be_visible()
        assert undo.evaluate(
            "node => { const text = document.createRange(); text.selectNodeContents(node); return text.getClientRects().length === 1; }"
        )
        fits(page)
    print("PASS Results simulate all failures of a question", flush=True)


def check_study_tips(page: Page, *, width: int) -> None:
    # The simulator handoff and a missing recording can coexist beside a lower bound.
    # Use fixed readings to exercise every state on both display widths.
    page.evaluate("""async () => {
      const { timedComparison } = await import('/static/pages/study/timed.js');
      const { often, profile, sources } = await import('/static/pages/study/loss.js');
      const { distribution } = await import('/static/pages/study/cases.js');
      const host = document.createElement('section');
      host.id = 'study-tip-probe';
      const share = (approx, exact = String(approx)) => ({ approx, exact });
      const parts = [
        { kind: 'stopped', reason: 'budget_exceeded', state: 'Not reached',
          message: 'Not reached before the end of the run: budget exceeded.', count: 2 },
        { kind: 'not_recorded', reason: 'Routing changes are not recorded: set recovery: true under study.time_outputs',
          state: 'Not recorded', message: 'Routing changes are not recorded: set recovery: true under study.time_outputs.', count: 1 },
      ];
      const study = { variant_key: 'plan', variant: { type: 'str', value: 'Plan' }, label: 'Plan', rows: [] };
      const measured = { known: 2, total: 5, positive: 1, failure_total: 5, bound: 'at_least',
        value: share(0.25, '1/4'), gaps: parts, complete: false };
      const complete = { ...measured, bound: 'exact', complete: true, gaps: [] };
      const metrics = Object.fromEntries(['loss_after', 'loss_during', 'convergence', 'loss',
        'peak_loss', 'time_with_loss'].map(key => [key, measured]));
      metrics.peak_loss = metrics.time_with_loss = complete;
      const readings = { peak_loss: share(0.25), time_with_loss: {
        state: 'Not recorded', message: 'The exact time with loss was not recorded.' } };
      const row = { variant_key: 'plan', metrics, stopped: [parts[0]], worst: { readings },
        series: { loss_after: [], loss_during: [] } };
      const bars = [{ kinds: ['cable'], width: share(0.25), height: share(0.25), path: share(0.1),
        offered: { approx: 800, exact: '800/1', unit: 'Gb/s' }, traffic_ratio: share(4 / 3, '4/3') },
        { kinds: ['site'], width: share(0.25), height: share(0.1),
          offered: { approx: 600, exact: '600/1', unit: 'Gb/s' }, traffic_ratio: share(1) }];
      const represented = { used: 1, planned: 1 };
      const healthyLoss = { variant: study.variant, runs: represented, lost: share(5), offered: share(100),
        lost_share: share(0.05), no_failure: share(1), rows: [], count: 0 };
      const findings = ['Uncertain demand: gold lognormal, sigma 0.5',
        'Compared with the baseline: 40 of 40 draws'];
      const past = { runs: represented, share: share(0.75), unmeasured_weight: share(0), table_query: 'all' };
      const series = [{ variant: study.variant, variant_key: 'plan', seed: null, weight_kind: 'chance', runs: represented,
        points: [], steps: [], measured_weight: share(1), unmeasured_share: share(0), past }];
      const noFailure = { variant: study.variant, variant_key: 'plan', kinds: [], label: 'No failure',
        weight_kind: 'chance', share: share(0.75), table_query: 'none' };
      const found = { distribution: { metric: 'loss', label: 'Loss', display: 'number', curve: 'above',
        unit: null, limit: null, past: { label: 'Cases losing traffic' }, series },
        limits: [], metrics: [{ distribution: 'loss', label: 'Loss' }],
        failure_kinds: [noFailure], participants: { label: 'No failure', focus: noFailure, rows: [] } };
      const options = { width: 300, move() {}, table: () => '#' };
      const cable = { ...noFailure, kinds: ['cable'], label: 'Cable', share: share(0), table_query: 'cable' };
      const partialRuns = { used: 1, planned: 2 };
      const partial = { ...series[0], runs: partialRuns, past: { ...past, runs: partialRuns, share: share(0) } };
      const noCasesOverLimit = { ...found, distribution: { ...found.distribution, series: [partial] },
        failure_kinds: [cable], participants: { label: 'Cable', focus: cable, rows: [] } };
      const unknownLoss = { ...healthyLoss, no_failure: share(0), unknown: share(1), unanswered: share(0.25) };
      const zeroLoss = { ...healthyLoss, no_failure: share(0), lost: share(0), lost_share: share(0) };
      const lossSource = one => sources({ sources: [one] }, study, () => null, () => {});
      host.append(distribution(found, [study], options),
        distribution(noCasesOverLimit, [study], options),
        distribution({}, [study], options),
        ...timedComparison([row], [study], study, () => {}, 'Design', 300, () => null, true),
        lossSource(healthyLoss), lossSource(unknownLoss), lossSource(zeroLoss),
        often({ draw_losses: { columns: [], rows: [], limits: [], priorities: [], findings } }),
        profile({ sources: [{ variant: study.variant, runs: { used: 1, planned: 1 },
          profile: { bars, total: share(0.25), answered: share(0.5), unanswered: share(0.5) } }] }, study, 300));
      document.querySelector('main').append(host);
    }""")
    host = page.locator("#study-tip-probe")
    expect(host.locator(".answer-variant h3")).to_have_text("Design Plan")
    expect(host.locator(".timed-stops h3")).to_contain_text("Design Plan")
    row = host.get_by_role("row", name=re.compile("Lost traffic during convergence"))
    expect(row.get_by_text("at least 25.0%", exact=True)).to_be_visible()
    count = row.get_by_text("2 of 5 measured", exact=True)
    expect(row.get_by_text("1 of 2 failures", exact=True)).to_be_visible()
    after = host.get_by_role("row", name=re.compile("Lost traffic after convergence"))
    stopped = after.get_by_text("2 stopped", exact=True)
    expect(stopped).to_be_visible()
    loss = host.locator(".sources")
    expect(loss.first.locator(".figures")).to_contain_text(
        re.compile("Lost without failures.*100%")
    )
    expect(loss.first.get_by_role("table")).to_have_count(0)
    expect(host.get_by_role("heading", name="Losses by draw")).to_be_visible()
    expect(host.locator(".often .scroll + p")).to_have_text(
        "Uncertain demand: gold lognormal, sigma 0.5"
    )
    expect(
        host.get_by_text("Compared with the baseline: 40 of 40 draws")
    ).to_be_visible()
    profile = host.locator(".loss-profile")
    drills = (
        (
            host.locator("p [data-tip]").filter(has_text=re.compile(r"^No failure$")),
            ("Nothing failed in these cases.",),
        ),
        (
            host.locator(".inside").get_by_text("None", exact=True),
            ("No case of this kind is over the limit.",),
        ),
        (
            host.locator("p.keys").get_by_text("1 of 2 runs", exact=True),
            ("Only these runs have measured values.",),
        ),
        (
            host.get_by_text("No values", exact=True),
            ("No case has a measured value.",),
        ),
        (
            count,
            (
                "Only these failures have measured values.",
                "budget exceeded",
                "set recovery: true under study.time_outputs",
            ),
        ),
        (
            stopped,
            ("Not reached before the end of the run: budget exceeded.",),
        ),
        (
            host.get_by_text("Worst measured case", exact=True),
            ("Largest recorded lost volume among complete cases.",),
        ),
        (
            host.get_by_text("Not recorded", exact=True),
            ("The exact time with loss was not recorded.",),
        ),
        (
            loss.get_by_text("Lost without failures", exact=True).first,
            ("This traffic was lost in cases without failures.",),
        ),
        (
            loss.get_by_text("Lost without failures", exact=True).last,
            ("This traffic was lost in cases without failures.",),
        ),
        (
            loss.locator(".figures").get_by_text("Cause not recorded", exact=True),
            ("No failed element is recorded for this loss.",),
        ),
        (
            loss.get_by_text("Unanswered cases", exact=True),
            ("Cases without an answer.",),
        ),
        (
            loss.get_by_text("No loss", exact=True),
            ("This variant loses no traffic.",),
        ),
        (
            profile.get_by_text("Unanswered 50.0%", exact=True),
            ("This share of cases has no answer.",),
        ),
        (
            profile.locator("svg g[data-tip]").first,
            ("Offered 800 Gb/s", "the average", "in Lost traffic"),
        ),
        (
            profile.get_by_text("25.0% lost · Answered 50.0%", exact=True),
            ("Share of traffic lost among answered cases", "share of case weight"),
        ),
    )
    for target, messages in drills:
        if width == 390:
            target.tap()
        else:
            target.hover()
        for message in messages:
            expect(page.get_by_role("tooltip")).to_contain_text(message)
        page.keyboard.press("Escape")
    average = profile.locator('svg g[aria-label^="site"]')
    if width == 390:
        average.tap()
    else:
        average.hover()
    expect(page.get_by_role("tooltip")).to_contain_text("Loss 10.0%")
    expect(page.get_by_role("tooltip")).not_to_contain_text("Offered")
    page.keyboard.press("Escape")
    host.evaluate("el => el.remove()")


def check_studies(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    plan = publish_study(entrypoint, root / "study", GROUPED_STUDY)
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"study-{width}",
            plan.parent,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            open_file(page, plan.name)
            expect(button(page, "study.yaml")).to_have_attribute(
                "title", f"study.yaml\n{plan.name}"
            )
            link(page.get_by_role("main"), "Study").click()
            progress(page, "2 of 2 runs finished")
            # Keep the close percentages independent of solver and model changes.
            axis = page.evaluate("""async () => {
              const { curves } = await import('/static/pages/study/curve.js');
              const steps = [[0.9, 0.66676, 0.66676, 0.66676], [0.999, 0.66674, 0.66674, 0.66674]];
              const chart = curves([{ name: 'close marks', at: 0, steps }], 300);
              document.querySelector('main').append(chart);
              const svg = chart.querySelector('svg'), left = svg.getBoundingClientRect().left;
              const labels = [...svg.querySelectorAll('.axis')].map(one => [one.textContent, one.getBoundingClientRect().left - left]);
              chart.remove();
              return labels;
            }""")
            assert "66.675%" in dict(axis), axis
            assert all(offset >= 0 for _, offset in axis), (width, axis)
            button(page, "More metrics").click()
            baseline = page.get_by_role("combobox", name="Baseline", exact=True)
            baseline.select_option(label="design large")
            expect(baseline.locator("option:checked")).to_have_text("design large")
            overview = page.locator(".study-overview-table")
            expect(overview.get_by_text("Median", exact=True)).to_have_count(0)
            expect(overview.get_by_text("Mean ratio", exact=False)).to_have_count(0)
            expect(
                page.locator(".availability .keys").get_by_role(
                    "button", name="design large"
                )
            ).to_be_visible()
            for name in ("Cases", "Demands"):
                link(page.locator(".study-navigation"), name).click()
                variant = page.get_by_role("combobox", name="Variant", exact=True)
                expect(
                    variant.get_by_role("option", name="design large", exact=True)
                ).to_have_count(1)
                initial = variant.input_value()
                variant.select_option("all")
                scroller = page.get_by_role("region", name=name, exact=True)
                expect(
                    scroller.get_by_role("cell", name="design large", exact=True).first
                ).to_be_visible()
                variant.select_option(initial)
                cells = scroller.locator("tbody tr").first.locator("td")
                expect(cells.last).to_be_visible()
                bars = scroller.locator(".screen-bar-scale")
                if width == 390:
                    expect(bars).to_have_count(0)
                    if name == "Demands":
                        loss_probability = button(scroller, "Loss prob.")
                        original = page.url
                        loss_probability.tap()
                        expect(page.get_by_role("tooltip")).to_have_text(
                            "Loss probability"
                        )
                        expect(page).to_have_url(original)
                        loss_probability.tap()
                        expect(page).to_have_url(re.compile(r"sort=loss_probability"))
                else:
                    expect(bars.first).to_be_visible()
                scroller.evaluate("el => { el.scrollLeft = el.scrollWidth; }")
                expect(cells.last).to_be_in_viewport()
                assert cells.last.evaluate(
                    "el => el.getBoundingClientRect().right <= el.closest('[role=region]').getBoundingClientRect().right + 1"
                )
                fits(page)
            search = page.get_by_role("searchbox", name="Find a demand")
            search.fill("No demand has this name")
            empty = page.locator('.study-list [aria-label="Pages"]').get_by_text(
                "No rows", exact=True
            )
            if width == 390:
                empty.tap()
            else:
                empty.hover()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "No rows match the selection."
            )
            page.keyboard.press("Escape")
            search.fill("")
            expect(
                page.get_by_role("region", name="Demands", exact=True)
            ).to_be_visible()
            open_study_view(page, "Loss")
            coverage = page.locator(".study-map-room [data-tip]").filter(
                has_text=re.compile(r"\d+ of \d+ on the map")
            )
            expect(coverage).to_be_visible()
            if width == 390:
                coverage.tap()
            else:
                coverage.hover()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "it shows the largest participation"
            )
            page.keyboard.press("Escape")
            worst = link(page, re.compile("Open the case with the largest loss")).first
            expect(worst).to_be_visible()
            loss = page.url
            worst.click()
            expect(page.locator(".map-room .wire.failed").first).to_be_visible()
            link(page, "‹ Study").click()
            expect(page).to_have_url(loss)
            delivery_limit(page)
            failure = table(page, re.compile("delivering < 50%"))
            distribution = page.url
            failure.locator("tbody tr:not(.sum) a").first.click()
            cases = table(page, "Cases")
            case = cases.locator('a[href^="#/case?"]').first
            expect(case).to_be_visible()
            tables = page.url
            case.click()
            expect(page.locator(".map-room .wire.failed").first).to_be_visible()
            page.go_back()
            expect(page).to_have_url(tables)
            expect(case).to_be_visible()
            page.go_back()
            expect(page).to_have_url(distribution)
            expect(page.get_by_role("textbox", name="Limit")).to_have_value("50")
            fits(page)
            check_study_tips(page, width=width)
    print("PASS Study to filtered Tables, Case and back at both widths", flush=True)


def check_short_labels(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """The main screens show labels. Their sentences are in tooltips, Help and errors.

    A state word, such as Not recorded, has an explanation that Tab reaches: its own or
    that of its column or row.

    It opens All answers in Results and the comparison of two studies, and shows a refusal.
    It does not see: a sentence of six words or fewer without a full stop, and a question;
    a sentence that " · " or a wide gap parts into short pieces; a text in a CSS variable or
    in a title in single quotes; the text of an image or a canvas; what other presses,
    forms and records show. Texts in CSS and in the attribute
    title are in ui/tests/pages/texts.test.mjs.
    """
    project = root / "short-labels"
    project.mkdir()
    publish_study(entrypoint, project / "study", GROUPED_STUDY)
    # The same study with one more link and fewer failures, to stand beside the first.
    spare = GROUPED_STUDY.replace(
        "    to: {", "    spare: {ends: [d, t], capacity: 4}\n    to: {"
    ).replace("any: 2}", "any: 1}")
    assert spare.count("spare") == 1 and "any: 1}" in spare
    publish_study(entrypoint, project / "spare", spare)
    jobs = []
    for name, text in {"answers": RESULTS_MODEL, "events": TWO_EVENTS_MODEL}.items():
        (project / f"{name}.yaml").write_text(text, encoding="utf-8")
        jobs.append(
            ModelJob(
                name,
                project / f"{name}.yaml",
                project / f"{name}.run.json",
                workers=1,
            )
        )
    for name, done in run_jobs(tuple(jobs)).items():
        assert done.status == "completed", (name, done.reason)
    study = "study?record=study/study.plan.json"
    case = "case?record=events.run.json&question=timed&run=1"
    tables = "xpath=self::*[@data-record='{}' and @data-table='{}']//table"
    answers = "results?record=answers.run.json&question=by-link"
    # The address, and what this screen alone has when it is drawn.
    screens = (
        (answers, "table.losses[aria-label^='Any one link']"),
        ("results?record=events.run.json", "table.losses[aria-label^='Runs']"),
        (f"{case}&tab=nodes", "table[aria-label=Nodes]"),
        (f"{case}&tab=demands", "table[aria-label=Demands]"),
        (f"{case}&tab=path", "table[aria-label='Path over time']"),
        (f"{case}&tab=fib", "table[aria-label='FIB updates']"),
        (f"{case}&tab=loss", "table[aria-label='Lost traffic by demand']"),
        (f"{case}&tab=links", "table[aria-label^='Network links']"),
        (case.replace("case", "run", 1), "table[aria-label='Events over time']"),
        (f"{study}&metrics=all", "table.compare"),
        (f"{study}&tab=cases", "table.study-rows th:has-text('No path')"),
        (f"{study}&tab=demands", "table.study-rows th:has-text('Offered')"),
        (f"{study}&tab=growth", "dl.facts dt:has-text('Added CAPEX')"),
        (f"{study}&tab=distribution", "table[aria-label='Failed elements']"),
        (f"{study}&tab=loss", "table.rows th:has-text('Share of lost traffic')"),
        (
            "tables?record=study/study.plan.json&table=cases",
            tables.format("study/study.plan.json", "cases"),
        ),
        (
            "tables?record=study/study.plan.json&table=demands",
            tables.format("study/study.plan.json", "demands"),
        ),
        ("tables?record=answers.run.json", tables.format("answers.run.json", "cases")),
        ("run", ".empty"),
        ("tables", "p.note"),
    )
    names, words = names_in(project), state_words()
    sentences: dict[str, set[str]] = {}
    unexplained: dict[str, set[str]] = {}

    def left_behind(path: str, status: int, body: str) -> bool:
        # The next screen cancels what the last one still reads.
        return (path, status, error_code(body)) == ("/api/v1/open", 409, "cancelled")

    def look(page: Page, name: str, drawn: str) -> None:
        # On a phone a table keeps its heads without showing them.
        shown = page.locator("section.page:not([hidden])").locator(drawn)
        expect(shown.first).to_be_attached()
        # A second reading can still fill the drawn screen.
        page.wait_for_function(
            """() => {
              const text = document.body.innerText, now = performance.now();
              const busy = /(Reading|Loading|Checking|Building|Comparing)\\b[^\\n]*…/.test(text)
                || document.querySelector("[aria-busy=true]");
              const kept = window.shortLabels;
              if (busy || kept?.text !== text) { window.shortLabels = { text, at: now }; return false; }
              return now - kept.at > 500;
            }""",
            polling=100,
        )
        page.evaluate("delete window.shortLabels")
        for line in long_labels(page, names):
            sentences.setdefault(f"{line['text']} [{line['where']}]", set()).add(name)
        for one in states_on(page, words):
            if not one["by"]:
                state = f"{one['word']} [{one['where']}]"
                unexplained.setdefault(state, set()).add(name)

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"short-labels-{width}",
            project,
            allow_refusal=left_behind,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            for address, drawn in screens:
                screen(page, address)
                look(page, address, drawn)
            screen(page, answers)
            # A question that NetLab refuses says what to write. The other limits are answers.
            strips = page.locator(".page.results .problems")
            expect(strips.first).to_contain_text("must state resolution, the step of")
            expect(strips.last).to_contain_text(re.compile("by-link: .*2 of 4"))
            page.locator("details.answers > summary").click()
            look(page, "All answers", "details.answers[open] table.questions")
            screen(page, f"{study}&versus=spare/study.plan.json")
            differences = page.locator(".study-network-differences details")
            look(page, "Compare with", ".study-network-differences summary")
            differences.locator("summary").click()
            look(page, "Compare with, opened", ".study-network-differences li")
            for file in ("study/study.yaml", "answers.yaml"):
                screen(page, f"model?file={file}")
                expect(page.locator("footer")).to_contain_text("No errors")
                look(page, file, "svg.drawing")
                button(page, "Settings").click()
                look(page, f"{file}, Settings", "div.settings dd")
            # The check sees a sentence on the page, also in pieces, and leaves a tooltip.
            page.evaluate("""() => {
              for (const role of ["note", "tooltip"]) {
                const said = document.createElement("p");
                said.setAttribute("role", role);
                for (const word of ["This", role, "explains", "a value."]) {
                  const piece = document.createElement("span");
                  piece.style.marginRight = ".3em";
                  piece.textContent = word;
                  said.append(piece);
                }
                document.body.append(said);
              }
            }""")
            planted = [line["text"] for line in long_labels(page, names)]
            assert "This note explains a value." in planted, planted
            assert "This tooltip explains a value." not in planted
            # So does the rule for the states: without a reason, with its own, in two
            # pieces, by an arrow in a row, where no key goes in a row and in a line, twice
            # in a line, over two pieces with one reason, and under a head.
            page.evaluate(
                """async word => {
                  const { tip, tipRow } = await import("/static/frame/tips.js");
                  const make = (name, ...inner) => {
                    const one = document.createElement(name);
                    one.append(...inner);
                    return one;
                  };
                  const own = tip(make("p", `${word} 3%`), "Why it is so.");
                  const [first, ...rest] = word.split(" ");
                  const parts = make("p", make("span", first), " ", make("span", rest.join(" ")));
                  const barred = tip(make("span", word), "Nobody comes here.");
                  barred.tabIndex = -1;
                  const beside = tip(make("span", "Loss"), "What is lost.");
                  const row = make("tr", make("td", beside), make("td", barred));
                  const alone = tip(make("span", word), "Nobody comes here.");
                  alone.tabIndex = -1;
                  const line = make("p", tip(make("span", "Loss"), "What is lost."), " ", alone);
                  const twice = make("p", tip(make("span", `${word} 3%`), "Why it is so."), " ", make("span", `${word} 7%`));
                  const across = tip(make("p", make("span", `Loss ${first}`), " ", make("span", `${rest.join(" ")} 3%`)), "Why it is so.");
                  const table = make("table", make("tbody", make("tr", make("td", word))));
                  table.createTHead().append(make("tr", tip(make("th", "Loss"), "What is lost.")));
                  const stops = [tip(make("span", "Loss"), "What is lost."), tip(make("span", word), "Why it is so.")];
                  const arrows = tipRow(make("tr", ...stops.map(one => make("td", one))));
                  document.body.append(make("div", make("p", word), own, parts, make("table", make("tbody", arrows)),
                    make("table", make("tbody", row)), line, twice, across, table));
                }""",
                words[0],
            )
            found = [one["by"] for one in states_on(page, words)][-10:]
            assert found == [
                "",
                "itself",
                "",
                "itself",
                "",
                "",
                "itself",
                "",
                "itself",
                "heading",
            ], found
            # A name of the model is a word of the page where the page does not write names.
            page.evaluate("""() => {
              const said = document.createElement("p");
              said.textContent = "One name of a file is North Campus.yaml";
              document.body.append(said);
            }""")
            assert any(
                line["text"].endswith("North Campus.yaml")
                for line in long_labels(page, (*names, "North Campus.yaml"))
            )
    faults = [
        f"{len(found)} {what}:\n"
        + "\n".join(
            f"{one}: {', '.join(sorted(at)[:3])}" for one, at in sorted(found.items())
        )
        for what, found in (
            ("texts of the pages are not labels", sentences),
            ("states have no explanation that Tab reaches", unexplained),
        )
        if found
    ]
    assert not faults, "\n".join(faults)
    print("PASS the pages show labels and keep sentences in tooltips", flush=True)


def check_table_export(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "table-export", GROUPED_STUDY)
    with workspace(browser, entrypoint, root / "table-export-ui", plan.parent) as page:
        screen(page, f"tables?record={plan.name}&table=cases")
        page.get_by_text("Group by", exact=True).click()
        design = re.compile(r"^design$", re.I)
        page.get_by_role("checkbox", name=design).check()
        expect(page.get_by_text("Group by (1)", exact=True)).to_be_visible()
        column = page.get_by_role("combobox", name="Filter column")
        column.select_option(
            label=column.get_by_role("option", name=design).inner_text()
        )
        field = page.get_by_role("combobox", name="Choose a value")
        large = field.get_by_role("option", name=re.compile(r"^large \("))
        field.select_option(label=large.inner_text())
        button(page, "Apply filter").click()
        expect(
            button(page, re.compile(r"^Remove filter .*design", re.I))
        ).to_be_visible()
        rows = table(page, "Cases").locator("tbody tr")
        expect(rows).to_have_count(1)
        expect(rows.first).to_contain_text("large")
        page.evaluate("""() => {
          const original = URL.createObjectURL;
          URL.createObjectURL = (blob) => {
            if (blob.type.includes("csv")) blob.text().then(text => { window.tableCsv = text; });
            return original.call(URL, blob);
          };
        }""")
        with page.expect_request(
            lambda request: request.method == "POST"
            and request.url.endswith("/screens/table")
            and request.post_data_json.get("format") == "csv"
        ) as requested:
            if isinstance(browser, Browser):
                with page.expect_download() as downloaded:
                    button(page, "CSV").click()
                download_path = root / downloaded.value.suggested_filename
                downloaded.value.save_as(download_path)
            else:
                # Chromium in single-process mode can cancel native file saving.
                button(page, "CSV").click()
        page.wait_for_function("() => typeof window.tableCsv === 'string'")
        exported = page.evaluate("window.tableCsv")
        if isinstance(browser, Browser):
            assert download_path.read_bytes() == exported.encode("utf-8")
        query = requested.value.post_data_json
        # The installed CLI reads the same plan outside the session's file grants.
        for field in ("plan", "plan_revision", "snapshot"):
            query.pop(field, None)
        request_file = root / "table-request.json"
        request_file.write_text(json.dumps(query), encoding="utf-8")
        command = [sys.executable, "-IB", str(entrypoint), "--json", "screens", "table"]
        command.extend(str(record) for record in sorted(plan.parent.glob("*.run.json")))
        command.extend(["--plan", str(plan), "--request", str(request_file)])
        reply = subprocess.run(
            command, cwd=root, capture_output=True, timeout=60, check=True
        )
        assert exported == json.loads(reply.stdout)["data"]["csv"]
        records = list(csv.reader(exported.splitlines()))
        assert len(records) == 2 and "large" in records[1], records
    print(
        "PASS grouped and filtered Cases export the visible variant to CSV", flush=True
    )


def check_tables_filter_cells(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    model = (
        GROUPED_STUDY.replace(
            "demands: '*', failures: cut}",
            "demands: '*', failures: cut, iterations: 17, seed: 12}\n"
            "  exact: {type: placement, demands: '*', failures: cut}",
        )
        .replace("    design:\n", "    label: [Today]\n    design:\n")
        .replace("location: /Denver", "location: /Denver, attrs: {label: $label}")
        .replace("study:\n", "study:\n  placement: placed\n")
        .replace("  baseline: {design: small}\n", "")
    )
    plan = publish_study(entrypoint, root / "table-filter-cells", model)

    def is_table(response: Response, *, export: bool = False) -> bool:
        request = response.request
        return (
            request.method == "POST"
            and request.url.endswith("/screens/table")
            and (request.post_data_json.get("format") == "csv") == export
        )

    with workspace(
        browser,
        entrypoint,
        root / "table-filter-ui",
        plan.parent,
        allow_refusal=lambda path, status, body: path.endswith("/screens/table")
        and error_code(body) == "invalid"
        and "enter a numeric filter value" in body,
    ) as page:
        page.evaluate("""() => {
          const original = URL.createObjectURL;
          URL.createObjectURL = (blob) => {
            if (blob.type.includes("csv")) blob.text().then(text => { window.tableCsv = text; });
            return original.call(URL, blob);
          };
        }""")
        selection = quote(json.dumps({"question": "placed"}))

        def checked_columns(path: str, table_name: str) -> set[str]:
            reads = []

            def read(response: Response) -> None:
                if is_table(response):
                    reads.append(response)

            page.on("response", read)
            screen(page, path)
            grid = table(page, table_name)
            rows = grid.locator("tbody tr")
            expect(grid).to_be_visible()
            expect(button(page, "CSV")).to_be_enabled()
            page.remove_listener("response", read)
            answer = reads[-1].json()
            assert answer["rows"], (table_name, answer["selection"], answer["status"])
            expect(rows).to_have_count(len(answer["rows"]))
            menu = page.get_by_role("combobox", name="Filter column")
            expect(menu).to_be_visible()
            offered = set(
                menu.locator("option").evaluate_all("all => all.map(one => one.value)")
            )
            assert offered
            columns = {meta["key"]: i for i, meta in enumerate(answer["columns"])}
            assert offered <= columns.keys()
            search = page.get_by_role("textbox", name="Filter value")
            for key in sorted(offered):
                index = columns[key]
                # Prefer a failed or measured row. Omit the explanatory second line.
                text = rows.evaluate_all(
                    """(rows, index) => rows.map(row => {
                  const value = row.cells[index].cloneNode(true);
                  value.querySelectorAll("small, [aria-hidden=true]").forEach(node => node.remove());
                  return value.textContent.trim();
                })""",
                    index,
                )
                chosen = next(
                    (i for i, value in enumerate(text) if value and value != "–"), 0
                )
                shown = text[chosen]
                assert shown, (table_name, key, text)
                wanted = answer["rows"][chosen]["id"]
                menu.select_option(key)
                search.fill(shown)
                with page.expect_response(is_table) as reply:
                    button(page, "Apply filter").click()
                result = reply.value.json()
                assert wanted in {row["id"] for row in result["rows"]}, (
                    table_name,
                    key,
                    shown,
                )
                expect(page.locator(".tables-chips")).to_be_visible()
                expect(button(page, "CSV")).to_be_enabled()
                page.evaluate("window.tableCsv = null")
                with page.expect_response(
                    lambda response: is_table(response, export=True)
                ) as exported:
                    button(page, "CSV").click()
                assert (
                    exported.value.request.post_data_json["filters"]
                    == reply.value.request.post_data_json["filters"]
                )
                page.wait_for_function("() => typeof window.tableCsv === 'string'")
                csv_rows = list(
                    csv.DictReader(page.evaluate("window.tableCsv").splitlines())
                )
                assert len(csv_rows) == result["total"], (table_name, key, shown)
                with page.expect_response(is_table):
                    button(page, "Clear filters").click()
                expect(page.locator(".tables-chips")).to_have_count(0)
                expect(grid.locator("tbody tr")).to_have_count(len(answer["rows"]))
            print(
                f"PASS {table_name}: all {len(offered)} offered filters find their displayed row in the page and CSV",
                flush=True,
            )
            return offered

        path = f"tables?record={plan.name}&selection={selection}"
        cases = checked_columns(f"{path}&table=cases", "Cases")
        assert {
            "case",
            "affected",
            "variant",
            "coordinate:design",
            "kind",
            "weight",
            "delivery",
        } <= cases
        demands = checked_columns(f"{path}&table=demands", "Demands")
        assert {"demand", "from", "to", "loss", "hit", "weight", "case"} <= demands
        runs = checked_columns(f"{path}&table=runs", "Runs")
        assert {"row", "area", "offered", "weight"} <= runs
        for grouped in (False, True):
            grouping = "&group=" + quote(json.dumps(["demand"])) if grouped else ""
            screen(page, f"{path}&table=demands{grouping}")
            headings = table(page, "Demands").locator("thead")
            expect(headings.get_by_text("Draws with loss", exact=True)).to_be_visible()
            expect(headings.get_by_text("Draws", exact=True)).to_be_visible()
        expect(headings.get_by_text("Failure", exact=True)).to_have_count(0)
        menu = page.get_by_role("combobox", name="Filter column")
        expect(
            menu.get_by_role("option", name="Draws with loss", exact=True)
        ).to_have_count(1)
        expect(menu.get_by_role("option", name="Failure", exact=True)).to_have_count(1)
        menu.select_option("kind")
        page.get_by_role("textbox", name="Filter value").fill("cut")
        with page.expect_response(is_table) as filtered:
            button(page, "Apply filter").click()
        answer = filtered.value.json()
        assert answer["rows"] and answer["group_by"] == ["demand"]
        expect(page.locator(".tables-chips")).to_contain_text("Failure")
        print("PASS grouped Demands can filter by hidden Failure", flush=True)
        exact = quote(json.dumps({"question": "exact"}))
        screen(page, f"tables?record={plan.name}&selection={exact}&table=demands")
        headings = table(page, "Demands").locator("thead")
        expect(
            headings.get_by_text("Probability weight with loss", exact=True)
        ).to_be_visible()
        expect(headings.get_by_text("Probability weight", exact=True)).to_be_visible()
        screen(page, f"{path}&table=cases")
        expect(table(page, "Cases")).to_be_visible()
        menu.select_option("delivery")
        page.get_by_role("textbox", name="Filter value").fill("abc")
        button(page, "Apply filter").click()
        expect(page.get_by_role("alert")).to_contain_text(
            "enter a numeric filter value"
        )
        print("PASS invalid Delivered filter shows its error", flush=True)
    print(
        "PASS draw counts and probability weights have their own Demands headings",
        flush=True,
    )


def check_later_runs(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "later"
    project.mkdir()
    for name, capacity in (("first.yaml", 10), ("second.yaml", 20)):
        (project / name).write_text(
            FAILED_MODEL.replace("capacity: 10", f"capacity: {capacity}"),
            encoding="utf-8",
        )
    with workspace(browser, entrypoint, root / "later-runs-ui", project) as page:
        run_model(page, "first.yaml")
        failures = table(page, "Any one link (1)")
        link(failures, "A – B").click(timeout=JOB_WAIT)
        link(page, "Links").click()
        button(page, "Compute loads").click()
        loads = table(page, "Links")
        expect(loads.get_by_role("cell", name="Capacity", exact=True)).to_be_visible()
        expect(loads.get_by_role("cell", name="10", exact=True).first).to_be_visible()
        address = page.url
        first = opened_record(page)
        run_model(page, "second.yaml")
        expect(failures).to_be_visible(timeout=JOB_WAIT)
        assert opened_record(page) != first
        page.goto(address, wait_until="domcontentloaded")
        expect(button(page, "first.yaml")).to_have_attribute(
            "title", f"first.yaml\n{first}"
        )
        expect(loads.get_by_role("cell", name="10", exact=True).first).to_be_visible()
        expect(page).to_have_url(address)
    print("PASS a Case and recomputed loads survive a later publication", flush=True)


def check_refused(page: Page, name: str) -> None:
    """The page says why a record cannot be read, and shows nothing of it."""
    main = page.get_by_role("main")
    expect(page.locator("main.opening")).to_have_count(0)
    alert = main.get_by_role("alert")
    expect(alert).to_contain_text("The record is damaged, so run the model again.")
    expect(alert).to_contain_text(name)
    expect(main.get_by_role("button", name="Files")).to_be_visible()
    expect(main.get_by_role("table")).to_have_count(0)
    expect(page.locator(".notice")).to_be_hidden()


def check_changed_and_missing(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "changed", GROUPED_STUDY)
    with workspace(
        browser,
        entrypoint,
        root / "changed-ui",
        plan.parent,
        refusals=("/api/v1/screens/table",),
    ) as page:
        screen(page, f"study?record={plan.name}")
        progress(page, "2 of 2 runs finished")
        address = page.url
        delivery_limit(page)
        failure = table(page, re.compile("delivering < 50%"))
        failure.locator("tbody tr:not(.sum) a").first.click()
        expect(table(page, "Cases").locator("tbody a").first).to_be_visible()
        pinned = page.url
        assert "snapshot=" in pinned
        record = next(plan.parent.rglob("*.run.json"))
        # A readable record from another row cannot stand for this row's answer.
        other = next(path for path in plan.parent.rglob("*.run.json") if path != record)
        record.write_bytes(other.read_bytes())
        page.reload(wait_until="domcontentloaded")
        expect(page).to_have_url(pinned)
        alert = page.get_by_role("main").get_by_role("alert")
        expect(alert).to_contain_text(re.compile("records changed", re.I))
        button(alert, "Reload table").click()
        expect(alert).to_be_hidden()
        expect(table(page, "Cases")).to_be_visible()
        assert "snapshot=" not in page.url
        page.goto(address, wait_until="domcontentloaded")
        progress(page, "1 of 2 runs finished · 1 different record")
        expect(page).to_have_url(address)
        left = page.locator("section.left")
        reason = left.get_by_text("Different record", exact=True)
        expect(reason).to_be_visible()
        reason.evaluate("node => node.scrollIntoView({block: 'center'})")
        reason.click()
        expect(page.get_by_role("tooltip")).to_contain_text(
            "The record is not the one that the study saved"
        )
        record.unlink()
        open_study_view(page, "Tables")
        page.get_by_text("Missing results (1)", exact=True).click()
        missing = page.locator(".tables-missing li")
        expect(missing).to_have_text(
            f"{record.name.removesuffix('.run.json')} · Not recorded"
        )
        missing.get_by_text("Not recorded", exact=True).click()
        expect(page.get_by_role("tooltip")).to_have_text(
            f"Record not found at {record}."
        )
        expect(table(page, "Cases").locator("tbody a").first).to_be_visible()
    print(
        "PASS changed and missing records are reported beside usable rows", flush=True
    )

    kept = root / "damaged" / "one.run.json"
    kept.parent.mkdir()
    checked = next(plan.parent.rglob("*.run.json")).read_bytes()
    kept.write_bytes(checked)

    def damaged(path: str, status: int, body: str) -> bool:
        return status == 400 and "record-damaged" in body

    with workspace(
        browser,
        entrypoint,
        root / "damaged-ui",
        kept.parent,
        allow_refusal=damaged,
    ) as page:
        for width in WIDTHS:
            page.set_viewport_size({"width": width, "height": 844})
            kept.write_bytes(checked)
            open_file(page, kept.name)
            main = page.get_by_role("main")
            failures = main.get_by_role("table", name=re.compile("^Failures"))
            expect(failures).to_be_visible()
            kept.write_text("{", encoding="utf-8")
            address = page.url
            # The table of the readable file does not stay under the refusal of this one.
            for step in (
                failures.locator("tbody a").first.click,
                partial(page.evaluate, "url => { location.href = url; }", address),
            ):
                with page.expect_response(lambda one: one.status == 400):
                    step()
                check_refused(page, kept.name)
            open_file(page, kept.name)
            expect(page.get_by_role("menu", name="Files")).to_have_count(0)
            check_refused(page, kept.name)
            kept.write_bytes(checked)
            open_file(page, kept.name)
            expect(failures).to_be_visible()
            expect(main.get_by_role("alert")).to_have_count(0)
            print(
                f"PASS a damaged record takes its old table away at {width} px",
                flush=True,
            )


def check_results_return(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    from netlab_ui.examples import make_example

    project = root / "results-return"
    project.mkdir()
    example = make_example("static-timed-cut", project)
    assert run_jobs(example.jobs)["rerouted"].status == "completed"
    study = "study?record=rerouted.run.json"
    refused = f"{study}&" + urlencode({"variant": '["str","shared"]', "tab": "growth"})
    reason = "The study has no such variants to compare"
    late_reason = "The readers could not finish the distribution"
    ready = publish_study(entrypoint, root / "results-return-ready", mixed_study())
    ready_run = min(ready.parent.glob("*.run.json"))
    timed = publish_study(entrypoint, root / "results-return-timed", OUTAGE_STUDY)
    record = min(timed.parent.glob("*.run.json"))

    def hold_read(page: Page, part: str, view: str | None = None) -> None:
        page.evaluate(
            """([part, view]) => {
              const send = window.fetch;
              delete window.heldRead;
              window.fetch = (url, options) => {
                if (new URL(url, location.href).pathname !== '/api/v1/screens/' + part) return send(url, options);
                if (view && JSON.parse(options.body).view !== view) return send(url, options);
                window.fetch = send;
                const signal = window.heldRead = options.signal;
                return new Promise((resolve, reject) => {
                  signal.addEventListener('abort', () => reject(signal.reason), { once: true });
                });
              };
            }""",
            [part, view],
        )

    def resume_read(page: Page) -> None:
        page.wait_for_function("() => Boolean(window.heldRead)")
        address = "#" + urlsplit(page.url).fragment
        header = page.locator("header")
        link(header, "Model").click()
        page.wait_for_function("() => window.heldRead.aborted")
        results = link(header, "Results")
        expect(results).to_have_attribute("href", address)
        results.click()
        expect(page).to_have_url(re.compile(re.escape(address) + "$"))

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"results-return-{width}",
            project,
            address=f"/#/{refused}",
            allow_refusal=lambda path, status, body: path.endswith("/variants")
            and status == 400
            and reason in body,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            header = page.locator("header")
            model, results = link(header, "Model"), link(header, "Results")
            network = page.get_by_role("group", name="Network", exact=True)
            alert = page.get_by_role("main").get_by_role("alert")
            expect(alert).to_have_text(reason)
            model.click()
            # Once it was open, the tab Model leads to this model also from a missing run.
            expect(network).to_be_visible()
            fallback = "#/results?file=rerouted.yaml"
            expect(results).to_have_attribute("href", fallback)
            with page.expect_request("**/api/v1/results") as listed:
                results.click()
            assert listed.value.post_data_json["model"] == "rerouted.yaml"

            screen(page, f"{study}&tab=overview")
            expect(page.locator(".study-overview-table")).to_be_visible()
            good = "#" + urlsplit(page.url).fragment
            expect(results).to_have_attribute("href", good)
            screen(page, refused)
            expect(alert).to_have_text(reason)
            model.click()
            expect(results).to_have_attribute("href", good)
            results.click()
            expect(page.locator(".study-overview-table")).to_be_visible()
            expect(page).to_have_url(re.compile(re.escape(good) + "$"))

            page.go_back()
            expect(results).to_have_attribute("href", good)
            page.go_back()
            expect(alert).to_have_text(reason)
            page.go_forward()
            expect(results).to_have_attribute("href", good)
            page.go_forward()
            expect(page.locator(".study-overview-table")).to_be_visible()
            expect(page).to_have_url(re.compile(re.escape(good) + "$"))

            screen(page, "run?record=missing.run.json")
            expect(alert).to_contain_text("The file missing.run.json is missing")
            model.click()
            expect(network).to_be_visible()
            expect(results).to_have_attribute("href", good)

            hold_read(page, "variants")
            screen(page, refused)
            resume_read(page)
            expect(alert).to_have_text(reason)
            model.click()
            expect(results).to_have_attribute("href", fallback)
        print(
            f"PASS Results returns after refused and unfinished reads at {width} px",
            flush=True,
        )

        with workspace(
            browser,
            entrypoint,
            root / f"ready-return-{width}",
            ready.parent,
            refusals=("/api/v1/screens/study",),
            allow_refusal=lambda path, status, body: path.endswith("/variants")
            and status == 400
            and reason in body,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            header = page.locator("header")
            model, results = link(header, "Model"), link(header, "Results")
            hold_read(page, "study")
            screen(page, f"study?record={ready.name}&tab=distribution")
            progress(page, "9 of 9 runs finished")
            expect(page.get_by_text("Reading the cases", exact=True)).to_be_visible()
            resume_read(page)
            limit = page.get_by_role("textbox", name="Limit", exact=True)
            expect(limit).to_be_visible()

            screen(page, f"study?record={ready.name}&tab=overview&metrics=all")
            expect(page.locator(".study-overview-table")).to_be_visible()
            overview = "#" + urlsplit(page.url).fragment
            page.route(
                "**/api/v1/screens/study",
                lambda route: route.fulfill(
                    status=400,
                    json={"error": {"code": "invalid", "message": late_reason}},
                ),
                times=1,
            )
            open_study_view(page, "Distribution")
            expect(page.get_by_role("main").get_by_role("alert")).to_have_text(
                late_reason
            )
            progress(page, "9 of 9 runs finished")
            model.click()
            expect(results).to_have_attribute("href", overview)
            results.click()
            expect(page.locator(".study-overview-table")).to_be_visible()
            redirect = urlencode(
                {
                    "record": ready_run.name,
                    "variant": '["str","shared"]',
                    "tab": "growth",
                }
            )
            screen(page, f"study?{redirect}")
            expect(page.get_by_role("main").get_by_role("alert")).to_have_text(reason)
            assert opened_record(page) == ready.name
            model.click()
            expect(results).to_have_attribute("href", overview)
            results.click()
            expect(page).to_have_url(re.compile(re.escape(overview) + "$"))
            expect(page.locator(".study-overview-table")).to_be_visible()
        print(
            f"PASS Results returns while a finished study is read and restores Overview after a late refusal at {width} px",
            flush=True,
        )

        with workspace(
            browser, entrypoint, root / f"record-return-{width}", timed.parent
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            events = table(page, "Events over time")
            hold_read(page, "record", "record_map")
            screen(page, f"run?record={record.name}")
            expect(events).to_be_visible()
            resume_read(page)
            expect(events).to_be_visible()
            expect(page.locator("footer.status")).not_to_contain_text("Loading")

            hold_read(page, "record", "failure_moment")
            link(events, "A – B · wire down").click()
            resume_read(page)
            expect(page.locator(".map-room .many")).to_be_visible()

            hold_read(page, "table")
            screen(page, f"tables?record={timed.name}&table=runs")
            resume_read(page)
            expect(page.locator(".tables-content table")).to_be_visible()

            hold_read(page, "variants")
            screen(page, f"results?record={timed.name}")
            resume_read(page)
            expect(link(page.get_by_role("main"), "Study")).to_be_visible()
        print(
            f"PASS Results returns to Run, Case, Tables and the results list while reading at {width} px",
            flush=True,
        )

        live = root / f"results-return-live-{width}"
        live.mkdir()
        source = mixed_study().replace("11, 12, 13]", "11, 12, 13, 14, 15, 16, 17, 18]")
        source = source.replace("iterations: 19", "iterations: $draws")
        # The runs of the last design end only with Stop, however fast the others are.
        for price, draws in ((5, 12000), (30, 12000), (10, 1000000000)):
            assert source.count(f"price: {price}}}") == 1
            source = source.replace(
                f"price: {price}}}", f"price: {price}, draws: {draws}}}"
            )
        (live / "study.yaml").write_text(source, encoding="utf-8")
        with workspace(
            browser, entrypoint, root / f"live-return-{width}", live
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            header = page.locator("header")
            model, results = link(header, "Model"), link(header, "Results")
            model_file(page, "study.yaml")
            button(page, "Run 24").click()
            tabs = page.locator('.page.study:not([hidden]) nav[data-running="true"]')
            expect(tabs).to_have_attribute(
                "data-completed", re.compile(r"^[1-9]\d*$"), timeout=JOB_WAIT
            )
            link(tabs, "Cases").click()
            expect(tabs.locator('[aria-current="true"]')).to_have_text("Cases")
            expect(page.locator("footer.status")).not_to_contain_text("Loading")
            cases = "#" + urlsplit(page.url).fragment
            assert "&tab=cases" in cases and opened_record(page).endswith(".run.json")

            model.click()
            expect(results).to_have_attribute("href", cases)
            results.click()
            expect(page).to_have_url(re.compile(re.escape(cases) + "$"))
            expect(tabs.locator('[aria-current="true"]')).to_have_text("Cases")
            expect(tabs).to_have_attribute("data-completed", re.compile(r"^[1-9]\d*$"))
            stop = header.locator("[data-action=stop]")
            stop.click()
            expect(stop).to_have_count(0, timeout=JOB_WAIT)
        print(
            f"PASS Results returns to Cases while the study runs at {width} px",
            flush=True,
        )


def check_record_status(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    model = """\
network:
  nodes: {a: {}, b: {}}
  links:
    ab: {ends: [a, b], capacity: 10}
"""
    questions = """\
domains:
  all: {nodes: '**', forwarding: {routing: shortest_paths}}
demands:
  load: {source: a, destination: b, rate: 1}
questions:
  placed: {type: placement, demands: load}
"""
    pending: list[Route] = []

    def hold_job(route: Route) -> None:
        pending.append(route)

    message = "link 'ab' capacity must be a nonnegative number"
    for width in (1280, 390):
        project = root / f"record-status-{width}"
        project.mkdir()
        for name, body, status, timeout in (
            ("bad", model.replace("capacity: 10", "capacity: -1"), "refused", None),
            ("slow", model, "timeout", 0.00001),
            ("empty", model, "completed", None),
        ):
            source = project / f"{name}.yaml"
            source.write_text(body, encoding="utf-8")
            output = project / f"{name}.run.json"
            result = run_jobs(
                (ModelJob(name, source, output, workers=1, timeout=timeout),)
            )
            assert result[name].status == status, result[name].reason
        source = project / "solve.yaml"
        source.write_text(
            "units: {rate: Gb/s, time: s}\n"
            + model.replace("capacity: 10", "capacity: 10, delay: 0")
            + questions
            + "  moving: {type: loss_over_time, demands: load, failures: loss, horizon: 20}\n"
            + "failures:\n  loss: {links: ab}\n",
            encoding="utf-8",
        )
        report = {
            "metrics": ["delivered"],
            "placement": "placed",
            "axis": "choice",
            "baseline": "good",
        }
        jobs = [
            ModelJob(
                name,
                project / f"{name}.yaml",
                project / "study" / f"{name}.run.json",
                workers=1,
                coordinates={"choice": name},
                **readings(report),
            )
            for name in ("bad", "empty")
        ]
        jobs.append(
            ModelJob(
                "good",
                source,
                project / "study" / "good.run.json",
                workers=1,
                coordinates={"choice": "good"},
                names=("placed",),
                **readings(report),
            )
        )
        jobs.extend(
            ModelJob(
                name,
                project / "slow.yaml",
                project / "study" / f"{name}.run.json",
                workers=1,
                timeout=0.00001,
                coordinates={"choice": name},
                **readings(report),
            )
            for name in ("slow-east", "slow-west")
        )
        (project / "study").mkdir()
        batch = run_jobs(jobs, report=report)
        assert batch.study and batch["bad"].status == "refused"
        assert batch["empty"].status == "completed"
        write_plan(project / "study" / "batch.plan.json", batch.study)
        with workspace(
            browser,
            entrypoint,
            project / "browser",
            project,
            refusals=("/api/v1/preview/drawing",) * 2,
            address="/",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            address = page.url.partition("#")[0]
            requested: list[str] = []
            page.on(
                "request",
                lambda request, seen=requested: seen.append(urlsplit(request.url).path),
            )
            for name, status, detail in (
                ("bad", "Run refused", message),
                ("slow", "Run timed out", "Row exceeded its 1e-05 s limit"),
                ("empty", "No questions", "Add a question"),
            ):
                for screen in ("results", "case", "run", "study", "tables"):
                    query = {"record": f"{name}.run.json"}
                    if screen == "case" and name != "slow":
                        query["question"] = "placed"
                    requested.clear()
                    page.goto(f"{address}#/{screen}?{urlencode(query)}")
                    shown = page.locator(
                        f"section.page.{screen}:not([hidden]) .run-status-notice"
                    )
                    expect(shown.get_by_text(status, exact=True)).to_be_visible()
                    expect(shown).to_contain_text(detail)
                    assert not {
                        "/api/v1/screens/run",
                        "/api/v1/screens/variants",
                    }.intersection(requested)
                    if screen == "results":
                        expect(
                            page.get_by_role("table", name="Questions")
                        ).to_have_count(0)
                if name == "bad":
                    expect(shown).to_contain_text("line at the time of the run")
                    with page.expect_response(
                        lambda response: urlsplit(response.url).path
                        == "/api/v1/preview/drawing"
                        and response.status == 400
                    ):
                        shown.get_by_role("link", name="bad.yaml, line 4").click()
                    text = page.locator(".cm-content")
                    expect(text).to_be_focused()
                    # The line is shown once, and what follows leaves the cursor alone.
                    expect(page).to_have_url(
                        re.compile(r"#/model\?file=bad\.yaml&left=yaml$")
                    )
                    selected = page.evaluate(
                        "getSelection().anchorNode.parentElement.closest('.cm-line')?.textContent"
                    )
                    assert selected and "capacity: -1" in selected, selected
                    if width == 390:
                        page.get_by_role("link", name="Model", exact=True).click()
                    button(page, "Diagram").click()
                    expect(page).to_have_url(re.compile("view=diagram"))
                    expect(text).not_to_be_focused()
                if name == "empty":
                    link = shown.get_by_role("link", name="Add a question")
                    add = page.locator('[data-section="questions"] .plus')
                    link.click()
                    expect(add).to_be_focused()
                    # The model is open now, and the link leads there again.
                    page.go_back()
                    link.click()
                    expect(add).to_be_focused()
                    expect(page).to_have_url(
                        re.compile(r"#/model\?file=empty\.yaml&left=outline$")
                    )
                    add.click()
                    form = page.locator(".model .side input:focus")
                    # The question names a demand, and the model has none yet.
                    with page.expect_response(
                        lambda response: urlsplit(response.url).path
                        == "/api/v1/preview/drawing"
                        and response.status == 400
                    ):
                        page.get_by_role(
                            "menuitem", name="Lost traffic", exact=True
                        ).click()
                    expect(page).to_have_url(re.compile("select=.*questions"))
                    # The answer to the new text must not take the focus away.
                    expect(page.get_by_text("1 error", exact=True)).to_be_visible()
                    expect(form).to_be_visible()
                    button(page, "Undo").click()
                    expect(page.locator("header [data-action=undo]")).to_be_disabled()
            for screen in ("study", "tables"):
                page.goto(f"{address}#/{screen}?record=study/batch.plan.json")
                notices = page.locator(
                    f"section.page.{screen}:not([hidden]) .run-status-notice"
                )
                refused = notices.filter(has_text="Run refused")
                expect(refused).to_contain_text(message)
                expect(
                    refused.get_by_role("link", name="bad.yaml, line 4")
                ).to_be_visible()
                expect(notices.filter(has_text="No questions")).to_contain_text(
                    "Add a question"
                )
                timed_out = notices.filter(has_text="Run timed out")
                expect(timed_out).to_have_count(1)
                expect(timed_out).to_contain_text("slow-east, slow-west")
                if screen == "tables":
                    missing = page.locator(".tables-missing")
                    missing.locator("summary").click()
                    reason = missing.locator("li").filter(
                        has_text="slow-east, slow-west"
                    )
                    expect(reason).to_have_count(1)
                    reason.locator("[data-tip]").click()
                    expect(page.get_by_role("tooltip")).to_have_text(
                        "Row exceeded its 1e-05 s limit"
                    )
            page.goto(f"{address}#/model?file=solve.yaml")
            start = page.get_by_role("button", name="Run", exact=True)
            expect(start).to_be_enabled()
            start.click()
            results = page.locator("section.page.results:not([hidden])")
            expect(
                results.locator(".problems").filter(has_text="moving")
            ).to_contain_text("Write detection_time on 'a'", timeout=JOB_WAIT)
            solved = parse_qs(urlsplit(page.url).fragment.partition("?")[2])
            for selection in ({"question": "moving"}, {}):
                selected = urlencode({"record": solved["record"][0], **selection})
                page.goto(f"{address}#/run?{selected}")
                question_notice = page.locator(
                    "section.page.run:not([hidden]) .run-status-notice"
                )
                expect(question_notice.get_by_role("status")).to_have_text(
                    "Question refused"
                )
                expect(question_notice).to_contain_text("Write detection_time on 'a'")
            page.goto(f"{address}#/model?file=solve.yaml")
            page.get_by_role("button", name="Run options").click()
            page.get_by_label("Time limit of one run").fill("0.00001")
            page.get_by_role("button", name="Use", exact=True).click()
            start.click()
            expect(results.locator(".run-status-notice")).to_contain_text(
                "Run timed out", timeout=JOB_WAIT
            )
            page.goto(f"{address}#/model?file=solve.yaml")
            page.get_by_role("button", name="Run options").click()
            page.get_by_label("Time limit of one run").fill("")
            page.get_by_role("checkbox", name="moving", exact=True).uncheck()
            page.get_by_role("button", name="Use", exact=True).click()
            jobs_url = "**/api/v1/jobs"
            end = give_to(page, jobs_url, hold_job)
            start.click()
            for _ in range(WAIT // 50):
                if pending:
                    break
                page.wait_for_timeout(50)
            assert len(pending) == 1
            page.goto(f"{address}#/results")
            request = pending.pop()
            body = request.request.post_data_json
            assert "time_outputs" not in body["model"]["settings"]
            body["model"]["settings"]["time_outputs"] = {
                "delivery": True,
                "tables_at": [],
            }
            request.continue_(post_data=body)
            end()
            banner = page.locator("div.notice")
            expect(banner).to_contain_text("solve · Refused", timeout=JOB_WAIT)
            banner.get_by_role("button", name="Open the results").click()
            refusal = results.locator(".run-status-notice")
            expect(refusal.get_by_role("status")).to_have_text(
                "Run refused", timeout=JOB_WAIT
            )
            expect(refusal).to_contain_text(
                "Delivery and loads over time come only from a loss_over_time question"
            )
            print(
                f"PASS notices on all five pages, study rows and live solves at {width} px",
                flush=True,
            )


def check_held_run(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "held"
    project.mkdir()
    (project / "held.yaml").write_text(HELD_STUDY, encoding="utf-8")
    with workspace(browser, entrypoint, root / "held-ui", project) as page:
        model_file(page, "held.yaml")
        button(page, "Run options").click()
        options = page.get_by_role("dialog", name="Run options")
        options.get_by_role("textbox", name="Time limit of one run").fill("20")
        button(options, "Use").click()
        with page.expect_response("**/api/v1/jobs") as response:
            button(page, "Run 3").click()
        assert response.value.ok
        expect(page).to_have_url(
            re.compile(r"#/study\?record=.*\.run\.json"), timeout=JOB_WAIT
        )
        expect(page.get_by_role("status", name="Progress", exact=True)).to_have_text(
            re.compile(r"[12] of 3 runs finished"), timeout=JOB_WAIT
        )
        expect(page.locator("header [data-action=stop]")).to_be_enabled()
        expect(page.locator("header").get_by_role("timer")).to_have_text(
            re.compile(r"[1-9]\d* s")
        )
        open_study_view(page, "Tables")
        cases = table(page, "Cases")
        case = cases.locator('a[href^="#/case?"]').last
        expect(case).to_be_visible()
        expect(
            page.get_by_text(re.compile(r"Missing results \([12]\)"))
        ).to_be_visible()
        expect(button(page, "CSV")).to_be_disabled()
        column = page.get_by_role("combobox", name="Filter column")
        column.select_option(
            label=column.get_by_role("option", name="Delivery", exact=True).inner_text()
        )
        page.get_by_role("textbox", name="Filter value").fill("<100%")
        button(page, "Apply filter").click()
        expect(
            button(page, re.compile(r"^Remove filter .*Delivery", re.I))
        ).to_be_visible()
        address = page.url
        assert opened_record(page).endswith(".run.json") and "snapshot" not in address
        case.click()
        expect(page.locator(".map-room .wire.failed").first).to_be_visible()
        page.go_back()
        expect(page).to_have_url(address)
        expect(case).to_be_visible()
        expect(page).to_have_url(
            re.compile(r"#/tables\?record=[^&]*/plan\.json"), timeout=JOB_WAIT
        )
        expect(
            button(page, re.compile(r"^Remove filter .*Delivery", re.I))
        ).to_be_visible()
        expect(case).to_be_visible()
        expect(button(page, "CSV")).to_be_enabled()
        page.get_by_text("Missing results (1)", exact=True).click()
        expect(page.locator(".tables-missing li")).to_have_count(1)
        screen(page, f"study?record={opened_record(page)}")
        progress(page, "3 of 3 runs finished · 1 timed out")
        reason = page.locator("section.left").get_by_text("Run timed out", exact=True)
        tooltip = page.get_by_role("tooltip")

        def explained() -> bool:
            # The room of the map comes in above it and moves the row from under the mouse.
            page.mouse.move(0, 0)
            reason.hover()
            page.wait_for_timeout(500)
            return tooltip.count() == 1

        wait_until(page, explained)
        expect(tooltip).to_contain_text("Row exceeded its 20 s limit")
    print("PASS Tables and Case follow a running study and keep its filter", flush=True)


def wait_until(page: Page, done: Callable[[], object]) -> None:
    for _ in range(WAIT // 100):
        if done():
            return
        page.wait_for_timeout(100)
    raise AssertionError(f"it did not happen in {WAIT // 1000} seconds")


@contextmanager
def held_answers(page: Page, address: str | re.Pattern[str]) -> Iterator[list[Route]]:
    """Keep the requests to an address without an answer until the block ends."""
    held: list[Route] = []
    holding = True

    def hold(route: Route) -> None:
        if holding:
            held.append(route)
        else:
            route.continue_()

    page.route(address, hold)
    yield held
    assert held, f"nobody asked for {address}"
    holding = False
    for route in held:
        route.continue_()


def check_study_redraw(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """What comes late draws nothing that is there again and moves nothing that a person has set."""
    project = root / "redraw"
    before = publish_comparison_studies(entrypoint, project)
    late = re.compile(r"/api/v1/screens/(model-differences|record)$")
    with workspace(browser, entrypoint, root / "redraw-390", project) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        page.evaluate(
            """() => {
                window.tables = new Set();
                new MutationObserver(() => {
                    const table = document.querySelector(".study-overview-table table");
                    if (table) window.tables.add(table);
                }).observe(document, { childList: true, subtree: true });
            }"""
        )
        room = page.locator(".study-overview-table")
        with held_answers(page, late) as held:
            screen(page, f"study?record={before}&question=west&failures=mix&seed=12")
            progress(page, "9 of 9 runs finished")
            cell = room.locator("tbody .value[data-tip]").nth(4)
            cell.focus()
            room.evaluate("el => { el.scrollLeft = 60; }")
            focused = cell.element_handle()
            wait_until(page, lambda: len(held) > 1)
        expect(page.locator(".study-map-room")).to_be_visible()
        page.wait_for_load_state("networkidle")
        assert room.evaluate("el => el.scrollLeft") == 60
        assert focused.evaluate("el => el === document.activeElement")
        assert page.evaluate("window.tables.size") == 1

        # More metrics draws the table at once, and the same answer then comes again. The table and the place
        # that a person has scrolled it to stay, also when the cell with the focus is out of sight there.
        metrics = page.locator("[data-action=metrics]")
        with held_answers(page, "**/api/v1/screens/variants") as held:
            metrics.press("Enter")
            expect(metrics).to_have_attribute("aria-expanded", "true")
            wait_until(page, lambda: len(held) > 0)
            row = room.locator("tbody tr:has(.value[data-tip])").first
            last = row.locator(".value[data-tip]").last
            last.evaluate("el => el.focus({ preventScroll: true })")
            room.evaluate("el => { el.scrollLeft = 0; }")
            assert last.evaluate(
                """el => el.matches(":focus-visible") && el.getBoundingClientRect().right
                  > el.closest(".study-overview-table").getBoundingClientRect().right"""
            )
            shown = room.locator("table").element_handle()
            focused = last.element_handle()
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(500)
        assert shown.evaluate("el => el.isConnected")
        assert focused.evaluate("el => el === document.activeElement")
        assert room.evaluate("el => el.scrollLeft") == 0
        room.evaluate("el => { el.scrollLeft = 60; }")

        # The numbers of the other study change the table. It stays where it was, and so does what is open.
        page.get_by_role("combobox", name="Compare with").select_option(
            value="after/study.plan.json"
        )
        expect(room.locator(".beside").first).to_be_visible()
        assert room.evaluate("el => el.scrollLeft") == 60
        choice = page.get_by_role("combobox", name="Its question")
        choice.select_option(label="west · gone")
        details = page.locator(".study-network-differences details")
        details.locator("summary").click()
        page.get_by_role("combobox", name="Its variant").select_option(index=1)
        progress(page, "9 of 9 runs finished")
        page.wait_for_load_state("networkidle")
        expect(details).to_have_attribute("open", "")
        assert room.evaluate("el => el.scrollLeft") == 60
    print(
        "PASS late names and the map leave the table, its scroll, the focus and what is open",
        flush=True,
    )


def mixed_study() -> str:
    return Path(__file__).with_name("study-mixed.yaml").read_text(encoding="utf-8")


def different_limits_study() -> str:
    return (
        mixed_study()
        .replace("max_loss_ratio: 0.3", "max_loss_ratio: $lim")
        .replace("cap: 3, price: 5}", "cap: 3, price: 5, lim: 0.95}")
        .replace("cap: 8, price: 30}", "cap: 8, price: 30, lim: 0.95}")
        .replace("cap: 2, price: 10}", "cap: 2, price: 10, lim: 0.15}")
    )


def publish_comparison_studies(
    entrypoint: Path, root: Path, *, reliable_level: str = "0.99"
) -> Path:
    root.mkdir()
    source = (
        different_limits_study()
        .replace("failures: mix,", "failures: [gone, mix],")
        .replace("  placement: west\n", "  placement: west\n  failure_study: mix\n")
        .replace("reliable_bw_level: 0.99", f"reliable_bw_level: {reliable_level}")
    )
    before = publish_study(entrypoint, root / "before", source)
    publish_study(entrypoint, root / "after", source.replace("price: 30", "price: 40"))
    return before.relative_to(root)


def check_study_comparison_scope(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "comparison-scope"
    before = publish_comparison_studies(entrypoint, project)
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"scope-{width}", project, touch=width == 390
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            screen(page, f"study?record={before}&question=west&failures=gone&seed=12")
            progress(page, "9 of 9 runs finished")
            page.get_by_role("combobox", name="Compare with").select_option(
                value="after/study.plan.json"
            )
            other = page.locator(".other-study")
            compare = page.locator(".study-versus")
            choices = compare.get_by_role("combobox", name="Its question")
            expect(compare.get_by_role("combobox", name="Its variant")).to_be_visible()
            headings = page.locator(".overview h2").first
            expect(headings).to_contain_text("Available bandwidth")
            expect(choices.locator("option:checked")).to_have_text("west · gone")
            violation = '[data-metric="draw_losses.violation_rate"]'
            rate = '[data-metric="cost_power.cost_per_healthy_delivery"]'
            cedar = page.locator(
                '.paired-answers table[aria-label="design Cedar · seed 12"]'
            ).filter(has_text="Worst")
            expect(cedar).to_contain_text("6 Gb/s")
            expect(other.locator(violation)).to_have_count(0)
            expect(other.locator(rate)).to_have_count(0)
            beside_curves = page.locator(".overview .availability path.curve.other")
            choices.select_option(label="west · mix")
            expect(other.locator("h2").first).to_contain_text("west · mix")
            expect(
                other.locator(violation)
                .filter(has_text=re.compile(r"21\.0[45]|21\.1"))
                .first
            ).to_be_visible()
            expect(other.locator(rate).filter(has_text="39").first).to_be_visible()
            expect(page.locator(".paired-answers")).to_have_count(0)
            expect(beside_curves).to_have_count(3)
            comparison_status = page.locator(".study-network-differences").get_by_role(
                "status"
            )
            expect(comparison_status).to_contain_text("Failures differ")
            expect(comparison_status).to_contain_text("capex of 1 component")
            hint = compare.locator(".compare-with-label")
            hint.evaluate("node => node.scrollIntoView({block: 'center'})")
            if width == 390:
                hint.tap()
            else:
                hint.hover()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "Each reading describes the network, failures and sample of its run."
            )
            page.go_back()
            expect(choices.locator("option:checked")).to_have_text("west · gone")
            expect(cedar).to_contain_text("6 Gb/s")
            expect(other.locator(violation)).to_have_count(0)
    print(
        "PASS Compare with keeps both question and failure study through Back",
        flush=True,
    )


def check_study_comparison_labels(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "comparison-labels"
    before = publish_comparison_studies(entrypoint, project, reliable_level="0.635")
    with workspace(browser, entrypoint, root / "labels-390", project) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        screen(page, f"study?record={before}&question=west&failures=mix&seed=12")
        progress(page, "9 of 9 runs finished")
        compare = page.get_by_role("combobox", name="Compare with", exact=True)
        expect(compare.locator("option:checked")).to_have_text("Choose a run")
        pager = page.get_by_role("button", name="Variants 1–2 of 3 ›", exact=True)
        third = page.locator(".study-overview-table thead").get_by_role(
            "button", name="design Oak", exact=True
        )
        expect(pager).to_be_visible()
        expect(third).not_to_be_in_viewport()
        address = page.url
        pager.press("Enter")
        expect(third).to_be_in_viewport(ratio=0.99)
        expect(page).to_have_url(address)
        back = page.get_by_role("button", name="‹ Variants 2–3 of 3", exact=True)
        back.press("Enter")
        expect(pager).to_be_visible()
        expect(third).not_to_be_in_viewport()
        records, maps = "**/api/v1/screens/record", []

        def hold_map(route: Route) -> None:
            if route.request.post_data_json.get("view") == "record_map":
                maps.append(route)
            else:
                route.continue_()

        end = give_to(page, records, hold_map)
        page.get_by_role("combobox", name="Compare with").select_option(
            value="after/study.plan.json"
        )
        table = page.locator(".study-overview-table table")
        loss = table.locator('[data-metric="draw_losses.lost_volume_ratio"]')
        price = table.locator('[data-metric="cost_power.cost_per_healthy_delivery"]')
        expect(loss.locator("th")).to_contain_text("Lost traffic")
        expect(price.locator("th")).to_contain_text("CAPEX/(Gb/s)")
        for index, design in enumerate(("Pine", "Cedar", "Oak")):
            expect(table.locator("thead th").nth(index + 1)).to_contain_text(design)
            expect(loss.locator("td").nth(index).locator(".beside")).to_contain_text(
                "vs"
            )
            expect(
                price.locator("td").nth(index).locator(".beside[data-tip]")
            ).to_contain_text("vs")
        # The numbers of both studies stand there before the map of the first one has come.
        drawing = page.locator(".study-map-room")
        assert maps, "nobody asked for the map"
        expect(drawing).to_have_count(0)
        for route in maps:
            route.continue_()
        expect(drawing).to_be_visible()
        end()
        button(page, "More metrics").click()
        all_read(page)
        for label, explanation in (
            ("Worst loss share", "The greatest share of its offered traffic"),
            ("Delivery in 90% of draws", "Draws that offer nothing do not count."),
            ("Cost per BW@63.5%", "at least 63.5% of cases still deliver"),
            ("Power per BW@63.5%", "at least 63.5% of cases still deliver"),
        ):
            name = table.get_by_text(label, exact=True)
            name.evaluate("node => node.scrollIntoView({block: 'center'})")
            name.click()
            expect(page.get_by_role("tooltip")).to_contain_text(explanation)
            page.keyboard.press("Escape")
    print(
        "PASS each design in compact Compare with keeps names, units and tooltips",
        flush=True,
    )


def check_study_comparison_explanations(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "comparison-explanations"
    project.mkdir()
    before = publish_study(entrypoint, project / "before", GROUPED_STUDY)
    publish_study(entrypoint, project / "after", GROUPED_STUDY)
    with workspace(
        browser, entrypoint, root / "explanations-390", project, touch=True
    ) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        screen(page, f"study?record={before.relative_to(project)}")
        variants_url = "**/api/v1/screens/variants"

        def explain_comparison(route: Route) -> None:
            response = route.fetch()
            answer = response.json()
            answer["load_comparison"] = {
                "status": "different",
                "pairs": {"total": 3, "different": 1, "unknown": 2},
                "text": "at different offered loads in 1 of 3 pairs: small 10 Gb/s, large 12 Gb/s; offered loads unknown in 2 of 3 pairs",
            }
            if answer["availability"]:
                answer["availability"][0]["error"] = 0.00123
            if other := answer.get("other"):
                other["scope_reason"] = "The questions have different types."
                other["reading_notes"] = [
                    "The readings cover different cases or times."
                ]
                rounding = {
                    "quantum": [
                        {"exact": "1/4", "unit": "Gb/s"},
                        {"exact": "1/2", "unit": "Gb/s"},
                    ],
                }
                other["metrics"][0]["variants"][0].update(
                    reasons=["Different units"],
                    roundings=[rounding, rounding],
                    offered=[
                        {
                            "row": "first",
                            "own": {"exact": "10", "approx": 10, "unit": "Gb/s"},
                            "other_row": "second",
                            "other": {"exact": "8", "approx": 8, "unit": "Gb/s"},
                        }
                    ],
                )
                other.setdefault("network_differences", []).append(
                    {
                        "own": ["first"],
                        "other": ["second"],
                        "network": {},
                        "selection": [],
                        "different_seeds": [[1], [2]],
                    }
                )
            route.fulfill(response=response, json=answer)

        with changed_answers(page, variants_url, explain_comparison):
            page.get_by_role("combobox", name="Compare with").select_option(
                value="after/study.plan.json"
            )
            compare = page.locator(".study-versus")
            expect(compare).to_be_visible()
            expect(compare.get_by_role("combobox", name="Its question")).to_have_count(
                0
            )
            expect(compare.get_by_role("combobox", name="Its variant")).to_be_visible()
            hint = compare.locator(".compare-with-label")
            hint.evaluate("node => node.scrollIntoView({block: 'center'})")
            hint.tap()
            explanation = page.get_by_role("tooltip")
            rounding_note = "Amounts rounded by 1/4 and 1/2 Gb/s"
            for fact in (
                "Different units",
                "Draws use seeds 1 and 2",
                rounding_note,
                "Offered traffic in first: 10 Gb/s and in second: 8 Gb/s",
                "The questions have different types.",
                "The readings cover different cases or times.",
            ):
                expect(explanation).to_contain_text(fact)
            assert explanation.inner_text().count(rounding_note) == 1
            page.keyboard.press("Escape")
            study = page.locator(".page.study")
            check_study_tip(
                page,
                study.get_by_text(
                    "Offered traffic differs · 1 of 3 pairs · Offer unknown · 2 of 3 pairs",
                    exact=True,
                ),
                "small 10 Gb/s, large 12 Gb/s",
                "offered loads unknown in 2 of 3 pairs",
            )
            check_study_tip(
                page,
                study.locator(".availability").get_by_text("± 0.2%", exact=True),
                "The displayed bandwidth shares are within 0.2% of the exact curve.",
            )

            # Draw representative API readings with the installed Study renderers.
            page.evaluate(
                """async () => {
                  const { comparison, readingTable, pairedReadings, networkDifferences } =
                    await import('/static/pages/study/compare.js');
                  const amount = (approx, bound) => ({ exact: String(approx), approx, unit: 'kb/s', bound });
                  const own = { basis: 'worst', complete: false, cases: { used: 2, planned: 5 },
                    values: { delivered: amount(237, 'at_least'), lost: amount(6, 'at_most'), convergence: null, flow: null },
                    value_states: { flow: { state: 'No traffic', message: 'No traffic was offered.' } },
                    convergence_gap: { kind: 'not_recorded', state: 'Not recorded',
                      message: 'Routing changes are not recorded: set recovery: true under study.time_outputs.' } };
                  const other = { basis: 'worst', complete: true, values: { delivered: amount(144) } };
                  const entry = (row, network, failures = [], selection = []) =>
                    ({ own: [row], other: [row], network, failures, selection });
                  const host = document.createElement('section');
                  host.id = 'study-explanation-check';
                  Object.assign(host.style, { position: 'fixed', inset: '100px 0 70px', overflow: 'auto',
                    zIndex: '1', background: 'var(--paper)' });
                  const baseline = { type: 'str', value: 'Base' }, variant = { type: 'str', value: 'Test' };
                  const share = (exact, approx) => ({ exact, approx, unit: null });
                  const cell = (variant, median, used) => ({
                    variant, median, runs: { used, planned: 3 },
                    points: [{ row: variant.value, coordinates: [], value: median, included: true }],
                  });
                  const test = { ...cell(variant, share('1/2', 0.5), 1),
                    effect: { normalization: 'ratio', estimate: { approx: 2 }, pairs: { usable: 1, planned: 3 },
                      unusable: [
                        { baseline: "Base 1", variant: "Test 1", reason: "Missing reading" },
                        { baseline: "Base 2", variant: "Test 2", reason: "Missing reading" },
                      ], zero_pairs: { baseline: 1 } },
                  };
                  const volume = (approx, exact = String(approx)) => ({ approx, exact, unit: ['Mb/s', 's'] });
                  const loss = { ...cell(variant, volume(10005), 3), baseline_ratio: { approx: 0.9995 },
                    baseline_ratio_pairs: { usable: 1, planned: 1 },
                    effect: { normalization: 'difference', estimate: volume(-5),
                      interval: [{ approx: -6.123456789, unit: ['Mb/s', 's'] }, volume(1)],
                      text: '-5', interval_text: '-6.12 to 1', pairs: { usable: 3, planned: 3 }, unusable: [] },
                  };
                  host.append(
                    comparison({ axis: 'design', variants: [{ variant: baseline, label: 'Base', baseline: true }, { variant, label: 'Test' }],
                      metrics: [{ metric: 'draw_losses.lost_volume_ratio', share: true, units: [],
                        variants: [cell(baseline, share('1/4', 0.25), 3), test] },
                        { metric: 'time_metrics.lost_volume', label: 'Lost volume',
                          question_type: 'loss_over_time', share: false, units: ['Mb'],
                          variants: [cell(baseline, volume(10010), 3), loss] }] },
                      { wide: true, overview: true, every: true, choose() {} }),
                    ...readingTable([{ label: 'Coverage', rows: [
                      { row: 'row-1', readings: [own] },
                      { row: 'row-2', readings: [], reading_state: {
                        state: 'Question refused', message: 'Write a positive resolution.'
                      } },
                      { row: 'row-3', readings: [{ basis: 'worst', complete: true, unbounded_cases: 2,
                        note: '2 cases: every scale is feasible with no traffic to offer.',
                        values: { scale: { approx: 10, exact: '10', unit: null } } }] },
                    ] }]),
                    pairedReadings([{ variant: '100', own, other, keys: ['delivered'],
                      rounding: { quantum: [{ exact: '1/4', unit: 'kb/s' }, { exact: '1', unit: 'kb/s' }] } }],
                      'First', 'Second'),
                    ...networkDifferences({
                      network_comparison: { pairs: 2, missing: 1, unavailable: 1 },
                      network_differences: [
                        entry('row-1', { missing: { other: {
                          state: 'Run timed out', message: 'Row exceeded its 0.0005 s limit'
                        } } },
                          ['Unmatched links', 'Different failure weights'], [{
                            side: 'other', kind: 'links', action: 'fails', count: 5,
                            labels: ['Atlanta ↔ Boston', 'Atlanta ↔ Miami', 'Miami ↔ Tampa'],
                          }]),
                        entry('row-2', { reading: { state: 'Not compared', message: 'Reading stopped' } }),
                      ],
                    }, 'First', 'Second')
                  );
                  document.body.append(host);
                }"""
            )
            host = page.locator("#study-explanation-check")
            volume = host.locator('[data-metric="time_metrics.lost_volume"]')
            for value in ("10.01 Gb", "10.005 Gb"):
                expect(volume.get_by_text(value, exact=True)).to_be_visible()
            factor = volume.get_by_text("×1.00", exact=True)
            factor.evaluate("node => node.scrollIntoView({block: 'center'})")
            factor.tap()
            tooltip = page.get_by_role("tooltip")
            expect(tooltip).to_contain_text(re.compile(r"Ratio pairs\s*1 of 1"))
            expect(tooltip).not_to_contain_text("Pairs in the mean")
            for explanation in (
                "Difference from design Base",
                "−0.005 Gb",
                "95% interval",
                "−0.00612 Gb to +0.001 Gb",
                "Exact",
                "−0.006123456789 Gb to +0.001 Gb",
            ):
                expect(tooltip).to_contain_text(explanation)
            page.keyboard.press("Escape")
            expect(host.locator(".answer-variant")).to_contain_text("at least 237 kb/s")
            expect(host.locator(".answer-variant")).to_contain_text("up to 6 kb/s")
            expect(host.get_by_role("status")).to_contain_text(
                "Not compared · 2 of 2 pairs"
            )
            rows = host.get_by_text("Differences by row", exact=True)
            rows.evaluate("node => node.scrollIntoView({block: 'center'})")
            rows.tap()
            for label, explanations in (
                ("· 2 of 5 cases", ["Only cases with an answer are included."]),
                (
                    "· No limit in 2 cases",
                    ["every scale is feasible with no traffic to offer"],
                ),
                (
                    "1 of 3 runs",
                    ["The reading uses measured points shared by all variants."],
                ),
                (
                    "Ratio · 1 of 3 pairs",
                    [
                        "The ratio pairs each run with design Base at the same coordinates."
                    ],
                ),
                (
                    "Zero baseline · 1 of 3 pairs",
                    ["The baseline loses nothing in these pairs"],
                ),
                ("×2.00", ["Missing reading", "2 pairs excluded"]),
                ("No traffic", ["No traffic was offered."]),
                ("Question refused", ["row-2", "Write a positive resolution."]),
                (
                    "Not recorded",
                    [
                        "Routing changes are not recorded",
                        "set recovery: true under study.time_outputs",
                    ],
                ),
                ("100", ["Amounts rounded by 1/4 and 1 kb/s"]),
                ("Other run · Run timed out", ["Row exceeded its 0.0005 s limit"]),
                ("Not compared", ["Reading stopped"]),
            ):
                check_study_tip(
                    page, host.get_by_text(label, exact=True), *explanations
                )
            failures = host.locator("details").get_by_text(
                "Failures differ", exact=True
            )
            failures.evaluate("node => node.scrollIntoView({block: 'center'})")
            failures.tap()
            tooltip = page.get_by_role("tooltip")
            expect(tooltip).to_contain_text("Unmatched links")
            expect(tooltip).to_contain_text("Different failure weights")
            page.keyboard.press("Escape")
            selection = host.locator(".study-selection")
            expect(selection).to_contain_text("Other run · 5 links fail")
            expect(selection).to_contain_text("Atlanta ↔ Boston")
            check_study_tip(
                page,
                selection.get_by_text("2 more", exact=True),
                "Atlanta ↔ Boston",
                "Atlanta ↔ Miami",
                "Miami ↔ Tampa",
                "2 more",
            )
            host.evaluate("node => node.remove()")
        params = {"record": str(before.relative_to(project)), "versus": "gone.run.json"}
        screen(page, f"study?{urlencode(params)}")
        check_study_tip(
            page,
            study.get_by_text("Run missing", exact=True),
            "This run is no longer in the project",
        )
        params.pop("versus")
        params.update(
            axis="design", axis_values=json.dumps([["seed", '["int","404"]']])
        )
        screen(page, f"study?{urlencode(params)}")
        check_study_tip(
            page,
            study.get_by_text("No runs", exact=True),
            "No run has these coordinates.",
        )
    print(
        "PASS compact Study keeps bounds, counts, remedies and causes in reach",
        flush=True,
    )


def check_study_tip(page: Page, target: Locator, *explanations: str) -> None:
    all_read(page)
    target.evaluate("node => node.scrollIntoView({block: 'center'})")
    target.tap()
    tooltip = page.get_by_role("tooltip")
    for explanation in explanations:
        expect(tooltip).to_contain_text(explanation)
    page.keyboard.press("Escape")


def check_study_overview_review(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "overview-review"
    project.mkdir()
    source = different_limits_study().replace(
        "reliable_bw_level: 0.99", "reliable_bw_level: 0.8"
    )
    before = publish_study(entrypoint, project / "before", source)
    after = publish_study(
        entrypoint,
        project / "after",
        source.replace("reliable_bw_level: 0.8", "reliable_bw_level: 0.7"),
    )
    no_seed = publish_study(
        entrypoint,
        project / "no-seed-12",
        source.replace("[11, 12, 13]", "[11, 13]"),
    )
    original = publish_study(
        entrypoint,
        project / "original",
        different_limits_study()
        .replace("failures: mix,", "failures: [gone, mix],")
        .replace("  placement: west\n", "  placement: west\n  failure_study: mix\n"),
    )
    copy = project / "copy" / original.name
    shutil.copytree(original.parent, copy.parent)
    refused = publish_study(
        entrypoint,
        project / "refused",
        GROUPED_STUDY.replace(
            "type: placement, demands: '*', failures: cut",
            "type: max_scale, demands: '*'",
        ).replace("  metrics: [delivered, bac]\n  bw_levels: [0.9]\n", ""),
        exit_code=1,
    )
    with workspace(
        browser, entrypoint, root / "overview-review-ui", project, touch=True
    ) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        own, other = (path.relative_to(project) for path in (before, after))
        question = "question=west&failures=mix"
        screen(page, f"study?record={own}&{question}")
        select = page.get_by_role("combobox", name="Compare with", exact=True)
        select.select_option(value=str(other))
        status = page.get_by_role("status", name="Network comparison")
        expect(status).to_have_text("Readings partly compared")
        expect(page.get_by_text("Differences by row", exact=True)).to_have_count(0)
        check_study_tip(
            page,
            status.get_by_text("Readings partly compared", exact=True),
            "The readings use different reliable bandwidth levels.",
        )

        screen(page, f"study?record={own}&{question}&seed=12")
        select.select_option(value=str(no_seed.relative_to(project)))
        check_study_tip(
            page,
            page.locator(".study-versus").get_by_text("No seed 12", exact=True),
            "No seed 12 in ",
        )

        absent, foreign, damaged, good, *_ = sorted(after.parent.glob("*.run.json"))
        absent.unlink()
        foreign.write_bytes(good.read_bytes())
        damaged.write_text("{", encoding="utf-8")
        screen(page, f"study?record={own}&{question}&versus={other}")
        all_read(page)
        details = page.locator(".study-network-differences")
        expect(status).to_contain_text("Not compared · 3 of 9 pairs")
        disclosure = details.get_by_text("Differences by row", exact=True)
        disclosure.tap()
        for label, message in (
            ("Record missing", "Record not found at "),
            ("Different record", "The record does not match the plan receipt."),
            ("Unreadable record", "The record cannot be read."),
        ):
            check_study_tip(
                page, details.get_by_text(f"Other run · {label}", exact=True), message
            )
        screen(page, f"study?record={other}&{question}&versus={own}")
        all_read(page)
        marker = page.get_by_role("status", name="Study progress")
        for text in (
            "6 of 9 runs finished",
            "1 missing",
            "1 different record",
            "1 unreadable record",
        ):
            expect(marker).to_contain_text(text)
        expect(status).to_contain_text("Not compared · 3 of 9 pairs")
        disclosure.tap()
        for label in ("Record missing", "Different record", "Unreadable record"):
            expect(
                details.get_by_text(f"This run · {label}", exact=True)
            ).to_be_visible()

        screen(page, f"study?record={original.relative_to(project)}&{question}")
        select.select_option(value=str(copy.relative_to(project)))
        expect(page.locator(".page.study .beside").first).to_be_visible()
        hint = page.locator(".compare-with-label")
        check_study_tip(page, hint, "no reliable delivery at level 0.99")
        expect(status).to_have_count(0)

        comparison = (
            f"study?record={own}&{question}&versus={refused.relative_to(project)}"
        )
        screen(page, comparison)
        other_answer = page.locator(".study-versus").get_by_role("status")
        check_study_tip(
            page,
            other_answer.get_by_text("Question refused", exact=True),
            "must state resolution",
        )
        removed = next(refused.parent.glob("*.run.json"))
        removed.unlink()
        screen(page, comparison)
        page.reload()
        check_study_tip(
            page,
            other_answer.get_by_text("1 question refused", exact=True),
            "must state resolution",
        )
        check_study_tip(
            page,
            other_answer.get_by_text("1 record missing", exact=True),
            "Record not found at ",
            removed.name,
        )
    print(
        "PASS comparable readings and three record states have separate labels",
        flush=True,
    )


def check_study_metric_limits(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(
        entrypoint, root / "study-metric-limits", different_limits_study()
    )
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"study-metric-limits-{width}",
            plan.parent,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            screen(page, f"study?record={plan.name}&question=west&failures=mix&seed=12")
            progress(page, "9 of 9 runs finished")
            compare = page.get_by_role("combobox", name="Compare with", exact=True)
            expect(compare.locator("option:checked")).to_have_text("No other run")
            row = page.locator('[data-metric="draw_losses.violation_rate"]')
            for index, (limit, value) in enumerate(
                ((95, "21.1%"), (95, "21.1%"), (15, "100%"))
            ):
                cell = row.locator("td").nth(index)
                expect(cell).to_contain_text(f"limit {limit}%")
                expect(cell).to_contain_text(value)
            expect(row.locator(".effect").first).to_have_text("×1.00")
            oak = row.locator("td").nth(2)
            expect(oak).not_to_contain_text("×4.75")
            effect = oak.locator(".effect")
            if width == 390:
                scroller = page.locator(".study-overview-table")
                limit = oak.get_by_text("limit 15%", exact=True)
                scroll_to(limit)
                scroller.evaluate("el => { el.scrollLeft = el.scrollWidth; }")
                expect(limit).to_be_in_viewport()
                effect.tap()
            else:
                effect.hover()
            expect(
                page.get_by_role("tooltip"), f"Oak comparison at {width}px"
            ).to_contain_text("different limits")
    print(
        "PASS distinct violation limits stay with their designs and block the ratio",
        flush=True,
    )


# A node takes its own demand away with it, so every variant excuses traffic. Every
# run of the study has readings of its own, which must not stand above the comparison.
EXCUSING_STUDY = """\
units: {rate: Gb/s, time: ms, resolution: 1}
vars: {cap: 10, seed: 1}
network:
  nodes: {a: {}, b: {}, c: {}}
  links:
    ab: {ends: [a, b], capacity: $cap}
    bc: {ends: [b, c], capacity: $cap}
    ca: {ends: [c, a], capacity: $cap}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths, admission: controlled}}
demands:
  ab: {source: a, destination: b, rate: 9}
  bc: {source: b, destination: c, rate: 4}
failures:
  one-node: {nodes: '**', any: 1}
questions:
  lost:
    {type: placement, demands: '*', failures: one-node, iterations: 40, seed: $seed}
study:
  vars: {design: {small: {cap: 10}, large: {cap: 20}, huge: {cap: 40}}, seed: [1, 2]}
  metrics: [delivered, bac]
  bw_levels: [0.9]
  baseline: {design: small}
"""


def check_study_first_screen(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "study-first-screen", EXCUSING_STUDY)
    for width, height in ((1280, 860), (390, 844)):
        with workspace(
            browser,
            entrypoint,
            root / f"study-first-screen-{width}",
            plan.parent,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": height})
            screen(page, f"study?record={plan.name}")
            progress(page, "6 of 6 runs finished")
            compared = page.locator(".overview table").first
            expect(compared).to_be_visible()
            top = compared.evaluate("el => el.getBoundingClientRect().top")
            assert 0 < top < height / 2, f"the comparison starts at {top}px of {height}"
            excused = compared.locator('[data-metric="excused"]')
            expect(excused).to_contain_text("Most traffic excused")
            cell = excused.locator("td").first
            expect(cell).to_contain_text(re.compile(r"13 Gb/s\s*Case \d+ · seed [12]"))
            fits(page)
            cell.get_by_role("link").click()
            expect(page.locator(".page.case:not([hidden]) h1")).to_have_text("b fails")
    print("PASS the comparison of a study stands on the first screen", flush=True)


def check_study_price_scope(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    def check_total_tip(page: Page, total: Locator, width: int, expected: str) -> None:
        target = total.locator("[data-tip]")
        if width == 390:
            target.tap()
        else:
            target.hover()
        expect(page.get_by_role("tooltip")).to_contain_text(expected)
        page.keyboard.press("Escape")

    plan = publish_study(
        entrypoint, root / "study-price-scope", different_limits_study()
    )
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"study-price-scope-{width}",
            plan.parent,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            screen(page, f"study?record={plan.name}&question=west&failures=mix&seed=12")
            progress(page, "9 of 9 runs finished")
            rates = page.locator('[data-metric^="cost_power."]')
            expect(rates.filter(has_text="33").first).to_be_visible()
            link(page, "Equipment").click()
            total = page.locator(".equipment-totals tfoot td").nth(1)
            check_total_tip(page, total, width, "33 cost per Gb/s")
            link(page, "east").click()
            expect(link(page, "east")).to_have_attribute("aria-current", "true")
            expect(total).to_have_text("330")
            check_total_tip(page, total, width, "330 · study-5.run.json")
            page.get_by_role("button", name="Power", exact=True).click()
            check_total_tip(page, total, width, "39 W · study-5.run.json")
            link(page, "Overview").click()
            expect(page.get_by_text("Total cost", exact=True)).to_be_visible()
            expect(page.get_by_text("Total power", exact=True)).to_be_visible()
            expect(rates).to_have_count(0)
    print(
        "PASS Overview and Equipment keep absolute prices and show only the open question's rates",
        flush=True,
    )


def check_study_equipment_scroll(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    source = different_limits_study().replace(
        "    seed: [11, 12, 13]",
        "      Aspen: {cap: 4, price: 10, lim: 0.15}\n"
        "      Maple: {cap: 5, price: 20, lim: 0.15}\n"
        "      Willow: {cap: 6, price: 30, lim: 0.15}\n"
        "    seed: [12]",
    )
    plan = publish_study(entrypoint, root / "study-equipment-scroll", source)
    with workspace(
        browser, entrypoint, root / "study-equipment-scroll-ui", plan.parent
    ) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        screen(
            page,
            f"study?record={plan.name}&tab=equipment&question=west&failures=mix&seed=12",
        )
        progress(page, "6 of 6 runs finished")
        fits(page)
        scroller = page.locator(".study-equipment .scroll")
        part = scroller.locator("tbody th").first
        before = part.evaluate("el => el.getBoundingClientRect().left")
        scroller.evaluate("el => { el.scrollLeft = el.scrollWidth; }")
        assert scroller.evaluate("el => el.scrollLeft") > 0
        after = part.evaluate("el => el.getBoundingClientRect().left")
        assert abs(after - before) <= 1, (
            f"Part label moved from {before}px to {after}px"
        )
    print(
        "PASS Equipment part names stay visible while designs scroll at 390 px",
        flush=True,
    )


AXES_STUDY = """\
units: {rate: Gb/s, time: s, resolution: 1}
components:
  Box: {capex: 50, power: 5, power_max: 10}
  Port: {capex: 7, power: 4, power_max: 6}
network:
  nodes:
    a: {hardware: {component: Box}}
    b: {hardware: {component: Box}}
    c: {hardware: {component: Box}}
  links:
    ab: {ends: [a, b], capacity: $width, hardware: {component: Port}}
    ac: {ends: [a, c], capacity: 10, hardware: {component: Port}}
    cb: {ends: [c, b], capacity: 10, hardware: {component: Port}}
rules:
  - {nodes: '**', set: {detection_time: 1, fib_update_time: 1, local_repair: false}}
domains:
  net:
    nodes: '**'
    spf_delay: 10
    forwarding: {routing: shortest_paths, admission: none}
demands: {d: {source: a, destination: b, rate: $rate}}
vars: {n: 1, rate: 9, width: 10}
failures: {fail: {any: $n, links: '**'}}
questions:
  q: {type: placement, demands: '**', failures: fail}
  timed: {type: loss_over_time, demands: '**', failures: fail, horizon: 60}
study:
  vars:
    cut: {one: {n: 1}, two: {n: 2}}
    load: {normal: {rate: 9}, high: {rate: 14}}
    width: WIDTHS
  baseline: {cut: one}
"""


def check_study_run_names(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Compared along one axis, a number of one run names the others that differ."""
    for name, widths, points, worst in (
        ("two", "[10]", ["load normal", "load high"], "load high"),
        (
            "three",
            "[10, 20]",
            [
                f"load {load} · width {w}"
                for load in ("normal", "high")
                for w in (10, 20)
            ],
            "load high · width 10",
        ),
    ):
        source = AXES_STUDY.replace("WIDTHS", widths)
        plan = publish_study(entrypoint, root / f"study-axes-{name}", source)
        with workspace(
            browser, entrypoint, root / f"study-axes-{name}-ui", plan.parent
        ) as page:
            for width in (1280, 390):
                page.set_viewport_size({"width": width, "height": 844})
                placed = f"study?record={plan.name}&question=q&failures=fail"
                screen(page, placed)
                progress(page, f"{2 * len(points)} of {2 * len(points)} runs finished")
                for cut in ("one", "two"):
                    variant = page.locator(".answer-variant").filter(
                        has=page.get_by_role("heading", name=f"cut {cut}", exact=True)
                    )
                    expect(variant.locator("h4")).to_have_text(points)
                    for point in points:
                        expect(
                            variant.locator("h4", has_text=point).locator("xpath=..")
                        ).to_contain_text("14 Gb/s" if "high" in point else "9 Gb/s")
                fits(page)

                # A selected coordinate is the same for all rows and is not repeated.
                page.get_by_role("combobox", name="Load", exact=True).select_option(
                    label="high"
                )
                expect(
                    page.locator(".answer-variant").first.locator("h4")
                ).to_have_text(["width 10", "width 20"] if name == "three" else [])

                screen(page, f"{placed}&tab=loss")
                table_rows = table(page, "Lost traffic by failure").locator("tbody tr")
                expect(table_rows.first.locator("td").last).to_contain_text(worst)
                screen(page, f"{placed}&tab=demands&variant=all")
                rows = page.locator(".study-rows tbody tr")
                expect(rows).to_have_count(2)
                expect(rows.first).to_contain_text("load high")
                rows.first.get_by_role("link").first.click()
                expect(
                    page.locator(".study-rows th[data-numeric]").last
                ).to_be_visible()
                expect(rows.first).to_contain_text("fail · load high")
                screen(page, f"{placed}&tab=cases&variant=all")
                shown = rows.filter(has_text="cut one").first
                expect(shown).to_contain_text(worst)
                shown.get_by_role("link").first.click()
                expect(page.locator(".case-top .variant")).to_have_text(
                    f"cut one · {worst}"
                )

                # Without a list of cases, the page asks for the run of its record.
                called = page.locator(".case-top .variant")
                screen(page, f"{placed}&tab=loss")
                page.locator(".sources tbody a").first.click()
                expect(called).to_have_text(f"cut one · {worst}")
                for axis, first in (
                    (None, f"cut one · {points[0]}"),
                    ("load", points[0].replace("normal", "normal · cut one", 1)),
                ):
                    query = {"record": plan.name, "table": "cases"}
                    if axis:
                        chosen = {"question": "q", "study": "fail", "axis": axis}
                        query["selection"] = json.dumps(chosen)
                    screen(page, f"tables?{urlencode(query)}")
                    page.locator(".tables-content tbody a").first.click()
                    expect(called).to_have_text(first)
                fits(page)

                over_time = f"study?record={plan.name}&question=timed&failures=fail"
                screen(page, over_time)
                progress(page, f"{2 * len(points)} of {2 * len(points)} runs finished")
                page.get_by_role("row", name=re.compile("^Lost volume")).get_by_role(
                    "link"
                ).first.click()
                expect(called).to_have_text(f"cut one · {worst}")
                query = parse_qs(urlsplit(page.url).fragment.partition("?")[2])
                run = {
                    key: query[key][0] for key in ("record", "question", "run", "above")
                }
                screen(page, f"run?{urlencode(run)}")
                expect(page.locator(".run > .variant")).to_have_text(
                    f"cut one · {worst}"
                )
                fits(page)
                screen(page, over_time)
                volume = page.get_by_role("row", name=re.compile("^Lost volume"))
                expect(volume.locator("td").first).to_contain_text(worst)
                screen(page, f"{over_time}&tab=cases&variant=all")
                expect(rows.first).to_contain_text("study-1")
                expect(rows.first).to_contain_text(points[0])
    # The bill of a run belongs to the report of the study.
    source = AXES_STUDY.replace("WIDTHS", "[10]") + (
        "  metrics: [bac, cost_power]\n  placement: q\n"
        "  bw_levels: [0.9]\n  reliable_bw_level: 0.9\n"
    )
    plan = publish_study(entrypoint, root / "study-axes-cost", source)
    with workspace(
        browser, entrypoint, root / "study-axes-cost-ui", plan.parent
    ) as page:
        for width in (1280, 390):
            page.set_viewport_size({"width": width, "height": 844})
            address = f"study?record={plan.name}&question=q&failures=fail"
            screen(page, f"{address}&tab=equipment")
            expect(page.locator(".equipment-totals thead th").nth(1)).to_have_text(
                re.compile("^cut one *load (normal|high)$")
            )
            fits(page)
    print(
        "PASS a study compared along one of two or three axes names the run of a number",
        flush=True,
    )


def check_study_question_scope(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "study-question-scope", mixed_study())
    refused = "The study has no such question under these failures"
    with workspace(
        browser,
        entrypoint,
        root / "study-question-wrong-address",
        plan.parent,
        address=f"/#/study?record={plan.name}&question=west&failures=absent",
        allow_refusal=lambda path, status, body: path == "/api/v1/screens/variants"
        and status == 400
        and refused in body,
    ) as page:
        study = page.locator("main .study")
        expect(study.get_by_role("alert")).to_have_text(refused)
        expect(
            study.get_by_text("The published record is still being read.")
        ).to_have_count(0)
        screen(page, f"study?record={plan.name}&question=west&failures=mix")
        progress(page, "9 of 9 runs finished")
    with workspace(
        browser, entrypoint, root / "study-question-scope-ui", plan.parent
    ) as page:
        screen(page, f"study?record={plan.name}&question=west&failures=mix")
        progress(page, "9 of 9 runs finished")
        over_limit = page.locator('[data-metric="draw_losses.violation_rate"]')
        expect(over_limit).to_contain_text("limit 30%")
        expect(over_limit.locator("td").nth(1)).to_contain_text("42.1%")
        expect(over_limit.locator("td").nth(1)).to_contain_text("×0.35")
        curves = page.locator(".overview svg.curves path.curve")
        expect(curves).to_have_count(3)
        west = curves.evaluate_all("paths => paths.map(path => path.getAttribute('d'))")
        with page.expect_response("**/screens/variants") as fetched:
            link(page, "east").click()
        answer = fetched.value.json()
        expect(over_limit).to_have_count(0)
        expect(
            page.locator(".answer-variant").filter(has_text="Cedar")
        ).to_contain_text("gone")
        expect(page.get_by_text("Total cost", exact=True)).to_be_visible()
        expect(page.get_by_text("Total power", exact=True)).to_be_visible()
        expect(curves).to_have_count(3)
        assert (
            curves.evaluate_all("paths => paths.map(path => path.getAttribute('d'))")
            != west
        )
        assert answer["descriptive"]["question"] == "east"
        assert answer["sources"][0]["profile"]["limit"]["value"]["exact"] == "1/5"
    incomplete = re.sub(
        r"^  east: .*",
        "  east: {type: max_scale, resolution: 0.01}",
        mixed_study().replace("11, 12, 13]", "11]"),
        flags=re.MULTILINE,
    )
    partial = publish_study(
        entrypoint, root / "study-question-unanswered", incomplete, exit_code=1
    )
    with workspace(
        browser, entrypoint, root / "study-question-unanswered-ui", partial.parent
    ) as page:
        screen(page, f"study?record={partial.name}")
        all_read(page)
        progress(page, "3 of 3 runs finished")
        link(page, "east").click()
        expect(link(page, "east")).to_have_attribute("aria-current", "true")
        unanswered = page.locator(".page.study p.note[role=status]").get_by_text(
            "Question refused", exact=True
        )
        all_read(page)
        unanswered.hover()
        tooltip = page.get_by_role("tooltip")
        expect(tooltip).to_contain_text("question 'east' must state demands")
        expect(tooltip).to_contain_text("Write demands: '**' to select every demand")
        page.keyboard.press("Escape")
        expect(page.get_by_text("Total cost", exact=True)).to_be_visible()
        expect(page.get_by_text("Total power", exact=True)).to_be_visible()
        expect(
            page.locator('[data-metric="draw_losses.violation_rate"]')
        ).to_have_count(0)
        expect(page.locator(".overview svg.curves")).to_have_count(0)
    print(
        "PASS west keeps its limit, east has its own readings and curve, and an unanswered question keeps equipment totals",
        flush=True,
    )


def check_study_tables_question(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "study-tables-question", mixed_study())
    with workspace(
        browser, entrypoint, root / "study-tables-question-ui", plan.parent
    ) as page:
        screen(page, f"study?record={plan.name}&question=west&failures=mix")
        progress(page, "9 of 9 runs finished")
        link(page, "Demands").click()
        page.get_by_role("combobox", name="Variant", exact=True).select_option(
            label="design Cedar"
        )
        page.get_by_role("combobox", name="Seed", exact=True).select_option(label="12")
        link(page, "A → B").click()
        link(page, "Tables").click()
        rows = page.locator(".page.tables:not([hidden]) table tbody tr")
        expect(rows).to_have_count(7)
        expect(rows.first).to_contain_text("amber")
        page.evaluate("""() => {
          const original = URL.createObjectURL;
          URL.createObjectURL = (blob) => {
            if (blob.type.includes("csv")) blob.text().then(text => { window.tableCsv = text; });
            return original.call(URL, blob);
          };
        }""")
        with page.expect_request(
            lambda request: request.method == "POST"
            and request.url.endswith("/screens/table")
            and request.post_data_json.get("format") == "csv"
        ) as requested:
            button(page, "CSV").click()
        page.wait_for_function("() => typeof window.tableCsv === 'string'")
        exported = list(csv.DictReader(page.evaluate("window.tableCsv").splitlines()))
        assert len(exported) == 7
        assert {
            (row["demand"], row["coordinate:design"], row["coordinate:seed"])
            for row in exported
        } == {("amber", "Cedar", "12")}
        assert (
            sum(int(row["loss (Gb/s)"]) * int(row["weight"]) for row in exported) == 86
        )
        selection = requested.value.post_data_json["selection"]
        drop = page.get_by_role("combobox", name="Question", exact=True)
        expect(drop.locator("option:checked")).to_have_text("west · mix")
        assert (
            json.loads(drop.input_value())["question"]
            == selection["question"]
            == "west"
        )
        assert json.loads(drop.input_value())["study"] == selection["study"] == "mix"

        screen(page, f"study?record={plan.name}&question=west&failures=mix&tab=cases")
        study = page.locator(".page.study:not([hidden])")
        case_table = table(study, "Cases")
        expect(
            case_table.get_by_text(re.compile(r"of 57 draws · all seeds")).first
        ).to_be_visible()
        study.get_by_role("combobox", name="Variant", exact=True).select_option(
            label="design Cedar"
        )
        study.get_by_role("combobox", name="Seed", exact=True).select_option(label="12")
        expect(
            case_table.get_by_text(re.compile(r"of 19 draws · Seed 12")).first
        ).to_be_visible()
        toolbar = study.locator(".study-toolbar").filter(has=button(page, "CSV"))
        with page.expect_request(
            lambda query: query.method == "POST"
            and query.url.endswith("/screens/table")
            and query.post_data_json.get("table") == "cases"
        ) as requested:
            link(toolbar, "Tables").click()
        chosen = requested.value.post_data_json["selection"]
        assert {
            key: chosen[key]
            for key in ("question", "study", "variant_keys", "seed_keys")
        } == {
            key: selection[key]
            for key in ("question", "study", "variant_keys", "seed_keys")
        }
        expect(rows).to_have_count(7)
    print("PASS selected question, rows and CSV agree on west · mix", flush=True)


def check_study_live_link(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "study-live-link"
    project.mkdir()
    # One design has so many draws that the study runs until the time limit ends it.
    long = "\n      Elm: {cap: 2, price: 10, draws: 1000000000}\n"
    source = mixed_study().replace("11, 12, 13]", "11]")
    source = source.replace("iterations: 19", "iterations: $draws")
    for price in (5, 30, 10):
        assert source.count(f"price: {price}}}") == 1
        source = source.replace(f"price: {price}}}", f"price: {price}, draws: 19}}")
    source = source.replace("draws: 19}\n    seed", f"draws: 19}}{long}    seed")
    assert long in source
    (project / "study.yaml").write_text(source, encoding="utf-8")
    with workspace(browser, entrypoint, root / "study-live-link-ui", project) as page:
        model_file(page, "study.yaml")
        button(page, "Run options").click()
        options = page.get_by_role("dialog", name="Run options")
        options.get_by_role("textbox", name="Time limit of one run").fill("20")
        button(options, "Use").click()
        button(page, "Run 4").click()
        expect(page.get_by_role("status", name="Progress", exact=True)).to_contain_text(
            "of 4 runs finished"
        )
        # Run opens the study by itself. The list of the runs that are ready links to it.
        parts = page.locator('.study-navigation nav[data-running="true"]')
        failure = page.get_by_text(
            "Cannot access 'current' before initialization", exact=False
        )
        expect(parts.or_(failure)).to_be_visible(timeout=JOB_WAIT)
        assert not failure.is_visible(), failure.inner_text()
        some = re.compile(r"^[1-9]\d*$")
        expect(parts).to_have_attribute("data-completed", some, timeout=JOB_WAIT)
        page.evaluate("location.hash = '#/results?file=study.yaml'")
        link(page.locator(".page.results:not([hidden])"), "Study").click()
        expect(parts).to_be_visible(timeout=JOB_WAIT)
        expect(parts).to_have_attribute("data-completed", some)
        assert opened_record(page).endswith(".run.json")
        progress(page, "4 of 4 runs finished · 1 timed out")
        expect(page).to_have_url(re.compile(r"#/study\?record=[^&]*/plan\.json"))
    print(
        "PASS Results opens partial Study without reloading and follows its plan",
        flush=True,
    )


def check_study_seed_picker(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "study-seed-picker", mixed_study())
    with workspace(
        browser, entrypoint, root / "study-seed-picker-ui", plan.parent
    ) as page:
        screen(page, f"study?record={plan.name}&question=west&failures=mix")
        progress(page, "9 of 9 runs finished")
        study = page.locator(".page.study:not([hidden])")
        link(study, "Cases").click()
        study.get_by_role("combobox", name="Variant", exact=True).select_option(
            label="design Cedar"
        )
        seed = study.get_by_role("combobox", name="Seed", exact=True)
        seed.select_option(label="13")
        link(study, "Overview").click()
        for metric, amount in (
            ("lost_volume_ratio", "34.7%"),
            ("violation_rate", "21.1%"),
        ):
            expect(
                study.locator(f'[data-metric="draw_losses.{metric}"] td').nth(1)
            ).to_contain_text(amount)
        for name in ("Overview", "Equipment", "Demands", "Cases"):
            link(study, name).click()
            expect(seed).to_be_visible()
            expect(seed.locator("option:checked")).to_have_text("13")
            expect(seed.get_by_role("option", name="All", exact=True)).to_have_count(1)
        page.set_viewport_size({"width": 390, "height": 844})
        for name in ("Overview", "Equipment"):
            link(study, name).click()
            expect(seed).to_be_visible()
            expect(seed.locator("option:checked")).to_have_text("13")
            fits(page)
        for name in ("Distribution", "Loss"):
            open_study_view(page, name)
            expect(seed.locator("option:checked")).to_have_text("13")
        seed.select_option(label="All")
        overview = link(study, "Overview")
        expect(overview).not_to_have_attribute("href", re.compile(r"[?&]seed="))
        overview.click()
        expect(
            study.locator('[data-metric="draw_losses.violation_rate"] td').nth(1)
        ).to_contain_text("42.1%")
        button(page.locator("header"), "Help").click()
        expect(
            page.get_by_text(
                "mean of the ratios to the baseline for paired runs with the same seed",
                exact=False,
            )
        ).to_be_visible()
    print(
        "PASS Seed stays visible across Study tabs and All restores the median",
        flush=True,
    )


def check_failure_groups(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "failure-groups", GROUPED_STUDY)
    with workspace(
        browser, entrypoint, root / "failure-groups-ui", plan.parent
    ) as page:
        screen(page, f"study?record={plan.name}")
        progress(page, "2 of 2 runs finished")
        delivery_limit(page, "100")
        kinds = table(page, re.compile("delivering < 100%"))
        combined = button(kinds, "cut")
        combined.click()
        expect(combined).to_have_attribute("aria-pressed", "true")
        failed = table(page, "Failed elements")
        expect(failed.locator("tbody tr").first).to_be_visible()
        failed.locator("tbody a").first.click()
        table(page, "Cases").locator('a[href^="#/case?"]').first.click()
        expect(page.locator(".map-room .wire.failed").first).to_be_visible()
        expect(page).to_have_url(re.compile(r"#/case\?"))
    print("PASS combined failures open their elements and matching Case", flush=True)


def check_failure_weights(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    pooled = publish_study(entrypoint, root / "pooled-weights", POOLED_STUDY)
    with workspace(
        browser, entrypoint, root / "pooled-weights-ui", pooled.parent
    ) as page:
        screen(page, f"study?record={pooled.name}")
        progress(page, "2 of 2 runs finished")
        delivery_limit(page)
        below = table(page, re.compile("delivering < 50%"))
        failure = below.locator("tbody:not(.sum) tr:not(.sum)").first
        link(failure, "100%").click()
        cases = table(page, "Cases")
        expect(cases.locator('tbody a[href^="#/case?"]')).to_have_count(2)
    plan = publish_study(entrypoint, root / "failure-weights", MIXED_STUDY)
    with workspace(
        browser, entrypoint, root / "failure-weights-ui", plan.parent
    ) as page:
        screen(page, f"study?record={plan.name}")
        progress(page, "2 of 2 runs finished")
        delivery_limit(page)
        for kind in ("By draws", "By probability"):
            group = (
                page.locator("section")
                .filter(has=page.get_by_role("heading", name=kind, exact=True))
                .last
            )
            expect(group).to_have_count(1)
            below = group.get_by_role("table", name=re.compile("delivering < 50%"))
            shares = below.locator("tbody:not(.sum) tr:not(.sum)")
            expect(
                shares.first.get_by_role("link", name="100%", exact=True)
            ).to_be_visible()
            shares.first.get_by_role("link", name="100%", exact=True).click()
            cases = table(page, "Cases")
            expect(cases.locator('tbody a[href^="#/case?"]')).to_have_count(1)
            expect(cases).to_contain_text("0%")
            page.go_back()
    print(
        "PASS pooled probability and separate draw and probability weights open their cases",
        flush=True,
    )


def check_run_return(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "run-return"
    project.mkdir()
    model = project / "model.yaml"
    model.write_text(
        MODEL.split("questions:")[0].replace(
            "net: {nodes: '**', forwarding:",
            "net: {nodes: '**', spf_delay: 1, forwarding:",
        )
        + """\
rules:
  - {nodes: '**', set: {detection_time: 1, fib_update_time: 1}}
failures:
  node: {nodes: B, any: 1}
  link: {links: wire, any: 1}
questions:
  other: {type: placement, demands: trial, failures: node}
  placed: {type: placement, demands: trial, failures: link}
  timed: {type: loss_over_time, demands: trial, failures: link, horizon: 20}
""",
        encoding="utf-8",
    )
    record = project / "joined.run.json"
    job = ModelJob(
        "joined", model, record, workers=1, time_outputs=TimeSelection(delivery=True)
    )
    assert run_jobs([job])[job.row].status == "completed"
    run = f"run?record={record.name}&question=timed&study=0&run=1"
    list_address = re.compile(r"#/results\?[^#]*\bquestion=placed(?:&|$)")
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"run-return-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 870})
            screen(page, run)
            events = table(page, "Events over time")
            expect(events).to_be_visible()
            up = link(page, "‹ All runs")
            failures = table(page, "Any one link (1)")
            expect(up).to_have_attribute("href", list_address)
            up.click()
            expect(page).to_have_url(list_address)
            expect(failures).to_be_visible()

            screen(page, run)
            expect(events).to_be_visible()
            page.keyboard.press("Escape")
            expect(page).to_have_url(list_address)
            expect(failures).to_be_visible()

            screen(page, run)
            events.locator('a[href^="#/case?"]').first.click()
            case_up = page.locator(".case-way .up")
            expect(case_up).to_have_attribute("href", list_address)
            case_up.click()
            expect(page).to_have_url(list_address)
            expect(failures).to_be_visible()

            parent = f"#/tables?record={record.name}&table=runs"
            screen(page, f"{run}&{urlencode({'above': parent})}")
            events.locator('a[href^="#/case?"]').first.click()
            expect(case_up).to_have_attribute("href", re.compile(r"#/run\?"))
            case_up.click()
            expect(events).to_be_visible()
            link(page, "‹ Tables").click()
            expect(page).to_have_url(re.compile(re.escape(parent) + r"(?:&|$)"))
    print("PASS Run and Case return to the owning failure list", flush=True)


def check_run_scroll(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Every table of a run stays where a person has scrolled it, also the one that comes with the map."""
    import yaml

    project = root / "run-scroll"
    project.mkdir()
    fixture = Path(__file__).resolve().parents[2] / "tests/data/models/rollout.yaml"
    kept = TimeSelection(delivery=True, recovery=True)
    path = project / "nights.run.json"
    model = yaml.safe_load(fixture.read_text())
    job = ModelJob("nights", model, path, workers=1, time_outputs=kept)
    assert run_jobs([job])[job.row].status == "completed"
    with workspace(browser, entrypoint, root / "run-scroll-390", project) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        # The tables of this small run fit, so they are made wide here.
        page.evaluate(
            """() => {
                const wide = new CSSStyleSheet();
                wide.replaceSync(".run-scroll table { min-width: 900px; }");
                document.adoptedStyleSheets = [...document.adoptedStyleSheets, wide];
            }"""
        )
        address = f"run?record={path.name}&question=nights&at=5"
        screen(page, address)

        def box(name: str) -> Locator:
            return page.locator(".run-scroll").filter(has=table(page, name))

        nodes, events = box("Traffic to each node"), box("Events over time")
        page.locator(".run-details").get_by_text("Run details", exact=True).click()
        for one in (nodes, events):
            expect(one).to_be_visible()
            one.evaluate("el => { el.scrollLeft = 30; }")
        for change, shown in (
            ("&order=time", (nodes, events)),
            ("&tab=work", (nodes,)),
            ("", (nodes, events)),
        ):
            old = nodes.element_handle()
            page.evaluate("hash => { location.hash = hash; }", f"#/{address}{change}")
            page.wait_for_function("el => !el.isConnected", arg=old)
            for one in shown:
                expect(one).to_be_visible()
                assert one.evaluate("el => el.scrollLeft") == 30, change
    print("PASS the tables of a run stay where they were scrolled", flush=True)


def check_run_event_return(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "run-event-return"
    project.mkdir()
    outages = "\n".join(
        f"      - {{failures: cut, start: {4 * i + 1}, end: {4 * i + 3}}}"
        for i in range(140)
    )
    model = (
        OUTAGE_STUDY.replace("horizon: 4", "horizon: 560")
        .replace("      - {failures: cut, start: 1, end: 3}", outages)
        .replace("$spare", "$capacity")
        .replace(
            "  vars: {spare: [1, 2]}",
            "  vars:\n    design: {Compact: {capacity: 1}, Wide: {capacity: 2}}\n"
            "  baseline: {design: Compact}\n  metrics: [time_metrics]",
        )
        .replace(
            "time_outputs: {delivery: true}",
            "time_outputs: {delivery: true, recovery: true}",
        )
    )
    own = publish_study(entrypoint, project / "own", model).relative_to(project)
    other = publish_study(entrypoint, project / "other", model).relative_to(project)

    def fragment(page: Page) -> tuple[str, dict[str, list[str]]]:
        route, _, query = urlsplit(page.url).fragment.partition("?")
        return route, parse_qs(query)

    # Another order and another page of events are other addresses, and the table stays where a person has scrolled it.
    with workspace(browser, entrypoint, root / "event-scroll", project) as page:
        page.set_viewport_size({"width": 230, "height": 844})
        screen(page, f"study?record={own}&tab=cases")
        page.locator('main a[href^="#/run?"]:visible').first.click()
        events = page.locator(".run-events:visible")
        box = events.locator(".run-scroll")
        for change in (
            events.locator(".run-event-sort").first,
            link(events, "Next"),
        ):
            expect(change).to_be_visible()
            page.wait_for_load_state("networkidle")
            scroll_to(change)
            box.evaluate("el => { el.scrollLeft = 30; }")
            assert box.evaluate("el => el.scrollLeft") == 30
            old = box.element_handle()
            change.evaluate("el => el.click()")
            page.wait_for_function("el => !el.isConnected", arg=old)
            expect(box).to_be_visible()
            assert box.evaluate("el => el.scrollLeft") == 30
    print("PASS another order or page of events keeps the table's scroll", flush=True)

    def check_sort_at_width(
        page: Page, width: int
    ) -> tuple[int, int, int, int, int, bool, bool]:
        page.set_viewport_size({"width": width, "height": 844})
        screen(page, f"study?record={own}&tab=cases")
        page.locator('main a[href^="#/run?"]:visible').first.click()
        run = page.locator(".page.run")
        order = run.locator('[data-action="run-sort-time"]')
        limits = button(run, "Time range")
        # What the page draws late would move the table after its place was noted.
        all_read(page)
        expect(order).to_be_visible()
        limits.click()
        order.evaluate("el => el.scrollIntoView({block: 'center'})")
        before = run.evaluate("el => el.scrollTop")
        assert before > 0, (width, before)

        during: list[int] = []
        wanted = before

        def hold_sort(route: Route) -> None:
            nonlocal wanted
            body = route.request.post_data_json
            try:
                if body.get("event_order") == "time" and not body.get(
                    "map_losses_only"
                ):
                    # Let the pending answer's layout paint before sending the request.
                    during.append(
                        run.evaluate("""el => new Promise(done => {
                        requestAnimationFrame(() => requestAnimationFrame(() => done(el.scrollTop)));
                    })""")
                    )
                    expect(
                        run.locator(".figures, .run-map, .run-details")
                    ).to_have_count(0)
                    reading = run.locator(".reading-here")
                    expect(reading).to_have_text("Reading…")
                    expect(reading).to_be_in_viewport()
                    if width == 390:
                        wanted = run.evaluate(
                            "el => { el.scrollTop -= 120; return el.scrollTop; }"
                        )
                        assert wanted < before
                        expect(reading).to_be_in_viewport()
            finally:
                route.fallback()

        page.route("**/api/v1/screens/run", hold_sort)
        order.click()
        expect(order.locator("..")).to_have_attribute("aria-sort", "ascending")
        (pending,) = during
        after = run.evaluate("el => el.scrollTop")
        focused = order.evaluate("el => el === document.activeElement")
        opened = limits.get_attribute("aria-expanded") == "true"
        expect(run.locator(".reading-here")).to_have_count(0)
        print(
            f"Time at {width} px: scroll {before} → {pending} → {wanted} → {after}, focus {focused}, range open {opened}",
            flush=True,
        )
        return width, before, pending, wanted, after, focused, opened

    positions = []
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"sort-scroll-{width}", project
        ) as page:
            positions.append(check_sort_at_width(page, width))
    assert all(
        before == pending and wanted == after and focused and opened
        for _, before, pending, wanted, after, focused, opened in positions
    ), positions

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"event-return-{width}",
            project,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            for source in ("comparison", "study", "tables"):
                for via in ("link", "Escape"):
                    start = (
                        f"tables?record={own}&table=runs"
                        if source == "tables"
                        else f"study?record={own}&tab=cases"
                    )
                    screen(page, start)
                    opened = page.locator('main a[href^="#/run?"]:visible').first
                    expect(opened).to_be_visible()
                    if source == "comparison":
                        comparison = page.get_by_role("combobox", name="Compare with")
                        comparison.select_option(value=str(other))
                        variant = page.get_by_role("combobox", name="Its variant")
                        variant.select_option(label="design Wide")
                        expect(variant.locator("option:checked")).to_have_text(
                            "design Wide"
                        )
                    parent, chosen = fragment(page)
                    assert source != "comparison" or chosen.get("other_variant"), chosen
                    opened.click()

                    events = page.locator(".run-events:visible")
                    event = events.locator(".run-event-link").first
                    expect(event).to_be_visible()
                    link(events, "Next").click()
                    expect(link(events, "Previous")).to_be_visible()
                    event.click()
                    expect(page).to_have_url(re.compile(r"#/case\?.*[?&]event="))
                    second_page_event = fragment(page)[1]["event"][0]

                    walk = page.get_by_role("navigation", name="The whole run")
                    following = link(walk, "Next event")
                    following_href = following.get_attribute("href") or ""
                    selected_event = parse_qs(following_href.partition("?")[2])[
                        "event"
                    ][0]
                    assert selected_event != second_page_event
                    following.click()
                    case_up = link(page, "‹ All events")
                    selected_time = re.compile(
                        rf"[?&]at={re.escape(selected_event)}(?:&|$)"
                    )
                    expect(case_up).to_have_attribute("href", selected_time)
                    if via == "link":
                        case_up.click()
                    else:
                        page.keyboard.press("Escape")
                    expect(page).to_have_url(selected_time)
                    assert fragment(page)[0] == "/run", page.url
                    expect(events.locator(".run-event-link.run-at")).to_be_visible()
                    if via == "link":
                        page.locator(".page.run:visible a.up").click()
                    else:
                        # Run first clears its selected time, then leaves for the list.
                        page.keyboard.press("Escape")
                        expect(page).not_to_have_url(re.compile(r"[?&]at="))
                        page.keyboard.press("Escape")

                    expect(page).to_have_url(re.compile(rf"#{parent}\?"))
                    _, returned = fragment(page)
                    assert {key: returned.get(key) for key in chosen} == chosen
                    expect(opened).to_be_visible()
                    if source == "comparison":
                        expect(comparison).to_have_value(str(other))
                        expect(variant.locator("option:checked")).to_have_text(
                            "design Wide"
                        )
                    print(
                        f"PASS {width} {source} {via}: event {second_page_event[0]} and original view",
                        flush=True,
                    )
            screen(page, f"study?record={own}&tab=cases")
            page.locator('main a[href^="#/run?"]:visible').first.click()
            period = page.locator(".run-events:visible .run-event-time").first
            expect(period).to_be_visible()
            all_read(page)
            destination = period.get_attribute("href")
            assert destination and "#/run?" in destination and "from=" in destination
            before = page.url
            assert not before.endswith(destination)
            if width == 390:
                period.tap()
            else:
                period.hover()
            expect(page.get_by_role("tooltip")).to_contain_text(" – ")
            assert page.url == before
            if width == 390:
                period.tap()
            else:
                period.click()
            expect(page).to_have_url(re.compile(re.escape(destination) + "$"))
            print(
                f"PASS {width}: the event time explains its interval before opening it",
                flush=True,
            )


def check_run_event_words(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "run-event-words"
    project.mkdir()
    source = Path(__file__).resolve().parents[2]
    models = {
        "tunnels": source / "tests/data/models/backbone_tunnels.yaml",
        "gated": source / "netlab_ui/examples/gated_upgrade.yaml",
        "rollout": source / "tests/data/models/rollout.yaml",
    }
    for name, model in models.items():
        local = project / f"{name}.yaml"
        shutil.copyfile(model, local)
        if name == "gated":
            local.write_text(
                local.read_text().replace(
                    "phases: [{drain: hard}]",
                    "phases: [{drain: hard}, {after: 5, drain: hard}]",
                )
            )
        run_jobs(
            [
                ModelJob(
                    name,
                    local,
                    project / f"{name}.run.json",
                    names="nights" if name == "rollout" else "timed",
                    workers=1,
                    time_outputs=TimeSelection(delivery=True, recovery=True),
                )
            ]
        )

    def history(page: Page) -> Locator:
        more = (
            page.locator("details.more").filter(has=page.locator(".event-fields")).first
        )
        if not more.evaluate("node => node.open"):
            more.locator(":scope > summary").click()
        return more.locator(".event-fields:visible")

    def open_events(page: Page) -> Locator:
        detail = page.locator(".run-details > details").filter(
            has=page.locator(".run-events")
        )
        if not detail.evaluate("node => node.open"):
            detail.locator(":scope > summary").click()
        return detail.locator(".run-events")

    def open_event(events: Locator, pattern: str) -> Locator:
        event = events.locator(".run-event-link").filter(has_text=pattern).first
        expect(event).to_be_attached()
        fold = event.locator("xpath=ancestor::details[@data-fold][1]")
        if fold.count() and not fold.evaluate("node => node.open"):
            fold.locator(":scope > summary").click()
        expect(event).to_be_visible()
        return event

    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"event-words-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            popup = page.get_by_role("tooltip")
            screen(page, "run?record=tunnels.run.json&question=timed&run=1&order=time")
            all_read(page)
            page.locator(".run-event-group summary").click()
            installed = page.get_by_role("link", name=re.compile("Controller cycle 1"))
            fields = ["wan", "Read 30 s", "Tunnels −4 +3"]
            expect(installed.locator(".event-fields > span")).to_have_text(fields)
            installed.hover()
            expect(popup).to_contain_text(
                "Controller cycle 1 installed in wan. Read at 30000 ms, "
                "4 tunnels removed and 3 added"
            )

            screen(page, "case?record=tunnels.run.json&question=timed&run=1&tab=path")
            facts = history(page)
            installed = facts.filter(has_text="Controller cycle 1").first
            expect(installed.locator(":scope > span")).to_have_text(fields)
            broken = facts.filter(has_text="Tunnel break").first
            expect(broken.locator(":scope > span")).to_have_text(
                ["link P1-E1", "wan/bulk", "E1 → R"]
            )
            broken.click()
            expect(popup).to_contain_text(
                "Tunnel breaks on link P1-E1. wan/bulk E1 to R over P1-E1, R-P1 (LSP 0)"
            )
            fits(page)

            screen(page, "run?record=gated.run.json&question=timed&run=0&tab=work")
            all_read(page)
            waits = (
                page.locator(".run-work [data-tip]:visible")
                .filter(has_text="Gate operating/one-more")
                .first
            )
            expect(waits).to_contain_text(
                "0 s · loss · gold · 8 Gb/s · Limit 0 Gb/s · one-link"
            )
            waits.hover()
            expect(popup).to_contain_text(
                "forecast loss for gold 8 Gb/s at 0 s in a case of one-link, limit 0 Gb/s"
            )
            screen(page, "run?record=gated.run.json&question=timed&run=0&tab=events")
            all_read(page)
            waits = open_event(open_events(page), "Gate operating/one-more")
            expect(waits).to_contain_text(
                "0 s · loss · gold · 8 Gb/s · Limit 0 Gb/s · one-link"
            )
            waits.hover()
            expect(popup).to_contain_text(
                "forecast loss for gold 8 Gb/s at 0 s in a case of one-link, limit 0 Gb/s"
            )
            screen(page, "case?record=gated.run.json&question=timed&run=0&tab=path")
            facts = history(page)
            phase = facts.filter(has_text="Maintenance phase").first
            expect(phase.locator(":scope > span")).to_have_text(
                ["upgrade on B", "drain hard"]
            )
            phase.click()
            expect(popup).to_contain_text(
                "Maintenance phase for upgrade on B: drain: hard"
            )
            waits = facts.filter(has_text="Gate operating/one-more").first
            expect(waits).to_contain_text(
                "0 s · loss · gold · 8 Gb/s · Limit 0 Gb/s · one-link"
            )
            waits.click()
            expect(popup).to_contain_text(
                "forecast loss for gold 8 Gb/s at 0 s in a case of one-link, limit 0 Gb/s"
            )
            fits(page)

            rollout = "record=rollout.run.json&question=nights&run=0"
            limit = "max_unavailable nodes of spines"
            examples = (
                ("Maintenance waits", "os", "S[2]"),
                ("Drain waits", "silent", "S[3]"),
            )
            screen(page, f"run?{rollout}&at=1800&by=operation")
            expect(page.locator(".run-moment-reading")).to_contain_text(
                "Interval · 2,880 Gb"
            )
            expect(page.locator(".run-loss-key")).to_contain_text(
                "Whole run · 3,600 Gb · Dropped"
            )
            picker = page.get_by_role("combobox", name="Compare with", exact=True)
            expect(picker.locator("option").first).to_have_text("Choose a run")
            breakdown = page.locator(".run-breakdown")
            expect(
                breakdown.locator(".run-roster.works .run-participant-head")
            ).to_contain_text("Maintenance")
            expect(
                breakdown.locator(".run-roster.works .run-participant")
            ).to_contain_text(["Lost during", "0 Gb"])
            all_read(page)
            breakdown.get_by_text("Lost during", exact=True).hover()
            expect(popup).to_contain_text(
                "The same loss can appear under both a failure and maintenance."
            )
            screen(page, f"run?{rollout}&from=1200&to=3000&at=1800&by=operation")
            expect(page.locator(".run-moment-reading")).to_contain_text(
                "Interval · 2,880 Gb"
            )
            expect(page.locator(".run-loss-key")).to_contain_text(
                "Time range · 3,600 Gb · Dropped"
            )
            expect(page.locator(".run-track-legend")).to_contain_text(
                "Planned maintenance"
            )

            screen(page, f"run?{rollout}&tab=work")
            all_read(page)
            detail = page.locator(".run-details > details")
            if not detail.evaluate("node => node.open"):
                detail.locator(":scope > summary").click()
            work = page.locator(".run-work")
            expect(
                work.get_by_role("columnheader", name="Maintenance", exact=True)
            ).to_be_visible()
            work.get_by_text("Most at once", exact=True).hover()
            expect(popup).to_contain_text(
                "The largest number of maintenance tasks under way at the same time during the run."
            )
            wait = (
                work.locator("[data-tip]:visible")
                .filter(has_text=f"{limit} · 1 of 1 used")
                .first
            )
            wait.hover()
            expect(popup).to_contain_text(f"{limit}, 1 of 1 used")
            screen(page, f"run?{rollout}&tab=events")
            all_read(page)
            events = open_events(page)
            for target, label in (
                ("os on S[1]", "Maintenance started"),
                ("silent on S[3]", "Drain ended"),
            ):
                line = f"{target} · {label}"
                event = open_event(events, line)
                expect(event).to_have_text(line)
                event.hover()
                expect(popup).to_contain_text(f"{label} for {target}")
            for kind, name, target in examples:
                event = open_event(events, f"{name} on {target} · {kind} · {limit}")
                expect(event.locator(".event-fields > span")).to_have_text(
                    [f"{name} on {target}", limit, "1 of 1 used"]
                )
                if width == 390:
                    cell_width, row_height = event.evaluate(
                        """node => [
                            node.closest('td').clientWidth,
                            node.getBoundingClientRect().height
                        ]"""
                    )
                    assert cell_width >= 120 and row_height <= 160, (
                        f"{kind} at {width}px: {cell_width=}, {row_height=}"
                    )
                event.hover()
                expect(popup).to_contain_text(
                    f"{kind} for {name} on {target}: {limit}, 1 of 1 used"
                )
            fits(page)

            screen(page, f"case?{rollout}&tab=path")
            facts = history(page)
            for kind, name, target in examples:
                event = facts.filter(
                    has_text=f"{name} on {target} · {kind} · {limit}"
                ).first
                expect(event.locator(":scope > span")).to_have_text(
                    [f"{name} on {target}", limit, "1 of 1 used"]
                )
                event.click()
                expect(popup).to_contain_text(
                    f"{kind} for {name} on {target}: {limit}, 1 of 1 used"
                )
            fits(page)
    print("PASS event fields and explanations in Run and Case", flush=True)


def check_outages(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    month = OUTAGE_STUDY.replace("horizon: 4", "horizon: 2592000").replace(
        "time_outputs: {delivery: true}",
        "time_outputs: {delivery: true, recovery: true}",
    )
    plan = publish_study(entrypoint, root / "outages", month)
    with workspace(browser, entrypoint, root / "outages-ui", plan.parent) as page:
        page.set_viewport_size({"width": 1280, "height": 844})
        record = min(plan.parent.glob("*.run.json"))
        screen(page, f"results?record={record.name}")
        # The only run of a record opens at once, and the way up leads to its list.
        expect(page).to_have_url(re.compile(r"#/run\?"))
        link(page, "‹ All runs").click()
        link(page, "Run 0").click()
        loss = page.get_by_role("group", name="Lost volume", exact=True)
        expect(loss.get_by_role("status")).to_have_text("2 Gb")
        expect(page).to_have_url(re.compile(r"#/run\?"))
        chart = page.get_by_role("slider", name="Lost traffic over time")
        map_plot = page.locator(".run-map svg").first
        expect(map_plot).to_be_visible()
        expect(
            page.get_by_role("heading", name="Traffic loss over time")
        ).to_have_count(0)
        expect(page.get_by_role("link", name="Peak period")).to_have_count(0)
        breakdown = page.get_by_role("region", name="Lost volume by")
        expect(breakdown).to_contain_text("A – B · wire")
        interval = table(page, "Events over time")
        named = link(interval, "A – B · wire down")
        expect(named).to_have_attribute("href", re.compile(r"^#/case\?.*event=1/1"))
        expect(chart.locator("title")).to_have_text(
            "Drag over the graph or enter a time range."
        )
        expect(
            interval.get_by_role("columnheader", name="Lost volume")
        ).to_have_attribute("aria-sort", "descending")
        button(interval, "Convergence time, ms").click()
        expect(page).to_have_url(re.compile(r"order=convergence"))
        expect(
            interval.get_by_role("columnheader", name="Convergence time, ms")
        ).to_have_attribute("aria-sort", "descending")
        time_order = button(interval, "Time")
        time_order.press("Enter")
        expect(
            interval.get_by_role("columnheader", name="Time", exact=True)
        ).to_have_attribute("aria-sort", "ascending")
        expect(time_order).to_be_focused()
        lane = breakdown.locator(".run-participants .run-lane").first
        assert (plot := chart.bounding_box())
        assert (bar := lane.bounding_box())
        assert plot["width"] > 140
        assert abs(plot["x"] - bar["x"]) < 1 and abs(plot["width"] - bar["width"]) < 1
        assert (
            reading := breakdown.locator(".run-participant-lost").first.bounding_box()
        )
        assert reading["x"] >= bar["x"] + bar["width"] - 1
        assert (map_box := map_plot.bounding_box())
        assert (events_box := page.locator(".run-events").bounding_box())
        assert map_box["x"] >= events_box["x"] + events_box["width"]
        assert map_box["y"] < events_box["y"] + events_box["height"]
        assert map_box["y"] < 844
        assert interval.locator("..").evaluate(
            "node => node.scrollWidth <= node.clientWidth"
        )
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert (plot := chart.bounding_box())
        assert (bar := lane.bounding_box())
        assert plot["width"] >= 300, plot
        assert abs(plot["x"] - bar["x"]) < 1 and abs(plot["width"] - bar["width"]) < 1
        window = link(interval, "0:00:01")
        expect(interval.locator("tbody tr").first).to_contain_text("A – B · wire down")
        window.hover()
        expect(page.get_by_role("tooltip")).to_have_text("1 s – 3 s")
        window.click()
        expect(page).to_have_url(re.compile(r"from=1/1.*to=3/1"))
        expect(loss.get_by_role("status")).to_have_text("2 Gb")

        def loss_below_the_peak(route: Route) -> None:
            response = route.fetch()
            if not response.ok or route.request.post_data_json.get("map_losses_only"):
                route.fulfill(response=response)
                return
            data = response.json()
            chart = data["chart"]
            (original,) = chart["causes"]
            assert original["cause"] == "capacity", original
            assert chart["volume"]["exact"] in ("2", "2/1")
            half = {**original["volume"], "approx": 1, "exact": "1/1"}
            # A micro-loop contributes to the total without winning a bucket on the chart.
            chart["causes"] = [
                {**original, "volume": half},
                {"cause": "loop", "volume": half},
            ]
            route.fulfill(response=response, json=data)

        with changed_answers(page, "**/api/v1/screens/run", loss_below_the_peak):
            for width in WIDTHS:
                page.set_viewport_size({"width": width, "height": 844})
                page.reload()
                expect(chart).to_be_visible()
                expect(chart.locator('path[data-cause="loop"]')).to_have_count(0)
                legend = page.locator(".run-loss-key > span[title]")
                expect(legend).to_have_count(2)
                amounts = legend.evaluate_all(
                    "entries => entries.map(entry => entry.title)"
                )
                total = loss.get_by_role("status").inner_text()
                assert all(amount.endswith(" Gb") for amount in amounts), amounts
                assert (
                    f"{sum(int(amount.removesuffix(' Gb')) for amount in amounts)} Gb"
                    == total
                )
    print(
        "PASS an outage study opens a timed run and its exact loss interval", flush=True
    )


def check_launch(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    plan = publish_study(entrypoint, root / "launch", GROUPED_STUDY)
    record = next(plan.parent.rglob("*.run.json"))
    source = plan.parent / "study.yaml"
    for label, target in (
        ("folder", plan.parent),
        ("file", source),
        ("record", record),
        ("plan", plan),
    ):
        with workspace(browser, entrypoint, root / f"launch-{label}", target) as page:
            expect(button(page, "Help")).to_be_visible()
            assert urlsplit(page.url).path == "/"
            if target.is_dir():
                model_file(page, source.name)
            elif target == plan:
                expect(link(page.get_by_role("main"), "Study")).to_be_visible()
            elif target == record:
                expect(answers(page)).to_be_visible()
            else:
                expect(button(page, source.name)).to_be_visible()
                expect(
                    page.get_by_role("group", name="Network", exact=True)
                ).to_be_visible()
                page.locator("button[data-action=file]").click()
                page.get_by_role("menuitem", name="Libraries and results…").click()
                explains(
                    page.locator("dialog").get_by_text("No project folder"),
                    "Open the folder of the model with netlab ui to choose libraries and results.",
                    touch=False,
                )
    print("PASS netlab ui opens a folder, model, record and plan at /", flush=True)


def check_project_notices(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    held: list[Route] = []
    pending: list[Route] = []
    holding = False

    def hold_events(route: Route) -> None:
        if holding:
            held.append(route)
        else:
            route.continue_()

    def hold_job(route: Route) -> None:
        pending.append(route)

    def held_start(page: Page) -> Route:
        action = button(page, "Run")
        expect(action).to_be_enabled()
        action.click()
        for _ in range(WAIT // 50):
            if pending:
                return pending.pop()
            page.wait_for_timeout(50)
        raise AssertionError("No run request")

    for width in WIDTHS:
        with workspace(browser, entrypoint, root / f"project-notices-{width}") as page:
            page.set_viewport_size({"width": width, "height": 844})
            banner = page.locator("div.notice")
            results = banner.get_by_role("button", name="Open the results")
            expect(banner).to_contain_text(
                re.compile(r"\S.* · Finished"), timeout=JOB_WAIT
            )
            expect(results).to_be_visible()

            events = "**/api/v1/jobs/*/events"
            holding = True
            page.route(events, hold_events)
            page.locator("button[data-action=file]").click()
            with page.expect_response(
                lambda reply: reply.url.endswith("/api/v1/open")
            ) as opened:
                page.get_by_role("menuitem", name="Timed outage", exact=True).click()
            job = opened.value.json()["job"]
            assert job["source"] == "timed_outage.yaml"
            record = job["rows"][0]["id"]
            expect(page.locator("button[data-action=file]")).to_have_attribute(
                "title", "timed_outage.yaml", timeout=JOB_WAIT
            )
            if job["status"] == "running":
                expect(banner).to_be_hidden()
            holding = False
            while held:
                held.pop(0).continue_()
            expect(banner).to_contain_text("Timed outage · Finished", timeout=JOB_WAIT)
            results.click()
            expect(banner).to_be_hidden()
            expect(page).to_have_url(re.compile(rf"record={re.escape(record)}(?:&|$)"))
            # The example has one question with one run over time, which opens at once.
            expect(page).to_have_url(re.compile(r"#/run\?.*question=timed"))
            lost = page.get_by_role("group", name="Lost volume", exact=True)
            expect(lost).to_contain_text("4 Gb", timeout=JOB_WAIT)
            fits(page)
            link(page, re.compile("All runs")).click()
            expect(table(page, "Runs (1)")).to_contain_text("Run 0")
            fits(page)
        print(f"PASS example run notices and results at {width} px", flush=True)

        project = root / f"notice-files-{width}"
        for folder in ("north", "south"):
            model = project / folder / "gate.yaml"
            model.parent.mkdir(parents=True)
            model.write_text(MODEL, encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"run-notices-{width}",
            project,
            address="/#/model?file=north/gate.yaml",
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            banner = page.locator("div.notice")
            page.route("**/api/v1/jobs", hold_job)

            first = held_start(page)
            screen(page, "model?file=south/gate.yaml")
            first.continue_()
            expect(banner).to_contain_text("north/gate · Finished", timeout=JOB_WAIT)

            second = held_start(page)
            expect(banner).to_contain_text("north/gate · Finished")
            screen(page, "model?file=north/gate.yaml")
            second.continue_()
            expect(banner).to_contain_text("south/gate · Finished", timeout=JOB_WAIT)

            screen(page, "model?file=south/gate.yaml")
            repeated = held_start(page)
            expect(banner).to_be_hidden()
            repeated.continue_()
            expect(page).to_have_url(
                re.compile(r"#/results\?record="), timeout=JOB_WAIT
            )
        print(
            f"PASS same-file and different-file run notices at {width} px", flush=True
        )


def check_study_files(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """A study of two files has its own name, and Run is for the file of the chosen run."""
    project = root / "sizes"
    project.mkdir()
    report = {
        "metrics": ["delivered"],
        "placement": "by-link",
        "axis": "size",
        "baseline": "small",
    }
    jobs = []
    for name, capacity in (("small", 10), ("large", 20)):
        model = project / f"{name}.yaml"
        text = RESULTS_MODEL.replace("capacity: 10", f"capacity: {capacity}")
        model.write_text(text, encoding="utf-8")
        jobs.append(
            ModelJob(
                name,
                model,
                project / f"{name}.run.json",
                workers=1,
                coordinates={"size": name},
                **readings(report),
            )
        )
    write_plan(project / "sizes.plan.json", run_jobs(jobs, report=report).study)
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"study-files-{width}",
            project,
            touch=width == WIDTHS[1],
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            screen(page, "study?record=sizes.plan.json")
            file = page.locator("header [data-action=file]")
            status = page.locator("footer.status")
            said = page.get_by_role("region", name="Recorded input versions")
            expect(status).to_contain_text("small.yaml · ✓ No errors", timeout=JOB_WAIT)
            expect(file).to_have_text(re.compile("^sizes"))
            expect(file).to_have_attribute(
                "title", "small.yaml\nlarge.yaml\nsizes.plan.json"
            )
            expect(said).to_be_hidden()
            fits(page)
            page.locator(".study-overview-table thead").get_by_role(
                "button", name="size large", exact=True
            ).click()
            expect(status).to_contain_text("large.yaml · ✓ No errors")
            expect(file).to_have_text(re.compile("^sizes"))
            run = page.locator("header [data-action=run]")
            # The other file has changed. What Run is for stays in sight, on a phone on the button.
            model = project / "small.yaml"
            kept = model.read_bytes()
            model.write_bytes(kept + b"# later\n")
            page.reload()
            expect(said).to_contain_text("small.yaml · Changed")
            said.get_by_text("Changed", exact=True).click()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "This input has changed since this run."
            )
            page.keyboard.press("Escape")
            expect(run).to_be_enabled(timeout=JOB_WAIT)
            phone = width != WIDTHS[0]
            named = run.get_by_text("large.yaml") if phone else status
            expect(named).to_be_visible()
            expect(named).to_contain_text("large.yaml")
            fits(page)
            model.write_bytes(kept)
            page.reload()
            expect(status).to_contain_text("large.yaml · ✓ No errors")
            expect(run).to_have_text(re.compile(r"^Run"))
            expect(run.locator(".run-target")).to_be_hidden()
            # Results lead back to the study and the chosen variant, and its file is open in the editor by then.
            sections = page.locator("header nav.tabs")
            link(sections, "Model").click()
            expect(file).to_have_text(re.compile(r"^large\.yaml"))
            expect(status).to_contain_text("No errors", timeout=JOB_WAIT)
            link(sections, "Results").click()
            expect(page).to_have_url(
                re.compile(r"study\?record=sizes\.plan\.json.*variant=[^&]*large")
            )
            expect(status).to_contain_text("large.yaml · ✓ No errors")
            # Nobody has chosen a run in Tables, and that is told without a pointer over the button.
            study = page.evaluate("location.hash")
            screen(page, "tables?record=sizes.plan.json&table=runs")
            expect(status).to_have_text("Choose a run of the study.")
            expect(run).to_be_disabled()
            page.evaluate("address => { location.hash = address; }", study)
            expect(status).to_contain_text("large.yaml · ✓ No errors")
            with page.expect_response("**/api/v1/jobs") as started:
                run.click()
            assert started.value.ok
            expect(file).to_have_text(re.compile(r"^large\.yaml"), timeout=JOB_WAIT)
    print(
        "PASS a study of several files is named, and its chosen file runs", flush=True
    )


def check_record_header(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "record-header"
    project.mkdir()
    model = project / "network.yaml"
    example = package_files("netlab_ui").joinpath("examples", "static-timed-cut.yaml")
    model.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    (project / "other.yaml").write_text("network: {}\n", encoding="utf-8")
    record = project / "earlier.run.json"
    answer = run_jobs([ModelJob("cut", model, record, workers=1)])["cut"]
    assert answer.status == "completed", answer.reason
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"record-header-{width}",
            project,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_file(page, "other.yaml")
            file = page.locator("header [data-action=file]")
            run = page.locator("header [data-action=run]")
            original_run = run.bounding_box()
            assert original_run is not None
            for address in (
                f"results?record={record.name}",
                f"case?record={record.name}&question=duct-cut&case=1",
                f"run?record={record.name}&question=duct-timeline&run=0",
                f"tables?record={record.name}&table=cases",
            ):
                screen(page, address)
                expect(file).to_have_text(re.compile(r"^network\.yaml"))
                expect(file).to_have_attribute("title", f"network.yaml\n{record.name}")
                expect(run).to_be_enabled(timeout=JOB_WAIT)
                expect(page.locator("footer.status")).to_contain_text(
                    re.compile(r"✓ No errors\s*Saved")
                )
                position = run.bounding_box()
                assert position is not None
                assert (
                    abs(
                        position["x"]
                        + position["width"]
                        - original_run["x"]
                        - original_run["width"]
                    )
                    < 1
                ), (width, address, original_run, position)
                assert file.evaluate("(node) => node.scrollWidth <= node.clientWidth")
                fits(page)
            file.click()
            expect(
                page.get_by_role("menu", name="Files").get_by_title(
                    record.name, exact=True
                )
            ).to_have_text(re.compile(r"^network\.yaml, "))
            page.keyboard.press("Escape")
            with page.expect_response("**/api/v1/jobs") as started:
                run.click()
            assert started.value.ok
            expected = started.value.json()["rows"][0]["id"]
            expect(page).to_have_url(
                re.compile(rf"record={re.escape(expected)}(?:&|$)"), timeout=JOB_WAIT
            )
            expect(file).to_have_text(re.compile(r"^network\.yaml"))
            expect(run).to_be_enabled(timeout=JOB_WAIT)
            model_file(page, model.name)
            open_yaml(page)
            editor = page.get_by_role("textbox", name="Model", exact=True)
            before = model.read_text(encoding="utf-8")
            changed = f"# Checked draft at {width} px\n{before}"
            replace_source(editor, changed)
            expect(page.locator("footer.status")).to_contain_text("Not saved")
            screen(page, f"results?record={record.name}")
            expect(run).to_be_enabled(timeout=JOB_WAIT)
            assert model.read_text(encoding="utf-8") == before
            with (
                page.expect_response("**/api/v1/save") as saved,
                page.expect_response("**/api/v1/jobs") as started,
            ):
                run.click()
            assert saved.value.ok and started.value.ok
            assert saved.value.request.post_data_json["text"] == changed
            assert (
                started.value.request.post_data_json["model"]["revision"]
                == saved.value.json()["revision"]
            )
            assert model.read_text(encoding="utf-8") == changed
            expected = started.value.json()["rows"][0]["id"]
            expect(page).to_have_url(
                re.compile(rf"record={re.escape(expected)}(?:&|$)"), timeout=JOB_WAIT
            )
            expect(run).to_be_enabled(timeout=JOB_WAIT)
            moved = model.with_name("retired.yaml")
            model.rename(moved)
            try:
                screen(page, f"run?record={record.name}&question=duct-timeline&run=0")
                versions = page.get_by_role("region", name="Recorded input versions")
                expect(versions).to_be_visible()
                unavailable = page.locator("footer.status").get_by_text(
                    "Unavailable", exact=True
                )
                expect(unavailable).to_have_count(1)
                versions.get_by_text("Unavailable", exact=True).click()
                expect(page.get_by_role("tooltip")).to_contain_text(
                    "The source or its inputs are unavailable, "
                    "so choose “Use the model of this run” to open the saved model."
                )
                page.keyboard.press("Escape")
                if width == 390:
                    button(page, "What to do").click()
                    restore = page.get_by_role(
                        "menuitem", name="Use the model of this run"
                    )
                else:
                    restore = button(page, "Use the model of this run")
                restore.click()
                expect(page).to_have_url(re.compile(r"#/model(?:\?|$)"))
                screen(page, "results?record=gone.run.json")
                main = page.get_by_role("main")
                expect(main).to_contain_text(
                    "The file gone.run.json is missing from this project, "
                    "so choose another record in Files."
                )
                button(main, "Files").click()
                expect(
                    page.get_by_role("menu", name="Files").get_by_title(
                        record.name, exact=True
                    )
                ).to_be_visible()
            finally:
                moved.rename(model)
    print(
        "PASS the record header names and reruns the recorded model at both widths",
        flush=True,
    )


def project_frame(page: Page) -> None:
    """Use the real frame with a deterministic server and a small editable page."""
    scripts = {
        "main.js": """
import { createFiles } from './frame/files.js';
import { openFrame } from './frame/frame.js';

const job = (name, status, revision = 0) => ({ id: name, model: `${name}.yaml`, status, revision, rows: [{
  name: 'one', state: status === 'completed' ? 'published' : 'running',
  ...status === 'completed' ? { record: { path: `${name}.run.json`, content_sha256: name } } : {},
}] });
const examples = [{ id: 'first', name: 'First example' }, { id: 'second', name: 'Second example' }];
function make(name, run = null) {
  const file = { id: name, name: `${name}.yaml`, kind: 'model' };
  const record = { id: `${name}-record`, name: `${name}.run.json`, kind: 'run' };
  return { name, location: name, files: [file], inventory: [file, record], examples, job: run,
    can_create_model: true, new_model_prefix: name };
}
const waiting = new Map(), test = window.frameTest = { opened: [] };
let project = make('old');
const transport = {
  async request(path, body, { signal } = {}) {
    if (path === '/screens/inputs') return { changes: [] };
    if (path === '/preview/drawing') {
      if (test.blockCheck) {
        test.blockCheck = false;
        test.checkSignal = signal;
        await new Promise((done, reject) => {
          signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
        });
      }
      return {};
    }
    if (path === '/source') {
      if (body.id === 'first') await new Promise(done => { test.releaseSource = done; });
      return { text: `${body.id}: one`, revision: body.id };
    }
    if (path === '/open' && body.example) {
      if (test.refuse) throw Object.assign(new Error('The run is still going in this project.'), { code: 'running' });
      const { example } = body;
      if (example === 'first') {
        test.checkWasAborted = test.checkSignal?.aborted;
        await new Promise(done => { test.releaseOpen = done; });
      }
      test.opened.push(example);
      project = make(example, job(example, example === 'first' ? 'running' : 'completed'));
    }
    if (path === '/jobs') {
      if (test.blockRun) await new Promise(done => { test.releaseRun = done; });
      project = { ...project, job: { ...job('mine', 'running'), elapsed_seconds: 7 } };
    }
    if (path === '/save') {
      test.saved = body;
      const file = { id: body.name, name: body.name, kind: 'model', revision: 'saved' };
      project.files.push(file);
      project.inventory.push(file);
      return file;
    }
    if (path.endsWith('/cancel')) {
      const { id } = project.job;
      project = { ...project, job: job(id, 'cancelled', 1) };
      waiting.get(id)(project.job);
    }
    if (path === '/jobs' || path.endsWith('/cancel')) return project.job;
    const record = body?.id?.endsWith('-record') ? body.id.slice(0, -7) : project.name;
    return structuredClone({ ...project, record_revision: record });
  },
  async *stream(path, { signal }) {
    const id = path.split('/')[2];
    const next = await new Promise(done => {
      signal.addEventListener('abort', () => done(null), { once: true });
      waiting.set(id, done);
    });
    if (next) yield next;
  },
};
test.external = name => { project = make(name, job(name, 'running')); };
test.foreignRun = () => { project.job = job('foreign', 'running'); };
test.following = id => waiting.has(id);
test.complete = id => {
  project.job = job(id, 'completed', 1);
  project.inventory.push({ id: `${id}-record`, name: `${id}.run.json`, kind: 'run' });
  waiting.get(id)(project.job);
};
const files = createFiles(project);
await openFrame(document.body, { transport, files, pages: [
  { id: 'model', section: 'model' }, { id: 'results', section: 'results' },
] });
""",
        "pages/model/page.js": """
import { element } from '../../dom.js';
import { createCheck } from './check.js';
import { save } from './save.js';
export function mount(host, app) {
  const test = window.frameTest;
  test.app = app;
  const editor = element('textarea', { 'aria-label': 'Source' });
  editor.addEventListener('input', () => app.draft.edit(editor.value));
  host.replaceChildren(editor);
  const check = createCheck(app.request, () => {
    const { text, id, revision, opening } = app.draft;
    return { text, id, revision, opening, row: 0, files: [], chosen: { libraries: [], results: [] } };
  }, { onAnswer() {}, onWait() {} });
  test.checkAgain = () => check.again();
  return {
    async show(state, visit) {
      if (state.file && state.file !== app.draft.file) {
        const file = await app.files.find(state.file, visit);
        await app.draft.open(file, state.file, visit);
      }
      editor.value = app.draft.text;
      check.show(app.place, app.draftCheck);
    },
    actions: () => [{ id: 'save', label: 'Save', disabled: !app.draft.changed,
      run: visit => save(app, { answer: { text: app.draft.text }, still: () => true, keep() {} }, visit) }],
  };
}
""",
        "pages/results/page.js": """
export function mount(host) {
  return { show(state) { host.textContent = state.record; } };
}
""",
    }

    def script(route: Route) -> None:
        name = urlsplit(route.request.url).path.removeprefix("/static/")
        route.fulfill(content_type="text/javascript", body=scripts[name])

    page.route(re.compile(r"/static/(main|pages/(model|results)/page)\.js$"), script)


def check_old_numbers(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """What the pages say of a choice leaves with it, before the server has answered the next one."""
    project = root / "old-numbers"
    project.mkdir()
    studied = GROUPED_STUDY.replace(
        "\nquestions:\n",
        "\n  one: {physical: [e1, n1, k1], any: 1}\nquestions:\n",
    ).replace(
        "\nstudy:\n",
        "\n  single: {type: placement, demands: '*', failures: one}\n"
        "study:\n  placement: placed\n",
    )
    publish_study(entrypoint, project / "study", studied)
    model = project / "net.yaml"
    for at, name in enumerate(("other", "old", "new"), 1):
        # The first run has another name for the same failures, so a comparison with it has a warning.
        law = "any-link" if name == "other" else "one-link"
        model.write_text(RESULTS_MODEL.replace("one-link", law), encoding="utf-8")
        path = project / f"{name}.run.json"
        run_jobs([ModelJob("net", model, path, workers=1)])
        os.utime(path, (at * 1000, at * 1000))
    timed = project / "timed.yaml"
    timed.write_text(KEYBOARD_MODEL, encoding="utf-8")
    run_jobs([ModelJob("timed", timed, project / "timed.run.json", workers=1)])
    # The model has changed since this run, and the status line says so.
    timed.write_text(KEYBOARD_MODEL.replace("rate: 6", "rate: 7"), encoding="utf-8")
    late = project / "late.yaml"
    late.write_text(TWO_EVENTS_MODEL, encoding="utf-8")
    kept = TimeSelection(delivery=True, recovery=True)
    path = project / "late.run.json"
    run_jobs([ModelJob("late", late, path, workers=1, time_outputs=kept)])

    def second_question(page: Page) -> None:
        button(page, "One node fails (3)").click()

    def another_run(page: Page) -> None:
        chooser = page.get_by_label("Compare with", exact=True)
        chooser.focus()
        chooser.select_option("new.run.json")

    def no_run(page: Page) -> None:
        button(page, "One node fails (3)").hover()
        expect(page.locator("#tip")).to_have_text("Question by-node")
        warnings = page.locator(".results details.compared")
        warnings.locator("summary").click()
        expect(warnings).to_have_attribute("open", "")
        page.get_by_label("Compare with", exact=True).select_option("")

    def another_baseline(page: Page) -> None:
        chooser = page.get_by_role("combobox", name="Baseline", exact=True)
        chooser.focus()
        chooser.select_option(label="design large")

    def another_study_question(page: Page) -> None:
        page.locator(".study-questions a:not([aria-current])").click()

    def another_table(page: Page) -> None:
        page.locator(".tables-tabs a:not([aria-current])").first.click()

    def another_table_question(page: Page) -> None:
        chooser = page.locator("[data-focus=question]")
        chooser.focus()
        chooser.select_option(label="single · one")

    def another_filter(page: Page) -> None:
        page.get_by_label("Filter column", exact=True).select_option(label="design")
        page.get_by_label("Filter value", exact=True).fill("small")
        page.get_by_label("Filter value", exact=True).press("Enter")

    def another_order(page: Page) -> None:
        page.locator(".tables-content thead button").first.click()

    def next_failure(page: Page) -> None:
        page.locator(".case-way .go[href]").last.click()

    held: list[Route] | None = None

    def hold(route: Route) -> None:
        if held is None:
            route.fallback()
        else:
            held.append(route)

    def warning_arrives_under_tooltip(page: Page) -> None:
        nonlocal held
        compare = "**/api/v1/screens/compare"
        held = []
        end = give_to(page, compare, hold)
        with page.expect_request(compare):
            screen(page, "results?record=old.run.json&versus=other.run.json")
        trigger = button(page, "One node fails (3)")
        trigger.hover()
        expect(page.locator("#tip")).to_have_text("Question by-node")
        trigger.evaluate("""trigger => {
          window.warningPress = new Promise(resolve => {
            const tip = document.querySelector('#tip');
            const drawn = new MutationObserver(() => {
              const summary = document.querySelector('.results details.compared summary');
              if (!summary || trigger.isConnected) return;
              drawn.disconnect();
              // Press where the pointer would land, after the draw and before the browser can paint.
              queueMicrotask(() => {
                const { left, top, width, height } = summary.getBoundingClientRect();
                const hit = document.elementFromPoint(left + width / 2, top + height / 2);
                const oldTip = tip.isConnected;
                hit?.click();
                resolve([oldTip, summary.contains(hit), summary.parentElement.open]);
              });
            });
            drawn.observe(document.querySelector('main'), { childList: true, subtree: true });
            setTimeout(() => { drawn.disconnect(); resolve(null); }, 10000);
          });
        }""")
        waiting, held = held, None
        for route in waiting:
            route.continue_()
        expect(page.locator(".results details.compared summary")).to_be_visible()
        assert page.evaluate("window.warningPress") == [False, True, True]
        end()

    def later_then_loss(page: Page) -> None:
        """The time and the tab are two choices, and the second does not wait for the answer to the first."""
        nonlocal held
        screen(page, "case?record=timed.run.json&question=timed&run=1&at=0&tab=path")
        case = page.locator("main > section:not([hidden])")
        when, panel = case.locator(".when output"), case.locator(".side-body")
        map_paint = case.locator(".map-room .wire.failed")
        loss = link(case, "Loss")
        before = "0 s"
        expect(when).to_have_text(before)
        expect(panel).to_be_visible()
        expect(map_paint).to_have_count(1)
        highest = case.locator(".figures [data-metric=utilization]")
        whole = case.locator(".figures > :not([data-metric=utilization])")
        said = whole.all_inner_texts()
        assert said
        expect(highest.locator("output")).to_contain_text("%")
        versions = page.get_by_role("region", name="Recorded input versions")
        expect(versions).to_be_visible()
        page.evaluate(
            """() => {
              window.tops = [];
              const look = () => {
                const { y, bottom } = document.querySelector("main").getBoundingClientRect();
                const place = `${y} to ${bottom}`;
                if (tops.at(-1) !== place) tops.push(place);
                requestAnimationFrame(look);
              };
              look();
            }"""
        )
        held = []
        end = give_to(page, record, hold)
        with page.expect_request(record):
            button(case, "Later").click()
        expect(when).not_to_have_text(before)
        after = when.inner_text()
        expect(panel).to_be_hidden()
        expect(map_paint).to_have_count(0)
        # The numbers of the whole failure do not depend on the time. The fullest link does.
        expect(case.locator(".figures")).to_be_visible()
        assert whole.all_inner_texts() == said
        expect(highest.locator("output")).to_have_text("…")
        with page.expect_request(record):
            loss.click()
        waiting, held = held, None
        for route in waiting:
            route.continue_()
        expect(panel.locator(".moment")).to_contain_text(after)
        expect(panel).to_be_visible()
        expect(highest.locator("output")).to_contain_text("%")
        expect(when).to_have_text(after)
        expect(loss).to_have_attribute("aria-current", "true")
        assert "at=0&" not in page.url and "tab=loss" in page.url, page.url
        # The same inputs are asked again at each step, and what is said of them keeps its place.
        expect(page.locator("footer.status")).not_to_contain_text("Loading")
        assert len(page.evaluate("tops")) == 1, page.evaluate("tops")
        end()

    def the_model_of_the_run(page: Page) -> None:
        """A changed model is said in the status line, which is as high without it."""
        said = page.get_by_role("region", name="Recorded input versions")
        with page.expect_response(re.compile("/screens/inputs$")):
            screen(page, "results?record=new.run.json")
        expect(page.locator("footer.status")).not_to_contain_text("Loading")
        expect(said).to_be_hidden()
        place = page.locator("main").bounding_box()
        button(page, re.compile("net.yaml")).click()
        use = page.get_by_role("menuitem", name="Use the model of this run")
        expect(use).to_be_visible()
        page.keyboard.press("Escape")
        screen(page, "results?record=timed.run.json")
        changed = said.get_by_text("Model changed", exact=True)
        expect(changed).to_be_visible()
        changed.click()
        expect(page.get_by_role("tooltip")).to_contain_text(
            "The model has changed since this run."
        )
        page.keyboard.press("Escape")
        assert page.locator("main").bounding_box() == place
        assert not page.evaluate("document.body.scrollWidth > innerWidth")
        shown = said.get_by_role("button")
        if page.evaluate("innerWidth") < WIDTHS[0]:
            button(said, "What to do").click()
            shown = page.get_by_role("menuitem")
        expect(shown).to_have_text(
            ["Run again", "Use the model of this run", "Input versions"]
        )
        shown.last.click()
        versions = page.get_by_role("dialog", name="Recorded input versions")
        expect(versions).to_contain_text("timed.yaml")
        button(versions, "Close").click()
        if page.evaluate("innerWidth") < WIDTHS[0]:
            button(said, "What to do").click()
            screen(page, "results?record=new.run.json")
            expect(page.get_by_role("menu")).to_have_count(0)

    def back_to_run(page: Page) -> None:
        """The way back is of the event that a person has chosen, also before the page has read it."""
        nonlocal held
        rows = []
        for waits in (False, True):
            screen(page, "run?record=late.run.json&question=timed&run=1")
            shown = page.locator("main > section:not([hidden])")
            shown.get_by_role("link", name=re.compile("^A – B down")).first.click()
            back, following = shown.locator("a.up"), link(shown, "Next event")
            drawing = shown.locator(".map-room svg.drawing")
            expect(drawing).to_be_visible()
            expect(page.locator("footer.status")).not_to_contain_text("Loading")
            end = give_to(page, record, hold)
            held = [] if waits else None
            with page.expect_request(record):
                following.click()
            if waits:
                # The first answer is about the event, and the second about its network at that time.
                # The page has sent its request a little before the route holds it.
                deadline = monotonic() + 15
                while not held and monotonic() < deadline:
                    page.wait_for_timeout(20)
                assert held, "the request about the event was not held"
                with page.expect_request(record):
                    held.pop(0).continue_()
                expect(shown.locator(".since")).to_have_text("150 ms")
                expect(drawing).to_be_visible()
                expect(shown.locator(".wire.failed")).to_have_count(0)
                expect(link(shown, "Loss")).to_have_attribute(
                    "href", re.compile("event=150")
                )
            else:
                expect(shown.locator(".since")).to_have_text("150 ms")
                expect(page.locator("footer.status")).not_to_contain_text("Loading")
            back.click()
            waiting, held = held, None
            for route in waiting or ():
                route.continue_()
            chosen = shown.locator("tr[aria-current=time]")
            expect(chosen).to_have_count(1)
            expect(page.locator("footer.status")).not_to_contain_text("Loading")
            rows.append((chosen.inner_text(), page.evaluate("location.hash")))
            end()
        assert rows[0] == rows[1] and "150" in rows[0][0], rows

    record, table = "**/api/v1/screens/record", "**/api/v1/screens/table"
    variants = "**/api/v1/screens/variants"
    study = "record=study/study.plan.json"
    results = "results?record=old.run.json"
    totals = ".tables-content tfoot", ".tables-paging [role=status]"
    # The page, the answer that is held, the choice, what leaves with it and what stays, and the links that have a part
    # of the new address at once.
    choices: tuple[
        tuple[
            str,
            str,
            Callable[[Page], None],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, str] | None,
        ],
        ...,
    ] = (
        (results, record, second_question, (".losses", ".figures"), (".head",), None),
        (
            f"{results}&versus=other.run.json",
            record,
            another_run,
            (".vs", "details.compared"),
            (".losses", "select:focus"),
            (".losses tbody a", "versus=new.run.json"),
        ),
        (
            f"{results}&versus=other.run.json",
            record,
            no_run,
            (".vs", "details.compared"),
            (".losses",),
            None,
        ),
        (
            f"study?{study}&metrics=all",
            variants,
            another_baseline,
            ("table.compare td",),
            ("select:focus",),
            None,
        ),
        (
            f"study?{study}&metrics=all",
            variants,
            another_study_question,
            ("table.compare td",),
            (".study-questions",),
            (".study-detail-links a[href^='#/tables']", "single"),
        ),
        (
            f"tables?{study}",
            table,
            another_table,
            (".tables-content tbody", ".tables-count", *totals),
            (".tables-tabs",),
            None,
        ),
        (
            f"tables?{study}",
            table,
            another_table_question,
            (".tables-content tbody", ".tables-count", ".tables-tabs", *totals),
            ("select:focus",),
            None,
        ),
        (
            f"tables?{study}",
            table,
            another_filter,
            (".tables-content tbody", ".tables-count", *totals),
            (".tables-tabs", "input:focus"),
            None,
        ),
        (
            f"tables?{study}",
            table,
            another_order,
            (".tables-content tbody",),
            (".tables-count", *totals),
            None,
        ),
        (
            "case?record=old.run.json&question=by-link&study=0&case=1",
            record,
            next_failure,
            (
                ".case-top h1",
                ".figures",
                ".map-room .wire.failed",
                ".map-room .legend strong",
            ),
            (".go:focus", ".map-room .wire"),
            (".side-tabs a", "case=2"),
        ),
        (
            "case?record=late.run.json&question=timed&run=0&event=0",
            record,
            next_failure,
            (".case-top h1", ".figures", ".course"),
            (".go:focus",),
            (".side-tabs a", "event=150"),
        ),
    )
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"old-numbers-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            # A page that was open before stays in the document.
            shown = page.locator("main > section:not([hidden])")
            warning_arrives_under_tooltip(page)
            screen(page, "results?record=old.run.json")
            for address, answer, choose, leaves, stays, links in choices:
                screen(page, address)
                for one in leaves:
                    expect(shown.locator(one).first).to_be_visible()
                held = []
                end = give_to(page, answer, hold)
                with page.expect_request(answer):
                    choose(page)
                for one in leaves:
                    # What the page has drawn anew does not have it at all.
                    expect(shown.locator(one).first).to_be_hidden()
                for one in stays:
                    expect(shown.locator(one).first).to_be_visible()
                if links:
                    selector, part = links
                    for one in shown.locator(selector).all():
                        expect(one).to_have_attribute(
                            "href", re.compile(re.escape(part))
                        )
                waiting, held = held, None
                for route in waiting:
                    route.continue_()
                if choose is not no_run:
                    for one in leaves:
                        if one != "details.compared":
                            expect(shown.locator(one).first).to_be_visible()
                expect(page.locator("[data-old]")).to_have_count(0)
                end()
            later_then_loss(page)
            back_to_run(page)
            the_model_of_the_run(page)
    print("PASS what a page says of a choice leaves with it", flush=True)


def check_busy_server(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Every page waits for as long as the server reads something else, and goes on by itself."""
    project = root / "busy"
    project.mkdir()
    # A folder with a plan is a study, so the runs of the model stand outside it.
    publish_study(entrypoint, project / "study", GROUPED_STUDY)
    model = project / "net.yaml"
    model.write_text(RESULTS_MODEL, encoding="utf-8")
    for at, name in enumerate(("old", "new"), 1):
        path = project / f"{name}.run.json"
        run_jobs([ModelJob("net", model, path, workers=1)])
        os.utime(path, (at * 1000, at * 1000))
    waiting = "Waiting for NetLab"
    readers = re.compile(
        r"/api/v1/(open|related|source|screens/(inputs|run|record)|preview/)"
    )
    studies = re.compile(r"/api/v1/screens/(variants|table)")
    last = re.compile(f"{studies.pattern}|/api/v1/screens/inputs")
    refused = re.compile("in progress|unavailable|could not|failed", re.IGNORECASE)

    def at_width(width: int) -> None:
        with workspace(
            browser,
            entrypoint,
            root / f"busy-{width}",
            project,
            # The drawing that waits names the version before the save. The page asks for the new one.
            allow_refusal=lambda path, status, body: (
                path == "/api/v1/preview/drawing" and error_code(body) == "conflict"
            ),
        ) as first:
            held: re.Pattern[str] | None = None
            released: Page | None = None

            def answer(route: Route) -> None:
                blocked = (
                    readers
                    if released is not None and route.request.frame.page != released
                    else held
                )
                if blocked is None or not blocked.search(route.request.url):
                    route.fallback()
                    return
                reason = (
                    "record-reading" if studies.search(route.request.url) else "busy"
                )
                refusal = {"code": reason, "message": "Later", "issues": []}
                route.fulfill(status=409, json={"error": refusal})

            first.set_viewport_size({"width": width, "height": 844})
            first.evaluate("location.hash = '#/results?record=new.run.json'")
            origin = first.url.partition("#")[0]
            case = first.locator(".losses tbody a").first.get_attribute("href")
            assert case and case.startswith("#/case?")
            first.context.route("**/*", answer)
            first.goto("about:blank")
            held = readers
            # Each page is opened cold, as after a reload during a long reading.
            addresses = {
                "results": "#/results?record=new.run.json&versus=old.run.json",
                "study": "#/study?record=study/study.plan.json",
                "case": case,
                "tables": "#/tables?record=study/study.plan.json",
                "model": "#/model?file=net.yaml",
            }
            pages = {}
            for name, address in addresses.items():
                page = pages[name] = first.context.new_page()
                page.set_viewport_size({"width": width, "height": 844})
                page.goto(origin + address, wait_until="domcontentloaded")
            for page in pages.values():
                expect(page.locator("footer.status")).to_contain_text(waiting)
            page.wait_for_timeout(9000)
            for name, page in pages.items():
                expect(page.locator("footer.status")).to_contain_text(waiting)
                expect(page.locator("div.notice")).to_be_hidden()
                assert not refused.search(page.locator("body").inner_text()), name
                fits(page)

            # Let Results read its comparison while the other tabs still get refusals.
            # Its own input labels must still wait.
            results = released = pages["results"]
            held = last
            expect(results.locator(".losses td.other")).to_have_count(3, timeout=WAIT)
            label = results.get_by_label("Saved results", exact=True).locator(
                "option:checked"
            )
            expect(label).to_have_text(re.compile("· completed$"))
            expect(results.locator("footer.status")).to_contain_text(waiting)
            released = None
            expect(pages["case"].locator(".map-room .wire.failed").first).to_be_visible(
                timeout=WAIT
            )
            for name in ("study", "tables"):
                expect(pages[name].locator("footer.status")).to_contain_text(
                    "Reading the saved results"
                )
            held = None
            expect(pages["study"].locator("table.compare")).to_be_visible(timeout=WAIT)
            expect(pages["tables"].locator("tbody tr").first).to_be_visible()
            expect(label).to_have_text(re.compile(": as the model is now$"))

            # A person goes on writing and saves while the check of the text waits.
            edited = pages.pop("model")
            for page in pages.values():
                expect(page.locator("footer.status")).not_to_contain_text(waiting)
                page.close()
            edited.bring_to_front()
            status = edited.locator("footer.status")
            expect(status).to_contain_text("No errors")
            held = readers
            if width == 390:
                link(edited, "Outline").click()
            button(edited, "YAML").click()
            edited.locator(".cm-content").click()
            edited.keyboard.press("ControlOrMeta+Home")
            edited.keyboard.insert_text(f"# {width}\n")
            expect(status).to_contain_text(waiting)
            expect(status).to_contain_text("Not saved")
            with edited.expect_response("**/api/v1/save"):
                edited.keyboard.press("ControlOrMeta+s")
            assert model.read_text(encoding="utf-8").startswith(f"# {width}\n")
            expect(status).to_contain_text("Saved")
            expect(status).to_contain_text(waiting)
            held = None
            expect(status).to_contain_text("No errors")
            expect(status).not_to_contain_text(waiting)

    for width in WIDTHS:
        model.write_text(RESULTS_MODEL, encoding="utf-8")
        at_width(width)
    print("PASS every page waits for a busy server and goes on by itself", flush=True)


def check_frame_switch(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    with workspace(
        browser,
        entrypoint,
        root / "frame-switch",
        address="/#/model?file=old.yaml",
        prepare=project_frame,
    ) as page:
        file = page.locator("[data-action=file]")
        notice = page.locator("div.notice")
        editor = page.get_by_role("textbox", name="Source")
        stop = page.locator("header [data-action=stop]")

        def choose(name: str) -> None:
            file.click()
            page.get_by_role("menuitem", name=name, exact=True).click()

        def run() -> None:
            page.evaluate("""async () => {
              const { app } = window.frameTest, { id, revision, text } = app.draft;
              await app.run({ answer: { text, proof: { kind: 'file', id, revision } },
                still: () => true }, {}, { page: 'results', row: 'one', state: { former: 'yes' } });
            }""")

        expect(editor).to_have_value("old: one")
        page.evaluate("frameTest.blockRun = true")
        page.evaluate("""() => {
          const { app } = window.frameTest, { id, revision, text } = app.draft;
          frameTest.starting = app.run({ answer: { text, proof: { kind: 'file', id, revision } },
            still: () => true }, {}, { page: 'results', row: 'one', state: { former: 'yes' } });
        }""")
        page.wait_for_function("() => Boolean(frameTest.releaseRun)")
        header = page.locator("header")
        expect(header.get_by_role("status", name="Progress", exact=True)).to_have_text(
            "Preparing"
        )
        expect(
            page.locator("footer").get_by_role("status", name="Progress")
        ).to_have_count(0)
        expect(stop).to_be_enabled()
        page.evaluate(
            "frameTest.blockRun = false; frameTest.releaseRun(); frameTest.starting"
        )
        expect(
            page.locator("header").get_by_role("button", name="Stop")
        ).to_be_visible()
        expect(header.get_by_role("timer")).to_have_text(
            re.compile(r"[7-9] s|\d{2,} s")
        )
        page.evaluate("frameTest.refuse = true")
        choose("First example")
        expect(notice).to_contain_text("The run is still going in this project.")
        stop.click()
        expect(stop).to_have_count(0)
        expect(notice).to_be_hidden()
        expect(page).to_have_url(re.compile(r"#/results\?file=old\.yaml&stopped=mine$"))
        link(page, "Model").click()
        expect(editor).to_have_value("old: one")
        # Somewhere else the page stays, and a line says how the run has ended.
        run()
        expect(stop).to_be_visible()
        page.evaluate("location.hash = '#/results?record=old.run.json'")
        expect(page.get_by_role("main")).to_contain_text("old.run.json")
        stop.click()
        expect(notice).to_contain_text("0 of 1 run finished")
        expect(page).to_have_url(re.compile(r"record=old\.run\.json"))
        notice.get_by_role("button", name="Close").click()
        link(page, "Model").click()
        expect(editor).to_have_value("old: one")

        page.evaluate("frameTest.foreignRun()")
        choose("First example")
        expect(notice).to_contain_text("The run is still going in this project.")
        page.wait_for_function("() => frameTest.following('foreign')")
        page.evaluate("frameTest.complete('foreign')")
        expect(notice).to_contain_text("foreign · Finished")
        expect(editor).to_be_visible()
        screen(page, "results?record=old.run.json")
        expect(notice).to_contain_text("foreign · Finished")
        screen(page, "results?record=foreign.run.json")
        expect(page).to_have_url(re.compile(r"record=foreign\.run\.json"))
        expect(notice).to_be_hidden()
        assert "former" not in page.url, "The adopted run inherited the old destination"
        page.get_by_role("link", name="Model", exact=True).click()
        expect(editor).to_have_value("old: one")

        run()
        page.evaluate("""() => {
          const test = window.frameTest, { app } = test, oldPlace = app.place;
          test.refuse = false;
          test.blockCheck = true;
          test.checkAgain();
          app.say('Previous project notice');
          app.ended().then(() => { document.body.dataset.oldRunEnded = 'yes'; });
          app.draft.on(() => { if (!app.draft.id) test.placeEndedAtReset = oldPlace.aborted; });
        }""")
        page.wait_for_function("() => Boolean(frameTest.checkSignal)")
        choose("First example")
        page.wait_for_function("() => Boolean(frameTest.releaseOpen)")
        expect(page.locator("footer.status")).to_contain_text("Loading")
        assert page.evaluate("frameTest.checkWasAborted === true")
        assert page.locator("main.pages").evaluate("node => node.inert")
        editor.evaluate("node => node.focus()")
        page.keyboard.insert_text("keystroke")
        expect(editor).to_have_value("old: one")
        page.evaluate("frameTest.releaseOpen()")
        page.wait_for_function("() => Boolean(frameTest.releaseSource)")
        expect(notice).to_be_hidden()
        expect(page.locator("body")).to_have_attribute("data-old-run-ended", "yes")
        assert page.evaluate("frameTest.placeEndedAtReset === true"), (
            "The old page must end before the draft is reset"
        )

        choose("Second example")
        page.wait_for_function("() => frameTest.opened.includes('second')")
        expect(editor).to_have_value("second: one")
        page.evaluate("frameTest.releaseSource()")
        expect(notice).to_contain_text("second · Finished")
        notice.get_by_role("button", name="Open the results").click()
        expect(page).to_have_url(re.compile(r"record=second\.run\.json"))
        expect(notice).to_be_hidden()
        assert "former" not in page.url, "The old run's destination changed the URL"

        page.get_by_role("link", name="Model", exact=True).click()
        editor.fill("unsaved text")
        page.evaluate("frameTest.external('external')")
        choose("Read the folder again")
        prompt = page.get_by_role("dialog", name="Unsaved changes")
        changed = prompt.get_by_text("Project changed elsewhere")
        expect(changed).to_be_visible()
        changed.click()
        expect(prompt.get_by_role("tooltip")).to_contain_text(
            "Keep editing opens your draft as a new model in the project opened by another tab."
        )
        prompt.get_by_role("button", name="Keep editing").click()
        expect(file).to_have_attribute("title", "Untitled model")
        expect(editor).to_have_value("unsaved text")
        expect(page.locator("footer.status")).to_contain_text("Not saved")
        expect(stop).to_be_visible()
        page.wait_for_function("() => frameTest.following('external')")
        page.evaluate("frameTest.complete('external')")
        expect(notice).to_contain_text("external · Finished")
        page.get_by_role("button", name="Save", exact=True).click()
        save = page.get_by_role("dialog", name="Save the model")
        save.get_by_role("textbox", name="File name").fill("retained")
        save.get_by_role("button", name="Save", exact=True).click()
        expect(file).to_have_attribute("title", "retained.yaml")
        expect(page.locator("footer.status")).to_contain_text("Saved")
        assert page.evaluate("frameTest.saved") == {
            "name": "retained.yaml",
            "text": "unsaved text",
            "new_model_prefix": "external",
            "check": False,
        }

        editor.fill("")
        page.evaluate("frameTest.external('empty')")
        choose("Read the folder again")
        prompt.press("Escape")
        expect(file).to_have_attribute("title", "Untitled model")
        expect(editor).to_have_value("")
        expect(page.get_by_role("button", name="Save", exact=True)).to_be_enabled()
        expect(page.locator("footer.status")).to_contain_text("Not saved")

        page.evaluate("frameTest.external('discard')")
        choose("Read the folder again")
        prompt.get_by_role("button", name="Discard them").click()
        expect(editor).to_have_value("discard: one")
        expect(file).to_have_attribute("title", "discard.yaml")
        expect(stop).to_be_visible()
    print("PASS project frame races, run refusal and unsaved draft", flush=True)


def check_stopped_run(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Stop keeps the runs that are ready, and shows how many of all there are."""
    project = root / "stopped-run"
    project.mkdir()
    designs = GROUPED_STUDY[GROUPED_STUDY.index("      small: {") :].partition("  met")

    def sixty(short: int) -> str:
        """A study of 60 runs, of which all but the first ones end only with Stop."""
        sizes = "".join(
            f"      s{n}: {{cap: {n + 10}, last: 100, "
            f"draws: {20 if n < short else 1000000000}}}\n"
            for n in range(60)
        )
        source = GROUPED_STUDY.replace(designs[0], sizes).replace(
            "design: small", "design: s0"
        )
        question = "failures: cut}"
        assert source.count(question) == 1
        return source.replace(question, "failures: cut, seed: 1, iterations: $draws}")

    for width in WIDTHS:
        name, held = f"study-{width}.yaml", f"held-{width}.yaml"
        (project / name).write_text(sixty(40), encoding="utf-8")
        (project / held).write_text(sixty(0), encoding="utf-8")
        with workspace(
            browser,
            entrypoint,
            root / f"stopped-run-{width}",
            project,
            allow_refusal=lambda path, status, body: '"cancelled"' in body,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            main = page.get_by_role("main")
            run, stop = button(page, "Run 60"), page.locator("[data-action=stop]")
            results = page.locator("header").get_by_role("link", name="Results")
            # A page that was left keeps its last words, and nobody sees them.
            none = main.locator(".page:not([hidden])").get_by_text(
                "Stopped · 0 of 60 runs finished", exact=True
            )

            model_file(page, held)
            # Stop comes before the study is on the screen, and after it.
            for seen in (False, True):
                expect(run).to_be_enabled(timeout=JOB_WAIT)
                run.click()
                if seen:
                    expect(page.locator(".page.study:not([hidden])")).to_be_visible()
                stop.click()
                expect(page).to_have_url(re.compile(r"#/results\?.*stopped="))
                expect(none).to_be_visible(timeout=JOB_WAIT)
                expect(results).to_have_attribute("aria-current", "page")
                expect(button(page, held)).to_be_visible()
                expect(page.locator("div.notice")).to_be_hidden()
                fits(page)
                link(page, "Model").click()

            model_file(page, name)

            # Stop can finish before the result listing lets Study find the published runs.
            def keep_results(route: Route) -> None:
                answer = route.fetch()
                listing = answer.json()
                route.fulfill(response=answer, json={**listing, "files": []})

            with changed_answers(page, "**/api/v1/results", keep_results):
                run.click()
                expect(page).to_have_url(re.compile(r"#/study"))
                some = re.compile(r"^Stopped · [1-9]\d* of 60 runs finished")
                header = page.locator("header").get_by_role("status", name="Progress")
                expect(header).to_have_text(
                    re.compile(r"^Running · [1-9]\d* of 60 runs finished"),
                    timeout=JOB_WAIT,
                )
                ready = len(list(project.glob("results-*/*.run.json")))
                assert ready
                # More runs finish while the key is down, and the press still counts.
                stop.focus()
                page.keyboard.down("Space")
                end = monotonic() + 1.5
                while (
                    len(list(project.glob("results-*/*.run.json"))) < ready + 2
                    and monotonic() < end
                ):
                    page.wait_for_timeout(50)
                page.keyboard.up("Space")
                expect(run).to_be_enabled(timeout=JOB_WAIT)
                study = page.get_by_role("status", name="Study progress")
                expect(study).to_have_text(some)
                expect(page).not_to_have_url(re.compile(r"[?&]record="))
            expect(page).to_have_url(re.compile(r"[?&]record="), timeout=JOB_WAIT)
            expect(study).to_have_text(some, timeout=JOB_WAIT)
            expect(study).not_to_contain_text("60 of 60")
            expect(page.locator("div.notice")).to_be_hidden()
            fits(page)

            # The results of one row look finished, so a line tells of the others.
            link(page, "Model").click()
            run.click()
            expect(header).to_have_text(
                re.compile(r"^Running · [1-9]\d* of 60 runs finished"),
                timeout=JOB_WAIT,
            )
            expect(page).to_have_url(re.compile(r"#/study\?record=.*run\.json"))
            first = opened_record(page)
            screen(page, f"results?record={first}")
            expect(answers(page)).to_be_visible()
            stop.click()
            notice = page.locator("div.notice")
            expect(notice).to_contain_text(some, timeout=JOB_WAIT)
            assert opened_record(page) == first
            fits(page)
            notice.get_by_role("button", name="Open the results").click()
            expect(study).to_have_text(some, timeout=JOB_WAIT)
            expect(notice).to_be_hidden()
    print("PASS a stopped run shows what is ready at both widths", flush=True)


def check_study_terminal_progress(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Study counts publications during reading and shows their outcomes afterwards."""
    project = root / "terminal-study"
    results = project / "results-study"
    results.mkdir(parents=True)
    source = project / "study.yaml"
    source.write_text(
        HELD_STUDY.partition("study:\n")[0].replace("$draws", "20"), encoding="utf-8"
    )
    report = {
        "metrics": ["delivered"],
        "placement": "placed",
        "axis": "choice",
        "baseline": "ready",
    }
    jobs = [
        ModelJob(
            name,
            source,
            results / f"{name}.run.json",
            workers=1,
            timeout=timeout,
            coordinates={"choice": name},
            **readings(report),
        )
        for name, timeout in (("ready", None), ("slow", 0.00001), ("unpublished", None))
    ]
    batch = run_jobs(jobs, report=report)
    assert batch.study and batch["ready"].status == "completed"
    assert batch["slow"].status == "timeout", batch["slow"].reason
    plan = results / "study.plan.json"
    write_plan(plan, batch.study)
    (results / "unpublished.run.json").unlink()
    plan_name = plan.relative_to(project).as_posix()
    reason = "The study could not publish its plan."

    def check(width: int, status: str, label: str) -> None:
        listed = read = False

        def project_job(route: Route) -> None:
            reply = route.fetch()
            job = {
                "id": "test-job",
                "model": "study.yaml",
                "location": "results-study",
                "status": status,
                "reason": reason if status == "failed" else None,
                "rows": [
                    {
                        "id": name,
                        "state": "published",
                        "record": {"path": f"results-study/{name}.run.json"},
                    }
                    for name in ("ready", "slow")
                ]
                + [{"id": "unpublished", "state": "cancelled", "record": None}],
            }
            route.fulfill(response=reply, json={**reply.json(), "job": job})

        def record_listing(route: Route) -> None:
            reply = route.fetch()
            listing = reply.json()
            files = [
                one for one in listing["files"] if listed and one["name"] == plan_name
            ]
            route.fulfill(response=reply, json={**listing, "files": files})

        def read_record(route: Route) -> None:
            reply = route.fetch()
            answer = reply.json()
            if not read:
                answer["progress"].update(running=True, ready=0)
                answer["run_status"].update(completed=0, timeout=0, missing=3)
            route.fulfill(response=reply, json=answer)

        with (
            workspace(
                browser, entrypoint, root / f"study-{status}-{width}", project
            ) as page,
            changed_answers(page, "**/api/v1/project", project_job),
            changed_answers(page, "**/api/v1/results", record_listing),
            changed_answers(page, "**/api/v1/screens/variants", read_record),
        ):
            if status == "cancelling":
                page.route(
                    "**/api/v1/jobs/test-job/events",
                    lambda route: route.fulfill(
                        content_type="text/event-stream", body=""
                    ),
                )
            page.reload()
            page.set_viewport_size({"width": width, "height": 844})
            screen(page, "study?file=study.yaml")
            bar = page.get_by_role("status", name="Study progress")
            stopping = status == "cancelling"
            prefix = label if stopping else f"{label} · 2 of 3 runs finished"
            details = f" · {reason}" if status == "failed" else ""
            if stopping:
                header = page.locator("header").get_by_role("status", name="Progress")
                expect(header).to_have_text("Stopping")
            expect(bar).to_have_text(prefix + details)
            listed = True
            nav = page.locator(".page.study nav[data-completed]")
            expect(nav).to_have_attribute("data-running", "true")
            expect(nav).to_have_attribute("data-completed", "0")
            expect(bar).to_have_text(prefix + details)
            if stopping:
                return
            read = True
            expect(nav).to_have_attribute("data-running", "false")
            expect(nav).to_have_attribute("data-completed", "1")
            expect(bar).to_have_text(prefix + " · 1 timed out" + details)
            fits(page)

    for status, label in (
        ("cancelled", "Stopped"),
        ("failed", "Failed"),
        ("cancelling", "Stopping"),
    ):
        for width in WIDTHS:
            check(width, status, label)
    print(
        "PASS Study keeps outcomes after Stopped and Failed and omits the count while Stopping",
        flush=True,
    )


def check_run_leads_to_results(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Run opens the study before its first record, and whoever goes back is left there."""
    project = root / "run-leads"
    project.mkdir()
    sizes = "".join(f"      s{n}: {{cap: {n + 10}, last: 100}}\n" for n in range(20))
    designs = GROUPED_STUDY[GROUPED_STUDY.index("      small: {") :].partition("  met")
    source = GROUPED_STUDY.replace(designs[0], sizes).replace(
        "design: small", "design: s0"
    )
    for width in WIDTHS:
        name = f"study-{width}.yaml"
        (project / name).write_text(source, encoding="utf-8")
        with workspace(
            browser, entrypoint, root / f"run-leads-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            results = page.locator("header").get_by_role("link", name="Results")
            study = page.get_by_role("status", name="Study progress")
            run = button(page, "Run 20")

            # While the records wait, the page opens before it can read their count.
            def none_yet(route: Route) -> None:
                answer = route.fetch()
                found = answer.json()
                files = [one for one in found["files"] if "run.json" not in one["name"]]
                route.fulfill(response=answer, json={**found, "files": files})

            with changed_answers(page, "**/api/v1/results", none_yet):
                model_file(page, name)
                run.click()
                some = re.compile(r"^Running · \d+ of 20 runs finished$")
                expect(study).to_have_text(some, timeout=JOB_WAIT)
                expect(results).to_have_attribute("aria-current", "page")
                expect(page.locator("footer")).not_to_contain_text("Loading")
                link(page, "Model").click()
                expect(results).not_to_have_attribute("aria-current", "page")
                results.click()
                expect(study).to_have_text(some)
                expect(button(page, name)).to_be_visible()
                fits(page)
            expect(page).to_have_url(re.compile(r"#/study\?record="), timeout=JOB_WAIT)
            expect(run).to_be_enabled(timeout=JOB_WAIT)
            expect(page.locator("div.notice")).to_be_hidden()

            # The step back leads to the model, and there the next run leaves the person.
            page.go_back()
            expect(
                page.get_by_role("group", name="Network", exact=True)
            ).to_be_visible()
            run.click()
            expect(results).to_have_attribute("aria-current", "page")
            link(page, "Model").click()
            expect(run).to_be_enabled(timeout=JOB_WAIT)
            expect(results).not_to_have_attribute("aria-current", "page")
    print("PASS Run leads to the results at once at both widths", flush=True)


def check_single_results(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    plan = publish_study(entrypoint, root / "single-study", GROUPED_STUDY)
    with workspace(browser, entrypoint, root / "single-study-ui", plan) as page:
        link(page.get_by_role("main"), "Study").click()
        progress(page, "2 of 2 runs finished")
        open_study_view(page, "Loss")
        study = page.url
        link(page, re.compile("Open the case with the largest loss")).first.click()
        expect(page.locator(".map-room .wire.failed").first).to_be_visible()
        link(page, "‹ Study").click()
        expect(page).to_have_url(study)
        delivery_limit(page)
        failure = table(page, re.compile("delivering < 50%"))
        failure.locator("tbody tr:not(.sum) a").first.click()
        cases = table(page, "Cases")
        cases.locator('a[href^="#/case?"]').first.click()
        expect(page.locator(".map-room .wire.failed").first).to_be_visible()
        cold = "/#" + urlsplit(page.url).fragment
        page.go_back()
        expect(cases).to_be_visible()
    with workspace(
        browser, entrypoint, root / "single-study-cold", plan, address=cold
    ) as page:
        expect(page.locator(".map-room .wire.failed").first).to_be_visible()
        link(page, "‹ Tables").click()
        expect(table(page, "Cases")).to_be_visible()

    timed = publish_study(entrypoint, root / "single-timed", OUTAGE_STUDY)
    record = min(timed.parent.glob("*.run.json"))
    with workspace(browser, entrypoint, root / "single-timed-ui", record) as page:
        events = table(page, "Events over time")
        expect(events).to_be_visible()
        link(page, "Model").click()
        expect(button(page, "study.yaml")).to_be_visible()
        expect(page.get_by_role("group", name="Network", exact=True)).to_be_visible()
        model_address = "/#" + urlsplit(page.url).fragment
        link(page, "Results").click()
        expect(events).to_be_visible()
        link(events, "1,000 ms").click()
        expect(page).to_have_url(re.compile(r"from=1/1.*to=3/1"))
        expect(page.get_by_role("group", name="Lost volume")).to_contain_text("2 Gb")
        link(events, "A – B · wire down").click()
        expect(page).to_have_url(re.compile(r"#/case\?.*event=1/1"))
        # A level line has a box without a height, which counts as hidden.
        expect(page.locator(".map-room .many")).to_have_text(
            re.compile("1 of 2 failed")
        )
        expect(page.locator(".map-room .many")).to_be_visible()
        page.go_back()
        expect(events).to_be_visible()
        expect(page).to_have_url(re.compile(r"from=1/1.*to=3/1"))
        page.go_back()
        expect(page).not_to_have_url(re.compile(r"[?&]from="))
        # Escape goes up from what is on the screen, so the whole run comes first. The
        # mouse still lies where the link was, and Escape would close a tooltip there.
        all_read(page)
        page.mouse.move(0, 0)
        expect(page.get_by_role("tooltip")).to_have_count(0)
        expect(events).to_be_visible()
        page.keyboard.press("Escape")
        expect(page).to_have_url(re.compile(r"#/results\?"))
        page.go_back()
        expect(events).to_be_visible()
        link(page, "‹ All runs").click()
        expect(answers(page)).to_be_visible()
        link(page.get_by_role("main"), "Tables").click()
        expect(page).to_have_url(re.compile(r"#/tables\?"))
    with workspace(
        browser, entrypoint, root / "single-model-cold", record, address=model_address
    ) as page:
        expect(page.get_by_role("group", name="Network", exact=True)).to_be_visible()
        expect(button(page, "study.yaml")).to_be_visible()
    print(
        "PASS links and cold addresses of a directly opened plan or record", flush=True
    )


def check_workbench(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "workbench"
    project.mkdir()
    source = project / "one.yaml"
    source.write_text(
        MODEL + "# geography_from_census was too coarse here\n", encoding="utf-8"
    )
    (project / "large.yaml").write_text(
        MODEL + "#" * (2 * 1024 * 1024 + 1), encoding="utf-8"
    )
    with workspace(
        browser,
        entrypoint,
        root / "workbench-ui",
        project,
        refusals=("/api/v1/preview/file", "/api/v1/save"),
    ) as page:
        page.locator("button[data-action=file]").click()
        page.get_by_role("menuitem", name="large.yaml", exact=True).click()
        size = re.compile(r"^2\.09\d\d MB, limit 2\.0972 MB$")
        expect(page.get_by_text(size)).to_be_visible()
        explains(
            page.get_by_text(size),
            "A file over the limit is changed in another program.",
            touch=False,
        )
        expect(page.get_by_text("✓ No errors", exact=True)).to_be_visible()
        expect(button(page, "Save")).to_be_hidden()
        # Another program breaks the file while the person looks at the results.
        page.get_by_role("link", name="Results", exact=True).click()
        large = project / "large.yaml"
        large.write_text(
            large.read_text(encoding="utf-8").replace("capacity: ", "capacity: -", 1),
            encoding="utf-8",
        )
        page.go_back()
        expect(
            page.get_by_text("capacity must be a nonnegative number")
        ).to_be_visible()
        expect(button(page, "Run")).to_be_disabled()
        model_file(page, source.name)
        button(page, "Run options").click()
        options = page.get_by_role("dialog", name="Run options")
        build = options.get_by_role("textbox", name="Time limit to build the network")
        expect(build).to_have_attribute("placeholder", "At most 60")
        timeout = options.get_by_role("textbox", name="Time limit of one run")
        limit = int((timeout.get_attribute("placeholder") or "").split()[-1])
        timeout.fill(str(limit + 1))
        button(options, "Use").click()
        expect(options.get_by_text(f"Enter a time up to {limit} s.")).to_be_visible()
        button(options, "Cancel").click()
        open_yaml(page)
        editor = page.get_by_role("textbox", name="Model", exact=True)
        expect(editor).to_contain_text("capacity: 10")
        draft = MODEL + "# local draft\n"
        replace_source(editor, draft)
        # Only the save meets the other text of the file, not the check of the draft.
        expect(page.locator("footer.status")).not_to_contain_text("Checking")
        changed = MODEL.replace("capacity: 10", "capacity: 20")
        source.write_text(changed, encoding="utf-8")
        with page.expect_response("**/api/v1/save") as response:
            button(page, "Save").click()
        assert response.value.status == 409
        expect(editor).to_contain_text("# local draft")
        assert source.read_text(encoding="utf-8") == changed
    print(
        "PASS workbench size, run limits and stale save preserve both texts", flush=True
    )


KEYBOARD_MODEL = """\
units: {rate: Gb/s, time: s, resolution: 0.0009765625}
physical:
  Paris: {attrs.lat: 48.86, attrs.lon: 2.35}
  Madrid: {attrs.lat: 40.42, attrs.lon: -3.70}
  Berlin: {attrs.lat: 52.52, attrs.lon: 13.40}
network:
  nodes: {P: {location: Paris}, M: {location: Madrid}, B: {location: Berlin}}
  links:
    pm: {ends: [P, M], capacity: 10}
    pb: {ends: [P, B], capacity: 10}
    mb: {ends: [M, B], capacity: 4}
rules:
  - {nodes: '**', set: {detection_time: 1, fib_update_time: 1, local_repair: false}}
domains:
  net: {nodes: '**', spf_delay: 10, forwarding: {routing: shortest_paths, admission: none}}
demands:
  west: {source: P, destination: M, rate: 6}
  east: {source: P, destination: B, rate: 5}
failures:
  one: {links: pm}
  any: {links: '**', any: 1}
questions:
  placed: {type: placement, demands: '**', failures: any}
  timed: {type: loss_over_time, demands: '**', failures: one, horizon: 60}
"""


def tab_to(page: Page, control: Locator, key: str = "Tab") -> None:
    """Walk to a control as a person does. The focus is somewhere at every step."""
    for _ in range(150):
        page.keyboard.press(key)
        if control.evaluate("node => node === document.activeElement"):
            return
    raise AssertionError(f"{key} does not reach {control}")


def expect_focus_kept(page: Page) -> None:
    expect(page.locator(":focus")).to_have_count(1)


def copy_text(page: Page, card: Locator, field: Locator) -> None:
    """Text chosen with the mouse and copied gives no focus back to the last field."""
    held: list[Route] = []
    holding = True

    def keep(route: Route) -> None:
        if holding:
            held.append(route)
        else:
            route.continue_()

    end = give_to(page, "**/api/v1/preview/drawing", keep)
    field.fill("8")
    page.keyboard.press("Enter")
    title = card.get_by_role("heading").bounding_box()
    assert title is not None
    middle = title["y"] + title["height"] / 2
    page.mouse.move(title["x"] + 2, middle)
    page.mouse.down()
    page.mouse.move(title["x"] + 80, middle)
    page.mouse.up()
    expect(page.locator(":focus")).to_have_count(0)
    page.keyboard.press("ControlOrMeta+c")
    for _ in range(WAIT // 50):
        if held:
            break
        page.wait_for_timeout(50)
    assert held, "The check of the drawing did not wait"
    holding = False
    for route in held:
        route.continue_()
    # The answer of the check is drawn before the model can run.
    expect(button(page, "Run")).to_be_enabled()
    expect(page.locator("footer.status")).not_to_contain_text("Checking")
    expect(page.locator(":focus")).to_have_count(0)
    end()
    field.focus()
    page.keyboard.press("Control+s")
    expect(button(page, "Save")).to_be_disabled()


def walk_model(page: Page) -> None:
    drawing = page.locator("svg.drawing:visible")
    line = drawing.get_by_role("button", name="Madrid – Paris", exact=True)
    card = page.locator("aside.side")
    page.keyboard.press("Tab")
    expect(button(page, "Skip to the map")).to_be_focused()
    page.keyboard.press("Enter")
    expect(drawing.locator("[data-key]:focus")).to_have_count(1)
    line.focus()
    page.keyboard.press("Enter")
    expect(card.locator(":is(h1, h2, h3, input.title):focus")).to_have_count(1)
    expect(card).to_have_role("group")
    expect(card).to_have_accessible_name("Madrid – Paris")
    capacity = card.get_by_role("textbox", name="Capacity")
    tab_to(page, capacity)
    capacity.fill("9")
    page.keyboard.press("Control+s")
    expect(button(page, "Save")).to_be_disabled()
    expect(capacity).to_be_focused()
    copy_text(page, card, capacity)
    # The card has been drawn again, with another heading.
    expect(card).to_have_accessible_name("Madrid – Paris")
    tab_to(page, button(card, "Close"), "Shift+Tab")
    page.keyboard.press("Escape")
    expect(card).to_be_hidden()
    expect(line).to_be_focused()

    links = page.locator("[data-address='list/links']")
    press(links)
    expect(card.locator(":is(h1, h2, h3, input.title):focus")).to_have_count(1)
    page.keyboard.press("Escape")
    expect(links).to_be_focused()

    place = drawing.get_by_role("button", name=re.compile("^Berlin, "))
    press(place)
    expect(card.locator(":is(h1, h2, h3, input.title):focus")).to_have_count(1)
    expect(button(page, "Run")).to_be_enabled()
    press(button(card, re.compile("^Delete place")))
    expect(place).to_have_count(0)
    expect_focus_kept(page)
    press(button(page, "Undo"))
    expect(place).to_be_visible()
    press(button(page, "Undo"))
    press(button(page, "Undo"))
    # Another press must not reach the next button.
    expect(button(page, "Undo")).to_be_disabled()
    expect_focus_kept(page)
    page.keyboard.press("Enter")
    expect(button(page, "Undo")).to_be_disabled()
    press(button(page, "Redo"))
    press(button(page, "Redo"))
    expect(button(page, "Save")).to_be_disabled()

    finder = page.get_by_placeholder(re.compile("^Find a city"))
    finder.focus()
    page.keyboard.type("Denver")
    expect(page.get_by_role("button", name=re.compile("^Denver.*Add"))).to_be_visible()
    page.keyboard.press("Enter")
    expect(page.locator("form.new-place :focus")).to_have_count(1)
    page.keyboard.press("Escape")
    expect(finder).to_be_focused()

    layers = button(page, "Layers")
    press(layers)
    menu = page.get_by_role("menu", name="Layers")
    page.keyboard.press("ArrowDown")
    expect(menu.get_by_role("radio", name="Link capacity")).to_be_checked()
    expect(menu).to_be_visible()
    page.keyboard.press("Tab")
    expect(menu).to_be_hidden()
    zoom = button(page, "Zoom in")
    expect(zoom).to_be_focused()
    for _ in range(6):
        page.keyboard.press("Enter")
    tab_to(page, place, "Shift+Tab")
    outside = "node => node.closest('.viewport').getBoundingClientRect()"
    frame, mark = place.evaluate(outside), place.bounding_box()
    assert mark is not None
    assert frame["left"] < mark["x"] < frame["right"], (frame, mark)
    assert frame["top"] < mark["y"] < frame["bottom"], (frame, mark)


def walk_results(page: Page) -> None:
    title = page.get_by_role("heading", level=1)
    row = page.get_by_role("main").get_by_role("link", name="M – P", exact=True)
    expect(row).to_be_visible(timeout=JOB_WAIT)
    expect_focus_kept(page)
    # Tab goes on from the end of the page to its beginning.
    tab_to(page, page.get_by_text("All answers", exact=True))
    tab_to(page, page.locator("button[data-action=file]"))
    tab_to(page, row)
    page.keyboard.press("Enter")
    expect(title).to_have_text("M – P fails")
    expect(title).to_be_focused()
    mark = page.locator(".case svg.drawing:visible g.mark").first
    tab_to(page, mark)
    page.keyboard.press("Enter")
    expect(page.locator(".case .side :focus")).to_have_count(1)
    panel = page.locator(".case .side-body:focus")
    expect(panel).to_have_role("group")
    expect(panel).to_have_accessible_name(re.compile("^[^\n]{3,60}$"))
    page.keyboard.press("Escape")
    expect(mark).to_be_focused()
    expect(title).to_have_text("M – P fails")
    part = button(page, "After convergence")
    press(part)
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowLeft")
    expect(title).to_have_text("M – P fails")
    tab_to(page, link(page, "Next failure"), "Shift+Tab")
    page.keyboard.press("Enter")
    expect(title).not_to_have_text("M – P fails")
    # The last failure has no next one, and the focus goes to what is beside.
    expect(link(page, "Previous failure")).to_be_focused()
    page.keyboard.press("Escape")
    expect(row).to_be_focused()

    tab_to(page, link(page, "Tables"), "Shift+Tab")
    page.keyboard.press("Enter")
    expect(title).to_have_text("Tables")
    expect(title).to_be_focused()
    value = page.get_by_role("textbox", name="Filter value")
    tab_to(page, value)
    page.keyboard.type("1")
    page.keyboard.press("Enter")
    press(button(page, re.compile("^Remove filter")))
    expect_focus_kept(page)
    export = button(page, "CSV")
    with page.expect_download():
        press(export)
    expect(export).to_be_focused()
    page.keyboard.press("Escape")
    expect(link(page, "Tables")).to_be_focused()


def scroll_number(page: Page, number: Locator, other: Locator) -> None:
    """The explanation of the number with the focus stays when the page scrolls."""
    window = page.viewport_size
    assert window is not None
    page.locator("svg.curves").evaluate("node => { node.dataset.wide = ''; }")
    page.set_viewport_size({"width": 390, "height": 487})
    # The page is drawn again for its width, and the focus then brings the number into sight.
    expect(page.locator("[data-wide]")).to_have_count(0)
    other.focus()
    number.focus()
    tooltip = page.get_by_role("tooltip")
    words = tooltip.inner_text().split()
    assert words

    def scroll(by: int) -> None:
        number.evaluate(
            """(node, by) => new Promise(done => {
              let host = node.parentElement;
              while (host.scrollHeight <= host.clientHeight + 200) host = host.parentElement;
              host.addEventListener("scroll", () => requestAnimationFrame(done), { once: true });
              host.scrollTop += by;
            })""",
            by,
        )

    def beside() -> None:
        mark, box = number.bounding_box(), tooltip.bounding_box()
        assert mark is not None and box is not None
        below = box["y"] - mark["y"] - mark["height"]
        above = mark["y"] - box["y"] - box["height"]
        assert min(abs(below - 6), abs(above - 6)) < 2, (mark, box)

    beside()
    scroll(20)
    expect(tooltip).to_be_visible()
    beside()
    scroll(1000)
    expect(tooltip).to_have_count(0)
    expect(number).to_have_accessible_description(" ".join(words))
    scroll(-1000)
    expect(tooltip).to_be_visible()
    # More can be drawn above the number without a scroll.
    number.evaluate(
        """node => new Promise(done => {
          const more = document.createElement("div");
          more.style.blockSize = "24px";
          more.className = "more";
          node.closest("section.page").prepend(more);
          requestAnimationFrame(() => requestAnimationFrame(done));
        })"""
    )
    beside()
    page.locator("section.page > .more").evaluate("node => node.remove()")
    # Escape closes it, and then nothing goes on in the background until it is shown again.
    frames = """() => new Promise(done => {
      const real = window.requestAnimationFrame;
      let asked = 0;
      window.requestAnimationFrame = call => {
        if (new Error().stack.includes("/frame/tips.js")) asked += 1;
        return real.call(window, call);
      };
      setTimeout(() => { window.requestAnimationFrame = real; done(asked); }, 200);
    })"""
    assert page.evaluate(frames) > 0
    page.keyboard.press("Escape")
    expect(tooltip).to_have_count(0)
    page.wait_for_timeout(50)
    assert page.evaluate(frames) == 0
    expect(number).to_have_accessible_description(" ".join(words))
    number.hover()
    expect(tooltip).to_be_visible()
    assert page.evaluate(frames) > 0
    beside()
    # One that the mouse has opened closes, and gives way to that of the focus.
    other.hover()
    expect(page.locator("#tip")).to_be_visible()
    expect(page.locator("#tip-focus")).to_be_hidden()
    scroll(200)
    expect(page.locator("#tip")).to_have_count(0)
    expect(number).to_have_accessible_description(" ".join(words))
    # The last event of a scroll comes when the mouse rests over a name already, before its tooltip opens and after.
    page.mouse.move(1, 1)
    other.hover()
    for _ in range(2):
        page.evaluate("document.dispatchEvent(new Event('scroll'))")
        expect(page.locator("#tip")).to_be_visible()
    page.mouse.move(1, 1)
    page.set_viewport_size(window)


def redrawn_in_place(page: Page) -> None:
    """A page that is drawn again for another width stays where a person has scrolled it."""
    window = page.viewport_size
    assert window is not None
    for size in ({"width": 900, "height": 487}, {"width": 890, "height": 487}):
        page.locator("svg.curves").evaluate("node => { node.dataset.wide = ''; }")
        page.set_viewport_size(size)
        expect(page.locator("[data-wide]")).to_have_count(0)
        places = page.locator("main > section:not([hidden])").evaluate(
            """node => {
              const before = node.scrollTop;
              node.scrollTop = 60;
              return [before, node.scrollTop];
            }"""
        )
    assert places == [60, 60], places
    page.locator("svg.curves").evaluate("node => { node.dataset.wide = ''; }")
    page.set_viewport_size(window)
    expect(page.locator("[data-wide]")).to_have_count(0)


def walk_study(page: Page) -> None:
    room = page.locator(".study-map-room")
    expect(room.locator("[data-key]").first).to_be_visible()
    design = button(page.locator("table.compare"), "design large")
    press(design)
    expect(design).to_be_focused()
    chosen = page.url

    row = page.locator("tr[data-metric]").first
    stops = row.locator("[data-tip]")
    assert stops.count() > 2
    expect(row.locator("[data-tip][tabindex='0']")).to_have_count(1)
    stops.first.focus()
    page.keyboard.press("ArrowRight")
    expect(stops.nth(1)).to_be_focused()
    expect(page.get_by_role("tooltip")).to_be_visible()
    # The names of the runs and the map come late, and each of them draws the table again.
    expect(page.locator("footer.status")).not_to_contain_text("Loading")
    redrawn_in_place(page)
    scroll_number(page, stops.nth(1), stops.first)

    press(button(page, "More metrics"))
    fewer = button(page, "Fewer metrics")
    expect(fewer).to_be_focused()
    expect(fewer).to_be_in_viewport(ratio=1)
    page.keyboard.press("Enter")
    expect(button(page, "More metrics")).to_be_focused()

    # The map is drawn again when the page has been read.
    expect(page.locator("footer.status")).not_to_contain_text("Loading")
    expect(room.locator("[data-key]").first).to_be_visible()
    page.locator("header.top button.file").focus()
    page.keyboard.press("Shift+Tab")
    expect(button(page, "Skip to the map")).to_be_focused()
    page.keyboard.press("Enter")
    expect(room.locator("[data-key]:focus")).to_have_count(1)
    page.keyboard.press("Enter")
    expect(room.locator(".chosen")).to_have_count(1)
    page.keyboard.press("Escape")
    expect(room.locator(".chosen")).to_have_count(0)
    expect(page).to_have_url(chosen)

    press(link(page, "Demands"))
    offered = page.get_by_role("columnheader", name="Offered")
    for order in ("descending", "ascending"):
        press(offered.get_by_role("button"))
        expect(offered).to_have_attribute("aria-sort", order)
        expect(offered.get_by_role("button")).to_be_focused()
    demand = page.locator(".study-rows tbody th a").nth(1)
    name = demand.inner_text()
    press(demand)
    expect(link(page, "All demands")).to_be_visible()
    expect(page.locator(".study-rows")).to_be_visible()
    page.keyboard.press("Escape")
    expect(link(page, name)).to_be_focused()
    expect(offered).to_have_attribute("aria-sort", "ascending")


def walk_narrow(page: Page) -> None:
    """On a narrow page a card covers the outline that it was opened from."""
    page.set_viewport_size({"width": 390, "height": 844})
    press(model_outline(page))
    links = page.locator("[data-address='list/links']")
    press(links)
    expect(page.locator("aside.side h3")).to_be_focused()
    expect(links).to_be_hidden()
    page.keyboard.press("Escape")
    expect(links).to_be_focused()


def check_keyboard(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "keyboard"
    project.mkdir()
    source = project / "one.yaml"
    source.write_text(MODEL, encoding="utf-8")
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"keyboard-{width}",
            source,
            allow_refusal=incomplete_keyboard_demand,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            file = button(page, source.name)
            press(file)
            menu = page.get_by_role("menu", name="Files")
            first = menu.get_by_role("menuitem").first
            expect(first).to_be_focused()
            page.keyboard.press("ArrowDown")
            expect(first).not_to_be_focused()
            page.keyboard.press("ArrowUp")
            expect(first).to_be_focused()
            page.keyboard.press("Escape")
            expect(menu).to_be_hidden()
            expect(file).to_be_focused()
            pages = page.locator("main.pages")
            bounds = pages.bounding_box()
            help_button = button(page, "Help")
            press(help_button)
            help_panel = page.get_by_role("complementary", name="Help", exact=True)
            expect(help_panel.get_by_role("heading", name="The model")).to_be_visible()
            assert pages.bounding_box() == bounds
            expect(pages).to_have_attribute("inert", "")
            file.focus()
            page.keyboard.press("Escape")
            expect(help_button).to_be_focused()
            expect(pages).not_to_have_attribute("inert", "")
            outline = model_outline(page)
            if (
                outline.get_attribute("aria-pressed") != "true"
                and outline.get_attribute("aria-current") != "page"
            ):
                press(outline)
            press(button(page, "Add to Traffic"))
            press(
                page.get_by_role("menu", name="Traffic").get_by_role(
                    "menuitem", name="Between two nodes"
                )
            )
            expect(button(page, "Undo")).to_be_enabled()
            expect(button(page, "Undo").locator("svg")).to_be_visible()
            redo = page.locator("header [data-action=redo]")
            expect(redo).to_be_disabled()
            if width == 390:
                expect(redo).to_be_hidden()
            else:
                expect(redo.locator("svg")).to_be_visible()
            open_yaml(page)
            editor = page.get_by_role("textbox", name="Model", exact=True)
            expect(editor).to_contain_text("demand")
            press(button(page, "Undo"))
            expect(page.locator("header [data-action=save]")).to_be_disabled()
            # The refusal of the incomplete demand is judged by its text.
            expect(page.locator("footer.status")).to_contain_text("No errors")
    print("PASS Files, Help and a structural edit work from the keyboard", flush=True)

    walked = root / "keyboard-walk"
    walked.mkdir()
    source = walked / "walk.yaml"
    source.write_text(KEYBOARD_MODEL, encoding="utf-8")
    with workspace(browser, entrypoint, root / "keyboard-walk-ui", source) as page:
        expect(page.locator("svg.drawing:visible [data-key]").first).to_be_visible()
        walk_model(page)
        press(button(page, "Run"))
        walk_results(page)
        # The mouse opens the same card and moves no focus.
        page.get_by_role("link", name="Model", exact=True).click()
        page.locator("[data-address='failures/one']").click()
        expect(page.locator("aside.side")).to_be_visible()
        expect(page.locator("aside.side")).not_to_be_focused()
        page.go_back()
        title = page.get_by_role("heading", level=1)
        page.get_by_role("main").get_by_role("link", name="M – P", exact=True).click()
        expect(title).to_have_text("M – P fails")
        # A card that the mouse has opened leads nowhere back, and a link pressed with it leaves the arrow keys alone.
        tab_to(page, page.locator(".case svg.drawing:visible g.mark").first)
        links = page.get_by_role("navigation", name="Parts of the case")
        link(links, "Links").click()
        page.keyboard.press("ArrowRight")
        expect(title).not_to_have_text("M – P fails")
        expect(link(links, "Links")).to_be_focused()
        page.mouse.click(700, 100)
        page.keyboard.press("ArrowLeft")
        expect(title).to_have_text("M – P fails")
        page.get_by_role("link", name="Model", exact=True).click()
        page.locator("aside.side").get_by_role("button", name="Close").click()
        walk_narrow(page)
    plan = publish_study(entrypoint, root / "keyboard-study", GROUPED_STUDY)
    with workspace(
        browser,
        entrypoint,
        root / "keyboard-study-ui",
        plan.parent,
        address=f"/#/study?record={plan.name}",
    ) as page:
        progress(page, "2 of 2 runs finished")
        walk_study(page)
    print("PASS the focus stays with a person who has no mouse", flush=True)


def check_draft_recovery(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "draft"
    project.mkdir()
    source = project / "one.yaml"
    source.write_text(MODEL, encoding="utf-8")
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"draft-{width}",
            source,
            refusals=("/api/v1/preview/drawing",),
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            wire = page.get_by_role("group", name="Network", exact=True).locator(
                ".wire"
            )
            expect(wire).to_have_count(1)
            previous = wire.get_attribute("aria-label")
            assert previous
            open_yaml(page)
            editor = page.get_by_role("textbox", name="Model", exact=True)
            if width == 390:
                expect(page.locator(".model .middle")).to_be_hidden()
                source_bounds = page.locator(".model .text").bounding_box()
                assert source_bounds and source_bounds["width"] == width
            with page.expect_response(
                lambda reply: reply.status == 400
                and reply.url.endswith("/preview/drawing")
            ) as preview:
                replace_source(editor, "network: [\n")
            issue = preview.value.json()["error"]["issues"][0]
            assert issue["rule"] == "invalid-yaml"
            expect(page.locator(".model .text > .issues")).to_contain_text(
                issue["message"]
            )
            expect(page.locator(".model-editor-status")).to_be_hidden()
            expect(page.locator("footer.status")).not_to_contain_text("1 error")
            stale = page.locator("footer.status").get_by_text("Previous drawing")
            expect(stale).to_be_visible()
            explains(stale, "This drawing is from before the error.", touch=False)
            if width == 390:
                link(page, "Model").click()
            expect(wire).to_have_attribute("aria-label", previous)
            if width == 390:
                open_yaml(page)
            editor.press("ControlOrMeta+Z")
            expect(editor).to_contain_text("capacity: 10")
            expect(stale).to_be_hidden()
            expect(page.locator(".model .drawing-host .wire")).to_have_attribute(
                "aria-label", previous
            )
            status = page.locator("footer.status")
            expect(status).to_contain_text(
                re.compile(r"✓ No errors\s*Saved"), use_inner_text=True
            )
            expect(button(status, "More model status")).to_have_count(0)
            edited = (
                MODEL.replace("A: {}, B: {}", "A: {}, B: {}, C: {}")
                .replace("capacity: 10, metric: 1}", "capacity: 12, metric: 1}")
                .replace("domains:", "    more: {ends: [B, C], capacity: 7}\ndomains:")
                .replace("rate: 3}", "rate: 4}")
            )
            replace_source(editor, edited)
            for label in (
                "Nodes 2 → 3",
                "Links 1 → 2",
                "Total capacity 10 → 19 Gb/s",
                "Total traffic 3 → 4 Gb/s",
                "✓ No errors",
            ):
                expect(status).to_contain_text(label)
            fits(page)
    print(
        "PASS rejected draft preserves its accepted network and Undo recovers it",
        flush=True,
    )


def check_capacity_directions(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "capacity"
    project.mkdir()
    for width, order in zip(WIDTHS, ("A, B", "B, A"), strict=True):
        source = project / f"direction-{width}.yaml"
        original = MODEL.replace(
            "[A, B], capacity: 10", f"[{order}], capacity: {{A: 100, B: 30}}"
        )
        assert original != MODEL
        source.write_text(original, encoding="utf-8")
        with workspace(
            browser, entrypoint, root / f"capacity-{width}", source, touch=width == 390
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            status = page.locator("footer.status")
            expect(status).to_contain_text("✓ No errors")
            open_yaml(page)
            editor = page.get_by_role("textbox", name="Model", exact=True)
            rows = status.locator("span").filter(has_text=re.compile(r"^Capacity "))
            for capacity, expected in (
                ("{A: 120, B: 30}", ["Capacity A → B 100 → 120 Gb/s"]),
                ("{A: 100, B: 60}", ["Capacity B → A 30 → 60 Gb/s"]),
                (
                    "{A: 120, B: 60}",
                    ["Capacity A → B 100 → 120 Gb/s", "Capacity B → A 30 → 60 Gb/s"],
                ),
                (
                    "{A: 120, B: 50}",
                    ["Capacity A → B 100 → 120 Gb/s, Capacity B → A 30 → 50 Gb/s"],
                ),
            ):
                replace_source(editor, original.replace("{A: 100, B: 30}", capacity))
                expect(rows).to_have_text(expected)
                editor.press("ControlOrMeta+Z")
                expect(status).to_contain_text("Saved")
                expect(rows).to_have_count(len(expected))
            replace_source(editor, original.replace("{A: 100, B: 30}", "50"))
            expect(rows).to_have_text(
                ["Capacity A → B 100 → 50 Gb/s", "Capacity B → A 30 → 50 Gb/s"]
            )
            replace_source(editor, original.replace("{A: 100, B: 30}", "60"))
            expect(rows).to_have_count(0)
            expect(status).to_contain_text("Total capacity 50 → 60 Gb/s")
            fits(page)
            print(
                f"PASS capacity directions for ends [{order}] at {width} px", flush=True
            )
    print(
        "PASS capacity directions follow both fields in both orders of ends", flush=True
    )


def check_model_edit_summary(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "model-edit-summary"
    project.mkdir()
    model = project / "bulk.yaml"
    edges = [f"edge{i:02}" for i in range(30)]
    original = (
        "units: {rate: Gb/s}\nnetwork:\n  nodes: {a: {}, "
        + ", ".join(f"{name}: {{}}" for name in edges)
        + "}\n  links:\n"
    )
    original += "".join(
        f"    {name}: {{ends: [a, {name}], capacity: {{a: 100, {name}: 30}}}}\n"
        for name in edges
    )
    original += "domains: {net: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}\ndemands: {flow: {source: a, destination: edge00, rate: 10}}\nquestions: {q: {type: placement, demands: '**'}}\n"
    model.write_text(original, encoding="utf-8")
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"edit-summary-{width}",
            model,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            status = page.locator("footer.status")
            expect(status).to_contain_text("✓ No errors")
            editor = page.get_by_role("textbox", name="Model", exact=True)
            editor_frame = page.locator(".model .text")
            drawing = page.get_by_role("group", name="Network", exact=True)
            drawing_frame = page.locator(".model .drawing-host")
            main = page.locator("main.pages")

            def heights(*nodes: Locator) -> list[float]:
                values = [node.bounding_box() for node in nodes]
                assert all(values), values
                return [item["height"] for item in values if item is not None]

            initial_map = heights(main, status, drawing_frame)
            open_yaml(page)
            initial_editor = heights(main, status, editor_frame)
            edited_editor = initial_editor
            edited_map = initial_map
            if width == 390:
                assert initial_editor[1] < 60, initial_editor
            previews = status.locator(".edit-total-pair")
            more_actions = status.locator(".more-edit-totals")
            for count in (3, 4):
                replace_source(editor, original.replace(": 30}", ": 60}", count))
                if count == 3:
                    expect(more_actions).to_have_count(0)
                else:
                    expect(more_actions).to_have_text("and 1 more")
                expect(previews.locator(":scope > span:first-child")).to_have_text(
                    [f"{name} → a" for name in edges[:3]]
                )
                expect(previews.locator(":scope > span:last-child")).to_have_text(
                    ["30 → 60 Gb/s"] * 3
                )
                if count == 3:
                    assert previews.locator("span").evaluate_all(
                        "lines => lines.every(line => line.scrollWidth <= line.clientWidth)"
                    )
                if width == 390 and count == 3:
                    edited_editor = heights(main, status, editor_frame)
                    extra = edited_editor[1] - initial_editor[1]
                    totals_row = status.evaluate(
                        "node => parseFloat(getComputedStyle(node).gridTemplateRows)"
                    )
                    assert extra == totals_row > 0, (extra, totals_row)
                    assert edited_editor[0] == initial_editor[0] - extra
                    edited_map = [
                        initial_map[0] - extra,
                        edited_editor[1],
                        initial_map[2] - extra,
                    ]
                assert heights(main, status, editor_frame) == edited_editor
                replace_source(editor, original)
                expect(
                    button(status, "Capacity edge00 → a 60 → 30 Gb/s")
                ).to_be_visible()
            print(f"PASS 3 and 4 edit totals use two lines at {width} px", flush=True)
            changed = original.replace(": 30}", ": 60}")
            replace_source(editor, changed)
            expect(button(status, "Capacity edge00 → a 30 → 60 Gb/s")).to_be_visible()
            assert heights(main, status, editor_frame) == edited_editor, (
                edited_editor,
                heights(main, status, editor_frame),
            )
            expect(button(status, re.compile(r"^Capacity edge"))).to_have_count(3)
            focus_after_totals = more = button(status, "and 27 more")
            if width == 390:
                focus_after_totals = button(status, "More model status")
                focus_after_totals.press("Enter")
                more = page.get_by_role("menuitem", name="and 27 more", exact=True)
            expect(more).to_be_visible()
            expect(status.get_by_text("Not saved", exact=True)).to_be_visible()
            press(more)
            panel = page.get_by_role("dialog", name="Edit totals")
            entries = panel.get_by_role("listitem")
            expect(entries).to_have_text(
                [f"Capacity {name} → a 30 → 60 Gb/s" for name in edges]
            )
            scroll = panel.get_by_role("list")
            assert scroll.evaluate("node => node.scrollHeight > node.clientHeight")
            scroll.press("End")
            expect(entries.last).to_be_in_viewport()
            assert scroll.evaluate("node => node.scrollTop > 0")
            page.keyboard.press("Escape")
            expect(panel).to_be_hidden()
            expect(focus_after_totals).to_be_focused()
            if width == 390:
                link(page.locator("header"), "Model").click()
            else:
                button(page, "YAML").click()
            expect(drawing).to_be_visible()
            assert heights(main, status, drawing_frame) == edited_map, (
                edited_map,
                heights(main, status, drawing_frame),
            )
            open_yaml(page)
            replace_source(
                editor,
                changed.replace("nodes: {a: {}", "nodes: {new: {}, a: {}", 1).replace(
                    "rate: 10", "rate: 123456789012"
                ),
            )
            expect(status).to_contain_text("Total traffic 10 → 123,456,789,012 Gb/s")
            expect(status).to_contain_text("Nodes 31 → 32")
            expect(status.locator(".model-edit-summary > button")).to_have_count(0)
            # So much traffic looks like a slip. Its sentence takes room below the text until it is closed.
            slips = page.locator(".model .slips")
            expect(slips).to_contain_text("needs to send at least 123456789012 Gb/s")
            button(slips, "Close").press("Enter")
            expect(slips).to_be_hidden()
            assert heights(main, status, editor_frame) == initial_editor
            fits(page)
            if width == 390:
                more_status = button(status, "More model status")
                more_status.press("Enter")
                menu = page.get_by_role("menu", name="More model status")
                expect(menu).to_be_in_viewport(ratio=1)
                expect(
                    menu.get_by_role(
                        "menuitem", name="Total traffic 10 → 123,456,789,012 Gb/s"
                    )
                ).to_be_visible()
                page.keyboard.press("Escape")
                expect(more_status).to_be_focused()
                page.set_viewport_size({"width": 1280, "height": 844})
                expect(more_status).to_be_hidden()
                expect(button(status, "Changes")).to_be_visible()
            print(
                f"PASS 30 edit totals scroll independently of Model at {width} px",
                flush=True,
            )


def check_model_diagram_card(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "model-diagram-card"
    project.mkdir()
    names = (
        "Minneapolis-core San-Francisco-edge Philadelphia-spine Washington-border "
        "Los-Angeles-metro Albuquerque-leaf"
    ).split()
    place = "New-Bedford"
    far = [f"{name}-far" for name in names]
    physical = {place: {"attrs": {"lat": 41.6, "lon": -70.9}}} | {
        f"City-{name}": {"attrs": {"lat": 45 - 2 * i, "lon": -122 + 7 * i}}
        for i, name in enumerate(far)
    }
    for count in (14, 30):
        inside = [f"{names[i % len(names)]}-{i + 1}" for i in range(count)]
        nodes = {name: {"location": f"/{place}"} for name in inside} | {
            name: {"location": f"/City-{name}"} for name in far
        }
        links = {
            f"in-{i}": {"ends": [inside[(i - 1) // 2], name], "capacity": 100}
            for i, name in enumerate(inside[1:], 1)
        } | {
            f"out-{i}": {"ends": [inside[i * 5 % count], name], "capacity": 100}
            for i, name in enumerate(far)
        }
        (project / f"n{count}.yaml").write_text(
            json.dumps(
                {
                    "units": {"rate": "Gb/s", "resolution": 1},
                    "physical": physical,
                    "network": {"nodes": nodes, "links": links},
                }
            ),
            encoding="utf-8",
        )

    resize = "node => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(node.clientHeight))))"
    for width in WIDTHS:
        for count in (14, 30):
            with workspace(
                browser,
                entrypoint,
                root / f"diagram-card-{width}-{count}",
                project,
                address=f"/#/model?file=n{count}.yaml",
            ) as page:
                page.set_viewport_size({"width": width, "height": 844})
                page.locator('.drawing .mark[data-key*="New-Bedford"] .dot').dblclick()
                node = page.locator(".drawing .box").filter(
                    has_text="Albuquerque-leaf-12"
                )
                rect = node.locator("rect").first
                frame = page.locator(".network .viewport")
                card = page.locator(".model-card")
                for keys in (False, True):
                    scroll_to(rect)
                    expect(rect).to_be_in_viewport(ratio=0.999)
                    if keys:
                        node.focus()
                        page.keyboard.press("Enter")
                        expect(card.locator(":focus")).to_have_count(1)
                    else:
                        rect.click()
                    expect(card).to_be_visible()
                    card_height = frame.evaluate(resize)
                    expect(rect).to_be_in_viewport(ratio=0.999)

                    if count == 30:
                        frame.evaluate("node => { node.scrollTop = 0; }")
                        expect(rect).not_to_be_in_viewport()
                    if keys:
                        tab_to(page, button(card, "Close"), "Shift+Tab")
                        page.keyboard.press("Enter")
                        expect(node).to_be_focused()
                    else:
                        card.locator("button.close").click()
                    expect(card).to_be_hidden()
                    frame.evaluate(resize)
                    expect(rect).to_be_in_viewport(ratio=0.999)

                if width == 390 and count == 30:
                    offset = rect.evaluate(
                        "(box, height) => { const view = box.closest('.viewport'); "
                        "view.scrollTop += box.getBoundingClientRect().bottom - view.getBoundingClientRect().top - height + 6; "
                        "return view.scrollTop; }",
                        card_height,
                    )
                    assert offset > 0
                    rect.click()
                    expect(card).to_be_visible()
                    frame.evaluate(resize)
                    expect(rect).to_be_in_viewport(ratio=0.999)
                    assert frame.evaluate("node => node.scrollTop") == offset
                    card.locator("button.close").click()
                    expect(card).to_be_hidden()
                    frame.evaluate(resize)
                    assert frame.evaluate("node => node.scrollTop") == offset
                print(
                    f"PASS Diagram card keeps its node in sight at {width} px with {count} nodes",
                    flush=True,
                )


def check_map(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    project = root / "map"
    project.mkdir()
    source = project / "routes.yaml"
    text = (
        package_files("netlab_ui")
        .joinpath("examples", "static-timed-cut.yaml")
        .read_text(encoding="utf-8")
    )
    for name, lat, lon in (
        ("West", 47.6, -122.3),
        ("Junction", 43.5, -112.0),
        ("North", 41.9, -87.6),
        ("South", 32.8, -96.8),
    ):
        text = text.replace(
            f"  {name}: {{}}", f"  {name}: {{attrs: {{lat: {lat}, lon: {lon}}}}}"
        )
    credit = "Example Survey, Road Atlas"
    text = text.replace("lon: -122.3}", f'lon: -122.3, data_source: "{credit}"}}')
    source.write_text(text, encoding="utf-8")
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"map-{width}", source, touch=width == 390
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            network = page.get_by_role("group", name="Network", exact=True)
            expect(network.locator(".wire").first).to_be_visible()
            stated = page.get_by_text(f"Source: {credit}", exact=True)
            expect(stated).to_be_in_viewport(ratio=1)
            button(page, "Layers").click()
            cables = page.get_by_role("checkbox", name="Cables", exact=True)
            expect(cables).to_be_checked()
            expect(network.locator(".cable").first).to_be_visible()
            cables.click()
            expect(network.locator(".cable")).to_have_count(0)
            if width == 390:
                field = page.get_by_role("textbox", name="Find a city, airport or node")
                field.fill("Boston")
                page.locator(".finder").get_by_role(
                    "button", name=re.compile(r"^Boston,")
                ).first.click()
                add = button(page, "Add place")
                expect(add).to_be_in_viewport(ratio=1)
                add.click()
                expect(add).to_have_count(0)
            button(page, "Diagram").click()
            expect(network.locator(".wire")).to_have_count(4)
            expect(stated).to_be_hidden()
            fits(page)
    print(
        "PASS the draft map shows cables, toggles layers and opens its diagram",
        flush=True,
    )


def check_map_credits(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """The credits and the buttons of a map stay in one place, whatever the map states."""
    plan = publish_study(entrypoint, root / "map-credits", CREDITS_STUDY)

    def held(page: Page, room: Locator) -> None:
        """Compare the places over many frames, and with the sides of the map."""
        seen = room.locator(".network").evaluate(
            """async node => {
              const seen = new Set(), parts = [node, ...node.querySelectorAll(
                ".credits, .credit, .tools")];
              for (let frame = 0; frame < 40; frame += 1) {
                await new Promise(requestAnimationFrame);
                seen.add(JSON.stringify(parts.map(part => {
                  const { left, top, right, bottom } = part.getBoundingClientRect();
                  return [left, top, right, bottom].map(Math.round);
                })));
              }
              return [...seen].map(JSON.parse);
            }"""
        )
        assert len(seen) == 1, seen[:2]
        (left, _, right, _), *parts = seen[0]
        assert all(left <= part[0] and part[2] <= right for part in parts), seen
        credits = room.locator(".credits")
        assert credits.evaluate("node => node.scrollHeight <= node.clientHeight"), seen
        fits(page)

    stated = (("none", 0), ("one", 1), ("two", 2), ("long", 1))
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"map-credits-{width}", plan.parent
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            screen(page, f"study?record={plan.name}")
            room = page.locator(".study-map-room")
            for name, count in stated * 2:
                variants = page.locator('button[data-action^="variant-"]')
                press(variants.filter(has_text=f"data {name}"))
                expect(room.locator("span.credit")).to_have_count(count)
                page.wait_for_timeout(300)
                held(page, room)
            model_file(page, "study.yaml")
            network = page.locator(".model .drawing-host")
            row = page.locator(".model .bar select")
            for name, count in reversed(stated):
                row.select_option(label=name)
                expect(network.locator("span.credit")).to_have_count(count)
                held(page, network)
    print("PASS the credits of a map stay in place and within it", flush=True)


def check_near_links(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """A failed link between near nodes is seen, selected, and found from the list."""
    project = root / "near-links"
    project.mkdir()
    tail = """\
domains: {all: {nodes: '**', forwarding: {routing: shortest_paths, admission: none}}}
demands: {load: {source: a, destination: b, rate: 1}}
failures: {cut: {links: near}}
questions: {placed: {type: placement, demands: load, failures: cut}}
"""
    places = {"a": (40.71, -74.01), "b": (40.74, -74.17), "c": (33.94, -118.4)}
    for name, nodes in (
        (
            "map",
            {key: f"attrs: {{lat: {y}, lon: {x}}}" for key, (y, x) in places.items()},
        ),
        (
            "corner",
            {
                key: f"attrs: {{lat: {y}, lon: {x}}}"
                for key, (y, x) in {
                    "a": (28.54, -81.38),
                    "b": (27.95, -82.46),
                    "c": (47.61, -122.33),
                    "d": (25.76, -80.19),
                    "e": (42.36, -71.06),
                }.items()
            },
        ),
        ("diagram", dict.fromkeys("abcdefgh", "")),
    ):
        lines = ["network:", "  nodes:"]
        lines += [f"    {node}: {{{facts}}}" for node, facts in nodes.items()]
        lines += ["  links:", "    near: {ends: [a, b], capacity: 10}"]
        lines += [
            f"    {node}: {{ends: [{node}, {end}], capacity: 10}}"
            for node in list(nodes)[2:]
            for end in ("a" if ord(node) % 2 else "b",)
        ]
        source = project / f"{name}.yaml"
        source.write_text("\n".join(lines) + "\n" + tail, encoding="utf-8")
        output = project / f"{name}.run.json"
        result = run_jobs((ModelJob(name, source, output, workers=1),))
        assert result[name].status == "completed", result[name].reason
    # One of two links fails, so the pair has no cross of its own.
    lost = project / "lost.yaml"
    lost.write_text(
        (project / "map.yaml")
        .read_text(encoding="utf-8")
        .replace("network:", "units: {rate: Gb/s, time: s, resolution: 1}\nnetwork:")
        .replace("attrs:", "detection_time: 0.1, fib_update_time: 0.1, attrs:")
        .replace("  links:\n", "  links:\n    beside: {ends: [a, b], capacity: 10}\n")
        .replace("domains: {all: {", "domains: {all: {spf_delay: 0.05, ")
        .replace(
            "{placed: {type: placement, demands: load, failures: cut}}",
            "{timed: {type: loss_over_time, demands: load, horizon: 4,"
            " outages: [{failures: cut, start: 1, end: 3}]}}",
        ),
        encoding="utf-8",
    )
    job = ModelJob(
        "lost",
        lost,
        project / "lost.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True, recovery=True),
    )
    result = run_jobs((job,))
    assert result["lost"].status == "completed", result["lost"].reason
    above = """cross => [...cross.closest('svg').querySelectorAll('.mark, .box')].every(
        mark => mark.compareDocumentPosition(cross) & Node.DOCUMENT_POSITION_FOLLOWING)"""
    whole = """cross => {
        const a = cross.getBoundingClientRect();
        const window = cross.closest('.viewport').getBoundingClientRect();
        return a.top >= window.top && a.bottom <= window.bottom
            && a.left >= window.left && a.right <= window.right;
    }"""
    apart = """drawing => {
        const boxes = [...drawing.querySelectorAll('.box > rect:first-of-type, .dot')]
            .map(one => one.getBoundingClientRect());
        return boxes.every((a, i) => boxes.slice(0, i).every(b =>
            a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top));
    }"""
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"near-links-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            address = page.url.split("#", 1)[0]
            for name in ("map", "diagram"):
                page.goto(
                    f"{address}#/case?record={name}.run.json&question=placed&case=1&tab=links"
                )
                # The drawing of the record before stays until this one is read.
                all_read(page)
                case = page.locator("section.page.case:not([hidden])")
                drawing = case.locator("svg.drawing")
                cross = drawing.locator(".broken")
                expect(cross).to_have_count(1)
                # A click fails when something else lies over the cross.
                cross.click()
                expect(drawing.locator(".wire.chosen.failed")).to_have_count(1)
                expect(case.get_by_text("Failed", exact=True).last).to_be_visible()
                # The answer about the link stands above the list before the next press.
                expect(case.locator(".side-body dl.object").first).to_be_visible()
                cross.click()
                expect(drawing.locator(".chosen")).to_have_count(0)
                # The list moves up when the answer without the link comes.
                expect(case.locator(".side-body dl.object")).to_have_count(0)
                case.get_by_role("link", name="a – b", exact=True).click()
                expect(drawing.locator(".wire.chosen.failed")).to_have_count(1)
                # On a phone the map stands above the list. It shows the cross itself.
                scroll_to(case.locator(".map-room .canvas"))
                expect(cross).to_be_in_viewport()
                assert drawing.evaluate(apart), f"{name}: nodes cover each other"
                fits(page)
            # The mouse presses what lies on top, and the address tells what was chosen.
            page.goto(f"{address}#/case?record=corner.run.json&question=placed&case=1")
            all_read(page)
            case = page.locator("section.page.case:not([hidden])")
            # The diagram of the page before has a cross and a chosen link too.
            expect(case.locator(".canvas.map")).to_have_count(1)
            expect(case.locator("svg.drawing .chosen")).to_have_count(0)
            cross = case.locator("svg.drawing .broken")
            for closer in (False, True):
                if closer:
                    # The map moves if its middle leaves the cross under the buttons.
                    case.get_by_role("button", name="Zoom in", exact=True).click()
                # The map is drawn again when an answer comes, and hover() finds the new cross.
                cross.hover()
                expect(cross).to_be_in_viewport(ratio=1)
                page.mouse.down()
                page.mouse.up()
                expect(case.locator("svg.drawing .wire.chosen.failed")).to_have_count(1)
                page.wait_for_url(re.compile("[?&]wire="))
                state = parse_qs(urlsplit(page.url).fragment.partition("?")[2])
                assert json.loads(state["wire"][0])[1:] == ["a", "b"], state
                cross.click()
                expect(case.locator("svg.drawing .chosen")).to_have_count(0)
            credit = case.get_by_role("link", name="Cities: GeoNames, CC BY 4.0")
            expect(credit).to_be_visible()
            expect(case.get_by_text("Source: ")).to_have_count(0)
            fits(page)
            page.goto(
                f"{address}#/case?record=lost.run.json&question=timed&run=0&at=1.05"
                "&tab=path&demand=load&demand_part=0"
            )
            cross = page.locator("svg.drawing:visible .way-blackhole .cross")
            expect(cross).to_have_count(1)
            assert cross.evaluate(above), "a node covers the cross of lost traffic"
            assert cross.evaluate(whole), "the cross is cut"
            drawing = page.locator("svg.drawing:visible")
            expect(drawing.locator(".many")).to_have_count(0)
            bundle = drawing.get_by_role("button", name=re.compile("a – b, 2 links"))
            expect(bundle.locator("title")).to_contain_text("1 of 2 failed")
            bundle.press("Enter")
            expect(
                page.locator(".side-body").get_by_text("1 of 2 failed")
            ).to_be_visible()
    print("PASS a failed link between near nodes is seen and selected", flush=True)


def check_case_tabs(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "case-tabs"
    project.mkdir()
    source = project / "tabs.yaml"
    source.write_text(
        MODEL.replace("max_loss: 0", "failures: cut")
        + "failures: {cut: {links: wire}}\n",
        encoding="utf-8",
    )
    output = project / "tabs.run.json"
    result = run_jobs((ModelJob("tabs", source, output, workers=1),))
    assert result["tabs"].status == "completed", result["tabs"].reason
    with workspace(browser, entrypoint, root / "case-tabs-ui", project) as page:
        screen(page, f"case?record={output.name}&question=delivery&case=1&tab=links")
        case = page.locator("section.page.case:not([hidden])")
        tabs = case.locator(".side-tabs")
        nodes = link(tabs, "Nodes")
        expect(nodes).to_be_visible()
        main = page.locator("main.pages")
        expect(main).not_to_have_attribute("inert", "")
        main.evaluate("""node => {
            node.coveredDuringTab = false;
            new MutationObserver(records => {
                if (records.some(record => record.oldValue === null)) node.coveredDuringTab = true;
            }).observe(node, {attributeFilter: ["inert"], attributeOldValue: true});
        }""")
        opened: list[str] = []

        def watch_open(request: Request) -> None:
            path = urlsplit(request.url).path
            if path == "/api/v1/open":
                opened.append(path)

        page.on("request", watch_open)
        nodes.click()
        expect(table(case, "Nodes")).to_be_visible()
        covered = main.evaluate("(node) => node.coveredDuringTab")
        assert not opened and not covered, (opened, covered)
        for traverse, name in ((page.go_back, "Links"), (page.go_forward, "Nodes")):
            with page.expect_response(re.compile(r"/api/v1/open$")):
                traverse()
            expect(link(tabs, name)).to_have_attribute("aria-current", "true")
    print(
        "PASS case tab links keep the page usable and history rechecks the record",
        flush=True,
    )
    check_missing_parts(browser, entrypoint, root)


def check_missing_parts(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """Each part of a case that its record lacks says why in a tooltip."""
    project = root / "missing-parts"
    project.mkdir()
    source = project / "parts.yaml"
    source.write_text(
        """\
units: {rate: Gb/s, time: s, resolution: 1}
network:
  nodes: {A: {}, B: {}}
  links:
    wire: {ends: [A, B], capacity: 10}
rules: [{nodes: '**', set: {detection_time: 1, fib_update_time: 1, local_repair: false}}]
domains:
  net: {nodes: '**', spf_delay: 0, forwarding: {routing: shortest_paths, admission: none}}
demands:
  trial: {source: A, destination: B, rate: 3}
failures: {cut: {links: wire}}
questions:
  timed: {type: loss_over_time, demands: trial, failures: cut, horizon: 9}
""",
        encoding="utf-8",
    )
    delivery = "Delivery over time is not recorded: set delivery: true"
    lacks = {
        "usual": (
            None,
            {
                "loss": "Where traffic is lost is recorded with the link loads",
                "links": "Link loads were not requested for this run.",
            },
        ),
        "least": (
            TimeSelection(),
            {"loss": delivery, "demands": delivery, "nodes": delivery},
        ),
    }
    jobs = [
        ModelJob(
            name, source, project / f"{name}.run.json", workers=1, time_outputs=kept
        )
        for name, (kept, _) in lacks.items()
    ]
    for name, result in run_jobs(jobs).items():
        assert result.status == "completed", (name, result.reason)
    for width in WIDTHS:
        touch = width == 390
        with workspace(
            browser, entrypoint, root / f"missing-parts-{width}", project, touch=touch
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            for name, (_, parts) in lacks.items():
                for tab, why in parts.items():
                    screen(
                        page,
                        f"case?record={name}.run.json&question=timed&run=1&tab={tab}",
                    )
                    all_read(page)
                    side = page.locator("section.page.case:not([hidden]) .side-body")
                    missing = side.get_by_text("Not recorded", exact=True)
                    expect(missing).to_have_count(1)
                    missing.tap() if touch else missing.hover()
                    expect(page.get_by_role("tooltip")).to_contain_text(why)
                    page.keyboard.press("Escape")
            figures = page.locator("section.page.case:not([hidden]) .figures")
            for metric, why in (
                ("loss_before", delivery),
                ("loss_after", delivery),
                ("utilization", "set fullest: true under study.time_outputs"),
            ):
                missing = figures.locator(f'[data-metric="{metric}"]').get_by_text(
                    "Not recorded", exact=True
                )
                missing.tap() if touch else missing.hover()
                expect(page.get_by_role("tooltip")).to_contain_text(why)
                page.keyboard.press("Escape")
    print("PASS every missing part of a case explains itself", flush=True)


def check_return_to_case(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    project = root / "return-to-case"
    project.mkdir()
    original = (
        MODEL.replace("max_loss: 0", "failures: cut")
        + "failures: {cut: {links: wire}}\n"
    )
    for name in ("tabs", "other"):
        source = project / f"{name}.yaml"
        source.write_text(original, encoding="utf-8")
        result = run_jobs(
            [ModelJob(name, source, project / f"{name}.run.json", workers=1)]
        )
        assert result[name].status == "completed", result[name].reason
    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"return-to-case-{width}",
            project,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            header = page.locator("header")
            main = page.locator("main")
            results = link(header, "Results")
            model_file(page, "tabs.yaml")
            expect(page.locator("footer")).to_contain_text("✓ No errors")
            results.click()
            main.locator('a[href^="#/case?"]:visible').first.click()
            links = link(main.locator(".side-tabs"), "Links")
            expect(links).to_be_visible()
            links.click()
            expect(links).to_have_attribute("aria-current", "true")
            for name in ("Model", "Outline") if width == 390 else ("Model",):
                link(header, name).click()
                expect(page).to_have_url(re.compile(r"#/model\?.*file=tabs\.yaml"))
                expect(results).to_have_attribute(
                    "href", re.compile(r"#/case\?.*tab=links")
                )
                results.click()
                expect(links).to_have_attribute("aria-current", "true")
            model_file(page, "other.yaml")
            results.click()
            expect(page).to_have_url(
                re.compile(r"#/results\?.*record=other\.run\.json")
            )
            print(
                f"PASS tabs.yaml returns to Links and other.yaml opens its own Results at {width} px",
                flush=True,
            )


def check_case_names(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """A case names the city where a node stands, whatever its address begins with."""
    project = root / "case-names"
    project.mkdir()
    source = project / "swapped.yaml"
    source.write_text(
        """\
units: {rate: Gb/s, time: s, resolution: 1}
physical:
  hub: {attrs: {lat: 39.5, lon: -119.8, name: Reno}}
  Reno: {attrs: {lat: 30.3, lon: -97.7, name: Austin}}
  east: {attrs: {lat: 42.4, lon: -71.1, name: Twin}}
  west: {attrs: {lat: 47.6, lon: -122.3, name: Twin}}
network:
  nodes:
    hub: {nodes: {pop: {count: 2, location: /Reno}}}
    Reno: {nodes: {pop: {count: 1, location: /hub}}}
    east: {nodes: {pop: {count: 1, location: /east}}}
    west: {nodes: {pop: {count: 1, location: /west}}}
  links:
    one: {ends: ['hub/pop[2]', 'east/pop[1]'], capacity: 10}
    two: {ends: ['hub/pop[2]', 'Reno/pop[1]'], capacity: 10}
    three: {ends: ['Reno/pop[1]', 'east/pop[1]'], capacity: 10}
    four: {ends: ['hub/pop[1]', 'west/pop[1]'], capacity: 10}
    five: {ends: ['hub/pop[1]', 'hub/pop[2]'], capacity: 10}
rules: [{nodes: '**', set: {detection_time: 1, fib_update_time: 1}}]
domains:
  all: {nodes: '**', spf_delay: 1, forwarding: {routing: shortest_paths, admission: none}}
demands: {load: {source: 'hub/pop[2]', destination: 'east/pop[1]', rate: 1}}
failures: {cut: {links: two}, ahead: {links: one}}
questions:
  placed: {type: placement, demands: load, failures: cut}
  timed:
    type: loss_over_time
    demands: load
    horizon: 9
    outages: [{failures: ahead, start: 1, end: 8}]
""",
        encoding="utf-8",
    )
    job = ModelJob(
        "names",
        source,
        project / "names.run.json",
        workers=1,
        time_outputs=TimeSelection(delivery=True, recovery=True),
    )
    result = run_jobs((job,))
    assert result["names"].status == "completed", result["names"].reason
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"case-names-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            case = page.locator("section.page.case:not([hidden])")
            address = page.url.split("#", 1)[0] + "#/case?record=names.run.json"
            page.goto(f"{address}&question=placed&case=1&tab=nodes")
            title = case.get_by_role("heading", level=1)
            expect(title).to_have_text("Reno: Reno/pop[1] – Austin: hub/pop[2] fails")
            expect(title).to_have_attribute("title", "Reno/pop[1] – hub/pop[2] fails")
            nodes = table(page, "Nodes")
            expect(link(nodes, "Austin: hub/pop[1]")).to_be_visible()
            expect(link(nodes, "east/pop[1]")).to_be_visible()
            search = case.get_by_role("searchbox", name="Find a link, node or demand")
            found = case.locator(".case-finder .found li")
            # Two cities have this name, so the addresses tell the nodes apart.
            search.fill("Twin")
            for name in ("east/pop[1]Node", "west/pop[1]Node"):
                expect(found.filter(has_text=name)).to_have_count(1)
            expect(
                found.filter(has_text="east/pop[1] – Austin: hub/pop[2]one")
            ).to_have_count(1)
            expect(found.filter(has_text="Demand load")).to_have_count(1)
            search.fill("Austin hub/pop[2]")
            node = found.filter(has_text=re.compile(r"^Austin: hub/pop\[2\]Node$"))
            node.get_by_role("button").click()
            expect(page).to_have_url(re.compile(r"node=hub(/|%2F)pop"))
            fits(page)
            page.goto(f"{address}&question=timed&run=0&at=3&tab=fib")
            updates = table(page, "FIB updates")
            expect(updates).to_contain_text("Austin: hub/pop[2]")
            expect(updates.locator("tbody td:last-child").first).to_have_text(
                "east/pop[1]"
            )
            fits(page)
    print("PASS a case names the city where a node stands", flush=True)


def check_row_explanations(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """A touch on an explained number explains it. The mouse and the name open the row."""
    project = root / "row-explanations"
    project.mkdir()
    source = project / "falls.yaml"
    source.write_text(
        """\
units: {rate: Gb/s, time: ms, resolution: 1}
network:
  nodes: {a: {}, b: {}, c: {}}
  links:
    ab1: {ends: [a, b], capacity: 10}
    ab2: {ends: [a, b], capacity: 10}
    bc: {ends: [b, c], capacity: 10}
rules: [{nodes: '**', set: {detection_time: 0, fib_update_time: 5, local_repair: false}}]
domains:
  all: {nodes: '**', spf_delay: 0, forwarding: {routing: shortest_paths, admission: none}}
demands:
  falls: {source: a, destination: b, rate: 1, scale: {every: 50, values: [16, 4]}}
  steady: {source: b, destination: c, rate: 1}
failures: {cut: {links: ab1}}
questions:
  placed: {type: placement, demands: '**', failures: [cut], at: 0}
  timed: {type: loss_over_time, demands: '**', failures: [cut], horizon: 100}
""",
        encoding="utf-8",
    )
    job = ModelJob("falls", source, project / "falls.run.json", workers=1)
    result = run_jobs((job,))
    assert result["falls"].status == "completed", result["falls"].reason
    for touch in (True, False):
        with workspace(
            browser, entrypoint, root / f"rows-{touch}", project, touch=touch
        ) as page:
            page.set_viewport_size({"width": 390 if touch else 1280, "height": 844})
            screen(page, "results?record=falls.run.json&question=placed")
            all_read(page)
            row = page.locator("table.losses tbody tr")
            number = row.locator("[data-tip]", has_text="35.3%")
            if touch:
                number.tap()
                expect(page.get_by_role("tooltip")).to_contain_text(
                    "the traffic changes later"
                )
                expect(page).to_have_url(re.compile(r"#/results\?"))
                row.get_by_role("link").tap()
            else:
                number.click()
            expect(page).to_have_url(re.compile(r"#/case\?"))
            # A row of Case follows the same rule.
            screen(
                page, "case?record=falls.run.json&question=timed&run=1&at=10&tab=loss"
            )
            all_read(page)
            row = page.locator(
                "tr.opens:visible", has=page.locator("[href*='demand=']")
            ).first
            cell = row.locator("td").last
            cell.tap() if touch else cell.click()
            expect(page).to_have_url(re.compile("demand="))

            demands = (
                "study?record=falls.run.json&question=placed&failures=cut&tab=demands"
            )
            screen(page, demands)
            number = (
                table(page, "Demands").locator('a[data-tip][href^="#/case?"]').first
            )
            tip = page.get_by_role("tooltip")
            all_read(page)
            expect(number).to_be_visible()
            if touch:
                # Sorting closes the explanation. The next tap starts the sequence again.
                number.tap()
                expect(page).to_have_url(re.compile(r"#/study\?"))
                expect(tip).to_contain_text("Offered")
                most = button(page, re.compile(r"^Most lost\b"))
                most.tap()
                expect(tip).to_contain_text("Most lost in one case")
                expect(page).not_to_have_url(re.compile(r"[?&]sort=most(?:&|$)"))
                most.tap()
                expect(page).to_have_url(re.compile(r"[?&]sort=most(?:&|$)"))
                expect(tip).to_have_count(0)
                number.tap()
                expect(tip).to_contain_text("Offered")
                number.tap()
            else:
                number.hover()
                expect(tip).to_contain_text("Offered")
                number.click()
            expect(page).to_have_url(re.compile(r"#/case\?"))
            screen(page, demands)
            all_read(page)
            expect(number.locator("..")).not_to_contain_text("cases answered")
            number.tap() if touch else number.hover()
            expect(tip).to_contain_text("1 of 1 case answered")
            expect(tip).to_contain_text("Cases with positive weight")
            number.press("Enter")
            expect(page).to_have_url(re.compile(r"#/case\?"))

            screen(
                page,
                "study?record=falls.run.json&question=timed&failures=cut&tab=cases",
            )
            all_read(page)
            cases = table(page, "Cases")
            expect(button(cases, "Lost volume")).to_be_visible()
            period = button(cases, re.compile(r"^Lost (?:·|over) 100 ms"))
            expect(period).to_be_visible()
            if touch:
                period.tap()
                expect(tip).to_have_text("Lost over 100 ms")
            toolbar = page.locator(".study-list .study-toolbar").filter(
                has=button(page, "CSV")
            )
            expect(link(toolbar, "Tables")).to_have_attribute(
                "href", re.compile(r"[?&]table=runs(?:&|$)")
            )
    refused = Path(__file__).parents[2] / "tests/data/demand_cases_refused.yaml"
    job = ModelJob("partial", refused, project / "partial.run.json", workers=1)
    result = run_jobs((job,))
    assert result["partial"].status == "completed", result["partial"].reason
    from yaml import safe_dump, safe_load

    declared = safe_load(refused.read_text(encoding="utf-8"))
    modes = declared["failures"]["some"]["modes"]
    declared["failures"]["some"]["modes"] = [modes[0], modes[-1]]
    source = project / "all-refused.yaml"
    source.write_text(safe_dump(declared), encoding="utf-8")
    job = ModelJob("all-refused", source, project / "all-refused.run.json", workers=1)
    result = run_jobs((job,))
    assert result[job.row].status == "completed", result[job.row].reason

    study_address = (
        "study?record=partial.run.json&question=fit&failures=some&tab=demands"
    )
    with workspace(
        browser, entrypoint, root / "partial-demands-narrow", project, touch=True
    ) as page:
        page.set_viewport_size({"width": 390, "height": 844})
        screen(page, study_address)
        one = table(page, "Demands").get_by_role("row", name=re.compile("S1 → T"))
        number = link(one, "at least 6")
        expect(number).to_be_in_viewport(ratio=1)
        assert number.evaluate("""node => {
          const value = node.getBoundingClientRect();
          const scroller = node.closest('.screen-scroll').getBoundingClientRect();
          return value.left >= scroller.left && value.right <= scroller.right;
        }""")
        assert number.locator("..").inner_text().splitlines() == [
            "at least 6",
            "2 of 4 cases answered",
        ]

        screen(page, study_address.replace("tab=demands", "tab=cases"))
        all_read(page)
        cases = table(page, "Cases")
        failure = link(cases, "1 link").first
        failure.tap()
        expect(page.get_by_role("tooltip")).to_contain_text("some/modes/")
        expect(cases).not_to_contain_text("some/modes/")
        shown = failure.inner_text()
        search = page.get_by_role("searchbox", name="Find a failure")
        rows = cases.locator("tbody tr")
        expect(rows).to_have_count(4)

        held: list[Route] = []
        endpoint = "**/api/v1/screens/table"

        def hold_search(route: Route) -> None:
            query = route.request.post_data_json
            if query.get("table") == "case_summary" and query.get("filters"):
                held.append(route)
            else:
                route.continue_()

        end = give_to(page, endpoint, hold_search)
        with page.expect_request(
            lambda request: request.url.endswith("/screens/table")
            and request.method == "POST"
            and request.post_data_json.get("table") == "case_summary"
            and request.post_data_json.get("filters")
        ) as requested:
            search.fill(shown)
        source_rows = link(page.locator(".study-list"), "Tables")
        expect(source_rows).to_have_attribute("aria-disabled", "true")
        assert source_rows.get_attribute("href") is None
        save = button(page.locator(".study-list"), "CSV")
        expect(save).to_be_disabled()
        held.pop().continue_()
        end()
        expect(rows).to_have_count(2)
        expect(cases.get_by_role("link", name=shown, exact=True)).to_have_count(2)
        expect(source_rows).to_have_attribute("href", re.compile(r"[?&]table=cases"))
        expect(save).to_be_enabled()

        page.evaluate("""() => {
          const original = URL.createObjectURL;
          URL.createObjectURL = (blob) => {
            if (blob.type.includes("csv")) blob.text().then(text => { window.tableCsv = text; });
            return original.call(URL, blob);
          };
        }""")
        with page.expect_request(
            lambda request: request.url.endswith("/screens/table")
            and request.method == "POST"
            and request.post_data_json.get("format") == "csv"
        ) as exported:
            save.tap()
        assert (
            exported.value.post_data_json["filters"]
            == requested.value.post_data_json["filters"]
        )
        page.wait_for_function("() => typeof window.tableCsv === 'string'")
        csv_rows = list(csv.DictReader(page.evaluate("window.tableCsv").splitlines()))
        assert {row["kind"] for row in csv_rows} == {
            "some/modes/[1]/failures/[0]",
            "some/modes/[2]/failures/[0]",
        }
        search.fill("some/modes/[1]/failures/[0]")
        expect(rows).to_have_count(1)
        expect(cases.get_by_role("link", name=shown, exact=True)).to_have_count(1)
    with workspace(browser, entrypoint, root / "partial-demands", project) as page:
        screen(page, study_address)
        one = table(page, "Demands").get_by_role("row", name=re.compile("S1 → T"))
        number = link(one, "at least 6")
        expect(number).to_be_visible()
        assert number.locator("..").inner_text().splitlines() == [
            "at least 6",
            "2 of 4 cases answered",
        ]
        unavailable = one.get_by_text("No measured draws", exact=True).first
        assert unavailable.locator("..").inner_text().splitlines() == [
            "No measured draws",
            "0 of 1 run",
        ]
        one.get_by_role("link", name="S1 → T", exact=True).click()
        expect(page.get_by_text("3 of 5 rows recorded", exact=True)).to_be_visible()
        details = table(page, "Demands")
        expect(details.locator("tbody tr")).to_have_count(3)
        expect(details.get_by_text("No failure", exact=True)).to_be_visible()
        expect(details).not_to_contain_text("some/modes/")
        failure = details.get_by_text("1 link", exact=True).first
        all_read(page)
        failure.hover()
        expect(page.get_by_role("tooltip")).to_contain_text("some/modes/")

        selection = quote(json.dumps({"question": "fit", "study": "some"}))
        grouping = quote(json.dumps(["demand"]))
        screen(
            page,
            f"tables?record=partial.run.json&table=demands&selection={selection}&group={grouping}",
        )
        one = (
            table(page, "Demands")
            .locator("tbody tr")
            .filter(has=page.get_by_text("one", exact=True))
        )
        expect(one.get_by_role("link", name="at least 6", exact=True)).to_be_visible()
        expect(
            one.get_by_role("link", name="3", exact=True).locator("..")
        ).to_contain_text("3 of 5 rows recorded")
        one.get_by_role("link", name="at least 6", exact=True).click()
        expect(page.locator(".tables-count")).to_contain_text("3 of 5 rows recorded")
        expect(table(page, "Demands").locator("tbody tr")).to_have_count(3)
        expect(
            table(page, "Demands").get_by_text("No failure", exact=True)
        ).to_be_visible()

        complete = quote(json.dumps({"question": "placed", "study": "cut"}))
        screen(
            page,
            f"tables?record=falls.run.json&table=demands&selection={complete}&group={grouping}",
        )
        all_read(page)
        demands = table(page, "Demands")
        maximum = demands.locator("tbody a[data-tip]").first
        maximum.hover()
        expect(maximum.locator("..")).not_to_contain_text("rows recorded")
        expect(page.get_by_role("tooltip")).to_contain_text("2 of 2 rows recorded")
        expect(page.get_by_role("tooltip")).to_contain_text(
            "including the case without failures"
        )

        screen(page, study_address.replace("partial.run.json", "all-refused.run.json"))
        study = page.locator(".page.study:not([hidden])")
        expect(study.get_by_text("0 of 2 cases answered", exact=True)).to_be_visible()
        expect(study.get_by_text("No rows", exact=True)).to_have_count(0)
    print("PASS touch explanations and demand coverage", flush=True)


def check_case_arrangement(
    browser: Browser | BrowserType, entrypoint: Path, root: Path
) -> None:
    """An event shows its loss over time and the map together, with the lists below."""
    project = root / "case-arrangement"
    project.mkdir()
    source = project / "square.yaml"
    source.write_text(
        """\
units: {rate: Gb/s, time: s, resolution: 1}
physical:
  west: {attrs: {lat: 47.6, lon: -122.3}}
  north: {attrs: {lat: 41.9, lon: -87.6}}
  south: {attrs: {lat: 32.8, lon: -96.8}}
  east: {attrs: {lat: 40.7, lon: -74.0}}
network:
  nodes: {a: {location: west}, b: {location: north}, c: {location: south}, d: {location: east}}
  links:
    ab: {ends: [a, b], capacity: 10}
    bd: {ends: [b, d], capacity: 10}
    ac: {ends: [a, c], capacity: 10, metric: 5}
    cd: {ends: [c, d], capacity: 10}
rules: [{nodes: '**', set: {detection_time: 1, fib_update_time: 1}}]
domains:
  all: {nodes: '**', spf_delay: 2, forwarding: {routing: shortest_paths, admission: none}}
demands: {load: {source: a, destination: d, rate: 1}}
failures: {cut: {links: ab}, late: {links: cd}}
questions:
  timed:
    type: loss_over_time
    demands: load
    horizon: 60
    outages: [{failures: cut, start: 10, end: 40}]
  both:
    type: loss_over_time
    demands: load
    horizon: 60
    outages: [{failures: cut, start: 10, end: 40}, {failures: late, start: 12, end: 13}]
""",
        encoding="utf-8",
    )
    readings = TimeSelection(delivery=True, loads=True, recovery=True, fullest=True)
    job = ModelJob(
        "square", source, project / "square.run.json", workers=1, time_outputs=readings
    )
    result = run_jobs((job,))
    assert result["square"].status == "completed", result["square"].reason
    storm = project / "storm.yaml"
    storm.write_text(
        source.read_text(encoding="utf-8")
        .replace(
            "detection_time: 1, fib_update_time: 1",
            "detection_time: 10, fib_update_time: 10",
        )
        .replace(
            "{failures: late, start: 12, end: 13}",
            "{failures: late, start: 12, end: 13}, "
            "{failures: late, start: 14, end: 15}, "
            "{failures: late, start: 16, end: 17}",
        ),
        encoding="utf-8",
    )
    grouped = run_jobs(
        [
            ModelJob(
                "storm",
                storm,
                project / "storm.run.json",
                names="both",
                workers=1,
                time_outputs=readings,
            ),
        ]
    )["storm"]
    assert grouped.status == "completed", grouped.reason
    # The same event without the route changes, and a run that stopped at its start.
    bare = TimeSelection(delivery=True)
    run_jobs(
        [
            ModelJob(
                "bare", source, project / "bare.run.json", workers=1, time_outputs=bare
            )
        ]
    )
    struck = project / "struck.yaml"
    struck.write_text(
        TWO_EVENTS_MODEL.replace("hub, start: 150", "hub, start: 0"), encoding="utf-8"
    )
    simulator, jobs = import_module("netlab_sim.frontend"), import_module("netlab.jobs")
    solve = simulator.run
    simulator.run = lambda *args, **more: solve(*args, event_budget=1, **more)
    try:
        job = ModelJob(
            "struck", struck, project / "at-once.run.json", workers=1, time_outputs=bare
        )
        jobs._publish(job, jobs._run_job(job))
    finally:
        simulator.run = solve
    no_delivery = run_jobs(
        [
            ModelJob(
                "no-delivery",
                struck,
                project / "no-delivery.run.json",
                workers=1,
                time_outputs=TimeSelection(delivery=False, recovery=False),
            )
        ]
    )["no-delivery"]
    assert no_delivery.status == "completed", no_delivery.reason

    def box(part: Locator) -> tuple[float, float, float, float]:
        found = part.bounding_box()
        assert found is not None
        return (
            found["x"],
            found["y"],
            found["x"] + found["width"],
            found["y"] + found["height"],
        )

    for width in WIDTHS:
        with workspace(
            browser,
            entrypoint,
            root / f"case-arrangement-{width}",
            project,
            touch=width == 390,
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            case = page.locator("section.page.case:not([hidden])")
            screen(page, "case?record=square.run.json&question=timed&run=0&event=10")
            title = case.get_by_role("heading", level=1)
            expect(title).to_have_text("a – b down")
            events = case.get_by_role("navigation", name="The whole run")
            expect(events).to_contain_text("1 of 2")
            parts = case.get_by_role("navigation", name="Parts of the case")
            expect(parts.get_by_role("link")).to_have_text(
                ["Nodes", "Demands", "Path", "FIB", "Loss", "Links"]
            )
            # The demand that waited longest is open with the path that it had and has.
            expect(link(parts, "Path")).to_have_attribute("aria-current", "true")
            expect(case.get_by_role("heading", name="a → d")).to_be_visible()
            # The fullest link is that of the network that is shown.
            highest = case.get_by_role("group", name="Highest link utilization")
            for moment, said in (
                ("Before the event", "10.0%a → b and 1 more, before the event"),
                ("After convergence", "10.0%a → c and 1 more, after convergence"),
            ):
                button(case, moment).click()
                expect(highest).to_contain_text(said)
            for kind in ("now", "old"):
                expect(
                    case.locator(f".map-room .way-{kind} .head").first
                ).to_be_visible()
            # The event counts from its own start.
            expect(case.locator(".when output")).to_have_text("4 s")
            chart, picture = (
                case.locator(".timeline"),
                case.locator(".map-room .canvas"),
            )
            # The whole run stands above the way back, with the way to the next event at its right.
            whole, back = box(case.locator(".strip")), box(case.locator("a.up"))
            assert whole[3] <= back[1] and back[3] <= box(title)[1]
            assert abs(box(events)[2] - whole[2]) < 2 and box(events)[1] < back[3]
            left, upper, right, lower = box(chart)
            x, y, _, bottom = box(picture)
            if width > 1050:
                assert x > right and y < lower and bottom <= 844
                assert box(parts)[1] >= lower
                case.evaluate("page => page.scrollTo(0, page.scrollHeight)")
                _, y, _, bottom = box(picture)
                assert y >= 0 and bottom <= 844, "the map leaves with the page"
            else:
                assert y >= lower and box(parts)[1] >= bottom
            fits(page)
            link(parts, "FIB").click()
            changes = table(page, "FIB updates")
            # The list has the updates of the whole failure, not those of the time shown.
            expect(case.locator(".side-body .moment")).to_have_count(0)
            link(changes, "a").first.click()
            routes = table(page, "Forwarding table")
            expect(routes).to_contain_text("was b")
            rows = routes.locator("tbody tr").count()
            expect(case.locator(".side-body .note").first).to_have_text(
                re.compile(rf"^\S+ m?s, \d+ of {rows} routes changed$")
            )
            # The node itself has a local route, and the path stays on the map.
            expect(routes.locator("tbody tr").first).to_have_text("aLocal")
            for name in ("FIB", "Nodes", "Loss", "Links"):
                link(parts, name).click()
                expect(link(parts, name)).to_have_attribute("aria-current", "true")
                expect(case.locator(".map-room .way-now .head").first).to_be_visible()
            page.locator("body").press("ArrowRight")
            expect(title).to_have_text("a – b up")
            expect(events).to_contain_text("2 of 2")
            expect(link(events, "Next event")).to_have_count(0)
            fits(page)
            # What fails while routing still converges has a bar of its own.
            screen(page, "case?record=square.run.json&question=both&run=0&event=10")
            expect(title).to_contain_text("a – b down")
            expect(chart.locator(".outage")).to_have_count(2)
            expect(events).to_contain_text("1 of 2")
            fits(page)
            # Each event of the period opens the network as it is at its own time.
            ab, cd = "a – b", "c – d"
            for place, marked, since, failed in (
                ("event=10", "a – b down", "0 s", [ab]),
                ("event=12", "c – d down", "2 s", [ab, cd]),
                ("event=12/1", "c – d down", "2 s", [ab, cd]),
                ("at=12/1", "c – d down", "2 s", [ab, cd]),
                ("event=13", "c – d up", "3 s", [ab]),
                ("event=10&at=before", None, None, []),
            ):
                screen(
                    page,
                    "case?record=square.run.json&question=both&run=0&tab=links&"
                    + place,
                )
                expect(case.locator(".events [aria-current=true]")).to_have_text(
                    [marked] if marked else []
                )
                if since:
                    expect(case.locator(".when output")).to_have_text(since)
                heading = case.get_by_role("heading", name=re.compile("^Failed links"))
                expect(heading).to_have_count(1 if failed else 0)
                if failed:
                    expect(heading).to_have_text(f"Failed links ({len(failed)})")
                    rows = heading.locator("xpath=following-sibling::table[1]")
                    expect(rows.get_by_role("link")).to_have_text(failed)
            expect(button(case, "Before the event")).to_have_attribute(
                "aria-pressed", "true"
            )
            fits(page)
            # Without the route changes the numbers are of the named moment too.
            figures, still = case.locator(".figures"), "No route changed"
            for place, shown in (
                ("&event=0", "0 s"),
                ("&at=0", "0 s"),
                ("&event=10", None),
                ("", None),
            ):
                screen(page, f"case?record=bare.run.json&question=timed&run=0{place}")
                expect(figures).to_be_visible()
                expect(
                    figures.get_by_role("group", name="Highest link utilization")
                ).to_contain_text("Not recorded")
                if shown:
                    expect(figures).to_contain_text(still)
                    expect(figures).not_to_contain_text("100%")
                    expect(figures).not_to_contain_text("Lost volume")
                    expect(case.locator(".when output")).to_have_text(shown)
                else:
                    expect(figures).not_to_contain_text(still)
            # A run that stopped at its start would not tell more with them.
            screen(page, "run?record=at-once.run.json&question=timed&run=1")
            time = page.locator("section.page.run:not([hidden])").get_by_role(
                "group", name="Convergence time", exact=True
            )
            expect(time).to_contain_text("Not reached")
            time.get_by_text("Not reached", exact=True).click()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "Not reached before the end of the run"
            )
            stopped = page.locator(".run [role=status]").get_by_text(
                "Stopped at 0 ms of 300 ms", exact=True
            )
            stopped.click()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "Incomplete window. Covered "
            )
            chart_state = page.locator(".run-chart #run-no-traffic")
            chart_state.get_by_text("Not reached", exact=True).click()
            expect(page.get_by_role("tooltip")).to_contain_text(
                re.compile(
                    r"Incomplete window\. Covered \[0, 0\).*budget exceeded", re.I
                )
            )
            screen(page, "run?record=no-delivery.run.json&question=timed&run=1")
            chart_state.get_by_text("Not recorded", exact=True).click()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "Traffic over time was not saved."
            )
            screen(page, "run?record=storm.run.json&question=both&run=0&order=time")
            all_read(page)
            summary = page.locator(".run-event-group summary").filter(has_text="+6")
            group = summary.locator("xpath=../..")
            first = group.locator(".run-event-link").first
            if width == 390:
                expect(page).to_have_url(re.compile(r"[?&]revision=[0-9a-f]{64}"))
                before_tap = page.url
                first.tap()
                assert page.url == before_tap, (before_tap, page.url)
            else:
                first.press("Shift+Tab")
                page.keyboard.press("Tab")
                expect(first).to_be_focused()
            lines = page.get_by_role("tooltip").locator(".tip-line")
            expect(lines).to_have_count(7)
            expect(lines).to_have_text(
                [
                    re.compile(rf"^{when} s .*link {wire}")
                    for when, wire in ((10, "ab"), *((t, "cd") for t in range(12, 18)))
                ]
            )
            page.keyboard.press("Escape")
            summary.click()
            expect(group.locator("ul .run-event-link:visible")).to_have_text(
                ["c – d down", "c – d up"] * 3
            )
            credit = page.get_by_role("link", name="Cities: GeoNames, CC BY 4.0")
            expect(credit).to_be_visible()
            if width == 390:
                before_tap = page.url
                credit.tap()
                assert page.url == before_tap and len(page.context.pages) == 1
            else:
                credit.press("Shift+Tab")
                page.keyboard.press("Tab")
                expect(credit).to_be_focused()
            expect(page.get_by_role("tooltip")).to_contain_text(
                "GeoNames, CC BY 4.0, shortened; "
                "airport codes: OurAirports; outlines: Natural Earth"
            )
            fits(page)
    print("PASS an event shows its time and its map together", flush=True)


def check_refresh(browser: Browser | BrowserType, entrypoint: Path, root: Path) -> None:
    project = root / "refresh"
    project.mkdir()
    source = project / "one.yaml"
    source.write_text(MODEL, encoding="utf-8")
    folder = project / "results-0976440000000000"
    folder.mkdir()
    record = folder / "1.run.json"
    ready = run_jobs([ModelJob("saved", source, record, workers=1)])
    assert ready["saved"].status == "completed", ready["saved"].reason
    saved_at = 1798398120  # 27 December 2026 at 19:02 UTC
    os.utime(record, (saved_at, saved_at))
    for width in WIDTHS:
        with workspace(
            browser, entrypoint, root / f"refresh-ui-{width}", project
        ) as page:
            page.set_viewport_size({"width": width, "height": 844})
            model_file(page, source.name)
            page.locator("button[data-action=file]").click()
            menu = page.get_by_role("menu", name="Files")
            label = page.evaluate(
                """ms => `one.yaml, ${new Date(ms).toLocaleString('en-GB', {
              day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'
            })}`""",
                saved_at * 1000,
            )
            saved = menu.get_by_title(f"{folder.name}/{record.name}", exact=True)
            expect(saved).to_have_text(label)
            menu.get_by_role("menuitem", name="Browse files and folders").click()
            menu.get_by_title(folder.name, exact=True).click()
            child = menu.get_by_title(f"{folder.name}/{record.name}", exact=True)
            expect(child).to_have_text(label)
            child.click()
            expect(page).to_have_url(
                re.compile(r"record=results-0976440000000000(?:/|%2F)1\.run\.json")
            )
            expect(answers(page)).to_be_visible()
            page.locator("button[data-action=file]").click()
            menu.get_by_role("menuitem", name=source.name, exact=True).click()
            page.locator("button[data-action=file]").click()
            fresh = menu.get_by_title("new.run.json", exact=True)
            expect(fresh).to_have_count(0)
            answer = run_jobs(
                [ModelJob("new", source, project / "new.run.json", workers=1)]
            )
            assert answer["new"].status == "completed", answer["new"].reason
            menu.get_by_role(
                "menuitem", name="Read the folder again", exact=True
            ).click()
            expect(fresh).to_have_text(re.compile(r"^one\.yaml, "))
            fresh.click()
            expect(answers(page)).to_be_visible()
            (project / "new.run.json").unlink()
    print(
        "PASS the file menu refresh finds and opens a new external answer", flush=True
    )


def check_overtaken_checks(
    _browser: Browser | BrowserType, _entrypoint: Path, _root: Path
) -> None:
    """Of the conflicts of a draft check only the one that the page's own save made is expected."""
    source, changed = "/p/m.yaml", "The source changed. Reopen it before continuing."
    check = {"id": "m", "revision": "r1"}
    saved = {"id": "m", "revision": "r2", "source": source}
    library = {"rule": "input-changed", "message": "The file 'lib.yaml' changed"}

    def left(
        *saves: tuple[str, dict, dict],
        message: str = changed,
        issues: tuple[dict, ...] = (),
    ) -> list[str]:
        checks = OvertakenChecks()
        error = {"code": "conflict", "message": message, "issues": issues}
        checks.refused("tab", check, json.dumps({"error": error}), "refused")
        for save in saves:
            checks.saved(*save)
        return checks.others()

    own = ("tab", check, saved)
    assert left(own) == []
    assert left(own, message=f"{source}: The source {source} changed.") == []
    other = "/p/lib.yaml"
    for what, conflicts in {
        "no save": left(),
        "a library": left(own, issues=(library,)),
        "a library by its path": left(
            own, message=f"{other}: The source {other} changed."
        ),
        "a save of another tab": left(("other tab", check, saved)),
        "a save that changed nothing": left(("tab", check, {**saved, **check})),
        "a save of another version": left(("tab", {**check, "revision": "r0"}, saved)),
        "a new file": left(("tab", {"name": "n.yaml"}, saved)),
    }.items():
        assert conflicts == ["refused"], f"The conflict of {what} was not reported"
    print("PASS only the page's own save explains a conflict of its check", flush=True)


SECTIONS = {
    "overtaken-checks": check_overtaken_checks,
    "model-actions": check_model_actions,
    "model-outline-draft": check_model_outline_draft,
    "model-words": check_model_words,
    "model-issue-sources": check_model_issue_sources,
    "model-issue-click": check_model_issue_click,
    "model-short-cable": check_model_short_cable,
    "model-optic-price": check_model_optic_price,
    "model-immediate-kinds": lambda *args: check_model_immediate_edit(*args, "kinds"),
    "model-immediate-duplicates": lambda *args: check_model_immediate_edit(
        *args, "duplicates"
    ),
    "model-immediate-undo": lambda *args: check_model_immediate_edit(*args, "undo"),
    "model-immediate-undo-typing": lambda *args: check_model_immediate_edit(
        *args, "undo-typing"
    ),
    "model-immediate-save": lambda *args: check_model_immediate_edit(*args, "save"),
    "model-metric-choices": check_model_metric_choices,
    "model-background-rows": check_model_background_rows,
    "model-warning-places": check_model_warning_places,
    "model-slips": check_model_slips,
    "model-early-choice": check_model_early_choice,
    "model-link-card": check_model_link_card,
    "model-short-texts": check_model_short_texts,
    "model-tooltips": check_model_tooltips,
    "simulate-rows": check_simulate_rows,
    "show-whole-network": check_show_whole_network,
    "recipe-card": check_recipe_card,
    "deletion-notice": check_deletion_notice,
    "model-frame": check_model_frame,
    "model-presses": check_model_presses,
    "census-choice": check_census_choice,
    "study-growth": check_study_growth,
    "results": check_results,
    "results-return": check_results_return,
    "results-words": check_results_words,
    "tables": check_tables_address,
    "tables-opening": check_tables_opening,
    "demands-paging": check_demands_paging,
    "run-map": check_run_map,
    "run-return": check_run_return,
    "run-scroll": check_run_scroll,
    "run-event-return": check_run_event_return,
    "run-event-words": check_run_event_words,
    "record-status": check_record_status,
    "cables": check_record_with_cables,
    "studies": check_studies,
    "short-labels": check_short_labels,
    "table-export": check_table_export,
    "tables-filter-cells": check_tables_filter_cells,
    "later-runs": check_later_runs,
    "changed-record": check_changed_and_missing,
    "held-run": check_held_run,
    "study-run-names": check_study_run_names,
    "study-question-scope": check_study_question_scope,
    "study-tables-question": check_study_tables_question,
    "study-live-link": check_study_live_link,
    "study-seed-picker": check_study_seed_picker,
    "study-metric-limits": check_study_metric_limits,
    "study-first-screen": check_study_first_screen,
    "study-price-scope": check_study_price_scope,
    "study-comparison-scope": check_study_comparison_scope,
    "study-comparison-labels": check_study_comparison_labels,
    "study-comparison-explanations": check_study_comparison_explanations,
    "study-overview-review": check_study_overview_review,
    "study-redraw": check_study_redraw,
    "study-equipment-scroll": check_study_equipment_scroll,
    "failure-groups": check_failure_groups,
    "failure-weights": check_failure_weights,
    "outages": check_outages,
    "launch": check_launch,
    "project-notices": check_project_notices,
    "record-header": check_record_header,
    "study-files": check_study_files,
    "frame-switch": check_frame_switch,
    "busy-server": check_busy_server,
    "old-numbers": check_old_numbers,
    "stopped-run": check_stopped_run,
    "study-terminal-progress": check_study_terminal_progress,
    "run-leads": check_run_leads_to_results,
    "single-results": check_single_results,
    "workbench": check_workbench,
    "keyboard": check_keyboard,
    "draft-recovery": check_draft_recovery,
    "capacity-directions": check_capacity_directions,
    "model-edit-summary": check_model_edit_summary,
    "model-diagram-card": check_model_diagram_card,
    "map": check_map,
    "map-credits": check_map_credits,
    "near-links": check_near_links,
    "case-tabs": check_case_tabs,
    "return-to-case": check_return_to_case,
    "case-names": check_case_names,
    "case-arrangement": check_case_arrangement,
    "row-explanations": check_row_explanations,
    "refresh": check_refresh,
}

# Rounded seconds from the installed smoke logs. Sections without a measurement
# here, including new sections, use the same default estimate.
LONG_SECTION_SECONDS = {
    "results": 150,
    "busy-server": 60,
    "map-credits": 50,
    "model-actions": 50,
    "old-numbers": 50,
    "record-status": 50,
    "run-event-return": 50,
    "record-header": 40,
}


def smoke_part(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", value)
    if match is not None:
        part, total = map(int, match.groups())
        if 1 <= part <= total <= len(SECTIONS):
            return part, total
    raise argparse.ArgumentTypeError(
        f"expected K/N with 1 <= K <= N <= {len(SECTIONS)}"
    )


def section_parts(total: int) -> list[list[str]]:
    if unknown := LONG_SECTION_SECONDS.keys() - SECTIONS.keys():
        raise ValueError(f"no such browser sections: {sorted(unknown)}")
    positions = {name: index for index, name in enumerate(SECTIONS)}
    seconds = {name: LONG_SECTION_SECONDS.get(name, 20) for name in SECTIONS}
    parts: list[list[str]] = [[] for _ in range(total)]
    part_seconds = [0] * total
    for name in sorted(SECTIONS, key=seconds.__getitem__, reverse=True):
        index = min(range(total), key=part_seconds.__getitem__)
        parts[index].append(name)
        part_seconds[index] += seconds[name]
    for part in parts:
        part.sort(key=positions.__getitem__)
    if not all(parts) or sorted(name for part in parts for name in part) != sorted(
        SECTIONS
    ):
        raise ValueError("browser parts must contain every section exactly once")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--section",
        action="append",
        choices=SECTIONS,
        help="run a named section (repeat to select several, default: all)",
    )
    selection.add_argument("--part", type=smoke_part, metavar="K/N")
    parser.add_argument(
        "--single-process",
        action="store_true",
        help="launch a separate single-process Chromium for each context",
    )
    options = parser.parse_args()
    marker = "PASS installed NetLab UI browser smoke"
    if options.part is not None:
        part, total = options.part
        selected = section_parts(total)[part - 1]
        marker += f" part {part}/{total}"
    else:
        selected = [
            name
            for name in SECTIONS
            if options.section is None or name in options.section
        ]
    for key in ("DEBUG", "PWDEBUG", "NODE_DEBUG"):
        os.environ.pop(key, None)
    entrypoint = installed_entrypoint()
    expect.set_options(timeout=WAIT)
    completed = []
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
                if name in selected:
                    print(f"RUN {name}", flush=True)
                    started = monotonic()
                    section(browser, entrypoint, root)
                    completed.append(name)
                    if options.part is not None:
                        print(
                            f"DONE {name} ({monotonic() - started:.2f} s)", flush=True
                        )
    if completed != selected:
        raise ValueError(
            f"browser sections incomplete: expected {selected}, ran {completed}"
        )
    if options.section is None:
        print(marker, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(clean_error(error)) from None
