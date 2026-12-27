"""Network comparisons still wanted by open Study views."""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from secrets import token_urlsafe
from threading import Event, Lock
from time import monotonic

from .errors import WorkspaceError

_Pair = tuple[str, str]
_IDLE = (
    120  # A tab that disappears without a final request stops renewing its interest.
)


@dataclass
class _Visit:
    until: float = field(default_factory=lambda: monotonic() + _IDLE)
    requests: int = 0
    pending: dict[_Pair, None] = field(default_factory=dict)
    failed: dict[_Pair, dict] = field(default_factory=dict)


class ScreenNetworks:
    def __init__(self, compare: Callable[[str, str, Event], dict]) -> None:
        self._compare = compare
        self._lock = Lock()
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._running = False
        self._active: tuple[_Pair, Event] | None = None
        self._visits: dict[str | None, _Visit] = {}
        self._results: dict[_Pair, dict] = {}

    def open(self) -> str:
        with self._lock:
            self._expire()
            key = token_urlsafe()
            self._visits[key] = _Visit()
            return key

    def leave(self, key: str) -> None:
        with self._lock:
            self._visits.pop(key, None)
            self._cancel_if_unwanted()

    def reset(self) -> None:
        with self._lock:
            self._visits.clear()
            self._results.clear()
            self._cancel_if_unwanted()

    def close(self) -> None:
        self.reset()
        self._worker.shutdown()

    @contextmanager
    def serving(self, key: str) -> Iterator[None]:
        with self._lock:
            self._expire()
            visit = self._visit(key)
            visit.requests += 1
        try:
            yield
        finally:
            with self._lock:
                visit.requests -= 1
                visit.until = monotonic() + _IDLE

    def known(self, key: str | None) -> dict:
        with self._lock:
            self._expire()
            if key is None:
                self._visits.setdefault(None, _Visit())
            visit = self._visit(key)
            known = {**self._results, **visit.failed}
            if key is None:
                # A request without a visit receives the failure once.
                visit.failed.clear()
                visit.until = monotonic() + _IDLE
            return known

    def _visit(self, key: str | None) -> _Visit:
        try:
            return self._visits[key]
        except KeyError:
            raise WorkspaceError(
                "The open comparison changed.", code="conflict", status=409
            ) from None

    def want(self, key: str | None, pairs: Iterable[_Pair]) -> None:
        with self._lock:
            visit = self._visits.get(key)
            if visit is None:
                return
            visit.pending = dict.fromkeys(
                pair
                for pair in pairs
                if pair not in self._results and pair not in visit.failed
            )
            self._cancel_if_unwanted()
            if visit.pending and not self._running:
                self._running = True
                self._worker.submit(self._run)

    def _expire(self) -> None:
        now = monotonic()
        expired = [
            key
            for key, visit in self._visits.items()
            if not visit.requests and visit.until <= now
        ]
        for key in expired:
            del self._visits[key]
        self._cancel_if_unwanted()

    def _cancel_if_unwanted(self) -> None:
        if self._active is not None:
            pair, stop = self._active
            if not any(pair in visit.pending for visit in self._visits.values()):
                stop.set()

    def _run(self) -> None:
        while True:
            with self._lock:
                self._expire()
                pair = next(
                    (
                        next(iter(visit.pending))
                        for visit in reversed(self._visits.values())
                        if visit.pending
                    ),
                    None,
                )
                if pair is None:
                    self._running = False
                    return
                stop = Event()
                self._active = pair, stop
            try:
                result = self._compare(*pair, stop)
            except Exception as error:
                message = (
                    error.message if isinstance(error, WorkspaceError) else str(error)
                )
                result = {"unavailable": message or type(error).__name__}
            with self._lock:
                self._active = None
                if stop.is_set():
                    continue
                if "unavailable" not in result:
                    self._results[pair] = result
                for visit in self._visits.values():
                    if pair in visit.pending:
                        del visit.pending[pair]
                        if "unavailable" in result:
                            visit.failed[pair] = result
