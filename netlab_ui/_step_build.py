"""The build of a draft that a person starts, because its Census step takes longer than a check."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic

from .errors import WorkspaceError


class StepBuild:
    """One build at a time, with the steps that it leaves for later checks.

    The steps are kept until the workspace is closed.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._folder: TemporaryDirectory | None = None
        self._thread: Thread | None = None
        self._stop = Event()
        self._began = self._ended = 0.0
        self._state: dict = {"id": None, "status": None}

    @property
    def built(self) -> Path:
        with self._lock:
            if self._folder is None:
                self._folder = TemporaryDirectory(prefix="netlab-steps-")
                Path(self._folder.name, "steps").mkdir()
            return Path(self._folder.name, "steps")

    @property
    def _progress(self) -> Path:
        return self.built.parent / "progress.jsonl"

    def start(self, build: Callable[[str, Event], object], model: str | None) -> dict:
        """Run ``build(progress, stop)`` in a thread for the file with the id ``model``.

        It writes its steps to the file ``progress``.
        """
        progress = self._progress
        with self._lock:
            if self._state["status"] == "running":
                raise WorkspaceError(
                    "A network is being built already.", code="busy", status=409
                )
            progress.unlink(missing_ok=True)
            self._stop = Event()
            self._began = monotonic()
            self._state = {
                "id": token_urlsafe(),
                "model": model,
                "status": "running",
                "reason": None,
                "issues": [],
            }
            self._thread = Thread(
                target=self._run, args=(build, str(progress)), daemon=True
            )
            self._thread.start()
        return self.view()

    def _run(self, build: Callable[[str, Event], object], progress: str) -> None:
        ended: dict = {"status": "completed"}
        try:
            build(progress, self._stop)
        except WorkspaceError as error:
            ended = {"status": "failed", "reason": error.message}
            if error.code == "cancelled":
                ended = {"status": "cancelled"}
            elif error.issues:
                ended["issues"] = error.issues
        except Exception as error:
            name = type(error).__name__
            reason = f"The network could not be built: internal error {name}."
            ended = {"status": "failed", "reason": reason}
        with self._lock:
            self._ended = monotonic()
            self._state.update(ended)

    def view(self) -> dict:
        """The last build, with the step that it has reached and its time in seconds."""
        try:
            *_, last = self._progress.read_text(encoding="utf-8").splitlines()
            step = json.loads(last)
        except (FileNotFoundError, ValueError):
            step = None  # Nothing is written yet, or the last line is not complete.
        with self._lock:
            running = self._state["status"] == "running"
            seconds = (monotonic() if running else self._ended) - self._began
            return {**self._state, "step": step, "seconds": round(seconds, 1)}

    def cancel(self) -> dict:
        self._stop.set()
        return self.view()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._folder is not None:
            self._folder.cleanup()
