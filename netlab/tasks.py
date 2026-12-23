"""Local task queue: Python callables, isolated workers, enforceable deadlines."""

from __future__ import annotations

import math
import multiprocessing
from concurrent.futures import Future
from types import TracebackType
from typing import Any, Callable, TypeVar, cast

R = TypeVar("R")


class TaskQueue:
    """Own a bounded process pool; failures propagate through standard futures.

    Use as a context manager with picklable functions and arguments. The pool
    checks timeouts periodically from worker acknowledgement. On exceptional
    exit it stops queued and running work and joins its workers.
    """

    def __init__(
        self,
        workers: int = 1,
        *,
        initializer: Callable[..., None] | None = None,
        initargs: tuple[Any, ...] = (),
    ) -> None:
        from pebble import ProcessPool

        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be positive")
        self._pool = ProcessPool(
            max_workers=workers,
            context=cast(Any, multiprocessing.get_context("spawn")),
            initializer=initializer,
            initargs=initargs,
        )

    def __enter__(self) -> TaskQueue:
        return self

    def submit(
        self,
        function: Callable[..., R],
        *args: Any,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Future[R]:
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be positive or None")
        return cast(
            Future[R],
            self._pool.schedule(function, args=args, kwargs=kwargs, timeout=timeout),
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc is not None:
            self._stop(exc)
            return
        try:
            self._pool.close()
            self._pool.join()
        except BaseException as error:
            self._stop(error)
            raise

    def _stop(self, original: BaseException) -> None:
        try:
            self._pool.stop()
            self._pool.join()
        except BaseException as error:
            original.add_note(f"Worker pool cleanup failed: {error!r}")
