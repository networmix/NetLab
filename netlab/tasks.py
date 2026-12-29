"""Local task queue: Python callables, isolated workers, enforceable deadlines."""

from __future__ import annotations

import ctypes
import gc
import importlib
import math
import multiprocessing
import os
import signal
import sys
from collections.abc import Iterator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import cache
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from threading import Lock, get_ident
from time import monotonic
from traceback import format_exc
from types import TracebackType
from typing import Any, Callable, TypeVar

R = TypeVar("R")


def _respond(
    channel: Connection, function: Callable, args: tuple, kwargs: dict
) -> None:
    channel.send_bytes(b"")  # Start the deadline only after receipt.
    try:
        channel.send((True, function(*args, **kwargs)))
    except BaseException as error:
        from pebble.common.types import RemoteException

        channel.send((False, RemoteException(error, format_exc())))


def _serve(channel: Connection, modules: tuple[str, ...]) -> None:
    # Large model tables survive many young collections. Scan the oldest
    # generation less often in this spawned worker, leaving the caller alone.
    gc.set_threshold(*gc.get_threshold()[:2], 200)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT,))
    if hasattr(os, "register_at_fork"):
        # A fork during a task must not keep a partial reply open in recv().
        os.register_at_fork(after_in_child=channel.close)
    with channel:
        for name in modules:
            # A task that needs a broken module reports it with its own row.
            with suppress(Exception):
                importlib.import_module(name)
        while True:
            try:
                setup, *request = channel.recv()
            except EOFError:
                # The process ends: do not spend time on tearing its models down.
                gc.freeze()
                return
            for initializer, arguments in setup:
                initializer(*arguments)
            _respond(channel, *request)
            del request


_Worker = tuple[BaseProcess, Connection]


def _start_worker(modules: tuple[str, ...] = ()) -> _Worker:
    context = multiprocessing.get_context("spawn")
    channel, child = context.Pipe()
    process = context.Process(target=_serve, args=(child, modules))
    try:
        with child, _quiet_start():
            process.start()
    except BaseException:
        channel.close()
        if process.pid is not None:
            process.kill()
            process.join()
        raise
    return process, channel


@contextmanager
def _quiet_start() -> Iterator[None]:
    """Keep Ctrl-C from a new process until it ignores the signal by itself.

    The signal reaches the whole process group, and a new process inherits what its
    parent blocks. The parent gets a signal of this time at the end.
    """
    if not hasattr(signal, "pthread_sigmask"):
        yield
        return
    from multiprocessing import resource_tracker

    # The start of the tracker can lift the block, so it comes before.
    resource_tracker.ensure_running()
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGINT,))
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)


# Workers that no queue has taken yet.
_early: list[_Worker] = []


@contextmanager
def early_worker(*modules: str) -> Iterator[None]:
    """Start a worker that imports `modules` while the caller prepares its first task.

    The next queue takes the worker. One that no queue took is stopped at the end.
    """
    worker = None
    try:
        # An interrupt must not come between the start and the list of what to stop.
        with _quiet_start():
            worker = _start_worker(modules)
            _early.append(worker)
        yield
    finally:
        if worker in _early:
            _early.remove(worker)
            process, channel = worker
            channel.close()
            process.kill()
            process.join()


def _wait_for_message(
    process: BaseProcess, channel: Connection, timeout: float | None = None
) -> None:
    # A helper can inherit both the pipe and the process sentinel. Neither
    # closing is a reliable indication that the worker itself has exited.
    deadline = None if timeout is None else monotonic() + timeout
    while True:
        wait = 0.2
        if deadline is not None:
            wait = min(wait, max(0.0, deadline - monotonic()))
        if channel.poll(wait):
            return
        if not process.is_alive():
            if channel.poll():
                return
            raise EOFError("Worker exited before replying")
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Task timeout", timeout)


@cache
def _libproc() -> ctypes.CDLL:
    return ctypes.CDLL("/usr/lib/libSystem.B.dylib")


def _children(pid: int) -> list[int]:
    """The processes that this one started and that still run."""
    if sys.platform == "darwin":
        size = 256
        while True:
            found = (ctypes.c_int * size)()
            # 6 is PROC_PPID_ONLY. The reply is a number of bytes.
            count = _libproc().proc_listpids(6, pid, found, ctypes.sizeof(found))
            count //= ctypes.sizeof(ctypes.c_int)
            if count < size:
                return [one for one in found[: max(0, count)] if one]
            size *= 2
    children = []
    for path in Path("/proc").glob("[0-9]*/stat"):
        # A process can end at any moment. Its name can contain spaces and brackets.
        with suppress(OSError, ValueError, IndexError):
            if int(path.read_text().rsplit(")", 1)[-1].split()[1]) == pid:
                children.append(int(path.parent.name))
    return children


def _end(process: BaseProcess) -> None:
    """Kill a worker with the processes that its tasks started, and wait for it.

    They would go on beside the next attempt. The worker cannot have a process group
    of its own, because the workspace counts and stops a run by its group.
    """
    if process.is_alive() and process.pid is not None:
        # A stopped process starts no other and stays the parent of its children.
        tree, size = [process.pid], 0
        while hasattr(signal, "SIGSTOP") and len(tree) > size:
            # Look again for what a process started just before it stopped.
            size = len(tree)
            for pid in tree:
                with suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGSTOP)
                tree += [one for one in _children(pid) if one not in tree]
        for pid in tree[1:]:
            with suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        process.kill()
    process.join()


class TaskQueue:
    """Run picklable callables in a bounded pool of spawned processes.

    Each dispatcher thread owns one worker and its private pipe. A killed
    worker cannot strand a shared queue lock. Even before acknowledgement we
    know exactly which future to fail, without replaying the call.
    """

    def __init__(
        self,
        workers: int = 1,
        *,
        initializer: Callable[..., None] | None = None,
        initargs: tuple[Any, ...] = (),
    ) -> None:
        if type(workers) is not int or workers < 1:
            raise ValueError("workers must be positive")
        self._executor = ThreadPoolExecutor(max_workers=workers)
        self._initializer = initializer
        self._initargs = initargs
        self._workers: dict[int, _Worker] = {}
        self._lock = Lock()
        self._stopping = False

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
        return self._executor.submit(self._call, function, args, kwargs, timeout)

    def _worker(self) -> tuple[_Worker, tuple]:
        """The process of this thread, and what a new one has to run before its first task."""
        with self._lock:
            if self._stopping:
                raise CancelledError
            key = get_ident()
            if key in self._workers:
                process, channel = self._workers[key]
                if process.is_alive():
                    return (process, channel), ()
                channel.close()
                process.join()
                del self._workers[key]
            worker = _early.pop() if _early else _start_worker()
            self._workers[key] = worker
            if self._initializer is None:
                return worker, ()
            return worker, ((self._initializer, self._initargs),)

    def _call(
        self,
        function: Callable[..., R],
        args: tuple,
        kwargs: dict,
        timeout: float | None,
    ) -> R:
        (process, channel), setup = self._worker()
        try:
            channel.send((setup, function, args, kwargs))
            _wait_for_message(process, channel)
            channel.recv_bytes()
            _wait_for_message(process, channel, timeout)
            success, result = channel.recv()
        except BaseException as error:
            with self._lock:
                del self._workers[get_ident()]
                channel.close()
                _end(process)
            if isinstance(error, (EOFError, OSError)) and not isinstance(
                error, TimeoutError
            ):
                from pebble import ProcessExpired

                # Another dispatcher starting a process can reap this child.
                # Use Pebble's default code if the status is not available yet.
                raise ProcessExpired(
                    "Abnormal termination", process.exitcode or 0, process.pid
                ) from error
            raise
        if not success:
            raise result
        return result

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc is not None:
            self._stop(exc)
            return
        self.close()

    def close(self) -> None:
        """Stop the workers when their tasks are done. It can be called again."""
        try:
            self._shutdown(False)
        except BaseException as error:
            self._stop(error)
            raise

    def kill(self) -> None:
        """Stop the workers at once. Their tasks fail, and the queue takes no others."""
        self._shutdown(True)

    def _shutdown(self, cancel: bool) -> None:
        if cancel:
            with self._lock:
                self._stopping = True
                for process, _ in self._workers.values():
                    _end(process)
        self._executor.shutdown(cancel_futures=cancel)
        while self._workers:
            _, (process, channel) = self._workers.popitem()
            channel.close()
            process.join(1)
            _end(process)

    def _stop(self, original: BaseException) -> None:
        try:
            self._shutdown(True)
        except BaseException as error:
            original.add_note(f"Worker pool cleanup failed: {error!r}")
