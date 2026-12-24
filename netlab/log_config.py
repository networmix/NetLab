"""Configure shared logging for NetLab packages."""

from __future__ import annotations

import logging
import os
import sys

_LEVELS = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET")


def set_global_log_level(level: int | str, *, setting: str = "log level") -> None:
    """Set NetLab logger levels, preserving existing application handlers.

    ``level`` is a logging level number or one of the level names, in any
    case. Another name is refused with the ``setting`` it came from.
    """
    if isinstance(level, bool) or not isinstance(level, (int, str)):
        raise ValueError(f"{setting} must be a level name or number: {level!r}")
    if isinstance(level, str):
        if level.upper() not in _LEVELS:
            raise ValueError(f"{setting} {level!r} is not one of {', '.join(_LEVELS)}")
        level = int(getattr(logging, level.upper()))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    logging.getLogger("netlab").setLevel(level)


def configure_from_env() -> None:
    """Use NETLAB_LOG_LEVEL, defaulting to INFO for a blank or missing value."""
    value = os.environ.get("NETLAB_LOG_LEVEL", "").strip()
    set_global_log_level(value or logging.INFO, setting="NETLAB_LOG_LEVEL")
