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


def configure_from_env(
    var_name: str = "NETLAB_LOG_LEVEL", default: int | str = logging.INFO
) -> None:
    """Set the level from ``var_name``, or ``default`` when it is unset or empty."""
    value = os.environ.get(var_name)
    if value is None or value.strip() == "":
        set_global_log_level(default)
        return
    set_global_log_level(value.strip(), setting=var_name)
