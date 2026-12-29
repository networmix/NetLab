"""Estimate how many saved Study rows can be read in the background."""

from __future__ import annotations

from netlab.machine import available_processors

MAX_STUDY_READERS = 8
# Keep 1 GiB for foreground work when admitting the original three readers.
STUDY_BASELINE_MEMORY_ALLOWANCE = 1024**3


def study_reader_limit() -> int:
    """Leave a processor for foreground requests, within the machine's CPU set."""
    return max(1, min(MAX_STUDY_READERS, available_processors() - 1))
