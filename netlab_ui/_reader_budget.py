"""Estimate how many saved Study rows can be read in the background."""

from __future__ import annotations

from netlab.machine import available_processors

from ._worker_limits import PROCESS_MEMORY

MAX_STUDY_READERS = 8
# Keep 1 GiB for foreground work when admitting the original three readers.
STUDY_BASELINE_MEMORY_ALLOWANCE = 1024**3
_MIN_ROW_MEMORY = 512 * 1024**2
# A 49 MiB Interconnect row peaked at 754 MiB while it was checked and summarized.
_SMALL_ROW_EXPANSION = 20
# Results peaked at 5.55 GiB while reading a 497 MiB record (about 11.4 times
# the saved size). Allow about 30% more for large record readers.
_LARGE_RECORD_EXPANSION = 15


def study_reader_limit() -> int:
    """Leave a processor for foreground requests, within the machine's CPU set."""
    return max(1, min(MAX_STUDY_READERS, available_processors() - 1))


def record_reader_memory(file_size: int, *, limit: int) -> int:
    return min(limit, _LARGE_RECORD_EXPANSION * file_size)


def study_row_memory(file_size: int, *, limit: int = PROCESS_MEMORY) -> int:
    """Reserve enough memory for a Study reader before admitting more rows."""
    small_row = min(
        PROCESS_MEMORY, max(_MIN_ROW_MEMORY, _SMALL_ROW_EXPANSION * file_size)
    )
    return max(min(limit, small_row), record_reader_memory(file_size, limit=limit))
