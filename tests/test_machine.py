"""How many tasks run at once follows from free memory and processors."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from netlab import machine

GiB = 1024**3


def test_mac_memory_counts_cached_pages_once(monkeypatch):
    page_size = 16 * 1024
    counters = {
        "Pages free": GiB // 2,
        "Pages speculative": GiB // 8,
        "Pages purgeable": GiB // 4,
        "File-backed pages": 6 * GiB,
    }
    output = "\n".join(
        f"{name}: {size // page_size}." for name, size in counters.items()
    )
    monkeypatch.setattr(machine.sys, "platform", "darwin")
    monkeypatch.setattr(machine.os, "sysconf", lambda _: page_size)
    monkeypatch.setattr(
        machine.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=output),
    )

    assert machine.available_memory() == 4 * GiB + 3 * GiB // 4


V2 = "31 23 0:27 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw,nsdelegate\n"


def _linux(monkeypatch, files):
    """Read these files and no others. An error in place of a text is raised."""

    def read(path):
        text = files.get(str(path), FileNotFoundError(str(path)))
        if isinstance(text, Exception):
            raise text
        return text

    memory = {"/proc/meminfo": f"MemAvailable: {16 * GiB // 1024} kB\n"}
    files = memory | files
    monkeypatch.setattr(machine.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", read)


@pytest.mark.parametrize(
    ("groups", "mounts", "top"),
    [
        ("0::/work/ui\n", V2, "/sys/fs/cgroup"),
        ("0::/work/ui\n", V2.replace("/sys/fs/", r"/my\040"), "/my cgroup"),
        # A container that sees its own path on the host.
        ("0::/pod/work/ui\n", V2.replace(" / ", " /pod "), "/sys/fs/cgroup"),
    ],
)
def test_cgroup_budget_excludes_inactive_file_cache(monkeypatch, groups, mounts, top):
    files = {
        "/proc/self/cgroup": groups,
        "/proc/self/mountinfo": mounts,
        f"{top}/work/ui/memory.max": "max\n",
        f"{top}/work/memory.max": f"{8 * GiB}\n",
        f"{top}/work/memory.current": f"{15 * GiB // 2}\n",
        f"{top}/work/memory.stat": f"file {7 * GiB}\ninactive_file {6 * GiB}\n",
    }
    _linux(monkeypatch, files)
    assert machine.available_memory() == 9 * GiB // 2
    # A limit that cannot be read says nothing about the memory that is left.
    _linux(monkeypatch, files | {f"{top}/work/memory.max": PermissionError()})
    assert machine.available_memory() is None
    assert machine.shared_limits(5).most == 1


@pytest.mark.parametrize("order", [1, -1])
def test_the_mount_that_shows_the_group_is_read_whatever_the_order(monkeypatch, order):
    mounts = [
        V2.replace(" / ", " /pod/other ").replace("/sys/fs/cgroup", "/elsewhere"),
        V2.replace(" / ", " /pod/work ").replace("/sys/fs/cgroup", "/inner"),
        V2.replace(" / ", " /pod ").replace("/sys/fs/cgroup", "/outer"),
    ]
    files = {
        "/proc/self/cgroup": "0::/pod/work\n",
        "/proc/self/mountinfo": "".join(mounts[::order]),
        "/elsewhere/memory.max": f"{15 * GiB}\n",
        "/elsewhere/memory.current": "0\n",
        "/inner/memory.max": "max\n",
        "/outer/work/memory.max": "max\n",
        "/outer/memory.max": f"{6 * GiB}\n",
        "/outer/memory.current": f"{GiB}\n",
    }
    _linux(monkeypatch, files)
    assert machine.available_memory() == 3 * GiB
    # No mount shows the group of the process, so a limit can be out of sight.
    _linux(monkeypatch, files | {"/proc/self/mountinfo": mounts[0]})
    assert machine.available_memory() is None


def test_a_first_version_of_control_groups_limits_the_memory_too(monkeypatch):
    files = {
        "/proc/self/cgroup": "9:memory:/work\n4:cpu,cpuacct:/\n0::/other\n",
        "/proc/self/mountinfo": V2
        + "40 23 0:30 / /groups/cpu rw - cgroup cgroup rw,cpu,cpuacct\n"
        + "41 23 0:31 / /groups/memory rw shared:9 - cgroup cgroup rw,memory\n",
        "/groups/memory/work/memory.limit_in_bytes": f"{4 * GiB}\n",
        "/groups/memory/work/memory.usage_in_bytes": f"{2 * GiB}\n",
        "/groups/memory/work/memory.stat": f"cache 1\ntotal_inactive_file {GiB}\n",
        "/groups/memory/memory.limit_in_bytes": "9223372036854771712\n",
        "/groups/memory/memory.usage_in_bytes": f"{20 * GiB}\n",
    }
    _linux(monkeypatch, files)
    assert machine.available_memory() == GiB


@pytest.mark.parametrize(
    ("groups", "available"),
    [
        ("", 14 * GiB),  # The kernel has no control groups.
        ("0::/work\n", None),  # The limit of this group is out of sight.
        ("9:memory:/work\n0::/\n", None),
    ],
)
def test_a_group_that_is_not_mounted_may_have_a_limit(monkeypatch, groups, available):
    mounts = "22 1 8:1 / / rw - ext4 /dev/sda1 rw\n"
    files = {"/proc/self/cgroup": groups, "/proc/self/mountinfo": mounts}
    _linux(monkeypatch, files)
    assert machine.available_memory() == available


def test_a_refused_affinity_leaves_the_number_of_processors(monkeypatch):
    def refused(_):
        raise PermissionError

    monkeypatch.setattr(machine.os, "sched_getaffinity", refused, raising=False)
    monkeypatch.setattr(machine.os, "cpu_count", lambda: 6)
    assert machine.available_processors() == 6


@pytest.mark.parametrize(
    ("leaf", "parent", "top", "affinity", "processors"),
    [
        ("max 100000", "250000 100000", "400000 100000", 8, 2),
        ("25000 50000", "max 100000", "max 100000", 8, 1),
        ("300000 100000", "max 100000", "300000 200000", 8, 1),
        ("max 100000", "600000 100000", "max 100000", 4, 4),
        (PermissionError(), "200000 100000", "bad data", 8, 2),
        ("100000 0", "max 100000", "max 100000", 8, 8),
    ],
)
def test_cpu_quota_limits_affinity_in_nested_groups(
    monkeypatch, leaf, parent, top, affinity, processors
):
    _linux(
        monkeypatch,
        {
            "/proc/self/cgroup": "0::/pod/work/ui\n",
            "/proc/self/mountinfo": V2.replace(" / ", " /pod "),
            "/sys/fs/cgroup/work/ui/cpu.max": leaf,
            "/sys/fs/cgroup/work/cpu.max": parent,
            "/sys/fs/cgroup/cpu.max": top,
        },
    )
    monkeypatch.setattr(
        machine.os, "sched_getaffinity", lambda _: range(affinity), raising=False
    )
    assert machine.available_processors() == processors


def test_cpu_quota_in_a_legacy_cpu_group(monkeypatch):
    _linux(
        monkeypatch,
        {
            "/proc/self/cgroup": "4:cpu,cpuacct:/work\n0::/other\n",
            "/proc/self/mountinfo": V2
            + "40 23 0:30 / /groups/cpu rw - cgroup cgroup rw,cpu,cpuacct\n",
            "/groups/cpu/work/cpu.cfs_quota_us": "-1",
            "/groups/cpu/cpu.cfs_quota_us": "300000",
            "/groups/cpu/cpu.cfs_period_us": "100000",
        },
    )
    monkeypatch.setattr(
        machine.os, "sched_getaffinity", lambda _: range(8), raising=False
    )
    assert machine.available_processors() == 3


def test_truncated_memory_counter_is_unavailable(monkeypatch):
    monkeypatch.setattr(machine.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda _: "MemAvailable:\n")

    assert machine.available_memory() is None


@pytest.mark.parametrize(
    ("processors", "free", "count", "first", "most", "threads"),
    [
        (28, 200, 20, 4, 20, 6),
        (28, 200, 2, 2, 2, 13),
        (28, 200, 1, 1, 1, 28),
        (28, 14, 20, 1, 20, 27),
        (4, 200, 20, 3, 3, 1),
        (2, 200, 20, 1, 1, 1),
        (1, 200, 20, 1, 1, 1),
        (28, 0.5, 20, 1, 20, 27),
        (28, -1, 20, 1, 1, 27),
        (28, None, 20, 1, 1, 27),
    ],
)
def test_shared_limits_leave_the_machine_usable(
    monkeypatch, processors, free, count, first, most, threads
):
    monkeypatch.setattr(machine, "available_processors", lambda: processors)
    monkeypatch.setattr(machine, "available_memory", lambda: free and int(free * GiB))
    limits = machine.shared_limits(count)
    assert (limits.first, limits.most) == (first, most)
    assert limits.threads(limits.tasks(), 0) == threads


def test_finished_tasks_make_room_until_the_memory_is_shared_out():
    limits = machine.Limits(first=2, most=8, processors=9, memory=12 * GiB)
    assert [limits.tasks(finished, GiB) for finished in (0, 1, 3, 20)] == [2, 3, 5, 8]
    assert limits.tasks(20, 3 * GiB) == 4
    assert limits.tasks(20, 100 * GiB) == 1
    lower = limits.at_most(3)
    assert [lower.tasks(finished, GiB) for finished in (0, 20)] == [2, 3]
    assert limits.at_most(1).tasks(20, GiB) == 1


def test_a_known_need_sets_the_number_of_tasks(monkeypatch):
    monkeypatch.setattr(machine, "available_processors", lambda: 28)
    monkeypatch.setattr(machine, "available_memory", lambda: 20 * GiB)
    counts = [machine.shared_limits(9, need=need * GiB).first for need in (1, 4, 30)]
    assert counts == [9, 2, 1]
    assert machine.shared_limits(9, need=GiB, reserved=12 * GiB).first == 4
    sizes = [machine.record_memory(size * 1024**2) // 1024**2 for size in (1, 50, 500)]
    assert sizes == [512, 1000, 7500]
    counts = [
        machine.reading_limits([1, size * 1024**2] * 6).first for size in (1, 100, 500)
    ]
    assert counts == [10, 5, 1]
    assert machine.reading_limits([]).first == 1
