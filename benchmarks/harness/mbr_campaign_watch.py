"""Linux host observations for one fresh benchmark process."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

from benchmarks.harness.l2l_box import FOREIGN_READ_BYTES, SuspendWatch


def _power() -> bool | None:
    supplies = Path("/sys/class/power_supply")
    states = []
    for supply in supplies.iterdir():
        scope = supply / "scope"
        if scope.exists() and scope.read_text().strip() == "Device":
            continue
        if (supply / "type").read_text().strip() == "Battery":
            continue
        online = supply / "online"
        if online.exists():
            states.append(online.read_text().strip())
    return any(state == "1" for state in states) if states else None


def ac_online() -> bool | None:
    try:
        return _power()
    except OSError:
        return None


def sleep_snapshot() -> tuple[float | None, int | None]:
    clock = getattr(time, "CLOCK_BOOTTIME", None)
    offset = None if clock is None else time.clock_gettime(clock) - time.monotonic()
    try:
        count = int(Path("/sys/power/suspend_stats/success").read_text())
    except (OSError, ValueError):
        count = None
    return offset, count


def _whole_disks(path: Path) -> set[str]:
    if (path / "partition").exists():
        path = path.parent
    slaves = path / "slaves"
    children = list(slaves.iterdir()) if slaves.is_dir() else []
    if children:
        return set().union(*(_whole_disks(child.resolve()) for child in children))
    return {path.name}


def disk_snapshot(cache: Path) -> tuple[int, int] | None:
    """Bytes read on the cache disk and all other physical disks."""
    try:
        device = cache.stat().st_dev
        entry = Path(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}")
        if not entry.exists():
            return None
        disks = _whole_disks(entry.resolve())
        if len(disks) != 1:
            return None
        disk = disks.pop()
        physical = {
            node.name
            for node in Path("/sys/block").iterdir()
            if not node.name.startswith(("loop", "ram", "zram"))
            and _whole_disks(node.resolve()) == {node.name}
        }
        stats = {}
        for line in Path("/proc/diskstats").read_text().splitlines():
            fields = line.split()
            if len(fields) >= 6 and fields[2] in physical:
                stats[fields[2]] = int(fields[5]) * 512
        if disk in physical and physical <= stats.keys():
            return stats[disk], sum(value for name, value in stats.items() if name != disk)
    except (OSError, ValueError):
        pass
    return None


def foreign_read_outcome(
    before: tuple[int, int] | None,
    after: tuple[int, int] | None,
    own: int | None,
) -> str:
    if before is None or after is None or type(own) is not int or own < 0:
        return "unknown"
    disk, other = (end - start for start, end in zip(before, after, strict=True))
    if min(disk, other) < 0:
        return "unknown"
    lower = max(0, disk - own)
    upper = max(0, disk - max(0, own - other))
    if lower >= FOREIGN_READ_BYTES:
        return "void"
    return "ok" if upper < FOREIGN_READ_BYTES else "unknown"


def gpu_sample() -> tuple[int, int] | None:
    """Sample memory and SM clock for a single visible GPU."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = visible.split(",")[0].strip() if visible is not None else None
    if device is not None and (not device or device.startswith("-")):
        return None
    # CUDA's ordinal order can differ from the management tool's order.
    if device is not None and not (
        device.startswith("GPU-")
        or (device.isdecimal() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID")
    ):
        return None
    command = ["nvidia-smi", "--query-gpu=memory.used,clocks.sm", "--format=csv,noheader,nounits"]
    if device is not None:
        command.extend(["--id", device])
    try:
        output = subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True, timeout=5)
        memory, clock = map(int, output.strip().split(","))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return (memory * 2**20, clock) if min(memory, clock) >= 0 else None


class GpuWatch:
    def __init__(self) -> None:
        self.samples: list[tuple[int, int]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self) -> None:
        while not self._stop.is_set():
            if (sample := gpu_sample()) is not None:
                self.samples.append(sample)
            self._stop.wait(0.5)

    def __enter__(self) -> GpuWatch:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def peak_bytes(self) -> int | None:
        return max((memory for memory, _ in self.samples), default=None)

    @property
    def clock(self) -> dict:
        maximum = max((clock for _, clock in self.samples), default=None)
        return {
            "outcome": "ok" if maximum is not None else "unknown",
            "sm_clock_mhz": {"max": maximum},
        }


class ArmWatch:
    def __init__(self, cache: Path, *, cuda: bool) -> None:
        self.cache = cache
        self.cuda = cuda
        self.power = SuspendWatch(power=ac_online)
        self.gpu = GpuWatch()

    def __enter__(self) -> ArmWatch:
        self.disk_before = disk_snapshot(self.cache)
        self.sleep_before = sleep_snapshot()
        self.power.start()
        if self.cuda:
            self.gpu.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        if self.cuda:
            self.gpu.__exit__(*exc)
        self.power_report = self.power.stop()
        self.sleep_after = sleep_snapshot()
        self.disk_after = disk_snapshot(self.cache)

    def report(self, own_reads: int | None) -> dict:
        (offset, count), (last_offset, last_count) = self.sleep_before, self.sleep_after
        tested_sleep = []
        if offset is not None and last_offset is not None:
            tested_sleep.append(abs(last_offset - offset) > 0.1)
        if count is not None and last_count is not None:
            tested_sleep.append(last_count != count)
        power_outcome = "ok"
        if self.power_report["battery_samples"]:
            power_outcome = "void"
        elif self.power_report["unknown_power_samples"]:
            power_outcome = "unknown"
        outcomes = {
            "suspend": ("void" if any(tested_sleep) else "ok" if tested_sleep else "unknown"),
            "power": power_outcome,
            "foreign_reads": foreign_read_outcome(self.disk_before, self.disk_after, own_reads),
        }
        return {
            "checks": {name: {"outcome": outcome} for name, outcome in outcomes.items()},
            "outcome": next(
                (status for status in ("void", "unknown") if status in outcomes.values()), "ok"
            ),
            "gpu_clock": self.gpu.clock,
            "peak_nvml": self.gpu.peak_bytes,
            "power_samples": self.power_report,
            "disk_bytes_before": self.disk_before,
            "disk_bytes_after": self.disk_after,
            "own_read_bytes": own_reads,
        }
