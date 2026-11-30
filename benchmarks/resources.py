"""Resource admission checks and subprocess memory limits."""

import ctypes
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from src.particle import Particle

MIB = 1_048_576
PROCESS_ALLOWANCE = 128 * MIB
SYSTEM_RESERVE = 2_048 * MIB
DATASET_BYTES_PER_PARTICLE = 1024
RESULT_BYTES_PER_PAIR = 192
GROUPING_BYTES_PER_PARTICLE = 256


class ResourceLimitError(RuntimeError):
    """An experiment cannot run within the configured resource limits."""


def system_memory() -> tuple[int | None, int | None]:
    """Return available and total physical memory in bytes, when known."""
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_uint32),
                ("load", ctypes.c_uint32),
                *[(name, ctypes.c_uint64) for name in (
                    "total", "available", "page_total", "page_available",
                    "virtual_total", "virtual_available", "extended",
                )],
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available, status.total
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="ascii") as stream:
                values = {
                    key: int(value.split()[0]) * 1024
                    for line in stream
                    for key, value in [line.split(":", 1)]
                    if key in {"MemAvailable", "MemTotal"}
                }
            return values.get("MemAvailable"), values.get("MemTotal")
        except (OSError, ValueError):
            pass
    return None, None


@dataclass(frozen=True)
class MemoryAdmission:
    """The available-memory snapshot and resulting requested OS cap."""

    available_memory_bytes: int | None
    target_process_memory_bytes: int


def memory_admission(requested_mib: int) -> MemoryAdmission:
    """Sample available memory once, immediately before launching a worker."""
    requested = requested_mib * MIB
    available, _ = system_memory()
    target = requested if available is None else min(
        requested, max(0, available - SYSTEM_RESERVE)
    )
    return MemoryAdmission(available, target)


def check_memory_budget(
    limit: int, count: int, particles: Sequence[Particle] | None = None, *,
    grouping: bool = False,
) -> None:
    """Screen dataset size and a conservative same-cell result estimate."""
    estimate = PROCESS_ALLOWANCE + count * DATASET_BYTES_PER_PARTICLE
    if grouping:
        estimate += count * GROUPING_BYTES_PER_PARTICLE
    if particles is not None:
        counts = Counter(p.cell_id for p in particles)
        eligible = sum(size * (size - 1) // 2 for size in counts.values())
        estimate += eligible * RESULT_BYTES_PER_PAIR
    if estimate > limit:
        raise ResourceLimitError(
            f"Estimated upper allocation allowance {estimate / MIB:,.0f} MiB "
            f"exceeds the effective process limit {limit / MIB:,.0f} MiB"
        )


def enforce_memory_limit(limit: int) -> int:
    """Install the OS cap and return the applied limit in bytes."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("process_time", ctypes.c_int64),
                ("job_time", ctypes.c_int64),
                ("flags", wintypes.DWORD),
                ("min_working_set", ctypes.c_size_t),
                ("max_working_set", ctypes.c_size_t),
                ("active_processes", wintypes.DWORD),
                ("affinity", ctypes.c_size_t),
                ("priority", wintypes.DWORD),
                ("scheduling", wintypes.DWORD),
            ]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("basic", BasicLimits),
                ("io", ctypes.c_uint64 * 6),
                ("process_memory", ctypes.c_size_t),
                ("job_memory", ctypes.c_size_t),
                ("peak_process_memory", ctypes.c_size_t),
                ("peak_job_memory", ctypes.c_size_t),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        kernel.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE, wintypes.HANDLE,
        ]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise ResourceLimitError("Unable to create a Windows memory-limit job")
        try:
            limits = ExtendedLimits()
            limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
            limits.process_memory = limit
            if not (
                kernel.SetInformationJobObject(
                    job, 9, ctypes.byref(limits), ctypes.sizeof(limits)
                )
                and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())
            ):
                code = ctypes.get_last_error()
                raise ResourceLimitError(f"Unable to apply Windows memory cap ({code})")
        finally:
            kernel.CloseHandle(job)
    elif os.name == "posix":
        import resource

        try:
            _, inherited = resource.getrlimit(resource.RLIMIT_AS)
            if inherited != resource.RLIM_INFINITY:
                limit = min(limit, inherited)
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (AttributeError, OSError, ValueError) as error:
            raise ResourceLimitError("Unable to apply an address-space cap") from error
    else:
        raise ResourceLimitError("Process memory containment is unavailable")
    return limit
