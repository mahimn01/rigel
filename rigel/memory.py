"""How much memory this Mac has left for a model.

macOS calls memory "free" that a running GPU job still needs, because it could move that memory to the disk. When this
happens the job crawls or stops with an error. So room() counts what the running programs need, not what looks free:
  - a big program (one that once held more than 3 GB) counts with the most it has ever held, because it will want it back;
  - the many small ones count with 60% of what they hold, because most of it is idle and compresses well;
  - 2 GB are left for macOS and for programs of other users, which cannot be asked.
metal.py asks it before every large allocation. The environment variable RIGEL_MOST_GB sets a lower limit by hand.
Read-only.
"""

from __future__ import annotations

import ctypes as C
import os
import struct
import time
from collections.abc import Collection, Iterable
from functools import lru_cache

GB = 2**30
BIG, SMALL_SHARE, SYSTEM = 3 * GB, 0.6, 2 * GB
_NOW, _ENDED, _MOST = 9, 11, 30  # places of ri_phys_footprint, ri_proc_exit_abstime and ri_lifetime_max_phys_footprint in macOS's rusage_info_v4
_last: tuple[float, int] = (0.0, 0)


@lru_cache(maxsize=1)
def _library() -> C.CDLL:
    return C.CDLL("/usr/lib/libproc.dylib")


def held(pid: int) -> tuple[int, int] | None:
    """What a program holds now, and the most it ever held, in bytes. None if it has ended or belongs to someone else."""
    words = (C.c_uint64 * 64)()
    return (words[_NOW], words[_MOST]) if _library().proc_pid_rusage(pid, 4, words) == 0 and not words[_ENDED] else None


def born(pid: int) -> int:
    """When a process was started, in microseconds since 1970, or 0 if it has ended: this tells it from a later one with the
    same number. macOS says it about every process, also about those of other users."""
    facts, size = C.create_string_buffer(648), C.c_size_t(648)  # struct kinfo_proc, see <sys/sysctl.h> and <sys/proc.h>
    if _library().sysctl((C.c_int * 4)(1, 14, 1, pid), 4, facts, C.byref(size), None, C.c_size_t(0)):  # kern.proc.pid
        raise OSError(f"macOS does not say anything about process {pid}")
    seconds, micro = struct.unpack_from("qi", facts)
    return 0 if size.value == 0 or facts[36] == b"\5" else seconds * 10**6 + micro  # 5: a "zombie", only its result is still there


def programs() -> dict[int, tuple[int, int]]:
    """held() for all programs of this user except this one."""
    lib = _library()
    pids = (C.c_int * (lib.proc_listallpids(None, 0) + 64))()
    count = lib.proc_listallpids(pids, C.sizeof(pids))
    return {pid: h for pid in pids[:count] if pid != os.getpid() and (h := held(pid))}


def left(promises: Iterable[tuple[Collection[int], float]] = ()) -> int:
    """Bytes that this program may use in total without taking memory away from others. promises: (processes, bytes) that
    these processes together may still grow to; what they do not count with yet is taken off, too."""
    counts = {pid: most if most > BIG else SMALL_SHARE * now for pid, (now, most) in programs().items()}
    due = sum(max(0.0, size - sum(counts.get(pid, 0) for pid in pids)) for pids, size in promises)
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return int(min(total - SYSTEM - sum(counts.values()), float(os.environ.get("RIGEL_MOST_GB", "inf")) * GB) - due)


def room() -> int:
    """left(), looked up once a second at most."""
    global _last
    if time.monotonic() - _last[0] > 1:
        _last = time.monotonic(), left()
    return _last[1]
