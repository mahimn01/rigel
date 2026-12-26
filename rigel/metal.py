"""The GPU from Python: shared buffers, kernels and tapes.

What it does
  Buffer   memory that the CPU and the GPU share; `buf.np` is a NumPy array on the same bytes, nothing is copied.
  kernel() a compiled GPU function with its compile-time settings, kept for reuse.
  Tape     a recorded list of GPU steps that can be replayed with one call.

Example
  a = metal.array(np.arange(8, dtype=np.float32))
  tape = metal.Tape()
  tape.step(metal.kernel("scale", source=MY_KERNEL), [a], constants=(2.0,), threads=8, group=8)
  metal.submit(tape).wait()
  print(a.np)

It changes nothing on disk (apart from building the native core on first use).
"""

from __future__ import annotations

import ctypes as C
import os
import re
import struct
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import memory
from .build import build

KERNELS = Path(__file__).resolve().parent / "kernels"
PAGE = 16384
_SETTING = re.compile(r"constant\s+(int|bool|float)\s+(\w+)\s*\[\[\s*function_constant\((\d+)\)\s*\]\]")
_open_lock, _room_lock = threading.Lock(), threading.Lock()
_core: C.CDLL | None = None
_approved = 0  # bytes this program may hold without another look at the others


class GPUError(RuntimeError):
    pass


class Stopped(GPUError):
    """macOS has thrown good work away: the screen had to wait too long, which happens above all when several programs use
    the GPU at once, or another program has brought the GPU down. Sent again, the same work can succeed."""

    SIGNS = "ImpactingInteractivity", "InnocentVictim", "SubmissionsIgnored", "ErrorTimeout"  # in macOS's words, without spaces


def core() -> C.CDLL:
    """The native library, built and opened on first use."""
    global _core
    with _open_lock:
        if _core is None:
            lib = C.CDLL(str(build()))
            i32, i64, u64, ptr = C.c_int32, C.c_int64, C.c_uint64, C.c_void_p
            for name, result, arguments in (
                ("rg_open", C.c_int, []), ("rg_error", C.c_char_p, []), ("rg_device", C.c_char_p, []),
                ("rg_working_set", u64, []), ("rg_allocated", u64, []), ("rg_library", i64, [C.c_char_p]),
                ("rg_pipeline", i64, [i32, C.c_char_p, i32, ptr, ptr, ptr]), ("rg_pipeline_max_threads", i32, [i32]),
                ("rg_buffer", i64, [u64]), ("rg_wrap", i64, [ptr, u64]), ("rg_pointer", ptr, [i32]), ("rg_release", None, [i32]),
                ("rg_tape", i32, []), ("rg_tape_release", None, [i32]), ("rg_tape_size", i32, [i32]),
                ("rg_step", i32, [i32, i32, i32, ptr, ptr, C.c_char_p, i32, ptr, ptr, i32, u64, i32, C.c_uint32]),
                ("rg_submit", i64, [ptr, i32, i32, i32, ptr]), ("rg_wait", C.c_double, [i64]), ("rg_forget", None, [i64]), ("rg_drain", None, []),
            ):
                f = getattr(lib, name)
                f.restype, f.argtypes = result, arguments
            if lib.rg_open():
                raise GPUError("no Metal GPU found")
            _core = lib
    return _core


def _checked(value: float) -> float:
    if value < 0:
        why = core().rg_error().decode()[:1500]  # the compiler repeats itself; the start says it all
        raise (Stopped if any(sign in why.replace(" ", "") for sign in Stopped.SIGNS) else GPUError)(why)
    return value


# ---------- Memory ----------


class Buffer:
    """Shared memory, or a view into it. `np` reads and writes the same bytes the GPU sees."""

    def __init__(self, owner: "_Memory", offset: int, shape: tuple[int, ...], dtype: np.dtype) -> None:
        self.owner, self.offset, self.shape, self.dtype = owner, offset, shape, np.dtype(dtype)

    @property
    def id(self) -> int:
        return self.owner.id

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize

    @property
    def np(self) -> np.ndarray:
        raw = (C.c_char * self.nbytes).from_address(self.owner.pointer + self.offset)
        out = np.frombuffer(raw, dtype=self.dtype).reshape(self.shape)
        raw._owner = self.owner  # the array keeps the memory alive
        return out

    def __getitem__(self, i: int | slice) -> "Buffer":
        """A part along the first dimension, sharing the memory."""
        step = self.nbytes // self.shape[0]
        if isinstance(i, slice):
            start, stop, stride = i.indices(self.shape[0])
            if stride != 1:
                raise IndexError("only whole ranges can be shared")
            return Buffer(self.owner, self.offset + start * step, (stop - start, *self.shape[1:]), self.dtype)
        i = range(self.shape[0])[i]
        return Buffer(self.owner, self.offset + i * step, self.shape[1:], self.dtype)

    def view(self, shape: tuple[int, ...], dtype: np.dtype | type | None = None) -> "Buffer":
        out = Buffer(self.owner, self.offset, tuple(shape), dtype or self.dtype)
        if out.nbytes > self.nbytes:
            raise ValueError(f"{shape} does not fit into {self.shape}")
        return out


class _Memory:
    """Owns one GPU allocation and gives it back when the last user is gone."""

    def __init__(self, ident: int, keep: object = None) -> None:
        self.id, self.keep = ident, keep
        self.pointer = core().rg_pointer(ident)

    def __del__(self) -> None:
        if _core is not None:
            _core.rg_release(self.id)


def _check_room(size: int) -> None:
    """Refuses to take memory away from other programs, such as a running GPU job. Looks again whenever this program has
    grown by 64 MB; the first half GB is always allowed."""
    global _approved
    now = allocated()
    _approved = min(_approved, now)  # what was given back must be asked for again
    if now + size <= max(2**29, _approved + 2**26):
        return
    if used() + size > (room := memory.room()):
        raise MemoryError(f"{size / 2**30:.2f} GB more do not fit: {used() / 2**30:.1f} GB are in use here, and beside the other programs there is room for "
                          f"{room / 2**30:.1f} GB. Use a smaller model or fewer or shorter texts, or wait until other jobs are done")
    _approved = now + size


def empty(shape: Sequence[int] | int, dtype: np.dtype | type | str = np.float32) -> Buffer:
    """New shared memory. macOS hands it out zeroed."""
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(int(s) for s in shape)
    size = max(16, int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize)
    with _room_lock:  # two threads must not both be promised the same room
        _check_room(size)
        ident = _checked(core().rg_buffer(size))
    return Buffer(_Memory(ident), 0, shape, dtype)


def array(values: np.ndarray | Sequence, dtype: np.dtype | type | str | None = None) -> Buffer:
    """New shared memory with a copy of `values`."""
    values = np.asarray(values, dtype)
    out = empty(values.shape, values.dtype)
    out.np[...] = values
    return out


def wrap(values: np.ndarray) -> Buffer:
    """Shares an existing array with the GPU without copying it. Its memory must start on a 16 KB page."""
    if values.ctypes.data % PAGE:
        raise ValueError("the memory does not start on a page")
    size = -(-values.nbytes // PAGE) * PAGE
    with _room_lock:
        _check_room(size)
        ident = _checked(core().rg_wrap(values.ctypes.data, size))
    return Buffer(_Memory(ident, values), 0, values.shape, values.dtype)


def allocated() -> int:
    return core().rg_allocated()


def used() -> int:
    """Bytes this program holds, with those of other libraries in it, such as PyTorch."""
    return max(allocated(), memory.held(os.getpid())[0])


# ---------- Kernels ----------


@dataclass(frozen=True)
class Kernel:
    name: str
    id: int
    max_threads: int


@lru_cache(maxsize=None)
def _library(source: str | None) -> tuple[int, dict[str, tuple[str, int]]]:
    """Compiles kernel source once. Without a source it takes rigel's own kernels, all files together."""
    text = source if source is not None else "\n".join(p.read_text() for p in sorted(KERNELS.glob("*.metal")))
    return _checked(core().rg_library(text.encode())), {name: (kind, int(i)) for kind, name, i in _SETTING.findall(text)}


@lru_cache(maxsize=None)
def _kernel(name: str, source: str | None, settings: tuple[tuple[str, float], ...]) -> Kernel:
    library, known = _library(source)
    index, kinds, values = [], [], []
    for key, value in settings:
        kind, i = known[key]
        index.append(i)
        kinds.append({"int": 0, "bool": 1, "float": 2}[kind])
        values.append(struct.unpack("I", struct.pack("f", value) if kind == "float" else struct.pack("i", int(value)))[0])
    n = len(index)
    ident = _checked(core().rg_pipeline(library, name.encode(), n, (C.c_int32 * n)(*index), (C.c_int32 * n)(*kinds), (C.c_uint32 * n)(*values)))
    return Kernel(name, ident, core().rg_pipeline_max_threads(ident))


def kernel(name: str, source: str | None = None, **settings: float) -> Kernel:
    """A GPU function. Settings are the kernel's function constants, given by name."""
    return _kernel(name, source, tuple(sorted(settings.items())))


# ---------- Tapes ----------


def _three(n: int | Sequence[int]) -> tuple[int, int, int]:
    n = (n,) if isinstance(n, (int, np.integer)) else tuple(n)
    return (*(int(x) for x in n), 1, 1)[:3]


class Tape:
    """A recorded list of GPU steps."""

    id = -1  # none yet; only needed if Ctrl-C comes at this very moment

    def __init__(self) -> None:
        self.id = core().rg_tape()
        self.keep: list[Buffer] = []  # buffers the steps use, so they outlive the tape

    def __del__(self) -> None:
        if _core is not None:
            _core.rg_tape_release(self.id)

    def __len__(self) -> int:
        return core().rg_tape_size(self.id)

    def step(self, kernel: Kernel, buffers: Sequence[Buffer], constants: Sequence[float] | bytes = (), *, group: int | Sequence[int],
             groups: int | Sequence[int] | None = None, threads: int | Sequence[int] | None = None, scratch: int = 0, barrier: bool = True) -> None:
        """Adds one step. Give the number of threadgroups (`groups`) or of threads (`threads`, which must fill whole groups:
        surplus threads would write behind the end of the data).

        barrier=False lets the step run at the same time as the one before it; use it only if neither needs the
        other's results. scratch is the memory in bytes that the threads of one group share while the step runs.
        Constants are passed by copy: whole numbers as int, others as float."""
        group = _three(group)
        if group[0] * group[1] * group[2] > kernel.max_threads:
            raise GPUError(f"{kernel.name}: {group} threads per group, but at most {kernel.max_threads} fit")
        if groups is None:
            if any(t % g for t, g in zip(_three(threads), group)):
                raise GPUError(f"{kernel.name}: {_three(threads)} threads do not fill groups of {group}")
            groups = tuple(t // g for t, g in zip(_three(threads), group))
        if not isinstance(constants, bytes):
            constants = b"".join(struct.pack("f", c) if isinstance(c, float) else struct.pack("i", int(c)) for c in constants)
        n = len(buffers)
        _checked(core().rg_step(self.id, kernel.id, n, (C.c_int32 * n)(*(b.id for b in buffers)), (C.c_uint64 * n)(*(b.offset for b in buffers)),
                       constants, len(constants), (C.c_uint64 * 3)(*_three(groups)), (C.c_uint64 * 3)(*group), -1, 0, barrier, scratch))
        self.keep.extend(buffers)


class Ticket:
    """A submission the GPU is working on. It keeps the memory alive that the GPU needs for it."""

    ident = -1  # as with Tape

    def __init__(self, tapes: list[Tape], repeats: int, queue: int) -> None:
        self.ident, self.keep, self.seconds = C.c_int64(-1), tapes, None  # -1: not sent yet
        self.answers: Buffer | None = None  # what the work was asked for; see Model.read
        self.places: Buffer | None = None  # where the texts end afterwards, and what could be guessed; see Model.write
        self.levels: Buffer | None = None
        n = len(tapes)
        _checked(core().rg_submit((C.c_int32 * n)(*(t.id for t in tapes)), n, repeats, queue, C.byref(self.ident)))

    def wait(self) -> float:
        """Blocks until the GPU is done. Returns the GPU's own time for it, in seconds."""
        if self.seconds is None:
            seconds, self.keep = core().rg_wait(self.ident), None  # nothing is in use any more, even if it has failed
            self.seconds = _checked(seconds)
        return self.seconds

    def __del__(self) -> None:
        if _core is not None:
            _core.rg_forget(self.ident)  # waits first, if nobody has: until then the GPU uses what `keep` holds


def submit(tapes: Tape | Sequence[Tape], repeats: int = 1, queue: int = 0) -> Ticket:
    """Sends tapes to the GPU, in order, as one piece of work, and returns at once. repeats runs the list again and again.
    Work in different queues may overlap; use another queue only for work that shares no data with what else is running."""
    return Ticket([tapes] if isinstance(tapes, Tape) else list(tapes), repeats, queue)


def drain() -> None:
    """Waits until the GPU has done all that this program has sent, whoever has the tickets."""
    core().rg_drain()
