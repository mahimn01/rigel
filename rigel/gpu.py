"""Who is using the GPU, and waiting for one's turn.

Why      Two big jobs at once on one GPU both crawl, may push each other out of memory, and spoil every timing. macOS may
         even stop the work of either one with the error "Impacting Interactivity", because the screen has to wait too long.
How      macOS counts the GPU time of each program, whether it knows rigel or not; `ioreg` shows it without a password.
         A virtual Mac does not count it. There only other `rigel run` jobs are noticed, and rigel says so.
         turn() starts when (1) no earlier `rigel run` is waiting or running, (2) all other programs together have used
         less than 10% of the GPU for a while, and (3) there is enough memory (see memory.py).
         The parts of macOS that draw the screen are left out. Next to a big job the count makes them look far too large:
         on 23 December 2026 the animated wallpaper read 40%, but freezing it made the job next to it only 2-5% faster.
         Everything else that comes with macOS counts, such as Safari and the programs that play and pack videos.
Changes  One small file per waiting or running job in ~/.cache/rigel/queue, removed at its end. It names the processes that
         hold the place: `rigel run` itself and the command it has started. When both have ended, in whatever way, the file
         is a leftover; if only `rigel run` was killed, the next job waits for the command. Whoever looks at the queue or
         changes it locks it for that moment (file "door"), so two jobs can never both find that it is their turn.
         Leave the folder alone while a job is running. What a job leaves in the background no longer holds its place, but
         as long as it uses the GPU, (2) keeps the next one waiting.
         `rigel hold` enters a script that was started without `rigel run`. Jobs from elsewhere then wait until it ends; the
         `rigel run` jobs that it starts itself, or that another such script starts, still run one after the other.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path

from . import memory

QUEUE = Path.home() / ".cache/rigel/queue"
IDLE = 0.10  # share of the GPU that others may use while it still counts as free: the screen needs a little
PATIENCE = 10.0  # seconds that a stopped job has to end by itself
EVERY = 5.0  # seconds between two looks at what is in the way
UNSEEN = "this Mac does not show which programs use its GPU"
TURN = "RIGEL_TURN"  # environment variable that tells everything a job starts which turn it is a part of
SCREEN = re.compile(r"/System/.*/(WindowServer|Wallpaper\w*)")  # the parts of macOS that draw the screen


def _screen() -> set[int]:
    """The processes that draw the screen."""
    lines = subprocess.run(["/bin/ps", "-axo", "pid=,comm="], capture_output=True, text=True, check=True).stdout.splitlines()
    return {int(pid) for pid, path in (line.split(None, 1) for line in lines) if SCREEN.fullmatch(path)}


def _clients() -> list[str]:
    """What macOS writes down about each program on the GPU, the window server included. Nothing on a virtual Mac."""
    return subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "AGXDeviceUserClient", "-w0"], capture_output=True, text=True, check=True).stdout.splitlines()


def clocks() -> dict[int, float]:
    """Seconds of GPU time that each running program has used since it started, without those that draw the screen."""
    screen = _screen()
    out: dict[int, float] = {}
    used = 0.0
    for line in _clients():
        if '"AppUsage"' in line:
            used = sum(map(int, re.findall(r'"accumulatedGPUTime"=(\d+)', line))) / 1e9
        elif creator := re.search(r'"IOUserClientCreator" = "pid (\d+),', line):
            if int(creator[1]) not in screen:
                out[int(creator[1])] = out.get(int(creator[1]), 0.0) + used
            used = 0.0
    return out


def family(*pids: int) -> set[int]:
    """Those of these processes that are still there, and everything they have started."""
    lines = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,stat="], capture_output=True, text=True, check=True).stdout.splitlines()
    parents = {int(pid): int(parent) for pid, parent, state in map(str.split, lines) if state[0] != "Z"}  # Z: ended already
    out, grown = parents.keys() & set(pids), True
    while grown:
        more = {p for p, parent in parents.items() if parent in out} - out
        out, grown = out | more, bool(more)
    return out


def end(pid: int) -> None:
    """Ends a process and everything it has started, and returns when they are gone. Kills those that do not listen."""
    left = family(pid)
    for message, patience in ((signal.SIGTERM, PATIENCE), (signal.SIGKILL, 5.0)):
        for p in left:
            with suppress(ProcessLookupError):
                os.kill(p, message)
        until = time.monotonic() + patience
        while (left := family(*left)) and time.monotonic() < until:
            time.sleep(0.1)


def shares(seconds: float = 1.0, but: set[int] = frozenset()) -> dict[int, float]:
    """The share of the GPU each program uses, measured over the next `seconds`. Leaves out those that use nothing."""
    before, start = clocks(), time.perf_counter()
    time.sleep(seconds)
    after, took = clocks(), time.perf_counter() - start
    return {pid: (t - before.get(pid, 0.0)) / took for pid, t in after.items() if pid not in but and t > before.get(pid, 0.0)}


def name(pid: int) -> str:
    """What a process is, short enough for one line."""
    words = subprocess.run(["/bin/ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
    if not words:
        return "(gone)"
    if "python" in Path(words[0]).name.lower():  # the script says more than the interpreter
        words = [w for w in words[1:] if w not in ("-u", "-B", "-I", "-m")] or words
    return " ".join([Path(words[0]).name, *words[1:]])[:100]


# ---------- The queue ----------


@contextmanager
def _door() -> Iterator[None]:
    """Lets one process at a time to the queue. There it is not interrupted: Ctrl-C and SIGTERM count when it has left. (In
    a program with several threads they may still come in between: then a job can stay in the queue until that program ends.)
    macOS opens the door again when the process is gone, however it ended."""
    QUEUE.mkdir(parents=True, exist_ok=True)
    before = signal.pthread_sigmask(signal.SIG_BLOCK, ())  # only looks
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        with (QUEUE / "door").open("w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield
    finally:  # the door is open again, so what is called now may look at the queue, too
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def _jobs() -> list[dict]:
    """The jobs in the queue, oldest first, each with its file and the processes that still hold its place ("alive").
    Removes those that nobody holds any more. To be called behind the door, like the next four."""
    out = []
    for file in sorted(QUEUE.glob("*.json")):
        job = json.loads(file.read_text())
        if alive := [pid for pid, born, *_ in job["held"] if memory.born(pid) == born]:
            out.append(job | {"file": file, "alive": alive})
        else:
            file.unlink()
    return out


def _before(mine: Path) -> list[dict]:
    """The jobs that this one has to wait for: those that are running, and those that came earlier. If a held script has started
    it, only for other jobs that are running: the script does not end before this one, and the rest wait for the script."""
    jobs = [job for job in _jobs() if job["file"] != mine]
    scripts = [pid for job in jobs if job.get("script") for pid in job["alive"]]
    if scripts and os.getpid() in family(*scripts):
        return [job for job in jobs if job["running"] and not job.get("script")]
    return [job for job in jobs if job["running"] or job["file"] < mine]


def _write(file: Path, job: dict) -> None:
    """Puts a job into the queue or replaces it there, all at once: if this process is killed, the old version stays."""
    part = QUEUE / "part"
    part.write_text(json.dumps(job))
    part.replace(file)


def _me() -> list[int]:
    """This process, as it is written into the queue. The third number tells apart the places that it holds."""
    return [os.getpid(), memory.born(os.getpid()), time.time_ns()]


def _hold(file: Path, me: list[int]) -> None:
    """Lets this process hold a job's place, too. An error if the job is not in the queue any more."""
    job = json.loads(file.read_text())
    _write(file, job | {"held": [*job["held"], me]})


def queue() -> list[dict]:
    """The jobs that are running or waiting, oldest first. "alive": the processes that hold a job's place."""
    with _door():
        return _jobs()


def hold(file: Path) -> None:
    """For the command of a job, before it begins. If the job is not in the queue any more, `rigel run` was killed a moment
    ago, and the next job may have started: then this is an error, and the command must not begin."""
    with _door():
        _hold(file, _me())


def let_go(file: Path, me: list[int]) -> None:
    """The opposite. The job is over when nobody holds its place any more."""
    with _door(), suppress(FileNotFoundError, ValueError):  # it has no place there: never got one, or has let go of it already
        job = json.loads(file.read_text())
        job["held"].remove(me)
        _write(file, job)
        _jobs()


def reserve(pid: int) -> str:
    """`rigel hold`: enters a process that is running already and was started without `rigel run`, such as a script with a row
    of GPU jobs. Until it ends nobody gets a turn, not even in the pauses between its jobs. It does not notice any of this."""
    if not (born := memory.born(pid)):
        raise SystemExit(f"process {pid} is not running")
    what = name(pid)
    with _door():
        if any(job["running"] and pid in job["alive"] for job in _jobs()):
            return f"process {pid} holds the GPU already: {what}"
        _write(QUEUE / f"{time.time_ns()}-{pid}.json", {"command": what, "since": time.time(), "running": True, "script": True, "held": [[pid, born]]})
    return f"later jobs now wait until process {pid} has ended: {what}"


def obstacles(need: float, mine: Path, share: bool) -> list[str]:
    """What stands in the way of starting now, in words. need: GB of memory. share: the GPU need not be free."""
    out = []
    with _door():
        earlier = _before(mine)
    if earlier:
        out.append(f"{len(earlier)} earlier job(s), first: {earlier[0]['command'][:80]}")
    if need and (room := memory.room() / 2**30) < need:
        out.append(f"memory: {need:g} GB needed, room for {max(room, 0):.1f} GB")
    if not share:
        busy = shares(1.0, family(os.getpid()))
        if sum(busy.values()) > IDLE:
            top = max(busy, key=busy.get)
            out.append(f"the GPU: {name(top)} (process {top}) uses {busy[top]:.0%} of it")
    return out


@contextmanager
def turn(command: str, *, need: float = 0.0, quiet: float = 20.0, share: bool = False) -> Iterator[Callable[[], None]]:
    """Waits until nothing has been in the way for `quiet` seconds, and holds the place in the queue until the end. If
    another process does the work, let it call the function that this returns before it begins: then the place is held until
    that one has ended, whatever happens to this one. A part of a job that has its turn already does not wait; it holds the
    job's place, too, as long as it runs."""
    me, before, part = _me(), os.environ.get(TURN), False
    mine, job = QUEUE / f"{me[2]}-{me[0]}.json", {"command": command, "since": time.time(), "running": False, "held": [me]}
    try:
        with _door():
            for other in _jobs():
                if other["running"] and not other.get("script") and (str(other["file"]) == before or os.getpid() in family(*other["alive"])):
                    mine, part = other["file"], True
            if part:
                _hold(mine, me)
            else:
                _write(mine, job)
        if not part:
            _wait(mine, job, need, quiet, share)
        os.environ[TURN] = str(mine)
        yield partial(hold, mine)
    finally:
        try:
            let_go(mine, me)
        except BaseException:  # Ctrl-C may have come just before the queue was locked. If it came later, this changes nothing
            let_go(mine, me)
            raise
        finally:
            os.environ.pop(TURN, None)
            if before:
                os.environ[TURN] = before


def _wait(mine: Path, job: dict, need: float, quiet: float, share: bool) -> None:
    """Returns when it is this job's turn, and says so in the queue."""
    free_since, told = None, None
    while True:
        found = obstacles(need, mine, share)
        free_since = None if found else free_since or time.monotonic()
        if free_since and time.monotonic() - free_since >= (0 if share else quiet):
            with _door():
                if not _before(mine):  # once more, because now nobody can come in between
                    _write(mine, job | {"since": time.time(), "running": True})
                    return
        kinds = [text.split(":")[0] for text in found]
        if found and kinds != told:
            print(f"{time.strftime('%H:%M:%S')} waiting for " + "; ".join(found), file=sys.stderr, flush=True)
        told = kinds
        time.sleep(EVERY if found else EVERY / 5)


class Others:
    """Measures in the background how much of the GPU other programs use, so that a timing can be judged."""

    def __init__(self, every: float = 5.0) -> None:
        self.every, self.over = every, threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.first, self.start, self.used = clocks(), time.perf_counter(), {}
        self.thread.start()

    def _watch(self) -> None:
        while not self.over.wait(self.every):
            self._look()

    def _look(self) -> None:
        mine = family(os.getpid())
        for pid, t in clocks().items():
            if pid not in mine:
                self.used[pid] = t - self.first.get(pid, 0.0)

    def stop(self) -> float:
        """The share of the GPU that others have used since the start."""
        self.over.set()
        self.thread.join()
        self._look()
        return sum(self.used.values()) / (time.perf_counter() - self.start)


def run(command: Sequence[str], *, need: float, quiet: float, share: bool) -> int:
    """`rigel run`: waits for its turn, runs the command and says whether it had the GPU for itself."""
    with turn(" ".join(command), need=need, quiet=quiet, share=share) as hold:
        print(f"{time.strftime('%H:%M:%S')} starting: {' '.join(command)}", file=sys.stderr, flush=True)
        start, job, stopped = time.perf_counter(), None, 0

        def stop(number: int, _: object) -> None:
            nonlocal stopped
            first, stopped = not stopped, stopped or number
            if job and first:
                raise SystemExit(128 + number)

        for number in (signal.SIGINT, signal.SIGTERM):  # SIGINT: Ctrl-C
            if signal.getsignal(number) != signal.SIG_IGN:  # shells let background jobs ignore it
                signal.signal(number, stop)
        try:
            job = subprocess.Popen(command, preexec_fn=hold)  # safe only while this process has no other thread
            others = Others()
            if stopped:  # while the job was being started
                raise SystemExit(128 + stopped)
            code = job.wait()
        except BaseException:  # stopped: the next one's turn comes when nothing of this job is left
            if job:
                end(job.pid)
            raise
        took, share_of_others = time.perf_counter() - start, others.stop()
        note = "it had the GPU for itself" if share_of_others < 0.03 else f"other programs used {share_of_others:.0%} of the GPU, so its timings are not clean"
        print(f"{time.strftime('%H:%M:%S')} ended with code {code} after {took:.0f} s; {note if _clients() else UNSEEN}", file=sys.stderr, flush=True)
    return code


def status() -> str:
    """`rigel status` in words."""
    busy, held = shares(1.0, family(os.getpid())), memory.programs()
    lines = [f"GPU: others use {sum(busy.values()):.0%}" if _clients() else f"GPU: {UNSEEN}"]
    for pid in sorted((p for p in busy if busy[p] >= 0.01), key=busy.get, reverse=True):
        now, most = (n / 2**30 for n in held.get(pid, (0, 0)))
        lines.append(f"  {busy[pid]:4.0%}  process {pid}, holds {now:.1f} GB (at most {most:.1f}): {name(pid)}")
    lines.append(f"Memory: room for a job of {max(memory.room(), 0) / 2**30:.1f} GB beside the programs that are running")
    for job in queue():
        lines.append(f"{'Running' if job['running'] else 'Waiting'} since {time.strftime('%H:%M', time.localtime(job['since']))}: {job['command'][:110]} (process {job['alive'][0]})")
    return "\n".join(lines)
