"""Who is using the GPU, and waiting for one's turn.

Why      Two big jobs at once on one GPU both crawl, may push each other out of memory, and spoil every timing. macOS may
         even stop the work of either one with the error "Impacting Interactivity", because the screen has to wait too long.
How      macOS counts the GPU time of each program, whether it knows rigel or not; `ioreg` shows it without a password.
         A virtual Mac does not count it. There only other `rigel run` jobs are noticed, and rigel says so.
         turn() starts when (1) no other `rigel run` that it must not run beside is running or came earlier, (2) all other
         programs together have used less than 10% of the GPU for a while, and (3) there is enough memory (see memory.py).
         Jobs that need the GPU run one after the other. A job that does not need it (share) runs beside them and beside others
         of its kind: for it (2) does not count, but it needs free processor cores. With `alone` nothing else from the queue
         runs at the same time, for timings.
         The first job that could start but for memory or cores keeps later ones from taking them, so small jobs cannot hold up
         a big one for ever. The others in line do not, or many waiting jobs would leave a Mac idle that has room.
         No two jobs can wait for each other: one that has the GPU waits for nothing, and one that shares the Mac can, once it
         runs, only wait for the GPU, when it starts a job that needs it. That one waits for nothing but the GPU.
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
CORES = max((os.cpu_count() or 1) - 1, 1)  # for jobs that share the Mac; one is left for the job that has the GPU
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
    Removes those that nobody holds any more. To be called behind the door, like the next eight."""
    out = []
    for file in sorted(QUEUE.glob("*.json")):
        job = json.loads(file.read_text())
        if alive := [pid for pid, born, *_ in job["held"] if memory.born(pid) == born]:
            out.append(job | {"file": file, "alive": alive})
        else:
            file.unlink()
    return out


def _apart(a: dict, b: dict) -> bool:
    """Must these two jobs not run at the same time? A job of an older version of rigel counts as one that needs the GPU. While
    it waits, it even counts as one that must be alone, because it waits until nothing at all is running."""
    alone = any(job.get("alone") or "share" not in job and not job["running"] for job in (a, b))
    return alone or not (a.get("share") or b.get("share"))


def _others(mine: Path, job: dict) -> list[dict]:
    """The jobs that count for this one: those that are running, and those that came earlier. What another job or a held script
    has started must not wait for that, nor for anyone who does: so if another job has started this one, only those count that
    are running, without scripts. If a held script has, neither the scripts count nor the jobs from elsewhere that wait for them.
    "theirs": started by a held script. "part": its memory counts as that of the job that has started it, as long as that is there."""
    jobs = [other for other in _jobs() if other["file"] != mine]
    scripts, files = [other for other in jobs if other.get("script")], {str(other["file"]) for other in jobs}
    theirs = family(*(pid for other in scripts for pid in other["alive"])) if scripts else set()
    for other in jobs:
        other |= {"theirs": not theirs.isdisjoint(other["alive"]), "part": other.get("inside") in files}
    if job.get("inside") in files:
        return [other for other in jobs if other["running"] and not other.get("script")]
    count = [other for other in jobs if other["running"] or other["file"] < mine]
    if os.getpid() in theirs:
        stuck = scripts
        for other in count:
            if not (other["running"] or other["theirs"] or other["part"]) and any(_apart(other, first) for first in stuck):
                stuck = [*stuck, other]
        count = [other for other in count if other not in stuck]
    return count


def _before(mine: Path, job: dict) -> list[dict]:
    """The jobs that this one has to wait for."""
    return [other for other in _others(mine, job) if _apart(job, other)]


def _short(mine: Path, job: dict) -> list[str]:
    """What there is too little of for this job, in words: memory, or processor cores for a job that shares the Mac. What other
    jobs have asked for and do not use yet counts as taken. So does what the first of the earlier ones waits for that nothing but
    this keeps, and what those take that can start now. The rest of them keep nothing: each will be the first one day.
    A job that another one has started does not ask: the other one has asked for both of them."""
    if _written(job.get("inside", "")):
        return []
    others, out = _others(mine, job), []
    running = [other for other in others if other["running"]]
    ahead = []  # those that nothing but memory or cores can keep from starting
    for other in others:
        if not other["running"] and not any(_apart(other, first) for first in running + ahead if not (other["theirs"] and first.get("script"))):
            ahead.append(other)
    room = memory.left((family(*other["alive"]), other["need"] * 2**30) for other in running if other.get("need") and not other["part"]) / 2**30
    free = CORES - sum(other["cores"] for other in running if other.get("share"))
    waits = False
    for other in ahead:
        need, cores = 0 if other["part"] else other.get("need", 0), other["cores"] if other.get("share") else 0
        fits = need <= max(room, 0) and cores <= max(free, 0)
        if fits or not waits:
            room, free = room - need, free - cores
        waits |= not fits
    if job["need"] > max(room, 0):
        out.append(f"memory: {job['need']:g} GB needed, room for {max(room, 0):.1f} GB")
    if job["share"] and (running or ahead):  # if nothing else is there, waiting would not help
        if free < job["cores"]:
            out.append(f"processor cores: {job['cores']} needed, {max(free, 0)} of {CORES} not promised to other jobs")
        elif (load := os.getloadavg()[0]) > 2 * CORES:
            out.append(f"processor cores: {load:.0f} threads want one")
    return out


def _written(file: str) -> bool:
    """Is this job still in the queue?"""
    return Path(file).is_file()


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
        if any(job["running"] and not job.get("share") and pid in job["alive"] for job in _jobs()):
            return f"process {pid} holds the GPU already: {what}"
        _write(QUEUE / f"{time.time_ns()}-{pid}.json", {"command": what, "since": time.time(), "running": True, "script": True, "held": [[pid, born]]})
    return f"later jobs that need the GPU now wait until process {pid} has ended: {what}"


def obstacles(mine: Path, job: dict) -> list[str]:
    """What stands in the way of starting this job now, in words."""
    with _door():
        earlier, out = _before(mine, job), _short(mine, job)
    if earlier:
        out.insert(0, f"{len(earlier)} earlier job(s), first: {earlier[0]['command'][:80]}")
    if not job["share"]:
        busy = shares(1.0, family(os.getpid(), *job.get("around", ())))
        if sum(busy.values()) > IDLE:
            top = max(busy, key=busy.get)
            out.append(f"the GPU: {name(top)} (process {top}) uses {busy[top]:.0%} of it")
    return out


@contextmanager
def turn(command: str, *, need: float = 0.0, quiet: float = 20.0, share: bool = False, alone: bool = False, cores: int = 1) -> Iterator[Callable[[], None]]:
    """Waits until nothing has been in the way for `quiet` seconds, and holds the place in the queue until the end. If
    another process does the work, let it call the function that this returns before it begins: then the place is held until
    that one has ended, whatever happens to this one.
    need: GB of memory. share: the job does not need the GPU and may run beside others; it does not wait for `quiet` either.
    cores: how many it keeps busy then. alone: nothing else from the queue may run at the same time.
    A part of a job that has its turn already does not wait; it holds the job's place, too, as long as it runs. Only if a job
    that shares the Mac starts one that needs the GPU, that one waits for its own turn. The first one must have asked for
    enough memory for both."""
    if share and alone:
        raise ValueError("a job that shares the Mac cannot be alone on it")
    if not 0 <= need < float("inf"):
        raise ValueError(f"a job cannot need {need} GB")
    me, before, part = _me(), os.environ.get(TURN), False
    mine, job = QUEUE / f"{me[2]}-{me[0]}.json", {"command": command, "since": time.time(), "running": False, "held": [me], "need": need,
                                                  "share": share, "alone": alone, "cores": min(max(cores, 1), CORES)}
    try:
        with _door():
            around = [other for other in _jobs() if other["running"] and not other.get("script") and (str(other["file"]) == before or os.getpid() in family(*other["alive"]))]
            wide = [other for other in around if not other.get("share")]  # those whose turn includes the GPU
            if around and alone and not any(other.get("alone") for other in around):
                raise SystemExit("a job cannot be alone inside one that is not: start the outer one with --alone")
            if part := bool(wide or around and share):
                mine = (wide or around)[-1]["file"]
                _hold(mine, me)
            else:
                job |= {"inside": str(around[-1]["file"]), "around": [pid for other in around for pid in other["alive"]]} if around else {}
                _write(mine, job)
        if not part:
            _wait(mine, job, quiet)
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


def _wait(mine: Path, job: dict, quiet: float) -> None:
    """Returns when it is this job's turn, and says so in the queue."""
    free_since, told = None, None
    while True:
        found = obstacles(mine, job)
        free_since = None if found else free_since or time.monotonic()
        if free_since and time.monotonic() - free_since >= (0 if job["share"] else quiet):
            with _door():
                if not _before(mine, job) and not _short(mine, job):  # once more, because now nobody can come in between
                    _write(mine, job | {"since": time.time(), "running": True})
                    return
        kinds = [text.split(":")[0] for text in found]
        if found and kinds != told:
            print(f"{time.strftime('%H:%M:%S')} waiting for " + "; ".join(found), file=sys.stderr, flush=True)
        told = kinds
        time.sleep(EVERY if found else EVERY / 5)


class Others:
    """Measures in the background how much of the GPU other programs use, and notes which other jobs of the queue run, so that
    a timing can be judged. It can miss a job that is shorter than the time between two looks."""

    def __init__(self, every: float = EVERY) -> None:
        self.every, self.over = every, threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.first, self.start, self.used = clocks(), time.perf_counter(), {}
        self.jobs: set[Path] = set()
        self._look()
        self.thread.start()

    def _watch(self) -> None:
        while not self.over.wait(self.every):
            self._look()

    def _look(self) -> None:
        mine = family(os.getpid())
        for pid, t in clocks().items():
            if pid not in mine:
                self.used[pid] = t - self.first.get(pid, 0.0)
        self.jobs |= {job["file"] for job in queue() if job["running"] and not job.get("script") and not mine & set(job["alive"])}

    def stop(self) -> float:
        """The share of the GPU that others have used since the start."""
        self.over.set()
        self.thread.join()
        self._look()
        return sum(self.used.values()) / (time.perf_counter() - self.start)


def run(command: Sequence[str], *, need: float, quiet: float, share: bool, alone: bool = False, cores: int = 1) -> int:
    """`rigel run`: waits for its turn, runs the command and says whether it had the GPU for itself."""
    with turn(" ".join(command), need=need, quiet=quiet, share=share, alone=alone, cores=cores) as hold:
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
            others = Others(EVERY)
            if stopped:  # while the job was being started
                raise SystemExit(128 + stopped)
            code = job.wait()
        except BaseException:  # stopped: the next one's turn comes when nothing of this job is left
            if job:
                end(job.pid)
            raise
        took, share_of_others = time.perf_counter() - start, others.stop()
        notes = [f"ended with code {code} after {took:.0f} s"]
        if not share:
            clean = "it had the GPU for itself" if share_of_others < 0.03 else f"other programs used {share_of_others:.0%} of the GPU, so its timings are not clean"
            notes.append(clean if _clients() else UNSEEN)
        if others.jobs:
            notes.append(f"{len(others.jobs)} other job(s) of the queue ran beside it (for timings, use --alone)")
        print(f"{time.strftime('%H:%M:%S')} " + "; ".join(notes), file=sys.stderr, flush=True)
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
        kind = ", alone" if job.get("alone") else ", beside others" if job.get("share") else ""
        lines.append(f"{'Running' if job['running'] else 'Waiting'} since {time.strftime('%H:%M', time.localtime(job['since']))}{kind}: {job['command'][:110]} (process {job['alive'][0]})")
    return "\n".join(lines)
