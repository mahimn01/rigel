"""Checks the queue of `rigel run` with harmless commands and a queue folder of its own: jobs that need the GPU run one after
the other, those that do not run beside them, a killed job does not block the others, and stopping `rigel run` stops
everything it has started. Also what rigel says where it cannot run, or cannot see who uses the GPU. Uses no GPU time, and
does not look at who else does, or at how many cores this Mac has and how busy they are."""

import os
import random
import shlex
import signal
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import pytest

from rigel import gpu, memory
from rigel.build import build

RUN = "import signal, sys; from pathlib import Path; from rigel import gpu; signal.signal(signal.SIGINT, signal.default_int_handler); gpu.QUEUE, gpu.PATIENCE, gpu.EVERY, gpu.shares, gpu.os.getloadavg, gpu.CORES = Path(sys.argv[1]), 1, 0.3, lambda *_: {}, lambda: (0, 0, 0), 4; sys.exit(gpu.run(sys.argv[2:], need=0, quiet=0, share=False))"
SHARE, ALONE = RUN.replace("share=False", "share=True"), RUN.replace("share=False", "share=False, alone=True")
# The same, but the command waits for the file "go" before it takes its place in the queue, just before it begins
LATE = RUN.replace("sys.exit(", "import time; hold = gpu.hold; gpu.hold = lambda file: ((gpu.QUEUE / 'here').touch(), [time.sleep(0.02) for _ in iter((gpu.QUEUE / 'go').exists, True)], hold(file)); sys.exit(")


@pytest.fixture(autouse=True)
def free(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu, "shares", lambda *_: {})


@pytest.fixture
def ten(monkeypatch: pytest.MonkeyPatch) -> dict[int, tuple[int, int]]:
    """A Mac with 4 cores for jobs that share it and room for 10 GB, on which only the programs in this list use memory."""
    held: dict[int, tuple[int, int]] = {}
    monkeypatch.setattr(gpu, "CORES", 4)
    monkeypatch.setattr(gpu.os, "getloadavg", lambda: (0, 0, 0))
    monkeypatch.setattr(gpu.os, "sysconf", lambda name: {"SC_PHYS_PAGES": 12 * 2**20, "SC_PAGE_SIZE": 1024}[name])
    monkeypatch.delenv("RIGEL_MOST_GB", raising=False)
    monkeypatch.setattr(memory, "programs", lambda: held)
    return held


TEN = "gpu.memory.programs = lambda: {}; gpu.os.sysconf = lambda name: {'SC_PHYS_PAGES': 12 * 2**20, 'SC_PAGE_SIZE': 1024}[name]; gpu.os.environ.pop('RIGEL_MOST_GB', 0); gpu.QUEUE,"  # the same for a job


def start(queue: Path, command: str, how: str = RUN) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", how, str(queue), "sh", "-c", command], stderr=subprocess.DEVNULL, cwd=Path(__file__).parents[1])


def until(what: object, seconds: float = 15) -> None:
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.05)


def alive(pid: int) -> bool:
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[:1] not in ("", "Z")


def test_one_after_the_other(tmp_path: Path) -> None:
    log = tmp_path / "log"
    jobs = [start(tmp_path / "queue", f"echo start >> {log}; sleep 0.4; echo end >> {log}; exit {i}") for i in range(3)]
    assert [job.wait(60) for job in jobs] == [0, 1, 2]
    assert log.read_text().split() == ["start", "end"] * 3
    assert not list((tmp_path / "queue").glob("*.json"))


@pytest.mark.parametrize("last_moment", [False, True])
@pytest.mark.parametrize("number, running, waits", [(1, False, True), (1, True, True), (9 * 10**18, True, True), (9 * 10**18, False, False)])
def test_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, number: int, running: bool, waits: bool, last_moment: bool) -> None:
    """A job waits for those that came earlier, and for one that is running even if it seems to have come later, because
    the clock was set back. The same if that one comes at the last moment, when nothing seemed to be in the way."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    monkeypatch.setattr(gpu, "EVERY", 0.1)
    look, others = gpu.obstacles, []

    def come() -> None:
        others.append(subprocess.Popen(["sleep", "0.5"]))
        with gpu._door():
            gpu._write(tmp_path / f"{number}-1.json", {"command": "", "since": 0, "running": running, "held": [[others[0].pid, memory.born(others[0].pid)]]})

    def look_and_come(*how: object) -> list[str]:
        found = look(*how)
        if not others:
            come()
        return found

    if last_moment:
        monkeypatch.setattr(gpu, "obstacles", look_and_come)
    else:
        come()
    with gpu.turn("mine", quiet=0):
        assert (others[0].poll() is not None) == waits
    others[0].wait()


@pytest.mark.parametrize("command", ["sleep 60 & echo $! > {}; wait", "trap '' TERM; sleep 60 & echo $! > {}; wait", "(trap '' TERM; sleep 60 & echo $! > {}; wait) & wait"],
                         ids=["polite", "stubborn", "stubborn below"])
@pytest.mark.parametrize("message", [signal.SIGTERM, signal.SIGINT])
def test_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, message: int) -> None:
    """When `rigel run` is stopped and has ended, nothing of its job is left, even if parts of it do not listen."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    note = tmp_path / "pid"
    job = start(gpu.QUEUE, command.format(note))
    until(lambda: note.exists() and note.read_text().strip())
    assert [(j["alive"][0], len(j["alive"]), j["running"]) for j in gpu.queue()] == [(job.pid, 2, True)]
    job.send_signal(message)
    assert job.wait(15) == 128 + message
    assert not alive(int(note.read_text())) and gpu.queue() == []


def test_in_the_background(tmp_path: Path) -> None:
    """A shell lets the jobs it starts in the background ignore Ctrl-C. `rigel run` and its command then do so, too."""
    log = tmp_path / "log"
    job = start(tmp_path / "queue", f"echo start >> {log}; kill -INT $$; sleep 0.5; echo end >> {log}", RUN.replace("signal.default_int_handler", "signal.SIG_IGN"))
    until(log.exists)
    job.send_signal(signal.SIGINT)
    assert job.wait(15) == 0 and log.read_text().split() == ["start", "end"]


def test_killed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If only `rigel run` is killed, its command goes on: it keeps its place until it ends, whatever it leaves in the
    background, and what it starts still belongs to its turn."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, go, note = tmp_path / "log", tmp_path / "go", tmp_path / "pid"
    again = " ".join(f"'{word}'" for word in (sys.executable, "-c", RUN, gpu.QUEUE, "sh", "-c", f"echo inner >> {log}"))
    job = start(gpu.QUEUE, f"sleep 60 & echo $! > {note}; echo start >> {log}; until [ -e {go} ]; do sleep 0.1; done; {again}; env -i {again}; echo end >> {log}")
    until(log.exists)
    try:
        job.kill()  # without a chance to tidy up
        job.wait(15)
        after = start(gpu.QUEUE, f"echo next >> {log}")
        until(lambda: len(gpu.queue()) == 2)
        time.sleep(1.5)
        assert [j["running"] for j in gpu.queue()] == [True, False] and log.read_text().split() == ["start"]
        go.touch()
        assert after.wait(30) == 0 and log.read_text().split() == ["start", "inner", "inner", "end", "next"]
        assert alive(int(note.read_text())) and gpu.queue() == [] and not list(gpu.QUEUE.glob("*.json"))
    finally:
        os.kill(int(note.read_text()), signal.SIGKILL)


@pytest.mark.parametrize("looked", [True, False])
def test_killed_at_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, looked: bool) -> None:
    """The same just before the command begins. If the next job has seen the empty place and has started, the command must
    not begin any more. If nobody has looked, it can, and the next job waits for it."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, go = tmp_path / "log", tmp_path / "go"
    job = start(gpu.QUEUE, f"echo start >> {log}; until [ -e {go} ]; do sleep 0.05; done; echo end >> {log}", LATE)
    until((gpu.QUEUE / "here").exists)
    mine, = gpu.family(job.pid) - {job.pid}
    job.kill()
    job.wait(15)
    if looked:
        assert start(gpu.QUEUE, f"echo next >> {log}").wait(20) == 0
    (gpu.QUEUE / "go").touch()
    if looked:
        until(lambda: not alive(mine))
        assert log.read_text().split() == ["next"] and gpu.queue() == []
    else:
        until(log.exists)
        after = start(gpu.QUEUE, f"echo next >> {log}")
        until(lambda: len(gpu.queue()) == 2)
        time.sleep(0.5)
        go.touch()
        assert after.wait(20) == 0 and log.read_text().split() == ["start", "end", "next"]


def test_many(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Many jobs come at any time and lose `rigel run` at any time. There are never two at once, and the queue ends empty."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    rng, log, alone = random.Random(1), tmp_path / "log", tmp_path / "alone"
    command = f"mkdir {alone} 2>/dev/null || echo clash >> {log}; echo job >> {log}; sleep 0.0$(($$ % 9)); rmdir {alone}"
    jobs, killed, started = [], 0, time.monotonic()
    while len(jobs) < 40 or any(job.poll() is None for job in jobs) or gpu.queue():
        assert time.monotonic() - started < 100, gpu.queue()
        if len(jobs) < 40 and rng.random() < 0.7:
            jobs.append(start(gpu.QUEUE, command))
        if rng.random() < 0.3 and (left := [job for job in jobs if job.poll() is None]):
            rng.choice(left).kill()
            killed += 1
        time.sleep(rng.uniform(0, 0.1))
    ran = log.read_text().split()
    print(f"{ran.count('job')} of {len(jobs)} jobs have run, {killed} killed")
    assert "clash" not in ran and len(jobs) - killed <= ran.count("job") <= len(jobs) and killed > 10


# ---------- Jobs that share the Mac ----------


@pytest.mark.parametrize("first, second, together", [(RUN, SHARE, True), (SHARE, RUN, True), (SHARE, SHARE, True), (RUN, RUN, False), (ALONE, SHARE, False),
                                                     (SHARE, ALONE, False), (ALONE, RUN, False), (RUN, ALONE, False), (ALONE, ALONE, False)],
                         ids=["gpu share", "share gpu", "share share", "gpu gpu", "alone share", "share alone", "alone gpu", "gpu alone", "alone alone"])
def test_beside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str, together: bool) -> None:
    """Which kinds of jobs may run at the same time, and what the first one says about it at its end."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    here, go, came = tmp_path / "here", tmp_path / "go", tmp_path / "came"
    a = subprocess.Popen([sys.executable, "-c", first, str(gpu.QUEUE), "sh", "-c", f"touch {here}; until [ -e {go} ]; do sleep 0.05; done"], stderr=subprocess.PIPE, text=True, cwd=Path(__file__).parents[1])
    until(here.exists)
    b = start(gpu.QUEUE, f"touch {came}; sleep 1", second)
    until(lambda: came.exists() or len(gpu.queue()) == 2)
    if together:
        assert b.wait(15) == 0
    else:
        time.sleep(1)
        assert not came.exists()
    go.touch()
    said = a.communicate(timeout=15)[1]
    assert a.returncode == b.wait(15) == 0 and came.exists() and gpu.queue() == []
    assert ("1 other job(s) of the queue ran beside it" in said) == together


def test_a_later_one_does_not_overtake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job that wants to be alone gets its turn, however many others keep coming: those that come after it wait for it."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, go = tmp_path / "log", tmp_path / "go"
    first = start(gpu.QUEUE, f"echo first >> {log}; until [ -e {go} ]; do sleep 0.05; done", SHARE)
    until(log.exists)
    alone = start(gpu.QUEUE, f"echo alone >> {log}", ALONE)
    until(lambda: len(gpu.queue()) == 2)
    later = [start(gpu.QUEUE, f"echo later >> {log}", SHARE) for _ in range(3)]
    until(lambda: len(gpu.queue()) == 5)
    time.sleep(0.7)
    assert log.read_text().split() == ["first"]
    go.touch()
    assert [job.wait(20) for job in (first, alone, *later)] == [0] * 5 and log.read_text().split() == ["first", "alone"] + ["later"] * 3


@pytest.mark.parametrize("what", ["cores", "memory"])
def test_not_too_many(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    """Jobs that come at the same moment do not all count on the same free cores or the same free memory."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, count = tmp_path / "log", tmp_path / "count"
    count.mkdir()
    size = "cores=2" if what == "cores" else "need=4"
    how = SHARE.replace("gpu.QUEUE,", TEN, 1).replace("need=0", "need=0, cores=2" if what == "cores" else "need=4")
    jobs = [start(gpu.QUEUE, f"mkdir {count}/$$; ls {count} | wc -l >> {log}; sleep 0.5; rmdir {count}/$$", how) for _ in range(6)]
    assert size in how and [job.wait(60) for job in jobs] == [0] * 6
    seen = list(map(int, log.read_text().split()))
    assert len(seen) == 6 and max(seen) == 2


@pytest.mark.parametrize("kind", [{"share": True, "cores": 4}, {"share": True, "cores": 1, "need": 8}], ids=["cores", "memory"])
def test_taken_at_the_last_moment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ten: dict, kind: dict) -> None:
    """If another job takes the cores or the memory after this one has found them free, this one goes on waiting."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    monkeypatch.setattr(gpu, "EVERY", 0.1)
    look, others = gpu.obstacles, []

    def look_and_come(*how: object) -> list[str]:
        found = look(*how)
        if not others:
            assert found == []
            others.append(subprocess.Popen(["sleep", "0.5"]))
            gpu._write(tmp_path / "1-1.json", {"command": "", "since": 0, "running": True, "held": [[others[0].pid, memory.born(others[0].pid)]]} | kind)
        return found

    monkeypatch.setattr(gpu, "obstacles", look_and_come)
    with gpu.turn("mine", need=4, share=True):
        assert others[0].poll() is not None
    others[0].wait()


def test_room_for_an_earlier_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ten: dict) -> None:
    """What an earlier job waits for is kept for it. If another job is in its way anyway, it does not keep the memory from others.
    A job that needs the GPU takes no cores from those that do not. And one of an older version is not overtaken by any."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    me = [os.getpid(), memory.born(os.getpid())]

    def put(number: int, **job: object) -> Path:
        gpu._write(tmp_path / f"{number}-1.json", {"command": f"job {number}", "since": 0, "running": False, "held": [me], "need": 0, "share": False, "alone": False, "cores": 1} | job)
        return tmp_path / f"{number}-1.json"

    mine = {"need": 3, "share": True, "cores": 1}
    put(1, need=8)
    assert "room for 2.0 GB" in gpu.obstacles(put(5, **mine), mine)[0]
    put(0, running=True)  # job 1 has to wait for this one, whatever happens to the memory
    assert gpu.obstacles(put(5, **mine), mine) == []
    put(2, share=True, need=4, running=True)  # has started a moment ago and does not use its memory yet
    assert gpu.obstacles(put(5, **mine), mine) == []  # 10 - 4 = 6
    big = mine | {"need": 6.5}
    assert "room for 6.0 GB" in gpu.obstacles(put(5, **big), big)[0]
    ten[os.getpid()] = 5 * 2**30, 5 * 2**30  # now that job uses more than it has asked for
    assert "room for 5.0 GB" in gpu.obstacles(put(5, **big), big)[0]
    wide = mine | {"need": 0, "cores": 3}
    assert gpu.obstacles(put(5, **wide), wide) == []  # one core for job 2, none for job 0, which has the GPU
    gpu._write(tmp_path / "3-1.json", {"command": "old", "since": 0, "running": False, "held": [me]})
    assert "1 earlier job(s), first: old" in gpu.obstacles(put(5, **mine), mine)[0]


def test_a_busy_mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ten: dict) -> None:
    """While far more threads want a core than there are, no job begins beside another one, except one that needs the GPU. A job that
    is alone in the queue does not wait for that."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    monkeypatch.setattr(gpu.os, "getloadavg", lambda: (9, 0, 0))
    small, job = {"need": 0, "share": True, "cores": 1}, tmp_path / "5-1.json"
    assert gpu.obstacles(job, small) == []
    gpu._write(tmp_path / "1-1.json", small | {"command": "", "since": 0, "running": True, "held": [gpu._me()]})
    assert gpu.obstacles(job, small) == ["processor cores: 9 threads want one"]
    assert gpu.obstacles(job, small | {"share": False}) == []
    monkeypatch.setattr(gpu.os, "getloadavg", lambda: (8, 0, 0))
    assert gpu.obstacles(job, small) == []


def test_only_the_first_keeps_its_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ten: dict) -> None:
    """Three jobs wait for processor cores. Only what the first one needs is kept, so a later job for the GPU can run beside the one
    that has the cores. A job that can start at once counts, too, wherever it stands in line."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    me = [os.getpid(), memory.born(os.getpid())]

    def put(number: int, **job: object) -> Path:
        gpu._write(tmp_path / f"{number}-1.json", {"command": f"job {number}", "since": 0, "running": False, "held": [me], "need": 0, "share": True, "alone": False, "cores": 3} | job)
        return tmp_path / f"{number}-1.json"

    put(0, running=True)  # one core is left
    for number in 1, 2, 3:
        put(number, need=4)
    mine = {"need": 6, "share": False, "cores": 1}
    assert gpu.obstacles(put(9, **mine), mine) == []  # 10 - 4
    more = mine | {"need": 7}
    assert "room for 6.0 GB" in gpu.obstacles(put(9, **more), more)[0]
    small = {"need": 0, "share": True, "cores": 1}
    assert "1 needed, 0 of 4" in gpu.obstacles(put(9, **small), small)[0]  # or the first one would never get its three
    put(4, need=5, share=False)
    beside = {"need": 0, "share": False, "cores": 1}
    assert "1 earlier job(s), first: job 4" in gpu.obstacles(put(9, **beside), beside)[0]
    (tmp_path / "1-1.json").unlink()
    put(0, running=True, cores=1)  # now job 2 can start, and job 3 is the first that has to wait
    big = small | {"need": 3}
    found = gpu.obstacles(put(9, **big), big)
    assert len(found) == 2 and "room for 2.0 GB" in found[0] and "1 needed, 0 of 4" in found[1]


def test_memory_left(ten: dict) -> None:
    """What a program counts with is taken off once, and what it was promised only as far as it does not count with it yet."""
    gb = 2**30
    assert memory.left() == 10 * gb
    ten.update({1: (2 * gb, 2 * gb), 2: (1 * gb, 5 * gb)})  # a small one counts with 60% of what it holds now, a big one with the most it ever held
    assert memory.left() == int(10 * gb - 1.2 * gb - 5 * gb)
    assert abs(memory.left([({1}, 2 * gb), ({2}, 4 * gb)]) - 3 * gb) < 9  # the first may still grow by 0.8
    assert abs(memory.left([({1, 2}, 7 * gb), ((), 1 * gb)]) - 2 * gb) < 9


def test_gpu_job_inside_a_shared_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job that shares the Mac has no turn on the GPU to give away: what it starts for the GPU waits for the one that has it, but
    not for those that are still waiting, which may wait for the outer job. What needs no GPU is a part of it as before."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, go = tmp_path / "log", tmp_path / "go"
    inner = lambda how, word: shlex.join([sys.executable, "-c", how, str(gpu.QUEUE), "sh", "-c", f"echo {word} >> {log}"])
    running = start(gpu.QUEUE, f"echo running >> {log}; until [ -e {go} ]; do sleep 0.05; done; echo over >> {log}")
    until(log.exists)
    outer = start(gpu.QUEUE, f"sleep 1; {inner(SHARE, 'part')}; {inner(RUN, 'inner')}; {inner(ALONE, 'never')} || echo refused >> {log}", SHARE)
    until(lambda: len(gpu.queue()) == 2)
    alone = start(gpu.QUEUE, f"echo alone >> {log}", ALONE)
    until(lambda: len(gpu.queue()) == 4)
    time.sleep(0.7)
    assert log.read_text().split() == ["running", "part"]
    go.touch()
    assert [job.wait(20) for job in (running, outer, alone)] == [0] * 3
    assert log.read_text().split() == ["running", "part", "over", "inner", "refused", "alone"] and gpu.queue() == []


@pytest.mark.parametrize("version", ["new", "old"])
def test_nobody_waits_in_a_circle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """A held script wants to be alone, so it waits for a job that shares the Mac. That one starts something for the GPU, which must
    not wait for the script. The same if the script's job belongs to an older version, which waits for everything that runs."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, here, go = tmp_path / "log", tmp_path / "here", tmp_path / "go"
    inner = shlex.join([sys.executable, "-c", RUN, str(gpu.QUEUE), "sh", "-c", f"echo inner >> {log}"])
    outer = start(gpu.QUEUE, f"touch {here}; until [ -e {go} ]; do sleep 0.05; done; {inner}", SHARE)
    until(here.exists)
    old = "gpu._before = lambda *_: [job for job in gpu._jobs() if job['running'] and not job.get('script')]; gpu._short = lambda *_: []; gpu.QUEUE,"
    job = shlex.join([sys.executable, "-c", ALONE if version == "new" else RUN.replace("gpu.QUEUE,", old, 1), str(gpu.QUEUE), "sh", "-c", f"echo script >> {log}"])
    script = subprocess.Popen(["sh", "-c", f"until [ -e {go} ]; do sleep 0.05; done; {job}; true"], stderr=subprocess.DEVNULL, cwd=Path(__file__).parents[1])
    try:
        gpu.reserve(script.pid)
        go.touch()
        assert outer.wait(20) == script.wait(20) == 0
        assert sorted(log.read_text().split()) == ["inner", "script"] and gpu.queue() == []
    finally:
        for left in (outer, script):
            gpu.end(left.pid)


def test_both_start_something_for_the_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two jobs that share the Mac have asked for 4 of 10 GB each, and both start a job for the GPU that says it needs 7. The memory
    was promised to the outer ones, so neither waits for the other's; but the two do take turns."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, busy, come = tmp_path / "log", tmp_path / "busy", tmp_path / "come"
    come.mkdir()
    inner = shlex.join([sys.executable, "-c", RUN.replace("gpu.QUEUE,", TEN, 1).replace("need=0", "need=7"), str(gpu.QUEUE), "sh", "-c",
                        f"mkdir {busy} || echo clash >> {log}; sleep 0.4; echo inner >> {log}; rmdir {busy}"])
    how = SHARE.replace("gpu.QUEUE,", TEN, 1).replace("need=0", "need=4")
    jobs = [start(gpu.QUEUE, f"touch {come}/$$; until [ $(ls {come} | wc -l) = 2 ]; do sleep 0.05; done; {inner}", how) for _ in range(2)]
    assert [job.wait(20) for job in jobs] == [0, 0] and log.read_text().split() == ["inner"] * 2


def test_nested_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ten: dict) -> None:
    """A job that shares the Mac has asked for the memory of what it starts, too, so that counts once. If the outer job is killed,
    the inner one that still waits is a job like any other: it asks for memory, and others count with it."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    me = [os.getpid(), memory.born(os.getpid())]
    new = {"command": "", "since": 0, "running": False, "held": [me], "need": 0, "share": False, "alone": False, "cores": 1}
    outer, inner, later = tmp_path / "1-1.json", tmp_path / "2-1.json", tmp_path / "3-1.json"
    gpu._write(outer, new | {"running": True, "share": True, "need": 6})
    gpu._write(inner, new | {"running": True, "need": 5, "inside": str(outer)})
    small = new | {"share": True, "need": 4}
    assert gpu.obstacles(later, small) == []
    big = new | {"need": 8, "inside": str(outer)}
    assert gpu.obstacles(inner, big) == []
    outer.unlink()
    assert gpu.obstacles(later, small) == [] and "room for 5.0 GB" in gpu.obstacles(later, small | {"need": 6})[0]  # 10 - 5
    gpu._write(later, small | {"running": True})
    assert "room for 6.0 GB" in gpu.obstacles(inner, big)[0]


def test_any_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ten: dict) -> None:
    """Plays 3,000 small queues in which jobs of all kinds, from anywhere, come, start and end in any order. Two jobs that need the
    GPU never run at once, one that is alone is, promised memory and cores are never more than there are, no job that could
    start is kept from it by one that came later, the first job that lacks only memory or cores never lacks more of them because a
    later one has started, and in the end all of them have run: nobody waits in a circle."""
    rng, jobs, families, seen = random.Random(3), [], {}, {"started": 0, "nested": 0, "held": 0, "behind": 0}
    monkeypatch.setattr(gpu, "_jobs", lambda: [dict(job, alive=[job["pid"]]) for job in jobs])
    monkeypatch.setattr(gpu, "family", lambda *pids: set().union(*(families[pid] for pid in pids)))
    monkeypatch.setattr(gpu, "_written", lambda file: any(str(job["file"]) == file for job in jobs))

    def ready(job: dict) -> bool:
        if job["command"] == "old":  # its version of the rules
            return not any(other["running"] or other["file"] < job["file"] for other in jobs if other is not job)
        monkeypatch.setattr(gpu.os, "getpid", lambda: job["pid"])
        return not job["running"] and not gpu._before(job["file"], job) and not gpu._short(job["file"], job)

    def lacks(job: dict) -> tuple[float, int]:
        now, files = [other for other in jobs if other["running"] and other is not job], {str(other["file"]) for other in jobs}
        need = job["need"] + sum(other.get("need", 0) for other in now if other.get("inside") not in files) - 10
        return max(need, 0), max(job["cores"] + sum(other["cores"] for other in now if other.get("share")) - 4, 0) if job["share"] else 0

    for game in range(3000):
        jobs.clear()
        families.clear()
        coming, number = rng.randint(3, 9), 0
        while coming or any(not job.get("script") for job in jobs):
            waiting, running = [job for job in jobs if not job["running"]], [job for job in jobs if job["running"]]
            moves = [("come", None)] * 2 * bool(coming) + [("start", job) for job in waiting if ready(job)]
            moves += [("end", job) for job in running if not any(job["pid"] in families and other["pid"] in families[job["pid"]] for other in jobs if other is not job)]
            assert moves, f"game {game}: nobody can go on: {jobs}"
            move, job = rng.choice(moves)
            if move == "come":
                coming, number = coming - 1, number + 1
                kind = rng.choices(["gpu", "share", "alone", "script", "old"], [6, 6, 2, 1, 1])[0]
                job = {"file": tmp_path / f"{number:03d}.json", "pid": number, "command": kind, "running": kind == "script"}
                if kind == "script":
                    job["script"] = True
                elif kind != "old":
                    job |= {"share": kind == "share", "alone": kind == "alone", "need": rng.choice([0, 0, 3, 6, 10]), "cores": rng.randint(1, 4) if kind == "share" else 1}
                families[number] = {number}
                parents = [other for other in running if other.get("script") and kind in ("gpu", "share", "alone") or other.get("share") and kind == "gpu"]
                if parents and rng.random() < 0.6:
                    parent = rng.choice(parents)
                    for pids in families.values():
                        if parent["pid"] in pids:
                            pids.add(number)
                    if not parent.get("script"):
                        job["inside"] = str(parent["file"])
                    seen["held" if parent.get("script") else "nested"] += 1
                jobs.append(job)
            elif move == "end":
                jobs.remove(job)
            else:
                before = [other for other in waiting if other["file"] < job["file"] and ready(other)]
                short = [(other, lacks(other)) for other in waiting if other["file"] < job["file"] and other["command"] != "old" and not ready(other) and not gpu._before(other["file"], other)]
                job["running"] = True
                if short and not gpu._written(job.get("inside", "")):
                    now = lacks(short[0][0])
                    assert now[0] <= short[0][1][0] and now[1] <= short[0][1][1], (job, short[0], jobs)
                    seen["behind"] += 1
                now = [other for other in jobs if other["running"] and not other.get("script")]
                assert sum(not other.get("share") for other in now) <= 1 and (len(now) == 1 or not any(other.get("alone") for other in now)), now
                files = {str(other["file"]) for other in now}
                assert sum(other.get("need", 0) for other in now if other.get("inside") not in files) <= 10 and sum(other["cores"] for other in now if other.get("share")) <= 4
                for other in before:
                    assert ready(other) or gpu._written(job.get("inside", "")), (job, other, jobs)
                seen["started"] += 1
    print(seen)
    assert seen["started"] > 10_000 and seen["nested"] > 300 and seen["held"] > 300 and seen["behind"] > 200


def test_share_or_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    with pytest.raises(ValueError, match="cannot be alone"), gpu.turn("mine", share=True, alone=True):
        pass
    for need in -5, float("nan"), float("inf"):
        with pytest.raises(ValueError, match="cannot need"), gpu.turn("mine", need=need):
            pass
    said = subprocess.run([sys.executable, "-m", "rigel", "run", "--share", "--alone", "--", "true"], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert said.returncode == 2 and "give --share or --alone" in said.stderr


def test_many_kinds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Many jobs of all kinds come at any time and lose `rigel run` at any time. Two that need the GPU never run at once, one that
    wants to be alone is alone, those that share do run beside others, and the queue ends empty."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    rng, log, here, one = random.Random(2), tmp_path / "log", tmp_path / "here", tmp_path / "gpu"
    here.mkdir()
    look = f"[ $(ls {here} | wc -l) = 1 ] || echo clash >> {log}"
    commands = {SHARE: f"mkdir {here}/$$; [ $(ls {here} | wc -l) = 1 ] || echo beside >> {log}; ls {here} | grep -q alone && echo clash >> {log}; sleep 0.$(($$ % 9)); rmdir {here}/$$",
                RUN: f"mkdir {one} 2>/dev/null || echo clash >> {log}; mkdir {here}/$$; ls {here} | grep -q alone && echo clash >> {log}; sleep 0.0$(($$ % 9)); rmdir {here}/$$ {one}",
                ALONE: f"mkdir {here}/alone$$; {look}; sleep 0.0$(($$ % 9)); {look}; rmdir {here}/alone$$"}
    jobs, killed, started = [], 0, time.monotonic()
    while len(jobs) < 50 or any(job.poll() is None for job in jobs) or gpu.queue():
        assert time.monotonic() - started < 100, gpu.queue()
        if len(jobs) < 50 and rng.random() < 0.7:
            how = rng.choices([SHARE, RUN, ALONE], [6, 3, 1])[0]
            jobs.append(start(gpu.QUEUE, commands[how] + f"; echo job >> {log}", how))
        if rng.random() < 0.2 and (left := [job for job in jobs if job.poll() is None]):
            rng.choice(left).kill()
            killed += 1
        time.sleep(rng.uniform(0, 0.1))
    ran = log.read_text().split()
    print(f"{ran.count('job')} of {len(jobs)} jobs have run, {killed} killed, {ran.count('beside')} began beside others")
    assert "clash" not in ran and len(jobs) - killed <= ran.count("job") <= len(jobs) and killed > 8 and ran.count("beside") > 5


def test_left_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What a command leaves running in the background after its end does not hold up the next job, and is no part of a turn."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    note, log = tmp_path / "pid", tmp_path / "log"
    assert start(gpu.QUEUE, f"sleep 60 & echo $! > {note}").wait(20) == 0
    try:
        assert alive(int(note.read_text())) and gpu.queue() == []
        assert start(gpu.QUEUE, f"echo next > {log}").wait(20) == 0 and log.read_text() == "next\n"
        over = str(gpu.QUEUE / "1-1.json")  # a turn that is over
        monkeypatch.setenv(gpu.TURN, over)
        monkeypatch.setattr(gpu, "EVERY", 0.3)
        with gpu.turn("late", quiet=0):
            assert [j["command"] for j in gpu.queue()] == ["late"]
            with gpu.turn("inner", quiet=0):
                assert [j["command"] for j in gpu.queue()] == ["late"]
            assert [j["command"] for j in gpu.queue()] == ["late"] and os.environ[gpu.TURN] != over
        assert gpu.queue() == [] and os.environ[gpu.TURN] == over
    finally:
        os.kill(int(note.read_text()), signal.SIGKILL)


def test_part_of_a_job(tmp_path: Path) -> None:
    """A job that has its turn may start something that asks for a turn itself, and that must not wait for the job's end."""
    log, again = tmp_path / "log", [sys.executable, "-c", RUN, str(tmp_path / "queue")]
    detached = ["sh", "-c", f'("$@" &); until [ -e {log} ]; do sleep 0.1; done', "sh"]  # what it starts has lost its parent
    for between in ([], ["env", "-i"], detached):
        job = subprocess.Popen([*again, *between, *again, "sh", "-c", f"echo done > {log}"], stderr=subprocess.DEVNULL, cwd=Path(__file__).parents[1])
        try:
            assert job.wait(15) == 0 and log.exists(), between
        finally:
            gpu.end(job.pid)
        log.unlink()


def test_part_of_a_killed_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If a job is killed, `rigel run` and its command, a part of it that asked for a turn itself still holds the place."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, go, again = tmp_path / "log", tmp_path / "go", [sys.executable, "-c", RUN, str(tmp_path / "queue")]
    job = subprocess.Popen([*again, *again, "sh", "-c", f"echo start >> {log}; until [ -e {go} ]; do sleep 0.05; done; echo end >> {log}"], stderr=subprocess.DEVNULL, cwd=Path(__file__).parents[1])
    until(log.exists)
    outer, inner, command = gpu.queue()[0]["alive"][0], *gpu.queue()[0]["alive"][-2:]
    assert outer == job.pid and len({outer, inner, command}) == 3
    for pid in (outer, inner):
        os.kill(pid, signal.SIGKILL)
    job.wait(15)
    after = start(gpu.QUEUE, f"echo next >> {log}")
    until(lambda: len(gpu.queue()) == 2)
    time.sleep(0.5)
    assert gpu.queue()[0]["alive"] == [command]
    go.touch()
    assert after.wait(20) == 0 and log.read_text().split() == ["start", "end", "next"]


@pytest.mark.parametrize("times", [1, 99])
def test_part_that_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, times: int) -> None:
    """A part of a job that cannot take a place, because the disk is full for a moment or for good, leaves the job's own place alone."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    write, left = gpu._write, iter([True] * times)

    def full(file: Path, job: dict) -> None:
        if next(left, False):
            raise OSError("no space left on device")
        write(file, job)

    with gpu.turn("outer", quiet=0):
        with monkeypatch.context() as m, pytest.raises(OSError, match="no space"):
            m.setattr(gpu, "_write", full)
            with gpu.turn("inner", quiet=0):
                pytest.fail("has started")
        assert [j["command"] for j in gpu.queue()] == ["outer"] and os.environ[gpu.TURN] == str(gpu.queue()[0]["file"])
    assert gpu.queue() == []


@pytest.mark.parametrize("where, part, times", [("the lock", False, 4), ("a change", False, 3), ("the lock", True, 2), ("a change", True, 2)])
def test_ctrl_c_behind_the_door(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str, part: bool, times: int) -> None:
    """Ctrl-C while the queue is locked or being changed counts when that is done: a program that goes on after it has not
    left anything there, and what it does because of Ctrl-C may look at the queue. Here it comes at each of these moments, to a
    job or to a part of a job that goes on."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    place, what = (gpu.fcntl, "flock") if where == "the lock" else (gpu, "_write")
    act, seen, blocked = getattr(place, what), [], signal.pthread_sigmask(signal.SIG_BLOCK, ())

    def interrupted(*_: object) -> None:
        with (tmp_path / "door").open("w") as f:
            seen.append(act(f, gpu.fcntl.LOCK_EX | gpu.fcntl.LOCK_NB) if where == "the lock" else gpu.queue())
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGINT, interrupted)
    try:
        with gpu.turn("outer", quiet=0) if part else nullcontext():
            outer = os.environ.get(gpu.TURN)
            for peace in range(times):  # so many of these moments are left in peace
                left = iter([False] * peace + [True])

                def disturbed(*how: object) -> None:
                    if next(left, False):
                        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)  # not to any of the threads that NumPy or Metal may have
                    act(*how)

                with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
                    m.setattr(place, what, disturbed)
                    with gpu.turn("mine", quiet=0):
                        assert peace == times - 1
                assert [(job["command"], len(job["alive"])) for job in gpu.queue()] == [("outer", 1)] * part
                assert os.environ.get(gpu.TURN) == outer and len(seen) == peace + 1
                assert signal.pthread_sigmask(signal.SIG_BLOCK, ()) == blocked
    finally:
        signal.signal(signal.SIGINT, before)


@pytest.mark.parametrize("part, times", [(False, 4), (True, 2)])
def test_ctrl_c_before_the_door(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, part: bool, times: int) -> None:
    """If Ctrl-C comes just before it would be kept waiting, Python raises the error after it has blocked the signal. It must
    not stay blocked, or nothing could stop this program any more, and the job must let go of its place all the same. Here it
    comes each time that a job, or a part of a job that goes on, wants to look at the queue."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    mask, blocked = signal.pthread_sigmask, signal.pthread_sigmask(signal.SIG_BLOCK, ())
    with gpu.turn("outer", quiet=0) if part else nullcontext():
        for peace in range(times):
            left = iter([False] * peace + [True])

            def as_python_does(how: int, signals: object) -> set:
                before = mask(how, signals)
                if how == signal.SIG_BLOCK and signals and next(left, False):
                    raise KeyboardInterrupt
                return before

            with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
                m.setattr(signal, "pthread_sigmask", as_python_does)
                with gpu.turn("mine", quiet=0):
                    assert peace == times - 1
            assert [(job["command"], len(job["alive"])) for job in gpu.queue()] == [("outer", 1)] * part
            assert mask(signal.SIG_BLOCK, ()) == blocked


def test_door(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nobody can look at the queue while somebody else is changing it."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    look = "import sys; from pathlib import Path; from rigel import gpu; gpu.QUEUE = Path(sys.argv[1]); (gpu.QUEUE / 'here').touch(); gpu.queue()"
    with gpu._door():
        other = subprocess.Popen([sys.executable, "-c", look, str(tmp_path)], cwd=Path(__file__).parents[1])
        until((tmp_path / "here").exists)
        time.sleep(0.3)
        assert other.poll() is None
    assert other.wait(15) == 0


def test_reserve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A script that was started without `rigel run` can be entered later. Then others wait until it ends, even if it does not use the GPU."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    monkeypatch.setattr(gpu, "EVERY", 0.1)
    script = subprocess.Popen(["sleep", "0.6"])
    assert "now wait" in gpu.reserve(script.pid) and "already" in gpu.reserve(script.pid)
    assert [(job["command"], job["running"], job["alive"]) for job in gpu.queue()] == [("sleep 0.6", True, [script.pid])]
    with gpu.turn("mine", quiet=0):
        assert script.poll() is not None
    assert gpu.queue() == []
    with pytest.raises(SystemExit, match="is not running"):
        gpu.reserve(script.pid)


def test_others(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A script that measures by itself can judge its own time, without saying how often to look."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    monkeypatch.setattr(gpu, "clocks", lambda: {})
    others = gpu.Others()
    assert others.every == 5.0 and others.stop() == 0


def test_held_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two scripts start two jobs each with `rigel run`, one before the script is entered and one after it. The four run one
    after the other, and not beside a job that has its turn already. One from elsewhere waits until both scripts have ended,
    even though it came first: otherwise they would all wait for each other for ever."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path / "queue")
    log, go, late, alone = tmp_path / "log", tmp_path / "go", tmp_path / "late", tmp_path / "alone"
    command = f"mkdir {alone} 2>/dev/null || echo clash >> {log}; sleep 0.3; echo part >> {log}; rmdir {alone}"
    job = shlex.join([sys.executable, "-c", RUN, str(gpu.QUEUE), "sh", "-c", command])
    running = start(gpu.QUEUE, f"mkdir {alone}; until [ -e {go} ]; do sleep 0.05; done; rmdir {alone}")
    until(alone.exists)
    elsewhere = start(gpu.QUEUE, f"echo elsewhere >> {log}")
    until(lambda: len(gpu.queue()) == 2)
    scripts = [subprocess.Popen(["sh", "-c", f"{job} & until [ -e {late} ]; do sleep 0.05; done; {job} & wait"], stderr=subprocess.DEVNULL, cwd=Path(__file__).parents[1]) for _ in range(2)]
    try:
        until(lambda: len(gpu.queue()) == 4)
        assert all("now wait" in gpu.reserve(script.pid) for script in scripts)
        late.touch()
        until(lambda: len(gpu.queue()) == 8)
        time.sleep(0.5)
        assert not log.exists()
        go.touch()
        assert [job.wait(30) for job in (running, *scripts, elsewhere)] == [0] * 4
        assert log.read_text().split() == ["part"] * 4 + ["elsewhere"] and gpu.queue() == []
    finally:
        for job in (running, *scripts, elsewhere):
            gpu.end(job.pid)


@pytest.mark.parametrize("path, draws", [
    ("/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer", True),
    ("/System/Library/ExtensionKit/Extensions/WallpaperAerialsExtension.appex/Contents/MacOS/WallpaperAerialsExtension", True),
    ("/System/Library/Frameworks/WebKit.framework/Versions/A/XPCServices/com.apple.WebKit.GPU.xpc/Contents/MacOS/com.apple.WebKit.GPU", False),
    ("/System/Library/Frameworks/VideoToolbox.framework/Versions/A/XPCServices/VTEncoderXPCService.xpc/Contents/MacOS/VTEncoderXPCService", False),
    ("/usr/libexec/cameracaptured", False)])
def test_what_counts(monkeypatch: pytest.MonkeyPatch, path: str, draws: bool) -> None:
    """Only the parts of macOS that draw the screen are left out. Safari, videos and the camera count like any other program."""
    monkeypatch.setattr(gpu.subprocess, "run", lambda *_, **__: subprocess.CompletedProcess([], 0, f"  7 {path}\n"))
    monkeypatch.setattr(gpu, "_clients", lambda: ['"AppUsage" = ({"accumulatedGPUTime"=2000000000})', '"IOUserClientCreator" = "pid 7, x"'])
    assert gpu.clocks() == ({} if draws else {7: 2.0})


def test_virtual_mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Where macOS does not count GPU time, rigel does not claim that a job was alone."""
    how = RUN.replace("sys.exit(", "gpu._clients = list; sys.exit(")
    job = subprocess.run([sys.executable, "-c", how, str(tmp_path), "true"], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert job.returncode == 0 and job.stderr.strip().endswith(gpu.UNSEEN)
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    monkeypatch.setattr(gpu, "_clients", list)
    assert gpu.status().startswith(f"GPU: {gpu.UNSEEN}")


@pytest.mark.parametrize("chip, system", [("x86_64", "15.6"), ("arm64", "14.7.1"), ("aarch64", "")])
def test_wrong_computer(monkeypatch: pytest.MonkeyPatch, chip: str, system: str) -> None:
    """An older Mac or another computer gets a sentence, not a page of compiler errors."""
    monkeypatch.setattr("platform.machine", lambda: chip)
    monkeypatch.setattr("platform.mac_ver", lambda: (system, ("", "", ""), chip))
    with pytest.raises(RuntimeError, match="Apple chip .* macOS 15"):
        build()


def test_same_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A job is over when its process has ended, even if a later process has got the same number."""
    monkeypatch.setattr(gpu, "QUEUE", tmp_path)
    pid, born, _ = gpu._me()
    for held, there in (([pid, born], 1), ([pid, born - 1], 0)):
        gpu._write(tmp_path / "1-1.json", {"command": "", "since": 0, "running": True, "held": [held]})
        assert len(gpu.queue()) == len(list(tmp_path.glob("*.json"))) == there


def test_born() -> None:
    """The time at which a process was started stays the same when it becomes another program, and is known for processes of
    other users, too, such as a command after `sudo`."""
    before = time.time()
    job = subprocess.Popen(["sh", "-c", "sleep 0.2; exec sleep 0.2"])
    born = memory.born(job.pid)
    assert before - 0.01 < born / 1e6 < time.time() + 0.01 and memory.born(1) / 1e6 < before - 60
    time.sleep(0.3)
    assert memory.born(job.pid) == born and memory.held(job.pid)
    until(lambda: memory.born(job.pid) == 0)  # it has ended, but nobody has asked for its result yet
    assert memory.held(job.pid) is None  # so its memory is free
    job.wait()
    assert memory.born(job.pid) == 0
