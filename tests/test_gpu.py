"""Checks the queue of `rigel run` with harmless commands and a queue folder of its own: jobs run one after the other,
a killed job does not block the others, and stopping `rigel run` stops everything it has started. Also what rigel says
where it cannot run, or cannot see who uses the GPU. Uses no GPU time."""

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

RUN = "import signal, sys; from pathlib import Path; from rigel import gpu; signal.signal(signal.SIGINT, signal.default_int_handler); gpu.QUEUE, gpu.PATIENCE, gpu.EVERY = Path(sys.argv[1]), 1, 0.3; sys.exit(gpu.run(sys.argv[2:], need=0, quiet=0, share=True))"
# The same, but the command waits for the file "go" before it takes its place in the queue, just before it begins
LATE = RUN.replace("sys.exit(", "import time; hold = gpu.hold; gpu.hold = lambda file: ((gpu.QUEUE / 'here').touch(), [time.sleep(0.02) for _ in iter((gpu.QUEUE / 'go').exists, True)], hold(file)); sys.exit(")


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
    with gpu.turn("mine", quiet=0, share=True):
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
        with gpu.turn("late", quiet=0, share=True):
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

    with gpu.turn("outer", quiet=0, share=True):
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
        with gpu.turn("outer", quiet=0, share=True) if part else nullcontext():
            outer = os.environ.get(gpu.TURN)
            for peace in range(times):  # so many of these moments are left in peace
                left = iter([False] * peace + [True])

                def disturbed(*how: object) -> None:
                    if next(left, False):
                        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)  # not to any of the threads that NumPy or Metal may have
                    act(*how)

                with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
                    m.setattr(place, what, disturbed)
                    with gpu.turn("mine", quiet=0, share=True):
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
    with gpu.turn("outer", quiet=0, share=True) if part else nullcontext():
        for peace in range(times):
            left = iter([False] * peace + [True])

            def as_python_does(how: int, signals: object) -> set:
                before = mask(how, signals)
                if how == signal.SIG_BLOCK and signals and next(left, False):
                    raise KeyboardInterrupt
                return before

            with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
                m.setattr(signal, "pthread_sigmask", as_python_does)
                with gpu.turn("mine", quiet=0, share=True):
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
    with gpu.turn("mine", quiet=0, share=True):
        assert script.poll() is not None
    assert gpu.queue() == []
    with pytest.raises(SystemExit, match="is not running"):
        gpu.reserve(script.pid)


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
