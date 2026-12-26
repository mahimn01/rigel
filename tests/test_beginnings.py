"""Checks what is done with prompts that begin the same way: how they are grouped, and that the engine then keeps every
slot and every page straight, also when macOS stops the GPU in the middle or somebody presses Ctrl-C. The GPU is replaced
by a simple stand-in that knows exactly which tokens each slot and each page holds, and that does its work as late as it is
allowed to; its memory, too, for the checks of what is reserved. Read-only, about 30 seconds of CPU time."""

import gc
import math
import random
import sys
import tracemalloc
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import partial
from mmap import mmap
from types import FrameType, SimpleNamespace

import numpy as np
import pytest

from rigel import beginnings, engine as engine_module, memory, metal, model as model_module
from rigel.beginnings import common
from rigel.chat import Chat
from rigel.engine import Engine, Job, Sampling
from rigel.model import LEVELS, NEVER, STEPS, Model
from rigel.weights import Files
from tests.make_reference import need


def read_once(prompts: list[list[int]], groups: list[tuple[int, list[int]]]) -> int:
    """Tokens that must be read if the groups are used."""
    lengths, before = [len(p) for p in prompts] + [tokens for tokens, _ in groups], [0] * (len(prompts) + len(groups))
    for tokens, members in groups:
        for m in members:
            assert before[m] == 0, "in two groups"
            before[m] = tokens
    return sum(lengths) - sum(before)


def test_groups() -> None:
    a, b, c = ([n] * 300 for n in (1, 2, 3))
    groups = lambda *prompts, costs=None: [(tokens, sorted(members)) for tokens, members in common(prompts, costs)]
    assert groups(a + b, c, a + c, a + b) == [(600, [0, 3]), (300, [2, 4])]  # 4 is the first group
    assert groups(a, a + b, a + b + c, a + b + a) == [(600, [1, 2, 3]), (300, [0, 4])]
    assert groups(a, a + b[:200], a + b) == [(300, [0, 1, 2])]  # reading the 200 for both at once is not worth it
    assert groups(*[a[:200]] * 2) == [] and groups(*[a[:200]] * 3) == [(200, [0, 1, 2])]
    assert groups(*[a[:200]] * 3, costs=[100, 0, 100]) == [] and groups() == [] and groups([], [], a) == []


def test_everything_is_read_once() -> None:
    """If all common parts are long, what is read is exactly the number of different beginnings."""
    rng = random.Random(1)
    blocks = [[n] + [rng.randrange(1000) for _ in range(299)] for n in range(4)]
    for _ in range(100):
        texts = [tuple(rng.randrange(4) for _ in range(rng.randrange(5))) for _ in range(rng.randrange(1, 12))]
        prompts = [[t for n in text for t in blocks[n]] for text in texts]
        different = {text[:n] for text in texts for n in range(1, len(text) + 1)}
        assert read_once(prompts, common(prompts)) == 300 * len(different)


class Stand:
    """Stands in for the model on the GPU. The next token depends on every token before it, as found in the pages and in
    the state of the slot, and on the tokens marked as written, so any mix-up changes the text. As its log-probability it
    notes the token and its place. trouble: how often macOS stops a piece of work, anywhere in its middle. Nothing in the
    memory can be trusted from then on, but work that is already on its way may still run, with whatever it finds there."""

    def __init__(self, rng: random.Random, slots: int, length: int, pages: int, rows: int, trouble: float) -> None:
        self.rng, self.rows, self.logs = rng, rows, rng.random() < 0.5
        self.shape, self.passes, self.plans, self.first = SimpleNamespace(vocabulary=1000), [], [], []
        self.reserve(slots, length, pages)
        self.sent: list[tuple] = []  # what the engine has asked for
        self.queue, self.seconds = [], lambda n: rng.choice([0.0005, 0.003, 0.02])
        self.trouble, self.stops = trouble, 0
        self.broken = self.heard = False  # broken: since the last stop. heard: the engine knows about it
        self.bad, self.works, self.chosen = (), 0, 0  # pieces of work that will be lost; how many there were; tokens written
        self.fuse = math.inf  # what the present piece of work still gets done
        self.hurry = 0  # how often somebody presses Ctrl-C at a bad moment; see test_interrupted
        Stand.last = self

    def reserve(self, slots: int, length: int, pages: int) -> None:
        self.slots, self.length, self.pages = slots, length, pages
        space = lambda *shape: SimpleNamespace(np=np.zeros(shape, np.int64))
        self.logs = self.logs and SimpleNamespace(np=np.zeros((slots, length, 2)))
        self.texts, self.seen, self.table = space(slots, length), SimpleNamespace(np=np.zeros((slots, 32), np.uint32)), space(slots, length)
        self.last = SimpleNamespace(np=np.zeros(slots, np.int64))
        self.failed, self.choices = SimpleNamespace(np=np.full(slots, NEVER)), SimpleNamespace(np=[None] * slots)
        self.state, self.complete, self.paper = [[] for _ in range(slots)], [0] * slots, [{} for _ in range(pages)]

    @staticmethod
    def widest(slots: int) -> int:
        return slots + 8

    def late(self, *work: object) -> SimpleNamespace:
        """Puts work into the queue. Some of it is done at once, the rest when somebody waits for it."""
        if self.heard:
            assert not self.queue, "the engine must wait for what was on its way before it starts anew"
            self.broken = self.heard = False
        ticket = SimpleNamespace(done=False, lost=False, answers=SimpleNamespace(np=np.zeros((0, 2))), places=None, levels=None)
        if self.sent[-1][0] == "write":
            ticket.places, ticket.levels = SimpleNamespace(np=np.zeros(self.slots, np.int64)), SimpleNamespace(np=np.zeros(LEVELS + 1, np.int64))
        self.queue.append((ticket, [*self.first, *work]))
        self.first = []

        def wait() -> float:
            while not ticket.done:
                self.next()
            if ticket.lost:
                self.heard = True
                raise metal.Stopped("the screen had to wait")
            return 0.001

        ticket.wait = wait
        for _ in range(self.rng.randrange(len(self.queue) + 1)):
            if self.queue:
                self.next()
        return ticket

    def drain(self) -> None:
        """The engine only waits for everything when it is about to start anew, or to end the call."""
        while self.queue:
            self.next()
        self.broken = self.heard = False

    def next(self) -> None:
        """Does the oldest piece of work."""
        ticket, steps = self.queue.pop(0)
        self.works += 1
        stop = self.works in self.bad or self.rng.random() < self.trouble
        ticket.lost = stop or self.broken and self.rng.random() < 0.5
        self.fuse = self.rng.randrange(20) if ticket.lost else math.inf
        with suppress(InterruptedError):
            for step in steps:
                step(ticket)
        ticket.done, self.stops, self.broken = True, self.stops + (stop and not self.broken), self.broken or stop

    def burn(self) -> None:
        """One more thing gets done, unless this is where the work is stopped."""
        self.fuse -= 1
        if self.fuse < 0:
            raise InterruptedError

    def take(self, slot: int, position: int, base: int) -> list[int]:
        """One token goes into the memory of a text. Returns all of them as the network would find them."""
        self.burn()
        if self.broken:
            if self.rng.random() < 0.5:
                self.failed.np[slot] = min(self.failed.np[slot], position)
            return [self.rng.randrange(1000)] * (position + 1)
        if position == 0:  # a new text
            self.state[slot], self.complete[slot] = [], 0
        assert len(self.state[slot]) == position and base == self.complete[slot]
        self.state[slot].append(int(self.texts.np[slot, position]))
        size = engine_module.PAGE
        self.paper[self.table.np[slot, position // size]][position % size] = self.state[slot][-1]
        found = [self.paper[self.table.np[slot, i // size]][i % size] for i in range(position + 1)]
        assert found == self.state[slot]
        return found

    def choose(self, slot: int, history: list[int]) -> None:
        place, seen = len(history), self.seen.np[slot]
        marked = np.flatnonzero(np.unpackbits(seen.view(np.uint8), bitorder="little")).tolist()
        token = follow(history, self.choices.np[slot][4], marked)
        if self.fuse < math.inf or self.broken:  # nobody may look at what is written now
            token = self.rng.choice([-1, token + 1000])
        self.texts.np[slot, place], self.last.np[slot] = token, place
        seen[token % 1000 // 32] |= 1 << (token % 1000 % 32)
        if self.logs:
            self.logs.np[slot, place] = token, place
        self.chosen += 1

    def read(self, parts: list, choose: list, asks: list, at_once: int) -> SimpleNamespace:
        def work(ticket: SimpleNamespace) -> None:
            answers = []
            for i, (slot, start, count, base) in enumerate(parts):
                for position in range(start, start + count):
                    history = self.take(slot, position, base)
                    answers += [(follow(history, (token, 0)), 0.0) for part, at, token in asks if (part, at) == (i, position)]
                self.complete[slot] = start + count
                if i in choose:
                    self.choose(slot, history)
            ticket.answers.np = np.array(answers).reshape(-1, 2)

        assert parts and sum(-(-count // 8) * 8 for _, _, count, _ in parts) <= self.rows and len({slot for slot, *_ in parts}) == len(parts)
        self.sent.append(("read", parts, choose, asks, at_once))
        return self.late(work)

    def write(self, turns: list, history: int, steps: int, rows: int | None) -> SimpleNamespace:
        """With guesses, some texts get several tokens in one step. The wrong ones stay behind them, in `texts` and in the pages."""
        assert not rows or len(turns) <= Engine.FEW
        def work(ticket: SimpleNamespace) -> None:
            for _ in range(steps):
                for slot, base, limit in turns:
                    first, history_now = self.last.np[slot], [0]
                    end = min(first + (STEPS if rows else 1), limit - 1)
                    for position in range(first, end):
                        assert position // engine_module.PAGE < history
                        history_now = self.take(slot, position, base)
                        assert self.broken or self.texts.np[slot, : position + 1].tolist() == history_now  # guesses are taken from here
                        self.choose(slot, history_now)
                        if follow(history_now, (1, 2)) % 3:
                            break
                    for position in range(self.last.np[slot], end):
                        self.texts.np[slot, position + 1] = self.rng.randrange(1000)
                        self.paper[self.table.np[slot, position // engine_module.PAGE]][position % engine_module.PAGE] = -1
            ticket.places.np[: len(turns)] = [self.last.np[slot] for slot, *_ in turns]
            ticket.levels.np[sum(ticket.places.np.tolist()) % LEVELS] = 3 * steps

        assert turns and len({slot for slot, *_ in turns}) == len(turns) and (rows is None or len(turns) <= rows <= self.widest(self.slots) and rows % 8 == 0)
        self.sent.append(("write", turns, history, steps, rows))
        return self.late(work)

    def copy(self, slots: list, pages: list) -> None:
        def work(ticket: SimpleNamespace) -> None:
            for old, new in slots:
                self.burn()
                assert self.broken or self.complete[old] == len(self.state[old])  # nothing has been written yet
                self.state[new], self.complete[new] = list(self.state[old]), self.complete[old]
            for old, new in pages:
                self.burn()
                self.paper[new] = dict(self.paper[old])

        for pairs in (slots, pages):  # the GPU makes all copies at the same time
            assert not {old for old, _ in pairs} & {new for _, new in pairs} and len({new for _, new in pairs}) == len(pairs)
        assert not self.first
        self.sent.append(("copy", slots, pages))
        self.first.append(work)


def follow(history: list[int], seed: tuple[int, int], seen: list[int] = []) -> int:
    return hash((*history, *seed, *seen)) % 1000


def expected(job: Job, number: int) -> tuple[list[int], str, list[float], list[tuple]]:
    """What a job must give: tokens, why it ended, its answers and its logs."""
    text, seed, first, added, logs = list(job.prompt), job.seed or (number, 0), len(job.prompt), False, []
    answers = [follow(text[: at + 1], (token, 0)) for at, token in job.asks]
    while len(text) - first < job.most:
        text.append(follow(text, seed, sorted({*job.counted, *text[first:]})))
        logs.append((text[-1], len(text) - 1))
        if text[-1] in job.stops:
            return text[first:], "stop", answers, logs
        if job.pause and len(text) - first == min(job.pause, job.most) and not added and job.pause < job.most:
            more, added = job.then(text[first:]) if job.then else [], True
            if len(text) - first + len(more) >= job.most:
                return text[first:], "length", answers, logs
            text += [int(token) for token in more]
            logs += [("nan", "nan")] * len(more)
    return text[first:], "length" if job.most else "read", answers, logs


def small(tokens: list[int]) -> np.ndarray:
    return np.array(tokens, np.int16)


def some_jobs(rng: random.Random) -> list[Job]:
    """Prompts that go on from places in earlier ones, or repeat them, with everything a job can ask for."""
    prompts, jobs, related = [], [], rng.choice([0.5, 0.8, 1])
    for _ in range(rng.randrange(1, 40)):
        start = list(rng.choice(prompts)[: rng.randrange(20, 80)]) if prompts and rng.random() < related else []
        prompts.append((start + [rng.randrange(1000) for _ in range(rng.choice([0, 0, 1, 5, 40]))])[:80] or [7])
        prompt, most = rng.choice([list, small])(prompts[-1]), rng.choice([0, 1, 2, 10, 40])
        asks = [(rng.randrange(len(prompt)), rng.randrange(1000)) for _ in range(rng.randrange(1, 4))] if not most or rng.random() < 0.2 else []
        jobs.append(Job(prompt, most, Sampling(), rng.choice([None, (rng.randrange(9), 5)]), {n for n in range(1000) if n % 20 == 3} if rng.random() < 0.5 else (), rng.choice([(), prompt]), asks=asks))
        if rng.random() < 0.2:
            more = rng.choice([list, small])([rng.randrange(1000) for _ in range(rng.randrange(6))])
            jobs[-1].pause, jobs[-1].then = rng.randrange(1, 30), lambda tokens, more=more: more
    return jobs


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine gets a Stand instead of a model, small pages, and begins to share early."""
    monkeypatch.setattr(engine_module, "Model", lambda stand, **sizes: stand)
    monkeypatch.setattr(metal, "drain", lambda: Stand.last.drain())
    monkeypatch.setattr(engine_module, "PAGE", 8)
    monkeypatch.setattr(Engine, "REST", 0)
    monkeypatch.setattr(beginnings, "WORTH", 3)
    monkeypatch.setattr(beginnings, "COPY", 0)


def tidy(engine: Engine) -> None:
    """Nothing is left of the last call."""
    assert not engine.model.queue and not engine.flying and not engine.cooling and not engine.beginnings and engine.promised == 0 and not any(engine.users)
    assert sorted(engine.free_slots) == list(range(engine.slots)) and sorted(engine.free_pages) == list(range(engine.pages))


@pytest.mark.parametrize("part", range(4))
@pytest.mark.parametrize("trouble", [0, 0.01])
@pytest.mark.filterwarnings("ignore:macOS has stopped")
def test_bookkeeping(part: int, trouble: float, stand_in: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Engine, "CHANCES", 1000)
    read, stops = {True: 0, False: 0}, 0
    for seed in range(part * 100, part * 100 + 100):
        rng = random.Random(seed)
        jobs = some_jobs(rng)
        largest = max(-(-(len(j.prompt) + j.most) // 8) for j in jobs)
        engine = Engine(Stand(rng, rng.choice([8, 8, 16]), 128, largest + rng.choice([0, 1, 3, 10, 200]), rng.choice([16, 64, 256]), trouble), guess=rng.random() < 0.7)
        wanted = [expected(job, i) for i, job in enumerate(jobs)]
        for share in (True, False, True):  # one after the other, so that later runs find what earlier ones have left
            before = engine.tokens_read
            done = []
            got = engine.run(jobs, batch=rng.choice([None, 1, 3, 8]), share=share, progress=lambda jobs, tokens: done.append(jobs))
            assert done == sorted(done) and done[-1] == len(jobs)
            assert [(r.tokens, r.finish, [score for score, _ in r.answers]) for r in got] == [w[:3] for w in wanted], (seed, share)
            assert not engine.model.logs or [[tuple("nan" if n != n else n for n in pair) for pair in r.logs] for r in got] == [w[3] for w in wanted]
            read[share] += engine.tokens_read - before
            tidy(engine)
        stops += engine.model.stops
    print(f"{read[True] // 2} tokens read, {read[False]} without sharing; stopped {stops} times")
    assert read[True] / 2 < 0.9 * read[False] and (stops > 50) == (trouble > 0)


@contextmanager
def ctrl_c(lines: int) -> Iterator[None]:
    """Raises KeyboardInterrupt when the engine and the model have gone through so many lines of their code."""

    def trace(frame: FrameType, event: str, _: object) -> object:
        nonlocal lines
        if frame.f_code.co_filename not in (engine_module.__file__, model_module.__file__):
            return None
        lines -= event == "line"
        if lines < 0:
            raise KeyboardInterrupt
        return trace

    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(None)


@pytest.mark.filterwarnings("ignore:macOS has stopped")
def test_interrupted(stand_in: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C can come at any line of the engine, just when work has been sent but nobody has taken note of it yet, and
    once more while the engine waits for the GPU because of the first one. The next call must not notice anything of it."""
    came, late = 0, Stand.late

    def lost(stand: Stand, *work: object) -> SimpleNamespace:
        ticket = late(stand, *work)
        if stand.rng.random() < stand.hurry:
            raise KeyboardInterrupt
        return ticket

    def drain() -> None:
        if Stand.last.hurry and Stand.last.queue and Stand.last.rng.random() < 0.5:
            raise KeyboardInterrupt
        Stand.last.drain()

    monkeypatch.setattr(Stand, "late", lost)
    monkeypatch.setattr(metal, "drain", drain)
    for seed in range(150):
        rng = random.Random(seed)
        jobs, others = some_jobs(rng), some_jobs(rng)
        largest = max(-(-(len(j.prompt) + j.most) // 8) for j in jobs + others)
        engine = Engine(Stand(rng, 8, 128, largest + rng.choice([1, 10, 200]), rng.choice([16, 64]), trouble=0.005))
        for _ in range(2):
            engine.model.hurry = rng.choice([0, 0.05])
            try:
                with ctrl_c(int(10 ** rng.uniform(0, 4.5))):
                    engine.run(others)
            except KeyboardInterrupt:
                came += 1
        engine.model.hurry = 0
        assert [r.tokens for r in engine.run(jobs)] == [expected(job, i)[0] for i, job in enumerate(jobs)], seed
    print(f"interrupted {came} times")
    assert came > 150


def test_errors_of_the_caller(stand_in: None) -> None:
    """If a function that came with the jobs fails, the call ends, even if it was about the GPU, for example of another model:
    the first text here has just ended, and starting anew would go on with it."""
    calls = []

    def fail(*seen: object) -> None:
        calls.append(seen)
        raise metal.Stopped("another model")

    short, long = Job([1, 2, 3], 5, stops=range(1000)), Job([1, 2, 4], 40)
    for seed in range(20):
        engine = Engine(Stand(random.Random(seed), 8, 64, 100, 16, trouble=0))
        for jobs, progress in ([short, Job([1, 2, 4], 40, pause=1, then=fail)], None), ([long], fail):
            calls.clear()
            with pytest.raises(metal.Stopped, match="another model"):
                engine.run(jobs, progress=progress)
            assert len(calls) == 1
            tidy(engine)
        engine.model.bad = {engine.model.works + 3}
        with pytest.warns(UserWarning, match="macOS has stopped"):
            assert engine.run([long])[0].tokens == expected(long, 0)[0]


def test_the_same_steps(stand_in: None) -> None:
    """What a call sends to the GPU, and so how its texts are rounded, does not depend on what the engine did before."""
    for seed in range(60):
        rng = random.Random(seed)
        jobs, others = some_jobs(rng), some_jobs(rng)
        largest = max(-(-(len(j.prompt) + j.most) // 8) for j in jobs)
        slots, pages, batch, sent, guess = rng.choice([8, 16]), largest + rng.choice([0, 3, 10, 200]), rng.choice([None, 3, 8]), [], rng.random() < 0.7
        for before in ([], others):
            engine = Engine(Stand(random.Random(1), 8, 8, 1, 64, trouble=0), guess=guess)
            engine.model.seconds = lambda n: 0.003
            if before:
                engine.reserve(24, 128, 400)
                engine.run(before)
            engine.reserve(slots, 128, pages)
            engine.model.sent.clear()
            engine.run(jobs, batch=batch)
            sent.append(engine.model.sent)
        assert sent[0] == sent[1], seed


def test_width() -> None:
    """How many rows a step gets: none for guesses that will not come true, and one for each that is worth its time."""
    model = SimpleNamespace(nbytes=1.5e9, widest=Model.widest)
    model.seconds = partial(Model.seconds, model)
    def width(texts: int, before: int = 0, slots: int = 32, idle: int = 0, gained: float = 100, **levels: float) -> int | None:
        """levels: guesses per text and step, by how likely they are (in 1 / LEVELS). gained: tokens they have brought, where they promised 100."""
        engine = Engine.__new__(Engine)
        engine.model, engine.slots, engine.rows, engine.idle, engine.hoped, engine.gained, engine.levels = model, slots, before, idle, 100, gained, np.zeros(LEVELS + 1)
        for level, count in levels.items():
            engine.levels[int(level[1:])] = count
        return engine._width(texts)

    assert width(32) is width(3) is width(32, _10=7) is width(32, idle=14) is None and width(32, idle=15) == width(32, idle=-1) == 32  # nothing to guess, or nothing worth it: only a look now and then
    assert width(32, _63=1) == width(32, _63=7) == 64 and width(1, _63=7) == 8 and width(4, _63=7) == 32 and width(8, slots=8, _63=7) == 48  # sure guesses, as far as there is room for them
    assert width(32, _63=0.5) == 48 and width(32, idle=3, _63=0.5) == 48
    assert all((width(texts, _63=share) or 0) // 8 % 2 == 0 for texts in range(9, 33) for share in (0.1, 0.4, 0.9))  # an odd number of groups of 8 is a waste
    assert width(8, gained=0, _63=7) is width(1, gained=0, _63=7) is None and width(8, slots=8, gained=90, _63=7) == 48  # guesses that look good, but are always wrong or nearly always right
    assert width(32, before=48, _63=0.51) == 48 and width(32, before=64, idle=-1) == 32 and width(9, before=8, idle=-1) == 16  # stays only where it is good enough


def test_goes_on(stand_in: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a stop the texts go on from where they were, also those that still had to wait when the next stop came."""
    monkeypatch.setattr(engine_module, "PAGE", 256)
    monkeypatch.setattr(beginnings, "COPY", 8)
    jobs = [Job(list(range(20)), 40) for _ in range(3)]  # they wait for their common beginning, which takes three passes
    engine = Engine(Stand(random.Random(1), 8, 64, 8, 8, trouble=0), guess=False)
    engine.model.seconds, engine.model.bad = lambda n: 0.02, {25, 27}  # one token per piece of work; 26 was on its way when 25 was stopped
    with pytest.warns(UserWarning, match="3 texts go on"):
        assert [r.tokens for r in engine.run(jobs)] == [expected(job, i)[0] for i, job in enumerate(jobs)]
    assert engine.model.stops == 2 and 3 * 40 <= engine.model.chosen <= 3 * (40 + Engine.AHEAD)


def test_gives_up(stand_in: None) -> None:
    """If macOS stops the GPU again and again, the call ends with that error, and the engine can still be used."""
    jobs = [Job([1, 2, 3], 5), Job([1, 2, 4], 5)]
    engine = Engine(Stand(random.Random(1), 8, 64, 8, 16, trouble=1))
    with pytest.warns(UserWarning, match="macOS has stopped"), pytest.raises(metal.Stopped):
        engine.run(jobs)
    assert engine.model.stops == Engine.CHANCES
    tidy(engine)
    engine.model.trouble = 0
    assert [r.tokens for r in engine.run(jobs)] == [expected(job, i)[0] for i, job in enumerate(jobs)]


def test_which_errors_can_be_repeated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first two are what macOS really said on this Mac."""
    for error, kind in (("Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)", metal.Stopped),
                        ("Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)", metal.GPUError),
                        ("Discarded (Innocent Victim of a GPU error)", metal.Stopped), ("program_source:3:1: error: unknown type name", metal.GPUError)):
        monkeypatch.setattr(metal, "core", lambda: SimpleNamespace(rg_error=lambda: error.encode()))
        with pytest.raises(metal.GPUError) as caught:
            metal._checked(-1)
        assert caught.type is kind


class Counted:
    """Stands in for memory that the GPU shares: it is never touched, so it takes none, but it is counted."""

    held = most = 0
    left = room = math.inf  # so many pieces of memory are still to be had, and so many bytes in total

    def __init__(self, size: int) -> None:
        self.bytes, self.id = np.frombuffer(mmap(-1, size), np.uint8), 0
        self.pointer = self.bytes.ctypes.data
        Counted.held += size
        Counted.most = max(Counted.most, Counted.held)

    def __del__(self) -> None:
        Counted.held -= self.bytes.nbytes

    @staticmethod
    def empty(shape: tuple[int, ...] | int, dtype: np.dtype | type = np.float32) -> metal.Buffer:
        shape = shape if isinstance(shape, tuple) else (shape,)
        size = max(16, math.prod(shape) * np.dtype(dtype).itemsize)
        Counted.left -= 1
        if Counted.left < 0 or Counted.held + size > Counted.room:
            raise MemoryError
        return metal.Buffer(Counted(size), 0, shape, dtype)


def in_real_sizes(name: str, bits: int, logs: bool, monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, int]:
    """An engine with the sizes of a real model, whose memory is only counted, and the bytes that do not depend on the texts."""
    monkeypatch.setattr(metal, "empty", Counted.empty)
    monkeypatch.setattr(metal, "drain", lambda: None)
    monkeypatch.setattr(model_module, "pack", lambda files, *tables, scale=None: Counted.empty((max(at + files.shape(n)[0] * (2 if spread else 1) for n, at, spread in tables), files.shape(tables[0][0])[1]), np.float16))
    gc.collect()  # what earlier tests have left
    before = Counted.held
    engine = Engine(Files(need(name)), slots=8, length=256, pages=8, history_bits=bits, logs=logs)
    return engine, Counted.held - before - engine.model.size(8, 256, 8)


@pytest.mark.parametrize("name, bits, logs", [("4B", 8, False), ("granite", 16, True)])
def test_reserve(name: str, bits: int, logs: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the sizes of the real models: reserve() takes as much as Model.size() says, and at no moment more. If it is cut
    short anywhere, even while it tidies up after an error, nothing of it can be used, and the next one is complete again."""
    engine, other = in_real_sizes(name, bits, logs, monkeypatch)
    m = engine.model
    off = lambda: Counted.held - other - m.size(m.slots, m.length, m.pages)  # what the estimate leaves out: small things
    tracemalloc.start()  # NumPy's own memory
    for slots, length, pages in ((8, 256, 1), (16, 2000, 9), (40, 8192, 500), (32, 24000, 125), (8, 131072, 512), (8, 256, 8)):
        Counted.most = 0
        tracemalloc.reset_peak()
        m.reserve(slots, length, pages)
        assert (m.slots, m.length, m.pages) == (slots, length, pages) and abs(off()) < 2**20 + 2**17 * slots and Counted.most - Counted.held < 2**27, off()
        assert tracemalloc.get_traced_memory()[1] < 2**24, tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rng, cut, begun, clean = random.Random(1), 0, 0, False
    for _ in range(300):
        m.reserve(8, 256, 1)
        engine.reserve(8, 256, 1)
        try:
            Counted.left = rng.choice([math.inf, rng.randrange(150)])
            with ctrl_c(rng.randrange(1500)):
                engine.reserve(16, 512, 20)
        except (MemoryError, KeyboardInterrupt) as error:
            cut, begun = cut + 1, begun + (m.slots == 0)
            assert (engine.slots, engine.pages) in ((0, 0), (8, 1)) and (m.slots, m.length, m.pages) in ((0, 0, 0), (8, 256, 1), (16, 512, 20))
            assert engine.slots <= m.slots
            clean = isinstance(error, MemoryError)
        if clean:  # and nobody has disturbed the tidying up
            assert Counted.held - other < 2**24 or gc.collect() and Counted.held - other < 2**24  # an error can hold on to what it has seen
        Counted.left, clean = math.inf, False
        engine.reserve(8, 512, 3, keep=False)
        assert (engine.slots, engine.pages) == (8, 3) and (m.slots, m.length, m.pages) in ((8, 512, 3), (16, 512, 20))
        assert abs(off()) < 2**22 or gc.collect() and abs(off()) < 2**22, off()
    print(f"cut short {cut} times, {begun} times with only a part of the memory")
    assert begun > 100


@pytest.mark.parametrize("name, bits, logs", [("4B", 8, False), ("granite", 16, True)])
def test_what_fits_in_real_sizes(name: str, bits: int, logs: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The plan of one call after the other, carried out with real sizes: a call may only fail for want of memory if not even
    the smallest number of texts fits."""
    engine, weights = in_real_sizes(name, bits, logs, monkeypatch)
    m, rng, chat, ended = engine.model, random.Random(3), Chat.__new__(Chat), Counter()
    chat.engine, chat.pages = engine, None
    monkeypatch.setattr(metal, "used", lambda: Counted.held)
    monkeypatch.setattr(memory, "room", lambda: Counted.room)
    monkeypatch.setattr(engine, "run", lambda jobs, batch, progress: batch)
    for case in range(300):
        chat.batch, longest = rng.choice([8, 32, 32]), rng.choice([300, 3000, 30000])
        jobs = [Job([rng.randrange(9)] * rng.randrange(1, longest), 500) for _ in range(rng.choice([1, 9, 32, 100]))]
        length, wanted = max(len(j.prompt) + j.most for j in jobs), min(chat.batch, len(jobs))
        texts = lambda n: m.size(n, length, max(-(-length // 256), n * sum(-(-(len(j.prompt) + j.most) // 256) for j in jobs) // len(jobs)))
        monkeypatch.setattr(Counted, "room", weights + 2**28 * rng.choice([1, 4, 8, 16, 48]))
        free = Counted.room - weights
        try:
            n = chat.run(jobs)
        except MemoryError:
            ended["none"] += 1
            assert (least := m.size(8, length, -(-length // 256))) > 0.85 * free, (case, least, free)
        else:
            ended["all" if n == wanted else "fewer"] += 1
            assert n == wanted or engine.slots >= n and texts(n + 16) > 0.85 * free, (case, n, wanted, texts(n + 16), free)
    print(dict(ended))
    assert min(ended[how] for how in ("all", "fewer", "none")) >= 10


def test_what_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """One call after the other: the texts must fit into the memory that is there, whatever earlier calls have needed."""
    rng = random.Random(2)
    alone, few, shared, last = 0, 0, 0, 0
    for case in range(400):
        slot, page, room = (2**20 * rng.choice(some) for some in ([0, 20, 55], [2, 8, 40], [500, 1000, 5000, 30000]))  # as in the real models
        model = SimpleNamespace(slots=8, length=256, pages=8, slot_size=slot, page_size=page, keep_logs=False, shape=SimpleNamespace(vocabulary=248320, kv_heads=8, head_dim=128, turn=128))
        model.size, model.widest = partial(Model.size, model), Model.widest
        held = lambda: model.size(model.slots, model.length, model.pages)
        monkeypatch.setattr(memory, "room", lambda: room)
        monkeypatch.setattr(metal, "used", lambda: held())

        def reserve(slots: int, length: int, pages: int, keep: bool) -> None:
            nonlocal alone, few, shared, last
            assert slots % 8 == 0
            last = slots
            new = [slots, length, pages]
            largest = max(-(-(len(j.prompt) + j.most) // 256) for j in jobs)
            assert length == max(len(j.prompt) + j.most for j in jobs) and pages >= largest and pages == (chat.pages or pages)
            if any(n > old for n, old in zip(new, (model.slots, model.length, model.pages))):
                model.slots, model.length, model.pages = map(max, new, (model.slots, model.length, model.pages)) if keep else new
                if held() > room * 0.9 or rng.random() < 0.1:  # sometimes another program is faster
                    assert held() <= room * 0.9 or model.size(8, length, chat.pages or largest) > room * 0.9, (case, new, held(), room)  # not even the smallest number of texts fits
                    model.slots = model.length = model.pages = 0
                    raise MemoryError
            alone, few, shared = alone + (pages < sum(largest for _ in jobs[: chat.batch])), few + (slots < min(chat.batch, len(jobs))), shared + (slots > chat.batch + 7)

        chat = Chat.__new__(Chat)
        chat.batch, chat.pages = rng.choice([1, 3, 7, 9, 32, 32, 32]), rng.choice([None, None, None, 300])
        chat.engine = SimpleNamespace(model=model, reserve=reserve, run=lambda jobs, batch, progress: batch)
        for _ in range(4):
            long, many = rng.choice([(200, [1, 9, 32, 100]), (1000, [1, 9, 32, 100]), (8000, [1, 9, 32, 100]), (70000, [1, 4])])
            jobs = [Job([rng.randrange(9)] * rng.randrange(1, long), rng.choice([1, 500])) for _ in range(rng.choice(many))]
            with suppress(MemoryError):
                texts, spare = chat.run(jobs), 8 * (len(jobs) > chat.batch and last > 8 and bool(common([j.prompt for j in jobs])))
                assert 1 <= texts <= min(chat.batch, len(jobs), last - spare)
    assert alone > 50 and few > 50 and shared > 50  # both ways of doing with less memory have been tried, and slots for what prompts have in common
