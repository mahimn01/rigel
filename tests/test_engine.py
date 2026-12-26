"""Checks the engine on the first 4 layers and 8,192 words of the real Qwen3.5-0.8B: stops, limits, added tokens, the
penalty, scores and memory must be handled correctly, and with the exact history texts must come out the same alone and
in a crowd. Read-only, 0.3 GB of memory and about two seconds of GPU time."""

import gc
import math
import time
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rigel import memory, metal
from rigel.engine import Engine, Job, Sampling, after, inside
from rigel.model import LEVELS, NEVER, Model
from rigel.weights import Files
from tests.make_reference import WORDS, clip, need
from tests.test_sample import CHOICE, reference
from tests.tiny import build

rng = np.random.default_rng(5)
PROMPTS = [rng.integers(0, WORDS, n).tolist() for n in (300, 1, 17, 8, 129, 64, 2, 700, 33, 5)]


def around(model: object, guess: bool = True) -> Engine:
    """An engine for a model that is there already."""
    engine = Engine.__new__(Engine)
    engine.model, engine.slots, engine.pages, engine.gpu_seconds, engine.tokens_read = model, model.slots, model.pages, 0.0, 0
    engine.guess = guess
    engine._fresh()
    return engine


def small(guess: bool = True, **settings: int) -> Engine:
    return around(Model(clip(Files(need("0.8B"))), rows=256, layers=4, **settings), guess)  # rows: long prompts take several passes


@pytest.fixture(scope="module", params=[16, 8], ids=["16-bit history", "8-bit history"])
def engine(request: pytest.FixtureRequest) -> Engine:
    return small(slots=8, length=1024, history_bits=request.param)


def tidy(engine: Engine) -> None:
    assert not engine.flying and not engine.cooling and engine.promised == 0 and not any(engine.users)
    assert not engine.beginnings and not engine.copies[0] and not engine.model.first
    assert sorted(engine.free_slots) == list(range(engine.slots)) and sorted(engine.free_pages) == list(range(engine.pages))


def near_ties(engine: Engine, job: Job, one: list[int], other: list[int]) -> int:
    """How often two versions of a text part. Each time both words must be able to win if each score is off by at most 0.01; then
    the text is written anew from the other version's word on, so that every word of that version is checked in the end."""
    how, times = job.how, 0
    choice = np.array([(how.temperature, how.top_p, how.top_k, how.penalty, job.seed, 0, 0)], CHOICE)[0]
    while one != other:
        n = next(i for i, (a, b) in enumerate(zip(one, other)) if a != b)
        text, noise = [*job.prompt, *one[:n]], np.random.default_rng(0)
        scores = np.array(engine.run([Job(text, asks=after(text, range(WORDS)))])[0].answers)[:, 0]
        scores[list({*job.counted, *one[:n]})] -= how.penalty
        drawn = {reference(scores + noise.uniform(-0.01, 0.01, WORDS), choice, len(text) - 1) for _ in range(300)}
        assert {one[n], other[n]} <= drawn, f"after {n} words: {one[n]} or {other[n]}, but only {drawn} can win"
        start = other[: n + 1]
        if job.pause == len(start):
            start += job.then(start)
        rest = Job([*job.prompt, *start], len(other) - len(start), how, job.seed, counted=[*job.counted, *start])
        if job.pause and job.pause > len(start):
            rest.pause, rest.then = job.pause - len(start), job.then
        one, times = start + (engine.run([rest])[0].tokens if rest.most else []), times + 1
    return times


@pytest.mark.parametrize("how", [Sampling(), Sampling(1.0, 0.95, 20, 1.5)])
def test_alone_and_in_a_crowd(engine: Engine, how: Sampling) -> None:
    jobs = [Job(p, 20 + 9 * i, how, seed=(7, i)) for i, p in enumerate(PROMPTS)]
    crowd, again = engine.run(jobs), engine.run(jobs)
    tidy(engine)
    some = [engine.run([job])[0] for job in jobs[::3]]
    tidy(engine)
    assert [len(r.tokens) for r in crowd] == [j.most for j in jobs] and all(r.finish == "length" for r in crowd)
    repeated = sum(a.tokens == b.tokens for a, b in zip(crowd, again))
    same = [a.tokens == b.tokens for a, b in zip(crowd[::3], some)]
    print(f"{how}: {repeated} of {len(jobs)} identical when repeated, {sum(same)} of {len(same)} when alone")
    assert repeated == len(jobs)
    if engine.model.history_bits == 16:
        assert sum(same) >= len(same) - 1  # a tie in the last bits may go the other way


@pytest.mark.parametrize("how", [Sampling(), Sampling(0.7, 0.95, 20, 1.5), Sampling(0.5)], ids=["best", "drawn", "drawn from all"])
def test_guesses(engine: Engine, how: Sampling) -> None:
    """Guessing ahead saves steps where texts repeat themselves, and changes no text: where one differs, both words must be possible."""
    phrase = PROMPTS[0][:40]
    prompts = [phrase * 3 + phrase[:i] for i in range(3, 40, 6)] + PROMPTS
    jobs = [Job(p, 150, how, seed=(9, i), stops={WORDS - 1}) for i, p in enumerate(prompts)]
    jobs[2].pause, jobs[2].then = 31, lambda tokens: phrase[:9]
    got, sent, write = [], [], engine.model.write
    for guess in (False, True, True):
        engine.guess, steps = guess, []
        engine.model.write = lambda turns, history, count, rows: steps.append(count) or write(turns, history, count, rows)
        got.append([r.tokens for r in engine.run(jobs)])
        sent.append(sum(steps))
        tidy(engine)
    del engine.model.write
    parted = [near_ties(engine, job, a, b) for job, a, b in zip(jobs, *got[:2])] if engine.model.history_bits == 16 else [a != b for a, b in zip(*got[:2])]
    print(f"{how}: {sent[0]} steps without guesses, {sent[1]} with them; {parted.count(0)} of {len(jobs)} texts identical, {sum(parted)} near ties in the others")
    assert got[1] == got[2] and sent[1] < sent[0] * (0.8 if how.temperature == 0 else 1)
    assert parted.count(0) >= len(jobs) * 0.7


def test_common_beginnings(engine: Engine) -> None:
    """Reading what several prompts have in common only once must not change what comes out. See also test_beginnings.py."""
    examples, drawn = PROMPTS[0], Sampling(1.0, 0.95)
    questions = [examples + rng.integers(0, WORDS, n).tolist() for n in (90, 300, 212)]  # the last one fills two pages exactly
    jobs = [Job(q, 40, drawn) for q in questions for _ in range(5)]  # five answers to each question
    jobs += [Job(q + e, asks=inside(q + e, len(q))) for q in questions[:2] for e in (PROMPTS[2], PROMPTS[3], PROMPTS[1])]  # which ending is the likeliest?
    jobs += [Job(examples, 9, asks=after(examples, [3])), Job(PROMPTS[7], 30, drawn), Job(PROMPTS[7] + [5], 30, drawn, pause=9, then=lambda tokens: [11, 12, 13])]
    jobs += [Job(questions[1], 5, asks=[(350, 7)]), Job(examples + PROMPTS[4], 30, Sampling(penalty=1000.0), counted=[4])]
    jobs = [replace(jobs[i], seed=(place, 0)) for place, i in enumerate(rng.permutation(len(jobs)))]
    read, got = [], []
    for share in (False, True, True):
        engine.tokens_read = 0
        got.append(engine.run(jobs, share=share))
        read.append(engine.tokens_read)
        tidy(engine)
    assert read[0] > 9000 and read[1] < 2100, read
    apart, together, again = got
    assert [r.finish for r in apart] == [r.finish for r in together] and [r.tokens for r in together] == [r.tokens for r in again]
    same = sum(a.tokens == b.tokens for a, b in zip(apart, together))
    off = max(abs(x - y) for a, b in zip(apart, together) for (_, x), (_, y) in zip(a.answers, b.answers))
    print(f"{read[0]} tokens read without sharing, {read[1]} with it; {same} of {len(jobs)} texts identical, log-probabilities at most {off:.4f} apart")
    if engine.model.history_bits == 16:
        ties = [near_ties(engine, job, a.tokens, b.tokens) for job, a, b in zip(jobs, apart, together)]  # where a text differs, both words must be possible
        assert ties.count(0) == same >= len(jobs) * 0.8 and off < 0.03


def test_stops_limits_and_added_tokens(engine: Engine) -> None:
    how, stops = Sampling(1.0, 1.0, 64), frozenset(range(0, WORDS, 9))
    seen: list[list[int]] = []

    def then(tokens: list[int]) -> list[int]:
        seen.append(tokens)
        return [11, 12, 13]

    jobs = [Job(p, 60, how, seed=(1, i)) for i, p in enumerate(PROMPTS)]
    for i in (0, 3, 4):
        jobs[i].stops = stops
    jobs[5].pause, jobs[5].then = 25, then
    jobs[6].pause, jobs[6].then = 58, then  # the three tokens do not leave room for another one
    jobs[7].pause, jobs[7].then = 10, lambda tokens: []
    got = engine.run(jobs)
    tidy(engine)
    for i in (0, 3, 4):
        at = next((n for n, token in enumerate(got[i].tokens) if token in stops), None)
        assert (at, got[i].finish) == ((len(got[i].tokens) - 1, "stop") if at is not None else (None, "length"))
    assert any(got[i].finish == "stop" for i in (0, 3, 4))
    assert got[5].tokens[25:28] == [11, 12, 13] and len(got[5].tokens) == 60
    assert len(got[6].tokens) == 58 and got[6].finish == "length"
    assert sorted(seen, key=len) == [got[5].tokens[:25], got[6].tokens]
    assert [len(got[i].tokens) for i in (1, 2, 7, 8, 9)] == [60] * 5


def test_penalty_on_counted_tokens(engine: Engine) -> None:
    """Tokens of the prompt that are said to be written already are penalised like written ones; others are not."""
    free = [r.tokens[0] for r in engine.run([Job(p, 1) for p in PROMPTS])]
    strict = Sampling(penalty=1000.0)
    assert [r.tokens[0] for r in engine.run([Job(p, 1, strict) for p in PROMPTS])] == free
    assert all(r.tokens[0] != t for r, t in zip(engine.run([Job(p, 1, strict, counted=[t]) for p, t in zip(PROMPTS, free)]), free))
    assert all(len(set(r.tokens)) == 40 for r in engine.run([Job(p, 40, strict) for p in PROMPTS]))
    tidy(engine)


def test_asks(engine: Engine) -> None:
    """Scores of given tokens: at the end or inside of a prompt, for jobs that write and for jobs that do not."""
    words = [5, WORDS - 1, 11, 5]
    jobs = [Job(p, 0 if i % 2 else 12, asks=after(p, words)) for i, p in enumerate(PROMPTS)]
    crowd = engine.run(jobs)
    tidy(engine)
    assert [(r.finish, len(r.tokens), len(r.answers)) for r in crowd] == [("read", 0, 4) if i % 2 else ("length", 12, 4) for i in range(len(jobs))]
    assert [r.tokens for r in crowd[::2]] == [r.tokens for r in engine.run([Job(p, 12) for p in PROMPTS[::2]])] or engine.model.history_bits == 8
    for r in crowd:
        assert r.answers[0] == r.answers[3] and all(log < 0 for _, log in r.answers)
        assert np.ptp([score - log for score, log in r.answers]) < 1e-4  # all share the same sum over the vocabulary

    # Every token of the text one by one, with the places given in any order: more than fit into one pass or one batch of scores.
    long = PROMPTS[7]
    order = rng.permutation(len(long) - 1)
    asks = [inside(long, 1)[i] for i in order]
    whole = engine.run([Job(long, asks=asks), *jobs])[0]
    tidy(engine)
    assert len(whole.answers) == len(long) - 1
    pieces = [engine.run([Job(long[: at + 1], asks=[(at, token)])])[0].answers[0][1] for at, token in asks[:12]]
    off = np.abs(np.array(pieces) - [log for _, log in whole.answers[:12]])
    print(f"a log-probability moves by {off.mean():.4f} on average and {off.max():.4f} at most when the text ends right there")
    assert off.max() < (0.03 if engine.model.history_bits == 16 else 0.3)

    # A pass takes 256 tokens, so that the last one of these is left over, with nothing to ask or to write after it.
    alone, longer = engine.run([Job(long[:256], asks=[(3, 5)])])[0], engine.run([Job(long[:257], asks=[(3, 5)])])[0]
    tidy(engine)
    assert longer.finish == "read" and longer.answers == alone.answers


def test_mistakes(engine: Engine) -> None:
    """A job that cannot run is refused before anything starts, and the engine can be used again."""
    good = Job(PROMPTS[2], 9)
    before = engine.run([good])[0].tokens
    for wrong in (Job([1, 2]), Job([1, 2], asks=[(2, 0)]), Job([], 3), Job([1, WORDS], 3), Job([-1], 3), Job([1.5], 3), Job([1], 3, counted=[WORDS]), Job([1], asks=[(0, WORDS)]),
                  Job([1], -1, asks=[(0, 0)]), Job([1], 3, pause=0), Job([1] * 1024, 1), Job([1], 9, pause=2, then=lambda tokens: [WORDS])):
        with pytest.raises(ValueError):
            engine.run([good, wrong])
        tidy(engine)
    for wrong in (dict(temperature=-1.0), dict(temperature=math.nan), dict(top_p=0.0), dict(top_p=1.1), dict(top_k=-1), dict(top_k=65), dict(top_k=1.5), dict(top_p=0.05), dict(penalty=math.inf), dict(penalty=-1e31)):
        with pytest.raises(ValueError):
            Sampling(**wrong)
    assert engine.run([good])[0].tokens == before


def test_logs() -> None:
    """The log-probabilities noted while writing are those one gets by asking for the finished text."""
    engine = small(slots=8, length=1024, history_bits=16, logs=True)
    jobs = [Job(p, 30, Sampling(1.0, 0.95, 20), seed=(3, i)) for i, p in enumerate(PROMPTS)]
    jobs[2].pause, jobs[2].then = 10, lambda tokens: [11, 12]
    wrote = engine.run(jobs)
    whole = [[*p, *r.tokens] for p, r in zip(PROMPTS, wrote)]
    asked = engine.run([Job(text, asks=inside(text, len(p))) for text, p in zip(whole, PROMPTS)])
    tidy(engine)
    noted, wanted = np.array([r.logs for r in wrote]), np.array([[log for _, log in r.answers] for r in asked])
    added = np.isnan(noted[..., 0])
    assert np.argwhere(added).tolist() == [[2, 10], [2, 11]]
    off = np.abs(noted[..., 0] - wanted)[~added]
    print(f"written and asked log-probabilities differ by {off.mean():.4f} on average, {off.max():.4f} at most")
    assert off.max() < 0.03 and (noted[..., 1][~added] > 0).all()


def test_memory_comes_back() -> None:
    """A model that is no longer used gives its memory back at once, and one that does not fit is refused."""
    before = metal.allocated()
    engine = small(slots=8, length=1024)
    first = engine.run([Job(PROMPTS[2], 5)])[0].tokens
    used = metal.allocated() - before
    with pytest.raises(MemoryError, match="do not fit"):
        engine.reserve(256, 65536)
    with pytest.raises(ValueError):  # half of the memory is missing now
        engine.run([Job(PROMPTS[2], 5)])
    engine.reserve(8, 1024)
    assert engine.run([Job(PROMPTS[2], 5)])[0].tokens == first
    del engine
    assert used > 2**27 and metal.allocated() - before < 2**24
    with pytest.raises(MemoryError, match="do not fit"):
        small(slots=256, length=65536)  # 20 GB of attention pages
    assert metal.allocated() - before < 2**24


def test_size() -> None:
    """What Model.size() says, and Chat plans with, is what each slot and each page really take, also after a failed reserve()."""
    engine = small(slots=8, length=1024, logs=True)
    with pytest.raises(MemoryError, match="do not fit"):
        engine.reserve(256, 65536)
    engine.reserve(16, 2000, 9)
    m = engine.model
    each = lambda buffers: sum(b.nbytes // b.shape[0] for b in buffers)
    texts, any_way = [m.texts, m.logs, *[b for b in (m.scores, m.matches, m.peaks, m.totals, m.parts) for _ in range(m.widest(1))]], m.size(0, 2000, 0)  # with rows for guesses
    assert (m.slots, m.length, m.pages) == (16, 2000, 9) and any_way == m.angles.nbytes
    assert m.size(1, 2000, 0) - any_way == each(texts) + each(b for mixer, *_ in m.layers for b in mixer.by_slot)
    assert m.size(0, 2000, 1) - any_way == each(b for mixer, *_ in m.layers for b in mixer.by_page) > 0


def test_an_interrupted_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C may come when work has just been sent and submit() has not returned yet. Then its ticket waits for the GPU
    before anything is given back, and nothing of it stays."""
    twice = "kernel void twice(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] *= 2; }"
    numbers, tape = metal.array(np.ones(2**22, np.float32)), metal.Tape()
    tape.step(metal.kernel("twice", twice), [numbers], threads=2**22, group=256)
    first = metal.submit(tape)
    first.wait()

    def interrupted(_: float) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as ctrl_c, pytest.raises(KeyboardInterrupt):
        ctrl_c.setattr(metal, "_checked", interrupted)
        metal.submit(tape, 50)  # about 5 ms of work
    gc.collect()
    assert (numbers.np == 2.0**51).all()
    with pytest.raises(metal.GPUError, match="no such submission"):
        metal._checked(metal.core().rg_wait(first.ident.value + 1))
    waiting = metal.submit(tape, 50)
    metal.drain()
    assert (numbers.np == 2.0**101).all()
    waiting.wait()


def test_few_pages(engine: Engine) -> None:
    """With too few pages for all, texts wait for others to finish."""
    engine.reserve(8, 1024, 5)
    got = engine.run([Job(p, 30) for p in PROMPTS])
    tidy(engine)
    assert all(len(r.tokens) == 30 for r in got)
    with pytest.raises(MemoryError):
        engine.reserve(8, 1024, 2)
        engine.run([Job(PROMPTS[7], 30)])
    engine.reserve(8, 1024)


@pytest.mark.parametrize("bits", [16, 8])
def test_numbers_that_are_too_large(tmp_path: Path, bits: int) -> None:
    """If the network fails for one token of a text, the whole text must fail, also when only attention connects them."""
    engine = Engine(build(tmp_path, need("granite")), slots=8, length=256, history_bits=bits)
    engine.model.embedding.np[640:704] = np.nan  # the words 640 to 703
    good, bad, every = [5, 6, 7, 8, 9, 10], [5, 6, 650, 8, 9, 10], frozenset(range(engine.model.shape.vocabulary))
    before = engine.run([Job(good, 5)])[0].tokens
    for job in (Job(bad, 5), Job(bad, 5, stops=every), Job(bad, asks=after(bad, [3])), Job(bad, asks=[(0, 3)]), Job([650], 9)):  # a stop must not hide it
        with pytest.raises(FloatingPointError):
            engine.run([job])
        tidy(engine)
    with pytest.raises(FloatingPointError):  # in what several prompts have in common, and then in what comes after it
        engine.run([Job(bad * 30 + [n], 5) for n in range(5)])
    with pytest.raises(FloatingPointError):
        engine.run([Job(good * 30 + [n, 7], 5) for n in range(646, 636, -1)])
    tidy(engine)
    # A text may end with such a word: only the steps that were already on their way have read it.
    last = engine.run([Job(good, 9, Sampling(penalty=1000.0), counted=every - {650}, stops={650})])[0]
    assert (last.tokens, last.finish) == ([650], "stop")
    assert engine.run([Job(good, 5)])[0].tokens == before


@pytest.mark.parametrize("stop, failed, fine", [(7, 2, True), (7, 1, False), (8, 2, False), (8, NEVER, False)])
def test_an_ended_text_may_break(stop: int, failed: int, fine: bool) -> None:
    """What the network makes of a text's last word, and of what comes after it, does not count. A failure before it does."""
    text = SimpleNamespace(slot=0, over=False, sure=1, limit=9, least=3, most=3, job=SimpleNamespace(stops={stop}), node=SimpleNamespace(nexts=[], start=0.0))
    engine = around(SimpleNamespace(slots=0, pages=0, first=[], passes=[], plans=[], texts=SimpleNamespace(np=np.array([[1, 5, 7, -1]])), failed=SimpleNamespace(np=[failed])))
    engine._end = lambda text, end, finish, now: ended.append((end, finish))
    ended: list[tuple[int, str]] = []
    engine.flying.append((SimpleNamespace(wait=lambda: 0.1, answers=None, places=None), [(text, 9, 3, 3)], []))
    if fine:
        assert engine._collect() == [(text, 2)] and ended == [(3, "stop")]
    else:
        with pytest.raises(FloatingPointError):
            engine._collect()


def test_only_what_counts_is_a_gain() -> None:
    """Two steps have brought a text eight tokens. If it has ended before that, right guesses behind its end have gained nothing."""
    for stop, gained in ((99, 6), (4, 2), (1, 0)):
        text = SimpleNamespace(slot=0, over=False, sure=1, limit=99, least=2, most=16, job=SimpleNamespace(stops={stop}), node=SimpleNamespace(nexts=[], start=0.0))
        engine = around(SimpleNamespace(slots=0, pages=0, first=[], passes=[], plans=[], texts=SimpleNamespace(np=np.arange(20)[None]), failed=SimpleNamespace(np=[99])))
        engine._end = lambda text, end, finish, now: None
        levels = np.zeros(LEVELS + 1)
        levels[0] = 5 * LEVELS
        engine.flying.append((SimpleNamespace(wait=lambda: 0.1, answers=None, places=SimpleNamespace(np=np.array([8])), levels=SimpleNamespace(np=levels)), [(text, 99, 2, 16)], []))
        engine._collect()
        assert (engine.hoped, engine.gained) == (0.98 * 50 + 5, 0.98 * 50 + gained)


def test_a_failed_submission_is_over(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """If the GPU fails, the run ends with an error, and the next one does not hear of it again."""

    def fail(*_: object) -> None:
        raise metal.GPUError("the GPU gave up")

    before = engine.run([Job(PROMPTS[2], 9)])[0].tokens
    with monkeypatch.context() as broken, pytest.raises(metal.GPUError):
        broken.setattr(metal.Ticket, "wait", fail)
        engine.run([Job(PROMPTS[2], 9)])
    for work in (*engine.model.passes, *engine.model.plans):
        work.ticket = SimpleNamespace(wait=fail)  # as a failed one does, however often it is asked
    assert [engine.run([Job(PROMPTS[2], 9)])[0].tokens for _ in range(4)] == [before] * 4
    tidy(engine)
    with pytest.raises(metal.GPUError):
        metal.submit(metal.Tape(), queue=-1)


def test_stopped(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    """When macOS throws work away, texts go on from their last token, whatever is left in the memory. See also test_beginnings.py."""
    jobs = [Job(p, 40, Sampling(1.0, 0.95, 20, 1.5), seed=(2, i)) for i, p in enumerate(PROMPTS)]
    jobs[5].pause, jobs[5].then = 25, lambda tokens: [11, 12, 13]
    before, wait, waits, spoiled, rng = engine.run(jobs), metal.Ticket.wait, count(), [], np.random.default_rng(0)

    def sometimes(ticket: metal.Ticket) -> float:
        if next(waits) in (4, 12):
            raise metal.Stopped("the screen had to wait")
        return wait(ticket)

    def spoil(seconds: float) -> None:
        spoiled.append(seconds)
        for mixer, *_ in engine.model.layers:
            for b in mixer.by_slot:
                b.view((b.nbytes // 2,), np.float16).np[:] = np.nan
            for b in mixer.by_page:  # finite numbers only: attention_keep files no others, and macOS cannot leave any there
                b.view((b.nbytes,), np.uint8).np[:] = rng.integers(0, 0x58, b.nbytes, np.uint8)  # up to 128 as float16

    monkeypatch.setattr(metal.Ticket, "wait", sometimes)
    monkeypatch.setattr(time, "sleep", spoil)
    with pytest.warns(UserWarning, match="macOS has stopped"):
        again = engine.run(jobs)
    tidy(engine)
    monkeypatch.undo()
    assert spoiled == [Engine.REST] * 2 and [(len(r.tokens), r.finish) for r in again] == [(40, "length")] * len(jobs)
    parted = [near_ties(engine, job, a.tokens, b.tokens) for job, a, b in zip(jobs, before, again)]  # reading a token and writing it round differently
    print(f"{parted.count(0)} of {len(jobs)} texts identical after two stops, {sum(parted)} near ties in the others")
    assert parted.count(0) >= len(jobs) // 2


def test_many_small_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Memory asked for in small pieces counts like a large one."""
    monkeypatch.setattr(memory, "room", lambda: 2**29 + 2**28)
    kept = []
    with pytest.raises(MemoryError):
        for _ in range(64):
            kept.append(metal.empty(2**25, np.uint8))  # never touched, so it takes no real memory
    assert 8 <= len(kept) <= 26
