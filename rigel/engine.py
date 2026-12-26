"""Runs many texts at the same time and keeps the GPU busy.

  engine = Engine("path/to/model")
  results = engine.run([Job(prompt, most=8192, how=Sampling(0.6, 0.95, 20, penalty=1.5), stops={248046}) for prompt in prompts])
  results = engine.run([Job(prompt, asks=after(prompt, letters)) for prompt in prompts])  # only the scores of a few words

Each text gets a slot. New texts are read first; all texts that are ready then write together, step by step. When a text
ends, the next one takes its slot. The GPU chooses the tokens itself, so the next step is already queued while this
program looks at the last one. With few texts the GPU also guesses what comes next where a text repeats itself, and calculates
some of these guesses in the same step: if they are right, the text gets several tokens at once. Guesses never change what a text says,
apart from rounding (see 50_guess.metal). What several prompts have in common at their start is read only once: ten answers
to one prompt, or ten questions about one document, need little more reading than one.

Each text has its own random numbers, so what it writes does not depend on which other texts run next to it, except
through rounding: batches of different sizes take different routes through the GPU. That seldom matters with
history_bits=16. With the faster history_bits=8 a sampled text usually takes another turn at some point when the batch
changes, as it would with another seed. The same jobs with the same limits give the same texts, whatever the engine has
done before.

When several programs use the GPU, macOS sometimes throws a piece of work away so that the screen can go on. The engine
then says so, waits a moment and lets every text go on from the last token it has seen. What comes after that is again a
matter of rounding.
"""

from __future__ import annotations

import math
import time
import warnings
from collections import deque
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import metal
from .beginnings import common
from .layout import pad8
from .model import LEVELS, NEVER, PAGE, STEPS, Model
from .weights import Files

TOO_LARGE = "a number inside the model became too large for 16 bits. With --exact (in Python history_bits=16) rigel keeps fewer numbers in 16 bits. If that fails, too, this model cannot run here"


@dataclass(frozen=True)
class Sampling:
    """How the next token is chosen, in vLLM's order: penalty, temperature, top-k, top-p, draw."""

    temperature: float = 0.0  # 0 always takes the best token
    top_p: float = 1.0
    top_k: int = 0  # 0: all tokens; otherwise at most 64
    penalty: float = 0.0  # presence penalty: taken off the score of every token the text has already written

    def __post_init__(self) -> None:
        if not ((self.temperature == 0 or 1e-3 <= self.temperature < math.inf) and (0 if self.top_k else 0.1) < self.top_p <= 1 and self.top_k in range(65) and abs(self.penalty) <= 1000):
            raise ValueError(f"{self}: the temperature must be 0 or at least 0.001, top_p above 0 (above 0.1 without top_k) and at most 1, top_k from 0 to 64, the penalty at most 1000")


@dataclass
class Job:
    prompt: Sequence[int]
    most: int = 0  # tokens to write at most
    how: Sampling = Sampling()
    seed: tuple[int, int] | None = None  # of its random numbers; None: its place in the list of jobs
    stops: Collection[int] = ()  # tokens that end the text; they are part of the result
    counted: Collection[int] = ()  # tokens of the prompt that the penalty treats like written ones
    pause: int | None = None  # after this many tokens, `then` gets them and returns tokens to add before going on
    then: Callable[[list[int]], Sequence[int]] | None = None
    asks: Sequence[tuple[int, int]] = ()  # (position in the prompt, token): how likely is this token right after it?


def after(prompt: Sequence[int], tokens: Sequence[int]) -> list[tuple[int, int]]:
    """Asks for each of these tokens as the first one after the prompt."""
    return [(len(prompt) - 1, token) for token in tokens]


def inside(prompt: Sequence[int], start: int) -> list[tuple[int, int]]:
    """Asks for the prompt's own tokens from number `start` (at least 1) on, each after all that come before it."""
    return [(i - 1, prompt[i]) for i in range(start, len(prompt))]


@dataclass
class Result:
    tokens: list[int]
    finish: str  # "stop", "length" or, if there was nothing to write, "read"
    start: float  # when the first token was there, and the last (time.perf_counter)
    end: float
    answers: list[tuple[float, float]]  # score and log-probability for each of the job's asks
    logs: list[tuple[float, float]] | None = None  # with logs=True: log-probability of each written token (with the penalty) and entropy of the choice


class _Text:
    """A node that has a slot. `known` tokens are in the slot, `read` of them are in the model's memory; if they differ by
    one, the text can write. These counts include the steps that are still on their way, with one token each. Where the GPU
    has guessed right there are more, which shows only when a step is done."""

    def __init__(self, node: _Node, slot: int, room: int) -> None:
        self.node, self.slot, self.room = node, slot, room  # room: pages it may need in the end
        self.job = job = node.job
        self.first = len(job.prompt)
        self.known = self.sure = self.first + len(node.kept)  # sure: those this program has seen
        self.read = self.base = 0  # base: tokens in the complete recurrent state
        self.least = self.most = 0  # tokens that the steps on their way will add
        self.limit = self.first + min(job.most, job.pause if job.pause and len(node.kept) < job.pause else job.most)
        self.pages: list[int] = []  # texts with the same beginning share pages
        self.asks = deque(sorted(range(len(job.asks)), key=lambda i: job.asks[i][0]))  # those still to be sent
        self.answers = [(0.0, 0.0)] * len(job.asks)
        self.over = False


@dataclass(eq=False)
class _Node:
    """A job, or what several jobs have in common at their start. Such a beginning is read once, as a text of its own. Then
    each of `nexts` (jobs, or longer beginnings) gets a copy of it to go on from, and the last one takes over the original."""

    number: int  # of the job, or of the first one with this beginning
    job: Job
    kept: Sequence[int] = ()  # what it had written, and `logs` about it, when macOS stopped the GPU
    logs: np.ndarray | None = None
    start: float = 0.0  # when its first token was there
    nexts: list[_Node] = field(default_factory=list)
    source: _Node | None = None  # the beginning it goes on from
    left: int = 0  # how many of `nexts` have not started yet
    text: _Text | None = None


class Engine:
    AHEAD = 2  # submissions on their way at the same time
    CHANCES, REST = 10, 5.0  # how often a call starts anew at most when macOS stops the GPU, and seconds to wait before
    FEW = 8  # guess with so many texts at most: with more, those that repeat themselves end early and leave the others in small, slow groups
    LOOKING, BREAK = 1.09, 16  # how much longer a step takes that looks for guesses, and how rarely one does while that does not pay

    def __init__(self, source: Files | str | Path, *, slots: int = 32, length: int = 8192, pages: int | None = None, rows: int | None = None, history_bits: int = 8, logs: bool = False, guess: bool = True) -> None:
        """guess: guess ahead, see above. See Model for the other arguments."""
        self.model = Model(source, slots=slots, length=length, pages=pages, rows=rows, history_bits=history_bits, logs=logs)
        self.gpu_seconds, self.tokens_read = 0.0, 0  # so far: time the GPU has spent, tokens of prompts it has read
        self.slots, self.pages, self.guess = self.model.slots, self.model.pages, guess  # slots, pages: what may be used of them
        self._fresh()

    def reserve(self, slots: int, length: int, pages: int | None = None, keep: bool = True) -> None:
        """Makes sure that this many texts of this length fit. From now on no more slots and pages than that are used, even
        if there are more: how jobs run must not depend on what came before. pages: see Model.reserve. keep: if new memory
        is needed, make it large enough for earlier calls, too, because the next one may be like them."""
        m, slots, length = self.model, pad8(slots), pad8(length)
        pages = pages or slots * -(-length // PAGE)
        self.slots = self.pages = 0
        self._fresh()  # what an earlier call has left would hold on to its memory
        if slots > m.slots or length > m.length or pages > m.pages:
            try:
                m.reserve(*(map(max, (slots, length, pages), (m.slots, m.length, m.pages)) if keep else (slots, length, pages)))
            except BaseException:  # only a part of the memory is there
                m.release()
                raise
        self.slots, self.pages = slots, pages

    def _fresh(self) -> None:
        """Waits for the GPU and forgets all texts."""
        metal.drain()
        for work in (*self.model.passes, *self.model.plans):
            work.ticket = None  # one that has failed would raise its error again when its place is needed
        self.outside = False  # while a function runs that came with the jobs
        self.free_slots, self.free_pages = list(range(self.slots))[::-1], list(range(self.pages))[::-1]
        self.users = [0] * self.pages  # texts that use a page
        self.promised = 0  # pages that running texts may still ask for
        self.beginnings: list[_Node] = []  # those that have a slot, until the last text that goes on from it takes it over
        self.copies: tuple[list[tuple[int, int]], list[tuple[int, int]]] = [], []  # slots and pages to be copied before the next pass
        self.model.first.clear()
        self.sent = self.done = 0  # submissions
        self.cooling: deque[tuple[int, _Text]] = deque()  # ended texts whose memory the GPU may still be using
        self.flying: deque[tuple[metal.Ticket, list[tuple[_Text, int, int, int]], list[tuple[_Text, int]]]] = deque()
        self.levels, self.looks = np.zeros(LEVELS + 1), 0  # guesses of each level per text and step, on average; how often they were counted
        self.hoped = self.gained = 50.0  # tokens that guesses have promised, and brought; old ones count less and less
        self.rows, self.idle = 0, -1  # rows of the last step that guessed; submissions since then

    # ---------- Running jobs ----------

    def run(self, jobs: Sequence[Job], *, batch: int | None = None, progress: Callable[[int, int], None] | None = None, share: bool = True) -> list[Result]:
        """Runs all jobs, at most `batch` at the same time, and returns their results in the same order.
        progress(jobs done, tokens written) is called after every step. share: read common beginnings only once. They are
        kept in slots, too; if there are more slots than `batch`, they do not take the place of texts."""
        for job in jobs:  # all of them now, so that a mistake in the last one does not show after hours
            self._check(job)
        results: list[Result | None] = [None] * len(jobs)
        nodes, batch = [_Node(i, job) for i, job in enumerate(jobs)], min(batch or self.slots, self.slots)
        for chance in reversed(range(self.CHANCES)):
            self._fresh()  # the last call may have ended anywhere, for example by a second Ctrl-C in the last line of this
            try:
                self._run(nodes, results, batch, progress, share)
                return results
            except metal.Stopped as error:
                if not chance or self.outside:
                    raise
                metal.drain()
                nodes = [self._again(node) for node in nodes if not results[node.number]]
                warnings.warn(f"macOS has stopped the GPU's work ({error}). {len(nodes)} texts go on from where they were", stacklevel=2)
            finally:
                self._fresh()  # above all before anything is given back that the GPU still uses
            time.sleep(self.REST)

    def _outside(self, call: Callable, *args: object) -> object:
        """Calls a function that came with the jobs. An error in it ends the run, even if it is about the GPU: starting anew
        is only right for what the engine itself has sent."""
        self.outside = True
        answer = call(*args)
        self.outside = False
        return answer

    def _again(self, node: _Node) -> _Node:
        """The same job once more, with what it has written so far."""
        if node.text:
            written = slice(node.text.first, node.text.sure)
            node.kept = self.model.texts.np[node.text.slot, written].tolist()
            node.logs = self.model.logs and self.model.logs.np[node.text.slot, written].copy()
        return _Node(node.number, node.job, node.kept, node.logs, node.start)

    def _run(self, nodes: list[_Node], results: list[Result | None], batch: int, progress: Callable[[int, int], None] | None, share: bool) -> None:
        """Runs the jobs of these nodes and puts what they give into `results`."""
        done, written = len(results) - len(nodes), sum(len(r.tokens) for r in results if r) + sum(len(n.kept) for n in nodes)
        waiting, texts = self._plan(nodes, batch) if share else deque(nodes), []
        while waiting or texts:
            self._start(waiting, texts, batch)
            sent = self._send_reading(texts) or self._send_writing(texts)
            for text in [t for t in reversed(texts) if t.node.nexts and t.read == t.known]:  # the GPU knows this beginning now
                texts.remove(text)
                waiting.extendleft(reversed(text.node.nexts))
            if not sent and not self.flying:
                raise RuntimeError("no text can go on")  # cannot happen: _check has refused texts that are too long
            if not sent or len(self.flying) >= self.AHEAD:
                for text, count in self._collect():
                    written += count
                    if text.over:
                        texts.remove(text)
                        results[text.node.number] = text.result
                        done += 1
                if progress:
                    self._outside(progress, done, written)
        while self.flying:
            self._collect()

    def _check(self, job: Job) -> None:
        """Refuses a job that cannot run."""
        m, total = self.model, len(job.prompt) + job.most
        if not len(job.prompt) or total > m.length:
            raise ValueError(f"a prompt of {len(job.prompt)} tokens and {job.most} more do not fit; the longest text is {m.length} tokens")
        if job.most < 0 or not (job.most or job.asks) or any(not 0 <= at < len(job.prompt) for at, _ in job.asks):
            raise ValueError("a job must write or ask something, and it can only ask about places inside its prompt")
        if job.pause is not None and job.pause < 1:
            raise ValueError("a pause can only come after at least one token")
        if (need := -(-total // PAGE)) > self.pages:
            raise MemoryError(f"a text needs {need} attention pages, but there are only {self.pages}")
        for tokens in (job.prompt, job.counted, [token for _, token in job.asks]):
            self._known(tokens)

    def _plan(self, nodes: Sequence[_Node], batch: int) -> deque[_Node]:
        """What to start first. The rest follows as soon as the beginnings it goes on from have been read."""
        nodes, jobs = list(nodes), [node.job for node in nodes]
        self.largest = max((-(-(len(job.prompt) + job.most) // PAGE) for job in jobs), default=0)
        room = (self.pages - self.largest) * PAGE  # a longer beginning could not be kept beside the largest job
        most = [min(room, *([at for at, _ in job.asks] or [len(job.prompt) - 1])) for job in jobs]  # from here on each must read by itself
        full = batch == self.slots < len(jobs)  # then a beginning takes the place of a text, which slows down the writing
        for tokens, members in common([job.prompt[:n] for job, n in zip(jobs, most)], [full * job.most / batch for job in jobs]):
            nexts = sorted((nodes[m] for m in members), key=lambda n: n.number)
            nodes.append(_Node(nexts[0].number, Job(nexts[0].job.prompt[:tokens]), nexts=nexts, left=len(nexts)))
            for node in nexts:
                node.source = nodes[-1]
        return deque(sorted((n for n in nodes if not n.source), key=lambda n: n.number))

    def _start(self, waiting: deque[_Node], texts: list[_Text], batch: int) -> None:
        """Starts as many of the waiting texts as there is room for."""
        while waiting and len(texts) < batch:
            node = waiting[0]
            if text := self._admit(node):
                waiting.popleft()
                texts.append(text)
            elif node.nexts and not texts and not self.flying:  # nothing will make more room: who goes on from this beginning must read it, too
                waiting.popleft()
                waiting.extendleft(reversed(node.nexts))
                for n in node.nexts:
                    n.source = node.source
                if node.source:
                    node.source.left += len(node.nexts) - 1
            else:
                break
        if self.copies[0]:
            self.model.copy(*self.copies)
            self.copies = [], []

    def _admit(self, node: _Node) -> _Text | None:
        """Gives a text a slot, if there is one and if there are enough pages for the longest it can get."""
        m, job, source = self.model, node.job, node.source and node.source.text
        last = source is not None and node.source.left == 1  # it takes over the slot and the pages of its beginning
        pages = [] if not source else source.pages if last else source.pages[: source.known // PAGE]  # those it need not fill itself
        room = -(-(len(job.prompt) + job.most) // PAGE)
        more = room - len(pages)
        if not (self.free_slots or last) or more > len(self.free_pages) - self.promised:
            return None
        if node.nexts:  # a beginning must leave slots for the texts that come next, and enough pages for the largest job
            due = sum(b.left for b in self.beginnings if b.text.read < b.text.known)
            held = len({page for b in self.beginnings for page in b.text.pages}) + sum(b.text.room - len(b.text.pages) for b in self.beginnings)
            if due + 2 - last > len(self.free_slots) or held + more + self.largest > self.pages:
                return None
            self.beginnings.append(node)
        node.text = text = _Text(node, source.slot if last else self.free_slots.pop(), room)
        text.pages = list(pages)
        self.promised += more
        if not last:
            m.failed.np[text.slot] = NEVER
            m.table.np[text.slot, : len(pages)] = pages
            for page in pages:
                self.users[page] += 1
        if source:
            text.read = text.base = source.known
            node.source.left -= 1
            if last:
                self.beginnings.remove(node.source)
            else:
                self._grow(text, source.known)  # a page of its own for what does not fill one
                self.copies[0].append((source.slot, text.slot))
                self.copies[1].extend(zip(source.pages[len(pages) :], text.pages[len(pages) :]))
        m.texts.np[text.slot, : text.known] = [*job.prompt, *node.kept]  # the beginning, too: guesses look there
        m.last.np[text.slot] = text.known - 1
        m.seen.np[text.slot] = 0
        if m.logs:
            m.logs.np[text.slot] = np.nan  # stays so for tokens that `then` adds
            if node.kept:
                m.logs.np[text.slot, text.first : text.known] = node.logs
        self._count(text, [*job.counted, *node.kept])
        m.choices.np[text.slot] = (job.how.temperature, job.how.top_p, job.how.top_k, job.how.penalty, (node.number, 0) if job.seed is None else job.seed, 0, 0)
        return text

    def _known(self, tokens: Collection[int]) -> None:
        """Refuses tokens that the model does not have. For the GPU they would be addresses outside of its tables."""
        numbers = np.asarray(list(tokens))
        if numbers.size and (numbers.dtype.kind not in "iu" or numbers.min() < 0 or numbers.max() >= self.model.shape.vocabulary):
            raise ValueError(f"tokens must be whole numbers from 0 to {self.model.shape.vocabulary - 1}")

    def _grow(self, text: _Text, tokens: int) -> None:
        """Makes sure that the text has pages for its first `tokens` tokens."""
        while len(text.pages) * PAGE < tokens:
            page = self.free_pages.pop()
            self.model.table.np[text.slot, len(text.pages)] = page
            text.pages.append(page)
            self.users[page] = 1
            self.promised -= 1

    def _send_reading(self, texts: list[_Text]) -> bool:
        """One pass over tokens that are not in the model's memory yet."""
        parts, choose, reads, asks, asked, left = [], [], [], [], [], self.model.rows
        for text in texts:
            count = min(text.known - text.read, left)
            if text.over or not count or (count == 1 and text.read and not text.asks and text.job.most):
                continue  # a single token is read by the step that writes the next one, unless nothing is to be written
            self._grow(text, text.read + count)
            parts.append((text.slot, text.read, count, text.base))
            text.read += count
            self.tokens_read += count
            text.base = text.read
            left -= pad8(count)
            while text.asks and text.job.asks[text.asks[0]][0] < text.read:
                asked.append((text, text.asks.popleft()))
                asks.append((len(parts) - 1, *text.job.asks[asked[-1][1]]))
            if text.read == text.known:
                writes = text.known < text.limit
                if writes:
                    choose.append(len(parts) - 1)
                reads.append((text, text.limit, int(writes), int(writes)))
                text.known += writes
                text.least = text.most = int(writes)
        if parts:
            self._sent(self.model.read(parts, choose, asks, self.slots), reads, asked)
        return bool(parts)

    def _send_writing(self, texts: list[_Text]) -> bool:
        """The next token (or the next few) of all texts that are ready. The GPU lets a text that has reached its limit rest."""
        ready = [t for t in texts if not t.over and t.known - t.read == 1 and t.known < t.limit]
        if not ready:
            return False
        rows = self._width(len(ready)) if self.guess and len(ready) <= self.FEW else None
        steps = min(max(1, round(0.008 / self.model.seconds(rows or len(ready)))), 8, max(t.limit - t.known for t in ready))  # not too little work at once
        most = steps * (STEPS if rows else 1)
        for text in ready:
            text.least += steps
            text.most += most
            text.known = min(text.limit, text.sure + text.least)
            text.read = text.known - 1
            self._grow(text, min(text.limit, text.sure + text.most) - 1)
        ticket = self.model.write([(t.slot, t.base, t.limit) for t in ready], max(len(t.pages) for t in ready), steps, rows)
        self._sent(ticket, [(t, t.limit, steps, most) for t in ready])
        return True

    def _width(self, texts: int) -> int | None:
        """How many rows to calculate per step: as many as promise the most tokens per second. The best guesses come first, so
        each further row brings less, but costs as much as the one before. None: guessing is not worth looking for guesses.
        Then it is tried again from time to time, because texts change."""
        guesses = self.levels[:0:-1] * texts
        right = guesses * np.arange(LEVELS, 0, -1) / LEVELS * (self.gained + 1) / (self.hoped + 1)
        speed = lambda rows: (texts + np.interp(rows - texts, [0, *guesses.cumsum()], [0, *right.cumsum()])) / self.model.seconds(rows)
        most = self.model.widest(self.slots)  # not those of the model, which may have more slots from an earlier call
        best = max(range(most, pad8(texts) - 1, -8), key=speed)  # of two that are equally good the larger one
        if not pad8(texts) <= self.rows <= most or speed(best) > 1.02 * speed(self.rows):  # stay, if there is little to win
            self.rows = best
        self.idle = 0 if speed(self.rows) > texts / self.model.seconds(texts) * self.LOOKING else (self.idle + 1) % self.BREAK
        return None if self.idle else self.rows

    def _sent(self, ticket: metal.Ticket, news: list[tuple[_Text, int, int, int]], asked: list[tuple[_Text, int]] = []) -> None:
        """news: (text, its limit, how many tokens it gets at least, and at most)."""
        self.flying.append((ticket, news, asked))
        self.sent += 1

    def _collect(self) -> list[tuple[_Text, int]]:
        """Waits for the oldest submission and looks at its tokens. Returns the texts that got some, and how many."""
        ticket, news, asked = self.flying.popleft()
        seconds, out = ticket.wait(), []
        now = time.perf_counter()
        self.done += 1
        self.gpu_seconds += seconds
        for (text, i), answer in zip(asked, ticket.answers.np.tolist() if asked else ()):
            text.answers[i] = tuple(answer)
            if not math.isfinite(answer[1]):
                raise FloatingPointError(TOO_LARGE)
        for i, (text, limit, count, most) in enumerate(news):
            if text.over or text.limit != limit:  # it has ended or paused since, and got nothing from these steps that counts
                continue
            text.least, text.most, at = text.least - count, text.most - most, text.sure
            if ticket.places:
                count = int(ticket.places.np[i]) + 1 - at
            new = self.model.texts.np[text.slot, at : at + count].tolist()
            stop = next((i for i, token in enumerate(new) if token in text.job.stops or token < 0), None)
            read = at + (max(count - 1, 0) if stop is None else stop)  # so many tokens led to what counts; those after its end may fail
            if self.model.failed.np[text.slot] < read or stop is not None and new[stop] < 0:
                raise FloatingPointError(TOO_LARGE)
            if text.node.nexts:
                continue
            text.node.start, text.sure = text.node.start or now, at + count
            text.known = min(limit, text.sure + text.least)
            text.read = text.known - (count > 0)
            out.append((text, count if stop is None else stop + 1))
            if not count:
                self._end(text, at, "read", now)
            elif stop is not None:
                self._end(text, at + stop + 1, "stop", now)
            elif at + count == limit:
                self._at_limit(text, now)
        if news and news[0][3] > (steps := news[0][2]):  # it has guessed
            self.looks += 1
            self.levels += (ticket.levels.np / (len(news) * steps) - self.levels) * max(0.2, 1 / self.looks)
            self.hoped = 0.98 * self.hoped + ticket.levels.np[0] / LEVELS
            self.gained = 0.98 * self.gained + sum(max(count - steps, 0) for _, count in out)  # without what came after the end of a text
        while self.cooling and self.cooling[0][0] <= self.done:
            text = self.cooling.popleft()[1]
            self.free_slots.append(text.slot)
            for page in text.pages:
                self.users[page] -= 1
                if not self.users[page]:
                    self.free_pages.append(page)
            self.promised -= text.room - len(text.pages)
        return out

    def _at_limit(self, text: _Text, now: float) -> None:
        job, limit = text.job, text.first + text.job.most
        if text.limit == limit:
            return self._end(text, limit, "length", now)
        added = self._outside(lambda: list(job.then(self._written(text, text.known)))) if job.then else []
        if text.known + len(added) >= limit:  # no room left to write anything after it
            return self._end(text, text.known, "length", now)
        self._known(added)
        # Steps on their way may see `last` change, but a text at its limit gets no row from them, before the change or after it.
        self.model.texts.np[text.slot, text.known : text.known + len(added)] = added
        self._count(text, added)
        text.known = text.sure = text.known + len(added)
        self.model.last.np[text.slot] = text.known - 1
        text.limit, text.least, text.most = limit, 0, 0

    def _count(self, text: _Text, tokens: Collection[int]) -> None:
        """Marks tokens as written, for the penalty."""
        for token in map(int, tokens):  # a small NumPy number has no room for the shift
            self.model.seen.np[text.slot, token // 32] |= 1 << (token % 32)

    def _written(self, text: _Text, end: int) -> list[int]:
        return self.model.texts.np[text.slot, text.first : end].tolist()

    def _end(self, text: _Text, end: int, finish: str, now: float) -> None:
        text.over = True
        logs = [tuple(pair) for pair in self.model.logs.np[text.slot, text.first : end].tolist()] if self.model.logs else None
        text.result = Result(self._written(text, end), finish, text.node.start or now, now, text.answers, logs)
        self.cooling.append((self.sent, text))
