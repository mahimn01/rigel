"""A language model on the GPU: its weights, the memory of the texts it works on, and the recorded steps.

A "slot" is the memory of one text: its tokens, the state of the recurrent layers and the pages of the attention
layers. Every pass works on rows; a row is one token of one slot.
  read()   many tokens per text: the prompt
  write()  the next token of each text, chosen on the GPU, and those after it that the GPU has guessed right
  copy()   lets a second text go on from where one that has only been read stands
This file knows nothing about jobs, free slots or stop tokens; see engine.py for that.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import metal
from .layout import pad8
from .weights import Files, Shape, pack

PAGE, RING, FOLDED, LONGEST, STEPS, LEVELS = 256, 16, 64, 32, 8, 64  # as in the kernels
NEVER = 2**31 - 1
CHOICE = np.dtype([("heat", "f4"), ("top_p", "f4"), ("top_k", "i4"), ("penalty", "f4"), ("seed", "u4", 2), ("forced", "i4"), ("unused", "i4")])


# How often the token that followed a match of 1, 2, 3... tokens is right again. Measured with bench/guess.py --rates, on what
# Qwen3.5-0.8B has written for programming tasks.
RIGHT = np.interp(range(LONGEST + STEPS), (0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32), (0, 0.31, 0.49, 0.57, 0.63, 0.69, 0.75, 0.79, 0.81, 0.855, 0.88, 0.985))


def _chances() -> np.ndarray:
    """[size of the match][number of the guess]: how likely it is that this guess and all before it are right, in steps of 1/64.
    Each right guess makes the match one token longer."""
    out = np.zeros((LONGEST + 1, STEPS))
    for n in range(1, STEPS):
        out[1:, n] = (out[1:, n - 1] if n > 1 else 1) * RIGHT[n : n + LONGEST]
    return np.round(out * LEVELS).astype(np.uint8)


def _fixed(*values: int | float) -> bytes:
    """Constants for a kernel: whole numbers as int32, others as float32."""
    return b"".join(np.array(v, np.float32 if isinstance(v, float) else np.int32).tobytes() for v in values)


class Recurrent:
    """Weights and state of one recurrent layer."""

    def __init__(self, model: "Model", number: int, files: Files, name: str, scale: metal.Buffer) -> None:
        s = model.shape
        self.channels, self.value = (2 * s.key_heads + s.value_heads) * 128, s.value_heads * 128
        gates = self.channels + self.value
        self.enter = pack(files, (f"{name}in_proj_qkv.weight", 0, 0), (f"{name}in_proj_z.weight", self.channels, 0),
                                (f"{name}in_proj_b.weight", gates, 0), (f"{name}in_proj_a.weight", gates + s.value_heads, 0), scale=scale)
        self.leave = pack(files, (f"{name}out_proj.weight", 0, 0))
        self.conv = metal.array(files.small(f"{name}conv1d.weight").reshape(-1, 4))
        self.decay = metal.array(np.stack([-np.exp(files.small(f"{name}A_log")), files.small(f"{name}dt_bias")], 1))
        self.scale = metal.array(files.small(f"{name}norm.weight"))
        self.fixed = _fixed(s.key_heads, s.value_heads, self.enter.shape[0] // 8, number, s.eps)

    def reserve(self, model: "Model", slots: int, pages: int) -> None:
        heads = (slots, model.shape.value_heads)
        self.by_slot = (metal.empty((slots, RING, self.channels), np.float16),  # last inputs of the convolution
                        metal.empty((*heads, 128 * 128), np.float16 if model.history_bits == 8 else np.float32),  # state
                        metal.empty((*heads, RING, 256)), metal.empty((*heads, RING)), metal.empty(heads, np.int32))  # changes that wait for it, their weights, and tokens that are in it


class Attention:
    """Weights and pages of one attention layer."""

    def __init__(self, model: "Model", files: Files, name: str, scale: metal.Buffer) -> None:
        s = model.shape
        queries, kv = s.heads * s.head_dim * (2 if s.qwen else 1), s.kv_heads * s.head_dim
        self.value = s.heads * s.head_dim
        self.enter = pack(files, (f"{name}q_proj.weight", 0, 0), (f"{name}k_proj.weight", queries, 0), (f"{name}v_proj.weight", queries + kv, 0), scale=scale)
        self.leave = pack(files, (f"{name}o_proj.weight", 0, 0))
        self.query_scale, self.key_scale = (metal.array(files.norm(f"{name}{n}_norm.weight", True) if s.qwen else np.ones(s.head_dim, np.float32)) for n in "qk")

    def reserve(self, model: "Model", slots: int, pages: int) -> None:
        shape = (pages, model.shape.kv_heads, PAGE * model.shape.head_dim * (9 if model.history_bits == 8 else 16) // 8)
        self.by_page = metal.empty(shape, np.uint8), metal.empty(shape, np.uint8)  # keys and values


class Pass:
    """The lists that one reading pass works from. There are a few of them, so that the next pass can be prepared while
    the GPU is still busy with the last one."""

    def __init__(self, rows: int, slots: int) -> None:
        self.rows, self.segments = metal.empty((rows + 128, 3), np.int32), metal.empty((rows // 8, 5), np.int32)
        self.lasts, self.ends, self.settled = metal.empty(slots + 8, np.int32), metal.empty((slots + 8, 3), np.int32), metal.empty((slots + 8, 5), np.int32)
        self.ticket: metal.Ticket | None = None


class Plan:
    """The list of texts that some writing steps go on with, and where these texts end afterwards. There are a few, too."""

    def __init__(self, slots: int) -> None:
        self.turns, self.places, self.levels = metal.empty((slots, 3), np.int32), metal.empty(slots, np.int32), metal.empty(LEVELS + 1, np.int32)
        self.ticket: metal.Ticket | None = None
        self.tapes: tuple[metal.Tape, metal.Tape] | None = None

    def around(self, model: "Model") -> tuple[metal.Tape, metal.Tape]:
        """What comes before the steps, and after them."""
        if not self.tapes:
            first, last = metal.Tape(), metal.Tape()
            first.step(metal.kernel("set_turns"), [self.turns, model.turns, model.tally], (model.slots,), threads=1, group=1)
            last.step(metal.kernel("report"), [self.turns, model.last, model.tally, self.places, self.levels], (model.slots,), threads=1, group=1)
            self.tapes = first, last
        return self.tapes


class Model:
    def __init__(self, source: Files | str | Path, *, slots: int = 32, length: int = 8192, pages: int | None = None, rows: int | None = None, layers: int | None = None, history_bits: int = 8, logs: bool = False) -> None:
        """source: a model folder or a model that is already loaded (see weights.py). slots, length, pages: see reserve().
        rows: most tokens per reading pass. layers: use only the first few (for tests). history_bits: 16 stores the keys
        and values of the attention layers exactly and the state of the recurrent layers in 32 bits; 8 stores both in half
        the memory, which is faster. logs: also keep the log-probability of every written token and the entropy of the choice."""
        files = source if isinstance(source, Files) else Files(Path(source).expanduser())
        self.shape = s = Shape.of(files.config)
        self.rows = pad8(rows or (2048 if s.width < 2048 else 512))  # a pass should not block the screen for long

        self.layers: list[tuple[Recurrent | Attention, metal.Buffer, metal.Buffer]] = []  # mixer, feed-forward in and out
        for i, kind in enumerate(s.kinds[:layers]):
            name = f"layers.{i}."
            first, second = (metal.array(files.norm(f"{name}{n}_layernorm.weight", s.qwen)) for n in ("input", "post_attention"))
            mixer = Recurrent(self, i, files, f"{name}linear_attn.", first) if kind == "recurrent" else Attention(self, files, f"{name}self_attn.", first)
            self.layers.append((mixer, pack(files, (f"{name}mlp.gate_proj.weight", 0, 1), (f"{name}mlp.up_proj.weight", 0, 2), scale=second),
                                pack(files, (f"{name}mlp.down_proj.weight", 0, 0))))
        self.final_scale = metal.array(files.norm("norm.weight", s.qwen))
        self.head = pack(files, ("embed_tokens.weight" if s.tied else "lm_head.weight", 0, 0), scale=self.final_scale)
        shared = s.tied and np.abs(self.final_scale.np).min() > 1e-3  # looking up a word divides by this scale
        self.embedding = self.head if shared else pack(files, ("embed_tokens.weight", 0, 0))
        self.embedding_scale = self.final_scale if shared else metal.array(np.full(s.width, 1 / FOLDED, np.float32))
        if history_bits not in (8, 16):
            raise ValueError("the history is stored in 8 or 16 bits")
        self.history_bits, self.keep_logs = history_bits, logs
        self.nbytes = sum(b.nbytes for mixer, up, down in self.layers for b in (mixer.enter, mixer.leave, up, down)) + self.head.nbytes
        self.settings = dict(A_DIM=s.head_dim, A_TURN=s.turn, A_NORM=s.qwen, A_GATE=s.qwen, A_SMALL=history_bits == 8)
        self.reserve(slots, length, pages)
        self.slot_size, self.page_size = (sum(b.nbytes // b.shape[0] for m, *_ in self.layers for b in getattr(m, kind, ())) for kind in ("by_slot", "by_page"))

    def size(self, slots: int, length: int, pages: int) -> int:
        """About how many bytes reserve() takes for this."""
        s = self.shape
        text, scores = length * (12 if self.keep_logs else 4), 4 * s.vocabulary
        found = 16 * s.kv_heads * -(-length // PAGE) * (PAGE + s.head_dim + 2)  # by attention_match and attention_read
        return slots * (self.slot_size + text) + self.widest(slots) * (scores + found) + pages * self.page_size + 4 * (length + 8) * s.turn

    @staticmethod
    def widest(slots: int) -> int:
        """Most rows of a writing step: one for each text, and at least 32 for guesses."""
        return min(slots * STEPS, (slots + 47) // 16 * 16)

    def reserve(self, slots: int, length: int, pages: int | None = None) -> None:
        """Makes room for texts and forgets all there were. slots: texts held at the same time. length: most tokens per
        text. pages: attention pages of 256 tokens for all texts together (default: enough for all at full length)."""
        s = self.shape
        self.release()  # first, because the old and the new memory may not fit side by side
        slots, length = pad8(slots), pad8(length)
        self.places = -(-length // PAGE)
        pages = pages or slots * self.places
        for mixer, *_ in self.layers:
            mixer.reserve(self, slots, pages)

        # The texts, and how to go on with each of them.
        self.texts = metal.empty((slots, length), np.int32)
        self.logs = metal.empty((slots, length, 2)) if self.keep_logs else None
        self.choices = metal.empty(slots, CHOICE)
        self.seen = metal.empty((slots, s.vocabulary // 32), np.uint32)
        self.table = metal.empty((slots, self.places), np.int32)
        self.last = metal.empty(slots, np.int32)  # position of the last token
        self.failed = metal.array(np.full(slots, NEVER, np.int32))  # position of the first token for which a number became too large for 16 bits
        self.angles, speeds = metal.empty((length + 8, s.turn // 2, 2)), s.theta ** (-np.arange(0, s.turn, 2) / s.turn)
        for first in range(0, length + 8, PAGE):  # in small parts, because the exact numbers take ten times the memory
            angle = np.arange(first, min(first + PAGE, length + 8))[:, None] * speeds
            self.angles.np[first : first + PAGE] = np.stack([np.cos(angle), np.sin(angle)], -1)

        # What the rows of a pass are, and the numbers that travel through the network. The margin of 128 rows is for
        # steps that always work on whole groups of rows.
        wide = self.widest(slots)
        room = max(self.rows, wide) + 128
        self.passes = [Pass(self.rows, slots) for _ in range(3)]
        self.plans = [Plan(slots) for _ in range(4)]
        self.turns, self.found = metal.empty((slots, 3), np.int32), metal.empty((slots, 2), np.int32)
        self.writing, self.parts_of, self.chances = metal.empty((wide + 128, 3), np.int32), metal.empty((slots, 5), np.int32), metal.array(_chances())
        self.chosen, self.tally = metal.empty(wide + 8, np.int32), metal.empty(LEVELS + 1, np.int32)
        self.h, self.picked = (metal.empty((n, s.width), np.float16) for n in (room, slots + 8))
        self.entered = metal.empty((room, max(m.enter.shape[0] for m, *_ in self.layers)), np.float16)
        self.mixed = metal.empty((room, max(m.value for m, *_ in self.layers)), np.float16)
        self.inner = metal.empty((room, s.mlp), np.float16)
        self.scores = metal.empty((wide + 8, s.vocabulary))
        self.tops = metal.array(np.full((wide + 8, -(-s.vocabulary // (64 * 512)) * 512), -2e30, np.float32))
        self.sums = metal.empty((wide + 8, 2))
        self.nobody, self.plain = metal.empty((slots + 8, 3), np.int32), metal.empty(1, CHOICE)  # rows without a penalty
        most = (wide, s.kv_heads, self.places)
        self.matches, self.peaks, self.totals = metal.empty((*most, 4, PAGE)), metal.empty((*most, 4)), metal.empty((*most, 4))
        self.parts = metal.empty((*most, s.head_dim, 4))
        self.slots, self.length, self.pages = slots, length, pages  # last: if something has gone wrong before, nothing can be used

    def release(self) -> None:
        """Waits for the GPU and gives the memory of the texts back. The next text needs a reserve() first."""
        self.slots = self.length = self.pages = 0
        metal.drain()
        self.passes, self.plans = [], []
        self.texts = self.logs = self.angles = self.scores = self.matches = self.parts = None  # and other small things, when reserve() replaces them
        self.writers: dict[tuple[int, int, int, bool], metal.Tape] = {}  # tapes keep the memory alive that they use
        self.first: list[metal.Tape] = []  # to be run in front of the next pass
        for mixer, *_ in self.layers:
            mixer.by_slot = mixer.by_page = ()

    # ---------- Recording ----------

    def _dense(self, tape: metal.Tape, x: metal.Buffer, table: metal.Buffer, y: metal.Buffer, lines: int, norm: bool = False, add: bool = False, glu: bool = False) -> None:
        """y = x * table, for `lines` x 8 rows. norm: normalise x first. add: plus what is in y already. glu: silu(gate) * value."""
        inputs, outputs = table.shape[1] // 8, table.shape[0] // (16 if glu else 8)
        r, c, split, groups = how = share(lines, table.shape[0] // 64, inputs)
        tape.step(metal.kernel(f"dense_{r}{c}", D_SPLIT=split, D_NORM=norm, D_ADD=add, D_GLU=glu, D_HEAD=False), [x, table, y, y, *[y] * 5],
                  (inputs, outputs, lines, float(self.shape.eps), 0), **spread(how, lines, table.shape[0]))

    def _body(self, tape: metal.Tape, rows: metal.Buffer, n: int, segments: metal.Buffer, texts: int, history: int, most: int = 0) -> None:
        """All layers for n rows, which belong to `texts` segments. most: rows per text when writing, 0 when reading."""
        s, lines = self.shape, -(-n // 8)
        tape.step(metal.kernel("embed"), [self.embedding, self.texts, rows, self.h, self.embedding_scale], (n, s.width // 8, self.length), groups=(s.width // 8, lines), group=32)
        for mixer, up, down in self.layers:
            self._dense(tape, self.h, mixer.enter, self.entered, lines, norm=True)
            if isinstance(mixer, Recurrent):
                self._recurrent(tape, mixer, segments, texts, most)
            else:
                self._attention(tape, mixer, rows, n, most, history)
            self._dense(tape, self.mixed, mixer.leave, self.h, lines, add=True)
            self._dense(tape, self.h, up, self.inner, lines, norm=True, glu=True)
            self._dense(tape, self.inner, down, self.h, lines, add=True)

    def _recurrent(self, tape: metal.Tape, m: Recurrent, segments: metal.Buffer, texts: int, most: int) -> None:
        shared = [m.conv, m.decay, m.scale, *m.by_slot, self.mixed]
        if most:
            tape.step(metal.kernel("gdn_step", G_MOST=most, G_SMALL=self.history_bits == 8), [self.entered, segments, *shared], m.fixed, groups=(texts, self.shape.value_heads), group=128, scratch=4 * (404 * most + 8 * most**2))
            return
        tape.step(metal.kernel("gdn_scan", G_SMALL=self.history_bits == 8), [self.entered, segments, *shared], m.fixed, groups=(texts, self.shape.value_heads), group=512, scratch=17920)
        tape.step(metal.kernel("gdn_keep"), [self.entered, segments, m.by_slot[0]], m.fixed, threads=(texts, m.channels), group=(1, 32))

    def _attention(self, tape: metal.Tape, m: Attention, rows: metal.Buffer, n: int, most: int, history: int) -> None:
        s, (keys, values) = self.shape, m.by_page
        fixed = _fixed(s.heads, m.enter.shape[0] // 8, self.places, history, float(s.scale), float(s.eps))
        run = lambda name, buffers, **size: tape.step(metal.kernel(name, **self.settings, A_MIXED=most > 1), buffers, fixed, **size)
        run("attention_keep", [self.entered, rows, self.table, self.angles, m.key_scale, keys, values, self.failed], groups=(n, s.kv_heads), group=32)
        if most != 1:
            run("attention_scan", [self.entered, rows, self.table, self.angles, m.query_scale, keys, values, self.mixed], groups=(-(-n // 8), s.kv_heads), group=512, scratch=26624)
        if not most:
            return
        grid = (n, s.kv_heads, history)
        run("attention_match", [self.entered, rows, self.table, self.angles, m.query_scale, keys, self.matches, self.peaks], groups=grid, group=256, scratch=4256, barrier=most == 1)
        run("attention_read", [rows, self.table, values, self.matches, self.peaks, self.parts, self.totals], groups=grid, group=256, scratch=4128)
        run("attention_merge", [self.entered, rows, self.parts, self.totals, self.mixed], threads=(n, s.kv_heads, s.head_dim), group=(1, 1, 32))

    def _score(self, tape: metal.Tape, x: metal.Buffer, rows: metal.Buffer, choices: metal.Buffer, n: int) -> tuple[int, int]:
        """The scores of all words after each row of x, the output of the last layer. Returns the sizes the next steps need."""
        s, lines = self.shape, -(-n // 8)
        blocks, room = s.vocabulary // 64, self.tops.shape[1]
        how = (2, 8, False, 2 if lines % 4 == 0 else 1) if lines % 2 == 0 else (1, 8, False, 4)
        tape.step(metal.kernel(f"dense_{how[0]}8", D_SPLIT=False, D_NORM=True, D_ADD=False, D_GLU=False, D_HEAD=True),
                  [x, self.head, x, x, self.scores, self.tops, rows, choices, self.seen], (s.width // 8, blocks * 8, lines, float(s.eps), room), **spread(how, lines, s.vocabulary))
        return blocks, room

    def _choose(self, tape: metal.Tape, x: metal.Buffer, rows: metal.Buffer, n: int, segments: metal.Buffer, texts: int, guesses: bool = False) -> None:
        """The next token of each row, and those that count for each segment. guesses: a segment may have more than one row."""
        blocks, room = self._score(tape, x, rows, self.choices, n)
        if guesses:
            tape.step(metal.kernel("amend"), [self.scores, self.tops, rows, self.choices, self.seen, self.texts], (blocks, room, self.length), groups=n, group=32)
        if self.logs:
            tape.step(metal.kernel("measure"), [self.scores, self.tops, self.sums], (blocks, room), groups=n, group=32)
        tape.step(metal.kernel("choose", S_PARTS=room // 512), [self.scores, self.tops, rows, self.choices, self.chosen], (blocks, room, self.length), groups=n, group=32)
        tape.step(metal.kernel("settle"), [segments, self.chosen, self.choices, self.seen, self.texts, self.last, self.failed], (blocks, room, self.length), threads=texts, group=1)
        if self.logs:
            tape.step(metal.kernel("note"), [self.scores, self.sums, rows, self.texts, self.logs], (blocks, room, self.length), threads=n, group=1)

    def _ask(self, tape: metal.Tape, asks: Sequence[tuple[int, int]], at_once: int) -> metal.Buffer:
        """(score, log-probability) for each (row, token), in ascending order of the rows."""
        rows, places = np.unique([row for row, _ in asks], return_inverse=True)
        which = metal.array(np.pad(rows, (0, -len(rows) % 8), constant_values=-1).astype(np.int32))
        wanted = metal.array(np.stack([places % at_once, [token for _, token in asks]], 1).astype(np.int32))
        answers = metal.empty((len(asks), 2))
        for first in range(0, len(rows), at_once):
            n = min(at_once, len(rows) - first)
            part = slice(*np.searchsorted(places, (first, first + n)).tolist())
            tape.step(metal.kernel("pick"), [self.h, which[first : first + pad8(n)], self.picked], (self.shape.width // 8,), threads=(self.shape.width, pad8(n)), group=(32, 8))
            blocks, room = self._score(tape, self.picked, self.nobody, self.plain, n)
            tape.step(metal.kernel("measure"), [self.scores, self.tops, self.sums], (blocks, room), groups=n, group=32)
            tape.step(metal.kernel("lookup"), [self.scores, self.sums, wanted[part], answers[part]], (blocks * 8,), threads=part.stop - part.start, group=1)
        return answers

    def writer(self, texts: int, rows: int, history: int, guess: bool) -> metal.Tape:
        """One step that gives each of the first `texts` turns its next token, or several. The last 32 kinds are kept."""
        tape = self.writers.pop((texts, rows, history, guess), None)
        if tape is None:
            tape, most = metal.Tape(), STEPS if guess else 1
            if guess:
                tape.step(metal.kernel("find"), [self.turns, self.last, self.texts, self.found], (self.length,), groups=texts, group=256, scratch=32)
            tape.step(metal.kernel("deal"), [self.turns, self.last, self.texts, self.found, self.chances, self.parts_of, self.writing, self.tally], (texts, rows, most, self.length), threads=1, group=1)
            self._body(tape, self.writing, rows, self.parts_of, texts, history, most)
            self._choose(tape, self.h, self.writing, rows, self.parts_of, texts, guess)
        self.writers[texts, rows, history, guess] = tape  # now the youngest
        if len(self.writers) > 32:
            del self.writers[next(iter(self.writers))]
        return tape

    # ---------- Running ----------

    def seconds(self, rows: int) -> float:
        """About how long a writing step with so many rows takes. An estimate and not a measurement, so that the same jobs always
        take the same steps and give the same texts. From bench/guess.py with the 0.8B model on an M1 Max."""
        rows = 8 if rows <= 8 else -(-rows // 16) * 16  # an odd number of groups of 8 takes as long as the next even one
        return self.nbytes * (1 / 270e9 + rows / 4.5e12)  # reads all weights once, and multiplies with them once per row

    def read(self, parts: Sequence[tuple[int, int, int, int]], choose: Sequence[int] = (), asks: Sequence[tuple[int, int, int]] = (), at_once: int | None = None) -> metal.Ticket:
        """Takes in tokens that are already in `texts`. Each part is (slot, first position, tokens, tokens in the complete
        recurrent state); the parts together may fill at most `rows` rows, each rounded up to 8. The texts of the parts
        listed in `choose` then get their next token, and write() can go on with them. asks: (part, position in the text,
        token), in ascending order; for each of them `answers` of the ticket holds the score and the log-probability of the
        token right after that position, once the GPU is done. at_once: score the words after so many positions together
        (default and most: slots)."""
        work, starts = self._free(self.passes), []
        rows, at, lasts = work.rows.np, 0, []
        for i, (slot, position, count, base) in enumerate(parts):
            end = at + pad8(count)
            if end > self.rows:
                raise ValueError(f"more than {self.rows} rows do not fit into one pass")
            rows[at:end] = -1
            rows[at : at + count, 0], rows[at : at + count, 1], rows[at : at + count, 2] = slot, np.arange(position, position + count), 0
            work.segments.np[i] = slot, at, count, position, base
            starts.append(at - position)
            lasts.append(at + count - 1)
            at = end
        tape = metal.Tape()
        self._body(tape, work.rows, at, work.segments, len(parts), self.places)
        if len(choose):
            n = len(choose)
            work.lasts.np[:], work.ends.np[:] = -1, -1
            work.lasts.np[:n] = [lasts[i] for i in choose]
            work.ends.np[:n] = [(parts[i][0], parts[i][1] + parts[i][2] - 1, 0) for i in choose]
            work.settled.np[:n] = [(slot, row, 1, position, 0) for row, (slot, position, _) in enumerate(work.ends.np[:n].tolist())]
            tape.step(metal.kernel("pick"), [self.h, work.lasts, self.picked], (self.shape.width // 8,), threads=(self.shape.width, pad8(n)), group=(32, 8))
            self._choose(tape, self.picked, work.ends, n, work.settled, n)
        answers = self._ask(tape, [(starts[part] + position, token) for part, position, token in asks], at_once or self.slots) if len(asks) else None
        work.ticket = metal.submit([*self._first(), tape])
        work.ticket.answers = answers
        return work.ticket

    def write(self, turns: Sequence[tuple[int, int, int]], history: int, steps: int = 1, rows: int | None = None) -> metal.Ticket:
        """The next `steps` tokens of some texts, or more. turns: (slot, tokens in the complete recurrent state, tokens that the
        text may have at most) of each. history: pages the longest of them needs. rows: guess what comes next, and calculate so
        many rows per step, a multiple of 8 and at most widest(); those that the texts do not need go to the guesses. Where a
        text ends is in `last`, on the GPU. After these steps the ticket says it for each turn (`places`), and how many
        guesses there were of each level, and what they promised (`levels`, see report() in 50_guess.metal)."""
        if rows and (rows % 8 or rows > self.widest(self.slots)):
            raise ValueError(f"{rows} rows are not a multiple of 8 up to {self.widest(self.slots)}")
        plan, texts = self._free(self.plans), pad8(len(turns))
        plan.turns.np[:] = -1
        plan.turns.np[: len(turns)] = turns
        first, last = plan.around(self)
        plan.ticket = metal.submit([*self._first(), first, *[self.writer(texts, max(rows or 0, texts), history, rows is not None)] * steps, last])
        plan.ticket.places, plan.ticket.levels = plan.places, plan.levels
        return plan.ticket

    def copy(self, slots: Sequence[tuple[int, int]], pages: Sequence[tuple[int, int]]) -> None:
        """Copies the state of texts that have only been read (from slot, to slot), and attention pages (from page, to page),
        right before the next read() or write(). Full pages need no copy: several texts may have the same one in `table`."""
        tape = metal.Tape()
        kinds = [(slots, [b for m, *_ in self.layers for b in m.by_slot[:2]]),  # the other two are only in use while a text is written
                 (pages, [b for m, *_ in self.layers for b in m.by_page])]
        for pairs, buffers in kinds:
            if len(pairs):
                which = metal.array(np.asarray(pairs, np.int32))
                for b in buffers:
                    size, rest = divmod(b.nbytes // b.shape[0], 16)
                    if rest:
                        raise ValueError("only items of whole 16-byte units can be copied")
                    tape.step(metal.kernel("copy"), [b, which], (size,), threads=(size, len(pairs)), group=(math.gcd(size, 256), 1), barrier=False)
        self.first.append(tape)

    def _first(self) -> list[metal.Tape]:
        tapes, self.first = self.first, []
        return tapes

    @staticmethod
    def _free(ring: list) -> Pass | Plan:
        """The least recently used entry, once the GPU is done with it."""
        ring.append(ring.pop(0))
        if ring[-1].ticket:
            ring[-1].ticket.wait()
        return ring[-1]


def share(lines: int, blocks: int, inputs: int) -> tuple[int, int, bool, int]:
    """How to spread a multiplication over the GPU: (lines of 8 rows and tiles of 8 outputs per piece, split the inputs of
    a piece?, SIMD groups per threadgroup). Measured with bench/tune.py: the GPU needs several hundred SIMD groups at once
    to be fast; with less work than that, they share the pieces."""
    units, even = lines * blocks, lines % 2 == 0
    if units >= 1000 and even:
        return 2, 8, False, 2
    if units >= 500:
        return 1, 8, False, 4
    return (2, 4, True, 4 if units >= 100 else 8) if even else (1, 8, True, 4 if units >= 100 else 8)


def spread(how: tuple[int, int, bool, int], lines: int, outputs: int) -> dict[str, int]:
    """The size of a multiplication step for Tape.step."""
    r, c, split, groups = how
    pieces = lines // r * (outputs // (c * 8))
    return dict(groups=pieces if split else -(-pieces // groups), group=32 * groups, scratch=groups * r * (c + 1) * 256 if split else 0)
