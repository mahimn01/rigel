"""Checks the attention kernels against plain NumPy. Read-only, a few ms of GPU time."""

import numpy as np
import pytest

from rigel import metal
from rigel.layout import from_tiles, to_tiles

rng = np.random.default_rng(2)
PAGE = 256


class Layer:
    """One attention layer with random settings, on the GPU and in NumPy. qwen: normalised, gated, 64 of 256 channels turned."""

    def __init__(self, qwen: bool, heads: int = 8) -> None:
        self.heads, self.kvs, self.dim, self.turn, self.qwen = heads, heads // 4, 256 if qwen else 128, 64 if qwen else 128, qwen
        self.queries = heads * self.dim * (2 if qwen else 1)
        self.width = self.queries + 2 * self.kvs * self.dim
        self.q_scale, self.k_scale = (rng.normal(2 if qwen else 1, 0.2, self.dim).astype(np.float32) for _ in range(2))
        angle = np.arange(2048)[:, None] * 1e7 ** (-np.arange(0, self.turn, 2) / self.turn)
        self.angles = np.stack([np.cos(angle), np.sin(angle)], -1).astype(np.float32)
        self.factor = self.dim**-0.5 * (1 if qwen else 0.3)

    def reference(self, x: np.ndarray) -> np.ndarray:
        n, x = len(x), x.astype(np.float64)
        q = x[:, : self.queries].reshape(n, self.heads, -1)
        q, gate = q[..., : self.dim], q[..., self.dim :]
        k, v = (x[:, self.queries + i * self.kvs * self.dim :][:, : self.kvs * self.dim].reshape(n, self.kvs, self.dim) for i in range(2))
        if self.qwen:
            q = q / np.sqrt((q**2).mean(-1, keepdims=True) + 1e-6) * self.q_scale
            k = k / np.sqrt((k**2).mean(-1, keepdims=True) + 1e-6) * self.k_scale
        cos, sin = (np.tile(self.angles[:n, None, :, i], 2) for i in range(2))
        turned = []
        for t in (q, k):
            head, rest, h = t[..., : self.turn], t[..., self.turn :], self.turn // 2
            turned.append(np.concatenate([head * cos + np.concatenate([-head[..., h:], head[..., :h]], -1) * sin, rest], -1))
        q, k = turned
        k, v = np.repeat(k, 4, 1), np.repeat(v, 4, 1)
        s = np.einsum("qhd,khd->hqk", q, k) * self.factor
        s = np.where(np.tril(np.ones((n, n), bool)), s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        out = np.einsum("hqk,khd->qhd", s / s.sum(-1, keepdims=True), v)
        return (out / (1 + np.exp(-gate)) if self.qwen else out).reshape(n, -1)


class Kernels:
    def __init__(self, layer: Layer, slots: int, pages: int, bits: int) -> None:
        self.layer, self.history = layer, pages
        size = (slots * pages, layer.kvs, PAGE * layer.dim * (9 if bits == 8 else 16) // 8)
        self.keys, self.values = (metal.array(rng.normal(size=(*size[:2], size[2] // 2)).astype(np.float16).view(np.uint8)) for _ in range(2))  # rubbish
        self.table = metal.array(rng.permutation(slots * pages).reshape(slots, pages).astype(np.int32))
        self.angles, self.q_scale, self.k_scale = (metal.array(v) for v in (layer.angles, layer.q_scale, layer.k_scale))
        self.at, self.failed = np.zeros(slots, np.int32), metal.array(np.full(slots, 9999, np.int32))
        self.set = dict(A_DIM=layer.dim, A_TURN=layer.turn, A_NORM=layer.qwen, A_GATE=layer.qwen, A_SMALL=bits == 8, A_MIXED=False)
        self.fixed = np.array([layer.heads, layer.width // 8, pages, pages], np.int32).tobytes() + np.array([layer.factor, 1e-6], np.float32).tobytes()

    def keep(self, tape: metal.Tape, x: metal.Buffer, rows: metal.Buffer) -> None:
        tape.step(metal.kernel("attention_keep", **self.set), [x, rows, self.table, self.angles, self.k_scale, self.keys, self.values, self.failed], self.fixed,
                  groups=(len(rows.np), self.layer.kvs), group=32)

    def step(self, x: np.ndarray, slots: list[int], mixed: bool = False) -> np.ndarray:
        """One pass of writing. mixed: a slot may come several times in a row, for neighbouring tokens."""
        n, layer, h, settings = len(x), self.layer, self.history, self.set | dict(A_MIXED=mixed)
        rows = metal.array(np.stack([slots, [self.at[slot] + slots[:i].count(slot) for i, slot in enumerate(slots)], np.zeros(n)], 1).astype(np.int32))
        xs, tape = metal.array(to_tiles(x)), metal.Tape()
        scores, peaks, totals = metal.empty((n, layer.kvs, 4, h * PAGE)), metal.empty((n, layer.kvs, h, 4)), metal.empty((n, layer.kvs, h, 4))
        parts, y = metal.empty((n, layer.kvs, h, layer.dim, 4)), metal.empty((-(-n // 8) * 8, layer.heads * layer.dim), np.float16)
        self.keep(tape, xs, rows)
        grid = (n, layer.kvs, h)
        if mixed:
            tape.step(metal.kernel("attention_scan", **settings), [xs, rows, self.table, self.angles, self.q_scale, self.keys, self.values, y], self.fixed, groups=(n // 8, layer.kvs), group=512, scratch=26624)
        tape.step(metal.kernel("attention_match", **settings), [xs, rows, self.table, self.angles, self.q_scale, self.keys, scores, peaks], self.fixed, groups=grid, group=256, scratch=266 * 16)
        tape.step(metal.kernel("attention_read", **settings), [rows, self.table, self.values, scores, peaks, parts, totals], self.fixed, groups=grid, group=256, scratch=4128)
        tape.step(metal.kernel("attention_merge", **settings), [xs, rows, parts, totals, y], self.fixed, threads=(n, layer.kvs, layer.dim), group=(1, 1, 32))
        metal.submit(tape).wait()
        np.add.at(self.at, [slot for slot in slots if slot >= 0], 1)
        return from_tiles(y.np, n, layer.heads * layer.dim)

    def scan(self, texts: list[np.ndarray], slots: list[int]) -> list[np.ndarray]:
        layer = self.layer
        starts = np.cumsum([0] + [-(-len(t) // 8) * 8 for t in texts])
        x, rows = np.zeros((starts[-1], layer.width), np.float16), np.full((starts[-1], 3), -1, np.int32)
        for t, s, slot in zip(texts, starts, slots):
            x[s : s + len(t)] = t
            rows[s : s + len(t)] = np.stack([np.full(len(t), slot), self.at[slot] + np.arange(len(t)), np.zeros(len(t))], 1)
            self.at[slot] += len(t)
        xs, rows, y, tape = metal.array(to_tiles(x)), metal.array(rows), metal.empty((len(x), layer.heads * layer.dim), np.float16), metal.Tape()
        self.keep(tape, xs, rows)
        tape.step(metal.kernel("attention_scan", **self.set), [xs, rows, self.table, self.angles, self.q_scale, self.keys, self.values, y], self.fixed,
                  groups=(len(x) // 8, layer.kvs), group=512, scratch=6144 * 4 + 2048)
        metal.submit(tape).wait()
        out = from_tiles(y.np, len(x), layer.heads * layer.dim)
        return [out[s : s + len(t)] for t, s in zip(texts, starts)]


@pytest.mark.parametrize("bits", [16, 8])
@pytest.mark.parametrize("qwen", [True, False])
def test_read_then_write(qwen: bool, bits: int) -> None:
    layer = Layer(qwen)
    gpu = Kernels(layer, 3, 3, bits)
    texts = [(rng.normal(size=(n + 9, layer.width)) * 1.5).astype(np.float16) for n in (300, 253)]
    out = [[], []]
    for cut in ((0, 0), (131, 7), (300, 253)):
        if cut == (0, 0):
            before = cut
            continue
        for i, got in enumerate(gpu.scan([t[a:b] for t, a, b in zip(texts, before, cut)], [2, 0])):
            out[i].append(got)
        before = cut
    for j in range(9):
        for i, got in enumerate(gpu.step(np.stack([texts[0][300 + j], texts[1][253 + j]]), [2, 0])):
            out[i].append(got[None])
    for got, t in zip(out, texts):
        got, want = np.concatenate(got), layer.reference(t)
        off = np.linalg.norm(got - want) / np.linalg.norm(want), np.abs(got - want).max() / np.abs(want).max()
        print(f"{bits} bits: off by {off[0]:.1e} on the whole, {off[1]:.1e} at most")
        assert off[0] < (1e-3 if bits == 16 else 1.5e-2) and off[1] < (4e-3 if bits == 16 else 3e-2)
    assert (gpu.failed.np == 9999).all()


@pytest.mark.parametrize("bits", [16, 8])
@pytest.mark.parametrize("qwen", [True, False])
def test_several_rows_per_text(qwen: bool, bits: int) -> None:
    """Writing with guesses: texts that fill 8 rows and texts that do not, in one pass."""
    layer, slots, starts = Layer(qwen), [2] * 8 + [0] * 8 + [3] * 3 + [1] + [4] * 2 + [-1] * 2, {0: 250, 1: 0, 2: 300, 3: 511, 4: 7}
    gpu = Kernels(layer, 5, 3, bits)
    texts = {slot: (rng.normal(size=(start + 8, layer.width)) * 1.5).astype(np.float16) for slot, start in starts.items()}
    for slot, start in starts.items():
        if start:
            gpu.scan([texts[slot][:start]], [slot])
    x = np.concatenate([*[texts[slot][starts[slot] :][: slots.count(slot)] for slot in (2, 0, 3, 1, 4)], np.zeros((2, layer.width), np.float16)])
    got, at = gpu.step(x, slots, mixed=True), 0
    for slot in (2, 0, 3, 1, 4):
        count, start = slots.count(slot), starts[slot]
        want = layer.reference(texts[slot][: start + count])[start:]
        off = np.linalg.norm(got[at : at + count] - want) / np.linalg.norm(want)
        print(f"{bits} bits, {count} rows after {start} tokens: off by {off:.1e}")
        assert off < (2e-3 if bits == 16 else 2.5e-2)
        at += count
