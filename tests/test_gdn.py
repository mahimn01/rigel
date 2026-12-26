"""Checks the recurrent kernels against a plain NumPy version of the published update rule. Read-only, a few ms of GPU time."""

import numpy as np
import pytest

from rigel import metal
from rigel.layout import from_tiles, to_tiles

rng = np.random.default_rng(1)
RING = 16


class Reference:
    """The update rule, token by token, in 64-bit."""

    def __init__(self, hk: int, hv: int) -> None:
        self.hk, self.hv, self.c = hk, hv, (2 * hk + hv) * 128
        self.conv = rng.normal(size=(self.c, 4)).astype(np.float32) * 0.5
        self.decay = np.stack([-np.exp(rng.uniform(-4, 1, hv)), rng.uniform(-3, 0, hv)], 1).astype(np.float32)
        self.scale = rng.normal(1, 0.2, 128).astype(np.float32)
        self.width = -(-((2 * hk + 2 * hv) * 128 + 2 * hv) // 64) * 64

    def run(self, x: np.ndarray, before: int = 0) -> np.ndarray:
        """x: [tokens, width] of one text from its start. Returns the outputs of the tokens from `before` on."""
        hk, hv, x = self.hk, self.hv, x.astype(np.float64)
        S, out = np.zeros((hv, 128, 128)), []
        silu = lambda v: v / (1 + np.exp(-v))
        padded = np.concatenate([np.zeros((3, self.c)), x[:, : self.c]])
        for t in range(len(x)):
            qkv = silu((padded[t : t + 4].T * self.conv).sum(1))
            q, k = (np.repeat(v.reshape(hk, 128), hv // hk, 0) for v in np.split(qkv[: 2 * hk * 128], 2))
            v, z = qkv[2 * hk * 128 :].reshape(hv, 128), x[t, self.c : self.c + hv * 128].reshape(hv, 128)
            b, a = x[t, self.c + hv * 128 :][:hv], x[t, self.c + hv * 128 + hv :][:hv]
            q, k = (w / np.sqrt((w**2).sum(1, keepdims=True) + 1e-6) for w in (q, k))
            S *= np.exp(self.decay[:, 0] * np.log1p(np.exp(a + self.decay[:, 1])))[:, None, None]
            u = (v - np.einsum("hkv,hk->hv", S, k)) / (1 + np.exp(-b))[:, None]
            S += k[:, :, None] * u[:, None]
            y = np.einsum("hkv,hk->hv", S, q) / np.sqrt(128)
            y = y / np.sqrt((y**2).mean(1, keepdims=True) + 1e-6) * self.scale * silu(z)
            out.append(y.reshape(-1))
        return np.stack(out)[before:]


class Kernels:
    """The GPU version, with its memory for `slots` texts filled with rubbish to prove that a new text ignores it."""

    def __init__(self, ref: Reference, slots: int, phase: int, small: bool = False) -> None:
        self.ref, self.small, hv = ref, small, ref.hv
        self.conv, self.decay, self.scale = (metal.array(v) for v in (ref.conv, ref.decay, ref.scale))
        self.past, self.state = metal.empty((slots, RING, ref.c), np.float16), metal.empty((slots, hv, 16384), np.float16 if small else np.float32)
        self.pairs, self.fades, self.folded = metal.empty((slots, hv, RING, 256)), metal.empty((slots, hv, RING)), metal.empty((slots, hv), np.int32)
        for b in (self.past, self.state, self.pairs, self.fades):
            b.np[...] = rng.normal(size=b.shape)
        self.folded.np[:] = 99
        self.memory = [self.conv, self.decay, self.scale, self.past, self.state, self.pairs, self.fades, self.folded]
        self.fixed = np.array([ref.hk, hv, ref.width // 8, phase], np.int32).tobytes() + np.array([1e-6], np.float32).tobytes()
        self.at = np.zeros((slots, 2), np.int32)  # tokens so far, tokens in the complete state

    def step(self, texts: list[np.ndarray], slots: list[int], keep: list[int] | None = None, most: int = 1) -> list[np.ndarray]:
        """The next tokens of some texts, up to `most` of each in one step. Only the first `keep` of each count; the others were
        wrong guesses, and the next step has to go on as if they had never been there."""
        starts = np.cumsum([0] + [len(t) for t in texts])
        x = np.concatenate(texts)
        segments = np.array([[slot, s, len(t), *self.at[slot]] for t, s, slot in zip(texts, starts, slots)], np.int32)
        y = metal.empty((-(-len(x) // 8) * 8, self.ref.hv * 128), np.float16)
        tape = metal.Tape()
        tape.step(metal.kernel("gdn_step", G_MOST=most, G_SMALL=self.small), [metal.array(to_tiles(x)), metal.array(segments), *self.memory, y],
                  self.fixed, groups=(len(texts), self.ref.hv), group=128, scratch=4 * (404 * most + 8 * most**2))
        metal.submit(tape).wait()
        self.at[slots, 0] += keep or [len(t) for t in texts]
        out = from_tiles(y.np, len(x), self.ref.hv * 128)
        return [out[s : s + len(t)] for t, s in zip(texts, starts)]

    def scan(self, texts: list[np.ndarray], slots: list[int]) -> list[np.ndarray]:
        starts = np.cumsum([0] + [-(-len(t) // 8) * 8 for t in texts])
        x = np.zeros((starts[-1], self.ref.width), np.float16)
        for t, s in zip(texts, starts):
            x[s : s + len(t)] = t
        segments = np.array([[slot, s, len(t), *self.at[slot]] for t, s, slot in zip(texts, starts, slots)], np.int32)
        y, tape = metal.empty((len(x), self.ref.hv * 128), np.float16), metal.Tape()
        xs, seg = metal.array(to_tiles(x)), metal.array(segments)
        tape.step(metal.kernel("gdn_scan", G_SMALL=self.small), [xs, seg, *self.memory, y],
                  self.fixed, groups=(len(texts), self.ref.hv), group=512, scratch=8 * 2048 + 4 * 384)
        tape.step(metal.kernel("gdn_keep"), [xs, seg, self.past], self.fixed, threads=(len(texts), self.ref.c), group=(1, 32))
        metal.submit(tape).wait()
        for t, slot in zip(texts, slots):
            self.at[slot] = self.at[slot, 0] + len(t)
        out = from_tiles(y.np, len(x), self.ref.hv * 128)
        return [out[s : s + len(t)] for t, s in zip(texts, starts)]


def text(ref: Reference, n: int) -> np.ndarray:
    return rng.normal(size=(n, ref.width)).astype(np.float16)


def close(got: np.ndarray, want: np.ndarray) -> None:
    assert got.shape == want.shape
    assert np.abs(got - want).max() < 2e-3 * max(1, np.abs(want).max()), np.abs(got - want).max()


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("hk,hv", [(2, 2), (2, 4)])
def test_step(hk: int, hv: int, small: bool) -> None:
    ref = Reference(hk, hv)
    gpu, texts = Kernels(ref, 4, phase=3, small=small), [text(ref, 21), text(ref, 21)]
    got = [gpu.step([t[i : i + 1] for t in texts], [2, 0]) for i in range(21)]
    for i, t in enumerate(texts):
        close(np.concatenate([g[i] for g in got]), ref.run(t))


@pytest.mark.parametrize("most", [1, 2, 5, 8])
@pytest.mark.parametrize("hk,hv,small", [(2, 2, False), (2, 4, False), (2, 4, True)])
def test_wrong_guesses(hk: int, hv: int, small: bool, most: int) -> None:
    """Steps with several tokens per text, of which some at the end are wrong and are replaced by the next step. Starts with an
    empty text and with one that has been read, and ends with more reading."""
    ref = Reference(hk, hv)
    gpu, texts, at, got = Kernels(ref, 4, phase=2, small=small), [text(ref, 90), text(ref, 90), text(ref, 90)], [0, 13, 24], [[], [], []]
    for i, piece in enumerate(gpu.scan([t[:n] for t, n in zip(texts[1:], at[1:])], [0, 1])):
        got[i + 1].append(piece)
    for _ in range(25):
        good = rng.integers(1, most + 1, 3)
        bad = [int(rng.integers(0, most - g + 1)) for g in good]
        out = gpu.step([np.concatenate([t[a : a + g], text(ref, b)]) for t, a, g, b in zip(texts, at, good, bad)], [3, 0, 1], good.tolist(), most)
        for i, g in enumerate(good):
            got[i].append(out[i][:g])
            at[i] += g
        if max(at) + most > 85:
            break
    for i, piece in enumerate(gpu.scan([t[a:] for t, a in zip(texts, at)], [3, 0, 1])):
        got[i].append(piece)
    for g, t in zip(got, texts):
        close(np.concatenate(g), ref.run(t))


@pytest.mark.parametrize("small", [False, True])
def test_guesses_change_nothing(small: bool) -> None:
    """With and without wrong guesses, the same tokens leave the same bits behind: the tables, and all that the tokens after them depend on."""
    ref = Reference(2, 4)
    t, left = text(ref, 60), []
    for wrong in (False, True):
        gpu = Kernels(ref, 1, phase=0, small=small)
        for i in range(40):
            gpu.step([np.concatenate([t[i : i + 1], text(ref, 1 + i % 7 if wrong else 0)])], [0], [1], 8)
        left.append((gpu.state.np.copy(), gpu.folded.np.copy(), gpu.scan([t[40:]], [0])[0]))
    assert all((a == b).all() for a, b in zip(*left))


@pytest.mark.parametrize("small", [False, True])
def test_too_large(small: bool) -> None:
    """A table with numbers too large for 16 bits. In 32 bits it goes on as usual. In 16 bits no head may go on with a wrong
    number: what comes out after the table was stored is not a number, and the layers after it notice that."""
    ref = Reference(2, 4)
    ref.conv[512:] *= 1e7  # the values
    gpu, t = Kernels(ref, 2, phase=0, small=small), text(ref, 40)
    read = np.concatenate([gpu.scan([part], [1])[0] for part in (t[:20], t[20:])])
    written = np.concatenate([gpu.step([t[i : i + 1]], [0])[0] for i in range(40)])
    if small:
        read, written = (np.isfinite(out.reshape(40, 4, 128)).all(-1) for out in (read, written))
        assert read[:20].all() and not read[20:].any() and not written[16:].any()
    else:
        close(read, ref.run(t))
        close(written, ref.run(t))


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("hk,hv", [(2, 2), (2, 4)])
def test_scan_and_mix(hk: int, hv: int, small: bool) -> None:
    """Texts read in pieces of different lengths, then written token by token, then read on."""
    ref = Reference(hk, hv)
    gpu, texts = Kernels(ref, 4, phase=1, small=small), [text(ref, 70), text(ref, 70)]
    pieces = [gpu.scan([texts[0][:16], texts[1][:29]], [3, 1])]
    a, b = 16, 29
    steps = []
    for _ in range(11):
        steps.append(gpu.step([texts[0][a : a + 1], texts[1][b : b + 1]], [3, 1]))
        a, b = a + 1, b + 1
    pieces.append([np.concatenate([s[i] for s in steps]) for i in range(2)])
    pieces.append(gpu.scan([texts[0][a : a + 2], texts[1][b : b + 1]], [3, 1]))
    a, b = a + 2, b + 1
    pieces.append(gpu.scan([texts[0][a:], texts[1][b:]], [3, 1]))
    for i, t in enumerate(texts):
        close(np.concatenate([p[i] for p in pieces]), ref.run(t))
