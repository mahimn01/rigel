"""Checks scores and sampling against NumPy: the same random bits must give the same tokens. Read-only, a few ms of GPU time."""

import numpy as np
import pytest

from rigel import metal
from rigel.layout import from_tiles, to_tiles
from rigel.model import spread
from test_dense import packed

rng = np.random.default_rng(3)
CHOICE = np.dtype([("heat", "f4"), ("top_p", "f4"), ("top_k", "i4"), ("penalty", "f4"), ("seed", "u4", 2), ("forced", "i4"), ("unused", "i4")])


def philox(counter: tuple[int, int, int, int], key: np.ndarray) -> list[int]:
    """Philox 4x32-10. Checked against a published test vector below."""
    c, k = [int(v) for v in counter], [int(v) for v in key]
    for _ in range(10):
        a, b = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [(b >> 32) ^ c[1] ^ k[0], b & 0xFFFFFFFF, (a >> 32) ^ c[3] ^ k[1], a & 0xFFFFFFFF]
        k = [(k[0] + 0x9E3779B9) & 0xFFFFFFFF, (k[1] + 0xBB67AE85) & 0xFFFFFFFF]
    return c


def reference(scores: np.ndarray, how: np.void, position: int) -> int:
    order = np.lexsort((np.arange(len(scores)), -scores))
    if how["heat"] == 0:
        return int(order[0])
    if how["top_k"] == 0:
        return from_all(scores, how, position + 1, int(order[0]))
    order = order[: how["top_k"]]
    share = np.exp((scores[order] - scores[order[0]]).astype(np.float64) / how["heat"])
    before = np.cumsum(share) - share
    keep = (before < how["top_p"] * share.sum()) | (how["top_p"] >= 1)
    if not keep.any():  # not allowed, but it shows what happens when rounding leaves the draw without a hit
        return int(order[0])
    extra = [noise(position + 1, 0, 3, token // 4, key=how["seed"])[token % 4] for token in order[keep]]
    return int(order[keep][np.argmax(np.log(share[keep]) + extra)])


def noise(*counter: int, key: np.ndarray) -> np.ndarray:
    return -np.log(-np.log1p(-(np.array(philox(counter, key)) + 0.5) * 2.0**-32))


def from_all(scores: np.ndarray, how: np.void, place: int, best: int) -> int:
    """A contest between stretches of 64 tokens, then one inside of the winner; again if the token is not among the likeliest."""
    value, number, blocks = (scores - scores[best]).astype(np.float64) / how["heat"], np.arange(len(scores)), len(scores) // 64
    pairs = np.pad(np.exp(value).reshape(blocks, 32, 2).sum(-1), ((0, -blocks % 128), (0, 0))).reshape(-1, 4, 32, 32).sum(2)  # [four stretches][stretch][thread]
    for turn in range(256):
        extra = np.array([[noise(place, turn, 1, four * 32 + thread, key=how["seed"]) for thread in range(32)] for four in range(len(pairs))])
        with np.errstate(divide="ignore"):
            four, n, thread = np.unravel_index(np.argmax(np.log(pairs) + extra.transpose(0, 2, 1)), pairs.shape)
        first = (four * 4 + n) * 32
        tokens = np.array([[b * 64 + thread * 2, b * 64 + thread * 2 + 1] for b in range(first, min(first + 32, blocks))]).ravel()
        inside = np.concatenate([noise(place, turn, 2, i, key=how["seed"]) for i in range(16)])[: len(tokens)]
        token = int(tokens[np.argmax(value[tokens] + inside)])
        better = (scores > scores[token]) | ((scores == scores[token]) & (number < token))
        if np.exp(value[better]).sum() < how["top_p"] * np.exp(value).sum():
            return token
    return best


@pytest.mark.parametrize("n", [1, 13])
def test_lookup(n: int) -> None:
    """Scores and log-probabilities of single tokens, the entropy, and what happens to numbers that are too large."""
    vocabulary, room = 64 * 700, 1024
    exact = rng.normal(size=(n, vocabulary)).astype(np.float32) * 4 + 30
    scores, tops = metal.array(to_tiles(exact)), np.full((16, room), -2e30, np.float32)
    tops[:n, :700] = exact.reshape(n, 700, 64).max(-1)
    asks = np.stack([rng.integers(0, n, 50), rng.integers(0, vocabulary, 50)], 1).astype(np.int32)
    totals, answers, tape = metal.empty((n, 2)), metal.empty((50, 2)), metal.Tape()
    tape.step(metal.kernel("measure"), [scores, metal.array(tops), totals], (700, room), groups=n, group=32)
    tape.step(metal.kernel("lookup"), [scores, totals, metal.array(asks), answers], (vocabulary // 8,), threads=50, group=1)
    metal.submit(tape).wait()
    share = np.exp(exact.astype(np.float64) - exact.max(-1, keepdims=True))
    log = np.log(share / share.sum(-1, keepdims=True))
    assert np.abs(answers.np[:, 0] - exact[asks[:, 0], asks[:, 1]]).max() == 0
    assert np.abs(answers.np[:, 1] - log[asks[:, 0], asks[:, 1]]).max() < 2e-5
    assert np.abs(totals.np[:, 1] + (np.exp(log) * log).sum(-1)).max() < 2e-5

    # A row of the model whose numbers got too large has no finite score at all; the token is then -1.
    broken = np.zeros(n, bool)
    broken[n // 2] = True
    for bad in (np.nan, np.inf, -np.inf):
        exact[n // 2] = bad
        scores.np[:] = to_tiles(exact)
        rows = metal.array(np.stack([np.arange(n), np.zeros(n), np.zeros(n)], 1).astype(np.int32))
        texts, choices = metal.array(np.full((16, 8), 7, np.int32)), np.zeros(16, CHOICE)
        choices["heat"], choices["top_p"], choices["top_k"] = 1, 0.95, 20
        tape = metal.Tape()
        tape.step(metal.kernel("choose", S_PARTS=room // 512), [scores, metal.array(tops), rows, metal.array(choices), metal.empty((16, vocabulary // 32), np.uint32), texts], (700, room, 8), groups=n, group=32)
        tape.step(metal.kernel("measure"), [scores, metal.array(tops), totals], (700, room), groups=n, group=32)
        tape.step(metal.kernel("lookup"), [scores, totals, metal.array(asks), answers], (vocabulary // 8,), threads=50, group=1)
        metal.submit(tape).wait()
        assert ((texts.np[:n, 1] == -1) == broken).all() and (rows.np[:, 1] == 1).all()
        assert (np.isfinite(answers.np[:, 1]) == ~broken[asks[:, 0]]).all()


def test_published_vector() -> None:
    assert philox((0, 0, 0, 0), np.zeros(2)) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]


def drawn(scores: np.ndarray, choices: np.ndarray) -> np.ndarray:
    """The first token of as many texts as there are choices. They all have the same scores."""
    n, blocks = len(choices), len(scores) // 64
    tops = np.full((n, 512), -2e30, np.float32)
    tops[:, :blocks] = scores.reshape(blocks, 64).max(-1)
    rows, texts, tape = metal.array(np.stack([np.arange(n), np.zeros(n), np.zeros(n)], 1).astype(np.int32)), metal.empty((n, 2), np.int32), metal.Tape()
    tape.step(metal.kernel("choose", S_PARTS=1), [metal.array(to_tiles(np.tile(scores, (n, 1)))), metal.array(tops), rows, metal.array(choices), metal.empty((n, blocks * 2), np.uint32), texts], (blocks, 512, 2), groups=n, group=32)
    metal.submit(tape).wait()
    return texts.np[:, 1]


def test_tiny_chance() -> None:
    """With top_p 1 nothing is cut off, not even a token whose share is lost when 32-bit numbers are added up (here 4e-8 of the
    best one's). With the first of these seeds it wins; one in 24 million does that."""
    scores, choices = np.full(640, -99, np.float32), np.zeros(3, CHOICE)
    scores[[8, 9]] = 0, -17
    choices["heat"], choices["top_p"], choices["top_k"], choices["seed"][:, 0] = 1, (1, 0.99, 1), 2, (55333420, 55333420, 1)
    assert drawn(scores, choices).tolist() == [reference(scores, how, 0) for how in choices] == [9, 8, 8]


@pytest.mark.parametrize("top_k, top_p", [(0, 1), (0, 0.5), (0, 0.95), (20, 0.9)])
def test_frequencies(top_k: int, top_p: float) -> None:
    """8,192 texts draw from the same 2,560 scores. Each token must come up as often as its probability says."""
    n, blocks, heat = 2**13, 40, 1.3
    scores = rng.normal(size=blocks * 64).astype(np.float32) * 3
    scores[70:80] = scores[7]  # also when several are equal
    choices = np.zeros(n, CHOICE)
    choices["heat"], choices["top_p"], choices["top_k"], choices["seed"][:, 0] = heat, top_p, top_k, np.arange(n)
    order = np.lexsort((np.arange(len(scores)), -scores))
    share = np.exp(scores[order].astype(np.float64) / heat)[: top_k or None]
    share[np.cumsum(share) - share >= top_p * share.sum()] = 0
    wanted, got = n * share / share.sum(), np.bincount(drawn(scores, choices), minlength=len(scores))[order]
    assert got[np.flatnonzero(share)[-1] + 1 :].sum() == 0  # none of those that top-k and top-p leave out
    often = np.flatnonzero(wanted >= 5)
    off = ((got[often] - wanted[often]) ** 2 / wanted[often]).sum()  # chi-squared: about as large as the number of tokens
    print(f"top_k {top_k}, top_p {top_p}: {np.count_nonzero(share)} tokens possible, chi-squared {off:.0f} for {len(often)}")
    assert off < len(often) + 4 * (2 * len(often)) ** 0.5


@pytest.mark.parametrize("piece", [(1, 8, False, 4), (2, 8, False, 1)])
def test_choose(piece: tuple[int, int, bool, int]) -> None:
    vocabulary, k, n, slots, length, room = 64 * 700, 64, 13, 32, 50, 1024
    r, c, *_ = piece
    w, x = rng.normal(size=(vocabulary, k)).astype(np.float16), rng.normal(size=(n, k)).astype(np.float16)
    w[100:130] = w[40000:40030]  # equal scores: the smaller number must win
    slot, position = rng.permutation(slots)[:n], rng.integers(0, 40, n)
    how = np.zeros(slots, CHOICE)
    how["heat"], how["top_p"], how["top_k"] = rng.choice([0, 0.6, 1.0, 3.0], slots), rng.choice([0.5, 0.95, 1.0], slots), rng.choice([0, 1, 20, 64], slots)
    how["penalty"], how["seed"] = rng.choice([0, 1.5], slots), rng.integers(0, 2**32, (slots, 2))
    how["forced"][slot[3]] = position[3] + 2
    how["heat"][slot[5:7]], how["top_p"][slot[5:7]], how["top_k"][slot[5:7]] = 1, 0, (20, 0)
    said = rng.random((slots, vocabulary)) < 0.3
    seen = metal.array(np.packbits(said, axis=1, bitorder="little").view(np.uint32))
    rows, choices = metal.array(np.stack([slot, position, np.zeros(n)], 1).astype(np.int32)), metal.array(how)
    texts, lines = metal.array(np.full((slots, length), 7, np.int32)), -(-n // (8 * r)) * r
    scores, tops, tape = metal.empty((lines * 8, vocabulary)), metal.array(np.full((lines * 8, room), -2e30, np.float32)), metal.Tape()
    full_rows = metal.empty((lines * 8, 3), np.int32)
    full_rows.np[:] = -1
    full_rows.np[:n] = rows.np
    xs = metal.array(to_tiles(np.pad(x, ((0, lines * 8 - n), (0, 0)))))
    tape.step(metal.kernel(f"dense_{r}{c}", D_SPLIT=False, D_NORM=False, D_ADD=False, D_GLU=False, D_HEAD=True), [xs, packed(w), xs, xs, scores, tops, full_rows, choices, seen], (k // 8, vocabulary // 8, lines, 0.0, room),
              **spread(piece, lines, vocabulary))
    tape.step(metal.kernel("choose", S_PARTS=room // 512), [scores, tops, full_rows, choices, seen, texts], (vocabulary // 64, room, length), groups=n, group=32)
    metal.submit(tape).wait()
    exact = x.astype(np.float32) @ w.astype(np.float32).T - said[slot] * how["penalty"][slot][:, None]
    got = from_tiles(scores.np, n, vocabulary)
    assert np.abs(got - exact).max() < 1e-4
    for i in range(n):
        want = 7 if i == 3 else reference(got[i], how[slot[i]], position[i])
        token = texts.np[slot[i], position[i] + 1]
        assert token == want, (i, how[slot[i]])
        assert seen.np[slot[i], token // 32] >> (token % 32) & 1
    assert (full_rows.np[:n, 1] == position + 1).all()
