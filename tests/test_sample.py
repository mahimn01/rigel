"""Checks scores and sampling against NumPy: the same random bits must give the same tokens. Read-only, a few ms of GPU time."""

import numpy as np
import pytest

from rigel import metal
from rigel.layout import from_tiles, to_tiles
from rigel.model import LEVELS, LONGEST, STEPS, _chances, spread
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
        chosen, choices = metal.empty(16, np.int32), np.zeros(16, CHOICE)
        choices["heat"], choices["top_p"], choices["top_k"] = 1, 0.95, 20
        tape = metal.Tape()
        tape.step(metal.kernel("choose", S_PARTS=room // 512), [scores, metal.array(tops), rows, metal.array(choices), chosen], (700, room, 8), groups=n, group=32)
        tape.step(metal.kernel("measure"), [scores, metal.array(tops), totals], (700, room), groups=n, group=32)
        tape.step(metal.kernel("lookup"), [scores, totals, metal.array(asks), answers], (vocabulary // 8,), threads=50, group=1)
        metal.submit(tape).wait()
        assert ((chosen.np[:n] == -1) == broken).all()
        assert (np.isfinite(answers.np[:, 1]) == ~broken[asks[:, 0]]).all()


def test_published_vector() -> None:
    assert philox((0, 0, 0, 0), np.zeros(2)) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]


def drawn(scores: np.ndarray, choices: np.ndarray) -> np.ndarray:
    """The first token of as many texts as there are choices. They all have the same scores."""
    n, blocks = len(choices), len(scores) // 64
    tops = np.full((n, 512), -2e30, np.float32)
    tops[:, :blocks] = scores.reshape(blocks, 64).max(-1)
    rows, chosen, tape = metal.array(np.stack([np.arange(n), np.zeros(n), np.zeros(n)], 1).astype(np.int32)), metal.empty(n, np.int32), metal.Tape()
    tape.step(metal.kernel("choose", S_PARTS=1), [metal.array(to_tiles(np.tile(scores, (n, 1)))), metal.array(tops), rows, metal.array(choices), chosen], (blocks, 512, 2), groups=n, group=32)
    metal.submit(tape).wait()
    return chosen.np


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
    how["heat"][slot[5:7]], how["top_p"][slot[5:7]], how["top_k"][slot[5:7]] = 1, 0, (20, 0)
    said = rng.random((slots, vocabulary)) < 0.3
    seen = metal.array(np.packbits(said, axis=1, bitorder="little").view(np.uint32))
    rows, choices = metal.array(np.stack([slot, position, np.zeros(n)], 1).astype(np.int32)), metal.array(how)
    chosen, lines = metal.empty(slots, np.int32), -(-n // (8 * r)) * r
    scores, tops, tape = metal.empty((lines * 8, vocabulary)), metal.array(np.full((lines * 8, room), -2e30, np.float32)), metal.Tape()
    full_rows = metal.empty((lines * 8, 3), np.int32)
    full_rows.np[:] = -1
    full_rows.np[:n] = rows.np
    xs = metal.array(to_tiles(np.pad(x, ((0, lines * 8 - n), (0, 0)))))
    tape.step(metal.kernel(f"dense_{r}{c}", D_SPLIT=False, D_NORM=False, D_ADD=False, D_GLU=False, D_HEAD=True), [xs, packed(w), xs, xs, scores, tops, full_rows, choices, seen], (k // 8, vocabulary // 8, lines, 0.0, room),
              **spread(piece, lines, vocabulary))
    tape.step(metal.kernel("choose", S_PARTS=room // 512), [scores, tops, full_rows, choices, chosen], (vocabulary // 64, room, length), groups=n, group=32)
    metal.submit(tape).wait()
    exact = x.astype(np.float32) @ w.astype(np.float32).T - said[slot] * how["penalty"][slot][:, None]
    got = from_tiles(scores.np, n, vocabulary)
    assert np.abs(got - exact).max() < 1e-4
    for i in range(n):
        assert chosen.np[i] == reference(got[i], how[slot[i]], position[i]), (i, how[slot[i]])


def test_amend() -> None:
    """A guessed token gets the penalty in the rows after it, but only once and not if the text contains it already."""
    vocabulary, room, length = 64 * 20, 512, 30
    scores = rng.normal(size=(12, vocabulary)).astype(np.float32)
    tops = np.full((12, room), -2e30, np.float32)
    tops[:, :20] = scores.reshape(12, 20, 64).max(-1)
    texts, said, choices = rng.integers(0, vocabulary, (3, length)).astype(np.int32), np.zeros((3, vocabulary), bool), np.zeros(3, CHOICE)
    choices["penalty"] = 1.5, 0, 2
    texts[0, 10:15], texts[2, 5:9] = (7, 900, 7, 64, 63), (100, 1279, 0, 5)
    said[0, 64], said[2, 0] = True, True
    rows = np.array([(0, 9, 0), (0, 10, 1), (0, 11, 2), (0, 12, 3), (0, 13, 4), (0, 14, 5), (1, 4, 0), (1, 5, 1), (2, 5, 1), (2, 6, 2), (2, 8, 4), (-1, 0, 0)], np.int32)
    new = {1: {7}, 2: {7, 900}, 3: {7, 900}, 4: {7, 900}, 5: {7, 900, 63}, 8: {100}, 9: {100, 1279}, 10: {100, 1279, 5}}
    want = scores.copy()
    for row, tokens in new.items():
        want[row, list(tokens)] -= choices["penalty"][rows[row, 0]]
    a, b, tape = metal.array(to_tiles(np.pad(scores, ((0, 4), (0, 0))))), metal.array(tops), metal.Tape()
    tape.step(metal.kernel("amend"), [a, b, metal.array(rows), metal.array(choices), metal.array(np.packbits(said, axis=1, bitorder="little").view(np.uint32)), metal.array(texts)],
              (20, room, length), groups=12, group=32)
    metal.submit(tape).wait()
    assert (from_tiles(a.np, 12, vocabulary) == want).all() and (b.np[:, :20] == want.reshape(12, 20, 64).max(-1)).all()


def test_settle() -> None:
    """Which of the chosen tokens count: all up to the first wrong guess, and the one that takes its place."""
    length, blocks, never = 20, 2, 2**31 - 1
    texts = np.tile(np.arange(100, 100 + length, dtype=np.int32), (6, 1))
    parts = [(0, 0, 4, 5, 0), (1, 4, 4, 5, 0), (2, 8, 1, 5, 0), (3, 9, 4, 5, 0), (4, 13, 3, 5, 0), (5, 16, 3, 5, 0), (-1, 0, 0, 0, 0)]
    chosen = np.array([106, 107, 3, 4, 106, 107, 108, 9, 1, 0, 1, 2, 3, -1, 5, 6, 106, 2, 4], np.int32)
    choices = np.zeros(6, CHOICE)
    choices["forced"][3] = 8  # text 3: places 6 and 7 are given
    failed = np.array([never, never, never, 6, 5, 7], np.int32)  # text 5 failed in a row that does not count
    b = [metal.array(v) for v in (np.array(parts, np.int32), chosen, choices, np.zeros((6, blocks * 2), np.uint32), texts, np.zeros(6, np.int32), failed)]
    tape = metal.Tape()
    tape.step(metal.kernel("settle"), b, (blocks, 512, length), threads=7, group=1)
    metal.submit(tape).wait()
    assert b[5].np.tolist() == [8, 9, 6, 8, 6, 7]
    want = [[106, 107, 3], [106, 107, 108, 9], [1], [106, 107, 2], [-1], [106, 2]]
    for slot, tokens in enumerate(want):
        end = 6 + len(tokens)
        assert b[4].np[slot, 6:end].tolist() == tokens and (b[4].np[slot, end:] == texts[slot, end:]).all()
        assert set(np.flatnonzero(np.unpackbits(b[3].np[slot].view(np.uint8), bitorder="little"))) == {t for t in tokens if t >= 0}
    assert b[6].np.tolist() == [never, never, never, 6, 5, never]


def test_find_and_deal() -> None:
    """Where the end of a text stood before, and which guesses get the free rows."""
    slots, length = 9, 700
    texts, last = rng.integers(0, 6, (slots, length)).astype(np.int32), rng.integers(1, length - 20, slots).astype(np.int32)
    last[0], last[1] = 0, 600
    texts[1, 500:601] = texts[1, 100:201]  # longer than what is compared
    turns = [(slot, 0, length) for slot in range(slots)]
    turns[4], turns[5] = (4, 0, last[4] + 1), (5, 0, last[5] + 3)  # at its limit; room for two more
    turns = np.array([*turns, *[(-1, -1, -1)] * 7], np.int32)
    b = {name: metal.array(v) for name, v in dict(turns=turns, last=last, texts=texts, found=np.zeros((16, 2), np.int32), chances=_chances(), parts=np.zeros((16, 5), np.int32), rows=np.zeros((24, 3), np.int32), tally=np.zeros(LEVELS + 1, np.int32)).items()}
    tape = metal.Tape()
    tape.step(metal.kernel("find"), [b[n] for n in ("turns", "last", "texts", "found")], (length,), groups=16, group=256, scratch=32)
    tape.step(metal.kernel("deal"), [b[n] for n in ("turns", "last", "texts", "found", "chances", "parts", "rows", "tally")], (16, 24, STEPS, length), threads=1, group=1)
    metal.submit(tape).wait()

    guesses, chances = [], _chances()
    for slot in range(slots):
        text, end = texts[slot].tolist(), last[slot]
        def match(i: int) -> int:
            n = 0
            while n < LONGEST and n <= i and text[i - n] == text[end - n]:
                n += 1
            return n
        size, place = max(((match(i), i) for i in range(end)), default=(0, 0))
        assert b["found"].np[slot].tolist() == [size, place if size else 0]
        line = text[: end + 1]
        for n in range(1, min(STEPS, turns[slot, 2] - 1 - end) if size else 0):
            line.append(line[place + n])
            guesses.append((-int(chances[size, n]), slot, n, line[end + n]))
    texts_in = [slot for slot in range(slots) if turns[slot, 2] - 1 > last[slot]]
    given = {(slot, n): token for chance, slot, n, token in sorted(guesses)[: 24 - len(texts_in)] if chance}
    parts, rows, at = b["parts"].np, b["rows"].np, 0
    counts = [(slot in texts_in) + sum(s == slot for s, _ in given) for slot in range(slots)]
    assert STEPS in counts
    for slot in sorted(range(slots), key=lambda slot: counts[slot] != STEPS):  # those with all 8 rows first
        count = counts[slot]
        assert parts[slot].tolist() == [slot, at, count, last[slot], 0]
        for n in range(count):
            assert rows[at + n].tolist() == [slot, last[slot] + n, n]
            assert n == 0 or b["texts"].np[slot, last[slot] + n] == given[slot, n]
        at += count
    assert (rows[at:, 0] == -1).all() and (parts[slots:, 2] == 0).all() and at == 24
    assert b["tally"].np[0] == sum(int(chances[b["found"].np[slot, 0], n]) for slot, n in given)
    assert b["tally"].np[1:].tolist() == np.bincount([-chance for chance, *_ in guesses], minlength=LEVELS + 1)[1:].tolist()
