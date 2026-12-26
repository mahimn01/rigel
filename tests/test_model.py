"""Compares rigel with transformers (32-bit, on the CPU) on the first 4 layers and 8,192 words of real models: Qwen3.5
(three recurrent layers and one with attention) and Granite (attention only). The expected numbers come from
make_reference.py. Read-only, at most 2.5 GB of memory. A model that is not on this computer is skipped."""

from pathlib import Path

import numpy as np
import pytest

from rigel.layout import from_tiles
from rigel.model import Model
from rigel.weights import Files
from tests.make_reference import LAYERS, LENGTHS, MODELS, NEW, clip, need


@pytest.mark.parametrize("bits,limit", [(16, 0.0015), (8, 0.006)])  # for comparison: transformers in float16 is off by 0.001, in bfloat16 by 0.008
@pytest.mark.parametrize("name", MODELS)
def test_read_and_write(name: str, bits: int, limit: float) -> None:
    want, slots = np.load(Path(__file__).with_name(f"reference_{name}.npz")), [3, 0, 2]
    model = Model(clip(Files(need(name))), slots=4, length=1024, rows=512, layers=LAYERS, history_bits=bits)
    model.table.np[:] = np.random.default_rng(0).permutation(model.pages).reshape(model.table.shape)
    model.choices.np[:] = 0
    for i, (slot, n) in enumerate(zip(slots, LENGTHS)):  # it goes on with the given words, so that every step can be compared
        model.texts.np[slot, : n + NEW] = want[f"text{i}"]
        model.choices.np["forced"][slot] = n + NEW
        model.last.np[slot] = n - 1
    scores = lambda: from_tiles(model.scores.np, 3, model.shape.vocabulary).copy()

    # The log-probabilities of its own words, read in one go: at the places after which the expected scores are known.
    asks = [(i, n - 1 + j, int(want[f"text{i}"][n + j])) for i, n in enumerate(LENGTHS) for j in range(NEW)]
    answers = model.read([(slot, 0, n + NEW - 1, 0) for slot, n in zip(slots, LENGTHS)], asks=asks)
    answers.wait()
    exact = [want[f"scores{i}"][j].astype(np.float64) for i in range(3) for j in range(NEW)]
    logs = np.array([s[token] - s.max() - np.log(np.exp(s - s.max()).sum()) for s, (_, _, token) in zip(exact, asks)])
    gaps, typical = np.abs(answers.answers.np[:, 1] - logs), np.sqrt((logs**2).mean())
    off = np.sqrt((gaps**2).mean())
    print(f"{name}, {bits} bits: a log-probability is off by {off:.5f} (at most {gaps.max():.5f}), that is {off / typical:.6f} of a typical one ({typical:.1f})")
    assert off < limit / 4 * typical and gaps.max() < limit * typical  # the error grows with the distance to the best score: transformers in float16 is off by 0.000375 of it (Granite)

    # The beginnings, the first one in two parts, then token by token.
    model.read([(3, 0, 40, 0)]).wait()
    model.read([(3, 40, 261, 40), (0, 0, 77, 0), (2, 0, 8, 0)], choose=[0, 1, 2]).wait()
    got = [scores()]
    for i in range(NEW - 1):
        model.write([(slot, n, n + NEW) for slot, n in zip(slots, LENGTHS)], 2).wait()
        got.append(scores())
    for i, n in enumerate(LENGTHS):
        mine, exact = np.stack(got)[:, i], want[f"scores{i}"]
        off, spread = np.sqrt(((mine - exact) ** 2).mean()), exact.std()
        print(f"{name}, {bits} bits, text of {n}: a score is off by {off / spread:.5f} of the spread (at most {np.abs(mine - exact).max() / spread:.4f}), same best word in {(mine.argmax(-1) == exact.argmax(-1)).sum()} of {NEW}")
        assert off < limit * spread


@pytest.mark.parametrize("layer", range(3))
def test_a_full_state_is_noticed(layer: int) -> None:
    """A number in the state of a recurrent layer has become too large for 16 bits. The next attention layer notices it, whether
    the text is read on, written, or written with guesses."""
    model = Model(clip(Files(need("0.8B"))), slots=8, length=256, rows=256, layers=LAYERS)
    model.table.np[:] = np.arange(model.pages).reshape(model.table.shape)
    model.choices.np[:] = 0
    model.texts.np[:3, :48] = np.random.default_rng(1).integers(0, 8192, (3, 48))
    model.read([(slot, 0, 40, 0) for slot in range(3)], choose=[0, 1]).wait()
    model.layers[layer][0].by_slot[1].np[:3, 2, 77] = np.inf
    model.read([(2, 40, 8, 40)]).wait()
    model.write([(0, 40, 60)], 1).wait()
    model.write([(1, 40, 60)], 1, rows=8).wait()
    assert model.failed.np[:3].tolist() == [40, 40, 40]
