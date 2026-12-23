"""Checks the multiply, normalisation, packing and lookup kernels against NumPy on small random data. Read-only, a few ms of GPU time."""

import numpy as np
import pytest

from rigel import metal
from rigel.layout import from_tiles, to_tiles
from rigel.model import spread

rng = np.random.default_rng(0)


def packed(w: np.ndarray, glu: bool = False, scale: np.ndarray | None = None) -> metal.Buffer:
    """Packs a [outputs, inputs] table with the GPU kernel, with the scale of the normalisation before it if there is one."""
    o, k = w.shape
    out = metal.empty((-(-o // 64) * 64, k), np.float16)
    tape, source, bad = metal.Tape(), metal.array(w.astype(np.float16)), metal.empty(1, np.uint32)
    kernel, factor = metal.kernel("pack", P_TYPE=1, P_FOLD=scale is not None), metal.array(scale) if scale is not None else out
    if glu:
        for half in (1, 2):
            tape.step(kernel, [source[(half - 1) * o // 2 :], out, factor, bad], (0, k, o // 2, 0, half), threads=(k, o // 2), group=(32, 8))
    else:
        tape.step(kernel, [source, out, factor, bad], (0, k, o, 0, 0), threads=(k, o), group=(32, 8))
    metal.submit(tape).wait()
    assert not bad.np[0]
    return out


def run_dense(x: np.ndarray, w: np.ndarray, *, how: tuple[int, int, bool, int], glu: bool = False, residual: np.ndarray | None = None, scale: np.ndarray | None = None) -> np.ndarray:
    rows, k = x.shape
    o = -(-w.shape[0] // 64) * 64
    n = o // 2 if glu else o
    r, c, split, _ = how
    lines = -(-rows // (8 * r)) * r
    y = metal.empty((lines * 8, n), np.float16)
    tape = metal.Tape()
    res = metal.array(to_tiles(residual)) if residual is not None else y
    kernel = metal.kernel(f"dense_{r}{c}", D_SPLIT=split, D_NORM=scale is not None, D_ADD=residual is not None, D_GLU=glu, D_HEAD=False)
    tape.step(kernel, [metal.array(to_tiles(x)), packed(w, glu, scale), y, res, *[y] * 5], (k // 8, n // 8, lines, 1e-6, 0), **spread(how, lines, o))
    metal.submit(tape).wait()
    return from_tiles(y.np, rows, n)


@pytest.mark.parametrize("rows,how", [(1, (1, 8, True, 8)), (5, (1, 8, True, 4)), (32, (1, 8, False, 4)), (48, (2, 8, True, 4)), (64, (2, 8, False, 3)), (32, (2, 4, True, 8)),
                                      (48, (2, 4, False, 4)), (32, (4, 4, False, 2)), (96, (4, 4, False, 5)), (64, (4, 4, True, 4))])
@pytest.mark.parametrize("glu", [False, True])
def test_dense(rows: int, how: tuple[int, int, bool, int], glu: bool) -> None:
    k, o = 256, 384
    x, w = rng.normal(size=(rows, k)).astype(np.float16), (rng.normal(size=(o, k)) * 0.05).astype(np.float16)
    full = x.astype(np.float32) @ w.astype(np.float32).T
    want = full[:, : o // 2] / (1 + np.exp(-full[:, : o // 2])) * full[:, o // 2 :] if glu else full
    residual = rng.normal(size=want.shape).astype(np.float16)
    got = run_dense(x, w, how=how, glu=glu, residual=residual)
    assert np.abs(got - (want + residual)).max() < 4e-3
    # The same with a normalisation in front.
    scale, f = rng.normal(1, 0.3, k).astype(np.float32), x.astype(np.float32) * 7
    full = f / np.sqrt((f**2).mean(-1, keepdims=True) + 1e-6) * scale @ w.astype(np.float32).T
    want = full[:, : o // 2] / (1 + np.exp(-full[:, : o // 2])) * full[:, o // 2 :] if glu else full
    got = run_dense(x * 7, w, how=how, glu=glu, scale=scale)
    assert np.abs(got - want).max() < 4e-3


def test_embed() -> None:
    table, tokens = rng.normal(size=(192, 64)).astype(np.float16), rng.integers(0, 192, 11)
    y = metal.empty((16, 64), np.float16)
    tape = metal.Tape()
    texts, rows = np.zeros((3, 20), np.int32), np.stack([np.arange(11) % 3, np.arange(11), np.zeros(11)], 1).astype(np.int32)
    texts[rows[:, 0], rows[:, 1]] = tokens
    rows[4, 0] = -1
    scale = rng.normal(1, 0.1, 64).astype(np.float32)
    tape.step(metal.kernel("embed"), [packed(table, scale=scale), metal.array(texts), metal.array(rows), y, metal.array(scale)], (11, 8, 20), groups=(8, 2), group=32)
    metal.submit(tape).wait()
    want = table[tokens]
    want[4] = 0
    assert np.abs(from_tiles(y.np, 11, 64) - want).max() < 4e-3


def test_pack_bfloat16() -> None:
    values = rng.normal(size=(64, 16)).astype(np.float32)
    bits = (values.view(np.uint32) >> 16).astype(np.uint16)
    source, out = metal.array(np.concatenate([np.zeros(3, np.uint16), bits.reshape(-1)])), metal.empty((64, 16), np.float16)
    tape = metal.Tape()
    tape.step(metal.kernel("pack", P_TYPE=0, P_FOLD=False), [source, out, out, metal.empty(1, np.uint32)], (3, 16, 64, 0, 0), threads=(16, 64), group=(16, 8))
    metal.submit(tape).wait()
    want = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
    back = out.np.reshape(2, 8, 64)  # [input tile, output tile, 8 inputs x 8 outputs]
    from rigel.layout import CELL
    assert np.array_equal(back[:, :, CELL].reshape(2, 8, 8, 8).transpose(1, 3, 0, 2).reshape(64, 16), want)
