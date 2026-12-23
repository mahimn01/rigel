"""The tiled layout in NumPy, for tests and for moving activations in and out. Mirrors kernels/00_common.metal."""

from __future__ import annotations

import numpy as np

_R, _C = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
CELL = ((_R & 4) << 3 | (_C & 4) << 2 | (_R & 3) << 2 | (_C & 3)).reshape(-1)  # place in the tile of value (row, column)
_INVERSE = np.argsort(CELL)


def pad8(n: int) -> int:
    return -(-n // 8) * 8


def to_tiles(x: np.ndarray) -> np.ndarray:
    """[rows, channels] -> tiled, with the rows filled up to a multiple of 8 by zeros."""
    rows, n = x.shape
    full = np.zeros((pad8(rows), n), x.dtype)
    full[:rows] = x
    t = full.reshape(-1, 8, n // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    return t[:, _INVERSE].reshape(pad8(rows), n)


def from_tiles(t: np.ndarray, rows: int, n: int) -> np.ndarray:
    """The reverse: a tiled array back to [rows, channels]."""
    full = t.reshape(-1)[: pad8(rows) * n].reshape(-1, 64)[:, CELL].reshape(-1, n // 8, 8, 8).transpose(0, 2, 1, 3)
    return full.reshape(-1, n)[:rows]
