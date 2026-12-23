"""Finds out what prompts have in common at their start, so that it is read only once.

This saves most of the reading when one prompt is answered several times, when many questions are about one document, or
when every question of a test comes after the same examples. engine.py uses it by itself. Plain arithmetic, changes nothing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

WORTH = 256  # a beginning is read on its own only if that saves the reading of so many tokens
COPY = 8  # going on from it costs a copy of the model's memory, which takes about as long as reading a few tokens


def _alike(a: np.ndarray, b: np.ndarray) -> int:
    """How many tokens two prompts have in common at their start."""
    n = min(len(a), len(b))
    other = np.flatnonzero(a[:n] != b[:n])
    return int(other[0]) if other.size else n


def common(prompts: Sequence[Sequence[int]], costs: Sequence[float] | None = None) -> list[tuple[int, list[int]]]:
    """Groups of prompts that begin the same way: (tokens in common, members). A member is the number of a prompt or, from
    len(prompts) on, an earlier group of this list, whose prompts have even more in common. Nobody is in two groups.
    costs: what keeping a beginning until this prompt has started costs, in tokens that could be read in that time."""
    costs = list(costs or [0] * len(prompts))
    cut = [np.asarray(p, ">i4") for p in prompts]  # highest byte first, so that they can be sorted as bytes
    order = sorted(range(len(cut)), key=lambda i: cut[i].tobytes())
    groups: list[tuple[int, list[int]]] = []
    # Prompts with a common beginning are now neighbours. The stack holds the beginnings that the present prompt shares with
    # earlier ones, the longest on top: (tokens, members so far). At the bottom is the empty one, which all share.
    stack: list[tuple[int, list[int]]] = [(0, [])]
    for i, number in enumerate(order):
        tokens = _alike(cut[number], cut[order[i + 1]]) if i + 1 < len(order) else 0
        if tokens > stack[-1][0]:
            stack.append((tokens, [number]))
            continue
        stack[-1][1].append(number)
        while stack[-1][0] > tokens:  # the next prompt does not begin like this any more
            length, members = stack.pop()
            outer = max(tokens, stack[-1][0])
            cost = sum(costs[m] for m in members)
            if (len(members) - 1) * (length - outer) - len(members) * COPY - cost >= WORTH:
                groups.append((length, members))
                costs.append(cost)
                members = [len(costs) - 1]
            if stack[-1][0] < tokens:
                stack.append((tokens, members))
            else:
                stack[-1][1].extend(members)
    return groups
