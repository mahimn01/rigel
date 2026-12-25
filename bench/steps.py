"""Where the time of one written token goes, step by step, with the full model and real texts.

What it does   Fills the slots with real texts and times every step of every layer on its own, in bursts of about a
               millisecond, all of them in turn, several rounds, taking the best of each. Adds them up per kind.
How to run     from rigel's folder: uv run rigel run --alone --memory 3 -- python -m bench.steps --rows 32 --history 4000
Changes        Nothing on disk. Takes 2-5 GB of memory and one or two seconds of GPU time.
Read it as     Close to a quiet GPU even when something else is running, because the best bursts slip in between.
"""

from collections import defaultdict
from collections.abc import Callable

import numpy as np

from bench.real import options, prepare
from rigel import metal
from rigel.model import Recurrent

parser = options(__doc__)
parser.add_argument("--rounds", type=int, default=8)
parser.add_argument("--repeats", type=int, default=4)
args = parser.parse_args()
n, h, lines = args.rows, args.history, -(-args.rows // 8)
model, _ = prepare(args, 8)
pages = h // 256 + 1

steps: list[tuple[str, metal.Tape, float]] = []  # kind, its steps, multiply-adds


def add(kind: str, record: Callable[[metal.Tape], None], macs: float = 0.0) -> None:
    tape = metal.Tape()
    record(tape)
    steps.append((kind, tape, macs))


def table(kind: str, x: metal.Buffer, w: metal.Buffer, y: metal.Buffer, **how: bool) -> None:
    add(kind, lambda t: model._dense(t, x, w, y, lines, **how), np.prod(w.shape) * n)


for m, up, down in model.layers:
    kind = "recurrent" if isinstance(m, Recurrent) else "attention"
    table(f"{kind} in", model.h, m.enter, model.entered, norm=True)
    if isinstance(m, Recurrent):
        add("recurrent state", lambda t: model._recurrent(t, m, model.writing, n, 0))
    else:
        add("attention history", lambda t: model._attention(t, m, model.writing, n, False, pages))
    table(f"{kind} out", model.mixed, m.leave, model.inner, add=True)
    table("feed-forward in", model.h, up, model.inner, norm=True, glu=True)
    table("feed-forward out", model.inner, down, model.entered, add=True)

model.write([(slot, h, h) for slot in range(n)], pages).wait()  # leaves real numbers in all buffers
start = model.writing.np.copy()
best = [np.inf] * len(steps)
head = np.inf
for _ in range(args.rounds):
    for i, (kind, tape, _) in enumerate(steps):
        best[i] = min(best[i], metal.submit(tape, args.repeats).wait() / args.repeats * 1e3)
    model.writing.np[:] = start
    tape = metal.Tape()
    model._choose(tape, model.h, model.writing, n)
    head = min(head, metal.submit(tape).wait() * 1e3)

time, macs, count = defaultdict(float), defaultdict(float), defaultdict(int)
for (kind, _, work), ms in zip(steps, best):
    time[kind], macs[kind], count[kind] = time[kind] + ms, macs[kind] + work, count[kind] + 1
time["scores and choice"], macs["scores and choice"], count["scores and choice"] = head, np.prod(model.head.shape) * n, 1
for kind, ms in time.items():
    print(f"  {kind:18s} {count[kind]:3d} x {ms / count[kind] * 1e3:6.0f} us = {ms:6.2f} ms" + (f"   {macs[kind] / ms / 1e9:5.2f} trillion multiply-adds/s" if macs[kind] else ""))
total = sum(time.values())
print(f"  all {total:.2f} ms per step = {n / total * 1e3:,.0f} tokens/s")
