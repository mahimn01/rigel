"""Finds the best way to spread each kind of multiplication over the GPU, for a given number of rows.

What it does   Loads a model and runs each kind of multiplication through all layers, one after the other, so that the
               weights come from memory as in real use. Tries many shapes (see kernels/10_dense.metal), all of them in
               turn, several rounds, and prints the best of each kind. share() in rigel/model.py is set from this.
How to run     from rigel's folder: uv run rigel run --alone --memory 3 -- python -m bench.tune --rows 8 32 64
Changes        Nothing on disk. Takes 2 GB of memory for the 0.8B model and a few seconds of GPU time.
"""

import argparse

import numpy as np

from rigel import metal
from rigel.chat import find
from rigel.model import Model, Recurrent, spread

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=find, default="Qwen/Qwen3.5-0.8B")
parser.add_argument("--rows", type=int, nargs="+", default=[32])
parser.add_argument("--rounds", type=int, default=6)
parser.add_argument("--show", type=int, default=4)
args = parser.parse_args()

model = Model(args.model, slots=8, length=256, rows=max(args.rows))
s = model.shape
model.h.np[:] = np.random.default_rng(0).normal(size=(1, s.width))
KINDS = {  # input, tables, output, settings
    "recurrent in": (model.h, [m.enter for m, *_ in model.layers if isinstance(m, Recurrent)], model.entered, dict(D_NORM=True, D_GLU=False, D_ADD=False)),
    "attention in": (model.h, [m.enter for m, *_ in model.layers if not isinstance(m, Recurrent)], model.entered, dict(D_NORM=True, D_GLU=False, D_ADD=False)),
    "mixer out": (model.mixed, [m.leave for m, *_ in model.layers], model.inner, dict(D_NORM=False, D_GLU=False, D_ADD=True)),
    "feed-forward in": (model.h, [up for _, up, _ in model.layers], model.inner, dict(D_NORM=True, D_GLU=True, D_ADD=False)),
    "feed-forward out": (model.inner, [down for *_, down in model.layers], model.entered, dict(D_NORM=False, D_GLU=False, D_ADD=True)),
}

for n in args.rows:
    lines = -(-n // 8)
    tries = []
    for kind, (x, tables, y, settings) in KINDS.items():
        for r, c in ((1, 8), (2, 8), (2, 4), (4, 4)):
            for split, groups in ((False, 1), (False, 2), (False, 4), (False, 8), (True, 2), (True, 4), (True, 8), (True, 16)):
                how = r, c, split, groups
                blocks, inputs = tables[0].shape[0] // 64, tables[0].shape[1] // 8
                units = lines // r * blocks * 8 // c * (groups if split else 1)
                if lines % r or spread(how, lines, 64)["scratch"] > 32768 or units < 100 or (split and units > 4000):
                    continue
                tape = metal.Tape()
                kernel = metal.kernel(f"dense_{r}{c}", D_SPLIT=split, D_HEAD=False, **settings)
                for w in tables:
                    tape.step(kernel, [x, w, y, y, *[y] * 5], (inputs, w.shape[0] // (16 if settings["D_GLU"] else 8), lines, 1e-6, 0), **spread(how, lines, w.shape[0]))
                tries.append((kind, how, tape, sum(np.prod(w.shape) for w in tables) * n, sum(w.nbytes for w in tables)))
    best = [np.inf] * len(tries)
    for _ in range(args.rounds):
        for i, (_, _, tape, *_) in enumerate(tries):
            best[i] = min(best[i], metal.submit(tape).wait())
    print(f"{n} rows, trillion multiply-adds/s (and GB/s of weights if each is read once):")
    for kind in KINDS:
        own = sorted((t, i) for i, t in enumerate(best) if tries[i][0] == kind)
        print(f"  {kind:17s}" + "   ".join(f"{tries[i][1][0]}x{tries[i][1][1]} {'split' if tries[i][1][2] else 'whole'}{tries[i][1][3]:<2d} {tries[i][3] / t / 1e12:.2f} ({tries[i][4] / t / 1e9:.0f})" for t, i in own[: args.show]))
