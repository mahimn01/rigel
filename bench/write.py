"""How fast rigel writes with the full model, going on with real texts.

What it does   Fills the slots with real texts, then writes in short bursts, with usual settings for drawing words.
               Prints the speed of reading and writing and the GPU time per step.
How to run     from rigel's folder: uv run rigel run --alone --memory 3 -- python -m bench.write --rows 32 --history 4000
Changes        Nothing on disk. Takes 2-5 GB of memory and a few seconds of GPU time.
Read it as     Clean only if nothing else uses the GPU.
"""

import numpy as np

from bench.real import options, prepare

parser = options(__doc__)
parser.add_argument("--burst", type=int, default=16, help="tokens per text in one burst")
parser.add_argument("--bursts", type=int, default=6)
args = parser.parse_args()
n, h = args.rows, args.history
model, tokenizer = prepare(args, args.burst * args.bursts)

times, model.last.np[:n] = [], h
for burst in range(args.bursts):
    at = h + burst * args.burst
    times.append(model.write([(slot, h, model.length) for slot in range(n)], (at + args.burst) // 256 + 1, args.burst).wait() / args.burst * 1e3)
print("GPU ms per step, burst by burst: " + " ".join(f"{t:.2f}" for t in times))
print(f"best {min(times):.2f} ms = {n / min(times) * 1e3:,.0f} tokens/s; median {np.median(times):.2f} ms = {n / np.median(times) * 1e3:,.0f} tokens/s")
for slot in range(min(n, 2)):
    print(repr(tokenizer.decode(model.texts.np[slot, h - 12 : h + 1])), "->", repr(tokenizer.decode(model.texts.np[slot, h + 1 : h + 60])))
