"""How fast is rigel next to mlx-lm on this Mac? Both write the same number of tokens with the same model.

What it does   In every round one program per engine runs, one after the other. Each loads the model and writes all texts twice:
               it always takes the likeliest token, and no text ends early. Only the second time counts, so loading and warming
               up do not. Prints every round, and at the end the middle one of each engine.
How to run     from rigel's folder: uv run --group bench rigel run --alone -- python -m bench.speed
Changes        Nothing on disk. With the 0.8B model it takes about ten minutes on an M1 and two on an M1 Max.
Read it as     mlx-lm runs with its own default settings, in bfloat16, the format of the model file. rigel calculates in
               float16. GB is the most memory the program has held; mlx-lm's includes what it keeps in reserve.
               The times are clean only if nothing else runs. `rigel run --alone` says at the end whether the GPU was free, but it
               cannot tell on a virtual Mac.
"""

import argparse
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable

from rigel import memory
from rigel.chat import Chat, find

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", type=find, default="Qwen/Qwen3.5-0.8B")
parser.add_argument("--texts", type=int, default=32, help="written at the same time")
parser.add_argument("--tokens", type=int, default=512, help="to write per text")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--engine", choices=("mlx-lm", "rigel"), help="one round of only this one, in this program")
args = parser.parse_args()

# Of different lengths, like real prompts. When a group of prompts is equally long, mlx-lm 0.32.2 keeps a mask that hides
# nothing, and then does not use its packed kernel for the recurrent layers. On GitHub's M1 Macs no difference showed, but
# times there vary by 10% and more.
PROMPTS = [f"Here is a long story about the number {i + 1}{' and its neighbours' * (i % 8)}." for i in range(args.texts)]


def mlx_lm() -> Callable[[], int]:
    from mlx_lm import load
    from mlx_lm.generate import BatchGenerator

    model, tokenizer = load(str(args.model))

    def write() -> int:
        writer, count = BatchGenerator(model, completion_batch_size=args.texts), 0
        writer.insert([tokenizer.encode(p) for p in PROMPTS], [args.tokens] * args.texts)
        while new := writer.next_generated():
            count += len(new)
        writer.close()
        return count

    return write


def rigel() -> Callable[[], int]:
    model = Chat(args.model, batch=args.texts)
    return lambda: sum(len(w.tokens) for w in model.write(PROMPTS, args.tokens, stops=()))


if args.engine:
    write = {"mlx-lm": mlx_lm, "rigel": rigel}[args.engine]()
    write()
    start = time.perf_counter()
    count = write()
    took = time.perf_counter() - start
    assert count == args.texts * args.tokens
    print(f"{args.engine:8s}{took:6.1f} s  {count / took:6,.0f} tokens/s  {memory.held(os.getpid())[1] / 2**30:.1f} GB")
    sys.exit()

print(f"{args.texts} texts of {args.tokens} tokens", flush=True)
seconds: dict[str, list[float]] = {"mlx-lm": [], "rigel": []}
for _ in range(args.rounds):
    for engine, rounds in seconds.items():
        line = subprocess.run([sys.executable, "-m", "bench.speed", *sys.argv[1:], "--engine", engine], check=True, stdout=subprocess.PIPE, text=True).stdout
        print(line, end="", flush=True)
        rounds.append(float(line.split()[1]))
theirs, ours = map(statistics.median, seconds.values())
print(f"Middle round of each: mlx-lm {theirs:.1f} s, rigel {ours:.1f} s. So rigel was {theirs / ours:.1f} times as fast.")
