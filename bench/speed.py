"""How fast is rigel next to mlx-lm on this Mac? Both write the same number of tokens with the same model.

What it does   Starts one program per engine, one after the other. Each loads the model and writes all texts twice: it always
               takes the likeliest token, and no text ends early. Only the second time counts, so loading and warming up do
               not. Prints seconds, tokens per second and the most memory that the program has held.
How to run     from rigel's folder: uv run --group bench rigel run -- python -m bench.speed
Changes        Nothing on disk. Takes about a minute with the 0.8B model on an M1 Max.
Read it as     Clean only if nothing else uses the GPU; `rigel run` says at the end whether that was so.
"""

import argparse
import os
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
parser.add_argument("--engine", choices=("mlx-lm", "rigel"), help="only this one, in this program")
args = parser.parse_args()
PROMPTS = [f"Here is a long story about the number {i + 1}." for i in range(args.texts)]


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


if not args.engine:
    for engine in ("mlx-lm", "rigel"):
        subprocess.run([sys.executable, "-m", "bench.speed", *sys.argv[1:], "--engine", engine], check=True)
    sys.exit()

write = {"mlx-lm": mlx_lm, "rigel": rigel}[args.engine]()
write()
start = time.perf_counter()
count = write()
took = time.perf_counter() - start
assert count == args.texts * args.tokens
print(f"{args.engine:8s}{args.texts} texts of {args.tokens} tokens in {took:.1f} s: {count / took:,.0f} tokens/s, {memory.held(os.getpid())[1] / 2**30:.1f} GB at most")
