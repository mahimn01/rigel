"""What guessing ahead brings: how often guesses are right, and how much faster texts get written.

What it does   --rates looks up, at every place of some finished texts, where the last tokens stood before, and counts how often
               the token that came after them there is right again. RIGHT in rigel/model.py comes from this. Uses only the processor.
               Without --rates it lets the model go on with the middle of these texts, with usual settings for drawing words. In
               turn it calculates different numbers of rows per step: one per text without guesses, then more and more with them.
How to run     from rigel's folder: uv run rigel run --share -- python -m bench.guess --rates TEXTS.jsonl.gz
                                    uv run rigel run --alone --memory 4 -- python -m bench.guess --rows 32 --history 4000 TEXTS.jsonl.gz
Input          Files with one JSON object per line and the text in "text", best written by the same model for the same kind of task.
               Without a file: files of Python's own library.
Changes        Nothing on disk. Takes 2-6 GB of memory and up to a minute of GPU time.
Read it as     Tokens per second of GPU time while writing. Reading and what the processor does between the steps are not in it.
"""

import gzip
import json

import numpy as np
from transformers import AutoTokenizer

from bench.real import long_texts, options
from rigel.layout import pad8
from rigel.model import LEVELS, LONGEST, PAGE, Model

SIZES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)

parser = options(__doc__)
parser.add_argument("files", nargs="*")
parser.add_argument("--rates", action="store_true")
parser.add_argument("--wide", type=int, nargs="+", help="rows per step to try, multiples of 8")
parser.add_argument("--steps", type=int, default=8, help="per burst")
parser.add_argument("--bursts", type=int, default=12, help="per number of rows")
args = parser.parse_args()
tokenizer = AutoTokenizer.from_pretrained(args.model)
texts = [tokenizer.encode(json.loads(line)["text"], add_special_tokens=False) for file in args.files for line in gzip.open(file, "rt")]
texts = texts or [part.tolist() for part in long_texts(tokenizer, 20000).reshape(-1, 5000)]


def rates() -> None:
    hits, right = dict.fromkeys(SIZES, 0), dict.fromkeys(SIZES, 0)
    for text in texts:
        last = {size: {} for size in SIZES}  # where these tokens stood the last time
        for i in range(1, len(text)):
            endings = [(size, tuple(text[i - size : i])) for size in SIZES if size <= i]
            size, at = max(((size, last[size][ending]) for size, ending in endings if ending in last[size]), default=(0, 0))
            if size:
                hits[size] += 1
                right[size] += text[at] == text[i]
            for size, ending in endings:
                last[size][ending] = i
    places = sum(map(len, texts))
    print(f"{len(texts)} texts, {places:,} tokens")
    for size in SIZES:
        print(f"  longest match {size:2d}{'+' if size == LONGEST else ' '}: {hits[size] / places:6.1%} of all places, right {right[size] / max(hits[size], 1):6.1%}")


def speed() -> None:
    n, h = args.rows, args.history
    long = sorted((t for t in texts if len(t) > h), key=len)[-n:]
    long = [long[i % len(long)] for i in range(n)]
    wide = [None, *(args.wide or range(pad8(n), Model.widest(pad8(n)) + 1, 8))]
    m = Model(args.model, slots=n, length=h + 8 * args.steps * (args.bursts + 1) * len(wide))
    m.table.np[:] = np.arange(m.pages).reshape(m.table.shape)
    for name, value in dict(heat=0.6, top_p=0.95, top_k=20, penalty=1.5, forced=0).items():
        m.choices.np[name] = value
    m.choices.np["seed"] = np.arange(2 * m.slots).reshape(-1, 2)
    for slot, text in enumerate(long):
        start = (len(text) - h) // 2 if len(text) < 2 * h else h // 2  # somewhere in the middle, where a text knows what it is about
        m.texts.np[slot, :h] = text[start : start + h]
        for token in text[start : start + h]:
            m.seen.np[slot, token // 32] |= np.uint32(1 << token % 32)
        for at in range(0, h, m.rows):
            count = min(m.rows, h - at)
            m.read([(slot, at, count, at)], choose=[0] if at + count == h else [])
    turns, last = [(slot, h, m.length) for slot in range(n)], np.full(n, h)
    seconds, tokens, hoped = {w: [] for w in wide}, {w: [] for w in wide}, dict.fromkeys(wide, 0.0)
    for burst in range(-1, args.bursts):  # the first round warms up
        for w in wide:
            ticket = m.write(turns, min((last.max() + 8 * args.steps) // PAGE + 1, m.places), args.steps, w)
            took = ticket.wait()
            places = ticket.places.np[:n].copy()
            if burst >= 0:
                seconds[w].append(took / args.steps)
                tokens[w].append((places - last).sum() / args.steps)
                hoped[w] += ticket.levels.np[0] / LEVELS / args.steps
            last = places
    print(f"{n} texts, {h} tokens at the start and {last.mean():.0f} at the end; {len(set(map(id, long)))} of the texts are different")
    base = np.sum(tokens[None]) / np.sum(seconds[None])
    for w in wide:
        rate = np.sum(tokens[w]) / np.sum(seconds[w])
        spread = np.std(np.array(tokens[w]) / np.array(seconds[w])) / rate / len(seconds[w]) ** 0.5
        print(f"  {'no guesses' if w is None else f'{w:3d} rows  '}: {np.mean(seconds[w]) * 1e3:6.2f} ms per step (best {np.min(seconds[w]) * 1e3:6.2f}), {np.mean(tokens[w]) / n:5.2f} tokens per step and text ({1 + hoped[w] / args.bursts / n:4.2f} expected), {rate:6,.0f} tokens/s, {rate / base:4.2f} times (+-{spread:.0%})")
    print("  " + repr(tokenizer.decode(m.texts.np[0, h : h + 60])))


rates() if args.rates else speed()
