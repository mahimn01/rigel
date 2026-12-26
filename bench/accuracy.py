"""How close are rigel and mlx-lm to the exact model? Compares their next-token probabilities on real texts.

What it does   Takes four long texts and asks for the probabilities of the next token at many places in them:
               1. transformers in 32-bit on the CPU: the reference,
               2. rigel, reading (many tokens at once) and writing (one token at a time),
               3. mlx-lm in bfloat16, as it runs by default,
               4. mlx-lm in float16, the format of rigel.
               Prints how far 2, 3 and 4 are from 1. KL is the usual measure of the difference between two distributions
               (0 = the same); "flips" is how often the likeliest token is a different one, and how much less likely that one is
               according to 1.
How to run     from rigel's folder: uv run --group bench rigel run --memory 4 -- python -m bench.accuracy --keep SOME_FOLDER
               The parts run one after the other: --only reference (about a minute of CPU), then --only rigel, --only mlx,
               --only mlx-float16.
               Long texts: --length 8000 --start 6400 looks only at the places after token 6,400 (5 minutes of CPU).
Changes        Writes only into the folder given with --keep (about 300 MB of probabilities, can be deleted).
"""

import argparse
import os
import time
from functools import partial
from pathlib import Path

import numpy as np

from bench.real import long_texts
from rigel.chat import find

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=find, default="Qwen/Qwen3.5-0.8B")
parser.add_argument("--length", type=int, default=1600)
parser.add_argument("--start", type=int, default=0, help="look only at places after this many tokens")
parser.add_argument("--every", type=int, default=25, help="look at every n-th place")
parser.add_argument("--keep", type=Path, required=True)
parser.add_argument("--only", choices=["reference", "rigel", "mlx", "mlx-float16"])
parser.add_argument("--ways", nargs="+", default=["reading", "writing"])
parser.add_argument("--bits", type=int, default=8, help="how rigel stores the attention history")
args = parser.parse_args()
args.keep.mkdir(parents=True, exist_ok=True)
places = np.arange(args.start + args.every - 1, args.length, args.every)
TEXTS = 4


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x -= x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def reference() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    texts = long_texts(AutoTokenizer.from_pretrained(args.model), args.length + 1)
    torch.set_num_threads(4)
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"  # the threads that load a model can block each other for ever (transformers 5.27.1)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    out = np.zeros((TEXTS, len(places), model.config.get_text_config().vocab_size), np.float32)
    with torch.inference_mode():
        for i, text in enumerate(texts):
            hidden = model.model(input_ids=torch.tensor(text[None, : args.length], dtype=torch.long)).last_hidden_state[0, places]
            out[i] = model.lm_head(hidden).numpy()
    np.save(args.keep / "texts.npy", texts)
    np.save(args.keep / "reference.npy", out)


def report(name: str, got: np.ndarray, start: float) -> None:
    want, texts = np.load(args.keep / "reference.npy", mmap_mode="r"), np.load(args.keep / "texts.npy")
    kl, off, gaps = [], [], []
    for i in range(TEXTS):
        for j, place in enumerate(places):
            p, q = log_softmax(want[i, j]), log_softmax(got[i, j])
            kl.append((np.exp(p) * (p - q)).sum())
            off.append(abs(p[texts[i, place + 1]] - q[texts[i, place + 1]]))
            gaps.append(p.max() - p[q.argmax()])
    print(f"{name:28s} KL mean {np.mean(kl):.2e}, worst {np.max(kl):.2e}   log-probability of the real next token off by {np.mean(off):.4f} on average, {np.max(off):.3f} at most"
          f"   flips {np.count_nonzero(gaps)}/{len(gaps)}, to a token at most {1 - np.exp(-np.max(gaps)):.0%} less likely   ({time.perf_counter() - start:.0f} s)")


def rigel() -> None:
    from rigel.layout import from_tiles
    from rigel.model import Model

    texts = np.load(args.keep / "texts.npy")
    model = Model(args.model, slots=8, length=args.length + 8, history_bits=args.bits)
    model.table.np[:] = np.arange(model.pages).reshape(model.table.shape)
    scores = lambda: from_tiles(model.scores.np, TEXTS, model.shape.vocabulary).copy()
    for way in args.ways:
        start, got = time.perf_counter(), []
        model.texts.np[:TEXTS, : args.length + 1] = texts
        model.choices.np[:] = 0
        model.choices.np["forced"] = args.length + 8  # goes on with the given words
        for at in range(0, args.start, 400):
            model.read([(slot, at, min(400, args.start - at), at) for slot in range(TEXTS)]).wait()
        if way == "reading":
            for at in range(args.start, args.length, args.every):
                model.read([(slot, at, args.every, at) for slot in range(TEXTS)], choose=range(TEXTS)).wait()
                got.append(scores())
        else:
            for at in range(args.start, args.length, args.every):
                model.last.np[:TEXTS] = at
                model.write([(slot, args.start, args.length + 8) for slot in range(TEXTS)], (at + args.every) // 256 + 1, args.every).wait()
                got.append(scores())
        report(f"rigel, {args.bits} bits, {way}", np.stack(got, 1), start)


def mlx(kind: str = "bfloat16") -> None:
    import mlx.core as mx
    from mlx_lm.utils import load_model

    texts, start = np.load(args.keep / "texts.npy"), time.perf_counter()
    model, _ = load_model(args.model)
    if kind == "float16":
        model.set_dtype(mx.float16)
    cache, got = model.make_cache(), []
    mx.set_cache_limit(2**30)

    def ahead(cache: list) -> None:
        """Reads what comes before the places."""
        for at in range(0, args.start, 400):
            model.language_model.model(mx.array(texts[:, at : min(at + 400, args.start)]), cache=cache)
            mx.eval([c.state for c in cache])

    ahead(cache)
    for at in range(args.start, args.length, args.every):
        logits = model(mx.array(texts[:, at : at + args.every]), cache=cache)[:, -1]
        got.append(np.array(logits.astype(mx.float32)))
    report(f"mlx-lm {kind}, reading", np.stack(got, 1), start)
    start, cache, got = time.perf_counter(), model.make_cache(), []
    ahead(cache)
    for at in range(args.start, args.length):
        logits = model(mx.array(texts[:, at : at + 1]), cache=cache)[:, -1]
        if (at + 1) % args.every == 0:
            got.append(np.array(logits.astype(mx.float32)))
        elif at % 4 == 0:
            mx.eval(logits, [c.state for c in cache])
    report(f"mlx-lm {kind}, writing", np.stack(got, 1), start)


for name, part in (("reference", reference), ("rigel", rigel), ("mlx", mlx), ("mlx-float16", partial(mlx, "float16"))):
    if args.only in (None, name):
        part()
