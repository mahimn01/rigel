"""Shared by the benchmarks: a model whose slots hold real texts, ready to go on writing."""

import argparse
import inspect
import tarfile
import time
import typing
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from rigel import metal
from rigel.chat import find
from rigel.model import Attention, Model


def long_texts(tokenizer: AutoTokenizer, length: int) -> np.ndarray:
    """The first tokens of four long texts that every Mac with Python has: files of Python's own library. length: at most 20,000."""
    return np.array([tokenizer.encode(Path(part.__file__).read_text())[:length] for part in (argparse, inspect, tarfile, typing)], np.int32)


def options(about: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=about)
    parser.add_argument("--model", type=find, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--rows", type=int, default=32, help="texts written at the same time")
    parser.add_argument("--history", type=int, default=4000, help="tokens already in each text")
    return parser


def prepare(args: argparse.Namespace, more: int) -> tuple[Model, AutoTokenizer]:
    """Reads the start of four real texts and gives every slot its own copy of one of them, so that the memory traffic
    is that of different texts. more: how many tokens will be written."""
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = long_texts(tokenizer, args.history + 1)
    start, n, h = time.perf_counter(), args.rows, args.history
    model = Model(args.model, slots=max(n, 4), length=h + more + 8)
    print(f"loaded in {time.perf_counter() - start:.1f} s, {metal.allocated() / 2**30:.2f} GB")
    model.table.np[:] = np.arange(model.pages).reshape(model.table.shape)
    for slot in range(model.slots):
        model.texts.np[slot, : h + 1] = texts[slot % 4]
    start, gpu = time.perf_counter(), 0.0
    for at in range(0, h, 512):
        gpu += model.read([(slot, at, min(512, h - at), at) for slot in range(4)]).wait()
    took = time.perf_counter() - start
    print(f"read 4 x {h} tokens: {4 * h / took:,.0f} tokens/s, GPU {gpu / took:.0%} busy")
    for m, *_ in model.layers:
        parts = m.by_page or m.by_slot
        for slot in range(4, n):
            for part in parts:
                if isinstance(m, Attention):
                    part.np[model.table.np[slot]] = part.np[model.table.np[slot % 4]]
                else:
                    part.np[slot] = part.np[slot % 4]
    for name, value in dict(heat=0.6, top_p=0.95, top_k=20, penalty=1.5, forced=0).items():
        model.choices.np[name] = value
    model.choices.np["seed"] = np.arange(2 * model.slots).reshape(-1, 2)
    return model, tokenizer
