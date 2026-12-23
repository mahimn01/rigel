"""The front door: a language model that writes, chooses and scores many texts at once.

  model = Chat("Qwen/Qwen3.5-4B")                                   # from the Hugging Face cache, or a model folder
  model.write(["Name three rivers."], most=200)                     # takes the best token; how=Sampling(0.7, 0.95) draws
  model.choose(["Is 7 prime? Answer yes or no:"], [" yes", " no"])  # how likely is each of these words now?
  model.score([("The capital of France is", " Paris.")])            # how likely is this ending?

A prompt is a text that goes in as it is, a list of chat messages ({"role": ..., "content": ...}), or a list of token
numbers. All prompts of a call run together, so one call with many prompts is much faster than many calls with one.
Nothing is downloaded and nothing on disk is changed.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from . import memory, metal
from .beginnings import common
from .engine import Engine, Job, Result, Sampling, after, inside
from .layout import pad8
from .model import PAGE
from .weights import Files

Prompt = str | Sequence[dict] | Sequence[int]


@dataclass
class Written:
    text: str
    tokens: list[int]  # with the one that ended the text, if there was one
    finish: str  # "stop" or "length"
    logs: list[tuple[float, float]] | None  # with logs=True: log-probability of each token and entropy of the choice


def find(model: str | Path, revision: str | None = None) -> Path:
    """The folder of a model: a path, or a name like "Qwen/Qwen3.5-4B" that is in the Hugging Face cache of this Mac. If there
    is only one revision of it, that one need not be named."""
    folder = Path(model).expanduser()
    if folder.is_dir():
        return folder
    from huggingface_hub import constants, snapshot_download

    here = list((Path(constants.HF_HUB_CACHE) / f"models--{str(model).replace('/', '--')}/snapshots").glob("*"))
    if revision is None and len(here) == 1:
        return here[0]
    try:
        return Path(snapshot_download(str(model), revision=revision, local_files_only=True))
    except FileNotFoundError as error:
        found = f"only in these revisions, name one of them: {', '.join(sorted(h.name for h in here))}" if here else "neither a folder nor in the Hugging Face cache"
        raise FileNotFoundError(f"{model} is {found}") from error


class Chat:
    def __init__(self, model: str | Path, revision: str | None = None, *, batch: int = 32, pages: int | None = None, history_bits: int = 8, logs: bool = False, **template: object) -> None:
        """batch: most texts at the same time (fewer if the memory does not allow it). pages: attention pages of 256 tokens
        for all of them together; without it, it depends on the free memory how many texts run at the same time.
        history_bits: 8 is faster for long texts, 16 is closer to the exact result. logs: also note the log-probability of
        every written token. template: options for the model's chat template, for example enable_thinking=False."""
        if find_spec("torch") is None:
            os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")  # or it says that PyTorch is missing, which rigel does not need
        from transformers import AutoTokenizer

        self.folder, self.batch, self.pages, self.template = find(model, revision), batch, pages, template
        self.tokenizer = AutoTokenizer.from_pretrained(self.folder)
        files, settings = Files(self.folder), self.folder / "generation_config.json"
        ends = json.loads(settings.read_text()).get("eos_token_id") if settings.exists() else files.config.get("text_config", files.config).get("eos_token_id")
        self.stops = {self.tokenizer.eos_token_id, *(ends if isinstance(ends, list) else [ends])} - {None}  # the same tokens as with transformers
        self.engine = Engine(files, slots=8, length=PAGE, pages=8, history_bits=history_bits, logs=logs)  # grows with the first call

    def tokens(self, prompt: Prompt) -> list[int]:
        if not isinstance(prompt, str):
            if prompt and isinstance(prompt[0], int):
                return list(prompt)
            prompt = self.tokenizer.apply_chat_template(list(prompt), tokenize=False, add_generation_prompt=True, **self.template)
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def write(self, prompts: Sequence[Prompt], most: int | Sequence[int] = 1024, how: Sampling = Sampling(), *, seed: int = 0,
              stops: Collection[int] | None = None, progress: Callable[[int, int], None] | None = None) -> list[Written]:
        """Goes on with each prompt for at most `most` tokens (one number for all, or one for each)."""
        limits = [most] * len(prompts) if isinstance(most, int) else most
        jobs = [Job(self.tokens(p), n, how, (seed, i), self.stops if stops is None else stops) for i, (p, n) in enumerate(zip(prompts, limits, strict=True))]
        return [Written(self.tokenizer.decode(r.tokens[: len(r.tokens) - (r.finish == "stop")], skip_special_tokens=True), r.tokens, r.finish, r.logs)
                for r in self.run(jobs, progress)]

    def choose(self, prompts: Sequence[Prompt], words: Sequence[str], progress: Callable[[int, int], None] | None = None) -> list[list[tuple[float, float]]]:
        """(score, log-probability) of each word as the next token after each prompt. A word must be a single token."""
        numbers = [self.tokenizer.encode(word, add_special_tokens=False) for word in words]
        if any(len(n) != 1 for n in numbers):
            raise ValueError(f"not a single token: {[w for w, n in zip(words, numbers) if len(n) != 1]}; use score() for these")
        texts = [self.tokens(p) for p in prompts]
        return [r.answers for r in self.run([Job(t, asks=after(t, [n[0] for n in numbers])) for t in texts], progress)]

    def score(self, pairs: Sequence[tuple[Prompt, str]], progress: Callable[[int, int], None] | None = None) -> list[list[float]]:
        """The log-probability of every token of an ending, given the prompt before it, for each (prompt, ending)."""
        jobs = []
        for prompt, ending in pairs:
            start = self.tokens(prompt)
            text = start + self.tokenizer.encode(ending, add_special_tokens=False)
            jobs.append(Job(text, asks=inside(text, len(start))))
        return [[log for _, log in r.answers] for r in self.run(jobs, progress)]

    def run(self, jobs: Sequence[Job], progress: Callable[[int, int], None] | None = None) -> list[Result]:
        """Runs jobs as they are (see engine.py), with as many texts at the same time as the memory allows."""
        if not jobs:
            return []
        m, needs, length = self.engine.model, sorted((-(-(len(j.prompt) + j.most) // PAGE) for j in jobs), reverse=True), max(len(j.prompt) + j.most for j in jobs)
        free = 0.9 * (memory.room() - metal.used() + m.size(m.slots, m.length, m.pages))  # what the texts hold now is given back
        texts = min(self.batch, len(jobs))
        spare = 8 if texts < len(jobs) and common([j.prompt for j in jobs]) else 0  # slots for what prompts have in common
        slots = pad8(texts + spare)
        while slots > 8 and m.size(slots, length, self.pages or max(needs[0], math.ceil(texts * sum(needs) / len(jobs)))) > free:
            slots -= 8  # rather fewer slots than slots without pages
            texts = min(texts, max(slots - spare, 8))
        pages = self.pages or max(needs[0], min(sum(needs[:texts]), int((free - m.size(slots, length, 0)) // m.page_size)))
        self.engine.reserve(slots, length, pages, keep=m.size(max(slots, m.slots), max(length, m.length), max(pages, m.pages)) <= free)
        return self.engine.run(jobs, batch=texts, progress=progress)
