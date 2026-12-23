"""Writes tests/reference_*.npz: what transformers (32-bit, on the CPU) computes with the first 4 layers and the first
8,192 words of a real model, for three random texts. test_model.py compares rigel with it.

What it does   Reads each text's beginning in one go and its last 20 tokens one by one, and keeps the scores of all words
               after each step. Only the 4 layers are loaded in 32 bits, so even the 9B needs just 5 GB.
How to run     from rigel's folder: uv run --group test python -m tests.make_reference 0.8B 4B 9B granite
Changes        Writes the reference files next to this script. Only needed again if the texts, the layers or the numbers in a
               model change.
"""

import sys
from pathlib import Path

import numpy as np

from rigel.chat import find

MODELS = {"0.8B": "Qwen/Qwen3.5-0.8B", "4B": "Qwen/Qwen3.5-4B", "9B": "Qwen/Qwen3.5-9B", "granite": "ibm-granite/granite-4.2-8b"}
LAYERS, WORDS, NEW, LENGTHS = 4, 8192, 20, (301, 77, 8)


def need(name: str) -> Path:
    """The folder of a model. A check that asks for one that is not on this Mac is skipped."""
    import pytest

    try:
        return find(MODELS[name])
    except FileNotFoundError as error:
        pytest.skip(str(error))


def clip(files: "Files") -> "Files":
    """Makes a model look as if it knew only the first words."""
    files.config.get("text_config", files.config)["vocab_size"] = WORDS
    for name in ("embed_tokens.weight", "lm_head.weight"):
        if name in files.where:
            path, offset, kind, shape = files.where[name]
            files.where[name] = path, offset, kind, [WORDS, shape[1]]
    return files


def reference(name: str) -> None:
    import torch
    from transformers import AutoConfig, AutoModel

    from rigel.weights import Files

    folder = find(MODELS[name])
    files = Files(folder)
    config = AutoConfig.from_pretrained(folder).get_text_config()
    config.num_hidden_layers, config.dtype, config._attn_implementation = LAYERS, torch.float32, "eager"
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:LAYERS]
    config.vocab_size, config.pad_token_id = 8, None  # the words are looked up by hand below
    with torch.device("meta"):
        model = AutoModel.from_config(config)
    weights = {key: torch.zeros(8, config.hidden_size) if key.startswith("embed") else torch.from_numpy(files.small(key).copy()) for key in model.state_dict()}
    model.load_state_dict(weights, assign=True)
    model.rotary_emb = type(model.rotary_emb)(config)
    model.eval()

    clip(files)
    table = torch.from_numpy(files.small("embed_tokens.weight").copy())
    head = torch.from_numpy(files.small("lm_head.weight").copy()) if "lm_head.weight" in files.where else table

    rng, out = np.random.default_rng(5), {}
    for i, n in enumerate(LENGTHS):
        text = rng.integers(0, WORDS, n + NEW)
        with torch.no_grad():
            got = model(inputs_embeds=table[text[:n]][None], use_cache=True)
            scores = [got.last_hidden_state[0, -1] @ head.T]
            for at in range(n, n + NEW - 1):
                got = model(inputs_embeds=table[text[at : at + 1]][None], past_key_values=got.past_key_values, use_cache=True)
                scores.append(got.last_hidden_state[0, -1] @ head.T)
        out |= {f"text{i}": text, f"scores{i}": torch.stack(scores).numpy()}
    np.savez_compressed(Path(__file__).with_name(f"reference_{name}.npz"), **out)
    print(name, {k: v.shape for k, v in out.items()}, "spread of the scores", out["scores0"].std())


if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    for name in sys.argv[1:] or MODELS:
        reference(name)
