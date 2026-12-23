"""Tiny random models for end-to-end tests: 4 layers and 128 channels, but the tokenizer, the chat template and the kinds
of layers of a real model. They write nonsense, always the same, and need almost no memory."""

import json
import shutil
from pathlib import Path


def build(folder: Path, like: Path, ends: list[int] | None = None) -> Path:
    """Writes a tiny model to `folder`. ends: tokens that end a text, for generation_config.json."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(like).get_text_config()
    config.hidden_size, config.intermediate_size, config.num_hidden_layers = 128, 256, 4
    config.num_attention_heads, config.num_key_value_heads, config.dtype = 4, 1, torch.bfloat16
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[:4]
        config.linear_num_key_heads = config.linear_num_value_heads = 4
    else:
        config.head_dim = 128
    config.initializer_range = 0.1  # tells the words further apart than the usual 0.02
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(folder)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "vocab.json", "merges.txt"):
        if (like / name).exists():
            shutil.copyfile(like / name, folder / name)
    if ends:
        (folder / "generation_config.json").write_text(json.dumps({"eos_token_id": ends}))
    else:
        (folder / "generation_config.json").unlink(missing_ok=True)
    return folder
