"""Where a model's numbers come from, and packing its tables for the GPU.

  Files    a model folder (config.json + .safetensors). One table at a time is mapped into memory and let go again.
  Loaded   a model that mlx-lm has loaded, with any changes made to it since (edited tables, LoRA adapters).

The GPU copies each table into rigel's packed 16-bit layout (see kernels/10_dense.metal). Nothing on disk is changed.
Tensors go by their name inside the language model, for example "layers.0.mlp.up_proj.weight".
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import metal

TYPES = {"BF16": (0, np.uint16), "F16": (1, np.float16), "F32": (2, np.float32)}


@dataclass(frozen=True)
class Shape:
    """What a model looks like, taken from its config.json."""

    width: int
    mlp: int
    vocabulary: int
    kinds: tuple[str, ...]  # per layer: "recurrent" or "attention"
    heads: int
    head_dim: int
    kv_heads: int
    turn: int  # channels per head that carry the position
    theta: float
    eps: float
    scale: float  # applied to query x key
    qwen: bool  # Qwen3.5: normalised queries and keys, gated answers, norm weights stored minus one
    tied: bool
    key_heads: int = 0  # of the recurrent layers
    value_heads: int = 0

    @staticmethod
    def of(whole: dict) -> "Shape":
        c = whole.get("text_config", whole)
        qwen = c["model_type"].startswith("qwen3_5")
        if not qwen and c["model_type"] not in ("granite", "llama"):
            raise ValueError(f"model type {c['model_type']} is not supported")
        for name in ("embedding_multiplier", "residual_multiplier", "logits_scaling"):
            if c.get(name, 1.0) != 1.0:
                raise ValueError(f"{name} = {c[name]} is not supported")
        if c.get("attention_bias") or c.get("mlp_bias"):
            raise ValueError("tables with a bias are not supported")
        rope = c.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"rope type {rope['rope_type']} is not supported")
        heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
        head_dim = c.get("head_dim") or c["hidden_size"] // heads
        turn = int(head_dim * rope.get("partial_rotary_factor", 1.0))
        if heads != 4 * kv or (head_dim, turn) not in ((256, 64), (128, 128)):  # what the kernels are written for
            raise ValueError(f"{heads} heads on {kv} key heads of size {head_dim}, {turn} of it turned, are not supported")
        if c["vocab_size"] % 64 or c["vocab_size"] > 2**19:
            raise ValueError(f"a vocabulary of {c['vocab_size']} words is not supported: it must be a multiple of 64 and at most 524,288")
        if c["hidden_size"] % 64 or c["intermediate_size"] % 32 or c.get("hidden_act", "silu") != "silu":
            raise ValueError(f"{c['hidden_size']} and {c['intermediate_size']} channels with {c.get('hidden_act', 'silu')} are not supported: multiples of 64 and 32 with silu are")
        kinds = tuple("recurrent" if k == "linear_attention" else "attention" for k in c.get("layer_types") or ["full_attention"] * c["num_hidden_layers"])
        if "recurrent" in kinds:
            sizes = tuple(c.get(name, usual) for name, usual in (("linear_key_head_dim", 128), ("linear_value_head_dim", 128), ("linear_conv_kernel_dim", 4)))
            if sizes != (128, 128, 4) or c["linear_num_value_heads"] % c["linear_num_key_heads"]:
                raise ValueError(f"recurrent layers with {c['linear_num_key_heads']} and {c['linear_num_value_heads']} heads of the sizes {sizes} are not supported")
        return Shape(
            width=c["hidden_size"], mlp=c["intermediate_size"], vocabulary=c["vocab_size"], kinds=kinds, heads=heads, head_dim=head_dim, kv_heads=kv,
            turn=turn, theta=float(rope.get("rope_theta", c.get("rope_theta", 1e4))), eps=c["rms_norm_eps"],
            scale=c.get("attention_multiplier", head_dim**-0.5), qwen=qwen, tied=whole.get("tie_word_embeddings", c.get("tie_word_embeddings", False)),
            key_heads=c.get("linear_num_key_heads", 0), value_heads=c.get("linear_num_value_heads", 0))


class Files:
    """The tensors of a model folder."""

    def __init__(self, folder: Path) -> None:
        self.config = json.loads((folder / "config.json").read_text())
        # The index says which files belong to the model; without one, all of them do.
        index = folder / "model.safetensors.index.json"
        parts = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {path.name for path in folder.glob("*.safetensors")}
        self.where: dict[str, tuple[Path, int, str, list[int]]] = {}
        for path in sorted(folder / part for part in parts):
            with path.open("rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                head = json.loads(f.read(size))
            for name, t in head.items():
                if name == "__metadata__":
                    continue
                if (plain := _plain(name)) in self.where:
                    raise ValueError(f"{plain} is there twice, in {self.where[plain][0].name} and in {path.name}")
                self.where[plain] = (path, 8 + size + t["data_offsets"][0], t["dtype"], t["shape"])
        if not self.where:
            raise FileNotFoundError(f"no .safetensors files in {folder}")

    def shape(self, name: str) -> list[int]:
        return self.where[name][3]

    def small(self, name: str) -> np.ndarray:
        """A short tensor as float32."""
        path, offset, kind, shape = self.where[name]
        raw = np.fromfile(path, TYPES[kind][1], int(np.prod(shape)), offset=offset)
        if kind == "BF16":
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float32).reshape(shape)

    def norm(self, name: str, minus_one: bool) -> np.ndarray:
        """The scale of a normalisation. minus_one: this kind of model stores scale - 1 (unless MLX has rewritten it)."""
        rewritten = any(n.endswith("conv1d.weight") and at[3][-1] == 1 for n, at in self.where.items())
        return self.small(name) + (1.0 if minus_one and not rewritten else 0.0)

    def table(self, name: str) -> tuple[metal.Buffer, int, int]:
        """A table for the GPU: memory, number of values before the table starts, type of the values."""
        path, offset, kind, shape = self.where[name]
        number, dtype = TYPES[kind]
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if offset % 2:  # files written by MLX may start a table at an odd address, where the GPU cannot read it
            return metal.array(np.fromfile(path, np.uint16, size // 2, offset=offset)), 0, number
        start = offset // metal.PAGE * metal.PAGE
        size += offset - start
        return metal.wrap(np.memmap(path, np.uint8, "c", start, (size,))), (offset - start) // 2, number


class Loaded(Files):
    """The tensors of a model that mlx-lm has loaded. Layers with a LoRA adapter count as merged. folder: where the model
    came from. mlx-lm rounds the normalisation scales to 8 significant bits; those that have not been changed since are
    read from the folder."""

    def __init__(self, model: object, folder: Path | None = None) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.tuner.lora import LoRALinear

        args = model.args
        self.config = {"model_type": args.model_type, "text_config": args.text_config} if hasattr(args, "text_config") else dict(vars(args))
        self.files = Files(folder) if folder else None
        self.arrays: dict[str, object] = {}
        for name, value in tree_flatten(model.parameters()):
            if ".lora_" not in name:
                self.arrays[_plain(name).replace(".linear.weight", ".weight")] = value
        for name, layer in model.named_modules():
            if isinstance(layer, LoRALinear):
                full = layer.linear.weight.astype(mx.float32) + layer.scale * (layer.lora_b.T.astype(mx.float32) @ layer.lora_a.T.astype(mx.float32))
                self.arrays[_plain(f"{name}.weight")] = full.astype(mx.float16)
        self.mx = mx

    def shape(self, name: str) -> list[int]:
        return list(self.arrays[name].shape)

    def _values(self, name: str) -> tuple[np.ndarray, str]:
        a = self.arrays[name]
        kind = {self.mx.bfloat16: "BF16", self.mx.float16: "F16", self.mx.float32: "F32"}[a.dtype]
        return np.array(a.view(self.mx.uint16) if kind == "BF16" else a, copy=False), kind

    def small(self, name: str) -> np.ndarray:
        raw, kind = self._values(name)
        return ((raw.astype(np.uint32) << 16).view(np.float32) if kind == "BF16" else raw.astype(np.float32)).reshape(self.shape(name))

    def norm(self, name: str, minus_one: bool) -> np.ndarray:
        mine = self.small(name)
        if self.files and name in self.files.where:
            exact = self.files.norm(name, minus_one)
            bits = exact.view(np.uint32)
            rounded = ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16 << 16).view(np.float32)  # to bfloat16, ties to even
            if np.array_equal(rounded, mine):
                return exact
        return mine

    def table(self, name: str) -> tuple[metal.Buffer, int, int]:
        raw, kind = self._values(name)
        return metal.array(raw), 0, TYPES[kind][0]


def _plain(name: str) -> str:
    """Drops what stands before the language model's own names; models that can see have extra levels."""
    for start in ("model.language_model.", "language_model.model.", "language_model.", "model."):
        if name.startswith(start) and not name.startswith("model.visual"):
            return name.removeprefix(start)
    return name


def pack(files: Files, *tables: tuple[str, int, int], scale: metal.Buffer | None = None) -> metal.Buffer:
    """Packs tables with the same number of inputs into one. Each comes as (name, first output, spread); a spread of 1 or
    2 puts its outputs into the first or second half of every block (gate and value of the feed-forward part).
    scale: that of the normalisation in front of the tables, which is then worked into them."""
    inputs = files.shape(tables[0][0])[1]
    ends = [at + files.shape(name)[0] * (2 if spread else 1) for name, at, spread in tables]
    out = metal.empty((-(-max(ends) // 64) * 64, inputs), np.float16)
    for name, at, spread in tables:
        outputs, width = files.shape(name)
        if width != inputs or inputs % 8:
            raise ValueError(f"{name}: {width} inputs do not fit")
        source, first, kind = files.table(name)
        tape, bad = metal.Tape(), metal.empty(1, np.uint32)
        tape.step(metal.kernel("pack", P_TYPE=kind, P_FOLD=scale is not None), [source, out, scale or out, bad], (first, inputs, outputs, at, spread),
                  threads=(inputs, outputs), group=(math.gcd(inputs, 32), math.gcd(outputs, 8)))
        metal.submit(tape).wait()
        if bad.np[0]:
            raise ValueError(f"{name} contains a number that is too large for 16 bits; this model cannot run here")
    return out
