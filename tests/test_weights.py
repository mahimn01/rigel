"""Reading tables from files: every number type, and every place in the file at which a table can start. Read-only apart
from a temporary folder."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from rigel.layout import CELL
from rigel.weights import TYPES, Files, Shape, pack
from tests.make_reference import need


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("shift", range(8))
def test_table(kind: str, shift: int, tmp_path: Path) -> None:
    values = np.random.default_rng(shift).normal(size=(128, 40)).astype(np.float32)
    if kind == "BF16":  # cut off the lower half, so that the numbers fit exactly
        values = (values.view(np.uint32) & 0xFFFF0000).view(np.float32)
    raw = (values.view(np.uint32) >> 16).astype(np.uint16) if kind == "BF16" else values.astype(TYPES[kind][1])
    head = json.dumps({"model.a.weight": {"dtype": kind, "shape": values.shape, "data_offsets": [0, raw.nbytes]}})
    head += " " * (-(8 + len(head)) % 8 + shift)  # the table starts `shift` bytes after a multiple of 8
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head.encode() + raw.tobytes())
    (tmp_path / "config.json").write_text("{}")
    files = Files(tmp_path)
    assert np.array_equal(files.small("a.weight"), values if kind != "F16" else values.astype(np.float16))
    packed = pack(files, ("a.weight", 0, 0)).np.reshape(2, 5, 8, 64)[..., CELL].reshape(2, 5, 8, 8, 8)  # [block][inputs / 8][tile][input][output]
    assert np.array_equal(packed, values.astype(np.float16).reshape(2, 8, 8, 5, 8).transpose(0, 3, 1, 4, 2))


def write(file: Path, **tables: np.ndarray) -> None:
    """A .safetensors file with these tables in 32 bits."""
    head, body = {}, b""
    for name, values in tables.items():
        head[name.replace("__", ".")] = {"dtype": "F32", "shape": values.shape, "data_offsets": [len(body), len(body) + values.nbytes]}
        body += values.astype(np.float32).tobytes()
    text = json.dumps(head).encode()
    file.write_bytes(struct.pack("<Q", len(text)) + text + body)


def test_which_files_count(tmp_path: Path) -> None:
    """The index decides which files belong to a model. Without one, a table that is there twice is an error."""
    (tmp_path / "config.json").write_text("{}")
    write(tmp_path / "a.safetensors", model__x__weight=np.ones((64, 8)))
    write(tmp_path / "b.safetensors", x__weight=np.zeros((64, 8)))
    with pytest.raises(ValueError, match="twice"):
        Files(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.x.weight": "a.safetensors"}}))
    assert Files(tmp_path).small("x.weight").all()


@pytest.mark.parametrize("change", [dict(hidden_size=1032), dict(intermediate_size=3600), dict(hidden_act="gelu"), dict(vocab_size=2**20), dict(vocab_size=100),
                                    dict(linear_conv_kernel_dim=3), dict(linear_num_value_heads=24), dict(head_dim=64)], ids=lambda change: next(iter(change)))
def test_unsupported_shapes(change: dict) -> None:
    """A model that the kernels are not written for is refused before anything is packed."""
    config = json.loads((need("0.8B") / "config.json").read_text())
    Shape.of(config)
    config["text_config"] |= change
    with pytest.raises(ValueError, match="not supported"):
        Shape.of(config)


@pytest.mark.parametrize("value,fits", [(65504.0, True), (65519.0, True), (65520.0, False), (-1e6, False), (np.inf, False), (np.nan, False)])
def test_too_large_for_16_bits(tmp_path: Path, value: float, fits: bool) -> None:
    table = np.zeros((64, 8))
    table[63, 7] = value
    (tmp_path / "config.json").write_text("{}")
    write(tmp_path / "model.safetensors", x__weight=table)
    if fits:
        assert np.abs(pack(Files(tmp_path), ("x.weight", 0, 0)).np).max() == 65504
    else:
        with pytest.raises(ValueError, match="too large"):
            pack(Files(tmp_path), ("x.weight", 0, 0))
