"""Copies a model folder and turns its bfloat16 numbers into float16. For bench/engines.py.

What it does   vllm-metal and oMLX calculate in the format of the model file, and an M1 Max was slower with bfloat16. So for
               a comparison in the same format they need a file in float16. Names, float32 numbers and the small files stay as
               they are, only the format in config.json changes too. It works on the processor and leaves the GPU alone.
How to run     from rigel's folder: uv run --group bench python -m bench.to_float16 MODEL_FOLDER NEW_FOLDER
Changes        Only the new folder. It is as big as the model.
"""

import shutil
import sys
from collections import Counter
from pathlib import Path

import mlx.core as mx

mx.set_default_device(mx.cpu)
source, target = Path(sys.argv[1]), Path(sys.argv[2])
target.mkdir()
seen: Counter[str] = Counter()
for file in sorted(source.iterdir()):
    if file.suffix == ".safetensors":
        numbers, notes = mx.load(str(file), return_metadata=True)
        numbers = {name: a.astype(mx.float16) if a.dtype == mx.bfloat16 else a for name, a in numbers.items()}
        for name, a in numbers.items():
            assert mx.all(mx.isfinite(a)).item(), f"{name} has a number that is too big for float16"
        seen.update(str(a.dtype) for a in numbers.values())
        mx.save_safetensors(str(target / file.name), numbers, metadata=notes)
    else:
        shutil.copy(file, target)  # follows the links of the Hugging Face cache
config = (target / "config.json").read_text()
assert '"bfloat16"' in config
(target / "config.json").write_text(config.replace('"bfloat16"', '"float16"'))
print(dict(seen))
