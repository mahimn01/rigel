"""How much time does rigel save because it reads a common beginning only once? Sixteen questions about one document.

What it does   The document has 2,000 tokens and is a file of Python's own library. Every answer is one token long, so nearly
               all the time is reading. Prints the time with the document read once, and with the document read again for
               every question, both twice.
How to run     from rigel's folder: uv run rigel run --alone --memory 3 -- python -m bench.document
Changes        Nothing on disk. Takes about 15 seconds on an M1 Max.
"""

import inspect
import time
from pathlib import Path

from rigel.chat import Chat
from rigel.engine import Job

model = Chat("Qwen/Qwen3.5-0.8B")
document = model.tokenizer.encode(Path(inspect.__file__).read_text())[:2000]
jobs = [Job(document + model.tokenizer.encode(f"\n# Question {i}: what does this file do?"), 1) for i in range(16)]
model.run(jobs)  # warm up
for share in (True, False, True, False):
    start = time.perf_counter()
    model.engine.run(jobs, share=share)
    print(f"{'read once' if share else 'read each time'}: {time.perf_counter() - start:.2f} s")
