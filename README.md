# rigel

rigel runs small language models on a Mac's GPU. You give it a list of prompts, and it writes all the answers at the same time.

Here is one job done by rigel and by [mlx-lm](https://github.com/ml-explore/mlx-lm), another program that runs these models on Macs. The job is to write 32 texts of 512 tokens each. A token is a word or a piece of one.

| | Time | Tokens per second | Memory |
|---|---|---|---|
| mlx-lm 0.32.2 | 17.0 s | 961 | 5.0 GB |
| rigel | 5.7 s | 2,872 | 2.8 GB |

That is three times as fast. The model was Qwen3.5-0.8B, on a Mac Studio with an M1 Max chip (32 GPU cores) and 32 GB of memory. Nothing else was using the GPU. The job came from a research project. There each token is drawn at random from the likely ones, and tokens that a text already contains count for less.

On GitHub's test Macs the gap was smaller. Those are virtual machines with an M1 chip. In six rounds of `bench/speed.py` there, rigel was 1.5 to 2.1 times as fast. You can run the same comparison on your own Mac, see [Test it](#test-it).

## What you need

- A Mac with an Apple chip (M1 or newer) and macOS 15 or newer
- Apple's command line tools: `xcode-select --install`
- [uv](https://docs.astral.sh/uv/), which installs Python and everything else: `curl -LsSf https://astral.sh/uv/install.sh | sh`

## Install

```
git clone https://github.com/mahimn01/rigel
cd rigel
uv run hf download Qwen/Qwen3.5-0.8B
```

The last line installs what rigel needs, in the same versions on every Mac. Then it downloads a model (1.8 GB). rigel itself never downloads anything.

## Use it

Write your questions into a file, one per line. Call it `questions.jsonl`:

```
{"id": 1, "messages": [{"role": "user", "content": "What is the capital of Canada? Answer in one word."}]}
{"id": 2, "messages": [{"role": "user", "content": "What is 7 times 8? Only the number."}]}
```

Then run:

```
uv run rigel write --model Qwen/Qwen3.5-0.8B --most 100 < questions.jsonl
```

You get one line per question:

```
{"id": 1, "text": " Ottawa", "tokens": 2, "finish": "stop"}
{"id": 2, "text": "56", "tokens": 3, "finish": "stop"}
```

`--most` is the longest an answer may get, in tokens. Put all your questions into one file, because a hundred questions in one run are much faster than a hundred runs with one question each.

There are two more ways to ask. `rigel choose` tells you how likely each of a few words is as the next one, which suits multiple choice. `rigel score` tells you how likely a given ending is. `uv run rigel --help` lists everything.

### In Python

```python
from rigel.chat import Chat

model = Chat("Qwen/Qwen3.5-0.8B")
questions = ["Why is the sky blue?", "What is a prime number?"]
for answer in model.write([[{"role": "user", "content": q}] for q in questions], most=200):
    print(answer.text)
```

Start your script with `uv run python`. rigel takes the likeliest token each time. For more varied answers, add `how=Sampling(temperature=0.7)` and import `Sampling` from `rigel.engine`. On the command line that is `--temperature 0.7`.

To use rigel in another project, run `uv add git+https://github.com/mahimn01/rigel` there. It needs Python 3.12 or 3.13.

## Models

| Model | Memory it needs |
|---|---|
| `Qwen/Qwen3.5-0.8B` | 2 to 3 GB |
| `Qwen/Qwen3.5-4B` | 9 to 12 GB |
| `Qwen/Qwen3.5-9B` | 18 to 22 GB |
| `ibm-granite/granite-4.2-8b` | 18 to 22 GB |

Bigger models give better answers and take longer. Other models do not work. rigel can't train models, and it can't use versions that were shrunk to 4 bits.

## One job at a time

Two programs on the same GPU slow each other down, and macOS sometimes stops one of them. rigel has a waiting line for this. It works with any program:

```
uv run rigel run --memory 12 -- python train.py
```

This waits until the GPU is free and 12 GB of memory are left, then starts `train.py`. `uv run rigel status` shows what is using the GPU and who is waiting.

## Why it is fast

- The GPU code is written for these models only. It stores their numbers in the order in which the GPU reads them.
- The GPU picks each token itself. The next step is already waiting when one ends, so the GPU never has to wait for Python.
- If several prompts start with the same text, rigel reads that part once. For 16 questions about one 2,000-token document, reading took 0.4 seconds on the M1 Max instead of 4.8.

## Are the answers as good?

Both programs calculate with 16-bit numbers. That is faster than 32 bits, but less exact. rigel also keeps what it has read in 8 bits, unless you add `--exact`.

To see what this costs, both were compared with a 32-bit run of the same model. At 256 places in real texts, how often was their first choice for the next token a different one?

| | Different first choice |
|---|---|
| mlx-lm | 6 to 7 of 256 |
| rigel | 1 to 3 of 256 |
| rigel with `--exact` | 0 of 256 |

These were close calls. The 32-bit run found the other token at most 9% less likely than its own with mlx-lm, and at most 5% with rigel.

## Test it

```
tests/run.sh
uv run --group bench rigel run -- python -m bench.speed
uv run --group bench rigel run --memory 4 -- python -m bench.accuracy --keep /tmp/accuracy
```

The first line checks that rigel works on your Mac. Checks for models you have not downloaded are skipped. The second compares its speed with mlx-lm's. There both take the likeliest token each time, so the job is not quite the one at the top of this page. The third compares both with a 32-bit run and needs 4 GB of free memory.

GitHub runs the first line on two of its own Macs each time the code changes. One has macOS 15, the other macOS 26. The Mac Studio at the top of this page has macOS 27.2.

rigel's speed settings come from that Mac Studio. Another chip may do better with others, and `bench/tune.py` looks for them.

## License

MIT
