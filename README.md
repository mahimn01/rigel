# rigel

rigel runs small language models on a Mac's GPU. You give it a list of prompts, and it writes up to 32 answers at the same time.

Here is one job done by rigel and by [mlx-lm](https://github.com/ml-explore/mlx-lm), another program that runs these models on Macs. The job is to write 32 texts of 512 tokens each. A token is a word or a piece of one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" width="720" alt="Seconds to write 32 texts of 512 tokens each on a Mac Studio with an M1 Max: rigel 5.8, mlx-lm with float16 8.9, mlx-lm 9.9">
</picture>

| Mac | mlx-lm | rigel | |
|---|---|---|---|
| Mac Studio with an M1 Max | 9.9 s | 5.8 s | 1.7 times as fast |
| GitHub's Macs with an M1 | 52 s | 30 s | 1.7 times as fast |

The model was Qwen3.5-0.8B. In the table, both programs ran with their own settings. The chart also has mlx-lm with float16, the number format that rigel uses, and there rigel was 1.5 times as fast. With fewer texts it was 1.5 to 1.9 times as fast. The details are [further down](#how-the-speed-was-measured).

mlx-lm is the only program that rigel has been timed against so far. [Where rigel fits](#where-rigel-fits) names the others.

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

`--most` is the longest an answer may get, in tokens. `--batch` is how many it writes at the same time, 32 unless you change it. Put all your questions into one file, because a hundred questions in one run are much faster than a hundred runs with one question each.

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

To use rigel in another project, run `uv add git+https://github.com/mahimn01/rigel` there. It needs Python 3.12 or newer.

## Models

| Model | Memory it needs |
|---|---|
| `Qwen/Qwen3.5-0.8B` | 2 to 3 GB |
| `Qwen/Qwen3.5-4B` | 9 to 12 GB |
| `Qwen/Qwen3.5-9B` | 18 to 22 GB |
| `ibm-granite/granite-4.2-8b` | 18 to 22 GB |

Bigger models give better answers and take longer. Other models do not work. rigel can't train models, and it can't use versions that were shrunk to 4 bits.

## Where rigel fits

rigel does one job. For other jobs there are other programs:

| You want | Use |
|---|---|
| to chat with a model, or to let other apps use it | [LM Studio](https://lmstudio.ai), [Ollama](https://github.com/ollama/ollama), [llama.cpp](https://github.com/ggml-org/llama.cpp) or [oMLX](https://github.com/jundot/omlx) |
| a model that is not in the list above, or one in 4 bits | [mlx-lm](https://github.com/ml-explore/mlx-lm) or llama.cpp |
| a server that answers many people at the same time | [vllm-metal](https://github.com/vllm-project/vllm-metal) or oMLX |
| answers to a long list of prompts, from a model in the list above | rigel |

The closest program is vllm-metal, which brings vLLM to Macs. It can also take a list of prompts from Python and answer them together. It runs Qwen3.5 and many models that rigel can't, and it can also tell you how likely a word is. On M5 chips it can read prompts with the GPU's tensor units, which rigel does not use. rigel has not been timed against it yet (December 2026), so this page can't say which one is faster.

If your prompts are long and your Mac has an M5 chip, try mlx-lm first. It was faster in a [first test](#how-the-speed-was-measured) there.

What rigel has for itself is that it is small. It is about 3,600 lines of Python, C++ and Metal, the language of the GPU. If you want to see how such a program works, you can read all of it.

## One job at a time

Two programs on the same GPU slow each other down, and macOS sometimes stops one of them. rigel has a waiting line for this. It works with any program:

```
uv run rigel run --memory 12 -- python train.py
```

This waits until the GPU is free and 12 GB of memory are left, then starts `train.py`. `uv run rigel status` shows what is using the GPU and who is waiting.

## Why it is fast

- The GPU code is written for these models only. It stores their numbers in the order in which the GPU reads them.
- The GPU picks each token itself. The next step is already waiting when one ends, so the GPU does not have to wait for Python.
- If several prompts start with the same text, rigel reads that part once. For 16 questions about one 2,000-token document, reading took 0.4 seconds on the Mac Studio instead of 4.6 (`bench/document.py`).

## Are the answers as good?

Both programs calculate with 16-bit numbers. That is faster than 32 bits, but less exact. rigel also keeps what it has read in 8 bits, unless you add `--exact`.

To see what this costs, both were compared with a 32-bit run of the same model, at 256 places in four files of Python code. How often was their first choice for the next token a different one?

| | Different first choice |
|---|---|
| mlx-lm | 2 to 7 of 256 |
| rigel | 0 to 3 of 256 |
| rigel with `--exact` (measured on one of GitHub's Macs) | 0 of 256 |

Most of these were close calls. The 32-bit run found the other token at most 5% less likely than its own with rigel, and at most 25% with mlx-lm.

## How the speed was measured

Each program had at least three turns, and the table at the top shows the middle one. The times leave out loading the model. The Mac Studio did nothing else on its GPU.

mlx-lm 0.32.2 can also use float16, the number format of rigel. On the Mac Studio it then needed 8.9 seconds instead of 9.9, so rigel was 1.5 times as fast.

With 16 texts and one turn each, rigel was 1.9 times as fast on the Mac Studio and 1.5 times on one of GitHub's Macs.

GitHub's Macs are virtual machines, and their speed changes from turn to turn. In eight turns, rigel was between 1.4 and 2.1 times as fast. They have only 7 GB of memory. With 32 texts, macOS moved some of it to the disk. That may have slowed mlx-lm more, because it held more.

Those are all M1 chips. In a first test on a laptop with an M5 Pro, with the bigger Qwen3.5-4B, rigel was not faster than mlx-lm. With short prompts the two were about even. With prompts of about 1,000 tokens mlx-lm was clearly faster. Each program had only one turn, and other programs may have been using the laptop, so there are no exact numbers yet. It is also not clear whether the chip or the model makes the difference.

## Test it

```
tests/run.sh
uv run --group bench rigel run -- python -m bench.speed
uv run --group bench rigel run --memory 4 -- python -m bench.accuracy --keep /tmp/accuracy
```

The first line checks that rigel works on your Mac. Checks for models you have not downloaded are skipped. The second does the job in the table at the top, three times with each program. It doesn't run mlx-lm with float16, the middle bar of the chart. That takes two minutes on the Mac Studio and about ten on an M1. The third compares both with a 32-bit run and needs 4 GB of free memory.

GitHub runs the first line on two of its own Macs each time the code changes. One has macOS 15, the other macOS 26.

rigel was made on a Mac Studio with an M1 Max chip and macOS 27.2, and its speed settings come from there. The M5 Pro ran with the same settings. Newer chips may do better with others, and `bench/tune.py` looks for them.

## License

MIT
