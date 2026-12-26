# rigel

rigel runs small language models on a Mac's GPU. You give it a list of prompts, and it writes many answers at the same time.

Here is one job done by rigel and by four other programs that run such models on Macs. The job is to write 32 texts of 512 tokens each. A token is a word or a piece of one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" width="720" alt="Seconds to write 32 texts of 512 tokens each on a Mac Studio with an M1 Max: rigel 5.5, mlx-lm 8.8, oMLX 15.1, llama.cpp 15.5, vllm-metal 17.2">
</picture>

rigel was 1.6 times as fast as mlx-lm, and the other three took about 3 times as long as rigel. That's one chip and a very small model. On an M5 Pro, with the bigger Qwen3.5-4B and long prompts, mlx-lm was about twice as fast as rigel's first version. [Next to other programs](#next-to-other-programs) has the rest of the numbers and what they don't say.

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

`--most` is the longest an answer may get, in tokens. `--batch` is how many it writes at the same time, 32 unless you change it. With 64, the smallest model wrote 16% more tokens per second on a Mac Studio, and rigel held 3.3 GB of memory instead of 2.6. Put all your questions into one file, because a hundred questions in one run are much faster than a hundred runs with one question each.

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

With up to 32 texts at the same time, and without `--exact`:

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

The closest program is vllm-metal, which brings vLLM to Macs. It can also take a list of prompts from Python and answer them together. It runs Qwen3.5 and many models that rigel can't, and it can also tell you how likely a word is. On M5 chips it can read prompts with the GPU's tensor units, which rigel does not use. rigel was faster on an M1 Max. On an M5 the two haven't been compared.

If your prompts are long and your Mac has an M5 chip, try mlx-lm first. With Qwen3.5-4B it was about twice as fast as rigel's first version in a [short test](#next-to-other-programs) there.

What rigel has for itself is that it is small. It is about 4,000 lines of Python, C++ and Metal, the language of the GPU. If you want to see how such a program works, you can read all of it.

## Next to other programs

I timed five programs on a Mac Studio with an M1 Max, in December 2026. Each got the same 32 prompts at once and wrote the same number of tokens for each of them. The model was Qwen3.5-0.8B in float16, the number format that rigel uses. Each program ran with the fastest settings I found for it.

| | Short prompts, 512 tokens written for each | Prompts of about 1,000 tokens, 90 written for each | Memory it held |
|---|---|---|---|
| rigel | 5.5 s | 5.5 s | 3 GB |
| [mlx-lm](https://github.com/ml-explore/mlx-lm) 0.32.2 | 8.8 s | 7.2 s | 5 to 8 GB |
| [oMLX](https://github.com/jundot/omlx) 0.8.9 | 15.1 s | 10.4 s | 8 GB |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b13708 | 15.5 s | 9.4 s | 4 GB |
| [vllm-metal](https://github.com/vllm-project/vllm-metal) 0.35.0 | 17.2 s | 8.8 s | 17 to 19 GB |

Each time is the middle one of five rounds, and loading the model isn't in it. rigel keeps what it has read in 8 bits. With `--exact` it takes 16 bits for that, as the others do, and stores some other numbers more exactly, too ([more below](#are-the-answers-as-good)). It then needed 6.0 and 5.6 seconds, so it was 1.5 and 1.3 times as fast as mlx-lm.

With the bigger Qwen3.5-4B, also in float16, I compared rigel only with mlx-lm, in three rounds. rigel took 24 seconds for the short prompts and 32 for the long ones, mlx-lm 33 and 36.

What these numbers don't say:

- **Other chips.** On a laptop with an M5 Pro, with Qwen3.5-4B, the two were about even with short prompts, and mlx-lm was about twice as fast with long ones. That was only one turn each with rigel's first version, and other programs may have been using the laptop. The bigger model explains only part of it. On the M1 Max it cut rigel's lead from 1.6 to 1.4 times with short prompts, and from 1.3 to 1.1 with long ones. The rest may be the tensor units in the M5's GPU, which are made for multiplying. MLX, the library under mlx-lm, [uses them](https://machinelearning.apple.com/research/exploring-llms-mlx-m5), and rigel doesn't. The new version is no faster with this model on the M1 Max, so I don't expect it to do much better on the M5 Pro.
- **Few texts.** All programs wrote 32 texts at once, all of the same length. I haven't compared them with one or a few prompts.
- **Other settings.** I wrote rigel, and its settings were found on this same Mac, with this model and 32 texts. For the others I only tried a few. mlx-lm was fastest with its own. So was vllm-metal, except that I limited its memory. llama.cpp got faster with long prompts when it could read more tokens at once. oMLX got faster with four changes: it didn't guess several tokens ahead, used its engine for text only, read all prompts before it wrote, and stored no old prompts. With its own settings it took 18.6 and 13.3 seconds. All settings are in `bench/engines.py`, so you can try others.
- **What a server costs.** llama.cpp and oMLX ran as servers, the others were called from Python. llama.cpp has a speed test of its own, without a server and without choosing the tokens. It took 13.1 and 8.1 seconds for the same amount of work, so the server costs at most 2.4 and 1.3 seconds. For oMLX I didn't measure that.
- **Other jobs.** The others run many more models, also in 4 bits, which is how most people use them. They can all run as servers, too.
- **The model file as it comes.** It is in bfloat16, and that was slower here. mlx-lm took 9.8 and 8.1 seconds with it, and vllm-metal 19.5 and 10.7.
- **How much memory they need.** mlx-lm, vllm-metal and oMLX keep memory in reserve. I ran vllm-metal with `gpu_memory_utilization` at 0.5, because it takes more with its own setting.

## A queue for the whole Mac

Two programs on the same GPU slow each other down, and macOS sometimes stops one of them. rigel has a queue for this. It works with any program:

```
uv run rigel run --memory 12 -- python train.py
```

This waits until the GPU is free and 12 GB of memory are left, then starts `train.py`.

A job that doesn't need the GPU has no reason to wait for it. With `--share` it runs beside the others, as soon as enough processor cores and memory are free:

```
uv run rigel run --share --cores 4 --memory 2 -- make test
```

For timings there is `--alone`. Then nothing else from the queue runs at the same time. At the end of every job that needs the GPU, rigel says whether it had the GPU for itself or how much of it other programs used.

`uv run rigel status` shows what is using the GPU, what is running and what is waiting.

## Why it is fast

- The GPU code is written for these models only. It stores their numbers in the order in which the GPU reads them.
- The GPU picks each token itself. The next step is already waiting when one ends, so the GPU does not have to wait for Python.
- With up to 8 texts at the same time, the GPU also guesses ahead. Texts often repeat something that stands earlier in them, such as a name or a line of code. rigel looks up what came next the last time and calculates several tokens in one step. It keeps only the guesses that turn out right, so apart from rounding the text stays the same. The idea is known as [prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding). How much it helps depends on the text. Python code repeats itself a lot. There the GPU wrote about 1.7 times as fast as without guesses with one text, 2.5 times with four and 1.6 times with eight (`bench/guess.py`, give or take 5 to 16%). With one plain answer to a math question it gained about 10% at most. With more than 8 texts, as in the comparison above, rigel doesn't guess.
- If several prompts start with the same text, rigel reads that part once. For 16 questions about one 2,000-token document, reading took 0.35 seconds on the Mac Studio instead of 4.6 (`bench/document.py`).

## Are the answers as good?

rigel and mlx-lm both calculate with 16-bit numbers. That is faster than 32 bits, but less exact. rigel also keeps what it has read in 8 bits, and the running state of the model's recurrent layers in 16. With `--exact` it takes 16 and 32 bits for them.

To see what this costs, both were compared with a 32-bit run of the same model, at 256 places in four files of Python code. I did this with three versions of the files, each once reading the text in pieces of 25 tokens and once token by token. How often was the first choice for the next token a different one?

| | Different first choice |
|---|---|
| mlx-lm as it comes, in bfloat16 | 0 to 7 of 256 |
| mlx-lm in float16, as in the comparison above | 0 to 1 of 256 |
| rigel | 0 to 2 of 256 |
| rigel with `--exact` | 0 of 256 |

So in float16 the two can't be told apart by their first choices. Comparing the probabilities of all tokens, mlx-lm in float16 was closer to the 32-bit run than rigel, and rigel with `--exact` was the closest.

Most of the different choices were close calls. The 32-bit run found the other token at most 1% less likely than its own with rigel and with mlx-lm in float16, and at most 25% with mlx-lm in bfloat16.

## How the speed was measured

In every round one program ran after the other. Each loaded the model and did the job twice, and only the second time counts. Three pairs of times are from the day before, with the same versions on the same Mac: vllm-metal in bfloat16, oMLX with its own settings, and llama.cpp's own speed test.

The Mac Studio did no other work, but it wasn't idle. A terminal window was open, macOS's moving wallpaper was running, and macOS's file and search services and now and then a browser were working. Together they used about one of the ten processor cores. From round to round the times of vllm-metal changed by about 3% and all others in the table by less than 2%. The day before, those of oMLX with its own settings changed by up to 10%.

`bench/speed.py` compares only rigel and mlx-lm, as they run without any settings. There mlx-lm calculates in bfloat16:

| Mac | mlx-lm | rigel | |
|---|---|---|---|
| Mac Studio with an M1 Max | 9.8 s | 5.5 s | 1.8 times as fast |
| GitHub's Macs with an M1 | 54 s | 25 s | 2.2 times as fast |

On the Mac Studio, rigel was 2.0 times as fast with 16 texts (three turns) and 1.8 times with 64 (two turns). On GitHub's Macs it was 1.4 to 1.6 times as fast with 16 (four turns).

GitHub's Macs are virtual machines, and their speed changes from turn to turn. In seven of eight turns with 32 texts, rigel was between 1.9 and 2.3 times as fast. In the very first turn on one of them it was 2.8 times. They have only 7 GB of memory. macOS moved some of it to the disk. That may have slowed mlx-lm more, because it held more.

## Test it

```
tests/run.sh
uv run --group bench rigel run --alone -- python -m bench.speed
uv run --group bench rigel run --memory 4 -- python -m bench.accuracy --keep /tmp/accuracy
```

The first line checks that rigel works on your Mac. Checks for models you have not downloaded are skipped. The second does the job of the chart three times with rigel and with mlx-lm in bfloat16. That takes two minutes on the Mac Studio and about ten on an M1. The third compares both with a 32-bit run, as soon as 4 GB of memory are free. If it keeps waiting on a Mac with 8 GB, leave out `--memory 4`. On one of GitHub's Macs with 7 GB it also ran that way.

To time all five programs, use `bench/engines.py`. Its first lines say which options they need.

GitHub runs the first line on two of its own Macs each time the code changes. One has macOS 15, the other macOS 26.

rigel was made on a Mac Studio with an M1 Max chip and macOS 27.2, and its speed settings come from there. The M5 Pro ran with the same settings. Newer chips may do better with others, and `bench/tune.py` looks for them.

## License

MIT
