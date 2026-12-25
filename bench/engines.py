"""Which program answers a list of prompts fastest on this Mac? rigel next to the programs that do the same job.

What it does   Every program gets the same prompts and writes the same number of tokens for each of them. It always takes the
               likeliest token, and no text ends early. There are two jobs:
                 write   short prompts, 512 tokens each: nearly all the time goes into writing
                 read    prompts of 900 to 1,100 tokens, 90 tokens each: much of the time goes into reading
               In every round one program runs after the other, each in a process of its own. It loads the model and does the
               job twice, the first time with other prompts. Only the second time counts. The prompts differ so that nothing
               a program has kept from the first time can help it.
How to run     from rigel's folder: uv run --group bench rigel run --alone -- python -m bench.engines --job write --engines rigel mlx-lm-float16
               The other three have to be installed first, as their GitHub pages say. Each needs options of its own:
                 vllm-metal   --vllm-python: the Python of the environment it is installed in
                 llama.cpp    --llama-server, and --gguf: the model in its format. On an M1 Max, F16 was faster than BF16.
                              llama-quantize makes one out of the other.
                 omlx         --omlx, and --omlx-models: a folder that holds a folder or link with the model's name
Changes        Nothing in rigel. The servers of llama.cpp and oMLX listen on this Mac only and are stopped after every round.
               oMLX keeps its settings and its cache in the home folder; here it gets a temporary one that is deleted.
Read it as     Seconds from handing over the prompts to the last answer, without loading. The first time is shown as well: if it
               is much shorter than the second, something disturbed the second. GB is the most memory the program has held, its
               server included. Part of that can be memory it had finished with and kept, so it is not what the job needs.
               All programs may write all texts at once. Apart from that, each runs with the fastest settings that were found
               for it on an M1 Max. mlx-lm and vllm-metal were fastest with their own, but vllm-metal runs with
               gpu_memory_utilization at 0.5. llama.cpp reads 2,048 tokens at once and stores no old prompts. oMLX doesn't
               guess several tokens ahead (mtp), takes its engine for text only, reads all prompts before it writes, and
               stores no old prompts. omlx-default is oMLX with its own settings. llama.cpp and oMLX run as servers, the
               others are called from Python. The number formats differ, and that changes both speed and exactness, so every
               row names its format. mlx-lm-float16 and rigel-exact are there to compare like with like.
               Compare only numbers from the same Mac and the same day. `rigel run` says at the end whether other programs
               used the GPU; if they did, the times do not count. It does not look at the processor, so close everything
               first. The rigel and mlx-lm parts do the same as bench/speed.py. The other three ran with llama.cpp b13708,
               vllm-metal 0.35.0 and oMLX 0.8.9. vllm-metal and oMLX calculate in the format of the model file. To see them
               in float16, make a copy of the model with bench/to_float16.py and give it to --model.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import typing
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from importlib.metadata import version
from pathlib import Path

Prompts = list[list[int]]
Answer = tuple[int, str]  # how many tokens were written, and how the first text begins
JOBS = {"write": 512, "read": 90}  # tokens to write per text
VLLM_MEMORY = 0.5  # vllm-metal's gpu_memory_utilization; it takes more with its own setting

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--engines", nargs="+", choices=("rigel", "rigel-exact", "mlx-lm", "mlx-lm-float16", "vllm-metal", "llama.cpp", "omlx", "omlx-default"), default=["rigel", "mlx-lm", "mlx-lm-float16"])
parser.add_argument("--job", choices=JOBS, default="write")
parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
parser.add_argument("--texts", type=int, default=32, help="written at the same time")
parser.add_argument("--tokens", type=int, help="to write per text, if not the usual number of the job")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--vllm-python", type=Path, default=Path.home() / ".venv-vllm-metal/bin/python")
parser.add_argument("--llama-server", default="llama-server")
parser.add_argument("--gguf", type=Path)
parser.add_argument("--omlx", default="omlx")
parser.add_argument("--omlx-models", type=Path)
parser.add_argument("--one", help=argparse.SUPPRESS)  # the file with the work, in the process of a single program
args = parser.parse_args()
NAME = args.model.rstrip("/").split("/")[-1]  # for example Qwen3.5-0.8B


# ---------- The programs. Each loads the model once and gives back a function that does the job ----------


@contextmanager
def rigel(model: str, prompts: Prompts, tokens: int, history_bits: int = 8) -> Iterator[Callable[[Prompts], Answer]]:
    from rigel.chat import Chat

    chat = Chat(model, batch=len(prompts), history_bits=history_bits)

    def write(prompts: Prompts) -> Answer:
        out = chat.write(prompts, tokens, stops=())
        return sum(len(w.tokens) for w in out), out[0].text

    yield write


@contextmanager
def mlx_lm(model: str, prompts: Prompts, tokens: int, float16: bool = False) -> Iterator[Callable[[Prompts], Answer]]:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import BatchGenerator

    net, tokenizer = load(model)
    if float16:
        net.set_dtype(mx.float16)
        mx.eval(net.parameters())

    def write(prompts: Prompts) -> Answer:
        writer, texts = BatchGenerator(net, completion_batch_size=len(prompts)), {}
        first, *_ = writer.insert(prompts, [tokens] * len(prompts))
        while new := writer.next_generated():
            for piece in new:
                texts.setdefault(piece.uid, []).append(piece.token)
        writer.close()
        return sum(map(len, texts.values())), tokenizer.decode(texts[first])

    yield write


@contextmanager
def vllm_metal(model: str, prompts: Prompts, tokens: int) -> Iterator[Callable[[Prompts], Answer]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, max_model_len=longest(prompts, tokens), gpu_memory_utilization=VLLM_MEMORY)
    how = SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True)

    def write(prompts: Prompts) -> Answer:
        out = llm.generate([{"prompt_token_ids": p} for p in prompts], how, use_tqdm=False)
        return sum(len(o.outputs[0].token_ids) for o in out), out[0].outputs[0].text

    yield write


@contextmanager
def llama_cpp(model: str, prompts: Prompts, tokens: int) -> Iterator[Callable[[Prompts], Answer]]:
    # The server divides its context (-c) among its slots, so each of them needs room for the longest text. It keeps no old
    # prompts (--cache-ram 0) and reads the model into memory (--load-mode none), or the model would not count as memory.
    room, port = str(len(prompts) * longest(prompts, tokens)), free_port()
    command = [args.llama_server, "-m", str(args.gguf), "-ngl", "99", "--parallel", str(len(prompts)), "-c", room, "-ub", "2048",
               "--cache-ram", "0", "--load-mode", "none", "--host", "127.0.0.1", "--port", str(port)]
    asks = dict(n_predict=tokens, temperature=0, ignore_eos=True, cache_prompt=False)
    with server(command, port, "/health"):
        yield lambda prompts: together([{"prompt": p, **asks} for p in prompts], port, "/completion", lambda a: (a["tokens_predicted"], a["content"]))


@contextmanager
def omlx(model: str, prompts: Prompts, tokens: int, own_settings: bool = False) -> Iterator[Callable[[Prompts], Answer]]:
    from transformers import AutoTokenizer

    tokenizer, port = AutoTokenizer.from_pretrained(model), free_port()  # it takes prompts as text only
    asks = dict(model=NAME, max_tokens=tokens, temperature=0, ignore_eos=True)
    with tempfile.TemporaryDirectory() as home:
        command = [args.omlx, "serve", "--model-dir", str(args.omlx_models), "--max-concurrent-requests", str(len(prompts)), "--host", "127.0.0.1", "--port", str(port)]
        if not own_settings:
            # With many texts it is faster when it doesn't guess several tokens ahead (mtp), takes its engine for text only,
            # reads all prompts before it writes, and stores no old prompts.
            command.append("--no-cache")
            (settings := Path(home, ".omlx")).mkdir()
            model_settings = {NAME: {"mtp_enabled": False, "model_type_override": "llm"}}
            (settings / "model_settings.json").write_text(json.dumps({"version": 4, "models": model_settings}))
            (settings / "settings.json").write_text(json.dumps({"version": "1.0", "scheduler": {"concurrent_priority": "prefill"}}))
        with server(command, port, "/v1/models", os.environ | {"HOME": home}):
            yield lambda prompts: together([{"prompt": tokenizer.decode(p), **asks} for p in prompts], port, "/v1/completions",
                                           lambda a: (a["usage"]["completion_tokens"], a["choices"][0]["text"]))


# Every program, and the number format it calculates in.
ENGINES = {
    "rigel": (rigel, "float16, history in 8 bits"),
    "rigel-exact": (partial(rigel, history_bits=16), "float16, history in 16 bits"),
    "mlx-lm": (mlx_lm, "as in the model file"),
    "mlx-lm-float16": (partial(mlx_lm, float16=True), "float16"),
    "vllm-metal": (vllm_metal, f"as in the model file, gpu_memory_utilization {VLLM_MEMORY}"),
    "llama.cpp": (llama_cpp, args.gguf.name if args.gguf else ""),
    "omlx": (omlx, "as in the model file"),
    "omlx-default": (partial(omlx, own_settings=True), "as in the model file, with its own settings"),
}


# ---------- What they share ----------


def longest(prompts: Prompts, tokens: int) -> int:
    """Room for the longest prompt and its answer. The prompts for warming up are just as long as the others."""
    return max(map(len, prompts)) + tokens + 8


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def server(command: list[str], port: int, ready: str, env: dict[str, str] | None = None) -> Iterator[None]:
    """Starts a server, waits until it answers, and stops it at the end. What it prints goes to standard error."""
    job = subprocess.Popen(command, env=env, stdout=sys.stderr)
    try:
        until = time.monotonic() + 300
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{ready}", timeout=5).close()
                break
            except (urllib.error.URLError, OSError):
                if job.poll() is not None or time.monotonic() > until:
                    raise SystemExit(f"this server did not start: {' '.join(command)}") from None
                time.sleep(0.5)
        if job.poll() is not None:
            raise SystemExit(f"another program answered instead of this server: {' '.join(command)}")
        yield
    finally:
        job.terminate()
        job.wait()


def together(bodies: list[dict], port: int, path: str, read: Callable[[dict], Answer]) -> Answer:
    """Sends all requests at once and waits for all answers."""

    def ask(body: dict) -> Answer:
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3600) as answer:
            return read(json.load(answer))

    with ThreadPoolExecutor(len(bodies)) as pool:
        out = list(pool.map(ask, bodies))
    return sum(count for count, _ in out), out[0][1]


def release(engine: str) -> str:
    """Which version of a program ran."""
    if engine == "llama.cpp":
        said = subprocess.run([args.llama_server, "--version"], capture_output=True, text=True)
        return (said.stdout + said.stderr).strip().splitlines()[0]
    if engine.startswith("omlx"):
        return subprocess.run([args.omlx, "--version"], capture_output=True, text=True).stdout.strip()
    if engine == "vllm-metal":
        return f"vllm-metal {version('vllm-metal')}, vllm {version('vllm')}"
    program = "rigel" if engine.startswith("rigel") else "mlx-lm"
    return f"{program} {version(program)}"


def one(work: dict) -> None:
    """In the process of a single program: warms up, does the job against the clock, says how it went, and waits until it is
    told to end, so that the process that started this one can look up the memory."""
    prompts, tokens = work["prompts"], work["tokens"]
    with ENGINES[work["engine"]][0](work["model"], prompts, tokens) as write:
        start = time.perf_counter()
        write(work["warm"])
        first = time.perf_counter() - start
        start = time.perf_counter()
        count, text = write(prompts)
        took = time.perf_counter() - start
        if count != len(prompts) * tokens:
            raise SystemExit(f"{work['engine']} wrote {count} tokens instead of {len(prompts) * tokens}, so its time does not count")
        print(json.dumps(dict(seconds=took, first=first, version=release(work["engine"]), text=text[:70])), file=work_out, flush=True)
        sys.stdin.read()


# ---------- The process that starts the others ----------


def short(tokenizer: typing.Any, start: int) -> Prompts:
    """Of different lengths, like real prompts, and the same as in bench/speed.py when start is 0."""
    return [tokenizer.encode(f"Here is a long story about the number {start + i + 1}{' and its neighbours' * (i % 8)}.") for i in range(args.texts)]


def long(tokenizer: typing.Any) -> tuple[Prompts, Prompts]:
    """Pieces of files that every Mac with Python has. No two are the same, and no two begin in the same way."""
    text = [t for part in (argparse, inspect, tarfile, typing) for t in tokenizer.encode(Path(part.__file__).read_text())]
    pieces = [text[i * 1100 : i * 1100 + 900 + i % args.texts * 200 // args.texts] for i in range(2 * args.texts)]
    if len(pieces[-1]) < 900:
        raise SystemExit("not enough text for so many prompts, use a smaller --texts")
    return pieces[: args.texts], pieces[args.texts :]


def main() -> None:
    from rigel import gpu, memory
    from rigel.chat import find
    from transformers import AutoTokenizer

    model, tokens = str(find(args.model)), args.tokens or JOBS[args.job]
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts, warm = (short(tokenizer, 0), short(tokenizer, 1000)) if args.job == "write" else long(tokenizer)
    used = {engine.removesuffix("-default") for engine in args.engines}
    for engine, option, given in (("llama.cpp", "--gguf", args.gguf), ("omlx", "--omlx-models", args.omlx_models), ("vllm-metal", "--vllm-python", args.vllm_python.exists())):
        if engine in used and not given:
            raise SystemExit(f"{engine} needs {option}, see --help")
    if "llama.cpp" in used and NAME.lower().removesuffix("-float16") not in args.gguf.name.lower():
        raise SystemExit(f"{args.gguf.name} does not look like {NAME}, and all programs have to run the same model")
    if "omlx" in used and not (args.omlx_models / NAME / "config.json").exists():
        raise SystemExit(f"there is no model {NAME} in {args.omlx_models}")

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    print(f"{chip}, macOS {platform.mac_ver()[0]}, {time.strftime('%d %B %Y, %H:%M')}")
    print(f"{args.model}: {args.texts} prompts of {min(map(len, prompts))} to {max(map(len, prompts))} tokens, {tokens} tokens written for each", flush=True)

    seconds: dict[str, list[float]] = {engine: [] for engine in args.engines}
    folder = Path(tempfile.mkdtemp())
    try:
        for turn in range(args.rounds):
            order = args.engines[turn % len(args.engines) :] + args.engines[: turn % len(args.engines)]  # nobody always goes first
            for engine in order:
                work = folder / "work.json"
                work.write_text(json.dumps(dict(engine=engine, model=model, tokens=tokens, prompts=prompts, warm=warm)))
                python = str(args.vllm_python) if engine == "vllm-metal" else sys.executable
                job = subprocess.Popen([python, __file__, *sys.argv[1:], "--one", str(work)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                line = job.stdout.readline()
                held = sum(h[1] for pid in gpu.family(job.pid) if (h := memory.held(pid))) / 2**30
                job.stdin.close()
                if job.wait() or not line:
                    raise SystemExit(f"{engine} did not finish")
                said = json.loads(line)
                seconds[engine].append(said["seconds"])
                print(f"{engine:15s}{said['seconds']:7.2f} s {args.texts * tokens / said['seconds']:8,.0f} tokens/s {held:5.1f} GB   first time {said['first']:.2f} s   {said['version']}   {said['text']!r}", flush=True)
    finally:
        shutil.rmtree(folder)

    print("Middle round of each:")
    for engine, took in sorted(seconds.items(), key=lambda item: statistics.median(item[1])):
        print(f"  {engine:15s}{statistics.median(took):7.2f} s   (from {min(took):.2f} to {max(took):.2f})   {ENGINES[engine][1]}")


if __name__ == "__main__":  # vLLM starts processes that load this file again, and those must not start a round of their own
    if args.one:
        # Only the result may go to standard output, whatever a program prints there while it loads.
        work_out = os.fdopen(os.dup(1), "w")
        os.dup2(2, 1)
        one(json.loads(Path(args.one).read_text()))
    else:
        main()
