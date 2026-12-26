"""rigel on the command line: many prompts in, many answers out, and a queue for the GPU.

  rigel status                                    who uses the GPU, and how much memory is left
  rigel write  --model M --most 400 < in > out    goes on with every prompt
  rigel choose --model M --words A B C D < in     how likely is each word after every prompt?
  rigel score  --model M < in                     how likely is the "ending" of every line?
  rigel run --memory 12 -- python train.py        waits until the GPU is free and 12 GB fit, then runs the command
  rigel run --share --cores 4 -- make test        does not need the GPU: runs beside other jobs when 4 cores are free
  rigel hold 12345                                for a script that runs already: later jobs wait until process 12345 ends

Input and output are JSON, one object per line. A line has a "prompt" (text) or "messages" (a chat), for `score` also an
"ending"; whatever else it has is copied to the output, such as an "id". M is a model folder or a name like
Qwen/Qwen3.5-4B from the Hugging Face cache. All prompts run together: put as many as you can into one call.
Like `rigel run`, the others wait until the GPU is free, too; with --now they do not. Progress goes to the error output.
Nothing is downloaded; nothing on disk is changed, apart from the list of waiting jobs in ~/.cache/rigel/queue.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext

from . import gpu


def progress(total: int):
    start = last = time.perf_counter()

    def show(done: int, written: int) -> None:
        nonlocal last
        if (now := time.perf_counter()) - last > 10:
            print(f"{done} of {total} done, {written:,} tokens written, {written / (now - start):,.0f} per second", file=sys.stderr, flush=True)
            last = now

    return show


def main() -> int:
    parser = argparse.ArgumentParser(prog="rigel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    kinds.add_parser("status", help="who uses the GPU, and how much memory is left")
    turn = kinds.add_parser("run", help="run a command when the GPU is free")
    turn.add_argument("--memory", type=float, default=0, help="GB the command will need")
    turn.add_argument("--quiet", type=float, default=20, help="seconds the GPU must have been free")
    turn.add_argument("--share", action="store_true", help="the command does not need the GPU: run it beside other jobs, as soon as its memory and processor cores are free")
    turn.add_argument("--cores", type=int, default=1, help="with --share: processor cores that the command keeps busy")
    turn.add_argument("--alone", action="store_true", help="for timings: nothing else from the queue runs at the same time")
    turn.add_argument("command", nargs=argparse.REMAINDER)
    hold = kinds.add_parser("hold", help="later jobs wait until a process that is running already has ended")
    hold.add_argument("pid", type=int, help="its number, for example that of a script that starts one GPU job after the other")
    for kind, about in (("write", "go on with prompts"), ("choose", "how likely are these words"), ("score", "how likely are these endings")):
        p = kinds.add_parser(kind, help=about)
        p.add_argument("--model", required=True)
        p.add_argument("--revision")
        p.add_argument("--batch", type=int, default=32, help="most texts at the same time")
        p.add_argument("--now", action="store_true", help="do not wait for a free GPU: next to another job both are slow, and macOS may stop one of them")
        p.add_argument("--exact", action="store_true", help="keep what has been read in 16 or 32 bits instead of 8 or 16: closer to the exact result, slower for long texts")
        p.add_argument("--thinking", choices=("on", "off"), help="for chat templates that have this switch")
        if kind == "choose":
            p.add_argument("--words", nargs="+", required=True, help="single tokens")
        if kind == "write":
            p.add_argument("--most", type=int, default=1024, help="tokens to write at most; a line may have its own \"most\"")
            p.add_argument("--temperature", type=float, default=0.0, help="0 always takes the best token")
            p.add_argument("--top-p", type=float, default=1.0)
            p.add_argument("--top-k", type=int, default=0, help="draw from this many of the best tokens, at most 64 (0: from all)")
            p.add_argument("--penalty", type=float, default=0.0, help="presence penalty")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--logs", action="store_true", help="also give the log-probability of each token and the entropy")
    args = parser.parse_args()

    if args.kind == "status":
        print(gpu.status())
        return 0
    if args.kind == "hold":
        print(gpu.reserve(args.pid))
        return 0
    if args.kind == "run":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("rigel run needs a command after --")
        if args.share and args.alone:
            parser.error("a job that shares the Mac cannot be alone on it: give --share or --alone")
        return gpu.run(command, need=args.memory, quiet=args.quiet, share=args.share, alone=args.alone, cores=args.cores)

    lines = [json.loads(line) for line in sys.stdin if line.strip()]
    lines = [{"prompt": line} if isinstance(line, str) else line for line in lines]
    with nullcontext() if args.now else gpu.turn(f"rigel {args.kind} --model {args.model}, {len(lines)} lines", quiet=0):
        found = answer(args, lines)
    for line, new in zip(lines, found):
        print(json.dumps({k: v for k, v in line.items() if k not in ("prompt", "messages")} | new, ensure_ascii=False))
    return 0


def answer(args: argparse.Namespace, lines: list[dict]) -> list[dict]:
    """What the model has to say to each line."""
    from .chat import Chat
    from .engine import Sampling

    prompts, show = [line.get("messages") or line["prompt"] for line in lines], progress(len(lines))
    switch = {} if args.thinking is None else {"enable_thinking": args.thinking == "on", "thinking": args.thinking == "on"}
    model = Chat(args.model, args.revision, batch=args.batch, history_bits=16 if args.exact else 8, logs=getattr(args, "logs", False), **switch)
    if args.kind == "write":
        how = Sampling(args.temperature, args.top_p, args.top_k, args.penalty)
        return [{"text": w.text, "tokens": len(w.tokens), "finish": w.finish} | ({"logs": w.logs} if w.logs else {})
                for w in model.write(prompts, [line.get("most", args.most) for line in lines], how, seed=args.seed, progress=show)]
    if args.kind == "choose":
        return [{"words": {word: {"score": s, "log": log} for word, (s, log) in zip(args.words, pairs)}, "best": args.words[max(range(len(pairs)), key=lambda i: pairs[i][0])]}
                for pairs in model.choose(prompts, args.words, show)]
    return [{"log": sum(logs), "logs": logs} for logs in model.score([(p, line["ending"]) for p, line in zip(prompts, lines)], show)]


if __name__ == "__main__":
    sys.exit(main())
