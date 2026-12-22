"""Time one decode step, turns versus batched, at several batch sizes. No scheduler, no HTTP.

    python bench/decode_timing.py --sizes 1 2 4 8 16 --steps 20

For each batch size it prefills that many requests (prompts of mixed lengths), then runs
`--steps` decode steps in each mode, feeding back the greedy token every time. EOS is
ignored, so every step decodes every request. Prints a Markdown table with the time per
step and decode tokens per second, plus the machine and library versions.

This is the M3 throughput number. The end-to-end benchmark over HTTP is M5's
bench/measure.py.
"""

import argparse
import platform
import statistics
import time

import torch
import transformers

from dakghar.engine import Engine
from dakghar.request import Request
from dakghar.sampling import sample

PROMPTS = [
    "The post office opens at",
    "Hi",
    "In 1969, the first person to walk on the moon was",
    "Once upon a time",
    "The quick brown fox jumps over the lazy",
    "def add(a, b):",
    "Requests arrive like letters, wait their turn, and",
    "Dakghar means",
]


def prefilled(engine: Engine, size: int) -> list[Request]:
    requests = []
    for i in range(size):
        prompt_ids = engine.tokenizer.encode(PROMPTS[i % len(PROMPTS)])
        r = Request(id=str(i), prompt_ids=prompt_ids, max_tokens=10_000, temperature=0)
        r.output_ids.append(sample(engine.prefill(r), 0, 1.0))
        requests.append(r)
    return requests


def time_steps(engine: Engine, size: int, steps: int, batched: bool) -> list[float]:
    """Seconds for each decode step, after one untimed warm-up step."""
    decode = engine.decode_step_batched if batched else engine.decode_step_turns
    requests = prefilled(engine, size)
    timings = []
    for i in range(steps + 1):
        start = time.perf_counter()
        logits = decode(requests)
        elapsed = time.perf_counter() - start
        for r, row in zip(requests, logits, strict=True):
            r.output_ids.append(sample(row, 0, 1.0))
        if i > 0:
            timings.append(elapsed)
    return timings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--torch-threads", type=int, default=None)
    args = parser.parse_args()

    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    engine = Engine(args.model)

    print(f"model {args.model}, {args.steps} timed steps per cell, median per step")
    print(
        f"{platform.processor() or platform.machine()}, {platform.system()} "
        f"{platform.release()}, torch {torch.__version__} ({torch.get_num_threads()} threads), "
        f"transformers {transformers.__version__}, python {platform.python_version()}"
    )
    print()
    print("| Running | Turns ms/step | Batched ms/step | Turns tok/s | Batched tok/s | Speed-up |")
    print("|---|---|---|---|---|---|")
    for size in args.sizes:
        turns = statistics.median(time_steps(engine, size, args.steps, batched=False))
        batched = statistics.median(time_steps(engine, size, args.steps, batched=True))
        print(
            f"| {size} | {turns * 1e3:.1f} | {batched * 1e3:.1f} | {size / turns:.0f} "
            f"| {size / batched:.0f} | {turns / batched:.2f}x |",
            flush=True,
        )


if __name__ == "__main__":
    main()
