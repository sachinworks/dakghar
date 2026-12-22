"""Waiting queue, admission, and the step loop.

See ARCHITECTURE.md, "Request lifecycle". One step() does four things in order:

1. Drain: move new requests from the thread-safe inbox to the waiting deque.
2. Admit: prefill each waiting request, sample and emit its first token.
3. Decode: one token for each request that was already running before this step.
4. Clean up: free finished requests' KV caches and call on_finish.

Only the inbox is shared between threads. Everything else is touched by the engine
thread alone, so it needs no locks.

There is no KV budget yet: every waiting request is admitted at the next step. The
budget, abort() and stats() arrive in M4.
"""

import argparse
import queue
import time
from collections import deque
from dataclasses import dataclass

import torch

from dakghar.engine import Engine
from dakghar.request import Request, Status
from dakghar.sampling import sample


@dataclass
class Stats:
    running: int
    waiting: int
    reserved_tokens: int
    budget_tokens: int


class Scheduler:
    def __init__(self, engine: Engine, kv_budget_tokens: int = 4096, batched: bool = False):
        self.engine = engine
        self.kv_budget_tokens = kv_budget_tokens  # not enforced until M4
        self.batched = batched
        self._inbox: queue.SimpleQueue[Request] = queue.SimpleQueue()
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def submit(self, request: Request) -> None:
        """Hand a request to the scheduler. Safe to call from any thread."""
        self._inbox.put(request)

    def abort(self, request_id: str) -> None:
        """Ask for a request to be dropped at the next step. Safe to call from any thread."""
        raise NotImplementedError("M4")

    def step(self) -> bool:
        """Drain, admit, decode, clean up. Returns False when there was nothing to do."""
        self._drain()
        if not self.waiting and not self.running:
            return False

        # Requests running before this step get a decode. Those admitted below already
        # got their first token from prefill, so they wait for the next step.
        to_decode = list(self.running)

        while self.waiting:
            self._admit(self.waiting.popleft())

        if to_decode:
            decode = (
                self.engine.decode_step_batched if self.batched else self.engine.decode_step_turns
            )
            for request, logits in zip(to_decode, decode(to_decode), strict=True):
                self._emit(request, self._sample(request, logits))

        self._clean_up()
        return True

    def stats(self) -> Stats:
        raise NotImplementedError("M4")

    # The parts of a step.

    def _drain(self) -> None:
        while True:
            try:
                self.waiting.append(self._inbox.get_nowait())
            except queue.Empty:
                return

    def _admit(self, request: Request) -> None:
        if request.seed is not None:
            request.generator = torch.Generator().manual_seed(request.seed)
        request.status = Status.RUNNING
        self.running.append(request)
        self._emit(request, self._sample(request, self.engine.prefill(request)))

    def _clean_up(self) -> None:
        still_running = []
        for request in self.running:
            if request.status is Status.FINISHED:
                self.engine.free(request)
                request.on_finish(request.finish_reason)
            else:
                still_running.append(request)
        self.running = still_running

    # Helpers.

    def _sample(self, request: Request, logits: torch.Tensor) -> int:
        return sample(logits, request.temperature, request.top_p, request.generator)

    def _emit(self, request: Request, token: int) -> None:
        """Record one token, pass it to on_token, and mark the request finished if done."""
        if request.first_token_time is None:
            request.first_token_time = time.monotonic()
        request.output_ids.append(token)
        request.on_token(token)
        if token == self.engine.eos_id:
            request.finish_reason = "stop"
        elif len(request.output_ids) >= request.max_tokens:
            request.finish_reason = "length"
        if request.finish_reason is not None:
            request.status = Status.FINISHED


def main() -> None:
    """M2 proof: a short request that arrives late finishes before an early long one."""
    parser = argparse.ArgumentParser(description="Two requests taking turns on one model.")
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--long-tokens", type=int, default=20)
    parser.add_argument("--short-tokens", type=int, default=5)
    parser.add_argument("--late-by", type=int, default=4, help="steps before the short one")
    parser.add_argument("--batched", action="store_true", help="one model call per step (M3)")
    args = parser.parse_args()

    engine = Engine(args.model)
    scheduler = Scheduler(engine, batched=args.batched)
    step_no = 0

    def make(request_id: str, prompt: str, max_tokens: int) -> Request:
        def on_token(token: int) -> None:
            text = engine.tokenizer.decode([token])
            print(f"step {step_no:>3}  {request_id:<5}  {token:>6}  {text!r}")

        def on_finish(reason: str) -> None:
            print(f"step {step_no:>3}  {request_id:<5}  finished ({reason})")

        return Request(
            id=request_id,
            prompt_ids=engine.tokenizer.encode(prompt),
            max_tokens=max_tokens,
            temperature=0,
            on_token=on_token,
            on_finish=on_finish,
        )

    scheduler.submit(make("long", "The post office opens at", args.long_tokens))
    while scheduler.step():
        step_no += 1
        if step_no == args.late_by:
            scheduler.submit(
                make(
                    "short", "In 1969, the first person to walk on the moon was", args.short_tokens
                )
            )


if __name__ == "__main__":
    main()
