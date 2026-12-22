"""Waiting queue, admission against the KV budget, and the step loop.

See ARCHITECTURE.md, "Request lifecycle" and "Admission and the KV budget". One step()
does four things in order:

1. Drain: move new requests from the thread-safe inbox to the waiting deque, and apply
   pending aborts.
2. Admit: while the head of the waiting deque fits in the free budget, reserve
   prompt_tokens + max_tokens for it, prefill, and emit its first token.
3. Decode: one token for each request that was already running before this step.
4. Clean up: free finished requests' KV caches, return their reservations, and call
   on_finish.

Only the inbox and the abort queue are shared between threads. Everything else is touched
by the engine thread alone, so it needs no locks.

Admission is first come, first served. If the head of the queue does not fit, nothing
behind it is admitted, even a request that would fit.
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
        if kv_budget_tokens < 1:
            raise ValueError(f"kv_budget_tokens must be >= 1, got {kv_budget_tokens}")
        self.engine = engine
        self.kv_budget_tokens = kv_budget_tokens
        self.batched = batched
        self._inbox: queue.SimpleQueue[Request] = queue.SimpleQueue()
        self._aborts: queue.SimpleQueue[str] = queue.SimpleQueue()
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.reserved_tokens = 0
        self._aborted_waiting: list[Request] = []

    def submit(self, request: Request) -> None:
        """Hand a request to the scheduler. Safe to call from any thread.

        A request that could never fit, even with the budget empty, is refused here: in the
        queue it would block everyone behind it for ever.
        """
        if request.reserved_tokens > self.kv_budget_tokens:
            raise ValueError(
                f"request {request.id}: prompt + max_tokens = {request.reserved_tokens} "
                f"exceeds the KV budget of {self.kv_budget_tokens} tokens"
            )
        self._inbox.put(request)

    def abort(self, request_id: str) -> None:
        """Ask for a request to be dropped at the next step. Safe to call from any thread.

        Unknown or already finished IDs are ignored.
        """
        self._aborts.put(request_id)

    def step(self) -> bool:
        """Drain, admit, decode, clean up. Returns False when there was nothing to do."""
        self._drain()
        if not self.waiting and not self.running:
            self._clean_up()  # requests aborted before they were ever admitted
            return False

        # Requests running before this step get a decode. Those admitted below already
        # got their first token from prefill, so they wait for the next step.
        to_decode = [r for r in self.running if r.status is Status.RUNNING]

        while self.waiting and self._fits(self.waiting[0]):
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
        """Counts for the metrics page. Call on the engine thread, between steps."""
        return Stats(
            running=len(self.running),
            waiting=len(self.waiting),
            reserved_tokens=self.reserved_tokens,
            budget_tokens=self.kv_budget_tokens,
        )

    # The parts of a step.

    def _drain(self) -> None:
        while True:
            try:
                self.waiting.append(self._inbox.get_nowait())
            except queue.Empty:
                break
        while True:
            try:
                self._apply_abort(self._aborts.get_nowait())
            except queue.Empty:
                break

    def _apply_abort(self, request_id: str) -> None:
        for request in self.waiting:
            if request.id == request_id:
                self.waiting.remove(request)
                # Never admitted, so it holds no budget and no cache. Clean-up still calls
                # its on_finish, so every request is finished in one place.
                self._aborted_waiting.append(request)
                request.finish_reason = "abort"
                request.status = Status.FINISHED
                return
        for request in self.running:
            if request.id == request_id and request.status is Status.RUNNING:
                request.finish_reason = "abort"
                request.status = Status.FINISHED
                return

    def _fits(self, request: Request) -> bool:
        return self.reserved_tokens + request.reserved_tokens <= self.kv_budget_tokens

    def _admit(self, request: Request) -> None:
        if request.seed is not None:
            request.generator = torch.Generator().manual_seed(request.seed)
        self.reserved_tokens += request.reserved_tokens
        request.status = Status.RUNNING
        self.running.append(request)
        self._emit(request, self._sample(request, self.engine.prefill(request)))

    def _clean_up(self) -> None:
        for request in self._aborted_waiting:
            request.on_finish(request.finish_reason)
        self._aborted_waiting = []
        still_running = []
        for request in self.running:
            if request.status is Status.FINISHED:
                self.engine.free(request)
                self.reserved_tokens -= request.reserved_tokens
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
