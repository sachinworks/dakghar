"""Waiting queue, admission against the KV budget, and the step loop.

Written by hand. See ARCHITECTURE.md, "Request lifecycle".
"""

from dataclasses import dataclass

from dakghar.engine import Engine
from dakghar.request import Request


@dataclass
class Stats:
    running: int
    waiting: int
    reserved_tokens: int
    budget_tokens: int


class Scheduler:
    def __init__(self, engine: Engine, kv_budget_tokens: int = 4096, batched: bool = True):
        raise NotImplementedError("M2")

    def submit(self, request: Request) -> None:
        """Hand a request to the scheduler. Safe to call from any thread."""
        raise NotImplementedError("M2")

    def abort(self, request_id: str) -> None:
        """Ask for a request to be dropped at the next step. Safe to call from any thread."""
        raise NotImplementedError("M4")

    def step(self) -> bool:
        """Drain, admit, decode, clean up. Returns False when there was nothing to do."""
        raise NotImplementedError("M2")

    def stats(self) -> Stats:
        raise NotImplementedError("M4")
