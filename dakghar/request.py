"""The record that travels through the server: one per client request."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    id: str
    prompt_ids: list[int]
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int | None = None

    # Called on the engine thread. The runner points these at the asyncio bridge.
    on_token: Callable[[int], None] = lambda token: None
    on_finish: Callable[[str], None] = lambda reason: None

    # Filled in by the scheduler and engine.
    status: Status = Status.WAITING
    output_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None  # "stop", "length", "abort" or "error"
    kv: Any = None  # the engine's per-request KV cache
    generator: Any = None  # torch.Generator seeded from `seed`
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: float | None = None

    @property
    def reserved_tokens(self) -> int:
        """What this request holds from the KV budget while it runs."""
        return len(self.prompt_ids) + self.max_tokens
