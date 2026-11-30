"""Model loading, prefill, decode steps and per-request KV caches.

Written by hand. See ARCHITECTURE.md, "The engine".
"""

import torch

from dakghar.request import Request


class Engine:
    def __init__(self, model_name: str = "distilgpt2", device: str = "cpu"):
        raise NotImplementedError("M1")

    def prefill(self, request: Request) -> torch.Tensor:
        """Run the whole prompt once. Store request.kv, return next-token logits [vocab]."""
        raise NotImplementedError("M1")

    def decode_step_turns(self, requests: list[Request]) -> list[torch.Tensor]:
        """One model call per request. Returns next-token logits for each."""
        raise NotImplementedError("M1 for one request, M2 for many")

    def decode_step_batched(self, requests: list[Request]) -> list[torch.Tensor]:
        """One model call for all requests, with left-padded caches."""
        raise NotImplementedError("M3")

    def free(self, request: Request) -> None:
        """Drop the request's KV cache."""
        raise NotImplementedError("M1")
