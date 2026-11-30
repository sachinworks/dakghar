"""Logits to one token: temperature, then top-p, then a weighted pick.

Written by hand. See ARCHITECTURE.md, "Interfaces".
"""

import torch


def sample(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> int:
    """Pick one token ID from a 1-D tensor of logits. temperature == 0 means argmax."""
    raise NotImplementedError("M1")
