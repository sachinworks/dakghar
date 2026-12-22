"""Logits to one token: temperature, then top-p, then a weighted pick.

See ARCHITECTURE.md, "Interfaces".
"""

import torch


def sample(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None = None,
) -> int:
    """Pick one token ID from a 1-D tensor of logits. temperature == 0 means argmax."""
    if logits.dim() != 1:
        raise ValueError(f"expected 1-D logits, got shape {tuple(logits.shape)}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if not 0 < top_p <= 1:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    if temperature == 0:
        return int(torch.argmax(logits))

    probs = torch.softmax(logits.float() / temperature, dim=-1)

    if top_p < 1.0:
        probs = _top_p_filter(probs, top_p)

    return int(torch.multinomial(probs, num_samples=1, generator=generator))


def _top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the smallest set of most likely tokens whose mass reaches top_p, renormalised.

    A token is kept if the mass of the tokens strictly more likely than it is below top_p,
    so the most likely token is always kept.
    """
    sorted_probs, order = torch.sort(probs, descending=True)
    mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
    sorted_probs = sorted_probs.masked_fill(mass_before >= top_p, 0.0)
    kept = torch.zeros_like(probs).scatter(0, order, sorted_probs)
    return kept / kept.sum()
