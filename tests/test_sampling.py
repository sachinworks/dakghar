import math

import pytest
import torch

from dakghar.sampling import _top_p_filter, sample


def softmax(xs, t=1.0):
    exps = [math.exp(x / t) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


def test_temperature_zero_is_argmax():
    assert sample(torch.tensor([0.1, 3.0, 2.9, -1.0]), temperature=0, top_p=1.0) == 1


def test_temperature_zero_ignores_top_p_and_generator():
    g = torch.Generator().manual_seed(0)
    assert sample(torch.tensor([5.0, 1.0]), temperature=0, top_p=0.1, generator=g) == 0


def test_temperature_zero_ties_go_to_lowest_id():
    assert sample(torch.tensor([1.0, 2.0, 2.0]), temperature=0, top_p=1.0) == 1


@pytest.mark.parametrize("t", [1.0, 0.5, 2.0])
def test_empirical_frequencies_match_softmax(t):
    logits = [1.0, 2.0, 0.0, -1.0]
    expected = softmax(logits, t)
    g = torch.Generator().manual_seed(1234)
    n = 20_000
    counts = [0] * len(logits)
    for _ in range(n):
        counts[sample(torch.tensor(logits), temperature=t, top_p=1.0, generator=g)] += 1
    for count, p in zip(counts, expected, strict=True):
        assert abs(count / n - p) < 0.015


def test_top_p_keeps_expected_set():
    # probs 0.5, 0.3, 0.15, 0.05. Mass before each: 0, 0.5, 0.8, 0.95.
    probs = torch.tensor([0.15, 0.5, 0.05, 0.3])
    out = _top_p_filter(probs, top_p=0.7)
    # kept: 0.5 and 0.3 (mass before 0 and 0.5 < 0.7); dropped: 0.15 (0.8), 0.05 (0.95)
    assert torch.allclose(out, torch.tensor([0.0, 0.5 / 0.8, 0.0, 0.3 / 0.8]))


def test_top_p_boundary_is_exclusive():
    # mass before the 0.15 token is exactly 0.8, so top_p=0.8 drops it
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    out = _top_p_filter(probs, top_p=0.8)
    assert out[2] == 0 and out[3] == 0


def test_top_p_one_keeps_everything():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    assert torch.allclose(_top_p_filter(probs, top_p=1.0), probs)


def test_tiny_top_p_is_greedy():
    logits = torch.tensor([0.0, 1.0, 3.0, 2.5])
    g = torch.Generator().manual_seed(0)
    picks = {sample(logits, temperature=1.0, top_p=1e-6, generator=g) for _ in range(200)}
    assert picks == {2}


def test_top_p_never_samples_dropped_tokens():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    g = torch.Generator().manual_seed(7)
    picks = {sample(logits, temperature=1.0, top_p=0.7, generator=g) for _ in range(2000)}
    assert picks == {0, 1}


def test_same_seed_same_tokens():
    logits = torch.randn(50, generator=torch.Generator().manual_seed(3))
    a = torch.Generator().manual_seed(42)
    b = torch.Generator().manual_seed(42)
    seq_a = [sample(logits, 0.8, 0.9, a) for _ in range(30)]
    seq_b = [sample(logits, 0.8, 0.9, b) for _ in range(30)]
    assert seq_a == seq_b


def test_returns_python_int():
    assert type(sample(torch.tensor([1.0, 2.0]), 1.0, 1.0)) is int


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": -0.1, "top_p": 1.0},
        {"temperature": 1.0, "top_p": 0.0},
        {"temperature": 1.0, "top_p": 1.5},
    ],
)
def test_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        sample(torch.tensor([1.0, 2.0]), **kwargs)


def test_rejects_batched_logits():
    with pytest.raises(ValueError):
        sample(torch.zeros(2, 5), 1.0, 1.0)
