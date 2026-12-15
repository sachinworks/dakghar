"""M1 proof: our prefill + decode loop gives the same tokens as model.generate.

These load the real distilgpt2, so they are marked slow. Run only fast tests with
`pytest -m "not slow"`.
"""

import pytest
import torch

from dakghar.engine import Engine, _from_hf, _to_hf
from dakghar.request import Request
from dakghar.sampling import sample

pytestmark = pytest.mark.slow

PROMPTS = [
    "The post office opens at",
    "Once upon a time",
    "In 1969, the first person to walk on the moon was",
    "def add(a, b):",
    "Hello",
]


@pytest.fixture(scope="module")
def engine():
    torch.manual_seed(0)
    return Engine("distilgpt2")


def reference(engine, prompt_ids, max_tokens):
    """Greedy tokens from Transformers' own generate."""
    ids = torch.tensor([prompt_ids])
    with torch.inference_mode():
        out = engine.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=max_tokens,
            pad_token_id=engine.eos_id,
        )
    return out[0, len(prompt_ids) :].tolist()


@pytest.mark.parametrize("prompt", PROMPTS)
def test_matches_model_generate(engine, prompt):
    prompt_ids = engine.tokenizer.encode(prompt)
    assert engine.generate(prompt_ids, max_tokens=40) == reference(engine, prompt_ids, 40)


@pytest.mark.parametrize(
    "prompt, eos_position",
    [
        ("This article was originally published", 7),  # EOS from a decode step
        ("Follow us on Twitter.", 1),  # EOS straight from prefill
    ],
)
def test_matches_model_generate_when_eos_stops_early(engine, prompt, eos_position):
    # Greedy distilgpt2 reaches EOS on these prompts, so the stop path is checked
    # against the reference as well as the max_tokens path.
    prompt_ids = engine.tokenizer.encode(prompt)
    ours = engine.generate(prompt_ids, max_tokens=60)
    assert len(ours) == eos_position and ours[-1] == engine.eos_id
    ref = reference(engine, prompt_ids, 60)
    assert ref[: len(ours)] == ours


def test_kv_shape_and_length_invariant(engine):
    prompt_ids = engine.tokenizer.encode("The post office opens at")
    r = Request(id="t", prompt_ids=prompt_ids, max_tokens=5)

    logits = engine.prefill(r)
    assert logits.shape == (engine.model.config.vocab_size,)
    assert len(r.kv) == engine.n_layer == 6
    for k, v in r.kv:
        assert k.shape == v.shape == (12, len(prompt_ids), 64)

    r.output_ids.append(sample(logits, 0, 1.0))
    for _ in range(4):
        assert r.kv[0][0].shape[1] == len(r.prompt_ids) + len(r.output_ids) - 1
        (logits,) = engine.decode_step_turns([r])
        r.output_ids.append(sample(logits, 0, 1.0))
    assert r.kv[0][0].shape[1] == len(r.prompt_ids) + len(r.output_ids) - 1


def test_decode_matches_full_forward(engine):
    prompt_ids = engine.tokenizer.encode("Requests arrive like letters")
    r = Request(id="t", prompt_ids=prompt_ids, max_tokens=3)
    r.output_ids.append(sample(engine.prefill(r), 0, 1.0))
    (cached,) = engine.decode_step_turns([r])
    with torch.inference_mode():
        full = engine.model(input_ids=torch.tensor([prompt_ids + r.output_ids])).logits[0, -1]
    assert torch.allclose(cached, full, atol=1e-3)


def test_turns_handles_several_requests_of_different_lengths(engine):
    prompts = ["Hi", "The quick brown fox jumps over the lazy", "Dakghar means"]
    requests = []
    for i, p in enumerate(prompts):
        r = Request(id=str(i), prompt_ids=engine.tokenizer.encode(p), max_tokens=6)
        r.output_ids.append(sample(engine.prefill(r), 0, 1.0))
        requests.append(r)
    for _ in range(5):
        for r, logits in zip(requests, engine.decode_step_turns(requests), strict=True):
            r.output_ids.append(sample(logits, 0, 1.0))
    for r in requests:
        assert r.output_ids == engine.generate(r.prompt_ids, max_tokens=6)


def test_free_drops_cache(engine):
    r = Request(id="t", prompt_ids=engine.tokenizer.encode("Hello"), max_tokens=1)
    engine.prefill(r)
    engine.free(r)
    assert r.kv is None


def test_decode_before_prefill_is_an_error(engine):
    r = Request(id="t", prompt_ids=[1, 2, 3], max_tokens=1)
    with pytest.raises(ValueError):
        engine.decode_step_turns([r])


def test_empty_prompt_is_an_error(engine):
    with pytest.raises(ValueError):
        engine.prefill(Request(id="t", prompt_ids=[], max_tokens=1))


def test_generate_rejects_zero_max_tokens(engine):
    with pytest.raises(ValueError):
        engine.generate([1, 2, 3], max_tokens=0)


def test_generate_rejects_over_context(engine):
    with pytest.raises(ValueError):
        engine.generate([1] * 1000, max_tokens=100)


def test_cache_conversion_round_trip():
    layers = [(torch.randn(2, 12, 4, 64), torch.randn(2, 12, 4, 64)) for _ in range(6)]
    back = _from_hf(_to_hf(layers))
    assert len(back) == 6
    for (k, v), (k2, v2) in zip(layers, back, strict=True):
        assert torch.equal(k, k2) and torch.equal(v, v2)


def test_complete_returns_text(engine):
    text = engine.complete("The post office opens at", max_tokens=10)
    assert isinstance(text, str) and text
