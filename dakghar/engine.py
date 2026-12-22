"""Model loading, prefill, decode steps and per-request KV caches.

See ARCHITECTURE.md, "The engine".

A request's KV cache is our own type, not Transformers' cache object:

    KV = list[tuple[Tensor, Tensor]]   # one (key, value) pair per layer
                                       # each [heads, length, head_dim], no batch dim

Everything that depends on the Transformers version lives in _to_hf, _from_hf and
Engine._forward. Between steps the cache holds every token except the last sampled one:
length == len(prompt_ids) + len(output_ids) - 1. The next decode call feeds that last
token in.
"""

import argparse
import inspect

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from dakghar.request import Request
from dakghar.sampling import sample

KV = list[tuple[torch.Tensor, torch.Tensor]]


def _to_hf(layers: KV) -> DynamicCache:
    """Build a Transformers cache from per-layer (key, value) tensors of shape [B, H, L, D]."""
    cache = DynamicCache()
    for layer_idx, (key, value) in enumerate(layers):
        cache.update(key, value, layer_idx)
    return cache


def _from_hf(cache: DynamicCache) -> KV:
    """Per-layer (key, value) tensors of shape [B, H, L, D] from a Transformers cache."""
    return [(layer.keys, layer.values) for layer in cache.layers]


def _pad_left(tensor: torch.Tensor, length: int) -> torch.Tensor:
    """Pad a [heads, L_i, head_dim] tensor with zeros on the left of dim 1, to `length`."""
    return torch.nn.functional.pad(tensor, (0, 0, length - tensor.shape[1], 0))


class Engine:
    def __init__(self, model_name: str = "distilgpt2", device: str = "cpu"):
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        config = self.model.config
        self.eos_id: int = self.tokenizer.eos_token_id
        self.max_context: int = config.n_positions
        self.n_layer: int = config.n_layer
        # Transformers 5.x names the cache `cache` on the way in and out. 4.x, still used
        # on Intel Macs, calls it `past_key_values`.
        forward_params = inspect.signature(self.model.forward).parameters
        self._cache_name = "cache" if "cache" in forward_params else "past_key_values"

    def _forward(
        self,
        input_ids: torch.Tensor,
        cache: DynamicCache | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, DynamicCache]:
        """One model call. Returns logits [B, T, vocab] and the extended cache."""
        kwargs = {"input_ids": input_ids, "position_ids": position_ids, "use_cache": True}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if cache is not None:
            kwargs[self._cache_name] = cache
        out = self.model(**kwargs)
        return out.logits, getattr(out, self._cache_name)

    @torch.inference_mode()
    def prefill(self, request: Request) -> torch.Tensor:
        """Run the whole prompt once. Store request.kv, return next-token logits [vocab]."""
        if not request.prompt_ids:
            raise ValueError(f"request {request.id}: empty prompt")
        logits, cache = self._forward(torch.tensor([request.prompt_ids], device=self.device))
        request.kv = [(k[0], v[0]) for k, v in _from_hf(cache)]
        return logits[0, -1]

    @torch.inference_mode()
    def decode_step_turns(self, requests: list[Request]) -> list[torch.Tensor]:
        """One model call per request. Returns next-token logits for each."""
        result = []
        for r in requests:
            if r.kv is None or not r.output_ids:
                raise ValueError(f"request {r.id}: decode before prefill")
            length = r.kv[0][0].shape[1]
            logits, cache = self._forward(
                input_ids=torch.tensor([[r.output_ids[-1]]], device=self.device),
                cache=_to_hf([(k.unsqueeze(0), v.unsqueeze(0)) for k, v in r.kv]),
                position_ids=torch.tensor([[length]], device=self.device),
            )
            r.kv = [(k[0], v[0]) for k, v in _from_hf(cache)]
            result.append(logits[0, -1])
        return result

    @torch.inference_mode()
    def decode_step_batched(self, requests: list[Request]) -> list[torch.Tensor]:
        """One model call for all requests, with left-padded caches.

        Requests have caches of different lengths L_i. With L = max(L_i), each cache is
        padded with zeros on the left to L, the mask hides the padding, and position_ids
        gives each request its own position L_i. Padding goes on the left because the new
        token's key and value are appended on the right. See ARCHITECTURE.md, "The engine".
        """
        if not requests:
            return []
        for r in requests:
            if r.kv is None or not r.output_ids:
                raise ValueError(f"request {r.id}: decode before prefill")

        lengths = [r.kv[0][0].shape[1] for r in requests]
        longest = max(lengths)
        batch = len(requests)

        # Every request's whole cache is copied into the stacked tensors on every step.
        # That cost is deliberate here; it is what a block-based KV pool avoids.
        layers = [
            (
                torch.stack([_pad_left(r.kv[i][0], longest) for r in requests]),
                torch.stack([_pad_left(r.kv[i][1], longest) for r in requests]),
            )
            for i in range(self.n_layer)
        ]
        attention_mask = torch.zeros(batch, longest + 1, dtype=torch.long, device=self.device)
        for row, length in enumerate(lengths):
            attention_mask[row, longest - length :] = 1

        logits, cache = self._forward(
            input_ids=torch.tensor([[r.output_ids[-1]] for r in requests], device=self.device),
            cache=_to_hf(layers),
            position_ids=torch.tensor([[length] for length in lengths], device=self.device),
            attention_mask=attention_mask,
        )

        # Slice each row back to its own L_i + 1 columns. clone() so a request does not
        # keep the whole batch's tensors alive through a view.
        out = _from_hf(cache)
        for row, (r, length) in enumerate(zip(requests, lengths, strict=True)):
            r.kv = [
                (k[row, :, -(length + 1) :].clone(), v[row, :, -(length + 1) :].clone())
                for k, v in out
            ]
        return [logits[row, -1] for row in range(batch)]

    def free(self, request: Request) -> None:
        """Drop the request's KV cache."""
        request.kv = None

    def generate(self, prompt_ids: list[int], max_tokens: int) -> list[int]:
        """Greedy generation for one request: prefill, then decode until EOS or max_tokens.

        The M1 reference loop. EOS, if produced, is included in the result, as
        model.generate does.
        """
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        r = Request(id="generate", prompt_ids=list(prompt_ids), max_tokens=max_tokens)
        if len(r.prompt_ids) + max_tokens > self.max_context:
            raise ValueError(
                f"prompt ({len(r.prompt_ids)}) + max_tokens ({max_tokens}) "
                f"exceeds context length {self.max_context}"
            )
        r.output_ids.append(sample(self.prefill(r), temperature=0, top_p=1.0))
        while len(r.output_ids) < max_tokens and r.output_ids[-1] != self.eos_id:
            logits = self.decode_step_turns([r])[0]
            r.output_ids.append(sample(logits, temperature=0, top_p=1.0))
        self.free(r)
        return r.output_ids

    def complete(self, prompt: str, max_tokens: int) -> str:
        """Text in, text out, greedy. EOS is dropped from the text."""
        output_ids = self.generate(self.tokenizer.encode(prompt), max_tokens)
        return self.tokenizer.decode(output_ids, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Greedy completion with the M1 engine.")
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=30)
    parser.add_argument("--model", default="distilgpt2")
    args = parser.parse_args()
    engine = Engine(args.model)
    print(args.prompt + engine.complete(args.prompt, args.max_tokens))


if __name__ == "__main__":
    main()
