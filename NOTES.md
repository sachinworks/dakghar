# Notes

What was learned in each session. One section per milestone, filled in as the work happens.

## M1. One request, start to finish

Done 2026-12-15. `sampling.py` and `engine.py` (prefill, `decode_step_turns`, `free`, a greedy `generate` and `complete` helper) were written with an AI coding assistant at the author's request, not by hand as the README plans, and reviewed afterwards.

**Proof.** `tests/test_engine.py` gives identical token IDs to `model.generate(do_sample=False)` on five prompts at 40 tokens, and on two prompts that stop at EOS: one after 7 tokens (EOS from a decode step) and one at the first token (EOS straight from prefill). 33 tests pass in about 25 s; `pytest -m "not slow"` runs the 17 that do not load the model.

```
$ uv run python -m dakghar.engine "The post office opens at" --max-tokens 20
The post office opens at 9:30 a.m. on Monday, Sept. 11.
```

**The development machine is an Intel Mac (i7-4770HQ, macOS 12).** PyTorch publishes macOS wheels only for Apple silicon now; the last Intel-Mac build is 2.2.2, for Python ≤ 3.12. Transformers 5.x needs torch ≥ 2.6. So `pyproject.toml` uses platform markers: Intel Macs get torch 2.2.2, transformers 4.57.6 and numpy < 2; every other platform keeps torch 2.15 and transformers 5.24. Python is pinned to 3.12. Both paths are tested: natively on the Intel Mac (4.57), and in the CPU-only Docker image on Linux (torch 2.15.0+cpu, transformers 5.24.1), which is also what CI runs.

**Transformers 5.x renamed the cache.** The model takes `cache=` and returns `out.cache`; `past_key_values` still works in 5.24 but warns and is removed in 5.40. 4.57 only knows `past_key_values`. `Engine` reads the model's `forward` signature once and `_forward` uses whichever name it has, so this is the only place the two versions differ. The cache object itself (`DynamicCache`, `.layers[i].keys/.values`, `update`) is the same in both.

**An unexplained crash.** The very first Docker test run ended in a native crash; its header was lost. Five later runs, including one from an empty model cache, all passed. Worth watching in CI.

**What the cache really looks like** (transformers 4.57.6, distilgpt2):

- `out.past_key_values` is a `DynamicCache` with `.layers`, one `DynamicLayer` per model layer (6).
- Each layer has `.keys` and `.values` of shape `[batch, heads, length, head_dim]` = `[1, 12, P, 64]`.
- A cache can be rebuilt from our own tensors with `DynamicCache()` then `cache.update(key, value, layer_idx)` per layer. This is the same surface as 5.x. `from_legacy_cache` / `to_legacy_cache` still exist in 4.57 but are avoided, because 5.x dropped the tuple format.
- The model extends the cache object passed in and returns that same object. It builds new tensors by concatenation, so our per-request tensors are not modified in place.
- One decode step on a rebuilt cache matches a full forward pass over prompt plus token to within 4.6e-5 (float32, CPU).
- Constants: 6 layers, 12 heads, head_dim 64, context 1,024, EOS 50,256.

**Small things learned.**

- `position_ids` is passed explicitly even in turn-based decode. Inferring it from the cache works for one request, but M3's padded batch needs it, so the code is the same shape in both places.
- `model.generate` includes EOS in its output, so `generate` here does too. The text helper drops it with `skip_special_tokens=True`.
- Greedy distilgpt2 often emits EOS immediately after a closing sentence such as "Follow us on Twitter." That is the prefill-only finish path the scheduler will need to handle in M2.
- Top-p keeps a token when the mass of strictly more likely tokens is below `top_p`, so the top token always survives and the boundary is exclusive.

## M2. Many requests, taking turns

Done 2026-12-22. `scheduler.py` (`submit`, `step`, and the drain/admit/decode/clean-up parts) was written with an AI coding assistant at the author's request, not by hand as the README plans, as in M1.

**Proof.** `python -m dakghar.scheduler` submits a long request, runs four steps, then submits a short one. The short one is admitted between steps, takes turns with the long one, and finishes first:

```
step   3  long      257  ' a'
step   4  short     257  ' a'
step   4  long       13  '.'
step   5  long       76  'm'
step   5  short    2415  ' woman'
...
step   8  short      13  '.'
step   8  short  finished (length)
step   9  long       11  ','
...
step  14  long    50256  '<|endoftext|>'
step  14  long   finished (stop)
```

`tests/test_scheduler.py` has 14 tests on a fake engine whose logits follow a script per request (join mid-flight, leave mid-flight, EOS from prefill and from decode, `max_tokens` 1, submits from 50 threads, seeded output independent of neighbours) and one slow test: two interleaved requests on distilgpt2 give the same tokens as `Engine.generate` run alone. 49 tests pass.

**Decisions made while writing it.**

- A request admitted in a step is not decoded in that step. Prefill already gave it a token, so `step()` snapshots `running` before admitting and decodes only that snapshot. Each request gets at most one token per step.
- Admission runs before decode, so a joining request's first token comes out ahead of the others' tokens in the same step (step 4 above).
- The inbox is a `queue.SimpleQueue`. It is the only thing two threads touch; `waiting` and `running` belong to the engine thread.
- A finished request stays in `running` until the clean-up at the end of the step, so `free` and `on_finish` happen in one place, once.
- `batched` now defaults to `False`. `True` would call `decode_step_batched`, which raises until M3.
- `abort()` and `stats()` still raise `NotImplementedError`; they come with the KV budget in M4.

## M3. True batching

Done 2026-12-22. `Engine.decode_step_batched` and `bench/decode_timing.py` were written with an AI coding assistant at the author's request, as in M1 and M2.

**Proof, part 1: same tokens.** At temperature 0, a staggered workload of four requests (two at step 0, one joining at step 3, one at step 5) gives identical tokens with `batched=False` and `batched=True`, and every request matches `Engine.generate` run alone (`tests/test_scheduler.py`). `python -m dakghar.scheduler` and `python -m dakghar.scheduler --batched` print identical logs. 57 tests pass.

**Proof, part 2: throughput.** `python bench/decode_timing.py`, decode steps timed directly (no scheduler, no HTTP), median of 20 steps after one warm-up:

```
i386, Darwin 21.6.0, torch 2.2.2 (4 threads), transformers 4.57.6, python 3.12.1
```

| Running | Turns ms/step | Batched ms/step | Turns tok/s | Batched tok/s | Speed-up |
|---|---|---|---|---|---|
| 1 | 30.1 | 31.2 | 33 | 32 | 0.96x |
| 2 | 70.4 | 46.8 | 28 | 43 | 1.50x |
| 4 | 138.1 | 60.6 | 29 | 66 | 2.28x |
| 8 | 251.5 | 79.4 | 32 | 101 | 3.17x |
| 16 | 558.6 | 96.7 | 29 | 166 | 5.78x |

Turns stays flat at about 30 tokens/s whatever the load: it is one request's speed, run N times. Batched rises with load while each step slows only a little (31 ms at 1, 97 ms at 16), which is the README's "throughput rises with users while each user slows a little", measured. At one request batching costs 4% for the padding and stacking. The risk table expected little gain on CPU with a model this small; that did not happen, because one decode step for one token is mostly fixed overhead (Python, kernel launches, weight reads), and a batch shares it.

**How close are the logits?** Up to 1.8e-4 apart (absolute) over 5 steps on three prompts, on logits around -100, so about 2e-6 relative. KV entries differ by up to 2e-5. That is slightly over the plan's "about 1e-4", so the tests use 1e-3 absolute for logits and 1e-4 for the cache, and also assert the greedy token is the same. No near-tie flipped a token in any test or proof run.

**Decisions made while writing it.**

- `_forward` gained an `attention_mask` argument; it is passed only by the batched step. Prefill and turns are unchanged.
- After the call, each request's slice of the batched cache is `clone()`d. Without it the slice is a view and keeps the whole `[B, heads, L, head_dim]` tensor alive until every request in the batch has moved on. A test checks the storage holds only the request's own cache.
- The whole stacked cache is rebuilt every step, as the architecture planned. M3b (keep the stack between steps) is not done.
- `Scheduler(batched=...)` still defaults to `False`; the server's `--batching` flag will choose in M4.

## M4. A real server

Review notes for drafted code (`request.py`, `runner.py`, `server.py`): what was kept, what was rejected, and why.

## M5. Measure and compare
