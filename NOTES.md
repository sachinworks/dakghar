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

Done 2026-12-22. The KV budget, `abort()` and `stats()` in `scheduler.py`, plus `runner.py` and `server.py`, were written with an AI coding assistant at the author's request. The scheduler part was meant to be by hand. The line-by-line review the README asks for is still the author's to do; the notes below are what came up while writing and testing it.

**Proof.** With `python -m dakghar.server --kv-budget-tokens 512`, the README's `curl` returns `" 9:30 a.m. on Monday, Sept. 11."`, the same text as M1's CLI. Twelve concurrent requests of 5 + 120 tokens, sampled from `/metrics` every half second:

```
t= 1.5s  running=4  waiting=8  kv=0.97   (four fit: 4 x ~125 = ~496 of 512)
t= 9.5s  running=4  waiting=4  kv=0.97
t=12.5s  running=4  waiting=1  kv=0.97
t=18.5s  running=3  waiting=0  kv=0.73
t=19.5s  running=2  waiting=0  kv=0.48
after    running=0  waiting=0  kv=0
```

Mean time to first token over that run was 7.1 s (14 requests, including two earlier single ones): most of it is time spent waiting for budget. M5 measures it properly. A streaming client that hangs up after 1.5 s of a 400-token request is aborted: within a second running is back to 0, usage to 0, and only one more token was generated after the hang-up.

`tests/test_server.py` has 23 tests on a fake engine and a byte-level fake tokenizer; `test_scheduler.py` has 8 more for the budget and abort. 88 tests pass.

**The scheduler.**

- The budget is checked only at admission, against the worst case. A request's reservation comes back at clean-up, at the end of the step it finishes in, so a waiting request is admitted at the next step, not the same one. (A test first assumed the same step.)
- A request bigger than the whole budget is refused in `submit()` with `ValueError`, not just by the server. Otherwise any other caller could block the queue for ever.
- Aborts go through their own thread-safe queue and are applied after the inbox is drained, so an abort sent straight after a submit still finds the request. A waiting request that is aborted never prefills and holds no budget; it is finished in clean-up like the rest, so `on_finish` is called in one place.
- Unknown and already finished IDs are ignored, since a client can disconnect after its request finished.

**The runner.**

- One thread calls `step()`. When `step()` says there is nothing to do, it waits on an `Event` (50 ms timeout) that `submit()` and `abort()` set. Clearing the event after the wait cannot lose a request, because `step()` drains the inbox right after.
- Callbacks become `loop.call_soon_threadsafe(queue.put_nowait, ...)` items. `asyncio.Queue` is not thread-safe, so the put must run on the loop.
- The metrics live in their own `CollectorRegistry` per runner, so tests can make many. `prometheus_client` accepts the colon in `dakghar:...` names; counters get `_total` added on export.
- Time to first token, prompt tokens and generated tokens are counted in the token callback, on the engine thread. Gauges are set from `stats()` after every step, idle steps included, so they fall back to 0.
- If `step()` raises, the thread records the error, finishes every live request with reason `"error"` so no handler waits for ever, and stops. `/health` then returns 503 and new requests get 503. Rejected: keeping the loop going after an error, since a broken engine would fail every step in a tight loop.

**The server.**

- Validation errors are answered with 400 and an OpenAI-style `{"error": ...}` body, not FastAPI's default 422, as OpenAI and vLLM do. An unknown `model` is 404.
- `completion_tokens` counts EOS when the model produces it, as vLLM does, so it can be one more than the visible text suggests.
- Streaming detokenises the whole output each time and holds back while the text ends in U+FFFD. The byte-level fake tokenizer makes this testable: "✉" is three tokens, and the stream sends it once, whole. At the end, `flush()` sends whatever is left even if it is an incomplete character.
- Disconnects: for a stream, Starlette cancels the generator and its `finally` aborts. A non-streaming handler is not cancelled when the client goes, so it waits on its queue with a 0.5 s timeout and checks `is_disconnected()` between waits; a gone client gets 499 (never seen by anyone) and an abort.
- `--batching` defaults to `batched`, since M3 showed it is never meaningfully slower.
- One test bug worth remembering: the fake engine's logits were 10 for the scripted token and 0 elsewhere, which at the API's default temperature of 1 leaves about a 1% chance per token of something else. Tests failed one run in three. The fake now uses -1e9 for every other token.

## M5. Measure and compare
