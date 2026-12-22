# Architecture and build plan

The README says what dakghar is. This file says how it is put together and in what order to build it. Where the README left a choice open, the choice made here is listed under [Decisions](#decisions) with its reason.

## The shape

Two threads, with one narrow crossing between them.

```mermaid
flowchart LR
    subgraph T1["Thread 1: asyncio event loop"]
        H["server.py<br/>HTTP, SSE, validation, tokenizer"]
        O["per-request asyncio.Queue"]
    end
    subgraph T2["Thread 2: engine loop"]
        R["runner.py<br/>loop + bridge + metrics"]
        S["scheduler.py<br/>inbox, waiting, running, KV budget"]
        E["engine.py<br/>model, prefill, decode step"]
        P["sampling.py"]
    end
    H -->|"submit(request) / abort(id)"| S
    R -->|"step()"| S
    S -->|"prefill, decode_step"| E
    S -->|"logits -> token"| P
    S -->|"on_token / on_finish callbacks"| R
    R -->|"call_soon_threadsafe"| O
    O --> H
```

The model call blocks for milliseconds at a time, so it cannot live on the event loop: nothing could be accepted or streamed while a step runs. The scheduler therefore runs on its own thread. PyTorch releases the GIL inside its operations, so the event loop stays responsive.

vLLM makes the same split, one level heavier: its API server and its engine core are separate processes talking over a socket. This is the first thing to look for in M5.

## Modules

| File | Owns | Knows nothing about | Written |
|---|---|---|---|
| `request.py` | The `Request` record and its states | Everything else | Drafted |
| `sampling.py` | Logits to one token ID | Requests, the model | By hand |
| `engine.py` | Model, tokenizer, per-request KV caches, prefill, the two decode steps | Queues, budgets, HTTP | By hand |
| `scheduler.py` | Inbox, waiting queue, running list, KV budget, `step()` | Threads, asyncio, HTTP, Prometheus | By hand |
| `runner.py` | The thread that calls `step()`, the bridge to asyncio, metric updates | Model internals | Drafted |
| `server.py` | FastAPI routes, validation, SSE, incremental detokenising, `/metrics` | Model internals | Drafted |

`request.py` and `runner.py` are additions to the README layout. `runner.py` exists so that `scheduler.py` stays a plain synchronous class: all threading lives in one drafted file, and the hand-written loop can be tested by calling `step()` directly.

## Interfaces

Stubs for these are in the package. Bodies are left to write.

```python
# sampling.py
sample(logits: Tensor[vocab], temperature, top_p, generator) -> int

# engine.py
Engine(model_name, device="cpu")
engine.prefill(request) -> Tensor[vocab]            # builds request.kv, returns next-token logits
engine.decode_step_turns(requests) -> list[Tensor]  # M2: one model call per request
engine.decode_step_batched(requests) -> list[Tensor]# M3: one model call for all
engine.free(request)                                # drops request.kv

# scheduler.py
Scheduler(engine, kv_budget_tokens, batched: bool)
scheduler.submit(request)     # any thread
scheduler.abort(request_id)   # any thread
scheduler.step() -> bool      # engine thread only. False means nothing to do
scheduler.stats() -> Stats    # running, waiting, reserved tokens, budget
```

The engine returns logits and the scheduler samples. This keeps sampling out of the model code and lets each request carry its own seeded `torch.Generator`, so a request's output does not depend on who else is in the batch.

## Request lifecycle

```mermaid
stateDiagram-v2
    [*] --> WAITING: submit
    WAITING --> RUNNING: fits in KV budget, prefill, first token
    WAITING --> FINISHED: abort
    RUNNING --> RUNNING: decode step, one token
    RUNNING --> FINISHED: stop (EOS) / length (max_tokens) / abort
    FINISHED --> [*]: KV freed, budget returned
```

One `step()` does four things in order:

1. **Drain.** Move new requests from the thread-safe inbox to the waiting deque. Apply pending aborts.
2. **Admit.** While the head of the waiting deque fits, reserve `prompt_tokens + max_tokens`, prefill, sample and emit the first token.
3. **Decode.** One call to `decode_step_turns` or `decode_step_batched` for requests admitted before this step. Sample and emit one token each.
4. **Clean up.** For each finished request: free its KV cache, return its reservation, call `on_finish`.

Only step 1 touches anything shared between threads. Everything after it is single-threaded.

## The engine

**Own KV type.** A request's cache is a list with one `(key, value)` pair per layer, each of shape `[heads, length, head_dim]`, with no batch dimension. Conversion to and from whatever HuggingFace expects happens in one place. Transformers 5.x is used everywhere except Intel Macs, which are held at 4.57 because PyTorch stopped building for them at 2.2.2 and 5.x needs 2.6 (see `pyproject.toml`). Both versions pass caches as a `DynamicCache` whose `layers[i].keys` / `.values` are `[batch, heads, length, head_dim]`, built from tensors with `cache.update(key, value, layer_idx)`. The conversion functions use only that shared surface. Details are in `NOTES.md`, M1.

**Prefill.** One model call per admitted request, batch size 1, over the whole prompt. Keep the cache, return the logits at the last position.

**Decode, M2 (turns).** For each request: feed its last token with its cache, get logits and a cache one token longer.

**Decode, M3 (batched).** Requests have caches of different lengths `L_i`. With `L = max(L_i)`:

| Input | Shape | Contents |
|---|---|---|
| `past_key_values` | `[B, heads, L, head_dim]` per layer | Each cache padded with zeros **on the left** |
| `input_ids` | `[B, 1]` | Each request's last token |
| `attention_mask` | `[B, L + 1]` | 0 over the padding, 1 elsewhere |
| `position_ids` | `[B, 1]` | `L_i` for each request |

Padding goes on the left because the new token's key and value are appended on the right. `position_ids` must be passed explicitly: GPT-2 uses learned absolute positions, and without them a padded request would be given position `L`, not `L_i`. Afterwards, row `i` of the returned cache is sliced back to its last `L_i + 1` columns.

This copies every request's whole cache on every step. That cost is deliberate in the first version. It is the problem that a block-based KV pool solves, and feeling it makes the PagedAttention paper concrete. An optional M3b keeps the stacked tensors between steps and rebuilds them only when someone joins or leaves.

## Admission and the KV budget

- First come, first served. If the head of the queue does not fit, nothing behind it is admitted, even if it would fit. That is the README's loop, and it keeps ordering simple.
- The reservation is the worst case, `prompt_tokens + max_tokens`, held until the request finishes. `kv_cache_usage_perc` reports reserved over budget, so it overstates real use. vLLM allocates blocks as tokens are produced and preempts when it runs out.
- The server rejects with HTTP 400, before queuing, any request where `prompt_tokens + max_tokens` exceeds the KV budget (it would block the queue for ever) or the model's context length (1,024 for distilgpt2).

## The server side

**Bridge.** `on_token` is called on the engine thread. The runner turns it into `loop.call_soon_threadsafe(queue.put_nowait, token)` on that request's `asyncio.Queue`. The route handler reads the queue and writes SSE events.

**Detokenising.** GPT-2 tokens are byte-level, so one token can be half a character. The handler keeps all output IDs, decodes the full list each time, and sends only the new text. If the decoded text ends in the replacement character, it holds back until the next token.

**Disconnects.** When the client goes away, the handler calls `scheduler.abort(id)`. The request is dropped at the start of the next step and its budget returned.

**Metrics.** `prometheus_client` gauges, counters and one histogram, named as in the README. The runner updates them from `scheduler.stats()` after each step, so the scheduler never imports Prometheus.

**Flags.** `--model`, `--kv-budget-tokens`, `--host`, `--port`, `--batching turns|batched` (default `batched`), `--torch-threads`. The batching flag is what lets one benchmark script fill both throughput columns.

## Decisions

| Decision | Reason |
|---|---|
| Engine loop on a thread, not `run_in_executor` per step | One long-lived owner of all scheduler state. No locks beyond the inbox |
| `scheduler.step()` is synchronous and does one iteration | Tests drive it step by step and assert on exact state |
| Callbacks on the request, not queues | The scheduler does not need to know asyncio exists |
| Prefill is not batched | Batching prompts of different lengths adds a second padding scheme for little extra learning. Its cost, running requests stall while a long prompt prefills, is worth measuring |
| Sampling works on one row of logits | Readable, testable on hand-computed numbers. A Python loop over the batch is cheap next to the model call |
| `stream_options.include_usage` is supported | The benchmark needs exact token counts. Held-back characters mean SSE events do not map one-to-one to tokens. vLLM supports the same field |
| Budget counted in tokens, not bytes | As in the README. Bytes are tokens x 36,864 for distilgpt2 |

## Build plan

Each milestone ends with its proof from the README. Tests are written before or alongside the code they check.

### M1. One request, start to finish
1. `uv sync`, load distilgpt2, run one forward pass. Print the cache and note its real structure in `NOTES.md`.
2. `sampling.py`: softmax with temperature, top-p cut, weighted pick. `temperature == 0` means argmax. Test on small hand-computed vectors.
3. `engine.py`: `prefill`, then `decode_step_turns` for a list of one. Add a small `generate(prompt, max_tokens)` helper that loops them.
4. **Proof:** `test_engine.py` compares token IDs with `model.generate(do_sample=False)` over several prompts.

### M2. Many requests, taking turns
1. `scheduler.py`: inbox, waiting deque, running list, `step()` using `decode_step_turns`. No budget yet (treat it as infinite).
2. Tests with a fake engine that returns fixed logits: join mid-flight, leave mid-flight, EOS and `max_tokens` both finish a request.
3. **Proof:** a script that submits a long request, steps a few times, submits a short one, and logs each emitted token with its request ID.

### M3. True batching
1. `decode_step_batched` as in the table above.
2. Test: two requests of different lengths give the same logits (to about 1e-4) from both decode steps.
3. Time both decode steps directly, without HTTP, at 1, 2, 4, 8 and 16 running requests.
4. **Proof:** same tokens as M2 at temperature 0, and a throughput number for each.

### M4. A real server
1. KV budget in the scheduler: reserve on admit, return on finish. Tests: never exceeded, head-of-line waits, abort returns budget.
2. `runner.py`, then `server.py`: non-streaming first, then SSE, then `/metrics`, `/health`, `/v1/models`.
3. Tests with FastAPI's test client and a fake engine.
4. **Proof:** the README's `curl` works, and `/metrics` shows running and waiting move under load.

### M5. Measure and compare
1. `bench/measure.py`: `httpx` streaming client, N requests in flight at all times, fixed prompt set, fixed `max_tokens`, temperature 0. Records time to first token, tokens per second per request and in total, plus machine, thread count and library versions.
2. Run against dakghar with `--batching turns` and `--batching batched` at 1, 2, 4, 8 and 16.
3. Run the same script against vLLM, then fill the README table.
4. **Proof:** the table, and `NOTES.md` going through the README's comparison table with pointers into vLLM's source.

## Risks to settle early

| Risk | When | What to do |
|---|---|---|
| The HuggingFace cache API differs from what the M3 design assumes | M1, step 1 | Inspect it before writing any engine code. Only the conversion functions should depend on it |
| Batched and unbatched logits differ in the last decimal places, and a near-tie flips a greedy token | M3 | Compare logits with a tolerance as well as tokens. If a token differs, check whether the top two logits were within the tolerance, and record it |
| Batching shows little gain on CPU with a model this small | M3 | Not a failure. Report the number, and vary `--torch-threads` to see why |
| vLLM needs a Linux GPU machine, and the development laptop is an Intel Mac | M5 | Decide where vLLM will run. Run dakghar on that same machine too, or the two columns cannot be compared |
| Greedy distilgpt2 stops early on some prompts, so runs produce uneven token counts | M5 | Choose benchmark prompts that run to `max_tokens`, and always compute rates from reported usage |
