# dakghar

A tiny continuous-batching LLM inference server, written from scratch to learn how vLLM works.

*Dakghar* is Hindi for "post office". Requests arrive like letters, wait their turn, get answered one token at a time, and go back out. The whole project fits in a few hundred lines of Python, so every part can be read in one sitting.

> **Status: planned.** This README describes what will be built. Nothing below has been measured yet. Each milestone is ticked off, and the benchmark table filled in, only when the code exists and has been run.

> **This is a learning project and is not meant for production.** For real serving, use [vLLM](https://github.com/vllm-project/vllm).

---

## Why this exists

Using an inference server and understanding one are different things. vLLM is a large codebase, and reading it cold is hard. Building a very small version of the same idea first makes the real one readable, because you already know what problem each part solves.

By the end, this project should let its author answer these from experience:

- What does a serving engine do between receiving a request and sending the first token?
- How do requests that arrive at different times share one model?
- Why does the KV cache decide how many users fit?
- Why does throughput rise with users while each user slows a little?
- What does vLLM do that a simple version cannot?

## What it is, in one picture

```mermaid
flowchart LR
    C[Client] -->|HTTP JSON| A[API server]
    A -->|tokenize| Q[Waiting queue]
    Q -->|admit if KV budget allows| S[Scheduler]
    S -->|one step for all running requests| E[Engine: model + KV caches]
    E -->|one new token per request| S
    S -->|token| A
    A -->|stream| C
    S -.->|counts| M["/metrics"]
```

| Part | Post office version | What it does |
|---|---|---|
| API server | The counter | Accepts requests in the OpenAI format and streams answers back |
| Waiting queue | The line at the door | Holds requests that have not started |
| Scheduler | The office manager | Each step: admit who fits, run one step, send tokens, clear finished requests |
| Engine | The pen pal | Runs the model: prefill for new requests, one decode step for running ones |
| KV budget | Desk space for notes | A fixed number of tokens of KV cache. When it is full, new requests wait |
| Metrics | The dials by the door | Running, waiting, KV usage, time to first token, tokens per second |

## Goals

1. **Readable first.** Clear code over fast code. Every file should be explainable line by line.
2. **The real ideas, in small form.** Prefill and decode, KV cache reuse, continuous batching, admission control, streaming, metrics.
3. **Runs on a laptop.** The default model is `distilgpt2` on CPU. No GPU needed.
4. **Measured, not claimed.** Every statement about speed comes from a benchmark in this repo.
5. **Comparable with vLLM.** The same client script can time both, because both speak the same API.

## Non-goals

- Speed. It will be far slower than vLLM, and that gap is part of the lesson.
- Paged KV cache memory, custom GPU kernels, quantization, multi-GPU, or LoRA.
- Full OpenAI API coverage, authentication, or rate limiting.
- Chat templates beyond a minimal one.
- Being safe to expose to the internet.

---

## How a request flows

1. **Arrive.** The client sends `POST /v1/completions` with a prompt, `max_tokens` and sampling settings.
2. **Tokenize.** The prompt becomes token IDs. The request gets an ID and an output queue.
3. **Wait.** The request joins the waiting queue.
4. **Admit.** The scheduler admits it when `prompt_tokens + max_tokens` fits in the free KV budget.
5. **Prefill.** The engine runs the whole prompt through the model once and keeps the KV cache.
6. **Decode.** On every step the engine produces one more token for each running request, reusing its KV cache.
7. **Sample.** Logits become one token: temperature, then top-p, then a weighted pick.
8. **Stream.** The token is turned back into text and pushed to the client as a server-sent event.
9. **Finish.** At `max_tokens` or the end-of-sequence token, the request's KV cache is freed and its budget returns to the pool.

## The scheduler loop

This is the heart of the project, and it is the part written by hand.

```python
while True:
    # 1. Admit: move waiting requests to running while the KV budget allows
    while waiting and fits(waiting[0]):
        request = waiting.popleft()
        reserve_budget(request)
        prefill(request)            # reads the prompt, builds its KV cache
        running.append(request)

    if not running:
        wait_for_a_request()
        continue

    # 2. Step: one new token for every running request
    tokens = decode_step(running)   # v2: interleaved. v3: one batched model call

    # 3. Deliver and clean up
    for request, token in zip(running, tokens):
        request.emit(token)
        if request.is_done():
            free_budget(request)    # its KV cache goes back to the pool
    running = [r for r in running if not r.is_done()]
```

New requests join between steps, and finished ones leave between steps. Nobody waits for a whole batch to end. That is continuous batching.

## The KV budget

Real engines reserve a pool of GPU memory for the KV cache and hand it out in blocks. This project models the same idea with one number.

- At start-up, set `--kv-budget-tokens` (default 4,096).
- A request reserves `prompt_tokens + max_tokens` when admitted.
- If the reservation does not fit, the request stays in the waiting queue.
- When a request finishes, its reservation is returned.

It is simpler than vLLM's block allocator, and deliberately so. It is enough to reproduce the behaviour that matters: when the pool is full, requests queue and time to first token rises.

Notes per token for the default model, for reference:

```
layers x heads x numbers per head x 2 (key and value) x bytes per number
6 x 12 x 64 x 2 x 4 = 36,864 bytes per token   (distilgpt2, 32-bit)
```

---

## Milestones

Each milestone is one working session and ends with something that runs.

- [x] **M1. One request, start to finish.** Load the model, run a generation loop with the KV cache, return text. Check the output matches `model.generate` with greedy decoding.
- [x] **M2. Many requests, taking turns.** Add the waiting queue and the scheduler loop. Each step gives one token to each running request, one model call per request. Requests can join and leave mid-flight.
- [x] **M3. True batching.** One model call per step for all running requests. Handle requests of different lengths with padding and attention masks. Compare throughput with M2.
- [x] **M4. A real server.** HTTP API, streaming, the KV budget with admission control, and a metrics page.
- [ ] **M5. Measure and compare.** Run the benchmark at 1, 2, 4, 8 and 16 concurrent requests. Run the same script against real vLLM. Then read the matching parts of vLLM's source and write up the differences.

### What "done" means for each

| Milestone | Proof |
|---|---|
| M1 | A test showing identical tokens to the reference implementation |
| M2 | A log showing a late request starting before an early long one has finished |
| M3 | Identical outputs to M2 at temperature 0, and a throughput number for each |
| M4 | `curl` examples in this README that work, and `/metrics` showing running and waiting counts change under load |
| M5 | The benchmark table below filled in, and `NOTES.md` with the comparison |

## API

A small subset of the OpenAI API, so existing clients and benchmark scripts work unchanged.

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/completions` | Text in, text out. Supports `stream` |
| GET | `/v1/models` | The one model being served |
| GET | `/metrics` | Counters in Prometheus text format |
| GET | `/health` | Returns 200 when the model is loaded |

Supported request fields: `model`, `prompt`, `max_tokens`, `temperature`, `top_p`, `stream`, `stream_options.include_usage`, `seed`. Defaults follow OpenAI: `max_tokens` 16, `temperature` 1.

Usage:

```bash
python -m dakghar.server --model distilgpt2 --kv-budget-tokens 4096 --port 8000

curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "distilgpt2", "prompt": "The post office opens at", "max_tokens": 30, "temperature": 0}'
```

```json
{"id": "cmpl-...", "object": "text_completion", "model": "distilgpt2",
 "choices": [{"index": 0, "text": " 9:30 a.m. on Monday, Sept. 11.", "logprobs": null, "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 5, "completion_tokens": 15, "total_tokens": 20}}
```

Add `"stream": true` for server-sent events, one per piece of new text, ending in `data: [DONE]`. Other flags: `--batching turns|batched` (default `batched`), `--torch-threads`, `--host`.

Under load, `/metrics` shows the queue form when the KV budget is full. Twelve requests of 5 + 120 tokens against `--kv-budget-tokens 512`, which fits four at a time:

```
t= 1.5s  running=4  waiting=8  kv=0.97
t= 9.5s  running=4  waiting=4  kv=0.97
t=12.5s  running=4  waiting=1  kv=0.97
t=18.5s  running=3  waiting=0  kv=0.73
after    running=0  waiting=0  kv=0
```

## Metrics

Named to mirror vLLM's, so the same dashboards make sense for both.

| Metric | Type | Meaning |
|---|---|---|
| `dakghar:num_requests_running` | Gauge | Requests being generated now |
| `dakghar:num_requests_waiting` | Gauge | Requests in the queue |
| `dakghar:kv_cache_usage_perc` | Gauge | Share of the KV budget reserved, 0 to 1 |
| `dakghar:time_to_first_token_seconds` | Histogram | From arrival to the first token |
| `dakghar:generation_tokens_total` | Counter | Tokens produced since start |
| `dakghar:prompt_tokens_total` | Counter | Prompt tokens processed since start |

## Benchmark plan

`bench/measure.py` times any OpenAI-compatible server. For each run it records time to first token, tokens per second per request, and total tokens per second.

| Concurrent requests | Total tokens/s (M2, turns) | Total tokens/s (M3, batched) | Time to first token |
|---|---|---|---|
| 1 | not yet measured | not yet measured | not yet measured |
| 2 | not yet measured | not yet measured | not yet measured |
| 4 | not yet measured | not yet measured | not yet measured |
| 8 | not yet measured | not yet measured | not yet measured |
| 16 | not yet measured | not yet measured | not yet measured |

Questions the numbers should answer:

1. Does M3 beat M2, and by how much, as concurrency rises?
2. At what concurrency does the KV budget fill and the queue start growing?
3. What happens to time to first token at that point?

---

## What vLLM does that this does not

| Topic | dakghar | vLLM |
|---|---|---|
| KV cache memory | One token budget, one cache object per request | A pre-reserved GPU pool cut into fixed blocks, handed out on demand |
| Prefix caching | None | Reuses KV blocks when prompts share the same opening |
| Batching | Padded batches in plain PyTorch | Optimised batched execution with custom kernels |
| Scheduling | First come, first served | Priorities, preemption and batched-token limits |
| Models | Small GPT-2 style models | Most open model families, multimodal included |
| Hardware | CPU by default | One or many GPUs |
| Quantization | None | Several formats |

The M5 write-up goes through these one at a time, with pointers into vLLM's source.

## Project layout

```
dakghar/
  README.md
  NOTES.md             what was learned in each session
  pyproject.toml
  dakghar/
    engine.py          model loading, prefill, decode step, KV caches
    scheduler.py       waiting queue, admission, the step loop
    sampling.py        temperature, top-p, weighted pick
    request.py         the Request record and its states
    runner.py          the engine thread, the bridge to asyncio, metrics
    server.py          HTTP API, streaming, metrics
  bench/
    decode_timing.py   one decode step, turns vs batched, no HTTP (M3)
    measure.py         timing client for any OpenAI-compatible server
  tests/
    test_engine.py     matches the reference implementation
    test_scheduler.py  join and leave mid-flight, budget respected
    test_server.py     the API, streaming, metrics and disconnects on a fake engine
    test_sampling.py   softmax and top-p on known numbers
```

## Built with

- Python 3.11 or 3.12 (PyTorch has no Intel-Mac builds for newer Pythons)
- PyTorch and HuggingFace Transformers, for the model itself
- FastAPI and Uvicorn, for the HTTP layer

## Development

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv with all dependencies
uv run pytest                # all tests (downloads distilgpt2 on first run)
uv run pytest -m "not slow"  # skip the tests that load the model
uv run ruff check . && uv run ruff format --check .
```

PyTorch no longer publishes builds for Intel Macs, so on those machines `uv sync` installs an older stack (PyTorch 2.2.2, Transformers 4.57). To test against the current stack, use the CPU-only Docker image:

```bash
docker build -t dakghar .
docker run --rm -v dakghar-hf:/root/.cache/huggingface dakghar
```

CI runs the linters and the full test suite in that image on every pull request.

## How the code is written

The engine, scheduler and sampling code are written by hand, because writing them is the point. The HTTP server, metrics page and benchmark client are drafted with an AI coding assistant and then reviewed line by line. Review notes, including what was rejected and why, go in `NOTES.md`.

## Background reading

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023). The vLLM paper.
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (2022). Where continuous batching was introduced.
- The [vLLM documentation](https://docs.vllm.ai) and source.

## Licence

MIT.
