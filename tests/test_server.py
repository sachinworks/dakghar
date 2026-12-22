"""M4: the runner and the HTTP server, on a fake engine.

The fake tokenizer is byte-level, like GPT-2's: one token per UTF-8 byte. So a character
such as "✉" (3 bytes) really does arrive over three tokens, and the streaming
detokeniser has to hold back the incomplete ones.
"""

import asyncio
import json
import time

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from dakghar.request import Request
from dakghar.runner import Runner
from dakghar.scheduler import Scheduler
from dakghar.server import Detokenizer, _complete, _stream, create_app

EOS = 256
TEXT = "Post for you ✉ from Köln."  # 28 bytes: ✉ is 3 bytes, ö is 2
TEXT_IDS = list(TEXT.encode())


class ByteTokenizer:
    eos_token_id = EOS

    def encode(self, text: str) -> list[int]:
        return list(text.encode())

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class FakeEngine:
    """Every request gets TEXT, byte by byte, then EOS. Optional delay per model call."""

    eos_id = EOS
    max_context = 200

    def __init__(self, delay_s: float = 0.0, fail: bool = False):
        self.tokenizer = ByteTokenizer()
        self.delay_s = delay_s
        self.fail = fail

    def _logits(self, request: Request) -> torch.Tensor:
        n = len(request.output_ids)
        token = TEXT_IDS[n] if n < len(TEXT_IDS) else EOS
        # Certain even at the default temperature of 1: every other token is impossible.
        logits = torch.full((257,), -1e9)
        logits[token] = 0.0
        return logits

    def prefill(self, request: Request) -> torch.Tensor:
        if self.fail:
            raise RuntimeError("fake engine failure")
        time.sleep(self.delay_s)
        request.kv = "kv"
        return self._logits(request)

    def decode_step_turns(self, requests: list[Request]) -> list[torch.Tensor]:
        time.sleep(self.delay_s)
        return [self._logits(r) for r in requests]

    decode_step_batched = decode_step_turns

    def free(self, request: Request) -> None:
        request.kv = None


def make_runner(budget: int = 1000, **engine_kwargs) -> Runner:
    return Runner(Scheduler(FakeEngine(**engine_kwargs), kv_budget_tokens=budget))


@pytest.fixture
def client():
    runner = make_runner()
    with TestClient(create_app(runner, model_name="fake")) as c:
        c.runner = runner
        yield c


def sse_events(text: str) -> list:
    """The data payloads of an SSE body, JSON-decoded except for [DONE]."""
    events = []
    for block in text.strip().split("\n\n"):
        assert block.startswith("data: "), block
        data = block[len("data: ") :]
        events.append(data if data == "[DONE]" else json.loads(data))
    return events


def wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.005)


def metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    raise KeyError(name)


# Small endpoints.


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok"}
    data = client.get("/v1/models").json()["data"]
    assert [m["id"] for m in data] == ["fake"]
    assert data[0]["max_model_len"] == 200


# Completions, not streamed.


def test_completion_runs_to_eos(client):
    r = client.post("/v1/completions", json={"model": "fake", "prompt": "Hi", "max_tokens": 50})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"] == TEXT
    assert body["choices"][0]["finish_reason"] == "stop"
    # EOS counts as a generated token, as in vLLM.
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 29, "total_tokens": 31}


def test_completion_stops_at_max_tokens(client):
    r = client.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 4, "temperature": 0})
    choice = r.json()["choices"][0]
    assert choice["text"] == "Post"
    assert choice["finish_reason"] == "length"


# Streaming.


def stream(client, **body):
    r = client.post("/v1/completions", json={"prompt": "Hi", "stream": True, **body})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    return sse_events(r.text)


def test_stream_matches_non_streamed_text(client):
    events = stream(client, max_tokens=50)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert "".join(c["choices"][0]["text"] for c in chunks) == TEXT
    assert [c["choices"][0]["finish_reason"] for c in chunks][-1] == "stop"
    assert all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1])
    assert len({c["id"] for c in chunks}) == 1


def test_stream_never_sends_half_a_character(client):
    events = stream(client, max_tokens=50)
    deltas = [e["choices"][0]["text"] for e in events[:-1]]
    assert all("�" not in d for d in deltas)
    assert "✉" in deltas  # held back for two tokens, then sent whole
    assert "ö" in deltas


def test_stream_usage_only_when_asked(client):
    assert all("usage" not in e for e in stream(client, max_tokens=5)[:-1])
    events = stream(client, max_tokens=5, stream_options={"include_usage": True})
    usage_event = events[-2]
    assert usage_event["choices"] == []
    assert usage_event["usage"] == {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7}


def test_detokenizer_flushes_an_incomplete_character_at_the_end():
    detok = Detokenizer(ByteTokenizer())
    assert detok.add(ord("a")) == "a"
    first_byte_of_envelope = "✉".encode()[0]
    assert detok.add(first_byte_of_envelope) == ""
    assert detok.flush() == "�"


# Validation.


@pytest.mark.parametrize(
    "body, status, words",
    [
        ({"prompt": "x" * 150, "max_tokens": 60}, 400, "context length of 200"),
        ({"prompt": ""}, 400, "empty"),
        ({"prompt": "Hi", "max_tokens": 0}, 400, "max_tokens"),
        ({"prompt": "Hi", "temperature": -1}, 400, "temperature"),
        ({"prompt": "Hi", "top_p": 0}, 400, "top_p"),
        ({"max_tokens": 3}, 400, "prompt"),
        ({"prompt": "Hi", "model": "gpt-4"}, 404, "gpt-4"),
    ],
)
def test_bad_requests(client, body, status, words):
    r = client.post("/v1/completions", json=body)
    assert r.status_code == status
    assert words in r.json()["error"]["message"]


def test_request_bigger_than_kv_budget_is_400_before_queuing():
    runner = make_runner(budget=50)
    with TestClient(create_app(runner, model_name="fake")) as c:
        r = c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 49})
        assert r.status_code == 400
        assert "KV budget of 50" in r.json()["error"]["message"]
        assert c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 48}).status_code == 200


# Metrics.


def test_metrics_count_tokens_and_ttft(client):
    client.post("/v1/completions", json={"prompt": "Hello", "max_tokens": 7})
    client.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 3})
    text = client.get("/metrics").text
    assert metric(text, "dakghar:generation_tokens_total") == 10
    assert metric(text, "dakghar:prompt_tokens_total") == 7
    assert metric(text, "dakghar:time_to_first_token_seconds_count") == 2
    wait_until(lambda: client.runner.scheduler.stats().running == 0)
    text = client.get("/metrics").text
    assert metric(text, "dakghar:num_requests_running") == 0
    assert metric(text, "dakghar:kv_cache_usage_perc") == 0


def test_metrics_show_running_and_waiting_under_load():
    """The M4 proof on the fake engine: with room for two, five requests queue."""

    async def scenario():
        # Each request reserves 2 + 20 = 22; a budget of 50 fits two at a time.
        runner = make_runner(budget=50, delay_s=0.01)
        app = create_app(runner, model_name="fake")
        runner.start()
        seen = []
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:

                async def one():
                    r = await c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 20})
                    assert r.status_code == 200

                async def watch(done: asyncio.Event):
                    while not done.is_set():
                        text = (await c.get("/metrics")).text
                        seen.append(
                            (
                                metric(text, "dakghar:num_requests_running"),
                                metric(text, "dakghar:num_requests_waiting"),
                                metric(text, "dakghar:kv_cache_usage_perc"),
                            )
                        )
                        await asyncio.sleep(0.01)

                done = asyncio.Event()
                watcher = asyncio.create_task(watch(done))
                await asyncio.gather(*(one() for _ in range(5)))
                await asyncio.sleep(0.1)  # let the gauges settle at zero
                done.set()
                await watcher
                final = (await c.get("/metrics")).text
        finally:
            runner.stop()
        return seen, final

    seen, final = asyncio.run(scenario())
    assert max(running for running, _, _ in seen) == 2
    assert max(waiting for _, waiting, _ in seen) >= 2
    assert max(usage for _, _, usage in seen) == pytest.approx(44 / 50)
    assert metric(final, "dakghar:num_requests_running") == 0
    assert metric(final, "dakghar:num_requests_waiting") == 0
    assert metric(final, "dakghar:generation_tokens_total") == 100


# Disconnects and failures.


def test_stream_disconnect_aborts_and_returns_budget():
    async def scenario():
        runner = make_runner(budget=100, delay_s=0.01)
        runner.start()
        try:
            request = Request(id="r", prompt_ids=[1, 2], max_tokens=50)
            queue = runner.submit(request)
            events = _stream(runner, request, queue, {"id": "r"}, ByteTokenizer(), False)
            await anext(events)
            await events.aclose()  # what Starlette does when the client goes away
            for _ in range(200):
                if request.finish_reason is not None and runner.scheduler.reserved_tokens == 0:
                    break
                await asyncio.sleep(0.01)
            return request, runner.scheduler.reserved_tokens
        finally:
            runner.stop()

    request, reserved = asyncio.run(scenario())
    assert request.finish_reason == "abort"
    assert reserved == 0
    assert len(request.output_ids) < 50


def test_non_streamed_disconnect_aborts(monkeypatch):
    monkeypatch.setattr("dakghar.server.DISCONNECT_POLL_S", 0.01)

    class GoneClient:
        async def is_disconnected(self) -> bool:
            return True

    async def scenario():
        runner = make_runner(delay_s=0.05)
        runner.start()
        try:
            request = Request(id="r", prompt_ids=[1, 2], max_tokens=50)
            queue = runner.submit(request)
            response = await _complete(runner, request, queue, {}, ByteTokenizer(), GoneClient())
            for _ in range(200):
                if request.finish_reason is not None:
                    break
                await asyncio.sleep(0.01)
            return response, request
        finally:
            runner.stop()

    response, request = asyncio.run(scenario())
    assert response.status_code == 499
    assert request.finish_reason == "abort"


def test_engine_failure_finishes_requests_and_fails_health():
    runner = make_runner(fail=True)
    with TestClient(create_app(runner, model_name="fake")) as c:
        r = c.post("/v1/completions", json={"prompt": "Hi", "max_tokens": 5})
        assert r.status_code == 500
        wait_until(lambda: not runner.alive)
        assert c.get("/health").status_code == 503
        assert c.post("/v1/completions", json={"prompt": "Hi"}).status_code == 503
    assert isinstance(runner.error, RuntimeError)


def test_engine_failure_ends_a_stream_with_an_error_event():
    runner = make_runner(fail=True)
    with TestClient(create_app(runner, model_name="fake")) as c:
        events = sse_events(c.post("/v1/completions", json={"prompt": "Hi", "stream": True}).text)
    assert events == [{"error": {"message": "the engine failed while generating", "code": 500}}]


# The runner on its own.


def test_runner_delivers_tokens_then_finish_in_order():
    async def scenario():
        runner = make_runner()
        runner.start()
        try:
            request = Request(id="r", prompt_ids=[1], max_tokens=6, temperature=0)
            queue = runner.submit(request)
            items = []
            while not items or items[-1][0] != "finish":
                items.append(await asyncio.wait_for(queue.get(), 5))
            return items
        finally:
            runner.stop()

    items = asyncio.run(scenario())
    assert items == [("token", t) for t in TEXT_IDS[:6]] + [("finish", "length")]


def test_runner_refuses_before_start_and_stops_cleanly():
    runner = make_runner()

    async def submit():
        runner.submit(Request(id="r", prompt_ids=[1], max_tokens=1))

    with pytest.raises(RuntimeError, match="not running"):
        asyncio.run(submit())
    runner.start()
    assert runner.alive
    runner.stop()
    assert not runner.alive
