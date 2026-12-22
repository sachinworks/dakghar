"""HTTP API: a small, OpenAI-compatible subset, streaming, and the metrics page.

Drafted with an AI coding assistant; see NOTES.md, M4. See ARCHITECTURE.md, "The server
side", and the README's API section.

    python -m dakghar.server --model distilgpt2 --kv-budget-tokens 4096 --port 8000

Routes: POST /v1/completions (stream or not), GET /v1/models, GET /metrics, GET /health.
"""

import argparse
import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from dakghar.request import Request as EngineRequest
from dakghar.runner import Runner

# How often a non-streaming handler checks that its client is still there.
DISCONNECT_POLL_S = 0.5


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int | None = None


class Detokenizer:
    """Turns a growing list of token IDs into new text, one piece at a time.

    GPT-2 tokens are byte-level, so one token can be half of a character. Decoding it
    alone gives the replacement character U+FFFD. So: keep every ID, decode the whole
    list each time, send only the text not yet sent, and hold back while the text ends
    in U+FFFD. Decoding the whole list is O(n^2) over a request; fine at these lengths.
    """

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.sent = ""

    def _text(self) -> str:
        return self.tokenizer.decode(self.ids, skip_special_tokens=True)

    def add(self, token: int) -> str:
        self.ids.append(token)
        text = self._text()
        if text.endswith("�"):
            return ""
        delta, self.sent = text[len(self.sent) :], text
        return delta

    def flush(self) -> str:
        """Whatever is left at the end, even an incomplete character."""
        text = self._text()
        delta, self.sent = text[len(self.sent) :], text
        return delta


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": {"message": message, "type": kind, "code": status}}
    )


def create_app(runner: Runner, model_name: str) -> FastAPI:
    """The app around an existing runner. The runner is started and stopped with the app."""
    engine = runner.scheduler.engine
    tokenizer = engine.tokenizer
    budget = runner.scheduler.kv_budget_tokens
    created = int(time.time())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runner.start()
        yield
        runner.stop()

    app = FastAPI(title="dakghar", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # OpenAI and vLLM answer 400 for a malformed request, not FastAPI's 422.
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"] if part != "body")
        return _error(400, f"{where}: {first['msg']}")

    @app.get("/health")
    async def health() -> Response:
        if runner.alive:
            return JSONResponse({"status": "ok"})
        return JSONResponse({"status": "engine stopped"}, status_code=503)

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": created,
                    "owned_by": "dakghar",
                    "max_model_len": engine.max_context,
                }
            ],
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(runner.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, http: Request) -> Response:
        if body.model is not None and body.model != model_name:
            return _error(404, f"model '{body.model}' does not exist", "not_found_error")
        prompt_ids = tokenizer.encode(body.prompt)
        if not prompt_ids:
            return _error(400, "prompt is empty")
        needed = len(prompt_ids) + body.max_tokens
        if needed > engine.max_context:
            return _error(
                400,
                f"prompt ({len(prompt_ids)} tokens) + max_tokens ({body.max_tokens}) = {needed} "
                f"exceeds the model's context length of {engine.max_context}",
            )
        if needed > budget:
            return _error(
                400,
                f"prompt ({len(prompt_ids)} tokens) + max_tokens ({body.max_tokens}) = {needed} "
                f"exceeds the KV budget of {budget} tokens",
            )

        request = EngineRequest(
            id=f"cmpl-{uuid.uuid4().hex}",
            prompt_ids=prompt_ids,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            seed=body.seed,
        )
        try:
            queue = runner.submit(request)
        except RuntimeError as exc:
            return _error(503, str(exc), "server_error")

        base = {"id": request.id, "created": int(time.time()), "model": model_name}
        if body.stream:
            include_usage = body.stream_options is not None and body.stream_options.include_usage
            events = _stream(runner, request, queue, base, tokenizer, include_usage)
            return StreamingResponse(events, media_type="text/event-stream")
        return await _complete(runner, request, queue, base, tokenizer, http)

    return app


def _usage(request: EngineRequest) -> dict:
    prompt, completion = len(request.prompt_ids), len(request.output_ids)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


async def _complete(
    runner: Runner,
    request: EngineRequest,
    queue: asyncio.Queue,
    base: dict,
    tokenizer: Any,
    http: Request,
) -> Response:
    """Wait for the whole answer. Abort if the client goes away first."""
    finished = False
    try:
        while True:
            try:
                kind, value = await asyncio.wait_for(queue.get(), DISCONNECT_POLL_S)
            except TimeoutError:
                if await http.is_disconnected():
                    return Response(status_code=499)
                continue
            if kind == "finish":
                finished = True
                reason = value
                break
    finally:
        if not finished:
            runner.abort(request.id)

    if reason == "error":
        return _error(500, "the engine failed while generating", "server_error")
    text = tokenizer.decode(request.output_ids, skip_special_tokens=True)
    return JSONResponse(
        {
            **base,
            "object": "text_completion",
            "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": reason}],
            "usage": _usage(request),
        }
    )


async def _stream(
    runner: Runner,
    request: EngineRequest,
    queue: asyncio.Queue,
    base: dict,
    tokenizer: Any,
    include_usage: bool,
) -> AsyncIterator[str]:
    """Server-sent events, one per piece of new text. Abort if the client goes away.

    When the client disconnects, Starlette cancels this generator; the finally block
    then tells the scheduler to drop the request and return its budget.
    """

    def event(choices: list, **extra: Any) -> str:
        payload = {**base, "object": "text_completion", "choices": choices, **extra}
        return f"data: {json.dumps(payload)}\n\n"

    def choice(text: str, finish_reason: str | None) -> dict:
        return {"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}

    detok = Detokenizer(tokenizer)
    finished = False
    try:
        while True:
            kind, value = await queue.get()
            if kind == "token":
                delta = detok.add(value)
                if delta:
                    yield event([choice(delta, None)])
                continue
            finished = True
            if value == "error":
                error = {"message": "the engine failed while generating", "code": 500}
                yield f"data: {json.dumps({'error': error})}\n\n"
                return
            yield event([choice(detok.flush(), value)])
            break
        if include_usage:
            yield event([], usage=_usage(request))
        yield "data: [DONE]\n\n"
    finally:
        if not finished:
            runner.abort(request.id)


def main() -> None:
    import torch
    import uvicorn

    from dakghar.engine import Engine
    from dakghar.scheduler import Scheduler

    parser = argparse.ArgumentParser(description="dakghar: a tiny continuous-batching server.")
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--kv-budget-tokens", type=int, default=4096)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batching", choices=["turns", "batched"], default="batched")
    parser.add_argument("--torch-threads", type=int, default=None)
    args = parser.parse_args()

    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    engine = Engine(args.model)
    scheduler = Scheduler(
        engine, kv_budget_tokens=args.kv_budget_tokens, batched=args.batching == "batched"
    )
    app = create_app(Runner(scheduler), model_name=args.model)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
