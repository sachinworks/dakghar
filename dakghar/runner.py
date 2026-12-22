"""The engine thread, the bridge to asyncio, and the metrics.

Drafted with an AI coding assistant; see NOTES.md, M4. See ARCHITECTURE.md, "The shape"
and "The server side".

The scheduler is a plain synchronous class. This file owns the only thread that calls
scheduler.step(), and turns the request callbacks (called on that thread) into items on a
per-request asyncio.Queue that the HTTP handler reads on the event loop:

    engine thread                          event loop
    on_token(token)  --call_soon_threadsafe-->  queue.put_nowait(("token", token))
    on_finish(reason) --call_soon_threadsafe--> queue.put_nowait(("finish", reason))

Metrics live here, not in the scheduler, so the scheduler never imports Prometheus.
"""

import asyncio
import logging
import threading

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from dakghar.request import Request
from dakghar.scheduler import Scheduler

log = logging.getLogger(__name__)

# Seconds. vLLM's buckets for the same histogram, trimmed to the range a CPU run reaches.
TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0)


class Metrics:
    """The README's metrics, in their own registry so tests can create many runners."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.running = Gauge(
            "dakghar:num_requests_running",
            "Requests being generated now.",
            registry=self.registry,
        )
        self.waiting = Gauge(
            "dakghar:num_requests_waiting",
            "Requests in the queue.",
            registry=self.registry,
        )
        self.kv_usage = Gauge(
            "dakghar:kv_cache_usage_perc",
            "Share of the KV budget reserved, 0 to 1.",
            registry=self.registry,
        )
        self.ttft = Histogram(
            "dakghar:time_to_first_token_seconds",
            "From arrival to the first token.",
            buckets=TTFT_BUCKETS,
            registry=self.registry,
        )
        self.generation_tokens = Counter(
            "dakghar:generation_tokens",
            "Tokens produced since start.",
            registry=self.registry,
        )
        self.prompt_tokens = Counter(
            "dakghar:prompt_tokens",
            "Prompt tokens processed since start.",
            registry=self.registry,
        )


class Runner:
    """Calls scheduler.step() on its own thread until stopped."""

    def __init__(self, scheduler: Scheduler, idle_wait_s: float = 0.05):
        self.scheduler = scheduler
        self.metrics = Metrics()
        self.idle_wait_s = idle_wait_s
        self.error: BaseException | None = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # Requests submitted and not yet finished, so a crash can finish them all.
        self._live: dict[str, Request] = {}
        self._live_lock = threading.Lock()

    # Lifecycle.

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("runner already started")
        self._thread = threading.Thread(target=self._loop, name="dakghar-engine", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # Called on the event loop.

    def submit(self, request: Request) -> asyncio.Queue:
        """Submit a request and return the queue its tokens and finish will arrive on.

        Must be called on the event loop that will read the queue. Raises ValueError if the
        scheduler refuses the request, and RuntimeError if the engine thread is not running.
        """
        if not self.alive:
            raise RuntimeError("engine is not running")
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()
        metrics = self.metrics

        def on_token(token: int) -> None:  # engine thread
            if len(request.output_ids) == 1:
                metrics.prompt_tokens.inc(len(request.prompt_ids))
                metrics.ttft.observe(request.first_token_time - request.arrival_time)
            metrics.generation_tokens.inc()
            loop.call_soon_threadsafe(out.put_nowait, ("token", token))

        def on_finish(reason: str) -> None:  # engine thread, or event loop after a crash
            with self._live_lock:
                self._live.pop(request.id, None)
            loop.call_soon_threadsafe(out.put_nowait, ("finish", reason))

        request.on_token = on_token
        request.on_finish = on_finish
        self.scheduler.submit(request)  # may raise ValueError; nothing registered yet
        with self._live_lock:
            self._live[request.id] = request
        self._wake.set()
        return out

    def abort(self, request_id: str) -> None:
        """Drop a request at the next step. Safe to call from any thread."""
        self.scheduler.abort(request_id)
        self._wake.set()

    # The engine thread.

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                busy = self.scheduler.step()
                self._update_gauges()
                if not busy:
                    # Anything submitted between step() and here has set _wake, so the
                    # wait returns at once; and the next step() drains it either way.
                    self._wake.wait(self.idle_wait_s)
                    self._wake.clear()
        except BaseException as exc:
            log.exception("engine loop crashed")
            self.error = exc
            self._finish_all("error")

    def _update_gauges(self) -> None:
        stats = self.scheduler.stats()
        self.metrics.running.set(stats.running)
        self.metrics.waiting.set(stats.waiting)
        self.metrics.kv_usage.set(stats.reserved_tokens / stats.budget_tokens)

    def _finish_all(self, reason: str) -> None:
        """After a crash, tell every live request it is over, so no handler waits for ever."""
        with self._live_lock:
            live = list(self._live.values())
        for request in live:
            request.finish_reason = reason
            request.on_finish(reason)
