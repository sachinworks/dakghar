"""M2: the scheduler, taking turns.

Most tests use a fake engine whose logits follow a script per request, so each test can
say exactly which token comes out of which call. The last test runs the real model.
"""

import threading

import pytest
import torch

from dakghar.request import Request, Status
from dakghar.scheduler import Scheduler

VOCAB = 10
EOS = 9


class FakeEngine:
    """Returns logits that make greedy sampling follow `scripts[request.id]`.

    Records every call so tests can check what the scheduler asked for and when.
    """

    eos_id = EOS

    def __init__(self, scripts: dict[str, list[int]]):
        self.scripts = scripts
        self.calls: list[tuple[str, list[str]]] = []

    def _logits(self, request: Request) -> torch.Tensor:
        token = self.scripts[request.id][len(request.output_ids)]
        logits = torch.zeros(VOCAB)
        logits[token] = 5.0
        return logits

    def prefill(self, request: Request) -> torch.Tensor:
        self.calls.append(("prefill", [request.id]))
        request.kv = "kv"
        return self._logits(request)

    def decode_step_turns(self, requests: list[Request]) -> list[torch.Tensor]:
        self.calls.append(("turns", [r.id for r in requests]))
        return [self._logits(r) for r in requests]

    def decode_step_batched(self, requests: list[Request]) -> list[torch.Tensor]:
        self.calls.append(("batched", [r.id for r in requests]))
        return [self._logits(r) for r in requests]

    def free(self, request: Request) -> None:
        self.calls.append(("free", [request.id]))
        request.kv = None


def make(request_id: str, max_tokens: int, log: list | None = None, **kwargs) -> Request:
    """A greedy request that appends (id, token) and (id, reason) events to `log`."""
    log = [] if log is None else log
    return Request(
        id=request_id,
        prompt_ids=[1, 2, 3],
        max_tokens=max_tokens,
        temperature=kwargs.pop("temperature", 0),
        on_token=lambda token: log.append((request_id, token)),
        on_finish=lambda reason: log.append((request_id, reason)),
        **kwargs,
    )


def run_to_end(scheduler: Scheduler) -> int:
    steps = 0
    while scheduler.step():
        steps += 1
    return steps


def test_nothing_to_do():
    scheduler = Scheduler(FakeEngine({}))
    assert scheduler.step() is False


def test_one_request_runs_to_max_tokens():
    engine = FakeEngine({"a": [4, 5, 6, 7]})
    log = []
    request = make("a", max_tokens=3, log=log)
    scheduler = Scheduler(engine)
    scheduler.submit(request)

    assert run_to_end(scheduler) == 3
    assert request.output_ids == [4, 5, 6]
    assert request.finish_reason == "length"
    assert request.status is Status.FINISHED
    assert request.kv is None
    assert log == [("a", 4), ("a", 5), ("a", 6), ("a", "length")]
    assert engine.calls == [
        ("prefill", ["a"]),
        ("turns", ["a"]),
        ("turns", ["a"]),
        ("free", ["a"]),
    ]
    assert scheduler.running == []
    assert scheduler.step() is False


def test_eos_from_decode_finishes_with_stop():
    engine = FakeEngine({"a": [4, 5, EOS, 6]})
    request = make("a", max_tokens=10)
    scheduler = Scheduler(engine)
    scheduler.submit(request)
    run_to_end(scheduler)

    assert request.output_ids == [4, 5, EOS]  # EOS is kept, as model.generate does
    assert request.finish_reason == "stop"


def test_eos_from_prefill_is_never_decoded():
    engine = FakeEngine({"a": [EOS]})
    log = []
    scheduler = Scheduler(engine)
    scheduler.submit(make("a", max_tokens=10, log=log))

    assert run_to_end(scheduler) == 1
    assert log == [("a", EOS), ("a", "stop")]
    assert engine.calls == [("prefill", ["a"]), ("free", ["a"])]


def test_max_tokens_one_finishes_at_prefill():
    engine = FakeEngine({"a": [4, 5]})
    request = make("a", max_tokens=1)
    scheduler = Scheduler(engine)
    scheduler.submit(request)
    run_to_end(scheduler)

    assert request.output_ids == [4]
    assert request.finish_reason == "length"
    assert ("turns", ["a"]) not in engine.calls


def test_new_request_waits_in_inbox_until_next_step():
    scheduler = Scheduler(FakeEngine({"a": [4, 5]}))
    request = make("a", max_tokens=2)
    scheduler.submit(request)

    assert request.status is Status.WAITING
    assert scheduler.running == []
    scheduler.step()
    assert request.status is Status.RUNNING
    assert scheduler.running == [request]


def test_join_mid_flight():
    """A late request is admitted between steps, while the early one keeps going."""
    engine = FakeEngine({"long": [1, 1, 1, 1, 1, 1], "short": [2, 2]})
    log = []
    scheduler = Scheduler(engine)
    scheduler.submit(make("long", max_tokens=6, log=log))
    scheduler.step()
    scheduler.step()
    scheduler.submit(make("short", max_tokens=2, log=log))
    scheduler.step()

    # In the step it joins, short is prefilled but not decoded; long is decoded.
    assert engine.calls[-2:] == [("prefill", ["short"]), ("turns", ["long"])]
    scheduler.step()
    assert engine.calls[-1][0] == "free"  # short finished on its second token
    assert engine.calls[-2] == ("turns", ["long", "short"])


def test_leave_mid_flight():
    """A short request finishes and leaves; the long one carries on alone."""
    engine = FakeEngine({"long": [1] * 6, "short": [2, 2]})
    log = []
    scheduler = Scheduler(engine)
    scheduler.submit(make("long", max_tokens=6, log=log))
    scheduler.submit(make("short", max_tokens=2, log=log))
    run_to_end(scheduler)

    decodes = [ids for kind, ids in engine.calls if kind == "turns"]
    assert decodes == [["long", "short"], ["long"], ["long"], ["long"], ["long"]]
    finishes = [event for event in log if event[1] == "length"]
    assert finishes == [("short", "length"), ("long", "length")]


def test_late_short_request_finishes_before_early_long_one():
    """The M2 proof, on the fake engine: interleaved tokens, short done first."""
    engine = FakeEngine({"long": [1] * 8, "short": [2] * 3})
    log = []
    scheduler = Scheduler(engine)
    scheduler.submit(make("long", max_tokens=8, log=log))
    scheduler.step()
    scheduler.step()
    scheduler.submit(make("short", max_tokens=3, log=log))
    run_to_end(scheduler)

    assert log == [
        ("long", 1),
        ("long", 1),
        ("short", 2),  # admitted: prefill first, then the step's decode
        ("long", 1),
        ("long", 1),
        ("short", 2),
        ("long", 1),
        ("short", 2),
        ("short", "length"),
        ("long", 1),
        ("long", 1),
        ("long", 1),
        ("long", "length"),
    ]


def test_finished_request_freed_once_and_callback_once():
    engine = FakeEngine({"a": [4, EOS], "b": [5, 5, 5]})
    finishes = []
    a = make("a", max_tokens=5)
    a.on_finish = finishes.append
    scheduler = Scheduler(engine)
    scheduler.submit(a)
    scheduler.submit(make("b", max_tokens=3))
    run_to_end(scheduler)

    assert finishes == ["stop"]
    assert engine.calls.count(("free", ["a"])) == 1
    assert engine.calls.count(("free", ["b"])) == 1


def test_first_token_time_set_at_prefill():
    scheduler = Scheduler(FakeEngine({"a": [4, 5, 6]}))
    request = make("a", max_tokens=3)
    scheduler.submit(request)
    scheduler.step()

    assert request.first_token_time is not None
    assert request.first_token_time >= request.arrival_time
    first = request.first_token_time
    scheduler.step()
    assert request.first_token_time == first


def test_batched_flag_uses_batched_decode():
    engine = FakeEngine({"a": [4, 5]})
    scheduler = Scheduler(engine, batched=True)
    scheduler.submit(make("a", max_tokens=2))
    run_to_end(scheduler)

    assert ("batched", ["a"]) in engine.calls
    assert not any(kind == "turns" for kind, _ in engine.calls)


def test_submit_from_other_threads():
    engine = FakeEngine({f"r{i}": [3, 3] for i in range(50)})
    scheduler = Scheduler(engine)
    threads = [
        threading.Thread(target=scheduler.submit, args=(make(f"r{i}", max_tokens=2),))
        for i in range(50)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    run_to_end(scheduler)

    freed = sorted(ids[0] for kind, ids in engine.calls if kind == "free")
    assert freed == sorted(f"r{i}" for i in range(50))


class UniformEngine(FakeEngine):
    """Equal logits for every token, so sampling at temperature 1 depends only on the RNG."""

    def _logits(self, request: Request) -> torch.Tensor:
        logits = torch.zeros(VOCAB)
        logits[EOS] = -1e9  # never stop early
        return logits


def test_seeded_output_does_not_depend_on_neighbours():
    def tokens(with_neighbours: bool) -> list[int]:
        scheduler = Scheduler(UniformEngine({}))
        target = make("target", max_tokens=12, temperature=1.0, seed=1234)
        if with_neighbours:
            scheduler.submit(make("x", max_tokens=12, temperature=1.0, seed=1))
        scheduler.submit(target)
        if with_neighbours:
            scheduler.submit(make("y", max_tokens=5, temperature=1.0))  # unseeded
        run_to_end(scheduler)
        return target.output_ids

    alone = tokens(with_neighbours=False)
    assert alone == tokens(with_neighbours=True)
    assert len(set(alone)) > 1  # it really sampled


# Real model. The same staggered workload runs in both decode modes; at temperature 0
# every request must get the tokens Engine.generate gives it alone (M2 and M3 proofs).

REAL_WORKLOAD = [  # (step it is submitted at, id, prompt, max_tokens)
    (0, "long", "The post office opens at", 20),
    (0, "hi", "Hi", 8),
    (3, "moon", "In 1969, the first person to walk on the moon was", 6),
    (5, "fox", "The quick brown fox jumps over the lazy", 12),
]


@pytest.fixture(scope="module")
def real_engine():
    from dakghar.engine import Engine

    return Engine("distilgpt2")


def run_real_workload(engine, batched: bool) -> dict[str, Request]:
    scheduler = Scheduler(engine, batched=batched)
    requests = {}
    step_no = 0
    pending = list(REAL_WORKLOAD)
    while True:
        while pending and pending[0][0] == step_no:
            _, rid, prompt, n = pending.pop(0)
            requests[rid] = Request(
                id=rid, prompt_ids=engine.tokenizer.encode(prompt), max_tokens=n, temperature=0
            )
            scheduler.submit(requests[rid])
        if not scheduler.step() and not pending:
            return requests
        step_no += 1


@pytest.mark.slow
@pytest.mark.parametrize("batched", [False, True], ids=["turns", "batched"])
def test_real_model_staggered_matches_generate(real_engine, batched):
    requests = run_real_workload(real_engine, batched)
    assert set(requests) == {rid for _, rid, _, _ in REAL_WORKLOAD}
    for request in requests.values():
        assert request.output_ids == real_engine.generate(request.prompt_ids, request.max_tokens)
        assert request.kv is None


@pytest.mark.slow
def test_real_model_batched_matches_turns(real_engine):
    turns = run_real_workload(real_engine, batched=False)
    batched = run_real_workload(real_engine, batched=True)
    assert {rid: r.output_ids for rid, r in batched.items()} == {
        rid: r.output_ids for rid, r in turns.items()
    }
