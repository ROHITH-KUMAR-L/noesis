"""Backend latency guards: replica pinning, stale-socket retry, truncation flag."""

from __future__ import annotations

import http.client
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from memory_rl.baselines.rules import build_baseline
from memory_rl.envs.agent_prompt import ChatMessage
from memory_rl.llm.backend import LLMConfig, OpenAICompatibleBackend


def _backend(*urls: str) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        LLMConfig(base_url=urls[0], api_key="x", model="m", extra_base_urls=urls[1:])
    )


def test_thread_stays_on_one_replica_and_retries_move_on() -> None:
    backend = _backend("http://a", "http://b")
    first = [backend._take_call()[0] for _ in range(3)]
    assert len(set(first)) == 1  # consecutive turns hit the same prefix cache
    assert backend._take_call(attempt=1)[0] != first[0]
    other: list[str] = []
    worker = threading.Thread(target=lambda: other.append(backend._take_call()[0]))
    worker.start()
    worker.join()
    assert other[0] != first[0]  # threads are spread across replicas


def test_stale_pooled_socket_retries_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backend("http://127.0.0.1:1")
    stale = SimpleNamespace(close=lambda: None)
    backend._conns()["http://127.0.0.1:1"] = stale  # type: ignore[assignment]
    sent: list[object] = []

    def fake_send(conn: Any, *_: Any) -> tuple[int, bytes]:
        sent.append(conn)
        if conn is stale:
            raise http.client.RemoteDisconnected("closed while idle")
        return 200, b'{"choices":[{"message":{"content":"ok"},"finish_reason":"length"}]}'

    monkeypatch.setattr(backend, "_send", fake_send)
    start = time.monotonic()
    response = backend.generate([ChatMessage("user", "hi")], max_tokens=4)
    assert time.monotonic() - start < 0.5  # no backoff sleep
    assert len(sent) == 2 and sent[0] is stale and sent[1] is not stale
    assert backend.calls == 1  # one call-cap slot for one logical request
    assert response.finish_reason == "length"


def test_integer_knobs_reject_fractions() -> None:
    with pytest.raises(ValueError, match="integer"):
        build_baseline("sliding_window", 2.5)
    assert build_baseline("sliding_window", 3.0).k == 3  # type: ignore[attr-defined]
