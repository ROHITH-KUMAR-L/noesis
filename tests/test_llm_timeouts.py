"""A slow or briefly wedged server must not kill a paid multi-update run."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from memory_rl.envs.agent_prompt import ChatMessage
from memory_rl.llm.backend import LLMConfig, LLMError, OpenAICompatibleBackend


class SlowHandler(BaseHTTPRequestHandler):
    delay = 0.4
    fail_first = 0
    hits = 0
    lock = threading.Lock()

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        length = int(self.headers["Content-Length"])
        self.rfile.read(length)
        with SlowHandler.lock:
            SlowHandler.hits += 1
            hit = SlowHandler.hits
        if hit <= SlowHandler.fail_first:
            time.sleep(SlowHandler.delay)
            self.send_response(504)
            self.end_headers()
            return
        body = (
            b'{"choices":[{"message":{"content":"look"}}],'
            b'"usage":{"completion_tokens":1}}'
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture()
def server() -> Any:
    SlowHandler.hits = 0
    SlowHandler.fail_first = 0
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        thread.join()


def backend(url: str, **kwargs: Any) -> OpenAICompatibleBackend:
    return OpenAICompatibleBackend(
        LLMConfig(url, "test-secret-key", "qwen", max_calls=100, **kwargs)
    )


def test_env_controls_timeout_and_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / "absent.env"
    monkeypatch.setenv("NOESIS_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("NOESIS_LLM_API_KEY", "k")
    monkeypatch.setenv("NOESIS_LLM_MODEL", "m")
    monkeypatch.setenv("NOESIS_LLM_TIMEOUT_S", "240")
    monkeypatch.setenv("NOESIS_LLM_MAX_RETRIES", "4")
    cfg = LLMConfig.from_env(env_file)
    assert cfg.timeout_s == 240
    assert cfg.max_retries == 4


def test_invalid_timeout_budget_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / "absent.env"
    monkeypatch.setenv("NOESIS_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("NOESIS_LLM_API_KEY", "k")
    monkeypatch.setenv("NOESIS_LLM_MODEL", "m")
    monkeypatch.setenv("NOESIS_LLM_TIMEOUT_S", "0")
    with pytest.raises(LLMError, match="NOESIS_LLM_TIMEOUT_S"):
        LLMConfig.from_env(env_file)


def test_a_slow_attempt_is_retried_and_then_succeeds(server: str) -> None:
    SlowHandler.fail_first = 1
    response = backend(server, timeout_s=0.1, max_retries=1).generate(
        [ChatMessage("user", "hi")], max_tokens=4,
    )
    assert response.text == "look"
    assert SlowHandler.hits == 2


def test_exhausted_timeouts_name_the_attempt_count_without_the_key(server: str) -> None:
    SlowHandler.fail_first = 99
    with pytest.raises(LLMError) as error:
        backend(server, timeout_s=0.1, max_retries=1).generate(
            [ChatMessage("user", "hi")], max_tokens=4,
        )
    message = str(error.value)
    assert "2 attempts" in message
    assert "test-secret-key" not in message


def test_stop_sequences_and_keepalive_and_bad_json_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import json as _json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen_payloads: list[dict[str, Any]] = []
    client_ports: list[int] = []
    state = {"count": 0}

    class KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers["Content-Length"])
            seen_payloads.append(_json.loads(self.rfile.read(length)))
            client_ports.append(self.client_address[1])
            state["count"] += 1
            if state["count"] == 1:
                bad = b"{broken"
                self.send_response(200)
                self.send_header("Content-Length", str(len(bad)))
                self.end_headers()
                self.wfile.write(bad)
                return
            ok = (
                b'{"choices":[{"message":{"content":"Action: look"}}],'
                b'"usage":{"completion_tokens":3}}'
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(ok)))
            self.end_headers()
            self.wfile.write(ok)

        def log_message(self, *args: Any) -> None:
            pass

    monkeypatch.setattr(time, "sleep", lambda *_: None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        client = backend(f"http://127.0.0.1:{httpd.server_port}", timeout_s=2.0, max_retries=2)
        r1 = client.generate(
            [ChatMessage("user", "hi")], max_tokens=16, stop=("\nObservation:",)
        )
        r2 = client.generate([ChatMessage("user", "hi2")], max_tokens=16)
        assert r1.text == "Action: look" and r2.text == "Action: look"
        assert seen_payloads[0]["stop"] == ["\nObservation:"]
        assert "stop" not in seen_payloads[-1]
        # Calls 2 and 3 reuse the same persistent keep-alive TCP socket.
        assert client_ports[1] == client_ports[2]
    finally:
        httpd.shutdown()
        t.join()
