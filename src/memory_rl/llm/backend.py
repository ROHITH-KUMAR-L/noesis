"""Frozen-LLM backends (plan.md §7 Phase 3, item 1).

``OpenAICompatibleBackend`` talks to any ``/chat/completions`` endpoint (OpenAI,
vLLM, Ollama, OpenRouter, ...). Credentials come only from the environment or a
local ``.env`` file (gitignored):

    NOESIS_LLM_BASE_URL=https://api.example.com/v1
    NOESIS_LLM_API_KEY=sk-...
    NOESIS_LLM_MODEL=model-name
    NOESIS_LLM_MAX_CALLS=200          # hard spending cap per process

Decoding is temperature 0. Paid calls require an explicit opt-in by the caller
(``--allow-paid`` on the CLIs); the call cap is enforced here.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import random
import threading
import time
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from memory_rl.envs.agent_prompt import ChatMessage

DEFAULT_DOTENV = Path(__file__).resolve().parents[3] / ".env"


class LLMError(RuntimeError):
    pass


class LLMCallCapExceeded(LLMError):
    pass


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    latency_s: float
    output_tokens: int | None = None  # provider-reported, if any
    usage: dict[str, Any] = field(default_factory=dict)  # raw provider usage
    finish_reason: str | None = None  # "length" means the reply hit max_tokens


class LLMBackend(Protocol):
    @property
    def name(self) -> str: ...

    def generate(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, stop: Sequence[str] = ()
    ) -> LLMResponse: ...


def load_dotenv(path: str | Path = DEFAULT_DOTENV) -> dict[str, str]:
    """Minimal ``KEY=VALUE`` parser. Existing environment variables win."""
    path = Path(path)
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        values[key] = value
        os.environ.setdefault(key, value)
    return values


def _positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMError(f"{name} must be a positive number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise LLMError(f"{name} must be a finite positive number, got {raw!r}")
    return value


def _nonnegative_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise LLMError(f"{name} must be a nonnegative integer, got {raw!r}") from exc
    if value < 0:
        raise LLMError(f"{name} must be a nonnegative integer, got {raw!r}")
    return value


@dataclass(frozen=True, slots=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    max_calls: int = 200
    #: One local vLLM engine serves several rollout workers, so a request can
    #: queue behind long prefills. 60 s was too tight for a 12-worker batch.
    timeout_s: float = 180.0
    max_retries: int = 3
    #: Further endpoints (vLLM replicas). Each worker thread is pinned to one
    #: replica (assigned round-robin) so its prefix cache stays warm.
    extra_base_urls: tuple[str, ...] = ()

    @property
    def urls(self) -> tuple[str, ...]:
        return (self.base_url, *self.extra_base_urls)

    @classmethod
    def from_env(cls, dotenv: str | Path | None = DEFAULT_DOTENV) -> LLMConfig:
        if dotenv is not None:
            load_dotenv(dotenv)
        missing = [
            name
            for name in ("NOESIS_LLM_BASE_URL", "NOESIS_LLM_API_KEY", "NOESIS_LLM_MODEL")
            if not os.environ.get(name)
        ]
        if missing:
            raise LLMError(
                f"missing {missing}; copy .env.example to .env and fill in the endpoint"
            )
        base_url = os.environ["NOESIS_LLM_BASE_URL"].rstrip("/")
        extra = tuple(
            url.rstrip("/")
            for url in os.environ.get("NOESIS_LLM_BASE_URLS", "").split(",")
            if url.strip()
        )
        timeout_s = _positive_float("NOESIS_LLM_TIMEOUT_S", 180.0)
        max_retries = _nonnegative_int("NOESIS_LLM_MAX_RETRIES", 3)
        return cls(
            base_url=base_url,
            api_key=os.environ["NOESIS_LLM_API_KEY"],
            model=os.environ["NOESIS_LLM_MODEL"],
            max_calls=_nonnegative_int("NOESIS_LLM_MAX_CALLS", 200),
            timeout_s=timeout_s,
            max_retries=max_retries,
            extra_base_urls=tuple(url for url in extra if url != base_url),
        )

    def redacted(self) -> dict[str, Any]:
        return {
            "base_urls": list(self.urls),
            "model": self.model,
            "max_calls": self.max_calls,
        }


class OpenAICompatibleBackend:
    """Blocking chat-completions client with retries, keep-alive pooling and a call cap."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.calls = 0
        # Episodes roll out on several threads; the cap must not be overrun by a race.
        self._call_lock = threading.Lock()
        self._url_cursor = 0
        self._local = threading.local()

    @property
    def name(self) -> str:
        return f"openai-compatible:{self.config.model}"

    def _take_call(self, attempt: int = 0) -> tuple[str, int]:
        """Reserve one call and pick an endpoint.

        Each worker thread is pinned to one replica (assigned round-robin on first
        use) so consecutive turns of an episode reuse that replica's prefix cache.
        Retries move to the next replica.
        """
        urls = self.config.urls
        with self._call_lock:
            if self.calls >= self.config.max_calls:
                raise LLMCallCapExceeded(
                    f"call cap reached ({self.config.max_calls}); raise NOESIS_LLM_MAX_CALLS"
                )
            self.calls += 1
            call_num = self.calls
            home = getattr(self._local, "replica", None)
            if home is None:
                home = self._url_cursor
                self._url_cursor += 1
                self._local.replica = home
        return urls[(home + attempt) % len(urls)], call_num

    def _conns(self) -> dict[str, http.client.HTTPConnection]:
        conns = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        return conns  # type: ignore[no-any-return]

    def _drop_conn(self, base_url: str) -> None:
        conn = self._conns().pop(base_url, None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def _post_json(
        self, base_url: str, body: bytes
    ) -> tuple[int, bytes]:
        parsed = urllib.parse.urlsplit(f"{base_url}/chat/completions")
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise LLMError(f"unsupported LLM base URL: {base_url!r}")
        path = parsed.path or "/chat/completions"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
            "User-Agent": "noesis-memory-rl/0.1",
            "Connection": "keep-alive",
        }
        conn = self._conns().get(base_url)
        if conn is not None:
            # A pooled socket may have been closed by the server while idle; retry
            # once on a fresh connection instead of paying a backoff sleep.
            try:
                return self._send(conn, base_url, path, body, headers)
            except (ConnectionError, http.client.RemoteDisconnected, http.client.BadStatusLine):
                self._drop_conn(base_url)
        return self._send(self._new_conn(parsed, base_url), base_url, path, body, headers)

    def _new_conn(
        self, parsed: urllib.parse.SplitResult, base_url: str
    ) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection
        if parsed.scheme == "https":
            conn = http.client.HTTPSConnection(
                parsed.hostname or "", parsed.port, timeout=self.config.timeout_s
            )
        else:
            conn = http.client.HTTPConnection(
                parsed.hostname or "", parsed.port, timeout=self.config.timeout_s
            )
        self._conns()[base_url] = conn
        return conn

    def _send(
        self,
        conn: http.client.HTTPConnection,
        base_url: str,
        path: str,
        body: bytes,
        headers: dict[str, str],
    ) -> tuple[int, bytes]:
        conn.request("POST", path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        if response.will_close:
            self._drop_conn(base_url)
        return response.status, raw

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        stop: Sequence[str] = (),
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = list(stop)
        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            base_url, _call = self._take_call(attempt)
            start = time.monotonic()
            try:
                status, raw = self._post_json(base_url, body)
                if status >= 400:
                    if status < 500 and status != 429:
                        detail = raw.decode("utf-8", "replace")[:500]
                        raise LLMError(f"LLM request failed with HTTP {status}: {detail}")
                    last_error = LLMError(f"HTTP {status}")
                else:
                    parsed = json.loads(raw.decode("utf-8"))
                    latency = time.monotonic() - start
                    return self._parse(parsed, latency)
            except (
                TimeoutError,
                ConnectionError,
                OSError,
                http.client.HTTPException,
                json.JSONDecodeError,
            ) as exc:
                self._drop_conn(base_url)
                last_error = exc
            if attempt + 1 < attempts:
                # Jitter avoids all workers retrying in lockstep and re-queueing
                # the same burst against an already busy engine.
                time.sleep(min(30.0, float(2**attempt)) + random.random())
        raise LLMError(
            f"LLM request failed after {attempts} attempts: "
            f"{type(last_error).__name__}: {last_error}"
        )

    @staticmethod
    def _parse(body: dict[str, Any], latency: float) -> LLMResponse:
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {str(body)[:300]}") from exc
        usage = body.get("usage") or {}
        output = usage.get("completion_tokens")
        return LLMResponse(
            text=text,
            latency_s=latency,
            output_tokens=int(output) if output is not None else None,
            usage=usage,
            finish_reason=choice.get("finish_reason"),
        )
