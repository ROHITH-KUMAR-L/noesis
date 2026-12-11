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

import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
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


class LLMBackend(Protocol):
    @property
    def name(self) -> str: ...

    def generate(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> LLMResponse: ...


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
    #: Further endpoints (vLLM replicas) used round-robin for load spreading.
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
            max_calls=int(os.environ.get("NOESIS_LLM_MAX_CALLS", "200")),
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
    """Blocking chat-completions client with retries and a call cap."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.calls = 0
        # Episodes roll out on several threads; the cap must not be overrun by a race.
        self._call_lock = threading.Lock()
        self._url_cursor = 0

    @property
    def name(self) -> str:
        return f"openai-compatible:{self.config.model}"

    def _take_call(self) -> tuple[str, int]:
        """Reserve one call and pick an endpoint (round-robin across replicas)."""
        urls = self.config.urls
        with self._call_lock:
            if self.calls >= self.config.max_calls:
                raise LLMCallCapExceeded(
                    f"call cap reached ({self.config.max_calls}); raise NOESIS_LLM_MAX_CALLS"
                )
            self.calls += 1
            index = self._url_cursor % len(urls)
            self._url_cursor += 1
        return urls[index], self.calls

    def generate(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> LLMResponse:
        payload = {
            "model": self.config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            base_url, _call = self._take_call()
            request = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key}",
                    "User-Agent": "noesis-memory-rl/0.1",
                },
                method="POST",
            )
            start = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                    parsed = json.loads(response.read().decode("utf-8"))
                latency = time.monotonic() - start
                return self._parse(parsed, latency)
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code < 500 and exc.code != 429:
                    detail = exc.read().decode("utf-8", "replace")[:500]
                    raise LLMError(f"LLM request failed with HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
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
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {str(body)[:300]}") from exc
        usage = body.get("usage") or {}
        output = usage.get("completion_tokens")
        return LLMResponse(
            text=text,
            latency_s=latency,
            output_tokens=int(output) if output is not None else None,
            usage=usage,
        )
