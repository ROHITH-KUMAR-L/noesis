"""HF tokenizer adapter tests (plan.md §4.2 tokenizer invariant).

A stub tokenizer exercises the adapter's contract without downloading a model:
per-message rendering must reproduce the full chat-template render exactly, and
a template that cannot do that must abort instead of silently mispricing calls.

The stub copies Qwen2.5's real quirks: a default system prompt is injected when
the first message is not a system message, and messages render as independent
blocks. Those are exactly the two properties the adapter has to handle.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import pytest

from memory_rl.memory.tokenizer import TokenizerError

DEFAULT_SYSTEM = "<|im_start|>system\nYou are Qwen, created by Alibaba.<|im_end|>\n"


def _stub(*, chat_template: str = "qwen") -> Any:
    """Build an HFTokenizer without importing transformers or hitting the hub."""
    from memory_rl.llm.hf_tokenizer import HFTokenizer

    tok: Any = object.__new__(HFTokenizer)
    tok.model = "stub/model"
    tok.requested_revision = "main"
    tok._allow_chatml_fallback = False
    tok._resolved_revision = "deadbeef"
    tok._cache = {}
    tok._template_checked = False
    tok._template_ok = False
    tok._template_error = ""
    tok._tok = _StubBackend(chat_template)
    return tok


class _StubBackend:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.chat_template = "stub" if kind != "none" else None

    @staticmethod
    def _block(message: dict[str, str]) -> str:
        return f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool
    ) -> str:
        if self.kind == "bad":
            # NOT prefix-stable: the render depends on the whole conversation.
            return f"<|begin|>{len(messages)}:" + "|".join(m["content"] for m in messages)
        if not messages:
            return DEFAULT_SYSTEM
        if messages[0]["role"] == "system":
            return "".join(self._block(m) for m in messages)
        return DEFAULT_SYSTEM + "".join(self._block(m) for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [len(text), len(text) + 1]


class _SlowStubBackend(_StubBackend):
    def __init__(self, barrier: Barrier) -> None:
        super().__init__("qwen")
        self.barrier = barrier

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool
    ) -> str:
        self.barrier.wait(timeout=2)
        time.sleep(0.01)
        return super().apply_chat_template(messages, tokenize, add_generation_prompt)


def test_name_records_the_resolved_revision() -> None:
    tok = _stub()
    assert tok.name == "hf:stub/model@deadbeef"
    assert tok.version == "deadbeef"


def test_encode_and_count_are_exact_and_independent_lists() -> None:
    tok = _stub()
    ids = tok.encode("hello")
    assert ids == [5, 6]
    ids.append(99)  # caller mutation must not corrupt the cache
    assert tok.encode("hello") == [5, 6]
    assert tok.count("hello") == 2


def test_prefix_stable_template_passes() -> None:
    tok = _stub()
    tok.verify_prefix_stability()  # must not raise
    assert tok.render_message("user", "hi", system="sys") == "<|im_start|>user\nhi<|im_end|>\n"


def test_render_strips_the_default_system_prompt() -> None:
    """Without the real system prompt, Qwen injects its default (the bug we fix)."""
    tok = _stub()
    leaked = tok.render_message("user", "hi")
    assert leaked.startswith(DEFAULT_SYSTEM)
    fragment = tok.render_message("user", "hi", system="custom system")
    assert fragment == "<|im_start|>user\nhi<|im_end|>\n"


def test_non_prefix_stable_template_is_rejected() -> None:
    tok = _stub(chat_template="bad")
    with pytest.raises(TokenizerError, match="not prefix-stable"):
        tok.verify_prefix_stability()


def test_missing_template_refuses_by_default() -> None:
    tok = _stub(chat_template="none")
    with pytest.raises(TokenizerError, match="no chat template"):
        tok.verify_prefix_stability()


def test_chatml_fallback_is_explicit() -> None:
    tok = _stub(chat_template="none")
    tok._allow_chatml_fallback = True
    tok.verify_prefix_stability()
    assert "<|im_start|>system" in tok.render_message("system", "be careful")


def test_prefix_verification_is_safe_for_parallel_episode_workers() -> None:
    tok = _stub()
    # The first verification calls the template four times; delay each call so
    # another worker observes its state while the check is in progress.
    tok._tok = _SlowStubBackend(Barrier(1))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _n: tok.verify_prefix_stability(), range(2)))
    assert results == [None, None]


def test_hf_tokenizer_concurrent_encode_cache_is_thread_safe() -> None:
    tok = _stub()
    with ThreadPoolExecutor(max_workers=8) as pool:
        outs = list(pool.map(lambda i: tok.encode(f"msg-{i % 10}"), range(200)))
    assert all(len(x) == 2 for x in outs)


def test_hf_tokenizer_rejects_template_that_breaks_consecutive_users() -> None:
    class _ConsecutiveUserBreak(_StubBackend):
        def apply_chat_template(
            self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool
        ) -> str:
            rendered = super().apply_chat_template(messages, tokenize, add_generation_prompt)
            roles = [m["role"] for m in messages]
            if any(a == "user" and b == "user" for a, b in zip(roles, roles[1:], strict=False)):
                return rendered + "<|merge|>"
            return rendered

    tok = _stub()
    tok._tok = _ConsecutiveUserBreak("qwen")
    with pytest.raises(TokenizerError, match="not prefix-stable"):
        tok.verify_prefix_stability()
