"""Hugging Face tokenizer adapter (plan.md §7 Phase 3, item 2).

The cost model must count the tokens the *served* model actually sees. Tiktoken
is a useful fast proxy, but a Qwen/Llama checkpoint uses a different vocabulary
and a different chat template, so a tiktoken cost is an approximation that can
be wrong by tens of percent.

``HFTokenizer`` wraps ``transformers.AutoTokenizer`` and exposes:

* ``encode`` / ``count`` — exact tokenization, no special tokens added.
* ``render_message`` — the chat-template fragment for **one** message. The
  serializer encodes each message separately so an edit to item *i* changes
  only tokens from *i* onward (that is what makes prefix caching work).
* ``name`` / ``version`` — model id and the resolved hub commit, recorded in
  every checkpoint and episode record.

Counts cover the serialized conversation only. A served chat endpoint appends its
own generation prompt (``<|im_start|>assistant``), a small constant per call that
is not part of the agent-controlled prompt; it is not counted here and is the same
for every method.

No silent fallbacks: a missing ``transformers``, an unreachable tokenizer, or a
chat template that is not prefix-stable raises ``TokenizerError`` with an
actionable message. Counting with a different tokenizer than the one that was
configured would make every reported cost incomparable.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from memory_rl.envs.agent_prompt import CHAT_TEMPLATE
from memory_rl.memory.tokenizer import TokenizerError

#: Texts memoised before the cache is dropped (agent loops re-encode history).
_ENCODE_CACHE_SIZE = 8192


class HFTokenizer:
    """``EncodingTokenizer`` backed by a real model tokenizer and chat template."""

    def __init__(
        self,
        model: str,
        *,
        revision: str = "main",
        cache_dir: str | None = None,
        local_files_only: bool = False,
        token: str | None = None,
        allow_chatml_fallback: bool = False,
    ) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise TokenizerError(
                "the [hf] extra is required for an HF tokenizer: pip install -e '.[hf]'"
            ) from exc

        if not model.strip():
            raise TokenizerError("HF tokenizer model id must be non-empty")
        self.model = model
        self.requested_revision = revision
        self._allow_chatml_fallback = allow_chatml_fallback
        try:
            self._tok = AutoTokenizer.from_pretrained(
                model,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                token=token,
            )
        except Exception as exc:  # network, auth, missing files
            raise TokenizerError(
                f"could not load HF tokenizer {model!r} (revision {revision!r}): {exc}"
            ) from exc

        # The hub resolves "main" to a commit; record the resolved hash, not the
        # moving branch name, so a checkpoint identifies the exact tokenizer.
        init_kwargs: dict[str, Any] = getattr(self._tok, "init_kwargs", {}) or {}
        resolved = init_kwargs.get("_commit_hash")
        if not resolved and not local_files_only:
            try:
                from huggingface_hub import HfApi

                resolved = HfApi(token=token).model_info(model, revision=revision).sha
            except Exception:  # offline or hub error; keep the requested revision
                resolved = None
        self._resolved_revision = str(resolved or revision)
        self._cache: dict[str, tuple[int, ...]] = {}
        self._base_cache: dict[str, str] = {}
        self._lock = threading.RLock()
        self._template_checked = False
        self._template_ok = False
        self._template_error = ""

    def _get_lock(self) -> threading.RLock:
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        return lock

    # --- identity -----------------------------------------------------------

    @property
    def name(self) -> str:
        return f"hf:{self.model}@{self._resolved_revision}"

    @property
    def version(self) -> str:
        return self._resolved_revision

    @property
    def has_chat_template(self) -> bool:
        return bool(getattr(self._tok, "chat_template", None))

    @property
    def renders_with_system_prompt(self) -> bool:
        """Per-message rendering needs the conversation's system prompt."""
        return True

    # --- tokenization -------------------------------------------------------

    def count(self, text: str) -> int:
        return len(self._encode_cached(text))

    def encode(self, text: str) -> list[int]:
        # Fresh list every call: callers may mutate it without touching the cache.
        return list(self._encode_cached(text))

    def _encode_cached(self, text: str) -> tuple[int, ...]:
        with self._get_lock():
            ids = self._cache.get(text)
            if ids is None:
                ids = tuple(self._tok.encode(text, add_special_tokens=False))
                if len(self._cache) >= _ENCODE_CACHE_SIZE:
                    # Evict the oldest entry (dicts keep insertion order) rather than
                    # clearing every worker's hot entries at once.
                    del self._cache[next(iter(self._cache))]
                self._cache[text] = ids
            return ids

    # --- chat template ------------------------------------------------------

    def render_message(self, role: str, content: str, system: str | None = None) -> str:
        """Render exactly one message, without a generation prompt.

        Most chat templates inject a default system prompt when the first
        message is not a system message (Qwen2.5 does). Rendering a bare
        ``user`` message would therefore silently prepend that default, so the
        conversation's real system prompt is passed in and its rendered block
        is stripped off. The result is exactly the fragment that follows the
        shared prefix.
        """
        if not self.has_chat_template:
            if not self._allow_chatml_fallback:
                raise TokenizerError(
                    f"{self.model!r} has no chat template; pass "
                    "allow_chatml_fallback=True only if you accept the generic ChatML layout"
                )
            return CHAT_TEMPLATE.format(role=role, content=content)

        message = {"role": role, "content": content}
        if role == "system" or system is None:
            return str(
                self._tok.apply_chat_template(
                    [message], tokenize=False, add_generation_prompt=False
                )
            )

        prefix = [{"role": "system", "content": system}]
        with self._get_lock():
            base_cache = getattr(self, "_base_cache", None)
            if base_cache is None:
                base_cache = {}
                self._base_cache = base_cache
            base = base_cache.get(system)
            if base is None:
                base = str(
                    self._tok.apply_chat_template(
                        prefix, tokenize=False, add_generation_prompt=False
                    )
                )
                if len(base_cache) >= 64:
                    base_cache.clear()
                base_cache[system] = base
        full = str(
            self._tok.apply_chat_template(
                [*prefix, message], tokenize=False, add_generation_prompt=False
            )
        )
        if not full.startswith(base):
            raise TokenizerError(
                f"chat template for {self.model!r} is not prefix-stable: rendering a "
                f"{role!r} message does not extend the system prefix verbatim"
            )
        return full[len(base) :]

    def verify_prefix_stability(self) -> None:
        """Fail loudly if per-message rendering is not a prefix of the full render."""
        with self._get_lock():
            if self._template_checked:
                if not self._template_ok:
                    raise TokenizerError(self._template_error)
                return
            if not self.has_chat_template:
                self._template_ok = self._allow_chatml_fallback
                self._template_error = f"{self.model!r} has no chat template"
                if not self._template_ok:
                    raise TokenizerError(self._template_error)
                self._template_checked = True
                return

            sample: Sequence[dict[str, str]] = (
                {"role": "system", "content": "You are a careful agent."},
                {"role": "user", "content": "Task instruction."},
                {"role": "user", "content": "Observation: nothing happens."},
                {"role": "assistant", "content": "Thought: look around.\nAction: look"},
            )
            full = str(
                self._tok.apply_chat_template(
                    list(sample), tokenize=False, add_generation_prompt=False
                )
            )
            system = sample[0]["content"]
            pieces = self.render_message("system", system) + "".join(
                self.render_message(m["role"], m["content"], system=system)
                for m in sample[1:]
            )
            self._template_ok = pieces == full
            if not self._template_ok:
                self._template_error = (
                    f"chat template for {self.model!r} is not prefix-stable: rendering "
                    "messages separately does not reconstruct the full prompt. Cost and "
                    "cache accounting would be wrong, so training refuses to start."
                )
                raise TokenizerError(self._template_error)
            self._template_checked = True

    def apply_chat_template(self, messages: Sequence[dict[str, str]]) -> str:
        """Full-conversation render, for diagnostics and tests."""
        return str(
            self._tok.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=False
            )
        )
