"""Small protocol doubles for unit tests; never imported by application code.

These are not a dataset, benchmark, or runnable agent. They exercise lifecycle,
memory masks, accounting and recovery without allocating a GPU.
"""

from __future__ import annotations

from typing import Any

from memory_rl.envs.base import AgentObservation
from memory_rl.llm.backend import LLMResponse


class ContractEnv:
    name = "contract-fixture"
    max_steps = 12

    def __init__(self) -> None:
        self.n = 0
        self.closed = False
        self.private_gold: dict[str, Any] = {}

    def system_prompt(self) -> str:
        return "Follow the household task. Reply with Thought and Action lines."

    def few_shot(self) -> str:
        return "Action: look\nObservation: A room.\n" * 8

    def task_ids(self, split: str) -> list[str]:
        return [f"{split}/fixture-{i}" for i in range(32)]

    def reset(self, task_id: str, seed: int) -> AgentObservation:
        self.n = 0
        return AgentObservation(text="", instruction="Place the bowl on the table.")

    def step(self, action: str) -> tuple[AgentObservation, float, bool, dict[str, Any]]:
        self.n += 1
        success = self.n == 8
        done = success or self.n >= self.max_steps
        text = (
            f"Observation {self.n}: You see a bowl on the counter.\n"
            + "The room contains a table, a counter and a closed cupboard. " * 12
            + "\nAvailable actions: look; inventory; take bowl 1 from counter 1."
        )
        return AgentObservation(text=text), float(success), done, {
            "success": success, "step_limit": done and not success, "valid_action": True,
        }

    def close(self) -> None:
        self.closed = True


class FixtureLLM:
    name = "unit-test-response-fixture"

    def generate(self, messages: Any, *, max_tokens: int, stop: Any = ()) -> LLMResponse:
        return LLMResponse(
            text="Thought: Inspect the room.\nAction: look", latency_s=0.0, output_tokens=10,
        )
