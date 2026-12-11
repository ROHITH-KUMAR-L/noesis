"""ALFWorld adapter tests (plan.md §7 Phase 3, item 5).

The real environment is not installed in CI, so the adapter's pure logic and its
reset/step wiring are tested against a fake TextWorld env. Anything that needs
the actual game files lives behind the ``[envs]`` extra and is exercised by
``scripts/setup.sh`` on the training box.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from memory_rl.envs import alfworld as alf

PROBE_RESET = (
    "-= Welcome to TextWorld, ALFRED! =-\n\n"
    "You are in the middle of a room. Looking quickly around you, you see a bed 1, "
    "a desk 1, and a shelf 1.\n\n"
    "Your task is to: examine the alarmclock with the desklamp."
)


def test_parse_observation_splits_goal_and_drops_banner() -> None:
    observation, instruction = alf.parse_observation(PROBE_RESET)
    assert instruction == "examine the alarmclock with the desklamp."
    assert observation.startswith("You are in the middle of a room.")
    assert "Welcome to TextWorld" not in observation
    assert "Your task is to" not in observation


def test_parse_observation_refuses_a_changed_format() -> None:
    with pytest.raises(alf.AlfWorldError, match="your task is to|Your task is to"):
        alf.parse_observation("You are in a room with no stated goal.")


def test_parse_action_takes_the_last_action_line() -> None:
    text = (
        "Thought: look around.\nAction: look\n"
        "Observation: on the desk you see a book.\n"
        "Action: `take book 1 from desk`\n"
    )
    assert alf.parse_action(text) == "take book 1 from desk"
    assert alf.parse_action("Action: \"go to desk 1.\"") == "go to desk 1"
    assert alf.parse_action("Action: 'look'.") == "look"
    assert alf.parse_action("Thought: only thinking") is None
    assert alf.parse_action("Action:   ") is None


def test_load_config_requires_a_file(tmp_path: Path) -> None:
    with pytest.raises(alf.AlfWorldError, match="config not found"):
        alf._load_config(tmp_path / "missing.yaml", tmp_path)


class _FakeInner:
    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.commands: list[str] = []
        self.final_won = True
        self.steps_left = 2

    def load(self, path: str) -> None:
        self.loaded.append(path)

    def reset(self) -> tuple[str, dict[str, Any]]:
        return PROBE_RESET, {"admissible_commands": ["look"]}

    def step(self, command: str) -> tuple[str, float, bool, dict[str, Any]]:
        self.commands.append(command)
        self.steps_left -= 1
        done = self.steps_left <= 0
        won = done and self.final_won
        return "You see nothing special.", float(won), done, {
            "won": won,
            "admissible_commands": ["look", "inventory"],
        }


@pytest.fixture()
def adapter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[alf.AlfWorldEnv, _FakeInner]:
    monkeypatch.setattr(alf, "_require_alfworld", lambda: None)
    monkeypatch.setattr(
        alf, "_split_index", lambda *args, **kwargs: ("/data/json_2.1.1/train/game_1",)
    )
    inner = _FakeInner()
    env = alf.AlfWorldEnv(config_path=tmp_path / "cfg.yaml", data_dir=tmp_path, max_steps=2)
    monkeypatch.setattr(env, "_worker", lambda split: inner)
    return env, inner


def test_reset_and_step_wire_the_world(adapter: tuple[alf.AlfWorldEnv, _FakeInner]) -> None:
    env, inner = adapter
    task_id = env.task_ids("train")[0]
    obs = env.reset(task_id, seed=0)
    assert obs.instruction == "examine the alarmclock with the desklamp."
    assert "Available actions (choose exactly one):\nlook" in obs.text
    assert inner.loaded == ["/data/json_2.1.1/train/game_1"]

    obs, reward, done, info = env.step("Thought: go.\nAction: go to desk 1")
    assert inner.commands == ["go to desk 1"]
    assert reward == 0.0 and not done
    assert info["success"] is False
    assert info["admissible_commands"] == ["look", "inventory"]
    assert info["admissible_action"] is False
    assert "Available actions (choose exactly one):\nlook\ninventory" in obs.text

    _, reward, done, info = env.step("Thought: not an action")
    assert inner.commands[-1] == ""  # unparseable -> empty command, never rewritten
    assert done and reward == 1.0 and info["won"] is True


def test_reset_indexes_only_target_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    indexed: list[str] = []

    def fake_split_index(_cfg: Any, _data: Any, split: str) -> tuple[str, ...]:
        indexed.append(split)
        return (f"/data/json_2.1.1/{split}/game_1",)

    monkeypatch.setattr(alf, "_require_alfworld", lambda: None)
    monkeypatch.setattr(alf, "_split_index", fake_split_index)
    env = alf.AlfWorldEnv(config_path=tmp_path / "cfg.yaml", data_dir=Path("/data"))
    monkeypatch.setattr(env, "_worker", lambda _split: _FakeInner())
    env.reset("valid/json_2.1.1/valid/game_1", seed=0)
    assert indexed == ["valid"]


def test_step_limit_is_reported_not_repaired(
    adapter: tuple[alf.AlfWorldEnv, _FakeInner],
) -> None:
    env, inner = adapter
    inner.final_won = False
    env.reset(env.task_ids("train")[0], seed=0)
    env.step("Action: look")
    _, reward, done, info = env.step("Action: look")
    assert done and reward == 0.0
    assert info["step_limit"] is True
    assert env._done  # finished episodes refuse another step


def test_splits_match_the_plan(adapter: tuple[alf.AlfWorldEnv, _FakeInner]) -> None:
    assert alf.SPLIT_TO_DATA_KEY == {
        "train": "data_path",
        "valid": "eval_id_data_path",
        "test": "eval_ood_data_path",
    }
    assert alf.SPLIT_TO_TRAIN_EVAL["test"] == "eval_out_of_distribution"
