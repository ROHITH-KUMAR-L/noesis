"""ALFWorld text-world adapter (plan.md §7 Phase 3, item 5).

ALFWorld ships ``AlfredTWEnv``, a TextWorld gym wrapper. Its ``reset()`` cycles
through the split in file order, which is wrong for a controller that samples
tasks randomly. This adapter drives the underlying ``Filter`` wrapper directly:

    inner.load(game_file)          # O(1) random access, no recompilation
    ob, infos = inner.reset()
    ob, score, done, infos = inner.step(command)

One gym env is kept per split per worker, so ``fast_downward`` is loaded once and
a whole split can be played in any order. Each worker owns its own instance;
nothing mutable is shared between threads.

Splits (plan.md Phase 8): ``train`` -> ``data_path``, ``valid`` ->
``eval_id_data_path`` (valid_seen), ``test`` -> ``eval_ood_data_path``
(**valid_unseen**). The test split is never touched by training.

The task goal is not an ``EnvInfos`` field; ALFWorld embeds it in the first
observation as ``"... Your task is to: <goal>."``. It is split out into
``AgentObservation.instruction`` so the serializer protects it as prefix
content, and the room description becomes the first tool result.

No silent repair: an unparseable action becomes an empty command and the env
returns ``Nothing happens.``; commands are never rewritten to an admissible one.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import yaml

from memory_rl.cost.pricing import config_dir
from memory_rl.envs.base import AgentObservation, SplitName

SPLIT_TO_TRAIN_EVAL: dict[str, str] = {
    "train": "train",
    "valid": "eval_in_distribution",
    "test": "eval_out_of_distribution",
}
SPLIT_TO_DATA_KEY: dict[str, str] = {
    "train": "data_path",
    "valid": "eval_id_data_path",
    "test": "eval_ood_data_path",
}

DEFAULT_CONFIG = config_dir() / "env" / "alfworld_upstream.yaml"
DEFAULT_FEW_SHOT = config_dir() / "prompts" / "alfworld_react.txt"

SYSTEM_PROMPT = (
    "You are an agent in a text-based household. Each turn, reply with exactly one "
    "'Thought: <one short line of reasoning>' line and one 'Action: <command>' line. "
    "The action must be a command the environment understands, using the exact object "
    "and receptacle names from the observations. Useful commands: look; inventory; "
    "go to <receptacle>; open <receptacle>; take <object> from <receptacle>; "
    "put <object> in/on <receptacle>; heat/cool/clean <object> with <receptacle>. "
    "Never invent objects. Each observation lists the currently available actions. "
    "Copy exactly one of those commands after 'Action:'. Commands from older "
    "observations may no longer be available. Keep going until the task is complete."
)

_TASK_RE = re.compile(r"Your task is to:\s*(.+?)(?:\n|$)", re.DOTALL)
_ACTION_RE = re.compile(r"^\s*Action:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_WELCOME_RE = re.compile(r"^-=\s*Welcome to TextWorld, ALFRED!\s*=-\s*\n?", re.MULTILINE)

#: Split -> sorted absolute game files. Computed once per process; every worker
#: reuses it so 48 threads do not each walk the whole dataset.
_INDEX_CACHE: dict[tuple[str, str, str], tuple[str, ...]] = {}
_INDEX_LOCK = threading.Lock()
# TextWorld/TatSu stores parser state globally, so its environment operations
# are unsafe across episode threads even when each has an independent game.
_TEXTWORLD_LOCK = threading.RLock()


class AlfWorldError(RuntimeError):
    """The adapter cannot run; the message says what to install or configure."""


def _load_config(config_path: str | Path, data_dir: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise AlfWorldError(
            f"ALFWorld config not found: {path}. Run scripts/setup.sh or pass config_path."
        )
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise AlfWorldError(f"{path} must be a YAML mapping")
    os.environ["ALFWORLD_DATA"] = str(data_dir)  # config paths use $ALFWORLD_DATA
    return cfg


def _require_alfworld() -> None:
    try:
        import alfworld.agents.environment  # noqa: F401
        import textworld.gym  # noqa: F401
    except ImportError as exc:
        raise AlfWorldError(
            "ALFWorld is not installed. Run scripts/setup.sh or "
            "pip install 'memory-rl[envs]' (text-only)."
        ) from exc


def _split_index(
    config_path: str | Path, data_dir: str | Path, split: SplitName
) -> tuple[str, ...]:
    """Sorted absolute game files for ``split``, cached for the process."""
    if split not in SPLIT_TO_TRAIN_EVAL:
        raise ValueError(f"unknown ALFWorld split {split!r}")
    key = (str(Path(config_path).resolve()), str(Path(data_dir).resolve()), split)
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached is not None:
            return cached
        _require_alfworld()
        from alfworld.agents.environment import get_environment

        cfg = _load_config(config_path, data_dir)
        env = get_environment("AlfredTWEnv")(cfg, train_eval=SPLIT_TO_TRAIN_EVAL[split])
        files = tuple(sorted(str(Path(g).resolve()) for g in env.game_files))
        if not files:
            raise AlfWorldError(
                f"no ALFWorld games found for split {split!r}; check "
                f"dataset.{SPLIT_TO_DATA_KEY[split]} and ALFWORLD_DATA ({data_dir})"
            )
        _INDEX_CACHE[key] = files
        return files


class _TwinInitProxy:
    """Arguments ``AlfredTWEnv.init_env`` reads, without re-walking the split.

    ``AlfredTWEnv.__init__`` exists only to populate ``config``/``train_eval``/
    ``game_files``; the split is already indexed, so each worker skips the walk.
    """

    config: dict[str, Any]
    train_eval: str
    game_files: list[str]
    num_games: int


class AlfWorldEnv:
    """Text-only ALFWorld implementing ``AgentEnv`` (one instance per worker)."""

    name = "alfworld"

    def __init__(
        self,
        *,
        config_path: str | Path = DEFAULT_CONFIG,
        data_dir: str | Path | None = None,
        max_steps: int = 50,
        few_shot_path: str | Path = DEFAULT_FEW_SHOT,
        task_types: list[int] | None = None,
    ) -> None:
        _require_alfworld()
        self.config_path = Path(config_path)
        self.data_dir = Path(
            data_dir or os.environ.get("ALFWORLD_DATA") or Path.home() / ".cache" / "alfworld"
        )
        self.max_steps = int(max_steps)
        self.few_shot_path = Path(few_shot_path)
        self.task_types = task_types
        self._workers: dict[str, Any] = {}
        self._task_to_split: dict[str, str] = {}
        self._paths: dict[str, str] = {}
        self._few_shot: str | None = None
        self._active: Any = None
        self._steps = 0
        self._done = False

    # --- taxonomy -----------------------------------------------------------

    def _index_for(self, split: SplitName) -> dict[str, str]:
        if split not in self._task_to_split.values():
            for path in _split_index(self.config_path, self.data_dir, split):
                rel = os.path.relpath(path, self.data_dir)
                task_id = f"{split}/{rel}"
                self._task_to_split[task_id] = split
                self._paths[task_id] = path
        return {k: v for k, v in self._paths.items() if self._task_to_split[k] == split}

    def task_ids(self, split: SplitName) -> list[str]:
        return sorted(self._index_for(split))

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def few_shot(self) -> str:
        if self._few_shot is None:
            if not self.few_shot_path.exists():
                raise AlfWorldError(f"few-shot prompt not found: {self.few_shot_path}")
            self._few_shot = self.few_shot_path.read_text(encoding="utf-8").strip()
        return self._few_shot

    # --- env lifecycle ------------------------------------------------------

    def _worker(self, split: str) -> Any:
        worker = self._workers.get(split)
        if worker is not None:
            return worker
        from alfworld.agents.environment import get_environment

        files = list(_split_index(self.config_path, self.data_dir, split))  # type: ignore[arg-type]
        cfg = _load_config(self.config_path, self.data_dir)
        if self.task_types is not None:
            cfg["env"]["task_types"] = list(self.task_types)
        cfg.setdefault("general", {})["training_method"] = "dagger"
        cfg.setdefault("dagger", {}).setdefault("training", {})[
            "max_nb_steps_per_episode"
        ] = self.max_steps

        proxy = _TwinInitProxy()
        proxy.config = cfg
        proxy.train_eval = SPLIT_TO_TRAIN_EVAL[split]
        proxy.game_files = files
        proxy.num_games = len(files)
        gym_env = get_environment("AlfredTWEnv").init_env(proxy, batch_size=1)
        # batch_size=1 selects SyncBatchEnv; .envs[0] is the Filter wrapper that
        # exposes load/reset/step for a single game.
        worker = gym_env.batch_env.envs[0]
        self._workers[split] = worker
        return worker

    def reset(self, task_id: str, seed: int) -> AgentObservation:
        del seed  # ALFWorld PDDL games are deterministic given the game file
        if task_id not in self._paths:
            split_prefix = task_id.split("/", 1)[0]
            if split_prefix in SPLIT_TO_TRAIN_EVAL:
                self._index_for(split_prefix)  # type: ignore[arg-type]
            else:
                self._index_for("train")
                self._index_for("valid")
                self._index_for("test")
        try:
            split = self._task_to_split[task_id]
            path = self._paths[task_id]
        except KeyError as exc:
            raise KeyError(f"unknown ALFWorld task_id {task_id!r}") from exc

        with _TEXTWORLD_LOCK:
            inner = self._worker(split)
            inner.load(path)
            text, infos = inner.reset()
        observation, instruction = parse_observation(str(text))
        self._active = inner
        self._steps = 0
        self._done = False
        return AgentObservation(text=_with_actions(observation, infos), instruction=instruction)

    def step(self, action_text: str) -> tuple[AgentObservation, float, bool, dict[str, Any]]:
        if self._active is None:
            raise RuntimeError("call reset() before step()")
        if self._done:
            raise RuntimeError("episode already finished")
        self._steps += 1
        action = parse_action(action_text)
        info: dict[str, Any] = {"valid_action": action is not None}
        if action is None:
            action = ""
        with _TEXTWORLD_LOCK:
            try:
                text, _score, done, infos = self._active.step(action)
            except Exception as exc:
                # Upstream ALFWorld computes a diagnostic handcoded-expert action
                # inside step() and can raise (e.g. IndexError from random.choice
                # on an empty object list) for a valid game state. One such game
                # must not abort a whole multi-update sweep. Record the failure
                # honestly and end only this episode; the message stays local.
                self._done = True
                info.update({
                    "won": False,
                    "success": False,
                    "admissible_commands": [],
                    "env_error": type(exc).__name__,
                    "env_error_detail": repr(exc)[:500],
                })
                note = (
                    "The environment could not complete this command "
                    f"({type(exc).__name__}); the episode has ended."
                )
                return AgentObservation(text=note), 0.0, True, info
        won = bool(infos.get("won", False))
        reward = 1.0 if won else 0.0
        info["won"] = won
        info["success"] = won
        admissible = list(infos.get("admissible_commands") or [])
        info["admissible_commands"] = admissible
        info["admissible_action"] = action in admissible
        if done and not won and self._steps >= self.max_steps:
            info["step_limit"] = True
        self._done = bool(done)
        return AgentObservation(text=_with_actions(str(text), infos)), reward, bool(done), info

    def close(self) -> None:
        """Release TextWorld workers when a live episode finishes or is cancelled."""
        with _TEXTWORLD_LOCK:
            for worker in self._workers.values():
                close = getattr(worker, "close", None)
                if close is not None:
                    close()
            self._workers.clear()
            self._active = None


def _with_actions(text: str, infos: dict[str, Any]) -> str:
    """Expose simulator-available commands, never expert plans or gold labels.

    This is prompt assistance, not constrained decoding or silent action repair.
    All memory methods use these same observations and pay their token cost.
    """
    commands = list(infos.get("admissible_commands") or [])
    if not commands:
        return text
    return text + "\n\nAvailable actions (choose exactly one):\n" + "\n".join(commands)


def parse_observation(text: str) -> tuple[str, str]:
    """Split ALFWorld's first observation into ``(scene, instruction)``.

    Upstream emits a banner, the room description, then
    ``"Your task is to: <goal>."`` on its own line. The goal becomes
    ``AgentObservation.instruction`` (protected prefix content); the banner is
    dropped because it carries no information in later turns.
    """
    match = _TASK_RE.search(text)
    if match is None:
        raise AlfWorldError(
            "task description missing from ALFWorld reset; the upstream "
            "observation format changed (expected 'Your task is to: ...')"
        )
    instruction = match.group(1).strip()
    observation = _WELCOME_RE.sub("", _TASK_RE.sub("", text, count=1)).strip()
    return observation, instruction


def parse_action(text: str) -> str | None:
    """The last ``Action: <command>`` line, or None. The command is not rewritten."""
    matches = _ACTION_RE.findall(text)
    if not matches:
        return None
    command = matches[-1].strip().strip("`").strip().rstrip(".").strip()
    if len(command) >= 2 and command[0] == command[-1] and command[0] in ("'", '"'):
        command = command[1:-1].strip().rstrip(".").strip()
    return command or None
