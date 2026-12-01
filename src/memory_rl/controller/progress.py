"""Flushed phase events, a heartbeat, and a durable status file."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from memory_rl.controller.persistence import save_json


def print_progress(message: str) -> None:
    print(message, flush=True)


class Progress:
    def __init__(self, directory: Path, log: Any, interval: float = 30) -> None:
        self.directory = directory
        self.log = log
        self.interval = interval
        self.started = time.monotonic()
        self.state: dict[str, Any] = {"phase": "initializing"}
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)

    def emit(self, phase: str, **values: Any) -> None:
        with self.lock:
            self.state = {"phase": phase, **values}
            self._write()

    def _write(self, **extra: Any) -> None:
        row = {
            **self.state,
            "session_elapsed_s": round(time.monotonic() - self.started, 1),
            **extra,
        }
        save_json(self.directory / "status.json", row)
        self.log(json.dumps(row))

    def _heartbeat(self) -> None:
        while not self.stop.wait(self.interval):
            with self.lock:
                self._write(heartbeat=True)

    def __enter__(self) -> Progress:
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop.set()
        self.thread.join()
