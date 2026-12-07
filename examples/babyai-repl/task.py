"""babyai-repl: BabyAI gridworld levels played through a persistent Python session.

The agent gets a shell and the `py` command, which runs Python in a session preloaded with the game API (`mission`,
`obs`, `step()`; agent/game.py). It writes code to read the observation, keep its own map, plan and act. Each episode
is one (level, seed). The environment runs in its own process (envd.py) with an interpreter the agent cannot use;
the verdict (success, action log, the BabyAI bot's step count) reaches the rubrics through `collect`, never through a
file or tool output the agent controls.

Seeds are salted: seed = H(salt, level, split, index), with the salt read from BABYAI_SALT_FILE (default: salt.txt
next to this file, the salt of the published traces and evaluations, so the same rows are the same games). The salt
was private while those runs were made; for a new benchmark whose seeds agents must not be able to search for, point
BABYAI_SALT_FILE at a file only the stage can read.

Environment variables (stage process):
- BABYAI_ENVD_PYTHON: the interpreter with `minigrid` for envd.py (default /opt/babyai/private/envd-venv/bin/python).
- BABYAI_SALT_FILE: see above.
- BABYAI_LEVELS: comma-separated level keys (LEVELS) for the row loader (default: TRAIN_LEVELS).
- BABYAI_COUNTS: optional "split=n,..." overrides of SPLIT_COUNTS, e.g. "test=50"; "split=a:b" selects indices
  a..b-1 (e.g. "train=40:200" extends a 40-seed run).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent_distill.task import DatasetSpec, Limits, Task, TextAnswer

from .rubrics import RUBRICS

HERE = Path(__file__).parent

# key: (gymnasium id, view, step cap). Caps: about 4x the bot's mean steps (and >= 1.25x its 95th percentile) over
# 100 random seeds (2026-12-02), never above the level's own max_steps (envd takes the minimum).
LEVELS: dict[str, tuple[str, str, int]] = {
    "GoToLocal": ("BabyAI-GoToLocal-v0", "partial", 24),
    "PickupLoc": ("BabyAI-PickupLoc-v0", "partial", 26),
    "PutNextLocal": ("BabyAI-PutNextLocal-v0", "partial", 48),
    "UnlockPickup": ("BabyAI-UnlockPickup-v0", "partial", 80),
    "OpenDoor": ("BabyAI-OpenDoor-v0", "partial", 32),
    "KeyCorridorS3R3": ("BabyAI-KeyCorridorS3R3-v0", "partial", 248),
    "GoTo": ("BabyAI-GoTo-v0", "partial", 228),
    "Synth": ("BabyAI-Synth-v0", "partial", 205),
    "BossLevel": ("BabyAI-BossLevel-v0", "partial", 340),
    "GoToLocal-full": ("BabyAI-GoToLocal-v0", "full", 24),
    "PickupLoc-full": ("BabyAI-PickupLoc-v0", "full", 26),
    "PutNextLocal-full": ("BabyAI-PutNextLocal-v0", "full", 48),
    "UnlockPickup-full": ("BabyAI-UnlockPickup-v0", "full", 80),
    "KeyCorridorS3R3-full": ("BabyAI-KeyCorridorS3R3-v0", "full", 248),
    "GoTo-full": ("BabyAI-GoTo-v0", "full", 228),
    "Synth-full": ("BabyAI-Synth-v0", "full", 205),
    "BossLevel-full": ("BabyAI-BossLevel-v0", "full", 340),
    # Held-out levels (no training traces; full view), caps by the same rule over 100 bot seeds (2026-12-02): bot mean
    # 5.9 / 9.9 / 14.7 / 34.9 steps.
    "ActionObjDoor-full": ("BabyAI-ActionObjDoor-v0", "full", 24),
    "OpenDoorsOrderN4-full": ("BabyAI-OpenDoorsOrderN4-v0", "full", 40),
    "PutNextS6N3-full": ("BabyAI-PutNextS6N3-v0", "full", 59),
    "BlockedUnlockPickup-full": ("BabyAI-BlockedUnlockPickup-v0", "full", 140),
}
# The seven levels the teacher traces come from, and the four levels no model is trained on (all full view).
TRAIN_LEVELS = ["GoToLocal-full", "PickupLoc-full", "PutNextLocal-full", "UnlockPickup-full", "KeyCorridorS3R3-full",
                "Synth-full", "BossLevel-full"]  # fmt: skip
HELD_OUT_LEVELS = ["ActionObjDoor-full", "OpenDoorsOrderN4-full", "PutNextS6N3-full", "BlockedUnlockPickup-full"]
SPLIT_COUNTS = {"test": 100, "pilot": 20, "train": 2000}
ENVD_TIMEOUT = 1800  # seconds; envd exits on its own after this even if nobody asks for the verdict

_running: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _salt() -> str:
    path = Path(os.environ.get("BABYAI_SALT_FILE") or HERE / "salt.txt")
    salt = path.read_text().strip()
    if len(salt) < 32:
        raise RuntimeError(f"{path}: the salt must be at least 32 characters")
    return salt


def seed_for(level: str, split: str, index: int) -> int:
    digest = hashlib.sha256(f"{_salt()}|{level}|{split}|{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _counts() -> dict[str, range]:
    """Index range per split: SPLIT_COUNTS, overridden by BABYAI_COUNTS items "split=n" (indices 0..n-1) or
    "split=a:b" (indices a..b-1, e.g. to extend a run without repeating its rows)."""
    counts = {split: range(n) for split, n in SPLIT_COUNTS.items()}
    for item in filter(None, os.environ.get("BABYAI_COUNTS", "").split(",")):
        split, _, n = item.partition("=")
        start, _, stop = n.partition(":")
        counts[split.strip()] = range(int(start), int(stop)) if stop else range(int(start))
    return counts


def load_rows(split: str) -> list[dict[str, Any]]:
    """Rows for `split` (test, pilot, train): one per (level, index), no seed in the row."""
    levels = [
        key.strip() for key in (os.environ.get("BABYAI_LEVELS") or ",".join(TRAIN_LEVELS)).split(",") if key.strip()
    ]
    unknown = [key for key in levels if key not in LEVELS]
    if unknown:
        raise ValueError(f"unknown BABYAI_LEVELS {unknown}; known: {sorted(LEVELS)}")
    indices = _counts().get(split)
    if indices is None:
        raise ValueError(f"unknown split {split!r}; known: {sorted(SPLIT_COUNTS)}")
    return [{"row_id": f"{key}-{split}-{i:04d}", "level": key, "split": split, "index": i} for key in levels
            for i in indices]  # fmt: skip


def _envd_python() -> str:
    return os.environ.get("BABYAI_ENVD_PYTHON", "/opt/babyai/private/envd-venv/bin/python")


def setup(row: dict[str, Any], workspace: Path) -> None:
    """Copy the agent's session files into the workspace and start the episode's environment server."""
    game = workspace / ".game"
    game.mkdir()
    for name in ("game.py", "kernel.py"):
        shutil.copy(HERE / "agent" / name, game / name)
    level_id, view, cap = LEVELS[row["level"]]
    config = {"level": level_id, "seed": seed_for(row["level"], row["split"], row["index"]), "view": view,
              "step_cap": cap, "socket": str(game / "env.sock"), "timeout": ENVD_TIMEOUT}  # fmt: skip
    process = subprocess.Popen(
        [_envd_python(), "-I", str(HERE / "envd.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, start_new_session=True, env={"PATH": "/usr/bin:/bin"},
    )  # fmt: skip
    assert process.stdin is not None and process.stdout is not None
    process.stdin.write(json.dumps(config) + "\n")
    process.stdin.flush()
    ready = process.stdout.readline()
    if not ready:
        process.kill()
        raise RuntimeError(f"envd did not start for {row['row_id']} (exit {process.wait()})")
    info = json.loads(ready)
    with _lock:
        old = _running.pop(row["row_id"], None)
        _running[row["row_id"]] = {"process": process, "mission": info["mission"], "view": info["view"],
                                   "step_cap": info["step_cap"]}  # fmt: skip
    if old is not None:
        _stop(old["process"])


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
    process.wait(timeout=10)


def collect(row: dict[str, Any]) -> dict[str, Any]:
    """The environment's verdict for the row's last episode (and stop its server)."""
    with _lock:
        entry = _running.pop(row["row_id"], None)
    if entry is None:
        raise RuntimeError("no environment was started for this episode")
    process = entry["process"]
    try:
        process.stdin.write(json.dumps({"op": "verdict"}) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
    except (BrokenPipeError, OSError) as exc:
        raise RuntimeError(f"envd is gone: {exc}") from exc
    finally:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _stop(process)
    if not line:
        raise RuntimeError(f"envd returned no verdict (exit {process.returncode})")
    return json.loads(line)


def prompt(row: dict[str, Any]) -> str:
    entry = _running.get(row["row_id"])
    if entry is None:
        raise RuntimeError("prompt rendered before setup")
    view = "the whole level" if entry["view"] == "full" else "a 7x7 view in front of you"
    return (
        f"Mission: {entry['mission']}\n\n"
        f"You see {view}. You have {entry['step_cap']} game steps. Use the `py` command to run Python in the game "
        "session (`obs`, `mission`, `step()`; see your instructions), complete the mission, then stop and reply with "
        "one line saying what you did."
    )


task = Task(
    name="babyai-repl",
    dataset=DatasetSpec(repo="local/babyai-repl", splits={"train": "train", "eval": ["test"]}, loader=load_rows),
    prompt=prompt,
    answer=TextAnswer(),
    rubrics=RUBRICS,
    row_id=lambda row: row["row_id"],
    system_prompt=HERE / "system_prompt.txt",
    tools=("shell",),
    setup=setup,
    collect=collect,
    network=False,
    limits=Limits(timeout=1200, max_tool_calls=40),
    commands=("py",),
    version="2",  # the published traces and evaluations (work-in-code prompt)
)
