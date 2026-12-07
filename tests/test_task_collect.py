"""Task.collect: environment state the stage fetches after an episode (examples/babyai-repl)."""

import asyncio
from types import SimpleNamespace

from agent_distill.stages.common import collect_env


def test_collect_env_is_skipped_without_a_hook() -> None:
    assert asyncio.run(collect_env(SimpleNamespace(collect=None), {"row_id": "a"})) is None


def test_collect_env_returns_the_task_state() -> None:
    task = SimpleNamespace(collect=lambda row: {"success": True, "row": row["row_id"]})
    assert asyncio.run(collect_env(task, {"row_id": "a"})) == {"success": True, "row": "a"}


def test_collect_env_records_a_failure_instead_of_raising() -> None:
    def broken(row: dict) -> dict:
        raise RuntimeError("no environment")

    assert asyncio.run(collect_env(SimpleNamespace(collect=broken), {})) == {"error": "RuntimeError: no environment"}
