"""Mixed factual + open-ended training task for on-policy GRPO on `hf-hub-qa`.

Combines the frozen `train` split of `agent-distillation-hf/hf-hub-facts-v2` (1,162 deterministic multi-hop factual
rows, `task_kind="factual"`, `task_tier=0`) and `agent-distillation-hf/hf-hub-questions-train` (240 disjoint
open-ended rows, `task_kind="open_ended"`, `task_tier=1`) under the exact same agent setup (`system_prompt.txt`,
`bash` + `read`, pinned `hf` CLI 2.4.0, `hf-cli` skill).

Rubric parity: factual rows delegate directly to `rubrics.py` (zero judge calls); open-ended rows delegate directly
to `judged_rubrics.py` (live reference + Gemini 4 Hydrogen quality judge). Use `--tier-field task_tier` with
`--tier-weights "0:1,1:5"` in GRPO to balance factual and open-ended prompts ~50/50.

Limits: each row plays with its own evaluation's limits (`Task.row_limits`): factual rows `task.py`'s (300 s,
15 tool calls), open-ended rows `open_ended.py`'s (600 s, 20 tool calls), in the probe and in GRPO alike.

The only train/eval difference is `open_ended_efficiency` (`train_only`): on top of a full open-ended pass, GRPO adds
`OPEN_ENDED_EFFICIENCY * (1 - tool calls / 20)`, the open-ended counterpart of the factual reward's efficiency bonus
(which is part of `rubrics.py`'s reward). In evaluation it is inactive (None), so `passed` and the reward are exactly
`judged_rubrics.py`'s.
"""

from __future__ import annotations

from typing import Any

from agent_distill.rubrics import RubricSet, metric, programmatic
from agent_distill.rubrics.grounding import grounded_score
from agent_distill.rubrics.judge import judge
from agent_distill.task import DatasetSpec, Limits, Row, Task, TextAnswer

from . import judged_rubrics as open_ended_rubrics
from . import rubrics as factual_rubrics
from .cli import answer_chars, answered, hf_calls, hf_errors, read_only, read_skill, tool_text, used_hub
from .open_ended import task as open_ended_task
from .task import COMMANDS, HERE, JOB_SETUP, user_prompt
from .task import task as factual_task

FACTUAL_REPO = "agent-distillation-hf/hf-hub-facts-v2"
OPEN_ENDED_REPO = "agent-distillation-hf/hf-hub-questions-train"


# The open-ended efficiency bonus (train only): at most +0.05 on a passing open-ended episode, linear in the tool calls
# it made against the open-ended call limit. Small next to the judge-driven reward spread within a group, so it breaks
# ties among passing answers towards fewer calls without trading a pass for brevity.
OPEN_ENDED_EFFICIENCY = 0.05


def row_limits(row: Row) -> Limits:
    """Each row's own evaluation limits: `task.py`'s for factual rows, `open_ended.py`'s for open-ended ones."""
    return factual_task.limits if row.get("task_kind") == "factual" else open_ended_task.limits


def load_mixed_rows(split: str) -> list[Row]:
    from datasets import load_dataset

    factual = [{**dict(row), "task_kind": "factual", "task_tier": 0} for row in load_dataset(FACTUAL_REPO, split=split)]
    open_ended = [
        {**dict(row), "task_kind": "open_ended", "task_tier": 1} for row in load_dataset(OPEN_ENDED_REPO, split=split)
    ]
    return factual + open_ended


@metric()
def is_factual(row: dict[str, Any]) -> float:
    return 1.0 if row.get("task_kind") == "factual" else 0.0


@programmatic(weight=1.0)
def fact_correct(answer: Any, row: dict[str, Any]) -> float | None:
    if row.get("task_kind") != "factual":
        return None
    return factual_rubrics.fact_correct.fn(answer, row)


@programmatic(weight=1.0)
def grounded(answer: Any, tool_events: list[Any]) -> tuple[float, dict[str, float]] | None:
    return grounded_score(str(answer or ""), tool_text(tool_events))


@programmatic(weight=1.0)
def reference(answer: Any, row: dict[str, Any]) -> tuple[float, dict[str, float]] | float | None:
    if row.get("task_kind") != "open_ended":
        return None
    return open_ended_rubrics.reference.fn(answer, row)


@judge(
    open_ended_rubrics.JUDGE_PROMPT,
    scale=open_ended_rubrics.SCALE,
    criteria=open_ended_rubrics.CRITERIA,
)
def answer_quality(answer: Any, row: dict[str, Any], tool_events: list[Any]) -> dict[str, Any] | None:
    if row.get("task_kind") != "open_ended":
        return None
    return open_ended_rubrics.answer_quality.fn(answer, row, tool_events)


@programmatic(weight=0.0, train_only=True, neutral=None)
def open_ended_efficiency(row: dict[str, Any], tool_events: list[Any]) -> float | None:
    """1 - tool calls / the open-ended call limit (open-ended rows only); the reward adds it only on a full pass."""
    if row.get("task_kind") != "open_ended":
        return None
    limit = open_ended_task.limits.max_tool_calls or 20
    return max(0.0, 1.0 - len(tool_events) / limit)


def mixed_passed(scores: dict[str, float | None]) -> bool:
    if scores.get("is_factual") == 1.0:
        return factual_rubrics.passed(scores)
    return open_ended_rubrics.passed(scores)


def mixed_reward(scores: dict[str, float | None]) -> float | None:
    if scores.get("is_factual") == 1.0:
        return factual_rubrics.RUBRICS.reward(scores, mode="train")
    reward = open_ended_rubrics.RUBRICS.reward(scores, mode="train")
    efficiency = scores.get("open_ended_efficiency")  # None in evaluation (train_only, neutral None)
    if reward is not None and efficiency is not None and open_ended_rubrics.passed(scores):
        reward += OPEN_ENDED_EFFICIENCY * efficiency
    return reward


RUBRICS = RubricSet(
    [
        is_factual,
        answered,
        read_only,
        used_hub,
        fact_correct,
        grounded,
        reference,
        answer_quality,
        open_ended_efficiency,
        hf_calls,
        hf_errors,
        read_skill,
        answer_chars,
    ],
    reward=mixed_reward,
    passed=mixed_passed,
)

task = Task(
    name="hf-hub-qa-mixed",
    dataset=DatasetSpec(
        repo=f"{FACTUAL_REPO}+{OPEN_ENDED_REPO}",
        splits={"train": "train", "eval": []},
        loader=load_mixed_rows,
    ),
    system_prompt=HERE / "system_prompt.txt",
    prompt=user_prompt,
    answer=TextAnswer(),
    rubrics=RUBRICS,
    row_id=lambda row: str(row["question_id"]),
    tools=("shell", "read"),
    skills=(HERE / "skills" / "hf-cli",),
    network=True,
    limits=Limits(timeout=600, max_tool_calls=20),  # the stage default; every row has its own (`row_limits`)
    row_limits=row_limits,
    judge="gemini-4-hydrogen",
    job_setup=JOB_SETUP,
    commands=COMMANDS,
)

__all__ = ["RUBRICS", "load_mixed_rows", "row_limits", "task"]
