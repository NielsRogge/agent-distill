"""Mixed factual + open-ended training task for on-policy GRPO on `hf-hub-qa`.

Combines the frozen `train` split of `agent-distillation-hf/hf-hub-facts-v2` (1,162 deterministic multi-hop factual
rows, `task_kind="factual"`, `task_tier=0`) and `agent-distillation-hf/hf-hub-questions-train` (240 disjoint
open-ended rows, `task_kind="open_ended"`, `task_tier=1`) under the exact same agent setup (`system_prompt.txt`,
`bash` + `read`, pinned `hf` CLI 2.4.0, `hf-cli` skill).

Rubric parity: factual rows delegate directly to `rubrics.py` (zero judge calls); open-ended rows delegate directly
to `judged_rubrics.py` (live reference + Gemini 4 Hydrogen quality judge). Use `--tier-field task_tier` with
`--tier-weights "0:1,1:5"` in GRPO to balance factual and open-ended prompts ~50/50.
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
from .task import COMMANDS, HERE, JOB_SETUP, user_prompt

FACTUAL_REPO = "agent-distillation-hf/hf-hub-facts-v2"
OPEN_ENDED_REPO = "agent-distillation-hf/hf-hub-questions-train"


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


def mixed_passed(scores: dict[str, float | None]) -> bool:
    if scores.get("is_factual") == 1.0:
        return factual_rubrics.passed(scores)
    return open_ended_rubrics.passed(scores)


def mixed_reward(scores: dict[str, float | None]) -> float | None:
    if scores.get("is_factual") == 1.0:
        return factual_rubrics.RUBRICS.reward(scores, mode="train")
    return open_ended_rubrics.RUBRICS.reward(scores, mode="train")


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
    limits=Limits(timeout=300, max_tool_calls=20),
    judge="gemini-4-hydrogen",
    job_setup=JOB_SETUP,
    commands=COMMANDS,
)

__all__ = ["RUBRICS", "load_mixed_rows", "task"]
