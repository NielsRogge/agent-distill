"""Open-ended training task on the HF MCP server 0.5.x (240 questions of `agent-distillation-hf/hf-hub-questions-train`,
disjoint from the judged `seed` and `test` questions): `open_ended.py` with `task_v05.py`'s tools and system prompt.
"""

from __future__ import annotations

from agent_distill.task import DatasetSpec, Limits, Task, TextAnswer

from .judged_rubrics import RUBRICS, SCORER_JOB_SETUP
from .task import user_prompt
from .task_v05 import HF_MCP_V05, SYSTEM_PROMPT_V05

task = Task(
    name="hf-hub-qa-mcp-v05-open-ended",
    dataset=DatasetSpec(repo="agent-distillation-hf/hf-hub-questions-train", splits={"train": "train", "eval": []}),
    system_prompt=SYSTEM_PROMPT_V05,
    prompt=user_prompt,
    answer=TextAnswer(),
    rubrics=RUBRICS,
    row_id=lambda row: str(row["question_id"]),
    tools=(),
    mcp_servers=(HF_MCP_V05,),
    network=True,
    limits=Limits(timeout=600, max_tool_calls=20),
    judge="gemini-4-hydrogen",
    job_setup=SCORER_JOB_SETUP,
)

__all__ = ["task"]
