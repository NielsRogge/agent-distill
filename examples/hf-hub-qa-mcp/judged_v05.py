"""Judged open-ended evaluation through the HF MCP server 0.5.x (`agent-distillation-hf/hf-hub-questions`).

On 2026-12-04 the anonymous HF MCP server (0.4.39 -> 0.5.3/0.5.4) removed `hub_repo_search` and moved discovery into
`hf_fs` (`search` command, trending listings). `judged.py` stays pinned to the 0.4.39 snapshot (`mcp-tools.json`) so
earlier results remain reproducible; this task pins the new tool list (`mcp-tools-v05.json`) with the two remaining
read tools (`hf_fs`, `hub_repo_details`; `hf_whoami` stays hidden) and a system prompt naming them. The rubrics are
`judged_rubrics.py` unchanged (parity with the CLI's judged task). Results on this task do not compare with results on
`judged.py`: the tools differ.
"""

from __future__ import annotations

from agent_distill.task import DatasetSpec, Limits, Task, TextAnswer

from .judged_rubrics import RUBRICS, SCORER_JOB_SETUP
from .task import user_prompt
from .task_v05 import HF_MCP_V05, SYSTEM_PROMPT_V05

task = Task(
    name="hf-hub-qa-mcp-v05-judged",
    dataset=DatasetSpec(repo="agent-distillation-hf/hf-hub-questions", splits={"train": "seed", "eval": ["seed"]}),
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
