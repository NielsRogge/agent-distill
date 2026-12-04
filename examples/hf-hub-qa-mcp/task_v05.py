"""The factual hf-hub-qa-mcp task (`hf-hub-facts-v2`) on the HF MCP server 0.5.x: `task.py` with the 0.5.x tools.

Server 0.5.3 (2026-12-04) removed `hub_repo_search`; `hf_fs` (unchanged input schema and description, search
included) and `hub_repo_details` remain. This task pins that tool list (`mcp-tools-v05.json`) and the system prompt
naming it (`system_prompt_v05.txt`); rubrics, dataset and limits are `task.py`'s. Its main use is SFT on 0.5.x (the
stage declares the task's tools to the student), next to `judged_v05.py` / `open_ended_v05.py`.
"""

from __future__ import annotations

from agent_distill.mcp import McpServer
from agent_distill.task import DatasetSpec, Limits, Task, TextAnswer

from .rubrics import RUBRICS, SERVER
from .task import HERE, user_prompt

TOOLS_V05 = ("hub_repo_details", "hf_fs")
HF_MCP_V05 = McpServer(name=SERVER, url="https://huggingface.co/mcp", tools=TOOLS_V05,
                       snapshot=HERE / "mcp-tools-v05.json")  # fmt: skip
SYSTEM_PROMPT_V05 = HERE / "system_prompt_v05.txt"

task = Task(
    name="hf-hub-qa-mcp-v05",
    dataset=DatasetSpec(
        repo="agent-distillation-hf/hf-hub-facts-v2", splits={"train": "train", "eval": ["test", "validation"]}
    ),
    system_prompt=SYSTEM_PROMPT_V05,
    prompt=user_prompt,
    answer=TextAnswer(),
    rubrics=RUBRICS,
    row_id=lambda row: str(row["question_id"]),
    tools=(),
    mcp_servers=(HF_MCP_V05,),
    network=True,
    limits=Limits(timeout=300, max_tool_calls=15),
    version="2",
)

__all__ = ["HF_MCP_V05", "SYSTEM_PROMPT_V05", "TOOLS_V05", "task"]
