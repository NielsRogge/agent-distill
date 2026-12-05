"""Port accepted factual MCP teacher traces from server 0.4.39 to 0.5.x, for SFT on `task_v05.py`.

Server 0.5.3 removed `hub_repo_search`; `hf_fs` and `hub_repo_details` kept the same input schema and description
(only their output schemas, which the model never sees, changed). A trace that never called `hub_repo_search` is
therefore a valid 0.5.x demonstration once its system message is 0.5.x's (`system_prompt_v05.txt`, which names only
the remaining tools). This script keeps the accepted episodes (one per row, the first passing attempt) that never
called `hub_repo_search`, swaps the system message, leaves every other message, tool call, output, score and verdict
unchanged (`metadata.ported_from` records the source), and publishes them privately through `RecordWriter` and
`agent_distill.stages.eval.publish` (episodes + Pi sessions; `distill publish` scans and makes them public).

    env -u UV_PRERELEASE uv run --extra hub python examples/hf-hub-qa-mcp/port_traces_v05.py \\
        --source-repo agent-distillation-hf/qwen35-4b-hf-hub-qa-mcp-v2-glm-53-pi-160-traces \\
        --output-repo agent-distillation-hf/<name>-traces --collection <collection> [--dry-run]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from agent_distill.records import RecordWriter, episode_from_record_v2, episode_record, summarize_records
from agent_distill.rubrics.core import RubricResult
from agent_distill.stages.eval import publish as publish_episodes
from agent_distill.task import load_task

HERE = Path(__file__).parent
REMOVED = "hub_repo_search"
RESULT_KEYS = {"scores", "reward", "passed", "metrics", "rubric_errors", "score_mode"}


def load_accepted(source_repo: str) -> list[dict[str, Any]]:
    """The first passing episode per row, in row order."""
    api = HfApi()
    names = sorted(f for f in api.list_repo_files(source_repo, repo_type="dataset")
                   if f.startswith("episodes/") and f.endswith(".jsonl"))  # fmt: skip
    by_row: dict[str, dict[str, Any]] = {}
    for name in names:
        for line in Path(hf_hub_download(source_repo, name, repo_type="dataset")).read_text("utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get("passed"):
                    by_row.setdefault(str(record["row_id"]), record)
    return [by_row[row] for row in sorted(by_row)]


def uses_removed(record: dict[str, Any]) -> bool:
    return any(str(e.get("name", "")).endswith(f"__{REMOVED}") for e in record.get("tool_events") or [])


def with_system_prompt(messages: list[dict[str, Any]], prompt: str) -> list[dict[str, Any]]:
    updated = copy.deepcopy(messages)
    if not updated or updated[0].get("role") != "system":
        raise ValueError("episode has no leading system message")
    updated[0]["content"] = prompt
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--output-repo", required=True)
    parser.add_argument("--collection", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    task = load_task(HERE / "task_v05.py")
    prompt = task.system_prompt.read_text(encoding="utf-8")
    records = load_accepted(args.source_repo)
    kept = [r for r in records if not uses_removed(r)]
    print(f"{len(records)} accepted rows in {args.source_repo}; {len(records) - len(kept)} called {REMOVED}; "
          f"{len(kept)} kept", flush=True)  # fmt: skip
    if args.dry_run:
        return

    out_dir = Path(tempfile.mkdtemp(prefix="port-v05-"))
    writer = RecordWriter(out_dir, "teacher/train", raw_root=Path(tempfile.mkdtemp(prefix="port-v05-raw-")))
    episode_keys = set(episode_record(episode_from_record_v2(kept[0], task.answer), RubricResult({}, None, False)))
    written = []
    for record in kept:
        episode = episode_from_record_v2(record, task.answer)
        episode.task = task.name
        episode.messages = with_system_prompt(episode.messages, prompt)
        episode.metadata = {**(episode.metadata or {}), "ported_from": {
            "repo": args.source_repo, "task": record.get("task"), "session_id": record.get("session_id"),
            "mcp_server_version": "0.4.39", "system_prompt": "system_prompt.txt -> system_prompt_v05.txt"}}  # fmt: skip
        result = RubricResult(scores=record["scores"], reward=record.get("reward"), passed=bool(record["passed"]),
                              metrics=record.get("metrics") or {}, errors=record.get("rubric_errors") or {},
                              mode=record.get("score_mode") or "train")  # fmt: skip
        extra = {k: v for k, v in record.items() if k not in episode_keys and k not in RESULT_KEYS}
        written.append(writer.write(episode, result, **extra))

    summary = summarize_records(written)
    dropped = len(records) - len(kept)
    summary.update(source_repo=args.source_repo, ported_to="hf-mcp-0.5.x", dropped_removed_tool=dropped)
    path = out_dir / "summaries" / "teacher" / "train.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    harness = f"{kept[0]['harness']}@{kept[0]['harness_version']}"
    publish_episodes(out_dir, args.output_repo, harness, task.name, collection=args.collection,
                     note=f"{task.name}, glm-5.3, {harness}: {len(kept)} accepted factual MCP traces ported from "
                          f"server 0.4.39 to 0.5.x (no {REMOVED}; 0.5.x system prompt)")  # fmt: skip
    print(f"DONE: {len(kept)} traces published privately to {args.output_repo}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
