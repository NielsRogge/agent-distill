"""Recover GLM-5.3 trace episodes the strict schema rejected only because their URLs were wrapped in quotes.

In OpenCode 1.2.4's structured output, GLM-5.3 sometimes submits `"github_url": "\\"https://github.com/...\\""`: the
URL wrapped in a literal pair of double quotes. The `URLFindings` schema (strict `^https?://` pattern, the
url-extraction contract) refuses these, so the episode counts as unanswered. The check runs after the episode: the
harness answered the submission with "Structured output captured successfully." either way, so nothing the teacher
saw depends on the quotes.

This script copies a trace dataset and repairs exactly those submissions:

- a URL field whose value, stripped of surrounding whitespace, is `"<url>"` with `<url>` matching `^https?://[^\\s"]+$`
  becomes `<url>`, in the `StructuredOutput` call's arguments (what SFT trains on) and in its submit tool event;
- nothing else changes: other fields, a lone unmatched quote and any other malformed value are left as they were;
- every episode, repaired or not, is rescored with the task's unchanged rubric set (eval mode, the 20-call trace
  limit), so a repaired episode is accepted only if its URLs are right and it followed the protocol. Unrepaired
  episodes must reproduce their stored verdict exactly, or the script stops;
- a repaired record carries `metadata.answer_repair` (`kind`, the repaired `fields`, the `original_answer_error`).

Records and Pi-format sessions are written by the library's record writer (credential redaction, agent-traces
sessions) into a private dataset, added to `--collection` when created; `distill run <run.toml> --stages publish`
scans it and makes it public.

    uv run --extra hub python examples/paper-urls/repair_quoted_urls.py \\
        --source agent-distillation-hf/paper-urls-v2-glm-53-opencode-124-traces \\
        --output-dir /tmp/unquoted \\
        --output-repo agent-distillation-hf/paper-urls-v2-glm-53-unquoted-opencode-124-traces \\
        --collection agent-distillation-hf/url-extraction-6b0a9eccda28faaa08678ddb
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import re
from pathlib import Path
from typing import Any

from agent_distill.records import RecordWriter, episode_from_record_v2, read_jsonl
from agent_distill.rescore import limits_for, load_rows
from agent_distill.rubrics import episode_context
from agent_distill.task import load_task

HERE = Path(__file__).parent
FIELDS = ("github_url", "project_page_url")
SUBMIT = "StructuredOutput"
QUOTED = re.compile(r'^"(https?://[^\s"]+)"$')
REPAIR_KIND = "unquoted_urls"
# Keys `episode_record` writes itself; everything else in a stored record is a stage extra (label, attempt, ...).
OWN_KEYS = {
    "version", "task", "row_id", "harness", "harness_version", "model", "session_id", "answer", "answer_mode",
    "answer_error", "failure", "elapsed_seconds", "usage", "tool_calls", "scores", "reward", "passed", "metrics",
    "rubric_errors", "score_mode", "metadata", "tool_events", "messages",
}  # fmt: skip


def unquote_fields(answer: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The answer with every matched-quote URL field unwrapped, and the fields that changed."""
    fixed, changed = dict(answer), []
    for field in FIELDS:
        value = fixed.get(field)
        if isinstance(value, str) and (match := QUOTED.match(value.strip())):
            fixed[field] = match.group(1)
            changed.append(field)
    return fixed, changed


def repair(record: dict[str, Any], answer_model: Any) -> dict[str, Any] | None:
    """A repaired copy of a record rejected for quoted URLs (answer re-validated by the strict schema), else None."""
    if "string_pattern_mismatch" not in str(record.get("answer_error")):
        return None
    record = copy.deepcopy(record)
    calls = [call for message in record.get("messages") or [] for call in message.get("tool_calls") or []
             if call.get("function", {}).get("name") == SUBMIT]  # fmt: skip
    if not calls:
        return None
    call = calls[-1]
    submitted = json.loads(call["function"]["arguments"])
    fixed, changed = unquote_fields(submitted)
    if not changed:
        return None
    try:
        answer = answer_model.model_validate(fixed)
    except ValueError:
        return None  # still invalid after unquoting: left rejected
    call["function"]["arguments"] = json.dumps(fixed, ensure_ascii=False, separators=(",", ":"))
    for event in record.get("tool_events") or []:
        if event.get("kind") == "submit" and event.get("name") == SUBMIT and isinstance(event.get("input"), dict):
            event["input"] = unquote_fields(event["input"])[0]
    record["metadata"] = {
        **(record.get("metadata") or {}),
        "answer_repair": {"kind": REPAIR_KIND, "fields": changed, "original_answer_error": record["answer_error"]},
    }
    record["answer"] = answer.model_dump(mode="json")
    record["answer_mode"] = "native"
    record["answer_error"] = None
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Trace dataset to copy")
    parser.add_argument("--task", type=Path, default=HERE / "task_v2.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-repo", default="", help="Private dataset to upload into (default: local only)")
    parser.add_argument("--collection", default="")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    from agent_distill.stages.eval import publish

    task = load_task(args.task)
    rows = load_rows(task)
    files = sorted(f for f in HfApi().list_repo_files(args.source, repo_type="dataset")
                   if f.startswith("episodes/") and f.endswith(".jsonl"))  # fmt: skip
    counts: collections.Counter[str] = collections.Counter()
    all_records: list[dict[str, Any]] = []
    raw_dir = args.output_dir.with_name(args.output_dir.name + "-raw")  # never uploaded
    for name in files:
        prefix = name.removeprefix("episodes/").removesuffix(".jsonl")
        writer = RecordWriter(args.output_dir, prefix, raw_dir)
        if writer.episodes.exists():
            raise SystemExit(f"{writer.episodes} exists; use an empty --output-dir")
        records = read_jsonl(Path(hf_hub_download(args.source, name, repo_type="dataset")))
        limits = limits_for(task, prefix, records[0])
        for stored in records:
            fixed = repair(stored, task.answer)
            record = fixed or stored
            episode = episode_from_record_v2(record, task.answer)
            row = rows[str(record["row_id"])]
            result = task.rubrics.score(episode_context(episode, row, limits=limits, task=task), mode="eval")
            if fixed is None and (result.passed, result.reward) != (stored["passed"], stored["reward"]):
                raise SystemExit(f"row {record['row_id']}: rescoring changed an unrepaired verdict")
            extra = {key: value for key, value in record.items() if key not in OWN_KEYS}
            all_records.append(writer.write(episode, result, **extra))
            counts["episodes"] += 1
            counts["passed"] += result.passed
            if fixed is not None:
                counts["repaired"] += 1
                counts["repaired_passed"] += result.passed
            elif "string_pattern_mismatch" in str(stored.get("answer_error")):
                counts["left_rejected_malformed"] += 1
    accepted_rows = len({r["row_id"] for r in all_records if r["passed"]})
    report = {**counts, "accepted_rows": accepted_rows, "rows": len({r["row_id"] for r in all_records}),
              "source": args.source, "repair": REPAIR_KIND}  # fmt: skip
    (args.output_dir / "summaries").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summaries" / "repair.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if args.output_repo:
        harness_id = f"{all_records[0]['harness']}@{all_records[0]['harness_version']}"
        publish(args.output_dir, args.output_repo, harness_id, task.name, collection=args.collection, note=args.note)


if __name__ == "__main__":
    main()
