"""Behaviour and paired comparison of the OPD student against its starting student (`run-opd-27b.toml`).

For each label: passes (first record per question and attempt), tool calls (mean, median), call-limit failures, skill
reads, `hf` errors and thinking words per assistant turn. With two labels, the factual split gets an exact McNemar test
(first attempt), and the open-ended splits the paired tests of `analyze_repeated.py`.

    uv run --extra hub python examples/hf-hub-qa/analyze_opd.py \
        --dataset agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-pi-160-eval --splits test --limit 15
    uv run --extra hub python examples/hf-hub-qa/analyze_opd.py \
        --dataset agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-judged-repeated-pi-160-eval \
        --splits seed test --limit 20
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from agent_distill.stats import _binomial_two_sided


def load(dataset: str, label: str, split: str, local: Path | None = None) -> list[dict[str, Any]]:
    name = f"episodes/{label}/{split}.jsonl"
    if local:
        path = local / name
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(dataset, name, repo_type="dataset"))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The first record of each (question, attempt)."""
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    for record in records:
        seen.setdefault((str(record["row_id"]), int(record.get("attempt") or 1)), record)
    return list(seen.values())


def think_words(record: dict[str, Any]) -> tuple[int, int]:
    turns = [m for m in record.get("messages") or [] if m.get("role") == "assistant"]
    return sum(len(str(m.get("reasoning_content") or "").split()) for m in turns), len(turns)


def behaviour(records: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    calls = [int(r.get("tool_calls") or 0) for r in records]
    words, turns = zip(*(think_words(r) for r in records), strict=True) if records else ((), ())
    failures = Counter(str(r.get("failure")).split(":")[0] for r in records if r.get("failure"))
    return {
        "episodes": len(records),
        "passed": sum(1 for r in records if r.get("passed")),
        "calls_mean": round(statistics.mean(calls), 2) if calls else None,
        "calls_median": statistics.median(calls) if calls else None,
        "call_limit_hits": sum(1 for c in calls if c >= limit),
        "read_skill": sum(1 for r in records if (r.get("scores") or {}).get("read_skill")),
        "hf_errors_mean": round(
            statistics.mean(float((r.get("scores") or {}).get("hf_errors") or 0) for r in records), 3
        ),
        "think_words_per_turn": round(sum(words) / max(1, sum(turns)), 1),
        "failures": dict(failures),
    }


def mcnemar(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    first = {str(r["row_id"]): bool(r.get("passed")) for r in a if int(r.get("attempt") or 1) == 1}
    other = {str(r["row_id"]): bool(r.get("passed")) for r in b if int(r.get("attempt") or 1) == 1}
    shared = sorted(set(first) & set(other))
    wins = sum(1 for q in shared if first[q] and not other[q])
    losses = sum(1 for q in shared if other[q] and not first[q])
    return {"questions": len(shared), "only_first": wins, "only_second": losses,
            "p": round(_binomial_two_sided(wins, losses), 4)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--labels", nargs="+", default=["opd", "start44"])
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--limit", type=int, default=15, help="the episodes' tool-call limit")
    parser.add_argument("--local", type=Path, help="read episodes from this folder instead of the Hub")
    args = parser.parse_args()
    report: dict[str, Any] = {}
    data = {(label, split): first_records(load(args.dataset, label, split, args.local)) for label in args.labels
            for split in args.splits}  # fmt: skip
    for label in args.labels:
        merged = [r for split in args.splits for r in data[(label, split)]]
        report[label] = {split: behaviour(data[(label, split)], args.limit) for split in args.splits}
        report[label]["all"] = behaviour(merged, args.limit)
    if len(args.labels) == 2:
        a, b = args.labels
        report["mcnemar_attempt1"] = {split: mcnemar(data[(a, split)], data[(b, split)]) for split in args.splits}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
