"""Field accuracy, tool calls and paired tests for the GLM-5.3 runs (README: "GLM-5.3 teacher" section).

Reads published evaluation records (`episodes/<label>/<split>.jsonl`) from one or more eval datasets and reports, per
model and split (test, validation, pooled), url-extraction's metrics: field accuracy (verified URL fields correct,
with a 95% paper-level bootstrap interval), exact papers (every field correct) and mean tool calls. Then paired tests on
the shared papers: correct fields per paper (bootstrap interval of the difference, sign-flip permutation p) and exact
McNemar on the exact-paper outcome.

    uv run --extra hub python examples/paper-urls/analyze_glm53.py \
        teacher=agent-distillation-hf/paper-urls-glm-53-opencode-124-eval:teacher \
        base=agent-distillation-hf/qwen35-4b-paper-urls-glm-53-opencode-124-eval:base ... \
        --pairs sft:base grpo:base grpo:glm52-grpo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent_distill.records import mcnemar_exact
from agent_distill.stats import bootstrap_ci, paired_test

FIELDS = ("github", "project_page")


def load(repo: str, label: str, split: str) -> dict[str, dict[str, Any]]:
    """row_id -> first-attempt record of `label` on `split`."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, f"episodes/{label}/{split}.jsonl", repo_type="dataset")
    rows: dict[str, dict[str, Any]] = {}
    with open(path) as handle:
        for line in handle:
            record = json.loads(line)
            row = str(record["row_id"])
            if row not in rows or (record.get("attempt") or 1) < (rows[row].get("attempt") or 1):
                rows[row] = record
    return rows


def per_paper(record: dict[str, Any]) -> tuple[float, float]:
    """(correct fields, scored fields) of one episode."""
    metrics = record.get("metrics") or {}
    return (
        sum(metrics.get(f"url_correctness/{f}_correct", 0.0) for f in FIELDS),
        sum(metrics.get(f"url_correctness/{f}_scored", 0.0) for f in FIELDS),
    )


def unquote_rescored(records: dict[str, dict[str, Any]], dataset: str, split: str) -> dict[str, dict[str, Any]]:
    """Diagnostic only (never the headline number): rescore answers the strict schema rejected because a URL was
    wrapped in quotes (`'"https://..."'`, GLM-5.3's habit in OpenCode 1.2.4's structured output), with the quotes
    stripped, through the task's own field verifier. Other records are returned unchanged."""
    from datasets import load_dataset
    from pydantic import ValidationError

    from agent_distill.task import task_module

    here = Path(__file__).parent
    rubrics, schema = task_module(here, "rubrics"), task_module(here, "schema")
    rows = {str(row["paper_id"]): row for row in load_dataset(dataset, split=split)}
    out = {}
    for key, record in records.items():
        if "string_pattern_mismatch" not in str(record.get("answer_error")):
            out[key] = record
            continue
        calls = [call for m in record.get("messages") or [] for call in m.get("tool_calls") or []
                 if call.get("function", {}).get("name") == "StructuredOutput"]  # fmt: skip
        try:
            raw = json.loads(calls[-1]["function"]["arguments"])
            for field in ("github_url", "project_page_url"):
                if isinstance(raw.get(field), str):
                    raw[field] = raw[field].strip().strip('"').strip("'")
            answer = schema.URLFindings.model_validate(raw)
        except (IndexError, KeyError, json.JSONDecodeError, ValidationError):
            out[key] = record
            continue
        fields = rubrics.verify_fields(rows[str(record["row_id"])], answer)
        metrics = {f"url_correctness/{f}_correct": float(v) for f, v in fields.items() if v is not None}
        metrics |= {f"url_correctness/{f}_scored": 1.0 for f, v in fields.items() if v is not None}
        out[key] = {**record, "metrics": metrics, "unquoted": True}
    return out


def describe(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    correct = {row: per_paper(r)[0] for row, r in records.items()}
    scored = sum(per_paper(r)[1] for r in records.values())
    fields_per_paper = scored / len(records)
    mean, low, high = bootstrap_ci(correct.values())
    exact = sum(per_paper(r)[0] == per_paper(r)[1] for r in records.values())
    calls = sum(r.get("tool_calls") or 0 for r in records.values()) / len(records)
    leaks = sum(bool((r.get("metadata") or {}).get("reasoning_leak")) for r in records.values())
    failures = [str(r.get("failure") or "") for r in records.values()]
    seconds = sum(r.get("elapsed_seconds") or 0.0 for r in records.values()) / len(records)
    return {"papers": len(records), "fields": scored, "accuracy": mean / fields_per_paper,
            "ci": (low / fields_per_paper, high / fields_per_paper), "exact": exact, "calls": calls,
            "passed": sum(bool(r.get("passed")) for r in records.values()), "leaks": leaks,
            "timeouts": sum("timed out" in f for f in failures),
            "call_limit": sum("tool-call limit" in f for f in failures), "seconds": seconds}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", help="NAME=REPO:LABEL")
    parser.add_argument("--pairs", nargs="*", default=[], help="A:B pairs to test (A minus B)")
    parser.add_argument(
        "--unquote",
        nargs="*",
        default=[],
        metavar="NAME=DATASET",
        help="Also report NAME rescored with quoted URLs unquoted (diagnostic), as NAME-unquoted",
    )
    parser.add_argument("--splits", nargs="+", default=["test", "validation"], help="e.g. test_hard (v2 runs)")
    args = parser.parse_args()
    splits = tuple(args.splits)
    shown = (*splits, "pooled") if len(splits) > 1 else splits
    data: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for source in args.sources:
        name, _, spec = source.partition("=")
        repo, _, label = spec.rpartition(":")
        data[name] = {split: load(repo, label, split) for split in splits}
        pooled = {f"{split}/{row}": r for split in splits for row, r in data[name][split].items()}
        data[name]["pooled"] = pooled
    for item in args.unquote:
        name, _, dataset = item.partition("=")
        data[f"{name}-unquoted"] = {split: unquote_rescored(data[name][split], dataset, split) for split in splits}
        data[f"{name}-unquoted"]["pooled"] = {f"{split}/{row}": r for split in splits
                                              for row, r in data[f"{name}-unquoted"][split].items()}  # fmt: skip
    print("| Model | Split | Papers | Fields | Field accuracy (95% CI) | Exact | Passed | Tool calls | Timeouts | "
          "Call limit | Seconds | Leaks |")  # fmt: skip
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, splits in data.items():
        for split in shown:
            d = describe(splits[split])
            print(f"| {name} | {split} | {d['papers']} | {d['fields']:.0f} | {100 * d['accuracy']:.1f}% "
                  f"({100 * d['ci'][0]:.1f}-{100 * d['ci'][1]:.1f}) | {d['exact']} | {d['passed']} | "
                  f"{d['calls']:.1f} | {d['timeouts']} | {d['call_limit']} | {d['seconds']:.0f} | "
                  f"{d['leaks']} |")  # fmt: skip
    if args.pairs:
        print("\n| A vs B | Split | Papers | Field acc. A / B | Diff (fields/paper, 95% CI) | Papers A+/B+ | "
              "Perm. p | Exact A-only/B-only | McNemar p |")  # fmt: skip
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for pair in args.pairs:
        a, _, b = pair.partition(":")
        for split in shown:
            ra, rb = data[a][split], data[b][split]
            test = paired_test({k: per_paper(r)[0] for k, r in ra.items()}, {k: per_paper(r)[0] for k, r in rb.items()})
            shared = sorted(set(ra) & set(rb))
            scored = sum(per_paper(ra[k])[1] for k in shared)
            acc_a = sum(per_paper(ra[k])[0] for k in shared) / scored
            acc_b = sum(per_paper(rb[k])[0] for k in shared) / scored
            ex_a = {k: per_paper(ra[k])[0] == per_paper(ra[k])[1] for k in shared}
            ex_b = {k: per_paper(rb[k])[0] == per_paper(rb[k])[1] for k in shared}
            only_a = sum(ex_a[k] and not ex_b[k] for k in shared)
            only_b = sum(ex_b[k] and not ex_a[k] for k in shared)
            low, high = test["diff_ci"]
            print(f"| {a} vs {b} | {split} | {len(shared)} | {100 * acc_a:.1f}% / {100 * acc_b:.1f}% | "
                  f"{test['diff']:+.3f} ({low:+.3f} to {high:+.3f}) | {test['wins']}/{test['losses']} | "
                  f"{test['permutation_p']:.3g} | {only_a}/{only_b} | "
                  f"{mcnemar_exact(only_a, only_b):.3g} |")  # fmt: skip


if __name__ == "__main__":
    main()
