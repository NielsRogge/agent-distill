"""Compare models on the judged open-ended questions with repeated episodes per question (`[eval] attempts`).

Reads `episodes/<label>/<split>.jsonl` of an eval dataset for each label and split. Each model's score is its mean
per-question pass rate (passes / attempts), reported with a 95% bootstrap interval over questions, per split and over
all splits together; `attempt1` repeats it with the first attempt only (the single-run number earlier tables report).
Every pair of models is compared on the shared questions (agent_distill.stats.paired_test: mean difference with a
paired bootstrap interval, sign-flip permutation and sign-test p-values), with the minimum difference a paired test
detects at 80% power from the observed spread of per-question differences, here and at the 51 seed questions alone.
`agent_noise` is the share of questions on which a model's attempts disagree. Prints a JSON report.

    uv run --extra hub python examples/hf-hub-qa/analyze_repeated.py \
        --dataset agent-distillation-hf/<eval dataset> --labels f2 mixed-397b recipe-a --splits seed test

A label written `label@org/dataset` is read from that eval dataset instead of `--dataset`, so models evaluated in
different runs (e.g. another student family) can be compared on the same questions; it keeps its full name in the
report.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

from agent_distill.stats import bootstrap_ci, min_detectable_difference, paired_test, pass_rates


def load(dataset: str, label: str, split: str, local: Path | None = None) -> list[dict[str, Any]]:
    name = f"episodes/{label}/{split}.jsonl"
    if local:
        path = local / name
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(dataset, name, repo_type="dataset"))
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def describe(rates: dict[str, float]) -> dict[str, Any]:
    mean, low, high = bootstrap_ci(rates.values())
    return {"questions": len(rates), "mean": round(mean, 4), "ci95": [round(low, 4), round(high, 4)],
            "expected_passes": round(mean * len(rates), 1)}  # fmt: skip


def compare(a: dict[str, float], b: dict[str, float], seed_questions: int) -> dict[str, Any]:
    test = paired_test(a, b)
    n = test["questions"]
    mdd = min_detectable_difference(test["diff_sd"], n) if test["diff_sd"] else 0.0
    mdd_seed = min_detectable_difference(test["diff_sd"], seed_questions) if test["diff_sd"] else 0.0
    return {
        "questions": n,
        "diff": round(test["diff"], 4),
        "diff_questions": round(test["diff"] * n, 1),
        "diff_ci95": [round(v, 4) for v in test["diff_ci"]],
        "permutation_p": round(test["permutation_p"], 4),
        "wins_losses": [test["wins"], test["losses"]],
        "sign_p": round(test["sign_p"], 4),
        "min_detectable_diff": round(mdd, 4),
        "min_detectable_diff_questions": round(mdd * n, 1),
        f"min_detectable_diff_at_{seed_questions}": round(mdd_seed, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="eval dataset with episodes/<label>/<split>.jsonl")
    # a label may be `label@org/dataset` to read it from another eval dataset
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", default=["seed", "test"])
    parser.add_argument("--attempts", type=int, default=0, help="use the first N attempts per question (0: all)")
    parser.add_argument("--seed-questions", type=int, default=51)
    parser.add_argument("--local", type=Path, help="read episodes from this folder instead of the Hub")
    # e.g. "provider error: 429": an API teacher's rate-limited episodes are an infrastructure failure, not the model's;
    # the traces stage records them and then re-runs the same attempt, so both records would count otherwise
    parser.add_argument("--drop-failure", action="append", default=[],
                        help="drop episodes whose failure contains this text (repeatable)")  # fmt: skip
    args = parser.parse_args()

    rates: dict[str, dict[str, dict[str, float]]] = {}  # scope -> label -> row -> rate
    first: dict[str, dict[str, dict[str, float]]] = {}
    noise: dict[str, dict[str, Any]] = {}
    dropped_counts: dict[str, dict[str, int]] = {}  # label -> split -> episodes dropped by --drop-failure
    for label in args.labels:
        every: dict[str, float] = {}
        every_first: dict[str, float] = {}
        disagree = 0
        multi = 0
        for split in args.splits:
            name, _, dataset = label.partition("@")
            records = load(dataset or args.dataset, name, split, None if dataset else args.local)
            dropped = [r for r in records if any(t in str(r.get("failure") or "") for t in args.drop_failure)]
            if dropped:
                records = [r for r in records if r not in dropped]
                dropped_counts.setdefault(label, {})[split] = len(dropped)
            split_rates = pass_rates(records, attempts=args.attempts or None)
            split_first = pass_rates(records, attempts=1)
            rates.setdefault(split, {})[label] = {f"{split}/{k}": v for k, v in split_rates.items()}
            first.setdefault(split, {})[label] = {f"{split}/{k}": v for k, v in split_first.items()}
            every.update(rates[split][label])
            every_first.update(first[split][label])
            counts: dict[str, int] = {}
            for record in records:
                counts[str(record["row_id"])] = counts.get(str(record["row_id"]), 0) + 1
            multi += sum(c > 1 for c in counts.values())
            disagree += sum(0 < r < 1 for r in split_rates.values())
        rates.setdefault("all", {})[label] = every
        first.setdefault("all", {})[label] = every_first
        noise[label] = {"questions_with_repeats": multi, "attempts_disagree": disagree,
                        "share": round(disagree / multi, 4) if multi else None}  # fmt: skip

    report: dict[str, Any] = {"dataset": args.dataset, "agent_noise": noise, "scopes": {}}
    if args.drop_failure:
        report["dropped"] = {"failure_contains": args.drop_failure, "episodes": dropped_counts}
    for scope, by_label in rates.items():
        report["scopes"][scope] = {
            "models": {label: describe(values) for label, values in by_label.items()},
            "attempt1": {label: describe(values) for label, values in first[scope].items()},
            "paired": {
                f"{a} vs {b}": compare(by_label[a], by_label[b], args.seed_questions)
                for a, b in itertools.combinations(args.labels, 2)
            },
            "paired_attempt1": {
                f"{a} vs {b}": compare(first[scope][a], first[scope][b], args.seed_questions)
                for a, b in itertools.combinations(args.labels, 2)
            },
        }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
