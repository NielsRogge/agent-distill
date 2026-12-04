"""Failure breakdown and tool calls per episode for repeated judged evaluations (`[eval] attempts`), next to
`analyze_repeated.py`'s pass rates. Every episode counts (all attempts); a failed episode can miss several bars at once
(`analyze_inkling_judged.reasons`: judge quality, grounded gate, reference miss, call limit, timeout, ...). Prints JSON.

    uv run python examples/hf-hub-qa/failures_repeated.py --local <folder with episodes/<label>/<split>.jsonl> \
        --labels base teacher mixed-27b --splits seed test
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_inkling_judged import reasons


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [r.get("tool_calls") or 0 for r in records]
    failed = [r for r in records if not r.get("passed")]
    counts: collections.Counter[str] = collections.Counter()
    for record in failed:
        # one count per reason family; the weakest judge criterion is folded into "judge quality"
        counts.update({reason.split(" (", 1)[0] for reason in reasons(record)})
    return {
        "episodes": len(records),
        "passed": len(records) - len(failed),
        "failed": len(failed),
        "tool_calls_mean": round(statistics.mean(calls), 2) if calls else None,
        "tool_calls_median": statistics.median(calls) if calls else None,
        "failure_reasons": dict(counts.most_common()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", default=["seed", "test"])
    args = parser.parse_args()

    report: dict[str, Any] = {}
    for label in args.labels:
        every: list[dict[str, Any]] = []
        report[label] = {}
        for split in args.splits:
            path = args.local / "episodes" / label / f"{split}.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            report[label][split] = summarize(records)
            every += records
        report[label]["all"] = summarize(every)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
