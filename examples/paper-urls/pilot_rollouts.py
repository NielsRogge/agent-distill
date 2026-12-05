"""Compare GRPO runs from their rollout summaries (the `[rollout] {...}` lines `stages.grpo` logs, one per rollout).

Each rollout's summary holds its row id, train reward, scores, tool calls and seconds, never its trajectory, and why it
was dropped (an infrastructure failure, e.g. an upstream model error) when it was not trained on. Reports, per run and
per window of consecutive trained rollouts (in completion order), field accuracy (`url_correctness`), the fully-correct
rate, mean tool calls, call-limit hits and seconds, plus the dropped count: what the call-economy weight pilot compares.

    hf jobs logs --namespace huggingface JOB_ID > w20.log
    uv run python examples/paper-urls/pilot_rollouts.py w20=w20.log w40=w40.log --windows 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MARK = "[rollout] "


def read(path: Path) -> list[dict[str, Any]]:
    """Every summary in a job log. Rollouts finish in parallel threads, so another thread's output can land on the same
    line: decode the one JSON object after each marker and skip a summary another write cut through (counted)."""
    decoder, rollouts, mangled = json.JSONDecoder(), [], 0
    for line in path.read_text(errors="replace").splitlines():
        for chunk in line.split(MARK)[1:]:
            try:
                rollouts.append(decoder.raw_decode(chunk.lstrip())[0])
            except json.JSONDecodeError:
                mangled += 1
    if mangled:
        print(f"{path}: skipped {mangled} interleaved summaries")
    return rollouts


def summarize(rollouts: list[dict[str, Any]]) -> dict[str, float]:
    scored = [r for r in rollouts if (r.get("scores") or {}).get("url_correctness") is not None]
    n = max(1, len(scored))
    return {
        "rollouts": len(rollouts),
        "accuracy": sum(r["scores"]["url_correctness"] for r in scored) / n,
        "all_correct": sum((r["scores"].get("all_fields_correct") or 0.0) for r in scored) / n,
        "passed": sum(bool(r.get("passed")) for r in scored) / n,
        "calls": sum(r["tool_calls"] for r in scored) / n,
        "call_limit": sum(r["tool_calls"] >= 15 for r in scored) / n,
        "seconds": sum(r.get("seconds") or 0.0 for r in scored) / n,
        # GRPO rollouts run with tool_choice "auto" (stages.grpo.UnconstrainedToolChoice), evaluation with OpenCode's
        # forced choice: the policy may end with a JSON message instead of calling StructuredOutput. OpenCode reports
        # "did not produce structured output"; the reader still recovers a JSON answer (answer_mode "final_json"), and
        # the skipped StructuredOutput call is one tool call fewer.
        "prose": sum("structured output" in (r.get("failure") or "") for r in scored) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="NAME=LOGFILE")
    parser.add_argument("--windows", type=int, default=3, help="Consecutive windows of rollouts per run")
    args = parser.parse_args()
    print("| Run | Window | Rollouts | Field acc. | All correct | Passed | Prose answer | Tool calls | Call limit | "
          "Seconds |")  # fmt: skip
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in args.logs:
        name, _, path = item.partition("=")
        everything = read(Path(path))
        rollouts = [r for r in everything if not r.get("dropped")]
        print(f"| {name} | dropped | {len(everything) - len(rollouts)} | | | | | | | |")
        size = max(1, -(-len(rollouts) // args.windows))
        chunks = [("all", rollouts)] + [
            (f"{i + 1}/{args.windows}", rollouts[i * size : (i + 1) * size]) for i in range(args.windows)
        ]
        for label, chunk in chunks:
            if not chunk:
                continue
            s = summarize(chunk)
            print(f"| {name} | {label} | {s['rollouts']} | {100 * s['accuracy']:.1f}% | "
                  f"{100 * s['all_correct']:.1f}% | {100 * s['passed']:.1f}% | {100 * s['prose']:.1f}% | "
                  f"{s['calls']:.1f} | "
                  f"{100 * s['call_limit']:.1f}% | {s['seconds']:.0f} |")  # fmt: skip


if __name__ == "__main__":
    main()
