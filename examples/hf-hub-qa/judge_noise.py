"""Judge noise on the open-ended judged questions: re-judge stored episodes and count verdict flips.

Re-asks the `answer_quality` judge (judged_rubrics.py) `--repeats` times for every episode of the given record files,
bypassing the verdict cache, and recomputes each episode's pass with the record's own stored scores for every other
rubric (gates, `grounded`, and the live `reference`, so today's Hub does not leak into the measurement). Reports per
file: the stored passes, the passes of each re-judgement, the per-question flip rate (questions whose verdict is not
the same across the stored judgement and every re-judgement), the spread of the judge score, the share of identical
replies, and the judge spend.

`--seed N` adds `seed` to the Gemini `generationConfig` (the judge already runs at temperature 0), to test whether a
seeded judge is deterministic. That is a rubric change if adopted, so it is never the default here.

    uv run --extra hub python examples/hf-hub-qa/judge_noise.py --repeats 3 \
        --source agent-distillation-hf/<eval-dataset>:episodes/f2/seed.jsonl [--seed 0] [--limit 5] [--output out.json]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

from agent_distill.records import episode_from_record_v2
from agent_distill.rubrics.clients import GeminiJudge
from agent_distill.rubrics.core import episode_context
from agent_distill.rubrics.judge import JudgeCache, JudgeRunner, make_judge_runner, run_judge_rubric
from agent_distill.task import load_task

HERE = Path(__file__).parent


def read_records(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def first_per_row(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for record in records:
        seen.setdefault(str(record["row_id"]), record)
    return list(seen.values())


def flip_stats(verdicts: dict[str, list[bool]]) -> dict[str, Any]:
    """Per-question verdict lists (stored first, then re-judgements) -> flip rate and pass counts per judgement."""
    rows = list(verdicts.values())
    judgements = len(rows[0]) if rows else 0
    flipped = [row_id for row_id, values in verdicts.items() if len(set(values)) > 1]
    return {
        "questions": len(rows),
        "passes_per_judgement": [sum(values[i] for values in rows) for i in range(judgements)],
        "flipped": len(flipped),
        "flip_rate": round(len(flipped) / len(rows), 4) if rows else 0.0,
        "flipped_rows": sorted(flipped),
        # pairwise disagreement between two independent judgements of the same episode
        "pairwise_disagreement": round(
            statistics.mean(
                values[i] != values[j] for values in rows for i in range(judgements) for j in range(i + 1, judgements)
            ),
            4,
        )
        if judgements > 1
        else 0.0,
    }


async def rejudge(args: argparse.Namespace) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    task = load_task(str(HERE / "judged.py"))
    from agent_distill.rescore import load_rows

    rows = load_rows(task)
    rubric = next(r for r in task.rubrics.rubrics if r.name == "answer_quality")
    base = make_judge_runner(task.judge)
    assert base is not None
    client = base.client
    if args.seed is not None:
        assert isinstance(client, GeminiJudge), "--seed needs a Gemini judge"
        client.generation_config = {"seed": args.seed}
    client.usage.budget_usd = args.budget
    semaphore = asyncio.Semaphore(args.concurrency)
    previous = json.loads(args.previous.read_text()) if args.previous else {}
    report: dict[str, Any] = {"judge": client.model, "seed": args.seed, "repeats": args.repeats, "files": {}}
    for source in args.source:
        repo, name = source.split(":", 1)
        path = hf_hub_download(repo, name, repo_type="dataset")
        records = first_per_row(read_records(path))
        records = records[: args.limit] if args.limit else records

        done = (previous.get("files", {}).get(source) or {}).get("rows", {})

        async def one(
            record: dict[str, Any], repeat: int, done: dict[str, Any] = done
        ) -> tuple[str, int, float | None, str]:
            earlier = done.get(str(record["row_id"]))
            if earlier and earlier["quality"][repeat] is not None and earlier["reply"][repeat]:
                return str(record["row_id"]), repeat, earlier["quality"][repeat], earlier["reply"][repeat]
            row = rows[str(record["row_id"])]
            episode = episode_from_record_v2(record, task.answer)
            runner = JudgeRunner(client, JudgeCache())  # a fresh in-memory cache: always a new call
            async with semaphore:
                context = episode_context(episode, row, task=task, judge=runner)
                try:
                    score, _ = await run_judge_rubric(rubric, context)
                except Exception as exc:  # unscorable, as in the stage
                    print(f"{record['row_id']} repeat {repeat}: {type(exc).__name__}: {str(exc)[:120]}")
                    score = None
            reply = next(iter(runner.cache._data.values()), "")
            return str(record["row_id"]), repeat, score, hashlib.sha256(reply.encode()).hexdigest()[:12]

        # Only questions the judge can decide are re-judged: those whose other rubrics would let them pass. The rest
        # fail whatever the judge says, so their verdict cannot flip.
        def decides(record: dict[str, Any]) -> bool:
            scores = dict(record.get("scores") or {})
            return bool(str(record.get("answer") or "").strip()) and task.rubrics.passed(
                {**scores, "answer_quality": 1.0}
            )

        judged = [record for record in records if decides(record)]
        results = await asyncio.gather(*(one(r, k) for r in judged for k in range(args.repeats)))
        by_row: dict[str, dict[str, Any]] = {}
        for record in records:
            stored = dict(record.get("scores") or {})
            by_row[str(record["row_id"])] = {
                "judged": decides(record),
                "stored_quality": stored.get("answer_quality"),
                "stored_passed": bool(record.get("passed")),
                "quality": [stored.get("answer_quality")] * args.repeats,
                "passed": [bool(record.get("passed"))] * args.repeats,
                "reply": [""] * args.repeats,
                "scores": stored,
            }
        for row_id, repeat, score, digest in results:
            entry = by_row[row_id]
            scores = {**entry["scores"], "answer_quality": score}
            entry["quality"][repeat] = score
            entry["passed"][repeat] = task.rubrics.passed(scores)
            entry["reply"][repeat] = digest
        verdicts = {row_id: [e["stored_passed"], *e["passed"]] for row_id, e in by_row.items()}
        rejudged_only = {row_id: list(e["passed"]) for row_id, e in by_row.items()}
        judged_rows = [e for e in by_row.values() if e["judged"]]
        spreads = [
            statistics.pstdev([q for q in [e["stored_quality"], *e["quality"]] if q is not None])
            for e in judged_rows
            if sum(q is not None for q in [e["stored_quality"], *e["quality"]]) > 1
        ]
        identical = sum(len(set(e["reply"])) == 1 for e in judged_rows)
        report["files"][source] = {
            "with_stored": flip_stats(verdicts),
            "rejudged_only": flip_stats(rejudged_only),
            "judge_decidable_questions": len(judged_rows),
            "stored_verdict_reproduced": sum(
                e["stored_passed"] == task.rubrics.passed(e["scores"]) for e in by_row.values()
            ),
            "quality_sd_mean_points": round(statistics.mean(spreads) * 9, 3) if spreads else None,
            "identical_replies_across_repeats": f"{identical}/{len(judged_rows)}",
            "unscorable": sum(q is None for e in judged_rows for q in e["quality"]),
            "rows": by_row,
        }
    report["judge_calls"] = client.usage.calls
    report["judge_usd"] = round(client.usage.cost_usd, 3)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", required=True, help="<dataset repo>:<episodes file>")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=None, help="add a seed to the Gemini generationConfig")
    parser.add_argument("--limit", type=int, default=0, help="first N questions only (smoke)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--budget", type=float, default=3.0, help="judge spend cap in USD")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--previous", type=Path, help="an earlier --output: keep its judgements, redo the failed ones")
    args = parser.parse_args()
    report = asyncio.run(rejudge(args))
    if args.output:
        args.output.write_text(json.dumps(report, indent=1))
    summary = {k: v for k, v in report.items() if k != "files"}
    summary["files"] = {s: {k: v for k, v in f.items() if k != "rows"} for s, f in report["files"].items()}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
