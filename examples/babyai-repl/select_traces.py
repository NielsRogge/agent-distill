"""Select teacher traces for SFT: the first record per row that passed (solved and clean) with efficiency >= 0.5,
computed-step share >= 0.5 (the actions come from code, not from literal action lists) and at most one Python error.

Usage: select_traces.py <out.jsonl> <records.jsonl> [more...]   Prints the per-level counts and the drop reasons."""

import json
import sys
from collections import Counter

MIN_EFFICIENCY = 0.5
MIN_COMPUTED = 0.5
MAX_ERRORS = 1

out, inputs = sys.argv[1], sys.argv[2:]
seen, kept, levels, why = set(), [], Counter(), Counter()
for path in inputs:
    for line in open(path):
        record = json.loads(line)
        if record["row_id"] in seen or not record.get("passed"):
            continue
        scores = record.get("scores") or {}
        if (scores.get("efficiency") or 0) < MIN_EFFICIENCY:
            why["efficiency"] += 1
        elif (scores.get("computed_step_share") or 0) < MIN_COMPUTED:
            why["computed share"] += 1
        elif (scores.get("py_errors") or 0) > MAX_ERRORS:
            why["errors"] += 1
        else:
            seen.add(record["row_id"])
            kept.append(record)
            levels[record["row_id"].rsplit("-", 2)[0]] += 1
with open(out, "w") as handle:
    for record in kept:
        handle.write(json.dumps(record) + "\n")
print(f"kept {len(kept)} traces -> {out}")
print("per level:", dict(sorted(levels.items())))
print("passed but dropped (first reason):", dict(why))
