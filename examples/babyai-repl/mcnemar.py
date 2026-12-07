"""Paired comparison of two babyai-repl evaluations on the same rows: per-level solved counts, discordant pairs and
the exact two-sided McNemar p-value (binomial on the discordant pairs), plus the Gate B verdict (p < 0.05 and >= 15
points).

Usage: mcnemar.py <a.jsonl> <b.jsonl> [label_a label_b]   (first record per row; `passed` = solved and clean)."""

import json
import sys
from collections import defaultdict
from math import comb


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out.setdefault(r["row_id"], bool(r.get("passed")))
    return out


def exact_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


a, b = load(sys.argv[1]), load(sys.argv[2])
la, lb = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("A", "B")
levels = defaultdict(list)
for row in sorted(set(a) & set(b)):
    levels[row.rsplit("-", 2)[0]].append((a[row], b[row]))
missing = len(set(a) ^ set(b))
print(f"| level | n | {la} | {lb} | delta pts | {lb} only | {la} only | McNemar p | Gate B |")
print("|---|---|---|---|---|---|---|---|---|")
tot = [0, 0, 0, 0, 0]
for level, pairs in sorted(levels.items()):
    n = len(pairs)
    sa, sb = sum(x for x, _ in pairs), sum(y for _, y in pairs)
    only_b = sum(1 for x, y in pairs if y and not x)
    only_a = sum(1 for x, y in pairs if x and not y)
    p = exact_p(only_b, only_a)
    delta = 100 * (sb - sa) / n
    gate = "pass" if p < 0.05 and delta >= 15 else "-"
    print(f"| {level} | {n} | {sa} | {sb} | {delta:+.0f} | {only_b} | {only_a} | {p:.2g} | {gate} |")
    for i, v in enumerate((n, sa, sb, only_b, only_a)):
        tot[i] += v
n, sa, sb, only_b, only_a = tot
delta, p_all = 100 * (sb - sa) / max(1, n), exact_p(only_b, only_a)
print(f"| **all** | {n} | {sa} | {sb} | {delta:+.0f} | {only_b} | {only_a} | {p_all:.2g} | |")
if missing:
    print(f"\n({missing} rows in only one run were left out)")
