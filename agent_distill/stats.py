"""Statistics for evaluations with repeated episodes per question (`[eval] attempts`).

A model's score on a question set is the mean over questions of its per-question pass rate (passes / attempts), so
the questions are the sampling unit: confidence intervals bootstrap questions, and two models are compared on the
same questions with paired tests on per-question differences.

- `pass_rates`: per-question pass rate from episode records (every attempt, or the first `attempts` of each row).
- `bootstrap_ci`: mean and percentile interval of per-question values, resampling questions.
- `paired_test`: mean difference of two models over shared questions with a paired bootstrap interval, a sign-flip
  permutation p-value (exact when few questions differ) and a sign test (questions won / lost, exact binomial).
- `min_detectable_difference`: the smallest true mean difference a paired comparison detects at the given power,
  from the observed spread of per-question differences (normal approximation).
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


def _binomial_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def pass_rates(records: Iterable[Mapping[str, Any]], *, attempts: int | None = None) -> dict[str, float]:
    """row id -> passes / episodes over the row's records, in attempt order (the first `attempts` of each row)."""
    rows: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    for index, record in enumerate(records):
        attempt = int(record.get("attempt") or 0) or index + 1
        rows[str(record["row_id"])].append((attempt, bool(record.get("passed"))))
    out = {}
    for row_id, values in rows.items():
        values.sort(key=lambda item: item[0])
        kept = values[:attempts] if attempts else values
        out[row_id] = sum(passed for _, passed in kept) / len(kept)
    return out


def bootstrap_ci(
    values: Iterable[float], *, n: int = 10000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, low, high): the mean of `values` and its percentile bootstrap interval, resampling the values."""
    data = list(values)
    if not data:
        raise ValueError("no values")
    rng = random.Random(seed)
    size = len(data)
    means = sorted(sum(rng.choice(data) for _ in range(size)) / size for _ in range(n))
    alpha = (1 - level) / 2
    low = means[math.floor(alpha * (n - 1))]
    high = means[math.ceil((1 - alpha) * (n - 1))]
    return sum(data) / size, low, high


def paired_test(
    a: Mapping[str, float],
    b: Mapping[str, float],
    *,
    n: int = 20000,
    level: float = 0.95,
    seed: int = 0,
    exact_below: int = 20,
) -> dict[str, Any]:
    """Compare per-question values of two models on their shared questions.

    `diff` is mean(a) - mean(b) over the shared questions (in questions: `diff * questions`), with a paired bootstrap
    interval. `permutation_p` is two-sided: each question's difference keeps its size and gets a random sign (exact
    enumeration when at most `exact_below` questions differ). `sign_p` is the exact two-sided binomial test of the
    questions where a scores higher (`wins`) against those where b does (`losses`); with one attempt per question it
    equals the exact McNemar test.
    """
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("no shared questions")
    diffs = [a[q] - b[q] for q in shared]
    observed = sum(diffs) / len(diffs)
    nonzero = [d for d in diffs if d != 0]
    tolerance = 1e-12
    if not nonzero:
        permutation_p = 1.0
    elif len(nonzero) <= exact_below:
        total = 0
        extreme = 0
        for signs in itertools.product((1, -1), repeat=len(nonzero)):
            total += 1
            if abs(sum(s * d for s, d in zip(signs, nonzero, strict=True))) >= abs(sum(nonzero)) - tolerance:
                extreme += 1
        permutation_p = extreme / total
    else:
        rng = random.Random(seed)
        target = abs(sum(nonzero)) - tolerance
        extreme = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nonzero)) >= target for _ in range(n))
        permutation_p = (extreme + 1) / (n + 1)
    _, low, high = bootstrap_ci(diffs, n=min(n, 10000), level=level, seed=seed)
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    return {
        "questions": len(shared),
        "mean_a": sum(a[q] for q in shared) / len(shared),
        "mean_b": sum(b[q] for q in shared) / len(shared),
        "diff": observed,
        "diff_ci": (low, high),
        "diff_sd": statistics.pstdev(diffs) if len(diffs) > 1 else 0.0,
        "permutation_p": permutation_p,
        "wins": wins,
        "losses": losses,
        "sign_p": _binomial_two_sided(wins, losses),
    }


def min_detectable_difference(diff_sd: float, questions: int, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """The smallest true mean per-question difference a two-sided paired test at `alpha` detects with `power`, given
    the standard deviation of per-question differences (normal approximation): (z_{1-alpha/2} + z_power) * sd / sqrt(n).
    Multiply by `questions` for the difference in questions passed."""
    if questions <= 0:
        raise ValueError("questions must be positive")
    normal = statistics.NormalDist()
    return (normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)) * diff_sd / math.sqrt(questions)


__all__ = ["bootstrap_ci", "min_detectable_difference", "paired_test", "pass_rates"]
