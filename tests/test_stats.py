from __future__ import annotations

import math

import pytest

from agent_distill.records import mcnemar_exact
from agent_distill.stats import bootstrap_ci, min_detectable_difference, paired_test, pass_rates


def test_pass_rates_average_attempts_and_can_keep_the_first():
    records = [
        {"row_id": "a", "attempt": 2, "passed": False},
        {"row_id": "a", "attempt": 1, "passed": True},
        {"row_id": "a", "attempt": 3, "passed": True},
        {"row_id": "b", "attempt": 1, "passed": False},
    ]
    assert pass_rates(records) == {"a": pytest.approx(2 / 3), "b": 0.0}
    assert pass_rates(records, attempts=1) == {"a": 1.0, "b": 0.0}  # attempt order, not file order
    assert pass_rates(records, attempts=2) == {"a": 0.5, "b": 0.0}


def test_bootstrap_ci_is_seeded_and_brackets_the_mean():
    values = [1.0] * 30 + [0.0] * 20
    mean, low, high = bootstrap_ci(values, n=4000, seed=1)
    assert mean == pytest.approx(0.6)
    assert low < 0.6 < high
    assert (low, high) == bootstrap_ci(values, n=4000, seed=1)[1:]
    # about +-1.96 * sqrt(0.6 * 0.4 / 50) = +-0.136
    assert high - low == pytest.approx(2 * 1.96 * math.sqrt(0.24 / 50), abs=0.03)
    assert bootstrap_ci([0.5] * 10, n=100) == (0.5, 0.5, 0.5)


def test_paired_test_sign_test_matches_mcnemar_with_one_attempt():
    a = {f"q{i}": float(i < 38) for i in range(51)}
    b = {f"q{i}": float(i < 30 or 38 <= i < 44) for i in range(51)}  # 8 rows only a passes, 6 only b
    result = paired_test(a, b, n=4000)
    wins = sum(a[q] > b[q] for q in a)
    losses = sum(a[q] < b[q] for q in a)
    assert (result["wins"], result["losses"]) == (wins, losses)
    assert result["sign_p"] == pytest.approx(mcnemar_exact(wins, losses))
    assert result["diff"] == pytest.approx((sum(a.values()) - sum(b.values())) / 51)
    assert result["diff_ci"][0] <= result["diff"] <= result["diff_ci"][1]


def test_paired_permutation_exact_and_sampled_agree():
    # 6 questions differ by +1, 2 by -1: exact two-sided sign-flip p = P(|sum| >= 4) over 2^8 sign patterns
    a = {f"q{i}": 1.0 for i in range(6)} | {"q6": 0.0, "q7": 0.0} | {f"s{i}": 1.0 for i in range(10)}
    b = {f"q{i}": 0.0 for i in range(6)} | {"q6": 1.0, "q7": 1.0} | {f"s{i}": 1.0 for i in range(10)}
    exact = paired_test(a, b)["permutation_p"]
    expected = sum(math.comb(8, k) for k in range(9) if abs(2 * k - 8) >= 4) / 2**8
    assert exact == pytest.approx(expected)
    sampled = paired_test(a, b, exact_below=0, n=20000, seed=3)["permutation_p"]
    assert sampled == pytest.approx(exact, abs=0.02)


def test_paired_test_handles_fractional_rates_and_ties():
    a = {"q1": 1.0, "q2": 0.5, "q3": 0.5}
    b = {"q1": 0.5, "q2": 0.5, "q3": 0.0, "only_b": 1.0}
    result = paired_test(a, b)
    assert result["questions"] == 3 and (result["wins"], result["losses"]) == (2, 0)
    assert result["diff"] == pytest.approx(1 / 3)
    assert result["permutation_p"] == pytest.approx(0.5)  # 2 nonzero equal differences: 2 of 4 patterns extreme
    same = paired_test(a, a)
    assert same["permutation_p"] == 1.0 and same["sign_p"] == 1.0 and same["diff"] == 0.0


def test_min_detectable_difference():
    # sd 0.5 over 51 questions: (1.96 + 0.8416) * 0.5 / sqrt(51) = 0.196 (about 10 questions)
    mdd = min_detectable_difference(0.5, 51)
    assert mdd == pytest.approx(2.8016 * 0.5 / math.sqrt(51), rel=1e-3)
    assert min_detectable_difference(0.5, 204) == pytest.approx(mdd / 2)
    with pytest.raises(ValueError):
        min_detectable_difference(0.5, 0)
