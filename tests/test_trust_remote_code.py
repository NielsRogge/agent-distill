"""Custom model code (`trust_remote_code`) runs only for student profiles that opt in at a pinned revision."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agent_distill.config import Student, available_profiles, load_profile

STAGES = Path(__file__).resolve().parents[1] / "agent_distill" / "stages"


def test_opt_in_requires_a_pinned_revision():
    with pytest.raises(ValueError, match="pinned `revision`"):
        Student(name="x", model="org/model", trust_remote_code=True)
    assert Student(name="x", model="org/model", revision="abc", trust_remote_code=True).trust_remote_code
    assert not Student(name="x", model="org/model").trust_remote_code


def test_only_lfm3_profiles_opt_in():
    opted = {name for name in available_profiles("students") if load_profile("students", name).trust_remote_code}
    assert opted == {"lfm3-1.7b", "lfm3-1.7b-nothink"}
    for name in opted:
        student = load_profile("students", name)
        assert student.revision and "--trust-remote-code" in student.serve.vllm_extra_args  # serving agrees


def test_no_stage_hardcodes_trust_remote_code():
    for path in STAGES.glob("*.py"):
        source = path.read_text()
        assert not re.search(r"trust_remote_code[\"']?\s*[=:]\s*True", source), path.name
