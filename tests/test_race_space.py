"""spaces/race: its configuration comes from the run configs and profiles, its endpoint serves the student exactly
as the `eval` stage does, and both harnesses' live events become the same rows (CPU only, no network)."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

RACE = Path(__file__).resolve().parent.parent / "spaces" / "race"
sys.path.insert(0, str(RACE))

import config as race_config  # noqa: E402
import live  # noqa: E402
import record  # noqa: E402

from agent_distill.config import load_run  # noqa: E402
from agent_distill.harnesses.base import load_harness  # noqa: E402
from agent_distill.stages.eval import vllm_command  # noqa: E402
from agent_distill.task import load_task  # noqa: E402

ROOT = RACE.parent.parent


def test_races_come_from_run_configs() -> None:
    cfg = race_config.load()
    assert {r.id: r.config.harness for r in cfg.races} == {"cli": "pi@1.6.0", "mcp": "pi@1.6.0",
                                                           "url": "opencode@1.2.4"}  # fmt: skip
    for race in cfg.races:
        assert race.config.student == "qwen3.5-4b-think"
        assert load_harness(race.harness(), isolate_episodes=True).isolate_episodes  # how core loads it
        assert race.teacher_endpoint().headers == {"X-HF-Bill-To": race.config.hub.bill_to}
        assert race.teacher_endpoint().key_env == "HF_TOKEN"  # reached through the key proxy, never by the agent
        assert race.limits().max_tool_calls == race.config.eval.max_tool_calls
        student = race.student_endpoint("https://example.endpoints.huggingface.cloud/")
        assert student.base_url == "https://example.endpoints.huggingface.cloud/v1"
        assert student.model == race.id and student.key_env == "HF_TOKEN"
        assert student.max_output_tokens == race.student().serve.max_output_tokens == 8192
    assert cfg.race("mcp").task().mcp_servers and not cfg.race("cli").task().mcp_servers


def test_endpoint_serves_the_student_like_the_eval_stage() -> None:
    cfg = race_config.load()
    student = cfg.student()
    args = cfg.endpoint_args()
    # The endpoint's departures from the eval stage keep the sampling distribution: CUDA graphs, MTP speculation.
    assert cfg.endpoint.serve["enforce_eager"] is False
    assert '"method": "qwen3_5_mtp"' in cfg.endpoint.serve["vllm_extra_args"]
    served = dataclasses.replace(student, serve=dataclasses.replace(student.serve, **cfg.endpoint.serve))
    reference = vllm_command(served, student.model, "ADAPTER")[3:]
    assert "--enforce-eager" in vllm_command(student, student.model, "ADAPTER") and "--enforce-eager" not in args
    for flag in ("--host", "--port"):
        index = reference.index(flag)
        del reference[index : index + 2]
    modules = reference.index("--lora-modules")
    assert args[:modules] == reference[:modules]  # parsers, context, eager mode, LoRA rank: unchanged
    assert args[modules + 1 : modules + 4] == [f"{r.id}={r.adapter}" for r in cfg.races]
    assert "url=agent-distillation-hf/qwen35-4b-think-grpo-base-calls-paper-urls-v2-opencode-124-grpo-lora" in args
    assert "--reasoning-parser" in args and "qwen3" in args
    assert '{"temperature": 0.6, "top_p": 0.95, "top_k": 20}' in args
    assert args[args.index("--max-lora-rank") + 1] == "32"  # the URL student is an r=32 LoRA (the others r=16)
    assert args[-2:] == ["--max-loras", "3"]


def test_one_endpoint_serves_one_student(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = race_config.load()
    monkeypatch.setattr(cfg.races[1].config, "student", "qwen3.5-4b-nothink")
    with pytest.raises(ValueError, match="one student profile"):
        cfg.student()


def _frame(t: float, rows: int, text: str = "") -> dict:
    run = {"status": "running", "rows": [{"kind": "think", "text": text}] * rows, "answer": None, "grade": None}
    return {"t": t, "teacher": run, "student": run}


def test_replay_thinning_keeps_every_structural_change() -> None:
    frames = [_frame(i, 1 + i // 50, text="x" * i) for i in range(300)] + [_frame(300, 7, "x" * 299)] * 5
    thinned = record.thin(frames, 40)
    assert len(thinned) <= 40 and thinned[0] is frames[0] and thinned[-1]["t"] == 300
    counts = {len(f["teacher"]["rows"]) for f in thinned}
    assert counts == {1, 2, 3, 4, 5, 6, 7}  # every row count that ever appeared
    long = record.slim(_frame(0, 1, "y" * 10_000))
    assert len(long["teacher"]["rows"][0]["text"]) == record.THOUGHT_CHARS + 1


# --------------------------------------------------------------------------------------------------
# The URL race: the published evaluations' task, teacher, student, harness and limits
# --------------------------------------------------------------------------------------------------


def test_url_race_is_the_published_evaluation() -> None:
    race = race_config.load().race("url")
    teacher_run = load_run(ROOT / "examples/paper-urls/run-glm53-v2-teacher.toml")
    student_run = load_run(ROOT / "examples/paper-urls/run-qwen35-4b-think-grpo-base-calls.toml")
    config = race.config
    assert config.teacher == teacher_run.teacher == "glm-5.3"
    assert config.student == student_run.student == "qwen3.5-4b-think"
    assert config.harness == teacher_run.harness == student_run.harness == "opencode@1.2.4"
    assert race.split == "test_hard" and race.limit == 175
    for run in (teacher_run, student_run):
        assert run.eval.splits == [race.split] and run.eval.limit == race.limit
        assert (run.eval.timeout, run.eval.max_tool_calls) == (race.limits().timeout, race.limits().max_tool_calls)
        assert run.eval.workdir_guard and config.eval.workdir_guard  # OpenCode's default plugin, as published
    assert (race.limits().timeout, race.limits().max_tool_calls) == (180, 15)
    assert config.hub.bill_to == teacher_run.hub.bill_to == "huggingface"
    # The adapter is the one the student's published evaluation served.
    assert student_run.eval.models["grpo"] == f"{student_run.grpo.start}+{race.adapter}"
    assert not race.typed and race.label_field == "title"

    # The task is the teacher's (task_v2.py); the student trained on task_v2_calls_w40.py, whose call term is
    # train-only: same prompts, schema, tools, data and limits, and the same rubrics in eval mode.
    task, trained = race.task(), load_task(student_run.path(student_run.task))
    assert Path(config.task).name == Path(teacher_run.task).name == "task_v2.py"
    assert Path(student_run.task).name == "task_v2_calls_w40.py"
    for attribute in ("name", "dataset", "system_prompt", "tools", "limits", "workspace_prefix", "answer"):
        assert getattr(task, attribute) == getattr(trained, attribute), attribute
    assert task.system_prompt_for("opencode", "1.2.4", "native") == trained.system_prompt_for("opencode", "1.2.4",
                                                                                              "native")  # fmt: skip
    from test_paper_urls import CASES

    for row, _messages, _structured in CASES.values():
        assert task.render_prompt(row) == trained.render_prompt(row)
    eval_rubrics = [r for r in task.rubrics if r.active("eval")]
    trained_eval = [r for r in trained.rubrics if r.active("eval")]
    assert [r.name for r in eval_rubrics] == [r.name for r in trained_eval]
    assert any(not r.active("eval") for r in trained.rubrics)  # the call-economy term: train only


# --------------------------------------------------------------------------------------------------
# Live events -> rows (the page is harness-agnostic)
# --------------------------------------------------------------------------------------------------


def _shown(run: live.AgentRun) -> list[tuple]:
    snapshot = run.snapshot(1.0, 2.0, 0.8)
    return [(r["kind"], r.get("tool"), r.get("text") or r.get("arg"), r.get("status"), r.get("out")) for r in
            snapshot["rows"]]  # fmt: skip


def test_opencode_events_become_rows() -> None:
    """Events the real OpenCode 1.2.4 sent through `run_episode(on_event=...)` (fake model: reasoning, a remark, a
    bash call, then the structured answer)."""
    lines = (ROOT / "tests" / "fixtures" / "opencode124_live_events.jsonl").read_text().splitlines()
    run = live.AgentRun("student", "s", "m", count_thinking=True, count_tokens=lambda text: len(text.split()))
    for line in lines:
        run.on_event(json.loads(line))
    assert _shown(run) == [
        ("think", None, "Let me think.", "done", None),
        ("text", None, "I'll run echo.", "done", None),
        ("tool", "bash", "echo hi; sleep 3", "ok", "hi\n"),
        ("think", None, "Done.", "done", None),
        ("tool", "StructuredOutput", json.dumps({"github_url": None, "project_page_url": None, "reasoning": "x"},
                                                separators=(", ", ": ")), "ok",
         "Structured output captured successfully."),  # the fixture's keys are sorted
    ]  # fmt: skip
    snapshot = run.snapshot(1.0, 2.0, 0.8)
    # Two model turns of 11 input and 7 output tokens each (the session's own messages; the title call is not one).
    assert (run.usage_in, run.usage_out, snapshot["output_tokens"], snapshot["tool_calls"]) == (22, 14, 14, 2)
    assert snapshot["thinking_tokens"] == 4 and run.error is None


def test_opencode_rows_while_streaming_and_on_error() -> None:
    run = live.AgentRun("teacher", "t", "m")
    message = {"id": "m1", "sessionID": "s", "role": "assistant", "time": {"created": 1}}
    part = {"id": "p1", "sessionID": "s", "messageID": "m1", "type": "reasoning", "text": "", "time": {"start": 1}}
    events = [
        {"type": "message.updated", "properties": {"info": {"id": "u1", "role": "user"}}},
        {"type": "message.part.updated", "properties": {"part": {"id": "pu", "messageID": "u1", "type": "text",
                                                                  "text": "the prompt"}}},
        {"type": "message.updated", "properties": {"info": message}},
        {"type": "message.part.updated", "properties": {"part": part}},
        {"type": "message.part.delta", "properties": {"partID": "p1", "field": "text", "delta": "Look"}},
        {"type": "message.part.delta", "properties": {"partID": "p1", "field": "text", "delta": "ing"}},
        {"type": "message.part.updated", "properties": {"part": {"id": "p2", "messageID": "m1", "type": "tool",
                                                                  "callID": "c1", "tool": "webfetch",
                                                                  "state": {"status": "pending", "input": {}}}}},
    ]  # fmt: skip
    for event in events:
        run.on_event(event)
    assert _shown(run) == [("think", None, "Looking", "live", None), ("tool", "webfetch", "", "writing", None)]
    state = {"status": "error", "input": {"url": "https://x.org", "format": "markdown"}, "error": "404"}
    tool = {"id": "p2", "messageID": "m1", "type": "tool", "callID": "c1", "tool": "webfetch", "state": state}
    run.on_event({"type": "message.part.updated", "properties": {"part": tool}})
    run.on_event({"type": "message.updated", "properties": {"info": {
        **message, "time": {"created": 1, "completed": 2}, "error": {"name": "APIError", "data": {"message": "boom"}},
        "tokens": {"input": 5, "output": 1, "reasoning": 2, "cache": {"read": 3, "write": 0}}}}})  # fmt: skip
    run.on_event({"type": "message.updated", "properties": {"info": {**message, "time": {"completed": 2}}}})
    assert _shown(run)[1] == ("tool", "webfetch", '{"url": "https://x.org", "format": "markdown"}', "error", "404")
    assert (run.usage_in, run.usage_out, run.error) == (8, 3, "boom")  # counted once


def test_pi_events_still_become_rows() -> None:
    run = live.AgentRun("teacher", "t", "m")
    for event in [
        {"type": "message_start", "message": {"role": "assistant"}},
        {"type": "message_update", "assistantMessageEvent": {"type": "thinking_delta", "contentIndex": 0,
                                                             "delta": "hmm"}},
        {"type": "message_update", "assistantMessageEvent": {"type": "toolcall_start", "contentIndex": 1, "id": "t1",
                                                             "toolName": "bash"}},
        {"type": "tool_execution_start", "toolCallId": "t1", "toolName": "bash", "args": {"command": "ls"}},
        {"type": "tool_execution_end", "toolCallId": "t1", "toolName": "bash",
         "result": {"content": [{"type": "text", "text": "a.txt"}]}},
        {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm."}],
                                            "usage": {"input": 4, "cacheRead": 1, "output": 2}}},
    ]:  # fmt: skip
        run.on_event(event)
    assert _shown(run) == [("think", None, "hmm.", "done", None), ("tool", "bash", "ls", "ok", "a.txt")]
    assert (run.usage_in, run.usage_out) == (5, 2)


def test_answers_are_shown_field_by_field() -> None:
    from pydantic import BaseModel

    class Found(BaseModel):
        github_url: str | None
        project_page_url: str | None

    assert live.answer_text("plain text") == "plain text"
    assert live.answer_text(Found(github_url="https://github.com/a/b", project_page_url=None)) == (
        "- **github_url**: https://github.com/a/b\n- **project_page_url**: none"
    )
