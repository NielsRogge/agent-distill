"""On-policy distillation stage (`agent_distill.stages.opd`): token parity with the engine, the loss mask, teacher
scoring, prompt mixing and the loss."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent_distill.stages import opd

THINK, END = 9001, 9002  # <think>, </think>
IM_END = 7


def turn(prompt: list[int], completion: list[int], logprobs: list[float] | None = None, mask: list[int] | None = None,
         request: dict | None = None):  # fmt: skip
    """A captured model call as OpenEnv's `TrainingTurn` exposes it."""
    return SimpleNamespace(
        prompt_token_ids=prompt,
        completion_token_ids=completion,
        per_token_logps=logprobs if logprobs is not None else [-0.1 * (i + 1) for i in range(len(completion))],
        loss_mask=[0] * len(prompt) + (mask if mask is not None else [1] * len(completion)),
        request=request or {},
    )


# ------------------------------------------------------------------ reasoning mask


def test_reasoning_runs_through_the_first_think_end():
    flags = opd.reasoning_flags([1, 2, THINK], [5, 6, END, 3, 4, IM_END], THINK, END)
    assert flags == [1, 1, 1, 0, 0, 0]


def test_completion_without_think_end_is_reasoning_only_inside_an_open_block():
    assert opd.reasoning_flags([1, THINK], [5, 6, 7], THINK, END) == [1, 1, 1]  # cut off mid-thought
    assert opd.reasoning_flags([1, THINK, END], [5, 6], THINK, END) == [0, 0]  # thinking off: closed empty block
    assert opd.reasoning_flags([1, 2], [5, 6], THINK, END) == [0, 0]  # no think block at all


# ------------------------------------------------------------------ parity: training ids are the engine's ids


def two_call_episode():
    """Call 1: question -> reasoning + tool call. Call 2: the engine's prompt extends call 1's ids with the tool output,
    then reasoning + final answer."""
    first_prompt = [1, 2, 3, THINK]
    first_completion = [10, 11, END, 20, 21, IM_END]  # reasoning 10 11 </think>, action 20 21 <|im_end|>
    tool_output = [30, 31, 32, THINK]
    second_prompt = first_prompt + first_completion + tool_output
    second_completion = [12, END, 40, 41, IM_END]
    return [turn(first_prompt, first_completion), turn(second_prompt, second_completion)]


def test_chains_carry_exactly_the_engine_ids_and_train_only_actions():
    turns = two_call_episode()
    chains, dropped = opd.episode_chains(turns, think_start=THINK, think_end=END)
    assert dropped == 0 and len(chains) == 1
    chain = chains[0]
    last = turns[-1]
    # Parity: the trained sequence IS the engine's prompt + completion of the last call, and every earlier call's
    # engine prompt + completion is a prefix of it (no re-rendering anywhere).
    assert chain.ids == last.prompt_token_ids + last.completion_token_ids
    for call in turns:
        assert chain.ids[: len(call.prompt_token_ids)] == call.prompt_token_ids
        start = len(call.prompt_token_ids)
        assert chain.ids[start : start + len(call.completion_token_ids)] == call.completion_token_ids
    # Mask: only the actions and the final answer (with their end-of-turn token) are trained ...
    assert [chain.ids[p] for p in chain.positions] == [20, 21, IM_END, 40, 41, IM_END]
    # ... reasoning is masked (kept apart for monitoring), tool outputs and the prompt are never trainable.
    assert [chain.ids[p] for p in chain.reasoning] == [10, 11, END, 12, END]
    assert not set(chain.positions) & set(range(len(turns[0].prompt_token_ids)))
    tool_span = range(10, 14)
    assert not (set(chain.positions) | set(chain.reasoning)) & set(tool_span)
    # Behaviour logprobs line up with the trained tokens.
    assert chain.behaviour == pytest.approx([-0.4, -0.5, -0.6, -0.3, -0.4, -0.5])
    assert chain.calls == 2


def test_reasoning_mask_is_a_flag():
    chains, _ = opd.episode_chains(two_call_episode(), think_start=THINK, think_end=END, train_reasoning=True)
    chain = chains[0]
    assert chain.reasoning == []
    assert [chain.ids[p] for p in chain.positions] == [10, 11, END, 20, 21, IM_END, 12, END, 40, 41, IM_END]


def test_the_capture_mask_is_authoritative():
    """Completion tokens the capture marks untrainable (e.g. proxy control text) are never trained."""
    calls = [turn([1, THINK], [10, END, 20, 21, IM_END], mask=[1, 1, 1, 0, 1])]
    chain = opd.episode_chains(calls, think_start=THINK, think_end=END)[0][0]
    assert [chain.ids[p] for p in chain.positions] == [20, IM_END]


def test_a_rerendered_history_starts_a_new_chain_and_long_chains_are_dropped():
    first = turn([1, THINK], [10, END, 20, IM_END])
    second = turn([1, THINK, 99, 20, IM_END, 30, THINK], [END, 40, IM_END])  # history re-rendered: not an extension
    chains, _ = opd.episode_chains([first, second], think_start=THINK, think_end=END)
    assert [c.ids for c in chains] == [first.prompt_token_ids + first.completion_token_ids,
                                       second.prompt_token_ids + second.completion_token_ids]  # fmt: skip
    chains, dropped = opd.episode_chains([first, second], think_start=THINK, think_end=END, max_tokens=8)
    assert len(chains) == 1 and dropped == 2


def test_mismatched_logprobs_are_refused():
    with pytest.raises(ValueError):
        opd.episode_chains([turn([1], [2, 3], logprobs=[-0.1])], think_start=THINK, think_end=END)


# ------------------------------------------------------------------ teacher scoring


def prompt_logprobs(ids: list[int], top: dict[int, list[tuple[int, float]]]) -> list[dict | None]:
    """vLLM's `prompt_logprobs`: None for the first token, else the scored token plus the top-k, keyed by id."""
    out: list[dict | None] = [None]
    for position in range(1, len(ids)):
        entries = {str(tid): {"logprob": lp, "rank": rank, "decoded_token": f"token_id:{tid}"}
                   for rank, (tid, lp) in enumerate(top.get(position, []), start=1)}  # fmt: skip
        entries.setdefault(
            str(ids[position]), {"logprob": -2.5, "rank": 50, "decoded_token": f"token_id:{ids[position]}"}
        )
        out.append(entries)
    return out


class FakeTeacher:
    def __init__(self, top: dict[int, list[tuple[int, float]]] | None = None) -> None:
        self.bodies: list[dict] = []
        self.top = top or {}

    def post(self, url: str, json: dict, timeout: float):
        self.bodies.append(json)
        body = {"choices": [{"text": "", "prompt_logprobs": prompt_logprobs(json["prompt"], self.top)}]}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)


def test_the_teacher_scores_the_engine_ids_not_a_rendering():
    chain = opd.episode_chains(two_call_episode(), think_start=THINK, think_end=END)[0][0]
    teacher = FakeTeacher(top={chain.positions[0]: [(20, -0.05), (99, -3.0)]})
    opd.score_chain(teacher, "http://teacher", "Qwen/Qwen3.5-27B", chain, top_k=2)
    body = teacher.bodies[0]
    assert body["prompt"] == chain.ids  # token ids, as the engine saw them
    assert body["add_special_tokens"] is False and body["prompt_logprobs"] == 2
    assert chain.teacher[0] == -0.05 and chain.teacher[1:] == [-2.5] * 5
    assert chain.teacher_top[0] == [(20, -0.05), (99, -3.0)]
    assert chain.teacher_reasoning == [-2.5] * len(chain.reasoning)
    json.dumps(body)  # serializable as sent


SYSTEM, SYSTEM_END = 1, 3  # the fixture's prompt [1, 2, 3, THINK]: system message [1, 2], closed by 3


def skill_context(ids: tuple[int, ...] = (500, 501, 502)) -> opd.TeacherContext:
    return opd.TeacherContext(ids=ids, system_prefix=(SYSTEM,), end_id=SYSTEM_END, label="hf-cli/SKILL.md")


def test_a_skill_aware_teacher_scores_a_spliced_copy_and_the_trained_ids_stay_the_engines():
    turns = two_call_episode()
    chain = opd.episode_chains(turns, think_start=THINK, think_end=END)[0][0]
    ids, positions, reasoning = list(chain.ids), list(chain.positions), list(chain.reasoning)
    behaviour = list(chain.behaviour)
    context = skill_context()
    shift = len(context.ids)
    teacher = FakeTeacher(top={chain.positions[0] + shift: [(20, -0.05), (99, -3.0)]})
    opd.score_chain(teacher, "http://teacher", "Qwen/Qwen3.5-27B", chain, top_k=2, context=context)
    # The teacher sees the skill inside the system message, right before it closes ...
    assert teacher.bodies[0]["prompt"] == [1, 2, 500, 501, 502, 3, *ids[3:]]
    # ... while the trained sequence, its positions and behaviour logprobs are still exactly the engine's.
    assert chain.ids == ids == turns[-1].prompt_token_ids + turns[-1].completion_token_ids
    assert chain.positions == positions and chain.reasoning == reasoning and chain.behaviour == behaviour
    assert [chain.ids[p] for p in chain.positions] == [20, 21, IM_END, 40, 41, IM_END]
    # Each trained token's teacher logprob is read at its shifted position.
    assert chain.teacher[0] == -0.05 and chain.teacher[1:] == [-2.5] * 5
    assert chain.teacher_top[0] == [(20, -0.05), (99, -3.0)]
    assert len(chain.teacher_reasoning) == len(chain.reasoning)


def test_without_a_context_the_teacher_view_is_the_chain():
    assert opd.teacher_view([1, 2, 3, 4], None) == ([1, 2, 3, 4], 0, 0)
    assert opd.teacher_view([1, 2, 3, 4], skill_context(())) == ([1, 2, 3, 4], 0, 0)


def test_the_teacher_context_needs_a_system_message_before_every_scored_token():
    with pytest.raises(ValueError, match="system message"):
        opd.teacher_view([2, 3, 4], skill_context())  # no system message first
    with pytest.raises(ValueError, match="never closed"):
        opd.teacher_view([1, 2, 4], skill_context())
    with pytest.raises(ValueError, match="before the teacher context"):
        opd.teacher_positions(5, 3, [4, 6])


def test_prompt_logprobs_must_cover_every_token():
    with pytest.raises(ValueError):
        opd.parse_prompt_logprobs([None, {"5": {"logprob": -1.0}}], [1, 2, 3], [1], 0)
    with pytest.raises(ValueError):  # the scored token is missing at a trained position
        opd.parse_prompt_logprobs([None, {"5": {"logprob": -1.0}}], [1, 2], [1], 0)


# ------------------------------------------------------------------ prompts


def test_round_plan_splits_episodes_by_share():
    assert opd.round_plan([1162, 240], [0.5, 0.5], 16) == [8, 8]
    assert opd.round_plan([1162, 240], [0.6, 0.4], 5) == [3, 2]
    assert sum(opd.round_plan([10, 10, 10], [1 / 3] * 3, 16)) == 16
    assert opd.round_plan([10, 0], [0.5, 0.5], 4) == [2, 0]


def test_shares_are_normalized_and_checked():
    assert opd.parse_shares(["a", "b"], None) == [0.5, 0.5]
    assert opd.parse_shares(["a", "b"], [3, 1]) == [0.75, 0.25]
    with pytest.raises(SystemExit):
        opd.parse_shares(["a", "b"], [1])


def test_row_cycler_covers_every_row_before_repeating():
    rows = [{"id": i} for i in range(5)]
    cycler = opd.RowCycler(rows, seed=0)
    first = cycler.take(5)
    assert sorted(r["id"] for r in first) == list(range(5))
    assert len(cycler.take(7)) == 7


# ------------------------------------------------------------------ re-render measurement


class FakeTokenizer:
    """Renders `role:content` pairs; tool-call arguments must be objects (as Qwen3.5's template requires)."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=True, return_dict=False):
        ids = []
        for message in messages:
            for call in message.get("tool_calls") or []:
                assert isinstance(call["function"]["arguments"], dict)
            ids += [len(message["role"]), len(message.get("content") or "")]
        return ids + ([THINK] if add_generation_prompt else [])


def test_rerender_measurement():
    call = {"function": {"name": "bash", "arguments": json.dumps({"command": "ls"})}}
    request = {
        "messages": [{"role": "user", "content": "abc"}, {"role": "assistant", "content": "", "tool_calls": [call]}]
    }
    rendered = [4, 3, 9, 0, THINK]
    assert opd.rerender_matches(FakeTokenizer(), turn(rendered, [1], request=request)) is True
    assert opd.rerender_matches(FakeTokenizer(), turn([4, 3, 9, 0, 1, THINK], [1], request=request)) is False
    broken = SimpleNamespace(apply_chat_template=lambda *a, **k: (_ for _ in ()).throw(ValueError("template")))
    assert opd.rerender_matches(broken, turn(rendered, [1], request=request)) is None


# ------------------------------------------------------------------ commands and arguments


def test_student_is_served_as_in_evaluation_plus_capture_flags():
    from agent_distill.config import load_profile

    student = load_profile("students", "qwen3.5-4b-think", [])
    args = opd.parse_args(["--task", "t.py", "--harness", "pi@1.6.0", "--student", "qwen3.5-4b-think",
                           "--start-adapter", "org/a", "--teacher-model", "Qwen/Qwen3.5-27B"])  # fmt: skip
    command = opd.student_vllm_command(args, student, "/cache/adapter", 16)
    joined = " ".join(command)
    assert "vllm==0.34.0" in joined and "--reasoning-parser qwen3" in joined
    assert "--tool-call-parser qwen3_coder" in joined and "--enforce-eager" in joined
    assert "--language-model-only" in joined and "--return-tokens-as-token-ids" in joined
    assert "--lora-modules policy-r0=/cache/adapter" in joined and "--max-lora-rank 16" in joined
    assert "--override-generation-config" not in joined  # sampling comes per request from the capture proxy
    teacher = " ".join(opd.teacher_vllm_command(args))
    assert "Qwen/Qwen3.5-27B" in teacher and "vllm==0.34.0" in teacher and "--no-enable-prefix-caching" in teacher


def test_defaults_mask_reasoning_and_anchor_to_the_start():
    mix = ["--task", "a.py", "--task", "b.py", "--task-share", "3", "--task-share", "1"]
    args = opd.parse_args([*mix, "--harness", "h", "--student", "s", "--start-adapter", "a", "--teacher-model", "t"])
    assert args.train_reasoning is False and args.anchor_weight > 0 and args.temperature == 1.0
    assert args.task_share == [0.75, 0.25]
    assert opd.parse_args(["--task", "a.py", "--harness", "h", "--student", "s", "--start-adapter", "a",
                           "--teacher-model", "t", "--train-reasoning"]).train_reasoning is True  # fmt: skip


# ------------------------------------------------------------------ loss (torch)


def test_surrogate_pushes_toward_the_teacher():
    torch = pytest.importorskip("torch")
    behaviour = torch.tensor([-1.0, -1.0])
    teacher = torch.tensor([-0.2, -3.0])  # the teacher likes token 0, dislikes token 1
    new = behaviour.clone().requires_grad_(True)
    loss, ratio, clipped = opd.opd_surrogate(new, behaviour, teacher, 0.2, 0.28)
    loss.sum().backward()
    assert torch.allclose(ratio, torch.ones(2)) and torch.equal(ratio, clipped)
    assert new.grad[0] < 0 < new.grad[1]  # descent raises token 0's logprob and lowers token 1's
    k3 = opd.kl_penalty(torch.tensor([-1.0]), torch.tensor([-1.0]))
    assert float(k3) == 0.0
    ce = opd.topk_forward_kl(torch.log_softmax(torch.tensor([[2.0, 0.0]]), -1), torch.tensor([[-0.1, -2.4]]))
    assert ce.shape == (1,)


def test_chunked_logprobs_match_log_softmax():
    torch = pytest.importorskip("torch")
    logits = torch.randn(5, 11)
    targets = torch.tensor([0, 3, 10, 2, 2])
    expected = torch.log_softmax(logits, -1).gather(-1, targets[:, None])[:, 0]
    assert torch.allclose(opd.chunked_token_logprobs(logits, targets, chunk=2), expected, atol=1e-6)


# ------------------------------------------------------------------ the real tokenizers (skipped offline)


def qwen_tokenizer(model: str):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("jinja2")
    try:
        return transformers.AutoTokenizer.from_pretrained(model)
    except OSError as error:  # offline
        pytest.skip(f"{model} tokenizer unavailable: {error}")


def test_qwen35_teacher_and_student_share_the_tokenizer_and_the_mask_finds_the_thought():
    student, teacher = qwen_tokenizer("Qwen/Qwen3.5-4B"), qwen_tokenizer("Qwen/Qwen3.5-27B")
    assert student.get_vocab() == teacher.get_vocab()  # the teacher can score the student's ids as they are
    think, end = (student.convert_tokens_to_ids(t) for t in (opd.THINK_START, opd.THINK_END))
    prompt = student.apply_chat_template([{"role": "user", "content": "Who wrote it?"}], add_generation_prompt=True,
                                         tokenize=True, return_dict=False)  # fmt: skip
    completion = student.encode("Let me check.\n</think>\n\nThe answer.<|im_end|>", add_special_tokens=False)
    flags = opd.reasoning_flags(prompt, completion, think, end)
    split = completion.index(end) + 1
    assert flags == [1] * split + [0] * (len(completion) - split)
    assert student.decode(completion[split:]).strip() == "The answer.<|im_end|>"


def test_qwen35_skill_context_lands_inside_the_system_message():
    from pathlib import Path

    tokenizer = qwen_tokenizer("Qwen/Qwen3.5-4B")
    skill = Path(__file__).resolve().parents[1] / "examples" / "hf-hub-qa" / "skills" / "hf-cli" / "SKILL.md"
    context = opd.load_teacher_context(tokenizer, str(skill))
    messages = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "Who wrote it?"}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
    completion = tokenizer.encode("Checking.\n</think>\n\nThe answer.<|im_end|>", add_special_tokens=False)
    ids = list(prompt) + completion
    view, at, shift = opd.teacher_view(ids, context)
    assert shift == len(context.ids) and view[at + shift :] == ids[at:] and view[:at] == ids[:at]
    text = tokenizer.decode(view[: at + shift + 1])
    assert text.startswith("<|im_start|>system\nYou are an agent.") and text.endswith("<|im_end|>")
    assert "hf models info" in text and "Skill file hf-cli/SKILL.md" in text
    assert tokenizer.decode(view[len(prompt) + shift :]) == tokenizer.decode(completion)


# ------------------------------------------------------------------ the pipeline's job (dry run, no network)


def test_opd_job_from_the_run_toml():
    from pathlib import Path

    from agent_distill import pipeline
    from agent_distill.config import load_run

    toml = Path(__file__).resolve().parents[1] / "examples" / "hf-hub-qa" / "run-opd-27b.toml"
    run = pipeline.make_run(load_run(toml))
    (job,) = pipeline.opd_jobs(run, "REV")
    assert job.flavor == "h200x2" and "GEMINI_API_KEY" in job.secret_envs
    command = job.command
    assert "--task /work/task/task.py --task /work/task/open_ended.py" in command
    assert (
        "--start-adapter agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-27b-hf-hub-qa-v2-pi-160-lora"
        in command
    )
    assert "--teacher-model Qwen/Qwen3.5-27B" in command and "--vllm-version 0.34.0" in command
    assert "--harness pi@1.6.0" in command and "--replay-repo agent-distillation-hf/qwen35-4b-think-replay" in command
    assert "--rollouts-repo agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-pi-160-opd-rollouts" in command
    assert command.rstrip().endswith("echo OPD_DONE") and "--launch" in command
    assert "openenv==0.14.0" in command and "transformers==5.14.1" in command and "peft==0.20.0" in command
    assert pipeline.eval_models(run) == {"opd": f"Qwen/Qwen3.5-4B+{run.repo('opd-lora')}"}
    assert ("opd-rollouts", "opd-rollouts-raw") == pipeline.EPISODE_REPOS["opd"]


def test_opd_skill_job_passes_the_teacher_context():
    from pathlib import Path

    from agent_distill import pipeline
    from agent_distill.config import load_run

    root = Path(__file__).resolve().parents[1] / "examples" / "hf-hub-qa"
    run = pipeline.make_run(load_run(root / "run-opd-skill-27b.toml"))
    (job,) = pipeline.opd_jobs(run, "REV")
    assert "--teacher-context-file /work/task/skills/hf-cli/SKILL.md" in job.command
    (first,) = pipeline.opd_jobs(pipeline.make_run(load_run(root / "run-opd-27b.toml")), "REV")
    assert "--teacher-context-file" not in first.command
    # The teacher signal is the only change from run 1: the same start, prompts, seed and arguments.
    strip = {"--teacher-context-file", "/work/task/skills/hf-cli/SKILL.md"}
    words = [w.replace("opd-skill-27b", "opd-27b") for w in job.command.split() if w not in strip]
    assert words == first.command.split()
