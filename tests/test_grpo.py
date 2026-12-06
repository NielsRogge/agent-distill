"""GRPO plumbing that runs without GPUs or OpenEnv: rollout folding, advantages, the capture-request middleware, the
picklable session factory and the reward of a finished rollout (the rubric set's train mode)."""

from __future__ import annotations

import asyncio
import json
import pickle
from types import SimpleNamespace

import pytest
from test_paper_urls import CASES, TASK

from agent_distill.harnesses.opencode_v1_reader import episode_from_messages
from agent_distill.rubrics import episode_context
from agent_distill.stages import grpo
from agent_distill.task import Limits


def turn(prompt, completion, mask, logps):
    return SimpleNamespace(prompt_token_ids=prompt, completion_token_ids=completion, loss_mask=mask,
                           per_token_logps=logps)  # fmt: skip


def test_rollout_chains_fold_extending_turns_and_split_the_rest():
    trace = SimpleNamespace(turns=[
        turn([1, 2], [3, 4], [0, 0, 1, 1], [-0.1, -0.2]),
        turn([1, 2, 3, 4, 5], [6], [0, 0, 0, 0, 0, 1], [-0.3]),  # extends the first sequence
        turn([9], [8, 7], [0, 1, 0], [-0.4, -0.5]),  # a new sequence (history rewritten)
    ])  # fmt: skip
    chains, dropped = grpo.rollout_chains(trace, max_tokens=100)
    assert dropped == 0
    assert chains == [([1, 2, 3, 4, 5, 6], [2, 3, 5], [-0.1, -0.2, -0.3]), ([9, 8, 7], [1], [-0.4])]
    chains, dropped = grpo.rollout_chains(trace, max_tokens=4)
    assert chains == [([9, 8, 7], [1], [-0.4])] and dropped == 3


def test_group_advantages():
    assert grpo.group_advantages([1.0, 1.0]) is None
    assert grpo.group_advantages([0.5]) is None
    advantages = grpo.group_advantages([0.0, 1.0])
    assert advantages[0] < 0 < advantages[1] and advantages[0] == pytest.approx(-advantages[1])


def test_unconstrained_tool_choice_rewrites_forced_choices():
    seen = {}

    async def app(scope, receive, send):
        message = await receive()
        seen["body"] = json.loads(message["body"])
        seen["length"] = dict(scope["headers"])[b"content-length"]

    body = json.dumps({"tool_choice": "required", "messages": []}).encode()
    messages = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def receive():
        return next(messages)

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [(b"content-length", b"1")]}
    asyncio.run(grpo.CaptureRequestFixes(app)(scope, receive, None))
    assert seen["body"]["tool_choice"] == "auto"
    assert int(seen["length"]) == len(json.dumps(seen["body"]).encode())


def run_middleware(payload, path="/v1/chat/completions"):
    """The body (raw bytes) and content-length the capture proxy receives after `CaptureRequestFixes`."""
    seen = {}

    async def app(scope, receive, send):
        seen["body"] = (await receive())["body"]
        seen["length"] = int(dict(scope["headers"])[b"content-length"])

    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    messages = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def receive():
        return next(messages)

    scope = {"type": "http", "method": "POST", "path": path, "headers": [(b"content-length", b"1")]}
    asyncio.run(grpo.CaptureRequestFixes(app)(scope, receive, None))
    assert seen["length"] == len(seen["body"])
    return seen["body"]


def test_well_formed_replaces_only_lone_surrogates():
    bad = "\N{REPLACEMENT CHARACTER}"
    assert grpo.well_formed("a\ud835b") == f"a{bad}b"
    assert grpo.well_formed("x\ud835") == f"x{bad}" and grpo.well_formed("\udc4ey") == f"{bad}y"
    split_pair = chr(0xD835) + chr(0xDC4E)  # a pair split into two code points is joined back
    assert grpo.well_formed(split_pair) == "\U0001d44e"
    clean = "\U0001d44e caf\N{LATIN SMALL LETTER E WITH ACUTE} \N{LINE SEPARATOR}"
    assert grpo.well_formed(clean) is clean  # untouched
    nested = {"k\udfff": ["\ud800", 1, None, {"v": "ok"}]}
    assert grpo.well_formed(nested) == {f"k{bad}": [bad, 1, None, {"v": "ok"}]}
    json.dumps(grpo.well_formed(nested), ensure_ascii=False).encode("utf-8")  # what httpx sends: no error


def test_capture_request_fixes_lone_surrogates_in_tool_output():
    # PR #55: a fetched page held half of a math symbol; OpenCode (JS) sends it as a `\ud835` escape, and the
    # capture proxy's upstream request then raised UnicodeEncodeError on every retry, ending the episode.
    page = "Let \ud835 be the dimension of \U0001d44e (see https://github.com/org/repo)."
    payload = {"model": "policy", "messages": [
        {"role": "user", "content": "find the code"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                                                               "function": {"name": "webfetch", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": page},
    ]}  # fmt: skip
    with pytest.raises(UnicodeEncodeError):
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
    body = run_middleware(payload)
    fixed = json.loads(body)
    assert fixed["messages"][2]["content"] == page.replace("\ud835", "\N{REPLACEMENT CHARACTER}")
    assert fixed["messages"][:2] == payload["messages"][:2]
    json.dumps(fixed, ensure_ascii=False).encode("utf-8")
    # Anthropic-style routes too; well-formed bodies pass through byte for byte.
    anthropic = {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": "\udc00!"}]}]}
    assert (
        json.loads(run_middleware(anthropic, "/v1/messages"))["messages"][0]["content"][0]["content"]
        == "\N{REPLACEMENT CHARACTER}!"
    )
    clean = json.dumps(
        {"messages": [{"role": "user", "content": "caf\N{LATIN SMALL LETTER E WITH ACUTE}"}]}, ensure_ascii=False
    ).encode()
    assert run_middleware(clean) == clean
    assert run_middleware(b"not json") == b"not json"


def test_capture_proxy_forwards_a_lone_surrogate_prompt():
    """End to end through OpenEnv's real capture server (with the middleware) and a fake engine."""
    pytest.importorskip("openenv.core.harness.capture.server")
    httpx = pytest.importorskip("httpx")
    from openenv.core.harness.capture.runner import CaptureServer

    from agent_distill.harnesses.opencode import free_port

    received = []

    def engine(request):
        body = json.loads(request.content)
        received.append(body)
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"},
                         "logprobs": {"content": [{"token": "done", "logprob": -0.1}]}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        })  # fmt: skip

    port = free_port()
    capture = CaptureServer(llm_url="http://engine.invalid/v1", model="m", port=port)
    capture.app.add_middleware(grpo.CaptureRequestFixes)
    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        return real_client(*args, **{**kwargs, "transport": httpx.MockTransport(engine)})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(httpx, "AsyncClient", fake_client)
        capture.start()
        try:
            url = f"http://127.0.0.1:{port}"
            session = httpx.post(f"{url}/sessions", json={"llm_url": "http://engine.invalid/v1", "model": "m"},
                                 timeout=30).json()  # fmt: skip
            prompt = '{"model": "policy", "messages": [{"role": "user", "content": "page: \\ud835 end"}]}'
            response = httpx.post(f"{url}/v1/chat/completions", content=prompt.encode(), timeout=30,
                                  headers={"Authorization": f"Bearer {session['session_id']}",
                                           "Content-Type": "application/json"})  # fmt: skip
        finally:
            capture.stop()
    assert response.status_code == 200, response.text
    assert received and received[-1]["messages"][0]["content"] == "page: \N{REPLACEMENT CHARACTER} end"


def factory(**overrides):
    rows = [CASES["correct_and_complete"][0], dict(CASES["correct_and_complete"][0], paper_id=2, arxiv_id="2601.1")]
    kwargs = dict(task_dir="examples/paper-urls", harness="opencode@2.3.2", profiles=[], rows=rows, llm_url="",
                  model="m", cache="/tmp/cache", timeout=180, max_tool_calls=15)  # fmt: skip
    return grpo.make_factory(**{**kwargs, **overrides})


def test_factory_pickles_without_the_task_and_maps_prompts_to_rows():
    original = factory()
    assert original.task.name == "paper-urls"  # loaded lazily
    restored = pickle.loads(pickle.dumps(original))
    assert restored._task is None and restored._lock is not None
    prompts = restored.prompt_rows()
    assert [p["row_id"] for p in prompts] == ["1", "2"]
    session = restored.create(prompts[1]["prompt"])
    assert session.row["paper_id"] == 2 and session.initial_messages() == prompts[1]["prompt"]
    with pytest.raises(KeyError):
        restored.create([{"role": "user", "content": "unknown"}])


def test_session_reward_is_the_rubric_sets_train_reward():
    row, messages, structured = CASES["correct_and_complete"]
    session = factory().create([{"role": "user", "content": TASK.render_prompt(row)}])
    session.episode = episode_from_messages(messages, answer_model=TASK.answer, task=TASK.name, row_id="1",
                                            model="m", structured=structured)  # fmt: skip
    session.result = TASK.rubrics.score(episode_context(session.episode, row, limits=Limits(max_tool_calls=15)),
                                        mode="train")  # fmt: skip
    assert session.tool_calls == 2
    assert grpo.rollout_reward(SimpleNamespace(env_reward=session.result.reward)) == pytest.approx(
        1.0 + 0.1 * (1 - 2 / 15)
    )
    assert grpo.rollout_reward(SimpleNamespace(env_reward=None)) is None


def test_vllm_command_for_rollouts():
    from agent_distill.config import load_profile

    args = grpo.parse_args(["--task", "t", "--harness", "opencode@1.2.4", "--student", "qwen3.5-4b", "--model", "m"])
    command = grpo.vllm_command(args, load_profile("students", "qwen3.5-4b"))
    assert "--return-tokens-as-token-ids" in command and "processed_logprobs" in command
    assert "--weight-transfer-config" in command and "--enable-lora" in command and "--language-model-only" in command
    assert command[:5] == ["uvx", "--python", "3.12", "--from", "vllm==0.34.0"] or command[0].endswith("uvx")


def test_lora_targets_splits_comma_separated_list_and_keeps_regex():
    from agent_distill.config import load_profile

    args = grpo.parse_args(["--task", "t", "--harness", "pi@1.6.0", "--student", "lfm3-1.7b", "--model", "m"])
    lfm3 = load_profile("students", "lfm3-1.7b")
    assert grpo.lora_targets(args, lfm3) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj",
        "out_proj",
        "w1",
        "w2",
        "w3",
    ]
    qwen = load_profile("students", "qwen3.5-4b")
    assert grpo.lora_targets(args, qwen) == grpo.QWEN35_LANGUAGE_LORA_REGEX


def test_kl_penalty_k3_estimator():
    torch = pytest.importorskip("torch")
    ref = torch.tensor([-1.0, -2.0, -0.5])
    assert torch.allclose(grpo.kl_penalty(ref, ref), torch.zeros_like(ref))
    new = torch.tensor([-1.5, -1.5, -0.2])
    kl = grpo.kl_penalty(new, ref)
    assert torch.all(kl > 0)
    expected = torch.exp(ref - new) - (ref - new) - 1.0
    assert torch.allclose(kl, expected)


def test_lfm3_mixed_grpo_run_config_builds_merge_and_simple_grpo():
    from pathlib import Path

    from agent_distill import pipeline
    from agent_distill.config import load_run

    run = pipeline.make_run(load_run(Path("examples/hf-hub-qa/run-lfm3-think-mixed-grounded-grpo.toml")))
    merge_job = pipeline.merge_jobs(run, "REV")[0]
    assert merge_job.flavor == "l4x1" and "transformers==5.23.0" in merge_job.command
    grpo_job = pipeline.grpo_jobs(run, "REV")[0]
    assert grpo_job.flavor == "a10g-largex2" and "--trainer simple" in grpo_job.command
    assert "--beta 0.04" in grpo_job.command and "--tier-field task_tier" in grpo_job.command
    assert "--vllm-version 0.34.0" in grpo_job.command


def test_rollouts_of_a_mixed_pool_keep_each_rows_limits(monkeypatch):
    """GRPO rollouts play each row with the task's `row_limits` (a mixed factual/open-ended pool), else the stage's."""
    from contextlib import asynccontextmanager

    from agent_distill.episode import Episode
    from agent_distill.rubrics import RubricSet, programmatic
    from agent_distill.task import Task, TextAnswer

    @programmatic
    def answered(answer):
        return 1.0 if answer else 0.0

    seen = {}

    class Harness:
        @asynccontextmanager
        async def session(self, endpoints, *, cache=None, task=None):
            yield "runner"

        async def run_episode(self, runner, task, row, endpoint, limits):
            seen[row["id"]] = limits
            return Episode(task="t", row_id=row["id"], harness="pi", harness_version="1.6.0", model="m", answer="a")

    open_limits = Limits(timeout=600, max_tool_calls=20)
    rows = [{"id": "f", "kind": "factual"}, {"id": "o", "kind": "open_ended"}]
    task = Task(
        name="t",
        dataset=None,
        prompt=lambda r: r["id"],
        answer=TextAnswer(),
        rubrics=RubricSet([answered]),
        row_id=lambda r: r["id"],
        row_limits=lambda r: open_limits if r["kind"] == "open_ended" else None,
    )
    built = factory(rows=rows, timeout=300, max_tool_calls=15)
    built._task, built._harness, built._capture, built._capture_url = task, Harness(), object(), "http://capture"
    monkeypatch.setattr(grpo.HarnessCaptureSession, "_mint_capture_session", lambda self: "capture-id")
    for row in rows:
        session = grpo.HarnessCaptureSession(built, row, "ep")
        asyncio.run(session._run())
        assert session.result.reward == 1.0
    assert seen == {"f": Limits(timeout=300, max_tool_calls=15), "o": open_limits}


def test_lfm3_paper_urls_grpo150_overrides_flavor_and_reuses_51():
    """The full-length LFM3 GRPO: one RTX PRO 6000 shared by vLLM and the trainer, #51's SFT merge and probe pool."""
    import shlex
    from pathlib import Path

    from agent_distill import pipeline
    from agent_distill.config import load_run

    run = pipeline.make_run(load_run(Path("examples/paper-urls/run-lfm3-17b-v2-glm53-grpo150.toml")))
    grpo_job = pipeline.grpo_jobs(run, "REV")[0]
    assert grpo_job.flavor == "rtx-pro-6000" and grpo_job.timeout == "14h"
    command = grpo_job.command
    assert "--trainer simple" in command and "--beta 0.04" in command
    assert "--model agent-distillation-hf/lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-sft-merged" in command
    assert command.count("--include-ids-repo-file") == 4
    assert "lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-eval --include-ids-repo-file" in command
    assert "--vllm-device 0 --train-device 0" in command
    # the run's own outputs never overwrite #51's
    assert run.repo("grpo-lora").endswith("-grpo150-paper-urls-v2-glm-53-opencode-124-grpo-lora")
    line = command.split("agent_distill.stages.grpo ", 1)[1].split("\n")[0]
    args = grpo.parse_args(shlex.split(line))
    assert (args.max_steps, args.prompts_per_step, args.num_generations, args.learning_rate) == (150, 2, 8, 2e-5)


def test_grpo_start_runs_probe_grpo_and_merge_from_the_base_model():
    # `[grpo] start` (GRPO with no SFT step): the probe, GRPO and the merge start from it, no SFT-traces harness check.
    from pathlib import Path

    from agent_distill import pipeline
    from agent_distill.config import load_run

    run = pipeline.make_run(load_run(Path("examples/paper-urls/run-qwen35-4b-think-grpo-base-calls.toml")))
    assert run.config.grpo.start == "Qwen/Qwen3.5-4B" and run.config.stages == ["probe", "grpo", "eval"]
    probes = pipeline.probe_jobs(run, "R")
    assert len(probes) == 4 and all("--model Qwen/Qwen3.5-4B " in job.command for job in probes)
    (grpo,) = pipeline.grpo_jobs(run, "R")
    assert "--model Qwen/Qwen3.5-4B " in grpo.command and "--traces-repo" not in grpo.command
    assert "--task /work/task/task_v2_calls_w40.py" in grpo.command and "sft-merged" not in grpo.command
    assert "from Qwen/Qwen3.5-4B, no SFT" in grpo.command
    (merge,) = pipeline.grpo_merge_jobs(run, "R")
    assert "--base-model Qwen/Qwen3.5-4B" in merge.command
    assert pipeline.eval_models(run)["grpo"].startswith("Qwen/Qwen3.5-4B+")
    # Without `start`, everything still starts from the run's own SFT merge.
    sft_run = pipeline.make_run(load_run(Path("examples/paper-urls/run-qwen35-4b-think-v2-glm53.toml")))
    (sft_grpo,) = pipeline.grpo_jobs(sft_run, "R")
    assert f"--model {sft_run.repo('sft-merged')} " in sft_grpo.command and "--traces-repo" in sft_grpo.command
    assert f"--base-model {sft_run.repo('sft-merged')}" in pipeline.grpo_merge_jobs(sft_run, "R")[0].command


def test_rollout_summary_is_slim():
    from types import SimpleNamespace

    from agent_distill.stages.grpo import rollout_summary

    episode = SimpleNamespace(tool_calls=4, elapsed_seconds=31.234, failure=None, messages=["secret trajectory"])
    result = SimpleNamespace(reward=1.0, passed=True, scores={"url_correctness": 1.0})
    summary = rollout_summary("123", episode, result)
    assert summary == {"row_id": "123", "reward": 1.0, "passed": True, "scores": {"url_correctness": 1.0},
                       "tool_calls": 4, "seconds": 31.2, "failure": None, "dropped": None}  # fmt: skip


def test_rollout_with_an_upstream_error_is_dropped_not_scored(capsys):
    # A request the capture proxy could not serve (e.g. a 404 for a policy adapter TRL already unloaded) ends the
    # episode with no answer: the rollout is unscorable (reward None), never a 0 the policy is trained on.
    from types import SimpleNamespace

    from agent_distill.stages import grpo

    registry = {"s1": SimpleNamespace(upstream_errors=0), "s2": SimpleNamespace(upstream_errors=2)}
    factory = SimpleNamespace(task=SimpleNamespace(row_id=lambda row: row["id"]),
                              capture=SimpleNamespace(registry=SimpleNamespace(get=registry.get)))  # fmt: skip
    outcomes = {}
    for capture_id in registry:
        session = grpo.HarnessCaptureSession(factory, {"id": capture_id}, "e")

        async def run(session=session, capture_id=capture_id):
            session.capture_id = capture_id
            session.episode = SimpleNamespace(tool_calls=3, elapsed_seconds=10.0, failure=None)
            session.result = SimpleNamespace(reward=0.0, passed=False, scores={"url_correctness": 0.0})

        session._run = run
        session.fetch_training_trace = lambda: None
        outcomes[capture_id] = session.wait_for_completion()
        assert session.failure is None if capture_id == "s1" else session.failure.startswith("infrastructure:")
    assert outcomes == {"s1": 0, "s2": 1}
    lines = [json.loads(line.split("[rollout] ", 1)[1]) for line in capsys.readouterr().out.splitlines()]
    assert [line["dropped"] is None for line in lines] == [True, False]


def test_simple_backend_targets_the_sft_modules_of_the_text_only_model():
    # The simple backend loads Qwen3.5 text-only (as SFT does): no `language_model` prefix, so the TRL regex matches
    # nothing; it targets the profile's SFT modules instead. TRL keeps its multimodal regex; explicit values win.
    from agent_distill.config import load_profile

    qwen = load_profile("students", "qwen3.5-4b-think")
    base = ["--task", "t", "--harness", "pi@1.6.0", "--student", "qwen3.5-4b-think", "--model", "m"]
    simple = grpo.lora_targets(grpo.parse_args([*base, "--trainer", "simple"]), qwen)
    assert simple == [m for m in qwen.lora.sft_target_modules.split(",")] and "in_proj_qkv" in simple
    assert grpo.lora_targets(grpo.parse_args(base), qwen) == grpo.QWEN35_LANGUAGE_LORA_REGEX
    explicit = grpo.parse_args([*base, "--trainer", "simple", "--lora-target-modules", "q_proj,v_proj"])
    assert grpo.lora_targets(explicit, qwen) == ["q_proj", "v_proj"]
