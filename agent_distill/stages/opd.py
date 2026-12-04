"""On-policy distillation (OPD) stage (DESIGN.md §7, "On-policy distillation").

The student plays its own episodes in the pinned harness, and a teacher with the same tokenizer scores every token the
student wrote; the student is trained to raise the teacher's log-probability of its own actions (per-token reverse
KL, as in on-policy distillation and VOPD, arXiv 2611.30325). The rubric reward is recorded, never trained on.

    python -m agent_distill.stages.opd --launch --task /work/task/task.py --task /work/task/open_ended.py \
        --harness pi@1.6.0 --student qwen3.5-4b-think --teacher-model Qwen/Qwen3.5-27B \
        --start-adapter ORG/START-lora --hub-model-id ORG/RUN-opd-lora --rollouts-repo ORG/RUN-opd-rollouts

A decoupled loop, one round at a time:

    (i)   the student (base + LoRA, vLLM on the training GPU) plays N episodes in the unmodified harness, through the
          OpenEnv capture proxy that records the engine's own prompt and completion token ids and logprobs;
    (ii)  the teacher (vLLM on its own GPU) scores those exact token ids (`prompt_logprobs`; never a re-rendering);
    (iii) one or more LoRA updates on the student's action and final-answer tokens (reasoning and tool outputs masked),
          with a KL anchor to the starting adapter on out-of-domain replay samples;
    (iv)  the new adapter is hot-loaded into the student's vLLM by name, and the next round plays with it.

Why not TRL's `DistillationTrainer` with `environment_factory`: it runs its own tool loop (not the pinned Pi) and trains
on the tokenizer's re-rendering of the conversation. Here episodes run in Pi, and the trainer and the teacher only ever
see the engine's ids. Each round records how often a re-render would have matched them (`rerender_exact`): 58/58 calls
in the smoke round for Qwen3.5-4B, against OpenEnv's 0/28 in another setup, so the stage never relies on it.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from agent_distill import serving

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("agent-distill-opd")

VLLM_VERSION = "0.34.0"
THINK_START, THINK_END = "<think>", "</think>"
STUDENT_PORT, TEACHER_PORT = 8000, 8001
ANCHOR = "anchor"  # the frozen starting adapter (the trainable one is PEFT's "default")


# --------------------------------------------------------------------------------------------------
# Token selection: what is trained, what is masked
# --------------------------------------------------------------------------------------------------


def reasoning_flags(
    prompt_ids: Sequence[int], completion_ids: Sequence[int], think_start: int, think_end: int
) -> list[int]:
    """1 for each completion token that is reasoning, else 0.

    Qwen3.5's template opens the think block in the generation prompt (`<think>\\n`), so a completion is reasoning up to
    and including its first `</think>`. A completion without `</think>` is all reasoning when a think block is open
    (cut off mid-thought), and all action when none is (thinking off: the template closed an empty block itself).
    """
    completion = list(completion_ids)
    if think_end in completion:
        end = completion.index(think_end)
        return [1] * (end + 1) + [0] * (len(completion) - end - 1)
    prompt = list(prompt_ids)
    last_open = max((i for i, t in enumerate(prompt) if t == think_start), default=-1)
    last_close = max((i for i, t in enumerate(prompt) if t == think_end), default=-1)
    open_block = last_open > last_close or (completion[:1] == [think_start])
    return [1 if open_block else 0] * len(completion)


@dataclass
class Chain:
    """One forward pass: the engine's ids of consecutive model calls whose prompts extend each other.

    `positions` index the tokens trained on (the student's actions and final answer), `behaviour` their sampling
    logprobs; `reasoning` indexes the student's reasoning tokens (masked unless `--train-reasoning`, always scored by
    the teacher for monitoring)."""

    ids: list[int]
    positions: list[int] = field(default_factory=list)
    behaviour: list[float] = field(default_factory=list)
    reasoning: list[int] = field(default_factory=list)
    reasoning_behaviour: list[float] = field(default_factory=list)
    calls: int = 0
    teacher: list[float] | None = None  # the teacher's logprob of each trained token
    teacher_reasoning: list[float] | None = None
    teacher_top: list[list[tuple[int, float]]] | None = None  # its top-k at each trained position


def episode_chains(
    turns: Sequence[Any],
    *,
    think_start: int,
    think_end: int,
    train_reasoning: bool = False,
    max_tokens: int = 49152,
) -> tuple[list[Chain], int]:
    """Fold a captured rollout's model calls (`TrainingTrace.turns`) into chains of engine token ids.

    A call whose engine prompt extends the previous call's prompt + completion continues that chain; otherwise a new
    chain starts (e.g. when the template re-renders earlier reasoning differently). The ids are the engine's own,
    never re-rendered: they are exactly what the harness's requests became inside vLLM. Only completion positions the
    capture marks trainable (`loss_mask`) are ever trained; tool outputs, the system prompt and the question are
    prompt tokens. Returns the chains and the number of trainable tokens dropped because a chain exceeds
    `max_tokens`."""
    chains: list[Chain] = []
    current: Chain | None = None
    dropped = 0

    def flush(chain: Chain | None) -> None:
        nonlocal dropped
        if chain is None or not (chain.positions or chain.reasoning):
            return
        if len(chain.ids) <= max_tokens:
            chains.append(chain)
        else:
            dropped += len(chain.positions)

    for turn in turns:
        prompt, completion = list(turn.prompt_token_ids), list(turn.completion_token_ids)
        logprobs = list(turn.per_token_logps)
        if len(logprobs) != len(completion):
            raise ValueError("a captured call's logprobs do not match its completion ids")
        if current is None or prompt[: len(current.ids)] != current.ids:
            flush(current)
            current = Chain(ids=[])
        current.ids = prompt + completion
        current.calls += 1
        trainable = list(turn.loss_mask[len(prompt) :])
        flags = reasoning_flags(prompt, completion, think_start, think_end)
        for offset, (keep, thought, logprob) in enumerate(zip(trainable, flags, logprobs, strict=True)):
            if not keep:
                continue
            position = len(prompt) + offset
            if thought and not train_reasoning:
                current.reasoning.append(position)
                current.reasoning_behaviour.append(float(logprob))
            else:
                current.positions.append(position)
                current.behaviour.append(float(logprob))
    flush(current)
    return chains, dropped


# --------------------------------------------------------------------------------------------------
# Teacher scoring (vLLM prompt logprobs over the engine's ids)
# --------------------------------------------------------------------------------------------------


def teacher_request(model: str, ids: Sequence[int], top_k: int) -> dict[str, Any]:
    """A completions request that scores `ids` as given (a token-id prompt: no template, no re-tokenization)."""
    return {
        "model": model,
        "prompt": list(ids),
        "max_tokens": 1,
        "temperature": 1.0,
        "prompt_logprobs": max(0, int(top_k)),
        "add_special_tokens": False,
    }


def token_id(key: Any, entry: Any) -> int:
    """vLLM keys prompt logprobs by token id; with `--return-tokens-as-token-ids` the token string is `token_id:N`."""
    with suppress(TypeError, ValueError):
        return int(key)
    token = str((entry or {}).get("decoded_token") or key)
    return int(token.rsplit(":", 1)[-1])


def parse_prompt_logprobs(
    prompt_logprobs: Sequence[dict[str, Any] | None], ids: Sequence[int], positions: Sequence[int], top_k: int
) -> tuple[list[float], list[list[tuple[int, float]]]]:
    """The teacher's logprob of the actual token at each position, and its top-k (by rank) there."""
    if len(prompt_logprobs) != len(ids):
        raise ValueError(f"teacher returned {len(prompt_logprobs)} prompt logprobs for {len(ids)} tokens")
    actual: list[float] = []
    top: list[list[tuple[int, float]]] = []
    for position in positions:
        entries = prompt_logprobs[position]
        if not entries:
            raise ValueError(f"no teacher logprobs at position {position}")
        parsed = {token_id(key, value): value for key, value in entries.items()}
        if ids[position] not in parsed:
            raise ValueError(f"the teacher's logprobs at {position} miss the scored token {ids[position]}")
        actual.append(float(parsed[ids[position]]["logprob"]))
        if top_k > 0:
            ranked = sorted(
                ((tid, float(v["logprob"]), int(v.get("rank") or 0)) for tid, v in parsed.items()),
                key=lambda item: (item[2] if item[2] > 0 else 10**9, -item[1]),
            )
            top.append([(tid, lp) for tid, lp, _ in ranked[:top_k]])
    return actual, top


@dataclass(frozen=True)
class TeacherContext:
    """Text only the teacher sees (e.g. the hf-cli SKILL.md), as token ids spliced into the chain's system message.

    The student never sees it: its ids, positions and behaviour logprobs stay the engine's. The teacher scores the
    spliced copy, and every scored position after the splice is read `len(ids)` places later."""

    ids: tuple[int, ...]
    system_prefix: tuple[int, ...]  # the tokens a chain must start with, e.g. `<|im_start|>system`
    end_id: int  # the token closing the system message (`<|im_end|>`); the context goes right before it
    label: str = ""


def teacher_view(ids: Sequence[int], context: TeacherContext | None) -> tuple[list[int], int, int]:
    """The ids the teacher scores, the splice index and the shift of every position at or after it."""
    if context is None or not context.ids:
        return list(ids), 0, 0  # nothing spliced, nothing shifted
    if tuple(ids[: len(context.system_prefix)]) != context.system_prefix:
        raise ValueError("the chain does not start with a system message; the teacher context has nowhere to go")
    try:
        at = list(ids).index(context.end_id)
    except ValueError:
        raise ValueError("the chain's system message is never closed") from None
    return [*ids[:at], *context.ids, *ids[at:]], at, len(context.ids)


def teacher_positions(at: int, shift: int, positions: Sequence[int]) -> list[int]:
    """Student positions mapped into the teacher's ids; each must lie after the splice."""
    if any(position < at for position in positions):
        raise ValueError("a scored position lies inside the system message, before the teacher context")
    return [position + shift for position in positions]


def score_chain(
    client: Any, url: str, model: str, chain: Chain, top_k: int, context: TeacherContext | None = None
) -> None:
    """Fill the chain's teacher fields from one prompt-logprobs request. With a `context`, the teacher scores the
    chain with that context in its system message; `chain.ids` and the trained positions are left untouched."""
    ids, at, shift = teacher_view(chain.ids, context)
    positions = teacher_positions(at, shift, chain.positions)
    reasoning = teacher_positions(at, shift, chain.reasoning)
    for student, teacher in zip(chain.positions + chain.reasoning, positions + reasoning, strict=True):
        if ids[teacher] != chain.ids[student]:
            raise ValueError(f"teacher position {teacher} does not hold the student's token at {student}")
    response = client.post(f"{url}/v1/completions", json=teacher_request(model, ids, top_k), timeout=1800)
    response.raise_for_status()
    choice = response.json()["choices"][0]
    scores = choice.get("prompt_logprobs")
    if scores is None:
        raise ValueError("the teacher returned no prompt_logprobs")
    chain.teacher, chain.teacher_top = parse_prompt_logprobs(scores, ids, positions, top_k)
    chain.teacher_reasoning, _ = parse_prompt_logprobs(scores, ids, reasoning, 0)


def load_teacher_context(tokenizer: Any, path: str) -> TeacherContext | None:
    """The `--teacher-context-file` as a `TeacherContext` for a ChatML tokenizer (Qwen3.5)."""
    if not path:
        return None
    text = Path(path).read_text(encoding="utf-8").strip()
    body = f"\n\n# Skill file {Path(path).parent.name}/{Path(path).name}\n\n{text}"
    return TeacherContext(
        ids=tuple(tokenizer.encode(body, add_special_tokens=False)),
        system_prefix=tuple(tokenizer.encode("<|im_start|>system", add_special_tokens=False)),
        end_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        label=f"{Path(path).parent.name}/{Path(path).name}",
    )


# --------------------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------------------


def opd_surrogate(new: Any, behaviour: Any, teacher: Any, eps_low: float, eps_high: float) -> tuple[Any, Any, Any]:
    """Per-token on-policy distillation surrogate (to be summed and normalized by the caller).

    The advantage of a sampled token is the teacher's log-ratio over the behaviour policy, `log p_T - log p_old`, the
    negative per-token reverse-KL estimate; its policy gradient with importance ratio `p_theta / p_old` (PPO-clipped
    for the slightly off-policy updates of a round) minimizes the reverse KL to the teacher. Returns the per-token
    loss, the ratio and the clipped ratio."""
    import torch

    advantage = (teacher - behaviour).detach()
    ratio = torch.exp(new - behaviour)
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    loss = -torch.minimum(ratio * advantage, clipped * advantage)
    return loss, ratio, clipped


def topk_forward_kl(student_logprobs: Any, teacher_logprobs: Any) -> Any:
    """Per-token cross-entropy of the student under the teacher's renormalized top-k: `-sum_k q_k log p_theta(k)`
    (forward KL up to a constant on the teacher's top-k support). Shapes [positions, k]."""
    import torch

    weights = torch.softmax(teacher_logprobs, dim=-1)
    return -(weights * student_logprobs).sum(-1)


def kl_penalty(new_logprobs: Any, ref_logprobs: Any) -> Any:
    """Schulman's k3 estimator of KL(p_theta || p_ref) per sampled token (non-negative)."""
    import torch

    delta = torch.clamp(ref_logprobs - new_logprobs, -20.0, 20.0)
    return torch.exp(delta) - delta - 1.0


# --------------------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------------------


def parse_shares(tasks: Sequence[str], shares: Sequence[float] | None) -> list[float]:
    if not shares:
        return [1.0 / len(tasks)] * len(tasks)
    if len(shares) != len(tasks) or any(s < 0 for s in shares) or sum(shares) <= 0:
        raise SystemExit("--task-share needs one non-negative share per --task")
    total = sum(shares)
    return [s / total for s in shares]


def round_plan(sizes: Sequence[int], shares: Sequence[float], episodes: int) -> list[int]:
    """Episodes per task in a round: `episodes` split by share (largest remainders), never more tasks than rows."""
    raw = [episodes * share for share in shares]
    counts = [math.floor(value) for value in raw]
    for index in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[: episodes - sum(counts)]:
        counts[index] += 1
    return [count if size else 0 for count, size in zip(counts, sizes, strict=True)]


class RowCycler:
    """Rows of one task in a seeded shuffled order, reshuffled after each pass (no row repeats within a pass)."""

    def __init__(self, rows: list[dict[str, Any]], seed: int) -> None:
        self.rows, self.rng, self.order = rows, random.Random(seed), []

    def take(self, n: int) -> list[dict[str, Any]]:
        out = []
        for _ in range(n):
            if not self.order:
                self.order = list(range(len(self.rows)))
                self.rng.shuffle(self.order)
            out.append(self.rows[self.order.pop()])
        return out


# --------------------------------------------------------------------------------------------------
# Parity measurement: does a template re-render reproduce the engine's prompt?
# --------------------------------------------------------------------------------------------------


def decode_tool_arguments(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool-call arguments as objects (the trace stores JSON strings; Qwen3.5's template iterates them)."""
    out = []
    for message in messages:
        calls = message.get("tool_calls")
        if not calls:
            out.append(message)
            continue
        decoded = []
        for call in calls:
            function = dict(call.get("function") or {})
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments)
                except json.JSONDecodeError:
                    function["arguments"] = {}
            decoded.append({**call, "function": function})
        out.append({**message, "tool_calls": decoded})
    return out


def rerender_matches(tokenizer: Any, turn: Any) -> bool | None:
    """Whether the chat template, applied to the request the harness sent, reproduces the engine's prompt ids (None:
    the template raised). Measured only: training never uses a re-rendering."""
    request = getattr(turn, "request", None) or {}
    try:
        ids = tokenizer.apply_chat_template(
            decode_tool_arguments(request.get("messages") or []),
            tools=request.get("tools") or None,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
    except Exception:
        return None
    return list(ids) == list(turn.prompt_token_ids)


# --------------------------------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------------------------------


def uvx_vllm(version: str) -> list[str]:
    """vLLM in its own `uvx` environment (vLLM and OpenEnv pin incompatible `mcp` majors), at the pinned version."""
    return [shutil.which("uvx") or "uvx", "--python", "3.12", "--from", f"vllm=={version}", "vllm"]


def student_vllm_command(args: argparse.Namespace, student: Any, adapter_path: str, rank: int) -> list[str]:
    """The student exactly as evaluation serves it (`stages.eval.vllm_command`: parsers, eager mode, language model
    only, the pinned revision), plus what the capture proxy needs (engine token ids and processed logprobs) and
    runtime LoRA loading. Sampling comes from the capture proxy per request (`--temperature`)."""
    serve = student.serve
    command = [
        *uvx_vllm(args.vllm_version),
        "serve",
        student.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(STUDENT_PORT),
        "--max-model-len",
        str(serve.max_model_len),
        "--gpu-memory-utilization",
        str(args.student_gpu_memory),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        serve.tool_call_parser,
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-lora",
        "--max-lora-rank",
        str(rank),
        "--max-loras",
        "3",
        "--lora-modules",
        f"{policy_name(0)}={adapter_path}",
    ]
    if revision := student.revision_of(student.model):
        command += ["--revision", revision, "--tokenizer-revision", revision]
    if serve.enforce_eager:
        command.append("--enforce-eager")
    if serve.language_model_only:
        command.append("--language-model-only")
    if serve.reasoning_parser:
        command += ["--reasoning-parser", serve.reasoning_parser]
    return command + shlex.split(serve.vllm_extra_args)


def teacher_vllm_command(args: argparse.Namespace) -> list[str]:
    """The teacher only scores token ids (prompt logprobs): no template, parser or sampling settings matter. Prefix
    caching stays off (prompt logprobs need every position computed), and prefill chunks stay small so the
    full-vocabulary logprobs of a chunk fit next to the weights."""
    return [
        *uvx_vllm(args.vllm_version),
        "serve",
        args.teacher_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(TEACHER_PORT),
        "--max-model-len",
        str(args.teacher_max_model_len),
        "--gpu-memory-utilization",
        str(args.teacher_gpu_memory),
        "--max-num-batched-tokens",
        str(args.teacher_batched_tokens),
        "--max-num-seqs",
        "8",
        "--no-enable-prefix-caching",
        "--language-model-only",
        "--enforce-eager",  # a prefill-only workload: CUDA graphs would only lengthen startup
        "--max-logprobs",
        str(max(20, args.teacher_top_k)),
        *shlex.split(args.teacher_vllm_extra_args),
    ]


def policy_name(round_index: int) -> str:
    return f"policy-r{round_index}"


def start_server(command: list[str], device: str, log: Path) -> subprocess.Popen:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"}
    print("[launch] " + shlex.join(command), flush=True)
    handle = log.open("ab")
    return subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)


def wait_healthy(url: str, process: subprocess.Popen, log: Path, timeout_s: float = 2700) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            with suppress(Exception):
                print(log.read_text()[-6000:], flush=True)
            raise RuntimeError(f"vLLM ({url}) exited with status {process.returncode}")
        with suppress(Exception), urllib.request.urlopen(f"{url}/health", timeout=5) as response:
            if response.status == 200:
                return
        time.sleep(5)
    raise TimeoutError(f"vLLM ({url}) did not become healthy")


def stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=60)


def download_adapter(source: str, cache: Path, converter: str) -> tuple[str, str]:
    """The starting adapter: its local snapshot (for the trainer) and a text-only copy vLLM can serve."""
    from agent_distill.stages.eval import prepare_text_adapter

    if Path(source).is_dir():
        snapshot = source
    else:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(source)
    served = prepare_text_adapter(snapshot, cache / "opd-start-adapter", converter)
    return snapshot, served


# --------------------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------------------


@contextmanager
def active_adapter(model: Any, name: str, trainable: Sequence[Any]) -> Iterator[None]:
    """Run under adapter `name`, then switch back to the trainable one. PEFT's `set_adapter` also flips
    `requires_grad`, so the trainable parameters are restored explicitly (and the anchor stays frozen)."""
    model.set_adapter(name)
    try:
        yield
    finally:
        model.set_adapter("default")
        keep = {id(p) for p in trainable}
        for parameter in model.parameters():
            parameter.requires_grad_(id(parameter) in keep)


def chunked_token_logprobs(logits: Any, targets: Any, temperature: float = 1.0, chunk: int = 1024) -> Any:
    """log p(target) at each position, in chunks of positions with recomputation (fp32 math; the full-vocabulary
    log-softmax of a long chain never lives in memory at once)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def part(piece: Any, target: Any) -> Any:
        return -F.cross_entropy(piece.float() / temperature, target, reduction="none")

    out = []
    for start in range(0, logits.shape[0], chunk):
        piece, target = logits[start : start + chunk], targets[start : start + chunk]
        out.append(
            checkpoint(part, piece, target, use_reentrant=False) if logits.requires_grad else part(piece, target)
        )
    return torch.cat(out) if out else logits.new_zeros((0,), dtype=torch.float32)


def outcome_summary(session: Any, round_index: int, kind: str) -> dict[str, Any]:
    """Behaviour of one rollout (numbers and ids only)."""
    episode, result = session.episode, session.result
    scores = dict(result.scores) if result is not None else {}
    return {
        "round": round_index,
        "task_kind": kind,
        "row_id": episode.row_id if episode is not None else None,
        "reward": result.reward if result is not None else None,
        "passed": bool(result.passed) if result is not None else None,
        "unscorable": bool(result.errored) if result is not None else True,
        "tool_calls": episode.tool_calls if episode is not None else 0,
        "failure": (episode.failure if episode is not None else None) or session.failure,
        "read_skill": scores.get("read_skill"),
        "hf_errors": scores.get("hf_errors"),
    }


def summarize_round(outcomes: list[dict[str, Any]], call_limits: dict[str, int]) -> dict[str, Any]:
    """Per task kind: episodes, mean reward, pass rate, calls, call-limit hits, skill reads (rubric metrics)."""
    summary: dict[str, Any] = {}
    for kind in sorted({o["task_kind"] for o in outcomes}):
        group = [o for o in outcomes if o["task_kind"] == kind]
        scored = [o for o in group if o["reward"] is not None]
        limit = call_limits.get(kind)
        summary[kind] = {
            "episodes": len(group),
            "scored": len(scored),
            "reward_mean": sum(o["reward"] for o in scored) / len(scored) if scored else None,
            "passed": sum(1 for o in group if o["passed"]),
            "tool_calls_mean": sum(o["tool_calls"] for o in group) / len(group) if group else None,
            "call_limit_hits": sum(1 for o in group if limit and o["tool_calls"] >= limit),
            "read_skill": sum(1 for o in group if o["read_skill"]),
            "failures": sum(1 for o in group if o["failure"]),
        }
    return summary


def train(args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    import torch
    import transformers
    from openenv.core.harness.capture.upstream import training_sampling
    from peft import PeftModel

    from agent_distill.config import load_profile
    from agent_distill.hooks import resolve
    from agent_distill.hub_collection import join_collection
    from agent_distill.records import RecordWriter, record_line
    from agent_distill.stages.eval import prepare_text_adapter, publish, select_rows
    from agent_distill.stages.grpo import HarnessCaptureSession, make_factory
    from agent_distill.stages.sft import kl_from_logits, load_replay, supervised_positions
    from agent_distill.task import load_task

    profiles = [Path(p) for p in args.profiles]
    student = load_profile("students", args.student, profiles)
    harness_id = load_profile("harnesses", args.harness, profiles).id
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rollouts_dir = output / "rollouts"
    metrics_path = output / "metrics.jsonl"

    # Tasks, their train rows and their own limits (each row plays exactly as its evaluation does).
    tasks = [load_task(path) for path in args.task]
    kinds = [task.name for task in tasks]
    shares = parse_shares(args.task, args.task_share)
    pools = [select_rows(task, args.split, purpose="train") for task in tasks]
    cyclers = [RowCycler(rows, args.seed + index) for index, rows in enumerate(pools)]
    sampling = training_sampling(
        {"temperature": args.temperature, "top_p": args.top_p, "top_k": 0, "repetition_penalty": 1.0}
    )
    factories = []
    for path, task in zip(args.task, tasks, strict=True):
        limits = task.limits
        factories.append(
            make_factory(
                task_dir=str(Path(path).resolve()),
                harness=args.harness,
                profiles=[str(p.resolve()) for p in profiles],
                rows=[],
                llm_url=f"http://127.0.0.1:{STUDENT_PORT}",
                model=policy_name(0),
                cache=str(args.cache),
                timeout=limits.timeout,
                max_tool_calls=limits.max_tool_calls,
                sampling=sampling,
                max_model_calls=args.max_model_calls,
                max_model_len=student.serve.max_model_len,
                max_output_tokens=student.serve.max_output_tokens,
                judge=args.judge,
                bill_to=args.bill_to,
            )
        )
    call_limits = {task.name: task.limits.max_tool_calls or 0 for task in tasks}
    print(
        f"[opd] tasks {kinds} (shares {[round(s, 3) for s in shares]}, rows {[len(p) for p in pools]}), "
        f"{args.rounds} rounds x {args.episodes_per_round} episodes, {args.updates_per_round} updates per round, "
        f"reasoning {'trained' if args.train_reasoning else 'masked'}",
        flush=True,
    )

    # The student: base + the starting adapter, trainable ("default") and frozen (the anchor).
    tokenizer = transformers.AutoTokenizer.from_pretrained(student.model, revision=student.revision_of(student.model))
    think_start, think_end = (tokenizer.convert_tokens_to_ids(t) for t in (THINK_START, THINK_END))
    context = load_teacher_context(tokenizer, args.teacher_context_file)
    if context is not None:
        print(f"[opd] teacher context: {context.label}, {len(context.ids)} tokens in the teacher's system message",
              flush=True)  # fmt: skip
    if student.sft.train_patch:
        resolve(student.sft.train_patch).enable(chunk_size=args.attention_chunk_size)
    model_class = getattr(transformers, student.sft.model_class or "AutoModelForCausalLM")
    device = torch.device("cuda")
    base = model_class.from_pretrained(
        student.model,
        revision=student.revision_of(student.model),
        dtype=torch.bfloat16,
        trust_remote_code=student.trust_remote_code,
    ).to(device)
    for config in (base.config, getattr(base.config, "text_config", None)):
        if config is not None:
            config.use_cache = False
    model = PeftModel.from_pretrained(base, args.start_adapter_dir, adapter_name="default", is_trainable=True)
    model.load_adapter(args.start_adapter_dir, adapter_name=ANCHOR, is_trainable=False)
    model.set_adapter("default")
    for name, parameter in model.named_parameters():
        if ".lora_" in name:
            parameter.data = parameter.data.float()  # fp32 adapter weights over bf16 base weights, as in SFT
        parameter.requires_grad_(".lora_" in name and f".{ANCHOR}." not in name)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[opd] {sum(p.numel() for p in trainable):,} trainable parameters", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    warmup = max(0, args.warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / (warmup + 1)))

    replay = load_replay(args.replay_repo, args.replay_file, args.max_replay_tokens) if args.replay_repo else []
    heldout = (
        load_replay(args.replay_repo, args.heldout_file, args.max_replay_tokens)[: args.heldout_samples]
        if args.replay_repo and args.heldout_samples
        else []
    )
    replay_order: list[int] = []
    print(
        f"[opd] KL anchor: {len(replay)} replay samples ({args.replay_per_update} per update, weight "
        f"{args.anchor_weight}), on-policy beta {args.beta}; {len(heldout)} held out for drift",
        flush=True,
    )

    def logprobs_at(ids: list[int], positions: list[int]) -> Any:
        keep = torch.tensor([p - 1 for p in positions], device=device)
        logits = model(input_ids=torch.tensor([ids], device=device), use_cache=False, logits_to_keep=keep).logits[0]
        targets = torch.tensor([ids[p] for p in positions], device=device)
        return logits, chunked_token_logprobs(logits, targets)

    def replay_kl(row: dict, *, reference: str, grad: bool) -> tuple[Any, int]:
        """KL(p_reference || p_theta) summed over a replay sample's completion tokens (reference: the frozen starting
        adapter, or "base")."""
        positions = supervised_positions(row["completion_mask"])
        ids = torch.tensor([row["input_ids"]], device=device)
        keep = torch.tensor(positions, device=device)
        with torch.no_grad():
            if reference == "base":
                with model.disable_adapter():
                    ref = model(input_ids=ids, logits_to_keep=keep).logits[0]
            else:
                with active_adapter(model, ANCHOR, trainable):
                    ref = model(input_ids=ids, logits_to_keep=keep).logits[0]
        with torch.set_grad_enabled(grad):
            return kl_from_logits(model(input_ids=ids, logits_to_keep=keep).logits[0], ref), len(positions)

    def drift() -> dict[str, float]:
        model.eval()
        report = {}
        for reference in ("start", "base"):
            total = tokens = 0.0
            for row in heldout:
                value, count = replay_kl(row, reference=reference, grad=False)
                total, tokens = total + float(value), tokens + count
            report[f"heldout_kl_vs_{reference}"] = total / max(1.0, tokens)
        model.train()
        return report

    report: dict[str, Any] = {"rounds": [], "args": {k: str(v) for k, v in vars(args).items()}}
    if heldout:
        report["drift_start"] = drift()
        print(f"[opd] drift at start: {report['drift_start']}", flush=True)

    vllm_url = f"http://127.0.0.1:{STUDENT_PORT}"
    teacher_url = f"http://127.0.0.1:{TEACHER_PORT}"
    versions = {
        "harness": harness_id,
        "student_vllm": args.student_vllm_version,
        "teacher_vllm": args.teacher_vllm_version,
        "vllm_pin": args.vllm_version,
        "teacher_model": args.teacher_model,
        "student_model": student.model,
        "start_adapter": args.start_adapter,
    }
    if context is not None:
        versions["teacher_context"] = context.label
        versions["teacher_context_tokens"] = len(context.ids)
    if args.allow_vllm_mismatch:
        versions["vllm_mismatch_allowed"] = True
    converter = student.lora.adapter_converter
    policy = policy_name(0)
    http = httpx.Client()

    def run_rollout(factory: Any, row: dict[str, Any]) -> Any:
        _ = factory.capture  # the task's capture proxy, started once
        session = HarnessCaptureSession(factory, row, f"opd-{random.getrandbits(48):x}")
        try:
            failed = session.wait_for_completion()
            session.trace = None if failed else session.fetch_training_trace()
        except Exception as exc:  # an untrainable rollout is dropped, never fatal
            session.failure, session.trace = f"infrastructure: {type(exc).__name__}: {exc}", None
        finally:
            session.close()
        return session

    for round_index in range(1, args.rounds + 1):
        started = time.monotonic()
        counts = round_plan([len(p) for p in pools], shares, args.episodes_per_round)
        work = [(k, row) for k, count in enumerate(counts) for row in cyclers[k].take(count)]
        rng.shuffle(work)
        for factory in factories:
            factory.model = policy
        # (i) the student plays its episodes in the harness.
        with ThreadPoolExecutor(max_workers=args.max_concurrent_rollouts) as pool:
            sessions = list(pool.map(lambda item: (item[0], run_rollout(factories[item[0]], item[1])), work))
        rollout_seconds = time.monotonic() - started
        writer = RecordWriter(rollouts_dir, f"round-{round_index:03d}")
        outcomes, chains, dropped, matches = [], [], 0, []
        for k, session in sessions:
            outcome = outcome_summary(session, round_index, kinds[k])
            outcomes.append(outcome)
            if session.episode is not None and session.result is not None:
                session.episode.metadata.update({"opd_round": round_index, "policy": policy, **versions})
                writer.write(
                    session.episode,
                    session.result,
                    factories[k].harness.native_trace(session.episode),
                    label="opd",
                    round=round_index,
                    policy=policy,
                )
            if session.trace is None:
                continue
            for turn in session.trace.turns[: args.rerender_checks]:
                matches.append(rerender_matches(tokenizer, turn))
            built, lost = episode_chains(
                session.trace.turns,
                think_start=think_start,
                think_end=think_end,
                train_reasoning=args.train_reasoning,
                max_tokens=args.max_train_tokens,
            )
            dropped += lost
            chains.append(built)
        # (ii) the teacher scores every token the student wrote (the engine's ids, exactly).
        scoring = time.monotonic()
        flat = [chain for built in chains for chain in built]
        score = partial(score_chain, http, teacher_url, args.teacher_model, top_k=args.teacher_top_k, context=context)
        with ThreadPoolExecutor(max_workers=args.teacher_concurrency) as pool:
            list(pool.map(score, flat))
        scoring_seconds = time.monotonic() - scoring
        # (iii) updates on the scored chains, episodes split evenly over the round's updates.
        training = time.monotonic()
        order = list(range(len(chains)))
        rng.shuffle(order)
        groups = [order[i :: args.updates_per_round] for i in range(args.updates_per_round)]
        stats = {
            "tokens": 0,
            "reasoning_tokens": 0,
            "ratio": 0.0,
            "clipped": 0,
            "loss": 0.0,
            "anchor": 0.0,
            "beta_kl": 0.0,
            "topk": 0.0,
            "reverse_kl": 0.0,
            "reverse_kl_reasoning": 0.0,
            "agree": 0,
            "grad_norm": [],
        }
        model.train()
        for group in groups:
            batch = [chain for index in group for chain in chains[index]]
            tokens = sum(len(c.positions) for c in batch)
            if not tokens:
                continue
            optimizer.zero_grad(set_to_none=True)
            for chain in batch:
                if not chain.positions:
                    continue
                behaviour = torch.tensor(chain.behaviour, device=device)
                teacher = torch.tensor(chain.teacher, device=device)
                logits, new = logprobs_at(chain.ids, chain.positions)
                loss_tokens, ratio, clipped = opd_surrogate(new, behaviour, teacher, args.epsilon, args.epsilon_high)
                loss = loss_tokens.sum()
                if args.topk_weight > 0 and chain.teacher_top:
                    top_ids = torch.tensor([[t for t, _ in row] for row in chain.teacher_top], device=device)
                    top_lp = torch.tensor([[lp for _, lp in row] for row in chain.teacher_top], device=device)
                    student_top = torch.log_softmax(logits.float(), dim=-1).gather(-1, top_ids)
                    topk = topk_forward_kl(student_top, top_lp)
                    loss = loss + args.topk_weight * topk.sum()
                    stats["topk"] += float(topk.detach().sum())
                if args.beta > 0:
                    with torch.no_grad(), active_adapter(model, ANCHOR, trainable):
                        _, ref = logprobs_at(chain.ids, chain.positions)
                    beta_kl = kl_penalty(new, ref)
                    loss = loss + args.beta * beta_kl.sum()
                    stats["beta_kl"] += float(beta_kl.detach().sum())
                (loss / tokens).backward()
                with torch.no_grad():
                    stats["loss"] += float(loss) / tokens
                    stats["ratio"] += float(ratio.sum())
                    stats["clipped"] += int((ratio != clipped).sum())
                    stats["reverse_kl"] += float((behaviour - teacher).sum())
                    if chain.teacher_top:
                        stats["agree"] += sum(
                            1
                            for p, row in zip(chain.positions, chain.teacher_top, strict=True)
                            if row and row[0][0] == chain.ids[p]
                        )
            if replay and args.replay_per_update and args.anchor_weight > 0:
                picks = []
                for _ in range(args.replay_per_update):
                    if not replay_order:
                        replay_order = list(range(len(replay)))
                        rng.shuffle(replay_order)
                    picks.append(replay[replay_order.pop()])
                anchor_tokens = sum(len(supervised_positions(r["completion_mask"])) for r in picks)
                for row in picks:
                    value, _ = replay_kl(row, reference="start", grad=True)
                    (args.anchor_weight * value / max(1, anchor_tokens)).backward()
                    stats["anchor"] += float(value.detach()) / max(1, anchor_tokens)
            stats["grad_norm"].append(float(torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)))
            optimizer.step()
            scheduler.step()
            stats["tokens"] += tokens
        for built in chains:
            for chain in built:
                stats["reasoning_tokens"] += len(chain.reasoning)
                stats["reverse_kl_reasoning"] += sum(
                    b - t for b, t in zip(chain.reasoning_behaviour, chain.teacher_reasoning or [], strict=False)
                )
        training_seconds = time.monotonic() - training
        # (iv) the new adapter plays the next round.
        if stats["tokens"]:
            raw = output / "rounds" / f"round-{round_index:03d}"
            model.save_pretrained(str(raw), selected_adapters=["default"])
            served = prepare_text_adapter(str(raw), output / "served" / policy_name(round_index), converter)
            http.post(
                f"{vllm_url}/v1/load_lora_adapter",
                json={"lora_name": policy_name(round_index), "lora_path": served},
                timeout=600,
            ).raise_for_status()
            if round_index >= 2:
                with suppress(Exception):
                    http.post(
                        f"{vllm_url}/v1/unload_lora_adapter",
                        json={"lora_name": policy_name(round_index - 2)},
                        timeout=120,
                    )
            policy = policy_name(round_index)
        tokens = max(1, stats["tokens"])
        checked = [m for m in matches if m is not None]
        record = {
            "round": round_index,
            "policy_played": policy_name(round_index - 1),
            "episodes": len(sessions),
            "trainable_episodes": len(chains),
            "chains": len(flat),
            "trained_tokens": stats["tokens"],
            "masked_reasoning_tokens": stats["reasoning_tokens"],
            "dropped_tokens": dropped,
            "reverse_kl_per_token": stats["reverse_kl"] / tokens,
            "reverse_kl_per_reasoning_token": stats["reverse_kl_reasoning"] / max(1, stats["reasoning_tokens"]),
            "teacher_top1_agreement": stats["agree"] / tokens if args.teacher_top_k else None,
            "importance_ratio_mean": stats["ratio"] / tokens,
            "clip_fraction": stats["clipped"] / tokens,
            "loss": stats["loss"],
            "anchor_kl_per_token": stats["anchor"] / max(1, len(stats["grad_norm"])),
            "beta_kl_per_token": stats["beta_kl"] / tokens,
            "topk_ce_per_token": stats["topk"] / tokens,
            "grad_norm": stats["grad_norm"],
            "lr": scheduler.get_last_lr()[0],
            "rerender_exact": f"{sum(checked)}/{len(checked)}" if matches else None,
            "rerender_errors": sum(1 for m in matches if m is None),
            "behaviour": summarize_round(outcomes, call_limits),
            "seconds": {
                "rollouts": round(rollout_seconds),
                "teacher": round(scoring_seconds),
                "train": round(training_seconds),
                "total": round(time.monotonic() - started),
            },
            **versions,
        }
        report["rounds"].append(record)
        print("[opd] " + json.dumps(record), flush=True)
        with metrics_path.open("a") as handle:
            handle.write(record_line(record))
        with (output / "outcomes.jsonl").open("a") as handle:
            for outcome in outcomes:
                handle.write(record_line(outcome))
        if args.rollouts_repo:
            publish(
                rollouts_dir,
                args.rollouts_repo,
                harness_id,
                "+".join(kinds),
                collection=args.collection,
                note=f"OPD rollouts of {args.start_adapter} with teacher {args.teacher_model}, {harness_id}",
                served_by=f"vllm@{args.student_vllm_version}",
            )

    if heldout:
        report["drift_end"] = drift()
        print(f"[opd] drift at end: {report['drift_end']}", flush=True)
    report["versions"] = versions
    model.save_pretrained(str(output), selected_adapters=["default"])
    nested = output / "default"  # PEFT writes a non-"default" selection into a subfolder; "default" stays at the top
    if nested.is_dir():
        for item in nested.iterdir():
            shutil.move(str(item), output / item.name)
    tokenizer.save_pretrained(str(output))
    (output / "opd_report.json").write_text(json.dumps(report, indent=1))
    if args.hub_model_id:
        from huggingface_hub import HfApi

        api = HfApi()
        created = not api.repo_exists(args.hub_model_id)
        api.create_repo(args.hub_model_id, private=False, exist_ok=True)  # models are public from the start
        if created:
            join_collection(args.hub_model_id, "model", args.collection, args.collection_note)
        api.upload_folder(
            repo_id=args.hub_model_id,
            folder_path=str(output),
            allow_patterns=[
                "adapter_*",
                "tokenizer*",
                "*.jinja",
                "special_tokens_map.json",
                "opd_report.json",
                "metrics.jsonl",
                "outcomes.jsonl",
            ],
            commit_message=f"OPD adapter after {args.rounds} rounds",
        )
        print(f"[opd] pushed the adapter to {args.hub_model_id}", flush=True)


# --------------------------------------------------------------------------------------------------
# Launcher and arguments
# --------------------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Start the teacher and student vLLM servers, then train in a child process",
    )
    parser.add_argument("--task", action="append", required=True, help="A task file whose train rows prompt rollouts")
    parser.add_argument("--task-share", action="append", type=float, help="Share of each round's episodes per --task")
    parser.add_argument("--split", default="train")
    parser.add_argument("--harness", required=True)
    parser.add_argument("--student", required=True)
    parser.add_argument("--profiles", action="append", default=[])
    parser.add_argument("--start-adapter", required=True, help="The starting LoRA adapter (Hub id or folder)")
    parser.add_argument("--start-adapter-dir", default="", help=argparse.SUPPRESS)  # set by --launch
    parser.add_argument("--teacher-model", required=True, help="Teacher with the student's tokenizer (served locally)")
    parser.add_argument("--teacher-top-k", type=int, default=1, help="Teacher top-k logprobs per position (0: none)")
    parser.add_argument("--teacher-concurrency", type=int, default=4)
    parser.add_argument(
        "--teacher-context-file",
        default="",
        help="Text spliced into the teacher's system message only (e.g. a SKILL.md); the student never sees it",
    )
    parser.add_argument("--teacher-max-model-len", type=int, default=65536)
    parser.add_argument("--teacher-gpu-memory", type=float, default=0.85)
    parser.add_argument("--teacher-batched-tokens", type=int, default=4096)
    parser.add_argument("--teacher-vllm-extra-args", default="")
    parser.add_argument("--student-gpu-memory", type=float, default=0.3)
    parser.add_argument("--teacher-device", default="0")
    parser.add_argument("--train-device", default="1", help="GPU of the trainer and the student's vLLM")
    parser.add_argument("--vllm-version", default=VLLM_VERSION)
    parser.add_argument("--student-vllm-version", default="", help=argparse.SUPPRESS)  # set by --launch
    parser.add_argument("--teacher-vllm-version", default="", help=argparse.SUPPRESS)  # set by --launch
    parser.add_argument(
        serving.MISMATCH_FLAG,
        action="store_true",
        help="Serve even when vLLM is not the pinned version (warns; recorded)",
    )
    # rounds
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--episodes-per-round", type=int, default=16)
    parser.add_argument("--updates-per-round", type=int, default=1)
    parser.add_argument("--max-concurrent-rollouts", type=int, default=16)
    parser.add_argument("--max-model-calls", type=int, default=32)
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Rollout sampling temperature (1.0: the reverse-KL estimate is unbiased)",
    )
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-train-tokens", type=int, default=49152)
    parser.add_argument(
        "--rerender-checks",
        type=int,
        default=4,
        help="Calls per episode whose template re-render is compared with the engine's ids",
    )
    # loss
    parser.add_argument(
        "--train-reasoning",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also train the student's reasoning tokens (default: masked, as recipe (a))",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--epsilon-high", type=float, default=0.28)
    parser.add_argument("--topk-weight", type=float, default=0.0, help="Weight of the teacher top-k cross-entropy")
    parser.add_argument(
        "--beta", type=float, default=0.0, help="On-policy k3 KL to the starting adapter on the trained tokens (0: off)"
    )
    parser.add_argument("--replay-repo", default="", help="KL-anchor replay pool (the SFT stage's)")
    parser.add_argument("--replay-file", default="replay/pool.jsonl")
    parser.add_argument("--heldout-file", default="replay/heldout.jsonl")
    parser.add_argument("--heldout-samples", type=int, default=100)
    parser.add_argument("--replay-per-update", type=int, default=3)
    parser.add_argument(
        "--anchor-weight",
        type=float,
        default=1.0,
        help="Weight of KL(p_start || p_theta) per replay token, against the starting adapter",
    )
    parser.add_argument("--max-replay-tokens", type=int, default=8192)
    parser.add_argument("--attention-chunk-size", type=int, default=1024)
    # rubrics, outputs
    parser.add_argument("--judge", default="", help="Judge of the logged reward's judge rubrics (default: the task's)")
    parser.add_argument("--bill-to", default="")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "agent-distill-cache")
    parser.add_argument("--output-dir", default="/opd")
    parser.add_argument("--hub-model-id", default="")
    parser.add_argument("--rollouts-repo", default="", help="Private dataset of the rollouts (records and sessions)")
    parser.add_argument("--collection", default="")
    parser.add_argument("--collection-note", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.task_share = parse_shares(args.task, args.task_share)
    return args


def adapter_rank(path: str) -> int:
    return int(json.loads((Path(path) / "adapter_config.json").read_text())["r"])


def main(argv: list[str] | None = None) -> None:
    from agent_distill.config import load_profile

    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if not args.launch:
        train(args)
        return
    profiles = [Path(p) for p in args.profiles]
    student = load_profile("students", args.student, profiles)
    from agent_distill.harnesses.base import load_harness
    from agent_distill.stages.eval import refuse_public

    refuse_public(args.rollouts_repo)  # before any GPU time: rollouts never go into a public dataset
    load_harness(load_profile("harnesses", args.harness, profiles)).install(args.cache)
    snapshot, served = download_adapter(args.start_adapter, args.cache, student.lora.adapter_converter)
    logs = Path(args.output_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    teacher = student_server = None
    try:
        teacher = start_server(teacher_vllm_command(args), args.teacher_device, logs / "teacher-vllm.log")
        student_server = start_server(
            student_vllm_command(args, student, served, adapter_rank(served)),
            args.train_device,
            logs / "student-vllm.log",
        )
        runtimes = {}
        for role, port, process, log in (
            ("teacher", TEACHER_PORT, teacher, "teacher-vllm.log"),
            ("student", STUDENT_PORT, student_server, "student-vllm.log"),
        ):
            url = f"http://127.0.0.1:{port}"
            wait_healthy(url, process, logs / log)
            runtimes[role] = serving.confirm(None, args.vllm_version, url, allow_mismatch=args.allow_vllm_mismatch)
            print(f"[launch] {role} vLLM ready ({runtimes[role].id}, pin {args.vllm_version})", flush=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.train_device}
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        child = [arg for arg in argv if arg != "--launch"] + [
            "--start-adapter-dir",
            snapshot,
            "--student-vllm-version",
            runtimes["student"].version,
            "--teacher-vllm-version",
            runtimes["teacher"].version,
        ]
        code = subprocess.call([sys.executable, "-m", "agent_distill.stages.opd", *child], env=env)
        if code:
            for log in ("teacher-vllm.log", "student-vllm.log"):
                with suppress(Exception):
                    print(f"--- {log} (tail) ---\n" + (logs / log).read_text()[-4000:], flush=True)
            raise SystemExit(code)
    finally:
        stop(student_server)
        stop(teacher)


if __name__ == "__main__":
    main()
