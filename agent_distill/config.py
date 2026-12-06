"""Profiles (teachers, students, harnesses) and run configuration (DESIGN.md §2).

One TOML file per profile. Built-in profiles live in `agent_distill/profiles/<kind>/`; a project's own
`profiles/<kind>/` folder (next to its run.toml, or `--profiles DIR`) adds or shadows them. Fields left out take
the defaults below, which describe Qwen3.5 on H200 (url-extraction's defaults).

A run is a `run.toml`:

    task = "examples/paper-urls"
    teacher = "glm-5.2"
    student = "qwen3.5-9b"
    harness = "opencode@1.2.4"

    [hub]
    namespace = "my-org"
    bill_to = "huggingface"
    collection = "my-org/..."

    [eval]
    splits = ["test"]
"""

from __future__ import annotations

import dataclasses
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args, get_type_hints

BUILTIN_PROFILES = Path(__file__).resolve().parent / "profiles"
QWEN35_TEXT_LORA_TARGETS = (
    "down_proj,gate_proj,in_proj_a,in_proj_b,in_proj_qkv,in_proj_z,k_proj,o_proj,out_proj,q_proj,up_proj,v_proj"
)
DEFAULT_TRAIN_IMAGE = "huggingface/trl"
UV_IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm"


# --------------------------------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------------------------------


@dataclass
class TraceSettings:
    concurrency: int = 4
    attempts_per_row: int = 1
    accept_partial: bool = True
    episode_timeout: float = 180
    max_tool_calls: int = 20
    shards: int = 3
    flavor: str = "cpu-upgrade"
    timeout: str = "12h"
    baseline_concurrency: int = 4


@dataclass
class Price:
    input: float = 0.0  # USD per 1M tokens
    output: float = 0.0


@dataclass
class Teacher:
    name: str
    model: str  # Hub id
    revision: str = ""  # Hub commit sha for self-served checkpoints with custom code
    provider: str = ""  # Inference Providers pin ("" = automatic); also the `:provider` suffix of the model id
    opencode_model: str = ""  # OpenCode PROVIDER/MODEL (default: huggingface/<model>[:provider])
    opencode_model_entry: dict[str, Any] = field(default_factory=dict)
    capabilities: list[str] = field(default_factory=list)  # e.g. ["image_input"]
    # What harnesses that declare the model themselves (Pi) are told; OpenCode uses `opencode_model_entry`.
    context: int = 131072
    # Frontier teachers reason before their first tool call (Pi sends no thinking setting, they think anyway); a
    # page-writing turn needed more than 32k tokens in 4 of 12 HTML pilot episodes.
    max_output_tokens: int = 65536
    # Fields added to every chat-completion request body that does not set them itself, by the stage process's key
    # proxy (the harness never sees them), e.g. a model's recommended sampling: {temperature = 0.6, top_p = 0.95,
    # top_k = 20}. Recorded in the run's manifest with the rest of the profile.
    request_params: dict[str, Any] = field(default_factory=dict)
    price: Price = field(default_factory=Price)
    notes: str = ""
    traces: TraceSettings = field(default_factory=TraceSettings)
    # Optional vLLM serving config for a self-served open model used as teacher (otherwise HF Inference Providers).
    serve: ServeSettings | None = None

    @property
    def routed_model(self) -> str:
        return f"{self.model}:{self.provider}" if self.provider else self.model

    @property
    def opencode_id(self) -> str:
        return self.opencode_model or f"huggingface/{self.routed_model}"

    def revision_of(self, model: str) -> str | None:
        """The pinned revision when `model` is this profile's base model."""
        return (self.revision or None) if model == self.model else None


@dataclass
class ServeSettings:
    image: str = DEFAULT_TRAIN_IMAGE
    vllm: str = "pep723"  # "pep723": install vllm==vllm_version; "image": use the image's `vllm`
    vllm_version: str = "0.34.0"  # the version the Qwen3.5 evaluations published before PR #39 were served with
    flavor: str = "h200"
    timeout: str = "4h"
    deps: list[str] = field(default_factory=list)
    tool_call_parser: str = "qwen3_coder"
    reasoning_parser: str = ""
    enforce_eager: bool = True
    language_model_only: bool = True
    max_model_len: int = 65536
    max_output_tokens: int = 1024
    gpu_memory_utilization: float = 0.85
    vllm_extra_args: str = ""
    # Sampling for evaluation serving (vLLM --override-generation-config), e.g. a thinking student's decoding. The probe
    # and GRPO never use it: they sample at their own temperature (untruncated, for GRPO's logprobs).
    generation_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoraSettings:
    rank: int = 32
    sft_target_modules: str = QWEN35_TEXT_LORA_TARGETS
    grpo_target_modules: str = ""
    adapter_converter: str = ""


@dataclass
class SFTSettings:
    image: str = DEFAULT_TRAIN_IMAGE
    flavor: str = "h200"
    timeout: str = "8h"
    deps: list[str] = field(default_factory=list)
    model_class: str = ""
    train_patch: str = ""
    keep_reasoning: bool = False
    # KL replay by default for this student (the cross-format recipe, `stages.sft --replay-repo`); a run's
    # `[sft] replay` overrides it.
    replay: bool = False
    args: list[str] = field(
        default_factory=lambda: [
            "--no-4bit",
            "--max-length",
            "32768",
            "--epochs",
            "1",
            "--full-trajectory",
            "--save-steps",
            "50",
        ]
    )


@dataclass
class MergeSettings:
    method: str = "peft"
    model_class: str = ""
    image: str = DEFAULT_TRAIN_IMAGE
    flavor: str = "a100-large"
    timeout: str = "2h"
    deps: list[str] = field(default_factory=lambda: ["torchvision", "pillow"])
    replace_deps: bool = False


@dataclass
class ProbeSettings:
    flavor: str = ""
    timeout: str = "5h"
    shards: int = 4
    sample: int = 300
    k: int = 4
    concurrency: int = 8
    temperature: float = 0.8
    episode_timeout: float = 180
    args: list[str] = field(default_factory=list)


@dataclass
class GRPOSettings:
    image: str = DEFAULT_TRAIN_IMAGE
    flavor: str = "h200x2"
    timeout: str = "8h"
    backend: str = "trl"
    deps: list[str] = field(default_factory=list)
    args: list[str] = field(default_factory=lambda: ["--max-concurrent-rollouts", "32"])


@dataclass
class Student:
    name: str
    model: str
    # Hub revision of `model` (a commit sha). Set it for checkpoints with custom code (`trust_remote_code`): SFT, the
    # replay pool and evaluation serving of the base model then load exactly the reviewed code and weights.
    revision: str = ""
    # Run the checkpoint's own Python code (`trust_remote_code`) in the SFT, replay, merge and GRPO stages. Off by
    # default: only a profile whose model needs custom code opts in, and it must pin `revision` to the reviewed commit.
    # The opt-in also covers checkpoints derived from the base (merged adapters carry its code files); vLLM serving
    # takes the same flag from `[serve] vllm_extra_args`.
    trust_remote_code: bool = False
    notes: str = ""
    requires: list[str] = field(default_factory=list)
    serve: ServeSettings = field(default_factory=ServeSettings)
    lora: LoraSettings = field(default_factory=LoraSettings)
    sft: SFTSettings = field(default_factory=SFTSettings)
    merge: MergeSettings = field(default_factory=MergeSettings)
    probe: ProbeSettings = field(default_factory=ProbeSettings)
    grpo: GRPOSettings = field(default_factory=GRPOSettings)

    def __post_init__(self) -> None:
        if self.trust_remote_code and not self.revision:
            raise ValueError(
                f"student {self.name!r}: trust_remote_code needs a pinned `revision` (the reviewed commit)"
            )

    def revision_of(self, model: str) -> str | None:
        """The pinned revision when `model` is this profile's base model (never for merged or other checkpoints)."""
        return (self.revision or None) if model == self.model else None

    def hooks(self) -> dict[str, str]:
        """Profile field -> the `module[:function]` hook it names (DESIGN.md §2): the modules must be staged with
        the job code (`requires`) or ship in the agent_distill package."""
        named = {
            "lora.adapter_converter": self.lora.adapter_converter,
            "sft.train_patch": self.sft.train_patch,
            "merge.method": "" if self.merge.method == "peft" else self.merge.method,
        }
        return {key: value for key, value in named.items() if value}


@dataclass
class Download:
    url: str = ""  # may contain {version} and {arch} (x64 / arm64)
    sha256: dict[str, str] = field(default_factory=dict)  # arch -> sha256 of the download


@dataclass
class HarnessProfile:
    name: str  # e.g. "opencode"
    version: str  # exact pinned version
    adapter: str  # module:Class implementing agent_distill.harnesses.base.Harness
    answer_mode: str = "native"  # native | submit_tool | final_json
    download: Download = field(default_factory=Download)
    notes: str = ""

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"


RUN_NAME = re.compile(r"[A-Za-z0-9_-]+")


def slugify(name: str) -> str:
    return "".join(char for char in name.lower().replace(".", "").replace("@", "-") if char.isalnum() or char == "-")


def _dataclass_type(hint: Any) -> type | None:
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        return hint
    for arg in get_args(hint):
        if isinstance(arg, type) and dataclasses.is_dataclass(arg):
            return arg
    return None


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        target = _dataclass_type(hints.get(key))
        if target is not None and isinstance(value, dict):
            kwargs[key] = _build(target, value, f"{where}.{key}")
        else:
            kwargs[key] = value
    return cls(**kwargs)


@dataclass
class JudgeProfile:
    """A judge model (DESIGN.md §10): the Gemini API or an OpenAI-compatible model on the HF router."""

    name: str
    model: str
    api: str = "router"  # router | gemini
    key_env: str = ""  # default: HF_TOKEN (router) / GEMINI_API_KEY (gemini)
    capabilities: list[str] = field(default_factory=list)  # e.g. ["image_input"]
    max_tokens: int = 1024
    price: Price = field(default_factory=Price)
    notes: str = ""


KINDS = {"teachers": Teacher, "students": Student, "harnesses": HarnessProfile, "judges": JudgeProfile}


def profile_dirs(kind: str, extra: list[Path] | None = None) -> list[Path]:
    """Search order: project folders first (they shadow built-ins), then the built-in profiles."""
    return [*(Path(p) / kind for p in extra or []), BUILTIN_PROFILES / kind]


def load_profile(kind: str, name: str, extra: list[Path] | None = None) -> Any:
    """Load a profile by name (`qwen3.5-9b`, `opencode@1.2.4`) or path (`my/profile.toml`)."""
    cls = KINDS[kind]
    if name.endswith(".toml"):
        candidates = [Path(name)]
    else:
        candidates = [folder / f"{name}.toml" for folder in profile_dirs(kind, extra)]
    for path in candidates:
        if path.exists():
            with path.open("rb") as handle:
                return _build(cls, tomllib.load(handle), str(path))
    available = ", ".join(available_profiles(kind, extra)) or "none"
    raise FileNotFoundError(f"No {kind[:-1]} profile {name!r} (available: {available})")


def available_profiles(kind: str, extra: list[Path] | None = None) -> list[str]:
    return sorted({path.stem for folder in profile_dirs(kind, extra) for path in folder.glob("*.toml")})


# --------------------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------------------


@dataclass
class HubSettings:
    namespace: str = ""
    bill_to: str = ""  # X-HF-Bill-To for Inference Providers and --namespace for Jobs ("" = your account)
    collection: str = ""
    # Upload raw harness logs to the always-private `-raw` datasets. False keeps them in the jobs only (e.g. when the
    # account's private storage is full); the episodes and sessions, which rescoring reads, are uploaded either way.
    raw_logs: bool = True


@dataclass
class EvalSettings:
    splits: list[str] = field(default_factory=lambda: ["test"])
    limit: int = 50  # first N rows of each split after the task's filter
    # Episodes per row (independent samples, all recorded with their `attempt` number), for a mean pass rate per
    # question instead of one noisy verdict; analyses that compare to single-run results use attempt 1.
    attempts: int = 1
    concurrency: int = 8
    flavor: str = ""  # GPU of the students' eval jobs (default: the student profile's [serve] flavor)
    job_timeout: str = ""  # their job timeout (default: the student profile's [serve] timeout)
    timeout: float = 180
    max_tool_calls: int = 15
    # Which models to evaluate: variants of this run (base, sft, grpo, teacher) ...
    variants: list[str] = field(default_factory=lambda: ["base", "sft", "grpo", "teacher"])
    # ... or explicit models, label -> "model[+adapter]" (replaces `variants`)
    models: dict[str, str] = field(default_factory=dict)
    answer_retry: bool = False  # OpenCode 2.x: ask once for the JSON answer when an episode ends without one
    # OpenCode: a bash call naming a missing `workdir` fails with an error the model sees (instead of hanging until
    # the episode times out). Off only for parity runs that must match the reference harness exactly.
    workdir_guard: bool = True
    # Run against an MCP server whose live tool list no longer matches the task's snapshot (sets
    # AGENT_DISTILL_ALLOW_MCP_DRIFT=1 in the eval jobs; each record keeps both digests and the live server version).
    # For a drift the model cannot see (e.g. an `outputSchema` change); refresh the snapshot otherwise.
    allow_mcp_drift: bool = False
    # The eval and probe jobs' `--max-reasoning-leak-rate` (None: the stage default, 20%; negative: never stop, only
    # mark and count). Only for a student served the way a reference result was, reasoning in its visible content
    # included (e.g. `qwen3.5-4b`, thinking on without a reasoning parser, as url-extraction served Qwen3.5-4B).
    max_reasoning_leak_rate: float | None = None


@dataclass
class TracesRun:
    split: str = "train"
    start: int = 0  # first row index after the task's train filter
    limit: int | None = None  # first N train rows after the task's train filter, in total over the shards (None: all)
    shards: int | None = None  # default: the teacher profile's
    attempts: int | None = None  # default: the teacher profile's
    concurrency: int | None = None  # default: the teacher profile's
    timeout: str = ""  # job timeout (default: the teacher profile's [serve] or [traces] timeout)


@dataclass
class SFTRun:
    args: list[str] = field(default_factory=list)  # appended after the student profile's [sft] args
    flavor: str = ""  # default: the student profile's
    timeout: str = ""  # default: the student profile's
    # Cross-format recipe (stages.sft): KL replay on the `replay` dataset, CoT-proxies from the `summaries` dataset
    # (repos default to the run's own `<run>-replay` / `<run>-summaries`; `[repos]` can point to shared ones).
    replay: bool | None = None  # None: the student profile's `[sft] replay`
    summaries: bool = False


@dataclass
class AnnotateRun:
    model: str = "Qwen/Qwen3-4B-Instruct-2507"  # the CoT-proxy annotator (stages.annotate)
    flavor: str = ""  # default: the student's serving flavor
    timeout: str = "1h"


@dataclass
class ReplayRun:
    size: int = 1000  # the initial student's out-of-domain generations (stages.replay)
    heldout: int = 100  # more, held out for the drift probe
    max_tokens: int = 4096
    timeout: str = "2h"


@dataclass
class GRPORun:
    args: list[str] = field(default_factory=list)  # appended after the recipe defaults and the profile's args
    timeout: str = ""  # default: the student profile's
    # default: the student profile's (two GPUs). One GPU works for the `simple` backend with vLLM and the trainer
    # sharing it (`--vllm-device 0 --train-device 0 --gpu-memory-utilization 0.3`), as the OPD stage does.
    flavor: str = ""
    use_probe: bool = True  # train on the difficulty probe's qualified rows (difficulty/ in the eval dataset)
    # The policy the probe and GRPO start from, and the base GRPO's adapter merges into: a Hub model id (e.g. the
    # untrained student, for GRPO with no SFT step). Default: the run's own merged SFT checkpoint (`sft-merged`).
    start: str = ""


@dataclass
class OPDRun:
    """On-policy distillation (`stages.opd`): the student plays in the harness, a same-tokenizer teacher scores its
    tokens. Every list or value here can be overridden by `args` (passed last)."""

    start: str = ""  # the starting LoRA adapter (default: the run's own `lora` repo)
    teacher_model: str = ""  # the teacher served locally (default: the run's teacher profile's `model`)
    tasks: list[str] = field(default_factory=list)  # task files whose train rows prompt rollouts (default: the run's)
    shares: list[float] = field(default_factory=list)  # share of each round's episodes per task (default: even)
    teacher_context: str = ""  # a file of the task folder only the teacher sees, in its system message (a SKILL.md)
    flavor: str = "h200x2"  # GPU 0: the teacher's vLLM; GPU 1: the trainer and the student's vLLM
    timeout: str = "6h"
    deps: list[str] = field(default_factory=list)  # default: pipeline.OPD_DEPS
    args: list[str] = field(default_factory=list)


@dataclass
class ProbeRun:
    split: str = "train"
    sample: int | None = None  # default: the student profile's [probe] values
    k: int | None = None
    shards: int | None = None
    timeout: str = ""  # default: the student profile's
    flavor: str = ""  # default: the student profile's [probe] flavor, else its serving flavor


@dataclass
class Budget:
    traces_usd: float = 0.0  # 0 = no cap
    judge_usd: float = 0.0
    gpu_usd: float = 0.0


@dataclass
class RunConfig:
    task: str
    student: str
    harness: str
    teacher: str = ""
    judge: str | None = None  # judge profile for judge rubrics (None: the task's; "" for none)
    name: str = ""
    stages: list[str] = field(default_factory=lambda: ["eval"])
    hub: HubSettings = field(default_factory=HubSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)
    traces: TracesRun = field(default_factory=TracesRun)
    sft: SFTRun = field(default_factory=SFTRun)
    annotate: AnnotateRun = field(default_factory=AnnotateRun)
    replay: ReplayRun = field(default_factory=ReplayRun)
    probe: ProbeRun = field(default_factory=ProbeRun)
    grpo: GRPORun = field(default_factory=GRPORun)
    opd: OPDRun = field(default_factory=OPDRun)
    budget: Budget = field(default_factory=Budget)
    repos: dict[str, str] = field(default_factory=dict)  # override any artifact repo by suffix: {"eval": "..."}
    # Serve even when a job's vLLM is not its profile's `[serve] vllm_version` (`distill run --allow-vllm-mismatch`):
    # the stages warn, and record the override in the manifest and in every episode's metadata.
    allow_vllm_mismatch: bool = False
    profiles: list[str] = field(default_factory=list)  # extra profile folders, relative to the run.toml
    base_dir: str = "."  # where the run.toml lives (relative paths resolve against it)

    def path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else Path(self.base_dir) / path

    @property
    def profile_paths(self) -> list[Path]:
        return [self.path(p) for p in self.profiles] + [Path(self.base_dir) / "profiles"]


def load_run(path: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
    """Read a run.toml and apply `overrides` (dotted keys, e.g. {"eval.splits": ["validation"]})."""
    path = Path(path)
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    for dotted, value in (overrides or {}).items():
        target = data
        *parents, leaf = dotted.split(".")
        for key in parents:
            target = target.setdefault(key, {})
        target[leaf] = value
    data.setdefault("base_dir", str(path.resolve().parent))
    name = data.get("name")
    if name and not RUN_NAME.fullmatch(str(name)):
        # The name becomes HF Jobs labels, which allow only these characters: without this check `distill run` stages
        # the job code (a `<name>-code` repo) and only then has every job refused. Default names are slugified.
        raise ValueError(f"{path}: name {name!r} may contain only letters, digits, '-' and '_' (HF Jobs labels)")
    return _build(RunConfig, data, str(path))
