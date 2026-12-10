# agent-distill: design

Status: agreed in the design interview of 2026-11-22/23. Nothing here is implemented yet. The milestones at
the end are a proposal and need a go before work starts.

agent-distill turns a frontier agent running inside a real agent harness into a small fine-tuned open model
that runs inside the same harness. It works for any task that can be verified and uses the TRL + OpenEnv +
Hugging Face stack. The recipe is the one proven in
[url-extraction](https://github.com/NielsRogge/url-extraction): collect teacher traces in the harness, filter
them with the task's verifier, run SFT, run GRPO in the unmodified harness with the same verifier as reward,
then evaluate in the same harness. agent-distill packages that recipe as a library and CLI and makes it
general across tasks, harnesses, teachers and students. url-extraction remains the research log, and its task
becomes the first example here.

## Contents

1. [Scope and principles](#1-scope-and-principles)
2. [Package, CLI and configuration](#2-package-cli-and-configuration)
3. [Tasks](#3-tasks)
4. [Rubrics](#4-rubrics)
5. [Episodes and traces](#5-episodes-and-traces)
6. [Harness adapters](#6-harness-adapters)
7. [Pipeline stages](#7-pipeline-stages)
8. [Hub, safety and cost](#8-hub-safety-and-cost)
9. [Example 1: paper URLs (parity with url-extraction)](#9-example-1-paper-urls-parity-with-url-extraction)
10. [Example 2: stunning HTML pages](#10-example-2-stunning-html-pages)
11. [Porting from url-extraction](#11-porting-from-url-extraction)
12. [Related work and positioning](#12-related-work-and-positioning)
13. [Testing and CI](#13-testing-and-ci)
14. [Milestones](#14-milestones)
15. [Open items](#15-open-items)

## 1. Scope and principles

- **A task is** a dataset, a prompt, an answer contract, a set of rubrics, and optionally a workspace setup.
- **Teachers** are frontier models served through HF Inference Providers. **Students** are open models served
  by vLLM and trained with LoRA (SFT, then GRPO).
- **One harness per run.** Teacher traces, SFT data, GRPO rollouts and evaluation all happen in the same
  harness at the same pinned version. Training a separate LoRA per harness is a later step; the design keeps
  room for it but does not build it.
- **Harnesses:** OpenCode 1.2.4, OpenCode 2.3.2 and Pi 1.6.0, nothing else for now. The first release (M3)
  ships the two OpenCode adapters (1.2.4 for parity, 2.3.2 for evaluation; 2.3.2 GRPO capture follows in M6);
  Pi follows in M4.
- **Compute:** HF Jobs only, for now.
- **Parity:** the same rubric set accepts teacher traces, rewards GRPO rollouts and scores evaluation. The
  only allowed differences are explicitly tagged rubrics, and tests check them.
- **Traces** are published in a form the Hub's
  [agent-traces viewer](https://huggingface.co/docs/hub/en/agent-traces) opens: Pi session format.
- **Safety:** no credentials in agent environments or written records; datasets are private until a
  credential scan passes; nothing on the Hub is ever deleted by the tool.

Out of scope for now: vision students, because TRL's async GRPO and the OpenEnv capture trace are text-only
(see §10); compute other than HF Jobs; harnesses other than OpenCode and Pi; training and merging LoRAs
across several harnesses.

## 2. Package, CLI and configuration

- The distribution is `agent-distill`, the import package is `agent_distill`, and the CLI is `distill`.
- Tooling: Python 3.12, `uv`, `hatchling`, `ruff`, `pytest`.
- License: Apache-2.0 once the repository is public. Until then it stays private with no LICENSE file.

```
agent_distill/
  task.py            Task, DatasetSpec, Limits
  episode.py         Episode, ToolEvent (normalized tool kinds), ModelCall (token capture)
  rubrics/           Rubric decorators, RubricSet, combinators, judge client and cache, compat shims
  harnesses/         base.py (Harness protocol), opencode_v1.py, opencode_v2.py, pi.py (+ pi extension, TS),
                     opencode_v1_reader.py (stored V1 messages -> Episode)
  export/            pi_session.py (Episode -> Pi v3 session), cards.py
  stages/            traces, sft, merge, probe, grpo (trl, simple), eval, publish, rescore
  jobs/              staging (wheel + task folder), launcher, manifests, budget
  profiles/          built-in TOML: teachers/, students/, harnesses/, judges/
  credentials.py     redaction + scan (ported)
  hooks.py           module:function resolution (ported)
  cli.py             distill ...
examples/
  paper-urls/        task.py, rubrics.py, system_prompt.txt, run.toml, README (results, dataset pointers)
  html-pages/        task.py, rubrics.py, concepts/, preview/ (CLI tool), gallery/, run.toml, README
docs/
  DESIGN.md
```

### Configuration

- **Tasks are Python.** A task's `task.py` exports a `task = Task(...)` object, because rubrics are code.
- **Teachers, students, harnesses and judges are TOML profiles.** The library ships built-in profiles, and
  a local `profiles/` folder in the user's project can add new ones or override built-in ones.
- **A run is a `run.toml`**, and any field can be overridden by a CLI flag:

```toml
task = "examples/paper-urls/task.py"
teacher = "glm-5.3"
student = "qwen3.5-4b"
harness = "opencode@1.2.4"
judge = "gemini-4-hydrogen"        # only when the task has judge rubrics
stages = ["traces", "sft", "merge", "probe", "grpo", "eval", "publish"]

[hub]
namespace = "agent-distillation-hf"
bill_to = "huggingface"            # X-HF-Bill-To for Inference Providers, --namespace for Jobs
collection = "agent-distillation-hf/agent-distillation-6b09e6966000e7910fd46633"

[budget]                           # see §8
traces_usd = 150
judge_usd = 100
grpo_gpu_hours = 40

[limits]                           # overrides Task.limits
timeout = 180
max_tool_calls = 15
```

Example commands:

```bash
distill run examples/paper-urls/run.toml
distill run examples/paper-urls/run.toml --stages eval --splits test --dry-run
distill rescore --task examples/paper-urls/task.py --repo nielsr/qwen35-9b-url-agent-eval
distill smoke examples/html-pages/run.toml       # 2-episode end-to-end check on HF Jobs
```

The existing url-extraction semantics carry over:

- `--stages` runs a subset of stages.
- `--dry-run` prints every job (image, flavor, full command) without launching it.
- `--wait` and detached single stages behave as in url-extraction.
- Each repo name can be overridden individually.

### Profiles

The profile schema is url-extraction's `harness/profiles.py` with the URL-specific fields removed.

**Teacher profile**

| Field | Meaning |
|---|---|
| `model` | Model id. A provider pin is part of the id, e.g. `:deepinfra`. |
| `provider` | Documentation only. |
| `capabilities` | e.g. `image_input`, for later use. |
| `[traces]` | `concurrency`, `attempts_per_row`, `episode_timeout`, `max_tool_calls`, `shards`, `flavor`, `timeout`. |
| `price` | USD per million input and output tokens, used by the budget (§8). |

**Student profile**

Unchanged from url-extraction: `[serve]`, `[lora]`, `[sft]`, `[merge]`, `[probe]` and `[grpo]`, with the same
fields. Hooks are given as `module:function` and the files they need are listed under `requires`.

**Harness profile**

| Field | Meaning |
|---|---|
| `adapter` | Which adapter implements the harness. |
| `version` | Exact pinned version. |
| `download` | URL and sha256 of the binary or npm package. |
| `answer_mode` | `native`, `submit_tool` or `final_json`. |
| `tool_map` | Native tool name to normalized tool kind. |
| `capture` | Settings for GRPO token capture. |

**Judge profile**

| Field | Meaning |
|---|---|
| `endpoint` | HF router, or the Gemini API. |
| `model` | Model id. |
| `temperature` | Fixed at 0. |
| `key_env` | The *name* of the environment variable holding the key, never the key itself. |
| `price` | Per-token price, for the budget. |
| `max_concurrency` | Concurrent judge calls. |

## 3. Tasks

```python
Task(
    name="paper-urls",
    dataset=DatasetSpec(
        repo="nielsr/paper-url-extraction-v1-validated",
        splits={"train": "train", "eval": ["test", "validation"]},
        filter=fully_scoreable,                # row -> bool
    ),
    system_prompt=Path("system_prompt.txt"),   # None keeps the harness default
    prompt=user_prompt,                        # row -> str, or a str.format template over the row
    answer=URLFindings,                        # pydantic model: JSON schema + validation; or FileAnswer("index.html")
    rubrics=RUBRICS,                           # RubricSet (§4)
    tools=["shell", "fetch", "read", "search"],  # normalized kinds; adapters map them to native tools
    setup=None,                                # optional (row, workspace: Path) -> None
    score_hooks=[],                            # optional (episode, workspace: Path) -> dict, run before scoring
    network=True,
    limits=Limits(timeout=180, max_tool_calls=15, max_model_calls=24),
    row_id=lambda row: row["arxiv_id"],
)
```

- **Answers.** `answer` is either a pydantic model or a `FileAnswer`. A pydantic model is a structured
  answer. `FileAnswer` means the answer is a file in the workspace, such as `index.html` for example 2.
  Whatever the harness and answer mode, rubrics receive the parsed answer or `None` ("no answer").
- **Required commands.** `commands` names the shell commands the agent is expected to run (its prompt, skills or
  the teacher's traces use them), e.g. `("hf", "curl", "jq")`. Every job checks them after the task's `job_setup`,
  and every episode stage checks them again before its first episode. Teacher and student jobs run in different
  images, so without the check a student could imitate teacher commands that do not exist in its image, and its
  numbers would be understated rather than measured.
- **Workspaces.** `setup` fills a fresh temporary workspace for each episode, for example the HTML task's
  `preview` CLI.
- **Scoring hooks.** `score_hooks` run once per episode after the agent stops and before the rubrics, in the
  stage process (never in the agent's environment). Each returns a dict that is merged into the rubrics'
  `artifacts` argument, for example the HTML task's screenshots and browser observations. A hook that raises
  or times out makes the episode unscorable (see errors in §4).
- **Limits.** `run.toml` can override `limits` and the dataset.

## 4. Rubrics

The API is our own and small, following the conventions of the classic `verifiers` Rubric (functions plus
weights, arguments injected by parameter name). We do not depend on `verifiers` (§12).

```python
@programmatic(weight=1.0)
def urls_correct(row, answer) -> float | None: ...          # None = unscorable (dropped from GRPO baseline)

@process()
def research_protocol(row, answer, tool_events) -> float: ...  # reads normalized ToolEvents

@judge(prompt=JUDGE_PROMPT, scale=(1, 5), inputs=["screenshots"])
def visual_quality(...): ...                                  # body optional; the decorator calls the judge

@metric
def tool_calls(tool_events) -> float: ...                     # recorded, weight 0

@programmatic(train_only=True)
def shortcut_guard(tool_events) -> float: ...                 # the only kind of train/eval difference allowed
```

- **Arguments.** A rubric names the arguments it wants and gets them injected: `episode`, `row`, `answer`,
  `messages` (OpenAI format), `tool_events`, `workspace`, `artifacts` (e.g. screenshots produced by the
  task's scoring hooks) and `judge`.
- **Sync, async and errors.** Rubrics can be sync or async. Returning `None` marks the episode unscorable.
  An exception (or a judge error: an HTTP 402, a timeout, an unparseable reply) is logged and also makes the
  episode unscorable, never a 0, so an outage cannot reject every trace or hand GRPO a batch of zero rewards.
  Each stage counts unscorable episodes caused by errors and stops cleanly once they exceed a threshold
  (default 5% after at least 20 episodes, `[limits] max_error_rate`).
- **Unscorable episodes.**
  - Trace acceptance and the probe treat them as not passed and retry them on resume.
  - GRPO drops them from the group baseline (as url-extraction does).
  - Evaluation reports them separately: accuracy and pass@1 use every attempted episode as the denominator,
    counting an unscorable episode as a failure, and the summary gives the unscorable count next to them.
    Rescoring a record that was unscorable because of an error retries it.
- **Combining scores.** A `RubricSet` holds the rubrics plus:
  - `reward(scores) -> float | None`. The default is a weighted sum, and built-in combinators cover the
    url-extraction reward: `gate(r)` (0 when the gate fails), `penalize(r, factor)` and `bonus_if(cond, r)`.
  - `passed(scores) -> bool`. The default is `reward >= threshold`.
- **What uses which.**

  | Consumer | Uses |
  |---|---|
  | Trace acceptance | `passed` |
  | Difficulty probe (prompts solved on some attempts but not all) | `passed` |
  | GRPO reward | `reward` |
  | Evaluation | every rubric, plus `reward` and pass@1 |

- **Parity.** Training and evaluation may differ only in rubrics tagged `train_only` or `eval_only`, and
  parity tests (§13) assert that.
- **Judges.** Judge profiles (§2) call the model at temperature 0. Verdicts are cached by (episode hash,
  rubric id, judge model, and a hash of the judge prompt, scale, inputs and reply parser), so trace
  filtering, GRPO, evaluation and rescoring never pay twice for the same verdict, and editing a prompt or
  scale invalidates the old verdicts. Errors and unparseable replies are never cached. Judge keys are visible only to the judge client, which runs in the stage process, never in the
  agent's environment. A judge rubric that is too slow for rollouts can be tagged `eval_only`.
- **Compatibility shims (M7, if requested).**
  - `Rubric.from_callable(fn)` accepts Tinker's `RewardFn`, i.e. `async (messages) -> float | (float, metrics)`.
  - A Tinker judge `Rubric` (rubric text, extraction regex, output-format instruction) maps onto `@judge`.
  - `verifiers_compat.wrap(fn)` accepts classic verifiers functions `(prompt, completion, answer, state,
    info, **kw)`.
- **Rubric drafting (later milestone).**
  - `distill rubrics draft --task task.py --examples 20` has an LLM write `rubrics.draft.toml` (judge
    rubrics) plus stubs for programmatic checks.
  - The user reviews the draft and sets `reviewed = true`. The `traces` stage refuses an unreviewed draft.
  - `distill rubrics calibrate` runs the teacher on N rows and shows the score distribution for each rubric,
    plus the transcripts where the judge was least sure.

## 5. Episodes and traces

Every adapter returns the same harness-neutral `Episode`:

| Field | Contents |
|---|---|
| `messages` | OpenAI-style chat messages. Reasoning is kept as `reasoning_content`, and SFT drops it unless the student profile sets `keep_reasoning`. |
| `tool_events` | `ToolEvent(kind, native_name, input, success, output, error)`. `kind` is one of `shell`, `fetch`, `read`, `search`, `edit`, `write`, `submit`, `other`. Accessors such as `.command` and `.url` normalize arguments across harnesses. |
| `answer` | The parsed answer, or `None`, plus `answer_mode` and the reason it failed. |
| `usage` | Tokens and cost. |
| timing and failure | `elapsed`, `failure` (timeout, tool-call limit, infrastructure). |
| identity | `harness`, `harness_version`, `model`, task name and version, row id. |
| `model_calls` | For captured GRPO rollouts only: per call, `prompt_ids`, `completion_ids` and `logprobs`. These are the fields a Tinker `TrajectoryGroup` or a verifiers `Trace` needs. |
| `raw` | The harness-native log. |

Where an episode is written:

| What | Where | Visibility |
|---|---|---|
| Slim record (scores, metadata, the portable trajectory used for SFT) | `episodes/*.jsonl` | Private until the credential scan passes |
| Pi v3 session per episode, with `harness` in the header and the verification as a final custom message | `sessions/<prefix>/` | Opens in the agent-traces viewer |
| Raw harness logs, kept for rescoring | `raw/` in a separate `<run>-raw` dataset | Always private, never published |

- Raw logs are unredacted harness output, so they never share a repo with anything that becomes public:
  `publish` never changes the visibility of a `-raw` repo, and refuses to publish any repo containing `raw/`.
- Pi episodes are published as Pi's own session file after redaction. OpenCode episodes go through the
  generic Episode-to-Pi exporter, which is the generalization of url-extraction's `trace_export.py`.
- Never upload episodes with full trajectories without their sessions. That rule is carried over from
  url-extraction.
- `opencode_v1_reader` turns stored OpenCode 1.2.4 messages into `Episode`s. With it, every published
  url-extraction record can be rescored.

## 6. Harness adapters

```python
class Harness(Protocol):
    name: str
    version: str

    def install(self, cache: Path) -> Path:            # exact pinned version, verified --version; never PATH
        ...

    async def run_episode(self, task, row, endpoint: Endpoint, workspace: Path, limits: Limits) -> Episode:
        ...

    def capture_factory(self, task, rows, capture_url: str, limits: Limits) -> ResourceSessionFactory:
        ...                                            # GRPO

    def native_trace(self, episode) -> list[dict] | None:   # Pi: its own session; OpenCode: None
        ...
```

- **Endpoints.** An `Endpoint` is any OpenAI-compatible endpoint: base URL, model id, and the name of the
  environment variable holding its key.
  - Teachers use `router.huggingface.co/v1`, sending `X-HF-Bill-To`.
  - Students use local vLLM, or the capture proxy during GRPO.
  - The harness process never receives a real credential. Teachers are reached through a key-injecting proxy
    in the stage process (the same pattern as GRPO capture): the harness gets the proxy's local URL and a
    random per-episode session key, and the proxy adds the real key and `X-HF-Bill-To`. Student runs get
    no key at all.
  - The HF Jobs container also holds the job's own HF token (environment and token cache). The harness
    therefore runs as a separate unprivileged user where the image allows it, so it cannot read
    `/proc/<pid>/environ` of the stage process or its files, and each episode gets its own workspace and
    home directory. Where a separate user is not available, the residual risk (an agent that reads the stage
    process's environment or the token cache) is printed by the dry run and recorded in the run manifest.
- **Pinned versions.** Every binary or package is downloaded at the pinned version into a per-run cache and
  its `--version` is checked. `harness@version` is recorded in every manifest, record, session header and
  card. Rescoring across versions prints a warning.
- **Pinned vLLM** (`agent_distill.serving`). The same rule holds for the serving engine: a profile's `[serve]
  vllm_version` is installed next to the stage's Python, and the stage runs that binary by its path, never a `vllm`
  found on the PATH (the default `huggingface/trl` image puts its own, unpinned vLLM first there). Profiles with
  `vllm = "image"` (vendor images) serve the image's vLLM, passed by path.
  - Before starting the server, the stage checks the binary's real version against the pin and refuses on a
    mismatch unless `--allow-vllm-mismatch` (`distill run --allow-vllm-mismatch`, or `allow_vllm_mismatch` in a
    run.toml) is passed; once the server is up, its `/version` must agree. GRPO's `uvx --from vllm==<pin>` and
    the offline `replay` / `annotate` stages are checked the same way.
  - The version that served (`vllm_version`, `vllm_pin`, and `vllm_mismatch_allowed` when the override was used)
    is in every episode's metadata and Pi session header (students and self-served teachers), the stage summaries
    and the dataset card. The run manifest records each profile's pin and whether the override is on.
  - Before this was enforced (PR #39), evaluation, probe and self-served teacher jobs on the `huggingface/trl`
    image served the image's vLLM, not the profile's pin: the evaluations behind the published Qwen3.5 tables ran
    vLLM 0.34.0 (TRL image 1.19.0, from 2026-11-25; their job logs), jobs on older images got 0.33.0, and GRPO
    rollouts, replay pools and CoT-proxy annotations ran the 0.33.0 pin. The Qwen3.5 profiles (and the default)
    now pin 0.34.0, so those evaluations reproduce; GRPO, replay and annotate move to 0.34.0 too.
- **No mixing of versions.**
  - Repo names contain the harness and its version.
  - The `sft` stage refuses traces from different `harness@version` pairs.
  - `grpo` and `eval` refuse to run a student in a harness other than the one its traces came from, unless
    `--allow-harness-mismatch` is passed (which still prints a warning).
- **GRPO capture.** As in url-extraction:
  - Each rollout runs one local harness process in its own workspace.
  - That process talks to the OpenEnv `CaptureServer`, using the capture session id as its API key.
  - An ASGI middleware in front of it (`stages.grpo.CaptureRequestFixes`) fixes each request first: it replaces
    lone UTF-16 surrogates in tool output (which UTF-8, and so the proxy's upstream request, cannot encode)
    with U+FFFD, and rewrites a forced `tool_choice` to `"auto"`. OPD's rollouts share it.
  - vLLM runs with `--return-tokens-as-token-ids --logprobs-mode processed_logprobs`, and LoRA versions are
    hot-loaded by name.
  - There is no Harbor or E2B: the HF Jobs container is the sandbox.
  - Both GRPO backends are kept: TRL `HarnessAsyncGRPOTrainer`, and the `simple` backend for students that
    TRL's packing does not support.

### Adapters

| Adapter | Source | Notes |
|---|---|---|
| `opencode@1.2.4` | Port of url-extraction `harness/opencode.py` | Answer mode `native` (`format: json_schema`, with fallback to a JSON final message). Per-request `system` and `tools`. Session permissions as today. Watchdog for the tool-call limit. `strip_credentials` is on by default for students. Optional, off in the stages: a live event feed (`run_episode(on_event=...)`, the session's `/event` bus; the episode is still read from its messages) and `isolate_episodes=True` (the race Space: one password-protected server, workspace and home per episode, as its own UID when root, with a shared cache warmed once). |
| `opencode@2.3.2` (`@opencode/cli`) | Port of the V2 runner on url-extraction `claude/opencode-v2-glm53-4b` (pulled into M2) | Plain HTTP; the only SDK is JS/TS. Routes live under `/api/`. Prompts are asynchronous: wait with `/api/experimental/session/{id}/wait`, and page through messages. Basic auth uses a server-generated password read from stdout, so it never enters the agent's environment. The system prompt, permissions (deny `*`, then allow the needed tools) and `steps` are set in a config agent through `OPENCODE_CONFIG_CONTENT`. Answer mode `final_json`. Tool names: `shell`, `read.path`, `patch`, `subagent`. |
| `pi@1.6.0` (`@earendil-works/pi-coding-agent`) | New | Runs `pi --mode json --no-context-files --session-dir <ws>` with `--no-extensions` apart from our own. `PI_CODING_AGENT_DIR` points to a per-episode directory whose `models.json` declares the endpoint (`api: openai-completions`). Tools come from `--tools`, and the system prompt from the task. Answer mode `submit_tool`. |

**Pi extension.** The Pi adapter ships one small TypeScript extension that:

- registers a `submit` tool whose parameters are the task's answer schema, or for a `FileAnswer`, a
  `submit` tool with no arguments that marks the file as final;
- enforces `max_tool_calls` exactly, by blocking the call and terminating on the `tool_call` hook.

If the agent never calls `submit`, the adapter falls back to a JSON final message, or to the file as it is
in the workspace.

**Image inputs.** Verified in the feasibility session but not used yet:

| Harness | Images reach the model when |
|---|---|
| Pi | The model entry declares `input: ["text","image"]` |
| OpenCode 1.2.4 | `modalities.input` includes `"image"` |
| OpenCode 2.3.2 | Always, by default |

Text-only students therefore get an explicit `modalities.input: ["text"]` so that OpenCode V2 never sends
images to a text-only vLLM server.

## 7. Pipeline stages

The stage graph is the one in url-extraction's `pipeline.py`, rewritten around a `Job` abstraction.

| Stage | What it does | Output |
|---|---|---|
| `traces` | Sharded teacher episodes. Accepted when `passed`. | `<run>-traces` (episodes, sessions), `<run>-raw` (raw logs, always private) |
| `sft` | LoRA SFT on accepted traces of one `harness@version`, with loss on assistant turns only. | `<run>-lora` |
| `merge` | Merges the SFT adapter into the student. | `<run>-sft-merged` |
| `probe` | K attempts per row under rollout conditions with GRPO's starting policy; keeps rows solved on some attempts but not all. | `qualified-ids.txt` in `<run>-eval/difficulty/` |
| `grpo` | GRPO in the harness with `reward` from the rubric set, then a merge. It starts from `<run>-sft-merged`, or from `[grpo] start` (e.g. the untrained student, with no SFT step). | `<run>-grpo-lora`, `<run>-grpo-merged` |
| `opd` | On-policy distillation: the student plays in the harness, a teacher with its tokenizer scores every token it wrote (see below). | `<run>-opd-lora`, `<run>-opd-rollouts` |
| `eval` | Base, SFT, GRPO and teacher variants over the splits, with summaries and McNemar tests. | `<run>-eval`, `<run>-eval-raw` (always private) |
| `publish` | Credential scan, visibility changes, collection notes, cards. | (Hub settings) |
| `rescore` | Recomputes every record's scores from stored episodes. | a report |

**Episode stages** (`traces`, `probe`, `eval`) share one episode loop. Each one:

- uploads its records to its private dataset every `--upload-every` minutes, and a rerun of the same job first
  downloads them and resumes;
- does not record a harness failure; it restarts the harness and runs the episode again.
- marks every episode whose visible content carries reasoning (`</think>`, `<think>`: a thinking model served
  without a reasoning parser), warns, counts such episodes in its summary (`reasoning_leaks`) and stops once more
  than `--max-reasoning-leak-rate` (default 20%, after 20 episodes) leak (`agent_distill.reasoning`). Students whose
  SFT data has no reasoning are served with thinking off, e.g. the `qwen3.5-4b-nothink` profile.

The traces stage also reruns, up to `--rerun-cut-short` times per row, a teacher episode cut short by the timeout
or a provider error (no answer, usually mid-tool-call). Such an episode is kept, marked `cut_short`, and its spend
counts, but it does not use one of the row's attempts. Evaluation never reruns: a student's timeout counts against
it.

Run naming defaults to `<student>-<task>-<teacher>-<harness>-<harness version>`, e.g.
`qwen35-9b-html-pages-kimi-k31-pro-pi-160`, so runs of the same pair in two harness versions never share
repos.

### Cross-format SFT (CoT-proxy recipe)

The SFT recipe from Kopiczko, Blankevoort and Asano, "CoT-Proxy: Cross-Format Transfer for Distilling
Long-Horizon Policies" (arXiv 2611.33148), for students that are reasoning models: train on the teacher's actions
with an empty think block, then let the student think at inference. Its variant without CoT-proxies (empty-think
targets, stripped visible text, KL replay) is the default of the thinking student `qwen3.5-4b-think`; other students
keep the action-only SFT (`--think-target native`, no replay). CoT-proxies stay optional.

Results (Qwen3.5-4B from GLM-5.3 traces in Pi 1.6.0, the same 599/600 accepted traces per task; paired exact
McNemar on the same test rows; the teacher counted by its first record per row, as students are):

| Model | hf-hub-qa-mcp (377) | hf-hub-qa CLI (150) |
|---|---|---|
| Base, thinking off | 72.1% | 47.3% |
| Action-only SFT, thinking off (phase 1) | 81.4% | 78.0% |
| Action-only SFT + GRPO, thinking off (phase 2) | 96.0% | — |
| Base, thinking on | 89.1% | 86.7% |
| **Recipe (a): empty think + stripped text + KL replay, thinking on** | **98.1%** | **96.7%** |
| Recipe (a) + CoT-proxies | 96.8% | — |
| Full CoT, (a) with the teacher's thought supervised (`--think-target native --keep-reasoning`) | 88.3% | — |
| Full-CoT SFT, thinking on (#21: 1,025 curated traces, 3 epochs at 1e-4, no replay) | — | 98.7% |
| Teacher GLM-5.3 | 96.3% | 98.7% |

On MCP, recipe (a) against action-only SFT fixes 66 questions and breaks 3 (p = 2e-16), and against base-thinking fixes
39 and breaks 5 (p = 1e-7); against SFT + GRPO it is a tie (15 fixed, 7 broken, p = 0.13) at a fraction of the cost (no
difficulty probe or GRPO). On the CLI, recipe (a) against action-only SFT fixes 31 and breaks 3 (p = 8e-7), against
base-thinking fixes 18 and breaks 3 (p = 0.001), and is level with the teacher (4 behind, 1 ahead, p = 0.38). #21's
full-CoT run is 3 ahead of it (p = 0.25) but changes data, curation, target and schedule at once, and on 51 open-ended
judged questions it scores 26/51; recipe (a) scores 33/51 (12 ahead, 5 behind, p = 0.14) and the teacher pilot's
published records 41/51 (43/51 as reported). CoT-proxies do not help on these short tasks: (b) against (a) fixes 5 and
breaks 10 (p = 0.30). Supervising the teacher's thought instead, variant (c), loses 37 questions to (a) (fixed 5, broken
42, p = 2.5e-8): all its failures are episode timeouts inside long, teacher-style deliberation, and its think blocks
take on the teacher's openings where (a) keeps the base's own. The adapters' held-out drift after 8 passes is 1.6e-3
(a), 2.0e-3 (b) and 2.7e-3 (c) nats per token, against the paper's 1.3e-3 (a) and 2.2e-3 (b). Per-task tables are in the
examples' READMEs.

| Piece | Where | What it does |
|---|---|---|
| Empty-think target | `sft --think-target empty` | Every assistant turn, history included, is rendered with an empty think block (`<think>\n\n</think>\n\n`, the Qwen3.5 template's own rendering of a turn without reasoning). The block is context only; the loss starts after it. The default (`native`) supervises from `</think>` on, which teaches a non-thinking student to close its think block at once. A trajectory longer than the context is cut to its longest prefix of complete turns. |
| Visible text | `sft --strip-visible-text` | A turn that calls tools keeps only the calls; the teacher's prose around them (about half of GLM-5.3's tool turns) is dropped, as the paper strips everything to the parsed action (keeping it cost 10-12 points there). A turn without tool calls is the final answer of a `TextAnswer` task and keeps its text: it is the action. |
| CoT-proxy | `annotate` stage, `[sft] summaries = true` | A small instruct model (default Qwen3-4B-Instruct-2507, offline vLLM) summarises each turn's teacher reasoning in at most two sentences, seeing only that thought (Appendix A prompt and acceptance rules, three attempts, else an empty summary). SFT puts `<summary>S</summary>` after the empty think block and before the action, supervised. Needs traces that kept `reasoning_content`. |
| KL replay | `replay` stage, `[sft] replay = true` | The initial student's own generations (thinking on) on 1,000 out-of-domain prompts (OpenR1-Math, OpenAssistant), plus 100 held out. Each update mixes 17 teacher trajectories with 3 replay samples; loss = CE on teacher tokens / their count + KL(p_init ‖ p_θ) on replay tokens / their count, with p_init the base model with the LoRA adapter disabled. A custom loop (`stages.sft.train_kl_replay`) computes logits only at supervised positions, reports the held-out drift (KL per token) in `kl_replay_report.json` next to the adapter. The pool depends only on the student, so runs share one (`[repos] replay`). In-domain replay must not be used: it holds the policy in place. |
| Thinking student | `qwen3.5-4b-think` profile | Thinking on, vLLM's `qwen3` reasoning parser (no reasoning in the visible content, so the leak guard stays quiet), 8,192 output tokens per turn. Evaluations sample at temperature 0.6 / top-p 0.95 / top-k 20 (`[serve] generation_config`, evaluation only: the probe and GRPO keep their own sampling). |

- **Provenance of summaries.** Annotations are keyed by (row, assistant turn) and fingerprint the thought they
  summarise. SFT refuses summaries whose fingerprints do not match the trace records it trains on (another attempt or
  file of the same row), and refuses coverage below `--min-summary-coverage` (default 80% of the turns with
  reasoning). The annotate stage fails before uploading below `--min-acceptance`; thoughts longer than the
  annotator's context are not clipped but left without a summary and counted.
- **Defaults.** With any recipe flag (`--think-target empty`, `--replay-repo`, `--summaries-repo`), the SFT stage
  defaults to the paper's 8 passes, lr 3e-5 constant after 2 warmup updates, LoRA r16 / alpha 32 and no dropout;
  explicit flags win. The dry run parses the SFT job's effective arguments, so a misconfigured recipe is refused
  before launch. The KL-replay loop takes one sample at a time (`--batch-size` 1; `--gradient-accumulation` and
  `--save-total-limit` do not apply) and warns when a teacher sample is a single turn instead of a trajectory.
- **Replay truncation.** Replay completions are capped at `--max-tokens` (4,096 by default), so many OpenR1-Math
  generations are cut mid-reasoning. That is harmless for a KL target (no end-of-sequence is needed), but the pool
  covers the start of long reasoning more than its end; the paper's 32k training context fits longer samples.
- **MCP tools.** SFT renders a task's MCP tools from `Task.mcp_servers`, exactly the tools Pi offers at inference.

**History at inference.** The paper keeps the student's own reasoning in its history. Pi 1.6.0 does: it stores
the parsed reasoning as a thinking block and, for the same model, sends it back on later turns in the reasoning
field the server used (`openai-completions.js`), and the Qwen3.5 template renders `reasoning_content` in every
assistant turn after the user's question, which in a one-question agent episode is all of them. vLLM must map that
field into the template; the thinking baselines check it from the records (per-call prompt tokens grow by the
previous turn's reasoning).

With `student = "qwen3.5-4b-think"` a run gets recipe (a): the profile's `[sft]` passes `--think-target empty
--strip-visible-text` and sets `replay = true` (the paper's hyperparameters are then the defaults). Replay needs a
pool: list the `replay` stage, or point `[repos] replay` to a shared one (for Qwen3.5-4B,
`agent-distillation-hf/qwen35-4b-think-replay-openr1-oasst`). CoT-proxies are added with the `annotate` stage and `[sft] summaries =
true`. A run opts out with `[sft] replay = false` and `args = ["--think-target", "native", "--no-strip-visible-text"]`.

**Code staging.** Before jobs are launched:

1. A wheel of the current checkout is built, and `uv export --frozen --no-dev` writes a hash-pinned
   `requirements.txt` from `uv.lock` for the extras the job needs.
2. The wheel, the requirements file and the task folder are uploaded to the private `<run>-code` Hub repo,
   under `code/<rev>/`.
3. Every job runs `uv pip install --require-hashes -r requirements.txt`, then installs the wheel with
   `--no-deps`, so jobs get exactly the locked dependency versions.

This keeps GitHub credentials out of jobs. Once the package is on PyPI, a released version can be pinned
instead.

### On-policy distillation (`opd`)

SFT teaches the student from the teacher's trajectories, so it never sees its own mistakes; on-policy distillation
(Agarwal et al.; Thinking Machines' "on-policy distillation"; VOPD, arXiv 2611.30325) has the student play its own
episodes and a teacher score every token the student wrote. `stages.opd` does that inside the pinned harness, for a
teacher that shares the student's tokenizer (Qwen3.5-27B for Qwen3.5-4B: byte-identical tokenizers, vocabulary
248,320, checked by `tests/test_opd.py`).

**A decoupled loop**, one round at a time, in one job on two GPUs (`h200x2`):

1. The student, served by vLLM on GPU 1 with its current LoRA adapter (`policy-r<k>`), plays N episodes in Pi through
   the OpenEnv capture proxy (as GRPO's rollouts do). Each episode runs exactly as its evaluation does: the task file,
   its limits (factual 300 s / 15 calls, open-ended 600 s / 20 calls), the system prompt, the skill and the student's
   serving flags (`stages.eval.vllm_command`'s parsers, eager mode and revision), plus the capture flags.
2. The teacher, served by vLLM on GPU 0, scores the engine's own token ids of every episode (`/v1/completions` with a
   token-id prompt and `prompt_logprobs`): the logprob of each token the student wrote, and its top-k.
3. The trainer (GPU 1, next to the student's vLLM) takes one or more LoRA updates on those scores.
4. The new adapter is saved, made text-only (`prepare_text_adapter`) and hot-loaded into the student's vLLM by name;
   the next round plays with it. Within a round, later updates are slightly off-policy; the importance ratio and its
   PPO clip correct for that.

**Why not TRL's `DistillationTrainer` with `environment_factory`.** Its environment loop is TRL's own: it calls the
tools itself, so the student would play in TRL's loop rather than in Pi (Pi's tools, extension, skill, call limit and
history handling), and it trains on the tokenizer's re-rendering of the conversation rather than on what the engine
saw. The decoupled loop keeps both: episodes run in the pinned Pi, and the trainer and the teacher see exactly the ids
vLLM produced for Pi's requests (`episode_chains`, `score_chain`; the parity tests check that the trained ids are the
engine's prompt + completion ids, the teacher is sent the same ids, and only completion positions are trained).
- **Re-rendering, measured.** Each round compares the template's re-render of the request Pi sent with the engine's
  prompt ids (`rerender_exact` in `metrics.jsonl`). In the smoke round (Qwen3.5-4B, `pi@1.6.0`, transformers 5.14.1,
  vLLM 0.34.0) it matched on 58/58 calls, so for this pair re-rendering happens to be exact. OpenEnv's capture contract
  reports 0/28 for Qwen3.5-4B in another setup, so the match is not guaranteed and the stage does not rely on it.
- **Simpler of the two.** Keeping Pi in TRL would need a custom rollout function around the capture proxy, which is
  this loop inside TRL's trainer; the stage reuses GRPO's capture session and the SFT stage's anchor instead.

**Loss.** For each trained token x with behaviour logprob log π_old(x) (from vLLM) and teacher logprob log p_T(x), the
advantage is log p_T(x) − log π_old(x), the negative per-token reverse-KL estimate; the loss is the PPO-clipped
importance-sampled policy gradient on it, summed and divided by the update's trained tokens. Sampling is at temperature
1.0 (`--temperature`), so the estimate is of the student's own distribution. An optional teacher top-k cross-entropy
(`--topk-weight`) adds a dense forward-KL term on the teacher's top-k.

**Mask.** Only the student's actions (tool calls) and final answers are trained, with their end-of-turn tokens:
- prompt tokens (system prompt, question, tool outputs, history) never are;
- the student's reasoning, up to and including `</think>`, is masked by default (recipe (a)'s lesson: supervising
  reasoning made students overthink). `--train-reasoning` trains it too, for the masked-vs-unmasked ablation. The
  teacher still scores reasoning tokens, and each round reports their reverse KL separately.

**Teacher context.** `[opd] teacher_context` (`--teacher-context-file`) gives the teacher text the student never sees,
e.g. the task's `SKILL.md`: its tokens are spliced into a copy of each chain right before the system message closes
(`<|im_end|>`), and every scored position is read that many tokens later. The trained ids, positions and behaviour
logprobs stay the engine's; the stage checks that each shifted position holds the student's token. Motivation
(hf-hub-qa run 1): a teacher that never saw the skill scored the student's skill reads as unremarkable and its CLI
guesses as plausible, and the student stopped reading the skill.

**Anchor.** A KL anchor to the *starting* adapter (a frozen second copy of it, PEFT adapter `anchor`): KL(p_start ‖
p_θ) on samples of the shared out-of-domain replay pool (the SFT stage's, `--replay-per-update` per update), as recipe
(a)'s replay anchors SFT to the base. `--beta` adds an on-policy k3 KL to the starting adapter on the trained tokens
(off by default: in-domain anchoring holds the policy in place). Held-out drift (KL per token on the replay pool's
held-out samples) is reported at the start and the end against both the starting adapter and the base model, the
latter comparable to the SFT stage's `heldout_kl_per_token`.

**Prompts.** A mix of task files' train rows (`[opd] tasks`, `shares`): for hf-hub-qa, factual `task.py` rows and the
240 open-ended `open_ended.py` questions, half each by default, without repeats within a pass. No teacher traces are
needed. The rubric reward (judge included) is computed per episode and recorded, never trained on.

**Records.** Every rollout is written by the record writer (redacted) with its Pi session to the private
`<run>-opd-rollouts` dataset (public only through `publish`'s credential scan), with `harness@version`, both vLLM
versions, the policy name and the round in its metadata. Per-round metrics (`metrics.jsonl`: reverse KL, teacher top-1
agreement, importance ratio, clip fraction, anchor KL, behaviour per task: reward, passes, calls, call-limit hits,
skill reads), per-episode outcomes and the drift report (`opd_report.json`) go with the adapter to `<run>-opd-lora`.

**Cost (hf-hub-qa, Qwen3.5-4B ← Qwen3.5-27B, `h200x2` at $10/h).** Measured on the smoke round (16 episodes, 1
update; job 15 min, about $2.5): startup about 5 min, rollouts 169 s, teacher scoring 26 s, training 365 s (about
23 s per episode: full forward and backward passes over chains of ~10-20k tokens, plus the replay anchor). Scaled:

| Part | Estimate |
|---|---|
| Startup: dependencies, both models, two vLLM servers | ~6 min |
| Rollouts, 64 episodes at 32 concurrent (open-ended episodes up to 600 s) | ~8 min |
| Teacher scoring | ~2 min |
| Training, two updates over 64 episodes | ~25 min |
| **One round of 64 episodes** | **~35 min, ~$5.8** |
| **Run: 8 rounds** (512 episodes, ~1.1 passes over the open-ended questions) | **~4.7 h, ~$48** (6 h timeout, $60 worst case), ~$4 judge |
| Evaluation: factual CLI 377 (H200) and open-ended 204 × 2 (A100), OPD student and the #44 start on the same day | ~$28 GPU plus ~$14 judge |

## 8. Hub, safety and cost

**Hub settings.**

- `[hub]` holds `namespace`, `bill_to` and an optional `collection` (the examples use the agent-distillation collection). Every repo the tool creates is added to
  the collection with a note naming its role (teacher traces, SFT adapter, GRPO adapter, evaluation, …).
  Nothing is hardcoded to `agent-distillation-hf`, `nielsr` or `huggingface`; the examples set those values.
- **Visibility:**
  - Models are public.
  - Datasets are created private and made public only by `publish`, after a credential scan of every text
    file passes. The scan looks for `hf_`, `sk-`, `ghp_`, `github_pat_` and Google API keys.
  - `-code` and `-raw` repos are always private, and `publish` never touches them.
  - Episode stages (`traces`, `probe`, `eval`) never upload into a public dataset. `distill run` checks
    before staging or launching anything (the dry run too) and refuses when a stage's dataset was already
    published. `--reprivatize` makes it private again first; a later `publish` scans and republishes it.
- **Never deleted.** The tool never deletes Hub repos or files.

**Credentials.**

- Agent processes get no real credentials: students get none, and teachers reach their endpoint through
  the key-injecting proxy (§6). The residual exposure to the job's own token is handled as in §6.
- Records go through `record_line`, which redacts credentials. Pi sessions are redacted before upload.
- Judge and critic keys live in the stage process only.

**Cost guards.**

- `[budget]` sets a cap per stage: USD for teacher calls and judges, GPU-hours for SFT, GRPO and eval.
- Before launch, each stage estimates its cost from a pilot of about 20 episodes and refuses to start above
  the cap unless `--over-budget` is passed.
- During traces and judging, the actual spend is tracked from token counts × profile prices, and the stage
  stops cleanly at the cap.
- Resumed stages skip episodes that are already finished, and cached judge verdicts are reused.
- Spend is written to the run manifest and to every card.

## 9. Example 1: paper URLs (parity with url-extraction)

`examples/paper-urls/` holds:

- the task: `system_prompt.txt`, `URLFindings`, `user_prompt`;
- the rubrics: URL correctness with `canonical_url` and aliases, the research protocol as a process rubric
  matching tool kinds, the tool-call limit, the shortcut guard (`train_only`), the tool-efficiency bonus,
  and label-quality filtering;
- the run configs for each pair, and a README with dataset pointers and results.

The reward reproduces url-extraction exactly:

```
reward = bonus_if(full_credit, 0.1·(1−calls/15),
         gate(shortcut_guard, penalize(protocol_ok, 0.5, url_correctness)))
```

and `passed` = every verified field is correct and the episode is complete.

**Parity tiers.** Tiers 1 and 2 gate the first release.

1. **Rescore** (CPU only). Every published url-extraction record (the evaluation repos, the teacher
   baselines and the accepted train traces in docs/pipeline.md's validation table) is rescored through
   `opencode_v1_reader` and the ported rubrics, with zero per-episode differences against the
   `verification`, `accepted` and `attempt_complete` stored in each record. Those stored values were
   written by url-extraction's scorer at the revision each record's job ran (recorded in its card or
   manifest where available); records written before a scorer change are compared after url-extraction's
   own `report.rescore` at the revision the port is taken from, and the parity report names that revision.
   A small redacted fixture of real records becomes a CI test.
2. **V1 evaluation re-run.** `opencode@1.2.4` evaluates the Qwen3.5-9B base and
   `qwen35-9b-url-agent-grpo-merged-kimi` on test. They must land within ±5 points of 75.0% and 82.1%, and
   the ordering must hold on the paired episodes: the GRPO model beats the base on the same rows (more
   base-wrong/GRPO-right than base-right/GRPO-wrong discordant pairs, as in url-extraction's McNemar).
3. **V2 cross-check**, once the url-extraction V2 experiment (GLM-5.3 → Qwen3.5-4B) publishes. Our
   rubrics must accept exactly the same teacher traces, and our V2 adapter's evaluation of its SFT and GRPO
   models must match url-extraction's numbers within noise.
4. **Full recipe** (later milestone). SFT → GRPO → eval inside agent-distill: in V1 from the 873 GLM-5.2
   traces for Qwen3.5-4B (about 85.7% on test), or in V2 from the experiment's traces. Running both also
   gives a V1-vs-V2 comparison.

## 10. Example 2: stunning HTML pages

Inspired by the "100 HTML files" experiments (e.g.
<https://miaai-lab.github.io/Claude-Fable-5.2-HTML-Files/>): ask a model for stunning, non-repetitive,
fully creative single-file HTML. The results include interactive toys, games, generative art, tools,
typography experiments and product pages. Output is visual, but **training is text-only**:

- TRL's `AsyncGRPOTrainer` rejects image data, and the capture trace has no `pixel_values`.
- So neither the teacher nor the student sees images during episodes, which keeps teacher traces and
  student rollouts identical in form.
- Only the judge looks at screenshots.

### Data

- **Concepts.** About 5k creative concepts (title, one-line idea, category), brainstormed by the teacher in
  batches under the experiment's rules. Near-duplicates are removed by text similarity, and categories are
  balanced.
- **Evaluation concepts.** Held-out concepts form validation and test.
- **Headline evaluation: the "100 HTML files" protocol.** One run produces 100 files under the original
  rules, published as a gallery that sits next to the Fable 5.2 and Opus 5.5 galleries.
- **Storage.** A private dataset `agent-distillation-hf/html-concepts`, made public after review.

### Episode

- **Harness:** Pi.
- **Tools:** `read`, `write`, `edit`, `bash`, plus the `preview` CLI in the workspace.
- **Answer:** `FileAnswer("index.html")`, submitted through the Pi `submit` tool.
- **`preview`** drives headless Chromium (Playwright) and returns **text only**:
  - console errors, at load and during a scripted interaction of about 5 s (clicks, key presses, mouse
    movement);
  - whether the page is blank or near-uniform;
  - whether anything animates (frames differ);
  - horizontal overflow at 390 px and 1440 px;
  - any network requests.

### Rubrics

- **Gates** ("zero broken files", made measurable): no console errors during load or the interaction, not
  blank, no network requests, a single self-contained file, no horizontal overflow.
- **Judge (screenshots).** Desktop screenshots before and after the interaction, plus one mobile screenshot.
  Scores: visual quality, creativity, fit to the concept, and evidence of interactivity.
- **Programmatic metrics:** accessibility basics (axe-core contrast and alt text) and file size.
- **Process metric:** whether the agent previewed before submitting. Recorded only, not part of the reward.
- **Evaluation-only metrics:**
  - gate pass rate, i.e. the broken-file rate;
  - pairwise win rate against the base model and against the teacher, with left/right position randomized;
  - diversity across the 100-file run, as the spread of screenshot and DOM embeddings.

### Judge

- **Primary judge, for evaluation and (once calibration supports it) the training reward:** Gemini 4 Hydrogen
  through the Gemini API (the user's choice, 2026-11-23), with Neon and Carbon profiles kept as alternatives.
  - Its key (`GEMINI_API_KEY`) is visible only to the judge client.
  - It sees the page in motion: a filmstrip of a scripted visit, the phone view and an activity log
    (`agent_distill/browser/observe.py`), all collected in the page sandbox (`browser/sandbox.py`).
  - Its spend is priced from its profile and capped by `[budget] judge_usd`, split over a stage's jobs.
- **Calibration:** Gemini's preferences are checked against about 100 pairs labelled by people, through a
  blind A/B page, before any GRPO spend.
- **Second evaluation judge:** Qwen3.8-27B on the HF router. It is also the training judge if Gemini stays
  unavailable.
- **Disagreement check:** large disagreement between the two judges is reported, because it suggests the
  student is exploiting one judge's preferences.
- **Terms of use:** we train only on scalar judge scores, not judge text. Gemini's terms should still be
  checked for this use.

Lessons from [pelican-env](https://huggingface.co/blog/sergiopaniego/pelican-env-openenv), which ran GRPO on
SVG drawings judged by a vision model:

| Its problem | What we do |
|---|---|
| The deterministic structure checks were gamed. | We use gates only, not shaped geometric rewards. |
| With the judge on, there was no learning signal: base-model judge scores were almost always 0. | SFT comes first, then the difficulty probe; we measure how often base and SFT scores are non-zero before any GRPO spend. |
| Scores moved as much with the judge choice as with the model being evaluated. | Two judges, plus the pairwise win rate as the headline metric. |

### Models

- **Teacher.** A baseline on about 100 validation concepts compares GLM-5.3 and Kimi-K3.1-Pro, both run
  without images. The teacher with the higher Gemini win rate and gate pass rate is chosen, weighing in cost
  per page. Traces then come from that one teacher only.
- **Students.** Qwen3.5-9B is the main student. Qwen3.5-4B is added if compute allows, to show the effect
  of student size.

### Deliverables

- A public gallery Space (base | SFT | GRPO | teacher on held-out concepts, live pages and screenshots).
- The 100-file gallery.
- A blind A/B voting page, which doubles as the human check on the judge.

### Later

- **Vision students.** Once TRL supports image observations, the agent can see its own renders. The
  feasibility findings are already in: harnesses pass images through, vLLM serves Qwen3.5 with its vision
  encoder alongside a language-model-only LoRA, and Kimi-K3.1-Pro, GLM-5.3-Flash and Qwen3.8-27B accept
  images on the router; GLM-5.3 does not.
- **OpenCode V2 as a second harness** for the same task: the first per-harness LoRA showcase.

## 11. Porting from url-extraction

**Port almost unchanged**

- `credentials.py`
- `hooks.py`
- `record_line`
- the credential scan in `publish`
- the McNemar and summary code in `report.py`
- `rollout_chains` and the `simple` GRPO backend

**Port and generalize**

| url-extraction | Becomes |
|---|---|
| `opencode.py` | the `opencode@1.2.4` adapter |
| `trace_export.py` | the Episode-to-Pi exporter |
| `profiles.py` | a profile loader without URL fields |
| `difficulty_probe.py` | the generic `probe` stage, using `passed` |
| `train_sft.py`, `train_grpo_harness.py` | stage scripts that take a task and an adapter; `OpenCodeCaptureSession` becomes the adapters' capture factories |
| `select.py` | a dataset filter in the task |

**Rewrite**

- `pipeline.py` becomes stages plus jobs, keeping the same flags.
- `report.rescore` becomes a generic rescorer driven by the rubric set.

**Move to `examples/paper-urls/`**

- the system prompt
- `URLFindings`
- `canonical_url`
- the research protocol
- the shortcut guard
- the tool-efficiency bonus
- label-quality and tier logic

**Stay only in url-extraction**

- the demo Space
- the production batch runner
- endpoint deployment
- MLX conversion
- paper mining
- label validation

## 12. Related work and positioning

**Prime Intellect `verifiers`.** We do not depend on it.

- The classic `Rubric`, `JudgeRubric` and `RubricGroup` were moved to `verifiers.legacy` in 0.3 and removed
  in 0.4.
- The v1 API (`Taskset`, `Harness`, `@vf.reward`) binds rewards to its own `Task` and `Trace`, and it
  changes often (several dev builds a day).
- It also pulls in a heavy dependency tree with Prime-specific packages.

We follow the classic calling conventions and ship a shim. Its v1 `pi`, `opencode` and interception-proxy
code are useful reference designs.

**Thinking Machines Tinker and tinker-cookbook.** We do not build on it either.

- Its `Env` is token-level, and the trainer drives the loop.
- Training runs on the paid Tinker service, not TRL on HF Jobs.
- Its `capture/proxy` is a debugging tool, and `recipes/verifiers_rl` monkeypatches `do_group_rollout`.

We accept its `RewardFn` signature and judge-rubric shape, and record per-call token ids and logprobs so
that a `TrajectoryGroup` exporter is a plain conversion, to be built if someone asks.

**What agent-distill is:** an unmodified harness, the OpenEnv capture proxy and TRL on HF Jobs, with one
rubric set for filtering, reward and evaluation, and traces viewable on the Hub. The
[harness-adapters post](https://huggingface.co/blog/harness-hub/harness-adapters) is the multi-harness
direction: one LoRA per harness on a shared base, served by name rather than merged.

## 13. Testing and CI

- **CI (GitHub Actions):** `ruff` plus `pytest`. No GPU, no Hub writes, no network.
- **Unit tests:**
  - rubric injection and combinators;
  - tool-kind normalization;
  - the Pi-session exporter (golden files);
  - the V1 reader;
  - credential redaction and scan;
  - budget estimation;
  - stage job construction (dry run).
- **Parity tests**, the generalization of `tests/test_parity.py`:
  - recorded episodes are replayed through each adapter's `run_episode` against fake OpenCode 1.2.4,
    OpenCode 2.3.2 and Pi servers, and through the GRPO capture session's reward;
  - they must agree except for tagged rubrics;
  - they include the paper-urls rescore fixture built from published records (Tier 1).
- **`distill smoke`:** a 2-episode end-to-end run on HF Jobs, on request only.

## 14. Milestones

Each milestone ends with a PR and a short report. GPU spend is first estimated with `--dry-run` and the
budget pilot.

| # | Milestone | Done when |
|---|---|---|
| M0 | **Skeleton:** layout, `pyproject`, CLI stub, CI, AGENTS.md (Hub, billing, credential and branch rules from url-extraction), this design doc | CI green on an empty test suite |
| M1 | **Core and Tier 1 parity (CPU only):** `Task`, `Episode`/`ToolEvent` kinds, rubrics, `RubricSet` and combinators, credentials, Pi exporter, `opencode_v1_reader`, the `examples/paper-urls` task and rubrics, `distill rescore` | Every published url-extraction record rescores with zero per-episode differences |
| M2 | **Jobs, OpenCode 1.2.4 and 2.3.2, evaluation:** profiles, wheel staging, launcher, manifests, budget guard, `opencode@1.2.4` and `opencode@2.3.2` adapters, `eval` and `publish` stages; a 2.3.2 smoke evaluation on HF Jobs | Tier 2 passes: Qwen3.5-9B base and the Kimi GRPO model within noise of 75.0% and 82.1% in V1 |
| M3 | **Training stages:** `traces`, `sft`, `merge`, `probe`, `grpo` (TRL and simple backends, V1 capture factory), `distill smoke` | A smoke run (a few traces, SFT for a few steps, 2 GRPO steps, a 5-paper eval) passes end to end on HF Jobs. **First release.** |
| M4 | **Pi and HTML task infrastructure:** `pi@1.6.0` adapter and extension, Pi capture factory, `preview` CLI, HTML gates and judge rubrics (Gemini plus Qwen3.8-27B), concept generation, blind A/B calibration page, teacher baseline (GLM-5.3 vs Kimi-K3.1-Pro on about 100 concepts) | Teacher chosen; judge calibrated on about 100 human pairs; non-zero judge rate measured for base and teacher |
| M5 | **HTML distillation run:** traces → SFT → probe → GRPO → eval for Qwen3.5-9B (and 4B if compute allows), "100 HTML files" run, gallery Space | Published models, evaluation, sessions and galleries; results in `examples/html-pages/README.md` |
| M6 | **OpenCode 2.3.2 parity:** V2 GRPO capture; Tier 3 once the url-extraction V2 experiment publishes | Tier 3 passes; optionally HTML pages in OpenCode V2 as the second-harness LoRA |
| M7 | **Later:** rubric drafting (`draft`, `calibrate`, review gate), the full-recipe parity re-run (Tier 4), Tinker/verifiers compatibility shims and exporters if requested, vision students once TRL supports them | As scoped then |

## 15. Open items

- **Agent isolation.** Done for Pi (M5): when the stage runs as root (HF Jobs), every Pi episode's agent runs as
  its own unprivileged UID (`agent_distill/harnesses/isolation.py`) that owns only its 0700 episode directory.
  It cannot read the stage's environment (`HF_TOKEN`, judge keys), root's home or the stage's records (0700), nor
  delete them, and its leftover processes are killed. Node, Pi, the stage's Python and Chromium live outside
  root's home (`/var/cache/agent-distill`, `UV_PYTHON_INSTALL_DIR`, `PLAYWRIGHT_BROWSERS_PATH`) and are made
  readable to agents (system directories never are, recursively). After an episode, every process of its UID is
  killed (including any that left the process group) before the stage reads the answer and session. It reads them
  through a directory fd pinned before the agent started, never following a symlink at any path component. A
  preflight checks that agents can be switched to their own users before any episode runs, so before any spend.
  A stage that is not root warns, and records the mode in each episode record and stage summary. This was prompted
  by the M5 SFT evaluation, where an episode deleted the stage's `/eval/episodes` mid-run.
  - Still open:
    - OpenCode episodes (paper-urls) run as the stage's user.
    - Episodes share `/tmp` and `/dev/shm`.
    - A GRPO judge cache under `/work/cache` is readable by agents.
    - The gates and the judge's browser run as root (with `--no-sandbox`), not as an agent UID.
    - Agents can reach the stage's local services (the vLLM server, the key proxy), as they must.
- **Gemini credits.** Top up the project's prepaid credits, then re-run the one-request check. Until then,
  Qwen3.8-27B is the fallback judge.
- **Terms of use.** Check Gemini's terms for training on scalar judge scores.
- **Unverified on a GPU.** The vLLM test of vision plus a language-model-only LoRA was not run (the job
  launch was denied). It is not needed until vision students.
- **OpenCode V2 runner.** Waiting for url-extraction `claude/opencode-v2-glm53-4b` to merge (M6).
- **Provider routing.** Router responses for image models reported `x-inference-provider: openrouter`.
  Check billing and pin providers in teacher and judge profiles where it matters.
