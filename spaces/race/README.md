# Race Space: a teacher and its distilled student, same question, same harness

A public Hugging Face Space ([agent-distillation-hf/agent-distill-race](https://huggingface.co/spaces/agent-distillation-hf/agent-distill-race)) (modeled on url-extraction's `url-agent-race`) where a frontier teacher and the student
distilled from it answer the same question in the same pinned harness. Each agent gets a panel that streams its tool
calls (and, collapsed, its reasoning) as they happen. When both have finished, the task's rubrics grade them, the same
rubric set that accepts traces, rewards GRPO and scores evaluation. A replay button plays back a recorded race, so the
page has something to show while the student's GPU is asleep.

The page is plain HTML (`static/index.html`) on a small Starlette server; it does not use Gradio.

## What drives it

Nothing in the code names a task, model or harness. `race.toml` lists the races, and each race names a run config:

| From the run config | Used for |
|---|---|
| `task` | prompt, tools, skills, MCP servers, rubrics, the dataset the questions come from, the task's `job_setup` (installed at build time) |
| `teacher` profile | the teacher endpoint (`teacher_endpoint`: the HF router, `X-HF-Bill-To` from `[hub] bill_to`) and its prices |
| `student` profile | how the endpoint serves the student: `stages.eval.vllm_command` (reasoning and tool parsers, context, evaluation sampling, LoRA rank), and the output-token limit the harness is told |
| `harness` | the adapter that runs both episodes (`pi@1.6.0` or `opencode@1.2.4`), with its pinned install, loaded with `isolate_episodes=True` |
| `[eval] timeout`, `max_tool_calls` | the episode limits: the conditions the published numbers were measured in |

A race adds the adapter repo (served on the endpoint under the race's `id`), the student's display name, and the split
and row limit its questions come from. A new teacher/student pair needs a new `[[races]]` entry, plus a new
`[endpoint]` for a different student. A race whose prompt renders a structured row sets `typed = false` (no free-text
questions) and can name the row column the picker shows (`label_field`).

All three races pit GLM-5.3 against a Qwen3.5-4B student served with thinking on (`qwen3.5-4b-think`):

| Race | Harness | Run config | Adapter |
|---|---|---|---|
| `cli` | `pi@1.6.0` | `examples/hf-hub-qa/run-think-mixed-grounded-27b.toml` | `agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-27b-hf-hub-qa-v2-pi-160-lora` |
| `mcp` | `pi@1.6.0` | `examples/hf-hub-qa-mcp/run-think.toml` | `agent-distillation-hf/qwen35-4b-think-cfx-a-hf-hub-qa-mcp-v2-glm-53-pi-160-lora` |
| `url` | `opencode@1.2.4` | `examples/paper-urls/run-race.toml` | `agent-distillation-hf/qwen35-4b-think-grpo-base-calls-paper-urls-v2-opencode-124-grpo-lora` |

The Hub QA students are distilled from GLM-5.3's Pi traces (cross-format SFT, recipe (a)). Their questions are the
test rows of `agent-distillation-hf/hf-hub-facts-v2` (all 377, as in the published evaluations), graded live with the
deterministic rubrics (`fact_correct`, `grounded` and the gates).

The URL race is URL extraction (find an arXiv paper's official GitHub repository and project page) in OpenCode 1.2.4,
the harness every published URL-extraction result was measured in. Its student is the best URL student, base-think +
GRPO with call economy w = 0.40 (GRPO alone from the untrained thinking model, no SFT on teacher traces): 85.9% field
accuracy on the 175 `test_hard` papers of `nielsr/paper-url-extraction-v2`, against 74.7% for GLM-5.3
(`examples/paper-urls/README.md`). `run-race.toml` holds exactly what both published evaluations ran: task_v2 (the
student trained on `task_v2_calls_w40.py`, whose call term is train-only, so its prompts and eval-mode rubrics are
task_v2's), OpenCode 1.2.4 with the workdir guard, 180 s and 15 tool calls; `tests/test_race_space.py` checks it
against the two published run configs. Questions are all of `test_hard`, graded by task_v2's deterministic rubrics.
A typed question runs both agents in the same way, but no grade is shown, since there is no gold answer. A race can also list
`open_ended` questions (`{ id, question }`, ids of `agent-distillation-hf/hf-hub-questions` rows): the picker shows them
first, and they run like typed questions, ungraded, because their grade needs the offline judge. The CLI race lists
nine that its student passed on both attempts of its published open-ended evaluation.

Each panel shows the wall time, the tool calls, the output tokens and the cost. For the student it also shows the
thinking tokens, counted with the student's own tokenizer. Teacher cost uses the profile's prices; student cost is
the race's share of endpoint GPU time.

## The student endpoint

One managed Inference Endpoint serves every race's adapter as a LoRA module on the base model (`--max-loras` is the
number of races, now 3; `--max-lora-rank 32` from the profile fits the URL student's r=32 adapter), so no merged model
is needed. A new race's adapter is served only after `deploy.py endpoint --update`. The URL adapter is a raw GRPO
checkpoint (regex `target_modules`, `language_model.` tensor names); the eval stage served it after
`prepare_text_adapter`, which strips only vision tensors (it has none) and lists the modules. After the update, check
that `/v1/models` lists `url`.

- `huggingface/qwen35-4b-think-hub-qa-race`
- one NVIDIA L4 (aws us-east-1), $0.80/h while up
- vLLM 0.34.0 (the profile's version; an endpoint deployed while the profile pinned 0.33.0 keeps it until
  `deploy.py endpoint --update`), with the `eval` stage's serving arguments plus two speed-ups that keep
  the sampling distribution, set in `[endpoint] serve`:
  - CUDA graphs (`enforce_eager = false`);
  - speculative decoding with Qwen3.5's own MTP head (`--speculative-config {"method": "qwen3_5_mtp",
    "num_speculative_tokens": 2}`). The adapter-carrying model verifies the drafts by rejection sampling.
- prefix caching on (vLLM's default): 69% of prompt tokens hit the cache in agent episodes
- at most one replica; scales to zero after 15 idle minutes

Benchmark on the L4: student only, the first 5 test questions of each race (10 episodes per configuration), plus
streamed 600-token completions through the adapter for generation speed:

| Configuration | Mean episode | Median | Generation | Time to first token | Passed |
|---|---|---|---|---|---|
| eager (the `eval` stage's serving) | 52.2 s | 51.6 s | 13.7 tok/s | 0.66 s | 10/10 |
| CUDA graphs | 37.6 s | 31.7 s | 25.2 tok/s | 0.53 s | 10/10 |
| CUDA graphs + MTP (2 tokens), live | 18.9 s | 16.4 s | 44.6 tok/s | 0.54 s | 10/10 |

The student samples at temperature 0.6, so episode lengths vary from run to run: the mean output was 631–773 tokens
per episode across the three runs.

The L4 is the smallest GPU with bf16 that fits a 4B model at the profile's 64k context (a T4 has no bf16).

The first race after the endpoint has scaled to zero waits through a cold start of a few minutes ("waking the GPU").
Both agents start together only once the student answers, so the race stays fair.

## Credentials and isolation

**Threat model.** The agents run shell commands chosen by a model that reads untrusted content: Hub pages and repos
(Hub QA), and, in the URL race, arbitrary web pages (anything a paper links to, including pages written to inject
instructions). So assume any agent can be steered into running any command. It must not reach:

- the `HF_TOKEN` (it pays for both models);
- the app: its code, memory, environment and files;
- another agent: the other side of its race, or an agent of a concurrent race (its workspace, session, server or
  model key);
- anything a later race runs: the tools, the harness binaries and their caches.

What an agent can still do, by design: use its own episode's model through its session key (revoked when the episode
ends) within the race's time and tool-call limits; reach the internet (the tasks need it), and so send out what it can
read, which is its own prompt and workspace (public data); and, since its own harness process runs as its UID, garble
its own episode's record, which only changes what that race shows.

**The token** lives only in the app process:

- `start.sh` writes `HF_TOKEN` to a one-time file and starts the app without it in its environment. `launch.py`
  reads and deletes that file. The token then lives only in the server process's memory: `/proc/<pid>/environ`
  shows the environment the process started with, which never held it.
- The server process is non-dumpable (`PR_SET_DUMPABLE` 0), so processes of the same user cannot read its memory or
  its `/proc` files.
- Agents get a credential-free environment from their harness adapter.
- The agents reach both models only through the library's per-episode key proxy. The proxy accepts a random
  session key, adds the token (and `X-HF-Bill-To` for the teacher) on the way out, and revokes the key when the
  episode ends.
- The app, its tools and the harnesses are installed as root, read-only to everyone else (`chmod -R a+rX,go-w`).
  Agents write only under `/tmp`.

**Agent users.** The image sets no `USER`, and on the deployed Space the app runs as root, so the adapters run every
episode's agent as its own unprivileged UID (`agent_distill/harnesses/isolation.py`), taken from a pool and killed
with every process it left behind before the UID is reused. The app reads what the agent controlled (Pi's session
file, OpenCode's API answers) only as data.

- **Pi** (`cli`, `mcp`) runs one process per episode, as the episode's UID, which owns only its 0700 episode
  directory.
- **OpenCode 1.2.4** (`url`) normally runs one shared server for all sessions, in one workspace (that is how the
  pipeline's stages run it). The Space loads it with `isolate_episodes=True` instead
  (`agent_distill/harnesses/opencode_v1.py`), which gives every episode:
  - its own `opencode serve`, started as the episode's UID in its own process group;
  - its own 0700 workspace (`/tmp/url-eval-*`, the task's prefix, as in the published episodes, with OpenCode's
    data, config and state directories inside it, as there) and its own 0700 home;
  - a loopback port the server picks itself (`--port 0`; the app reads the address from the server's own stdout, so
    no other process can take the port first and pose as it), and a fresh random password
    (`OPENCODE_SERVER_PASSWORD`, which 1.2.4 enforces on every route, the `/event` stream included). Another agent
    that finds the port gets 401. The agent's own shells inherit the password, which opens only its own server;
  - its own key proxy and session key;
  - read-only shared files: the pinned binary, and a cache warmed once at build time (`opencode.warm_shared`: the
    models catalog, OpenCode's built-in plugin, the plugin SDK as a config template each episode copies, and
    ripgrep 14.1.1, the version OpenCode downloads itself). Episodes download nothing and cannot change what later
    episodes run.

  OpenCode's own permission rules (`external_directory: deny`) are not the boundary; the UID is.
  `tests/test_opencode_live.py` runs the real binary as root with two concurrent episodes whose agents probe their
  surroundings: each sees its own UID, cannot read the app's `/proc/<pid>/environ` or memory map, `/root`, the other
  workspace or home, or write the shared cache, and gets 401 from both servers.

`/api/status` reports the process-wide preflight and a check per harness, which runs its pinned binary as an agent
UID: `isolation: {"mode": "own-uid", "ok": true, "harnesses": {"pi@1.6.0": {"ok": true, ...}, "opencode@1.2.4":
{"ok": true, ...}}}`. Races refuse to start if the preflight fails. If a Space ever ran the container as a user that
cannot switch UIDs, agents would fall back to the app's user (`stage-user`, shown in `/api/status`): OpenCode would
still get a private server, workspace and password per episode, and the token would still be protected by the list
above.

Not covered: the agents share the container's network namespace and resources. They can reach loopback services
(the key proxies need a session key, the OpenCode servers a password, and the app's port 7860 is public anyway), and
there are no per-agent CPU, memory or `/tmp` quotas: an agent can slow its neighbours or fill `/tmp` until its
episode's time runs out and its UID is killed (`MAX_CONCURRENT_RACES`, default 2, bounds how many run at once).

## Deploy

```bash
uv run spaces/race/deploy.py endpoint --dry-run   # the endpoint's vLLM args, from the student profile
uv run spaces/race/deploy.py endpoint             # create it (--update to change an existing one)
uv run spaces/race/deploy.py space                # upload the public Space (cpu-basic), set ENDPOINT_URL
```

The bundle holds `spaces/race`, the `agent_distill` package, the races' task folders, `pyproject.toml` and `uv.lock`.
The image installs the locked dependencies (`--extra hub --extra space`, hash-pinned) and runs each task's
`job_setup` (e.g. the pinned `hf` CLI). It installs every race's pinned harness at build time (`setup.py
--install-harnesses`: Pi with its Node, OpenCode's release binary, both sha256-checked, never one found on the
PATH) and warms OpenCode's shared cache, so races download nothing.

The Space's owner sets the `HF_TOKEN` secret. It needs:

- `inference.endpoints.infer.write` on `huggingface`, for the student endpoint;
- Inference Providers calls billed to `huggingface` (`inference.serverless.write` there), for the teacher.

It needs nothing else, not even repo read access: datasets and adapters are public.

## Replays

```bash
python spaces/race/record.py --url http://127.0.0.1:7860 --race mcp --row <question id>
```

This runs a race against a running server and writes `static/replays/<race>.json`, with frames thinned and long
thoughts cut. `deploy.py space` uploads it with the bundle. Recordings are agent trajectories, so they live only in
the public Space and stay out of git (`static/replays/.gitignore`). A deploy without local recordings leaves the
Space's existing ones in place.

## Local run

```bash
cd spaces/race
ENDPOINT_URL=https://<endpoint>.endpoints.huggingface.cloud HF_TOKEN=... uv run --extra hub --extra space python launch.py
```

The CLI race needs the task's tools on the PATH (`python setup.py | bash` installs them, as the image does), and
`python setup.py --install-harnesses` installs both harnesses and warms OpenCode's cache ahead of the first race. As
root, agents run as their own UIDs, so the harness cache (`XDG_CACHE_HOME`), the tools and the Python they use must
live outside root's home (e.g. `UV_PYTHON_INSTALL_DIR=/opt/uv-python` and a venv under `/opt`). Don't run
`tests/test_isolation.py` or `tests/test_opencode_live.py` while a local race runs: they kill processes of the same
agent-UID pool.
