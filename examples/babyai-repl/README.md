# babyai-repl: BabyAI gridworlds played by writing Python

Distill **GLM-5.3-Flash** into **Qwen3.5-4B** inside `pi@1.6.0` on [BabyAI](https://minigrid.farama.org/environments/babyai/) levels. The agent does not emit one action per turn: it has a shell and a `py` command that runs Python in a persistent session preloaded with the game (`mission`, `obs`, `step()`), and it writes code to read the grid, plan a route and act.

Unlike the Hub QA examples, the task is a stateful environment, and the student is also evaluated on levels it never saw a trace of.

## Headline results

Solved games out of 100 test seeds per level (first record per row, 40 tool calls / 1200 s per episode, thinking on). The student is recipe (a): actions-only SFT on 674 teacher traces.

Levels with training traces:

| Level | Qwen3.5-4B (base) | + recipe (a) SFT | GLM-5.3-Flash (teacher) |
| --- | ---: | ---: | ---: |
| GoToLocal | 56 | 76 | 88 |
| PickupLoc | 36 | 57 | 94 |
| PutNextLocal | 1 | 24 | 100 |
| BossLevel | 14 | 19 | 81 |
| **All (400)** | 107 | **176** | 363 |

Held-out levels (no training traces from these generators):

| Level | Qwen3.5-4B (base) | + recipe (a) SFT | GLM-5.3-Flash (teacher) |
| --- | ---: | ---: | ---: |
| ActionObjDoor | 47 | 48 | 100 |
| OpenDoorsOrderN4 | 30 | 50 | 100 |
| PutNextS6N3 | 3 | 33 | 100 |
| BlockedUnlockPickup | 0 | 3 | 99 |
| **All (400)** | 80 | **134** | 399 |

- SFT vs base, paired exact McNemar: `p = 2.9e-10` on the trained levels and `p = 1.6e-6` on the held-out levels.
- The gain transfers to new level generators: PutNextS6N3 (a larger PutNextLocal) goes from 3 to 33 without a single PutNextS6N3 trace. It does not reach levels that need a long chain (BlockedUnlockPickup).
- The student stays far from the teacher. One training seed; `UnlockPickup`, `KeyCorridorS3R3` and `Synth` have traces but were not evaluated.

## Artifacts and demo

| | |
| --- | --- |
| Replay demo (PutNextS6N3, all three models on the same 100 layouts) | [agent-distillation-hf/babyai-repl-replay](https://huggingface.co/spaces/agent-distillation-hf/babyai-repl-replay) (static Space; sources in [`spaces/babyai-replay`](../../spaces/babyai-replay/README.md)) |
| Student adapter | [agent-distillation-hf/qwen35-4b-think-babyai-repl-glm-53-flash-pi-160-lora](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-babyai-repl-glm-53-flash-pi-160-lora) |
| Teacher traces (1,400 train episodes) | [agent-distillation-hf/babyai-repl-glm-53-flash-traces](https://huggingface.co/datasets/agent-distillation-hf/babyai-repl-glm-53-flash-traces) |
| Evaluation episodes (base, student, teacher; 8 levels x 100) | [agent-distillation-hf/babyai-repl-evals](https://huggingface.co/datasets/agent-distillation-hf/babyai-repl-evals) |

Some episodes inspect the machine instead of the game (process lists, files outside the workspace), mostly after the game has ended. In the published datasets the output of every such command is replaced by a placeholder and host paths are masked; commands, reasoning and scores are as recorded, and `select_traces.py` on the published traces gives the same 674 traces and supervised tokens.

## The task

- **Rows.** A row is a level and an index (`PickupLoc-full-test-0007`); the game seed is `H(salt, level, split, index)`. `salt.txt` is the salt of the published traces and evaluations, so the same row is the same game. It was private while those runs were made. For a new benchmark, point `BABYAI_SALT_FILE` at a file only the stage can read.
- **Levels** (`LEVELS` in `task.py`), all with the full grid visible (`-full`). Trained: `GoToLocal`, `PickupLoc`, `PutNextLocal`, `UnlockPickup`, `KeyCorridorS3R3`, `Synth`, `BossLevel`. Held out: `ActionObjDoor`, `OpenDoorsOrderN4`, `PutNextS6N3`, `BlockedUnlockPickup`. Each level has a game-step cap of about 4x the BabyAI bot's mean steps.
- **Environment.** `setup` starts one environment server per episode (`envd.py`) in an interpreter the agent cannot use, and copies the session files (`agent/`) into the workspace. The agent talks to it only through `py`.
- **Scoring.** The verdict (success, the action log, the bot's step count) comes from the environment server through `Task.collect`, never from a file or a tool output the agent controls. `rubrics.py`: `solved`, `clean` (no attempt to reach the environment's internals or install the game packages), and efficiency against the bot; `passed` = solved and clean.
- **Prompt.** `system_prompt.txt` (task version 2) asks the agent to work in code.

## Setup

The stage needs two interpreters, so that the agent's Python can never import the game:

```bash
# 1. The stage: this repository with the hub extra and the pinned vLLM. No minigrid.
uv venv -p 3.12 /opt/babyai/venv-eval
uv export --frozen --no-dev --no-emit-project --extra hub > /tmp/req-hub.txt
VIRTUAL_ENV=/opt/babyai/venv-eval uv pip install -r /tmp/req-hub.txt "vllm==0.34.0"
VIRTUAL_ENV=/opt/babyai/venv-eval uv pip install --no-deps -e .

# 2. The environment server: minigrid only, in a directory agents cannot read.
uv venv -p 3.12 /opt/babyai/private/envd-venv
VIRTUAL_ENV=/opt/babyai/private/envd-venv uv pip install "minigrid==3.3.0" "gymnasium==1.4.0"
chmod 700 /opt/babyai/private
export BABYAI_ENVD_PYTHON=/opt/babyai/private/envd-venv/bin/python
```

The episode stages ran as root, so that every agent gets its own UID (`agent_distill/harnesses/isolation.py`) and cannot read `/opt/babyai/private`. Two stages on one machine need different `AGENT_DISTILL_UID_BASE` values.

Check the installation without a model (the BabyAI bot's actions are replayed through the agent's path):

```bash
BABYAI_LEVELS=PickupLoc-full,PutNextS6N3-full python examples/babyai-repl/selftest.py --seeds 5 --split test
```

## Reproducing the results

Environment variables select the rows: `BABYAI_LEVELS` (comma-separated level keys) and `BABYAI_COUNTS` (`split=n` or `split=a:b`).

**1. Teacher traces** (1,400 episodes, train indices 0-199 of the seven trained levels, about $5 on the HF router):

```bash
BABYAI_COUNTS=train=200 python -m agent_distill.stages.traces \
  --task examples/babyai-repl --harness pi@1.6.0 --teacher glm-5.3-flash-32k --split train \
  --attempts 1 --rerun-cut-short 1 --concurrency 8 --timeout 1200 --max-tool-calls 40 \
  --bill-to <org> --budget-usd 8 --output-dir runs/traces --output-repo '' --judge ''
```

**2. Selection** (674 traces: passed, efficiency >= 0.5, at least half of the `step()` calls computed by code, at most one Python error):

```bash
python examples/babyai-repl/select_traces.py runs/accepted.jsonl runs/traces/episodes/teacher/train.jsonl
```

**3. SFT, recipe (a)** (actions only: empty unsupervised think block, visible prose stripped, KL replay on the student's out-of-domain pool; 8 passes, lr 3e-5, LoRA r16; 318 updates, about 1.6 h on one 96 GB GPU):

```bash
python -m agent_distill.stages.sft --task examples/babyai-repl --harness pi@1.6.0 --student qwen3.5-4b-think \
  --traces runs/accepted.jsonl --replay-repo agent-distillation-hf/qwen35-4b-think-replay-openr1-oasst \
  --no-4bit --max-length 32768 --full-trajectory --think-target empty --strip-visible-text \
  --output runs/sft/adapter
```

Add `--dry-run` to render and tokenize only: it should report 674 examples and 1,131,606 supervised tokens.

**4. Evaluation** (base without `--adapter`; the held-out levels with the second `BABYAI_LEVELS` value):

```bash
BABYAI_LEVELS=GoToLocal-full,PickupLoc-full,PutNextLocal-full,BossLevel-full \
python -m agent_distill.stages.eval --task examples/babyai-repl --harness pi@1.6.0 \
  --student qwen3.5-4b-think --model Qwen/Qwen3.5-4B --split test --limit 100000 --concurrency 16 \
  --timeout 1200 --max-tool-calls 40 --adapter runs/sft/adapter --adapter-label adapter --adapter-only \
  --output-dir runs/eval --output-repo '' --no-raw-upload --judge ''
# held out: BABYAI_LEVELS=ActionObjDoor-full,OpenDoorsOrderN4-full,PutNextS6N3-full,BlockedUnlockPickup-full
```

The teacher's column comes from the traces stage on `--split test` with the same limits.

**5. Paired comparison** (per-level counts and the exact McNemar p-value):

```bash
python examples/babyai-repl/mcnemar.py runs/eval-base/episodes/base/test.jsonl runs/eval/episodes/adapter/test.jsonl base sft
```

These are the stage commands the published runs used (with local output directories; the datasets were uploaded afterwards, see above). The example has no `run.toml` yet.

## Files

```
task.py             rows, seeds, environment start/stop (setup, collect), prompt
rubrics.py          solved, clean, efficiency, computed-step share
envd.py             the environment server (runs in the minigrid interpreter)
agent/              the agent's side: the py command, the session kernel, the game API
salt.txt            the seed salt of the published runs
select_traces.py    trace selection for SFT
mcnemar.py          paired comparison of two evaluations
selftest.py         model-free check through the agent's path
randomtest.py       random-policy baseline through the agent's path
```
