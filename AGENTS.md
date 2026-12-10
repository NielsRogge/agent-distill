# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Cursor, etc.) working in this repository. The design is in
[docs/DESIGN.md](docs/DESIGN.md); read it before changing library code.

## Branches and worktrees

- Develop each feature request and non-hotfix bug fix on a dedicated `<agent>/<short-feature-name>` branch, where `<agent>` is the name of the coding agent doing the work (for example `codex/…`, `claude/…`, `cursor/…`). Never commit independent features directly to `main`.
- If several agents may work in the same local checkout at once, give each its own worktree: the Claude Desktop app's **Worktree** option, `claude --worktree <name>`, or `git worktree add`. Cloud sessions (for example Claude Code on the web) already run in an isolated clone and only need the branch.
- If the agent supplies a detached-HEAD checkout or worktree, create the branch before the first commit.

Example of a manual worktree:

```bash
git fetch origin main
git worktree add -b claude/new-feature ../agent-distill-new-feature origin/main
```

## Python environment

- Python 3.12 (`.python-version`; CI uses 3.12). Use `uv`; `dev` is a dependency group (`uv sync`), not an extra.
- Some environments set `UV_PRERELEASE=allow`, which makes `uv run` / `uv lock` rewrite `uv.lock` with pre-releases. Run uv with `env -u UV_PRERELEASE` there, and check `git diff uv.lock` before every commit. CI runs `uv lock --check` and `uv sync --locked`.
- Keep heavy dependencies (`trl`, `vllm`, `torch`, Playwright) out of the base dependencies: put them in optional extras, or install them in the job that needs them.

## Hugging Face billing

Always bill Hugging Face services to the `huggingface` org, never to a personal account:

- **Inference Providers:** send the `X-HF-Bill-To: huggingface` header (`[hub] bill_to = "huggingface"` in a `run.toml`, or `InferenceClient(bill_to="huggingface")` in ad-hoc scripts).
- **Jobs:** pass `--namespace huggingface` to `hf jobs run` / `hf jobs uv run` (the pipeline does this from `[hub] bill_to`).
- **Inference Endpoints:** create and manage them in the `huggingface` namespace (`--namespace huggingface`).

The library itself must not hardcode `huggingface`, `agent-distillation-hf` or `nielsr`: they belong in the examples' `run.toml` files.

## Credentials

- Never put credentials in an agent's environment or in written records. Agents run shell commands and may print their environment (`env`, `os.environ`).
  - Harness adapters pass an agent only the key its endpoint needs (teachers), and none to students served by local vLLM.
  - Judge and critic keys (e.g. `GEMINI_API_KEY`) are read only by the judge client in the stage process.
  - Profiles name environment variables (`key_env`), never values.
- Write episode records through the library's record writer, which redacts credentials (`hf_`, `sk-`, `ghp_`, `github_pat_`, Google API keys).
- Never print, log or commit a credential, not even partially.

## Hub artifacts

- Every artifact a run publishes on the Hugging Face Hub (models, adapters, datasets, trace and evaluation datasets, and Spaces) must be added to the run's collection (`[hub] collection` in its `run.toml`), and that collection must be public. The collections form a tree, all public:
  - The index, [Agent distillation](https://huggingface.co/collections/agent-distillation-hf/agent-distillation-6b09e6966000e7910fd46633), holds one collection per use case: [Hugging Face Hub QA](https://huggingface.co/collections/agent-distillation-hf/hugging-face-hub-qa-6b0a9ec0b0d291cc23d3e865) (`hf-hub-qa` and `hf-hub-qa-mcp`), [URL extraction](https://huggingface.co/collections/agent-distillation-hf/url-extraction-6b0a9eccda28faaa08678ddb) (`paper-urls`) and [HTML pages](https://huggingface.co/collections/agent-distillation-hf/html-pages-6b0a9ecdb57c79b078ad4480) (`html-pages`).
  - Each use-case collection holds the use case's shared artifacts (question datasets, teacher traces and evaluations, replay pools, Spaces) and one collection per student model family, e.g. "Hub QA · Qwen3.5", "Hub QA · Inkling-2-Mini", "Hub QA · LFM3".
  - A run that trains or evaluates a student uses its family collection; a teacher-only run (traces or teacher evaluations only) uses the use-case collection. A new use case or student family gets a new public collection (ask the user first), added to its parent (`add_collection_item(..., item_type="collection")`).
  - url-extraction's own artifacts stay in its collection on `nielsr`.
- agent-distill's artifacts live in the `agent-distillation-hf` org (moved from `nielsr` on 2026-11-27; the old URLs redirect), including the race Space (`agent-distillation-hf/agent-distill-race`), which the user made public and moved there on 2026-12-10. Ask the user before creating another collection, and create it public.
- Add each repo to its collection when the repo is created, with a one-line note saying what it is (teacher, student, stage, harness).
- Visibility: models and datasets are public, and so is the race Space (on the user's decision; it bundles the library code). Other Spaces, code snapshots (`<run>-code` repos or buckets holding job code), raw harness logs (`<run>-raw` datasets) and this GitHub repository stay private.
- Write every commit as if this repository were public (it will be, once licensed): never commit credentials, `.env` files, agent settings (`.claude/settings.local.json`), raw episode or trace data, or the contents of private or internal datasets. Data lives on the Hub; refer to private resources by name only. Scan the diff for credential patterns before pushing; a credential that reaches git history must be revoked, because the history keeps it.
- Before making a dataset public, scan it for credentials; `distill publish` does the scan and refuses on a hit.
  - Create episode datasets (traces, evaluations) private and make them public only after the scan passes. Never pass `--public` to a job that writes episodes.
  - If a credential is found in a public repo: make the repo private at once, do not delete anything, and tell the user to revoke the token (the repo history keeps it).
- Never delete Hub repos or files without asking the user.
- Agent traces must always be uploaded in a form the Hub's [agent-traces viewer](https://huggingface.co/docs/hub/en/agent-traces) can open: one Pi-format session per episode under `sessions/` (Pi's native session for Pi episodes, the library's Episode-to-Pi exporter for OpenCode). Never upload episode JSONL with full trajectories on its own; slim summaries (e.g. difficulty-probe attempts) are exempt.
  - The `traces` and `eval` stages publish the sessions; prefer them over manual uploads.
  - New code that publishes episodes must go through the library's session publisher, and HF Jobs code staging must include it (the staged wheel does).
  - Check that the dataset page shows the traces in Data Studio before reporting the upload as done.

Example:

```python
from huggingface_hub import HfApi

HfApi().add_collection_item(
    "agent-distillation-hf/hugging-face-hub-qa-6b0a9ec0b0d291cc23d3e865",  # the run's family or use-case collection
    item_id="agent-distillation-hf/<repo>", item_type="model",  # or "dataset" / "space"
    note="Qwen3.5-9B GRPO adapter, opencode@1.2.4 (from SFT on Kimi-K3.1-Pro traces)", exists_ok=True,
)
```

## Harness versions

- Harnesses are pinned in their profiles (`opencode@1.2.4`, `opencode@2.3.2`, `pi@1.6.0`). Never fall back to a binary that happens to be on `PATH`, and never mix traces, training and evaluation across harness versions without the explicit `--allow-harness-mismatch` override.
- Record `harness@version` in every run manifest, episode record, session header and card.

## Parity

- One rubric set per task drives trace acceptance, the GRPO reward and evaluation. The only allowed differences are rubrics tagged `train_only` / `eval_only`; keep the parity tests passing when changing rubrics, adapters or the reward.
- Changes that could move a published number must be checked by rescoring the affected published records (`distill rescore`) and reported with the before/after numbers.

## Spending

- Run `--dry-run` and the budget pilot before launching GPU jobs or large teacher/judge runs, and stay within the `[budget]` caps in the `run.toml`; ask the user before passing `--over-budget`.

## Cleanup after release

- Once the task's merged commit is live and its smoke checks pass, delete the task's local and remote branch, and remove its worktree if one was created.
- First confirm the checkout is clean and that `main` contains the branch's changes (for a squash merge, compare the branch diff against the merge commit's diff).
- Clean up only the task's own branch and worktree.

Example (with a manual worktree):

```bash
git -C ../agent-distill-new-feature status --porcelain   # must be empty
git worktree remove ../agent-distill-new-feature
git branch -D claude/new-feature
git push origin --delete claude/new-feature
```
