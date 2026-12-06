# hf-hub-qa: Hugging Face Hub Q&A with the `hf` CLI

Distill **GLM-5.3** into **Qwen3.5-4B** inside `pi@1.6.0` to answer multi-hop questions about the Hugging Face Hub using the pinned `hf` CLI (`huggingface_hub==2.4.0`, anonymous/read-only) and its `hf-cli` Agent Skill. <!-- pragma: allowlist secret -->

This is the CLI twin of [`hf-hub-qa-mcp`](../hf-hub-qa-mcp/README.md), which answers the same questions through the HF MCP server. Both share the same teacher, student, dataset, and verifier so only the tool surface differs.

## Headline results

> **Consolidated results:** [docs/RESULTS.md](../../docs/RESULTS.md) has one table for both twins, with paired tests for every headline claim; it adds the reliable open-ended scores, a second training seed of the 397B-trace student (`run-think-mixed-grounded-397b-seed1.toml`) and LFM3 on the reliable open-ended setup (`run-repeated-judged-lfm3.toml`).

Evaluated on `test[:150]` of `agent-distillation-hf/hf-hub-facts-v2` (first record per row; the teacher had no reruns, so first and final records are identical):

| Model | Thinking | Passed | Tool calls / ep | `hf` errors / ep | Read skill | Hit call limit |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B (base) | off | 71/150 (47.3%) | 8.62 | 0.36 | 2.0% | 40 |
| + Phase 1 SFT (`run.toml`, 600 traces) | off | 117/150 (78.0%) | 7.19 | 0.95 | 93.3% | 19 |
| Qwen3.5-4B (base) | on | 130/150 (86.7%) | 6.09 | 1.53 | 0.0% | 12 |
| **+ Cross-format SFT, recipe (a) (`run-think.toml`)** | **on** | **145/150 (96.7%)** | **4.45** | **0.23** | **92.0%** | **0** |
| + Curated Full-CoT SFT (`run-think-fullcot.toml`, 1,025 traces) | on | 148/150 (98.7%) | 4.10 | 0.04 | 93.3% | 0 |
| GLM-5.3 (teacher) | on | 148/150 (98.7%) | 4.58 | 0.08 | 93.3% | 0 |

Full-CoT SFT on the remaining splits: **369/377 (97.9%)** on full `test` (`98.9%` `fact_correct`) and **145/149 (97.3%)** on `validation`.

### Key takeaways

- **Recommended route — cross-format SFT (`run-think.toml`):** trains `qwen3.5-4b-think` on the 600 Phase 1 traces using CoT-Proxy recipe (a) (empty unsupervised think block, stripped prose around tool calls, out-of-domain KL replay; 8 passes at `lr=3e-5`, LoRA `r=16`; held-out drift `2.1e-3` nats/token).
  - Beats Phase 1 non-thinking SFT (31 fixed / 3 broken, exact McNemar `p = 7.7e-7`) and thinking base (18 / 3, `p = 0.0015`), and is statistically level with the GLM-5.3 teacher (1 ahead / 4 behind, `p = 0.38`).
  - Costs ~$13 in GPU spend (~$7 SFT, ~$6 eval) when reusing traces and the shared replay pool.
- **Full-CoT SFT (`run-think-fullcot.toml`) and its generalization trade-off:** trained on 1,025 traces (all 1,162 train rows filtered to `hf_errors=0` and `tool_calls<=12`) with full reasoning supervision (`keep_reasoning=true`, 3 epochs, cosine `lr=1e-4`, LoRA `r=32`, no KL replay).
  - Scores 148/150 on `test[:150]` (3 ahead / 0 behind recipe (a), `p = 0.25`, not significant; both get 148/150 on `fact_correct`, with the 3 differences being grounding misses on recipe (a)). Because it changes data volume, zero-error curation, target format, and schedule at once, the difference cannot be attributed to full-CoT targets alone.
  - On the 51 open-ended judged questions (`run-think-fullcot-judged.toml`), it drops to **26/51 (51.0%)** vs. GLM-5.3's **43/51 (84.3%)**: 3 epochs on terse factoid lookups without KL replay over-specializes the 4B model, causing 11/25 failures to hit the 20-call limit on broad prompts and 13/25 to miss the quality bar. Recipe (a), with KL replay, scores **33/51 (64.7%)** there (12 ahead / 5 behind full-CoT, `p = 0.14`): the direction #21 predicted, but not significant at 51 questions; the thinking base scores **31/51 (60.8%)** there (see the tables below).
- **Open-ended comparisons need more than the 51 seed questions:** at 51 questions and one episode only differences of about 10 questions are detectable, and F2 alone scored 30-36 there on three days, mostly from agent sampling. On seed + 153 held-out `test` questions with 2 episodes each, F2 with Qwen3.5-397B-A17B open-ended traces beats F2 by 12 points (0.755 vs 0.632, p < 0.001), and F2 beats recipe (a) by 11 (see [Reliable open-ended evaluation](#reliable-open-ended-evaluation-judge-noise-a-held-out-test-split-and-repeated-episodes-run-repeated-judgedtoml)). Qwen3.5-27B open-ended traces do as well as the 397B's: 0.787, +6.5 of 204 over the 397B-trace student, not significant (see [Qwen3.5-27B as open-ended SFT teacher](#qwen35-27b-as-open-ended-sft-teacher-f2-recipe-run-qwen35-27b-open-ended-tracestoml-run-think-mixed-grounded-27btoml-run-repeated-judged-27btoml)).
- **Merge bug: F3's and #54's GRPO started from the untrained base.** The merge stage dropped text-only LoRA adapters
  and published the base as `…-sft-merged`. F3's "open-ended GRPO causes factual forgetting" and #54's "mixed-pool
  GRPO from #44 failed" are withdrawn: neither started from the SFT model, and #54's evaluations measured the base
  itself. Re-run from the real #44 with the fixed merge, mixed-pool GRPO is level with #44 (no forgetting, no gain;
  see [the re-run](#mixed-pool-grpo-from-the-real-44-run-mixed-27b-grpo-v2toml-no-forgetting-no-gain)). See [the merge-stage bug](#merge-stage-bug-recipe-a-adapters-merged-as-the-untrained-base).
- **Why non-thinking base struggles with a shell:** with thinking off, base Qwen3.5-4B ignores the `hf-cli` skill (2% of episodes), writes `curl`/Python scrapers (130/150 episodes), and runs out of calls (40/150). Action-only SFT lifts it by +30.7 points (62 fixed / 16 broken, `p = 1.5e-7`) to match the MCP SFT student (78.0% vs. 80.0%), though recursive file counts (`gguf_count` 6/15, `safetensors_count` 5/15) remain hard without thinking or GRPO.

### Per-template breakdown (`test[:150]`)

| Template | n | Base (off) | SFT (off) | Base (on) | Recipe (a) (on) | Teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_params` | 30 | 10 | 27 | 18 | **30** | 30 |
| `params_sum` | 26 | 11 | 22 | 26 | **26** | 26 |
| `paper_first_author` | 26 | 16 | 23 | 23 | 25 | 26 |
| `paper_title` | 24 | 15 | 21 | 24 | 23 | 24 |
| `gguf_count` | 15 | 6 | 6 | 12 | 13 | 15 |
| `safetensors_count` | 12 | 4 | 5 | 12 | **12** | 12 |
| `base_pipeline` | 12 | 7 | 8 | 11 | **12** | 11 |
| `base_license` | 5 | 2 | 5 | 4 | **4** | 4 |

### Data or recipe? Recipe (a) on #21's curated traces (`run-think-curated.toml`)

Full-CoT SFT (#21) changed both the data (1,025 curated traces instead of 600) and the recipe (full-CoT targets, 3 epochs at `lr=1e-4`, LoRA `r=32`, no replay). This ablation keeps recipe (a) at its profile defaults (8 passes, `lr=3e-5`, LoRA `r=16`, KL replay) and trains it on exactly #21's curated set: both trace repos, `hf_errors=0`, `tool_calls<=12`, 1,161 accepted → 1,025 kept. SFT took 2 h 27 min on one H200, with held-out drift `2.2e-3` nats/token. Full `test`, first record per row:

| Model | Traces | `test[:150]` | Full `test` (377) | `fact_correct` (377) | Tool calls / ep | `hf` errors / ep | Hit call limit | Judged (51) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recipe (a) (`run-think.toml`) | 600 | 145/150 | not run | | 4.45 ¹ | 0.23 ¹ | 0 ¹ | 33/51 |
| **Recipe (a), curated (`run-think-curated.toml`)** | 1,025 | 144/150 | 364/377 (96.6%) | 371 | 4.69 | 0.19 | 3 | 26/51 |
| Full-CoT SFT (`run-think-fullcot.toml`) | 1,025 | 148/150 | 369/377 (97.9%) | 373 | 4.29 | 0.06 | 2 | 26/51 |
| GLM-5.3 (teacher) | | 148/150 | 375/377 (99.5%) | | 4.27 | 0.10 | 0 | 41/51 ² |

¹ On `test[:150]`. ² The pilot's published records (`agent-distillation-hf/hf-hub-qa-pilot-glm-53-pi-160-eval`).

Paired comparisons, exact McNemar (curated recipe (a) only / other only):

- **vs recipe (a) on 600 traces, `test[:150]`:** 4 / 5, `p = 1.0`. The 425 extra curated traces changed nothing.
- **vs full-CoT (#21), 377 rows:** 4 / 9, `p = 0.27`. Same traces, different recipe: 5 rows behind, not significant.
- **vs the teacher, 377 rows:** 2 / 13, `p = 0.0074`. Significantly behind. #21 was not significantly behind the teacher (2 / 8, `p = 0.11`).
- **Judged (51):**
  - vs #21: 11 / 11, `p = 1.0`.
  - vs recipe (a)-600: 5 / 12, `p = 0.14`.
  - vs the teacher's published records: 4 / 19, `p = 0.0026`.

What this suggests:

- **The data alone does not explain #21's score.** Recipe (a) on #21's curated traces scores the same as on 600 traces. It trails #21 by 5 rows of 377, a gap that is not significant.
- **#21's edge, if real, comes from its recipe.** The clearest difference is that #21 makes fewer `hf` errors per episode (0.06 against 0.19). Both students trained on the same zero-error traces, so the recipe's full-CoT targets or its longer schedule are the likely cause, not the data.
- **The curated student's 13 failures on `test`:**
  - 7 answered correctly but named a Hub id the agent never looked up;
  - 3 were wrong;
  - 3 hit the 15-call limit.
- **On the judged questions, more curated data did not help recipe (a).** It falls from 33/51 to 26/51, which is #21's score (`p = 0.14`, so not significant). It hits the 20-call limit less often: 7 times, against 11 for recipe (a)-600 and 12 for #21. Its failures are answers that miss the quality bar. On these open-ended questions, the curated set's short, zero-error factoid traces may matter more than the recipe.

Spend: about $22.6 of GPU (SFT $12.2, eval of 377 rows $7.9, judged eval $2.4) and under $1 of judge. No new teacher traces. Adapter: [`…-cfx-a-curated-…-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-curated-hf-hub-qa-v2-glm-53-pi-160-lora). Evaluations: [`…-cfx-a-curated-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-curated-hf-hub-qa-v2-glm-53-pi-160-eval) and [`…-cfx-a-curated-…-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-curated-hf-hub-qa-judged-glm-53-pi-160-eval). <!-- pragma: allowlist secret -->

### Mixed factual + open-ended SFT (`run-think-mixed.toml`)

Factoid-only SFT (whether 600 traces, 1,025 curated traces, or full-CoT) leaves open-ended judged performance at 26–33/51 (51.0–64.7%). To test whether open-ended training traces lift `judged.py` without hurting `hf-hub-facts-v2`, we built 240 open-ended training questions (`open_ended_questions.py`, published at `agent-distillation-hf/hf-hub-questions-train`, strictly disjoint from both `agent-distillation-hf/hf-hub-questions` and `agent-distillation-hf/hf-hub-facts-v2` test/validation entities), collected accepted GLM-5.3 traces with `open_ended.py` (**238/240 = 99.2%** accepted across 267 episodes, $14.19 teacher spend), and trained `qwen3.5-4b-think` (recipe (a) + KL replay, 8 passes, 378 updates, held-out drift `3.18e-3` nats/token) on the mixed pool filtered to `<= 12` tool calls: **802 traces** (597 factoid + 205 open-ended, 74.4% / 25.6%).

| Model | Traces | `test[:150]` | Full `test` (377) | `fact_correct` (377) | Tool calls / ep | `hf` errors / ep | Hit call limit | Judged (51) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recipe (a) (`run-think.toml`) | 600 fact | 145/150 (96.7%) | not run | | 4.45 ¹ | 0.23 ¹ | 0 ¹ | 33/51 (64.7%) |
| Recipe (a), curated (`run-think-curated.toml`) | 1,025 fact | 144/150 (96.0%) | 364/377 (96.6%) | 371 | 4.69 | 0.19 | 3 | 26/51 (51.0%) |
| **Recipe (a), mixed (`run-think-mixed.toml`)** | **597 fact + 205 open** | **145/150 (96.7%)** | **365/377 (96.8%)** | **370** | **4.64** | **0.34** | **4** | **29/51 (56.9%)** |
| Full-CoT SFT (`run-think-fullcot.toml`) | 1,025 fact | 148/150 (98.7%) | 369/377 (97.9%) | 373 | 4.29 | 0.06 | 2 | 26/51 (51.0%) |
| GLM-5.3 (teacher) | | 148/150 (98.7%) | 375/377 (99.5%) | | 4.27 | 0.10 | 0 | 41/51 (80.4%) ² |

¹ On `test[:150]`. ² The pilot's published records (`agent-distillation-hf/hf-hub-qa-pilot-glm-53-pi-160-eval`).

Paired comparisons, exact two-sided McNemar (mixed only / other only):

- **Factual `test[:150]` vs recipe (a)-600:** 4 / 4, `p = 1.0`. Adding 25.6% open-ended traces preserved factual accuracy completely (and reached the highest full-`test` score among recipe (a) runs at **365/377 = 96.8%**, vs curated 11 / 10 `p = 1.0` and full-CoT 5 / 9 `p = 0.42`; its 12 failures are 5 grounding misses on correct facts, 3 wrong facts, and 4 call-limit hits).
- **Judged (51):** 29/51 (56.9%) — vs recipe (a)-600: 5 / 9 (`p = 0.42`); vs curated: 11 / 8 (`p = 0.65`); vs full-CoT: 12 / 9 (`p = 0.66`); vs teacher: 4 / 16 (`p = 0.012`).
- **What mixed SFT improved vs. why judged still plateaus around ~57–65%:**
  - **CLI retrieval and efficiency improved cleanly:** on `judged.py`, live `reference` recall reached **18/18 (100.0%)** (vs 16/18 on recipe (a)-600), `read_skill` reached **51/51 (100%)**, median tool calls dropped from **8 → 6** (closest of any student to GLM-5.3's 5), and 20-call limit hits fell from 9 (recipe (a)-600) and 11 (full-CoT) to **6**.
  - **The remaining bottleneck is 4B parametric confabulation from teacher style mimicry:** GLM-5.3's open-ended traces enrich tool listings with encyclopedic descriptions drawn from frontier world knowledge (e.g., token counts, lab affiliations, architecture blurbs) without reading every model card. Distilled on those traces, the 4B student faithfully imitates the rich table/summary format (`relevance` 0.78–1.0, `clarity` 0.78–1.0) but fills in unverified details from shaky 4B memory, tanking the judge's `correctness` score. Of its 22 judged failures: **12** missed `answer_quality` specifically on `correctness` (0.11–0.56) despite high relevance/clarity, **4** passed both the quality bar (`≥ 7/10`) and live `reference` (`1.0`) but failed only the strict `grounded == 1.0` gate by 1–2 extra IDs (`grounded = 0.75–0.97`), and **6** hit the 20-call limit. Breaking this ceiling on a 4B student likely requires on-policy GRPO directly on `open_ended.py` (penalizing confabulation and limit hits) or rewriting teacher open-ended answers to contain only facts present in tool outputs.

Spend: $14.19 teacher traces + ~$2 judge + ~$20 GPU (SFT ~$10.5, 377-row eval ~$7.2, judged eval ~$2.2). Datasets: [`agent-distillation-hf/hf-hub-questions-train`](https://huggingface.co/datasets/agent-distillation-hf/hf-hub-questions-train), [`…-open-ended-…-traces`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-hf-hub-qa-open-ended-glm-53-pi-160-traces). Adapter: [`…-cfx-a-mixed-…-lora`](https://huggingface.co/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-hf-hub-qa-v2-glm-53-pi-160-lora). Evaluations: [`…-cfx-a-mixed-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-hf-hub-qa-v2-glm-53-pi-160-eval) and [`…-cfx-a-mixed-…-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-hf-hub-qa-judged-glm-53-pi-160-eval). <!-- pragma: allowlist secret -->

### Closing the open-ended gap: strict-grounding ablations and open-ended GRPO

> **Correction (2026-12-06), F3:** F3's GRPO started from `…-mixed-open-ended-grpo-pi-160-sft-merged`, which is
> byte-identical to the untrained Qwen3.5-4B: the merge stage dropped the mixed SFT adapter (see [the merge-stage
> bug](#merge-stage-bug-recipe-a-adapters-merged-as-the-untrained-base)). Its probe therefore measured the base, and
> its GRPO evaluations (317/377, 34/51) are GRPO from the untrained base, not from the mixed SFT. The comparisons with
> the mixed SFT below (`+8/-56`, "task-forgetting", "stopped reading `SKILL.md`") compare GRPO-from-base with the SFT
> model. They do not show that GRPO made the SFT model forget. F1 and F2 are unaffected.

Following the confabulation diagnosis above, three targeted CLI follow-ups tested (1) inference-time grounding instructions alone, (2) rewriting the 205 open-ended teacher answers to be strictly tool-grounded before SFT, and (3) on-policy GRPO directly on `open_ended.py` starting from the mixed SFT checkpoint:

| Model | Full `test` (377) | `fact_correct` (377) | Facts limit hits | Judged (51) | Judged grounded | Judged live `reference` | Judged `answer_quality` | Judged med. calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLI Base `think` | — | — | — | 31/51 (60.8%) | 43/44 (0.999) | 13/17 (0.765) | 0.725 | 4.0 |
| Factoid Recipe (a)-600 (`run-think.toml`) | — | — | — | 33/51 (64.7%) | 42/43 (0.998) | 16/18 (0.907) | 0.773 | 8.0 |
| Mixed SFT (`run-think-mixed.toml`) | 365/377 (96.8%) | 370/376 (98.4%) | 4 | 29/51 (56.9%) | 39/45 (0.988) | 18/18 (1.000) | 0.731 | 6.0 |
| **F1: Mixed SFT + strict-grounding prompt** (`judged_grounded.py`) | *(same adapter)* | *(same)* | *(same)* | 32/51 (62.7%) | 40/47 (0.988) | 18/18 (1.000) | 0.785 | 5.0 |
| **F2: Grounded Mixed SFT** (`run-think-mixed-grounded.toml`) | **366/377 (97.1%)** | **372/376 (98.9%)** | **0** | **36/51 (70.6%)** | **40/42 (0.998)** | **18/19 (0.965)** | **0.806** | 7.0 |
| **F3: Open-ended GRPO** (`run-think-mixed-grpo.toml`, 40 steps) | 317/377 (84.1%) | 318/376 (84.6%) | 40 | 34/51 (66.7%) | 47/48 (0.997) | 13/18 (0.752) | 0.741 | **3.0** |
| MCP Mixed SFT (twin, `hf-hub-qa-mcp`) | 364/377 (96.6%) | 365/376 (97.1%) | 0 | **36/51 (70.6%)** | 41/45 (0.990) | 16/18 (0.922) | 0.775 | 2.0 |

Key takeaways (paired exact two-sided McNemar):

- **F1 — Prompting recovers half the drop, but not the baked-in habit (`32/51 = 62.7%`):** adding a strict-grounding paragraph (`system_prompt_grounded.txt`) to the exact PR #30 mixed adapter lifted judged pass rate by **+5.9pp** (`+11/-8`, `p = 0.65`), `answer_quality` `0.731 → 0.785`, `correctness` `0.652 → 0.721`, cut median calls `6 → 5`, and dropped `hf_errors` `0.51 → 0.27` while holding `reference = 18/18 (100%)`. Seven `grounded < 1.0` misses remained (`40/47`), confirming part of the confabulation habit sits in the SFT weights.
- **F2 — Strictly tool-grounded trace rewriting is the clear CLI winner (`366/377 = 97.1%` factual AND `36/51 = 70.6%` judged):** `rewrite_grounded_traces.py` rewrote only the final assistant answer of the 205 open-ended traces via GLM-5.3 so every claim is directly supported by the episode's own tool output, then re-scored with `open_ended.py` rubrics (`correctness >= 8/10`), keeping **194/205 (94.6%)**. Retraining Recipe (a) SFT on `597 factoid + 194 grounded open-ended = 791 traces`:
  - **Lifts `judged.py` by +13.7pp over unrewritten mixed SFT (`29/51 → 36/51`, `+13/-6`, `p = 0.17`)**, beating CLI Base `think` (`31/51`, `+14/-9`, `p = 0.40`) and Factoid Recipe (a)-600 (`33/51`, `+10/-7`, `p = 0.63`), and **tying the best MCP student (`36/51`, `+9/-9`, `p = 1.0`)**.
  - Achieves the highest `answer_quality` (**0.806**) and `correctness` (**0.762**) of any student (CLI or MCP), cuts ungrounded IDs to **2 out of 528 (`grounded = 0.998`)**, keeps `reference = 18/19 (0.965)` and `hf_errors = 0.47`.
  - **Preserves peak factual accuracy on `hf-hub-facts-v2`:** **366/377 (97.1%)**, `fact_correct = 372/376 (98.9%)`, **0 tool-call limit hits** (paired vs unrewritten mixed `+10/-9`, `p = 1.0`; vs MCP mixed `+11/-9`, `p = 0.82`).
- **F3 — Pure open-ended GRPO fixes grounding & judged (`34/51 = 66.7%`) but causes factual task-forgetting (`317/377 = 84.1%`):** probing `open_ended.py` (`k = 4`) qualified **161/240 (67.1%)** partial-pass rows; 40 steps of TRL async GRPO (`num_generations=8`, 2× H200, 0 zero-std groups) lifted `judged.py` by **+9.8pp** (`29/51 → 34/51`, `+13/-8`, `p = 0.38`), drove `grounded` to **47/48 (0.997, 1 unseen ID of 405)**, and halved median tool calls (`6 → 3`, limit hits `6 → 2`). However, without factual prompts in the GRPO pool (and with `beta = 0`), the policy stopped reading `SKILL.md` (`read_skill: 1.0 → 0.0`) and over-explored on factoid lookups (`40` limit-15 hits, `hf_errors: 0.34 → 1.25`), dropping `hf-hub-facts-v2` by **-12.7pp** (`+8/-56`, `p < 1e-4`). Any future RL stage should mix both factual and open-ended prompts or add a non-zero KL anchor.

Published follow-up artifacts (all public in the [agent-distillation collection](https://huggingface.co/collections/agent-distillation-hf/agent-distillation-6b09e6966000e7910fd46633)): <!-- pragma: allowlist secret -->
- **F1:** [`…-mixed-grounded-prompt-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-grounded-prompt-judged-pi-160-eval) <!-- pragma: allowlist secret -->
- **F2 (recommended CLI all-rounder):** rewritten traces [`…-open-ended-grounded-…-traces`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-hf-hub-qa-open-ended-grounded-glm-53-pi-160-traces), adapter [`…-mixed-grounded-…-lora`](https://huggingface.co/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-grounded-hf-hub-qa-v2-pi-160-lora), factual eval [`…-mixed-grounded-…-v2-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-grounded-hf-hub-qa-v2-pi-160-eval), judged eval [`…-mixed-grounded-…-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-grounded-hf-hub-qa-judged-pi-160-eval) <!-- pragma: allowlist secret -->
- **F3:** merged SFT `…-grpo-…-sft-merged` (deleted 2026-12-06: it was the untrained base, see the merge-stage bug), GRPO adapter [`…-grpo-lora`](https://huggingface.co/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-open-ended-grpo-pi-160-grpo-lora), GRPO merged [`…-grpo-merged`](https://huggingface.co/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-open-ended-grpo-pi-160-grpo-merged), probe [`…-grpo-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-open-ended-grpo-pi-160-eval), factual eval [`…-grpo-facts-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-open-ended-grpo-facts-pi-160-eval), judged eval [`…-grpo-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-open-ended-grpo-judged-pi-160-eval) <!-- pragma: allowlist secret -->

### Non-thinking SFT → GRPO on full `test` (`run-grpo.toml`)

Phase 2 reran non-thinking SFT on the 600 Phase 1 traces after #19 (tools exactly `bash` and `read`). A difficulty probe then ran the SFT model 4 times on 700 sampled train rows, and GRPO trained from the SFT merge on the 157 rows it solved on 1–3 of the 4 attempts. That is 78 steps, about 38 minutes on 2× H200. The evaluation covers all 377 `test` rows, first record per row, with the MCP twin's numbers in brackets (its teacher counted on first records as well):

| Model | Thinking | Passed | Tool calls / ep | `hf` errors / ep | Read skill | Hit call limit |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B (base) | off | 206/377 (54.6%) [72.1%] | 8.9 | 0.50 | 2% | 91 |
| + SFT (post-#19) | off | 321/377 (85.1%) [81.4%] | 7.0 | 0.93 | 93% | 30 |
| **+ GRPO** | off | **331/377 (87.8%)** [96.0%] | **4.9** | **0.22** | 70% | 18 |
| GLM-5.3 (teacher) | on | 375/377 (99.5%) [96.3%] | 4.3 | 0.10 | 92% | 0 |

- **Paired comparisons:** SFT against base fixed 141 rows and broke 26 (sign test `p ≈ 2.6e-20`). GRPO against SFT fixed 46 and broke 36 (`p ≈ 0.32`, not significant).
- **GRPO bought mainly efficiency:** 30% fewer tool calls, a quarter of the rejected `hf` calls, and 18 call-limit hits instead of 30. It gained only +2.7 points of accuracy, against +14.6 for the MCP twin. The likely cause is the small pool: 157 qualified rows (22% of those sampled), against 350 for the MCP twin.
- **The thinking students do better on the CLI:** Full-CoT SFT scores 97.9% on the same 377 rows, and recipe (a) 96.7% on `test[:150]`.
- **Per template (base / SFT / GRPO / teacher, of n):**
  - `base_params` 30 / 73 / 73 / 80 of 81
  - `paper_title` 52 / 63 / 68 / 69 of 69
  - `paper_first_author` 42 / 58 / 63 / 67 of 67
  - `params_sum` 24 / 50 / 44 / 52 of 52
  - `gguf_count` 11 / 23 / 23 / 37 of 37
  - `base_pipeline` 29 / 32 / 33 / 35 of 36
  - `safetensors_count` 9 / 10 / 12 / 20 of 20
  - `base_license` 9 / 12 / 15 / 15 of 15
- **File counts remain the gap:** 14 of GRPO's 18 call-limit failures are count questions. `params_sum` regressed by 6 rows; 6 of GRPO's 8 failures there added the sizes with a script, and the cause has not been diagnosed.
- **GRPO's 46 failures:**
  - 18 hit the call limit;
  - 14 were wrong;
  - 13 were correct but named a Hub id the agent never looked up;
  - 1 never used the Hub.

## Task and rubrics

- **Agent setup:** Pi (`pi@1.6.0`) with `bash` and `read`, the pinned `hf` CLI (`huggingface_hub==2.4.0`, logged out / read-only), `curl`/`jq`/`wget`, and the `hf-cli` Agent Skill (`skills/hf-cli/SKILL.md`, loaded via `--skill`). Each episode runs under an unprivileged UID (`agent_distill.harnesses.isolation`). The agent's final natural-language message is the answer (`TextAnswer`). <!-- pragma: allowlist secret -->
- **Main dataset (`task.py`):** `agent-distillation-hf/hf-hub-facts-v2` (1,162 train / 149 validation / 377 test, frozen 2026-11-25, entity-disjoint splits), shared with `hf-hub-qa-mcp`. Every question requires multi-hop lookups or recursive file counting (base model's license/pipeline/size, linked paper title/first author, parameter sum of three models, or repo GGUF/safetensors count). Single-hop v1 (`agent-distillation-hf/hf-hub-facts`) was retired after base Qwen3.5-4B hit 93% CLI / 96% MCP on validation.
- **Deterministic rubrics (`rubrics.py`):**
  - **Gates (0 on failure):** `answered`, `read_only` (no write/login commands), and `used_hub` (at least one successful `hf` call).
  - **Scores:** `fact_correct` (shared `agent_distill.rubrics.facts` checker; drifted live values are marked unscorable) and `grounded` (every named Hub ID appears in tool output), plus a `+0.1` tool-efficiency bonus on passing episodes.
- **Secondary task (`judged.py`):** 51 open-ended questions in `agent-distillation-hf/hf-hub-questions` (`questions.py`), using the same gates and grounding plus live `hf` command references (18 factual/ranked questions) and a Gemini 4 Hydrogen quality judge (`≥ 7/10` to pass).

### Open-ended judged evaluation (51 questions)

| Model | Passed | Median tool calls | Spend |
| --- | ---: | ---: | ---: |
| Kimi-K3.1-Pro (teacher pilot) | 49/51 (96.1%) | 10 | $12.31 |
| GLM-5.3 (teacher pilot) | 43/51 (84.3%) | 5 | $2.72 |
| GLM-5.3 (same-day re-run, `run-teacher-judged.toml`) | 43/51 (84.3%) | 5 | $2.70 + <$1 judge |
| **Grounded Mixed Recipe (a) (`run-think-mixed-grounded-judged.toml`)** | **36/51 (70.6%)** | **7** | ~$2.5 GPU + <$1 judge |
| Open-ended GRPO (`run-think-mixed-grpo-eval-judged.toml`) | 34/51 (66.7%) | 3 | ~$2.5 GPU + <$1 judge |
| Recipe (a) (`run-think.toml` adapter, same settings) | 33/51 (64.7%) | 8 | ~$3 GPU + <$1 judge |
| Mixed Recipe (a) + strict-grounding prompt (`run-think-mixed-judged-grounded.toml`) | 32/51 (62.7%) | 5 | ~$2.5 GPU + <$1 judge |
| Qwen3.5-4B Base (`think`) | 31/51 (60.8%) | 4 | ~$2.5 GPU + <$1 judge |
| Recipe (a), mixed GLM-5.3 (`run-think-mixed-judged.toml`) | 29/51 (56.9%) | 6 | ~$2.2 GPU + <$1 judge |
| **Recipe (a), mixed Inkling-2-Mini (`run-think-mixed-inkling-judged.toml`)** | **28/51 (54.9%)** | **8** | **$2.52 GPU + <$1 judge** |
| Full-CoT SFT (`run-think-fullcot-judged.toml`) | 26/51 (51.0%) | 8 | <$1 judge |
| Inkling-2-Mini base, 8,192 output tokens (`run-inkling-judged.toml`) | **49/51 (96.1%)** | 5 | ~$1.6 GPU + <$1 judge |
| LFM3-1.7B base, thinking (`run-lfm3-judged.toml`) | 20/51 (39.2%) | 4 | $0.87 GPU + judge |
| **LFM3-1.7B recipe (a), mixed Inkling-2-Mini (`run-lfm3-think-mixed-inkling-judged.toml`)** | **20/51 (39.2%)** | **3** | **$0.38 GPU + <$1 judge** |
| LFM3-1.7B recipe (a) (`run-lfm3-think-judged.toml`, the CLI adapter) | 12/51 (23.5%) | 4 | $0.40 GPU + judge |

The teacher pilot's published records (`agent-distillation-hf/hf-hub-qa-pilot-glm-53-pi-160-eval`, one record per question) score 41/51, not the 43/51 reported for the pilot; paired against them, recipe (a) is 4 ahead / 12 behind (`p = 0.08`). Recipe (a) hit the 20-call limit 9 times, full-CoT 11 times. Evaluation: [`…-think-cfx-a-…-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-hf-hub-qa-judged-glm-53-pi-160-eval). <!-- pragma: allowlist secret -->

**Base Inkling-2-Mini** (`run-inkling-judged.toml`: the settings of `run-think-fullcot-judged.toml`, with the
`inkling-2-mini-8k` profile from [`../inkling-2-mini`](../inkling-2-mini/students/inkling-2-mini-8k.toml)) passes
**49/51** without any training. Paired on the same 51 questions (first record per row, exact McNemar;
`analyze_inkling_judged.py`):

| Inkling-2-Mini vs. | Other | Only Inkling / only other | p |
| --- | ---: | ---: | ---: |
| Qwen3.5-4B base, thinking | 31/51 | 19 / 1 | 4e-05 |
| Recipe (a) | 33/51 | 16 / 0 | 3.1e-05 |
| Recipe (a), curated | 26/51 | 23 / 0 | 2.4e-07 |
| Recipe (a), mixed | 29/51 | 20 / 0 | 1.9e-06 |
| Full-CoT SFT | 26/51 | 24 / 1 | 1.5e-06 |
| GLM-5.3 teacher (published pilot records) | 41/51 | 9 / 1 | 0.021 |
| GLM-5.3 teacher, same-day re-run (`run-teacher-judged.toml`) | 43/51 | 7 / 1 | 0.07 |

- **No timeouts or truncations, and one call limit.** Inkling uses a median of 5 tool calls (the teacher's number). It
  reaches the 20-call limit once, and that answer still passes; the Qwen students fail on the limit 5–11 times each. It
  reads the skill in 50/51 episodes and never leaks reasoning.
- **Two failures, both on hard questions.**
  - "Which object detection datasets are popular on the Hub?": the judge scored correctness 3/10.
  - "What collections has NVIDIA published on Hugging Face?": the answer cleared the quality bar (7/10), but 2 of its 15
    Hub IDs were never seen in a tool result (`grounded` = 0.87).
  - All 5 Qwen students and the teacher fail the first question. Three students fail the second; the teacher passes it.
- **Inkling doesn't fail the questions that are hard for the Qwen students.** By how many of the 5 students fail a
  question, Inkling passes 10/10 at zero failures, 9/9 at one, 11/11 at two, 8/9 at three, 8/8 at four and 3/4 at five.
  It also passes 9 of the teacher's 10 failures. The students' misses are mostly judge correctness (7–15 per student),
  call limits (5–11) and the grounded gate, which Inkling avoids.
- **Hub drift vs. teacher variance.** The references and the judge see the live Hub, and the baselines ran days to
  weeks earlier. To separate the two effects, `run-teacher-judged.toml` re-ran GLM-5.3 on the same day as Inkling, with
  the pilot's settings ($2.70 of teacher spend).
  - The re-run scores **43/51**, against 41/51 for the pilot records (8 / 6 discordant, p = 0.79). The total is stable,
    but 14 of the 51 rows flip between the two runs.
  - Most flips come from the strict `grounded` gate, which fails an answer if any Hub ID was never seen in a tool
    result. The pilot failed it on 6 rows; the re-run passes 5 of those and fails it on 4 others.
  - Only one reference score changed, on "today's trending papers": the re-run listed today's daily papers instead of
    `--sort trending`. That is the teacher answering a different reading of the question, not a Hub change.
  - The re-run passes 8 of Inkling's 9 wins over the pilot records. Those wins came from teacher run-to-run variance,
    not from Hub changes that favoured Inkling.
  - Against the same-day teacher, Inkling is 7 ahead and 1 behind (49 vs. 43, p = 0.07): ahead, but not significantly
    at 51 questions. Its gap over every Qwen student stays significant.

Evaluations: [`inkling-2-mini-8k-…-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/inkling-2-mini-8k-hf-hub-qa-judged-glm-53-pi-160-eval) and the teacher re-run [`hf-hub-qa-judged-rerun-glm-53-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/hf-hub-qa-judged-rerun-glm-53-pi-160-eval). <!-- pragma: allowlist secret -->

**LFM3-1.7B** (`run-lfm3-judged.toml` for the base with thinking on; `run-lfm3-think-judged.toml` for the recipe-(a) CLI
adapter of [`run-lfm3-think.toml`](run-lfm3-think.toml)) uses the same settings: 600 s, 20 tool calls and the Gemini
judge. The question is whether LFM3's factual score (85–88% base, 97.1% after recipe (a); see the
[MCP README](../hf-hub-qa-mcp/README.md)) reflects its general Hub ability. Paired on the 51 questions:

| vs. | LFM3 base (20/51): only LFM3 / only other, p | LFM3 recipe (a) (12/51): only (a) / only other, p |
| --- | --- | --- |
| LFM3-1.7B base | - | 3 / 11, p = 0.057 |
| Qwen3.5-4B base, thinking (31) | 7 / 18, p = 0.043 | 3 / 22, p = 0.00016 |
| Qwen3.5-4B recipe (a) (33) | 3 / 16, p = 0.0044 | 1 / 22, p = 5.7e-06 |
| Inkling-2-Mini 8k (49) | 0 / 29, p = 3.7e-09 | 0 / 37, p = 1.5e-11 |
| GLM-5.3 teacher, same-day re-run (43) | 3 / 26, p = 1.5e-05 | 2 / 33, p = 3.7e-08 |

- **The factual score overstates LFM3's general Hub ability.** On the factual CLI questions the base ties the thinking
  Qwen base (132 vs. 130 of 150, p = 0.86). On open-ended questions it is significantly below it (20 vs. 31,
  p = 0.043) and far below Inkling and the teacher. After recipe (a) the gap widens: +36 factual rows, but 12/51 here,
  8 fewer than the base (not significant at 51 questions, p = 0.057). Qwen recipe (a) gained on both kinds of question.
- **Its failures are answer quality, not budget:**
  - Base: 12 answers miss on the judge's correctness, 9 fail the grounded gate and 5 miss the references. There is
    only 1 call-limit failure and 1 output-limit failure.
  - Recipe (a): 17 correctness misses, 14 grounded and 7 reference misses, 1 call limit.
  - The adapter does not get terser. It writes a median of 232 words (base 274), makes 4 calls and reads the skill
    more often (42 vs. 21 episodes). But it answers the wrong reading of the question more often: it sorts "trending"
    by downloads, takes "decision models" for a Hub tag, and lists IDs it never saw. Factoid-lookup SFT seems to push
    it toward listing and enumerating.
- **It fails easy questions too.** By how many of the 5 Qwen students fail a question, the base passes 7/10 at zero
  failures, 6/9 at one and 3/11 at two; the adapter passes 5/10, 4/9 and 1/11. Discovery questions are 0/8 for both.
- **For training LFM3 beyond factoid lookups,** the mixed factual + open-ended traces of `run-think-mixed.toml` (above)
  are the obvious next run. They kept Qwen's factual accuracy, though they did not lift its judged score (29/51).

Evaluations: [`lfm3-17b-…-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/lfm3-17b-hf-hub-qa-judged-glm-53-pi-160-eval) and [`lfm3-17b-think-sft-…-judged-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/lfm3-17b-think-sft-hf-hub-qa-judged-glm-53-pi-160-eval). <!-- pragma: allowlist secret -->

### Inkling-2-Mini as open-ended teacher (`run-inkling-open-ended-traces.toml`, `run-think-mixed-inkling.toml`, `run-lfm3-think-mixed-inkling.toml`)

Untrained Inkling-2-Mini (8k profile) passes **49/51** on `judged.py` and avoids the call-limit, correctness, and unseen-ID misses that trip up Qwen3.5-4B and LFM3-1.7B. Because recipe (a) leaves the think block empty and strips prose around tool calls, a cross-family teacher's actions and final answers can drop straight into the SFT mix. To test whether Inkling-2-Mini's open-ended traces make better training data than GLM-5.3's (#30), we added self-served vLLM teacher support to `agent_distill.stages.traces` (`examples/inkling-2-mini/teachers/inkling-2-mini-8k.toml`), generated open-ended traces on the 240 disjoint training questions of `open_ended.py` (`timeout=600`, `max_tool_calls=20`, Gemini 4 Hydrogen judge, `pi@1.6.0`), curated to `<= 12` tool calls, and trained both **Qwen3.5-4B** (`run-think-mixed-inkling.toml`) and **LFM3-1.7B** (`run-lfm3-think-mixed-inkling.toml`) with recipe (a) on the exact same 597 factual GLM-5.3 traces plus Inkling's curated open-ended traces.

#### 1. Trace generation & curation (Inkling-2-Mini vs. GLM-5.3)

| Trace teacher (`open_ended.py`, 240 rows) | Accepted | Attempt-1 pass | Total episodes | Curated (`<= 12` calls) | Curated calls mean (med) | Curated answer words mean (med) | Median novel-token ratio ¹ | Curated `read_skill` | Curated `hf_errors` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Inkling-2-Mini (8k, self-served)** | **231/240 (96.2%)** | **215/240 (89.6%)** | **265** | **203/231 (87.9%)** | **5.64 (5)** | **271.2 (237)** | **0.519** | **196/203 (96.6%)** | **0.06** |
| GLM-5.3 (#30, API) | 238/240 (99.2%) | 213/240 (88.8%) | 267 | 205/238 (86.1%) | 5.12 (4) | 268.2 (260) | 0.556 | 198/205 (96.6%) | 0.03 |
| GLM-5.3 grounded rewrite (F2, #33) | — | — | — | 194/205 (94.6%) | 5.00 (4) | 216.8 (191.5) | 0.356 | 188/194 (96.9%) | 0.03 |

¹ Fraction of `>= 4`-character alphanumeric tokens in the final answer that do not appear anywhere in the episode's tool outputs (proxy for parametric elaboration beyond tool results).

- **Acceptance & failure modes:** Inkling accepted **231/240 (96.2%)** with a slightly higher attempt-1 pass rate than GLM-5.3 (`89.6%` vs `88.8%`), 0 reasoning leaks, and 0 cut-short episodes; 9 questions failed both attempts (vs. 2 for GLM-5.3). Across Inkling's 34 failed episodes (any reason; episodes can trigger more than one), **23** failed the strict `grounded` gate, **6** missed `answer_quality` on `correctness`, **6** hit the 20-call limit, and **1** missed `clarity` — matching GLM-5.3's 29 failed episodes (`grounded` 22, `correctness` 4, `call limit` 3, `read_only` 1).
- **Training mix:** `<= 12` tool calls keeps **203** Inkling open-ended traces, giving an **800-trace** mixed pool (597 factual GLM-5.3 + 203 Inkling open-ended, 74.6% / 25.4%) vs. #30's 802 traces (597 + 205). Both students trained for 377 updates (8 passes, `lr=3e-5`, LoRA `r=16`, KL replay): Qwen3.5-4B held-out drift **`3.17e-3` nats/token** (vs. #30's `3.18e-3`); LFM3-1.7B held-out drift **`3.03e-3` nats/token** (run on `l40sx1` for SFT, `l4x1` for eval).

#### 2. Benchmark results (first record per question)

| Model | Open-ended (51) | Factual `test[:150]` | Factual full `test` (377) | Factual `fact_correct` | Open-ended calls mean (med) | Open-ended `read_skill` | Factual calls mean (med) | Factual `hf_errors` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling-2-Mini base (8k) | **49/51 (96.1%)** | — | 363/377 (96.3%) | 363/376 (96.5%) | 6.73 (5) | 50/51 (98.0%) | 5.81 (5) | 0.24 |
| GLM-5.3 teacher (same-day rerun / test) | 43/51 (84.3%) | 148/150 (98.7%) | 375/377 (99.5%) | 377/377 (100.0%) | 5.86 (5) | 49/51 (96.1%) | 4.27 (4) | 0.10 |
| Qwen3.5-4B base, thinking | 31/51 (60.8%) | 130/150 (86.7%) | — | — | 6.86 (4) | 0/51 (0.0%) | 6.09 ¹ | 1.53 ¹ |
| Qwen3.5-4B recipe (a) (600 factual) | 33/51 (64.7%) | 145/150 (96.7%) | — | — | 10.39 (8) | 50/51 (98.0%) | 4.45 ¹ | 0.23 ¹ |
| Qwen3.5-4B mixed GLM-5.3 (#30) | 29/51 (56.9%) | 145/150 (96.7%) | 365/377 (96.8%) | 370/376 (98.4%) | 8.94 (6) | 51/51 (100.0%) | 4.64 (4) | 0.34 |
| Qwen3.5-4B mixed grounded GLM-5.3 (F2, #33) | 36/51 (70.6%) | — | 366/377 (97.1%) | 372/376 (98.9%) | 9.82 (7) | 51/51 (100.0%) | 4.49 (4) | 0.33 |
| **Qwen3.5-4B mixed Inkling-2-Mini** | **28/51 (54.9%)** | **144/150 (96.0%)** | **364/377 (96.6%)** | **367/376 (97.6%)** | **9.84 (8)** | **51/51 (100.0%)** | **5.26 (5)** | **0.58** |
| LFM3-1.7B base, thinking | 20/51 (39.2%) | 132/150 (88.0%) | 330/377 (87.5%) | 331/376 (88.0%) | 6.12 (4) | 21/51 (41.2%) | 6.14 (5) | 2.19 |
| LFM3-1.7B recipe (a) (600 factual, #36) | 12/51 (23.5%) | — | 366/377 (97.1%) | 367/376 (97.6%) | 6.12 (4) | 42/51 (82.4%) | 4.06 (3) | 0.38 |
| **LFM3-1.7B mixed Inkling-2-Mini** | **20/51 (39.2%)** | **138/150 (92.0%)** | **352/377 (93.4%)** | **359/377 (95.2%)** | **5.98 (3)** | **48/51 (94.1%)** | **4.25 (3)** | **0.23** |

¹ On `test[:150]`.

#### 3. Exact paired McNemar tests (student only / other only, two-sided `p`)

**Qwen3.5-4B mixed Inkling-2-Mini** (`28/51` open-ended, `364/377` factual, `144/150` on `test[:150]`):

| Compared against | Open-ended (51): only student / only other, `p` | Factual: only student / only other, `p` (split) |
| --- | --- | --- |
| Qwen3.5-4B base, thinking | 9 / 12, `p = 0.66` (28 vs. 31) | **18 / 4, `p = 0.0043`** (144 vs. 130, `test[:150]`) |
| Qwen3.5-4B recipe (a) | 7 / 12, `p = 0.36` (28 vs. 33) | 3 / 4, `p = 1.0` (144 vs. 145, `test[:150]`) |
| Qwen3.5-4B mixed GLM-5.3 (#30) | 8 / 9, `p = 1.0` (28 vs. 29) | 9 / 10, `p = 1.0` (364 vs. 365, full 377) |
| Qwen3.5-4B mixed grounded (F2, #33) | 3 / 11, `p = 0.057` (28 vs. 36) | 8 / 10, `p = 0.82` (364 vs. 366, full 377) |
| Inkling-2-Mini base (8k) | **2 / 23, `p = 1.9e-5`** (28 vs. 49) | 11 / 10, `p = 1.0` (364 vs. 363, full 377) |
| GLM-5.3 teacher (same-day rerun / test) | **5 / 20, `p = 0.0041`** (28 vs. 43) | **2 / 13, `p = 0.0074`** (364 vs. 375, full 377) |

**LFM3-1.7B mixed Inkling-2-Mini** (`20/51` open-ended, `352/377` factual):

| Compared against | Open-ended (51): only student / only other, `p` | Factual (full 377): only student / only other, `p` |
| --- | --- | --- |
| LFM3-1.7B base, thinking | 8 / 8, `p = 1.0` (20 vs. 20) | **42 / 20, `p = 0.0072`** (352 vs. 330) |
| LFM3-1.7B recipe (a) (#36) | **10 / 2, `p = 0.039`** (20 vs. 12) | **6 / 20, `p = 0.0094`** (352 vs. 366) |
| Inkling-2-Mini base (8k) | **0 / 29, `p = 3.7e-9`** (20 vs. 49) | 12 / 23, `p = 0.090` (352 vs. 363) |
| GLM-5.3 teacher (same-day rerun / test) | **2 / 25, `p = 5.7e-6`** (20 vs. 43) | **1 / 24, `p = 1.6e-6`** (352 vs. 375) |

#### 4. Open-ended (51) failure breakdown (any reason; episodes can fail multiple bars)

| Model | Failed | Judge correctness | Grounded gate (`unseen/ids`) | Reference miss (`pass/n`) | Call limit (20) | Timeout (600 s) | Output limit | Calls mean (med) | Read skill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-4B mixed Inkling** | **23** | **14** | **3** (`4/484`) | **0** (`18/18`) | **8** | **0** | **0** | **9.84 (8)** | **51/51 (100%)** |
| Qwen3.5-4B mixed GLM-5.3 (#30) | 22 | 12 | 6 (`8/571`) | 0 (`18/18`) | 6 | 0 | 0 | 8.94 (6) | 51/51 (100%) |
| Qwen3.5-4B mixed grounded (F2) | 15 | 7 | 2 (`2/528`) | 1 (`18/19`) | 8 | 0 | 0 | 9.82 (7) | 51/51 (100%) |
| Qwen3.5-4B recipe (a) | 18 | 8 | 1 (`1/433`) | 2 (`16/18`) | 8 | 0 | 0 | 10.39 (8) | 50/51 (98%) |
| Qwen3.5-4B base, thinking | 20 | 12 ¹ | 1 (`1/374`) | 4 (`13/17`) | 5 | 0 | 0 | 6.86 (4) | 0/51 (0%) |
| **LFM3-1.7B mixed Inkling** | **31** | **23** | **12** (`33/426`) | **2** (`16/18`) | **2** | **0** | **5** | **5.98 (3)** | **48/51 (94%)** |
| LFM3-1.7B recipe (a) (#36) | 39 | 35 ² | 14 (`22/442`) | 7 (`11/18`) | 1 | 0 | 0 | 6.12 (4) | 42/51 (82%) |
| LFM3-1.7B base, thinking | 31 | 21 ³ | 9 (`19/414`) | 6 (`13/19`) | 1 | 0 | 1 | 6.12 (4) | 21/51 (41%) |
| Inkling-2-Mini base (8k) | 2 | 1 | 1 (`2/576`) | 0 (`19/19`) | 0 | 0 | 0 | 6.73 (5) | 50/51 (98%) |
| GLM-5.3 teacher rerun | 8 | 3 | 5 (`5/653`) | 1 (`18/19`) | 0 | 0 | 0 | 5.86 (5) | 49/51 (96%) |

¹ Plus 1 `relevance` quality miss. ² Plus 1 `relevance` quality miss. ³ Plus 2 `completeness` and 2 `relevance` quality misses. All runs had 0 reasoning leaks.

#### 5. Interpretation

- **The hypothesis is rejected for Qwen3.5-4B — swapping GLM-5.3 for Inkling-2-Mini did not close the open-ended gap.** On the direct apples-to-apples comparison (same 597 factual traces, same recipe (a), same replay pool, ~203 vs. 205 open-ended traces), Qwen3.5-4B mixed-Inkling scores **28/51 (54.9%)** vs. GLM-mixed's **29/51 (56.9%)** (`8/9`, `p = 1.0`), and still trails Inkling base (`49/51`, `p = 1.9e-5`) and the GLM-5.3 rerun (`43/51`, `p = 0.0041`) significantly. Its factual accuracy held completely: **364/377 (96.6%)** vs. GLM-mixed's `365/377` (`9/10`, `p = 1.0`), tying Inkling base (`363/377`, `p = 1.0`) and beating Qwen thinking base on `test[:150]` (`144` vs. `130`, `p = 0.0043`).
- **Why Inkling's traces behaved like GLM-5.3's despite Inkling scoring 49/51 itself:** inspecting the curated trace pools reveals that Inkling-2-Mini's 203 open-ended traces have virtually the same surface elaboration as GLM-5.3's 205 traces — **271 words mean / 237 median** vs. **268 / 260**, and a median novel-token ratio (answer tokens absent from tool outputs) of **0.519** vs. **0.556**. Contrast F2's strictly tool-grounded rewrite (#33), which cut answer length to **217 / 191.5** words and novel-token ratio to **0.356**, lifting Qwen3.5-4B to **36/51** (`3/11`, `p = 0.057` vs. mixed-Inkling). Untrained Inkling-2-Mini passes 49/51 because *its own* parametric background knowledge is accurate, not because its final answers stick strictly to tool outputs. When a 4B student imitates that style under recipe (a), it still suffers **14** judge-correctness misses (vs. 12 on GLM-mixed and 7 on F2) and **8** call-limit hits (mirroring Inkling's slightly higher mean tool calls, `5.64` vs. `5.12`), even though unseen-ID grounding tightened (`3` vs. `6` failures, `4/484` vs. `8/571` unseen IDs) and live `reference` recall stayed `18/18 (100%)`.
- **For LFM3-1.7B, the mixed pool significantly reversed the open-ended collapse of factoid-only SFT, but introduced a significant factual trade-off:**
  - **Open-ended:** **20/51 (39.2%)** beats factoid-only LFM3 recipe (a) (`12/51`) by **+8 questions (`10/2`, `p = 0.039`, statistically significant even at `n = 51`)**, fully restoring base LFM3's score (`20/51`, `8/8`, `p = 1.0`), lifting `read_skill` to `94.1%` and `reference` recall to `16/18`, and cutting correctness misses from `35 → 23` and reference misses from `7 → 2`. However, 5 episodes hit the output token limit (vs. 0 on recipe (a) and 1 on base), and 12 still failed the grounded gate (`33/426` unseen IDs).
  - **Factual:** **352/377 (93.4%)** remains significantly above LFM3 base (`330/377`, `42/20`, `p = 0.0072`) with `hf_errors` cut from `2.19 → 0.23`, **but drops significantly below factoid-only LFM3 recipe (a)** (`366/377`, `6/20`, `p = 0.0094`) due to more call-limit hits (`1 → 8`) and grounded misses (`1 → 7`), notably on `gguf_count` (`36 → 32`) and `base_params` (`81 → 78`).
  - **Attribution:** because LFM3 has no GLM-mixed control, LFM3's +8 open-ended recovery is attributable to **mixing open-ended traces into the 1.7B training pool**, not to Inkling specifically as a teacher (given that Qwen's controlled Inkling vs. GLM-5.3 comparison was a dead heat, `p = 1.0`).
- **Statistical power at `n = 51`:** at 51 questions, only large gaps (`>= 8–10` net discordant pairs) reach `p < 0.05`. The significant findings here are: (1) both new students remain far behind Inkling base (`p <= 1.9e-5`) and the GLM-5.3 rerun (`p <= 0.0041`); (2) LFM3 mixed-Inkling significantly recovers open-ended performance over LFM3 recipe (a) (`10/2`, `p = 0.039`); and (3) on factual `test` (`n = 377`), LFM3 mixed-Inkling beats base (`p = 0.0072`) while trailing factoid-only recipe (a) (`p = 0.0094`). Differences among Qwen base (`31`), recipe (a) (`33`), mixed-GLM (`29`), and mixed-Inkling (`28`) are all within noise (`p >= 0.36`); even F2's +8 lead over mixed-Inkling (`36` vs. `28`, `3/11`, `p = 0.057`) is borderline at `n = 51`.

#### 6. Spend & published artifacts

Total spend: **$35.07 GPU** (exact job runtime × HF Jobs rates) + **~$2.70 Gemini 4 Hydrogen judge** (~356 judged episodes across smokes, traces, and evals) ≈ **$37.80 total** (within the $60 cap; **$0** GLM-5.3 spend):

- **Inkling open-ended traces (`rtx-pro-6000`, $2.75/h):** smoke 7.7 min ($0.35) + shard 0 61.5 min ($2.82) + shard 1 53.4 min ($2.45) = **$5.62 GPU** (+ ~$1.95 judge).
- **Qwen3.5-4B mixed-Inkling (`h200`, $5.00/h):** SFT smoke 7.4 min ($0.62) + full SFT 133.3 min ($11.10) + eval smoke 5.0 min ($0.41) + 377-factual eval 92.5 min ($7.71) + 51-judged eval 30.2 min ($2.52) = **$22.37 GPU** (+ ~$0.35 judge).
- **LFM3-1.7B mixed-Inkling (`l40sx1` $1.80/h SFT, `l4x1` $0.80/h eval):** SFT smoke 3.0 min ($0.09) + full SFT 198.0 min ($5.94) + eval smoke 5.6 min ($0.07) + 377-factual eval 44.4 min ($0.59) + 51-judged eval 28.9 min ($0.39) = **$7.08 GPU** (+ ~$0.38 judge).

Published artifacts (all public, scanned with `distill publish`, sessions verified in Data Studio):
- **Hub QA · Inkling-2-Mini:** open-ended traces [`cursor-inkling-2-mini-8k-hf-hub-qa-open-ended-pi-160-traces`](https://huggingface.co/datasets/agent-distillation-hf/cursor-inkling-2-mini-8k-hf-hub-qa-open-ended-pi-160-traces) <!-- pragma: allowlist secret -->
- **Hub QA · Qwen3.5:** adapter [`cursor-qwen35-4b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-lora`](https://huggingface.co/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-lora), factual eval [`cursor-qwen35-4b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-eval), judged eval [`cursor-qwen35-4b-think-cfx-a-mixed-inkling-hf-hub-qa-judged-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-inkling-hf-hub-qa-judged-pi-160-eval) <!-- pragma: allowlist secret -->
- **Hub QA · LFM3:** adapter [`cursor-lfm3-17b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-lora`](https://huggingface.co/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-lora), factual eval [`cursor-lfm3-17b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-inkling-hf-hub-qa-v2-pi-160-eval), judged eval [`cursor-lfm3-17b-think-cfx-a-mixed-inkling-hf-hub-qa-judged-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-inkling-hf-hub-qa-judged-pi-160-eval) <!-- pragma: allowlist secret -->

### LFM3-1.7B follow-up: Grounded Mixed SFT (Step 1) and Mixed-Task KL-Anchored GRPO (Step 2)

To test whether LFM3-1.7B could keep factoid-only recipe (a)'s factual accuracy (`366/377`) while pushing open-ended performance past base (`20/51`) without triggering the factual collapse seen in Qwen3.5-4B's open-ended-only GRPO (`361 → 335`), we ran two targeted follow-ups on `lfm3-1.7b` (`pi@1.6.0`):

1. **Step 1 — Strictly tool-grounded mixed SFT (`run-lfm3-think-mixed-grounded.toml`):** same recipe (a) + LFM3 KL replay (`agent-distillation-hf/lfm3-17b-replay-openr1-oasst`), replacing the 203 Inkling open-ended traces with F2's 194 strictly tool-grounded GLM-5.3 open-ended traces (`agent-distillation-hf/cursor-qwen35-4b-think-hf-hub-qa-open-ended-grounded-glm-53-pi-160-traces`, `<= 12` tool calls; 791 total traces, 373 updates on `l40sx1`, held-out KL `0.00269` nats/token).
2. **Step 2 — Mixed-task on-policy GRPO with KL anchor (`run-lfm3-think-mixed-grounded-grpo.toml`):** merged the Step 1 adapter standalone (`AutoModelForCausalLM` with pinned LFM3 remote code), then ran 35 steps (`4` prompts/step × `4` generations = `560` rollouts, `lr = 1e-5`, Schulman k3 KL penalty `--beta 0.04` via `model.disable_adapter()`) using the synchronous `simple` GRPO backend on `a10g-largex2` over `mixed.py` (1,162 factual + 240 open-ended training prompts weighted ~50/50 via `--tier-field task_tier --tier-weights 0:1,1:5`, delegating directly to `rubrics.py` on factual rows with zero judge calls and `judged_rubrics.py` on open-ended rows). Training held `importance_ratio_mean` in `0.9993–1.0006`, `clip_fraction` `0.20–0.37%`, and `kl_mean = 0.00067` across all 35 steps.

#### Results (first record per question everywhere, `pi@1.6.0`)

| Model | Factual `test` (`n = 377`) | Factual `hf_errors` / `tools` | Open-ended `seed` (`n = 51`) | Open-ended reward | Open-ended `grounded` (unseen/ids) | Open-ended trunc / call-lim | Open-ended wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LFM3-1.7B base (thinking) | `330/377` (87.5%) | 2.19 / 6.14 | `20/51` (39.2%) | 0.711 | 0.951 (`19` unseen) | 1 / 4 | 64.9 |
| LFM3-1.7B recipe (a) (factual SFT) | **`366/377` (97.1%)** | 0.38 / 4.06 | `12/51` (23.5%) | 0.616 | 0.918 (`22` unseen) | 0 / 2 | 48.2 |
| LFM3-1.7B mixed-Inkling SFT | `352/377` (93.4%) | 0.23 / 4.25 | `20/51` (39.2%) | 0.634 | 0.824 (`33` unseen) | 5 / 3 | 66.2 |
| **LFM3-1.7B Step 1: grounded mixed SFT** | **`364/377` (96.6%)** | **0.20 / 4.12** | `21/51` (41.2%) | 0.623 | 0.791 (`144/547`) | 6 / 3 | 86.5 |
| **LFM3-1.7B Step 2: + mixed KL-GRPO** | `356/377` (94.4%) | **0.19 / 4.09** | **`22/51` (43.1%)** | **0.683** | **0.915 (`43/528`)** | **3 / 1** | **60.2** |
| Qwen3.5-4B F2 grounded SFT (4B ref.) | `366/377` (97.1%) | 0.33 / 4.49 | `36/51` (70.6%) | — | — | — | — |

Key paired findings (exact McNemar tests):
- **Step 1 completely eliminates mixed-Inkling's factual regression and is the strongest all-rounder for LFM3-1.7B.** On factual `test` (`n = 377`), Step 1 reaches **364/377 (96.6%)**, significantly beating mixed-Inkling (`352/377`, `19/7`, `p = 0.029`) and base (`330/377`, `42/8`, `p = 1.2e-6`), while statistically tying factoid-only LFM3 recipe (a) (`366/377`, `8/10`, `p = 0.82`) and 4B Qwen3.5-4B F2 (`366/377`, `8/10`, `p = 0.82`). On open-ended `seed` (`n = 51`), Step 1 scores **21/51 (41.2%)**, significantly beating factoid-only recipe (a) (`12/51`, `10/1`, `p = 0.012`) with `0` reasoning leaks.
- **Step 2's mixed-task KL-anchored GRPO fixes on-policy grounding and runaway loops while bounding factual drift.** Open-ended reaches **22/51 (43.1%)** (`16/6`, `p = 0.052` vs. recipe (a); `9/8`, `p = 1.0` vs. Step 1), lifting mean open-ended reward (`0.623 → 0.683`), judge quality (`0.536 → 0.556`), and grounding (`0.791 → 0.915`, slashing unseen IDs from `144/547` to `43/528`), while halving output-limit truncations (`6 → 3`), cutting call-limit hits (`3 → 1`), and cutting mean wall-clock time by 30% (`86.5s → 60.2s`). Mixing factual + open-ended prompts with `beta = 0.04` kept factual drift to a non-significant `-8` vs. Step 1 (`356/377` vs. `364/377`, `5/13`, `p = 0.096`; vs. Qwen3.5-4B F3's `-26` collapse without factual prompts or KL).
- **Remaining 1.7B open-ended bottleneck is capacity, not grounding or loops:** after GRPO, `17/29` primary failures (`24/29` any) are pure `judge quality (weakest: correctness)` rather than format, grounding, or truncation errors.

Spend & published artifacts (**$21.65 GPU** exact runtime × HF Jobs rates + **~$3.50 Gemini judge** across ~385 judged rollouts; **$0** teacher spend):
- **Step 1 (`l40sx1` $1.80/h SFT, `l4x1` $0.80/h eval):** SFT smoke 2.9 min ($0.09) + full SFT 183.9 min ($5.52) + 377-factual eval 41.2 min ($0.55) + 51-judged eval 25.3 min ($0.34) = **$6.50 GPU**.
- **Step 2 (`a10g-largex2` $3.00/h GRPO, `l4x1` $0.80/h merges & eval):** SFT merge 1.8 min ($0.02) + 2-step GRPO smoke 12.0 min ($0.60) + 35-step GRPO 274.5 min ($13.72) + GRPO merge 2.0 min ($0.03) + 377-factual eval 39.0 min ($0.52) + 51-judged eval 20.0 min ($0.27) = **$15.15 GPU**.
- **Hub QA · LFM3** (all public, scanned with `distill publish`, sessions verified in Data Studio):
  - Step 1: adapter [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-hf-hub-qa-v2-pi-160-lora`](https://huggingface.co/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-hf-hub-qa-v2-pi-160-lora), factual eval [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-hf-hub-qa-v2-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-hf-hub-qa-v2-pi-160-eval), judged eval [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-hf-hub-qa-judged-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-hf-hub-qa-judged-pi-160-eval) <!-- pragma: allowlist secret -->
  - Step 2: SFT merged [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-pi-160-sft-merged`](https://huggingface.co/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-pi-160-sft-merged), GRPO adapter [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-pi-160-grpo-lora`](https://huggingface.co/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-pi-160-grpo-lora), GRPO merged [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-pi-160-grpo-merged`](https://huggingface.co/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-pi-160-grpo-merged), factual eval [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-facts-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-facts-pi-160-eval), judged eval [`cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-judged-pi-160-eval`](https://huggingface.co/datasets/agent-distillation-hf/cursor-lfm3-17b-think-cfx-a-mixed-grounded-grpo-judged-pi-160-eval) <!-- pragma: allowlist secret -->

### Larger Qwen3.5 models as on-policy teachers (`run-qwen35-*.toml`)

TRL's `DistillationTrainer` does multi-turn on-policy distillation (`environment_factory`), but its teacher must run
locally and share the student's tokenizer, which rules out GLM-5.3 and Inkling-2-Mini. Every Qwen3.5 checkpoint has
byte-identical tokenizer files and the same 248,320-token vocabulary as Qwen3.5-4B, so the candidates are the larger
Qwen3.5 models. A teacher is only useful if it clearly beats the best 4B student, F2 (`run-think-mixed-grounded.toml`),
especially on the open-ended questions: as a rule of thumb, `>= 40/51` there and no worse on the factual benchmarks.

Setup, all with `pi@1.6.0`, thinking on and each model card's thinking-mode sampling, eval settings as above (factual:
300 s, 15 tool calls; open-ended: 600 s, 20 tool calls, Gemini judge):

- **Qwen3.5-9B** (`run-qwen35-9b-think.toml`, `run-qwen35-9b-think-judged.toml`, `../hf-hub-qa-mcp/run-qwen35-9b-think.toml`):
  base model served with vLLM 0.34.0 on one A100 (profile `qwen3.5-9b-think`: the `qwen3.5-4b-think` settings at 9B).
- **Qwen3.5-397B-A17B** (DeepInfra) and **Qwen3.5-35B-A3B** (Parasail, the provider with tool calling) through HF
  Inference Providers as API teachers, like GLM-5.3 (`run-qwen35-397b-a17b*.toml`, `run-qwen35-35b-a3b*.toml`). Pi
  sends no sampling, so the teacher profiles' `request_params` (temperature, top-p, top-k, min-p, presence penalty) are
  added to each request by the stage's key proxy. Qwen3.5-122B-A10B is not hosted by any provider.
- **Qwen3.5-27B** (DeepInfra, its only provider; `run-qwen35-27b*.toml`), evaluated the same way afterwards with the
  35B-A3B's sampling (the card's general thinking mode). It is the largest dense Qwen3.5 that fits on one GPU next to
  the 4B student.
- **Same-day F2 re-runs.** The live Hub and the judge drift between days (the teacher re-run above flipped 14 of 51
  rows), and the HF MCP server is now 0.5.1. So F2 was re-evaluated next to the 9B on the open-ended questions and on
  MCP, where it had never been evaluated (`episodes/sft` of the 9B runs is the 4B F2 adapter).

First record per row, exact two-sided McNemar tests. The 4B thinking base and recipe (a) CLI references cover
`test[:150]`; the MCP recipe (a) adapter is the MCP-trained one, evaluated on server 0.4.39.

| Model | Factual CLI | Factual MCP | Open-ended | API $ (3 runs) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B base, thinking | 130/150 | 336/377 | 31/51 | - |
| Qwen3.5-4B recipe (a) | 145/150 | 370/377 (MCP-trained) | 33/51 | - |
| Qwen3.5-4B F2 (grounded mixed SFT) | 366/377 | 330/377 (same day, 0.5.1) | 36/51 (32/51 same day) | - |
| Inkling-2-Mini 8k | 363/377 | 363/377 | 49/51 | - |
| GLM-5.3 teacher | 375/377 | 363/377 | 43/51 (same-day re-run) | ~$28 |
| **Qwen3.5-9B** | 338/377 | 362/377 | 36/51 | - (A100: $4.0) |
| **Qwen3.5-35B-A3B** | 351/377 | 351/377 | 41/51 | $5.5 |
| **Qwen3.5-397B-A17B** | 352/377 | 358/377 | **47/51** | $11.3 |
| **Qwen3.5-27B** | **361/377** | 356/377 | **45/51** | $10.0 |

Paired against F2 (new model only / F2 only, p):

| vs. F2 | Factual CLI (F2 366) | Factual MCP (F2 330, same day) | Open-ended (F2 36 published / 32 same day) |
| --- | --- | --- | --- |
| Qwen3.5-9B | 338: 7 / 35, p = 1.5e-05 | 362: 39 / 7, p = 1.8e-06 | 36: 10 / 10, p = 1.0 / 11 / 7, p = 0.48 |
| Qwen3.5-35B-A3B | 351: 7 / 22, p = 0.0081 | 351: 37 / 16, p = 0.0055 | 41: 12 / 7, p = 0.36 / 14 / 5, p = 0.064 |
| Qwen3.5-397B-A17B | 352: 8 / 22, p = 0.016 | 358: 42 / 14, p = 2.3e-04 | 47: 14 / 3, p = 0.013 / 19 / 4, p = 0.0026 |
| Qwen3.5-27B | 361: 9 / 14, p = 0.40 | 356: 41 / 15, p = 6.9e-04 | 45: 12 / 3, p = 0.035 / 16 / 3, p = 0.0044 |

Against the other references:

| Model vs. | 4B base think | 4B recipe (a) | Inkling-2-Mini 8k | GLM-5.3 |
| --- | --- | --- | --- | --- |
| 9B, CLI | 132 vs 130 of 150, p = 0.85 | 132 vs 145 of 150, p = 0.0044 | 11 / 36, p = 3.5e-04 | 1 / 38, p = 1.5e-10 |
| 9B, MCP | 34 / 8, p = 6.9e-05 | 6 / 14, p = 0.12 | 9 / 10, p = 1.0 | 11 / 12, p = 1.0 |
| 9B, open-ended | 10 / 5, p = 0.30 | 7 / 4, p = 0.55 | 1 / 14, p = 9.8e-04 | 4 / 11, p = 0.12 (re-run) |
| 35B-A3B, CLI | 132 vs 130 of 150, p = 0.86 | 132 vs 145 of 150, p = 0.0044 | 12 / 24, p = 0.065 | 2 / 26, p = 3e-06 |
| 35B-A3B, MCP | 35 / 20, p = 0.058 | 4 / 23, p = 3.1e-04 | 10 / 22, p = 0.05 | 12 / 24, p = 0.065 |
| 35B-A3B, open-ended | 16 / 6, p = 0.052 | 14 / 6, p = 0.12 | 1 / 9, p = 0.021 | 5 / 7, p = 0.77 (re-run) |
| 397B-A17B, CLI | 139 vs 130 of 150, p = 0.078 | 139 vs 145 of 150, p = 0.18 | 12 / 23, p = 0.09 | 2 / 25, p = 5.6e-06 |
| 397B-A17B, MCP | 35 / 13, p = 0.0021 | 6 / 18, p = 0.023 | 9 / 14, p = 0.40 | 11 / 16, p = 0.44 |
| 397B-A17B, open-ended | 17 / 1, p = 1.4e-04 | 15 / 1, p = 5.2e-04 | 2 / 4, p = 0.69 | 7 / 3, p = 0.34 (re-run) |
| 27B, CLI | 144 vs 130 of 150, p = 0.0066 | 144 vs 145 of 150, p = 1.0 | 10 / 12, p = 0.83 | 2 / 16, p = 0.0013 |
| 27B, MCP | 35 / 15, p = 0.0066 | 4 / 18, p = 0.0043 | 10 / 17, p = 0.25 | 12 / 19, p = 0.28 |
| 27B, open-ended | 16 / 2, p = 0.0013 | 15 / 3, p = 0.0075 | 2 / 6, p = 0.29 | 7 / 5, p = 0.77 (re-run) |

Behaviour (first records; thinking = words of `reasoning_content` per episode, median and 90th percentile):

| Model | Calls / episode (CLI, MCP, open-ended, median) | Thinking words / episode, median (p90): CLI / MCP / open-ended | Skill read (CLI) | Reasoning leaks |
| --- | --- | --- | ---: | ---: |
| Qwen3.5-4B F2 | 4 / 3 / 7 | 220 (373) / 224 (2,277) / 347 (610) | 377/377 | 0 |
| GLM-5.3 | 4 / 2 / 5 | 184 (443) / 146 (4,921) / 330 (1,373) | - | 0 |
| Inkling-2-Mini 8k | 5 / 3 / 5 | 260 (1,051) / 194 (2,213) / 395 (1,352) | - | 0 |
| Qwen3.5-9B | 4 / 3 / 3 | 166 (435) / 176 (1,067) / 188 (502) | 0/377 | 0 |
| Qwen3.5-35B-A3B | 5 / 2 / 4 | 191 (420) / 174 (1,143) / 234 (519) | 19/377 | 0 |
| Qwen3.5-397B-A17B | 4 / 3 / 2 | 164 (415) / 165 (2,006) / 210 (348) | 4/377 | 0 |
| Qwen3.5-27B | 3 / 4 / 3 | 169 (344) / 218 (1,121) / 175 (445) | 23/377 | 0 |

- **No overthinking.** The Qwen3.5 models think less than GLM-5.3, Inkling and F2 on every benchmark (medians of
  160-235 words per episode, short tails), never hit the output-token limit on CLI or open-ended, and never leak
  reasoning into the answer.
- **The factual gap is skill use, not knowledge.** The Qwen3.5 models almost never read the `hf-cli` skill (0-19 of
  377 episodes; F2 reads it every time) and explore by hand instead: their CLI failures are mostly 15-call limits on
  `base_params` (9B 55/81, 35B 68/81, 397B 65/81; F2 76/81, GLM-5.3 80/81), e.g. walking GGUF repos to their base
  model. The 27B is the exception (78/81), with 8 call limits in all. They also `hf download` whole repos (GGUF included) to count files, which overflowed the 50 GB disk of the
  `cpu-upgrade` teacher jobs: the teacher profiles run on `cpu-xl`.
- **Open-ended: the 397B is in the teacher's league.** 47/51 is above every Qwen student (p <= 0.013 against F2) and
  level with GLM-5.3 and Inkling. Its four misses are one each of reference, call limit, grounded gate and judge
  correctness, with a median of 2 tool calls. The 35B-A3B (41/51) clears the bar but not significantly over F2
  (p = 0.36; 0.064 against the same-day F2); its misses are mostly the strict grounded gate (5). The 9B ties F2.
- **MCP.** F2, trained on CLI traces, transfers poorly to MCP (330/377, 58% of its MCP calls fail on server 0.5.1);
  the MCP-trained recipe (a) adapter (370, server 0.4.39) is the 4B reference there. On MCP the 397B (358), 9B (362)
  and 35B (351) are level with GLM-5.3 and Inkling (363) and below that adapter (397B: 6 / 18, p = 0.023).
- **Provider effects.** Parasail rate-limited the 35B-A3B (429s) in 8 CLI and 3 MCP first records; Pi retried and
  all but one CLI episode still finished (that one counts as a failure). DeepInfra returned none.

**Verdict.** Qwen3.5-27B is the only candidate that meets the rule of thumb, and it fits on one GPU next to the 4B
student: 45/51 on open-ended, clearly above F2 (12 / 3, p = 0.035; 16 / 3, p = 0.0044 against the same-day F2), and
level with F2 on factual CLI (361 vs 366, p = 0.40; 144 vs 145 against recipe (a) on `test[:150]`). Qwen3.5-397B-A17B
is as strong on open-ended (47/51; 27B vs 397B 2 / 4, p = 0.69) but worse than F2 on factual CLI (p = 0.016) and needs
at least 4x H200. Qwen3.5-35B-A3B is borderline (41/51, not significant over F2; worse on factual CLI), and Qwen3.5-9B
is not a plausible teacher (36/51, worse on factual CLI). Like the other Qwen3.5 models, the 27B rarely reads the
`hf-cli` skill (23/377), which on-policy distillation would have to live with or prompt for.

Larger Qwen3.5 checkpoints with the 4B's tokenizer, for local on-policy distillation next to a 4B student (BF16 4B
weights 9.3 GB plus LoRA training state); GPU prices are HF Jobs', and a run of a few hours is assumed:

| Checkpoint | Parameters (active) | Weights BF16 / FP8 | One GPU next to the 4B? | Rough GPU cost (3-5 h) | Inference Providers |
| --- | --- | ---: | --- | --- | --- |
| Qwen3.5-9B | 9.7B dense | 19.3 GB / - | yes: one A100 80 GB or H200 | $8-25 | - |
| Qwen3.5-27B | 27.8B dense | 55.6 / 30.9 GB | yes: H200 (BF16), A100 80 GB (FP8) | $8-25 | DeepInfra |
| Qwen3.5-35B-A3B | 36.0B MoE (3B) | 71.9 / 37.5 GB | yes: H200 (BF16 or FP8), A100 80 GB (FP8) | $8-25 | Parasail, Venice |
| Qwen3.5-122B-A10B | 125.1B MoE (10B) | 250.2 / 127.2 GB | no: FP8 alone fills most of an H200; 2x H200 | $30-50 | not hosted |
| Qwen3.5-397B-A17B | 403.4B MoE (17B) | 806.8 / ~403 GB | no: 4x H200 for FP8 weights alone | $60-200 | DeepInfra, Parasail, Venice |

Spend: A100 $8.08 (9B and same-day F2 evaluations and smokes); CPU about $3.4; Inference Providers $27.0 recorded
(397B $11.3, 27B $10.0, 35B $5.5, smokes $0.3; about 70 episodes of the evicted 397B CLI job were never recorded,
roughly $0.6 more); Gemini judge under $1 per open-ended run. Evaluations (all public, in [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08)):
[9B CLI](https://huggingface.co/datasets/agent-distillation-hf/qwen35-9b-think-hf-hub-qa-v2-glm-53-pi-160-eval),
[9B + F2 MCP](https://huggingface.co/datasets/agent-distillation-hf/qwen35-9b-think-hf-hub-qa-mcp-v2-glm-53-pi-160-eval),
[9B + F2 open-ended](https://huggingface.co/datasets/agent-distillation-hf/qwen35-9b-think-hf-hub-qa-judged-glm-53-pi-160-eval),
[397B CLI](https://huggingface.co/datasets/agent-distillation-hf/qwen35-397b-a17b-hf-hub-qa-v2-pi-160-eval),
[397B MCP](https://huggingface.co/datasets/agent-distillation-hf/qwen35-397b-a17b-hf-hub-qa-mcp-v2-pi-160-eval),
[397B open-ended](https://huggingface.co/datasets/agent-distillation-hf/qwen35-397b-a17b-hf-hub-qa-judged-pi-160-eval),
[35B CLI](https://huggingface.co/datasets/agent-distillation-hf/qwen35-35b-a3b-hf-hub-qa-v2-pi-160-eval),
[35B MCP](https://huggingface.co/datasets/agent-distillation-hf/qwen35-35b-a3b-hf-hub-qa-mcp-v2-pi-160-eval),
[35B open-ended](https://huggingface.co/datasets/agent-distillation-hf/qwen35-35b-a3b-hf-hub-qa-judged-pi-160-eval),
[27B CLI](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-v2-pi-160-eval),
[27B MCP](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-mcp-v2-pi-160-eval),
[27B open-ended](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-judged-pi-160-eval). <!-- pragma: allowlist secret -->

### Qwen3.5-397B-A17B as open-ended SFT teacher, F2 recipe (`run-qwen35-397b-open-ended-traces.toml`, `run-think-mixed-grounded-397b*.toml`)

F2 (#33) with one change: the open-ended traces come from Qwen3.5-397B-A17B (Inference Providers, DeepInfra, thinking
on, recommended sampling) instead of GLM-5.3. Everything else is F2's: the 240 disjoint training questions of
`open_ended.py` (`timeout=600`, 20 calls, Gemini 4 Hydrogen judge, `pi@1.6.0`), curation to `<= 12` calls, the
GLM-5.3 grounded rewrite (`rewrite_grounded_traces.py`, re-scored, correctness `>= 0.77`), the same 597 factual GLM-5.3
traces, and recipe (a) with KL replay (8 passes, `lr=3e-5`, LoRA `r=16`).

| Open-ended traces (240 questions) | Accepted | Attempt-1 pass | Curated (`<= 12` calls) | Calls mean (med) | Answer words (med) | `read_skill` | `hf_errors` | Grounded rewrite kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM-5.3 (F2) | 238/240 | 213/240 | 205 | 5.12 (4) | 260 | 198/205 | 0.03 | 194/205 |
| Inkling-2-Mini | 231/240 | 215/240 | 203 | 5.64 (5) | 237 | 196/203 | 0.06 | - |
| **Qwen3.5-397B-A17B** | **232/240** | **228/240** | **216** | **4.30 (3)** | **226** | **3/216** | **0.81** | **202/216** |

The 397B's 20 failed episodes: grounded gate 7, judge quality 5, call limit 4, reference miss 2, other 2. No episode
downloaded a whole repository (the 3 `hf download` calls fetched one README or config file with `--include`). The mix
is 799 traces (597 + 202); SFT ran 376 updates in 128 min on one H200, held-out drift `2.51e-3` nats/token (F2:
`3.18e-3`).

Results, first record per question (`pi@1.6.0`, vLLM 0.34.0; F2 was re-run next to the new student on 2026-12-02):

| Model | Open-ended (51) | Factual CLI (377) | Open-ended calls mean (med) | Open-ended `read_skill` | Open-ended call-limit fails | CLI calls mean | CLI `read_skill` | Think words / turn (OE, CLI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B mixed grounded, 397B open-ended traces** | **38/51** | **366/377** | **5.39 (3)** | **2/51** | **2** | **3.25** | **52/377** | **33, 46** |
| F2, same day (2026-12-02) | 30/51 | - | 9.65 (6) | 51/51 | 11 | - | - | 40, - |
| F2, same day as the 9B (2026-12-01) | 32/51 | - | 8.47 (5) | 51/51 | 6 | - | - | 38, - |
| F2, published (#33) | 36/51 | 366/377 | 9.82 (7) | 51/51 | 8 | 4.49 | 377/377 | 41, 52 |
| Qwen3.5-4B base, thinking | 31/51 | 130/150 ¹ | 6.86 (4) | 0/51 | 5 | 6.09 ¹ | 0/150 ¹ | 27, 31 |
| Qwen3.5-4B recipe (a) | 33/51 | 145/150 ¹ | 10.39 (8) | 50/51 | 8 | 4.45 ¹ | 138/150 ¹ | 42, 48 |
| GLM-5.3 (same-day re-run / test) | 43/51 | 375/377 | 5.86 (5) | 49/51 | 0 | 4.27 | 345/377 | 64, 43 |
| Qwen3.5-397B-A17B (2026-12-01) | 47/51 | 352/377 | 3.90 (2) | 0/51 | 1 | 5.14 | 4/377 | 36, 32 |

¹ On `test[:150]`; paired tests below use those 150 rows.

Exact McNemar tests, new student only / other only, two-sided `p`:

| Against | Open-ended (51) | Factual CLI |
| --- | --- | --- |
| F2, same day (primary) | 14 / 6, p = 0.12 | - |
| F2, published | 10 / 8, p = 0.81 | 8 / 8, p = 1.0 |
| Qwen3.5-4B base, thinking | 13 / 6, p = 0.17 | 17 / 4, p = 0.0072 (150) |
| Qwen3.5-4B recipe (a) | 11 / 6, p = 0.33 | 3 / 5, p = 0.73 (150) |
| GLM-5.3 (re-run; pilot) | 5 / 10, p = 0.30; 4 / 7, p = 0.55 | 1 / 10, p = 0.012 |
| Qwen3.5-397B-A17B | 2 / 11, p = 0.022 | 20 / 6, p = 0.0094 |

Open-ended failures (any reason), new student vs same-day F2: call limit 2 vs 11, judge correctness 5 vs 6, grounded
gate 3 vs 3, and one each of reference miss, relevance, timeout and no final answer (F2: output limit, timeout, no
final answer). By category the gain is in discovery (4/8 vs 0/8, where F2 ran out of calls) and spaces (4/5 vs 2/5).

**Reading.**
- **Best open-ended result so far:** 38/51 is the best open-ended score of any Qwen3.5-4B student, at no cost on
  factual CLI (366/377, identical to F2).
- **Not significant:** the gain over F2 is not significant at 51 questions. F2 alone scored 30, 32 and 36 on three
  days, a spread as large as the gain.
- **Behaviour the student copied from the 397B:**
  - It answers in fewer calls: 5.4 against 9.7 on open-ended and 3.3 against 4.5 on CLI.
  - It mostly skips the skill file: 2/51 open-ended, 52/377 CLI.
  - Fewer calls are why it rarely hits the 20-call limit.
- **Skipping the skill did not cost factual accuracy:** the factual traces are unchanged GLM-5.3 traces that read it,
  yet the student now skips it on CLI too, and the 397B's own factual weakness (352/377, mostly `base_params`) did not
  transfer.
- **Still behind its teacher:** it remains 9 questions below the 397B on open-ended (p = 0.022).

Spend: about $12.5 for the 240-question traces (397B through Inference Providers, Gemini judge, CPU) and the
grounded rewrite (GLM-5.3); SFT on one H200 $10.7; evaluations on one H200 $12.3 (147 min: CLI 79, open-ended
33 + 35); Gemini judge under $1. About $36 in total, about $1 over the $35 cap, because the evaluations took longer
than projected.
Artifacts (public, in [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08)):
[397B open-ended traces](https://huggingface.co/datasets/agent-distillation-hf/qwen35-397b-a17b-hf-hub-qa-open-ended-pi-160-traces),
[grounded rewrite](https://huggingface.co/datasets/agent-distillation-hf/qwen35-397b-a17b-hf-hub-qa-open-ended-grounded-pi-160-traces),
[LoRA adapter](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-397b-hf-hub-qa-v2-pi-160-lora),
[CLI eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-397b-hf-hub-qa-v2-pi-160-eval),
[open-ended eval, with the same-day F2](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-397b-hf-hub-qa-judged-pi-160-eval). <!-- pragma: allowlist secret -->

### Reliable open-ended evaluation: judge noise, a held-out test split and repeated episodes (`run-repeated-judged.toml`)

The 51 open-ended questions could not separate the candidate students: F2 alone scored 36, 32 and 30 on three days.
This section measures where that noise comes from, adds 153 held-out questions and compares three students with two
episodes per question on the same day.

**1. Noise sources** (`judge_noise.py`; existing records only, no new episodes).
- **Judge:** each decidable episode (one that passes every other rubric and has an answer) was re-judged 3 times
  with Gemini 4 Hydrogen at temperature 0 and no seed.
  - F2 (2026-12-02): stored 30, re-judged 29 / 29 / 28; 2/51 questions flip, pairwise disagreement 2.6%.
  - 397B-trace student (#42): stored 38, re-judged 39 / 39 / 39; 4/51 flip against the stored verdict, 2 among the
    re-judgements only (2.6%).
  - Only 10/35 and 8/44 judge replies were identical across repeats.
- **Determinism (proposal, not applied):** with a fixed `seed` in the Gemini generation config, 12/12 replies and
  scores were identical over 3 calls, against 1/12 replies and 7/12 scores unseeded. `GeminiJudge` now takes
  `generation_config` (empty by default, so nothing changes). Turning a seed on in the judge profile is a rubric
  change, so it should land with a `distill rescore` of the published judged evaluations and their before/after
  numbers.
- **Agent sampling vs Hub drift:** across F2's three days (36, 32, 30), 24/51 questions changed verdict, and any two
  days disagree on 16/51. Reference failures were 1, 1 and 0, so drift of the live Hub answers is negligible. The
  changes are call-limit hits, grounded-gate failures and different answers; only 1 of them was judge-flaky. **Most
  of the noise is the agent's own sampling, which only more questions and more episodes reduce.**

**2. Held-out `test` split** (`test_questions.py`): 153 new questions in the generator style of the 51 `seed`
questions, pushed as a new split of
[hf-hub-questions](https://huggingface.co/datasets/agent-distillation-hf/hf-hub-questions) (`seed` unchanged).
- Mix: discovery 24, trending 21, model-details 21, datasets 21, papers 21, libraries 18, spaces 15, orgs 12 (seed
  proportions).
- 57 questions carry a live `hf` CLI reference; all 57 answer live (`huggingface_hub` 2.4.0), and every named repo
  and paper exists.
- Disjointness is checked against the 51 seed and the 240 training questions: no shared question id, reference or
  repo / arXiv id, and token Jaccard `< 0.72` to every other question.

**3. Repeated episodes and paired statistics.**
- `[eval] attempts = K` runs every question K times and keeps every record (`attempt` 1..K).
- `agent_distill.stats` scores a model by its mean per-question pass rate. It gives a bootstrap CI over questions and
  compares two models on the same questions: a paired bootstrap of the difference, a sign-flip permutation test, a
  sign test, and the minimum detectable difference at 80% power.
- `analyze_repeated.py` reports all of this per split and overall, and for attempt 1 alone.
- `[eval] flavor` / `job_timeout` override the student profile's GPU, so all three models ran on one A100.

**4. Same-day results** (2026-12-02, `pi@1.6.0`, vLLM 0.34.0, Gemini judge, 600 s, 20 calls; seed 51 + test 153).
F2 and the 397B-trace student ran 2 episodes per question; recipe (a) ran 1, for budget. F2's test job hit its 150-min
limit with 146 of 153 second attempts done, so 7 questions have one F2 episode. Mean per-question pass rate (expected
passes), 95% bootstrap CI:

| Model | Seed (51) | Test (153) | All (204) | Calls mean (med) | Call-limit fails |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4B mixed grounded, 397B open-ended traces (#42)** | **0.775 (39.5)** [0.68, 0.86] | **0.748 (114.5)** [0.69, 0.80] | **0.755 (154)** [0.71, 0.80] | **6.5 (4)** | **28 / 408** |
| F2 (#33) | 0.696 (35.5) [0.59, 0.80] | 0.611 (93.5) [0.55, 0.68] | 0.632 (129) [0.57, 0.69] | 10.1 (7) | 66 / 401 |
| Recipe (a) (1 episode) | 0.529 (27) [0.39, 0.67] | 0.523 (80) [0.44, 0.60] | 0.525 (107) [0.46, 0.59] | 11.0 (9) | 42 / 204 |

Paired comparisons (difference in questions, 95% CI of the per-question difference, questions won / lost, `p` from
the sign-flip permutation test):

| Comparison | Seed (51) | Test (153) | All (204) |
| --- | --- | --- | --- |
| 397B student vs F2 | +4.0 [-0.04, +0.20], 15 / 8, p = 0.26 | **+21.0 [+0.07, +0.20], 52 / 23, p < 0.001** | **+25.0 [+0.06, +0.18], 67 / 31, p < 0.001** |
| F2 vs recipe (a) | +8.5 [+0.03, +0.30], 16 / 6, p = 0.028 | +13.5 [+0.01, +0.16], 42 / 24, p = 0.031 | +22.0 [+0.04, +0.18], 58 / 30, p = 0.003 |
| 397B student vs recipe (a) | +12.5, 20 / 7, p = 0.003 | +34.5, 63 / 19, p < 0.001 | +47.0, 83 / 26, p < 0.001 |

With attempt 1 only, the 397B student vs F2 gives +4 on seed (9 / 5, p = 0.42) and +21 on test (37 / 16, p = 0.005).

By category (all 204, mean pass rate; 397B student / F2 / recipe (a)): discovery 0.52 / 0.23 / 0.12, orgs
0.88 / 0.53 / 0.75, libraries 0.73 / 0.52 / 0.33, datasets 0.68 / 0.61 / 0.50, spaces 0.75 / 0.68 / 0.45, papers
0.82 / 0.77 / 0.71, model-details 0.93 / 0.91 / 0.79, trending 0.82 / 0.82 / 0.64.

Minimum detectable difference (paired, two-sided 5%, 80% power, from the observed spread of per-question
differences, 397B student vs F2):

| Setup | Questions | Detectable difference |
| --- | ---: | ---: |
| Seed, 1 episode | 51 | 0.20 (about 10 questions) |
| Seed, 2 episodes | 51 | 0.17 (8.5) |
| Seed + test, 1 episode | 204 | 0.11 (22) |
| Seed + test, 2 episodes | 204 | 0.08 (17) |

**Reading.**
- **The gain holds, with a smaller size:** the 397B-trace student beats F2 on the held-out questions by 21 of 153
  (p < 0.001), and is ahead on seed by 4 (not significant). The earlier 38 vs 30 (+8) on seed was a lucky draw for the
  student and an unlucky one for F2: with 2 episodes the seed gap is +4.
- **The gain comes from fewer calls:** F2 hits its 20-call limit in 16% of episodes against 7%, and the gap is largest in
  discovery (0.52 vs 0.23) and orgs (0.88 vs 0.53).
- **F2 also beats recipe (a)** (+22 / 204, p = 0.003), so open-ended traces help on held-out questions too.
- **Seed alone is too small:** at 51 questions only differences of about 10 questions (20 points) are detectable,
  more than any recipe change so far. Use seed + test with 2 episodes for open-ended comparisons: it detects about 8
  points.
- **Agent noise is large:** 25-29% of questions get different verdicts from the two episodes of the same model.

Spend: about $39.6 of the $40 cap.
- Step 1: judge re-scoring $4.8 (over its $3 target: the first run hit its cap, and failed judgements were redone).
- Smoke: $0.7.
- Repeated evaluation: 466 A100-minutes ($19.4; F2's test job ran its full 150 min) and about 864 judge calls ($14.7).

Dataset (public, in [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08)):
[repeated open-ended eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-hf-hub-qa-judged-repeated-pi-160-eval). <!-- pragma: allowlist secret -->

```bash
# one job per model and split; the [eval.models] specs, recipe (a) with one episode per question
distill run examples/hf-hub-qa/run-repeated-judged.toml \
    --eval-model f2=Qwen/Qwen3.5-4B+agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-grounded-hf-hub-qa-v2-pi-160-lora \
    --eval-model mixed-397b=Qwen/Qwen3.5-4B+agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-397b-hf-hub-qa-v2-pi-160-lora
distill run examples/hf-hub-qa/run-repeated-judged.toml --set eval.attempts=1 \
    --eval-model recipe-a=Qwen/Qwen3.5-4B+agent-distillation-hf/qwen35-4b-think-cfx-a-hf-hub-qa-v2-glm-53-pi-160-lora
uv run --extra hub python examples/hf-hub-qa/analyze_repeated.py \
    --dataset agent-distillation-hf/qwen35-4b-think-hf-hub-qa-judged-repeated-pi-160-eval \
    --labels f2 mixed-397b recipe-a --splits seed test
uv run --extra hub python examples/hf-hub-qa/judge_noise.py --help   # judge re-scoring
```

### Qwen3.5-27B as open-ended SFT teacher, F2 recipe (`run-qwen35-27b-open-ended-traces.toml`, `run-think-mixed-grounded-27b.toml`, `run-repeated-judged-27b.toml`)

The 397B experiment above with a smaller teacher: Qwen3.5-27B (Inference Providers, DeepInfra, thinking on) writes the
open-ended traces. Everything else is unchanged: the same 240 training questions, rubrics, Gemini judge, limits,
curation to `<= 12` calls, GLM-5.3 grounded rewrite, 597 factual GLM-5.3 traces and SFT config. An SFT dry-run diff
against `run-think-mixed-grounded-397b.toml` differs only in the run name and the open-ended traces repo.

| Open-ended traces (240 questions) | Accepted | Attempt-1 pass | Curated (`<= 12` calls) | Calls mean (med) | Answer words (med) | Novel-token ratio (med) | `read_skill` | `hf_errors` | Grounded rewrite kept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM-5.3 (F2) | 238/240 | 213/240 | 205 | 5.12 (4) | 260 | 0.552 | 198/205 | 0.03 | 194/205 |
| Inkling-2-Mini | 231/240 | 215/240 | 203 | 5.64 (5) | 237 | 0.512 | 196/203 | 0.06 | - |
| Qwen3.5-397B-A17B | 232/240 | 228/240 | 216 | 4.30 (3) | 226 | 0.698 | 3/216 | 0.81 | 202/216 |
| **Qwen3.5-27B** | **221/240** | **211/240** | **199** | **4.39 (3)** | **244** | **0.673** | **43/199** | **0.51** | **183/199** |

The novel-token ratio is the share of distinct answer tokens that never appear in the episode's tool output; all
four rows were recomputed with one script, so they are within 0.01 of the ratios published above. After the grounded
rewrite the ratio is 0.44 (27B), 0.46 (397B) and 0.35 (GLM-5.3).

- **Failed episodes (258):** judge quality 16, grounded gate 11, call limit 8, reference miss 2.
- **Fewer second attempts:** both trace shards stopped at their $4 teacher caps ($4.06, $4.22). The 27B cost $0.032 per
  episode, twice the estimate, so about 11 failed questions got no second attempt.
- **No whole-repo downloads:** no episode downloaded a whole repository.
- **SFT:** the mix is 780 traces (597 + 183). SFT ran 368 updates in 126 min on one H200, with held-out drift
  `2.61e-3` nats/token (397B student: `2.51e-3`).

**Open-ended results** (the `run-repeated-judged.toml` setup: seed 51 + test 153, 2 episodes per question, 600 s,
20 calls, Gemini judge, `pi@1.6.0`, vLLM 0.34.0). The 27B-trace student ran on 2026-12-03. The 397B student and F2 are
the 2026-12-02 records of the reliable-evaluation section above, not a same-day re-run, and judge and Hub data can drift between days.
Mean per-question pass rate, 95% bootstrap CI:

| Model | Seed (51) | Test (153) | All (204) | Calls mean (med) | Call-limit fails | `read_skill` | Think words / turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B mixed grounded, 27B open-ended traces** | **0.804** [0.72, 0.88] | **0.781** [0.73, 0.83] | **0.787 (160.5)** [0.74, 0.83] | **5.9 (4)** | **20 / 408** | **241 / 408** | **31** |
| 4B mixed grounded, 397B open-ended traces | 0.775 [0.68, 0.86] | 0.748 [0.69, 0.80] | 0.755 (154) [0.71, 0.80] | 6.5 (4) | 28 / 408 | 13 / 408 | 31 |
| F2 | 0.696 [0.59, 0.80] | 0.611 [0.55, 0.68] | 0.632 (129) [0.57, 0.69] | 10.1 (7) | 66 / 401 | 401 / 401 | 41 |

Paired comparisons (difference in questions, 95% CI of the per-question difference, questions won / lost, `p` from
the sign-flip permutation test):

| Comparison | Seed (51) | Test (153) | All (204) |
| --- | --- | --- | --- |
| 27B student vs 397B student (primary) | +1.5 [-0.08, +0.13], 11 / 9, p = 0.71 | +5.0 [-0.02, +0.09], 34 / 25, p = 0.29 | +6.5 [-0.02, +0.08], 45 / 34, p = 0.24 |
| 27B student vs F2 | +5.5 [+0.01, +0.22], 14 / 7, p = 0.077 | **+26.0 [+0.11, +0.23], 57 / 15, p < 0.001** | **+31.5 [+0.10, +0.21], 71 / 22, p < 0.001** |

With attempt 1 only: 27B vs 397B +6 of 204 (31 / 25, p = 0.51); 27B vs F2 +31 (44 / 13, p < 0.001). The smallest
difference this setup detects for 27B vs 397B is about 14 questions (0.07). Open-ended failures, 27B / 397B / F2
episodes: judge quality 32 / 42 / 36, grounded gate 21 / 12 / 26, call limit 20 / 28 / 66, reference miss 9 / 11 / 9,
timeout 2 / 5 / 4. Agent noise (questions whose two episodes disagree): 25%, 29%, 25%.

**Factual CLI (377, 1 episode, H200):**

| Model | Passed | Calls mean (med) | Call-limit fails | `read_skill` | Think words / turn |
| --- | ---: | ---: | ---: | ---: | ---: |
| **27B student** | **365/377** | **3.26 (3)** | **3** | **211/377** | **52** |
| 397B student | 366/377 | 3.25 (3) | 2 | 52/377 | 46 |
| F2 | 366/377 | 4.49 (4) | 0 | 377/377 | 52 |

Exact McNemar, 27B student only / other only: against the 397B student 7 / 8, p = 1.0; against F2 8 / 9, p = 1.0.

**Reading.**
- **A 27B teacher is as good as the 397B one:** the 27B-trace student is 6.5 questions ahead of the 397B-trace student on
  204 open-ended questions (0.787 vs 0.755). That is not significant (p = 0.24) and is below the 14 questions this setup
  can detect, so the two teachers tie. Both students are well ahead of F2: the 27B student by 31.5 (p < 0.001), and by
  26 on the held-out test split alone. Factual CLI is unchanged (365, 366, 366 of 377).
- **What transfers is fewer calls, not skipping the skill:**
  - Like the 397B, the 27B answers in few calls (4.4 per trace), and its student hits the 20-call limit about as rarely
    as the 397B student (20 against 28 of 408), against F2's 66.
  - Unlike the 397B, the 27B read the skill file in a fifth of its traces. Its student reads the skill in 59% of
    open-ended and 56% of CLI episodes, against 3% and 14% for the 397B student, with the same scores.
  - So F2's deficit comes from its long call chains, not from reading the skill.
- **Grounding:** the 27B student fails the grounded gate more often than the 397B student (21 against 12 episodes) and
  the judge less (32 against 42).

Spend: about $48 of the $50 cap (raised from $45 when the evaluations were projected at $46-48).
- Traces: $8.3 teacher plus about $4.4 judge, and the smoke about $0.2.
- Grounded rewrite: about $5 (GLM-5.3 plus judge).
- SFT on one H200: $10.5 (126 min).
- CLI eval on one H200: $6.4 (77 min).
- Open-ended eval on one A100: $6.6 (44 + 115 min), plus about $6.9 judge (408 calls).

Artifacts (public, in [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08)):
[27B open-ended traces](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-open-ended-pi-160-traces),
[grounded rewrite](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-open-ended-grounded-pi-160-traces),
[smoke traces](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-open-ended-pi-160-smoke-traces),
[LoRA adapter](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-27b-hf-hub-qa-v2-pi-160-lora),
[CLI eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-27b-hf-hub-qa-v2-pi-160-eval),
[open-ended eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-27b-hf-hub-qa-judged-repeated-pi-160-eval). <!-- pragma: allowlist secret -->

### Open-ended before → after: untrained Qwen3.5-4B and the Qwen3.5-27B teacher (`run-repeated-judged-base.toml`, `run-repeated-judged-teacher-27b.toml`)

The two baselines the 27B-trace student lacked on the reliable open-ended setup (`run-repeated-judged.toml`: seed 51 +
test 153, 2 episodes per question, 600 s, 20 calls, Gemini judge, `pi@1.6.0`; vLLM 0.34.0 on one A100 for the 4B):
- **Untrained Qwen3.5-4B:** the `qwen3.5-4b-think` profile (thinking on, `qwen3` reasoning parser, the same decoding),
  no adapter. The same serving mode as the trained students, so it is the fair "before".
- **Qwen3.5-27B teacher:** the `qwen3.5-27b` teacher profile (DeepInfra through Inference Providers).

Both ran on 2026-12-04. The 27B-trace student is its 2026-12-03 record (previous section), not a same-day re-run.

**Rate-limited teacher episodes.** On test, DeepInfra answered 28 teacher episodes with HTTP 429. For 25 of them the
traces stage re-ran the same attempt and recorded both episodes, and `pass_rates` counted both. The other 3 never got
a second episode. A 429 is an infrastructure failure, not the model's, so the teacher is scored with
`analyze_repeated.py --drop-failure "provider error: 429"`; those 3 questions have one teacher episode. Counting the
429s as failures gives 0.849 [0.81, 0.89] overall and 0.831 on test.

Mean per-question pass rate (expected passes), 95% bootstrap CI:

| Model | Seed (51) | Test (153) | All (204) | Attempt 1 (204) | Calls mean (med) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B, untrained | 0.608 (31) [0.50, 0.72] | 0.634 (97) [0.57, 0.69] | 0.627 (128) [0.57, 0.68] | 0.657 | 7.3 (5) |
| **4B mixed grounded, 27B traces (#44)** | **0.804 (41)** [0.72, 0.88] | **0.781 (119.5)** [0.73, 0.83] | **0.787 (160.5)** [0.74, 0.83] | **0.779** | **5.9 (4)** |
| Qwen3.5-27B teacher | 0.902 (46) [0.83, 0.96] | 0.876 (134) [0.83, 0.92] | 0.882 (180) [0.84, 0.92] | 0.863 | 5.5 (4) |

Paired comparisons (difference in questions, 95% CI of the per-question difference, questions won / lost, `p` from
the sign-flip permutation test):

| Comparison | Seed (51) | Test (153) | All (204) |
| --- | --- | --- | --- |
| Student vs untrained 4B | +10.0 [+0.07, +0.33], 19 / 8, p = 0.008 | **+22.5 [+0.08, +0.21], 56 / 20, p < 0.001** | **+32.5 [+0.10, +0.22], 75 / 28, p < 0.001** |
| Student vs 27B teacher | -5.0 [-0.18, -0.02], 4 / 14, p = 0.031 | -14.5 [-0.15, -0.04], 18 / 42, p = 0.003 | **-19.5 [-0.14, -0.05], 22 / 56, p < 0.001** |

With attempt 1 only: student vs untrained +25 of 204 (49 / 24, p = 0.005); student vs teacher -17 (18 / 35,
p = 0.027). Agent noise (questions whose two episodes disagree): untrained 32%, student 25%, teacher 13%.

Failed episodes by reason (an episode can miss several bars, so the reasons add up to more than the failures; counted
with `failures_repeated.py` over all attempts, the teacher without the 429s):

| Model | Failed | Judge correctness | Grounded gate | Reference miss | Call limit (20) | Timeout (600 s) | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-4B, untrained | 152 / 408 | 86 | 8 | 38 | 42 | 1 | output limit 1 |
| 27B-trace student | 87 / 408 | 42 | 21 | 9 | 20 | 2 | no final answer 3 |
| Qwen3.5-27B teacher | 48 / 405 | 20 | 12 | 7 | 8 | 0 | `read_only` gate 3 |

**Reading.**
- **Distillation closes about 60% of the gap:** the untrained 4B scores 0.627, the student 0.787 and the teacher
  0.882. The student is 32.5 questions ahead of its untrained base (p < 0.001), and the gain holds on the held-out test
  split alone (+22.5 of 153). It is still 19.5 questions behind the teacher (p < 0.001).
- **Where the gain comes from:** compared with the untrained 4B, the student fails the judge's correctness bar half as
  often (42 against 86), misses the live references a quarter as often (9 against 38) and hits the call limit half as
  often (20 against 42), with fewer calls per episode (5.9 against 7.3). It fails the grounded gate more often (21
  against 8): the untrained model's answers stay shorter and closer to the tool output.
- **The teacher's lead is judge correctness and stability:** it fails the judge in 20 episodes against the student's
  42, and its two episodes of a question disagree half as often (13% against 25%).

Spend: about $26 of the $35 cap. The untrained 4B ran on one A100 for $3.3 (25 + 54 min). The teacher cost $11.3 in
API spend plus about $1.5 of CPU. The judge cost about $9.7 (573 calls). The smokes cost about $0.6. Evaluations:
[`qwen35-4b-think-base-…-judged-repeated-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-base-hf-hub-qa-judged-repeated-pi-160-eval)
(Hub QA · Qwen3.5) and
[`qwen35-27b-…-judged-repeated-…-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-27b-hf-hub-qa-judged-repeated-pi-160-eval)
(Hugging Face Hub QA). <!-- pragma: allowlist secret -->

### On-policy distillation from Qwen3.5-27B (`run-opd-27b.toml`, `stages.opd`)

The 27B-trace student above (#44) trained further on its own episodes, with Qwen3.5-27B scoring every token
(on-policy distillation, DESIGN.md §7).
- **Rollouts:** the student plays in `pi@1.6.0`. Half are factual training rows (`task.py`) and half the 240
  open-ended training questions (`open_ended.py`), each with its evaluation's limits.
- **Scoring:** the teacher runs locally on a second H200 (same tokenizer, vLLM 0.34.0) and scores every token the
  student wrote.
- **Loss:** a PPO-clipped reverse KL on actions and final answers only, with reasoning and tool output masked.
- **Anchor:** a KL term to the starting adapter on the shared out-of-domain replay pool.
- **Schedule:** 8 rounds of 64 episodes, 2 updates per round, lr `1e-5`, in one job on 2x H200 (about 2 h).

| Round | Reverse KL / token (actions) | (reasoning, not trained) | Factual passed | Open-ended passed | `read_skill` (factual / open-ended) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.230 | 0.262 | 31/32 | 16/32 | 18 / 18 |
| 4 | 0.161 | 0.214 | 32/32 | 20/32 | 2 / 6 |
| 7 | 0.121 | 0.173 | 32/32 | 23/32 | 0 / 0 |
| 8 | 0.130 | 0.173 | 31/32 | 18/32 | 0 / 2 |

Training diagnostics:
- **Teacher agreement:** the teacher's top-1 token matched the student's 89-91% of the time.
- **Importance ratio:** about 1.00, so the rollouts stayed on-policy.
- **Re-render check:** the chat-template re-render of every call matched the engine's tokens (58/58 in the smoke).
- **Drift:** held-out drift against the start reached `7.2e-4` nats/token; against base it is `2.82e-3`
  (start: `2.61e-3`).
- **Reasoning KL:** it fell from 0.262 to 0.173 although reasoning tokens were never trained.

**Open-ended results** (the `run-repeated-judged.toml` setup: seed 51 + test 153, 2 episodes per question, 600 s,
20 calls, Gemini judge, `pi@1.6.0`, vLLM 0.34.0).
- **Same day:** both models ran on 2026-12-04.
- **Judge cap:** the two test-split jobs stopped at their $4 judge caps and were resumed. The 29 episodes judged
  during the overrun (15 OPD, 14 start) have no `answer_quality` score in the published records. They were re-judged
  locally with the same judge and rubrics (`distill rescore`) before the analysis.

Mean per-question pass rate, 95% bootstrap CI:

| Model | Seed (51) | Test (153) | All (204) | Calls mean (med) | Call-limit fails | `read_skill` | `hf_errors` | Think words / turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OPD student** | 0.794 [0.71, 0.87] | **0.801** [0.75, 0.85] | **0.799 (163)** [0.75, 0.84] | **4.5 (3)** | **12 / 408** | 1 / 408 | 0.46 | 38 |
| #44 start | **0.833** [0.75, 0.91] | 0.755 [0.70, 0.81] | 0.775 (158) [0.73, 0.82] | 6.1 (4) | 19 / 408 | 234 / 408 | 0.37 | 41 |

Paired comparisons, OPD vs start: difference in questions, 95% CI of the per-question difference, questions won /
lost, and `p` from the sign-flip permutation test.

| | Seed (51) | Test (153) | All (204) |
| --- | --- | --- | --- |
| All episodes | -2.0 [-0.14, +0.05], 8 / 10, p = 0.55 | +7.0 [-0.01, +0.10], 36 / 21, p = 0.13 | +5.0 [-0.02, +0.07], 44 / 31, p = 0.36 |
| Attempt 1 | -5 [-0.22, +0.02], 2 / 7, p = 0.18 | +9 [-0.01, +0.14], 22 / 13, p = 0.18 | +4 [-0.04, +0.08], 24 / 20, p = 0.65 |

This setup can detect a difference of about 14 questions (0.067) over all 204. Agent noise (the share of questions
whose two episodes disagree) is 23% for OPD and 28% for the start. Timeouts: 3 (OPD) and 7 (start).

**Factual CLI (377, 1 episode, H200, same day):**

| Model | Passed | Calls mean (med) | Call-limit fails | `read_skill` | `hf_errors` | Think words / turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **OPD student** | **367/377** | 3.67 (3) | 1 | 1/377 | 1.25 | 42 |
| #44 start | 364/377 | **3.20 (3)** | 2 | 221/377 | 0.15 | 56 |

Exact McNemar, OPD only / start only: 7 / 4, p = 0.55.

**Reading.**
- **No significant gain:** OPD is 5 questions ahead on 204 open-ended questions (0.799 vs 0.775, p = 0.36) and 3 ahead
  of 377 on factual CLI (p = 0.55). Both differences are below what the setups can detect. The held-out test split
  leans towards OPD (+7, 36 / 21, sign test p = 0.063) and the seed split the other way (-2), so the direction is not
  settled.
- **Fewer calls on open-ended questions:**
  - OPD uses 4.5 calls per episode against 6.1 (median 3 against 4).
  - It hits the 20-call limit less often (12 against 19 of 408) and times out less (3 against 7).
  - Its two attempts at a question agree more often.
- **The student stopped reading the skill:**
  - Skill reads fell from 57% of episodes to 0.2%, already visible in training by round 5.
  - Without the skill, the first factual call is often an invented `hf model info …`. The CLI rejects it ("No such
    command 'model'. Did you mean 'models'?") and the student retries with `hf models info`, which costs half a call
    per factual episode (3.67 against 3.20) but no passes.
  - A likely cause: the 27B teacher scores each token without having read the skill, so the one-step skill read is a
    low-probability action under the teacher.
  - A teacher prompted with SKILL.md, or a rubric reward on top of the KL, would be the next thing to try.
- **Thinking got shorter:** thinking words per turn fell from 56 to 42 (factual) and from 41 to 38 (open-ended),
  following the teacher although reasoning tokens were masked.
- **Out-of-domain drift is small:** the anchor kept drift against the start at `7.2e-4` nats/token.

Spend: about $70 of the $110 cap.
- Smoke: about $2.5 (2x H200).
- OPD training: about $20.5 (2x H200, 2 h), plus about $4 judge for the logged reward.
- CLI eval: about $11.7 (2x 70 min on one H200).
- Open-ended eval: about $12.1 on one A100 (4 jobs, then 2 resumed test-split jobs), plus about $17 judge
  (including the local re-judging).

Artifacts:
- [OPD LoRA adapter](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-pi-160-opd-lora)
  (public, in [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08)).
- Public after the credential scan:
  - [rollouts](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-pi-160-opd-rollouts);
  - [CLI eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-pi-160-eval);
  - [open-ended eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-judged-repeated-pi-160-eval)
    (29 test-split records carry the judge-budget error noted above; the dataset card says so).

### OPD with a skill-aware teacher (`run-opd-skill-27b.toml`)

Run 1 above with a single change.
- **The change:** the 27B teacher scores every chain with the hf-cli `SKILL.md` in its system message (10,005
  tokens, `[opd] teacher_context`, DESIGN.md §7).
- **What stays the same:** the student never sees the skill; its token ids, trained positions and sampling logprobs
  stay the engine's. The start (#44), the 8 rounds of 64 episodes, the prompts, the seed and the hyperparameters are
  run 1's; a test checks that the job differs only in the teacher context.
- **Why:** in run 1 the student stopped reading the skill and then guessed `hf` commands, and its teacher had never
  seen the skill either.

| Round | Reverse KL / token (actions) | (reasoning, not trained) | Factual passed | Open-ended passed | `read_skill` (factual / open-ended) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.213 | 0.287 | 30/32 | 18/32 | 23 / 18 |
| 4 | 0.160 | 0.197 | 32/32 | 16/32 | 0 / 5 |
| 7 | 0.133 | 0.184 | 32/32 | 21/32 | 0 / 1 |
| 8 | 0.139 | 0.215 | 31/32 | 16/32 | 0 / 0 |

Training diagnostics:
- **Teacher agreement:** the teacher's top-1 token matched the student's 89-91% of the time.
- **Importance ratio:** about 1.00.
- **Re-render check:** the template re-render matched the engine on every call checked (206/206 in round 8).
- **Drift:** held-out drift against the start was `6.7e-4` nats/token (run 1: `7.2e-4`); against base, `2.75e-3`.
- **CLI rejections in the training rollouts** (factual, per episode): rounds 1-4 run 1 0.34, 0.47, 0.66, 0.91;
  run 2 0.28, 0.38, 0.25, 0.06.

**Results.** The setups are those above, all on 2026-12-04. Run 1 and the start are the records in the run-1 section
above; the run-2 student was evaluated the same afternoon. Open-ended scores are the mean per-question pass rate,
with a 95% bootstrap CI:

| Model | Open-ended seed (51) | Test (153) | All (204) | Calls mean (med) | Call-limit fails | Timeouts | `read_skill` | `hf_errors` | Think words / turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OPD, skill-aware teacher** | 0.814 [0.73, 0.89] | 0.794 [0.74, 0.84] | **0.799 (163)** [0.75, 0.84] | **3.9 (3)** | **5 / 408** | 4 | 0 / 408 | **0.30** | 40 |
| OPD, run 1 | 0.794 [0.71, 0.87] | 0.801 [0.75, 0.85] | **0.799 (163)** [0.75, 0.84] | 4.5 (3) | 12 / 408 | 3 | 1 / 408 | 0.46 | 38 |
| #44 start | 0.833 [0.75, 0.91] | 0.755 [0.70, 0.81] | 0.775 (158) [0.73, 0.82] | 6.1 (4) | 19 / 408 | 7 | 234 / 408 | 0.37 | 41 |

| Factual CLI (377) | Passed | Calls mean (med) | Call-limit fails | `read_skill` | `hf_errors` | Think words / turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **OPD, skill-aware teacher** | **367/377** | **2.45 (2)** | 1 | 0/377 | 0.17 | 49 |
| OPD, run 1 | **367/377** | 3.67 (3) | 1 | 1/377 | 1.25 | 42 |
| #44 start | 364/377 | 3.20 (3) | 2 | 221/377 | **0.15** | 56 |

Paired comparisons:

| Comparison | Open-ended all (204) | Test (153) | Factual McNemar (attempt 1) |
| --- | --- | --- | --- |
| Skill-aware vs run 1 | 0.0 [-0.04, +0.04], 35 / 31, p = 1.0 | -1.0, 25 / 25, p = 0.89 | 4 / 4, p = 1.0 |
| Skill-aware vs start | +5.0 [-0.03, +0.08], 47 / 33, p = 0.40 | +6.0, 37 / 23, p = 0.23 | 8 / 5, p = 0.58 |

Each open-ended cell gives the difference in questions with the 95% CI of the per-question difference, then questions
won / lost and the permutation `p`. The smallest difference these setups detect is about 12-15 of 204 open-ended
questions. Agent noise (questions whose two episodes disagree) is 22%, 23% and 28%.

**Reading.**
- **Same scores as run 1, cheaper episodes.** Pass rates are unchanged, while every efficiency number improves:
  - factual calls fall from 3.67 to 2.45 per episode (median 2), against 3.20 for the start;
  - open-ended calls fall from 4.5 to 3.9, against 6.1 for the start;
  - open-ended call-limit failures fall from 12 to 5 of 408, against 19.
- **The guessing is gone, though the skill reads are not back.**
  - CLI rejections per factual episode drop from 1.25 (run 1) to 0.17, the start's level (0.15). Open-ended
    rejections are 0.30, below both run 1 (0.46) and the start (0.37).
  - The student still never reads the skill (0 of 785 episodes), even though nothing trained it away from reading:
    with the skill in context, the teacher puts high probability on the right command (`hf models info`) and low on
    the guess (`hf model info`), and does not favour the extra read.
  - So the student learns the CLI's commands from the teacher instead of looking them up. On the CLI this task
    covers that is cheaper; for commands outside it, the student has no lookup habit left. That is the trade-off of
    distilling from a teacher that already knows the skill.
- **Overall:** against the #44 start, the skill-aware OPD student matches its scores with 23% fewer factual calls,
  36% fewer open-ended calls and a quarter of its call-limit failures. That is the run-1 efficiency without run 1's
  CLI errors.

Spend: about $44 of the $70 cap.
- Smoke: about $2.8.
- Training: about $21 (2x H200, 2 h 4 min), plus about $4 judge.
- CLI eval: about $4.3 (51 min, H200).
- Open-ended eval: about $4.3 (A100: 30 + 73 min), plus about $8 judge.
- The references were not re-run: their records are from the same day.

Artifacts:
- [OPD adapter, skill-aware teacher](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-opd-skill-27b-hf-hub-qa-pi-160-opd-lora)
  (public, in [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08)).
- Public after the credential scan:
  - [rollouts](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-opd-skill-27b-hf-hub-qa-pi-160-opd-rollouts);
  - [CLI eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-opd-skill-27b-hf-hub-qa-pi-160-eval);
  - [open-ended eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-opd-skill-27b-hf-hub-qa-judged-repeated-pi-160-eval).

### Mixed-pool GRPO from the real #44 (`run-mixed-27b-grpo-v2.toml`): no forgetting, no gain

The first mixed-pool run (next section) never started from #44: the merge stage dropped the #44 adapter, so its
probe, GRPO and evaluations ran on the untrained base. The correction and the merge-stage fix are in #58. This
run repeats it from the real #44 with the fixed merge.
- **Byte check:** before the probe, the run's `sft-merged` was compared with `Qwen/Qwen3.5-4B`. All 10 sampled
  LoRA-targeted tensors differ, the untargeted ones are identical, and the merge log shows 496/496 adapter keys
  aligned. The final `grpo-merged` differs from both the start and the base (0/10 identical).
- **Probe (320 train rows × 4, temperature 0.8):** these are #44's numbers, not the base's.
  - Factual: 97% of episodes passed at 3.6 calls; pass/4 histogram {0: 1, 2: 2, 3: 22, 4: 239}, so 24 rows qualified.
  - Open-ended: 70% passed at 6.8 calls; histogram {0: 2, 1: 11, 2: 8, 3: 11, 4: 24}, so 30 rows qualified.
  - Draws were weighted 1:1 (factual ×5, open-ended ×4: 120 : 120), from 54 distinct rows.
- **Training:** the first run's settings. The `simple` backend, KL β 0.04 to #44, vLLM and trainer on one H200,
  LoRA r32, lr 1e-5.
  - 24 steps × 4 prompts × 8 rollouts in 2 h 7 min. 746 of 768 rollouts were scored; the judge cap ($7) was reached
    during step 24, whose open-ended rollouts were dropped as unscorable. 92 of 96 groups carried signal.
  - KL to #44 rose from 1.0e-3 to 2.9e-3 per token. Steps 2 and 12 had transient KL / gradient spikes (0.23 and
    0.91 per token, gradient norms 11 and 24, clipped to 1), and each was back to normal by the next step.
  - Mean reward over steps 1–8 / 9–16 / 17–24 was 0.93 / 0.93 / 0.89, at 5.6 / 5.8 / 5.8 calls.
  - A 3-step budget pilot ran first (`…-v2-…-pilot-grpo-lora`) at about 336 s per step.

**Results** (2026-12-06, `pi@1.6.0`, vLLM 0.34.0; the references are their published records). Open-ended is the
mean per-question pass rate with a 95% CI:

| Open-ended (204 = seed 51 + test 153, 2 episodes) | Seed | Test | All | Calls mean (med) | Call-limit fails | Judge fails | Grounded-gate fails |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mixed-pool GRPO from #44** | 0.784 | 0.788 | **0.787 (160.5)** [0.74, 0.83] | 5.9 (4) | 13 / 408 | 47 | 25 |
| #44 | 0.804 | 0.781 | 0.787 (160.5) [0.74, 0.83] | 5.9 (4) | 20 / 408 | 42 | 21 |
| OPD run 2 | 0.814 | 0.794 | 0.799 (163) [0.75, 0.84] | **3.9 (3)** | **5 / 408** | 51 | 18 |
| Qwen3.5-4B, untrained | 0.608 | 0.634 | 0.627 (128) [0.57, 0.68] | 7.3 (5) | 42 / 408 | 86 | 8 |

| Factual CLI (377, 1 episode) | Passed | Calls mean (med) | Call-limit fails | `hf_errors` | `read_skill` | Episodes with `curl` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mixed-pool GRPO from #44** | 364 (96.6%) | 2.72 (2) | **0** | **0.07** | 133 | 1 |
| #44 | 365 (96.8%) | 3.26 (3) | 3 | 0.16 | 211 | 4 |
| OPD run 2 | **367 (97.3%)** | **2.45 (2)** | 1 | 0.17 | 0 | 0 |
| Qwen3.5-4B, untrained | 314 (83.3%) | 6.31 (4) | 47 | 1.60 | 1 | 100 |

Paired tests. Open-ended: the difference in questions, the 95% CI of the per-question difference, won / lost and the
sign-flip `p`. Factual: won / lost and the exact McNemar `p`.

| GRPO from #44 vs … | Open-ended all (204) | Open-ended test (153) | Factual CLI (377) |
| --- | --- | --- | --- |
| #44 | 0.0 [−0.04, +0.04], 32 / 36, p = 1.0 | +1.0, 25 / 27, p = 0.91 | 364 vs 365: 8 / 9, p = 1.0 |
| OPD run 2 | −2.5 [−0.06, +0.04], 35 / 43, p = 0.69 | −1.0, 27 / 32, p = 0.91 | 364 vs 367: 4 / 7, p = 0.55 |
| Untrained base | **+32.5 [+0.10, +0.22], 70 / 25, p < 0.001** | **+23.5, 51 / 17, p < 0.001** | **364 vs 314: 56 / 6, p = 3e-11** (`test[:150]`: 18 / 4, p = 0.0043) |

These setups detect about 13–14 open-ended questions against #44 and OPD run 2. Agent noise (questions whose two
episodes disagree) is 26%, against 25% for #44. With attempt 1 only, the open-ended scores are 0.799 (GRPO) and
0.779 (#44). The base's factual reference is its full 377-row run, which #54 published under a GRPO label (see the
merge-stage correction).

**Reading.**
- **No forgetting:** mixing factual prompts into the pool kept factual CLI at #44's level (364 against 365). What
  F3 and #54 seemed to show about GRPO and forgetting came from the merge bug, not from GRPO.
- **No open-ended gain:** 0.787 against 0.787, with a CI of ±0.04 per question. The training reward did not rise
  either.
  - The pool was small and mostly solved: 54 distinct rows, two-thirds of them 3-of-4 passes.
  - The probe at temperature 0.8 found few factual rows to learn from (24 of 264).
- **Somewhat cheaper on factual questions:**
  - 2.72 calls per episode against 3.26, with no call-limit failure (#44: 3) and half the CLI rejections.
  - Skill reads fell from 211 to 133. The student still looks up the skill, unlike either OPD student.
  - Open-ended calls are unchanged (5.9). Call-limit failures fell from 20 to 13 of 408, inside the noise.
- **OPD run 2 is still the better follow-up** on efficiency: it reaches the same open-ended accuracy (−2.5, p = 0.69)
  with a third fewer open-ended calls (3.9) and a quarter of the call-limit failures.

Spend: about $45 of the approved ~$46.
- GPU, about $28:
  - merges $2.5;
  - probe on 2x A100, $5.3;
  - pilot $1.7;
  - GRPO on H200, 2 h 7 min, $10.6;
  - factual eval on A100, $2.2;
  - open-ended eval on A100, $3.0.
- Gemini judge, about $18: probe $3.8, pilot $0.5, GRPO $7.0, open-ended eval about $7.

Artifacts, in [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08):
- models (public):
  [GRPO LoRA](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-v2-hf-hub-qa-pi-160-grpo-lora)
  on the [#44 merge](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-v2-hf-hub-qa-pi-160-sft-merged),
  [merged](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-v2-hf-hub-qa-pi-160-grpo-merged);
- datasets, public after the credential scan, with Pi `sessions/`:
  [probe](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-v2-hf-hub-qa-pi-160-eval),
  [factual CLI eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-v2-hf-hub-qa-v2-pi-160-eval),
  [open-ended eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-v2-hf-hub-qa-judged-repeated-pi-160-eval). <!-- pragma: allowlist secret -->

### Mixed-pool GRPO from #44 (`run-mixed-27b-grpo.toml`): retracted, the merge dropped the adapter

> **Correction (2026-12-06).** This run never trained or evaluated #44.
> - **The bug:** the `merge` stage loaded Qwen3.5-4B with the multimodal class (`model.language_model.layers.*`). The
>   #44 adapter, like every recipe-(a) thinking adapter, is trained on the text-only class (`model.layers.*`). PEFT
>   placed none of its 496 LoRA tensors and only warned ("Found missing adapter keys"). `merge_and_unload` then
>   published the untrained base as `…-sft-merged`.
> - **Verification:** a LoRA-targeted tensor (`layers.3.mlp.down_proj`) is byte-identical to `Qwen/Qwen3.5-4B` in
>   that repo and in `…-grpo-merged`, which the GRPO adapter (trained on the text-only class too) also failed to
>   merge into.
> - **Consequences:**
>   - The probe, the GRPO run and its LoRA started from the **untrained base**.
>   - Both evaluations served `…-grpo-merged`, i.e. the **untrained base** itself: the 314/377 factual and the 0.642
>     open-ended below.
>   - The earlier "GRPO from #44 failed" reading is withdrawn. GRPO from the real #44 was run afterwards (previous
>     section): level with #44, no forgetting.
> - **Fix:** the merge stage now renames such keys to the loaded model's modules and refuses to merge when PEFT
>   reports a missing adapter key (see [Merge-stage bug](#merge-stage-bug-recipe-a-adapters-merged-as-the-untrained-base)).

**What the numbers measure.** The "GRPO student" evaluations are a second, same-day measurement of the untrained
Qwen3.5-4B (thinking on, the `qwen3.5-4b-think` profile's decoding):
- **Factual CLI, all 377 `test` rows: 314 (83.3%).** This is the base's first full-377 CLI measurement; earlier
  tables had `test[:150]` only (130/150 there, against 127/150 here: 10 / 13, exact McNemar p = 0.68).
- **Open-ended, seed + test × 2: 0.642 [0.59, 0.69].** The published base run (`base`, 2026-12-04) scored 0.627. The
  two runs of the same model agree within noise (+3.0 of 204, 57 / 50, p = 0.70; agent noise 34% and 32%).
- **Against #44 and OPD run 2,** these gaps are the untrained base against the trained students, not a GRPO effect:
  - open-ended: −29.5 of 204 against #44 (26 / 73, p < 0.001) and −32 against OPD run 2 (p < 0.001);
  - factual: 5 / 56 against #44 (p = 5.6e-12).
- **The `curl` behaviour** (`curl | jq` in 100 of 377 factual episodes, 1 skill read, 1.60 CLI rejections per
  episode) is the untrained model's habit. The base's earlier `test[:150]` record shows the same profile: 0 skill
  reads, 1.53 rejections per episode.

**What GRPO did, from the base.** The GRPO LoRA was trained (24 steps, 768 rollouts, KL β 0.04 to its start), but
from the base. Its checkpoints, served as adapters on the start checkpoint (which is the base), are the only
measurement of that training. Factual CLI with evaluation decoding, on the rows every checkpoint finished:

| Factual CLI, 244 rows common to all | Passed | vs untrained base, exact McNemar | `curl` episodes | Skill reads | Calls | Call-limit hits | `hf_errors` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Untrained base (#54's `grpo-merged`) | 202 (82.8%) | — | 70 (29%) | 1 | 6.39 | 30 | 1.59 |
| GRPO step 4 | 209 (85.7%) | 25 / 18, p = 0.36 | 73 (30%) | 0 | 5.80 | 16 | 1.42 |
| GRPO step 8 | 214 (87.7%) | 30 / 18, p = 0.11 | 61 (25%) | 1 | 5.83 | 13 | 1.55 |
| GRPO step 16 | 227 (93.0%) | **34 / 9, p = 1.7e-4** | 25 (10%) | 0 | 4.66 | 4 | 1.57 |
| #44 (base + adapter) | 235 (96.3%) | 36 / 3, p = 3.6e-8 | 4 (2%) | 143 | 3.36 | 3 | 0.17 |

- **What the evaluations covered:** the checkpoints ran on 2026-12-06 with the setup of `run-mixed-27b-grpo-eval-facts.toml`, as LoRA adapters on the start checkpoint (`run-mixed-27b-grpo-eval-facts-checkpoints.toml`, adapters read from `org/name/checkpoint-N`).
  - The jobs stopped at their 100-minute timeouts after 244–286 of 377 rows, so the table uses the rows every model finished.
  - The step-12 job was cancelled to pay for a control that the byte check later made unnecessary. Step 24 (the final LoRA) was never evaluated as a LoRA: its "evaluation" served the broken merge.
- **What GRPO from the base did:** far from causing the `curl` habit, it reduced it.
  - Step by step, GRPO from the base raised factual CLI from 82.8% to 93.0% (significant at step 16) and halved the calls. It cut call-limit hits from 30 to 4 and `curl` episodes from 29% to 10%.
  - It never brought back the skill reads or the low CLI-rejection rate that SFT on teacher traces gives #44.
  - Diagnosis spend: about $15 of a $20 cap (3 × 100 min, plus the cancelled step-12 and control jobs, on A100).


**The run as executed** (kept for the record; its premises about the start no longer hold):
- **Probe:** 480 train rows × 4 at temperature 0.8, of the base. Factual: 84% of episodes passed, 158 rows
  qualified. Open-ended: 63%, 54 rows qualified. Open-ended rows repeated 3 times, so draws were about 1:1.
- **Rubrics:** every row played and was scored as its evaluation is (`Task.row_limits`, `mixed.py`), with a
  `train_only` open-ended efficiency bonus (up to +0.05 × (1 − calls / 20) on a pass) as the only train/eval
  difference.
- **Training:** the `simple` GRPO backend, vLLM and trainer on one H200, LoRA r32, lr 1e-5.
  - 24 steps × 4 prompts × 8 rollouts in 2 h 11 min. Every group carried signal, the importance ratio was 1.000 and
    KL to the start grew to 3.5e-3 per token.
  - Mean reward over steps 1–8 / 9–16 / 17–24: 0.74 / 0.80 / 0.82, at 8.9 / 6.8 / 6.7 calls per rollout.
- **Spend:** about $53 of the $70 cap for the run, and about $15 for the checkpoint diagnosis (cap $20).

**Library changes from this run that stand:** `Task.row_limits` / `limits_for` (per-row limits in the probe, eval and
GRPO), `[grpo]` / `[probe]` flavor overrides, the `simple` backend's text-only LoRA targets, and eval adapters
from a repo subfolder (`org/name/checkpoint-N`).

### Merge-stage bug: recipe-(a) adapters merged as the untrained base

`stages/merge.py` loads Qwen3.5 as `AutoModelForImageTextToText`. Adapters trained on the text-only class (recipe-(a)
SFT of the thinking students, the `simple` GRPO backend) name `model.layers.*`, which that class does not have. PEFT
warned, loaded none of the LoRA tensors, and the merge published the base. Every published `*-merged` repo in
`agent-distillation-hf` and `nielsr` was compared with its base on LoRA-targeted tensors: 45 repos, read-only.
- **Byte-identical to `Qwen/Qwen3.5-4B` (the adapter was dropped); deleted from the Hub on 2026-12-06 with the user's approval, after each was re-verified (10/10 targeted tensors identical) and removed from its collections. Their evaluations are kept and measured the untrained base (the probes, and #54's two published evaluations):**
  - `agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-hf-hub-qa-pi-160-sft-merged` (#54's GRPO start);
  - `agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-hf-hub-qa-pi-160-grpo-merged` (#54's evaluated "student");
  - `agent-distillation-hf/cursor-qwen35-4b-think-cfx-a-mixed-open-ended-grpo-pi-160-sft-merged` (F3's GRPO start);
  - `agent-distillation-hf/qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-sft-merged` (paper-urls #51
    thinking arm's GRPO start).
- **Merged correctly:** the other 39, among them every LFM3 merge (its profile merges with the text-only class it
  trains with), both Inkling merges, the 9B html-pages merges, every non-thinking Qwen merge, #53's GRPO merges and
  the nielsr url-agent merges.
- **Unverifiable (no weights in the repo, nothing to compare):**
  `agent-distillation-hf/qwen35-4b-think-grpo-base-calls-w40-pilot-paper-urls-v2-opencode-124-grpo-merged` and
  `nielsr/qwen35-4b-url-agent-merged-v2`.

| Run | What used a broken merge | What the published number measured |
| --- | --- | --- |
| #54 mixed-pool GRPO (this section) | probe, GRPO start, both evaluations | evaluations: the **untrained base**; GRPO: trained from the base |
| F3 open-ended GRPO (`run-think-mixed-grpo.toml`) | probe, GRPO start | its GRPO evaluations (317/377, 34/51): **GRPO from the untrained base**, not from the mixed SFT |
| paper-urls #51 thinking arm | probe, GRPO start | "SFT + GRPO" 81.8%: **GRPO from the untrained base** (its SFT number, base + adapter, is valid) |

Unaffected: #44 and every evaluation served as base + adapter, OPD runs 1 and 2 (they start from the adapter on the
class it was trained with), the MCP runs, LFM3 Hub QA Steps 1–2, paper-urls #53, #55 and #56.

The merge now renames such keys to the loaded model's module names (`aligned_adapter`, a header-only rewrite) and
refuses to merge when PEFT still reports a missing adapter key. On the #44 adapter, the old path reproduces the base
weights byte for byte, and the fixed path changes them.

## Running it

```bash
# Recommended: thinking student with cross-format SFT (recipe a)
uv run distill run examples/hf-hub-qa/run-think.toml --dry-run

# Phase 1: non-thinking SFT baseline (traces -> sft -> merge -> eval)
uv run distill run examples/hf-hub-qa/run.toml --dry-run

# Non-thinking SFT rerun -> probe -> GRPO -> eval on all 377 test rows
uv run distill run examples/hf-hub-qa/run-grpo.toml --dry-run

# Base Inkling-2-Mini, thinking on, all 377 test rows (see the MCP README)
uv run distill run examples/hf-hub-qa/run-inkling.toml --dry-run

# Base LFM3-1.7B, thinking on / off, all 377 test rows, one L4 (see the MCP README's LFM3-1.7B section)
uv run distill run examples/hf-hub-qa/run-lfm3.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-nothink.toml --dry-run
# LFM3-1.7B recipe (a) (SFT on one L4, adapter eval on 377 rows), and both LFM3 models on the 51 judged questions
uv run distill run examples/hf-hub-qa/run-lfm3-think.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-judged.toml --dry-run      # and run-lfm3-think-judged.toml
uv run --extra hub python examples/hf-hub-qa/analyze_inkling_judged.py --model lfm3-1.7b   # or lfm3-1.7b-recipe-a

# Curated full-CoT SFT experiment (1,025 zero-error traces)
uv run distill run examples/hf-hub-qa/run-think-fullcot.toml --dry-run

# Data-vs-recipe ablation: recipe (a) on the same 1,025 curated traces, then its judged evaluation
uv run distill run examples/hf-hub-qa/run-think-curated.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-curated-judged.toml --dry-run

# Mixed factual + open-ended SFT: disjoint open-ended traces, mixed recipe (a) SFT + 377-row eval, and judged eval
uv run --extra hub python examples/hf-hub-qa/open_ended_questions.py --check
uv run distill run examples/hf-hub-qa/run-think-open-ended-traces.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed-judged.toml --dry-run

# Mixed factual + open-ended SFT with Inkling-2-Mini as self-served open-ended teacher
uv run distill run examples/hf-hub-qa/run-inkling-open-ended-traces.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed-inkling.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed-inkling-judged.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-think-mixed-inkling.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-think-mixed-inkling-judged.toml --dry-run
uv run --extra hub python examples/hf-hub-qa/analyze_inkling_judged.py --model qwen3.5-4b-mixed-inkling
uv run --extra hub python examples/hf-hub-qa/analyze_inkling_judged.py --model lfm3-1.7b-mixed-inkling

# LFM3-1.7B follow-ups: grounded mixed SFT (Step 1) and mixed-task KL-anchored GRPO (Step 2)
uv run distill run examples/hf-hub-qa/run-lfm3-think-mixed-grounded.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-think-mixed-grounded-judged.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-think-mixed-grounded-grpo.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-think-mixed-grounded-grpo-eval-facts.toml --dry-run
uv run distill run examples/hf-hub-qa/run-lfm3-think-mixed-grounded-grpo-eval-judged.toml --dry-run
uv run --extra hub python examples/hf-hub-qa/analyze_inkling_judged.py --model lfm3-1.7b-mixed-grounded
uv run --extra hub python examples/hf-hub-qa/analyze_inkling_judged.py --model lfm3-1.7b-mixed-grounded-grpo

# Follow-up 1: prompt-only strict-grounding ablation on the mixed SFT adapter
uv run distill run examples/hf-hub-qa/run-think-mixed-judged-grounded.toml --dry-run

# Follow-up 2 (recommended all-rounder): strictly tool-grounded trace rewrite -> mixed recipe (a) SFT + evals
uv run --extra hub python examples/hf-hub-qa/rewrite_grounded_traces.py --dry-run \
  --source-repo agent-distillation-hf/cursor-qwen35-4b-think-hf-hub-qa-open-ended-glm-53-pi-160-traces \
  --output-repo agent-distillation-hf/cursor-qwen35-4b-think-hf-hub-qa-open-ended-grounded-glm-53-pi-160-traces
uv run distill run examples/hf-hub-qa/run-think-mixed-grounded.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed-grounded-judged.toml --dry-run

# Follow-up 3: on-policy GRPO on open_ended.py + factual & judged evals
uv run distill run examples/hf-hub-qa/run-think-mixed-grpo.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed-grpo-eval-facts.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed-grpo-eval-judged.toml --dry-run

# Larger Qwen3.5 models as on-policy teachers: 9B served locally (+ same-day F2 re-runs), 397B-A17B and 35B-A3B
# through Inference Providers; then the paired analyses
uv run distill run examples/hf-hub-qa/run-qwen35-9b-think.toml --dry-run
uv run distill run examples/hf-hub-qa/run-qwen35-9b-think-judged.toml --dry-run
uv run distill run examples/hf-hub-qa-mcp/run-qwen35-9b-think.toml --dry-run
uv run distill run examples/hf-hub-qa/run-qwen35-397b-a17b.toml --dry-run          # and -judged, ../hf-hub-qa-mcp/
uv run distill run examples/hf-hub-qa/run-qwen35-35b-a3b.toml --dry-run            # and -judged, ../hf-hub-qa-mcp/
uv run --extra hub python examples/hf-hub-qa-mcp/analyze_inkling.py --task cli --model qwen3.5-397b-a17b
uv run --extra hub python examples/hf-hub-qa/analyze_inkling_judged.py --model qwen3.5-397b-a17b

# Qwen3.5-397B-A17B open-ended traces -> grounded rewrite -> F2 recipe SFT + evals (same-day F2 in the judged config)
uv run distill run examples/hf-hub-qa/run-qwen35-397b-open-ended-traces.toml --dry-run
uv run --extra hub python examples/hf-hub-qa/rewrite_grounded_traces.py --dry-run \
  --source-repo agent-distillation-hf/qwen35-397b-a17b-hf-hub-qa-open-ended-pi-160-traces \
  --output-repo agent-distillation-hf/qwen35-397b-a17b-hf-hub-qa-open-ended-grounded-pi-160-traces
uv run distill run examples/hf-hub-qa/run-think-mixed-grounded-397b.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-mixed-grounded-397b-judged.toml --dry-run
uv run --extra hub python examples/hf-hub-qa/analyze_inkling_judged.py --model mixed-grounded-397b
uv run --extra hub python examples/hf-hub-qa-mcp/analyze_inkling.py --task cli --model mixed-grounded-397b

# Qwen3.5-27B open-ended traces -> grounded rewrite -> F2 recipe SFT + CLI eval + repeated open-ended eval
uv run distill run examples/hf-hub-qa/run-qwen35-27b-open-ended-traces.toml --dry-run
uv run --extra hub python examples/hf-hub-qa/rewrite_grounded_traces.py --dry-run \
  --source-repo agent-distillation-hf/qwen35-27b-hf-hub-qa-open-ended-pi-160-traces \
  --output-repo agent-distillation-hf/qwen35-27b-hf-hub-qa-open-ended-grounded-pi-160-traces
uv run distill run examples/hf-hub-qa/run-think-mixed-grounded-27b.toml --dry-run
uv run distill run examples/hf-hub-qa/run-repeated-judged-27b.toml --dry-run

# On-policy distillation of #44 from Qwen3.5-27B (2x H200), then the behaviour and paired analyses
uv run distill run examples/hf-hub-qa/run-opd-27b.toml --dry-run
uv run distill run examples/hf-hub-qa/run-opd-skill-27b.toml --dry-run  # skill-aware teacher
uv run --extra hub python examples/hf-hub-qa/analyze_opd.py \
  --dataset agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-pi-160-eval --splits test --limit 15
uv run --extra hub python examples/hf-hub-qa/analyze_repeated.py --labels opd start44 \
  --dataset agent-distillation-hf/qwen35-4b-think-opd-27b-hf-hub-qa-judged-repeated-pi-160-eval

# Mixed-pool GRPO re-run from the real #44 (fixed merge), then its two evaluations
uv run distill run examples/hf-hub-qa/run-mixed-27b-grpo-v2.toml --dry-run
uv run distill run examples/hf-hub-qa/run-mixed-27b-grpo-v2-eval-facts.toml --dry-run
uv run distill run examples/hf-hub-qa/run-repeated-judged-mixed-27b-grpo-v2.toml --dry-run

# Mixed-pool GRPO from #44 (merge, probe, 3-step pilot under its own name, GRPO), then its two evaluations
uv run distill run examples/hf-hub-qa/run-mixed-27b-grpo.toml --dry-run
uv run distill run examples/hf-hub-qa/run-mixed-27b-grpo-eval-facts.toml --dry-run
uv run distill run examples/hf-hub-qa/run-repeated-judged-mixed-27b-grpo.toml --dry-run
uv run --extra hub python examples/hf-hub-qa/analyze_repeated.py --labels grpo-mixed \
  mixed-27b@agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-27b-hf-hub-qa-judged-repeated-pi-160-eval \
  base@agent-distillation-hf/qwen35-4b-think-base-hf-hub-qa-judged-repeated-pi-160-eval \
  opd-skill@agent-distillation-hf/qwen35-4b-think-opd-skill-27b-hf-hub-qa-judged-repeated-pi-160-eval \
  --dataset agent-distillation-hf/qwen35-4b-think-mixed-27b-grpo-hf-hub-qa-judged-repeated-pi-160-eval

# Secondary judged evaluation (teacher pilot / student eval)
uv run distill run examples/hf-hub-qa/run-judged-pilot.toml --dry-run
uv run distill run examples/hf-hub-qa/run-think-fullcot-judged.toml --dry-run

# Export the 51 judged questions as JSON
uv run --extra hub python examples/hf-hub-qa/questions.py
```

`run-think-fullcot-grpo.toml` is kept as a config-only template (not run, since full-CoT SFT already reached 97.9% on full test).

## Caveats and notes

- **Phase 1 SFT tool-list mismatch:** Phase 1 non-thinking SFT (`run.toml`) ran before PR #19 and included a phantom `submit` tool in its SFT prompt (evaluation offered only `bash` and `read`, matching traces). Both `run-think.toml` and `run-think-fullcot.toml` use the fixed `[bash, read]` tool list.
- **Shell tool parity across job images:** Student TRL images initially lacked `curl`, `jq`, and `wget` (causing 139 `curl: command not found` errors and depressing non-thinking validation from 61% to 43%). `Task.commands` and `JOB_SETUP` now install and verify them before every job.
- **Published runs:** Phase 1 (`qwen35-4b-hf-hub-qa-v2-glm-53-pi-160`), Phase 2 GRPO (`qwen35-4b-hf-hub-qa-v2-glm-53-pi-160-grpo`), recommended recipe (a) (`qwen35-4b-think-cfx-a-hf-hub-qa-v2-glm-53-pi-160`), and curated full-CoT (`cursor-qwen35-4b-think-hf-hub-qa-v2-glm-53-pi-160`) are published in the [agent-distillation collection](https://huggingface.co/collections/agent-distillation-hf/agent-distillation-6b09e6966000e7910fd46633). <!-- pragma: allowlist secret -->
- **Approximate spend:** Phase 1 traces ~$21 + teacher eval $4.49 + GPU ~$12; recipe (a) SFT + eval ~$13 (reusing traces and replay pool); full-CoT additional 562 traces $17.02 + GPU ~$16; Phase 2 GRPO (`run-grpo.toml`): GPU ~$43 (SFT $6.75, probe $11, GRPO pilot $1.90, GRPO $6.30, merges ~$0.60, evaluations ~$16) + teacher eval $11.80.
