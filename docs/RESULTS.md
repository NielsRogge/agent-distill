# Consolidated results: Hugging Face Hub QA

One table for the students of [`hf-hub-qa`](../examples/hf-hub-qa/README.md) (the `hf` CLI) and
[`hf-hub-qa-mcp`](../examples/hf-hub-qa-mcp/README.md) (the HF MCP server). Every claim below comes with a paired test
on the same questions. All runs use `pi@1.6.0` and vLLM 0.34.0. The new numbers in this re-check were run on
2026-12-03.

## Setups

- **Factual CLI:** all 377 `test` questions of `hf-hub-facts-v2`, 1 episode, first record per question, `hf` CLI
  (`huggingface_hub` 2.4.0).
- **Factual MCP (today):** the same 377 questions, 1 episode, against the live HF MCP server, version **0.5.3**
  (the published MCP numbers used 0.4.39). These runs were made on one day with `[eval] allow_mcp_drift = true`, and
  each record stores `live_server_version`.
- **Open-ended:** the reliable setup of
  [#43](../examples/hf-hub-qa/README.md#reliable-open-ended-evaluation-judge-noise-a-held-out-test-split-and-repeated-episodes-run-repeated-judgedtoml):
  51 `seed` plus 153 held-out `test` questions of `hf-hub-questions`, 2 episodes per question, Gemini judge, 600 s,
  20 calls. The score is the mean per-question pass rate with a 95% bootstrap CI over questions
  (`agent_distill.stats`, `examples/hf-hub-qa/analyze_repeated.py`).
- **Paired tests:**
  - Factual (1 episode): wins / losses and the exact McNemar `p`.
  - Open-ended: the difference in expected questions, wins / losses, and the sign-flip permutation `p`.

## Consolidated table

| Model | Factual CLI (377) | Factual MCP, server 0.5.3 (377) | Open-ended, mean [95% CI] (204) | Cost to train | Serving |
| --- | ---: | ---: | ---: | --- | --- |
| GLM-5.3 (teacher) | 375 (99.5%) ¹ | 363 (96.3%) | not re-scored ² | — | API (Inference Providers) |
| Qwen3.5-4B base, thinking | 130/150 ³ | 330 (87.5%) | not re-scored ² | — | 1× A100 |
| Qwen3.5-4B recipe (a) | 145/150 ³ | **366 (97.1%)** | 0.549 [0.495, 0.603] | ~$7 SFT (H200), on ~$21 of shared GLM-5.3 traces | 1× A100 |
| Qwen3.5-4B F2 (mixed grounded, GLM-5.3 open-ended traces) | 366 (97.1%) ¹ | — | 0.632 [0.574, 0.689] ¹ | ~$10.5 SFT + $14.2 open-ended traces | 1× A100 |
| **Qwen3.5-4B mixed grounded, 397B open-ended traces, seed 0** | 366 (97.1%) ¹ | — | **0.755 [0.708, 0.799]** ¹ | $10.7 SFT (H200) + $12.5 traces and rewrite | 1× A100 |
| **… same recipe, training seed 1** | **367 (97.3%)** | — | **0.762 [0.713, 0.806]** | $10.5 SFT (H200), same traces | 1× A100 |
| Qwen3.5-4B base, thinking (re-run; served as #54's `grpo-merged`) ⁵ | 314 (83.3%) | — | 0.642 [0.591, 0.694] | — | 1× A100 |
| Qwen3.5-4B mixed-pool GRPO from #44 (fixed merge) ⁶ | 364 (96.6%) | — | 0.787 [0.740, 0.828] | $10.6 GRPO (H200) + $7 judge, on a $9 probe | 1× A100 |
| LFM3-1.7B base, thinking | 330 (87.5%) ¹ | — | 0.382 [0.328, 0.439] | — | 1× L4 |
| LFM3-1.7B recipe (a) | 366 (97.1%) ¹ | 358 (95.0%) ⁴ | 0.159 [0.118, 0.201] | $5.5 SFT (L4), on the shared GLM-5.3 traces | 1× L4 |
| Inkling-2-Mini (8k context), base | 363 (96.3%) ¹ | 365 (96.8%) | not re-scored ² | — | 1× RTX PRO 6000 |

¹ Published run from an earlier day, not re-run. These are the CLI teacher's 377-row run in
`qwen35-4b-hf-hub-qa-v2-glm-53-pi-160-grpo-eval` and the student CLI evaluations listed in the example READMEs. F2
and the seed-0 397B-trace student were scored open-ended in #43 on 2026-12-02. All other open-ended rows ran on
2026-12-03.
² Not re-scored, to stay within the $80 budget: the Qwen base, GLM-5.3 and Inkling on the reliable open-ended setup,
and LFM3's grounded mixed SFT (Step 1). Their earlier numbers on the 51 seed questions alone are in the READMEs. At
that size only differences of about 10 questions can be detected.
³ Only `test[:150]` has CLI records for the Qwen base and recipe (a). Paired CLI tests for them use those 150 rows.
⁵ 2026-12-05. Published in #54 as "mixed-pool GRPO from #44", but the merge stage had dropped both adapters, so the
evaluated checkpoint is byte-identical to the untrained Qwen3.5-4B. The row is the base's first full-377 factual CLI
run (127/150 on `test[:150]`, against the earlier 130/150, p = 0.68) and a second open-ended base run (vs `base` 0.627:
+3 of 204, p = 0.70). See [the merge-stage bug](../examples/hf-hub-qa/README.md#merge-stage-bug-recipe-a-adapters-merged-as-the-untrained-base).
⁶ 2026-12-06, `run-mixed-27b-grpo-v2.toml`: GRPO from the real #44 on a 1:1 factual / open-ended probe pool, with
KL to #44. It is level with #44 on both setups: open-ended 0 of 204 (32 / 36, p = 1.0), factual 8 / 9 (p = 1.0). It
makes fewer factual calls (2.72 against 3.26, no call-limit failures).
⁴ The MCP-trained LFM3 adapter (`lfm3-17b-think-sft-hf-hub-qa-mcp-v2-glm-53-pi-160-lora`). On CLI it is the CLI-trained
adapter.

Agent noise is the share of questions on which a model's two open-ended episodes disagree:
- 397B-trace student: 29% at seed 0, 27% at seed 1;
- F2: 25%;
- Qwen recipe (a): 35%;
- LFM3 base: 29%;
- LFM3 recipe (a): 16%. Its noise is low because it fails most questions both times.

## Claims

### (a) Recipe (a) beats action-only SFT and the thinking base, and matches the teacher on factual questions — **confirmed**

| Comparison (recipe (a) vs …) | Factual MCP, server 0.5.3 (today) | Factual MCP, server 0.4.39 (published) | Factual CLI (`test[:150]`) |
| --- | --- | --- | --- |
| Thinking base | **+36, 42 / 6, p < 1e-6** | +34, 39 / 5, p = 1.4e-7 | +15, 18 / 3, p = 0.0015 |
| Action-only SFT (thinking off) | not re-run | +63, 66 / 3, p = 1.9e-16 | +28, 31 / 3, p = 7.7e-7 |
| GLM-5.3 teacher | +3, 8 / 5, p = 0.58 | +7, 13 / 6, p = 0.17 | −3, 1 / 4, p = 0.38 |

On today's server, recipe (a) scores 366/377 against 370/377 on 0.4.39 and ties the teacher run on the same day. The
action-only comparisons are from the published runs only.

### (b) Training on the teacher's full reasoning hurts on MCP — **confirmed** (published data, not re-run)

Variant (c) supervises the teacher's thought (`--think-target native --keep-reasoning`). It differs from recipe (a)
in nothing else. Server 0.4.39, 377 questions:

| Comparison | Result |
| --- | --- |
| (c) vs recipe (a) | 333 vs 370: 5 / 42, p = 2.5e-8 |
| (c) vs thinking base | 333 vs 336: 38 / 41, p = 0.82 |
| (c) vs teacher (first record) | 333 vs 363: 6 / 36, p = 2.8e-6 |

All 35 timeouts of (c) end inside a long think block that re-checks tool output. On CLI the curated full-CoT student
(`run-think-fullcot.toml`) is not comparable: it also changes the data volume, the curation and the schedule. So the
claim holds for MCP and is untested on CLI.

### (c) Small students (4B, 1.7B) match the teacher on factual questions — **weakened**: they match on MCP, and are close but measurably behind on CLI

| Comparison | Factual MCP, server 0.5.3 (same day) | Factual CLI (377, teacher from an earlier day) |
| --- | --- | --- |
| Qwen3.5-4B recipe (a) vs GLM-5.3 | +3, 8 / 5, p = 0.58 | (150 rows) −3, 1 / 4, p = 0.38 |
| LFM3-1.7B recipe (a) vs GLM-5.3 | −5, 8 / 13, p = 0.38 | **−9, 2 / 11, p = 0.023** |
| 4B 397B-trace student vs GLM-5.3 | — | **−9, 1 / 10, p = 0.012** (seed 0); **−8, 2 / 10, p = 0.039** (seed 1) |
| Inkling-2-Mini base vs GLM-5.3 | +2, 10 / 8, p = 0.81 | **−12, 2 / 14, p = 0.004** |

- On MCP, every small student is statistically level with the teacher on the same day: 1.7B LFM3 358, 4B Qwen 366,
  teacher 363.
- On the full 377 CLI questions, the teacher's 375/377 (99.5%) is significantly ahead of every student measured on all
  377 rows, all at 363–367 (96–97%). The gap is 2–3 points, or 8–12 questions.
- Earlier "matches the teacher" statements on CLI came from `test[:150]`, where the teacher scored 148/150 and
  differences of 3–5 questions are not significant.
- The CLI teacher run is from an earlier day than the students' runs. Live Hub drift was negligible on the open-ended
  references, but a same-day CLI teacher run would settle it.

### (d) Factual scores overstate open-ended ability, and factual-only training can hurt open-ended — **confirmed for LFM3-1.7B; for Qwen3.5-4B the training effect is untested**

| Comparison (open-ended, 204 questions, 2 episodes) | Result |
| --- | --- |
| LFM3 recipe (a) vs LFM3 base | **−45.5, 12 / 84, p < 0.001** (0.159 vs 0.382) |
| Qwen recipe (a) vs LFM3 recipe (a) | +79.5, 119 / 6, p < 0.001 |
| Qwen recipe (a) vs LFM3 base | +34, 80 / 29, p < 0.001 |

- **Overstatement:** LFM3 recipe (a) answers 97% of factual questions on CLI and 95% on MCP, level with Qwen recipe
  (a) on MCP (−8, 6 / 14, p = 0.12). On open-ended questions it passes 16%, against Qwen recipe (a)'s 55%.
- **Factual-only training hurts:** the same SFT that lifts LFM3 by 36 factual questions (43 / 7, p < 1e-6) drops it
  from 38% to 16% open-ended.
- **Qwen:** the Qwen thinking base was not re-scored on this setup (budget), so it is untested whether recipe (a) hurts
  Qwen open-ended. On the 51 seed questions alone, recipe (a) scored 33 and the base 31, which is not distinguishable.
- **Open-ended traces help:** both students trained on mixed traces (F2 and the 397B-trace student) are far ahead of
  recipe (a), at the same factual CLI score (+17 and +42 of 204, p = 0.003 and p < 0.001). So factual-only training
  leaves open-ended ability on the table for Qwen too.

### (e) Grounded 397B open-ended traces beat GLM-5.3's — **confirmed** (and reproduced at a second training seed)

| Comparison (open-ended) | Seed (51) | Test (153) | All (204) |
| --- | --- | --- | --- |
| 397B-trace student, seed 0 vs F2 | +4.0, 15 / 8, p = 0.26 | **+21.0, 52 / 23, p < 0.001** | **+25.0, 67 / 31, p < 0.001** |
| 397B-trace student, seed 1 vs F2 | +5.5, 19 / 7, p = 0.12 | **+21.0, 50 / 23, p < 0.001** | **+26.5, 69 / 30, p < 0.001** |

F2 and the seed-0 student ran on 2026-12-02, the seed-1 student on 2026-12-03. On factual CLI the gain costs nothing:
366 and 367 against F2's 366.

### (f) Results hold across training seeds — **confirmed for the 397B-trace recipe**

The 397B-trace recipe was retrained with `--seed 1`. The seed changes the trace order, the replay interleaving and the
LoRA initialisation. The traces and hyperparameters are unchanged. Held-out drift was 2.45e-3 nats/token, against
2.51e-3 at seed 0.

| Seed 1 vs seed 0 | Result |
| --- | --- |
| Factual CLI (377) | 367 vs 366: 6 / 5, p = 1.0 |
| Open-ended, seed split (51) | 0.804 vs 0.775: +1.5, 9 / 7, p = 0.69 |
| Open-ended, test split (153) | 0.748 vs 0.748: 0.0, 29 / 30, p = 1.0 |
| Open-ended, all (204) | 0.762 vs 0.755: +1.5 [95% CI of the per-question difference −0.04, +0.05], 38 / 37, p = 0.84 |

- **Factual CLI:** the two seeds land within one question of each other.
- **Open-ended:** they are equal on the 153 held-out questions, at 114.5 expected passes each. The 95% CI of their
  difference, −0.04 to +0.05, excludes the 0.12 gain over F2, so seed-to-seed variation is much smaller than the effect
  of the recipe.
- **Detection limit:** this comparison can detect a seed difference of about 14 of 204 questions (80% power).
- **Gain over F2:** both seeds beat F2 by about the same margin, +25 and +26.5.

The brief also asked for a second seed of recipe (a) on MCP. It was dropped to stay within the budget, so seed
robustness is shown for one recipe only.

## Caveats

- **Different days.** Same-day comparisons:
  - all MCP numbers (2026-12-03);
  - LFM3, Qwen recipe (a) and the seed-1 student open-ended (2026-12-03);
  - F2 and the seed-0 397B-trace student open-ended (2026-12-02).

  Comparisons across those two open-ended days rely on #43's finding that Hub drift is negligible next to agent
  sampling. Qwen recipe (a)'s first open-ended episode is from 2026-12-02 and its second from 2026-12-03.
- **The MCP server changed** from 0.4.39 to 0.5.3 since the published MCP numbers. Today's teacher (363) matches its
  published first record, the thinking base drops from 336 to 330 and recipe (a) from 370 to 366.
- **Judge.** The open-ended judge is unseeded Gemini (see #43). Judge disagreement is about 2.6% of decidable
  episodes, far below the agent noise above.
- **Not re-scored:** the Qwen base, GLM-5.3 and Inkling open-ended; LFM3 Step 1 open-ended; and a second seed of
  recipe (a) on MCP.

## Data

All datasets are public and listed in their family collection.

**Open-ended, 2 episodes per question.** [Hub QA · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/hub-qa-qwen35-6b0a9ec11b5ead9f4c863b08):
- [Qwen students](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-hf-hub-qa-judged-repeated-pi-160-eval)
  (labels `f2`, `mixed-397b`, `mixed-397b-seed1`, `recipe-a`);
- [LFM3](https://huggingface.co/datasets/agent-distillation-hf/lfm3-17b-think-hf-hub-qa-judged-repeated-pi-160-eval)
  (labels `base-think`, `recipe-a`), in [Hub QA · LFM3](https://huggingface.co/collections/agent-distillation-hf/hub-qa-lfm3-6b0a9eca04b0c6fbf2d136bd).

**Factual MCP, server 0.5.3:**
- [Qwen3.5-4B](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-hf-hub-qa-mcp-consolidated-pi-160-eval);
- [LFM3](https://huggingface.co/datasets/agent-distillation-hf/lfm3-17b-think-hf-hub-qa-mcp-consolidated-pi-160-eval);
- [Inkling-2-Mini](https://huggingface.co/datasets/agent-distillation-hf/inkling-2-mini-8k-hf-hub-qa-mcp-consolidated-pi-160-eval);
- [GLM-5.3](https://huggingface.co/datasets/agent-distillation-hf/glm-53-hf-hub-qa-mcp-consolidated-pi-160-eval), in
  the [Hugging Face Hub QA](https://huggingface.co/collections/agent-distillation-hf/hugging-face-hub-qa-6b0a9ec0b0d291cc23d3e865)
  collection.

**Seed 1:**
- [LoRA adapter](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-397b-hf-hub-qa-v2-pi-160-seed1-lora);
- [factual CLI eval](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-397b-hf-hub-qa-v2-pi-160-seed1-eval).

## Reproducing

```bash
# open-ended, 2 episodes per question (one job per model and split; reruns resume unfinished attempts)
distill run examples/hf-hub-qa/run-repeated-judged-lfm3.toml
distill run examples/hf-hub-qa/run-repeated-judged.toml \
    --eval-model recipe-a=Qwen/Qwen3.5-4B+agent-distillation-hf/qwen35-4b-think-cfx-a-hf-hub-qa-v2-glm-53-pi-160-lora \
    --eval-model mixed-397b-seed1=Qwen/Qwen3.5-4B+agent-distillation-hf/qwen35-4b-think-cfx-a-mixed-grounded-397b-hf-hub-qa-v2-pi-160-seed1-lora
# second training seed: SFT + factual CLI eval
distill run examples/hf-hub-qa/run-think-mixed-grounded-397b-seed1.toml --stages sft,eval
# factual MCP on today's server
for m in qwen lfm3 inkling-8k teacher; do distill run examples/hf-hub-qa-mcp/run-consolidated-$m.toml --stages eval; done
# paired tests (factual: --attempts 1 on the test split; a label may name another dataset as label@org/dataset)
uv run --extra hub python examples/hf-hub-qa/analyze_repeated.py \
    --dataset agent-distillation-hf/qwen35-4b-think-hf-hub-qa-judged-repeated-pi-160-eval \
    --labels mixed-397b-seed1 mixed-397b f2 recipe-a \
    base-think@agent-distillation-hf/lfm3-17b-think-hf-hub-qa-judged-repeated-pi-160-eval \
    recipe-a@agent-distillation-hf/lfm3-17b-think-hf-hub-qa-judged-repeated-pi-160-eval
uv run --extra hub python examples/hf-hub-qa/analyze_repeated.py --splits test --attempts 1 \
    --dataset agent-distillation-hf/qwen35-4b-think-hf-hub-qa-mcp-consolidated-pi-160-eval \
    --labels recipe-a base-think teacher@agent-distillation-hf/glm-53-hf-hub-qa-mcp-consolidated-pi-160-eval
```

Spend for this re-check: about $75 of the $80 budget.
- GPU: about $49.
  - A100 evaluations: 12.2 h, $30.5.
  - Seed-1 SFT: 2.1 h on H200, $10.5.
  - LFM3 on L4: 5.8 h, $4.6.
  - Inkling on RTX PRO 6000: 1.3 h, $3.7.
- Gemini judge: at most $23 (about 1,440 open-ended episodes, smoke tests included).
- GLM-5.3 Inference Providers calls for the MCP teacher run: an estimated $3–5.
