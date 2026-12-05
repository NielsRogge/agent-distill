# paper-urls: arXiv paper URL extraction

Given an arXiv paper, find its official GitHub repository and project page. This example ports [url-extraction](https://github.com/NielsRogge/url-extraction) (commit `9fb9a39`) into `agent-distill` to verify exact scoring and evaluation parity ([docs/DESIGN.md](../../docs/DESIGN.md#9-example-1-paper-urls-parity-with-url-extraction)).

## Parity with `url-extraction`

| Tier | Check | Status |
| --- | --- | --- |
| 1 | Rescore every published `url-extraction` record with both scorers (answer, per-field verification, completeness, pass, GRPO reward) | **Passed** — 7,241 episodes across 35 files / 7 repos, **0 differences** |
| 2 | Re-evaluate Qwen3.5-9B base and `qwen35-9b-url-agent-grpo-merged-kimi` in `opencode@1.2.4` within ±5 pts of 75.0% / 82.1% | **Passed** — mean of 3 runs: **79.8% (+4.8)** / **86.1% (+4.0)**; GRPO beats base 27–5 paired (`p = 0.0001`) |
| 3 | `opencode@2.3.2` cross-check against `url-extraction` V2 models | Pending V2 publication (base smoke test completed) |
| 4 | Full end-to-end distillation re-run | Planned |

### Tier 2 evaluation results (`opencode@1.2.4`)

Three independent runs per model on 42 fully scoreable test papers (84 fields; 180 s, 15 tool calls, concurrency 8, vLLM 0.34.0, `workspace_prefix = "url-eval-"`):

| Model | Run 1 | Run 2 | Run 3 | Mean ± SD | `url-extraction` ref |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B (base) | 79.8% | 81.0% | 78.6% | 79.8 ± 1.2% | 75.0% |
| Qwen3.5-9B (SFT + GRPO, Kimi traces) | 82.1% | 86.9% | 89.3% | **86.1 ± 3.6%** | 82.1% |

On paired papers across all 3 runs, GRPO alone passed 27 vs. base alone 5 (two-sided sign test `p = 0.0001`), and scored more correct fields on 23 papers vs. 9. Both models sit near the top of the ±5-point band because this serving stack scores slightly higher than `url-extraction`'s unpinned one. These runs were served with vLLM 0.34.0, the job image's (their job logs; this README said 0.33.0, the profile's pin at the time, which the eval stage did not yet enforce, see PR #39); the Qwen3.5 profiles now pin 0.34.0.

## GLM-5.3 distillation on `test_hard` (December 2026)

GLM-5.3 as the teacher for three students, all in `opencode@1.2.4` (the harness of every published `url-extraction` result), on [`paper-url-extraction-v2`](https://huggingface.co/datasets/nielsr/paper-url-extraction-v2) (`task_v2.py`): one trace set on v2's train split, SFT, a difficulty probe and GRPO v3 (probe-qualified rows, tier 7 excluded, tiers 0 and 2–6 drawn twice). The primary benchmark is `test_hard`: 175 papers stratified by difficulty tier, 269 verified fields, every paper with a verified field scored (url-extraction's `--eval-include-partial`), 180 s and 15 tool calls per episode. The reference is `url-extraction`'s GLM-5.2 → Qwen3.5-4B (`EXPERIMENT_glm52_qwen35-4b.md`, GRPO v3), whose two students are re-run here under the same settings; the SFT + GRPO v3 student reproduces its published 78.1% / 4.4 calls exactly.

| Arm | Config | Student serving | SFT recipe |
|---|---|---|---|
| Qwen3.5-4B, url-extraction style | `run-qwen35-4b-v2-glm53.toml` | `qwen3.5-4b`: thinking on, **no** reasoning parser (as url-extraction served it; reasoning leaks are counted, not stopped) | action-only, 1 epoch |
| Qwen3.5-4B, thinking | `run-qwen35-4b-think-v2-glm53.toml` | `qwen3.5-4b-think`: thinking on, `qwen3` reasoning parser | recipe (a): empty think, stripped text, KL replay, 8 passes |
| LFM3-1.7B | `run-lfm3-17b-v2-glm53.toml` | `lfm3-1.7b`: thinking on, `qwen3` reasoning parser | recipe (a), 8 passes |
| LFM3-1.7B, full-length GRPO | `run-lfm3-17b-v2-glm53-grpo150.toml` | as above | the row above's SFT merge, GRPO only |

Teacher traces: `run-glm53-v2-teacher.toml`. v1 test/validation extras (42 + 50 fully scoreable papers, url-extraction README's tables): `run-glm53-teacher.toml`, `run-qwen35-4b-glm53.toml`, `run-lfm3-17b-glm53.toml`. Tables and paired tests: `analyze_glm53.py`.

### Results on `test_hard`

Field accuracy (95% paper-level bootstrap interval), papers with every field correct, and mean tool calls:

| Model | Field accuracy | Exact (of 175) | Tool calls |
|---|---:|---:|---:|
| GLM-5.3 teacher | 74.7% (67.7–81.8) | 123 | 10.8 |
| GLM-5.3 teacher, quoted URLs unquoted (diagnostic, see below) | 85.1% (78.8–91.4) | 139 | 10.8 |
| GLM-5.2 teacher (url-extraction, published) | 81.8% | – | 7.3 |
| **Qwen3.5-4B** | | | |
| base, url-extraction serving (thinking on, no parser) | 64.7% (57.2–72.1) | 103 | 11.7 |
| base, thinking off (`qwen3.5-4b-nothink`) | 63.2% (55.4–71.0) | 93 | 11.9 |
| base, thinking on with reasoning parser (`qwen3.5-4b-think`) | 81.4% (74.3–88.1) | 135 | 9.4 |
| GLM-5.2 SFT v2 (url-extraction, re-run) | 76.2% (68.8–83.3) | 120 | 6.8 |
| GLM-5.2 SFT v2 + GRPO v3 (url-extraction, re-run) | 78.1% (71.7–84.4) | 122 | 4.4 |
| GLM-5.3 SFT, url-extraction style | 66.5% (59.1–74.0) | 103 | 8.0 |
| GLM-5.3 SFT + GRPO, url-extraction style | 72.9% (66.5–79.6) | 107 | 4.6 |
| GLM-5.3 SFT, thinking (recipe (a)) | 63.6% (55.4–71.7) | 102 | 8.0 |
| **GLM-5.3 SFT + GRPO, thinking (recipe (a))** | **81.8% (75.1–88.5)** | 131 | 9.3 |
| **LFM3-1.7B** | | | |
| base | 49.1% (40.9–57.2) | 74 | 8.5 |
| GLM-5.3 SFT (recipe (a)) | 68.0% (60.2–75.8) | 107 | 6.5 |
| GLM-5.3 SFT + GRPO (recipe (a)), 35 steps | 68.8% (61.0–76.6) | 111 | 6.4 |
| **GLM-5.3 SFT + GRPO (recipe (a)), 150 steps** | **72.5% (65.4–79.6)** | 116 | 5.3 |

Paired tests on the same 175 papers: difference in correct fields per paper (paired bootstrap 95% interval, two-sided sign-flip permutation p), and exact McNemar on papers with every field correct.

| A vs B | Field accuracy A / B | Δ fields per paper (95% CI) | Permutation p | Exact A-only / B-only (McNemar p) |
|---|---:|---:|---:|---:|
| Qwen base: thinking + parser vs thinking off | 81.4% / 63.2% | +0.28 (+0.17 to +0.39) | 5e-5 | 52 / 10 (6e-8) |
| Qwen base: url-extraction serving vs thinking off | 64.7% / 63.2% | +0.02 (−0.10 to +0.15) | 0.80 | 35 / 25 (0.25) |
| url-extraction-style arm: SFT vs base | 66.5% / 64.7% | +0.03 (−0.10 to +0.15) | 0.72 | 35 / 35 (1) |
| url-extraction-style arm: SFT + GRPO vs base | 72.9% / 64.7% | +0.13 (+0.02 to +0.23) | 0.03 | 31 / 27 (0.69) |
| url-extraction-style arm: SFT + GRPO vs GLM-5.2 SFT + GRPO v3 | 72.9% / 78.1% | −0.08 (−0.16 to 0.00) | 0.07 | 13 / 28 (0.03) |
| thinking arm: SFT vs base-think | 63.6% / 81.4% | −0.27 (−0.38 to −0.17) | 5e-5 | 10 / 43 (6e-6) |
| thinking arm: SFT + GRPO vs base-think | 81.8% / 81.4% | +0.01 (−0.07 to +0.09) | 1.0 | 13 / 17 (0.59) |
| **thinking arm vs url-extraction-style arm, both SFT + GRPO** | 81.8% / 72.9% | +0.14 (+0.05 to +0.22) | 0.004 | 38 / 14 (0.001) |
| thinking arm vs url-extraction-style arm, both SFT | 63.6% / 66.5% | −0.05 (−0.18 to +0.09) | 0.55 | 34 / 35 (1) |
| thinking arm SFT + GRPO vs GLM-5.2 SFT + GRPO v3 | 81.8% / 78.1% | +0.06 (−0.03 to +0.15) | 0.27 | 28 / 19 (0.24) |
| thinking arm SFT + GRPO vs GLM-5.3 teacher | 81.8% / 74.7% | +0.11 (+0.01 to +0.21) | 0.04 | 26 / 18 (0.29) |
| LFM3: SFT vs base | 68.0% / 49.1% | +0.29 (+0.18 to +0.40) | 5e-5 | 45 / 12 (1e-5) |
| LFM3: SFT + GRPO vs base | 68.8% / 49.1% | +0.30 (+0.20 to +0.41) | 5e-5 | 46 / 9 (4e-7) |
| LFM3: SFT + GRPO vs SFT | 68.8% / 68.0% | +0.01 (−0.09 to +0.11) | 0.91 | 24 / 20 (0.65) |
| LFM3 SFT + GRPO vs GLM-5.2 SFT + GRPO v3 (4B) | 68.8% / 78.1% | −0.14 (−0.25 to −0.03) | 0.01 | 22 / 33 (0.18) |
| LFM3: SFT + GRPO 150 steps vs base | 72.5% / 49.1% | +0.36 (+0.25 to +0.47) | 5e-5 | 56 / 14 (4e-7) |
| LFM3: SFT + GRPO 150 steps vs SFT | 72.5% / 68.0% | +0.07 (−0.03 to +0.17) | 0.22 | 29 / 20 (0.25) |
| LFM3: SFT + GRPO 150 steps vs 35 steps | 72.5% / 68.8% | +0.06 (−0.04 to +0.15) | 0.29 | 26 / 21 (0.56) |
| LFM3 SFT + GRPO 150 steps vs GLM-5.2 SFT + GRPO v3 (4B) | 72.5% / 78.1% | −0.09 (−0.18 to +0.01) | 0.11 | 21 / 27 (0.47) |
| GLM-5.3 teacher, unquoted (diagnostic) vs GLM-5.2 SFT + GRPO v3 | 85.1% / 78.1% | +0.11 (+0.03 to +0.19) | 0.02 | 33 / 16 (0.02) |

### v1 test / validation (extras)

The first 50 fully scoreable rows of test and validation (42 + 50 papers, 184 fields), as `url-extraction`'s README tables; pooled over both splits:

| Model | Test | Validation | Pooled (95% CI) | Tool calls (pooled) |
|---|---:|---:|---:|---:|
| GLM-5.3 teacher | 63.1% | 61.0% | 62.0% (52.7–70.7) | 5.5 |
| GLM-5.3 teacher, unquoted (diagnostic) | 86.9% | 88.0% | 87.5% (82.1–92.4) | 5.5 |
| Qwen3.5-4B base (url-extraction serving) | 66.7% | 77.0% | 72.3% (65.2–79.3) | 7.2 |
| GLM-5.2 SFT v2 (url-extraction, re-run) | 81.0% | 88.0% | 84.8% (78.8–90.2) | 4.6 |
| GLM-5.2 SFT v2 + GRPO v2 (url-extraction, re-run) | 78.6% | 87.0% | 83.2% (76.6–89.1) | 3.1 |
| GLM-5.3 SFT, url-extraction style | 84.5% | 85.0% | 84.8% (79.3–89.7) | 4.0 |
| **GLM-5.3 SFT + GRPO, url-extraction style** | **89.3%** | **89.0%** | **89.1% (84.2–93.5)** | **3.2** |
| LFM3-1.7B base | 53.6% | 61.0% | 57.6% (49.5–66.3) | 6.9 |
| LFM3-1.7B GLM-5.3 SFT (recipe (a)) | 83.3% | 83.0% | 83.2% (77.2–88.6) | 4.0 |
| LFM3-1.7B GLM-5.3 SFT + GRPO | 78.6% | 85.0% | 82.1% (76.1–87.5) | 4.0 |

Pooled paired tests: url-extraction-style SFT + GRPO vs base +0.34 fields per paper (p = 1e-4; exact 23 / 0, McNemar p = 2e-7), vs its SFT +0.09 (p = 0.17), vs GLM-5.2 SFT v2 + GRPO v2 +0.12 (p = 0.11); LFM3 SFT vs base +0.51 (p = 5e-5; exact 27 / 2, p = 2e-6), vs GLM-5.2 SFT v2 −0.03 (p = 0.75); LFM3 SFT + GRPO vs base +0.49 (p = 5e-5), vs its SFT −0.02 (p = 0.85). The 89.1% pooled equals url-extraction's published GLM-5.2 SFT + GRPO (84.5% test, 93.0% validation).

### Findings

- **GLM-5.3 quotes its URLs.** In 628 of 2,929 trace episodes (21%), 19 of 175 `test_hard` episodes and 25 of 92 v1 episodes, GLM-5.3 submitted URL fields wrapped in quotes (`'"https://github.com/..."'`). The strict `URLFindings` schema (the url-extraction contract, kept for parity) refuses them, so those episodes count as unanswered and their traces are not accepted. The headline teacher numbers are strict; the "unquoted" rows rescore only those answers with the quotes stripped (`analyze_glm53.py --unquote`) and show what GLM-5.3 found: 85.1% on `test_hard`, ahead of GLM-5.2's 81.8%.
- **Serving decides most of the 4B's score.** Qwen3.5-4B with thinking on *and* the `qwen3` reasoning parser scores 81.4% on `test_hard` with no training, 17–18 points above the same weights served as url-extraction did (64.7%, reasoning leaked into 72 of 175 episodes' visible text) or with thinking off (63.2%). The profiles also differ in output tokens per turn (8,192 vs 1,024) and evaluation sampling, so the gap measures the serving setup as a whole, not thinking alone.
- **SFT on GLM-5.3 traces does not help on `test_hard`, GRPO does.** Both 4B SFTs land at the base of their serving mode or below (66.5%, 63.6%), while on v1 test/validation the same url-extraction-style SFT gains 12.5 points (84.8%). The accepted traces are mostly easy papers: tier 1 is 64% of them, and tier 0 (30 of `test_hard`'s papers) has 16 accepted traces out of 162 rows (10%). The thinking SFT also learned the teacher's long searches: 49 of 175 episodes time out (mean 115 s per episode, against 59 s for base-think). GRPO on the probe-qualified, hard-weighted pool recovers 6.4 points (url-extraction style, 4.6 tool calls) and 18.2 points (thinking, back to base-think).
- **Best student: Qwen3.5-4B thinking, SFT + GRPO, 81.8% on `test_hard`.** It beats the url-extraction-style arm trained on the same traces (p = 0.004) and the strict GLM-5.3 teacher (p = 0.04), and is level with url-extraction's GLM-5.2 student (78.1%, p = 0.27) and teacher (81.8%). It is not better than its own untrained base-think (81.4%, p = 1.0): on this benchmark the distillation recipe recovers what SFT took away rather than adding to the thinking model.
- **LFM3-1.7B gains most from SFT:** +19 points on `test_hard` (49.1% → 68.0%) and +25.6 on v1 (57.6% → 83.2%, level with the 4B GLM-5.2 SFT v2, p = 0.75). Its 35-step KL-anchored GRPO on a 397-row probe pool adds nothing measurable (68.8% on `test_hard`, +0.8 points over SFT, p = 0.91; 82.1% on v1, p = 0.85); with ~8 minutes per step on 2× A10G it saw 140 prompts, against 300 for the Qwen arms.
- **A full-length LFM3 GRPO helps, but not significantly.** 150 steps × 2 prompts × 8 generations (300 prompts, the Qwen arms' schedule), lr 2e-5, β 0.04, reach 72.5% on `test_hard`: +4.5 points over SFT (p = 0.22; exact 29 / 20, McNemar p = 0.25) and +3.7 over the 35-step run (p = 0.29). Tool calls drop from 6.5 to 5.3, timed-out episodes from 36 to 24 of 175 (mean 106 s → 88 s per episode), and passed episodes rise from 89 to 98. The gain is concentrated in tier 0, the tier the GLM-5.3 traces barely covered: 30% → 65% of its 40 fields (other tiers move within ±12 points either way). It is no longer distinguishable from url-extraction's 4B GLM-5.2 student (78.1%, p = 0.11), which the 35-step run trailed (p = 0.01). The training reward on the probe pool rose from 0.67 to 0.94 (25-step means) with KL to the SFT policy at ~0.01, so most of the training gain did not transfer to `test_hard`. See [LFM3-1.7B: full-length GRPO](#lfm3-17b-full-length-grpo).

### LFM3-1.7B: full-length GRPO

`run-lfm3-17b-v2-glm53-grpo150.toml` starts from the LFM3 SFT merge above and uses its difficulty probe (400 qualified rows, 397 outside tier 7, GRPO v3 tier weights). It writes to its own repos (`lfm3-17b-think-sft-grpo150-…`).

- **Backend.** TRL's tree-packed async GRPO still cannot pack LFM3's gated short-convolution layers, so this run uses the synchronous `simple` backend. Rollouts and updates take turns and never overlap, so vLLM (30% of memory) and the trainer share one RTX PRO 6000 (96 GB, $2.75/h). It ran 16 concurrent rollouts, one wave per step (`[grpo] flavor`, a new run-level override, with `--vllm-device 0 --train-device 0`).
- **Training tokens.** The 35-step run trained on sequences of up to 32,768 tokens, so long rollouts lost their whole chain. That run dropped 34% of the tokens it would have trained on, and a pilot at that limit dropped 30–55% per step. This run trains up to 65,536 tokens, the serving context, and dropped none.
- **Pilots.** 3 steps at 32,768 tokens took 203 s per step; 2 steps at 65,536 tokens took 154–369 s. The full run averaged 162 s per step (rollouts 28–202 s): 150 steps in 6.9 h, about $19. The pilots cost ~$1.30.
- **Training curve** (25-step means, steps 1–25 … 126–150): reward 0.67, 0.76, 0.84, 0.85, 0.83, 0.94; tool calls 6.4 → 4.9; KL 0.001 → 0.010. 297 of the 300 prompt groups had reward variance (a training signal).
- **Capture errors.** 56 rollouts hit a `UnicodeEncodeError` in OpenEnv's capture proxy: page text with a lone UTF-16 surrogate (`\ud835`, half of a mathematical alphanumeric symbol) could not be encoded as JSON. Each error probably ended its episode early. Every step still scored all 16 rollouts.

### Runs and cost

- Teacher: 2,772 v2 train rows, one attempt each (cut-short episodes rerun): 2,929 episodes, **1,271 accepted** (923 from v1 rows, 348 from the mined papers), $25.51 of GLM-5.3 spend via Inference Providers, billed to `huggingface`. A 20-row budget pilot accepted 15 for $0.11. A first v1 trace run (1,160 rows) was cancelled at ~16% when the plan moved to v2; its partial traces are private and unused.
- SFT: url-extraction style 80 steps (1 epoch) on one H200 (~4.4 h; 6 h timeout); recipe (a) 599 KL-replay updates (17 teacher + 3 replay samples, 8 passes), Qwen 4.5 h on one H200 (held-out drift 1.9e-3 nats/token), LFM3 2.5 h on one H200 (2.4e-3; one L4 ran ~2 min per update, too slow for its timeout).
- Probe: 600 train rows × 4 attempts per arm; qualified (solved 1–3 times): 348 (url-extraction style), 215 (thinking), 400 (LFM3).
- GRPO: Qwen arms 150 steps, lr 2e-5, on 2× H200 (TRL async); the thinking arm's 214-row pool is drawn ~1.4 times (`--allow-small-pool`). LFM3: the profile's synchronous `simple` backend with KL anchor (β 0.04, lr 1e-5) on 2× A10G, 35 steps × 4 prompts × 4 generations (as the Hub QA LFM3 GRPO; a 100-step run at ~8 min per step was cancelled at step 13). LFM3 full-length GRPO: 150 steps × 2 prompts × 8 generations, lr 2e-5, β 0.04, up to 65,536 training tokens, on one RTX PRO 6000 (6.9 h, ~$19 plus ~$1.30 of pilots); merge and `test_hard` evaluation on L4 (~$0.55).

### Artifacts

All in `agent-distillation-hf`. Models are public; evaluation datasets are published after the credential scan; raw harness logs and code snapshots stay private.

- Teacher traces (URL extraction collection): [`paper-urls-v2-glm-53-opencode-124-traces`](https://huggingface.co/datasets/agent-distillation-hf/paper-urls-v2-glm-53-opencode-124-traces); teacher evaluations: [`paper-urls-v2-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/paper-urls-v2-glm-53-opencode-124-eval) (`test_hard`), [`paper-urls-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/paper-urls-glm-53-opencode-124-eval) (v1 test/validation).
- Qwen3.5-4B, url-extraction style ([URL extraction · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/url-extraction-qwen35-6b0a9ecc13450a8df1855048)): [`-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-opencode-124-lora), [`-sft-merged`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-opencode-124-sft-merged), [`-grpo-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-opencode-124-grpo-lora), [`-grpo-merged`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-opencode-124-grpo-merged); evaluations [`qwen35-4b-paper-urls-v2-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-opencode-124-eval) (`test_hard`, with the GLM-5.2 students' re-runs and the probe) and [`qwen35-4b-paper-urls-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-paper-urls-glm-53-opencode-124-eval) (v1).
- Qwen3.5-4B, thinking (URL extraction · Qwen3.5): [`-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-lora), [`-sft-merged`](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-sft-merged), [`-grpo-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-grpo-lora), [`-grpo-merged`](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-grpo-merged); evaluations [`qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-eval) (base-think, base-nothink, SFT, SFT + GRPO, probe).
- LFM3-1.7B ([URL extraction · LFM3](https://huggingface.co/collections/agent-distillation-hf/url-extraction-lfm3-6b12e0a720b3495ae8bed7c8), new): [`-lora`](https://huggingface.co/agent-distillation-hf/lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-lora), [`-sft-merged`](https://huggingface.co/agent-distillation-hf/lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-sft-merged), [`-grpo-lora`](https://huggingface.co/agent-distillation-hf/lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-grpo-lora), [`-grpo-merged`](https://huggingface.co/agent-distillation-hf/lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-grpo-merged); evaluations [`lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/lfm3-17b-think-sft-paper-urls-v2-glm-53-opencode-124-eval) (`test_hard`, probe) and [`lfm3-17b-think-sft-paper-urls-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/lfm3-17b-think-sft-paper-urls-glm-53-opencode-124-eval) (v1). Full-length GRPO: [`-grpo150-…-grpo-lora`](https://huggingface.co/agent-distillation-hf/lfm3-17b-think-sft-grpo150-paper-urls-v2-glm-53-opencode-124-grpo-lora) (with `metrics.jsonl`), [`-grpo150-…-grpo-merged`](https://huggingface.co/agent-distillation-hf/lfm3-17b-think-sft-grpo150-paper-urls-v2-glm-53-opencode-124-grpo-merged), evaluation [`lfm3-17b-think-sft-grpo150-paper-urls-v2-glm-53-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/lfm3-17b-think-sft-grpo150-paper-urls-v2-glm-53-opencode-124-eval) (`test_hard`).

## Task and rubrics

| File | Role |
| --- | --- |
| `task_v2.py` | The same task on `paper-url-extraction-v2` (`test_hard`, every paper with a verified field scored) |
| `task.py` | `Task` definition (prompts, `URLFindings` schema, dataset, 180 s / 15-call limits) |
| `schema.py` | `URLFindings` Pydantic model (strict `^https?://` URLs, normalized null handling) |
| `rubrics.py` | URL correctness, research protocol, shortcut guard (`train_only`), and tool-efficiency bonus |
| `system_prompt.txt` | Exact `url-extraction` prompt for OpenCode 1.2.4 (`system_prompt_v2.txt` for 2.3.2) |
| `analyze_glm53.py` | Field accuracy, tool calls and paired tests of the GLM-5.3 runs (`--unquote`: the teacher's quoted-URL diagnostic) |
| `parity/tier1.py`, `tier2.py` | Automated Tier 1 and Tier 2 parity checks |
| `parity/make_fixture.py` | Generates `tests/fixtures/paper_urls_published.jsonl` (12 real records checked in CI) |

### Reward and pass criterion

```text
reward = bonus_if(tool_efficiency, penalize(protocol, 0.5, gate(no_shortcut, url_correctness)), when reward >= 1)
passed = all_fields_correct and protocol
```

- **`url_correctness`:** fraction of verified requested fields (`gold`, `silver`, `verified_null`) matching canonical URLs / aliases; rows without verified fields are unscorable.
- **`protocol`:** answer present, research protocol followed (metadata checked, paper read when unresolved, no project-page fetch after GitHub URL is found, no masked `hf papers` exit status), and tool-call limit not hit.
- **`no_shortcut` (`train_only`):** looking up labels on the Hub scores 0 during RL; evaluation scores the answer and reports violations.
- **`tool_efficiency` (metric):** `0.1 * (1 - tool_calls / 15)`, added only when a fully correct episode passes protocol.

## Running it

```bash
# Tier 2 evaluation in OpenCode 1.2.4
uv run distill run examples/paper-urls/run.toml --stages eval --dry-run

# End-to-end smoke run in OpenCode 2.3.2 (traces -> sft -> merge -> probe -> grpo -> eval)
uv run distill run examples/paper-urls/run-smoke.toml --dry-run

# Base smoke evaluation in OpenCode 2.3.2
uv run distill run examples/paper-urls/run-opencode2.toml --stages eval --dry-run

# Rescore published records locally (CPU only)
uv run --extra hub distill rescore --task examples/paper-urls --repo nielsr/qwen35-9b-url-agent-eval

# Run full Tier 1 parity against url-extraction (~1.1 GB download, CPU only)
git clone https://github.com/NielsRogge/url-extraction ../url-extraction
uv run --extra hub --with httpx python examples/paper-urls/parity/tier1.py --url-extraction ../url-extraction
```

## Key findings

- **Memorized `workdir` stall (OpenCode 1.2.4):** early Tier 2 repeats showed the GRPO model stalling until timeout by passing `"workdir": "/tmp/url-traces-<random>"` (memorized from training workspaces), which hangs OpenCode 1.2.4 silently. Setting `workspace_prefix = "url-eval-"` eliminated all stalls; `agent_distill` also enables `harnesses/opencode_plugins/workdir-guard.js` by default to fail missing-`workdir` calls cleanly (disabled during parity runs).
- **Harnesses are not interchangeable (`opencode@2.3.2`):** a 6-paper base smoke test in OpenCode 2.3.2 got 5/6 URLs right, but only 1/6 followed protocol and 8/33 calls invented nonexistent tools (vs. 0/189 in 1.2.4). The 2.3.2 adapter now isolates each episode in its own server, workspace, and XDG directories to prevent cross-episode interference.
- **CI parity fixture:** `tests/test_parity_fixture.py` checks 12 real published records covering every outcome (`passed`, wrong field, incomplete, no answer, call limit, limits 15/20, and `test_hard`) on every push.

## Datasets and collections

- Labels: [`nielsr/paper-url-extraction-v1`](https://huggingface.co/datasets/nielsr/paper-url-extraction-v1), `nielsr/paper-url-extraction-v1-validated`, and `nielsr/paper-url-extraction-v2` (`test_hard`). <!-- pragma: allowlist secret -->
- `url-extraction` artifacts: [paper URL agent collection](https://huggingface.co/collections/nielsr/paper-url-agent-frontier-to-small-distillation-6b01c8378db0ff55d524014e). <!-- pragma: allowlist secret -->
- `agent-distill` evaluations: [agent-distillation collection](https://huggingface.co/collections/agent-distillation-hf/agent-distillation-6b09e6966000e7910fd46633) (`agent-distillation-hf/qwen35-9b-paper-urls-parity-opencode-124-eval`, `agent-distillation-hf/qwen35-9b-paper-urls-smoke-opencode-232-eval`). <!-- pragma: allowlist secret -->
