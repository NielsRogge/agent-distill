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
| GLM-5.3 SFT + GRPO, thinking (recipe (a)) — GRPO actually started from the untrained base † | 81.8% (75.1–88.5) | 131 | 9.3 |
| **LFM3-1.7B** | | | |
| base | 49.1% (40.9–57.2) | 74 | 8.5 |
| GLM-5.3 SFT (recipe (a)) | 68.0% (60.2–75.8) | 107 | 6.5 |
| GLM-5.3 SFT + GRPO (recipe (a)), 35 steps | 68.8% (61.0–76.6) | 111 | 6.4 |
| **GLM-5.3 SFT + GRPO (recipe (a)), 150 steps** | **72.5% (65.4–79.6)** | 116 | 5.3 |

† **Correction (2026-12-06):** this arm's GRPO started from `qwen35-4b-think-cfx-a-paper-urls-v2-glm-53-opencode-124-sft-merged`,
which was byte-identical to the untrained Qwen3.5-4B (deleted from the Hub on 2026-12-06). The merge stage dropped the recipe-(a) SFT adapter (trained on the
text-only class; see [the merge-stage bug](../hf-hub-qa/README.md#merge-stage-bug-recipe-a-adapters-merged-as-the-untrained-base)).
Its probe measured the base, and the 81.8% is GRPO from the untrained base-think model, trained with the TRL 404 bias
noted below. It is not SFT followed by GRPO. The arm's SFT row (63.6%, base + adapter) is valid. The rows below that
compare "SFT + GRPO" with the SFT model, or credit GRPO with recovering what SFT lost, should be read that way.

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
- **Best student: Qwen3.5-4B thinking, SFT + GRPO, 81.8% on `test_hard`.** (Corrected: this GRPO started from the untrained base, not the SFT model; see † above. So "recovers what SFT took away" below is really GRPO from base-think staying level with base-think.) It beats the url-extraction-style arm trained on the same traces (p = 0.004) and the strict GLM-5.3 teacher (p = 0.04), and is level with url-extraction's GLM-5.2 student (78.1%, p = 0.27) and teacher (81.8%). It is not better than its own untrained base-think (81.4%, p = 1.0): on this benchmark the distillation recipe recovers what SFT took away rather than adding to the thinking model.
- **LFM3-1.7B gains most from SFT:** +19 points on `test_hard` (49.1% → 68.0%) and +25.6 on v1 (57.6% → 83.2%, level with the 4B GLM-5.2 SFT v2, p = 0.75). Its 35-step KL-anchored GRPO on a 397-row probe pool adds nothing measurable (68.8% on `test_hard`, +0.8 points over SFT, p = 0.91; 82.1% on v1, p = 0.85); with ~8 minutes per step on 2× A10G it saw 140 prompts, against 300 for the Qwen arms.
- **A full-length LFM3 GRPO helps, but not significantly.** 150 steps × 2 prompts × 8 generations (300 prompts, the Qwen arms' schedule), lr 2e-5, β 0.04, reach 72.5% on `test_hard`: +4.5 points over SFT (p = 0.22; exact 29 / 20, McNemar p = 0.25) and +3.7 over the 35-step run (p = 0.29). Tool calls drop from 6.5 to 5.3, timed-out episodes from 36 to 24 of 175 (mean 106 s → 88 s per episode), and passed episodes rise from 89 to 98. The gain is concentrated in tier 0, the tier the GLM-5.3 traces barely covered: 30% → 65% of its 40 fields (other tiers move within ±12 points either way). It is no longer distinguishable from url-extraction's 4B GLM-5.2 student (78.1%, p = 0.11), which the 35-step run trailed (p = 0.01). The training reward on the probe pool rose from 0.67 to 0.94 (25-step means) with KL to the SFT policy at ~0.01, so most of the training gain did not transfer to `test_hard`. See [LFM3-1.7B: full-length GRPO](#lfm3-17b-full-length-grpo).
- **Caveat (found later):** both Qwen GRPO runs here trained on rollouts cut short by a TRL adapter-unloading race (394 and 98 vLLM 404s in their job logs), scored 0 instead of dropped. Evaluation was unaffected, but the GRPO gains above were measured with that bias; see [A GRPO-stage bug that affected #51](#a-grpo-stage-bug-that-affected-51).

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

## GRPO from the untrained thinking Qwen3.5-4B (December 2026)

Can GRPO alone, with no SFT step, improve base-think (Qwen3.5-4B served with thinking on and the `qwen3` reasoning parser, 81.4% on `test_hard` with no training) and cut its tool calls? In #51, SFT on GLM-5.3 traces dropped the thinking arm to 63.6%, and GRPO only won that back (81.8%). Config: `run-qwen35-4b-think-grpo-base-calls.toml`.

- **Probe:** base-think on the same 600 v2 train rows as #51 (seed 0), 4 attempts each at temperature 0.8. 414 rows were solved 1–3 times (215 in #51's SFT probe). 133 were never solved and 53 always were. Episodes averaged 8.1 calls, and 18.5% hit the 15-call limit.
- **GRPO:** starts from `Qwen/Qwen3.5-4B` (new `[grpo] start`: the probe, GRPO and the merge start from it). Same recipe as #51's arms otherwise: 150 steps, lr 2e-5, the probe's pool with tier 7 out and tiers 0 and 2–6 drawn twice, TRL async on 2× H200. Two run-specific settings: `--max-staleness 8` and 24 concurrent rollouts (see below).
- **Efficiency term:** a `train_only` rubric, `call_economy` (`rubrics.call_economy_rubrics`, `task_v2_calls_w*.py`), scales the GRPO reward by `1 − w · tool_calls / 15`.
  - It only shrinks rewarded episodes, so a wrong answer earns 0 however short it is. With `w < 0.5`, a fully correct episode at the call limit still outscores a half-correct one with no calls.
  - It is neutral in evaluation, which scores exactly as `task_v2.py`. The parity tests check this, and rescoring #51's published `test_hard` records with both task files gives identical passed counts, rewards and field accuracy.
- **Weight:** chosen on the first 50 validation rows, never on `test_hard`, which was scored once, by the final run. 30-step pilots at `w = 0.20` and `w = 0.40`:

| Model (validation, 50 papers / 62 fields) | Field accuracy | Exact | Passed | Tool calls | Timeouts |
|---|---:|---:|---:|---:|---:|
| base-think | 96.8% | 48 | 33 | 4.8 | 0 |
| 30-step pilot, w = 0.20 | 90.3% | 44 | 33 | 5.6 | 3 |
| **30-step pilot, w = 0.40** | **96.8%** | 48 | **40** | **4.4** | 0 |

`w = 0.40` matched base-think paper for paper with fewer calls. `w = 0.20` lost 4 papers (p = 0.125). The validation split is near the ceiling, so it rules out an accuracy cost but does not rank the weights finely.

### Results on `test_hard`

| Model | Field accuracy | Exact (of 175) | Passed | Tool calls | Call limit hit | Timeouts | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| base-think (no training) | 81.4% (74.3–88.1) | 135 | 68 | 9.4 | 48 | 5 | 59 |
| #51 thinking arm: GLM-5.3 SFT + GRPO | 81.8% (75.1–88.5) | 131 | 74 | 9.3 | 49 | 4 | 59 |
| url-extraction GLM-5.2 SFT + GRPO v3 (re-run) | 78.1% (71.7–84.4) | 122 | 110 | 4.4 | 2 | 0 | 12 |
| **base-think + GRPO (call economy w = 0.40)** | **85.9% (79.2–92.2)** | **142** | **116** | **5.6** | **4** | 3 | 67 |

Paired on the same 175 papers: correct fields per paper (paired bootstrap 95% interval, sign-flip permutation p), exact McNemar on papers with every field correct, tool calls per paper, and McNemar on `passed` (every field correct and protocol followed, including staying under the call limit).

| GRPO from base-think vs | Field acc. | Δ fields / paper (95% CI), p | Exact A-only / B-only (p) | Δ tool calls / paper (95% CI), p | Passed A-only / B-only (p) |
|---|---:|---|---|---|---|
| base-think | 85.9% / 81.4% | +0.07 (−0.01 to +0.15), 0.13 | 20 / 13 (0.30) | −3.8 (−4.6 to −3.1), 5e-5 | 60 / 12 (8e-9) |
| #51 thinking SFT + GRPO | 85.9% / 81.8% | +0.06 (−0.02 to +0.14), 0.17 | 22 / 11 (0.08) | −3.7 (−4.3 to −3.0), 5e-5 | 56 / 14 (4e-7) |
| GLM-5.2 SFT + GRPO v3 | 85.9% / 78.1% | +0.12 (+0.05 to +0.19), 0.002 | 28 / 8 (0.001) | +1.2 (+0.7 to +1.7), 5e-5 | 30 / 24 (0.50) |

### Findings

- **GRPO from base-think cuts tool calls by 40% and does not lose accuracy.** Calls fall from 9.4 to 5.6 per paper (134 papers fewer, 18 more; p = 5e-5). Call-limit hits fall from 48 to 4, so the strict pass rate goes from 68 to 116 papers (p = 8e-9). Field accuracy rises 4.5 points to 85.9%, the best 4B student on `test_hard` so far, but that gain is not significant against base-think (p = 0.13) or #51's thinking arm (p = 0.17). It is significant against url-extraction's GLM-5.2 student (p = 0.002), which still uses fewer calls (4.4). Episodes are slightly slower than base-think's (67 s vs 59 s): fewer calls, longer turns.
- **No SFT needed for this student.** (Note: #51's thinking-arm GRPO also started from base-think, through the merge bug, so both rows are GRPO from base-think; this run's gain is its reward and the fixed GRPO stage, not skipping SFT.) The untrained thinking model plus probe-qualified GRPO reaches what SFT + GRPO did (81.8%) and beyond. Skipping SFT also avoids the teacher's long searches that sent #51's thinking SFT into 49 timeouts.
- **Training and evaluation use different tool choices.** The GRPO stage rewrites OpenCode's forced `tool_choice` to `"auto"`, so the trained logprobs are the policy's own. Evaluation and the probe keep the forced choice.
  - Starting from the untrained model, about half of the early rollouts end with a final JSON message instead of a `StructuredOutput` call. OpenCode reports "Model did not produce structured output", and the reader recovers the answer (`answer_mode = "final_json"`).
  - The policy learned to prefer this: 91% of the last 160 rollouts did it. A skipped `StructuredOutput` call is one tool call fewer under the call-economy reward.
  - It does not carry over to evaluation. Under the forced choice, 168 of 175 `test_hard` answers came through `StructuredOutput` and 4 as final JSON. So part of the training-rollout call reduction (5.9 → 2.9) is this format shortcut; the evaluated reduction is 9.4 → 5.6.
- **Training-rollout trend** (`pilot_rollouts.py`, from the job log's per-rollout summaries; 800 trained rollouts in fifths): field accuracy 84% → 83% → 86% → 92% → 94%; passed 50% → 61% → 69% → 81% → 88%; tool calls 5.9 → 4.9 → 4.6 → 3.5 → 2.9.

### A GRPO-stage bug that affected #51

TRL's async GRPO unloads a policy adapter from vLLM `max_staleness + 1` syncs after loading it (5 with the default of 4). At ~30 s per step for the 4B that is ~150 s, shorter than a 180 s episode. A long episode's later requests then got a 404 (``The model `trl-policy-vN` does not exist``) and the episode ended with no answer.

The GRPO stage only dropped rollouts whose failure it raised itself, so these were scored as policy failures (reward 0) and trained on: a hidden penalty on long episodes, independent of the reward. In the first, discarded weight pilots 30–45% of rollouts ended this way. This PR:

- drops every rollout whose capture session saw an upstream model error as unscorable (`stages.grpo.upstream_errors`), and logs one slim summary per rollout with its drop reason (`[rollout] {...}`: row id, scores, tool calls, seconds; no trajectory);
- sets `--max-staleness 8` for this run, which keeps each adapter ~270 s. 12 residual 404s remained over 150 steps, and those rollouts were dropped. In all, 25 of 825 rollouts were dropped (3%), the rest because their capture session vanished mid-episode ("unknown API key"; cause not found in OpenEnv 0.14.0).

Earlier runs, from their HF Jobs logs:

| Run | 404s in the log |
|---|---:|
| #51 thinking arm GRPO (`qwen35-4b-think-cfx-a-…-grpo-lora`, 150 steps) | 394 |
| #51 url-extraction-style arm GRPO (`qwen35-4b-paper-urls-v2-glm-53-…-grpo-lora`) | 98 |
| Hub QA and Hub QA MCP TRL runs (Pi harness: `qwen35-4b-hf-hub-qa-v2-glm-53-pi-160-grpo`, `…-mcp-v2-…`, `cursor-qwen35-4b-…-mixed-open-ended-grpo`) | 0 |
| LFM3 runs (`simple` trainer, synchronous, no adapter unloading) | 0 |

#51's two Qwen GRPO runs trained on an unknown number of truncated episodes scored 0 or 0.5. Their evaluated numbers stand as measured, since evaluation was unaffected. But both arms' GRPO gains may be understated (thinking arm) or partly driven by the length penalty (the url-extraction-style arm's 8.0 → 4.6 calls). Neither run logged per-rollout outcomes, so the size of the effect cannot be recovered from its logs. Re-running them with the fix would measure it.

Two run-specific settings:
- 24 concurrent rollouts instead of 32: 2 of 5 jobs at 32 died on the first training step when triton could not spawn `ptxas` (`BlockingIOError`, EAGAIN: the job's process limit).
- `--max-staleness 8`; other TRL GRPO runs need theirs set so that (staleness + 1) × step time exceeds the episode timeout.

### Runs and cost

$53.34 of GPU time, billed to `huggingface`. The budget cap was $70.

| Item | Cost |
|---|---:|
| `distill smoke` budget pilot | $2.48 |
| Probe (4 shards on h200, 4.4 h) | $22.18 |
| First weight pilots (404 bug, discarded) | $8.0 |
| Corrected weight pilots (one retried after a process-limit crash) | $8.3 |
| Validation evals | $1.4 |
| Full GRPO (2,700 s on 2× H200; one crashed attempt, $0.93) and merge | $8.5 |
| `test_hard` eval | $2.34 |

### Artifacts

In `agent-distillation-hf`, in the [URL extraction · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/url-extraction-qwen35-6b0a9ecc13450a8df1855048) collection:

- Adapter: [`qwen35-4b-think-grpo-base-calls-paper-urls-v2-opencode-124-grpo-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-grpo-base-calls-paper-urls-v2-opencode-124-grpo-lora).
- Merged checkpoint: [`-grpo-merged`](https://huggingface.co/agent-distillation-hf/qwen35-4b-think-grpo-base-calls-paper-urls-v2-opencode-124-grpo-merged).
- Evaluations and the probe: [`qwen35-4b-think-grpo-base-calls-paper-urls-v2-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-think-grpo-base-calls-paper-urls-v2-opencode-124-eval). Labels: `grpo` (`test_hard`), `base-think`, `pilot2-w20`, `pilot2-w40` (validation), `pilot-w20` (validation, the discarded first pilot) and `probe/`.
- The pilots' and the smoke run's adapters are in the collection as well, under `-w20-pilot…`, `-w40-pilot…` and `-smoke` names.

## GLM-5.3 traces with quoted URLs recovered (December 2026)

In #51, GLM-5.3 wrapped its URLs in quotes in 628 of 2,929 trace episodes, so the strict `URLFindings` schema refused them and only 1,271 traces were accepted. This run recovers those traces without loosening any rubric and retrains #51's url-extraction-style Qwen3.5-4B arm on the larger set. Configs: `run-glm53-v2-teacher-unquoted.toml` (the trace set), `run-qwen35-4b-v2-glm53-unquoted.toml` (the student).

### Recovering the traces: repair, not re-collection

OpenCode checks the submission against the schema after the episode ends. It answered every quoted submission with "Structured output captured successfully.", so nothing the teacher saw depended on the quotes. `repair_quoted_urls.py`:

- strips one matched pair of double quotes from a URL field (`"\"https://…\""` → `"https://…"`) in the final `StructuredOutput` call, its submit event and the stored answer. Nothing else in any episode changes;
- rescores every episode with the unchanged rubric set (eval mode, the 20-call trace limit). Unrepaired episodes reproduce their stored verdict exactly, or the script stops;
- marks each repaired record with `metadata.answer_repair` (fields, original error).

Of the 628 quoted episodes, 627 had a matched pair. One has an opening quote and no closing one, and stays rejected. 448 of the 627 pass once unquoted. The other 179 fail on their own merits: wrong URLs or protocol breaks. **Accepted traces: 1,271 → 1,719.** By difficulty tier, the repair adds 7 traces in tier 0 (16 → 23 of 162 rows), 285 in tier 1, 152 in tiers 2–6 and 4 in tier 7. So it helps the hard tiers, but most recovered traces are still tier 1.

The alternative was a "bare URLs" line in the teacher's prompt, with only the rejected rows re-collected. Its 20-row pilot ($0.16) on rows GLM-5.3 had quoted: 4 of 20 episodes still quoted their URLs, and 12 of 20 were accepted. The repair accepts 15 of the same 20. Re-collected traces would also carry a system prompt the student never sees at evaluation, because SFT trains on each record's own system message.

### Student: the same recipe as #51, with two GRPO changes

SFT (one epoch, now 108 steps), the difficulty probe (the same 600 train rows, 4 attempts) and GRPO v3 (150 steps, lr 2e-5, tier 7 out, tiers 0 and 2–6 drawn twice) run exactly as in #51's url-extraction-style arm. Two GRPO settings differ:

- **#53's fix for the adapter-unload 404s, with `--max-staleness 8`.** Rollouts with an upstream model error are dropped instead of trained on as 0. 3 of 1,144 rollouts were dropped: 2 for upstream errors, 1 because its capture session vanished. #51's run of this arm logged 98 404s.
- **`--allow-small-pool`.** The new SFT policy solves more of the probe rows: 272 of 600 every time, against 77 never. Only 251 rows qualified (solved 1–3 times; #51: 348), 248 of them outside tier 7. That is fewer than the 300 prompts of 150 steps × 2, so rows repeat about 1.2 times, as in #51's thinking arm.

### Results on `test_hard`

| Model | Field accuracy | Exact (of 175) | Passed | Tool calls | Call limit hit | Timeouts | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| base, url-extraction serving | 64.7% (57.2–72.1) | 103 | 35 | 11.7 | 69 | 16 | 44 |
| #51: GLM-5.3 SFT (1,271 traces) | 66.5% (59.1–74.0) | 103 | 77 | 8.0 | 14 | 3 | 47 |
| #51: GLM-5.3 SFT + GRPO | 72.9% (66.5–79.6) | 107 | 92 | 4.6 | 0 | 0 | 13 |
| url-extraction GLM-5.2 SFT v2 (re-run) | 76.2% (68.8–83.3) | 120 | 98 | 6.8 | 15 | 2 | 20 |
| url-extraction GLM-5.2 SFT v2 + GRPO v3 (re-run) | 78.1% (71.7–84.4) | 122 | 110 | 4.4 | 2 | 0 | 12 |
| **GLM-5.3 SFT, 1,719 traces** | **78.4% (71.4–85.1)** | **124** | 103 | 6.7 | 8 | 1 | 44 |
| GLM-5.3 SFT + GRPO, 1,719 traces | 75.1% (68.0–82.2) | 115 | 99 | 5.7 | 3 | 1 | 37 |
| #53: base-think + GRPO (call economy, thinking serving) | 85.9% (79.2–92.2) | 142 | 116 | 5.6 | 4 | 3 | 67 |
| GLM-5.3 teacher (strict) | 74.7% (67.7–81.8) | 123 | 61 | 10.8 | 39 | 9 | 38 |
| GLM-5.3 teacher, quoted URLs unquoted (diagnostic) | 85.1% (78.8–91.4) | 139 | 61 | 10.8 | 39 | 9 | 38 |

The teacher rows are #51's records, unchanged: this run collected no new teacher episodes.

| A vs B | Field acc. A / B | Δ fields / paper (95% CI) | Permutation p | Exact A-only / B-only (McNemar p) |
|---|---:|---:|---:|---:|
| **SFT, 1,719 vs #51 SFT, 1,271** | 78.4% / 66.5% | +0.18 (+0.09 to +0.29) | 6e-4 | 37 / 16 (0.005) |
| SFT, 1,719 vs base | 78.4% / 64.7% | +0.21 (+0.09 to +0.33) | 4e-4 | 43 / 22 (0.01) |
| SFT, 1,719 vs GLM-5.2 SFT v2 | 78.4% / 76.2% | +0.03 (−0.06 to +0.13) | 0.54 | 26 / 22 (0.67) |
| SFT, 1,719 vs GLM-5.2 SFT v2 + GRPO v3 | 78.4% / 78.1% | +0.01 (−0.09 to +0.10) | 1.0 | 26 / 24 (0.89) |
| SFT, 1,719 vs teacher, unquoted | 78.4% / 85.1% | −0.10 (−0.20 to −0.01) | 0.05 | 18 / 33 (0.05) |
| SFT, 1,719 vs #53 base-think + GRPO | 78.4% / 85.9% | −0.11 (−0.18 to −0.05) | 0.003 | 8 / 26 (0.003) |
| SFT + GRPO, 1,719 vs its SFT | 75.1% / 78.4% | −0.05 (−0.13 to +0.02) | 0.25 | 16 / 25 (0.21) |
| SFT + GRPO, 1,719 vs #51 SFT + GRPO | 75.1% / 72.9% | +0.03 (−0.05 to +0.11) | 0.50 | 26 / 18 (0.29) |
| SFT + GRPO, 1,719 vs base | 75.1% / 64.7% | +0.16 (+0.04 to +0.28) | 0.01 | 41 / 29 (0.19) |
| SFT + GRPO, 1,719 vs GLM-5.2 SFT v2 + GRPO v3 | 75.1% / 78.1% | −0.05 (−0.12 to +0.03) | 0.30 | 17 / 24 (0.35) |
| SFT + GRPO, 1,719 vs teacher (strict) | 75.1% / 74.7% | +0.01 (−0.10 to +0.12) | 1.0 | 28 / 36 (0.38) |
| SFT + GRPO, 1,719 vs teacher, unquoted | 75.1% / 85.1% | −0.15 (−0.25 to −0.07) | 0.002 | 15 / 39 (0.002) |
| SFT + GRPO, 1,719 vs #53 base-think + GRPO | 75.1% / 85.9% | −0.17 (−0.24 to −0.09) | 5e-5 | 8 / 35 (4e-5) |

### Findings

- **The recovered traces make SFT work.** SFT on 1,719 traces scores 78.4% on `test_hard`, 11.9 points above #51's SFT on 1,271 (p = 6e-4) and 13.7 above the base (p = 4e-4). That matches url-extraction's GLM-5.2 students, SFT (76.2%, p = 0.54) and SFT + GRPO v3 (78.1%, p = 1.0). With the same recipe, GLM-5.3's traces are now as good a teacher signal as GLM-5.2's.
- **GRPO adds nothing on top.** SFT + GRPO scores 75.1%, 3.3 points below its SFT (p = 0.25). It uses fewer tool calls (6.7 → 5.7) and hits the call limit less (8 → 3). Over training, the trained rollouts' field accuracy (84% → 85% → 73% → 78% → 81% in fifths) and tool calls (about 5) stayed flat. The stronger SFT policy leaves a smaller, easier-to-saturate probe pool: 251 rows, drawn about 1.2 times each. Some rollouts also lost `hf papers` calls to 429 rate limits from the shared job IP, which turns a correct search into a failed one. #51's 6.4-point GRPO gain on this arm was measured with the 404 bug, so it is not directly comparable.
- **The gap to the teacher narrows but does not close.** The best student of this arm (SFT, 78.4%) is 6.7 points below the teacher's unquoted 85.1% (p = 0.05), against 18.6 points for #51's SFT. It is level with the strict teacher, which loses 19 papers to quoting. #53's GRPO from the untrained thinking model (85.9%, a different serving mode and a call-economy reward) stays well ahead of both (p = 0.003 vs SFT).

### Runs and cost

$51.06 in total, billed to `huggingface`; the cap was $80.

| Item | Cost |
|---|---:|
| Option (a) pilot: 20 GLM-5.3 episodes | $0.16 |
| Trace repair (CPU, local) | $0 |
| SFT, 108 steps on one H200 (5.97 h) | $29.83 |
| Merges (SFT and GRPO, a100-large) | $0.18 |
| Probe (4 shards on h200, 1.85 h) | $9.25 |
| GRPO (0.82 h on 2× H200) | $8.21 |
| `test_hard` evals (SFT, SFT + GRPO) | $3.43 |

### Artifacts

In `agent-distillation-hf`. Models and datasets are public after the credential scan; raw harness logs and the code snapshot stay private.

- Traces ([URL extraction](https://huggingface.co/collections/agent-distillation-hf/url-extraction-6b0a9eccda28faaa08678ddb)): [`paper-urls-v2-glm-53-unquoted-opencode-124-traces`](https://huggingface.co/datasets/agent-distillation-hf/paper-urls-v2-glm-53-unquoted-opencode-124-traces), with the repair recorded in its card.
- Student ([URL extraction · Qwen3.5](https://huggingface.co/collections/agent-distillation-hf/url-extraction-qwen35-6b0a9ecc13450a8df1855048)): [`qwen35-4b-paper-urls-v2-glm-53-unquoted-opencode-124-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-unquoted-opencode-124-lora), [`-sft-merged`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-unquoted-opencode-124-sft-merged), [`-grpo-lora`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-unquoted-opencode-124-grpo-lora), [`-grpo-merged`](https://huggingface.co/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-unquoted-opencode-124-grpo-merged).
- Evaluations and the probe: [`qwen35-4b-paper-urls-v2-glm-53-unquoted-opencode-124-eval`](https://huggingface.co/datasets/agent-distillation-hf/qwen35-4b-paper-urls-v2-glm-53-unquoted-opencode-124-eval). Labels: `sft`, `grpo` (`test_hard`) and `probe/`.

## Task and rubrics

| File | Role |
| --- | --- |
| `task_v2.py` | The same task on `paper-url-extraction-v2` (`test_hard`, every paper with a verified field scored) |
| `task.py` | `Task` definition (prompts, `URLFindings` schema, dataset, 180 s / 15-call limits) |
| `schema.py` | `URLFindings` Pydantic model (strict `^https?://` URLs, normalized null handling) |
| `rubrics.py` | URL correctness, research protocol, shortcut guard (`train_only`), tool-efficiency bonus, and `call_economy_rubrics` (`train_only`) |
| `system_prompt.txt` | Exact `url-extraction` prompt for OpenCode 1.2.4 (`system_prompt_v2.txt` for 2.3.2) |
| `task_v2_calls_w20.py`, `task_v2_calls_w40.py` | `task_v2.py` with the train-only `call_economy` term in the GRPO reward (weights 0.20 and 0.40) |
| `analyze_glm53.py` | Field accuracy, tool calls, timeouts and paired tests of the GLM-5.3 runs and later `test_hard` runs (`--unquote`: the teacher's quoted-URL diagnostic) |
| `repair_quoted_urls.py` | Copies a trace dataset with GLM-5.3's quoted-URL submissions unquoted and every episode rescored by the unchanged rubrics (`metadata.answer_repair`) |
| `pilot_rollouts.py` | Compares GRPO runs from the per-rollout summaries in their job logs |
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

# GRPO from the untrained thinking Qwen3.5-4B with the call-economy reward (probe -> grpo -> eval on test_hard)
uv run distill run examples/paper-urls/run-qwen35-4b-think-grpo-base-calls.toml --dry-run

# Compare GRPO runs from their job logs' per-rollout summaries
uv run python examples/paper-urls/pilot_rollouts.py w20=w20.log w40=w40.log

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
