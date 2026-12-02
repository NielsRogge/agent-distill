"""Held-out open-ended test questions for `hf-hub-qa` (the `test` split of `agent-distillation-hf/hf-hub-questions`).

153 questions in the category mix of the 51 `seed` questions (questions.py), three per seed question: trending 21,
discovery 24, model-details 21, datasets 21, papers 21, libraries 18, spaces 15, orgs 12. 57 have a live reference
(37%, as the seed's 19/51), in the same forms: the top-k ids of a ranked listing, or one fact. The set is strictly
disjoint from both the seed questions and the 240 training questions (open_ended_questions.py): no shared question
id, reference, repo or arXiv id, and no question too similar to one of them (token Jaccard < 0.72).

The `seed` split stays as it is, so earlier results remain reproducible; `test` is added in its own commit.
`judged.py` evaluates both splits with `[eval] splits = ["seed", "test"]` in a run.toml.

    uv run --extra hub python examples/hf-hub-qa/test_questions.py --check          # disjointness + live references
    uv run --extra hub python examples/hf-hub-qa/test_questions.py --push agent-distillation-hf/hf-hub-questions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __package__:
    from .open_ended_questions import TRAIN_QUESTIONS, _repo_and_arxiv_ids, _tokens
    from .questions import QUESTIONS as SEED_QUESTIONS
    from .questions import TOP, fact, ids
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from open_ended_questions import TRAIN_QUESTIONS, _repo_and_arxiv_ids, _tokens  # type: ignore[import-not-found]
    from questions import QUESTIONS as SEED_QUESTIONS  # type: ignore[import-not-found]
    from questions import TOP, fact, ids  # type: ignore[import-not-found]

SIX = ("--limit", "6")


def trending_task(tag: str) -> dict[str, Any]:
    return ids("models", "list", "--pipeline-tag", tag, "--sort", "trending_score", *SIX, k=3)


def org(kind: str, author: str, sort: str, *, k: int = 3) -> dict[str, Any]:
    return ids(kind, "list", "--author", author, "--sort", sort, *SIX, k=k)


def library(name: str, sort: str) -> dict[str, Any]:
    return ids("models", "list", "--filter", name, "--sort", sort, *TOP)


TEST_QUESTIONS: list[tuple[str, str, dict[str, Any] | None]] = [
    # Trending (21, all with a reference)
    ("trending", "Which object detection models are trending on Hugging Face this week?",
     trending_task("object-detection")),
    ("trending", "Name the 3 image segmentation models with the highest trending score today.",
     trending_task("image-segmentation")),
    ("trending", "What translation models are hot on the Hub right now?", trending_task("translation")),
    ("trending", "Which summarization models are currently climbing the trending list?",
     trending_task("summarization")),
    ("trending", "What sentence-similarity models are trending at the moment?", trending_task("sentence-similarity")),
    ("trending", "Which text-to-audio models are getting the most attention on the Hub right now?",
     trending_task("text-to-audio")),
    ("trending", "List the trending audio classification models today.", trending_task("audio-classification")),
    ("trending", "Which image feature extraction (vision embedding) models are trending right now?",
     trending_task("image-feature-extraction")),
    ("trending", "What are the hottest any-to-any (omni) models on Hugging Face at the moment?",
     trending_task("any-to-any")),
    ("trending", "Which video-text-to-text models are trending this week?", trending_task("video-text-to-text")),
    ("trending", "What mask generation models are trending on the Hub today?", trending_task("mask-generation")),
    ("trending", "Which image-to-3D models are trending right now?", trending_task("image-to-3d")),
    ("trending", "What robotics models are currently trending on Hugging Face?", trending_task("robotics")),
    ("trending", "Which extractive question answering models are trending at the moment?",
     trending_task("question-answering")),
    ("trending", "Which NVIDIA models are hot on Hugging Face this week?", org("models", "nvidia", "trending_score")),
    ("trending", "What are Mistral AI's top trending models today?", org("models", "mistralai", "trending_score")),
    ("trending", "Which OpenAI repositories on the Hub are trending right now?",
     org("models", "openai", "trending_score")),
    ("trending", "Which Liquid AI models are trending at the moment?", org("models", "LiquidAI", "trending_score")),
    ("trending", "What are the top trending Black Forest Labs models this week?",
     org("models", "black-forest-labs", "trending_score")),
    ("trending", "What are NVIDIA's hottest datasets on the Hub this week?",
     org("datasets", "nvidia", "trending_score")),
    ("trending", "Which GGUF model repos are trending right now?",
     ids("models", "list", "--filter", "gguf", "--sort", "trending_score", *SIX, k=3)),
    # Model discovery (24)
    ("discovery", "What models can I use for human pose or keypoint estimation?", None),
    ("discovery", "Recommend models for video classification or action recognition.", None),
    ("discovery", "Which open LLMs are good at Korean?", None),
    ("discovery", "I want to build a chatbot for Hindi and other Indic languages. Which open models should I look at?",
     None),
    ("discovery", "Are there good open models for grammatical error correction?", None),
    ("discovery", "Which embedding models are built for code search?", None),
    ("discovery", "Find open reward models I could use for RLHF or best-of-n sampling.", None),
    ("discovery", "What image captioning models would you suggest?", None),
    ("discovery", "Which open models are good at turning natural-language questions into SQL?", None),
    ("discovery", "I need a vision-language model under 2B parameters for a phone. What are my options?", None),
    ("discovery", "Are there open AI models for weather or climate forecasting on Hugging Face?", None),
    ("discovery", "Which models on the Hub work with molecules or chemistry (SMILES)?", None),
    ("discovery", "What models can separate vocals from music (audio source separation)?", None),
    ("discovery", "Recommend models for speech enhancement or noise suppression.", None),
    ("discovery", "Which open chat models support a 128K-token context window?", None),
    ("discovery", "What is a good open model for translating between many (100+) languages?", None),
    ("discovery", "Which models can detect objects from a free-text description (open-vocabulary detection)?", None),
    ("discovery", "Are there language models trained specifically on legal text?", None),
    ("discovery", "Which models are good for sentiment analysis of financial news?", None),
    ("discovery", "Find models that animate a portrait photo to match an audio track (talking heads).", None),
    ("discovery", "What open models can do image inpainting?", None),
    ("discovery", "Which models translate speech directly into another language?", None),
    ("discovery", "Recommend models for segmenting anything in an image from a point or box prompt.", None),
    ("discovery", "Are there small models for detecting the language of a text snippet?", None),
    # Model details (21: 9 with a fact reference)
    ("model-details", "Under which license is microsoft/phi-4 released?",
     fact("models", "info", "microsoft/phi-4", path="card_data.license")),
    ("model-details", "What license does HuggingFaceTB/SmolLM3-3B use?",
     fact("models", "info", "HuggingFaceTB/SmolLM3-3B", path="card_data.license")),
    ("model-details", "Which license applies to ibm-granite/granite-3.3-8b-instruct?",
     fact("models", "info", "ibm-granite/granite-3.3-8b-instruct", path="card_data.license")),
    ("model-details", "What is the pipeline tag of facebook/detr-resnet-50?",
     fact("models", "info", "facebook/detr-resnet-50", path="pipeline_tag")),
    ("model-details", "Which task is google/vit-base-patch16-224 tagged with on the Hub?",
     fact("models", "info", "google/vit-base-patch16-224", path="pipeline_tag")),
    ("model-details", "What kind of task does nvidia/parakeet-tdt-0.6b-v2 perform?",
     fact("models", "info", "nvidia/parakeet-tdt-0.6b-v2", path="pipeline_tag")),
    ("model-details", "Which library should I use to load intfloat/e5-large-v2?",
     fact("models", "info", "intfloat/e5-large-v2", path="library_name")),
    ("model-details", "Which library is pyannote/segmentation-3.0 built for?",
     fact("models", "info", "pyannote/segmentation-3.0", path="library_name")),
    ("model-details", "Which library does google/gemma-3-1b-it list on the Hub?",
     fact("models", "info", "google/gemma-3-1b-it", path="library_name")),
    ("model-details", "Is mistralai/Mistral-Small-3.1-24B-Instruct-2503 gated, and what is its license?", None),
    ("model-details", "How many parameters does HuggingFaceTB/SmolLM3-3B have according to the Hub?", None),
    ("model-details", "Which files make up the openai/whisper-small repository?", None),
    ("model-details", "Which model was unsloth/gemma-3-4b-it-GGUF quantized from?", None),
    ("model-details", "How many languages does facebook/nllb-200-distilled-600M cover, and what is its license?", None),
    ("model-details", "Do I need to accept terms to download google/paligemma2-3b-pt-224?", None),
    ("model-details", "What maximum context length does Qwen/Qwen2.5-0.5B-Instruct's config declare?", None),
    ("model-details", "How many safetensors shards does mistralai/Mixtral-8x7B-Instruct-v0.1 have, and how big is it?",
     None),
    ("model-details", "Which tokenizer files ship with google-t5/t5-small?", None),
    ("model-details", "Which datasets does the card of HuggingFaceTB/SmolLM2-360M-Instruct say it was trained on?",
     None),
    ("model-details", "What pipeline tag and library does Salesforce/blip-image-captioning-large have?", None),
    ("model-details", "Is stabilityai/stable-diffusion-3.5-large gated, and under which license is it released?",
     None),
    # Datasets (21: 6 with a reference)
    ("datasets", "Under which license is HuggingFaceFW/fineweb-edu released?",
     fact("datasets", "info", "HuggingFaceFW/fineweb-edu", path="card_data.license")),
    ("datasets", "What license does the openai/openai_humaneval dataset have?",
     fact("datasets", "info", "openai/openai_humaneval", path="card_data.license")),
    ("datasets", "Which license covers databricks/databricks-dolly-15k?",
     fact("datasets", "info", "databricks/databricks-dolly-15k", path="card_data.license")),
    ("datasets", "Which NVIDIA datasets have the most downloads?", org("datasets", "nvidia", "downloads")),
    ("datasets", "What are the most liked HuggingFaceTB datasets?", org("datasets", "HuggingFaceTB", "likes")),
    ("datasets", "Which open-r1 datasets are downloaded the most?", org("datasets", "open-r1", "downloads")),
    ("datasets", "Find Korean instruction-tuning datasets on the Hub.", None),
    ("datasets", "Which datasets can I use for speech emotion recognition?", None),
    ("datasets", "What are good multilingual speech recognition datasets on Hugging Face?", None),
    ("datasets", "Are there datasets of git commits or code review comments on the Hub?", None),
    ("datasets", "Find datasets of chess games or chess positions on Hugging Face.", None),
    ("datasets", "Which robot manipulation datasets (for example in LeRobot format) are popular?", None),
    ("datasets", "Find satellite or remote sensing image datasets on the Hub.", None),
    ("datasets", "What configs and splits does allenai/ai2_arc have?", None),
    ("datasets", "How is cais/mmlu organised: which configs, splits and columns does it have?", None),
    ("datasets", "Is bigcode/the-stack-v2 gated, and what do I have to agree to?", None),
    ("datasets", "Find datasets of web-browsing or GUI agent trajectories.", None),
    ("datasets", "Which question answering datasets exist for Hindi or other Indic languages?", None),
    ("datasets", "Which datasets are used to train or evaluate text-to-SQL models?", None),
    ("datasets", "Find benchmarks on the Hub for evaluating long-context language models.", None),
    ("datasets", "What splits does HuggingFaceH4/MATH-500 have, and how many problems are in it?", None),
    # Papers (21)
    ("papers", "Find papers about knowledge editing or model editing in LLMs.", None),
    ("papers", "What papers on the Hub study KV-cache compression for long-context inference?", None),
    ("papers", "Are there papers on byte-level or tokenizer-free language models?", None),
    ("papers", "Find papers about diffusion-based language models for text generation.", None),
    ("papers", "What are some papers on process reward models for math reasoning?", None),
    ("papers", "Find papers on using LLMs as judges for evaluation.", None),
    ("papers", "Which papers address LLMs for low-resource languages?", None),
    ("papers", "Find recent papers on learning humanoid robot locomotion.", None),
    ("papers", "What papers propose neural audio codecs?", None),
    ("papers", "Find papers on 3D Gaussian splatting.", None),
    ("papers", "Are there papers on watermarking LLM-generated text?", None),
    ("papers", "Find papers on federated learning of large models.", None),
    ("papers", "What papers tackle catastrophic forgetting in continual fine-tuning?", None),
    ("papers", "Find papers on curating or filtering pretraining data for LLMs.", None),
    ("papers", "Which papers introduce repository-level coding benchmarks?", None),
    ("papers", "Find papers on detecting or reducing hallucinations in LLMs.", None),
    ("papers", "What papers explore self-play or self-improvement for language models?", None),
    ("papers", "Find papers on video object segmentation or tracking.", None),
    ("papers", "Who wrote paper 1706.03762, and what architecture does it introduce?", None),
    ("papers", "Summarize arXiv paper 2106.09685 and name its first author.", None),
    ("papers", "What does paper 2005.14165 propose, and which organisation wrote it?", None),
    # Libraries (18: 12 with a reference)
    ("libraries", "Which NeMo models are downloaded the most?", library("nemo", "downloads")),
    ("libraries", "What are the most downloaded Stable-Baselines3 models?", library("stable-baselines3", "downloads")),
    ("libraries", "Which fastai models have the most likes?", library("fastai", "likes")),
    ("libraries", "What are the most downloaded GLiNER models?", library("gliner", "downloads")),
    ("libraries", "Which OpenVINO models get the most downloads?", library("openvino", "downloads")),
    ("libraries", "Which Core ML models are the most liked on the Hub?", library("coreml", "likes")),
    ("libraries", "What are the most downloaded BERTopic models?", library("bertopic", "downloads")),
    ("libraries", "Which PaddleNLP models are downloaded the most?", library("paddlenlp", "downloads")),
    ("libraries", "Which diffusers models have the most likes?", library("diffusers", "likes")),
    ("libraries", "Which sentence-transformers models are trending this week?",
     ids("models", "list", "--filter", "sentence-transformers", "--sort", "trending_score", *SIX, k=3)),
    ("libraries", "What are the most downloaded transformers models for object detection?",
     ids("models", "list", "--filter", "transformers", "--pipeline-tag", "object-detection", "--sort", "downloads",
         *TOP)),
    ("libraries", "Which transformers translation models are downloaded the most?",
     ids("models", "list", "--filter", "transformers", "--pipeline-tag", "translation", "--sort", "downloads", *TOP)),
    ("libraries", "Are there popular LoRA adapters for Stable Diffusion 3.5 in diffusers?", None),
    ("libraries", "Which popular models on the Hub can I run with Ollama?", None),
    ("libraries", "Find models on the Hub exported for ExecuTorch or on-device mobile inference.", None),
    ("libraries", "What models on the Hub work with the LeRobot library?", None),
    ("libraries", "Which embedding models can I serve with Text Embeddings Inference (TEI)?", None),
    ("libraries", "Which popular models can I run in LM Studio?", None),
    # Spaces (15: 3 with a reference)
    ("spaces", "Which Spaces from the huggingface organization have the most likes?",
     org("spaces", "huggingface", "likes")),
    ("spaces", "What are the most liked Spaces published by Qwen?", org("spaces", "Qwen", "likes")),
    ("spaces", "Which Tencent Spaces are the most liked?", org("spaces", "tencent", "likes")),
    ("spaces", "Is there a Space for virtual try-on of clothes?", None),
    ("spaces", "Find a Space that writes captions for images.", None),
    ("spaces", "Are there Spaces where I can compare two chatbots side by side?", None),
    ("spaces", "Find a Space to remove unwanted objects from a photo.", None),
    ("spaces", "Is there a Space that lip-syncs a video to an audio clip?", None),
    ("spaces", "Find a Space that generates SVG graphics or logos.", None),
    ("spaces", "Are there Spaces where I can upload a PDF and chat with it?", None),
    ("spaces", "Find a Space for human pose estimation.", None),
    ("spaces", "Is there a Space that translates spoken audio into another language?", None),
    ("spaces", "Which Space estimates how much GPU memory a model needs?", None),
    ("spaces", "Is there a leaderboard Space ranking open speech recognition models?", None),
    ("spaces", "Is there a Space that generates Foley sound effects for a video clip?", None),
    # Organizations (12: 6 with a reference)
    ("orgs", "Which NVIDIA models are downloaded the most?", org("models", "nvidia", "downloads")),
    ("orgs", "What are Qwen's most liked models?", org("models", "Qwen", "likes")),
    ("orgs", "Which facebook models have the most downloads?", org("models", "facebook", "downloads")),
    ("orgs", "Which HuggingFaceTB models are downloaded the most?", org("models", "HuggingFaceTB", "downloads")),
    ("orgs", "Which mistralai models have the most likes?", org("models", "mistralai", "likes")),
    ("orgs", "Which allenai datasets are the most downloaded?", org("datasets", "allenai", "downloads")),
    ("orgs", "What collections has Qwen published?", None),
    ("orgs", "What collections does Mistral AI maintain on the Hub?", None),
    ("orgs", "What models has moonshotai released on Hugging Face?", None),
    ("orgs", "What models has zai-org published?", None),
    ("orgs", "Which datasets has NVIDIA released on the Hub?", None),
    ("orgs", "What models has nomic-ai published on Hugging Face?", None),
]  # fmt: skip

EXPECTED = {"trending": 21, "discovery": 24, "model-details": 21, "datasets": 21, "papers": 21, "libraries": 18,
            "spaces": 15, "orgs": 12}  # fmt: skip


def question_id(question: str) -> str:
    return hashlib.sha256(question.encode()).hexdigest()[:12]


def check_disjoint(max_jaccard: float = 0.72) -> None:
    """Unique ids, the seed's category mix (x3), and no overlap with the seed or training questions."""
    counts = Counter(category for category, _, _ in TEST_QUESTIONS)
    assert dict(counts) == EXPECTED, f"category mix {dict(counts)} != {EXPECTED}"
    others = [(q, ref) for _, q, ref in SEED_QUESTIONS] + [(q, ref) for _, q, ref in TRAIN_QUESTIONS]
    other_qids = {question_id(q) for q, _ in others}
    other_refs = {json.dumps(ref, sort_keys=True) for _, ref in others if ref}
    other_ids = set().union(*(_repo_and_arxiv_ids(q) for q, _ in others))
    other_tokens = [(q, _tokens(q)) for q, _ in others]
    seen: set[str] = set()
    for _, question, ref in TEST_QUESTIONS:
        qid = question_id(question)
        assert qid not in seen, f"duplicate test question: {question}"
        seen.add(qid)
        assert qid not in other_qids, f"exact overlap with seed/train: {question}"
        if ref:
            assert json.dumps(ref, sort_keys=True) not in other_refs, f"reference overlap with seed/train: {question}"
        shared = _repo_and_arxiv_ids(question) & other_ids
        assert not shared, f"shares repo/arXiv id {shared} with seed/train: {question}"
        tokens = _tokens(question)
        for other, other_tok in other_tokens:
            union = len(tokens | other_tok)
            jaccard = len(tokens & other_tok) / union if union else 0.0
            assert jaccard < max_jaccard, f"too similar (Jaccard {jaccard:.2f}) to {other!r}: {question!r}"


def check_live() -> list[str]:
    """Run every reference with the pinned CLI (logged out, as the rubric does); problems found, if any."""
    from cli import run_hf  # type: ignore[import-not-found]

    def dig(data: Any, path: str) -> Any:  # as judged_rubrics.dig
        for part in path.split("."):
            data = data.get(part) if isinstance(data, dict) else None
        return data

    problems = []
    for _, question, ref in TEST_QUESTIONS:
        if not ref:
            continue
        try:
            if "fact" in ref:
                value = dig(run_hf(tuple(ref["fact"])), ref["path"])
                if value in (None, "", []):
                    problems.append(f"no {ref['path']}: {question}")
                else:
                    print(f"ok  {str(value)[:40]:<40} {question}")
            else:
                listing = run_hf(tuple(ref["ids"]))
                found = [str(item.get(ref.get("key", "id"))) for item in listing]
                if len(found) < ref["k"]:
                    problems.append(f"{len(found)} < k={ref['k']} items: {question}")
                else:
                    print(f"ok  {', '.join(found[:3])[:40]:<40} {question}")
        except Exception as exc:  # report every failing reference
            problems.append(f"{type(exc).__name__}: {str(exc)[:200]}: {question}")
    return problems


def rows() -> list[dict[str, Any]]:
    check_disjoint()
    return [
        {"question_id": question_id(question), "category": category, "question": question,
         "reference": json.dumps(reference) if reference else ""}
        for category, question, reference in TEST_QUESTIONS
    ]  # fmt: skip


CARD_SPLIT = """  - split: test
    path: data/test.jsonl
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Check disjointness and run every live reference")
    parser.add_argument("--push", help="Add the questions as split `test` of this dataset repo (seed untouched)")
    args = parser.parse_args()
    data = rows()
    refs = sum(1 for row in data if row["reference"])
    print(f"{len(data)} test questions, {refs} with live references; {dict(Counter(r['category'] for r in data))}")
    if args.check:
        problems = check_live()
        print("\n".join(problems) or "all references answered")
        if problems:
            raise SystemExit(1)
    if args.push:
        import io

        from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

        card = Path(hf_hub_download(args.push, "README.md", repo_type="dataset")).read_text()
        if "path: data/test.jsonl" not in card:
            card = card.replace("    path: data/seed.jsonl\n", "    path: data/seed.jsonl\n" + CARD_SPLIT, 1)
            card = card.rstrip() + (
                f"\n\nThe `test` split holds {len(data)} held-out questions (test_questions.py) in the seed split's "
                "category mix, disjoint from the seed questions and from the training questions of "
                "`agent-distillation-hf/hf-hub-questions-train`. It was added in its own commit; the seed split is "
                "unchanged.\n"
            )
        lines = "".join(json.dumps(row) + "\n" for row in data).encode()
        HfApi().create_commit(
            args.push, repo_type="dataset",
            commit_message=f"Add a held-out test split ({len(data)} questions); seed unchanged",
            operations=[CommitOperationAdd("data/test.jsonl", io.BytesIO(lines)),
                        CommitOperationAdd("README.md", io.BytesIO(card.encode()))],
        )  # fmt: skip
        print(f"pushed {len(data)} questions to {args.push} (split test)")


if __name__ == "__main__":
    main()
