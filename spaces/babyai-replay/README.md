# BabyAI replay Space: a teacher, its distilled student and the base model on one held-out level

A static Hugging Face Space for [`examples/babyai-repl`](../../examples/babyai-repl/README.md): recorded first attempts
of GLM-5.3-Flash, the recipe (a) Qwen3.5-4B student and the untrained Qwen3.5-4B on the same 100 test layouts of
PutNextS6N3, a level the student has no training traces of (teacher 100, student 33, base 3 solved).

Live: https://huggingface.co/spaces/agent-distillation-hf/babyai-repl-replay

Nothing runs live, so the Space needs no GPU, endpoint or token. The page (`index.html`, plain HTML and a canvas)
loads `data/index.json` and one JSON file per layout. For each model it shows the board, step by step, next to the
transcript (thinking, code, output), with the tool calls linked to the game steps they ran.

## Building the data

The boards are re-simulated from the action logs in the evaluation records, so they are exact; the transcripts come
from the same records ([babyai-repl-evals](https://huggingface.co/datasets/agent-distillation-hf/babyai-repl-evals)).

```bash
E=<babyai-repl-evals>/episodes
# 1. seeds (stage interpreter) -> frames (the environment server's interpreter, with minigrid)
python spaces/babyai-replay/seeds.py PutNextS6N3-full 0 100 \
  | $BABYAI_ENVD_PYTHON spaces/babyai-replay/frames.py PutNextS6N3-full frames.json \
      teacher=$E/teacher/test.jsonl A=$E/adapter/test.jsonl base=$E/base/test.jsonl
# 2. the page's data
python spaces/babyai-replay/build.py frames.json site/data \
  teacher=$E/teacher/test.jsonl A=$E/adapter/test.jsonl base=$E/base/test.jsonl
cp spaces/babyai-replay/index.html site/
```

`frames.py` reports any row whose replay disagrees with the logged mission, start layout or outcome (none for the
published records). `build.py` links a tool call to a game step only where the call's own output proves it (a printed
state, step counter or action list that matches the re-simulated game); other calls are shown unlinked.

What the page leaves out:

- Turns after the game has ended (the count is shown).
- The output of commands that inspect the machine instead of the game.
- The middle of very long thinking, code and outputs (marked where cut).

Upload `site/` to a Space with `sdk: static`.
