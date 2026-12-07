"""Self-test of babyai-repl without a model (run with the stage interpreter, from the repo root):

    BABYAI_LEVELS=... python examples/babyai-repl/selftest.py [--seeds 20] [--split pilot]

1. Solvability through the agent's path: for each level and seed, the BabyAI bot (run on its own copy of the level,
   in the env-server interpreter) produces an action list; the test sends it through `py` -> kernel -> envd exactly
   as an agent would, then checks the stage's verdict (success, steps == bot steps).
2. Determinism: the same row gives the same first observation twice.
3. Output cap: a call printing 20k characters returns about 2k.
4. Leaks (agent-side interpreter): `import minigrid` fails.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent_distill.task import load_task, task_module

HERE = Path(__file__).resolve().parent
BOT = r"""
import json, sys, gymnasium as gym, minigrid
from minigrid.utils.baby_ai_bot import BabyAIBot
level, seed = sys.argv[1], int(sys.argv[2])
env = gym.make(level); env.reset(seed=seed); bot = BabyAIBot(env.unwrapped)
names = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]; actions = []
for _ in range(5000):
    a = bot.replan(); actions.append(names[int(a)])
    _, r, t, tr, _ = env.step(a)
    if t or tr: break
print(json.dumps(actions))
"""


def run_py(workspace: Path, code: str) -> str:
    done = subprocess.run(["py"], input=code, text=True, capture_output=True, cwd=workspace, timeout=120)
    return done.stdout + done.stderr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--split", default="pilot")
    args = parser.parse_args()
    if shutil.which("py") is None:
        sys.exit("py is not on PATH")
    task = load_task(HERE / "task.py")
    mod = task_module(HERE / "task.py")
    envd_python = os.environ.get("BABYAI_ENVD_PYTHON", "/opt/babyai/private/envd-venv/bin/python")
    rows = [r for r in task.dataset.loader(args.split) if r["index"] < args.seeds]
    failures = 0
    by_level: dict[str, list[str]] = {}
    started = time.time()
    for row in rows:
        level_id, _, _ = mod.LEVELS[row["level"]]
        seed = mod.seed_for(row["level"], row["split"], row["index"])
        bot = subprocess.run([envd_python, "-I", "-c", BOT, level_id, str(seed)], capture_output=True, text=True,
                             timeout=120)  # fmt: skip
        actions = json.loads(bot.stdout.strip().splitlines()[-1])
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            task.setup(row, workspace)
            prompt = task.render_prompt(row)
            out = ""
            for i in range(0, len(actions), 25):  # in batches, like an agent would
                out = run_py(workspace, f"r = step(*{json.dumps(actions[i : i + 25])})\nprint(r)")
            verdict = task.collect(row)
        ok = verdict["success"] and verdict["steps"] == len(actions) and verdict["bot_steps"] == len(actions)
        by_level.setdefault(row["level"], []).append("ok" if ok else "FAIL")
        if not ok:
            failures += 1
            print(f"FAIL {row['row_id']}: bot {len(actions)} actions, verdict {verdict | {'actions': '...'}}, "
                  f"last output {out!r}, prompt {prompt[:80]!r}")  # fmt: skip
    for level, marks in by_level.items():
        print(f"{level}: {marks.count('ok')}/{len(marks)} solved through py")

    row = rows[0]
    firsts = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as tmp:
            task.setup(row, Path(tmp))
            firsts.append(run_py(Path(tmp), "print(mission); print(obs); print(obs.grid.tolist())"))
            task.collect(row)
    print("determinism:", "ok" if firsts[0] == firsts[1] else "FAIL")
    failures += firsts[0] != firsts[1]

    with tempfile.TemporaryDirectory() as tmp:
        task.setup(row, Path(tmp))
        long = run_py(Path(tmp), "print('x' * 20000)")
        leak = run_py(Path(tmp), "import minigrid")
        err = run_py(Path(tmp), "step('fly')")
        task.collect(row)
    print("output cap:", len(long), "chars", "ok" if len(long) < 2200 else "FAIL")
    failures += len(long) >= 2200
    print("import minigrid in the agent's session:", "blocked" if "ModuleNotFoundError" in leak else f"FAIL {leak!r}")
    failures += "ModuleNotFoundError" not in leak
    print("bad action reported:", "ok" if "unknown actions" in err else f"FAIL {err!r}")
    print(f"{len(rows)} episodes in {time.time() - started:.0f}s; failures: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
