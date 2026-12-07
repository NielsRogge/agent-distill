"""Random-policy floor for babyai-repl (no model; run as the stage user, from the repo root):

    BABYAI_LEVELS=... python examples/babyai-repl/randomtest.py [--split test] [--seeds 100] [--repeats 1]

Each episode sends the level's whole step budget of uniformly random actions (excluding `done`, which ends GoTo
episodes as failures) through `py`, in one call. Prints solved counts per level.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent_distill.task import load_task

HERE = Path(__file__).resolve().parent
DRIVER = """
import random
random.seed({seed})
r = step(*[random.choice(ACTIONS[:-1]) for _ in range(steps_left)])
print(r)
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if shutil.which("py") is None:
        sys.exit("py is not on PATH")
    task = load_task(HERE / "task.py")
    rows = [r for r in task.dataset.loader(args.split) if r["index"] < args.seeds]
    solved: dict[str, list[int]] = {}
    for row in rows:
        for repeat in range(args.repeats):
            with tempfile.TemporaryDirectory() as tmp:
                task.setup(row, Path(tmp))
                subprocess.run(["py"], input=DRIVER.format(seed=repeat), text=True, capture_output=True, cwd=tmp,
                               timeout=300)  # fmt: skip
                verdict = task.collect(row)
            solved.setdefault(row["level"], []).append(int(verdict["success"]))
    for level, marks in solved.items():
        print(f"{level}: random policy solved {sum(marks)}/{len(marks)} ({100 * sum(marks) / len(marks):.0f}%)")


if __name__ == "__main__":
    main()
