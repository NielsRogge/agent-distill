"""Print the game seeds of one level's test rows as JSON, for frames.py (run with the stage interpreter).

Usage: seeds.py <level-key> <first> <last+1>"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent_distill.task import task_module

module = task_module(Path(__file__).resolve().parents[2] / "examples" / "babyai-repl")
level, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
level_id, view, cap = module.LEVELS[level]
seeds = {f"{level}-test-{i:04d}": module.seed_for(level, "test", i) for i in range(first, last)}
json.dump({"level_id": level_id, "view": view, "cap": cap, "seeds": seeds}, sys.stdout)
