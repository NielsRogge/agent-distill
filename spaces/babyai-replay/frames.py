"""Re-simulate logged episodes step by step (run with the environment server's interpreter, the one with minigrid).

Usage: seeds.py <level> 0 100 | frames.py <level-key> <out.json> <label>=<records.jsonl> ...
Output: {row_id: {"mission", "grid0", "cap", "start", "labels": {label: {"steps": [...], "success", "done"}}}}.
Prints the rows whose replay disagrees with the logged mission, start layout or outcome (expected: none)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "babyai-repl"))
from envd import Game

level, out = sys.argv[1], sys.argv[2]
cfg = json.load(sys.stdin)
level_id, view, cap, SEEDS = cfg["level_id"], cfg["view"], cfg["cap"], cfg["seeds"]


def grid_rows(game):
    enc = game.base.grid.encode()  # [x][y][3], agent not included
    return [[list(map(int, enc[x][y])) for x in range(enc.shape[0])] for y in range(enc.shape[1])]


def state(game):
    col, row = game.base.agent_pos
    c = game.base.carrying
    return {
        "pos": [int(row), int(col)],
        "dir": int(game.base.agent_dir),
        "carry": [c.type, c.color] if c is not None else None,
    }


result, problems = {}, []
for spec in sys.argv[3:]:
    label, path = spec.split("=", 1)
    seen = set()
    for line in open(path):
        r = json.loads(line)
        rid = r["row_id"]
        if not rid.startswith(level + "-test-") or rid in seen:
            continue
        seen.add(rid)
        env = r["metadata"]["env"]
        idx = int(rid.rsplit("-", 1)[1])
        game = Game({"level": level_id, "seed": SEEDS[rid], "view": view, "step_cap": cap})
        if game.obs["mission"] != env["mission"]:
            problems.append((label, rid, "mission mismatch"))
            continue
        g0 = grid_rows(game)
        entry = result.setdefault(
            rid, {"mission": env["mission"], "grid0": g0, "cap": game.step_cap, "start": state(game), "labels": {}}
        )
        if entry["grid0"] != g0:
            problems.append((label, rid, "grid0 differs between runs"))
        steps, prev = [], g0
        for a in env["actions"]:
            game.step([a])
            g = grid_rows(game)
            changes = [[y, x, *g[y][x]] for y in range(len(g)) for x in range(len(g[0])) if g[y][x] != prev[y][x]]
            steps.append({"a": a, **state(game), "ch": changes})
            prev = g
        if bool(game.success) != bool(env["success"]):
            problems.append((label, rid, f"success replay {game.success} vs log {env['success']}"))
        entry["labels"][label] = {"steps": steps, "success": bool(game.success), "done": bool(game.done)}
json.dump(result, open(out, "w"))
print(f"{len(result)} rows; problems: {len(problems)}")
for p in problems[:20]:
    print(" ", p)
