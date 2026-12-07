"""BabyAI environment server for one episode (examples/babyai-repl).

Started by the task's `setup` in the stage process, with its own interpreter (a venv holding `minigrid`, which the
agent's Python never has). The stage sends one JSON config line on stdin:

    {"level": "BabyAI-PutNextLocal-v0", "seed": <int>, "view": "partial" | "full", "step_cap": <int>,
     "socket": "<workspace>/.game/env.sock", "timeout": <seconds>}

and reads one "ready" line on stdout ({"ready": true, "mission": ...}). The agent's kernel then talks to the unix
socket (one JSON request per line: {"op": "observe"} or {"op": "step", "actions": [...]}). When the episode is over the
stage writes {"op": "verdict"} on stdin and reads the verdict line: the action log, success, steps used, and the
BabyAI bot's step count on the same seed (for the efficiency metric). The verdict never touches the disk, so the agent
cannot forge it. The server exits after the verdict, when stdin closes, or after `timeout` seconds.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time

import gymnasium as gym
import minigrid  # noqa: F401  (registers the BabyAI environments)
from minigrid.utils.baby_ai_bot import BabyAIBot
from minigrid.wrappers import FullyObsWrapper

ACTIONS = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]
MAX_ACTIONS_PER_REQUEST = 1000


def bot_steps(level: str, seed: int, limit: int = 5000) -> int | None:
    """Steps the BabyAI bot needs from the same initial state (None if it fails within `limit`)."""
    env = gym.make(level)
    env.reset(seed=seed)
    bot = BabyAIBot(env.unwrapped)
    for step in range(1, limit + 1):
        _, reward, terminated, truncated, _ = env.step(bot.replan())
        if terminated or truncated:
            return step if reward > 0 else None
    return None


class Game:
    def __init__(self, config: dict) -> None:
        self.level, self.seed, self.view = config["level"], int(config["seed"]), config.get("view", "partial")
        env = gym.make(self.level)
        self.env = FullyObsWrapper(env) if self.view == "full" else env
        self.obs, _ = self.env.reset(seed=self.seed)
        self.base = self.env.unwrapped
        self.step_cap = min(int(config["step_cap"]), int(self.base.max_steps))
        self.steps = 0
        self.done = False
        self.success = False
        self.actions: list[str] = []
        self.lock = threading.Lock()

    def observation(self) -> dict:
        grid = self.obs["image"].transpose(1, 0, 2)  # minigrid indexes [x][y]; the agent API uses [row][col]
        carrying = self.base.carrying
        data = {
            "view": self.view,
            "grid": grid.tolist(),
            "direction": int(self.base.agent_dir),
            "carrying": [carrying.type, carrying.color] if carrying is not None else None,
            "mission": self.obs["mission"],
            "steps_used": self.steps,
            "steps_left": max(0, self.step_cap - self.steps),
            "done": self.done,
            "success": self.success,
        }
        if self.view == "full":
            col, row = self.base.agent_pos
            data["pos"] = [int(row), int(col)]
        return data

    def step(self, actions: list) -> dict:
        if not isinstance(actions, list) or len(actions) > MAX_ACTIONS_PER_REQUEST:
            return {"error": f"actions must be a list of at most {MAX_ACTIONS_PER_REQUEST} names"}
        bad = [a for a in actions if a not in ACTIONS]
        if bad:
            return {"error": f"unknown actions {bad[:5]}; valid: {ACTIONS}"}
        ran = 0
        with self.lock:
            for name in actions:
                if self.done:
                    break
                self.obs, reward, terminated, truncated, _ = self.env.step(ACTIONS.index(name))
                self.steps += 1
                ran += 1
                self.actions.append(name)
                if terminated or truncated or self.steps >= self.step_cap:
                    self.done = True
                    self.success = bool(terminated and reward > 0)
            return {"ran": ran, **self.observation()}

    def handle(self, request: dict) -> dict:
        op = request.get("op")
        if op == "observe":
            with self.lock:
                return self.observation()
        if op == "step":
            return self.step(request.get("actions"))
        return {"error": f"unknown op {op!r}"}


def serve(game: Game, path: str, stop: threading.Event) -> None:
    if os.path.exists(path):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    os.chmod(path, 0o777)  # the agent's UID connects after the stage hands it the workspace
    server.listen(4)
    server.settimeout(0.5)

    def client(conn: socket.socket) -> None:
        with conn, conn.makefile("rwb") as stream:
            for line in stream:
                try:
                    reply = game.handle(json.loads(line))
                except Exception as exc:  # a malformed request must not kill the server
                    reply = {"error": f"{type(exc).__name__}: {exc}"}
                stream.write((json.dumps(reply) + "\n").encode())
                stream.flush()

    while not stop.is_set():
        try:
            conn, _ = server.accept()
        except TimeoutError:
            continue
        except OSError:
            break
        threading.Thread(target=client, args=(conn,), daemon=True).start()
    server.close()


def main() -> None:
    # minigrid prints ("Sampling rejected: ...") to stdout: the protocol gets its own copy of stdout, and everything
    # else written to fd 1 goes to stderr.
    proto = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    config = json.loads(sys.stdin.readline())
    game = Game(config)
    best = bot_steps(game.level, game.seed)
    stop = threading.Event()
    threading.Thread(target=serve, args=(game, config["socket"], stop), daemon=True).start()
    for _ in range(100):  # wait for the socket before reporting ready
        if os.path.exists(config["socket"]):
            break
        time.sleep(0.02)
    print(
        json.dumps({"ready": True, "mission": game.obs["mission"], "view": game.view, "step_cap": game.step_cap}),
        file=proto,
        flush=True,
    )
    deadline = time.monotonic() + float(config.get("timeout", 1800))
    result: dict = {}

    def wait_stdin() -> None:
        line = sys.stdin.readline()
        result["request"] = line

    reader = threading.Thread(target=wait_stdin, daemon=True)
    reader.start()
    reader.join(max(0.0, deadline - time.monotonic()))
    stop.set()
    with game.lock:
        verdict = {
            "level": game.level,
            "view": game.view,
            "success": game.success,
            "done": game.done,
            "steps": game.steps,
            "step_cap": game.step_cap,
            "bot_steps": best,
            "actions": game.actions,
            "mission": game.obs["mission"],
        }
    if result.get("request"):
        print(json.dumps(verdict), file=proto, flush=True)


if __name__ == "__main__":
    main()
