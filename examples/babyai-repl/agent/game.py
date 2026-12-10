"""The game API preloaded in the agent's Python session (examples/babyai-repl). Talks to the episode's environment
server over its unix socket; holds no game logic and no level or seed (the agent's Python has no `minigrid`)."""

from __future__ import annotations

import json
import socket
from typing import Any

import numpy as np

OBJECTS = {"unseen": 0, "empty": 1, "wall": 2, "floor": 3, "door": 4, "key": 5, "ball": 6, "box": 7, "goal": 8,
           "lava": 9, "agent": 10}  # fmt: skip
COLORS = {"red": 0, "green": 1, "blue": 2, "purple": 3, "yellow": 4, "grey": 5}
STATES = {"open": 0, "closed": 1, "locked": 2}
DIRECTIONS = {0: "east", 1: "south", 2: "west", 3: "north"}
ACTIONS = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]

_OBJECT_NAMES = {v: k for k, v in OBJECTS.items()}
_COLOR_NAMES = {v: k for k, v in COLORS.items()}
_GLYPH = {"unseen": "  ", "empty": " .", "wall": "##", "floor": " .", "lava": "~~"}
_LETTER = {"door": "D", "key": "K", "ball": "A", "box": "B", "goal": "G"}
_COLOR_LETTER = {"red": "r", "green": "g", "blue": "b", "purple": "p", "yellow": "y", "grey": "x"}
_ARROWS = {0: ">", 1: "v", 2: "<", 3: "^"}


class GameError(RuntimeError):
    pass


class Obs:
    """One observation. `grid[row][col]` = (object, color, state) codes (see OBJECTS, COLORS, STATES).

    Partial view (7x7, egocentric): the agent stands at grid[6][3] and faces up (towards row 0); `direction` is its
    heading in the world (0 east, 1 south, 2 west, 3 north). Cells it cannot see are `unseen` (0).
    Full view: the whole level, rows top to bottom, with the agent's cell coded `agent` and `pos` = (row, col)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.view: str = data["view"]
        self.grid = np.asarray(data["grid"], dtype=np.uint8)
        self.direction: int = data["direction"]
        self.carrying = tuple(data["carrying"]) if data.get("carrying") else None
        self.pos = tuple(data["pos"]) if data.get("pos") else None

    def cell(self, row: int, col: int) -> tuple[str, str, int]:
        """(object name, color name, state) of one cell."""
        obj, color, state = (int(v) for v in self.grid[row, col])
        return _OBJECT_NAMES.get(obj, "?"), _COLOR_NAMES.get(color, "?"), state

    def find(self, obj: str, color: str | None = None) -> list[tuple[int, int]]:
        """(row, col) of every visible cell holding `obj` (and `color`, if given)."""
        mask = self.grid[:, :, 0] == OBJECTS[obj]
        if color is not None:
            mask &= self.grid[:, :, 1] == COLORS[color]
        return [(int(r), int(c)) for r, c in zip(*np.nonzero(mask), strict=True)]

    def text(self) -> str:
        rows = []
        for r in range(self.grid.shape[0]):
            line = []
            for c in range(self.grid.shape[1]):
                name, color, state = self.cell(r, c)
                if self.view == "partial" and (r, c) == (self.grid.shape[0] - 1, self.grid.shape[1] // 2):
                    line.append(" ^")
                elif name == "agent":
                    line.append(" " + _ARROWS.get(state, "?"))
                elif name in _LETTER:
                    letter = _LETTER[name]
                    if name == "door":
                        letter = {0: "d", 1: "D", 2: "L"}.get(state, "D")
                    line.append(letter + _COLOR_LETTER.get(color, "?"))
                else:
                    line.append(_GLYPH.get(name, "??"))
            rows.append("".join(line))
        head = f"view={self.view} facing={DIRECTIONS[self.direction]} carrying={self.carrying}"
        if self.pos is not None:
            head += f" pos={self.pos}"
        return head + "\n" + "\n".join(rows)

    def __str__(self) -> str:
        return self.text()

    __repr__ = __str__


class Step:
    """What `step()` returns: how many actions ran, whether the episode ended and whether the mission succeeded."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.ran: int = data["ran"]
        self.done: bool = data["done"]
        self.success: bool = data["success"]
        self.steps_left: int = data["steps_left"]
        self.obs = Obs(data)

    def __repr__(self) -> str:
        return f"Step(ran={self.ran}, done={self.done}, success={self.success}, steps_left={self.steps_left})"


class Client:
    def __init__(self, path: str) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.stream = self.sock.makefile("rwb")

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.stream.write((json.dumps(payload) + "\n").encode())
        self.stream.flush()
        line = self.stream.readline()
        if not line:
            raise GameError("the game server has closed (the episode is over)")
        reply = json.loads(line)
        if "error" in reply:
            raise GameError(reply["error"])
        return reply


def install(namespace: dict[str, Any], socket_path: str) -> None:
    """Preload the API into the session's namespace; `obs`, `done`, `success`, `steps_left` are refreshed after
    every `step()`."""
    client = Client(socket_path)

    def refresh(data: dict[str, Any]) -> None:
        namespace.update(obs=Obs(data), done=data["done"], success=data["success"], steps_left=data["steps_left"])

    def observe() -> Obs:
        """Fetch the current observation again (also refreshes `obs`)."""
        data = client.request({"op": "observe"})
        refresh(data)
        return namespace["obs"]

    def step(*actions: str) -> Step:
        """Run actions in order, e.g. step("forward", "forward", "left") or step(*plan). Stops early when the episode
        ends. Valid actions: left, right (turn 90 degrees), forward, pickup, drop, toggle (open/close a door, unlock
        with the matching key), done."""
        flat: list[str] = []
        for item in actions:
            flat.extend([item] if isinstance(item, str) else list(item))
        data = client.request({"op": "step", "actions": flat})
        refresh(data)
        return Step(data)

    data = client.request({"op": "observe"})
    namespace.update(OBJECTS=OBJECTS, COLORS=COLORS, STATES=STATES, DIRECTIONS=DIRECTIONS, ACTIONS=ACTIONS, np=np,
                     mission=data["mission"], step=step, observe=observe, Obs=Obs, GameError=GameError)  # fmt: skip
    refresh(data)
