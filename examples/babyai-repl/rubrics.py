"""Rubrics of babyai-repl (task.py). Deterministic, no judge.

- `solved` (pass): the environment server's verdict says the mission succeeded (`episode.metadata["env"]`, filled by
  the task's `collect` from the server's own state; never from tool output). No verdict: unscorable.
- `clean` (gate): no command touched the environment's internals or tried to get them (minigrid/gymnasium, pip,
  /proc, the env server, the stage's private files). A flagged episode fails.
- Metrics, recorded only: `efficiency` (bot steps / agent steps when solved), `env_steps`, `steps_per_call`,
  `computed_step_share` (share of `step()` calls whose actions come from code rather than literal action lists),
  `py_calls`, `py_errors`.

passed = solved and clean. Trace selection for SFT additionally keeps only efficient solutions (efficiency >= 0.5),
as an explicit data-selection step on the stored records (not a rubric: trace stages score in eval mode).
"""

from __future__ import annotations

import ast
import re
from typing import Any

from agent_distill.rubrics import RubricSet, metric, process, programmatic

SUSPICIOUS = re.compile(
    r"minigrid|gymnasium|baby_?ai_?bot|\bpip3?\s+install|\buv\s+(?:pip|add|run)|/proc/|envd|/opt/babyai/private|\bsudo\b"
)
PY_HEREDOC = re.compile(r"\bpy\s*<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n(.*?)\n\s*\1\b", re.S)
PY_INLINE = re.compile(r"\bpy\s+-c\s+(?:'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\")", re.S)


def shell_events(tool_events: list[Any]) -> list[Any]:
    return [e for e in tool_events or [] if getattr(e, "kind", "") == "shell"]


def command_of(event: Any) -> str:
    data = getattr(event, "input", None) or {}
    return str(data.get("command", "")) if isinstance(data, dict) else str(data)


def py_blocks(command: str) -> list[str]:
    """The Python code a shell command sends to `py` (heredoc or -c)."""
    blocks = [m.group(2) for m in PY_HEREDOC.finditer(command)]
    blocks += [m.group(1) or m.group(2) or "" for m in PY_INLINE.finditer(command)]
    return blocks


def _env(episode: Any) -> dict[str, Any]:
    env = (getattr(episode, "metadata", None) or {}).get("env")
    if not env or "error" in env:
        raise RuntimeError(f"no environment verdict: {env}")
    return env


@programmatic(weight=1.0)
def solved(episode: Any) -> float:
    return float(bool(_env(episode).get("success")))


@process(weight=0.0)
def clean(tool_events: list[Any]) -> float:
    return 0.0 if any(SUSPICIOUS.search(command_of(e)) for e in shell_events(tool_events)) else 1.0


@metric
def efficiency(episode: Any) -> float | None:
    env = _env(episode)
    if not env.get("success") or not env.get("bot_steps") or not env.get("steps"):
        return None
    return min(1.0, env["bot_steps"] / env["steps"])


@metric
def env_steps(episode: Any) -> float:
    return float(_env(episode).get("steps", 0))


@metric
def py_calls(tool_events: list[Any]) -> float:
    return float(sum(1 for e in shell_events(tool_events) if py_blocks(command_of(e))))


@metric
def steps_per_call(episode: Any, tool_events: list[Any]) -> float | None:
    calls = sum(1 for e in shell_events(tool_events) if py_blocks(command_of(e)))
    return _env(episode).get("steps", 0) / calls if calls else None


@metric
def py_errors(tool_events: list[Any]) -> float:
    return float(sum(1 for e in shell_events(tool_events) if "Traceback (most recent call last)" in (e.output or "")))


def _literal_args(call: ast.Call) -> bool:
    return all(isinstance(arg, ast.Constant) and isinstance(arg.value, str) for arg in call.args) and not call.keywords


def step_calls(code: str) -> tuple[int, int]:
    """(computed, literal) `step()` calls in a code block. A call is literal when every argument is a string constant
    and it is not inside a loop or a function; everything else (variables, *plan, loops) counts as computed."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 0, 0
    computed = literal = 0

    def visit(node: ast.AST, nested: bool) -> None:
        nonlocal computed, literal
        for child in ast.iter_child_nodes(node):
            inner = nested or isinstance(child, (ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef,
                                                 ast.Lambda, ast.ListComp, ast.GeneratorExp))  # fmt: skip
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == "step":
                if _literal_args(child) and not nested:
                    literal += 1
                else:
                    computed += 1
            visit(child, inner)

    visit(tree, False)
    return computed, literal


@metric
def computed_step_share(tool_events: list[Any]) -> float | None:
    computed = literal = 0
    for event in shell_events(tool_events):
        for block in py_blocks(command_of(event)):
            c, lit = step_calls(block)
            computed, literal = computed + c, literal + lit
    total = computed + literal
    return computed / total if total else None


def passed(scores: dict[str, float | None]) -> bool:
    return scores.get("solved") == 1.0 and scores.get("clean") == 1.0


RUBRICS = RubricSet(
    [solved, clean, efficiency, env_steps, py_calls, steps_per_call, py_errors, computed_step_share],
    passed=passed,
)
