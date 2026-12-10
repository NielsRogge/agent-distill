"""Race core: one question, two agents (the teacher and its distilled student) in the same pinned harness.

Everything comes from the library and the run configs named in race.toml: the task (prompt, tools, skills, MCP
servers, rubrics), the teacher and student profiles, the harness adapter (Pi or OpenCode, loaded with
`isolate_episodes=True`: every episode its own process or server, workspace and, where the process may switch users,
UID) and the run's evaluation limits. Each race runs both episodes concurrently through the adapter's `run_episode`;
its live event feed (`on_event`: Pi's JSON event stream, or OpenCode's `/event` bus) drives the live view, and the
finished episodes are graded with the task's rubric set in eval mode, exactly as the `eval` stage grades them.

Credentials: the agents run shell commands and read untrusted content. They never see a credential: the adapters start
them with a credential-free environment, and both endpoints (the router for the teacher, the Inference Endpoint for the
student) are reached through the library's per-episode key proxy, which holds the token in this process only.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import config as race_config
import httpx
from live import AgentRun

from agent_distill.episode import Episode
from agent_distill.harnesses import isolation
from agent_distill.harnesses.base import Endpoint, default_cache, load_harness
from agent_distill.rubrics.core import episode_context
from agent_distill.stages.eval import select_rows

CONFIG = race_config.load()
ENDPOINT_URL = os.environ.get("ENDPOINT_URL", "").rstrip("/")
WAKE_TIMEOUT = float(os.environ.get("WAKE_TIMEOUT", "900"))

# --------------------------------------------------------------------------------------------------
# Questions: each race's evaluation rows (the split and limit the published numbers were measured on)
# --------------------------------------------------------------------------------------------------

_rows: dict[str, list[dict[str, Any]]] = {}
_rows_ready = threading.Event()


def _load_rows() -> None:
    for race in CONFIG.races:
        try:
            task = race.task()
            rows = select_rows(task, race.split, limit=race.limit)
            _rows[race.id] = [{**row, "_id": task.row_id(row)} for row in rows]
        except Exception as exc:
            print(f"[race] could not load {race.id} questions: {exc}", flush=True)
            _rows[race.id] = []
    _rows_ready.set()


threading.Thread(target=_load_rows, daemon=True).start()


OPEN_ENDED_PREFIX = "open-ended:"


def questions(race_id: str) -> list[dict[str, str]]:
    _rows_ready.wait(120)
    race = CONFIG.race(race_id)
    featured = [{"id": OPEN_ENDED_PREFIX + q["id"], "question": q["question"], "kind": "open-ended"}
                for q in race.open_ended]  # fmt: skip
    task = race.task()

    def label(row: dict[str, Any]) -> str:
        if race.label_field and row.get(race.label_field):
            return str(row[race.label_field])
        return str(task.render_prompt({k: v for k, v in row.items() if k != "_id"}))

    return featured + [{"id": row["_id"], "question": label(row), "kind": "test"} for row in _rows.get(race_id, [])]


def find_open_ended(race_id: str, question_id: str) -> dict[str, str] | None:
    key = question_id.removeprefix(OPEN_ENDED_PREFIX)
    return next((q for q in CONFIG.race(race_id).open_ended if q["id"] == key), None)


def find_row(race_id: str, row_id: str) -> dict[str, Any] | None:
    _rows_ready.wait(120)
    return next((row for row in _rows.get(race_id, []) if row["_id"] == row_id), None)


# --------------------------------------------------------------------------------------------------
# Thinking tokens: the student's reasoning counted with its own tokenizer (cheap, local)
# --------------------------------------------------------------------------------------------------

_tokenizer: Any = None


def _load_tokenizer() -> None:
    global _tokenizer
    with suppress(Exception):
        from tokenizers import Tokenizer

        _tokenizer = Tokenizer.from_pretrained(CONFIG.student().model)


threading.Thread(target=_load_tokenizer, daemon=True).start()


def count_tokens(text: str) -> int | None:
    if _tokenizer is None:
        return None
    if not text:
        return 0
    return len(_tokenizer.encode(text, add_special_tokens=False).ids)


# --------------------------------------------------------------------------------------------------
# The student endpoint: wait out a scale-to-zero cold start before the race starts (fair start)
# --------------------------------------------------------------------------------------------------


class EndpointRefused(RuntimeError):
    """The endpoint answered, but refused this Space's token (a missing or under-scoped `HF_TOKEN` secret)."""


async def endpoint_ready(wait: float = 5) -> bool:
    """Whether the student endpoint serves now. Raises `EndpointRefused` on 401/403: waiting would not help."""
    if not ENDPOINT_URL:
        return False
    try:
        async with httpx.AsyncClient(timeout=wait) as client:
            response = await client.get(f"{ENDPOINT_URL}/v1/models", headers=_auth())
    except httpx.HTTPError:
        return False
    if response.status_code in (401, 403):
        raise EndpointRefused(
            f"the student endpoint refused this Space's token (HTTP {response.status_code}); its HF_TOKEN secret "
            "needs inference.endpoints.infer.write on the endpoint's namespace"
        )
    return response.status_code == 200


def _auth() -> dict[str, str]:
    token = os.environ.get("HF_TOKEN", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


async def wake_endpoint() -> bool:
    """Wait until the endpoint answers; a request to a scaled-to-zero endpoint is what starts its cold start."""
    deadline = time.monotonic() + WAKE_TIMEOUT
    while time.monotonic() < deadline:
        if await endpoint_ready(wait=30):
            return True
        await asyncio.sleep(5)
    return False


# Agent isolation: checked once at startup (as the stage does before any spend), shown in /api/status: the process-wide
# preflight, then each race harness's own check (an agent UID runs the pinned binary).
ISOLATION: dict[str, Any] = {"mode": isolation.mode(), "ok": None, "error": None, "harnesses": {}}


def load_isolated(profile: Any) -> Any:
    """The race's adapter, asked to isolate every episode (Pi always does; OpenCode 1.x then starts a private server
    per episode). An adapter that cannot refuses here, before any race."""
    return load_harness(profile, isolate_episodes=True)


def _preflight() -> None:
    try:
        isolation.preflight()
        ISOLATION["ok"] = True
    except Exception as exc:  # reported; every race's session runs it again and refuses
        ISOLATION.update(ok=False, error=str(exc)[:300])
    profiles = {race.config.harness: race.harness() for race in CONFIG.races}
    for harness_id, profile in profiles.items():
        try:
            mode = load_isolated(profile).check_isolation(default_cache())
            ISOLATION["harnesses"][harness_id] = {"ok": True, "mode": mode}
        except Exception as exc:
            ISOLATION["harnesses"][harness_id] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
            ISOLATION.update(ok=False, error=f"{harness_id}: {exc}"[:300])


threading.Thread(target=_preflight, daemon=True).start()


# --------------------------------------------------------------------------------------------------
# Grading: the task's rubric set in eval mode (as the `eval` stage scores)
# --------------------------------------------------------------------------------------------------


async def grade(race: race_config.Race, episode: Episode, row: dict[str, Any]) -> dict[str, Any]:
    task = race.task()
    clean = {k: v for k, v in row.items() if k != "_id"}
    try:
        result = await task.rubrics.ascore(episode_context(episode, clean, task=task, limits=race.limits()),
                                           mode="eval")  # fmt: skip
    except Exception as exc:
        return {"passed": None, "error": f"{type(exc).__name__}: {exc}"[:300], "scores": {}}
    shown = {r.name: result.scores.get(r.name) for r in task.rubrics if r.kind != "metric"}
    return {
        "passed": None if result.errored else result.passed,
        "scores": shown,
        "error": "; ".join(f"{k}: {v}" for k, v in result.errors.items())[:300] or None,
    }


# --------------------------------------------------------------------------------------------------
# A race
# --------------------------------------------------------------------------------------------------


@dataclass
class Race:
    race: race_config.Race
    question: str
    row: dict[str, Any] | None  # a dataset row (graded) or None (a typed question: not graded)
    teacher: AgentRun = field(init=False)
    student: AgentRun = field(init=False)
    started: float = field(default_factory=time.monotonic)
    graded: bool = False
    open_ended: dict[str, str] | None = None  # a featured open-ended question (raced, not graded here)

    def __post_init__(self) -> None:
        teacher = self.race.teacher()
        self.teacher = AgentRun("teacher", teacher.model.split("/")[-1], teacher.model)
        self.student = AgentRun("student", self.race.student_label, self.race.adapter, count_thinking=True,
                                count_tokens=count_tokens)  # fmt: skip
        self.price_in, self.price_out = teacher.price.input, teacher.price.output

    def frame(self) -> dict[str, Any]:
        gpu = CONFIG.endpoint.price_per_hour
        limits = self.race.limits()
        snaps = {s: getattr(self, s).snapshot(self.price_in, self.price_out, gpu) for s in ("teacher", "student")}
        finished = [s for s in snaps.values() if s["status"] == "done" and s["answer"]]
        first = min(finished, key=lambda s: s["elapsed"])["side"] if finished else None
        return {
            "t": round(time.monotonic() - self.started, 2),
            "race": {
                "id": self.race.id,
                "name": self.race.name,
                "harness": self.race.config.harness,
                "question": self.question,
                "row_id": (self.row or {}).get("_id"),
                "graded": self.row is not None,
                "open_ended": self.open_ended,
                "open_ended_note": self.race.open_ended_note if self.open_ended else "",
                "limits": {"timeout": limits.timeout, "max_tool_calls": limits.max_tool_calls},
            },
            **snaps,
            "first": first,
            "isolation": isolation.mode(),
        }

    async def run(self) -> None:
        task = self.race.task()
        limits = self.race.limits()
        row = self.row or {self.race.question_field: self.question}
        row = {k: v for k, v in row.items() if k != "_id"}
        if self.row is None:  # a typed or open-ended question has no row of the race's dataset
            label = "open-ended-" + self.open_ended["id"] if self.open_ended else "typed"
            task = dataclasses.replace(task, row_id=lambda _row: label)
        self.student.status = "waking"
        try:
            if not await endpoint_ready() and not await wake_endpoint():
                self.student.status, self.student.error = "done", "the student's endpoint did not wake up"
        except EndpointRefused as exc:
            self.student.status, self.student.error = "done", str(exc)
        harness = load_isolated(self.race.harness())
        endpoints: list[tuple[AgentRun, Endpoint]] = [(self.teacher, self.race.teacher_endpoint())]
        if self.student.status != "done":
            endpoints.append((self.student, self.race.student_endpoint(ENDPOINT_URL)))
        self.started = time.monotonic()
        async with harness.session([e for _, e in endpoints], cache=default_cache(), task=task) as runner:

            async def one(run: AgentRun, endpoint: Endpoint) -> None:
                run.status, run.started = "running", time.monotonic()
                try:
                    run.episode = await harness.run_episode(runner, task, row, endpoint, limits,
                                                            on_event=run.on_event)  # fmt: skip
                    if run.episode.failure:
                        run.error = run.episode.failure
                    elif run.episode.answer is None and run.episode.answer_error:
                        run.error = run.episode.answer_error
                except Exception as exc:
                    run.error = f"{type(exc).__name__}: {exc}"[:300]
                finally:
                    run.finished = time.monotonic()
                    run.status = "done"

            await asyncio.gather(*(one(run, endpoint) for run, endpoint in endpoints))
        if self.row is not None:
            for run in (self.teacher, self.student):
                if run.episode is not None:
                    run.grade = await grade(self.race, run.episode, self.row)
        self.graded = True
