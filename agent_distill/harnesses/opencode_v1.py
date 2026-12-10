"""The `opencode@1.2.4` harness adapter (DESIGN.md §6).

Ported from url-extraction `harness/opencode.py` (`run_one`, `message_body`, `opencode_server`): one
`opencode serve` per session, an episode is a session whose prompt request carries the system prompt, the tool
toggles and the structured-output schema (`format: json_schema`). `POST /session/{id}/message` blocks until the
turn ends; a watchdog aborts the session at the tool-call limit, and when the provider rejects native structured
output the prompt is retried asking for a JSON-only message. Messages become an `Episode` through
`opencode_v1_reader`, the reader that rescored every published url-extraction record.

Two options, both off in the pipeline's stages:

- `run_episode(..., on_event=...)`: a live feed of the episode's events (OpenCode's `/event` bus, filtered to the
  episode's session: message and part updates, text and reasoning deltas, tool states with input and output). The
  episode is still read from the session's messages once the turn has ended, so it is the same with or without it.
- `OpenCodeV1(profile, isolate_episodes=True)`: every episode gets its own `opencode serve`, workspace and home,
  started as its own unprivileged UID when this process is root (`isolation`), behind a random password, with the
  model reached through its own key proxy. Agents of different episodes cannot read each other's files or drive
  each other's server, and none can read this process's environment, memory or files (the race Space).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from agent_distill.config import HarnessProfile
from agent_distill.episode import Episode
from agent_distill.harnesses import isolation, opencode
from agent_distill.harnesses.base import Endpoint, HarnessError
from agent_distill.harnesses.opencode_v1_reader import episode_from_messages
from agent_distill.task import FileAnswer, Limits, Task

# Every tool OpenCode 1.2.4 knows; the request enables only those the task's tool kinds map to.
OPENCODE_TOOLS = (
    "invalid", "question", "bash", "read", "glob", "grep", "edit", "write", "task", "webfetch", "todowrite",
    "websearch", "codesearch", "skill", "apply_patch",
)  # fmt: skip
KIND_TOOLS = {
    "shell": ("bash",),
    "fetch": ("webfetch",),
    "read": ("read",),
    "search": ("grep", "glob"),
    "edit": ("edit", "apply_patch"),
    "write": ("write",),
}
SESSION_PERMISSIONS = [
    {"permission": "*", "pattern": "*", "action": "allow"},
    {"permission": "external_directory", "pattern": "*", "action": "deny"},
    {"permission": "doom_loop", "pattern": "*", "action": "deny"},
]
STRUCTURED_OUTPUT_RETRY = (
    "The provider rejected native structured output. Complete the task above and return only one JSON object "
    "with {fields}."
)


def allowed_tools(kinds: tuple[str, ...] | list[str]) -> set[str]:
    return {tool for kind in kinds for tool in KIND_TOOLS.get(kind, ())}


def message_body(task: Task, row: dict[str, Any], model: tuple[str, str], *, structured: bool = True) -> dict[str, Any]:
    """The prompt request: system prompt, tool toggles, structured-output schema, user prompt."""
    allowed = allowed_tools(task.tools)
    body: dict[str, Any] = {
        "model": {"providerID": model[0], "modelID": model[1]},
        "system": task.system_prompt_for("opencode", "1.2.4", "native"),
        "tools": {name: name in allowed for name in OPENCODE_TOOLS},
    }
    schema = task.answer_schema()
    if structured and schema is not None:
        body["format"] = {"type": "json_schema", "schema": schema, "retryCount": 2}
        body["parts"] = [{"type": "text", "text": task.render_prompt(row)}]
    elif structured:
        body["parts"] = [{"type": "text", "text": task.render_prompt(row)}]
    else:
        fields = list((schema or {}).get("properties", {}))
        listed = ", ".join(fields[:-1]) + f", and {fields[-1]}" if len(fields) > 1 else "".join(fields)
        body["parts"] = [{"type": "text", "text": STRUCTURED_OUTPUT_RETRY.format(fields=listed)}]
    if body["system"] is None:
        del body["system"]
    return body


async def raw_json(client: httpx.AsyncClient, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    response = await client.request(method.upper(), path, json=body)
    response.raise_for_status()
    return response.json()


EventCallback = Callable[[dict[str, Any]], None]


def event_session(event: dict[str, Any]) -> str | None:
    """The session an OpenCode bus event belongs to (None for server-wide events)."""
    props = event.get("properties") or {}
    if not isinstance(props, dict):
        return None
    for holder in (props, props.get("info"), props.get("part")):
        if isinstance(holder, dict) and holder.get("sessionID"):
            return str(holder["sessionID"])
    return None


async def follow_events(client: httpx.AsyncClient, session_id: str, on_event: EventCallback, connected: asyncio.Event,
                        idle: asyncio.Event) -> None:  # fmt: skip
    """Hand every event of `session_id` on the server's `/event` stream to `on_event` until cancelled.

    Sets `connected` once subscribed (or once subscribing failed: the episode never waits on the live view) and `idle`
    when the session goes idle. A record that does not parse, or a callback that raises, never stops the episode.
    """
    try:
        async with client.stream("GET", "/event", timeout=httpx.Timeout(None, connect=10)) as response:
            response.raise_for_status()
            data: list[str] = []
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    data.append(line[5:].removeprefix(" "))
                    continue
                if line or not data:
                    continue
                raw, data = "\n".join(data), []
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "server.connected":
                    connected.set()
                if event_session(event) != session_id:
                    continue
                if event.get("type") == "session.idle":
                    idle.set()
                try:
                    on_event(event)
                except Exception:  # a broken observer must not cost the episode
                    pass
    except (httpx.HTTPError, ValueError):
        pass
    finally:
        connected.set()


@dataclass
class Runner:
    """A running OpenCode 1.2.4 server and an HTTP client for it."""

    server: opencode.Server
    client: httpx.AsyncClient


@dataclass
class IsolatedRunner:
    """What per-episode servers start from: the pinned binary, the warmed shared cache and the server config."""

    executable: Path
    shared: Path
    task: Task | None
    request_timeout: float = 600
    plugins: list[str] = field(default_factory=list)


class OpenCodeV1:
    def __init__(
        self,
        profile: HarnessProfile,
        *,
        answer_retry: bool = False,
        workdir_guard: bool = True,
        isolate_episodes: bool = False,
    ) -> None:
        if not profile.version.startswith("1."):
            raise ValueError(f"OpenCodeV1 cannot run OpenCode {profile.version}")
        if answer_retry:
            raise ValueError("answer_retry is for OpenCode 2.x (1.x forces a tool call on every turn)")
        self.profile = profile
        self.name = profile.name
        self.version = profile.version
        self.workdir_guard = workdir_guard
        self.isolate_episodes = isolate_episodes

    def install(self, cache: Path | None = None) -> Path:
        return opencode.install(self.profile, cache)

    def plugins(self) -> list[str]:
        return opencode.with_workdir_guard({}, self.workdir_guard).get("plugin", [])

    def prepare(self, cache: Path | None = None) -> Path:
        """Install the pinned binary and warm the shared cache per-episode servers read (`opencode.warm_shared`)."""
        executable = self.install(cache)
        opencode.warm_shared(executable, self.version, self.plugins())
        return executable

    def agent_paths(self, executable: Path) -> list[Path]:
        """What an agent's UID must be able to read: the binary and the warmed cache next to it, the plugins, and
        what the task's workspace tools run with (the stage's Python, Chromium)."""
        from agent_distill.harnesses.pi import task_tool_paths

        plugins = [Path(uri.removeprefix("file://")).parent for uri in self.plugins()]
        return [executable.parent, *plugins, *task_tool_paths()]

    def check_isolation(self, cache: Path | None = None) -> str:
        """Raise unless an agent can run the pinned binary as its own user; return how agents run."""
        executable = self.prepare(cache)
        isolation.preflight()
        if not isolation.enabled():
            return f"{isolation.mode()}; own server, workspace and password per episode"
        isolation.grant_read(self.agent_paths(executable))
        import subprocess

        home = Path(tempfile.mkdtemp(prefix="agent-distill-opencode-check-"))
        try:
            with isolation.agent_user() as uid:
                assert uid is not None
                isolation.give(home, uid)
                done = subprocess.run([str(executable), "--version"], user=uid, group=uid, extra_groups=[], cwd=home,
                                      env={"PATH": "/usr/bin:/bin", "HOME": str(home)}, capture_output=True, text=True,
                                      timeout=60)  # fmt: skip
        finally:
            shutil.rmtree(home, ignore_errors=True)
        if opencode.parse_version(done.stdout or done.stderr) != self.version:
            raise RuntimeError(f"an agent UID cannot run {executable}: {(done.stderr or done.stdout)[-300:]}")
        return "own-uid; own server, workspace and password per episode"

    @asynccontextmanager
    async def session(
        self,
        endpoints: list[Endpoint],
        *,
        cache: Path | None = None,
        task: Task | None = None,
        request_timeout: float = 600,
    ) -> AsyncIterator[Runner | IsolatedRunner]:
        """`opencode serve` in a fresh temporary workspace, configured for `endpoints`, without credentials: keyed
        endpoints are reached through a key proxy with a session key (one per session: 1.x shares the server).

        With `isolate_episodes`, no server is started here: each episode starts its own (`run_episode`)."""
        if self.isolate_episodes:
            executable = await asyncio.to_thread(self.prepare, cache)
            await asyncio.to_thread(isolation.preflight)  # before any episode, so before any spend
            if isolation.enabled():
                await asyncio.to_thread(isolation.grant_read, self.agent_paths(executable))
                commands = getattr(task, "commands", ())
                unrunnable = [c for c in commands if not await asyncio.to_thread(isolation.agent_can_run, c)]
                if unrunnable:
                    raise RuntimeError(f"agents cannot run the task's commands {unrunnable} (installed under a "
                                       "private directory?)")  # fmt: skip
            yield IsolatedRunner(executable, executable.parent / opencode.SHARED, task, request_timeout,
                                 self.plugins())  # fmt: skip
            return
        executable = await asyncio.to_thread(self.install, cache)
        workspace = tempfile.TemporaryDirectory(prefix=opencode.workspace_prefix(task))
        try:
            with opencode.key_proxies(endpoints) as routed:
                env = opencode.server_env(
                    routed,
                    {
                        "OPENCODE_CONFIG_CONTENT": json.dumps(
                            opencode.with_workdir_guard(opencode.provider_config(routed), self.workdir_guard)
                        ),
                        **opencode.xdg_dirs(Path(workspace.name)),
                    },
                )
                server = await asyncio.to_thread(
                    opencode.start_server, executable, self.version, Path(workspace.name), env, startup_timeout=30
                )
                try:
                    async with httpx.AsyncClient(
                        base_url=server.url, timeout=httpx.Timeout(request_timeout, connect=10)
                    ) as client:
                        yield Runner(server, client)
                finally:
                    await asyncio.to_thread(opencode.stop_server, server)
        finally:
            workspace.cleanup()

    async def healthy(self, runner: Runner | IsolatedRunner) -> None:
        if isinstance(runner, IsolatedRunner):
            if not runner.executable.exists():
                raise HarnessError(f"{runner.executable} vanished")
            return
        await raw_json(runner.client, "get", "/global/health")

    async def run_episode(
        self,
        runner: Runner | IsolatedRunner,
        task: Task,
        row: dict[str, Any],
        endpoint: Endpoint,
        limits: Limits,
        *,
        title: str = "",
        on_event: EventCallback | None = None,
    ) -> Episode:
        """One episode. `on_event`, if given, receives the episode's events from OpenCode's `/event` stream as they
        happen (e.g. for a live view); the episode itself is read from the session's messages either way."""
        if isinstance(task.answer, FileAnswer):
            raise NotImplementedError("opencode@1.2.4 shares one workspace between sessions; file answers need Pi")
        if isinstance(runner, IsolatedRunner):
            return await self._isolated_episode(runner, task, row, endpoint, limits, title=title, on_event=on_event)
        return await self._episode(runner.client, runner.server.workspace, task, row, endpoint, limits, title=title,
                                   on_event=on_event)  # fmt: skip

    async def _isolated_episode(
        self,
        runner: IsolatedRunner,
        task: Task,
        row: dict[str, Any],
        endpoint: Endpoint,
        limits: Limits,
        *,
        title: str,
        on_event: EventCallback | None,
    ) -> Episode:
        """The episode in its own server, workspace (the task's prefix, as in the shared server) and home, as its
        own UID when this process is root; everything the agent started is killed before anything is removed."""
        workspace = Path(tempfile.mkdtemp(prefix=opencode.workspace_prefix(task)))
        home = Path(tempfile.mkdtemp(prefix="agent-distill-opencode-home-"))
        server: opencode.Server | None = None
        try:
            with isolation.agent_user() as uid, opencode.key_proxies([endpoint]) as (routed,):  # the key stays here
                config = opencode.with_workdir_guard(opencode.provider_config([routed]), self.workdir_guard)
                env = opencode.server_env([routed], {"OPENCODE_CONFIG_CONTENT": json.dumps(config)})
                for key in [k for k in env if k.startswith("XDG_")]:
                    del env[key]
                env.update(await asyncio.to_thread(opencode.episode_dirs, runner.shared, workspace, home))
                user: dict[str, Any] = {}
                if uid is not None:  # the agent's own UID, owning only this episode's workspace and home
                    env.update(HOME=str(home), USER="agent", LOGNAME="agent", TMPDIR=str(home))
                    for path in (workspace, home):
                        await asyncio.to_thread(isolation.give, path, uid)
                    user = {"user": uid, "group": uid, "extra_groups": [], "umask": 0o077}
                try:
                    server = await asyncio.to_thread(opencode.start_private_server, runner.executable, self.version,
                                                     workspace, env, user=user)  # fmt: skip
                    timeout = httpx.Timeout(runner.request_timeout, connect=10)
                    async with httpx.AsyncClient(base_url=server.url, auth=server.auth, timeout=timeout) as client:
                        episode = await self._episode(client, workspace, task, row, routed, limits, title=title,
                                                      on_event=on_event)  # fmt: skip
                finally:
                    if server is not None:
                        await asyncio.to_thread(opencode.stop_server, server)
                    if uid is not None:  # also what escaped the process group (setsid, double fork)
                        await asyncio.to_thread(isolation.kill_user, uid)
                episode.metadata["agent_user"] = "own-uid" if uid is not None else isolation.mode()
                return episode
        finally:
            for path in (workspace, home):
                await asyncio.to_thread(shutil.rmtree, path, True)

    async def _episode(
        self,
        client: httpx.AsyncClient,
        workspace: Path,
        task: Task,
        row: dict[str, Any],
        endpoint: Endpoint,
        limits: Limits,
        *,
        title: str = "",
        on_event: EventCallback | None = None,
    ) -> Episode:
        model = opencode.model_ref(endpoint)
        row_id = task.row_id(row)
        started = time.monotonic()
        try:
            body = {"title": title or f"{task.name} {row_id}", "permission": SESSION_PERMISSIONS}
            session = await raw_json(client, "post", "/session", body)
        except Exception as exc:  # the server is gone: nothing about the model to record
            raise HarnessError(f"OpenCode did not create a session: {type(exc).__name__}: {exc}") from exc
        session_id = session["id"]
        failure: str | None = None
        response: dict[str, Any] = {}
        watchdog_reason: str | None = None
        listener: asyncio.Task[None] | None = None
        idle = asyncio.Event()
        if on_event is not None:  # subscribed before the prompt, so the live view misses nothing of the turn
            connected = asyncio.Event()
            listener = asyncio.create_task(follow_events(client, session_id, on_event, connected, idle))
            with suppress(TimeoutError):
                await asyncio.wait_for(connected.wait(), 10)

        async def watchdog() -> None:
            nonlocal watchdog_reason
            if not limits.max_tool_calls:
                return
            while True:
                await asyncio.sleep(2)
                current = await raw_json(client, "get", f"/session/{session_id}/message")
                calls = sum(part.get("type") == "tool" for message in current for part in message.get("parts", []))
                if calls >= limits.max_tool_calls:
                    watchdog_reason = f"tool-call limit reached ({limits.max_tool_calls})"
                    await raw_json(client, "post", f"/session/{session_id}/abort")
                    return

        watchdog_task = asyncio.create_task(watchdog())
        try:
            try:
                async with asyncio.timeout(limits.timeout):
                    path = f"/session/{session_id}/message"
                    response = await raw_json(client, "post", path, message_body(task, row, model))
                    if (response.get("info") or {}).get("error"):
                        response = await raw_json(client, "post", path,
                                                  message_body(task, row, model, structured=False))  # fmt: skip
            except TimeoutError:
                failure = f"episode timed out after {limits.timeout:g} seconds"
                with suppress(Exception):
                    await raw_json(client, "post", f"/session/{session_id}/abort")
            except Exception as exc:  # keep failed provider attempts for diagnosis and resumption
                failure = f"{type(exc).__name__}: {exc}"
            finally:
                watchdog_task.cancel()
                with suppress(asyncio.CancelledError):
                    await watchdog_task
            try:
                messages = await raw_json(client, "get", f"/session/{session_id}/message")
            except Exception as exc:  # the server died mid-episode: a harness failure, not a model failure
                raise HarnessError(f"OpenCode stopped answering: {type(exc).__name__}: {exc}") from exc
            episode = episode_from_messages(
                messages,
                answer_model=task.answer,
                task=task.name,
                row_id=row_id,
                model=f"{model[0]}/{model[1]}",
                structured=(response.get("info") or {}).get("structured"),
                system_prompt=task.system_prompt_for("opencode", self.version, "native"),
                failure=failure or watchdog_reason,
                session_id=session_id,
                elapsed_seconds=round(time.monotonic() - started, 3),
                metadata={"cwd": str(workspace)},
            )
            episode.raw = messages  # the harness-native messages, written to the private raw dataset
            if listener is not None:  # let the last events of the turn reach the live view
                with suppress(TimeoutError):
                    await asyncio.wait_for(idle.wait(), 2)
            return episode
        finally:
            if listener is not None:
                listener.cancel()
                with suppress(asyncio.CancelledError):
                    await listener

    def native_trace(self, episode: Episode) -> None:
        return None
