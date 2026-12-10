"""The `pi@1.6.0` harness adapter (DESIGN.md §6).

Pi (`@earendil-works/pi-coding-agent`) runs one process per episode:

    node cli.js --mode json --no-context-files --no-extensions -e extension.ts --no-skills --no-prompt-templates
        --no-themes --no-mcp --no-approve --session-dir <dir> --provider agent-distill --model <id>
        --tools <tools>,submit --system-prompt <task prompt> <row prompt>

  A task with MCP servers (`Task.mcp_servers`) drops `--no-mcp`: the episode's `mcp.json` declares each server by URL
  only (anonymous), with every tool hidden except the task's allow-list, which is exposed directly and named in
  `--tools` (`mcp__<server>__<tool>`). `--no-extensions` turns off Pi's built-in extensions, MCP included, so such a
  task loads `-e builtin:mcp` alone: codemode and tool search stay off.

- **Pinned install.** Node (an official tarball, sha256-checked) and Pi with its whole dependency tree from the
  lockfile shipped next to this module (`npm ci`, which checks every package's integrity). Never a `pi` or `node`
  found on PATH.
- **Endpoint.** `PI_CODING_AGENT_DIR` is a per-episode directory whose `models.json` declares one OpenAI-compatible
  provider (`agent-distill`) with the endpoint's model. An endpoint with a key (a teacher) is reached through a
  per-episode `KeyProxy` in the stage process: `models.json` gets the proxy's URL and a session key that is
  worthless outside it. A non-secret literal key (the GRPO capture session id) is written as is.
- **Credentials.** The Pi process gets a credential-free environment: no real key, not even the teacher's.
- **Agent user.** When the stage runs as root (HF Jobs), every episode's Pi runs as its own unprivileged UID that
  owns only its episode directory (`isolation`), so an agent cannot read the job's token, other episodes or the
  stage's records, or delete them. The answer and session files are read back without following symlinks.
- **Extension** (`extension.ts`): the `submit` tool (the answer schema, or no arguments for a `FileAnswer`), the
  exact tool-call limit, the credential-free `bash`.
- **Records.** Pi's own session file is the episode's native trace (the agent-traces viewer reads it as is); the
  episode's chat messages and tool events are converted from it.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_distill.config import HarnessProfile
from agent_distill.credentials import strip_credentials
from agent_distill.episode import Episode, ToolEvent
from agent_distill.harnesses import isolation
from agent_distill.harnesses.base import Endpoint, architecture, download_verified
from agent_distill.harnesses.opencode import key_proxies
from agent_distill.harnesses.opencode_v1_reader import answer_from_text, json_text
from agent_distill.mcp import check as check_mcp
from agent_distill.task import FileAnswer, Limits, Task, TextAnswer

HERE = Path(__file__).parent
EXTENSION = HERE / "extension.ts"
PROVIDER = "agent-distill"
CLI = "node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
# Task tool kinds -> Pi built-in tools, and back.
KIND_TOOLS = {
    "shell": ("bash",),
    "read": ("read",),
    "search": ("grep", "find", "ls"),
    "edit": ("edit",),
    "write": ("write",),
}
TOOL_KINDS = {tool: kind for kind, tools in KIND_TOOLS.items() for tool in tools} | {"submit": "submit"}
TOOL_LIMIT_MARKER = "tool-call limit reached"
_INSTALL_LOCK = threading.Lock()


# --------------------------------------------------------------------------------------------------
# Install
# --------------------------------------------------------------------------------------------------


def install_node(profile: HarnessProfile, cache: Path) -> Path:
    """The pinned Node binary (the profile's `[download]`), extracted once into `cache`."""
    arch = architecture()
    sha = profile.download.sha256.get(arch)
    if not sha:
        raise RuntimeError(f"{profile.id}: no pinned Node sha256 for {arch}")
    url = profile.download.url.format(arch=arch)
    root = Path(cache) / Path(url).name.removesuffix(".tar.gz")
    node = root / "bin" / "node"
    if not node.exists():
        archive = download_verified(url, sha)
        staging = Path(tempfile.mkdtemp(prefix="node-", dir=cache))
        with tarfile.open(fileobj=__import__("io").BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(staging, filter="tar")
        (extracted,) = staging.iterdir()
        if root.exists():
            shutil.rmtree(root)
        extracted.rename(root)
        shutil.rmtree(staging, ignore_errors=True)
    return node


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    import fcntl

    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def install(profile: HarnessProfile, cache: Path) -> tuple[Path, Path]:
    """(node, Pi's cli.js): Pi and its dependencies from the shipped lockfile (`npm ci` checks every package's
    integrity), with the pinned Node. The installed Pi must report the profile's version."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    lock = HERE / f"pi@{profile.version}"
    if not (lock / "package-lock.json").exists():
        raise RuntimeError(f"{profile.id}: no lockfile shipped in {lock}")
    # The thread lock covers episodes of one process; the file lock covers concurrent jobs or stages sharing a cache.
    with _INSTALL_LOCK, _file_lock(cache / ".pi-install.lock"):
        node = install_node(profile, cache)
        root = cache / f"pi-{profile.version}"
        cli = root / CLI
        if not cli.exists():
            root.mkdir(parents=True, exist_ok=True)
            for name in ("package.json", "package-lock.json"):
                shutil.copy(lock / name, root / name)
            npm = node.parent.parent / "lib" / "node_modules" / "npm" / "bin" / "npm-cli.js"
            env = {**strip_credentials(dict(os.environ)), "PATH": f"{node.parent}:{os.environ.get('PATH', '')}"}
            subprocess.run([str(node), str(npm), "ci", "--ignore-scripts", "--no-audit", "--no-fund"], cwd=root,
                           env=env, check=True, capture_output=True, timeout=600)  # fmt: skip
        reported = subprocess.run([str(node), str(cli), "--version"], capture_output=True, text=True, timeout=60,
                                  env=pi_base_env()).stdout.strip()  # fmt: skip
    if reported != profile.version:
        raise RuntimeError(f"{cli} reports Pi {reported!r}, but the profile pins {profile.version}")
    return node, cli


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------


def pi_base_env() -> dict[str, str]:
    """A credential-free environment with Pi's network side effects off (no telemetry, version check or catalog
    refresh)."""
    env = strip_credentials(dict(os.environ))
    env.update(PI_OFFLINE="1", PI_TELEMETRY="0", PI_SKIP_VERSION_CHECK="1")
    return env


def models_json(endpoint: Endpoint) -> dict[str, Any]:
    if endpoint.key_env:
        raise ValueError(f"{endpoint.model}: an endpoint with a key must go through key_proxies()")
    api_key = endpoint.session_key or endpoint.api_key or "EMPTY"
    model = {
        "id": endpoint.model,
        "name": endpoint.name or endpoint.model,
        "contextWindow": endpoint.context,
        "maxTokens": endpoint.max_output_tokens,
        "input": ["text"],  # text-only episodes (DESIGN.md §10): never send images to a text-only student
        "reasoning": False,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        **dict(endpoint.native_entry),
    }
    provider: dict[str, Any] = {
        "baseUrl": endpoint.base_url.rstrip("/"),
        "api": "openai-completions",
        "apiKey": api_key,
        "models": [model],
    }
    if endpoint.headers:
        provider["headers"] = dict(endpoint.headers)
    return {"providers": {PROVIDER: provider}}


def extension_config(task: Task, limits: Limits, endpoint: Endpoint) -> dict[str, Any]:
    if isinstance(task.answer, TextAnswer):
        submit: dict[str, Any] = {"mode": "none"}
    elif isinstance(task.answer, FileAnswer):
        submit = {"mode": "file", "path": task.answer.path}
    else:
        schema = task.answer_schema() or {"type": "object"}
        submit = {"mode": "schema", "schema": {k: v for k, v in schema.items() if k not in ("title", "description")}}
    return {
        "submit": submit,
        "max_tool_calls": limits.max_tool_calls or 0,
        # Pi never holds a real key (keyed endpoints go through the key proxy); kept for the extension's interface.
        "strip_env": [],
    }


def mcp_tool_name(server: str, tool: str) -> str:
    """Pi's name for an MCP tool: every character other than a letter, digit or `_` becomes `_`."""
    return "__".join(re.sub(r"[^A-Za-z0-9_]", "_", part) for part in ("mcp", server, tool))


def mcp_json(task: Task) -> dict[str, Any]:
    """The episode's `mcp.json`: each server by URL alone (no headers, no credentials), every tool hidden except the
    allow-list, which is declared to the model like a built-in tool."""
    servers = {
        server.name: {"url": server.url, "exposure": "hidden", "timeout": 120,
                      "toolExposure": {tool: "direct" for tool in server.tools}}
        for server in task.mcp_servers
    }  # fmt: skip
    return {"autoEnableCodemode": False, "mcpServers": servers}


def tool_names(task: Task) -> list[str]:
    names = [tool for kind in task.tools for tool in KIND_TOOLS.get(kind, ())]
    names += [mcp_tool_name(server.name, tool) for server in task.mcp_servers for tool in server.tools]
    if "shell" not in task.tools and "bash" in names:  # pragma: no cover - KIND_TOOLS keeps bash under shell
        names.remove("bash")
    if isinstance(task.answer, TextAnswer):  # the final message is the answer: no submit tool
        return [*dict.fromkeys(names)]
    return [*dict.fromkeys(names), "submit"]


def pi_command(node: Path, cli: Path, task: Task, endpoint: Endpoint, session_dir: Path, prompt: str,
               system_prompt: str | None) -> list[str]:  # fmt: skip
    command = [
        str(node), str(cli), "--mode", "json",
        "--no-context-files", "--no-extensions", "-e", str(EXTENSION),
        # `--no-extensions` also turns off Pi's built-in MCP support; an MCP task loads it (alone) explicitly.
        *(["-e", "builtin:mcp"] if task.mcp_servers else []),
        "--no-skills", *[arg for skill in task.skills for arg in ("--skill", str(skill))],
        "--no-prompt-templates", "--no-themes", *([] if task.mcp_servers else ["--no-mcp"]), "--no-approve",
        "--session-dir", str(session_dir),
        "--provider", PROVIDER, "--model", endpoint.model,
        "--thinking", "off",
        "--tools", ",".join(tool_names(task)),
    ]  # fmt: skip
    if system_prompt:
        command += ["--system-prompt", system_prompt]
    return [*command, "--", prompt]


# --------------------------------------------------------------------------------------------------
# Pi session -> Episode
# --------------------------------------------------------------------------------------------------


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(str(block.get("text", "")) for block in content or [] if block.get("type") == "text")


def system_text(message: dict[str, Any]) -> str:
    """The system prompt Pi composed: its content followed by its named sections (preamble, cwd, ...)."""
    parts = [_text(message.get("content"))] + [str(v) for v in (message.get("sections") or {}).values() if v]
    return "\n\n".join(part for part in parts if part)


def session_messages(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [line["message"] for line in lines if line.get("type") == "message" and line.get("message")]


def chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pi messages -> OpenAI-style chat messages (reasoning as `reasoning_content`; Pi's own `timestamp`, `model`,
    `usage` and `error` kept for the exporters)."""
    result: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            result.append({"role": "system", "content": system_text(message), "timestamp": message.get("timestamp")})
        elif role == "user":
            result.append({"role": "user", "content": _text(message.get("content")),
                           "timestamp": message.get("timestamp")})  # fmt: skip
        elif role == "assistant":
            blocks = message.get("content") or []
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text"),
                "timestamp": message.get("timestamp"),
                "model": message.get("model"),
                "provider": message.get("provider"),
                "usage": _usage(message.get("usage")),
            }
            thinking = [str(b.get("thinking", "")).strip() for b in blocks if b.get("type") == "thinking"]
            if any(thinking):
                entry["reasoning_content"] = "\n\n".join(t for t in thinking if t)
            calls = [
                {"id": str(b.get("id")), "type": "function",
                 "function": {"name": str(b.get("name", "")), "arguments": json_text(b.get("arguments") or {})}}
                for b in blocks if b.get("type") == "toolCall"
            ]  # fmt: skip
            if calls:
                entry["tool_calls"] = calls
            if message.get("stopReason") in ("error", "aborted"):
                entry["error"] = {"stopReason": message.get("stopReason"), "message": message.get("errorMessage")}
            result.append(entry)
        elif role == "toolResult":
            result.append({
                "role": "tool",
                "tool_call_id": str(message.get("toolCallId")),
                "name": str(message.get("toolName", "")),
                "content": _text(message.get("content")),
                "is_error": bool(message.get("isError")),
                "timestamp": message.get("timestamp"),
            })  # fmt: skip
    return result


def _usage(usage: dict[str, Any] | None) -> dict[str, Any]:
    usage = usage or {}
    return {
        "input": int(usage.get("input") or 0),
        "output": int(usage.get("output") or 0),
        "cache_read": int(usage.get("cacheRead") or 0),
        "cost": float((usage.get("cost") or {}).get("total") or 0),
    }


def tool_events(messages: list[dict[str, Any]]) -> list[ToolEvent]:
    """Every tool call in order, paired with its result (a call without a result is unfinished)."""
    results = {str(m.get("toolCallId")): m for m in messages if m.get("role") == "toolResult"}
    events = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for block in message.get("content") or []:
            if block.get("type") != "toolCall":
                continue
            name = str(block.get("name", ""))
            result = results.get(str(block.get("id")))
            text = _text(result.get("content")) if result else ""
            failed = result is None or bool(result.get("isError"))
            kind = "fetch" if name.startswith("mcp__") else TOOL_KINDS.get(name.lower(), "other")  # a remote lookup
            events.append(ToolEvent(kind=kind, name=name,
                                    input=block.get("arguments") or {}, success=not failed,
                                    output=None if failed else text,
                                    error=(text or "unfinished") if failed else None))  # fmt: skip
    return events


def submitted_arguments(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The arguments of the last successful `submit` call."""
    ok = {str(m.get("toolCallId")) for m in messages if m.get("role") == "toolResult" and not m.get("isError")}
    found = None
    for message in messages:
        for block in message.get("content") or [] if message.get("role") == "assistant" else []:
            if block.get("type") == "toolCall" and block.get("name") == "submit" and str(block.get("id")) in ok:
                found = block.get("arguments") or {}
    return found


def episode_from_session(
    lines: list[dict[str, Any]],
    *,
    task: Task,
    row_id: str,
    version: str,
    workspace: Path | None = None,
    failure: str | None = None,
    elapsed_seconds: float | None = None,
    root: Path | None = None,
    root_fd: int | None = None,
) -> Episode:
    """A Pi session (its JSONL lines) -> `Episode`. A `FileAnswer` is read from `workspace`, without following
    symlinks below `root` (the episode directory, through its pinned fd `root_fd`; default: `workspace` itself)."""
    messages = session_messages(lines)
    chat = chat_messages(messages)
    events = tool_events(messages)
    header = next((line for line in lines if line.get("type") == "session"), {})
    model = next((f"{m.get('provider')}/{m.get('model')}" for m in messages if m.get("role") == "assistant"), "")
    usage = {"input": 0, "output": 0, "cost": 0.0}
    for entry in chat:
        if entry["role"] == "assistant":
            for key in usage:
                usage[key] += entry["usage"].get(key, 0)
    submitted = submitted_arguments(messages)
    answer: Any = None
    answer_error: str | None = None
    if isinstance(task.answer, TextAnswer):
        mode = "text"
        last = next((e for e in reversed(chat) if e["role"] == "assistant"), None)
        answer = (last or {}).get("content") or None
        if last is None or last.get("tool_calls") or not answer:  # cut off while still working
            answer, answer_error = None, "no final answer (the run ended before a final message without tool calls)"
    elif isinstance(task.answer, FileAnswer):
        mode = "file"
        folder = Path(workspace or ".")
        answer = isolation.read_agent_file(folder / task.answer.path, root or folder, root_fd=root_fd)
        if answer is None:
            written = os.path.lexists(folder / task.answer.path)
            problem = "is not a regular file in the workspace" if written else "was not written"
            answer_error = f"{task.answer.path} {problem}"
    else:
        mode = "submit_tool" if submitted is not None else "final_json"
        if submitted is not None:
            try:
                answer = task.answer.model_validate(submitted) if hasattr(task.answer, "model_validate") else submitted
            except ValueError as exc:
                answer_error = str(exc)[:500]
        else:
            last = next((e["content"] for e in reversed(chat) if e["role"] == "assistant" and e["content"]), "")
            answer = answer_from_text(task.answer, last)
            if answer is None:
                answer_error = "no submit call and no JSON answer in the final message"
    if failure is None:
        limit = next((e for e in events if e.error and TOOL_LIMIT_MARKER in e.error), None)
        errors = [e.get("error") for e in chat if e["role"] == "assistant" and e.get("error")]
        last = next((m for m in reversed(messages) if m.get("role") == "assistant"), {})
        if limit is not None:
            failure = limit.error
        elif last.get("stopReason") == "length" and submitted is None:
            failure = "response truncated at the output token limit"
        elif errors and submitted is None:
            failure = f"provider error: {(errors[-1] or {}).get('message') or errors[-1]}"[:500]
    return Episode(
        task=task.name,
        row_id=row_id,
        harness="pi",
        harness_version=version,
        model=model,
        messages=chat,
        tool_events=events,
        answer=answer,
        answer_mode=mode,
        answer_error=answer_error,
        usage=usage,
        elapsed_seconds=elapsed_seconds,
        failure=failure,
        session_id=str(header.get("id") or "") or None,
        metadata={"submitted": submitted is not None, "tools": _tools(messages)},
    )


def _tools(messages: list[dict[str, Any]]) -> list[str]:
    system = next((m for m in messages if m.get("role") == "system"), {})
    return [str(tool.get("name")) for tool in system.get("toolsAdded") or []]


def cli_root(cli: Path) -> Path:
    """The Pi install (`<cache>/pi-<version>`) that holds `cli`."""
    return next(parent for parent in cli.parents if parent.name.startswith("pi-"))


def task_tool_paths() -> list[Path]:
    """What a task's workspace tools run with: the stage's Python (e.g. `./preview`) and Playwright's Chromium.
    A system Python (prefix /usr or /usr/local) is already readable by everyone and is left alone."""
    import sys

    paths = [Path(sys.prefix), Path(sys.base_prefix)]
    if os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
        paths.append(Path(os.environ["PLAYWRIGHT_BROWSERS_PATH"]))
    if os.environ.get("AGENT_DISTILL_CHROMIUM"):
        paths.append(Path(os.environ["AGENT_DISTILL_CHROMIUM"]).parent)
    return [p for p in dict.fromkeys(paths) if p.resolve() not in isolation.SYSTEM_DIRS]


def read_session(session_dir: Path, *, root: Path | None = None, root_fd: int | None = None) -> list[dict[str, Any]]:
    """The newest session file's lines. The agent's UID owned the directory: it is listed and read without
    following symlinks below `root` (the episode directory, through its pinned fd `root_fd`)."""
    session_dir = Path(session_dir)
    base = root or session_dir
    names = sorted(n for n in isolation.list_agent_dir(session_dir, base, root_fd=root_fd) if n.endswith(".jsonl"))
    if not names:
        return []
    lines = []
    text = isolation.read_agent_file(session_dir / names[-1], base, root_fd=root_fd) or ""
    for raw in text.split("\n"):
        if raw.strip():
            with suppress(ValueError):
                lines.append(json.loads(raw))
    return lines


# --------------------------------------------------------------------------------------------------
# Adapter
# --------------------------------------------------------------------------------------------------


@dataclass
class Runner:
    node: Path
    cli: Path
    task: Task
    root: Path  # per-session scratch: one workspace + config directory per episode
    mcp: list[dict[str, Any]] = field(default_factory=list)  # the task's MCP servers as checked at session start


class Pi:
    def __init__(self, profile: HarnessProfile, *, isolate_episodes: bool = True) -> None:
        """`isolate_episodes` is accepted so a caller can ask any adapter for it: Pi always runs every episode as its
        own process, workspace and (as root) UID."""
        if profile.name != "pi":
            raise ValueError(f"the Pi adapter cannot run {profile.id}")
        if not isolate_episodes:
            raise ValueError("Pi always isolates episodes")
        self.profile = profile
        self.name = profile.name
        self.version = profile.version
        self.isolate_episodes = True

    def install(self, cache: Path) -> Path:
        return install(self.profile, cache)[1]

    def check_isolation(self, cache: Path) -> str:
        """Raise unless an agent can run the pinned Pi as its own user; return how agents run."""
        node, cli = install(self.profile, cache)
        isolation.preflight()
        if not isolation.enabled():
            return f"{isolation.mode()}; own process and workspace per episode"
        isolation.grant_read([node.parent.parent, cli_root(cli), *task_tool_paths()])
        home = Path(tempfile.mkdtemp(prefix="agent-distill-pi-check-"))
        try:
            with isolation.agent_user() as uid:
                assert uid is not None
                isolation.give(home, uid)
                env = {k: v for k, v in pi_base_env().items() if not k.startswith("XDG_")}
                done = subprocess.run([str(node), str(cli), "--version"], user=uid, group=uid, extra_groups=[],
                                      cwd=home, env={**env, "HOME": str(home)}, capture_output=True, text=True,
                                      timeout=60)  # fmt: skip
        finally:
            shutil.rmtree(home, ignore_errors=True)
        if done.stdout.strip() != self.version:
            raise RuntimeError(f"an agent UID cannot run {cli}: {(done.stderr or done.stdout)[-300:]}")
        return "own-uid; own process and workspace per episode"

    @asynccontextmanager
    async def session(
        self, endpoints: list[Endpoint], *, cache: Path, task: Task, request_timeout: float = 600
    ) -> AsyncIterator[Runner]:
        """Pi has no server: the session installs it; every episode is its own process and workspace."""
        node, cli = await asyncio.to_thread(install, self.profile, cache)
        await asyncio.to_thread(isolation.preflight)  # before any episode, so before any spend
        mcp = [await asyncio.to_thread(check_mcp, server) for server in task.mcp_servers]  # refuses on tool drift
        if isolation.enabled():  # agents run as other users: they need Node, Pi, the task's tools and skills only
            skills = [Path(skill) for skill in task.skills]
            await asyncio.to_thread(
                isolation.grant_read, [node.parent.parent, cli_root(cli), *task_tool_paths(), *skills]
            )
            unreadable = [s for s in skills if not await asyncio.to_thread(isolation.agent_can_read, s / "SKILL.md")]
            if unreadable:  # Pi would silently skip them: fail before any episode (and any spend)
                raise RuntimeError(
                    f"agents cannot read the task's skills {unreadable} (a parent directory is private?)"
                )
            commands = getattr(task, "commands", ())
            unrunnable = [c for c in commands if not await asyncio.to_thread(isolation.agent_can_run, c)]
            if unrunnable:  # on the stage's PATH (Task.missing_commands) is not enough: agents run as other users
                raise RuntimeError(f"agents cannot run the task's commands {unrunnable} (installed under a private "
                                   "directory?)")  # fmt: skip
        with tempfile.TemporaryDirectory(prefix="agent-distill-pi-") as root:
            yield Runner(node, cli, task, Path(root), mcp)

    async def healthy(self, runner: Runner) -> None:
        if not runner.cli.exists():
            raise RuntimeError(f"{runner.cli} vanished")

    async def run_episode(
        self,
        runner: Runner,
        task: Task,
        row: dict[str, Any],
        endpoint: Endpoint,
        limits: Limits,
        *,
        title: str = "",
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> Episode:
        """One episode. `on_event`, if given, receives each record of Pi's JSON event stream as it arrives (tool calls
        starting and ending, thinking and text deltas, finished messages: Pi's `docs/json.md`), e.g. for a live view.
        The episode itself is still read from the session file once Pi has exited."""
        row_id = task.row_id(row)
        # Each episode gets its own private directory (0700), removed once the episode is read. As root, the agent runs
        # as its own UID that owns only that directory (agent_distill.harnesses.isolation); otherwise it runs as the
        # stage's user, with a warning (DESIGN.md §15).
        episode_dir = Path(tempfile.mkdtemp(prefix="agent-distill-episode-"))
        root_fd = isolation.open_root(episode_dir)  # pinned before the agent can rename or replace anything
        try:
            with isolation.agent_user() as uid, key_proxies([endpoint]) as (routed,):  # the real key stays here
                return await self._run_in(episode_dir, runner, task, row, row_id, routed, limits, uid=uid,
                                          root_fd=root_fd, on_event=on_event)  # fmt: skip
        finally:
            os.close(root_fd)
            await asyncio.to_thread(shutil.rmtree, episode_dir, True)

    async def _run_in(
        self,
        episode_dir: Path,
        runner: Runner,
        task: Task,
        row: dict[str, Any],
        row_id: str,
        endpoint: Endpoint,
        limits: Limits,
        *,
        uid: int | None = None,
        root_fd: int | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> Episode:
        workspace, agent_dir, sessions = episode_dir / "workspace", episode_dir / "agent", episode_dir / "sessions"
        home = episode_dir / "home"
        for path in (workspace, agent_dir, sessions, home):
            path.mkdir()
        if task.setup is not None:
            await asyncio.to_thread(task.setup, row, workspace)
        (agent_dir / "models.json").write_text(json.dumps(models_json(endpoint), indent=2))
        if task.mcp_servers:
            (agent_dir / "mcp.json").write_text(json.dumps(mcp_json(task), indent=2))
        config = agent_dir / "agent-distill.json"
        config.write_text(json.dumps(extension_config(task, limits, endpoint)))
        env = pi_base_env()
        env.update(PI_CODING_AGENT_DIR=str(agent_dir), AGENT_DISTILL_PI_CONFIG=str(config))
        user: dict[str, Any] = {}
        if uid is not None:  # the agent's own UID, owning only this episode's directory
            for key in [k for k in env if k.startswith("XDG_")]:
                del env[key]
            env.update(HOME=str(home), USER="agent", LOGNAME="agent", TMPDIR=str(home))
            await asyncio.to_thread(isolation.give, episode_dir, uid)
            user = {"user": uid, "group": uid, "extra_groups": [], "umask": 0o077}
        system_prompt = task.system_prompt_for("pi", self.version, "submit_tool")
        command = pi_command(runner.node, runner.cli, task, endpoint, sessions, task.render_prompt(row), system_prompt)
        started = time.monotonic()
        failure: str | None = None
        process = await asyncio.create_subprocess_exec(
            *command, cwd=workspace, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, start_new_session=True, limit=64 * 1024 * 1024, **user,
        )  # fmt: skip
        stderr = bytearray()

        async def drain() -> None:  # stdout must be read continuously or Pi stalls; the session file is the record
            assert process.stdout is not None and process.stderr is not None
            stdout = _discard(process.stdout) if on_event is None else _events(process.stdout, on_event)
            await asyncio.gather(stdout, _collect(process.stderr, stderr))

        try:
            async with asyncio.timeout(limits.timeout):
                await drain()
                await process.wait()
        except TimeoutError:
            failure = f"episode timed out after {limits.timeout:g} seconds"
        finally:
            await _terminate(process)
            if uid is not None:  # also what escaped the process group (setsid, double fork): nothing may run on
                await asyncio.to_thread(isolation.kill_user, uid)  # while the stage reads the agent's files
        if failure is None and process.returncode:
            tail = stderr.decode(errors="replace").strip().splitlines()[-3:]
            failure = f"pi exited with {process.returncode}: {' | '.join(tail)}"[:500]
        lines = read_session(sessions, root=episode_dir, root_fd=root_fd)
        elapsed = round(time.monotonic() - started, 3)
        episode = episode_from_session(lines, task=task, row_id=row_id, version=self.version, workspace=workspace,
                                       failure=failure, elapsed_seconds=elapsed, root=episode_dir,
                                       root_fd=root_fd)  # fmt: skip
        episode.metadata["cwd"] = str(workspace)
        episode.metadata["agent_user"] = "own-uid" if uid is not None else isolation.mode()
        if runner.mcp:
            episode.metadata["mcp"] = runner.mcp
        episode.raw = {"session": lines, "stderr": stderr.decode(errors="replace")[-4000:]}
        return episode

    def native_trace(self, episode: Episode) -> list[dict[str, Any]] | None:
        raw = episode.raw if isinstance(episode.raw, dict) else {}
        return raw.get("session") or None


async def _discard(stream: asyncio.StreamReader) -> None:
    while await stream.read(1 << 16):
        pass


async def _events(stream: asyncio.StreamReader, on_event: Callable[[dict[str, Any]], None]) -> None:
    """Pi's JSONL event stream: records split on LF only (U+2028 and U+2029 are valid inside JSON strings), each parsed
    and handed to `on_event`. A record that does not parse, or a callback that raises, never stops the episode."""
    pending = b""
    while chunk := await stream.read(1 << 16):
        pending += chunk
        *records, pending = pending.split(b"\n")
        for record in records:
            if not record.strip():
                continue
            with suppress(ValueError):
                event = json.loads(record)
                if isinstance(event, dict):
                    try:
                        on_event(event)
                    except Exception:  # a broken observer must not cost the episode
                        pass


async def _collect(stream: asyncio.StreamReader, sink: bytearray) -> None:
    while chunk := await stream.read(1 << 16):
        sink.extend(chunk)
        del sink[: max(0, len(sink) - 65536)]


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), 10)
    except BaseException as exc:  # timed out, or cancelled again while waiting: never leave the agent running
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        if not isinstance(exc, TimeoutError):
            raise
        await process.wait()
