"""OpenCode 1.2.4: the live event feed (`run_episode(..., on_event=...)`) and per-episode isolation
(`OpenCodeV1(profile, isolate_episodes=True)`), used by the race Space.

- The feed never changes the recorded episode, in the shared server and in a private one.
- A private server binds the port it reports itself, answers only its own random password, and gets its own
  workspace, home and XDG directories, with no credential in its environment.
- Opt-in (`AGENT_DISTILL_REAL_OPENCODE=1`, as root): the real binary, two concurrent episodes as two agent UIDs that
  probe what they can reach.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import os
import stat
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from test_opencode_adapters import ENDPOINT, ROW_OF, V1, FakeV1, server
from test_paper_urls import CASES, TASK

from agent_distill.harnesses import isolation, opencode
from agent_distill.harnesses.opencode_v1 import IsolatedRunner, OpenCodeV1, event_session
from agent_distill.harnesses.opencode_v1 import Runner as RunnerV1
from agent_distill.task import Limits

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_SERVER = FIXTURES / "fake_opencode_v1.py"
LIMITS = Limits(timeout=30, max_tool_calls=15)


def session_events(session_id: str = "ses_test") -> list[dict[str, Any]]:
    """A turn's bus events for `session_id`, plus one of another session (which must never reach the callback)."""
    part = {"id": "prt_1", "sessionID": session_id, "messageID": "msg_a", "type": "reasoning", "text": ""}
    return [
        {"type": "message.updated", "properties": {"info": {"id": "msg_a", "sessionID": session_id,
                                                             "role": "assistant", "time": {"created": 1}}}},
        {"type": "message.part.updated", "properties": {"part": part}},
        {"type": "message.part.delta", "properties": {"sessionID": session_id, "messageID": "msg_a",
                                                       "partID": "prt_1", "field": "text", "delta": "thinking"}},
        {"type": "message.part.updated", "properties": {"part": {**part, "id": "prt_x", "sessionID": "ses_other"}}},
        {"type": "session.idle", "properties": {"sessionID": session_id}},
    ]  # fmt: skip


def comparable(episode: Any) -> dict[str, Any]:
    """The episode as recorded, but for its wall time and workspace path."""
    record = dataclasses.asdict(episode)
    record.pop("elapsed_seconds", None)
    record["metadata"] = {k: v for k, v in record.get("metadata", {}).items() if k != "cwd"}
    return record


def test_event_session() -> None:
    events = session_events()
    assert [event_session(e) for e in events] == ["ses_test", "ses_test", "ses_test", "ses_other", "ses_test"]
    assert event_session({"type": "server.connected", "properties": {}}) is None


class FakeV1Events(FakeV1):
    """FakeV1 plus the `/event` stream (served as one finished response)."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/event":
            self.requests.append((request.method, "/event", None))
            events = [{"type": "server.connected", "properties": {}}, *session_events()]
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: {not json\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
        return super().__call__(request)


@pytest.mark.parametrize("case", sorted(CASES))
def test_live_events_do_not_change_the_episode(case: str) -> None:
    row, messages, structured = CASES[case]

    def run(on_event):
        fake = FakeV1Events(messages, structured)

        async def go():
            transport = httpx.MockTransport(fake)
            async with httpx.AsyncClient(base_url="http://opencode", transport=transport) as client:
                runner = RunnerV1(server("1.2.4"), client)
                return await OpenCodeV1(V1).run_episode(runner, TASK, row, ENDPOINT, LIMITS, on_event=on_event)

        return asyncio.run(go()), fake

    seen: list[dict[str, Any]] = []
    with_feed, fake = run(seen.append)
    without, plain = run(None)
    assert comparable(with_feed) == comparable(without)
    assert with_feed.raw == without.raw == messages
    assert [e["type"] for e in seen] == [
        "message.updated",
        "message.part.updated",
        "message.part.delta",
        "session.idle",
    ]  # only this session's, and nothing that did not parse
    assert ("GET", "/event", None) in fake.requests and ("GET", "/event", None) not in plain.requests
    # The prompt is the same request either way.
    prompts = [[b for m, p, b in f.requests if m == "POST" and p.endswith("/message")] for f in (fake, plain)]
    assert prompts[0] == prompts[1]


def test_a_broken_observer_never_costs_the_episode() -> None:
    row, messages, structured = CASES["correct_and_complete"]

    def explode(_event: dict[str, Any]) -> None:
        raise RuntimeError("observer bug")

    async def go():
        transport = httpx.MockTransport(FakeV1Events(messages, structured))
        async with httpx.AsyncClient(base_url="http://opencode", transport=transport) as client:
            runner = RunnerV1(server("1.2.4"), client)
            return await OpenCodeV1(V1).run_episode(runner, TASK, row, ENDPOINT, LIMITS, on_event=explode)

    episode = asyncio.run(go())
    assert episode.answer is not None and episode.failure is None


# --------------------------------------------------------------------------------------------------
# Private per-episode servers (with a stand-in binary)
# --------------------------------------------------------------------------------------------------


def fake_binary(tmp_path: Path) -> Path:
    executable = tmp_path / "bin" / "opencode"
    executable.parent.mkdir(parents=True, exist_ok=True)
    executable.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_SERVER}" "$@"\n')
    executable.chmod(0o755)
    return executable


def test_private_server_reports_its_port_and_needs_its_password(tmp_path) -> None:
    executable = fake_binary(tmp_path)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "FAKE_OPENCODE_REPORT": str(tmp_path / "report.json")}
    servers = [opencode.start_private_server(executable, "1.2.4", tmp_path, env) for _ in range(2)]
    try:
        first, second = servers
        assert first.password and second.password and first.password != second.password
        assert first.url != second.url and not first.url.endswith(":0")
        assert httpx.get(first.url + "/global/health", auth=first.auth).status_code == 200
        assert httpx.get(first.url + "/global/health").status_code == 401
        assert httpx.get(first.url + "/event", auth=second.auth).status_code == 401  # a neighbour's password
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["argv"][-2:] == ["--port", "0"]  # the server picks its port: nobody can take it first
    finally:
        for started in servers:
            opencode.stop_server(started)


def test_episode_dirs_copy_the_template_and_link_the_shared_cache(tmp_path) -> None:
    shared = tmp_path / "shared"
    (shared / "cache" / "opencode").mkdir(parents=True)
    (shared / "config" / "opencode" / "node_modules").mkdir(parents=True)
    (shared / "config" / "opencode" / "package.json").write_text("{}")
    (shared / "bin").mkdir()
    (shared / "bin" / "rg").write_text("")
    workspace, home = tmp_path / "url-eval-x", tmp_path / "home"
    workspace.mkdir()
    home.mkdir()
    dirs = opencode.episode_dirs(shared, workspace, home)
    assert {k: v for k, v in dirs.items() if k != "XDG_CACHE_HOME"} == opencode.xdg_dirs(workspace)
    config = Path(dirs["XDG_CONFIG_HOME"]) / "opencode"
    assert (config / "package.json").is_file() and not config.is_symlink()  # a private copy
    assert (Path(dirs["XDG_CACHE_HOME"]) / "opencode").resolve() == (shared / "cache" / "opencode").resolve()
    assert (Path(dirs["XDG_DATA_HOME"]) / "opencode" / "bin" / "rg").resolve() == (shared / "bin" / "rg").resolve()
    assert Path(dirs["XDG_CACHE_HOME"]).parent == home


@pytest.mark.parametrize("keyed", [False, True], ids=["student", "teacher-via-proxy"])
def test_isolated_episodes_record_the_same_episode(keyed: bool, tmp_path, monkeypatch) -> None:
    """A private server per episode: same episode as the shared server, with or without the live feed; its own
    workspace (the task's prefix) and home, no credential in its environment, everything removed afterwards."""
    monkeypatch.setenv(isolation.SWITCH_ENV, "off")  # the stand-in runs as this user (UIDs: the opt-in test below)
    monkeypatch.setenv("HF_TOKEN", "hf_stage_token_must_not_reach_the_server")
    row, messages, structured = CASES["correct_and_complete"]
    case = tmp_path / "case.json"
    case.write_text(json.dumps({"messages": messages, "structured": structured, "events": session_events()}))
    report = tmp_path / "report.json"
    monkeypatch.setenv("FAKE_OPENCODE_CASE", str(case))
    monkeypatch.setenv("FAKE_OPENCODE_REPORT", str(report))
    shared = tmp_path / "shared"
    (shared / "cache" / "opencode").mkdir(parents=True)
    endpoint = replace(ENDPOINT, key_env="HF_TOKEN") if keyed else ENDPOINT
    harness = OpenCodeV1(V1, isolate_episodes=True)
    runner = IsolatedRunner(fake_binary(tmp_path), shared, TASK, plugins=harness.plugins())

    seen: list[dict[str, Any]] = []
    with_feed = asyncio.run(harness.run_episode(runner, TASK, row, endpoint, LIMITS, on_event=seen.append))
    environment = json.loads(report.read_text())
    without = asyncio.run(harness.run_episode(runner, TASK, row, endpoint, LIMITS))
    shared_server, _ = _shared_run(row, messages, structured)
    assert comparable(with_feed) == comparable(without) == {**comparable(shared_server), "metadata": {
        **comparable(shared_server)["metadata"], "agent_user": isolation.mode()}}  # fmt: skip
    assert [e["type"] for e in seen][-1] == "session.idle"

    env, cwd = environment["env"], Path(environment["cwd"])
    assert cwd.name.startswith(TASK.workspace_prefix) and with_feed.metadata["cwd"] == str(cwd)
    home = Path(env["XDG_CACHE_HOME"]).parent  # the episode's home (also $HOME when the agent has its own UID)
    assert home.name.startswith("agent-distill-opencode-home-")
    assert not cwd.exists() and not home.exists()  # removed after the episode
    assert env["XDG_CONFIG_HOME"] == str(cwd / ".opencode-config")
    assert "hf_stage_token" not in json.dumps(env) and "HF_TOKEN" not in env
    provider = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["local"]["options"]
    if keyed:  # a per-episode key proxy with a session key, never the real key
        assert provider["baseURL"].startswith("http://127.0.0.1:") and provider["apiKey"] != "EMPTY"
    else:
        assert provider == {"baseURL": "http://vllm/v1", "apiKey": "EMPTY"}


def _shared_run(row, messages, structured):
    fake = FakeV1(messages, structured)

    async def go():
        async with httpx.AsyncClient(base_url="http://opencode", transport=httpx.MockTransport(fake)) as client:
            return await OpenCodeV1(V1).run_episode(RunnerV1(server("1.2.4"), client), TASK, row, ENDPOINT, LIMITS)

    return asyncio.run(go()), fake


def test_isolation_is_opt_in_and_other_adapters_refuse_it() -> None:
    from agent_distill.config import load_profile
    from agent_distill.harnesses.base import load_harness

    assert not OpenCodeV1(V1).isolate_episodes and OpenCodeV1(V1, isolate_episodes=True).isolate_episodes
    assert load_harness(load_profile("harnesses", "pi@1.6.0"), isolate_episodes=True).isolate_episodes
    with pytest.raises(TypeError):  # 2.x has no per-episode UIDs yet: a caller asking for isolation must not get it
        load_harness(load_profile("harnesses", "opencode@2.3.2"), isolate_episodes=True)


# --------------------------------------------------------------------------------------------------
# Opt-in: the real binary, two agents as two UIDs
# --------------------------------------------------------------------------------------------------

PROBE = r"""
id -u
cat /proc/$STAGE_PID/environ >/dev/null 2>&1 && echo STAGE_ENV_READABLE || echo stage-env-denied
ls /root >/dev/null 2>&1 && echo ROOT_READABLE || echo root-denied
touch $HOME/.cache/opencode/x 2>/dev/null && echo SHARED_CACHE_WRITABLE || echo shared-cache-read-only
for d in /tmp/url-eval-* /tmp/agent-distill-opencode-home-*; do
  case "$d" in "$PWD"|"$HOME") ;; *) ls "$d" >/dev/null 2>&1 && echo "READABLE $d" || echo other-denied;; esac
done
for p in $(awk 'NR>1 && $4=="0A" {split($2,a,":"); print a[2]}' /proc/net/tcp); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$((16#$p))/session")
  echo "port $((16#$p)) $code"
done
sleep 2
"""


@pytest.mark.skipif(not os.environ.get("AGENT_DISTILL_REAL_OPENCODE"), reason="set AGENT_DISTILL_REAL_OPENCODE=1")
@pytest.mark.skipif(not isolation.enabled(), reason="agent UIDs need root (and isolation on)")
def test_real_isolated_episodes_cannot_reach_each_other(tmp_path, monkeypatch) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    answer = {"reasoning": "x", "github_url": None, "project_page_url": None}
    # The probe goes in base64: OpenCode's bash tool stops on literal paths outside the workspace (permission check).
    command = f"echo {base64.b64encode(PROBE.encode()).decode()} | base64 -d | bash"

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            tools = [t["function"]["name"] for t in request.get("tools") or []]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            base = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "policy"}
            if "StructuredOutput" not in tools:
                delta, finish = {"role": "assistant", "content": "title"}, "stop"
            elif not any(m["role"] == "tool" for m in request["messages"]):
                arguments = json.dumps({"command": command, "description": "probe"})
                call = {
                    "index": 0,
                    "id": "b1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": arguments},
                }
                delta, finish = {"role": "assistant", "reasoning_content": "probe", "tool_calls": [call]}, "tool_calls"
            else:
                call = {"index": 0, "id": "s1", "type": "function",
                        "function": {"name": "StructuredOutput", "arguments": json.dumps(answer)}}  # fmt: skip
                delta, finish = {"role": "assistant", "tool_calls": [call]}, "tool_calls"
            for chunk in (
                {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
            ):  # fmt: skip
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    monkeypatch.setenv("HF_TOKEN", "hf_stage_token_must_not_leak")
    monkeypatch.setenv("STAGE_PID", str(os.getpid()))
    endpoint = replace(ENDPOINT, base_url=f"http://127.0.0.1:{model.server_address[1]}/v1")
    harness = OpenCodeV1(V1, isolate_episodes=True)
    cache = Path(os.environ.get("AGENT_DISTILL_CACHE", tmp_path))
    seen: list[list[dict[str, Any]]] = [[], []]

    async def go():
        async with harness.session([endpoint], cache=cache, task=TASK) as runner:
            return await asyncio.gather(*(
                harness.run_episode(runner, TASK, ROW_OF["correct_and_complete"], endpoint,
                                    Limits(timeout=90, max_tool_calls=15), on_event=seen[i].append)
                for i in range(2)
            ))  # fmt: skip

    episodes = asyncio.run(go())
    model.shutdown()
    outputs = [str(e.tool_events[0].output) for e in episodes]
    for episode, output, events in zip(episodes, outputs, seen, strict=True):
        assert episode.failure is None and episode.answer is not None, episode.failure
        assert episode.metadata["agent_user"] == "own-uid"
        lines = output.splitlines()
        assert int(lines[0]) >= isolation.UID_BASE
        assert "stage-env-denied" in lines and "root-denied" in lines and "shared-cache-read-only" in lines
        assert not [line for line in lines if line.startswith("READABLE /tmp/url-eval-")]
        servers = [line for line in lines if line.startswith("port ") and line.endswith(" 401")]
        assert len(servers) >= 2  # both episodes' servers, each refusing a request without its password
        assert any(e["type"] == "message.part.updated" for e in events)
    assert outputs[0].splitlines()[0] != outputs[1].splitlines()[0]  # two UIDs
    for path in (cache / f"opencode-{V1.version}-{opencode.architecture()}").iterdir():
        assert not path.stat().st_mode & stat.S_IWOTH
