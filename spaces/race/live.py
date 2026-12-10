"""One agent's live state in a race, built from its harness's live event feed: the rows the page draws (thoughts,
text, tool calls with their input and output), the answer, usage and cost.

Both feeds become the same rows, so the page knows nothing about harnesses: Pi's JSON event stream (`message_update`,
`tool_execution_end`, ...: pi docs/json.md) and OpenCode 1.x's bus events from its `/event` stream
(`message.part.updated`, `message.part.delta`, `message.updated`). No side effects on import (tests use it).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agent_distill.episode import Episode

THOUGHT_CHARS = 6000  # of a thought, per live frame
OUT_CHARS = 6000  # of a tool result (what the model saw), per live frame


def short_tool(name: str) -> str:
    """`mcp__hf__hub_repo_search` -> `hub_repo_search`; built-in tools keep their name."""
    return name.split("__", 2)[2] if name.startswith("mcp__") and name.count("__") >= 2 else name


def tool_arg(name: str, args: Any) -> str:
    if not isinstance(args, dict):
        return str(args or "")
    for key in ("command", "path", "file_path", "query", "pattern"):
        if isinstance(args.get(key), str) and len(args) <= 2:
            return args[key]
    return json.dumps(args, ensure_ascii=False, separators=(", ", ": "))


def result_text(result: Any) -> str:
    if isinstance(result, dict):
        return "\n".join(str(b.get("text", "")) for b in result.get("content") or [] if isinstance(b, dict))
    return str(result or "")


def answer_text(answer: Any) -> str:
    """The answer as the page shows it (Markdown): a text answer as is, a structured one field by field."""
    if hasattr(answer, "model_dump"):
        answer = answer.model_dump(mode="json")
    if isinstance(answer, dict):
        return "\n".join(f"- **{key}**: {'none' if value is None else value}" for key, value in answer.items())
    return str(answer)


def error_text(error: Any) -> str:
    """An OpenCode error object (`{name, data: {message}}`) or anything else, as one short line."""
    if isinstance(error, dict):
        data = error.get("data") if isinstance(error.get("data"), dict) else {}
        return str(data.get("message") or error.get("message") or error.get("name") or error)[:300]
    return str(error)[:300]


@dataclass
class AgentRun:
    side: str  # "teacher" | "student"
    label: str
    model: str
    count_thinking: bool = False
    # Counts a thought's tokens with the student's tokenizer; None (even for "") while it is not loaded: no count shown.
    count_tokens: Callable[[str], int | None] = field(default=lambda _text: None, repr=False)
    status: str = "waiting"  # waiting | waking | running | done
    started: float | None = None
    finished: float | None = None
    rows: list[dict[str, Any]] = field(default_factory=list)
    episode: Episode | None = None
    grade: dict[str, Any] | None = None
    error: str | None = None
    usage_in: int = 0
    usage_out: int = 0
    _message: int = -1
    _blocks: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    _tools: dict[str, dict[str, Any]] = field(default_factory=dict)
    _live_usage: dict[str, Any] = field(default_factory=dict)
    # OpenCode: message roles and turns, messages already counted in the usage, text and reasoning rows by part id.
    _roles: dict[str, str] = field(default_factory=dict)
    _turns: dict[str, int] = field(default_factory=dict)
    _counted: set[str] = field(default_factory=set)
    _parts: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        if self.started is None:
            return 0.0
        return (self.finished or time.monotonic()) - self.started

    def on_event(self, event: dict[str, Any]) -> None:
        """One event of the harness's live feed: OpenCode's bus events have dotted types (`message.part.updated`),
        Pi's JSON events do not (`message_update`). Both become the same rows."""
        if "." in str(event.get("type") or ""):
            self._opencode_event(event)
        else:
            self._pi_event(event)

    # Pi's JSON event stream (pi docs/json.md): deltas for the live view, `message_end` is authoritative.
    def _pi_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "message_start" and (event.get("message") or {}).get("role") == "assistant":
            self._message += 1
            self._live_usage = {}
        elif kind == "message_update":
            self._live_usage = event.get("usage") or {}
            self._update(event.get("assistantMessageEvent") or {})
        elif kind == "message_end" and (event.get("message") or {}).get("role") == "assistant":
            message = event["message"]
            for index, block in enumerate(message.get("content") or []):
                self._final_block(index, block)
            usage = message.get("usage") or {}
            self.usage_in += int(usage.get("input") or 0) + int(usage.get("cacheRead") or 0)
            self.usage_out += int(usage.get("output") or 0)
            self._live_usage = {}
            if message.get("stopReason") in ("error", "aborted") and message.get("errorMessage"):
                self.error = str(message.get("errorMessage"))[:300]
        elif kind == "tool_execution_start":
            row = self._tool_row(str(event.get("toolCallId")), str(event.get("toolName") or ""))
            row.update(status="running", arg=tool_arg(row["tool"], event.get("args")))
        elif kind == "tool_execution_end":
            row = self._tool_row(str(event.get("toolCallId")), str(event.get("toolName") or ""))
            text = result_text(event.get("result"))
            row.update(status="error" if event.get("isError") else "ok", out=text[:OUT_CHARS], out_len=len(text))

    # OpenCode 1.x bus events (`/event`): a part's `message.part.updated` carries its full state (text so far, a tool
    # call's input, status and output), `message.part.delta` streams text, `message.updated` carries a finished
    # message's tokens.
    def _opencode_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        props = event.get("properties") or {}
        if kind == "message.updated":
            info = props.get("info") or {}
            message_id, role = str(info.get("id")), str(info.get("role") or "")
            self._roles[message_id] = role
            if role != "assistant":
                return
            if message_id not in self._turns:
                self._message += 1
                self._turns[message_id] = self._message
            if (info.get("time") or {}).get("completed") and message_id not in self._counted:
                self._counted.add(message_id)
                tokens = info.get("tokens") or {}
                self.usage_in += int(tokens.get("input") or 0) + int((tokens.get("cache") or {}).get("read") or 0)
                self.usage_out += int(tokens.get("output") or 0) + int(tokens.get("reasoning") or 0)
            if info.get("error"):
                self.error = error_text(info["error"])
        elif kind == "message.part.updated":
            part = props.get("part") or {}
            if self._roles.get(str(part.get("messageID"))) == "user":
                return
            turn = self._turns.get(str(part.get("messageID")), self._message)
            if part.get("type") in ("reasoning", "text"):
                if part.get("synthetic") or part.get("ignored"):
                    return
                row = self._part_row(str(part.get("id")), "think" if part["type"] == "reasoning" else "text", turn)
                row["text"] = str(part.get("text") or "")
                if (part.get("time") or {}).get("end"):
                    row["status"] = "done"
            elif part.get("type") == "tool":
                state = part.get("state") or {}
                row = self._tool_row(str(part.get("callID")), str(part.get("tool") or ""))
                if state.get("input"):
                    row["arg"] = tool_arg(row["tool"], state["input"])
                status = state.get("status")
                if status == "pending":
                    row["status"] = "writing"
                elif status == "running":
                    row["status"] = "running"
                elif status in ("completed", "error"):
                    text = str(state.get("output") if status == "completed" else state.get("error") or "")
                    row.update(status="ok" if status == "completed" else "error", out=text[:OUT_CHARS],
                               out_len=len(text))  # fmt: skip
        elif kind == "message.part.delta":
            row = self._parts.get(str(props.get("partID")))
            if row is not None and props.get("field") == "text":
                row["text"] += str(props.get("delta") or "")
        elif kind == "session.error" and props.get("error"):
            self.error = error_text(props["error"])

    def _part_row(self, part_id: str, kind: str, turn: int) -> dict[str, Any]:
        if part_id not in self._parts:
            row = {"kind": kind, "text": "", "status": "live", "turn": turn}
            self._parts[part_id] = row
            self.rows.append(row)
        return self._parts[part_id]

    def _block(self, index: int, kind: str) -> dict[str, Any]:
        key = (self._message, index)
        if key not in self._blocks:
            row = {"kind": kind, "text": "", "status": "live", "turn": self._message}
            self._blocks[key] = row
            self.rows.append(row)
        return self._blocks[key]

    def _tool_row(self, call_id: str, name: str) -> dict[str, Any]:
        if call_id not in self._tools:
            row = {"kind": "tool", "tool": short_tool(name), "arg": "", "status": "writing", "turn": self._message}
            self._tools[call_id] = row
            self.rows.append(row)
        return self._tools[call_id]

    def _update(self, update: dict[str, Any]) -> None:
        kind, index = update.get("type"), int(update.get("contentIndex") or 0)
        if kind in ("thinking_start", "thinking_delta"):
            self._block(index, "think")["text"] += str(update.get("delta") or "")
        elif kind in ("text_start", "text_delta"):
            self._block(index, "text")["text"] += str(update.get("delta") or "")
        elif kind == "toolcall_start":
            row = self._tool_row(str(update.get("id")), str(update.get("toolName") or ""))
            self._blocks[(self._message, index)] = row
        elif kind == "toolcall_end":
            call = update.get("toolCall") or {}
            row = self._tool_row(str(call.get("id")), str(call.get("name") or ""))
            row.update(arg=tool_arg(row["tool"], call.get("arguments")), status="calling")

    def _final_block(self, index: int, block: dict[str, Any]) -> None:
        kind = block.get("type")
        if kind == "thinking":
            row = self._block(index, "think")
            row.update(text=str(block.get("thinking") or ""), status="done")
        elif kind == "text":
            row = self._block(index, "text")
            row.update(text=str(block.get("text") or ""), status="done")
        elif kind == "toolCall":
            row = self._tool_row(str(block.get("id")), str(block.get("name") or ""))
            row["arg"] = row["arg"] or tool_arg(row["tool"], block.get("arguments"))

    # What the page draws.
    def snapshot(self, price_in: float, price_out: float, gpu_per_hour: float) -> dict[str, Any]:
        rows = []
        thinking_tokens = 0
        for row in self.rows:
            if row["kind"] == "think":
                if not row["text"].strip():
                    continue
                tokens = self.count_tokens(row["text"]) if self.count_thinking else None
                if tokens is not None:
                    row["tokens"] = tokens
                    thinking_tokens += tokens
                shown = {k: v for k, v in row.items() if k != "turn"}
                shown["chars"] = len(row["text"])
                if len(row["text"]) > THOUGHT_CHARS:  # frames are resent twice a second: send a long thought's tail
                    shown["text"] = "…" + row["text"][-THOUGHT_CHARS:]
                rows.append(shown)
            elif row["kind"] == "text":
                if row["text"].strip():
                    rows.append({**{k: v for k, v in row.items() if k != "turn"}, "text": row["text"][-2000:]})
            else:
                rows.append({k: v for k, v in row.items() if k != "turn"})
        answer = None
        if self.episode is not None and self.episode.answer:
            answer = answer_text(self.episode.answer)
            if rows and rows[-1]["kind"] == "text" and rows[-1]["text"].strip() == answer.strip():
                rows.pop()  # shown as the answer below the panel
        tokens_out = self.usage_out + int(self._live_usage.get("output") or 0)
        tool_calls = sum(1 for r in self.rows if r["kind"] == "tool")
        cost = (self.usage_in * price_in + tokens_out * price_out) / 1e6 if self.side == "teacher" else (
            self.elapsed / 3600 * gpu_per_hour)  # fmt: skip
        return {
            "side": self.side,
            "label": self.label,
            "model": self.model,
            "status": self.status,
            "elapsed": round(self.elapsed, 1),
            "tool_calls": tool_calls,
            "rows": rows,
            "thinking_tokens": thinking_tokens if self.count_thinking and self.count_tokens("") is not None else None,
            "output_tokens": tokens_out,
            "cost": round(cost, 5),
            "answer": answer,
            "grade": self.grade,
            "error": self.error if self.status == "done" else None,
        }
