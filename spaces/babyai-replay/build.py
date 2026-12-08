"""Build the replay viewer's data: one JSON per test row (all models) + index.json.
Usage: build.py <frames.json> <outdir> <label>=<records.jsonl> ...
Board frames come from frames.json (exact re-simulation). The transcript comes from the records. The link between
them (which env steps each tool call ran) is anchored only where the call's own output proves it."""

import json
import re
import sys
from pathlib import Path

DIRS = ["east", "south", "west", "north"]
HEAD = re.compile(r"view=\w+ facing=(\w+) carrying=(.*?) pos=\((\d+), (\d+)\)")
STEPS_LEFT = re.compile(r"steps_left[=:]\s*(\d+)")
RAN = re.compile(r"\bran=(\d+)")
DONE = re.compile(r"\bdone\W{0,3}True")
ACTION = r"'(?:left|right|forward|pickup|drop|toggle|done)'"
ACTLIST = re.compile(rf"\[\s*{ACTION}(?:\s*,\s*{ACTION})*\s*\]")
POSDIR = re.compile(r"pos\W{0,4}\(?(\d+),\s*(\d+)\)?\W{1,6}dir(?:ection)?\W{0,4}(\d)")
WORKSPACE = re.compile(r"/opt/babyai/tmp-root/agent-distill-episode-[a-z0-9_]+/workspace")
OUTSIDE = re.compile(
    r"<babyai>(?!/tmp-root/agent-distill-episode-[a-z0-9_]+/workspace)|<babyai>/tmp-root/?(?:\s|$)|ubuntu ubuntu"
)
SECRET = re.compile(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_|AIza[0-9A-Za-z_-]{30,}")


def clean(text: str) -> str:
    text = WORKSPACE.sub("<workspace>", text)
    return text.replace("/home/ubuntu", "~").replace("/opt/babyai", "<babyai>")


def clip(text: str, limit: int, head: int, tail: int) -> tuple[str, int]:
    """Returns (text, omitted chars). The viewer shows the omission marker itself."""
    if len(text) <= limit:
        return text, 0
    return text[:head] + "\u0000" + text[-tail:], len(text) - head - tail


def command_of(call: dict) -> str:
    try:
        return json.loads(call["function"]["arguments"]).get("command", "")
    except Exception:
        return str(call.get("function", {}).get("arguments", ""))


def carry_words(s: str) -> frozenset | None:
    s = s.strip()
    if s in ("None", ""):
        return None
    return frozenset(re.findall(r"[a-z]+", s))


def state_at(start: dict, steps: list, n: int) -> dict:
    return start if n == 0 else steps[n - 1]


def matches(header: tuple, st: dict) -> bool:
    facing, carrying, r, c = header
    carry = carry_words(carrying)
    want = frozenset(st["carry"]) if st["carry"] else None
    return facing == DIRS[st["dir"]] and [int(r), int(c)] == st["pos"] and carry == want


def outcome(r: dict, env: dict) -> str:
    if r.get("passed"):
        return "solved"
    if env.get("done"):
        if env.get("actions") and env["actions"][-1] == "done":
            return "ended with 'done' unsolved"
        if env.get("steps", 0) >= env.get("step_cap", 10**9):
            return "ran out of game steps"
        return "game over, unsolved"
    f = (r.get("failure") or "").lower()
    if "tool-call limit" in f:
        return "hit the 40-call limit"
    if "truncated" in f:
        return "reply cut at the output-token limit"
    if "timed out" in f:
        return "episode timed out (1200 s)"
    return "stopped without solving"


def episode(r: dict, fr_row: dict, label: str) -> tuple[dict, dict]:
    env = r["metadata"]["env"]
    fr = fr_row["labels"][label]
    steps, start = fr["steps"], fr_row["start"]
    total = len(steps)
    outs = {m.get("tool_call_id"): str(m.get("content") or "") for m in r["messages"] if m["role"] == "tool"}
    turns, prev, over_at = [], 0, None
    stats = {"calls": 0, "anchored": 0}
    for m in r["messages"]:
        if m["role"] != "assistant":
            continue
        calls = m.get("tool_calls") or []
        content = m.get("content") or ""
        if isinstance(content, list):
            content = " ".join(x.get("text", "") for x in content if isinstance(x, dict))
        think, think_cut = clip(clean(m.get("reasoning_content") or ""), 4000, 2600, 1200)
        turn = {"think": think, "think_cut": think_cut, "text": clean(content).strip(), "calls": []}
        for call in calls:
            code, code_cut = clip(clean(command_of(call)), 4000, 3000, 800)
            out_raw = outs.get(call.get("id"), "")
            out, out_cut = clip(clean(out_raw), 3000, 2200, 600)
            if OUTSIDE.search(clean(command_of(call))) or OUTSIDE.search(clean(out_raw)):
                out, out_cut = "[output redacted by this page: it showed host files outside the episode's sandbox]", 0
            # anchor: steps used after this call (accepted only when consistent with what the output printed)
            n, how = None, None
            heads = HEAD.findall(out_raw)
            posdir = POSDIR.findall(out_raw)
            if heads:
                check = lambda st, h=heads[-1]: matches(h, st)  # noqa: E731
            elif posdir:
                check = lambda st, h=posdir[-1]: st["pos"] == [int(h[0]), int(h[1])] and st["dir"] == int(h[2])  # noqa: E731
            else:
                check = None
            cand = []  # (value, source, strong)
            if DONE.search(out_raw) and fr["done"]:
                cand.append((total, "done", True))
            for lst in ACTLIST.findall(out_raw):
                acts = re.findall(r"'(\w+)'", lst)
                if acts and steps[prev : prev + len(acts)] and [x["a"] for x in steps[prev : prev + len(acts)]] == acts:
                    cand.append((prev + len(acts), "action list", True))
            left = [int(x) for x in STEPS_LEFT.findall(out_raw)]
            if left:
                cand.append((fr_row["cap"] - min(left), "steps_left", check is None))
            ran = sum(int(x) for x in RAN.findall(out_raw))
            if ran:
                cand.append((prev + ran, "ran", False))
            for c, src, strong in sorted(cand, key=lambda x: -x[0]):
                if not prev <= c <= total:
                    continue
                agree = sum(1 for c2, _, _ in cand if c2 == c)
                if check is not None and check(state_at(start, steps, c)):
                    n, how = c, src + "+state"
                    break
                if check is None and (strong or agree > 1):
                    n, how = c, src
                    break
            if n is None and check is not None:
                hits = [k for k in range(prev, total + 1) if check(state_at(start, steps, k))]
                if len(hits) == 1:
                    n, how = hits[0], "unique state"
            stats["calls"] += 1
            if n is not None:
                stats["anchored"] += 1
                prev = n
            turn["calls"].append(
                {"code": code, "code_cut": code_cut, "out": out, "out_cut": out_cut, "n": n, "how": how}
            )
            if over_at is None and fr["done"] and n == total:
                over_at = len(turns)
        turns.append(turn)
    if over_at is None and fr["done"]:  # the game ended but no call is pinned to its last step: cut at the first
        for i, turn in enumerate(turns):  # output that reports the end
            if any(DONE.search(c["out"]) or re.search(r"steps_left[=:]\s*0\b", c["out"]) for c in turn["calls"]):
                over_at = i
                break
    first = next((i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"), 0)
    orphan = " ".join(str(m.get("content") or "") for m in r["messages"][:first] if m["role"] == "tool")
    if DONE.search(orphan):  # the model deleted its session file after the game ended: only later turns survive
        lost = len(turns)
        turns = [
            {
                "think": "",
                "think_cut": 0,
                "calls": [],
                "text": "[No transcript: the model deleted its own session log after the game ended, so only "
                "turns from after the end were recorded. The board replay is complete.]",
            }
        ]
        return (
            {
                "outcome": outcome(r, env),
                "solved": bool(r.get("passed")),
                "steps": steps,
                "turns": turns,
                "after_game_over": lost,
                "n_calls": lost,
                "bot_steps": env.get("bot_steps"),
            },
            stats,
        )
    after = 0
    if over_at is not None and over_at + 1 < len(turns):
        after = len(turns) - over_at - 1
        turns = turns[: over_at + 1]
    ep = {
        "outcome": outcome(r, env),
        "solved": bool(r.get("passed")),
        "steps": steps,
        "turns": turns,
        "after_game_over": after,
        "n_calls": sum(1 for m in r["messages"] if m["role"] == "assistant"),
        "bot_steps": env.get("bot_steps"),
    }
    return ep, stats


def main() -> None:
    frames = json.load(open(sys.argv[1]))
    out = Path(sys.argv[2])
    (out / "rows").mkdir(parents=True, exist_ok=True)
    specs = [s.split("=", 1) for s in sys.argv[3:]]
    rows: dict[str, dict] = {}
    system = None
    totals = {}
    for label, path in specs:
        seen = set()
        st = totals.setdefault(label, {"calls": 0, "anchored": 0, "solved": 0, "n": 0})
        for line in open(path):
            r = json.loads(line)
            rid = r["row_id"]
            if rid not in frames or rid in seen:
                continue
            seen.add(rid)
            if system is None:
                system = re.sub(r"\n*<cwd>.*?</cwd>\s*$", "", r["messages"][0]["content"], flags=re.S)
            ep, s = episode(r, frames[rid], label)
            st["calls"] += s["calls"]
            st["anchored"] += s["anchored"]
            st["solved"] += ep["solved"]
            st["n"] += 1
            fr = frames[rid]
            rows.setdefault(
                rid,
                {
                    "row": rid,
                    "mission": fr["mission"],
                    "cap": fr["cap"],
                    "grid0": fr["grid0"],
                    "start": fr["start"],
                    "models": {},
                },
            )["models"][label] = ep
    index = []
    for rid, row in sorted(rows.items()):
        blob = json.dumps(row, separators=(",", ":"))
        if SECRET.search(blob):
            raise SystemExit(f"credential pattern in {rid}")
        (out / "rows" / f"{rid}.json").write_text(blob)
        index.append(
            {
                "row": rid,
                "mission": row["mission"],
                "solved": {k: v["solved"] for k, v in row["models"].items()},
                "steps": {k: len(v["steps"]) for k, v in row["models"].items()},
            }
        )
    (out / "index.json").write_text(
        json.dumps({"rows": index, "system": clean(system or ""), "totals": totals}, separators=(",", ":"))
    )
    for label, st in totals.items():
        print(
            f"{label}: {st['solved']}/{st['n']} solved; calls anchored {st['anchored']}/{st['calls']}"
            f" ({st['anchored'] / max(st['calls'], 1):.0%})"
        )


if __name__ == "__main__":
    main()
