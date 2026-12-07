"""Persistent Python session for the agent (examples/babyai-repl), started by the `py` command on first use.

Listens on `<game dir>/kernel.sock`; each connection sends one code block and gets back its output: stdout and stderr,
the repr of a final expression (as in a notebook), or the traceback, cut to OUTPUT_LIMIT characters. Variables persist
between calls. A call that runs longer than CALL_TIMEOUT seconds is interrupted. The session exits when the game
server is gone or after IDLE_TIMEOUT seconds without a call.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import signal
import socket
import sys
import traceback

OUTPUT_LIMIT = 2000
CALL_TIMEOUT = 60
IDLE_TIMEOUT = 1200


class CallTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise CallTimeout(f"the call ran longer than {CALL_TIMEOUT} seconds and was interrupted")


def run(code: str, namespace: dict) -> str:
    out = io.StringIO()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CALL_TIMEOUT)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            tree = ast.parse(code, mode="exec")
            last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            if last is not None:
                tree.body = tree.body[:-1]
            exec(compile(tree, "<py>", "exec"), namespace)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<py>", "eval"), namespace)
                if value is not None:
                    print(repr(value))
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)) and not isinstance(exc, CallTimeout):
            print(f"{type(exc).__name__} ignored (the session keeps running)", file=out)
        else:
            info = traceback.TracebackException.from_exception(exc)
            info.stack = traceback.StackSummary.from_list([f for f in info.stack if f.filename == "<py>"])
            print("".join(info.format()), file=out, end="")  # only the agent's own frames
    finally:
        signal.alarm(0)
    text = out.getvalue()
    if len(text) > OUTPUT_LIMIT:
        cut = len(text) - OUTPUT_LIMIT
        text = text[: OUTPUT_LIMIT // 2] + f"\n[... {cut} characters cut ...]\n" + text[-OUTPUT_LIMIT // 2 :]
    return text


def main() -> None:
    game_dir = sys.argv[1]
    sys.path.insert(0, game_dir)
    import game

    namespace: dict = {"__name__": "__main__"}
    try:
        game.install(namespace, os.path.join(game_dir, "env.sock"))
    except Exception as exc:
        print(f"cannot reach the game: {exc}", file=sys.stderr)
        sys.exit(1)
    path = os.path.join(game_dir, "kernel.sock")
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    server.settimeout(5)
    idle = 0.0
    while idle < IDLE_TIMEOUT and os.path.exists(os.path.join(game_dir, "env.sock")):  # gone: the episode is over
        try:
            conn, _ = server.accept()
        except TimeoutError:
            idle += 5
            continue
        idle = 0.0
        with conn, conn.makefile("rwb") as stream:
            request = json.loads(stream.readline() or b"{}")
            output = run(request.get("code", ""), namespace)
            stream.write((json.dumps({"output": output}) + "\n").encode())
            stream.flush()
    server.close()
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


if __name__ == "__main__":
    main()
