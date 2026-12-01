"""The pinned vLLM of every stage that serves a model (DESIGN.md §6, pinned versions).

A profile's `[serve]` pins vLLM (`vllm_version`), which the job installs into its own environment (`vllm ==
<version>` next to the stage's Python). Job images often ship another vLLM first on the PATH (the default
`huggingface/trl` image puts `/opt/venv/bin` there, with an unpinned vLLM), so a stage never looks `vllm` up on the
PATH: it runs the binary next to its own interpreter, or an explicit path (`--vllm-binary`). A profile with
`vllm = "image"` (a vendor image such as Inkling's) serves the image's vLLM, by the explicit path the job resolves.

Before starting the server a stage checks the binary's real version against the pin, and refuses on a mismatch
unless `--allow-vllm-mismatch` is passed, which still warns and is recorded. Once the server is up its `/version`
must agree. The version that actually served is recorded in every episode's metadata (`vllm_version`, next to
`harness_version`), the stage's summaries and the dataset card.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MISMATCH_FLAG = "--allow-vllm-mismatch"
IMAGE = "image"
_VERSION = re.compile(r"(\d+\.\d+(?:\.\d+)?\S*)$")


@dataclass(frozen=True)
class VllmRuntime:
    """The vLLM that serves a stage's model: its binary (empty for an external server), real version and pin."""

    binary: str
    version: str
    pin: str  # the profile's `vllm_version`, or "image" for `vllm = "image"` profiles
    mismatch_allowed: bool = False

    @property
    def id(self) -> str:
        return f"vllm@{self.version}"

    def metadata(self) -> dict[str, Any]:
        """Episode metadata fields (scalars, so Pi session headers carry them too)."""
        fields: dict[str, Any] = {"vllm_version": self.version, "vllm_pin": self.pin}
        if self.mismatch_allowed:
            fields["vllm_mismatch_allowed"] = True
        return fields


def pin_of(serve: Any) -> str:
    """The profile's pin: its `vllm_version`, or "image" when it serves the image's own vLLM."""
    return IMAGE if serve.vllm == IMAGE else serve.vllm_version


def pinned_binary(serve: Any, binary: str = "") -> str:
    """The vLLM binary to run, never looked up on the PATH.

    An explicit `binary` must be a path (the jobs of `vllm = "image"` profiles pass the image's, resolved in the job's
    shell). Otherwise the `vllm` installed next to this interpreter: the job installs `vllm==<pin>` into the stage's
    own environment (`jobs.python_module`).
    """
    if binary:
        if os.sep not in binary:
            raise SystemExit(f"--vllm-binary must be a path, not {binary!r}: a PATH lookup may find another vLLM")
        return str(Path(binary).absolute())
    if serve.vllm == IMAGE:
        raise SystemExit("this profile serves the image's vLLM (vllm = 'image'): pass its path as --vllm-binary")
    # The interpreter's own bin folder, not its resolved target: a venv's python is a symlink to the base Python.
    local = Path(sys.executable).parent / "vllm"
    if not local.exists():
        raise SystemExit(
            f"vllm=={serve.vllm_version} is not installed in this environment ({sys.prefix}); the job installs it "
            "next to the stage (`jobs.python_module` deps), or pass its path as --vllm-binary"
        )
    return str(local)


def _interpreter(binary: str) -> str | None:
    """The Python a console script runs under (its shebang), or None."""
    try:
        with open(binary, "rb") as handle:
            first = handle.readline(512).decode("utf-8", "replace").strip()
    except OSError:
        return None
    if not first.startswith("#!"):
        return None
    parts = first[2:].split()
    if not parts:
        return None
    if Path(parts[0]).name == "env" and len(parts) > 1:  # `#!/usr/bin/env python3`
        return parts[1]
    return parts[0] if "python" in Path(parts[0]).name else None


def installed_version(binary: str) -> str:
    """The version of the vLLM that `binary` runs, without importing vLLM's CUDA stack where possible."""
    if Path(binary).parent == Path(sys.executable).parent:
        try:
            return importlib.metadata.version("vllm")
        except importlib.metadata.PackageNotFoundError:
            pass
    python = _interpreter(binary)
    commands = []
    if python:
        commands.append([python, "-c", "import importlib.metadata as m; print(m.version('vllm'))"])
    commands.append([binary, "--version"])
    for command in commands:
        try:
            output = subprocess.run(command, capture_output=True, text=True, timeout=600, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if lines and (match := _VERSION.search(lines[-1])):
            return match.group(1)
    raise SystemExit(f"could not determine the vLLM version of {binary}")


def same_version(version: str, pin: str) -> bool:
    """`0.33.0+cu129` is vllm 0.33.0: compare without the local build tag."""
    return version.split("+")[0] == pin.split("+")[0]


def check(version: str, pin: str, *, allow_mismatch: bool, what: str) -> bool:
    """Refuse (SystemExit) when `version` is not the profile's `pin`, unless `allow_mismatch`, which warns instead.
    Returns whether the override was used."""
    if pin == IMAGE or same_version(version, pin):
        return False
    message = f"{what} is vllm {version}, but the profile pins vllm {pin}"
    if not allow_mismatch:
        raise SystemExit(f"{message}; pass {MISMATCH_FLAG} to serve anyway (recorded in every episode)")
    print(f"WARNING: {message} ({MISMATCH_FLAG}: serving anyway, recorded)", flush=True)
    return True


def prepare(serve: Any, binary: str = "", *, allow_mismatch: bool = False) -> VllmRuntime:
    """The pinned binary and its checked version, before any GPU time is spent on starting it."""
    path = pinned_binary(serve, binary)
    version = installed_version(path)
    pin = pin_of(serve)
    used = check(version, pin, allow_mismatch=allow_mismatch, what=path)
    print(f"vLLM {version} at {path} (profile pin: {pin})", flush=True)
    return VllmRuntime(path, version, pin, used)


def check_imported(pin: str, *, allow_mismatch: bool = False) -> VllmRuntime:
    """Offline vLLM (`from vllm import LLM`: the `replay` and `annotate` stages) runs the vLLM of this interpreter's
    environment, where the job installs the pin: check it before loading a model."""
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        raise SystemExit(f"vLLM is not installed in this environment ({sys.prefix})") from None
    used = check(version, pin, allow_mismatch=allow_mismatch, what=f"the vLLM in {sys.prefix}")
    print(f"vLLM {version} in {sys.prefix} (pin: {pin})", flush=True)
    return VllmRuntime(sys.executable, version, pin, used)


def served_version(base_url: str, timeout: float = 10) -> str | None:
    """What a running vLLM server reports at `/version` (None when it does not answer)."""
    url = base_url.rstrip("/").removesuffix("/v1") + "/version"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return str(json.loads(response.read().decode())["version"])
    except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError, KeyError):
        return None


def confirm(runtime: VllmRuntime | None, pin: str, base_url: str, *, allow_mismatch: bool = False) -> VllmRuntime:
    """After the server is healthy: its `/version` must be the binary's. Without a checked binary (`--no-serve`, or
    GRPO's `uvx --from vllm==<pin>`), the server's own version is checked against `pin` here."""
    reported = served_version(base_url)
    if runtime is None:
        if reported is None:
            check("unknown (no /version)", pin, allow_mismatch=allow_mismatch, what="the running server")
            return VllmRuntime("", "unknown", pin, pin != IMAGE)
        used = check(reported, pin, allow_mismatch=allow_mismatch, what="the running server")
        return VllmRuntime("", reported, pin, used)
    if reported is not None and not same_version(reported, runtime.version):
        raise SystemExit(f"the vLLM server reports version {reported}, but {runtime.binary} is {runtime.version}")
    return runtime
