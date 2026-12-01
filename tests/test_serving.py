"""The pinned vLLM (agent_distill.serving): which binary serves, the version check, where it is recorded."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from agent_distill import pipeline, serving
from agent_distill.config import ServeSettings, load_profile, load_run
from agent_distill.records import RecordWriter, read_jsonl
from agent_distill.stages import common
from agent_distill.stages import eval as eval_stage
from agent_distill.task import Limits
from tests.test_eval_stage import ENDPOINT, ROWS, TASK, FakeHarness

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PYTHON = sys.executable  # before the fixture points sys.executable at a fake stage venv


def fake_vllm(path: Path, version: str) -> Path:
    """A `vllm` console script that answers `--version` (its interpreter has no vllm package, as in CI)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{PYTHON}\nimport sys\nif sys.argv[1:] == ['--version']:\n    print('{version}')\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def stage_venv(tmp_path, monkeypatch):
    """A stage environment like a job's /work/venv: its python and the pinned `vllm` side by side, and the image's
    other vLLM first on the PATH (the default `huggingface/trl` image's /opt/venv/bin)."""
    venv_bin = tmp_path / "work-venv" / "bin"
    venv_bin.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(venv_bin / "python"))
    image_bin = tmp_path / "opt-venv" / "bin"
    fake_vllm(image_bin / "vllm", "0.34.0")
    monkeypatch.setenv("PATH", f"{image_bin}:/usr/bin:/bin")
    return venv_bin


# --------------------------------------------------------------------------------------------------
# Which binary serves
# --------------------------------------------------------------------------------------------------


def test_the_stage_serves_the_vllm_next_to_its_python_not_the_one_on_path(stage_venv) -> None:
    pinned = fake_vllm(stage_venv / "vllm", "0.33.0")
    serve = ServeSettings(vllm_version="0.33.0")
    assert serving.pinned_binary(serve) == str(pinned)
    runtime = serving.prepare(serve)
    assert runtime.binary == str(pinned) and runtime.version == "0.33.0" and not runtime.mismatch_allowed
    student = load_profile("students", "qwen3.5-4b-think")
    command = eval_stage.vllm_command(student, student.model, "", runtime.binary)
    assert command[:3] == [str(pinned), "serve", student.model]


def test_a_missing_pinned_vllm_refuses_instead_of_falling_back_to_path(stage_venv) -> None:
    with pytest.raises(SystemExit, match=r"vllm==0\.33\.0 is not installed"):
        serving.pinned_binary(ServeSettings(vllm_version="0.33.0"))


def test_an_explicit_binary_must_be_a_path() -> None:
    with pytest.raises(SystemExit, match="must be a path"):
        serving.pinned_binary(ServeSettings(), "vllm")
    assert serving.pinned_binary(ServeSettings(vllm="image"), "/usr/local/bin/vllm") == "/usr/local/bin/vllm"
    with pytest.raises(SystemExit, match="--vllm-binary"):  # an image profile names the image's binary
        serving.pinned_binary(ServeSettings(vllm="image"))


# --------------------------------------------------------------------------------------------------
# The version check
# --------------------------------------------------------------------------------------------------


def test_installed_version_reads_the_binary_not_this_process(tmp_path) -> None:
    assert serving.installed_version(str(fake_vllm(tmp_path / "bin" / "vllm", "0.34.0"))) == "0.34.0"


def test_a_mismatch_fails_loudly_unless_overridden(stage_venv, capsys) -> None:
    fake_vllm(stage_venv / "vllm", "0.34.0")
    serve = ServeSettings(vllm_version="0.33.0")
    with pytest.raises(
        SystemExit, match=r"is vllm 0\.34\.0, but the profile pins vllm 0\.33\.0.*--allow-vllm-mismatch"
    ):
        serving.prepare(serve)
    runtime = serving.prepare(serve, allow_mismatch=True)
    assert "WARNING" in capsys.readouterr().out
    assert runtime.metadata() == {"vllm_version": "0.34.0", "vllm_pin": "0.33.0", "vllm_mismatch_allowed": True}


def test_image_profiles_record_the_image_version_without_a_pin(tmp_path) -> None:
    binary = fake_vllm(tmp_path / "usr" / "local" / "bin" / "vllm", "0.1.dev25855+g7cb5dae22")
    runtime = serving.prepare(ServeSettings(vllm="image"), str(binary))
    assert runtime.metadata() == {"vllm_version": "0.1.dev25855+g7cb5dae22", "vllm_pin": "image"}
    assert runtime.id == "vllm@0.1.dev25855+g7cb5dae22"


def test_local_build_tags_are_the_same_version() -> None:
    assert serving.same_version("0.33.0+cu129", "0.33.0") and not serving.same_version("0.34.0", "0.33.0")


def test_the_running_server_must_report_the_checked_version(monkeypatch) -> None:
    runtime = serving.VllmRuntime("/work/venv/bin/vllm", "0.33.0", "0.33.0")
    monkeypatch.setattr(serving, "served_version", lambda url: "0.33.0")
    assert serving.confirm(runtime, "0.33.0", "http://127.0.0.1:8000/v1") is runtime
    monkeypatch.setattr(serving, "served_version", lambda url: "0.34.0")
    with pytest.raises(SystemExit, match=r"reports version 0\.34\.0"):
        serving.confirm(runtime, "0.33.0", "http://127.0.0.1:8000/v1")


def test_an_external_server_is_checked_against_the_pin(monkeypatch) -> None:
    # `--no-serve`, and GRPO's `uvx --from vllm==<pin>`: no binary was checked, the server's /version is.
    monkeypatch.setattr(serving, "served_version", lambda url: "0.34.0")
    with pytest.raises(SystemExit, match=r"pins vllm 0\.33\.0"):
        serving.confirm(None, "0.33.0", "http://127.0.0.1:8000")
    assert serving.confirm(None, "0.34.0", "http://127.0.0.1:8000").version == "0.34.0"
    monkeypatch.setattr(serving, "served_version", lambda url: None)
    with pytest.raises(SystemExit, match="unknown"):
        serving.confirm(None, "0.33.0", "http://127.0.0.1:8000")


def test_offline_vllm_is_checked_in_process(monkeypatch) -> None:
    monkeypatch.setattr(serving.importlib.metadata, "version", lambda name: "0.34.0")
    with pytest.raises(SystemExit, match=r"pins vllm 0\.33\.0"):
        serving.check_imported("0.33.0")
    assert serving.check_imported("0.34.0").metadata() == {"vllm_version": "0.34.0", "vllm_pin": "0.34.0"}


# --------------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------------


def test_every_episode_records_the_serving_vllm(tmp_path) -> None:
    writer = RecordWriter(tmp_path / "eval", "base/test")
    runtime = serving.VllmRuntime("/work/venv/bin/vllm", "0.33.0", "0.33.0")
    plan = common.Plan(label="base", metadata=runtime.metadata())
    asyncio.run(common.run_episodes(FakeHarness(), TASK, ROWS, ENDPOINT, writer, plan, limits=Limits(),
                                    concurrency=1, cache=None))  # fmt: skip
    records = read_jsonl(writer.episodes)
    assert len(records) == len(ROWS)
    for record in records:  # next to harness_version
        assert record["harness_version"] == "2.3.2"
        assert record["metadata"]["vllm_version"] == "0.33.0" and record["metadata"]["vllm_pin"] == "0.33.0"
    for session in writer.sessions.glob("*.jsonl"):  # the Pi session header too
        header = json.loads(session.read_text().splitlines()[0])
        assert header["harness_version"] == "2.3.2" and header["vllm_version"] == "0.33.0"


def test_the_dataset_card_names_the_serving_vllm() -> None:
    card = eval_stage.dataset_card("org/run-eval", "pi@1.6.0", "hf-hub-qa", "vllm@0.33.0")
    assert "`pi@1.6.0`" in card and "Models served by `vllm@0.33.0`" in card
    assert "served by" not in eval_stage.dataset_card("org/run-traces", "pi@1.6.0", "hf-hub-qa")  # a routed teacher


def test_eval_main_serves_the_pinned_vllm_and_records_it(tmp_path, monkeypatch, stage_venv) -> None:
    pinned = fake_vllm(stage_venv / "vllm", "0.33.0")
    started: list[list[str]] = []
    plans: list[common.Plan] = []
    published: list[dict] = []

    class FakeProc:
        pid = 0

        def poll(self):
            return 0

    async def fake_run_episodes(harness, task, rows, endpoint, writer, plan, **kwargs):
        plans.append(plan)
        writer.episodes.touch()

    popen = eval_stage.subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):  # only the server; the version probe runs for real
        if "serve" in cmd:
            started.append(cmd)
            return FakeProc()
        return popen(cmd, *args, **kwargs)

    monkeypatch.setattr(eval_stage.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(eval_stage, "wait_for_vllm", lambda proc: None)
    monkeypatch.setattr(serving, "served_version", lambda url: "0.33.0")
    monkeypatch.setattr(eval_stage, "select_rows", lambda task, split, **kwargs: [{"arxiv_id": "1"}])
    monkeypatch.setattr(eval_stage, "run_episodes", fake_run_episodes)
    monkeypatch.setattr(eval_stage, "publish", lambda *args, **kwargs: published.append(kwargs))
    eval_stage.main(["--task", "examples/paper-urls", "--harness", "opencode@2.3.2", "--student", "qwen3.5-9b",
                     "--model", "Qwen/Qwen3.5-9B", "--split", "test", "--output-dir", str(tmp_path / "eval"),
                     "--cache", str(tmp_path / "cache"), "--judge", ""])  # fmt: skip
    (command,) = started
    assert command[0] == str(pinned)  # never the image's /opt/venv/bin/vllm, although it is first on the PATH
    (plan,) = plans
    assert plan.metadata == {"vllm_version": "0.33.0", "vllm_pin": "0.33.0"}
    summary = json.loads(next((tmp_path / "eval" / "summaries").rglob("*.json")).read_text())
    assert summary["vllm"] == {"vllm_version": "0.33.0", "vllm_pin": "0.33.0"}


# --------------------------------------------------------------------------------------------------
# Job commands and the run manifest
# --------------------------------------------------------------------------------------------------


def test_jobs_install_the_pin_and_never_name_a_path_vllm() -> None:
    run = pipeline.make_run(load_run(EXAMPLES / "hf-hub-qa" / "run-think-mixed-grounded.toml"))
    jobs = [*pipeline.eval_jobs(run, "R"), *pipeline.probe_jobs(run, "R")]
    for job in jobs:
        assert "'vllm==0.33.0'" in job.command or "vllm==0.33.0" in job.command
        assert "--vllm-binary" not in job.command and "command -v vllm" not in job.command
        assert serving.MISMATCH_FLAG not in job.command
    (replay,) = pipeline.replay_jobs(run, "R")
    assert "--vllm-version 0.33.0" in replay.command


def test_the_mismatch_override_reaches_every_serving_job_and_the_manifest() -> None:
    run = pipeline.make_run(
        load_run(EXAMPLES / "hf-hub-qa" / "run-think-mixed-grounded.toml", {"allow_vllm_mismatch": True})
    )
    built = [*pipeline.eval_jobs(run, "R"), *pipeline.probe_jobs(run, "R"), *pipeline.replay_jobs(run, "R"),
             *pipeline.grpo_jobs(run, "R")]  # fmt: skip
    assert all(serving.MISMATCH_FLAG in job.command for job in built)
    manifest = pipeline.serving_manifest(run)
    assert manifest["allow_vllm_mismatch"] is True
    assert manifest["student"] == {"profile": "qwen3.5-4b-think", "vllm_pin": "0.33.0", "image": "huggingface/trl"}
    assert pipeline.overrides(pipeline.parse_args(["run.toml", "--allow-vllm-mismatch"]))["allow_vllm_mismatch"]


def test_image_profiles_pass_the_images_binary_by_path() -> None:
    run = pipeline.make_run(load_run(EXAMPLES / "hf-hub-qa" / "run-inkling-8k.toml"))
    for job in pipeline.eval_jobs(run, "R"):
        assert '--vllm-binary "$(command -v vllm)"' in job.command and "vllm==" not in job.command
    assert pipeline.serving_manifest(run)["student"]["vllm_pin"] == "image"
