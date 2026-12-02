from __future__ import annotations

import base64
import io
import tarfile

import pytest
from typer.testing import CliRunner

from speculation_benchmark.cli import app
from speculation_benchmark.config import BenchmarkConfig, ModelSpec, OutputConfig, SuiteSpec
from speculation_benchmark.hf_jobs import (
    DEFAULT_HF_JOBS_IMAGE,
    HFJobOptions,
    build_hf_jobs_command,
    build_remote_specbench_args,
    bundle_local_package,
    format_hf_jobs_command,
    validate_hf_job_config,
)


def _sample_cfg(**output_overrides) -> BenchmarkConfig:
    return BenchmarkConfig(
        model=ModelSpec(
            model_repo="meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M",
            spec_type="draft-dflash",
            speculator_quant="Q4_K_M",
        ),
        draft_tokens=[0, 4, 8, 12],
        suites=[
            SuiteSpec(capability="coding", source="preset:coding", limit=15),
            SuiteSpec(capability="multimodal", source="preset:multimodal", limit=15),
        ],
        output=OutputConfig(**output_overrides),
        run_id="muse-glimmer-cloud-test",
    )


def test_build_remote_specbench_args() -> None:
    cfg = _sample_cfg(hf_dataset_repo="merve/drafter-bench", private=True, append=False)
    args = build_remote_specbench_args(cfg)
    assert args[0] == "run"
    assert "--model-repo" in args and "meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M" in args
    assert "--llama-cmd" in args and "/app/llama-server" in args
    assert "--spec-type" in args and "draft-dflash" in args
    assert "--speculator-quant" in args and "Q4_K_M" in args
    assert "--draft-tokens" in args and "0,4,8,12" in args
    assert "--suite" in args and "coding=preset:coding" in args
    assert "--limit" in args and "15" in args
    assert "--private" in args
    assert "--overwrite" in args
    assert "--run-id" in args and "muse-glimmer-cloud-test" in args

    # When draft_tokens is None (auto), --draft-tokens is omitted so the remote Job auto-selects from model config.
    auto_cfg = _sample_cfg(hf_dataset_repo="merve/drafter-bench").model_copy(
        update={"draft_tokens": None}
    )
    auto_args = build_remote_specbench_args(auto_cfg)
    assert "--draft-tokens" not in auto_args


def test_build_hf_jobs_command_with_package_source() -> None:
    cfg = _sample_cfg(hf_dataset_repo="merve/drafter-bench")
    job = HFJobOptions(
        flavor="l40sx1",
        timeout="2h",
        detach=True,
        namespace="merve",
        package_source="git+https://github.com/merve/speculation-benchmark.git",
        volumes=["hf://buckets/merve/bench:/artifacts"],
        plot_dir="/artifacts/charts",
    )
    cmd = build_hf_jobs_command(cfg, job)
    assert cmd[:3] == ["hf", "jobs", "run"]
    assert "--flavor" in cmd and "l40sx1" in cmd
    assert "--timeout" in cmd and "2h" in cmd
    assert "--secrets" in cmd and "HF_TOKEN" in cmd
    assert "--detach" in cmd
    assert "--namespace" in cmd and "merve" in cmd
    assert "--volume" in cmd and "hf://buckets/merve/bench:/artifacts" in cmd
    dash_idx = cmd.index("--")
    assert cmd[dash_idx + 1 : dash_idx + 4] == [DEFAULT_HF_JOBS_IMAGE, "bash", "-lc"]
    script = cmd[-1]
    assert 'LD_LIBRARY_PATH="/app:' in script
    assert "uvx --python 3.12 --from git+https://github.com/merve/speculation-benchmark.git specbench run" in script
    assert "specbench plot merve/drafter-bench --output-dir /artifacts/charts --run-ids muse-glimmer-cloud-test" in script


def test_bundle_local_package_and_inline_command() -> None:
    b64 = bundle_local_package()
    raw = base64.b64decode(b64)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "pyproject.toml" in names
    assert "README.md" in names
    assert "src/speculation_benchmark/cli.py" in names
    assert "src/speculation_benchmark/hf_jobs.py" in names
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    cfg = _sample_cfg(hf_dataset_repo="merve/drafter-bench")
    cmd = build_hf_jobs_command(cfg, HFJobOptions(flavor="a100-large", timeout="3h"))
    assert any(tok.startswith("SPECBENCH_BUNDLE_B64=") for tok in cmd)
    display = format_hf_jobs_command(cmd)
    assert "<inline-package-bundle:" in display
    assert b64 not in display


def test_validate_hf_job_rejects_ephemeral_dry_run_opt_in_and_local_suite() -> None:
    # Default opt-in config (no hf_dataset_repo) without volumes or --allow-dry-run is rejected.
    cfg_no_hub = _sample_cfg()
    with pytest.raises(ValueError, match="opt-in"):
        validate_hf_job_config(cfg_no_hub, HFJobOptions())
    # Allowed when a bucket volume is mounted or allow_dry_run=True.
    validate_hf_job_config(cfg_no_hub, HFJobOptions(volumes=["hf://buckets/merve/out:/out"]))
    validate_hf_job_config(cfg_no_hub, HFJobOptions(allow_dry_run=True))
    assert "--hf-dataset" not in build_remote_specbench_args(cfg_no_hub)

    cfg_dry = _sample_cfg(hf_dataset_repo="merve/drafter-bench", dry_run=True)
    with pytest.raises(ValueError, match="ephemeral"):
        validate_hf_job_config(cfg_dry, HFJobOptions())

    # Allowed when a bucket volume is mounted
    validate_hf_job_config(cfg_dry, HFJobOptions(volumes=["hf://buckets/merve/out:/out"]))

    cfg_local_suite = BenchmarkConfig(
        model=ModelSpec(model_repo="org/model-GGUF:Q4_K_M", spec_type="draft-mtp"),
        suites=[SuiteSpec(capability="coding", source="./my_local_prompts.jsonl")],
        output=OutputConfig(hf_dataset_repo="org/bench"),
    )
    with pytest.raises(ValueError, match="local path"):
        validate_hf_job_config(cfg_local_suite, HFJobOptions())

    # Allowed when suite lives inside a mounted volume (even without hf_dataset_repo).
    cfg_mounted_suite = BenchmarkConfig(
        model=ModelSpec(model_repo="org/model-GGUF:Q4_K_M", spec_type="draft-mtp"),
        suites=[SuiteSpec(capability="coding", source="/data/prompts.jsonl")],
        output=OutputConfig(),
    )
    validate_hf_job_config(cfg_mounted_suite, HFJobOptions(volumes=["hf://buckets/merve/data:/data:ro"]))


def test_cli_hf_job_print_command() -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "hf-job",
            "--flavor",
            "l40sx1",
            "--timeout",
            "2h",
            "--detach",
            "--print-command",
            "-m",
            "meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M",
            "--spec-type",
            "draft-dflash",
            "--suite",
            "coding,multimodal",
            "--limit",
            "10",
            "--hf-dataset",
            "merve/drafter-bench",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "hf jobs run" in result.output
    assert "ghcr.io/ggml-org/llama.cpp:server-cuda" in result.output
    assert "l40sx1" in result.output
    assert "auto (from spec_type & model config)" in result.output
    assert "--draft-tokens" not in result.output


def test_hf_job_falls_back_to_pypi_package_when_installed_without_source_tree(tmp_path) -> None:
    cfg = _sample_cfg()
    cmd = build_hf_jobs_command(
        cfg,
        HFJobOptions(
            flavor="l40sx1",
            volumes=["hf://buckets/merve/bench:/artifacts"],
            plot_dir="/artifacts/charts",
        ),
        repo_root=tmp_path,
    )
    assert not any(tok.startswith("SPECBENCH_BUNDLE_B64=") for tok in cmd)
    script = cmd[-1]
    assert "uvx --python 3.12 --from specbench-cli" in script
    assert "specbench run" in script
    assert "specbench plot" in script


def test_cli_version_flag() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0, result.output
    assert "specbench-cli" in result.output


def test_config_example_yaml_loads_with_opt_in_hub_publishing() -> None:
    from pathlib import Path

    example_path = Path(__file__).resolve().parents[1] / "config.example.yaml"
    cfg = BenchmarkConfig.from_yaml(example_path)
    assert cfg.output.hf_dataset_repo is None
    assert cfg.output.should_publish_to_hub is False
    assert cfg.draft_tokens is None
