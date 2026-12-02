from __future__ import annotations

import base64
import io
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

from importlib.metadata import PackageNotFoundError, version as pkg_version

from rich.console import Console
from rich.panel import Panel

from speculation_benchmark.config import BenchmarkConfig

DEFAULT_HF_JOBS_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"
DEFAULT_HF_JOBS_FLAVOR = "l40sx1"
DEFAULT_HF_JOBS_TIMEOUT = "2h"
DEFAULT_REMOTE_LLAMA_CMD = "/app/llama-server"
DEFAULT_PYPI_PACKAGE = "specbench-cli"

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_INLINE_BUNDLE_B64_BYTES = 120_000  # stay safely under Linux MAX_ARG_STRLEN (131,072 bytes / 128 KiB)


@dataclass
class HFJobOptions:
    """Configuration for launching a `specbench` run on Hugging Face Jobs."""

    flavor: str = DEFAULT_HF_JOBS_FLAVOR
    timeout: str = DEFAULT_HF_JOBS_TIMEOUT
    image: str = DEFAULT_HF_JOBS_IMAGE
    remote_llama_cmd: str = DEFAULT_REMOTE_LLAMA_CMD
    package_source: str | None = None
    detach: bool = False
    namespace: str | None = None
    volumes: list[str] = field(default_factory=list)
    env: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    plot_dir: str | None = None
    allow_dry_run: bool = False


def _extract_mount_paths(volumes: list[str]) -> list[str]:
    paths: list[str] = []
    for spec in volumes:
        # Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro]
        parts = spec.split(":")
        # "hf" + "//..." + "/mount" (+ optional "ro")
        if len(parts) >= 3:
            mount = parts[2].strip()
            if mount:
                paths.append(mount.rstrip("/"))
    return paths


def _is_remote_or_mounted_suite(source: str, mount_paths: list[str]) -> bool:
    s = source.strip()
    if s.startswith(("preset:", "hf:")):
        return True
    for mp in mount_paths:
        if s == mp or s.startswith(mp + "/"):
            return True
    return False


def validate_hf_job_config(cfg: BenchmarkConfig, job: HFJobOptions) -> None:
    """Fail fast locally before launching a paid cloud GPU job."""
    mount_paths = _extract_mount_paths(job.volumes)

    if not cfg.output.should_publish_to_hub and not job.allow_dry_run and not mount_paths:
        if cfg.output.dry_run:
            raise ValueError(
                "HF Jobs containers are ephemeral: --dry-run would discard all results on exit. "
                "Drop --dry-run and pass --hf-dataset <user/repo>, mount a bucket via --volume hf://buckets/<user>/<bucket>:/out, "
                "or pass --allow-dry-run to override."
            )
        raise ValueError(
            "HF Jobs containers are ephemeral and Hub publishing is opt-in: "
            "pass --hf-dataset <user/repo> to publish results to Hugging Face Hub, "
            "mount a bucket via --volume hf://buckets/<user>/<bucket>:/out, "
            "or pass --allow-dry-run to override."
        )

    for s in cfg.suites:
        if not _is_remote_or_mounted_suite(s.source, mount_paths):
            raise ValueError(
                f"Suite {s.capability!r} points to local path {s.source!r}, which will not exist inside the HF Job container. "
                "Use a built-in preset (e.g. coding, multimodal, knowledge_work), an 'hf:<dataset>' source, "
                "or mount the file via --volume hf://buckets/<user>/<bucket>:/data."
            )

    if job.plot_dir and mount_paths:
        norm_plot = job.plot_dir.rstrip("/")
        if not any(norm_plot == mp or norm_plot.startswith(mp + "/") for mp in mount_paths):
            raise ValueError(
                f"--plot-dir {job.plot_dir!r} is outside mounted volumes {mount_paths}; "
                "charts written outside a mounted bucket volume will not persist after the Job ends."
            )


def build_remote_specbench_args(
    cfg: BenchmarkConfig,
    *,
    remote_llama_cmd: str = DEFAULT_REMOTE_LLAMA_CMD,
) -> list[str]:
    """Serialize a validated BenchmarkConfig into `specbench run` CLI arguments for the Job container."""
    args: list[str] = [
        "run",
        "--model-repo",
        cfg.model.model_repo,
        "--llama-cmd",
        remote_llama_cmd,
    ]
    if cfg.model.speculator_repo:
        args.extend(["--speculator-repo", cfg.model.speculator_repo])
    if cfg.model.speculator_file:
        args.extend(["--speculator-file", cfg.model.speculator_file])
    if cfg.model.spec_type:
        args.extend(["--spec-type", cfg.model.spec_type])
    if cfg.model.model_quant:
        args.extend(["--model-quant", cfg.model.model_quant])
    if cfg.model.speculator_quant:
        args.extend(["--speculator-quant", cfg.model.speculator_quant])
    if cfg.model.no_mmproj:
        args.append("--no-mmproj")

    if cfg.draft_tokens is not None:
        args.extend(["--draft-tokens", ",".join(str(x) for x in cfg.draft_tokens)])

    for s in cfg.suites:
        args.extend(["--suite", f"{s.capability}={s.source}"])

    limits = {s.limit for s in cfg.suites if s.limit is not None}
    if len(limits) == 1:
        args.extend(["--limit", str(next(iter(limits)))])
    elif cfg.suites and cfg.suites[0].limit is not None:
        args.extend(["--limit", str(cfg.suites[0].limit)])

    args.extend(["--max-tokens", str(cfg.generation.max_tokens)])
    args.extend(["--temperature", str(cfg.generation.temperature)])

    if cfg.server.ctx_size is not None:
        args.extend(["--ctx-size", str(cfg.server.ctx_size)])
    if cfg.server.port:
        args.extend(["--port", str(cfg.server.port)])
    for raw_arg in cfg.server.extra_args:
        args.extend(["--llama-arg", raw_arg])

    if cfg.output.hf_dataset_repo:
        args.extend(["--hf-dataset", cfg.output.hf_dataset_repo])
    if cfg.output.output_dir and str(cfg.output.output_dir) != "results":
        args.extend(["--output-dir", str(cfg.output.output_dir)])
    if cfg.output.private:
        args.append("--private")
    if not cfg.output.append:
        args.append("--overwrite")
    if cfg.output.dry_run:
        args.append("--dry-run")
    if cfg.run_id:
        args.extend(["--run-id", cfg.run_id])

    return args


def bundle_local_package(repo_root: Path | None = None) -> str:
    """Pack `pyproject.toml`, `README.md`, `src/speculation_benchmark`, and `suites` into a base64 tar.gz."""
    root = repo_root or REPO_ROOT
    required = [root / "pyproject.toml", root / "README.md", root / "src" / "speculation_benchmark"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Cannot bundle local package (missing: {', '.join(missing)}). "
            "Pass --package-source <git-url-or-pypi-pkg> instead."
        )

    def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if "__pycache__" in parts or info.name.endswith((".pyc", ".pyo")):
            return None
        info.uid = 0
        info.gid = 0
        info.uname = ""
        info.gname = ""
        info.mtime = 0
        return info

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        tf.add(root / "pyproject.toml", arcname="pyproject.toml", filter=_tar_filter)
        tf.add(root / "README.md", arcname="README.md", filter=_tar_filter)
        tf.add(root / "src" / "speculation_benchmark", arcname="src/speculation_benchmark", filter=_tar_filter)
        suites_dir = root / "suites"
        if suites_dir.is_dir():
            tf.add(suites_dir, arcname="suites", filter=_tar_filter)

    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    if len(encoded) > MAX_INLINE_BUNDLE_B64_BYTES:
        raise ValueError(
            f"Local package bundle is {len(encoded)} bytes (> {MAX_INLINE_BUNDLE_B64_BYTES} bytes limit for inline env). "
            "Push the repo and pass --package-source git+https://github.com/merveenoyan/specbench.git."
        )
    return encoded


def _sanitize_label_value(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw.split("/")[-1]).strip("-._")
    return (cleaned or "model")[:63]


def resolve_hf_cli_binary() -> str:
    """Locate the `hf` CLI binary, preferring the current Python environment's bin dir."""
    venv_hf = Path(sys.executable).resolve().parent / "hf"
    if venv_hf.is_file():
        return str(venv_hf)
    found = shutil.which("hf")
    if found:
        return found
    raise FileNotFoundError(
        "Hugging Face CLI (`hf`) not found on PATH. Install it via `uv sync` or `curl -LsSf https://hf.co/cli/install.sh | bash -s`."
    )


def _has_local_source_tree(repo_root: Path | None = None) -> bool:
    root = repo_root or REPO_ROOT
    return all(
        (root / rel).exists()
        for rel in ("pyproject.toml", "README.md", Path("src") / "speculation_benchmark")
    )


def resolve_hf_job_package_source(
    package_source: str | None,
    *,
    repo_root: Path | None = None,
) -> str | None:
    """Resolve the package source for HF Jobs: explicit override, local bundle (`None`), or installed PyPI version."""
    if package_source:
        return package_source
    if _has_local_source_tree(repo_root=repo_root):
        return None
    try:
        installed = pkg_version(DEFAULT_PYPI_PACKAGE)
        return f"{DEFAULT_PYPI_PACKAGE}=={installed}"
    except PackageNotFoundError:
        return DEFAULT_PYPI_PACKAGE


def build_hf_jobs_command(
    cfg: BenchmarkConfig,
    job: HFJobOptions,
    *,
    hf_bin: str = "hf",
    repo_root: Path | None = None,
) -> list[str]:
    """Build the complete `hf jobs run ...` command to execute `specbench` on a cloud GPU."""
    validate_hf_job_config(cfg, job)

    resolved_pkg_source = resolve_hf_job_package_source(job.package_source, repo_root=repo_root)
    remote_args = build_remote_specbench_args(cfg, remote_llama_cmd=job.remote_llama_cmd)
    remote_args_str = shlex.join(remote_args)

    plot_snippet = ""
    if job.plot_dir:
        plot_src = cfg.output.hf_dataset_repo if cfg.output.should_publish_to_hub else str(cfg.output.output_dir)
        plot_cmd_parts = ["plot", plot_src, "--output-dir", job.plot_dir]
        if cfg.run_id:
            plot_cmd_parts.extend(["--run-ids", cfg.run_id])
        plot_args_str = shlex.join(plot_cmd_parts)
        if resolved_pkg_source:
            plot_snippet = f"\nuvx --python 3.12 --from {shlex.quote(resolved_pkg_source)} specbench {plot_args_str}"
        else:
            plot_snippet = f"\nuv run --python 3.12 specbench {plot_args_str}"

    cmd: list[str] = [
        hf_bin,
        "jobs",
        "run",
        "--flavor",
        job.flavor,
        "--timeout",
        job.timeout,
        "--secrets",
        "HF_TOKEN",
        "--env",
        "PYTHONUNBUFFERED=1",
        "--label",
        "app=specbench",
        "--label",
        f"model={_sanitize_label_value(cfg.model.model_repo)}",
    ]

    if job.namespace:
        cmd.extend(["--namespace", job.namespace])
    if job.detach:
        cmd.append("--detach")
    for vol in job.volumes:
        cmd.extend(["--volume", vol])
    for extra_env in job.env:
        cmd.extend(["--env", extra_env])
    for extra_label in job.labels:
        cmd.extend(["--label", extra_label])

    uv_bootstrap = (
        "set -euo pipefail\n"
        'export LD_LIBRARY_PATH="/app:${LD_LIBRARY_PATH:-}"\n'
        'if ! command -v uv >/dev/null 2>&1; then\n'
        '  curl -LsSf https://astral.sh/uv/install.sh | sh\n'
        '  export PATH="$HOME/.local/bin:$PATH"\n'
        "fi\n"
    )

    if resolved_pkg_source:
        script = (
            uv_bootstrap
            + f"uvx --python 3.12 --from {shlex.quote(resolved_pkg_source)} specbench {remote_args_str}"
            + plot_snippet
        )
    else:
        bundle_b64 = bundle_local_package(repo_root=repo_root)
        cmd.extend(["--env", f"SPECBENCH_BUNDLE_B64={bundle_b64}"])
        script = (
            uv_bootstrap
            + "mkdir -p /tmp/specbench-src\n"
            + 'printf "%s" "$SPECBENCH_BUNDLE_B64" | base64 -d | tar -xz -C /tmp/specbench-src\n'
            + "cd /tmp/specbench-src\n"
            + f"uv run --python 3.12 specbench {remote_args_str}"
            + plot_snippet
        )

    cmd.extend(["--", job.image, "bash", "-lc", script])
    return cmd


def format_hf_jobs_command(cmd: list[str]) -> str:
    """Format an `hf jobs run` command cleanly for terminal display, redacting inline base64 bundles."""
    redacted: list[str] = []
    for tok in cmd:
        if tok.startswith("SPECBENCH_BUNDLE_B64="):
            size_kb = len(tok.split("=", 1)[1]) / 1024.0
            redacted.append(f"SPECBENCH_BUNDLE_B64=<inline-package-bundle:{size_kb:.1f}KB>")
        else:
            redacted.append(tok)
    return shlex.join(redacted)


def submit_hf_job(
    cfg: BenchmarkConfig,
    job: HFJobOptions,
    *,
    print_only: bool = False,
    console: Console | None = None,
    repo_root: Path | None = None,
) -> int:
    """Validate, display summary, and submit (or print) an HF Jobs benchmark run."""
    console = console or Console()
    hf_bin = "hf" if print_only else resolve_hf_cli_binary()
    cmd = build_hf_jobs_command(cfg, job, hf_bin=hf_bin, repo_root=repo_root)

    resolved_pkg_source = resolve_hf_job_package_source(job.package_source, repo_root=repo_root)
    pkg_desc = resolved_pkg_source or "inline local package bundle"
    suites_desc = ", ".join(f"{s.capability} ({s.limit or 'all'})" for s in cfg.suites)
    if cfg.output.should_publish_to_hub:
        hf_dataset_desc = cfg.output.hf_dataset_repo
    elif cfg.output.dry_run and cfg.output.hf_dataset_repo:
        hf_dataset_desc = f"{cfg.output.hf_dataset_repo} (dry-run; skipped)"
    else:
        hf_dataset_desc = "(none / local only)"
    draft_desc = (
        str(cfg.draft_tokens)
        if cfg.draft_tokens is not None
        else "auto (from spec_type & model config)"
    )
    summary_lines = [
        f"[bold]Model:[/bold]      {cfg.model.model_repo}  (spec_type={cfg.model.resolved_spec_type})",
        f"[bold]Flavor:[/bold]     {job.flavor}   [bold]Timeout:[/bold] {job.timeout}   [bold]Detach:[/bold] {job.detach}",
        f"[bold]Image:[/bold]      {job.image}",
        f"[bold]Package:[/bold]    {pkg_desc}",
        f"[bold]Draft N:[/bold]    {draft_desc}",
        f"[bold]Suites:[/bold]     {suites_desc}",
        f"[bold]HF Dataset:[/bold] {hf_dataset_desc}",
    ]
    if job.volumes:
        summary_lines.append(f"[bold]Volumes:[/bold]    {', '.join(job.volumes)}")
    console.print(Panel("\n".join(summary_lines), title="Hugging Face Job Benchmark", border_style="cyan"))

    if print_only:
        console.print("\n[bold cyan]HF Jobs command:[/bold cyan]")
        console.print(format_hf_jobs_command(cmd))
        return 0

    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)
