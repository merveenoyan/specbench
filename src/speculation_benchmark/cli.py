from __future__ import annotations

import shlex
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from speculation_benchmark import PACKAGE_NAME, __version__
from speculation_benchmark.config import (
    BenchmarkConfig,
    GenerationConfig,
    ModelSpec,
    OutputConfig,
    ServerConfig,
    SuiteSpec,
    recommended_draft_tokens,
    resolve_draft_tokens,
)
from speculation_benchmark.hf_jobs import (
    DEFAULT_HF_JOBS_FLAVOR,
    DEFAULT_HF_JOBS_IMAGE,
    DEFAULT_HF_JOBS_TIMEOUT,
    DEFAULT_REMOTE_LLAMA_CMD,
    HFJobOptions,
    submit_hf_job,
)
from speculation_benchmark.runner import run_benchmark
from speculation_benchmark.suites.loaders import SUITE_PRESETS, load_suite
from speculation_benchmark.visualize import generate_visualizations, load_summary_rows

app = typer.Typer(
    name="specbench",
    help="Benchmark llama.cpp speculative decoding token acceptance rates across draft lengths and capabilities.",
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"{PACKAGE_NAME} {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        Optional[bool],
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show package version and exit.",
        ),
    ] = None,
) -> None:
    """Speculative decoding benchmark CLI for llama.cpp."""


def _parse_draft_tokens(raw: str) -> list[int]:
    try:
        values = resolve_draft_tokens(raw)
    except ValueError as exc:
        raise typer.BadParameter(
            "Expected comma-separated non-negative integers, e.g. '0,3,7,15' "
            "(or omit --draft-tokens for automatic spec-type selection)."
        ) from exc
    if not values:
        raise typer.BadParameter("Expected at least one draft token count.")
    return values


def parse_suite_specs(raw_items: list[str], limit: int = 20) -> list[SuiteSpec]:
    """Parse `--suite` entries like `coding`, `coding,multimodal`, or `coding=path/to/file.jsonl`."""
    specs: list[SuiteSpec] = []
    for item in raw_items:
        for token in item.split(","):
            token = token.strip()
            if not token:
                continue
            if "=" in token:
                capability, source = token.split("=", 1)
                capability = capability.strip()
                source = source.strip()
            else:
                capability = token
                source = f"preset:{capability.replace('_', '-')}"
            if not capability or not source:
                raise typer.BadParameter(
                    f"Invalid --suite entry {token!r}. Use '<capability>' or '<capability>=<source>'."
                )
            specs.append(SuiteSpec(capability=capability, source=source, limit=limit))
    if not specs:
        raise typer.BadParameter("At least one suite must be specified.")
    return specs


def _build_benchmark_config(
    *,
    config_file: Optional[Path],
    model_repo: Optional[str],
    speculator_repo: Optional[str],
    speculator_file: Optional[str],
    spec_type: Optional[str],
    model_quant: Optional[str],
    speculator_quant: Optional[str],
    no_mmproj: bool,
    draft_tokens: Optional[str],
    suite: Optional[list[str]],
    limit: Optional[int],
    max_tokens: Optional[int],
    temperature: Optional[float],
    hf_dataset: Optional[str],
    output_dir: Optional[Path],
    private: bool,
    overwrite: bool,
    dry_run: bool,
    llama_cmd: Optional[str],
    port: Optional[int],
    ctx_size: Optional[int],
    llama_arg: Optional[list[str]],
    run_id: Optional[str],
) -> BenchmarkConfig:
    if config_file is not None:
        cfg = BenchmarkConfig.from_yaml(config_file)
    else:
        if not model_repo:
            raise typer.BadParameter("Provide either --config or --model-repo.")
        suites = parse_suite_specs(suite or ["coding", "multimodal"], limit=limit or 20)
        cfg = BenchmarkConfig(
            model=ModelSpec(
                model_repo=model_repo,
                speculator_repo=speculator_repo,
                speculator_file=speculator_file,
                spec_type=spec_type,
                model_quant=model_quant,
                speculator_quant=speculator_quant,
                no_mmproj=no_mmproj,
            ),
            draft_tokens=_parse_draft_tokens(draft_tokens) if draft_tokens else None,
            suites=suites,
            server=ServerConfig(),
            generation=GenerationConfig(),
            output=OutputConfig(),
        )

    if model_repo is not None:
        cfg.model.model_repo = model_repo
    if speculator_repo is not None:
        cfg.model.speculator_repo = speculator_repo
    if speculator_file is not None:
        cfg.model.speculator_file = speculator_file
    if spec_type is not None:
        cfg.model.spec_type = spec_type
    if model_quant is not None:
        cfg.model.model_quant = model_quant
    if speculator_quant is not None:
        cfg.model.speculator_quant = speculator_quant
    if no_mmproj:
        cfg.model.no_mmproj = True
    if draft_tokens is not None:
        cfg.draft_tokens = _parse_draft_tokens(draft_tokens)
    if suite is not None and config_file is not None:
        cfg.suites = parse_suite_specs(suite, limit=limit or 20)
    if limit is not None:
        for s in cfg.suites:
            s.limit = limit
    if max_tokens is not None:
        cfg.generation.max_tokens = max_tokens
    if temperature is not None:
        cfg.generation.temperature = temperature
    if hf_dataset is not None:
        cfg.output.hf_dataset_repo = hf_dataset.strip() or None
    if output_dir is not None:
        cfg.output.output_dir = output_dir
    if private:
        cfg.output.private = True
    if overwrite:
        cfg.output.append = False
    if dry_run:
        cfg.output.dry_run = True
    if llama_cmd is not None:
        cfg.server.llama_cmd = shlex.split(llama_cmd)
    if port is not None:
        cfg.server.port = port
    if ctx_size is not None:
        cfg.server.ctx_size = ctx_size
    if llama_arg:
        cfg.server.extra_args.extend(llama_arg)
    if run_id is not None:
        cfg.run_id = run_id

    return cfg


@app.command("run")
def run_cmd(
    config_file: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to a YAML BenchmarkConfig file (CLI flags override file values)."),
    ] = None,
    model_repo: Annotated[
        Optional[str],
        typer.Option("--model-repo", "-m", help="Target model HF repo[:quant], e.g. meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M."),
    ] = None,
    speculator_repo: Annotated[
        Optional[str],
        typer.Option("--speculator-repo", "-s", help="Optional separate HF repo[:quant] for the speculator. Omit if in the main model repo."),
    ] = None,
    speculator_file: Annotated[
        Optional[str],
        typer.Option("--speculator-file", help="Optional draft GGUF filename (defaults to main model repo if --speculator-repo is omitted)."),
    ] = None,
    spec_type: Annotated[
        Optional[str],
        typer.Option("--spec-type", help="llama.cpp --spec-type (draft-mtp, draft-simple, draft-eagle3, draft-dflash, ngram-mod, ...)."),
    ] = None,
    model_quant: Annotated[
        Optional[str],
        typer.Option("--model-quant", help="Optional target quant label override (auto-inferred from ':quant')."),
    ] = None,
    speculator_quant: Annotated[
        Optional[str],
        typer.Option(
            "--speculator-quant",
            help="Optional speculator quant label override (auto-detected from the speculator loaded for --spec-type by default).",
        ),
    ] = None,
    no_mmproj: Annotated[
        bool,
        typer.Option("--no-mmproj", help="Pass --no-mmproj to llama serve (skip vision encoder for text-only runs)."),
    ] = False,
    draft_tokens: Annotated[
        Optional[str],
        typer.Option(
            "--draft-tokens",
            help=(
                "Comma-separated non-negative ints (e.g. '0,3,7,15'). "
                "Omit to auto-select a 4-value sweep from --spec-type and model config."
            ),
        ),
    ] = None,
    suite: Annotated[
        Optional[list[str]],
        typer.Option(
            "--suite",
            help="Suite(s) to run: '<capability>' or '<capability>=<source>' (repeatable or comma-separated; default: coding,multimodal).",
        ),
    ] = None,
    limit: Annotated[
        Optional[int],
        typer.Option("--limit", help="Max samples per suite (default: 20)."),
    ] = None,
    max_tokens: Annotated[
        Optional[int],
        typer.Option("--max-tokens", help="Max generated tokens per prompt (default: 2048)."),
    ] = None,
    temperature: Annotated[
        Optional[float],
        typer.Option("--temperature", help="Sampling temperature (default: 0.0)."),
    ] = None,
    hf_dataset: Annotated[
        Optional[str],
        typer.Option(
            "--hf-dataset",
            help="Optional target HF dataset repo ID to publish results to (opt-in; omitted = save locally only).",
        ),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", help="Local directory for checkpoints, logs, and Parquet outputs."),
    ] = None,
    private: Annotated[
        bool,
        typer.Option("--private", help="Create/push the HF dataset repo as private."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Replace existing rows on HF Hub instead of appending."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Save Parquet/JSON locally without pushing to Hugging Face Hub (overrides --hf-dataset / config)."),
    ] = False,
    llama_cmd: Annotated[
        Optional[str],
        typer.Option("--llama-cmd", help="Server launch command (default: 'llama serve')."),
    ] = None,
    port: Annotated[
        Optional[int],
        typer.Option("--port", help="Local port for llama serve (0 = auto-select free port)."),
    ] = None,
    ctx_size: Annotated[
        Optional[int],
        typer.Option("--ctx-size", help="Context size passed to --ctx-size (default: 8192)."),
    ] = None,
    llama_arg: Annotated[
        Optional[list[str]],
        typer.Option("--llama-arg", help="Extra raw argument passed to llama serve (repeatable)."),
    ] = None,
    run_id: Annotated[
        Optional[str],
        typer.Option("--run-id", help="Optional custom run_id recorded in the dataset."),
    ] = None,
) -> None:
    """Run a speculative decoding acceptance-rate sweep on local llama.cpp."""
    cfg = _build_benchmark_config(
        config_file=config_file,
        model_repo=model_repo,
        speculator_repo=speculator_repo,
        speculator_file=speculator_file,
        spec_type=spec_type,
        model_quant=model_quant,
        speculator_quant=speculator_quant,
        no_mmproj=no_mmproj,
        draft_tokens=draft_tokens,
        suite=suite,
        limit=limit,
        max_tokens=max_tokens,
        temperature=temperature,
        hf_dataset=hf_dataset,
        output_dir=output_dir,
        private=private,
        overwrite=overwrite,
        dry_run=dry_run,
        llama_cmd=llama_cmd,
        port=port,
        ctx_size=ctx_size,
        llama_arg=llama_arg,
        run_id=run_id,
    )
    run_benchmark(cfg, console=console)


@app.command("hf-job")
def hf_job_cmd(
    flavor: Annotated[
        str,
        typer.Option(
            "--flavor",
            help="HF Jobs hardware flavor (run `hf jobs hardware` to list; e.g. l4x1, a10g-large, l40sx1, a100-large, h200).",
        ),
    ] = DEFAULT_HF_JOBS_FLAVOR,
    timeout: Annotated[
        str,
        typer.Option("--timeout", help="Max Job duration, e.g. '30m', '2h', '4h'."),
    ] = DEFAULT_HF_JOBS_TIMEOUT,
    image: Annotated[
        str,
        typer.Option("--image", help="Docker image with CUDA llama-server (default: ghcr.io/ggml-org/llama.cpp:server-cuda)."),
    ] = DEFAULT_HF_JOBS_IMAGE,
    remote_llama_cmd: Annotated[
        str,
        typer.Option("--remote-llama-cmd", help="llama-server executable path inside the Job image."),
    ] = DEFAULT_REMOTE_LLAMA_CMD,
    package_source: Annotated[
        Optional[str],
        typer.Option(
            "--package-source",
            help="Optional Git URL or PyPI package for `uvx --from` (omit to auto-bundle the local repo).",
        ),
    ] = None,
    detach: Annotated[
        bool,
        typer.Option("--detach", "-d", help="Submit the Job in the background and print its ID/URL immediately."),
    ] = False,
    namespace: Annotated[
        Optional[str],
        typer.Option("--namespace", help="HF user/org namespace to bill and run the Job under."),
    ] = None,
    volume: Annotated[
        Optional[list[str]],
        typer.Option("--volume", "-v", help="Mount HF repo/bucket volume, e.g. 'hf://buckets/user/bench:/artifacts' (repeatable)."),
    ] = None,
    env: Annotated[
        Optional[list[str]],
        typer.Option("--env", "-e", help="Extra KEY=VALUE environment variable for the Job (repeatable)."),
    ] = None,
    label: Annotated[
        Optional[list[str]],
        typer.Option("--label", "-l", help="Extra KEY=VALUE label for `hf jobs ps` filtering (repeatable)."),
    ] = None,
    plot_dir: Annotated[
        Optional[str],
        typer.Option("--plot-dir", help="Optional container path (inside a mounted bucket volume) to also save dark-theme charts."),
    ] = None,
    print_command: Annotated[
        bool,
        typer.Option("--print-command", help="Print the `hf jobs run` command and exit without launching a Job."),
    ] = False,
    allow_dry_run: Annotated[
        bool,
        typer.Option("--allow-dry-run", help="Allow --dry-run inside an ephemeral HF Job container."),
    ] = False,
    config_file: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to a YAML BenchmarkConfig file (CLI flags override file values)."),
    ] = None,
    model_repo: Annotated[
        Optional[str],
        typer.Option("--model-repo", "-m", help="Target model HF repo[:quant], e.g. meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M."),
    ] = None,
    speculator_repo: Annotated[
        Optional[str],
        typer.Option("--speculator-repo", "-s", help="Optional separate HF repo[:quant] for the speculator."),
    ] = None,
    speculator_file: Annotated[
        Optional[str],
        typer.Option("--speculator-file", help="Optional draft GGUF filename."),
    ] = None,
    spec_type: Annotated[
        Optional[str],
        typer.Option("--spec-type", help="llama.cpp --spec-type (draft-dflash, draft-mtp, draft-simple, draft-eagle3, ...)."),
    ] = None,
    model_quant: Annotated[
        Optional[str],
        typer.Option("--model-quant", help="Optional target quant label override."),
    ] = None,
    speculator_quant: Annotated[
        Optional[str],
        typer.Option("--speculator-quant", help="Optional speculator quant label override."),
    ] = None,
    no_mmproj: Annotated[
        bool,
        typer.Option("--no-mmproj", help="Pass --no-mmproj to llama-server."),
    ] = False,
    draft_tokens: Annotated[
        Optional[str],
        typer.Option(
            "--draft-tokens",
            help=(
                "Comma-separated non-negative ints (e.g. '0,3,7,15'). "
                "Omit to auto-select a 4-value sweep from --spec-type and model config."
            ),
        ),
    ] = None,
    suite: Annotated[
        Optional[list[str]],
        typer.Option("--suite", help="Suite(s) to run: '<capability>' or '<capability>=<source>'."),
    ] = None,
    limit: Annotated[
        Optional[int],
        typer.Option("--limit", help="Max samples per suite (default: 20)."),
    ] = None,
    max_tokens: Annotated[
        Optional[int],
        typer.Option("--max-tokens", help="Max generated tokens per prompt (default: 2048)."),
    ] = None,
    temperature: Annotated[
        Optional[float],
        typer.Option("--temperature", help="Sampling temperature (default: 0.0)."),
    ] = None,
    hf_dataset: Annotated[
        Optional[str],
        typer.Option(
            "--hf-dataset",
            help="Target HF dataset repo ID to publish results to (opt-in; required unless saving to a mounted --volume or passing --allow-dry-run).",
        ),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", help="Container directory for artifacts (e.g. a mounted bucket path)."),
    ] = None,
    private: Annotated[
        bool,
        typer.Option("--private", help="Create/push the HF dataset repo as private."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Replace existing rows on HF Hub instead of appending."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Skip HF Hub push even if hf_dataset_repo is set (requires --volume or --allow-dry-run)."),
    ] = False,
    ctx_size: Annotated[
        Optional[int],
        typer.Option("--ctx-size", help="Context size passed to --ctx-size (default: 8192)."),
    ] = None,
    llama_arg: Annotated[
        Optional[list[str]],
        typer.Option("--llama-arg", help="Extra raw argument passed to llama-server (repeatable)."),
    ] = None,
    run_id: Annotated[
        Optional[str],
        typer.Option("--run-id", help="Optional custom run_id recorded in the dataset."),
    ] = None,
) -> None:
    """Launch a speculative decoding benchmark on a Hugging Face Jobs cloud GPU via `hf jobs run`."""
    cfg = _build_benchmark_config(
        config_file=config_file,
        model_repo=model_repo,
        speculator_repo=speculator_repo,
        speculator_file=speculator_file,
        spec_type=spec_type,
        model_quant=model_quant,
        speculator_quant=speculator_quant,
        no_mmproj=no_mmproj,
        draft_tokens=draft_tokens,
        suite=suite,
        limit=limit,
        max_tokens=max_tokens,
        temperature=temperature,
        hf_dataset=hf_dataset,
        output_dir=output_dir,
        private=private,
        overwrite=overwrite,
        dry_run=dry_run,
        llama_cmd=None,
        port=None,
        ctx_size=ctx_size,
        llama_arg=llama_arg,
        run_id=run_id,
    )
    job = HFJobOptions(
        flavor=flavor,
        timeout=timeout,
        image=image,
        remote_llama_cmd=remote_llama_cmd,
        package_source=package_source,
        detach=detach,
        namespace=namespace,
        volumes=list(volume or []),
        env=list(env or []),
        labels=list(label or []),
        plot_dir=plot_dir,
        allow_dry_run=allow_dry_run,
    )
    try:
        rc = submit_hf_job(cfg, job, print_only=print_command, console=console)
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if rc != 0:
        raise typer.Exit(code=rc)


@app.command("list-presets")
def list_presets_cmd() -> None:
    """List built-in prompt suite presets and automatic draft-token sweeps."""
    table = Table(title="Built-in Suite Presets")
    table.add_column("Preset", style="cyan")
    table.add_column("Kind")
    table.add_column("Source")
    table.add_column("Description")
    for preset in SUITE_PRESETS.values():
        table.add_row(f"preset:{preset.name}", preset.kind, preset.target, preset.description)
    console.print(table)

    dt_table = Table(title="Automatic Draft-Token Sweeps (when --draft-tokens is omitted)")
    dt_table.add_column("Spec Type / Config", style="cyan")
    dt_table.add_column("Sweep")
    dt_table.add_column("Notes")
    auto_rows = [
        (
            "draft-dflash / draft-dflash2 (block_size=16)",
            str(recommended_draft_tokens("draft-dflash", block_size=16)),
            "Auto-detected from GGUF dflash.block_size / startup logs; ends at block_size - 1",
        ),
        (
            "draft-dflash / draft-dflash2 (block_size=8)",
            str(recommended_draft_tokens("draft-dflash", block_size=8)),
            "Auto-detected for block_size=8 drafters",
        ),
        (
            "draft-dflash / draft-dflash2 (block_size=32)",
            str(recommended_draft_tokens("draft-dflash", block_size=32)),
            "Auto-detected for block_size=32 drafters",
        ),
        (
            "draft-mtp (standard / in-file)",
            str(recommended_draft_tokens("draft-mtp")),
            "Chained multi-head drafters auto-cap at nextn_predict_layers",
        ),
        (
            "draft-eagle3 / draft-simple / draft-dspark",
            str(recommended_draft_tokens("draft-eagle3")),
            "Stays within llama.cpp MMVQ_MAX_BATCH_SIZE=8 (batch = n_draft + 1)",
        ),
        (
            "ngram-mod / ngram-simple / ngram-map-k*",
            str(recommended_draft_tokens("ngram-mod")),
            "Auto-lowers --spec-ngram-mod-n-min when n_max < 48",
        ),
        (
            "ngram-cache",
            str(recommended_draft_tokens("ngram-cache")),
            "llama.cpp fixes ngram-cache n_draft=8",
        ),
    ]
    for label, vals, note in auto_rows:
        dt_table.add_row(label, vals, note)
    console.print(dt_table)


@app.command("inspect-suite")
def inspect_suite_cmd(
    source: Annotated[str, typer.Argument(help="Suite source: local .jsonl, 'preset:<name>', or 'hf:<repo>[?config=...&split=...]'.")],
    capability: Annotated[str, typer.Option("--capability", help="Capability label.")] = "coding",
    limit: Annotated[int, typer.Option("--limit", help="Number of samples to preview.")] = 5,
    hf_config: Annotated[Optional[str], typer.Option("--hf-config")] = None,
    hf_split: Annotated[Optional[str], typer.Option("--hf-split")] = None,
    prompt_column: Annotated[Optional[str], typer.Option("--prompt-column")] = None,
) -> None:
    """Load and preview a prompt suite without starting llama serve."""
    spec = SuiteSpec(
        capability=capability,
        source=source,
        limit=limit,
        hf_config=hf_config,
        hf_split=hf_split,
        prompt_column=prompt_column,
    )
    samples = load_suite(spec)
    table = Table(title=f"Suite Preview: {source} ({len(samples)} samples)")
    table.add_column("Sample ID", style="cyan")
    table.add_column("Capability")
    table.add_column("Has Images")
    table.add_column("Prompt Preview")
    for s in samples:
        user_msg = next((m for m in s.messages if m["role"] == "user"), {})
        content = user_msg.get("content", "")
        if isinstance(content, list):
            text_parts = [p.get("text", "") for p in content if p.get("type") == "text"]
            preview = " ".join(text_parts)
        else:
            preview = str(content)
        preview = " ".join(preview.split())[:100]
        table.add_row(s.sample_id, s.capability, str(s.has_images), preview)
    console.print(table)


@app.command("plot")
def plot_cmd(
    sources: Annotated[
        Optional[list[str]],
        typer.Argument(
            help=(
                "Local results dir, run dir(s), summary.parquet / summary.json file(s), "
                "or HF dataset repo (default: results)."
            ),
        ),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", "-o", help="Directory to save generated charts (default: <source>/charts or ./charts)."),
    ] = None,
    theme: Annotated[
        str,
        typer.Option("--theme", help="Visual theme: 'dark' (default) or 'light'."),
    ] = "dark",
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Output image format: 'png' or 'svg'."),
    ] = "png",
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Filter rows by model repo/quant/spec_type substring."),
    ] = None,
    capabilities: Annotated[
        Optional[str],
        typer.Option("--capabilities", help="Comma-separated capabilities to include (e.g. 'coding,knowledge_work')."),
    ] = None,
    run_ids: Annotated[
        Optional[str],
        typer.Option("--run-ids", help="Comma-separated run_id values to include."),
    ] = None,
    title: Annotated[
        Optional[str],
        typer.Option("--title", help="Optional custom headline title for the charts."),
    ] = None,
) -> None:
    """Generate polished benchmark charts (dashboard + standalone plots) and save them locally."""
    if theme not in {"light", "dark"}:
        raise typer.BadParameter("--theme must be 'light' or 'dark'.")
    if fmt not in {"png", "svg"}:
        raise typer.BadParameter("--format must be 'png' or 'svg'.")

    resolved_sources = sources if sources else ["results"]
    cap_list = [c.strip() for c in capabilities.split(",") if c.strip()] if capabilities else None
    run_list = [r.strip() for r in run_ids.split(",") if r.strip()] if run_ids else None

    try:
        rows = load_summary_rows(
            resolved_sources,
            model_filter=model,
            capabilities=cap_list,
            run_ids=run_list,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if output_dir is None:
        if len(resolved_sources) == 1:
            src_path = Path(resolved_sources[0]).expanduser()
            if src_path.exists():
                output_dir = (src_path if src_path.is_dir() else src_path.parent) / "charts"
            else:
                output_dir = Path("charts")
        else:
            output_dir = Path("charts")

    saved = generate_visualizations(
        rows,
        output_dir,
        theme_name=theme,  # type: ignore[arg-type]
        fmt=fmt,  # type: ignore[arg-type]
        title=title,
    )

    table = Table(title=f"Saved Benchmark Visualizations ({len(rows)} summary rows)")
    table.add_column("Chart", style="cyan")
    table.add_column("Path")
    for name, path in saved.items():
        table.add_row(name, str(path))
    console.print(table)


if __name__ == "__main__":
    app()
