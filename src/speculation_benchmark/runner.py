from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.table import Table

from speculation_benchmark.backends.base import SpeculationBackend
from speculation_benchmark.backends.llamacpp import (
    LlamaCppServerBackend,
    detect_hardware_tag,
    discover_hf_sidecar_file,
)
from speculation_benchmark.config import BenchmarkConfig, is_quantized_label
from speculation_benchmark.publisher import publish_results
from speculation_benchmark.suites.base import BenchmarkSample
from speculation_benchmark.suites.loaders import load_all_suites


@dataclass
class BenchmarkRunResult:
    """In-memory and on-disk result bundle for a completed sweep."""

    run_id: str
    summary_rows: list[dict[str, Any]]
    sample_rows: list[dict[str, Any]]
    output_dir: Path
    hub_urls: dict[str, str] = field(default_factory=dict)


def _resolve_speculator_fields(
    config: BenchmarkConfig,
    detected_speculator_file: str | None = None,
) -> tuple[str, str, bool | None]:
    """Resolve `(speculator_file, speculator_quant, speculator_is_quantized)` for dataset rows."""
    spec_file = config.model.resolve_speculator_file(detected_speculator_file)
    spec_quant = config.model.resolve_speculator_quant(detected_speculator_file)
    return spec_file, spec_quant or "", is_quantized_label(spec_quant)


def _backfill_speculator_metadata(
    rows: list[dict[str, Any]],
    spec_file: str,
    spec_quant: str,
    spec_is_quantized: bool | None,
) -> None:
    """Update earlier rows (e.g. baseline draft_n_max=0) once runtime logs confirm the draft file."""
    for row in rows:
        row["speculator_file"] = spec_file
        row["speculator_quant"] = spec_quant
        row["speculator_is_quantized"] = spec_is_quantized


def aggregate_summary_row(
    *,
    sample_rows: list[dict[str, Any]],
    config: BenchmarkConfig,
    capability: str,
    draft_n_max: int,
    effective_draft_n_max: int | None = None,
    detected_speculator_file: str | None = None,
    timestamp_utc: str,
    hardware: str,
    llama_version: str,
    gpu_memory_peak_mib: float | None = None,
) -> dict[str, Any]:
    """Aggregate per-sample records for one (capability, draft_n_max) slice."""
    ok_rows = [row for row in sample_rows if row["ok"]]
    total_prompt = sum(int(row["prompt_tokens"]) for row in ok_rows)
    total_predicted = sum(int(row["predicted_tokens"]) for row in ok_rows)
    total_draft_n = sum(int(row["draft_n"]) for row in ok_rows)
    total_accepted = sum(int(row["draft_n_accepted"]) for row in ok_rows)

    pooled_accept = (total_accepted / total_draft_n) if total_draft_n > 0 else None
    sample_rates = [
        float(row["acceptance_rate"])
        for row in ok_rows
        if row["acceptance_rate"] is not None
    ]
    prompt_speeds = [
        float(row["prompt_per_second"])
        for row in ok_rows
        if row["prompt_per_second"] is not None
    ]
    pred_speeds = [
        float(row["predicted_per_second"])
        for row in ok_rows
        if row["predicted_per_second"] is not None
    ]
    latencies = [float(row["latency_s"]) for row in ok_rows]

    source_datasets = sorted({str(row["source_dataset"]) for row in sample_rows})
    spec_type = "none" if draft_n_max == 0 else config.model.resolved_spec_type
    spec_file, spec_quant, spec_is_quantized = _resolve_speculator_fields(
        config,
        detected_speculator_file,
    )

    return {
        "run_id": config.run_id,
        "timestamp_utc": timestamp_utc,
        "backend": config.backend_name,
        "llama_version": llama_version,
        "hardware": hardware,
        "model_repo": config.model.model_repo,
        "model_file": config.model.model_file or "",
        "model_quant": config.model.resolved_model_quant or "",
        "is_quantized": config.model.is_quantized,
        "speculator_repo": config.model.effective_speculator_repo,
        "speculator_file": spec_file,
        "speculator_quant": spec_quant,
        "speculator_is_quantized": spec_is_quantized,
        "speculator_mode": config.model.speculator_mode,
        "spec_type": spec_type,
        "draft_n_max": int(draft_n_max),
        "effective_draft_n_max": int(
            effective_draft_n_max if effective_draft_n_max is not None else draft_n_max
        ),
        "capability": capability,
        "source_datasets": ", ".join(source_datasets),
        "samples_total": len(sample_rows),
        "samples_ok": len(ok_rows),
        "samples_failed": len(sample_rows) - len(ok_rows),
        "total_prompt_tokens": total_prompt,
        "total_predicted_tokens": total_predicted,
        "total_draft_n": total_draft_n,
        "total_draft_n_accepted": total_accepted,
        "acceptance_rate": pooled_accept,
        "mean_sample_acceptance_rate": statistics.mean(sample_rates) if sample_rates else None,
        "avg_prompt_per_second": statistics.mean(prompt_speeds) if prompt_speeds else None,
        "avg_predicted_per_second": statistics.mean(pred_speeds) if pred_speeds else None,
        "avg_latency_s": statistics.mean(latencies) if latencies else None,
        "speedup_vs_baseline": None,
        "gpu_memory_peak_mib": gpu_memory_peak_mib,
        "speculator_extra_gpu_memory_mib": None,
        "max_tokens": config.generation.max_tokens,
        "temperature": config.generation.temperature,
    }


def attach_baseline_metrics(summary_rows: list[dict[str, Any]]) -> None:
    """Populate `speedup_vs_baseline` and `speculator_extra_gpu_memory_mib` vs draft_n_max == 0."""
    baseline_tps_by_cap: dict[str, float] = {}
    baseline_gpu_mib: float | None = None
    for row in summary_rows:
        if row["draft_n_max"] == 0:
            if row.get("avg_predicted_per_second"):
                baseline_tps_by_cap[str(row["capability"])] = float(row["avg_predicted_per_second"])
            if row.get("gpu_memory_peak_mib") is not None:
                mem = float(row["gpu_memory_peak_mib"])
                baseline_gpu_mib = mem if baseline_gpu_mib is None else max(baseline_gpu_mib, mem)

    for row in summary_rows:
        cap = str(row["capability"])
        base_tps = baseline_tps_by_cap.get(cap)
        tps = row.get("avg_predicted_per_second")
        if base_tps and base_tps > 0 and isinstance(tps, (int, float)):
            row["speedup_vs_baseline"] = float(tps) / base_tps

        mem = row.get("gpu_memory_peak_mib")
        if baseline_gpu_mib is not None and isinstance(mem, (int, float)):
            row["speculator_extra_gpu_memory_mib"] = float(mem) - baseline_gpu_mib


# Backwards-compatible alias
attach_baseline_speedups = attach_baseline_metrics


def _write_checkpoint(
    run_dir: Path,
    summary_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    config: BenchmarkConfig,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(config.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary_rows, indent=2),
        encoding="utf-8",
    )
    (run_dir / "samples.json").write_text(
        json.dumps(sample_rows, indent=2),
        encoding="utf-8",
    )


def render_summary_table(summary_rows: list[dict[str, Any]], console: Console) -> None:
    table = Table(title="Speculative Decoding Acceptance Benchmark Summary")
    table.add_column("Capability", style="cyan")
    table.add_column("Draft N", justify="right")
    table.add_column("Spec Type")
    table.add_column("OK/Total", justify="right")
    table.add_column("Accept Rate", justify="right", style="green")
    table.add_column("Accepted / Drafted", justify="right")
    table.add_column("Pred tok/s", justify="right")
    table.add_column("Speedup", justify="right")
    table.add_column("Peak GPU (MiB)", justify="right")
    table.add_column("Extra GPU (MiB)", justify="right")

    for row in summary_rows:
        acc = f"{row['acceptance_rate']:.4f}" if row["acceptance_rate"] is not None else "n/a"
        tps = f"{row['avg_predicted_per_second']:.2f}" if row["avg_predicted_per_second"] is not None else "n/a"
        spd = f"{row['speedup_vs_baseline']:.2f}x" if row["speedup_vs_baseline"] is not None else "n/a"
        peak_gpu = f"{row['gpu_memory_peak_mib']:.0f}" if row.get("gpu_memory_peak_mib") is not None else "n/a"
        extra_gpu = (
            f"{row['speculator_extra_gpu_memory_mib']:+.0f}"
            if row.get("speculator_extra_gpu_memory_mib") is not None
            else "n/a"
        )
        draft_label = str(row["draft_n_max"])
        eff_n = row.get("effective_draft_n_max")
        if eff_n is not None and eff_n != row["draft_n_max"]:
            draft_label = f"{row['draft_n_max']} (eff {eff_n})"
        table.add_row(
            str(row["capability"]),
            draft_label,
            str(row["spec_type"]),
            f"{row['samples_ok']}/{row['samples_total']}",
            acc,
            f"{row['total_draft_n_accepted']}/{row['total_draft_n']}",
            tps,
            spd,
            peak_gpu,
            extra_gpu,
        )
    console.print(table)


def run_benchmark(
    config: BenchmarkConfig,
    *,
    backend: SpeculationBackend | None = None,
    suites_override: dict[str, list[BenchmarkSample]] | None = None,
    console: Console | None = None,
    on_step_complete: Callable[[int, list[dict[str, Any]]], None] | None = None,
) -> BenchmarkRunResult:
    """Execute the full draft-token sweep across capabilities and export/push results."""
    console = console or Console()
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    hardware = config.hardware_tag or detect_hardware_tag()
    run_dir = Path(config.output.output_dir) / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    suites_by_cap = suites_override if suites_override is not None else load_all_suites(config.suites)
    any_images = any(
        sample.has_images
        for samples in suites_by_cap.values()
        for sample in samples
    )
    if any_images and config.model.no_mmproj:
        console.print(
            "[yellow]Warning:[/yellow] multimodal samples with images are configured, "
            "but `model.no_mmproj=True` is set. Multimodal requests may fail."
        )

    owns_backend = backend is None
    if backend is None:
        backend = LlamaCppServerBackend(
            model=config.model,
            server=config.server,
            log_dir=run_dir / "logs",
        )

    detected_speculator_file: str | None = None
    if owns_backend:
        detected_speculator_file = discover_hf_sidecar_file(
            config.model,
            hf_token=config.server.hf_token,
        )
        if detected_speculator_file:
            _, pre_quant, _ = _resolve_speculator_fields(config, detected_speculator_file)
            console.print(
                f"[dim]Auto-discovered speculator sidecar:[/dim] {detected_speculator_file}"
                + (f" (quant={pre_quant})" if pre_quant else "")
            )

    meta = backend.runtime_metadata()
    llama_version = str(meta.get("llama_version") or "")

    all_sample_rows: list[dict[str, Any]] = []
    all_summary_rows: list[dict[str, Any]] = []

    try:
        for draft_n_max in config.draft_tokens:
            spec_type = "none" if draft_n_max == 0 else config.model.resolved_spec_type
            console.print(
                f"\n[bold]Starting sweep step:[/bold] draft_n_max={draft_n_max} "
                f"(spec_type={spec_type}, model={config.model.model_repo}, "
                f"speculator={config.model.effective_speculator_repo})"
            )
            backend.start(draft_n_max=draft_n_max)
            if draft_n_max > 0:
                get_detected = getattr(backend, "detected_speculator_file", None)
                runtime_spec_file = get_detected() if callable(get_detected) else None
                if runtime_spec_file and runtime_spec_file != detected_speculator_file:
                    detected_speculator_file = runtime_spec_file
                    spec_file, spec_quant, spec_is_quantized = _resolve_speculator_fields(
                        config,
                        detected_speculator_file,
                    )
                    _backfill_speculator_metadata(
                        all_summary_rows,
                        spec_file,
                        spec_quant,
                        spec_is_quantized,
                    )
                    _backfill_speculator_metadata(
                        all_sample_rows,
                        spec_file,
                        spec_quant,
                        spec_is_quantized,
                    )
                    console.print(
                        f"  [dim]Detected loaded speculator:[/dim] {spec_file}"
                        + (f" (quant={spec_quant})" if spec_quant else "")
                    )

            spec_file, spec_quant, spec_is_quantized = _resolve_speculator_fields(
                config,
                detected_speculator_file,
            )
            effective_draft_n = backend.effective_draft_n_max()
            if effective_draft_n is None:
                effective_draft_n = draft_n_max
            if effective_draft_n != draft_n_max:
                console.print(
                    f"  [yellow]Warning:[/yellow] requested draft_n_max={draft_n_max} was clamped "
                    f"by llama.cpp to effective_draft_n_max={effective_draft_n}."
                )
            step_summary_rows: list[dict[str, Any]] = []

            try:
                for capability, samples in suites_by_cap.items():
                    console.print(f"  Running capability=[cyan]{capability}[/cyan] ({len(samples)} samples)...")
                    cap_sample_rows: list[dict[str, Any]] = []

                    for sample in samples:
                        try:
                            resp = backend.complete(sample.messages, config.generation)
                            timings = resp.timings
                            row = {
                                "run_id": config.run_id,
                                "timestamp_utc": timestamp_utc,
                                "backend": config.backend_name,
                                "llama_version": llama_version,
                                "hardware": hardware,
                                "model_repo": config.model.model_repo,
                                "model_file": config.model.model_file or "",
                                "model_quant": config.model.resolved_model_quant or "",
                                "is_quantized": config.model.is_quantized,
                                "speculator_repo": config.model.effective_speculator_repo,
                                "speculator_file": spec_file,
                                "speculator_quant": spec_quant,
                                "speculator_is_quantized": spec_is_quantized,
                                "speculator_mode": config.model.speculator_mode,
                                "spec_type": spec_type,
                                "draft_n_max": int(draft_n_max),
                                "effective_draft_n_max": int(effective_draft_n),
                                "capability": capability,
                                "source_dataset": sample.source_dataset,
                                "sample_id": sample.sample_id,
                                "has_images": bool(sample.has_images),
                                "ok": True,
                                "error": "",
                                "finish_reason": resp.finish_reason or "",
                                "prompt_tokens": int(timings.prompt_n),
                                "predicted_tokens": int(timings.predicted_n),
                                "draft_n": int(timings.draft_n),
                                "draft_n_accepted": int(timings.draft_n_accepted),
                                "acceptance_rate": timings.acceptance_rate,
                                "prompt_ms": timings.prompt_ms,
                                "predicted_ms": timings.predicted_ms,
                                "prompt_per_second": timings.prompt_per_second,
                                "predicted_per_second": timings.predicted_per_second,
                                "latency_s": float(resp.latency_s),
                                "max_tokens": config.generation.max_tokens,
                                "temperature": config.generation.temperature,
                            }
                        except Exception as exc:
                            row = {
                                "run_id": config.run_id,
                                "timestamp_utc": timestamp_utc,
                                "backend": config.backend_name,
                                "llama_version": llama_version,
                                "hardware": hardware,
                                "model_repo": config.model.model_repo,
                                "model_file": config.model.model_file or "",
                                "model_quant": config.model.resolved_model_quant or "",
                                "is_quantized": config.model.is_quantized,
                                "speculator_repo": config.model.effective_speculator_repo,
                                "speculator_file": spec_file,
                                "speculator_quant": spec_quant,
                                "speculator_is_quantized": spec_is_quantized,
                                "speculator_mode": config.model.speculator_mode,
                                "spec_type": spec_type,
                                "draft_n_max": int(draft_n_max),
                                "effective_draft_n_max": int(effective_draft_n),
                                "capability": capability,
                                "source_dataset": sample.source_dataset,
                                "sample_id": sample.sample_id,
                                "has_images": bool(sample.has_images),
                                "ok": False,
                                "error": str(exc),
                                "finish_reason": "",
                                "prompt_tokens": 0,
                                "predicted_tokens": 0,
                                "draft_n": 0,
                                "draft_n_accepted": 0,
                                "acceptance_rate": None,
                                "prompt_ms": None,
                                "predicted_ms": None,
                                "prompt_per_second": None,
                                "predicted_per_second": None,
                                "latency_s": 0.0,
                                "max_tokens": config.generation.max_tokens,
                                "temperature": config.generation.temperature,
                            }
                        cap_sample_rows.append(row)

                    all_sample_rows.extend(cap_sample_rows)
                    summary_row = aggregate_summary_row(
                        sample_rows=cap_sample_rows,
                        config=config,
                        capability=capability,
                        draft_n_max=draft_n_max,
                        effective_draft_n_max=effective_draft_n,
                        detected_speculator_file=detected_speculator_file,
                        timestamp_utc=timestamp_utc,
                        hardware=hardware,
                        llama_version=llama_version,
                    )
                    if draft_n_max > 0 and summary_row["samples_ok"] > 0 and summary_row["total_draft_n"] == 0:
                        console.print(
                            f"  [yellow]Warning:[/yellow] draft_n == 0 for capability={capability} "
                            f"at draft_n_max={draft_n_max}. Check that --spec-type ({spec_type}) "
                            f"matches your speculator architecture."
                        )
                    step_summary_rows.append(summary_row)
                    all_summary_rows.append(summary_row)
            finally:
                backend.stop()

            step_peak_gpu = backend.gpu_memory_peak_mib()
            for srow in step_summary_rows:
                srow["gpu_memory_peak_mib"] = step_peak_gpu

            attach_baseline_metrics(all_summary_rows)
            _write_checkpoint(run_dir, all_summary_rows, all_sample_rows, config)
            if on_step_complete is not None:
                on_step_complete(draft_n_max, step_summary_rows)
    finally:
        if owns_backend:
            backend.stop()

    render_summary_table(all_summary_rows, console)

    hub_urls = publish_results(
        summary_rows=all_summary_rows,
        sample_rows=all_sample_rows,
        output=config.output,
        run_dir=run_dir,
        console=console,
    )

    return BenchmarkRunResult(
        run_id=config.run_id,
        summary_rows=all_summary_rows,
        sample_rows=all_sample_rows,
        output_dir=run_dir,
        hub_urls=hub_urls,
    )
