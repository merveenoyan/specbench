from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset, Features, Value, load_dataset
from rich.console import Console

from speculation_benchmark.config import OutputConfig


SAMPLES_FEATURES = Features(
    {
        "run_id": Value("string"),
        "timestamp_utc": Value("string"),
        "backend": Value("string"),
        "llama_version": Value("string"),
        "hardware": Value("string"),
        "model_repo": Value("string"),
        "model_file": Value("string"),
        "model_quant": Value("string"),
        "is_quantized": Value("bool"),
        "speculator_repo": Value("string"),
        "speculator_file": Value("string"),
        "speculator_quant": Value("string"),
        "speculator_is_quantized": Value("bool"),
        "speculator_mode": Value("string"),
        "spec_type": Value("string"),
        "draft_n_max": Value("int64"),
        "effective_draft_n_max": Value("int64"),
        "silent_fallback": Value("bool"),
        "capability": Value("string"),
        "source_dataset": Value("string"),
        "sample_id": Value("string"),
        "has_images": Value("bool"),
        "ok": Value("bool"),
        "error": Value("string"),
        "finish_reason": Value("string"),
        "output_sha256": Value("string"),
        "output_chars": Value("int64"),
        "output_repetition_ratio": Value("float64"),
        "is_degenerate_output": Value("bool"),
        "matches_baseline_output": Value("bool"),
        "output_common_prefix_ratio": Value("float64"),
        "predicted_tokens_delta_vs_baseline": Value("int64"),
        "finish_reason_matches_baseline": Value("bool"),
        "prompt_tokens": Value("int64"),
        "cached_prompt_tokens": Value("int64"),
        "predicted_tokens": Value("int64"),
        "draft_n": Value("int64"),
        "draft_n_accepted": Value("int64"),
        "acceptance_rate": Value("float64"),
        "prompt_ms": Value("float64"),
        "predicted_ms": Value("float64"),
        "prompt_per_second": Value("float64"),
        "predicted_per_second": Value("float64"),
        "latency_s": Value("float64"),
        "max_tokens": Value("int64"),
        "temperature": Value("float64"),
    }
)

SUMMARY_FEATURES = Features(
    {
        "run_id": Value("string"),
        "timestamp_utc": Value("string"),
        "backend": Value("string"),
        "llama_version": Value("string"),
        "hardware": Value("string"),
        "model_repo": Value("string"),
        "model_file": Value("string"),
        "model_quant": Value("string"),
        "model_quant_verified": Value("string"),
        "model_quant_source": Value("string"),
        "is_quantized": Value("bool"),
        "speculator_repo": Value("string"),
        "speculator_file": Value("string"),
        "speculator_quant": Value("string"),
        "speculator_quant_verified": Value("string"),
        "speculator_quant_source": Value("string"),
        "speculator_is_quantized": Value("bool"),
        "quant_verified": Value("bool"),
        "speculator_mode": Value("string"),
        "spec_type": Value("string"),
        "active_spec_type": Value("string"),
        "draft_n_max": Value("int64"),
        "effective_draft_n_max": Value("int64"),
        "silent_fallback": Value("bool"),
        "verification_warnings": Value("string"),
        "capability": Value("string"),
        "source_datasets": Value("string"),
        "samples_total": Value("int64"),
        "samples_ok": Value("int64"),
        "samples_failed": Value("int64"),
        "matched_samples_vs_baseline": Value("int64"),
        "output_exact_match_rate": Value("float64"),
        "output_mismatch_count": Value("int64"),
        "mean_output_common_prefix_ratio": Value("float64"),
        "mean_abs_token_delta_vs_baseline": Value("float64"),
        "finish_reason_mismatch_count": Value("int64"),
        "mean_output_repetition_ratio": Value("float64"),
        "degenerate_output_count": Value("int64"),
        "total_prompt_tokens": Value("int64"),
        "total_cached_prompt_tokens": Value("int64"),
        "total_predicted_tokens": Value("int64"),
        "total_predicted_ms": Value("float64"),
        "total_draft_n": Value("int64"),
        "total_draft_n_accepted": Value("int64"),
        "acceptance_rate": Value("float64"),
        "mean_sample_acceptance_rate": Value("float64"),
        "avg_prompt_per_second": Value("float64"),
        "avg_predicted_per_second": Value("float64"),
        "mean_tps": Value("float64"),
        "pooled_tps": Value("float64"),
        "matched_mean_tps": Value("float64"),
        "matched_pooled_tps": Value("float64"),
        "baseline_matched_mean_tps": Value("float64"),
        "baseline_matched_pooled_tps": Value("float64"),
        "avg_latency_s": Value("float64"),
        "speedup_vs_baseline": Value("float64"),
        "pooled_speedup_vs_baseline": Value("float64"),
        "gpu_memory_peak_mib": Value("float64"),
        "speculator_extra_gpu_memory_mib": Value("float64"),
        "max_tokens": Value("int64"),
        "temperature": Value("float64"),
    }
)


def _normalize_rows(
    rows: list[dict[str, Any]],
    features: Features,
) -> list[dict[str, Any]]:
    """Ensure every row carries all schema keys (backfilling `None` for older Hub rows)."""
    keys = tuple(features.keys())
    return [{k: row.get(k) for k in keys} for row in rows]


def build_datasets(
    summary_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
) -> tuple[Dataset, Dataset]:
    """Construct typed Hugging Face Datasets for `summary` and `samples` configs."""
    summary_ds = Dataset.from_list(
        _normalize_rows(summary_rows, SUMMARY_FEATURES),
        features=SUMMARY_FEATURES,
    )
    samples_ds = Dataset.from_list(
        _normalize_rows(sample_rows, SAMPLES_FEATURES),
        features=SAMPLES_FEATURES,
    )
    return summary_ds, samples_ds


def merge_rows_dedup(
    existing_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Append new rows onto existing rows, replacing any matching composite key."""
    merged: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in existing_rows:
        key = tuple(row.get(k) for k in key_fields)
        merged[key] = row
    for row in new_rows:
        key = tuple(row.get(k) for k in key_fields)
        merged[key] = row
    return list(merged.values())


def _try_load_existing_rows(repo_id: str, config_name: str) -> list[dict[str, Any]]:
    try:
        ds = load_dataset(repo_id, name=config_name, split="train")
        return [dict(row) for row in ds]
    except Exception:
        return []


def publish_results(
    *,
    summary_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    output: OutputConfig,
    run_dir: Path,
    console: Console | None = None,
) -> dict[str, str]:
    """Export Parquet files locally and optionally push `summary` & `samples` configs to HF Hub."""
    console = console or Console()
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_ds, samples_ds = build_datasets(summary_rows, sample_rows)
    summary_parquet = run_dir / "summary.parquet"
    samples_parquet = run_dir / "samples.parquet"
    summary_ds.to_parquet(str(summary_parquet))
    samples_ds.to_parquet(str(samples_parquet))
    console.print(f"Saved local Parquet artifacts to [bold]{run_dir}[/bold]")

    hub_urls: dict[str, str] = {}
    if not output.should_publish_to_hub:
        if output.dry_run:
            console.print("Dry run enabled: skipping Hugging Face Hub push.")
        else:
            console.print("Hub publishing not enabled (no --hf-dataset configured); saved locally only.")
        return hub_urls

    assert output.hf_dataset_repo is not None
    repo_id = output.hf_dataset_repo
    final_summary_rows = summary_rows
    final_sample_rows = sample_rows

    if output.append:
        existing_summary = _try_load_existing_rows(repo_id, "summary")
        existing_samples = _try_load_existing_rows(repo_id, "samples")
        if existing_summary:
            final_summary_rows = merge_rows_dedup(
                existing_summary,
                summary_rows,
                key_fields=("run_id", "capability", "draft_n_max"),
            )
        if existing_samples:
            final_sample_rows = merge_rows_dedup(
                existing_samples,
                sample_rows,
                key_fields=("run_id", "capability", "draft_n_max", "sample_id"),
            )

    final_summary_ds, final_samples_ds = build_datasets(final_summary_rows, final_sample_rows)

    console.print(f"Pushing [bold]summary[/bold] ({len(final_summary_ds)} rows) to {repo_id}...")
    summary_info = final_summary_ds.push_to_hub(
        repo_id,
        config_name="summary",
        split="train",
        private=output.private,
        commit_message=f"Add summary results ({len(summary_rows)} rows)",
    )
    console.print(f"Pushing [bold]samples[/bold] ({len(final_samples_ds)} rows) to {repo_id}...")
    samples_info = final_samples_ds.push_to_hub(
        repo_id,
        config_name="samples",
        split="train",
        private=output.private,
        commit_message=f"Add sample results ({len(sample_rows)} rows)",
    )

    hub_urls["summary"] = str(getattr(summary_info, "commit_url", f"https://huggingface.co/datasets/{repo_id}"))
    hub_urls["samples"] = str(getattr(samples_info, "commit_url", f"https://huggingface.co/datasets/{repo_id}"))
    console.print(f"[green]Published dataset:[/green] https://huggingface.co/datasets/{repo_id}")
    return hub_urls
