from __future__ import annotations

import hashlib
import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.table import Table

from speculation_benchmark.backends.base import SpeculationBackend, SpeculationStatus
from speculation_benchmark.backends.llamacpp import (
    LlamaCppServerBackend,
    detect_hardware_tag,
    discover_hf_sidecar_file,
    discover_local_speculator_model_config,
)
from speculation_benchmark.config import (
    BenchmarkConfig,
    GenerationConfig,
    extract_quant_label,
    recommended_draft_tokens,
)
from speculation_benchmark.quant import (
    LoadedModelQuantInfo,
    ResolvedQuant,
    resolve_verified_quant,
)
from speculation_benchmark.publisher import publish_results
from speculation_benchmark.suites.base import BenchmarkSample
from speculation_benchmark.suites.loaders import load_all_suites


WARMUP_MESSAGES: list[dict[str, Any]] = [
    {"role": "user", "content": "Reply with OK."},
]


class BaselineIsolationError(RuntimeError):
    """Raised when speculation or a draft model is detected during a n=0 baseline step."""


def _run_warmup(
    backend: SpeculationBackend,
    config: BenchmarkConfig,
    *,
    draft_n_max: int,
    console: Console,
) -> None:
    """Execute one unmeasured warmup request after a server restart."""
    warmup_gen = GenerationConfig(
        max_tokens=min(config.generation.max_tokens, 16),
        temperature=0.0,
        seed=config.generation.seed,
        extra_body=dict(config.generation.extra_body),
    )
    resp = backend.complete(WARMUP_MESSAGES, warmup_gen)
    if draft_n_max == 0 and (resp.timings.draft_n > 0 or resp.timings.draft_n_accepted > 0):
        raise BaselineIsolationError(
            f"Baseline isolation violation during warmup: server drafted {resp.timings.draft_n} token(s) "
            f"(accepted {resp.timings.draft_n_accepted}) when draft_n_max=0."
        )
    console.print(
        f"  [dim]Warmup complete (unmeasured):[/dim] "
        f"{resp.timings.predicted_n} tokens in {resp.latency_s:.2f}s"
    )


@dataclass
class BenchmarkRunResult:
    """In-memory and on-disk result bundle for a completed sweep."""

    run_id: str
    summary_rows: list[dict[str, Any]]
    sample_rows: list[dict[str, Any]]
    output_dir: Path
    hub_urls: dict[str, str] = field(default_factory=dict)


def _resolve_target_fields(
    config: BenchmarkConfig,
    detected_target_file: str | None = None,
    target_quant_info: LoadedModelQuantInfo | None = None,
) -> tuple[str, ResolvedQuant]:
    """Resolve `(model_file, ResolvedQuant)` for the target model."""
    target_file = config.model.resolve_model_file(
        detected_target_file or (target_quant_info.file_name if target_quant_info else None)
    )
    inferred = extract_quant_label(config.model.model_repo, target_file or None)
    resolved = resolve_verified_quant(
        role="target",
        explicit_quant=config.model.model_quant,
        inferred_quant=inferred,
        verified_info=target_quant_info,
    )
    return target_file, resolved


def _resolve_speculator_fields(
    config: BenchmarkConfig,
    detected_speculator_file: str | None = None,
    draft_quant_info: LoadedModelQuantInfo | None = None,
    target_quant_resolved: str | None = None,
) -> tuple[str, ResolvedQuant]:
    """Resolve `(speculator_file, ResolvedQuant)` for the drafter/speculator."""
    spec_file = config.model.resolve_speculator_file(
        detected_speculator_file
        or (
            draft_quant_info.file_name
            if draft_quant_info and draft_quant_info.source not in ("target_gguf_mtp", "target_gguf", "target_props", "target_props+gguf", "target_runtime")
            else None
        )
    )
    if (
        not config.model.has_draft_speculator
        and not config.model.speculator_quant
        and draft_quant_info is None
    ):
        return spec_file, ResolvedQuant(
            quant=None,
            is_quantized=None,
            verified_quant=None,
            source="",
            verified=False,
        )

    if config.model.speculator_repo or config.model.speculator_file:
        inferred = extract_quant_label(
            config.model.speculator_repo,
            config.model.speculator_file,
        ) or extract_quant_label(None, detected_speculator_file)
        fallback = None
    elif detected_speculator_file:
        inferred = extract_quant_label(None, detected_speculator_file)
        fallback = target_quant_resolved or config.model.resolved_model_quant
    else:
        inferred = None
        fallback = (
            target_quant_resolved or config.model.resolved_model_quant
            if config.model.has_draft_speculator
            else None
        )

    resolved = resolve_verified_quant(
        role="drafter",
        explicit_quant=config.model.speculator_quant,
        inferred_quant=inferred,
        fallback_quant=fallback,
        verified_info=draft_quant_info,
    )
    return spec_file, resolved


def _backfill_target_metadata(
    rows: list[dict[str, Any]],
    model_file: str,
    target_resolved: ResolvedQuant,
) -> None:
    """Update earlier rows once runtime inspection confirms target file/quant metadata."""
    for row in rows:
        row["model_file"] = model_file
        row["model_quant"] = target_resolved.quant or ""
        row["is_quantized"] = target_resolved.is_quantized
        if "model_quant_verified" in row:
            row["model_quant_verified"] = target_resolved.verified_quant or ""
            row["model_quant_source"] = target_resolved.source
            if row.get("draft_n_max") == 0 and target_resolved.verified:
                row["quant_verified"] = True


def _backfill_speculator_metadata(
    rows: list[dict[str, Any]],
    spec_file: str,
    spec_resolved: ResolvedQuant,
) -> None:
    """Update earlier rows (e.g. baseline draft_n_max=0) once runtime logs/GGUF confirm the draft model."""
    for row in rows:
        row["speculator_file"] = spec_file
        row["speculator_quant"] = spec_resolved.quant or ""
        row["speculator_is_quantized"] = spec_resolved.is_quantized
        if "speculator_quant_verified" in row:
            row["speculator_quant_verified"] = spec_resolved.verified_quant or ""
            row["speculator_quant_source"] = spec_resolved.source


def _compute_tps_metrics(
    ok_rows: list[dict[str, Any]],
) -> tuple[float | None, float | None, float | None]:
    """Compute `(mean_tps, pooled_tps, total_predicted_ms)` across successful sample rows."""
    pred_speeds = [
        float(row["predicted_per_second"])
        for row in ok_rows
        if row.get("predicted_per_second") is not None
    ]
    mean_tps = statistics.mean(pred_speeds) if pred_speeds else None

    pooled_pred_tokens = 0
    pooled_pred_ms = 0.0
    for row in ok_rows:
        tokens = int(row.get("predicted_tokens") or 0)
        pred_ms = row.get("predicted_ms")
        if isinstance(pred_ms, (int, float)) and pred_ms > 0:
            pooled_pred_tokens += tokens
            pooled_pred_ms += float(pred_ms)
        else:
            tps_val = row.get("predicted_per_second")
            if tokens > 0 and isinstance(tps_val, (int, float)) and tps_val > 0:
                pooled_pred_tokens += tokens
                pooled_pred_ms += (tokens / float(tps_val)) * 1000.0
    pooled_tps = (pooled_pred_tokens / (pooled_pred_ms / 1000.0)) if pooled_pred_ms > 0 else None
    total_predicted_ms = pooled_pred_ms if pooled_pred_ms > 0 else None
    return mean_tps, pooled_tps, total_predicted_ms


def _common_prefix_ratio(text_a: str, text_b: str) -> float:
    """Return length of shared leading prefix divided by max output length (1.0 = exact match)."""
    if text_a == text_b:
        return 1.0
    max_len = max(len(text_a), len(text_b))
    if max_len == 0:
        return 1.0
    limit = min(len(text_a), len(text_b))
    prefix_len = 0
    while prefix_len < limit and text_a[prefix_len] == text_b[prefix_len]:
        prefix_len += 1
    return prefix_len / max_len


def _extract_diff_snippet(
    text_a: str,
    text_b: str,
    *,
    context_chars: int = 120,
) -> tuple[int, str, str]:
    """Return `(first_diff_char, snippet_a, snippet_b)` centered around the first divergence."""
    limit = min(len(text_a), len(text_b))
    diff_idx = 0
    while diff_idx < limit and text_a[diff_idx] == text_b[diff_idx]:
        diff_idx += 1
    start = max(0, diff_idx - context_chars)
    end_a = min(len(text_a), diff_idx + context_chars)
    end_b = min(len(text_b), diff_idx + context_chars)
    return diff_idx, text_a[start:end_a], text_b[start:end_b]


def _compute_repetition_ratio(text: str, *, ngram_size: int = 8) -> float:
    """Fraction of sliding word n-grams that are repeats (0.0 = all unique, approaches 1.0 in loops)."""
    words = text.split()
    total = len(words) - ngram_size + 1
    if total <= 0:
        return 0.0
    ngrams = [tuple(words[i : i + ngram_size]) for i in range(total)]
    return 1.0 - (len(set(ngrams)) / total)


def _is_degenerate_repetition(
    text: str,
    repetition_ratio: float,
    *,
    min_chars: int = 200,
    threshold: float = 0.35,
) -> bool:
    """Return True when a substantial generation exhibits strong n-gram looping."""
    return len(text) >= min_chars and repetition_ratio >= threshold


def _replace_warning_prefix(existing: str, prefix: str, new_msg: str | None) -> str:
    """Idempotently replace any semicolon-delimited warning starting with `prefix`."""
    parts = [p.strip() for p in existing.split(";") if p.strip() and not p.strip().startswith(prefix)]
    if new_msg:
        parts.append(new_msg)
    return "; ".join(dict.fromkeys(parts))


def aggregate_summary_row(
    *,
    sample_rows: list[dict[str, Any]],
    config: BenchmarkConfig,
    capability: str,
    draft_n_max: int,
    effective_draft_n_max: int | None = None,
    detected_target_file: str | None = None,
    detected_speculator_file: str | None = None,
    target_quant_info: LoadedModelQuantInfo | None = None,
    draft_quant_info: LoadedModelQuantInfo | None = None,
    speculation_status: SpeculationStatus | None = None,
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
    total_cached_prompt = sum(int(row.get("cached_prompt_tokens") or 0) for row in sample_rows)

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
    mean_tps, pooled_tps, total_predicted_ms = _compute_tps_metrics(ok_rows)

    latencies = [float(row["latency_s"]) for row in ok_rows]

    source_datasets = sorted({str(row["source_dataset"]) for row in sample_rows})
    spec_type = "none" if draft_n_max == 0 else config.model.resolved_spec_type

    eff_target_q_info = target_quant_info or (
        speculation_status.target_quant_info if speculation_status is not None else None
    )
    eff_draft_q_info = draft_quant_info or (
        speculation_status.draft_quant_info if speculation_status is not None else None
    )
    eff_target_file = detected_target_file or (
        speculation_status.loaded_target_file if speculation_status is not None else None
    )
    model_file, target_resolved = _resolve_target_fields(
        config,
        detected_target_file=eff_target_file,
        target_quant_info=eff_target_q_info,
    )
    spec_file, spec_resolved = _resolve_speculator_fields(
        config,
        detected_speculator_file=detected_speculator_file,
        draft_quant_info=eff_draft_q_info,
        target_quant_resolved=target_resolved.quant,
    )

    warnings: list[str] = list(speculation_status.warnings) if speculation_status is not None else []
    if eff_target_q_info is not None:
        warnings.extend(eff_target_q_info.warnings)
    if target_resolved.mismatch_warning:
        warnings.append(target_resolved.mismatch_warning)
    if draft_n_max > 0:
        if eff_draft_q_info is not None:
            warnings.extend(eff_draft_q_info.warnings)
        if spec_resolved.mismatch_warning:
            warnings.append(spec_resolved.mismatch_warning)

    if draft_n_max == 0 or not config.model.has_draft_speculator:
        quant_verified = bool(target_resolved.verified)
    else:
        quant_verified = bool(target_resolved.verified and spec_resolved.verified)

    silent_fallback = bool(speculation_status.silent_fallback) if speculation_status is not None else False

    rep_ratios = [
        float(row["output_repetition_ratio"])
        for row in ok_rows
        if row.get("output_repetition_ratio") is not None
    ]
    mean_rep_ratio = statistics.mean(rep_ratios) if rep_ratios else None
    degenerate_count = sum(1 for row in ok_rows if row.get("is_degenerate_output"))
    if degenerate_count > 0:
        rep_str = f"{mean_rep_ratio:.1%}" if mean_rep_ratio is not None else "n/a"
        warnings.append(
            f"Degenerate repetition detected: {degenerate_count}/{len(ok_rows)} OK sample(s) "
            f"showed strong 8-gram looping (mean repeat ratio={rep_str})."
        )

    if draft_n_max > 0:
        multi_token_ok = [row for row in ok_rows if int(row["predicted_tokens"]) > 1]
        zero_draft_ok = [row for row in multi_token_ok if int(row["draft_n"]) == 0]
        if multi_token_ok and len(zero_draft_ok) == len(multi_token_ok):
            silent_fallback = True
            warnings.append(
                f"Silent fallback: draft_n == 0 across all {len(multi_token_ok)} multi-token completions "
                f"at draft_n_max={draft_n_max} (spec_type={spec_type})."
            )
        elif zero_draft_ok:
            silent_fallback = True
            warnings.append(
                f"Partial silent fallback: {len(zero_draft_ok)}/{len(multi_token_ok)} multi-token completions "
                f"had draft_n == 0 at draft_n_max={draft_n_max}."
            )

    if not config.server.cache_prompt and total_cached_prompt > 0:
        warnings.append(
            f"Unintended KV cache reuse: {total_cached_prompt} cached prompt tokens observed despite cache_prompt=False."
        )

    if draft_n_max == 0:
        active_spec_type = "none"
    elif speculation_status is not None:
        active_spec_type = speculation_status.effective_spec_type
        if silent_fallback and total_draft_n == 0 and not speculation_status.active_spec_types:
            active_spec_type = "none"
    elif silent_fallback and total_draft_n == 0:
        active_spec_type = "none"
    else:
        active_spec_type = spec_type

    deduped_warnings = list(dict.fromkeys(warnings))

    return {
        "run_id": config.run_id,
        "timestamp_utc": timestamp_utc,
        "backend": config.backend_name,
        "llama_version": llama_version,
        "hardware": hardware,
        "model_repo": config.model.model_repo,
        "model_file": model_file,
        "model_quant": target_resolved.quant or "",
        "model_quant_verified": target_resolved.verified_quant or "",
        "model_quant_source": target_resolved.source,
        "is_quantized": target_resolved.is_quantized,
        "speculator_repo": config.model.effective_speculator_repo,
        "speculator_file": spec_file,
        "speculator_quant": spec_resolved.quant or "",
        "speculator_quant_verified": spec_resolved.verified_quant or "",
        "speculator_quant_source": spec_resolved.source,
        "speculator_is_quantized": spec_resolved.is_quantized,
        "quant_verified": quant_verified,
        "speculator_mode": config.model.speculator_mode,
        "spec_type": spec_type,
        "active_spec_type": active_spec_type,
        "draft_n_max": int(draft_n_max),
        "effective_draft_n_max": int(
            effective_draft_n_max if effective_draft_n_max is not None else draft_n_max
        ),
        "silent_fallback": silent_fallback,
        "verification_warnings": "; ".join(deduped_warnings),
        "capability": capability,
        "source_datasets": ", ".join(source_datasets),
        "samples_total": len(sample_rows),
        "samples_ok": len(ok_rows),
        "samples_failed": len(sample_rows) - len(ok_rows),
        "matched_samples_vs_baseline": None,
        "output_exact_match_rate": None,
        "output_mismatch_count": None,
        "mean_output_common_prefix_ratio": None,
        "mean_abs_token_delta_vs_baseline": None,
        "finish_reason_mismatch_count": None,
        "mean_output_repetition_ratio": mean_rep_ratio,
        "degenerate_output_count": degenerate_count,
        "total_prompt_tokens": total_prompt,
        "total_cached_prompt_tokens": total_cached_prompt,
        "total_predicted_tokens": total_predicted,
        "total_predicted_ms": total_predicted_ms,
        "total_draft_n": total_draft_n,
        "total_draft_n_accepted": total_accepted,
        "acceptance_rate": pooled_accept,
        "mean_sample_acceptance_rate": statistics.mean(sample_rates) if sample_rates else None,
        "avg_prompt_per_second": statistics.mean(prompt_speeds) if prompt_speeds else None,
        "avg_predicted_per_second": mean_tps,
        "mean_tps": mean_tps,
        "pooled_tps": pooled_tps,
        "matched_mean_tps": None,
        "matched_pooled_tps": None,
        "baseline_matched_mean_tps": None,
        "baseline_matched_pooled_tps": None,
        "avg_latency_s": statistics.mean(latencies) if latencies else None,
        "speedup_vs_baseline": None,
        "pooled_speedup_vs_baseline": None,
        "gpu_memory_peak_mib": gpu_memory_peak_mib,
        "speculator_extra_gpu_memory_mib": None,
        "max_tokens": config.generation.max_tokens,
        "temperature": config.generation.temperature,
    }


def attach_baseline_metrics(
    summary_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]] | None = None,
    *,
    outputs_by_key: dict[tuple[str, int, str], str] | None = None,
) -> list[dict[str, Any]]:
    """Populate matched-sample speedups, length/finish parity, temperature=0 output consistency,
    and memory overhead vs draft_n_max == 0.

    Returns a list of structured output diff records for any temperature == 0.0 mismatches.
    """
    baseline_tps_by_cap: dict[str, float] = {}
    baseline_pooled_tps_by_cap: dict[str, float] = {}
    baseline_caps: set[str] = set()
    baseline_gpu_mib: float | None = None
    for row in summary_rows:
        if row["draft_n_max"] == 0:
            cap = str(row["capability"])
            baseline_caps.add(cap)
            mean_val = row.get("mean_tps")
            if mean_val is None:
                mean_val = row.get("avg_predicted_per_second")
            if mean_val:
                baseline_tps_by_cap[cap] = float(mean_val)
            pooled_val = row.get("pooled_tps")
            if pooled_val:
                baseline_pooled_tps_by_cap[cap] = float(pooled_val)
            if row.get("gpu_memory_peak_mib") is not None:
                mem = float(row["gpu_memory_peak_mib"])
                baseline_gpu_mib = mem if baseline_gpu_mib is None else max(baseline_gpu_mib, mem)

    ok_by_slice: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    if sample_rows is not None:
        for srow in sample_rows:
            if srow.get("ok"):
                key = (str(srow["capability"]), int(srow["draft_n_max"]))
                ok_by_slice.setdefault(key, {})[str(srow["sample_id"])] = srow

    output_diffs: list[dict[str, Any]] = []

    for row in summary_rows:
        cap = str(row["capability"])
        draft_n = int(row["draft_n_max"])

        if sample_rows is not None and cap in baseline_caps:
            base_map = ok_by_slice.get((cap, 0), {})
            spec_map = ok_by_slice.get((cap, draft_n), {})
            matched_ids = sorted(set(base_map) & set(spec_map))
            row["matched_samples_vs_baseline"] = len(matched_ids)

            if matched_ids:
                base_matched = [base_map[sid] for sid in matched_ids]
                spec_matched = [spec_map[sid] for sid in matched_ids]
                base_mean, base_pooled, _ = _compute_tps_metrics(base_matched)
                spec_mean, spec_pooled, _ = _compute_tps_metrics(spec_matched)
                row["matched_mean_tps"] = spec_mean
                row["matched_pooled_tps"] = spec_pooled
                row["baseline_matched_mean_tps"] = base_mean
                row["baseline_matched_pooled_tps"] = base_pooled
                row["speedup_vs_baseline"] = (
                    float(spec_mean) / float(base_mean)
                    if base_mean and base_mean > 0 and spec_mean is not None
                    else None
                )
                row["pooled_speedup_vs_baseline"] = (
                    float(spec_pooled) / float(base_pooled)
                    if base_pooled and base_pooled > 0 and spec_pooled is not None
                    else None
                )
            else:
                row["matched_mean_tps"] = None
                row["matched_pooled_tps"] = None
                row["baseline_matched_mean_tps"] = None
                row["baseline_matched_pooled_tps"] = None
                row["speedup_vs_baseline"] = None
                row["pooled_speedup_vs_baseline"] = None

            match_warn: str | None = None
            if draft_n > 0 and (len(matched_ids) < len(base_map) or len(matched_ids) < len(spec_map)):
                match_warn = (
                    f"Matched-sample speedup: used {len(matched_ids)} overlapping OK sample(s) "
                    f"(baseline ok={len(base_map)}, draft_n={draft_n} ok={len(spec_map)})."
                )
            row["verification_warnings"] = _replace_warning_prefix(
                str(row.get("verification_warnings") or ""),
                "Matched-sample speedup:",
                match_warn,
            )

            # Length and finish_reason parity against baseline for all matched speculative samples.
            parity_warn: str | None = None
            temp = row.get("temperature")
            if draft_n > 0 and matched_ids:
                abs_token_deltas: list[int] = []
                finish_mismatches = 0
                for sid in matched_ids:
                    base_s = base_map[sid]
                    spec_s = spec_map[sid]
                    delta = int(spec_s.get("predicted_tokens") or 0) - int(base_s.get("predicted_tokens") or 0)
                    finish_match = str(spec_s.get("finish_reason") or "") == str(base_s.get("finish_reason") or "")
                    spec_s["predicted_tokens_delta_vs_baseline"] = delta
                    spec_s["finish_reason_matches_baseline"] = finish_match
                    abs_token_deltas.append(abs(delta))
                    if not finish_match:
                        finish_mismatches += 1
                mean_abs_delta = statistics.mean(abs_token_deltas) if abs_token_deltas else None
                row["mean_abs_token_delta_vs_baseline"] = mean_abs_delta
                row["finish_reason_mismatch_count"] = finish_mismatches
                if finish_mismatches > 0 or (
                    temp is not None and float(temp) == 0.0 and mean_abs_delta is not None and mean_abs_delta > 0
                ):
                    delta_str = f"{mean_abs_delta:.1f}" if mean_abs_delta is not None else "n/a"
                    parity_warn = (
                        f"Output length/finish parity: finish_reason differed on "
                        f"{finish_mismatches}/{len(matched_ids)} sample(s), "
                        f"mean |token delta|={delta_str} vs baseline."
                    )
            else:
                row["mean_abs_token_delta_vs_baseline"] = None
                row["finish_reason_mismatch_count"] = None

            row["verification_warnings"] = _replace_warning_prefix(
                str(row.get("verification_warnings") or ""),
                "Output length/finish parity:",
                parity_warn,
            )

            # Output consistency check against baseline when temperature == 0.0.
            consistency_warn: str | None = None
            if draft_n > 0 and temp is not None and float(temp) == 0.0 and matched_ids:
                exact_matches = 0
                mismatched_ids: list[str] = []
                prefix_ratios: list[float] = []
                for sid in matched_ids:
                    base_s = base_map[sid]
                    spec_s = spec_map[sid]
                    base_text = outputs_by_key.get((cap, 0, sid)) if outputs_by_key is not None else None
                    spec_text = outputs_by_key.get((cap, draft_n, sid)) if outputs_by_key is not None else None
                    if base_text is not None and spec_text is not None:
                        is_match = base_text == spec_text
                        ratio = _common_prefix_ratio(base_text, spec_text)
                    else:
                        base_hash = str(base_s.get("output_sha256") or "")
                        spec_hash = str(spec_s.get("output_sha256") or "")
                        is_match = bool(base_hash and spec_hash and base_hash == spec_hash)
                        ratio = 1.0 if is_match else 0.0
                    spec_s["matches_baseline_output"] = is_match
                    spec_s["output_common_prefix_ratio"] = ratio
                    prefix_ratios.append(ratio)
                    if is_match:
                        exact_matches += 1
                    else:
                        mismatched_ids.append(sid)
                        if base_text is not None and spec_text is not None:
                            first_diff_char, base_snip, spec_snip = _extract_diff_snippet(base_text, spec_text)
                        else:
                            first_diff_char, base_snip, spec_snip = 0, "", ""
                        output_diffs.append(
                            {
                                "run_id": row.get("run_id"),
                                "capability": cap,
                                "draft_n_max": draft_n,
                                "sample_id": sid,
                                "baseline_chars": int(base_s.get("output_chars") or 0),
                                "spec_chars": int(spec_s.get("output_chars") or 0),
                                "baseline_tokens": int(base_s.get("predicted_tokens") or 0),
                                "spec_tokens": int(spec_s.get("predicted_tokens") or 0),
                                "baseline_finish_reason": str(base_s.get("finish_reason") or ""),
                                "spec_finish_reason": str(spec_s.get("finish_reason") or ""),
                                "common_prefix_ratio": ratio,
                                "first_diff_char": first_diff_char,
                                "baseline_snippet": base_snip,
                                "spec_snippet": spec_snip,
                            }
                        )

                mismatches = len(mismatched_ids)
                mean_prefix = statistics.mean(prefix_ratios) if prefix_ratios else None
                row["output_exact_match_rate"] = exact_matches / len(matched_ids)
                row["output_mismatch_count"] = mismatches
                row["mean_output_common_prefix_ratio"] = mean_prefix
                if mismatches > 0:
                    preview_ids = ", ".join(mismatched_ids[:5])
                    if len(mismatched_ids) > 5:
                        preview_ids += f", ... (+{len(mismatched_ids) - 5})"
                    prefix_str = f"{mean_prefix:.1%}" if mean_prefix is not None else "n/a"
                    consistency_warn = (
                        f"Output consistency mismatch at temperature=0: {mismatches}/{len(matched_ids)} "
                        f"matched sample(s) differed from baseline "
                        f"(mean prefix match={prefix_str}, sample_ids={preview_ids})."
                    )
            else:
                row["output_exact_match_rate"] = None
                row["output_mismatch_count"] = None
                row["mean_output_common_prefix_ratio"] = None

            row["verification_warnings"] = _replace_warning_prefix(
                str(row.get("verification_warnings") or ""),
                "Output consistency mismatch",
                consistency_warn,
            )
        else:
            base_tps = baseline_tps_by_cap.get(cap)
            tps = row.get("mean_tps")
            if tps is None:
                tps = row.get("avg_predicted_per_second")
            if base_tps and base_tps > 0 and isinstance(tps, (int, float)):
                row["speedup_vs_baseline"] = float(tps) / base_tps

            base_pooled = baseline_pooled_tps_by_cap.get(cap)
            pooled_tps = row.get("pooled_tps")
            if base_pooled and base_pooled > 0 and isinstance(pooled_tps, (int, float)):
                row["pooled_speedup_vs_baseline"] = float(pooled_tps) / base_pooled

        mem = row.get("gpu_memory_peak_mib")
        if baseline_gpu_mib is not None and isinstance(mem, (int, float)):
            row["speculator_extra_gpu_memory_mib"] = float(mem) - baseline_gpu_mib

    return output_diffs


# Backwards-compatible alias
attach_baseline_speedups = attach_baseline_metrics


def _write_checkpoint(
    run_dir: Path,
    summary_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    config: BenchmarkConfig,
    output_diffs: list[dict[str, Any]] | None = None,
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
    if output_diffs:
        lines = [json.dumps(d, ensure_ascii=False) for d in output_diffs]
        (run_dir / "output_diffs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_summary_table(summary_rows: list[dict[str, Any]], console: Console) -> None:
    table = Table(title="Speculative Decoding Acceptance Benchmark Summary")
    table.add_column("Capability", style="cyan")
    table.add_column("Draft N", justify="right")
    table.add_column("Spec Type")
    table.add_column("OK/Total", justify="right")
    table.add_column("Accept Rate", justify="right", style="green")
    table.add_column("Accepted / Drafted", justify="right")
    table.add_column("Mean tok/s", justify="right")
    table.add_column("Speedup", justify="right")
    table.add_column("Peak GPU (MiB)", justify="right")
    table.add_column("Extra GPU (MiB)", justify="right")
    table.add_column("Status")

    for row in summary_rows:
        acc = f"{row['acceptance_rate']:.4f}" if row["acceptance_rate"] is not None else "n/a"
        mean_val = row.get("mean_tps")
        if mean_val is None:
            mean_val = row.get("avg_predicted_per_second")
        mean_tps = f"{mean_val:.2f}" if mean_val is not None else "n/a"
        mean_spd = row.get("speedup_vs_baseline")
        spd = f"{mean_spd:.2f}x" if mean_spd is not None else "n/a"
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

        spec_label = str(row["spec_type"])
        active_spec = row.get("active_spec_type")
        if active_spec and active_spec != spec_label:
            spec_label = f"{spec_label} -> {active_spec}"

        flags: list[str] = []
        if row.get("silent_fallback"):
            flags.append("[bold red]FALLBACK[/bold red]")
        if int(row.get("total_cached_prompt_tokens") or 0) > 0:
            flags.append("[bold red]CACHE_REUSE[/bold red]")
        if int(row.get("output_mismatch_count") or 0) > 0:
            matched = row.get("matched_samples_vs_baseline") or row.get("samples_ok") or 0
            flags.append(f"[yellow]OUTPUT_DIFF({row['output_mismatch_count']}/{matched})[/yellow]")
        if int(row.get("finish_reason_mismatch_count") or 0) > 0:
            matched = row.get("matched_samples_vs_baseline") or row.get("samples_ok") or 0
            flags.append(f"[yellow]FINISH_DIFF({row['finish_reason_mismatch_count']}/{matched})[/yellow]")
        if int(row.get("degenerate_output_count") or 0) > 0:
            flags.append(f"[yellow]LOOP({row['degenerate_output_count']}/{row.get('samples_ok') or 0})[/yellow]")
        warn_text = str(row.get("verification_warnings") or "").lower()
        if "quantization mismatch" in warn_text or "gguf header" in warn_text:
            flags.append("[yellow]QUANT_MISMATCH[/yellow]")
        if eff_n is not None and eff_n != row["draft_n_max"]:
            flags.append("[yellow]CLAMPED[/yellow]")
        status_label = ", ".join(flags) if flags else "[green]OK[/green]"

        table.add_row(
            str(row["capability"]),
            draft_label,
            spec_label,
            f"{row['samples_ok']}/{row['samples_total']}",
            acc,
            f"{row['total_draft_n_accepted']}/{row['total_draft_n']}",
            mean_tps,
            spd,
            peak_gpu,
            extra_gpu,
            status_label,
        )
    console.print(table)


def _adapt_remaining_auto_sweep(
    *,
    refined_plan: list[int],
    executed: list[int],
    executed_effective: set[int],
) -> list[int]:
    """Compute remaining draft-token sweep points after runtime model config is discovered."""
    remaining = [
        n for n in refined_plan if n not in executed and n not in executed_effective
    ]
    max_remaining = max(0, len(refined_plan) - len(executed))
    if len(remaining) > max_remaining:
        # Preserve the upper end of the sweep (including max block_size - 1 / n_mtp_layers).
        remaining = remaining[-max_remaining:] if max_remaining > 0 else []
    return remaining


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

    detected_target_file: str | None = None
    detected_speculator_file: str | None = None
    verified_target_q_info: LoadedModelQuantInfo | None = None
    verified_draft_q_info: LoadedModelQuantInfo | None = None
    pre_block_size: int | None = None
    pre_n_mtp_layers: int | None = None
    pre_chained_mtp = False
    if owns_backend:
        detected_speculator_file = discover_hf_sidecar_file(
            config.model,
            hf_token=config.server.hf_token,
        )
        if detected_speculator_file:
            _, pre_spec_resolved = _resolve_speculator_fields(config, detected_speculator_file)
            pre_quant = pre_spec_resolved.quant or ""
            console.print(
                f"[dim]Auto-discovered speculator sidecar:[/dim] {detected_speculator_file}"
                + (f" (quant={pre_quant})" if pre_quant else "")
            )
        if config.draft_tokens is None:
            pre_block_size, pre_n_mtp_layers, pre_chained_mtp = (
                discover_local_speculator_model_config(
                    config.model,
                    detected_speculator_file=detected_speculator_file,
                )
            )

    auto_sweep = config.draft_tokens is None
    if auto_sweep:
        pending_draft_tokens = recommended_draft_tokens(
            config.model.resolved_spec_type,
            block_size=pre_block_size,
            n_mtp_layers=pre_n_mtp_layers,
            chained_mtp=pre_chained_mtp,
        )
        auto_refined = pre_block_size is not None or (
            pre_chained_mtp and pre_n_mtp_layers is not None
        )
        detail_parts: list[str] = []
        if pre_block_size is not None:
            detail_parts.append(f"block_size={pre_block_size}")
        if pre_chained_mtp and pre_n_mtp_layers is not None:
            detail_parts.append(f"n_mtp_layers={pre_n_mtp_layers}")
        detail_str = f" ({', '.join(detail_parts)})" if detail_parts else ""
        console.print(
            f"[dim]Auto draft-token sweep for {config.model.resolved_spec_type}{detail_str}:[/dim] "
            f"{pending_draft_tokens}"
        )
    else:
        assert config.draft_tokens is not None
        pending_draft_tokens = list(config.draft_tokens)
        auto_refined = True

    executed_draft_tokens: list[int] = []
    executed_effective_tokens: set[int] = set()

    meta = backend.runtime_metadata()
    llama_version = str(meta.get("llama_version") or "")

    all_sample_rows: list[dict[str, Any]] = []
    all_summary_rows: list[dict[str, Any]] = []
    outputs_by_key: dict[tuple[str, int, str], str] = {}

    try:
        while pending_draft_tokens:
            draft_n_max = pending_draft_tokens.pop(0)
            spec_type = "none" if draft_n_max == 0 else config.model.resolved_spec_type
            console.print(
                f"\n[bold]Starting sweep step:[/bold] draft_n_max={draft_n_max} "
                f"(spec_type={spec_type}, model={config.model.model_repo}, "
                f"speculator={config.model.effective_speculator_repo})"
            )
            backend.start(draft_n_max=draft_n_max)
            get_status = getattr(backend, "speculation_status", None)
            spec_status: SpeculationStatus | None = get_status() if callable(get_status) else None

            get_target_file = getattr(backend, "detected_target_file", None)
            runtime_target_file = get_target_file() if callable(get_target_file) else None
            if not runtime_target_file and spec_status is not None:
                runtime_target_file = spec_status.loaded_target_file

            get_target_q = getattr(backend, "target_quant_info", None)
            step_target_q: LoadedModelQuantInfo | None = get_target_q() if callable(get_target_q) else None
            if step_target_q is None and spec_status is not None:
                step_target_q = spec_status.target_quant_info

            target_meta_updated = False
            if runtime_target_file and runtime_target_file != detected_target_file:
                detected_target_file = runtime_target_file
                target_meta_updated = True
            if step_target_q is not None and step_target_q != verified_target_q_info:
                verified_target_q_info = step_target_q
                target_meta_updated = True

            model_file, target_resolved = _resolve_target_fields(
                config,
                detected_target_file=detected_target_file,
                target_quant_info=verified_target_q_info,
            )
            if target_meta_updated:
                _backfill_target_metadata(all_summary_rows, model_file, target_resolved)
                _backfill_target_metadata(all_sample_rows, model_file, target_resolved)
                if target_resolved.verified:
                    v_note = (
                        f" (verified={target_resolved.verified_quant}, source={target_resolved.source})"
                        if target_resolved.verified_quant and target_resolved.verified_quant != target_resolved.quant
                        else f" (source={target_resolved.source})"
                    )
                    console.print(
                        f"  [dim]Verified loaded target:[/dim] {model_file or config.model.model_repo} "
                        f"quant={target_resolved.quant or 'unknown'}{v_note}"
                    )
            if target_resolved.mismatch_warning:
                console.print(f"  [yellow]Quantization mismatch:[/yellow] {target_resolved.mismatch_warning}")

            step_draft_q: LoadedModelQuantInfo | None = None
            spec_meta_updated = False
            if draft_n_max > 0:
                get_detected = getattr(backend, "detected_speculator_file", None)
                runtime_spec_file = get_detected() if callable(get_detected) else None
                if not runtime_spec_file and spec_status is not None:
                    runtime_spec_file = spec_status.loaded_draft_file
                if runtime_spec_file and runtime_spec_file != detected_speculator_file:
                    detected_speculator_file = runtime_spec_file
                    spec_meta_updated = True

                get_draft_q = getattr(backend, "draft_quant_info", None)
                step_draft_q = get_draft_q() if callable(get_draft_q) else None
                if step_draft_q is None and spec_status is not None:
                    step_draft_q = spec_status.draft_quant_info
                if step_draft_q is not None and step_draft_q != verified_draft_q_info:
                    verified_draft_q_info = step_draft_q
                    spec_meta_updated = True

            spec_file, spec_resolved = _resolve_speculator_fields(
                config,
                detected_speculator_file=detected_speculator_file,
                draft_quant_info=verified_draft_q_info,
                target_quant_resolved=target_resolved.quant,
            )
            if spec_meta_updated:
                _backfill_speculator_metadata(all_summary_rows, spec_file, spec_resolved)
                _backfill_speculator_metadata(all_sample_rows, spec_file, spec_resolved)
                if spec_resolved.verified:
                    v_note = (
                        f" (verified={spec_resolved.verified_quant}, source={spec_resolved.source})"
                        if spec_resolved.verified_quant and spec_resolved.verified_quant != spec_resolved.quant
                        else f" (source={spec_resolved.source})"
                    )
                    console.print(
                        f"  [dim]Verified loaded speculator:[/dim] {spec_file or config.model.effective_speculator_repo} "
                        f"quant={spec_resolved.quant or 'unknown'}{v_note}"
                    )
                elif spec_file:
                    console.print(
                        f"  [dim]Detected loaded speculator:[/dim] {spec_file}"
                        + (f" (quant={spec_resolved.quant})" if spec_resolved.quant else "")
                    )
            if draft_n_max > 0 and spec_resolved.mismatch_warning:
                console.print(f"  [yellow]Quantization mismatch:[/yellow] {spec_resolved.mismatch_warning}")

            model_quant = target_resolved.quant or ""
            model_is_quantized = target_resolved.is_quantized
            spec_quant = spec_resolved.quant or ""
            spec_is_quantized = spec_resolved.is_quantized

            effective_draft_n = backend.effective_draft_n_max()
            if effective_draft_n is None:
                effective_draft_n = draft_n_max
            if spec_status is not None and spec_status.warnings:
                for warn_msg in spec_status.warnings:
                    tag = "[bold red]Silent fallback:[/bold red]" if spec_status.silent_fallback else "[yellow]Warning:[/yellow]"
                    console.print(f"  {tag} {warn_msg}")
            elif effective_draft_n != draft_n_max:
                console.print(
                    f"  [yellow]Warning:[/yellow] requested draft_n_max={draft_n_max} was clamped "
                    f"by llama.cpp to effective_draft_n_max={effective_draft_n}."
                )

            startup_silent_fallback = bool(spec_status.silent_fallback) if spec_status is not None else False
            step_summary_rows: list[dict[str, Any]] = []

            try:
                _run_warmup(backend, config, draft_n_max=draft_n_max, console=console)

                for capability, samples in suites_by_cap.items():
                    console.print(f"  Running capability=[cyan]{capability}[/cyan] ({len(samples)} samples)...")
                    cap_sample_rows: list[dict[str, Any]] = []

                    for sample in samples:
                        try:
                            resp = backend.complete(sample.messages, config.generation)
                            timings = resp.timings
                            if draft_n_max == 0 and (timings.draft_n > 0 or timings.draft_n_accepted > 0):
                                raise BaselineIsolationError(
                                    f"Baseline isolation violation on sample={sample.sample_id}: "
                                    f"server drafted {timings.draft_n} token(s) "
                                    f"(accepted {timings.draft_n_accepted}) when draft_n_max=0."
                                )

                            cache_reuse_error = ""
                            sample_ok = True
                            if not config.server.cache_prompt and timings.cache_n > 0:
                                sample_ok = False
                                cache_reuse_error = (
                                    f"Unintended KV cache reuse detected (cache_n={timings.cache_n} > 0) "
                                    "despite cache_prompt=False."
                                )
                                console.print(
                                    f"  [bold red]KV cache reuse:[/bold red] sample={sample.sample_id} "
                                    f"reused {timings.cache_n} cached prompt token(s)."
                                )

                            sample_silent_fallback = bool(
                                draft_n_max > 0
                                and (
                                    startup_silent_fallback
                                    or (sample_ok and int(timings.predicted_n) > 1 and int(timings.draft_n) == 0)
                                )
                            )
                            full_output = resp.full_output
                            output_sha256 = hashlib.sha256(full_output.encode("utf-8")).hexdigest()
                            rep_ratio = _compute_repetition_ratio(full_output)
                            is_degen = _is_degenerate_repetition(full_output, rep_ratio)
                            if sample_ok:
                                outputs_by_key[(capability, int(draft_n_max), sample.sample_id)] = full_output
                            row = {
                                "run_id": config.run_id,
                                "timestamp_utc": timestamp_utc,
                                "backend": config.backend_name,
                                "llama_version": llama_version,
                                "hardware": hardware,
                                "model_repo": config.model.model_repo,
                                "model_file": model_file,
                                "model_quant": model_quant,
                                "is_quantized": model_is_quantized,
                                "speculator_repo": config.model.effective_speculator_repo,
                                "speculator_file": spec_file,
                                "speculator_quant": spec_quant,
                                "speculator_is_quantized": spec_is_quantized,
                                "speculator_mode": config.model.speculator_mode,
                                "spec_type": spec_type,
                                "draft_n_max": int(draft_n_max),
                                "effective_draft_n_max": int(effective_draft_n),
                                "silent_fallback": sample_silent_fallback,
                                "capability": capability,
                                "source_dataset": sample.source_dataset,
                                "sample_id": sample.sample_id,
                                "has_images": bool(sample.has_images),
                                "ok": sample_ok,
                                "error": cache_reuse_error,
                                "finish_reason": resp.finish_reason or "",
                                "output_sha256": output_sha256,
                                "output_chars": len(full_output),
                                "output_repetition_ratio": rep_ratio,
                                "is_degenerate_output": is_degen,
                                "matches_baseline_output": None,
                                "output_common_prefix_ratio": None,
                                "predicted_tokens_delta_vs_baseline": None,
                                "finish_reason_matches_baseline": None,
                                "prompt_tokens": int(timings.prompt_n),
                                "cached_prompt_tokens": int(timings.cache_n),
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
                        except BaselineIsolationError:
                            raise
                        except Exception as exc:
                            row = {
                                "run_id": config.run_id,
                                "timestamp_utc": timestamp_utc,
                                "backend": config.backend_name,
                                "llama_version": llama_version,
                                "hardware": hardware,
                                "model_repo": config.model.model_repo,
                                "model_file": model_file,
                                "model_quant": model_quant,
                                "is_quantized": model_is_quantized,
                                "speculator_repo": config.model.effective_speculator_repo,
                                "speculator_file": spec_file,
                                "speculator_quant": spec_quant,
                                "speculator_is_quantized": spec_is_quantized,
                                "speculator_mode": config.model.speculator_mode,
                                "spec_type": spec_type,
                                "draft_n_max": int(draft_n_max),
                                "effective_draft_n_max": int(effective_draft_n),
                                "silent_fallback": startup_silent_fallback,
                                "capability": capability,
                                "source_dataset": sample.source_dataset,
                                "sample_id": sample.sample_id,
                                "has_images": bool(sample.has_images),
                                "ok": False,
                                "error": str(exc),
                                "finish_reason": "",
                                "output_sha256": "",
                                "output_chars": 0,
                                "output_repetition_ratio": None,
                                "is_degenerate_output": False,
                                "matches_baseline_output": None,
                                "output_common_prefix_ratio": None,
                                "predicted_tokens_delta_vs_baseline": None,
                                "finish_reason_matches_baseline": None,
                                "prompt_tokens": 0,
                                "cached_prompt_tokens": 0,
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
                        detected_target_file=detected_target_file,
                        detected_speculator_file=detected_speculator_file,
                        target_quant_info=verified_target_q_info,
                        draft_quant_info=verified_draft_q_info,
                        speculation_status=spec_status,
                        timestamp_utc=timestamp_utc,
                        hardware=hardware,
                        llama_version=llama_version,
                    )
                    if summary_row["silent_fallback"] and summary_row["samples_ok"] > 0:
                        console.print(
                            f"  [bold red]Silent fallback flagged[/bold red] for capability={capability} "
                            f"at draft_n_max={draft_n_max}: {summary_row['verification_warnings']}"
                        )
                    step_summary_rows.append(summary_row)
                    all_summary_rows.append(summary_row)
            finally:
                backend.stop()

            step_peak_gpu = backend.gpu_memory_peak_mib()
            for srow in step_summary_rows:
                srow["gpu_memory_peak_mib"] = step_peak_gpu

            output_diffs = attach_baseline_metrics(
                all_summary_rows,
                all_sample_rows,
                outputs_by_key=outputs_by_key,
            )
            for srow in step_summary_rows:
                if int(srow.get("output_mismatch_count") or 0) > 0:
                    console.print(
                        f"  [yellow]Output consistency warning:[/yellow] capability={srow['capability']} "
                        f"at draft_n_max={draft_n_max}: {srow['verification_warnings']}"
                    )
            executed_draft_tokens.append(draft_n_max)
            executed_effective_tokens.add(effective_draft_n)

            if auto_sweep and not auto_refined and draft_n_max > 0:
                runtime_block_size = (
                    spec_status.detected_block_size
                    if spec_status is not None and spec_status.detected_block_size is not None
                    else (
                        verified_draft_q_info.dflash_block_size
                        if verified_draft_q_info is not None
                        else None
                    )
                )
                runtime_n_mtp_layers = (
                    verified_draft_q_info.nextn_predict_layers
                    if verified_draft_q_info is not None
                    and verified_draft_q_info.nextn_predict_layers is not None
                    else (
                        verified_target_q_info.nextn_predict_layers
                        if verified_target_q_info is not None
                        else None
                    )
                )
                has_separate_draft = bool(
                    (spec_status is not None and spec_status.loaded_draft_path)
                    or (
                        verified_draft_q_info is not None
                        and verified_draft_q_info.source not in (None, "target_gguf_mtp", "target_gguf", "target_props", "target_props+gguf", "target_runtime")
                    )
                )
                runtime_chained_mtp = bool(
                    has_separate_draft
                    and runtime_n_mtp_layers is not None
                    and runtime_n_mtp_layers > 1
                )
                if runtime_block_size is not None or runtime_chained_mtp:
                    refined_plan = recommended_draft_tokens(
                        config.model.resolved_spec_type,
                        block_size=runtime_block_size,
                        n_mtp_layers=runtime_n_mtp_layers,
                        chained_mtp=runtime_chained_mtp,
                    )
                    new_pending = _adapt_remaining_auto_sweep(
                        refined_plan=refined_plan,
                        executed=executed_draft_tokens,
                        executed_effective=executed_effective_tokens,
                    )
                    if new_pending != pending_draft_tokens:
                        reason = (
                            f"block_size={runtime_block_size}"
                            if runtime_block_size is not None
                            else f"n_mtp_layers={runtime_n_mtp_layers}"
                        )
                        console.print(
                            f"  [dim]Adapted auto sweep for {reason}:[/dim] "
                            f"remaining steps {new_pending}"
                        )
                        pending_draft_tokens = new_pending
                    auto_refined = True

            checkpoint_config = (
                config.model_copy(
                    update={"draft_tokens": [*executed_draft_tokens, *pending_draft_tokens]}
                )
                if auto_sweep
                else config
            )
            _write_checkpoint(
                run_dir,
                all_summary_rows,
                all_sample_rows,
                checkpoint_config,
                output_diffs=output_diffs,
            )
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
