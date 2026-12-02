from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset
from PIL import Image
import pytest
from rich.console import Console

from speculation_benchmark.backends.base import (
    CompletionResponse,
    CompletionTimings,
    SpeculationStatus,
)
from speculation_benchmark.config import (
    BenchmarkConfig,
    GenerationConfig,
    ModelSpec,
    OutputConfig,
    SuiteSpec,
)
from speculation_benchmark.publisher import build_datasets, merge_rows_dedup
from speculation_benchmark.runner import BaselineIsolationError, WARMUP_MESSAGES, run_benchmark
from speculation_benchmark.suites.loaders import load_suite


class FakeSpeculationBackend:
    """In-memory mock backend returning deterministic draft acceptance curves per capability."""

    def __init__(
        self,
        max_effective_draft: int | None = None,
        detected_speculator_file: str | None = None,
        *,
        cache_n: int = 0,
        baseline_leak_draft_n: int = 0,
        force_zero_draft_n: bool = False,
        spec_status_override: SpeculationStatus | None = None,
    ) -> None:
        self.started_draft_ns: list[int] = []
        self.completed_requests: list[tuple[int, list[dict[str, Any]]]] = []
        self.current_draft_n: int = 0
        self.stop_calls: int = 0
        self.max_effective_draft = max_effective_draft
        self._detected_speculator_file = detected_speculator_file
        self.cache_n = cache_n
        self.baseline_leak_draft_n = baseline_leak_draft_n
        self.force_zero_draft_n = force_zero_draft_n
        self._spec_status_override = spec_status_override

    def start(self, draft_n_max: int) -> None:
        self.current_draft_n = draft_n_max
        self.started_draft_ns.append(draft_n_max)

    def effective_draft_n_max(self) -> int | None:
        if self.current_draft_n == 0 or self.max_effective_draft is None:
            return self.current_draft_n
        return min(self.current_draft_n, self.max_effective_draft)

    def detected_speculator_file(self) -> str | None:
        if self.current_draft_n == 0:
            return None
        return self._detected_speculator_file

    def speculation_status(self) -> SpeculationStatus | None:
        if self.current_draft_n == 0:
            return None
        return self._spec_status_override

    def complete(
        self,
        messages: list[dict[str, Any]],
        generation: GenerationConfig,
    ) -> CompletionResponse:
        self.completed_requests.append((self.current_draft_n, messages))
        user_content = messages[-1]["content"]
        is_mm = isinstance(user_content, list)

        if self.current_draft_n == 0:
            return CompletionResponse(
                content="baseline response",
                finish_reason="stop",
                latency_s=1.0,
                timings=CompletionTimings(
                    prompt_n=50,
                    predicted_n=100,
                    draft_n=self.baseline_leak_draft_n,
                    draft_n_accepted=0,
                    cache_n=self.cache_n,
                    prompt_ms=20.0,
                    predicted_ms=1000.0,
                    prompt_per_second=2500.0,
                    predicted_per_second=50.0,
                ),
            )

        # Simulate higher acceptance on coding than multimodal, decaying with draft_n_max.
        base_rate = 0.85 if not is_mm else 0.65
        rate = max(0.2, base_rate - 0.03 * self.current_draft_n)
        draft_n = 0 if self.force_zero_draft_n else 100
        accepted = 0 if self.force_zero_draft_n else round(draft_n * rate)
        speedup = 1.0 if draft_n == 0 else (1.0 + (accepted / draft_n) * 0.8)

        return CompletionResponse(
            content="speculative response",
            finish_reason="stop",
            latency_s=1.0 / speedup,
            timings=CompletionTimings(
                prompt_n=50,
                predicted_n=100,
                draft_n=draft_n,
                draft_n_accepted=accepted,
                cache_n=self.cache_n,
                prompt_ms=20.0,
                predicted_ms=1000.0 / speedup,
                prompt_per_second=2500.0,
                predicted_per_second=50.0 * speedup,
            ),
        )

    def stop(self) -> None:
        self.stop_calls += 1

    def gpu_memory_peak_mib(self) -> float | None:
        if self.current_draft_n == 0:
            return 16000.0
        return 16850.0 + 15.0 * self.current_draft_n

    def runtime_metadata(self) -> dict[str, Any]:
        return {"backend": "llama.cpp", "llama_version": "b9864-test"}


def _make_local_suites(tmp_path: Path) -> tuple[Path, Path]:
    img_path = tmp_path / "chart.png"
    Image.new("RGB", (64, 48), color=(30, 120, 200)).save(img_path)

    coding_path = tmp_path / "coding.jsonl"
    coding_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "c1", "prompt": "Write quicksort in Python."}),
                json.dumps({"id": "c2", "prompt": "Write binary search in Rust."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    mm_path = tmp_path / "multimodal.jsonl"
    mm_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "m1", "images": ["chart.png"], "prompt": "What color is the chart?"}),
                json.dumps({"id": "m2", "images": [str(img_path)], "prompt": "Describe the image."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return coding_path, mm_path


def test_load_local_multimodal_suite_encodes_images(tmp_path: Path) -> None:
    _, mm_path = _make_local_suites(tmp_path)
    samples = load_suite(SuiteSpec(capability="multimodal", source=str(mm_path), limit=10))

    assert len(samples) == 2
    assert all(s.has_images for s in samples)
    user_content = samples[0].messages[0]["content"]
    assert isinstance(user_content, list)
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user_content[1] == {"type": "text", "text": "What color is the chart?"}


def test_end_to_end_sweep_and_parquet_export(tmp_path: Path) -> None:
    coding_path, mm_path = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-run-001",
        model=ModelSpec(
            model_repo="org/target-GGUF:Q4_K_M",
            speculator_repo="org/draft-GGUF:Q8_0",
            spec_type="draft-simple",
        ),
        draft_tokens=[0, 2, 4],
        suites=[
            SuiteSpec(capability="coding", source=str(coding_path), limit=2),
            SuiteSpec(capability="multimodal", source=str(mm_path), limit=2),
        ],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
        hardware_tag="NVIDIA GB10 (DGX Spark, aarch64)",
    )

    fake_backend = FakeSpeculationBackend()
    result = run_benchmark(cfg, backend=fake_backend, console=Console(quiet=True))

    assert fake_backend.started_draft_ns == [0, 2, 4]
    assert len(result.summary_rows) == 6  # 3 draft_n values * 2 capabilities
    assert len(result.sample_rows) == 12  # 6 slices * 2 samples

    by_key = {(r["capability"], r["draft_n_max"]): r for r in result.summary_rows}
    assert by_key[("coding", 0)]["acceptance_rate"] is None
    assert by_key[("coding", 0)]["speedup_vs_baseline"] == 1.0
    assert by_key[("coding", 0)]["gpu_memory_peak_mib"] == 16000.0
    assert by_key[("coding", 0)]["speculator_extra_gpu_memory_mib"] == 0.0
    assert by_key[("coding", 2)]["acceptance_rate"] == 0.79
    assert by_key[("coding", 2)]["gpu_memory_peak_mib"] == 16880.0
    assert by_key[("coding", 2)]["speculator_extra_gpu_memory_mib"] == 880.0
    assert by_key[("coding", 4)]["gpu_memory_peak_mib"] == 16910.0
    assert by_key[("coding", 4)]["speculator_extra_gpu_memory_mib"] == 910.0
    assert by_key[("multimodal", 2)]["acceptance_rate"] == 0.59
    assert by_key[("coding", 2)]["speedup_vs_baseline"] > 1.5
    assert by_key[("coding", 2)]["acceptance_rate"] > by_key[("coding", 4)]["acceptance_rate"]

    summary_parquet = result.output_dir / "summary.parquet"
    samples_parquet = result.output_dir / "samples.parquet"
    assert summary_parquet.exists()
    assert samples_parquet.exists()

    reloaded_summary = Dataset.from_parquet(str(summary_parquet))
    reloaded_samples = Dataset.from_parquet(str(samples_parquet))
    assert len(reloaded_summary) == 6
    assert len(reloaded_samples) == 12


def test_merge_rows_dedup_appends_and_replaces() -> None:
    existing = [
        {"run_id": "r1", "capability": "coding", "draft_n_max": 2, "acceptance_rate": 0.70},
        {"run_id": "r1", "capability": "coding", "draft_n_max": 4, "acceptance_rate": 0.60},
    ]
    incoming = [
        {"run_id": "r1", "capability": "coding", "draft_n_max": 4, "acceptance_rate": 0.62},
        {"run_id": "r2", "capability": "coding", "draft_n_max": 2, "acceptance_rate": 0.80},
    ]

    merged = merge_rows_dedup(existing, incoming, key_fields=("run_id", "capability", "draft_n_max"))
    assert len(merged) == 3
    by_key = {(r["run_id"], r["draft_n_max"]): r["acceptance_rate"] for r in merged}
    assert by_key[("r1", 2)] == 0.70
    assert by_key[("r1", 4)] == 0.62
    assert by_key[("r2", 2)] == 0.80


def test_build_datasets_handles_all_null_speedup_column(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-run-no-baseline",
        model=ModelSpec(model_repo="org/model-with-mtp:Q4_K_M"),
        draft_tokens=[2, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    result = run_benchmark(cfg, backend=FakeSpeculationBackend(), console=Console(quiet=True))
    summary_ds, samples_ds = build_datasets(result.summary_rows, result.sample_rows)

    assert summary_ds.features["speedup_vs_baseline"].dtype == "float64"
    assert summary_ds.features["gpu_memory_peak_mib"].dtype == "float64"
    assert summary_ds.features["speculator_extra_gpu_memory_mib"].dtype == "float64"
    assert summary_ds[0]["gpu_memory_peak_mib"] == 16880.0
    assert summary_ds[0]["speculator_extra_gpu_memory_mib"] is None
    assert samples_ds.features["acceptance_rate"].dtype == "float64"
    assert summary_ds[0]["speculator_mode"] == "bundled"
    assert summary_ds[0]["spec_type"] == "draft-mtp"


def test_load_aa_briefcase_lite_preset(tmp_path: Path, monkeypatch: Any) -> None:
    files = {
        "tasks.jsonl": json.dumps(
            {
                "task_id": "w1_t1",
                "week": 1,
                "task_md_path": "tasks/w1_t1.md",
                "deliverable_filenames": ["market_overview.tex", "market_overview.pdf"],
                "shared_files": ["source_files/shared/a.pdf"],
                "week_files": ["source_files/week/b.csv"],
                "scenario_overview_path": "summary_docs/scenario_overview.md",
                "week_overview_path": "summary_docs/week_1/week_1_overview.md",
            }
        )
        + "\n",
        "summary_docs/scenario_overview.md": "Halberd Capital Partners due diligence on Aurora Eggs.",
        "summary_docs/week_1/week_1_overview.md": "Week 1 pre-LOI commercial diligence.",
        "tasks/w1_t1.md": "Draft a single-page NZ egg market overview.",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def fake_download(*, repo_id: str, filename: str, repo_type: str) -> str:
        assert repo_id == "ArtificialAnalysis/AA-Briefcase-Lite"
        assert repo_type == "dataset"
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

    samples = load_suite(
        SuiteSpec(capability="knowledge_work", source="preset:aa-briefcase-lite", limit=4)
    )

    assert len(samples) == 1
    assert samples[0].sample_id == "w1_t1"
    assert samples[0].capability == "knowledge_work"
    assert samples[0].source_dataset == "ArtificialAnalysis/AA-Briefcase-Lite[tasks]"
    user_text = samples[0].messages[-1]["content"]
    assert "Halberd Capital Partners" in user_text
    assert "Draft a single-page NZ egg market overview." in user_text
    assert "market_overview.pdf" in user_text


def test_load_aa_briefcase_lite_expands_to_20_balanced_samples(
    tmp_path: Path, monkeypatch: Any
) -> None:
    task_specs = [
        ("w1_t1", ["market_overview.tex", "market_overview.pdf"], "Task 1 market overview."),
        ("w1_t2", ["market_model.xlsx"], "Task 2 market model."),
        ("w1_t3", ["target_assessment.pptx"], "Task 3 target assessment."),
        ("w1_t4", ["briefing.mp4", "briefing.srt"], "Task 4 executive briefing."),
    ]
    task_rows = []
    files: dict[str, str] = {
        "summary_docs/scenario_overview.md": "Halberd Capital Partners due diligence on Aurora Eggs.",
        "summary_docs/week_1/week_1_overview.md": "Week 1 pre-LOI commercial diligence.",
    }
    check_rows: list[dict[str, Any]] = []
    for t_idx, (tid, delivs, brief) in enumerate(task_specs, start=1):
        task_rows.append(
            {
                "task_id": tid,
                "week": 1,
                "task_md_path": f"tasks/{tid}.md",
                "deliverable_filenames": delivs,
                "shared_files": ["source_files/shared/a.pdf"],
                "week_files": ["source_files/week/b.eml"],
                "scenario_overview_path": "summary_docs/scenario_overview.md",
                "week_overview_path": "summary_docs/week_1/week_1_overview.md",
            }
        )
        files[f"tasks/{tid}.md"] = f"{brief}\n\n## Deliverable\n\n**Filenames:** {', '.join(delivs)}\n"
        # 1 Critical Insight (C) + 4 substantive Accuracy (A) checks per task = 20 substantive checks
        target_ref = "`briefing.mp4` and/or `briefing.srt`" if tid == "w1_t4" else f"`{delivs[0]}`"
        check_rows.append(
            {
                "check_id": f"W1-T{t_idx}-C-01",
                "task_id": tid,
                "week": 1,
                "check_type": "C",
                "scoring_type": "binary",
                "taskdoer_output_file": ", ".join(delivs),
                "files_needed": ["shared/transcript.pdf", "week/broker.eml"],
                "check_description": (
                    f"This check verifies that {target_ref} reconciles the contradiction for {tid}. "
                    "All sub-criteria must pass; failure on any one fails the check."
                ),
                "specific_file_locations": f"Verbatim evidence for {tid} contradiction.",
            }
        )
        for a_idx in range(1, 5):
            check_rows.append(
                {
                    "check_id": f"W1-T{t_idx}-A-0{a_idx}",
                    "task_id": tid,
                    "week": 1,
                    "check_type": "A",
                    "scoring_type": "binary",
                    "taskdoer_output_file": ", ".join(delivs),
                    "files_needed": ["shared/report.pdf"],
                    "check_description": f"This check verifies that {target_ref} quantifies analytical metric {a_idx} for {tid}.",
                    "specific_file_locations": f"Verbatim quote {a_idx} for {tid}.",
                }
            )
        # Pairwise check and pure format gate must be excluded
        check_rows.append(
            {
                "check_id": f"W1-T{t_idx}-AQ-01",
                "task_id": tid,
                "week": 1,
                "check_type": "AQ",
                "scoring_type": "pairwise",
                "taskdoer_output_file": ", ".join(delivs),
                "files_needed": ["shared/report.pdf"],
                "check_description": f"Pairwise quality comparison for {tid}.",
                "specific_file_locations": "Pairwise notes.",
            }
        )
        check_rows.append(
            {
                "check_id": f"W1-T{t_idx}-A-99",
                "task_id": tid,
                "week": 1,
                "check_type": "A",
                "scoring_type": "binary",
                "taskdoer_output_file": ", ".join(delivs),
                "files_needed": ["week/template.docx"],
                "check_description": "Clean rendering (Graderside quality gate; no source-pool files).",
                "specific_file_locations": "Template formatting rule.",
            }
        )

    files["tasks.jsonl"] = "\n".join(json.dumps(r) for r in task_rows) + "\n"
    files["checks.jsonl"] = "\n".join(json.dumps(r) for r in check_rows) + "\n"
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    downloaded: list[str] = []

    def fake_download(*, repo_id: str, filename: str, repo_type: str) -> str:
        assert repo_id == "ArtificialAnalysis/AA-Briefcase-Lite"
        assert repo_type == "dataset"
        downloaded.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

    # Default limit=20 returns 20 balanced evidence-backed workstreams (5 per task).
    samples_20 = load_suite(
        SuiteSpec(capability="knowledge_work", source="preset:knowledge-work")
    )
    assert len(samples_20) == 20
    assert all(s.source_dataset == "ArtificialAnalysis/AA-Briefcase-Lite[checks]" for s in samples_20)
    # First 4 samples must be the interleaved Critical Insight (C) checks across all 4 tasks.
    assert [s.sample_id for s in samples_20[:4]] == [
        "W1-T1-C-01",
        "W1-T2-C-01",
        "W1-T3-C-01",
        "W1-T4-C-01",
    ]
    # Evenly balanced: 5 evidence-backed workstreams per parent task.
    per_task_counts = {tid: sum(1 for s in samples_20 if s.metadata["task_id"] == tid) for tid, _, _ in task_specs}
    assert per_task_counts == {"w1_t1": 5, "w1_t2": 5, "w1_t3": 5, "w1_t4": 5}
    # Pairwise and format-gate checks are excluded.
    all_ids = {s.sample_id for s in samples_20}
    assert not any("-AQ-" in sid or sid.endswith("-99") for sid in all_ids)

    # Grader boilerplate and binary deliverable filenames are cleanly reframed for single-turn text authoring.
    t4_prompt = samples_20[3].messages[-1]["content"]
    assert '<diligence_brief id="W1-T4-C-01"' in t4_prompt
    assert "Ensure that the executive briefing script reconciles the contradiction for w1_t4." in t4_prompt
    assert "This check verifies" not in t4_prompt
    assert "fails the check" not in t4_prompt
    assert "briefing.mp4" not in t4_prompt
    assert "Verbatim evidence for w1_t4 contradiction." in t4_prompt
    assert "Halberd Capital Partners" in t4_prompt
    assert "Task 4 executive briefing." in t4_prompt
    assert "authoring this deliverable section (not grading a submission)" in t4_prompt

    # limit=None returns all 20 substantive binary checks; limit=4 returns 1 per task.
    samples_all = load_suite(
        SuiteSpec(capability="knowledge_work", source="preset:knowledge-work", limit=None)
    )
    assert len(samples_all) == 20

    samples_4 = load_suite(
        SuiteSpec(capability="knowledge_work", source="preset:aa-briefcase-lite", limit=4)
    )
    assert [s.sample_id for s in samples_4] == ["W1-T1-C-01", "W1-T2-C-01", "W1-T3-C-01", "W1-T4-C-01"]


def test_draft_token_auto_and_explicit_parsing() -> None:
    from pydantic import ValidationError
    from speculation_benchmark.config import recommended_draft_tokens, resolve_draft_tokens

    # Omitting draft_tokens defaults to None (auto-selected per spec_type & model config).
    default_cfg = BenchmarkConfig(model=ModelSpec(model_repo="org/m:Q4_K_M"))
    assert default_cfg.draft_tokens is None

    # Explicit comma-separated ints and int lists work.
    csv_cfg = BenchmarkConfig.model_validate(
        {"model": {"model_repo": "org/m:Q4_K_M"}, "draft_tokens": "0,3,7,15"}
    )
    assert csv_cfg.draft_tokens == [0, 3, 7, 15]
    assert resolve_draft_tokens(None) is None
    assert resolve_draft_tokens("   ") is None
    assert resolve_draft_tokens([0, 3, 3, 7]) == [0, 3, 7]

    # Legacy string preset names are rejected cleanly.
    for old_preset in ("default", "spec-only", "fine"):
        with pytest.raises(ValidationError):
            BenchmarkConfig.model_validate(
                {"model": {"model_repo": "org/m:Q4_K_M"}, "draft_tokens": old_preset}
            )

    # Automatic 4-value sweeps per spec_type & model metadata.
    assert recommended_draft_tokens("draft-dflash") == [0, 3, 7, 15]
    assert recommended_draft_tokens("draft-dflash", block_size=16) == [0, 3, 7, 15]
    assert recommended_draft_tokens("draft-dflash2", block_size=8) == [0, 3, 5, 7]
    assert recommended_draft_tokens("draft-dflash", block_size=32) == [0, 7, 15, 31]
    assert recommended_draft_tokens("draft-dflash", block_size=4) == [0, 1, 2, 3]
    assert recommended_draft_tokens("draft-dflash", block_size=2) == [0, 1]
    assert recommended_draft_tokens("draft-mtp") == [0, 1, 2, 4]
    assert recommended_draft_tokens("draft-mtp", n_mtp_layers=3, chained_mtp=True) == [0, 1, 2, 3]
    assert recommended_draft_tokens("draft-mtp", n_mtp_layers=2, chained_mtp=True) == [0, 1, 2]
    assert recommended_draft_tokens("draft-eagle3") == [0, 3, 5, 7]
    assert recommended_draft_tokens("draft-simple") == [0, 3, 5, 7]
    assert recommended_draft_tokens("draft-dspark") == [0, 3, 5, 7]
    assert recommended_draft_tokens("ngram-mod") == [0, 16, 32, 64]
    assert recommended_draft_tokens("ngram-simple") == [0, 16, 32, 64]
    assert recommended_draft_tokens("ngram-cache") == [0, 8]
    assert recommended_draft_tokens("draft-dflash,ngram-mod", block_size=8) == [0, 3, 5, 7]
    assert recommended_draft_tokens("none,draft-mtp") == [0, 1, 2, 4]


def test_runner_auto_sweep_adapts_from_runtime_block_size(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)

    # DFlash with runtime-detected block_size=8 adapts initial [0, 3, 7, 15] -> [0, 3, 5, 7].
    cfg_bs8 = BenchmarkConfig(
        run_id="auto-dflash-bs8",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out_bs8", dry_run=True),
    )
    assert cfg_bs8.draft_tokens is None
    backend_bs8 = FakeSpeculationBackend(
        max_effective_draft=7,
        spec_status_override=SpeculationStatus(
            requested_spec_type="draft-dflash",
            requested_draft_n_max=3,
            active_spec_types=["draft-dflash"],
            effective_draft_n_max=3,
            detected_block_size=8,
        ),
    )
    res_bs8 = run_benchmark(cfg_bs8, backend=backend_bs8, console=Console(quiet=True))
    assert backend_bs8.started_draft_ns == [0, 3, 5, 7]
    saved_cfg = json.loads((res_bs8.output_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["draft_tokens"] == [0, 3, 5, 7]

    # DFlash with runtime-detected block_size=32 adapts remaining steps to hit 31 in 4 total steps.
    cfg_bs32 = BenchmarkConfig(
        run_id="auto-dflash-bs32",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out_bs32", dry_run=True),
    )
    backend_bs32 = FakeSpeculationBackend(
        spec_status_override=SpeculationStatus(
            requested_spec_type="draft-dflash",
            requested_draft_n_max=3,
            active_spec_types=["draft-dflash"],
            effective_draft_n_max=3,
            detected_block_size=32,
        ),
    )
    run_benchmark(cfg_bs32, backend=backend_bs32, console=Console(quiet=True))
    assert backend_bs32.started_draft_ns == [0, 3, 15, 31]

    # EAGLE-3 auto-selects [0, 3, 5, 7] (within MMVQ_MAX_BATCH_SIZE=8).
    cfg_eagle = BenchmarkConfig(
        run_id="auto-eagle3",
        model=ModelSpec(
            model_repo="org/target:Q4_K_M",
            speculator_repo="org/eagle3:BF16",
            spec_type="draft-eagle3",
        ),
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out_eagle", dry_run=True),
    )
    backend_eagle = FakeSpeculationBackend()
    run_benchmark(cfg_eagle, backend=backend_eagle, console=Console(quiet=True))
    assert backend_eagle.started_draft_ns == [0, 3, 5, 7]

    # Explicit draft_tokens override is respected verbatim even if runtime reports block_size=8.
    cfg_explicit = BenchmarkConfig(
        run_id="explicit-override",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[0, 4, 8],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out_explicit", dry_run=True),
    )
    backend_explicit = FakeSpeculationBackend(
        max_effective_draft=7,
        spec_status_override=SpeculationStatus(
            requested_spec_type="draft-dflash",
            requested_draft_n_max=4,
            active_spec_types=["draft-dflash"],
            effective_draft_n_max=4,
            detected_block_size=8,
        ),
    )
    run_benchmark(cfg_explicit, backend=backend_explicit, console=Console(quiet=True))
    assert backend_explicit.started_draft_ns == [0, 4, 8]


def test_runner_records_clamped_effective_draft_n_max(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-clamped",
        model=ModelSpec(
            model_repo="org/target:Q4_K_M",
            speculator_repo="org/dflash:BF16",
            spec_type="draft-dflash",
        ),
        draft_tokens=[4, 12],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    result = run_benchmark(
        cfg,
        backend=FakeSpeculationBackend(max_effective_draft=7),
        console=Console(quiet=True),
    )
    by_n = {row["draft_n_max"]: row for row in result.summary_rows}
    assert by_n[4]["effective_draft_n_max"] == 4
    assert by_n[12]["effective_draft_n_max"] == 7
    sample_by_n = {row["draft_n_max"]: row for row in result.sample_rows}
    assert sample_by_n[12]["effective_draft_n_max"] == 7
    assert by_n[4]["model_quant"] == "Q4_K_M"
    assert by_n[4]["is_quantized"] is True
    assert by_n[4]["speculator_quant"] == "BF16"
    assert by_n[4]["speculator_is_quantized"] is False


def test_quantization_detection() -> None:
    q_model = ModelSpec(
        model_repo="org/target-GGUF:UD-Q4_K_M",
        speculator_repo="org/draft-GGUF",
        speculator_file="draft-q8_0.gguf",
    )
    assert q_model.resolved_model_quant == "UD-Q4_K_M"
    assert q_model.is_quantized is True
    assert q_model.resolved_speculator_quant == "Q8_0"
    assert q_model.speculator_is_quantized is True

    fp_model = ModelSpec(
        model_repo="org/target-GGUF",
        model_file="target-BF16.gguf",
    )
    assert fp_model.resolved_model_quant == "BF16"
    assert fp_model.is_quantized is False
    # Bundled speculator inherits model quant when no separate speculator repo/file is set.
    assert fp_model.resolved_speculator_quant == "BF16"
    assert fp_model.speculator_is_quantized is False

    unknown_model = ModelSpec(model_repo="org/custom-repo")
    assert unknown_model.resolved_model_quant is None
    assert unknown_model.is_quantized is None


def test_cli_suite_parsing_and_defaults() -> None:
    from speculation_benchmark.cli import _build_benchmark_config, parse_suite_specs

    specs = parse_suite_specs(["coding", "knowledge_work", "custom=suites/coding_smoke.jsonl"], limit=10)
    assert [(s.capability, s.source, s.limit) for s in specs] == [
        ("coding", "preset:coding", 10),
        ("knowledge_work", "preset:knowledge-work", 10),
        ("custom", "suites/coding_smoke.jsonl", 10),
    ]
    default_out = OutputConfig()
    assert default_out.hf_dataset_repo is None
    assert default_out.dry_run is False
    assert default_out.should_publish_to_hub is False
    assert OutputConfig(hf_dataset_repo="   ").hf_dataset_repo is None
    assert OutputConfig(hf_dataset_repo="org/bench").should_publish_to_hub is True
    assert OutputConfig(hf_dataset_repo="org/bench", dry_run=True).should_publish_to_hub is False

    cli_cfg = _build_benchmark_config(
        config_file=None,
        model_repo="org/m:Q4_K_M",
        speculator_repo=None,
        speculator_file=None,
        spec_type=None,
        model_quant=None,
        speculator_quant=None,
        no_mmproj=False,
        draft_tokens=None,
        suite=None,
        limit=None,
        max_tokens=None,
        temperature=None,
        hf_dataset=None,
        output_dir=None,
        private=False,
        overwrite=False,
        dry_run=False,
        llama_cmd=None,
        port=None,
        ctx_size=None,
        llama_arg=None,
        run_id=None,
    )
    assert cli_cfg.output.hf_dataset_repo is None
    assert cli_cfg.output.should_publish_to_hub is False
    assert cli_cfg.generation.max_tokens == 2048
    assert cli_cfg.draft_tokens is None

    opt_in_cfg = _build_benchmark_config(
        config_file=None,
        model_repo="org/m:Q4_K_M",
        speculator_repo=None,
        speculator_file=None,
        spec_type=None,
        model_quant=None,
        speculator_quant=None,
        no_mmproj=False,
        draft_tokens=None,
        suite=None,
        limit=None,
        max_tokens=None,
        temperature=None,
        hf_dataset="org/my-bench",
        output_dir=None,
        private=False,
        overwrite=False,
        dry_run=False,
        llama_cmd=None,
        port=None,
        ctx_size=None,
        llama_arg=None,
        run_id=None,
    )
    assert opt_in_cfg.output.hf_dataset_repo == "org/my-bench"
    assert opt_in_cfg.output.should_publish_to_hub is True

    blank_cfg = _build_benchmark_config(
        config_file=None,
        model_repo="org/m:Q4_K_M",
        speculator_repo=None,
        speculator_file=None,
        spec_type=None,
        model_quant=None,
        speculator_quant=None,
        no_mmproj=False,
        draft_tokens=None,
        suite=None,
        limit=None,
        max_tokens=None,
        temperature=None,
        hf_dataset="   ",
        output_dir=None,
        private=False,
        overwrite=False,
        dry_run=False,
        llama_cmd=None,
        port=None,
        ctx_size=None,
        llama_arg=None,
        run_id=None,
    )
    assert blank_cfg.output.hf_dataset_repo is None
    assert blank_cfg.output.should_publish_to_hub is False


def test_runner_auto_detects_and_backfills_speculator_quant(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)

    # Single-repo Q4_K_XL target with auto-discovered Q4_K_M DFlash sidecar and NO --speculator-quant.
    cfg = BenchmarkConfig(
        run_id="test-autodetect-speculator",
        model=ModelSpec(
            model_repo="meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL",
            spec_type="draft-dflash",
        ),
        draft_tokens=[0, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    result = run_benchmark(
        cfg,
        backend=FakeSpeculationBackend(detected_speculator_file="dflash-Muse-Glimmer-30B-Q4_K_M.gguf"),
        console=Console(quiet=True),
    )

    # Both baseline (draft_n_max=0, backfilled) and draft_n_max=4 rows must reflect the loaded sidecar.
    assert len(result.summary_rows) == 2
    for row in result.summary_rows:
        assert row["model_quant"] == "Q4_K_XL"
        assert row["speculator_file"] == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"
        assert row["speculator_quant"] == "Q4_K_M"
        assert row["speculator_is_quantized"] is True

    for srow in result.sample_rows:
        assert srow["speculator_file"] == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"
        assert srow["speculator_quant"] == "Q4_K_M"
        assert srow["speculator_is_quantized"] is True

    # Explicit --speculator-quant override must still take precedence over auto-detected filename.
    override_cfg = BenchmarkConfig(
        run_id="test-override-speculator",
        model=ModelSpec(
            model_repo="meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL",
            spec_type="draft-dflash",
            speculator_quant="BF16",
        ),
        draft_tokens=[0, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    override_result = run_benchmark(
        override_cfg,
        backend=FakeSpeculationBackend(detected_speculator_file="dflash-Muse-Glimmer-30B-Q4_K_M.gguf"),
        console=Console(quiet=True),
    )
    for row in override_result.summary_rows:
        assert row["speculator_file"] == "dflash-Muse-Glimmer-30B-Q4_K_M.gguf"
        assert row["speculator_quant"] == "BF16"
        assert row["speculator_is_quantized"] is False


def test_ngram_speculator_quant_is_none() -> None:
    ngram_model = ModelSpec(model_repo="org/target:Q4_K_M", spec_type="ngram-mod")
    assert ngram_model.resolved_speculator_quant is None
    assert ngram_model.speculator_is_quantized is None


def test_zero_config_hf_auto_split_and_broadened_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets

    calls: list[tuple[str, str | None, str]] = []

    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda repo_id: ["default"])
    monkeypatch.setattr(datasets, "get_dataset_split_names", lambda repo_id, config_name=None: ["train", "validation"])

    def fake_load_dataset(repo_id: str, name: str | None = None, split: str = "test"):
        calls.append((repo_id, name, split))
        return [
            {"id": "p1", "problem": "Prove that sqrt(2) is irrational."},
            {"id": "p2", "query": "Explain Raft consensus."},
        ]

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    samples = load_suite(SuiteSpec(capability="reasoning", source="hf:org/custom-math", limit=5))
    assert calls == [("org/custom-math", "default", "validation[:5]")]
    assert [s.sample_id for s in samples] == ["p1", "p2"]
    assert samples[0].messages == [{"role": "user", "content": "Prove that sqrt(2) is irrational."}]
    assert samples[1].messages == [{"role": "user", "content": "Explain Raft consensus."}]
    assert samples[0].source_dataset == "org/custom-math/default[validation]"


def test_zero_config_hf_chat_columns_strip_trailing_assistant(monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets

    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda repo_id: ["default"])
    monkeypatch.setattr(datasets, "get_dataset_split_names", lambda repo_id, config_name=None: ["train"])

    def fake_load_dataset(repo_id: str, name: str | None = None, split: str = "train"):
        return [
            {
                "id": "c1",
                "messages": [
                    {"role": "user", "content": "Write quicksort in Rust."},
                    {"role": "assistant", "content": "Here is quicksort..."},
                ],
            },
            {
                "id": "c2",
                "conversations": [
                    {"from": "system", "value": "Be concise."},
                    {"from": "human", "value": "What is a B-tree?"},
                    {"from": "gpt", "value": "A self-balancing search tree."},
                ],
            },
        ]

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    samples = load_suite(SuiteSpec(capability="chat", source="hf:org/chat-ds", limit=5))
    assert samples[0].messages == [{"role": "user", "content": "Write quicksort in Rust."}]
    assert samples[1].messages == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is a B-tree?"},
    ]


def test_hf_source_query_params_and_multiconfig_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets

    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda repo_id: ["main", "socratic"])
    monkeypatch.setattr(datasets, "get_dataset_split_names", lambda repo_id, config_name=None: ["train", "test"])

    with pytest.raises(ValueError, match="multiple configs"):
        load_suite(SuiteSpec(capability="math", source="hf:openai/gsm8k", limit=2))

    seen: list[tuple[str, str | None, str]] = []

    def fake_load_dataset(repo_id: str, name: str | None = None, split: str = "test"):
        seen.append((repo_id, name, split))
        return [{"my_q": "What is 19 * 23?"}]

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    samples = load_suite(
        SuiteSpec(
            capability="math",
            source="hf:openai/gsm8k?config=main&split=train&prompt_column=my_q",
            limit=2,
        )
    )
    assert seen == [("openai/gsm8k", "main", "train[:2]")]
    assert samples[0].messages == [{"role": "user", "content": "What is 19 * 23?"}]


def test_runner_executes_one_unmeasured_warmup_per_restart(tmp_path: Path) -> None:
    coding_path, mm_path = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-warmup",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[0, 4, 8],
        suites=[
            SuiteSpec(capability="coding", source=str(coding_path), limit=2),
            SuiteSpec(capability="multimodal", source=str(mm_path), limit=2),
        ],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    backend = FakeSpeculationBackend()
    result = run_benchmark(cfg, backend=backend, console=Console(quiet=True))

    # 3 restarts * (1 warmup + 4 measured samples) = 15 total calls; only 12 recorded.
    assert len(result.sample_rows) == 12
    assert len(backend.completed_requests) == 15
    for idx, expected_n in enumerate([0, 4, 8]):
        req_n, req_msgs = backend.completed_requests[idx * 5]
        assert req_n == expected_n
        assert req_msgs == WARMUP_MESSAGES


def test_runner_computes_distinct_mean_and_pooled_tps(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)

    class VariableLengthBackend(FakeSpeculationBackend):
        """Returns 100 tok @ 100 tok/s (1s) for sample 1 and 400 tok @ 50 tok/s (8s) for sample 2."""

        def complete(
            self,
            messages: list[dict[str, Any]],
            generation: GenerationConfig,
        ) -> CompletionResponse:
            self.completed_requests.append((self.current_draft_n, messages))
            if messages == WARMUP_MESSAGES:
                return CompletionResponse(
                    content="OK",
                    finish_reason="stop",
                    latency_s=0.1,
                    timings=CompletionTimings(prompt_n=5, predicted_n=2, draft_n=0, draft_n_accepted=0),
                )
            prompt = str(messages[-1]["content"])
            mult = 1.0 if self.current_draft_n == 0 else 1.5
            if "quicksort" in prompt:
                tokens, tps = 100, 100.0 * mult
            else:
                tokens, tps = 400, 50.0 * mult
            pred_ms = (tokens / tps) * 1000.0
            return CompletionResponse(
                content="code",
                finish_reason="stop",
                latency_s=pred_ms / 1000.0,
                timings=CompletionTimings(
                    prompt_n=20,
                    predicted_n=tokens,
                    draft_n=0 if self.current_draft_n == 0 else 80,
                    draft_n_accepted=0 if self.current_draft_n == 0 else 60,
                    prompt_ms=10.0,
                    predicted_ms=pred_ms,
                    prompt_per_second=2000.0,
                    predicted_per_second=tps,
                ),
            )

    cfg = BenchmarkConfig(
        run_id="test-mean-vs-pooled-tps",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[0, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=2)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    result = run_benchmark(cfg, backend=VariableLengthBackend(), console=Console(quiet=True))
    by_n = {row["draft_n_max"]: row for row in result.summary_rows}

    # Baseline: mean = (100 + 50)/2 = 75.0, pooled = (100 + 400)/(1 + 8) = 55.5556
    assert by_n[0]["mean_tps"] == pytest.approx(75.0)
    assert by_n[0]["avg_predicted_per_second"] == pytest.approx(75.0)
    assert by_n[0]["pooled_tps"] == pytest.approx(500.0 / 9.0)
    assert by_n[0]["total_predicted_ms"] == pytest.approx(9000.0)
    assert by_n[0]["speedup_vs_baseline"] == pytest.approx(1.0)
    assert by_n[0]["pooled_speedup_vs_baseline"] == pytest.approx(1.0)

    # Speculative (1.5x): mean = 112.5, pooled = 750/9 = 83.3333
    assert by_n[4]["mean_tps"] == pytest.approx(112.5)
    assert by_n[4]["pooled_tps"] == pytest.approx(750.0 / 9.0)
    assert by_n[4]["speedup_vs_baseline"] == pytest.approx(1.5)
    assert by_n[4]["pooled_speedup_vs_baseline"] == pytest.approx(1.5)


def test_runner_flags_unintended_kv_cache_reuse(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-kv-cache-reuse",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=2)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    result = run_benchmark(
        cfg,
        backend=FakeSpeculationBackend(cache_n=42),
        console=Console(quiet=True),
    )
    assert all(row["ok"] is False for row in result.sample_rows)
    assert all(row["cached_prompt_tokens"] == 42 for row in result.sample_rows)
    assert all("Unintended KV cache reuse" in row["error"] for row in result.sample_rows)
    assert result.summary_rows[0]["samples_ok"] == 0
    assert result.summary_rows[0]["total_cached_prompt_tokens"] == 84
    assert "Unintended KV cache reuse" in result.summary_rows[0]["verification_warnings"]


def test_runner_enforces_baseline_isolation_on_drafted_tokens(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-baseline-leak",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[0],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    with pytest.raises(BaselineIsolationError, match="Baseline isolation violation"):
        run_benchmark(
            cfg,
            backend=FakeSpeculationBackend(baseline_leak_draft_n=5),
            console=Console(quiet=True),
        )


def test_runner_flags_silent_fallback_runtime_and_startup(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)

    # 1) Runtime silent fallback: multi-token responses with draft_n == 0 at draft_n_max > 0.
    cfg_rt = BenchmarkConfig(
        run_id="test-silent-fallback-runtime",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=2)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    res_rt = run_benchmark(
        cfg_rt,
        backend=FakeSpeculationBackend(force_zero_draft_n=True),
        console=Console(quiet=True),
    )
    assert all(r["silent_fallback"] is True for r in res_rt.sample_rows)
    assert res_rt.summary_rows[0]["silent_fallback"] is True
    assert res_rt.summary_rows[0]["active_spec_type"] == "none"
    assert "Silent fallback" in res_rt.summary_rows[0]["verification_warnings"]

    # 2) Startup silent fallback: draft-dflash,ngram-mod dropped to ngram-mod.
    cfg_chain = BenchmarkConfig(
        run_id="test-silent-fallback-chain",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash,ngram-mod"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    fallback_status = SpeculationStatus(
        requested_spec_type="draft-dflash,ngram-mod",
        requested_draft_n_max=4,
        effective_draft_n_max=4,
        active_spec_types=["ngram-mod"],
        silent_fallback=True,
        warnings=["Silent fallback: requested spec_type='draft-dflash,ngram-mod' dropped to ngram-mod."],
    )
    res_chain = run_benchmark(
        cfg_chain,
        backend=FakeSpeculationBackend(spec_status_override=fallback_status),
        console=Console(quiet=True),
    )
    assert res_chain.summary_rows[0]["silent_fallback"] is True
    assert res_chain.summary_rows[0]["active_spec_type"] == "ngram-mod"
    assert "Silent fallback" in res_chain.summary_rows[0]["verification_warnings"]


def test_build_datasets_backfills_missing_columns_for_legacy_rows(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-schema-compat",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-mtp"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    result = run_benchmark(cfg, backend=FakeSpeculationBackend(), console=Console(quiet=True))

    legacy_summary = {
        k: v
        for k, v in result.summary_rows[0].items()
        if k not in {"active_spec_type", "silent_fallback", "verification_warnings", "total_cached_prompt_tokens"}
    }
    legacy_summary["run_id"] = "legacy-run"
    legacy_sample = {
        k: v
        for k, v in result.sample_rows[0].items()
        if k not in {"silent_fallback", "cached_prompt_tokens"}
    }
    legacy_sample["run_id"] = "legacy-run"

    summary_ds, samples_ds = build_datasets(
        [legacy_summary, *result.summary_rows],
        [legacy_sample, *result.sample_rows],
    )
    assert len(summary_ds) == 2
    assert summary_ds[0]["silent_fallback"] is None
    assert summary_ds[1]["silent_fallback"] is False
    assert len(samples_ds) == 2
    assert samples_ds[0]["cached_prompt_tokens"] is None
    assert samples_ds[1]["cached_prompt_tokens"] == 0


def test_matched_sample_speedup_excludes_failed_samples(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)

    class PartialFailureBackend(FakeSpeculationBackend):
        """Baseline succeeds on c1 (50 t/s, 100 tok) and c2 (20 t/s, 400 tok).
        Speculative n=4 succeeds ONLY on c1 (60 t/s, 100 tok) and fails on c2.
        """

        def complete(
            self,
            messages: list[dict[str, Any]],
            generation: GenerationConfig,
        ) -> CompletionResponse:
            self.completed_requests.append((self.current_draft_n, messages))
            if messages == WARMUP_MESSAGES:
                return CompletionResponse(
                    content="OK",
                    finish_reason="stop",
                    latency_s=0.1,
                    timings=CompletionTimings(prompt_n=5, predicted_n=2),
                )
            prompt = str(messages[-1]["content"])
            if self.current_draft_n == 0:
                if "quicksort" in prompt:
                    tokens, tps = 100, 50.0
                else:
                    tokens, tps = 400, 20.0
                pred_ms = (tokens / tps) * 1000.0
                return CompletionResponse(
                    content=f"answer:{prompt}",
                    finish_reason="stop",
                    latency_s=pred_ms / 1000.0,
                    timings=CompletionTimings(
                        prompt_n=20,
                        predicted_n=tokens,
                        draft_n=0,
                        draft_n_accepted=0,
                        prompt_ms=10.0,
                        predicted_ms=pred_ms,
                        prompt_per_second=2000.0,
                        predicted_per_second=tps,
                    ),
                )

            if "quicksort" in prompt:
                tokens, tps = 100, 60.0
                pred_ms = (tokens / tps) * 1000.0
                return CompletionResponse(
                    content=f"answer:{prompt}",
                    finish_reason="stop",
                    latency_s=pred_ms / 1000.0,
                    timings=CompletionTimings(
                        prompt_n=20,
                        predicted_n=tokens,
                        draft_n=80,
                        draft_n_accepted=60,
                        prompt_ms=10.0,
                        predicted_ms=pred_ms,
                        prompt_per_second=2000.0,
                        predicted_per_second=tps,
                    ),
                )
            raise RuntimeError("Request timed out on long sample")

    cfg = BenchmarkConfig(
        run_id="test-matched-speedup",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[0, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=2)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )

    result = run_benchmark(cfg, backend=PartialFailureBackend(), console=Console(quiet=True))
    by_n = {row["draft_n_max"]: row for row in result.summary_rows}

    # Unmatched baseline mean is (50+20)/2=35 and pooled is 500/22=22.73,
    # but matched speedup on {c1} MUST be 60/50 = 1.20x (both mean and pooled)!
    assert by_n[0]["samples_ok"] == 2
    assert by_n[4]["samples_ok"] == 1
    assert by_n[4]["samples_failed"] == 1
    assert by_n[4]["matched_samples_vs_baseline"] == 1
    assert by_n[4]["matched_mean_tps"] == pytest.approx(60.0)
    assert by_n[4]["matched_pooled_tps"] == pytest.approx(60.0)
    assert by_n[4]["baseline_matched_mean_tps"] == pytest.approx(50.0)
    assert by_n[4]["baseline_matched_pooled_tps"] == pytest.approx(50.0)
    assert by_n[4]["speedup_vs_baseline"] == pytest.approx(1.2)
    assert by_n[4]["pooled_speedup_vs_baseline"] == pytest.approx(1.2)
    assert by_n[4]["matched_pooled_tps"] / by_n[4]["baseline_matched_pooled_tps"] == pytest.approx(
        by_n[4]["pooled_speedup_vs_baseline"]
    )
    assert "Matched-sample speedup" in by_n[4]["verification_warnings"]


def test_output_consistency_check_at_temperature_zero_and_nonzero(tmp_path: Path) -> None:
    coding_path, _ = _make_local_suites(tmp_path)

    class ConsistencyBackend(FakeSpeculationBackend):
        def __init__(self, *, diverge_second: bool) -> None:
            super().__init__()
            self.diverge_second = diverge_second

        def complete(
            self,
            messages: list[dict[str, Any]],
            generation: GenerationConfig,
        ) -> CompletionResponse:
            self.completed_requests.append((self.current_draft_n, messages))
            if messages == WARMUP_MESSAGES:
                return CompletionResponse(
                    content="OK",
                    finish_reason="stop",
                    latency_s=0.1,
                    timings=CompletionTimings(prompt_n=5, predicted_n=2),
                )
            prompt = str(messages[-1]["content"])
            is_first = "quicksort" in prompt
            if is_first:
                content = "def quicksort(a): return sorted(a)"
                reasoning = "think: use quicksort"
            elif self.diverge_second and self.current_draft_n > 0:
                # Same empty visible content, diverged reasoning trace!
                content = ""
                reasoning = "think: binary search variant B (diverged)"
            else:
                content = ""
                reasoning = "think: binary search variant A"

            return CompletionResponse(
                content=content,
                reasoning_content=reasoning,
                finish_reason="stop",
                latency_s=0.5,
                timings=CompletionTimings(
                    prompt_n=20,
                    predicted_n=50,
                    draft_n=0 if self.current_draft_n == 0 else 40,
                    draft_n_accepted=0 if self.current_draft_n == 0 else 30,
                    prompt_ms=10.0,
                    predicted_ms=500.0,
                    prompt_per_second=2000.0,
                    predicted_per_second=100.0,
                ),
            )

    # 1) Exact match at temp=0 -> 100% consistency, zero mismatches.
    cfg_match = BenchmarkConfig(
        run_id="test-consistency-match",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-dflash"),
        draft_tokens=[0, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=2)],
        generation=GenerationConfig(temperature=0.0),
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    res_match = run_benchmark(cfg_match, backend=ConsistencyBackend(diverge_second=False), console=Console(quiet=True))
    row_match = {r["draft_n_max"]: r for r in res_match.summary_rows}[4]
    assert row_match["output_exact_match_rate"] == 1.0
    assert row_match["output_mismatch_count"] == 0
    assert row_match["mean_output_common_prefix_ratio"] == 1.0
    assert "Output consistency mismatch" not in row_match["verification_warnings"]

    # 2) Diverged reasoning trace on sample 2 at temp=0 -> flagged cleanly.
    cfg_diff = cfg_match.model_copy(update={"run_id": "test-consistency-diff"})
    res_diff = run_benchmark(cfg_diff, backend=ConsistencyBackend(diverge_second=True), console=Console(quiet=True))
    row_diff = {r["draft_n_max"]: r for r in res_diff.summary_rows}[4]
    assert row_diff["output_exact_match_rate"] == 0.5
    assert row_diff["output_mismatch_count"] == 1
    assert 0.5 < row_diff["mean_output_common_prefix_ratio"] < 1.0
    assert "Output consistency mismatch at temperature=0" in row_diff["verification_warnings"]
    spec_samples = [s for s in res_diff.sample_rows if s["draft_n_max"] == 4]
    assert [s["matches_baseline_output"] for s in spec_samples] == [True, False]

    # 3) Non-zero temperature -> consistency check skipped (no false warning).
    cfg_temp = cfg_match.model_copy(
        update={"run_id": "test-consistency-temp", "generation": GenerationConfig(temperature=0.7)}
    )
    res_temp = run_benchmark(cfg_temp, backend=ConsistencyBackend(diverge_second=True), console=Console(quiet=True))
    row_temp = {r["draft_n_max"]: r for r in res_temp.summary_rows}[4]
    assert row_temp["output_exact_match_rate"] is None
    assert row_temp["output_mismatch_count"] is None
    assert "Output consistency mismatch" not in row_temp["verification_warnings"]


def test_hf_token_is_never_serialized_or_repr_exposed(tmp_path: Path) -> None:
    from speculation_benchmark.config import ServerConfig

    secret = "hf_super_secret_token_123456"
    coding_path, _ = _make_local_suites(tmp_path)
    cfg = BenchmarkConfig(
        run_id="test-hf-token-no-serialize",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-mtp"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        server=ServerConfig(hf_token=secret),
        output=OutputConfig(output_dir=tmp_path / "out"),
    )

    # Still available at runtime for env / HfApi usage.
    assert cfg.server.hf_token == secret
    assert cfg.model_copy().server.hf_token == secret

    # Never leaked by model_dump / model_dump_json / repr / str.
    dumped = cfg.model_dump()
    assert "hf_token" not in dumped["server"]
    dumped_json_mode = cfg.model_dump(mode="json")
    assert "hf_token" not in dumped_json_mode["server"]
    dumped_json_str = cfg.model_dump_json()
    assert secret not in dumped_json_str
    assert "hf_token" not in json.loads(dumped_json_str)["server"]
    assert cfg.server.model_dump(include={"hf_token"}) == {}
    assert secret not in repr(cfg)
    assert secret not in str(cfg)
    assert secret not in repr(cfg.server)
    assert secret not in str(cfg.server)

    # Never written by to_yaml().
    import yaml

    yaml_path = tmp_path / "exported.yaml"
    cfg.to_yaml(yaml_path)
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert secret not in yaml_text
    assert "hf_token" not in yaml.safe_load(yaml_text)["server"]

    # Still accepted when loading from an input YAML, then omitted on re-export.
    input_yaml = tmp_path / "input.yaml"
    input_yaml.write_text(
        yaml_text.replace("server:\n", f"server:\n  hf_token: {secret}\n", 1),
        encoding="utf-8",
    )
    loaded = BenchmarkConfig.from_yaml(input_yaml)
    assert loaded.server.hf_token == secret
    assert "hf_token" not in loaded.model_dump(mode="json")["server"]

    # Never written into run_dir/config.json checkpoint during run_benchmark.
    result = run_benchmark(cfg, backend=FakeSpeculationBackend(), console=Console(quiet=True))
    config_json_path = result.output_dir / "config.json"
    assert config_json_path.exists()
    config_json_text = config_json_path.read_text(encoding="utf-8")
    assert secret not in config_json_text
    assert "hf_token" not in json.loads(config_json_text)["server"]


def test_hub_publishing_is_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from speculation_benchmark import publisher

    coding_path, _ = _make_local_suites(tmp_path)
    pushed_calls: list[tuple[str, str, bool]] = []

    def fake_push_to_hub(
        self: Dataset,
        repo_id: str,
        *,
        config_name: str,
        split: str,
        private: bool,
        commit_message: str,
    ) -> Any:
        pushed_calls.append((repo_id, config_name, private))
        return type("CommitInfo", (), {"commit_url": f"https://huggingface.co/datasets/{repo_id}/commit/abc"})()

    def fail_load_existing(repo_id: str, config_name: str) -> list[dict[str, Any]]:
        raise AssertionError("Should not query HF Hub when publishing is disabled")

    monkeypatch.setattr(Dataset, "push_to_hub", fake_push_to_hub)
    monkeypatch.setattr(publisher, "_try_load_existing_rows", fail_load_existing)

    # 1) Default OutputConfig (hf_dataset_repo=None, dry_run=False) saves locally only and does NOT push.
    cfg_default = BenchmarkConfig(
        run_id="test-opt-in-default",
        model=ModelSpec(model_repo="org/target:Q4_K_M", spec_type="draft-mtp"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out"),
    )
    res_default = run_benchmark(cfg_default, backend=FakeSpeculationBackend(), console=Console(quiet=True))
    assert res_default.hub_urls == {}
    assert pushed_calls == []
    assert (res_default.output_dir / "summary.parquet").exists()
    assert (res_default.output_dir / "samples.parquet").exists()

    # 2) Explicit hf_dataset_repo with dry_run=True still skips Hub push.
    cfg_dry = cfg_default.model_copy(
        update={
            "run_id": "test-opt-in-dry-run",
            "output": OutputConfig(output_dir=tmp_path / "out", hf_dataset_repo="org/bench", dry_run=True),
        }
    )
    res_dry = run_benchmark(cfg_dry, backend=FakeSpeculationBackend(), console=Console(quiet=True))
    assert res_dry.hub_urls == {}
    assert pushed_calls == []

    # 3) Explicit hf_dataset_repo with dry_run=False opts in to Hub push.
    monkeypatch.setattr(publisher, "_try_load_existing_rows", lambda repo_id, config_name: [])
    cfg_publish = cfg_default.model_copy(
        update={
            "run_id": "test-opt-in-publish",
            "output": OutputConfig(output_dir=tmp_path / "out", hf_dataset_repo="org/bench", private=True),
        }
    )
    res_publish = run_benchmark(cfg_publish, backend=FakeSpeculationBackend(), console=Console(quiet=True))
    assert pushed_calls == [("org/bench", "summary", True), ("org/bench", "samples", True)]
    assert set(res_publish.hub_urls.keys()) == {"summary", "samples"}


def test_runner_verifies_target_and_drafter_quantizations_and_flags_mismatches(tmp_path: Path) -> None:
    from speculation_benchmark.quant import LoadedModelQuantInfo
    from speculation_benchmark.publisher import build_datasets

    coding_path, _ = _make_local_suites(tmp_path)

    class VerifiedQuantBackend(FakeSpeculationBackend):
        def __init__(
            self,
            *,
            target_info: LoadedModelQuantInfo | None = None,
            draft_info: LoadedModelQuantInfo | None = None,
            detected_speculator_file: str | None = None,
        ) -> None:
            super().__init__(detected_speculator_file=detected_speculator_file)
            self._target_info = target_info
            self._draft_info = draft_info

        def detected_target_file(self) -> str | None:
            return self._target_info.file_name if self._target_info else None

        def target_quant_info(self) -> LoadedModelQuantInfo | None:
            return self._target_info

        def draft_quant_info(self) -> LoadedModelQuantInfo | None:
            return self._draft_info if self.current_draft_n > 0 else None

    # 1) Dynamic Q4_K_XL target verified against GGUF Q4_K_M + Q4_K_M drafter: no false mismatch.
    cfg_dynamic = BenchmarkConfig(
        run_id="test-verified-dynamic",
        model=ModelSpec(
            model_repo="meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL",
            spec_type="draft-dflash",
        ),
        draft_tokens=[0, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    res_dyn = run_benchmark(
        cfg_dynamic,
        backend=VerifiedQuantBackend(
            target_info=LoadedModelQuantInfo(
                file_name="Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf",
                verified_quant="Q4_K_M",
                verified_is_quantized=True,
                source="props+gguf",
            ),
            draft_info=LoadedModelQuantInfo(
                file_name="dflash-Muse-Glimmer-30B-Q4_K_M.gguf",
                verified_quant="Q4_K_M",
                verified_is_quantized=True,
                source="gguf",
            ),
            detected_speculator_file="dflash-Muse-Glimmer-30B-Q4_K_M.gguf",
        ),
        console=Console(quiet=True),
    )
    by_n = {row["draft_n_max"]: row for row in res_dyn.summary_rows}
    assert by_n[0]["model_file"] == "Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf"
    assert by_n[0]["model_quant"] == "Q4_K_XL"
    assert by_n[0]["model_quant_verified"] == "Q4_K_M"
    assert by_n[0]["model_quant_source"] == "props+gguf"
    assert by_n[0]["is_quantized"] is True
    assert by_n[0]["quant_verified"] is True
    # Baseline row backfilled with verified drafter metadata from draft_n_max=4.
    assert by_n[0]["speculator_quant"] == "Q4_K_M"
    assert by_n[0]["speculator_quant_verified"] == "Q4_K_M"
    assert by_n[0]["speculator_quant_source"] == "gguf"
    assert by_n[4]["quant_verified"] is True
    assert "quantization mismatch" not in by_n[4]["verification_warnings"].lower()
    assert "gguf header" not in by_n[4]["verification_warnings"].lower()

    # 2) Misleading filenames/tags: actual loaded target is BF16 and drafter is Q4_K_M despite Q8_0 claims.
    cfg_mismatch = BenchmarkConfig(
        run_id="test-verified-mismatch",
        model=ModelSpec(
            model_repo="org/target-GGUF:Q8_0",
            spec_type="draft-dflash",
        ),
        draft_tokens=[0, 4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    res_mis = run_benchmark(
        cfg_mismatch,
        backend=VerifiedQuantBackend(
            target_info=LoadedModelQuantInfo(
                file_name="target-misnamed-Q8_0.gguf",
                verified_quant="BF16",
                verified_is_quantized=False,
                source="props+gguf",
            ),
            draft_info=LoadedModelQuantInfo(
                file_name="dflash-misnamed-Q8_0.gguf",
                verified_quant="Q4_K_M",
                verified_is_quantized=True,
                source="gguf",
            ),
            detected_speculator_file="dflash-misnamed-Q8_0.gguf",
        ),
        console=Console(quiet=True),
    )
    mis_by_n = {row["draft_n_max"]: row for row in res_mis.summary_rows}
    for n in (0, 4):
        assert mis_by_n[n]["model_quant"] == "BF16"
        assert mis_by_n[n]["is_quantized"] is False
        assert mis_by_n[n]["model_quant_verified"] == "BF16"
        assert mis_by_n[n]["speculator_quant"] == "Q4_K_M"
        assert mis_by_n[n]["speculator_is_quantized"] is True
        assert mis_by_n[n]["speculator_quant_verified"] == "Q4_K_M"
    assert "Target quantization mismatch" in mis_by_n[0]["verification_warnings"]
    assert "Target quantization mismatch" in mis_by_n[4]["verification_warnings"]
    assert "Drafter quantization mismatch" in mis_by_n[4]["verification_warnings"]
    for srow in res_mis.sample_rows:
        assert srow["model_quant"] == "BF16"
        assert srow["is_quantized"] is False
        assert srow["speculator_quant"] == "Q4_K_M"
        assert srow["speculator_is_quantized"] is True

    summary_ds, samples_ds = build_datasets(res_mis.summary_rows, res_mis.sample_rows)
    assert len(summary_ds) == 2 and len(samples_ds) == 2

    # 3) No quant in repo or filenames -> filled cleanly from runtime/GGUF verification with no warning.
    cfg_unlabeled = BenchmarkConfig(
        run_id="test-verified-unlabeled",
        model=ModelSpec(model_repo="org/custom-model", spec_type="draft-dflash"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    res_unlabeled = run_benchmark(
        cfg_unlabeled,
        backend=VerifiedQuantBackend(
            target_info=LoadedModelQuantInfo(
                file_name="weights.gguf",
                verified_quant="Q6_K",
                verified_is_quantized=True,
                source="props+gguf",
            ),
            draft_info=LoadedModelQuantInfo(
                file_name="dflash-weights.gguf",
                verified_quant="BF16",
                verified_is_quantized=False,
                source="gguf",
            ),
            detected_speculator_file="dflash-weights.gguf",
        ),
        console=Console(quiet=True),
    )
    u_row = res_unlabeled.summary_rows[0]
    assert u_row["model_file"] == "weights.gguf"
    assert u_row["model_quant"] == "Q6_K"
    assert u_row["is_quantized"] is True
    assert u_row["speculator_file"] == "dflash-weights.gguf"
    assert u_row["speculator_quant"] == "BF16"
    assert u_row["speculator_is_quantized"] is False
    assert u_row["quant_verified"] is True
    assert u_row["verification_warnings"] == ""

    # 4) Bundled in-file MTP where MTP head tensors are BF16 inside a Q4_K_M target GGUF.
    cfg_mtp = BenchmarkConfig(
        run_id="test-verified-bundled-mtp",
        model=ModelSpec(model_repo="org/qwen-mtp-GGUF:Q4_K_M", spec_type="draft-mtp"),
        draft_tokens=[4],
        suites=[SuiteSpec(capability="coding", source=str(coding_path), limit=1)],
        output=OutputConfig(output_dir=tmp_path / "out", dry_run=True),
    )
    res_mtp = run_benchmark(
        cfg_mtp,
        backend=VerifiedQuantBackend(
            target_info=LoadedModelQuantInfo(
                file_name="Qwen-MTP-Q4_K_M.gguf",
                verified_quant="Q4_K_M",
                verified_is_quantized=True,
                source="props+gguf",
            ),
            draft_info=LoadedModelQuantInfo(
                file_name="Qwen-MTP-Q4_K_M.gguf",
                verified_quant="BF16",
                verified_is_quantized=False,
                source="target_gguf_mtp",
            ),
        ),
        console=Console(quiet=True),
    )
    mtp_row = res_mtp.summary_rows[0]
    assert mtp_row["model_quant"] == "Q4_K_M"
    assert mtp_row["is_quantized"] is True
    assert mtp_row["speculator_quant"] == "BF16"
    assert mtp_row["speculator_is_quantized"] is False
    assert mtp_row["speculator_quant_verified"] == "BF16"
    assert mtp_row["speculator_quant_source"] == "target_gguf_mtp"
    assert mtp_row["quant_verified"] is True
    assert mtp_row["verification_warnings"] == ""









