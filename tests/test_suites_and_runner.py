from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset
from PIL import Image
import pytest
from rich.console import Console

from speculation_benchmark.backends.base import CompletionResponse, CompletionTimings
from speculation_benchmark.config import (
    BenchmarkConfig,
    GenerationConfig,
    ModelSpec,
    OutputConfig,
    SuiteSpec,
)
from speculation_benchmark.publisher import build_datasets, merge_rows_dedup
from speculation_benchmark.runner import run_benchmark
from speculation_benchmark.suites.loaders import load_suite


class FakeSpeculationBackend:
    """In-memory mock backend returning deterministic draft acceptance curves per capability."""

    def __init__(
        self,
        max_effective_draft: int | None = None,
        detected_speculator_file: str | None = None,
    ) -> None:
        self.started_draft_ns: list[int] = []
        self.current_draft_n: int = 0
        self.stop_calls: int = 0
        self.max_effective_draft = max_effective_draft
        self._detected_speculator_file = detected_speculator_file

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

    def complete(
        self,
        messages: list[dict[str, Any]],
        generation: GenerationConfig,
    ) -> CompletionResponse:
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
                    draft_n=0,
                    draft_n_accepted=0,
                    prompt_ms=20.0,
                    predicted_ms=1000.0,
                    prompt_per_second=2500.0,
                    predicted_per_second=50.0,
                ),
            )

        # Simulate higher acceptance on coding than multimodal, decaying with draft_n_max.
        base_rate = 0.85 if not is_mm else 0.65
        rate = max(0.2, base_rate - 0.03 * self.current_draft_n)
        draft_n = 100
        accepted = round(draft_n * rate)
        speedup = 1.0 + (accepted / draft_n) * 0.8

        return CompletionResponse(
            content="speculative response",
            finish_reason="stop",
            latency_s=1.0 / speedup,
            timings=CompletionTimings(
                prompt_n=50,
                predicted_n=100,
                draft_n=draft_n,
                draft_n_accepted=accepted,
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


def test_draft_token_presets() -> None:
    default_cfg = BenchmarkConfig(model=ModelSpec(model_repo="org/m:Q4_K_M"))
    assert default_cfg.draft_tokens == [0, 4, 8, 12]

    spec_only_cfg = BenchmarkConfig.model_validate(
        {"model": {"model_repo": "org/m:Q4_K_M"}, "draft_tokens": "spec-only"}
    )
    assert spec_only_cfg.draft_tokens == [4, 8, 12]

    fine_cfg = BenchmarkConfig.model_validate(
        {"model": {"model_repo": "org/m:Q4_K_M"}, "draft_tokens": "fine"}
    )
    assert fine_cfg.draft_tokens == [0, 1, 2, 4, 8, 12, 16]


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
    from speculation_benchmark.cli import parse_suite_specs

    specs = parse_suite_specs(["coding", "knowledge_work", "custom=suites/coding_smoke.jsonl"], limit=10)
    assert [(s.capability, s.source, s.limit) for s in specs] == [
        ("coding", "preset:coding", 10),
        ("knowledge_work", "preset:knowledge-work", 10),
        ("custom", "suites/coding_smoke.jsonl", 10),
    ]
    assert OutputConfig().hf_dataset_repo == "merve/drafter-bench"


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






