from __future__ import annotations

import json
from pathlib import Path

from speculation_benchmark.visualize import generate_visualizations, load_summary_rows


def _sample_summary_rows() -> list[dict]:
    rows = []
    configs = [
        ("Muse-Glimmer-30B-GGUF:Q4_K_M", "Q4_K_M", 17200.0, 1650.0, 42.0, {"coding": 0.78, "knowledge_work": 0.67}),
        ("Muse-Glimmer-30B-GGUF:Q4_K_XL", "Q4_K_XL", 20100.0, 1680.0, 38.0, {"coding": 0.81, "knowledge_work": 0.70}),
    ]
    for model_repo, quant, base_mem, extra_mem, base_tps, base_acc_map in configs:
        for cap, base_acc in base_acc_map.items():
            for n in [0, 4, 8, 12]:
                if n == 0:
                    acc = None
                    tps = base_tps
                    spd = 1.0
                    mem = base_mem
                    extra = 0.0
                    spec_type = "none"
                else:
                    acc = max(0.30, base_acc - 0.018 * (n - 4))
                    spd = 1.0 + acc * (0.45 + 0.06 * n)
                    tps = base_tps * spd
                    mem = base_mem + extra_mem + 12.0 * n
                    extra = mem - base_mem
                    spec_type = "draft-dflash"
                mean_tps = tps
                pooled_tps = tps * (0.93 if cap == "knowledge_work" else 0.96)
                pooled_spd = 1.0 if n == 0 else spd * 0.98
                rows.append(
                    {
                        "run_id": f"run-{quant}-{cap}",
                        "timestamp_utc": "2026-11-29T23:00:00+00:00",
                        "backend": "llama.cpp",
                        "llama_version": "b10360",
                        "hardware": "NVIDIA GB10 (DGX Spark, aarch64)",
                        "model_repo": f"meta-models/{model_repo}",
                        "model_quant": quant,
                        "is_quantized": True,
                        "speculator_repo": "meta-models/Muse-Glimmer-30B-GGUF",
                        "speculator_quant": "Q4_K_M",
                        "speculator_is_quantized": True,
                        "speculator_mode": "bundled",
                        "spec_type": spec_type,
                        "draft_n_max": n,
                        "effective_draft_n_max": n,
                        "capability": cap,
                        "samples_total": 20 if cap == "coding" else 4,
                        "samples_ok": 20 if cap == "coding" else 4,
                        "samples_failed": 0,
                        "acceptance_rate": acc,
                        "avg_predicted_per_second": mean_tps,
                        "mean_tps": mean_tps,
                        "pooled_tps": pooled_tps,
                        "speedup_vs_baseline": spd,
                        "pooled_speedup_vs_baseline": pooled_spd,
                        "gpu_memory_peak_mib": mem,
                        "speculator_extra_gpu_memory_mib": extra,
                    }
                )
    return rows


def test_generate_visualizations_light_and_dark(tmp_path: Path) -> None:
    summary_json = tmp_path / "summary.json"
    summary_json.write_text(json.dumps(_sample_summary_rows(), indent=2), encoding="utf-8")

    rows = load_summary_rows(summary_json)
    assert len(rows) == 16

    for theme in ("light", "dark"):
        out_dir = tmp_path / f"charts_{theme}"
        saved = generate_visualizations(rows, out_dir, theme_name=theme, fmt="png")
        assert set(saved.keys()) == {
            "dashboard",
            "acceptance_rate",
            "throughput_speedup",
            "memory_overhead",
        }
        for path in saved.values():
            assert path.exists()
            assert path.stat().st_size > 10_000


def test_load_summary_rows_filters_by_model_and_capability(tmp_path: Path) -> None:
    summary_json = tmp_path / "summary.json"
    summary_json.write_text(json.dumps(_sample_summary_rows(), indent=2), encoding="utf-8")

    filtered = load_summary_rows(summary_json, model_filter="Q4_K_M", capabilities=["coding"])
    assert len(filtered) == 4
    assert all(r["model_quant"] == "Q4_K_M" and r["capability"] == "coding" for r in filtered)


def test_generate_visualizations_svg_and_missing_gpu_memory(tmp_path: Path) -> None:
    rows = _sample_summary_rows()[:4]
    for r in rows:
        r["gpu_memory_peak_mib"] = None
        r["speculator_extra_gpu_memory_mib"] = None

    saved = generate_visualizations(rows, tmp_path / "svg_out", theme_name="dark", fmt="svg")
    for path in saved.values():
        assert path.exists()
        assert path.suffix == ".svg"
        assert "<svg" in path.read_text(encoding="utf-8")


def test_cli_plot_command(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from speculation_benchmark.cli import app

    summary_json = tmp_path / "summary.json"
    summary_json.write_text(json.dumps(_sample_summary_rows(), indent=2), encoding="utf-8")
    out_dir = tmp_path / "cli_charts"

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["plot", str(summary_json), "--output-dir", str(out_dir), "--theme", "dark", "--format", "png"],
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "dashboard.png").exists()
    assert (out_dir / "acceptance_rate.png").exists()
    assert (out_dir / "throughput_speedup.png").exists()
    assert (out_dir / "memory_overhead.png").exists()


def test_generate_visualizations_legacy_rows_without_pooled_tps(tmp_path: Path) -> None:
    legacy_rows = [
        {
            k: v
            for k, v in r.items()
            if k not in {"mean_tps", "pooled_tps", "pooled_speedup_vs_baseline"}
        }
        for r in _sample_summary_rows()[:8]
    ]
    saved = generate_visualizations(legacy_rows, tmp_path / "legacy_charts", theme_name="dark", fmt="png")
    for path in saved.values():
        assert path.exists()
        assert path.stat().st_size > 10_000


def test_load_summary_rows_from_parent_results_dir_and_multiple_local_sources(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import datasets
    import pytest
    from datasets import Dataset

    def fail_hub_load(*args, **kwargs):
        raise AssertionError("Should not query HF Hub when loading local sources")

    monkeypatch.setattr(datasets, "load_dataset", fail_hub_load)

    all_rows = _sample_summary_rows()
    run_a_rows = [r for r in all_rows if r["model_quant"] == "Q4_K_M"]
    run_b_rows = [r for r in all_rows if r["model_quant"] == "Q4_K_XL"]

    results_root = tmp_path / "results"
    run_a_dir = results_root / "run-a"
    run_b_dir = results_root / "run-b"
    run_a_dir.mkdir(parents=True)
    run_b_dir.mkdir(parents=True)

    # run-a has both summary.parquet and summary.json -> parquet should be preferred without duplicating rows.
    Dataset.from_list(run_a_rows).to_parquet(str(run_a_dir / "summary.parquet"))
    (run_a_dir / "summary.json").write_text(json.dumps(run_a_rows), encoding="utf-8")
    # run-b has summary.json only.
    (run_b_dir / "summary.json").write_text(json.dumps(run_b_rows), encoding="utf-8")

    # 1) Loading parent results/ dir discovers and merges all child runs.
    merged = load_summary_rows(results_root)
    assert len(merged) == len(all_rows)
    assert {r["model_quant"] for r in merged} == {"Q4_K_M", "Q4_K_XL"}

    # 2) Loading multiple explicit local sources merges and deduplicates.
    combined = load_summary_rows([run_a_dir, run_b_dir, run_a_dir / "summary.json"])
    assert len(combined) == len(all_rows)

    # 3) Missing local paths raise FileNotFoundError instead of falling through to HF Hub.
    with pytest.raises(FileNotFoundError):
        load_summary_rows(tmp_path / "does_not_exist")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_summary_rows("results/missing-run")


def test_cli_plot_defaults_to_local_results_dir_and_supports_multiple_sources(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import datasets
    from typer.testing import CliRunner

    from speculation_benchmark.cli import app

    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Should not call HF Hub")),
    )

    all_rows = _sample_summary_rows()
    run_a_dir = tmp_path / "results" / "run-a"
    run_b_dir = tmp_path / "results" / "run-b"
    run_a_dir.mkdir(parents=True)
    run_b_dir.mkdir(parents=True)
    (run_a_dir / "summary.json").write_text(
        json.dumps([r for r in all_rows if r["model_quant"] == "Q4_K_M"]),
        encoding="utf-8",
    )
    (run_b_dir / "summary.json").write_text(
        json.dumps([r for r in all_rows if r["model_quant"] == "Q4_K_XL"]),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()

    # No args -> reads ./results and writes ./results/charts.
    res_default = runner.invoke(app, ["plot"])
    assert res_default.exit_code == 0, res_default.output
    assert (tmp_path / "results" / "charts" / "dashboard.png").exists()

    # Multiple explicit local run dirs -> combines them into --output-dir.
    multi_out = tmp_path / "multi_charts"
    res_multi = runner.invoke(
        app,
        ["plot", str(run_a_dir), str(run_b_dir), "--output-dir", str(multi_out)],
    )
    assert res_multi.exit_code == 0, res_multi.output
    assert (multi_out / "dashboard.png").exists()


