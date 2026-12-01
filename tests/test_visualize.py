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
            "mean_vs_pooled_tps",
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
    assert (out_dir / "mean_vs_pooled_tps.png").exists()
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

