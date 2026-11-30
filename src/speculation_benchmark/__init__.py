"""Speculative decoding benchmark tool for llama.cpp on DGX Spark."""

from speculation_benchmark.config import (
    DEFAULT_DRAFT_TOKENS,
    DRAFT_TOKEN_PRESETS,
    BenchmarkConfig,
    GenerationConfig,
    ModelSpec,
    OutputConfig,
    ServerConfig,
    SuiteSpec,
    resolve_draft_tokens,
)
from speculation_benchmark.hf_jobs import HFJobOptions, build_hf_jobs_command, submit_hf_job
from speculation_benchmark.runner import BenchmarkRunResult, run_benchmark
from speculation_benchmark.visualize import generate_visualizations, load_summary_rows

__all__ = [
    "BenchmarkConfig",
    "BenchmarkRunResult",
    "DEFAULT_DRAFT_TOKENS",
    "DRAFT_TOKEN_PRESETS",
    "GenerationConfig",
    "HFJobOptions",
    "ModelSpec",
    "OutputConfig",
    "ServerConfig",
    "SuiteSpec",
    "build_hf_jobs_command",
    "generate_visualizations",
    "load_summary_rows",
    "resolve_draft_tokens",
    "run_benchmark",
    "submit_hf_job",
]
