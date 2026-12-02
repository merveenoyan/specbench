# AGENTS.md

Technical reference and invariants for working on `speculation-benchmark`.

## Architecture Overview

- `src/speculation_benchmark/config.py`: Pydantic config models (`ModelSpec`, `ServerConfig`, `SuiteSpec`, `GenerationConfig`, `OutputConfig`, `BenchmarkConfig`), automatic per-`spec_type` draft-token sweep selection (`recommended_draft_tokens`, `resolve_draft_tokens`; `draft_tokens=None` triggers auto-selection), and quant label extraction/classification (`extract_quant_label`, `is_quantized_label`).
- `src/speculation_benchmark/quant.py`: GGUF header & 2D+ weight tensor inspector built on the official `gguf` (`ggml-org/llama.cpp`) library (`inspect_gguf_file`, `GGUFQuantInfo`), `llama_ftype` / `llama_ftype_name` canonicalization (`normalize_llama_ftype_name`), dynamic/alias compatibility (`quant_labels_compatible`), and runtime verification resolver (`resolve_verified_quant`).
- `src/speculation_benchmark/backends/base.py`: `SpeculationBackend` protocol (`start`, `complete`, `stop`, `gpu_memory_peak_mib`, `effective_draft_n_max`, `runtime_metadata`) designed so Hugging Face Jobs or remote backends can drop in without changing the runner or publisher.
- `src/speculation_benchmark/backends/llamacpp.py`: `LlamaCppServerBackend` managing local `llama serve` (or `llama-server`), building current `llama.cpp` CLI invocations, polling `/health`, streaming logs to detect block-size clamping, sampling GPU memory via `nvidia-smi`, and parsing `/v1/chat/completions` `timings`.
- `src/speculation_benchmark/suites/`: Normalized `BenchmarkSample` + OpenAI multimodal image base64 encoding (`base.py`) and pluggable loaders (`loaders.py`) for local JSONL/JSON, generic `hf:<repo>`, `ArtificialAnalysis/AA-Briefcase-Lite`, and built-in presets.
- `src/speculation_benchmark/runner.py`: Draft-token sweep orchestrator, per-step JSON checkpointing, summary aggregation, baseline speedup + extra GPU memory delta computation, and Rich table rendering.
- `src/speculation_benchmark/publisher.py`: Explicit Arrow/HF `Features` (`SUMMARY_FEATURES`, `SAMPLES_FEATURES`), local Parquet export, and deduplicating append push to Hugging Face Hub (`summary` and `samples` configs).
- `src/speculation_benchmark/visualize.py`: Styled editorial chart generator (`dark` default and `light` theme, 240 DPI PNG / SVG) producing `dashboard`, `acceptance_rate`, `throughput_speedup`, and `memory_overhead` from local runs or HF Hub datasets.
- `src/speculation_benchmark/hf_jobs.py`: Hugging Face Jobs cloud launcher (`HFJobOptions`, `build_hf_jobs_command`, `bundle_local_package`, `submit_hf_job`) invoking `hf jobs run` on `ghcr.io/ggml-org/llama.cpp:server-cuda` with `/app/llama-server` and `--secrets HF_TOKEN`.
- `src/speculation_benchmark/cli.py`: Typer CLI (`specbench run`, `specbench hf-job`, `specbench plot`, `specbench list-presets`, `specbench inspect-suite`).

## Critical `llama.cpp` Invariants

Keep these aligned with upstream `ggml-org/llama.cpp` (`common/arg.cpp`, `common/download.cpp`, `common/speculative.cpp`, `tools/server/`):

1. **Current speculative flags only**: Legacy `--draft`, `--draft-n`, `--draft-max`, `--draft-min`, and `--draft-n-min` were removed in `llama.cpp`. Always use:
   - Draft speculators (`draft-simple`, `draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dflash2`, `draft-dspark`): `--spec-draft-n-max`, `--spec-draft-n-min`, `--spec-draft-p-min`, `-hfd` / `--spec-draft-hf`, `-md` / `--spec-draft-model`, `--spec-type`.
   - N-gram speculators: `--spec-ngram-mod-n-max` / `--spec-ngram-*-size-m`.
2. **`--spec-type` is mandatory**: `params.speculative.types` defaults to `none` in `llama.cpp`. `ModelSpec.resolved_spec_type` defaults to `draft-mtp` for bundled single-repo specs and `draft-simple` when `speculator_repo` or `speculator_file` is given.
3. **Sidecar auto-discovery & quantization verification in `-hf`**: Upstream `llama.cpp` (`common/download.cpp`) automatically discovers `mmproj`, `mtp-`, `dflash-`, `eagle3-`, and `dspark-` sidecars from `-hf <repo>[:quant]` when `--spec-type` matches. Only pass `-hfd <model_repo_base> -md <speculator_file>` when `--speculator-file` is explicitly provided (strip `:quant` from `-hfd`). At startup, `LlamaCppServerBackend` verifies actual loaded target and drafter quantizations via `GET /props` (`model_path`, `model_ftype`, with `GET /v1/models` fallback), direct GGUF header + 2D+ weight tensor inspection (including MTP head tensors for bundled `draft-mtp`), and `llama_model_loader` logs rather than relying solely on filename inference — backfilling earlier sweep rows (such as `draft_n_max=0`) and flagging mismatches in `verification_warnings`.
4. **Restart server per `draft_n_max`**: Per-request `speculative.n_max` is disabled (`#if 0` in `tools/server/server-schema.cpp`), so each sweep value must restart `llama serve`.
5. **`--jinja` is enabled by default** in `llama serve`; do not expose a redundant `--jinja` CLI flag.
6. **Speculator draft-length clamping (`common/speculative.cpp`)**:
   - `draft-dflash` clamps `--spec-draft-n-max` to `dflash.block_size - 1` and logs `block_size=<B>` and `-- clamping to <N>`.
   - Multi-head chained `draft-mtp` (`n_mtp_layers > 1` with separate draft context) clamps to `n_mtp_layers`.
   - `ngram-cache` is hardcoded to `n_draft = 8`.
   - `LlamaCppServerBackend` parses incoming log lines continuously in `_pump_logs` (not just the ring buffer tail) and exposes `effective_draft_n_max()`.
7. **DGX Spark (GB10 unified memory)**:
   - `nvidia-smi --query-gpu=memory.total` returns `[N/A]` and `/proc/<pid>/status` `VmRSS` only reflects host RAM.
   - `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits` accurately reports per-PID CUDA memory on GB10; sum across the `llama serve` process group (`_pids_in_process_group`).
   - Run `llama version` with `CUDA_VISIBLE_DEVICES=""` so version probing never fails when GPU memory is full.

## Dataset Schema Contract

`publisher.py` enforces explicit `datasets.Features` so nullable `float64`/`bool` columns (`speedup_vs_baseline`, `speculator_extra_gpu_memory_mib`, `acceptance_rate`, `is_quantized`) never degenerate to Arrow `null` type when a sweep omits `0` or omits `:quant`.

- Always keep `runner.py` row keys and `publisher.py` `SUMMARY_FEATURES` / `SAMPLES_FEATURES` strictly in sync.
- Hub publishing is opt-in: `OutputConfig.hf_dataset_repo` defaults to `None` (local-only unless explicitly set via `--hf-dataset` or YAML config with `dry_run=False`).
- `ServerConfig.hf_token` is excluded from serialization and repr (`exclude=True, repr=False`) so tokens are never written to `config.json` or `to_yaml()`.
- Incremental append deduplicates on:
  - `summary`: `(run_id, capability, draft_n_max)`
  - `samples`: `(run_id, capability, draft_n_max, sample_id)`

## Development & Verification

```bash
cd /home/merve/Desktop/specbench
uv sync
uv run pytest -v
uv run specbench list-presets
uv run specbench inspect-suite preset:smoke-coding --capability coding
```

- Keep all unit tests offline and deterministic (mock `llama-server` HTTP or `FakeSpeculationBackend` and mock `hf_hub_download` where needed).
- Do not make network calls or launch real GPU models inside `pytest`.
