# `specbench`

Benchmark **speculative decoding drafter parameters** in [`llama.cpp`](https://github.com/ggml-org/llama.cpp) across draft lengths and task domains, push results to Hugging Face Hub, and plot dashboards. Find the fastest setup for your hardware. specbench also picks draft lengths to search for based on the speculative decoder type and configuration.

https://github.com/user-attachments/assets/43c08a8e-29a5-46ff-8a32-92d078f5dd41

![Muse-Glimmer-30B speculative decoding benchmark dashboard](https://raw.githubusercontent.com/merveenoyan/specbench/main/assets/muse-glimmer-30b-dashboard.png)

## What It Measures

For every `(model, speculator, capability, draft_n_max)` run:

- **Acceptance rate** — pooled and per-sample token acceptance straight from `llama-server` timings.
- **Real speedup** — decode/prefill throughput (`tok/s`), latency, and `speedup_vs_baseline` vs. `draft_n_max = 0`.
- **Memory overhead** — peak GPU VRAM and extra memory added by the drafter (works on discrete NVIDIA GPUs and unified-memory systems like DGX Spark).
- **Effective draft length & verified quant metadata** — tracks requested vs. clamped `effective_draft_n_max` (e.g., DFlash block size) and verifies actual loaded target and drafter quantizations from `llama-server` `/props`, GGUF headers/tensors, and startup logs rather than relying solely on filenames.

## Installation

Requires **`llama.cpp`** (`llama serve` or `llama-server` on `PATH`) and **Python 3.11+**.

```bash
# Install from PyPI (provides the `specbench` CLI)
pip install specbench-cli

# Or install globally with uv
uv tool install specbench-cli

# Or run without installing
uvx --from specbench-cli specbench --help

# Needed for gated models or pushing results to Hugging Face Hub
hf auth login
```

<details>
<summary>Install from source (for development)</summary>

```bash
git clone https://github.com/merveenoyan/specbench.git
cd specbench
uv sync
uv run specbench --help
```

</details>

## Quick Start

### Single HF repo (auto-discovered drafter: DFlash, MTP, EAGLE-3, DSpark)

Modern `llama.cpp` automatically picks up `dflash-*`, `mtp-*`, `eagle3-*`, and `dspark-*` sidecar GGUFs from the same repo based on `--spec-type`:

```bash
# 1) Benchmark Q4_K_M with its matched Q4_K_M DFlash drafter
specbench run \
  -m meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M \
  --spec-type draft-dflash \
  --suite coding,multimodal,knowledge_work \
  --ctx-size 32768 \
  --max-tokens 2048 \
  --hf-dataset merve/drafter-bench

# 2) Benchmark Q4_K_XL reusing the same Q4_K_M DFlash drafter from the repo
specbench run \
  -m meta-models/Muse-Glimmer-30B-GGUF:Q4_K_XL \
  --spec-type draft-dflash \
  --suite coding,multimodal,knowledge_work \
  --ctx-size 32768 \
  --max-tokens 2048 \
  --hf-dataset merve/drafter-bench
```

> **Tips:** Hub publishing is opt-in — omit `--hf-dataset` to save locally under `results/` only (or pass `--dry-run` to skip pushing even when a config sets `hf_dataset_repo`). Pass `--no-mmproj` to skip loading the vision encoder for text-only suites, or `--speculator-file <file.gguf>` to pin a specific drafter.

### Separate target & drafter repos

```bash
specbench run \
  -m unsloth/Qwen3-32B-GGUF:Q4_K_M \
  -s unsloth/Qwen3-0.6B-GGUF:Q8_0 \
  --spec-type draft-simple \
  --suite coding,multimodal \
  --hf-dataset <your-username/drafter-bench>
```

### YAML config

```bash
specbench run --config config.example.yaml
```

## Prompt Suites

Select built-in suites with `--suite` (comma-separated or repeated; defaults to 20 samples via `--limit 20`):

| Flag | Dataset | Focus |
| --- | --- | --- |
| `coding` | [`ArtificialAnalysis/SWE-Atlas-QnA-AA`](https://huggingface.co/datasets/ArtificialAnalysis/SWE-Atlas-QnA-AA) | Software engineering Q&A (Go/Python/C/TS) |
| `multimodal` | [`MMMU/MMMU_Pro`](https://huggingface.co/datasets/MMMU/MMMU_Pro) | Image + question reasoning |
| `knowledge_work` | [`ArtificialAnalysis/AA-Briefcase-Lite`](https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite) | Long-context commercial due diligence |
| `coding=preset:livecodebench` | [`livecodebench/code_generation_lite`](https://huggingface.co/datasets/livecodebench/code_generation_lite) | Competitive coding (v6) |
| `coding=preset:smoke-coding` | Bundled offline smoke suite | Fast offline check (`preset:smoke-multimodal` also included) |

### Bring your own dataset

Point `--suite` at **any Hugging Face dataset** or **local `.jsonl`/`.json` file**. Splits (`test → validation → train`), prompt/image columns, and `messages`/`conversations` turn lists are auto-detected, and `llama-server` applies the model's own GGUF chat template:

```bash
# Zero-config HF dataset
specbench run -m <repo:quant> --suite math=hf:org/my-math-prompts

# Optional overrides for multi-config datasets or custom columns
specbench run -m <repo:quant> \
  --suite math="hf:openai/gsm8k?config=main&split=test&prompt_column=question"

# Local JSONL (supports optional "images": ["relative/path.png"])
specbench run -m <repo:quant> --suite coding=./my_prompts.jsonl
```

Preview any suite before launching a server:

```bash
specbench inspect-suite preset:coding --capability coding --limit 5
```

## Draft Token Sweeps

When `--draft-tokens` is omitted (`draft_tokens: null` in YAML), `specbench` automatically picks a 4-value sweep (always starting with `0` for baseline speedup and memory delta) tailored to `--spec-type` and the loaded model's GGUF metadata:

- **`draft-dflash` / `draft-dflash2`**: inspects `dflash.block_size` from the cached GGUF header (or runtime startup logs) and ends at `block_size - 1` (`block_size=16` → **`[0, 3, 7, 15]`**, `block_size=8` → **`[0, 3, 5, 7]`**, `block_size=32` → **`[0, 7, 15, 31]`**).
- **`draft-mtp`**: **`[0, 1, 2, 4]`** for standard 1-head / in-file MTP (capped at `nextn_predict_layers` for chained multi-head draft files).
- **`draft-eagle3` / `draft-simple` / `draft-dspark`**: **`[0, 3, 5, 7]`** (keeps verification batch `n_draft + 1` within `llama.cpp`'s `MMVQ_MAX_BATCH_SIZE = 8` fast path).
- **`ngram-mod` / `ngram-simple` / `ngram-map-k*`**: **`[0, 16, 32, 64]`** (and automatically lowers `--spec-ngram-mod-n-min` when `n_max < 48` so small sweeps aren't discarded).
- **`ngram-cache`**: **`[0, 8]`** (`llama.cpp` fixes `n_draft = 8`).

To override with an explicit sweep, pass comma-separated non-negative integers:

```bash
specbench run -m <repo:quant> --spec-type draft-dflash --draft-tokens 0,3,7,15
```

<details>
<summary>How <code>llama.cpp</code> block-size clamping is handled</summary>

Some speculators cap the maximum draft length internally:

- **DFlash (`draft-dflash`)** clamps to `dflash.block_size - 1` (e.g., `block_size=16` caps at `15`).
- **Chained multi-head MTP (`draft-mtp`)** clamps to `n_mtp_layers`.
- **`ngram-cache`** is fixed at `8` tokens.
- **Standalone draft (`draft-simple`) & EAGLE-3 (`draft-eagle3`)** accept arbitrary lengths.

When `llama.cpp` clamps a value, `specbench` logs a warning and records both `draft_n_max` (requested) and `effective_draft_n_max` (actual).

</details>

## Plotting Results

Generate the 2×2 dashboard (`dashboard.png`) plus standalone charts from local results (`results/`, one or more `results/<run_id>` folders, or `summary.parquet`/`summary.json`) or an optional HF Hub dataset:

```bash
# Plot all local runs under ./results (default)
specbench plot

# Plot a single local run or combine multiple local runs
specbench plot results/<run_id>
specbench plot results/<run_a> results/<run_b> --output-dir ./charts

# Or plot from a published HF Hub dataset
specbench plot merve/drafter-bench --model Muse-Glimmer --theme light --format svg --output-dir ./charts
```

## Cloud GPUs via Hugging Face Jobs

No local GPU (or want to compare L40S, A100, H200)? `specbench hf-job` runs the same benchmark on [Hugging Face Jobs](https://huggingface.co/docs/hub/en/jobs) using `ghcr.io/ggml-org/llama.cpp:server-cuda` and pushes results straight to your dataset:

```bash
specbench hf-job \
  --flavor l40sx1 \
  --timeout 2h \
  --detach \
  -m meta-models/Muse-Glimmer-30B-GGUF:Q4_K_M \
  --spec-type draft-dflash \
  --suite coding,multimodal,knowledge_work \
  --limit 15 \
  --ctx-size 32768 \
  --hf-dataset <your-username/drafter-bench>
```

Check hardware flavors with `hf jobs hardware`, preview commands with `--print-command`, and monitor runs with `hf jobs ps` / `hf jobs logs <job_id> --follow`.

## Dataset Output

Runs write local Parquet + JSON checkpoints to `results/<run_id>/` and, when `--hf-dataset` is provided, append to two HF dataset configs (`summary` and `samples`):

```python
from datasets import load_dataset

summary = load_dataset("merve/drafter-bench", "summary", split="train")
samples = load_dataset("merve/drafter-bench", "samples", split="train")
```

<details>
<summary>Full schema columns</summary>

- **`summary`** *(one row per run, capability, and `draft_n_max`)*: `run_id`, `timestamp_utc`, `backend`, `llama_version`, `hardware`, `model_repo`, `model_file`, `model_quant`, `model_quant_verified`, `model_quant_source`, `is_quantized`, `speculator_repo`, `speculator_file`, `speculator_quant`, `speculator_quant_verified`, `speculator_quant_source`, `speculator_is_quantized`, `quant_verified`, `speculator_mode`, `spec_type`, `active_spec_type`, `draft_n_max`, `effective_draft_n_max`, `silent_fallback`, `verification_warnings`, `capability`, `source_datasets`, `samples_total`, `samples_ok`, `samples_failed`, `total_prompt_tokens`, `total_predicted_tokens`, `total_draft_n`, `total_draft_n_accepted`, `acceptance_rate`, `mean_sample_acceptance_rate`, `avg_prompt_per_second`, `avg_predicted_per_second`, `avg_latency_s`, `speedup_vs_baseline`, `gpu_memory_peak_mib`, `speculator_extra_gpu_memory_mib`, `max_tokens`, `temperature`.
- **`samples`** *(one row per prompt)*: `draft_n`, `draft_n_accepted`, `acceptance_rate`, `prompt_tokens`, `predicted_tokens`, `prompt_per_second`, `predicted_per_second`, `latency_s`, `finish_reason`, `ok`, `error`, plus model/speculator/quant metadata.

</details>

## Custom `llama-server` & Tests

Point to a custom `llama-server` binary with `--llama-cmd /path/to/llama-server`, list presets with `specbench list-presets`, and run tests with:

```bash
uv run pytest -v
```
