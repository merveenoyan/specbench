from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, Field, field_validator


_UNQUANTIZED_LABELS = {"F32", "FP32", "F16", "FP16", "BF16"}
_GGUF_QUANT_RE = re.compile(
    r"(?:^|[._-])("
    r"(?:UD-)?(?:IQ[1-4]_[A-Z0-9]+|Q[1-8]_[A-Z0-9]+(?:_[A-Z0-9]+)?|TQ[12]_[0-9]+)"
    r"|MXFP4(?:_[A-Z0-9]+)?"
    r"|NVFP4(?:_[A-Z0-9]+)?"
    r"|FP8(?:_[A-Z0-9]+)?|F8_E4M3"
    r"|BF16|FP16|F16|FP32|F32"
    r")(?:[._-]|$)",
    re.IGNORECASE,
)
_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-\d{5}\.gguf$", re.IGNORECASE)

# Sidecar GGUF filename prefixes auto-discovered by llama.cpp (common/download.cpp) per --spec-type.
SPEC_TYPE_SIDECAR_PREFIXES: dict[str, tuple[str, ...]] = {
    "draft-dflash": ("dflash-",),
    "draft-dflash2": ("dflash2-", "dflash-"),
    "draft-mtp": ("mtp-",),
    "draft-eagle3": ("eagle3-",),
    "draft-dspark": ("dspark-",),
    "draft-lilicorr": ("lilicorr-", "dflash-"),
}
_SIDECAR_FALLBACK_QUANTS: tuple[str, ...] = ("Q8_0", "BF16", "F16", "FP16", "Q4_K_M")


def sidecar_prefixes_for_spec_type(spec_type: str | None) -> tuple[str, ...]:
    """Return ordered sidecar GGUF filename prefixes for a llama.cpp `--spec-type` string."""
    if not spec_type:
        return ()
    prefixes: list[str] = []
    for part in spec_type.split(","):
        key = part.strip().lower()
        for prefix in SPEC_TYPE_SIDECAR_PREFIXES.get(key, ()):
            if prefix not in prefixes:
                prefixes.append(prefix)
    return tuple(prefixes)


def select_hf_sidecar_file(
    repo_files: Iterable[str],
    spec_type: str | None,
    preferred_quant: str | None = None,
) -> str | None:
    """Mirror llama.cpp's sidecar auto-discovery for a HF repo file list and `--spec-type`."""
    prefixes = sidecar_prefixes_for_spec_type(spec_type)
    if not prefixes:
        return None

    for prefix in prefixes:
        candidates: list[str] = []
        for path_str in repo_files:
            name = Path(path_str).name
            lower = name.lower()
            if not lower.endswith(".gguf"):
                continue
            if not lower.startswith(prefix):
                continue
            shard_match = _SPLIT_SHARD_RE.search(name)
            if shard_match and shard_match.group(1) != "00001":
                continue
            candidates.append(path_str)

        if not candidates:
            continue
        if len(candidates) == 1:
            return candidates[0]

        if preferred_quant:
            wanted = preferred_quant.strip().upper()
            for candidate in sorted(candidates):
                q = extract_quant_label(None, candidate)
                if q and q.upper() == wanted:
                    return candidate

        for fallback_q in _SIDECAR_FALLBACK_QUANTS:
            for candidate in sorted(candidates):
                q = extract_quant_label(None, candidate)
                if q and q.upper() == fallback_q:
                    return candidate

        return sorted(candidates)[0]

    return None


def extract_quant_label(repo: str | None, filename: str | None = None) -> str | None:
    """Extract a quant label (e.g. 'UD-Q4_K_M', 'Q8_0', 'BF16') from `repo[:quant]` or GGUF filename."""
    if repo and ":" in repo:
        tag = repo.rsplit(":", 1)[1].strip()
        if tag:
            return tag
    if filename:
        stem = Path(filename).stem
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        match = _GGUF_QUANT_RE.search(stem)
        if match:
            return match.group(1).upper()
    return None


def is_quantized_label(quant: str | None) -> bool | None:
    """Return False for full/half float (F32/F16/BF16), True for quantized labels, None if unknown."""
    if not quant:
        return None
    normalized = quant.strip().upper()
    if not normalized:
        return None
    return normalized not in _UNQUANTIZED_LABELS


def resolve_draft_tokens(value: str | list[int] | tuple[int, ...] | None) -> list[int] | None:
    """Parse explicit draft-token counts from a comma-separated string or integer sequence.

    Returns `None` when omitted/blank so the runner selects a method- and model-aware sweep.
    """
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            values = [int(part.strip()) for part in stripped.split(",") if part.strip()]
        except ValueError as exc:
            raise ValueError(
                f"Invalid draft_tokens value {value!r}. Expected comma-separated non-negative integers "
                "(e.g. '0,3,7,15'), or omit draft_tokens for automatic spec-type selection."
            ) from exc
        if not values:
            return None
        return list(dict.fromkeys(values))
    return list(dict.fromkeys(int(v) for v in value))


def _dflash_recommended_tokens(block_size: int | None) -> list[int]:
    """Return up to 4 draft lengths `[0, ..., block_size - 1]` suited to a DFlash block size."""
    bs = 16 if block_size is None or block_size < 2 else int(block_size)
    max_n = bs - 1
    if max_n <= 3:
        return list(range(0, max_n + 1))
    if max_n == 7:
        return [0, 3, 5, 7]
    if max_n == 15:
        return [0, 3, 7, 15]
    if max_n == 31:
        return [0, 7, 15, 31]

    if max_n >= 11:
        p1 = max(1, (max_n + 1) // 4 - 1)
        p2 = max(p1 + 1, (max_n + 1) // 2 - 1)
    else:
        p1 = max(1, round(max_n / 3))
        p2 = max(p1 + 1, round(2 * max_n / 3))
    if p2 >= max_n:
        p2 = max_n - 1
    if p1 >= p2:
        p1 = max(1, p2 - 1)
    return list(dict.fromkeys([0, p1, p2, max_n]))


def recommended_draft_tokens(
    spec_type: str | None,
    *,
    block_size: int | None = None,
    n_mtp_layers: int | None = None,
    chained_mtp: bool = False,
) -> list[int]:
    """Return the recommended 4-point (or capped) draft-token sweep for a `--spec-type` and model config."""
    primary = ""
    if spec_type:
        for part in spec_type.split(","):
            key = part.strip().lower()
            if key and key != "none":
                primary = key
                break

    if primary in {"draft-dflash", "draft-dflash2", "draft-lilicorr"}:
        return _dflash_recommended_tokens(block_size)

    if primary == "draft-mtp":
        if chained_mtp and n_mtp_layers is not None and n_mtp_layers >= 1:
            max_n = int(n_mtp_layers)
            if max_n <= 3:
                return list(range(0, max_n + 1))
            if max_n == 4:
                return [0, 1, 2, 4]
            mid = max(2, max_n // 2)
            return list(dict.fromkeys([0, 1, mid, max_n]))
        return [0, 1, 2, 4]

    if primary in {"draft-eagle3", "draft-simple", "draft-dspark"}:
        return [0, 3, 5, 7]

    if primary in {"ngram-mod", "ngram-simple", "ngram-map-k", "ngram-map-k4v"}:
        return [0, 16, 32, 64]

    if primary == "ngram-cache":
        return [0, 8]

    return [0, 3, 5, 7]


def _default_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{uuid4().hex[:8]}"


class ModelSpec(BaseModel):
    """Model and speculator specification supporting both single-repo and dual-repo HF setups.

    - Single-repo bundled speculator (e.g. MTP bundled in HF repo):
      set `model_repo="org/model-gguf:Q4_K_M"` and leave `speculator_repo=None`.
    - Single-repo with explicit draft GGUF in the same repo:
      set `model_repo="org/model-gguf:Q4_K_M"` and `speculator_file="draft-Q8_0.gguf"`.
    - Dual-repo (main model + separate speculator HF repo):
      set both `model_repo` and `speculator_repo` (with optional `speculator_file` / `spec_type`).
    """

    model_repo: str = Field(
        ...,
        description="Hugging Face repo for the target model, optionally with :quant (e.g. org/repo:Q4_K_M).",
    )
    model_file: str | None = Field(
        default=None,
        description="Optional explicit GGUF filename inside model_repo (--hf-file).",
    )
    speculator_repo: str | None = Field(
        default=None,
        description="Optional separate Hugging Face repo for the speculator/draft model (--spec-draft-hf).",
    )
    speculator_file: str | None = Field(
        default=None,
        description="Optional explicit GGUF filename for the speculator/draft model (--spec-draft-model).",
    )
    spec_type: str | None = Field(
        default=None,
        description=(
            "llama.cpp --spec-type (draft-simple, draft-eagle3, draft-dflash, draft-mtp, "
            "ngram-mod, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-cache). "
            "If omitted, defaults to 'draft-mtp' for single-repo bundled speculators and "
            "'draft-simple' when speculator_repo or speculator_file is provided "
            "(llama.cpp defaults --spec-type to 'none' unless explicitly passed)."
        ),
    )
    mmproj: str | None = Field(
        default=None,
        description="Optional local path or URL for mmproj override. By default llama serve auto-discovers mmproj from model_repo.",
    )
    no_mmproj: bool = Field(
        default=False,
        description="Pass --no-mmproj to disable multimodal projector auto-download/loading.",
    )
    model_quant: str | None = Field(
        default=None,
        description="Optional quant label override (auto-inferred from model_repo ':quant' or model_file).",
    )
    speculator_quant: str | None = Field(
        default=None,
        description=(
            "Optional speculator quant label override. When omitted, auto-detected from "
            "the speculator GGUF loaded/discovered by llama.cpp for --spec-type (or from "
            "speculator_repo/speculator_file), falling back to model_quant for in-file bundled MTP."
        ),
    )

    @property
    def model_repo_base(self) -> str:
        """Target model HF repo ID with any trailing `:quant` tag stripped."""
        return self.model_repo.rsplit(":", 1)[0] if ":" in self.model_repo else self.model_repo

    @property
    def speculator_mode(self) -> Literal["separate_repo", "same_repo_file", "bundled"]:
        if self.speculator_repo:
            return "separate_repo"
        if self.speculator_file:
            return "same_repo_file"
        return "bundled"

    @property
    def effective_speculator_repo(self) -> str:
        return self.speculator_repo or self.model_repo_base

    @property
    def resolved_spec_type(self) -> str:
        if self.spec_type:
            return self.spec_type
        if self.speculator_repo or self.speculator_file:
            return "draft-simple"
        return "draft-mtp"

    @property
    def resolved_model_quant(self) -> str | None:
        return self.model_quant or extract_quant_label(self.model_repo, self.model_file)

    @property
    def is_quantized(self) -> bool | None:
        return is_quantized_label(self.resolved_model_quant)

    @property
    def has_draft_speculator(self) -> bool:
        """Return True when resolved_spec_type includes a draft-model speculator (not pure n-gram)."""
        spec_types = [t.strip() for t in self.resolved_spec_type.split(",") if t.strip()]
        return not spec_types or any(t.startswith("draft-") for t in spec_types)

    def resolve_model_file(self, detected_file: str | None = None) -> str:
        """Return explicit `model_file` or a runtime-detected loaded target GGUF filename."""
        return self.model_file or detected_file or ""

    def resolve_speculator_file(self, detected_file: str | None = None) -> str:
        """Return explicit `speculator_file` or an auto-detected sidecar/draft filename."""
        return self.speculator_file or detected_file or ""

    def resolve_speculator_quant(self, detected_file: str | None = None) -> str | None:
        """Resolve speculator quant, preferring explicit overrides, then auto-detected file."""
        if self.speculator_quant:
            return self.speculator_quant
        if self.speculator_repo or self.speculator_file:
            return (
                extract_quant_label(self.speculator_repo, self.speculator_file)
                or extract_quant_label(None, detected_file)
            )
        if detected_file:
            detected_quant = extract_quant_label(None, detected_file)
            if detected_quant:
                return detected_quant
        spec_types = [t.strip() for t in self.resolved_spec_type.split(",") if t.strip()]
        if spec_types and not any(t.startswith("draft-") for t in spec_types):
            return None
        return self.resolved_model_quant

    @property
    def resolved_speculator_quant(self) -> str | None:
        return self.resolve_speculator_quant()

    @property
    def speculator_is_quantized(self) -> bool | None:
        return is_quantized_label(self.resolved_speculator_quant)


class ServerConfig(BaseModel):
    """Configuration for launching local `llama serve` (or `llama-server`)."""

    llama_cmd: list[str] = Field(
        default_factory=lambda: ["llama", "serve"],
        description="Base command to start llama.cpp server (e.g. ['llama', 'serve'] or ['/path/to/llama-server']).",
    )
    host: str = "127.0.0.1"
    port: int = Field(
        default=8090,
        ge=0,
        le=65535,
        description="Port to bind llama serve to. Use 0 to auto-select a free local port.",
    )
    ctx_size: int | None = Field(default=8192, ge=0)
    n_gpu_layers: str | None = Field(
        default="all",
        description="Passed to -ngl ('all', 'auto', or integer string).",
    )
    flash_attn: str | None = Field(
        default="on",
        description="Passed to --flash-attn ('on', 'off', 'auto', or None to omit).",
    )
    parallel: int = Field(default=1, ge=1)
    cache_prompt: bool = Field(
        default=False,
        description=(
            "Whether to allow llama-server prompt/KV caching across requests. "
            "Disabled by default (--no-cache-prompt and cache_prompt=false per request) "
            "to prevent unintended KV cache reuse between benchmark samples."
        ),
    )
    draft_n_min: int | None = Field(default=None, ge=0)
    draft_p_min: float | None = Field(default=None, ge=0.0, le=1.0)
    extra_args: list[str] = Field(
        default_factory=list,
        description="Additional raw CLI flags passed through to llama serve.",
    )
    startup_timeout_s: float = Field(default=600.0, gt=0)
    request_timeout_s: float = Field(default=300.0, gt=0)
    hf_token: str | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Optional HF token passed via HF_TOKEN env var to llama serve (never serialized).",
    )


class SuiteSpec(BaseModel):
    """Defines one capability benchmark suite (curated JSONL or Hugging Face dataset)."""

    capability: str = Field(..., description="Capability label, e.g. 'coding' or 'multimodal'.")
    source: str = Field(
        ...,
        description=(
            "Suite source: local .jsonl/.json path, 'preset:<name>', or 'hf:<repo_id>'."
        ),
    )
    hf_config: str | None = Field(default=None, description="Optional HF dataset config/subset name.")
    hf_split: str | None = Field(default=None, description="Optional HF dataset split (auto-picks test/validation/train when omitted).")
    limit: int | None = Field(default=20, ge=1, description="Maximum number of samples to evaluate.")
    prompt_column: str | None = Field(default=None, description="Override prompt column name for generic HF datasets.")
    image_columns: list[str] | None = Field(default=None, description="Override image column name(s) for generic HF datasets.")
    id_column: str | None = Field(default=None, description="Override sample ID column name for generic HF datasets.")
    system_prompt: str | None = Field(default=None, description="Optional system prompt prepended to every sample.")


class GenerationConfig(BaseModel):
    """Sampling and completion settings sent to /v1/chat/completions."""

    max_tokens: int = Field(default=2048, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    seed: int | None = 42
    extra_body: dict[str, Any] = Field(default_factory=dict)


class OutputConfig(BaseModel):
    """Local artifact and Hugging Face Hub dataset publishing settings."""

    output_dir: Path = Field(default=Path("results"))
    hf_dataset_repo: str | None = Field(
        default=None,
        description=(
            "Optional target Hugging Face dataset repo ID (e.g. '<user>/drafter-bench'). "
            "Hub publishing is opt-in: omit or set to None to save locally only."
        ),
    )
    private: bool = False
    append: bool = Field(
        default=True,
        description="When pushing to Hub, merge with existing summary/samples rows if the dataset repo already exists.",
    )
    dry_run: bool = Field(
        default=False,
        description="If True, save Parquet/JSON locally without pushing to Hugging Face Hub even when hf_dataset_repo is set.",
    )

    @field_validator("hf_dataset_repo", mode="before")
    @classmethod
    def _normalize_hf_dataset_repo(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @property
    def should_publish_to_hub(self) -> bool:
        """Return True only when a target HF dataset repo is explicitly configured and dry_run is False."""
        return bool(self.hf_dataset_repo) and not self.dry_run


class BenchmarkConfig(BaseModel):
    """Top-level configuration for a speculative decoding sweep."""

    run_id: str = Field(default_factory=_default_run_id)
    model: ModelSpec
    draft_tokens: list[int] | None = Field(
        default=None,
        description=(
            "Optional explicit draft token counts (--spec-draft-n-max / ngram n-max) to sweep. "
            "When omitted (None), specbench automatically selects a 4-value sweep tailored to "
            "`spec_type` and the model/drafter config (e.g. [0, 3, 7, 15] for block_size=16 DFlash). "
            "Include 0 for baseline speedup and extra GPU memory measurement."
        ),
    )
    suites: list[SuiteSpec] = Field(
        default_factory=lambda: [
            SuiteSpec(capability="coding", source="preset:coding", limit=20),
            SuiteSpec(capability="multimodal", source="preset:multimodal", limit=20),
        ]
    )
    server: ServerConfig = Field(default_factory=ServerConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    hardware_tag: str | None = Field(
        default=None,
        description="Optional hardware label recorded in dataset rows (auto-detected if omitted).",
    )
    backend_name: str = Field(default="llama.cpp")

    @field_validator("draft_tokens", mode="before")
    @classmethod
    def _coerce_draft_tokens(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            return resolve_draft_tokens(value)
        return value

    @field_validator("draft_tokens")
    @classmethod
    def _validate_draft_tokens(cls, values: list[int] | None) -> list[int] | None:
        if values is None:
            return None
        if not values:
            raise ValueError("draft_tokens must contain at least one non-negative integer.")
        deduped: list[int] = []
        for n in values:
            if n < 0:
                raise ValueError(f"draft_tokens values must be >= 0, got {n}.")
            if n not in deduped:
                deduped.append(n)
        return deduped

    @field_validator("suites")
    @classmethod
    def _validate_suites(cls, suites: list[SuiteSpec]) -> list[SuiteSpec]:
        if not suites:
            raise ValueError("At least one capability suite must be configured.")
        return suites

    @classmethod
    def from_yaml(cls, path: str | Path) -> BenchmarkConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def to_yaml(self, path: str | Path) -> None:
        data = self.model_dump(mode="json")
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
