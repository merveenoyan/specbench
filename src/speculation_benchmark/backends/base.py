from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from speculation_benchmark.config import GenerationConfig
from speculation_benchmark.quant import LoadedModelQuantInfo


@dataclass
class CompletionTimings:
    """Timing and speculative decoding counters reported by the backend."""

    prompt_n: int = 0
    predicted_n: int = 0
    draft_n: int = 0
    draft_n_accepted: int = 0
    cache_n: int = 0
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    prompt_per_second: float | None = None
    predicted_per_second: float | None = None

    @property
    def acceptance_rate(self) -> float | None:
        if self.draft_n <= 0:
            return None
        return self.draft_n_accepted / self.draft_n


@dataclass
class SpeculationStatus:
    """Runtime verification report for a started backend sweep step."""

    requested_spec_type: str
    requested_draft_n_max: int
    effective_draft_n_max: int
    active_spec_types: list[str] = field(default_factory=list)
    auto_detected_spec_type: str | None = None
    loaded_target_path: str | None = None
    loaded_target_file: str | None = None
    loaded_draft_path: str | None = None
    loaded_draft_file: str | None = None
    target_quant_info: LoadedModelQuantInfo | None = None
    draft_quant_info: LoadedModelQuantInfo | None = None
    mtp_context_created: bool = False
    detected_block_size: int | None = None
    error_messages: list[str] = field(default_factory=list)
    startup_logs_observed: bool = False
    silent_fallback: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def effective_spec_type(self) -> str:
        if self.requested_draft_n_max == 0:
            return "none"
        if self.active_spec_types:
            return ",".join(self.active_spec_types)
        if self.silent_fallback:
            return "none"
        return self.requested_spec_type


@dataclass
class CompletionResponse:
    """Normalized completion response from a speculative decoding backend."""

    content: str
    finish_reason: str | None
    latency_s: float
    timings: CompletionTimings
    reasoning_content: str = ""
    raw_usage: dict[str, Any] = field(default_factory=dict)

    @property
    def full_output(self) -> str:
        """Full generated text including any reasoning trace, for exact consistency comparison."""
        if self.reasoning_content and self.content:
            return f"{self.reasoning_content}\n{self.content}"
        return self.content or self.reasoning_content


class SpeculationBackend(Protocol):
    """Protocol implemented by inference backends (local llama.cpp now, HF Jobs later)."""

    def start(self, draft_n_max: int) -> None:
        """Start or reconfigure the backend for the given draft token count (0 = baseline)."""
        ...

    def complete(
        self,
        messages: list[dict[str, Any]],
        generation: GenerationConfig,
    ) -> CompletionResponse:
        """Execute a single OpenAI-format chat completion request and return timings."""
        ...

    def stop(self) -> None:
        """Cleanly shut down the backend."""
        ...

    def gpu_memory_peak_mib(self) -> float | None:
        """Return peak GPU memory (MiB) observed for the current/most recent sweep step."""
        ...

    def effective_draft_n_max(self) -> int | None:
        """Return actual draft_n_max used by the backend (after any block-size clamping)."""
        ...

    def detected_speculator_file(self) -> str | None:
        """Return the speculator GGUF filename detected from runtime logs, if any."""
        ...

    def runtime_metadata(self) -> dict[str, Any]:
        """Return backend/runtime metadata to record alongside benchmark outputs."""
        ...
