from __future__ import annotations

import os
import platform
import re
import signal
import socket
import subprocess
import threading
import time
from collections import deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

from speculation_benchmark.backends.base import CompletionResponse, CompletionTimings
from speculation_benchmark.config import (
    GenerationConfig,
    ModelSpec,
    ServerConfig,
    select_hf_sidecar_file,
    sidecar_prefixes_for_spec_type,
)


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def detect_hardware_tag() -> str:
    """Detect local GPU/host hardware label (e.g. 'NVIDIA GB10 (aarch64)')."""
    arch = platform.machine()
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        gpu = proc.stdout.strip().splitlines()[0].strip() if proc.returncode == 0 and proc.stdout.strip() else ""
        if gpu:
            if "GB10" in gpu:
                return f"{gpu} (DGX Spark, {arch})"
            return f"{gpu} ({arch})"
    except Exception:
        pass
    return f"{platform.system()} ({arch})"


def parse_nvidia_smi_compute_apps(stdout: str, target_pids: set[int]) -> float | None:
    """Parse `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`."""
    total_mib = 0.0
    matched = False
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            mem_mib = float(parts[1])
        except ValueError:
            continue
        if pid in target_pids:
            total_mib += mem_mib
            matched = True
    return total_mib if matched else None


def _pids_in_process_group(root_pid: int) -> set[int]:
    pids = {root_pid}
    try:
        pgid = os.getpgid(root_pid)
    except OSError:
        return pids
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                pid = int(entry.name)
                if os.getpgid(pid) == pgid:
                    pids.add(pid)
            except OSError:
                continue
    return pids


def query_process_gpu_memory_mib(root_pid: int) -> float | None:
    """Query current GPU memory (MiB) used by `root_pid` and any children in its process group."""
    target_pids = _pids_in_process_group(root_pid)
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return parse_nvidia_smi_compute_apps(proc.stdout, target_pids)
    except Exception:
        return None


_CLAMP_RE = re.compile(r"clamping to\s+(\d+)", re.IGNORECASE)
_BLOCK_SIZE_RE = re.compile(r"\bblock_size\s*=\s*(\d+)")
_LOADING_DRAFT_RE = re.compile(
    r"load(?:ing|ed)\s+draft\s+model\s*,?\s*['\"]([^'\"]+\.gguf)['\"]",
    re.IGNORECASE,
)
_CACHED_GGUF_RE = re.compile(
    r"(?:using cached file[^:]*:|downloading\s+(?:https?://\S+\s+to\s+)?)\s*['\"]?([^\s'\"]+\.gguf)['\"]?",
    re.IGNORECASE,
)


def _normalize_gguf_filename(path_str: str, spec_type: str | None = None) -> str:
    """Return clean GGUF filename, stripping llama.cpp's flattened `org_repo_` cache prefix when present."""
    name = Path(path_str.strip().strip("'\"")).name
    prefixes = sidecar_prefixes_for_spec_type(spec_type)
    lower = name.lower()
    for prefix in prefixes:
        if lower.startswith(prefix):
            return name
        idx = lower.find(f"_{prefix}")
        if idx != -1:
            return name[idx + 1 :]
    return name


def parse_loaded_draft_file(
    log_lines: Iterable[str],
    spec_type: str | None = None,
) -> str | None:
    """Inspect llama.cpp startup logs for the draft/sidecar GGUF filename actually loaded.

    Prefers explicit `loading draft model '<path>'` lines, with a fallback to cached/downloaded
    sidecar GGUF paths matching `--spec-type` prefixes (`dflash-`, `mtp-`, `eagle3-`, `dspark-`, ...).
    """
    prefixes = sidecar_prefixes_for_spec_type(spec_type)
    fallback: str | None = None
    for line in log_lines:
        direct = _LOADING_DRAFT_RE.search(line)
        if direct:
            return _normalize_gguf_filename(direct.group(1), spec_type)
        if prefixes and fallback is None:
            cached = _CACHED_GGUF_RE.search(line)
            if cached:
                candidate = _normalize_gguf_filename(cached.group(1), spec_type)
                if candidate.lower().startswith(prefixes):
                    fallback = candidate
    return fallback


def _list_local_hf_cache_files(repo_id: str) -> list[str]:
    """List filenames from the most recent local HF Hub snapshot for `repo_id`, if cached."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        repo_dir = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        if not repo_dir.is_dir():
            return []
        snapshots = [p for p in repo_dir.iterdir() if p.is_dir()]
        if not snapshots:
            return []
        latest = max(snapshots, key=lambda p: p.stat().st_mtime)
        return [
            str(p.relative_to(latest))
            for p in latest.rglob("*.gguf")
            if p.is_file() or p.is_symlink()
        ]
    except Exception:
        return []


def discover_hf_sidecar_file(
    model: ModelSpec,
    hf_token: str | None = None,
) -> str | None:
    """Discover the auto-selected sidecar GGUF filename in a single-repo HF model for `--spec-type`.

    Returns None if a separate `speculator_repo`/`speculator_file` is configured, if `--spec-type`
    has no sidecar prefix (e.g. `ngram-*`), or if no matching sidecar exists (e.g. in-file MTP).
    """
    if model.speculator_repo or model.speculator_file:
        return None
    spec_type = model.resolved_spec_type
    if not sidecar_prefixes_for_spec_type(spec_type):
        return None

    files: list[str] = []
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        files = list(api.list_repo_files(repo_id=model.model_repo_base))
    except Exception:
        files = _list_local_hf_cache_files(model.model_repo_base)

    if not files:
        return None
    return select_hf_sidecar_file(
        files,
        spec_type=spec_type,
        preferred_quant=model.resolved_model_quant,
    )


def parse_effective_draft_n_max(
    log_lines: Iterable[str],
    requested_draft_n_max: int,
) -> tuple[int, int | None]:
    """Inspect llama.cpp startup logs for speculator draft-length clamping (e.g. DFlash block_size).

    Returns `(effective_draft_n_max, detected_block_size)`.
    """
    if requested_draft_n_max <= 0:
        return requested_draft_n_max, None

    effective = requested_draft_n_max
    block_size: int | None = None
    for line in log_lines:
        bs_match = _BLOCK_SIZE_RE.search(line)
        if bs_match:
            block_size = int(bs_match.group(1))
            if block_size > 1:
                effective = min(effective, block_size - 1)
        clamp_match = _CLAMP_RE.search(line)
        if clamp_match:
            effective = min(effective, int(clamp_match.group(1)))
    return effective, block_size


def detect_llama_version(llama_cmd: list[str]) -> str | None:
    """Query llama / llama-server version without initializing CUDA."""
    if not llama_cmd:
        return None
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    candidates: list[list[str]] = []
    if len(llama_cmd) >= 2 and llama_cmd[1] == "serve":
        candidates.append([llama_cmd[0], "version"])
    candidates.append([llama_cmd[0], "--version"])
    for cmd in candidates:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10,
                env=env,
                check=False,
            )
            output = (proc.stdout or proc.stderr or "").strip()
            if proc.returncode == 0 and output:
                return output.splitlines()[0].strip()
        except Exception:
            continue
    return None


def build_llama_serve_command(
    model: ModelSpec,
    server: ServerConfig,
    draft_n_max: int,
    port: int,
) -> list[str]:
    """Build the `llama serve` / `llama-server` CLI invocation for a given draft_n_max.

    Supports:
    - Single HF repo containing both model and bundled speculator (e.g. MTP): `-hf <model_repo>`
    - Single HF repo with explicit draft file: `-hf <model_repo> -hfd <model_repo> -md <speculator_file>`
    - Dual HF repos (target + separate speculator): `-hf <model_repo> -hfd <speculator_repo>`
    - Baseline (draft_n_max == 0): `--spec-type none` with no draft model flags
    """
    cmd = list(server.llama_cmd)

    cmd.extend(["-hf", model.model_repo])
    if model.model_file:
        cmd.extend(["-hff", model.model_file])

    if model.no_mmproj:
        cmd.append("--no-mmproj")
    elif model.mmproj:
        if model.mmproj.startswith(("http://", "https://")):
            cmd.extend(["--mmproj-url", model.mmproj])
        else:
            cmd.extend(["--mmproj", model.mmproj])

    if draft_n_max == 0:
        cmd.extend(["--spec-type", "none"])
    else:
        spec_type = model.resolved_spec_type
        spec_types = [t.strip() for t in spec_type.split(",") if t.strip()]

        if model.speculator_repo:
            cmd.extend(["-hfd", model.speculator_repo])
            if model.speculator_file:
                cmd.extend(["-md", model.speculator_file])
        elif model.speculator_file:
            cmd.extend(["-hfd", model.model_repo_base, "-md", model.speculator_file])

        cmd.extend(["--spec-type", spec_type])

        has_draft_type = any(t.startswith("draft-") for t in spec_types)
        if has_draft_type:
            cmd.extend(["--spec-draft-n-max", str(draft_n_max)])
            if server.draft_n_min is not None:
                cmd.extend(["--spec-draft-n-min", str(server.draft_n_min)])
            if server.draft_p_min is not None:
                cmd.extend(["--spec-draft-p-min", str(server.draft_p_min)])
        else:
            if "ngram-mod" in spec_types:
                cmd.extend(["--spec-ngram-mod-n-max", str(draft_n_max)])
            if "ngram-simple" in spec_types:
                cmd.extend(["--spec-ngram-simple-size-m", str(draft_n_max)])
            if "ngram-map-k" in spec_types:
                cmd.extend(["--spec-ngram-map-k-size-m", str(draft_n_max)])
            if "ngram-map-k4v" in spec_types:
                cmd.extend(["--spec-ngram-map-k4v-size-m", str(draft_n_max)])

    cmd.extend(["--host", server.host, "--port", str(port)])

    if server.ctx_size is not None:
        cmd.extend(["--ctx-size", str(server.ctx_size)])
    if server.n_gpu_layers is not None:
        cmd.extend(["-ngl", str(server.n_gpu_layers)])
    if server.flash_attn is not None:
        cmd.extend(["--flash-attn", server.flash_attn])
    cmd.extend(["--parallel", str(server.parallel)])

    if server.extra_args:
        cmd.extend(server.extra_args)

    return cmd


def parse_llama_completion(data: dict[str, Any], latency_s: float) -> CompletionResponse:
    """Parse an OpenAI-compatible `/v1/chat/completions` payload from llama-server."""
    usage = data.get("usage") or {}
    raw_timings = data.get("timings") or {}

    content = ""
    finish_reason: str | None = None
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message["content"]
        elif isinstance(choice.get("text"), str):
            content = choice["text"]

    prompt_n = int(raw_timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    predicted_n = int(raw_timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    draft_n = int(raw_timings.get("draft_n") or 0)
    draft_n_accepted = int(raw_timings.get("draft_n_accepted") or 0)

    def _opt_float(key: str) -> float | None:
        val = raw_timings.get(key)
        return float(val) if isinstance(val, (int, float)) else None

    timings = CompletionTimings(
        prompt_n=prompt_n,
        predicted_n=predicted_n,
        draft_n=draft_n,
        draft_n_accepted=draft_n_accepted,
        prompt_ms=_opt_float("prompt_ms"),
        predicted_ms=_opt_float("predicted_ms"),
        prompt_per_second=_opt_float("prompt_per_second"),
        predicted_per_second=_opt_float("predicted_per_second"),
    )

    return CompletionResponse(
        content=content,
        finish_reason=finish_reason,
        latency_s=latency_s,
        timings=timings,
        raw_usage=dict(usage) if isinstance(usage, dict) else {},
    )


class LlamaCppServerBackend:
    """Manages a local `llama serve` process per draft token count on DGX Spark."""

    def __init__(
        self,
        model: ModelSpec,
        server: ServerConfig,
        log_dir: Path | None = None,
    ) -> None:
        self.model = model
        self.server = server
        self.log_dir = log_dir
        self._proc: subprocess.Popen[str] | None = None
        self._client: httpx.Client | None = None
        self._log_thread: threading.Thread | None = None
        self._log_tail: deque[str] = deque(maxlen=500)
        self._log_file_handle: Any = None
        self._port: int | None = None
        self._last_cmd: list[str] = []
        self._gpu_memory_peak_mib: float | None = None
        self._requested_draft_n_max: int | None = None
        self._effective_draft_n_max: int | None = None
        self._detected_block_size: int | None = None
        self._detected_speculator_file: str | None = None
        self._detected_speculator_file_exact: bool = False
        self._llama_version = detect_llama_version(server.llama_cmd)

    @property
    def base_url(self) -> str:
        if self._port is None:
            raise RuntimeError("LlamaCppServerBackend is not running.")
        return f"http://{self.server.host}:{self._port}"

    def gpu_memory_peak_mib(self) -> float | None:
        return self._gpu_memory_peak_mib

    def effective_draft_n_max(self) -> int | None:
        return self._effective_draft_n_max

    def detected_speculator_file(self) -> str | None:
        return self._detected_speculator_file

    def _sample_gpu_memory(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        current = query_process_gpu_memory_mib(self._proc.pid)
        if current is None:
            return
        if self._gpu_memory_peak_mib is None or current > self._gpu_memory_peak_mib:
            self._gpu_memory_peak_mib = current

    def runtime_metadata(self) -> dict[str, Any]:
        return {
            "backend": "llama.cpp",
            "llama_version": self._llama_version,
            "llama_cmd": self._last_cmd,
            "detected_speculator_file": self._detected_speculator_file,
        }

    def _update_detected_speculator(self, line: str) -> None:
        spec_type = self.model.resolved_spec_type
        direct = _LOADING_DRAFT_RE.search(line)
        if direct:
            self._detected_speculator_file = _normalize_gguf_filename(direct.group(1), spec_type)
            self._detected_speculator_file_exact = True
            return
        if not self._detected_speculator_file_exact and self._detected_speculator_file is None:
            found = parse_loaded_draft_file((line,), spec_type=spec_type)
            if found:
                self._detected_speculator_file = found

    def _pump_logs(self, stream: Any, log_file: Any) -> None:
        try:
            for line in iter(stream.readline, ""):
                stripped = line.rstrip("\n")
                self._log_tail.append(stripped)
                if self._requested_draft_n_max is not None and self._requested_draft_n_max > 0:
                    eff, bs = parse_effective_draft_n_max((stripped,), self._requested_draft_n_max)
                    if bs is not None:
                        self._detected_block_size = bs
                    if self._effective_draft_n_max is None or eff < self._effective_draft_n_max:
                        self._effective_draft_n_max = eff
                    self._update_detected_speculator(stripped)
                if log_file is not None:
                    log_file.write(line)
                    log_file.flush()
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _recent_logs(self, max_lines: int = 30) -> str:
        lines = list(self._log_tail)[-max_lines:]
        return "\n".join(lines)

    def start(self, draft_n_max: int) -> None:
        self.stop()

        port = self.server.port if self.server.port > 0 else pick_free_port(self.server.host)
        self._port = port
        cmd = build_llama_serve_command(self.model, self.server, draft_n_max=draft_n_max, port=port)
        self._last_cmd = cmd
        self._log_tail.clear()
        self._gpu_memory_peak_mib = None
        self._requested_draft_n_max = draft_n_max
        self._effective_draft_n_max = draft_n_max
        self._detected_block_size = None
        if draft_n_max > 0:
            self._detected_speculator_file = None
            self._detected_speculator_file_exact = False

        env = os.environ.copy()
        if self.server.hf_token:
            env["HF_TOKEN"] = self.server.hf_token

        log_handle = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"llama_serve_draft_{draft_n_max}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            self._log_file_handle = log_handle

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        assert self._proc.stdout is not None
        self._log_thread = threading.Thread(
            target=self._pump_logs,
            args=(self._proc.stdout, log_handle),
            daemon=True,
        )
        self._log_thread.start()

        self._client = httpx.Client(timeout=self.server.request_timeout_s)
        self._wait_until_healthy()
        # Re-check buffered lines as well in case startup completed quickly.
        tail_snapshot = list(self._log_tail)
        eff, bs = parse_effective_draft_n_max(tail_snapshot, draft_n_max)
        if bs is not None:
            self._detected_block_size = bs
        if self._effective_draft_n_max is None or eff < self._effective_draft_n_max:
            self._effective_draft_n_max = eff
        if draft_n_max > 0:
            detected_file = parse_loaded_draft_file(
                tail_snapshot,
                spec_type=self.model.resolved_spec_type,
            )
            if detected_file and not self._detected_speculator_file_exact:
                self._detected_speculator_file = detected_file
        self._sample_gpu_memory()

    def _wait_until_healthy(self) -> None:
        assert self._proc is not None and self._client is not None
        health_url = f"{self.base_url}/health"
        deadline = time.monotonic() + self.server.startup_timeout_s

        while time.monotonic() < deadline:
            exit_code = self._proc.poll()
            if exit_code is not None:
                if self._log_thread is not None:
                    self._log_thread.join(timeout=1.0)
                tail = self._recent_logs()
                self.stop()
                raise RuntimeError(
                    f"llama serve exited early with code {exit_code}.\n"
                    f"Command: {' '.join(self._last_cmd)}\n"
                    f"Recent server output:\n{tail}"
                )
            try:
                resp = self._client.get(health_url, timeout=2.0)
                if resp.status_code == 200:
                    return
                # 503 is expected while llama-server is loading weights/speculator.
            except httpx.HTTPError:
                pass
            time.sleep(0.5)

        tail = self._recent_logs()
        self.stop()
        raise TimeoutError(
            f"Timed out after {self.server.startup_timeout_s:.0f}s waiting for {health_url}.\n"
            f"Command: {' '.join(self._last_cmd)}\n"
            f"Recent server output:\n{tail}"
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        generation: GenerationConfig,
    ) -> CompletionResponse:
        if self._client is None or self._port is None:
            raise RuntimeError("LlamaCppServerBackend must be started before calling complete().")

        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": generation.max_tokens,
            "temperature": generation.temperature,
            "stream": False,
        }
        if generation.seed is not None:
            payload["seed"] = generation.seed
        if generation.extra_body:
            payload.update(generation.extra_body)
            payload["stream"] = False

        endpoint = f"{self.base_url}/v1/chat/completions"
        start = time.perf_counter()
        response = self._client.post(endpoint, json=payload)
        latency_s = time.perf_counter() - start
        if response.status_code != 200:
            body = response.text[:500].replace("\n", "\\n")
            raise RuntimeError(f"HTTP {response.status_code} from {endpoint}: {body}")

        self._sample_gpu_memory()
        return parse_llama_completion(response.json(), latency_s=latency_s)

    def stop(self) -> None:
        self._sample_gpu_memory()
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

        if self._proc is not None:
            proc = self._proc
            self._proc = None
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=5.0)

        if self._log_thread is not None:
            self._log_thread.join(timeout=2.0)
            self._log_thread = None

        if self._log_file_handle is not None:
            try:
                self._log_file_handle.close()
            except Exception:
                pass
            self._log_file_handle = None

        self._port = None
