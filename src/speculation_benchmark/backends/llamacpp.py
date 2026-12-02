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

from speculation_benchmark.backends.base import (
    CompletionResponse,
    CompletionTimings,
    SpeculationStatus,
)
from speculation_benchmark.config import (
    SPEC_TYPE_SIDECAR_PREFIXES,
    GenerationConfig,
    ModelSpec,
    ServerConfig,
    is_quantized_label,
    select_hf_sidecar_file,
    sidecar_prefixes_for_spec_type,
)
from speculation_benchmark.quant import (
    LoadedModelQuantInfo,
    inspect_gguf_file,
    normalize_llama_ftype_name,
    quant_labels_compatible,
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
_NON_DRAFT_CLAMP_RE = re.compile(
    r"(?:n_rs_seq|recurrent|GGML_CUDA|devices|minimum|maximum)",
    re.IGNORECASE,
)
_BLOCK_SIZE_RE = re.compile(r"\bblock_size\s*=\s*(\d+)")
_SPEC_N_MAX_RE = re.compile(
    r"spec(?:ulative)?[^:\n]*:\s*-\s*(?:n_match=\d+,\s*)?n_max=(\d+)",
    re.IGNORECASE,
)
_SPEC_SIZE_M_RE = re.compile(
    r"spec(?:ulative)?[^:\n]*:\s*-\s*size_n=\d+,\s*size_m=(\d+)",
    re.IGNORECASE,
)
_SPEC_N_DRAFT_RE = re.compile(
    r"spec(?:ulative)?[^:\n]*:\s*-\s*n_draft=(\d+)",
    re.IGNORECASE,
)
_TRUNCATE_DRAFT_RE = re.compile(r"\btruncating draft to\s+(\d+)\s+tokens", re.IGNORECASE)
_ADDING_SPEC_IMPL_RE = re.compile(
    r"adding speculative implementation\s+['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)
_AUTO_DETECT_SPEC_RE = re.compile(
    r"auto-detected speculative type\s+['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)
_MTP_CONTEXT_RE = re.compile(r"creating\s+MTP\s+draft\s+context", re.IGNORECASE)
_SPEC_ERROR_RE = re.compile(
    r"(?:"
    r"failed to load draft model"
    r"|failed to initialize speculative decoding"
    r"|speculative decoding not supported"
    r"|no implementations specified for speculative decoding"
    r"|draft model (?:vocab|eos|bos)[^\n]*must[^\n]*match"
    r"|draft model is not eagle3"
    r"|draft model number of sequences is incompatible"
    r")",
    re.IGNORECASE,
)
_LOADING_DRAFT_RE = re.compile(
    r"load(?:ing|ed)\s+draft\s+model\s*,?\s*['\"]([^'\"]+\.gguf)['\"]",
    re.IGNORECASE,
)
_MTP_TARGET_PATH_RE = re.compile(
    r"creating\s+MTP\s+draft\s+context\s+against\s+the\s+target\s+model\s+['\"]([^'\"]+\.gguf)['\"]",
    re.IGNORECASE,
)
_LOADER_META_FROM_RE = re.compile(
    r"llama_model_loader:\s*loaded\s+meta\s+data.*?from\s+['\"]?([^\s'\"]+\.gguf)['\"]?",
    re.IGNORECASE,
)
_LOADER_FILE_TYPE_RE = re.compile(
    r"llama_model_loader:\s*file\s+type\s*=\s*(.+)$",
    re.IGNORECASE,
)
_MMPROJ_LOG_RE = re.compile(
    r"(?:clip_model_loader|mtmd|multimodal\s+model|mmproj)",
    re.IGNORECASE,
)
_CACHED_GGUF_RE = re.compile(
    r"(?:using cached file[^:]*:|downloading\s+(?:https?://\S+\s+to\s+)?)\s*['\"]?([^\s'\"]+\.gguf)['\"]?",
    re.IGNORECASE,
)
_ALL_SIDECAR_PREFIXES: tuple[str, ...] = tuple(
    dict.fromkeys(
        prefix
        for prefixes in SPEC_TYPE_SIDECAR_PREFIXES.values()
        for prefix in prefixes
    )
)
_SPEC_LOG_KEYWORDS: tuple[str, ...] = (
    "spec",
    "draft",
    "block_size",
    "clamp",
    "mtp",
    "eagle",
    "dflash",
    "dspark",
    "lilicorr",
    "ngram",
    ".gguf",
    "load_model",
    "loading model",
    "llama_model_loader",
    "file type",
    "cached file",
    "downloading",
    "truncat",
)

# Flags stripped from `server.extra_args` during n=0 baseline runs so speculation/drafters cannot leak in.
_BASELINE_STRIP_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--spec-type",
        "-hfd",
        "-hfrd",
        "--hf-repo-draft",
        "--spec-draft-hf",
        "-md",
        "--model-draft",
        "--spec-draft-model",
        "--spec-draft-n-max",
        "--spec-draft-n-min",
        "--spec-draft-n-ubatch",
        "--spec-draft-p-min",
        "--draft-p-min",
        "--spec-draft-p-split",
        "--draft-p-split",
        "--spec-draft-sampling",
        "--spec-draft-device",
        "-devd",
        "--device-draft",
        "--spec-draft-ngl",
        "-ngld",
        "--gpu-layers-draft",
        "--n-gpu-layers-draft",
        "--spec-draft-type-k",
        "-ctkd",
        "--cache-type-k-draft",
        "--spec-draft-type-v",
        "-ctvd",
        "--cache-type-v-draft",
        "--spec-draft-threads",
        "-td",
        "--threads-draft",
        "--spec-draft-threads-batch",
        "-tbd",
        "--threads-batch-draft",
        "--spec-draft-override-tensor",
        "-otd",
        "--override-tensor-draft",
        "--spec-draft-n-cpu-moe",
        "--spec-draft-ncmoe",
        "-ncmoed",
        "--n-cpu-moe-draft",
        "--spec-draft-cpu-mask",
        "-cd",
        "--cpu-mask-draft",
        "--spec-draft-cpu-range",
        "-crd",
        "--cpu-range-draft",
        "--spec-draft-cpu-strict",
        "--cpu-strict-draft",
        "--spec-draft-prio",
        "--prio-draft",
        "--spec-draft-poll",
        "--poll-draft",
        "--spec-draft-cpu-mask-batch",
        "-cbd",
        "--cpu-mask-batch-draft",
        "--spec-draft-cpu-strict-batch",
        "--cpu-strict-batch-draft",
        "--spec-draft-prio-batch",
        "--prio-batch-draft",
        "--spec-draft-poll-batch",
        "--poll-batch-draft",
        "--draft",
        "--draft-n",
        "--draft-max",
        "--draft-min",
        "--draft-n-min",
        "-lcs",
        "--lookup-cache-static",
        "-lcd",
        "--lookup-cache-dynamic",
        "--spec-synth-len",
        "--spec-synth-rates",
    }
)
_BASELINE_STRIP_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "--spec-default",
        "--fim-qwen-7b-spec",
        "--fim-qwen-14b-spec",
        "--spec-draft-cpu-moe",
        "-cmoed",
        "--cpu-moe-draft",
        "--spec-draft-backend-sampling",
        "--no-spec-draft-backend-sampling",
    }
)


def _strip_speculation_extra_args(extra_args: list[str]) -> list[str]:
    """Remove speculation and draft-model CLI flags from `extra_args` for n=0 baseline isolation."""
    filtered: list[str] = []
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        flag, has_eq, _ = tok.partition("=")
        flag_lower = flag.lower()
        if flag_lower in _BASELINE_STRIP_BOOL_FLAGS:
            i += 1
            continue
        is_value_flag = (
            flag_lower in _BASELINE_STRIP_VALUE_FLAGS
            or flag_lower.startswith("--spec-draft-")
            or flag_lower.startswith("--spec-ngram-")
        )
        if is_value_flag:
            i += 1 if has_eq else 2
            continue
        filtered.append(tok)
        i += 1
    return filtered


def _validate_cache_extra_args(extra_args: list[str], cache_prompt: bool) -> None:
    """Prevent `extra_args` from silently re-enabling prompt caching when `cache_prompt=False`."""
    if cache_prompt:
        return
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        flag, has_eq, inline_val = tok.partition("=")
        flag_lower = flag.lower()
        if flag_lower == "--cache-prompt":
            raise ValueError(
                "Conflicting `--cache-prompt` in server.extra_args while server.cache_prompt=False. "
                "Remove `--cache-prompt` to keep KV cache reuse disabled."
            )
        if flag_lower == "--cache-reuse":
            val = inline_val if has_eq else (extra_args[i + 1] if i + 1 < len(extra_args) else "")
            try:
                reuse_val = int(val)
            except ValueError:
                reuse_val = 1
            if reuse_val != 0:
                raise ValueError(
                    f"Conflicting `--cache-reuse {val}` in server.extra_args while server.cache_prompt=False. "
                    "KV cache reuse must remain disabled for isolated benchmark measurements."
                )
            i += 1 if has_eq else 2
            continue
        i += 1


def _normalize_gguf_filename(
    path_str: str,
    spec_type: str | None = None,
    *,
    prefixes_override: tuple[str, ...] | None = None,
    repo_id: str | None = None,
) -> str:
    """Return clean GGUF filename, stripping llama.cpp's flattened `org_repo_` cache prefix when present."""
    name = Path(path_str.strip().strip("'\"")).name
    if repo_id:
        base_repo = repo_id.rsplit(":", 1)[0] if ":" in repo_id else repo_id
        flat_prefix = f"{base_repo.replace('/', '_')}_"
        if name.lower().startswith(flat_prefix.lower()):
            name = name[len(flat_prefix) :]
    prefixes = prefixes_override if prefixes_override is not None else sidecar_prefixes_for_spec_type(spec_type)
    lower = name.lower()
    for prefix in prefixes:
        if lower.startswith(prefix):
            return name
        idx = lower.find(f"_{prefix}")
        if idx != -1:
            return name[idx + 1 :]
    return name


def parse_loaded_draft_path(
    log_lines: Iterable[str],
    spec_type: str | None = None,
) -> str | None:
    """Inspect llama.cpp startup logs for the full path to the draft/sidecar GGUF actually loaded."""
    prefixes = sidecar_prefixes_for_spec_type(spec_type)
    fallback: str | None = None
    for line in log_lines:
        direct = _LOADING_DRAFT_RE.search(line)
        if direct:
            return direct.group(1).strip().strip("'\"")
        if prefixes and fallback is None:
            cached = _CACHED_GGUF_RE.search(line)
            if cached:
                raw_path = cached.group(1).strip().strip("'\"")
                candidate = _normalize_gguf_filename(raw_path, spec_type)
                if candidate.lower().startswith(prefixes):
                    fallback = raw_path
    return fallback


def parse_loaded_draft_file(
    log_lines: Iterable[str],
    spec_type: str | None = None,
) -> str | None:
    """Inspect llama.cpp startup logs for the draft/sidecar GGUF filename actually loaded.

    Prefers explicit `loading draft model '<path>'` lines, with a fallback to cached/downloaded
    sidecar GGUF paths matching `--spec-type` prefixes (`dflash-`, `mtp-`, `eagle3-`, `dspark-`, ...).
    """
    raw_path = parse_loaded_draft_path(log_lines, spec_type=spec_type)
    if not raw_path:
        return None
    return _normalize_gguf_filename(raw_path, spec_type)


def _is_non_target_gguf_name(path_str: str) -> bool:
    name = _normalize_gguf_filename(path_str, prefixes_override=_ALL_SIDECAR_PREFIXES).lower()
    if "mmproj" in name:
        return True
    return name.startswith(_ALL_SIDECAR_PREFIXES)


def parse_loaded_target_path(log_lines: Iterable[str]) -> str | None:
    """Extract the loaded target GGUF path from startup logs (fallback when `/props` is unavailable)."""
    fallback_cached: str | None = None
    in_draft = False
    for line in log_lines:
        if _LOADING_DRAFT_RE.search(line):
            in_draft = True
            continue
        mtp_match = _MTP_TARGET_PATH_RE.search(line)
        if mtp_match:
            return mtp_match.group(1).strip().strip("'\"")
        if not in_draft and not _MMPROJ_LOG_RE.search(line):
            meta_match = _LOADER_META_FROM_RE.search(line)
            if meta_match:
                candidate = meta_match.group(1).strip().strip("'\"")
                if not _is_non_target_gguf_name(candidate):
                    return candidate
        if fallback_cached is None and not _MMPROJ_LOG_RE.search(line):
            cached = _CACHED_GGUF_RE.search(line)
            if cached:
                candidate = cached.group(1).strip().strip("'\"")
                if not _is_non_target_gguf_name(candidate):
                    fallback_cached = candidate
    return fallback_cached


def parse_loader_file_types(log_lines: Iterable[str]) -> tuple[str | None, str | None]:
    """Parse `(target_ftype, draft_ftype)` from `llama_model_loader: file type = ...` log lines."""
    target_ftype: str | None = None
    draft_ftype: str | None = None
    section = "target"
    for line in log_lines:
        if _LOADING_DRAFT_RE.search(line):
            section = "draft"
            continue
        if _MMPROJ_LOG_RE.search(line) and "llama_model_loader" not in line.lower():
            section = "mmproj"
            continue
        meta_match = _LOADER_META_FROM_RE.search(line)
        if meta_match:
            loaded_path = meta_match.group(1).strip().strip("'\"")
            if "mmproj" in Path(loaded_path).name.lower():
                section = "mmproj"
            elif _is_non_target_gguf_name(loaded_path):
                section = "draft"
            elif section != "draft":
                section = "target"
            continue
        ft_match = _LOADER_FILE_TYPE_RE.search(line)
        if ft_match:
            normalized = normalize_llama_ftype_name(ft_match.group(1))
            if not normalized:
                continue
            if section == "draft":
                draft_ftype = normalized
            elif section == "target" and target_ftype is None:
                target_ftype = normalized
    return target_ftype, draft_ftype


def verify_loaded_quantizations(
    *,
    target_path: str | None = None,
    props_ftype_raw: str | int | None = None,
    props_source: str | None = None,
    target_loader_ftype: str | None = None,
    draft_path: str | None = None,
    draft_loader_ftype: str | None = None,
    draft_n_max: int = 0,
    requested_spec_type: str = "none",
    mtp_context_created: bool = False,
    model_repo_base: str | None = None,
    speculator_repo_base: str | None = None,
) -> tuple[LoadedModelQuantInfo | None, LoadedModelQuantInfo | None]:
    """Verify actual loaded target and drafter quantizations from `/props`, GGUF headers, and logs."""
    props_ftype = normalize_llama_ftype_name(props_ftype_raw)
    target_gguf = inspect_gguf_file(target_path) if target_path else None

    target_info: LoadedModelQuantInfo | None = None
    target_sources: list[str] = []
    target_warnings: list[str] = []

    if props_ftype:
        target_sources.append(props_source or "props")
    if target_gguf is not None and target_gguf.inferred_quant:
        target_sources.append("gguf")
    if target_loader_ftype and "loader_log" not in target_sources:
        if not target_sources or target_sources == ["gguf"]:
            target_sources.append("loader_log")

    if target_gguf is not None and target_gguf.header_tensor_mismatch:
        target_warnings.append(
            f"Target GGUF header general.file_type={target_gguf.file_type_label!r} "
            f"disagrees with actual weight tensors ({target_gguf.dominant_weight_type}); "
            f"using weight tensor type {target_gguf.dominant_weight_type!r}."
        )
    if (
        props_ftype
        and target_gguf is not None
        and target_gguf.inferred_quant
        and not quant_labels_compatible(props_ftype, target_gguf.inferred_quant)
    ):
        target_warnings.append(
            f"Target runtime /props ftype {props_ftype!r} disagrees with GGUF file "
            f"{target_gguf.inferred_quant!r}."
        )

    if target_gguf is not None and target_gguf.header_tensor_mismatch:
        target_verified_quant = target_gguf.inferred_quant
    else:
        target_verified_quant = (
            (target_gguf.file_type_label if target_gguf is not None else None)
            or props_ftype
            or (target_gguf.inferred_quant if target_gguf is not None else None)
            or target_loader_ftype
        )

    target_verified_is_q = (
        target_gguf.is_quantized
        if target_gguf is not None and target_gguf.is_quantized is not None
        else is_quantized_label(target_verified_quant)
    )
    target_file_name = (
        _normalize_gguf_filename(target_path, repo_id=model_repo_base)
        if target_path
        else None
    )

    if target_path or target_verified_quant:
        target_info = LoadedModelQuantInfo(
            file_path=target_path,
            file_name=target_file_name,
            verified_quant=target_verified_quant,
            verified_is_quantized=target_verified_is_q,
            source="+".join(target_sources) if target_sources else None,
            gguf_file_type=target_gguf.file_type_label if target_gguf is not None else None,
            props_ftype=props_ftype,
            tensor_types=dict(target_gguf.weight_tensor_types) if target_gguf is not None else {},
            mtp_tensor_types=dict(target_gguf.mtp_tensor_types) if target_gguf is not None else {},
            warnings=target_warnings,
            dflash_block_size=target_gguf.dflash_block_size if target_gguf is not None else None,
            nextn_predict_layers=target_gguf.nextn_predict_layers if target_gguf is not None else None,
        )

    draft_info: LoadedModelQuantInfo | None = None
    if draft_n_max > 0:
        spec_types = [t.strip().lower() for t in requested_spec_type.split(",") if t.strip()]
        has_draft_type = any(t.startswith("draft-") for t in spec_types)
        if draft_path or draft_loader_ftype:
            draft_gguf = inspect_gguf_file(draft_path) if draft_path else None
            draft_sources: list[str] = []
            draft_warnings: list[str] = []
            if draft_gguf is not None and draft_gguf.inferred_quant:
                draft_sources.append("gguf")
            if draft_loader_ftype:
                draft_sources.append("loader_log")

            if draft_gguf is not None and draft_gguf.header_tensor_mismatch:
                draft_warnings.append(
                    f"Drafter GGUF header general.file_type={draft_gguf.file_type_label!r} "
                    f"disagrees with actual weight tensors ({draft_gguf.dominant_weight_type}); "
                    f"using weight tensor type {draft_gguf.dominant_weight_type!r}."
                )
            if (
                draft_loader_ftype
                and draft_gguf is not None
                and draft_gguf.inferred_quant
                and not quant_labels_compatible(draft_loader_ftype, draft_gguf.inferred_quant)
            ):
                draft_warnings.append(
                    f"Drafter loader log ftype {draft_loader_ftype!r} disagrees with GGUF file "
                    f"{draft_gguf.inferred_quant!r}."
                )

            if draft_gguf is not None and draft_gguf.header_tensor_mismatch:
                draft_verified_quant = draft_gguf.inferred_quant
            else:
                draft_verified_quant = (
                    (draft_gguf.file_type_label if draft_gguf is not None else None)
                    or draft_loader_ftype
                    or (draft_gguf.inferred_quant if draft_gguf is not None else None)
                )
            draft_verified_is_q = (
                draft_gguf.is_quantized
                if draft_gguf is not None and draft_gguf.is_quantized is not None
                else is_quantized_label(draft_verified_quant)
            )
            draft_file_name = (
                _normalize_gguf_filename(
                    draft_path,
                    requested_spec_type,
                    repo_id=speculator_repo_base or model_repo_base,
                )
                if draft_path
                else None
            )
            draft_info = LoadedModelQuantInfo(
                file_path=draft_path,
                file_name=draft_file_name,
                verified_quant=draft_verified_quant,
                verified_is_quantized=draft_verified_is_q,
                source="+".join(draft_sources) if draft_sources else None,
                gguf_file_type=draft_gguf.file_type_label if draft_gguf is not None else None,
                tensor_types=dict(draft_gguf.weight_tensor_types) if draft_gguf is not None else {},
                warnings=draft_warnings,
                dflash_block_size=draft_gguf.dflash_block_size if draft_gguf is not None else None,
                nextn_predict_layers=draft_gguf.nextn_predict_layers if draft_gguf is not None else None,
            )
        elif mtp_context_created or (has_draft_type and "draft-mtp" in spec_types):
            # In-file bundled MTP runs against the target model GGUF; inspect MTP tensors if present.
            if target_gguf is not None and target_gguf.mtp_quant:
                draft_info = LoadedModelQuantInfo(
                    file_path=target_path,
                    file_name=target_file_name,
                    verified_quant=target_gguf.mtp_quant,
                    verified_is_quantized=target_gguf.mtp_is_quantized,
                    source="target_gguf_mtp",
                    gguf_file_type=target_gguf.file_type_label,
                    tensor_types=dict(target_gguf.mtp_tensor_types),
                    mtp_tensor_types=dict(target_gguf.mtp_tensor_types),
                    nextn_predict_layers=target_gguf.nextn_predict_layers,
                )
            elif target_info is not None and target_info.verified_quant:
                draft_info = LoadedModelQuantInfo(
                    file_path=target_info.file_path,
                    file_name=target_info.file_name,
                    verified_quant=target_info.verified_quant,
                    verified_is_quantized=target_info.verified_is_quantized,
                    source=f"target_{target_info.source}" if target_info.source else "target_runtime",
                    gguf_file_type=target_info.gguf_file_type,
                    props_ftype=target_info.props_ftype,
                    tensor_types=dict(target_info.tensor_types),
                    nextn_predict_layers=target_info.nextn_predict_layers,
                )

    return target_info, draft_info


def _latest_local_hf_snapshot_dir(repo_id: str) -> Path | None:
    """Return the most recent local HF Hub snapshot directory for `repo_id`, if cached."""
    try:
        env_cache = os.environ.get("HF_HUB_CACHE")
        if env_cache:
            cache_root = Path(env_cache).expanduser()
        else:
            from huggingface_hub.constants import HF_HUB_CACHE

            cache_root = Path(HF_HUB_CACHE)
        base_repo = repo_id.rsplit(":", 1)[0] if ":" in repo_id else repo_id
        repo_dir = cache_root / f"models--{base_repo.replace('/', '--')}" / "snapshots"
        if not repo_dir.is_dir():
            return None
        snapshots = [p for p in repo_dir.iterdir() if p.is_dir()]
        if not snapshots:
            return None
        return max(snapshots, key=lambda p: p.stat().st_mtime)
    except Exception:
        return None


def _list_local_hf_cache_files(repo_id: str) -> list[str]:
    """List filenames from the most recent local HF Hub snapshot for `repo_id`, if cached."""
    latest = _latest_local_hf_snapshot_dir(repo_id)
    if latest is None:
        return []
    try:
        return [
            str(p.relative_to(latest))
            for p in latest.rglob("*.gguf")
            if p.is_file() or p.is_symlink()
        ]
    except Exception:
        return []


def _llama_cache_dir() -> Path:
    """Return llama.cpp's local model cache directory (`LLAMA_CACHE` or `~/.cache/llama.cpp`)."""
    env_dir = os.environ.get("LLAMA_CACHE")
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "llama.cpp"
    return Path.home() / ".cache" / "llama.cpp"


def discover_local_speculator_model_config(
    model: ModelSpec,
    detected_speculator_file: str | None = None,
) -> tuple[int | None, int | None, bool]:
    """Inspect already-cached local GGUF headers for `(block_size, n_mtp_layers, chained_mtp)`.

    Checks direct file paths, `llama.cpp`'s cache (`LLAMA_CACHE` / `~/.cache/llama.cpp`), and
    the local Hugging Face Hub cache (`HF_HUB_CACHE`). Purely local (zero network calls).
    Returns `(None, None, False)` if the drafter GGUF is not yet cached locally.
    """
    candidates: list[Path] = []
    if model.speculator_file:
        direct = Path(model.speculator_file).expanduser()
        if direct.is_file():
            candidates.append(direct)

    spec_repo = model.speculator_repo or model.model_repo_base
    spec_repo_base = spec_repo.split(":", 1)[0].strip()
    llama_prefix = spec_repo_base.replace("/", "_") + "_"
    llama_cache = _llama_cache_dir()
    if llama_cache.is_dir():
        for fname in (model.speculator_file, detected_speculator_file):
            if not fname:
                continue
            flat_name = llama_prefix + fname.replace("/", "_")
            flat_path = llama_cache / flat_name
            if flat_path.is_file():
                candidates.append(flat_path)
            base_path = llama_cache / Path(fname).name
            if base_path.is_file():
                candidates.append(base_path)
        if not candidates:
            matching_rel: list[str] = []
            by_rel: dict[str, Path] = {}
            for p in sorted(llama_cache.glob(f"{llama_prefix}*.gguf")):
                if p.is_file():
                    rel = p.name[len(llama_prefix):]
                    matching_rel.append(rel)
                    by_rel[rel] = p
            if matching_rel:
                if model.speculator_repo:
                    wanted_q = model.resolved_speculator_quant
                    picked = None
                    if wanted_q:
                        for rf in matching_rel:
                            if wanted_q.upper() in rf.upper():
                                picked = rf
                                break
                    picked = picked or matching_rel[0]
                    candidates.append(by_rel[picked])
                else:
                    sidecar = select_hf_sidecar_file(
                        matching_rel,
                        spec_type=model.resolved_spec_type,
                        preferred_quant=model.resolved_model_quant,
                    )
                    if sidecar and sidecar in by_rel:
                        candidates.append(by_rel[sidecar])

    snapshot = _latest_local_hf_snapshot_dir(spec_repo)
    if snapshot is not None:
        if model.speculator_file:
            p = snapshot / model.speculator_file
            if p.is_file():
                candidates.append(p)
        if detected_speculator_file:
            p = snapshot / detected_speculator_file
            if p.is_file():
                candidates.append(p)
        if not candidates:
            rel_files = _list_local_hf_cache_files(spec_repo)
            if model.speculator_repo:
                # Separate drafter repo: match preferred quant or first GGUF
                wanted_q = model.resolved_speculator_quant
                matched_rel: str | None = None
                if wanted_q:
                    for rf in sorted(rel_files):
                        if wanted_q.upper() in Path(rf).name.upper():
                            matched_rel = rf
                            break
                if matched_rel is None and rel_files:
                    matched_rel = sorted(rel_files)[0]
                if matched_rel:
                    candidates.append(snapshot / matched_rel)
            else:
                sidecar = select_hf_sidecar_file(
                    rel_files,
                    spec_type=model.resolved_spec_type,
                    preferred_quant=model.resolved_model_quant,
                )
                if sidecar:
                    candidates.append(snapshot / sidecar)

    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        info = inspect_gguf_file(path)
        if info is None:
            continue
        is_separate_draft = bool(
            model.speculator_repo
            or model.speculator_file
            or detected_speculator_file
            or _is_non_target_gguf_name(path.name)
        )
        chained_mtp = bool(
            is_separate_draft
            and info.nextn_predict_layers is not None
            and info.nextn_predict_layers > 1
        )
        if info.dflash_block_size is not None or info.nextn_predict_layers is not None:
            return info.dflash_block_size, info.nextn_predict_layers, chained_mtp

    return None, None, False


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
    """Inspect llama.cpp startup logs for actual/clamped draft length (e.g. DFlash block_size, ngram-cache n_draft).

    Returns `(effective_draft_n_max, detected_block_size)`.
    """
    if requested_draft_n_max <= 0:
        return requested_draft_n_max, None

    reported: int | None = None
    upper_bound: int | None = None
    block_size: int | None = None
    for line in log_lines:
        bs_match = _BLOCK_SIZE_RE.search(line)
        if bs_match:
            block_size = int(bs_match.group(1))
            if block_size > 1:
                bound = block_size - 1
                upper_bound = bound if upper_bound is None else min(upper_bound, bound)

        if not _NON_DRAFT_CLAMP_RE.search(line):
            clamp_match = _CLAMP_RE.search(line)
            if clamp_match:
                bound = int(clamp_match.group(1))
                upper_bound = bound if upper_bound is None else min(upper_bound, bound)

        trunc_match = _TRUNCATE_DRAFT_RE.search(line)
        if trunc_match:
            bound = int(trunc_match.group(1))
            upper_bound = bound if upper_bound is None else min(upper_bound, bound)

        for pattern in (_SPEC_N_MAX_RE, _SPEC_SIZE_M_RE, _SPEC_N_DRAFT_RE):
            m = pattern.search(line)
            if m:
                val = int(m.group(1))
                if reported is None:
                    reported = val
                elif val != requested_draft_n_max:
                    reported = val

    effective = reported if reported is not None else requested_draft_n_max
    if upper_bound is not None:
        effective = min(effective, upper_bound)
    return effective, block_size


def parse_speculation_logs(
    log_lines: Iterable[str],
    *,
    requested_spec_type: str,
    requested_draft_n_max: int,
    startup_logs_observed: bool | None = None,
) -> SpeculationStatus:
    """Verify speculation activation, draft length, and baseline isolation from llama.cpp startup logs."""
    lines = list(log_lines)
    logs_seen = startup_logs_observed if startup_logs_observed is not None else bool(lines)

    active_spec_types: list[str] = []
    auto_detected_spec_type: str | None = None
    mtp_context_created = False
    error_messages: list[str] = []

    for line in lines:
        impl_match = _ADDING_SPEC_IMPL_RE.search(line)
        if impl_match:
            impl_name = impl_match.group(1).strip()
            if impl_name and impl_name not in active_spec_types:
                active_spec_types.append(impl_name)

        auto_match = _AUTO_DETECT_SPEC_RE.search(line)
        if auto_match:
            auto_detected_spec_type = auto_match.group(1).strip()

        if _MTP_CONTEXT_RE.search(line):
            mtp_context_created = True

        if _SPEC_ERROR_RE.search(line):
            msg = line.strip()
            if msg and msg not in error_messages:
                error_messages.append(msg)

    loaded_target_path = parse_loaded_target_path(lines)
    loaded_target_file = _normalize_gguf_filename(loaded_target_path) if loaded_target_path else None
    loaded_draft_path: str | None = None

    if requested_draft_n_max == 0:
        # For baseline isolation checks, look for explicit draft-model loading or any sidecar GGUF download.
        loaded_draft_path = parse_loaded_draft_path(lines, spec_type=None)
        loaded_draft_file = (
            _normalize_gguf_filename(loaded_draft_path) if loaded_draft_path else None
        )
        if loaded_draft_file is None:
            for line in lines:
                cached = _CACHED_GGUF_RE.search(line)
                if cached:
                    raw_path = cached.group(1).strip().strip("'\"")
                    candidate = _normalize_gguf_filename(
                        raw_path,
                        prefixes_override=_ALL_SIDECAR_PREFIXES,
                    )
                    if candidate.lower().startswith(_ALL_SIDECAR_PREFIXES):
                        loaded_draft_path = raw_path
                        loaded_draft_file = candidate
                        break
        effective_n = 0
        block_size = None
    else:
        loaded_draft_path = parse_loaded_draft_path(lines, spec_type=requested_spec_type)
        loaded_draft_file = (
            _normalize_gguf_filename(loaded_draft_path, requested_spec_type)
            if loaded_draft_path
            else None
        )
        effective_n, block_size = parse_effective_draft_n_max(lines, requested_draft_n_max)

    warnings: list[str] = []
    silent_fallback = False

    if requested_draft_n_max == 0:
        non_none_active = [t for t in active_spec_types if t.lower() != "none"]
        if non_none_active:
            warnings.append(
                f"Baseline isolation violation: speculative implementation(s) {non_none_active} "
                "were activated when draft_n_max=0."
            )
        if loaded_draft_file is not None:
            warnings.append(
                f"Baseline isolation violation: draft model {loaded_draft_file!r} was loaded when draft_n_max=0."
            )
        if mtp_context_created:
            warnings.append(
                "Baseline isolation violation: MTP draft context was created when draft_n_max=0."
            )
    else:
        requested_types = [
            t.strip().lower()
            for t in requested_spec_type.split(",")
            if t.strip() and t.strip().lower() != "none"
        ]
        active_lower = [
            t.strip().lower()
            for t in active_spec_types
            if t.strip() and t.strip().lower() != "none"
        ]

        if error_messages:
            silent_fallback = True
            warnings.append("Speculation startup error: " + " | ".join(error_messages))

        if active_lower:
            if requested_types and requested_types[0] not in active_lower:
                silent_fallback = True
                warnings.append(
                    f"Silent fallback: requested spec_type={requested_spec_type!r} was not activated "
                    f"(active: {', '.join(active_spec_types)})."
                )
            elif requested_types and any(t not in active_lower for t in requested_types):
                missing = [t for t in requested_types if t not in active_lower]
                warnings.append(
                    f"Partial spec_type activation: requested={requested_types}, "
                    f"active={active_spec_types} (missing: {missing})."
                )
        elif logs_seen and not mtp_context_created:
            silent_fallback = True
            warnings.append(
                f"Silent fallback: no speculative implementation was activated in startup logs "
                f"for requested --spec-type {requested_spec_type}."
            )

        if auto_detected_spec_type and requested_types and auto_detected_spec_type.lower() not in requested_types:
            silent_fallback = True
            warnings.append(
                f"Silent fallback: llama.cpp auto-detected spec_type={auto_detected_spec_type!r} "
                f"instead of requested {requested_spec_type!r}."
            )

        if effective_n == 0:
            silent_fallback = True
            warnings.append(
                f"Silent fallback: requested draft_n_max={requested_draft_n_max} was reduced to 0."
            )
        elif effective_n != requested_draft_n_max:
            warnings.append(
                f"Requested draft_n_max={requested_draft_n_max} adjusted by llama.cpp to "
                f"effective_draft_n_max={effective_n}."
            )

    return SpeculationStatus(
        requested_spec_type="none" if requested_draft_n_max == 0 else requested_spec_type,
        requested_draft_n_max=requested_draft_n_max,
        effective_draft_n_max=effective_n,
        active_spec_types=active_spec_types,
        auto_detected_spec_type=auto_detected_spec_type,
        loaded_target_path=loaded_target_path,
        loaded_target_file=loaded_target_file,
        loaded_draft_path=loaded_draft_path,
        loaded_draft_file=loaded_draft_file,
        mtp_context_created=mtp_context_created,
        detected_block_size=block_size,
        error_messages=error_messages,
        startup_logs_observed=logs_seen,
        silent_fallback=silent_fallback,
        warnings=warnings,
    )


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


def _has_cli_flag(extra_args: list[str], flag_name: str) -> bool:
    """Return True if `flag_name` (as `--flag` or `--flag=val`) is already present in `extra_args`."""
    target = flag_name.lower()
    for tok in extra_args:
        flag, _, _ = tok.partition("=")
        if flag.lower() == target:
            return True
    return False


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
        if "ngram-mod" in spec_types:
            cmd.extend(["--spec-ngram-mod-n-max", str(draft_n_max)])
            # llama.cpp defaults --spec-ngram-mod-n-min to 48; scale it down when sweeping smaller n_max
            # so partial n-gram matches shorter than n_max aren't discarded unless the user explicitly overrides it.
            if draft_n_max < 48 and not _has_cli_flag(server.extra_args, "--spec-ngram-mod-n-min"):
                cmd.extend(["--spec-ngram-mod-n-min", str(draft_n_max // 2)])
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

    if not server.cache_prompt:
        cmd.append("--no-cache-prompt")

    if server.extra_args:
        _validate_cache_extra_args(server.extra_args, cache_prompt=server.cache_prompt)
        extra = _strip_speculation_extra_args(server.extra_args) if draft_n_max == 0 else list(server.extra_args)
        cmd.extend(extra)

    return cmd


def parse_llama_completion(data: dict[str, Any], latency_s: float) -> CompletionResponse:
    """Parse an OpenAI-compatible `/v1/chat/completions` payload from llama-server."""
    usage = data.get("usage") or {}
    raw_timings = data.get("timings") or {}

    content = ""
    reasoning_content = ""
    finish_reason: str | None = None
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message")
        if isinstance(message, dict):
            if isinstance(message.get("content"), str):
                content = message["content"]
            if isinstance(message.get("reasoning_content"), str):
                reasoning_content = message["reasoning_content"]
        elif isinstance(choice.get("text"), str):
            content = choice["text"]

    prompt_n = int(raw_timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    predicted_n = int(raw_timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    draft_n = int(raw_timings.get("draft_n") or 0)
    draft_n_accepted = int(raw_timings.get("draft_n_accepted") or 0)

    prompt_tokens_details = usage.get("prompt_tokens_details")
    cached_from_usage = (
        int(prompt_tokens_details.get("cached_tokens") or 0)
        if isinstance(prompt_tokens_details, dict)
        else 0
    )
    raw_cache_n = raw_timings.get("cache_n")
    cache_n = int(raw_cache_n) if isinstance(raw_cache_n, (int, float)) else cached_from_usage

    def _opt_float(key: str) -> float | None:
        val = raw_timings.get(key)
        return float(val) if isinstance(val, (int, float)) else None

    timings = CompletionTimings(
        prompt_n=prompt_n,
        predicted_n=predicted_n,
        draft_n=draft_n,
        draft_n_accepted=draft_n_accepted,
        cache_n=cache_n,
        prompt_ms=_opt_float("prompt_ms"),
        predicted_ms=_opt_float("predicted_ms"),
        prompt_per_second=_opt_float("prompt_per_second"),
        predicted_per_second=_opt_float("predicted_per_second"),
    )

    return CompletionResponse(
        content=content,
        reasoning_content=reasoning_content,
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
        self._log_lock = threading.Lock()
        self._log_tail: deque[str] = deque(maxlen=500)
        self._spec_log_lines: list[str] = []
        self._saw_startup_logs: bool = False
        self._log_file_handle: Any = None
        self._port: int | None = None
        self._last_cmd: list[str] = []
        self._gpu_memory_peak_mib: float | None = None
        self._requested_draft_n_max: int | None = None
        self._effective_draft_n_max: int | None = None
        self._detected_block_size: int | None = None
        self._detected_target_file: str | None = None
        self._detected_speculator_file: str | None = None
        self._detected_speculator_file_exact: bool = False
        self._target_quant_info: LoadedModelQuantInfo | None = None
        self._draft_quant_info: LoadedModelQuantInfo | None = None
        self._speculation_status: SpeculationStatus | None = None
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

    def detected_target_file(self) -> str | None:
        return self._detected_target_file

    def detected_speculator_file(self) -> str | None:
        return self._detected_speculator_file

    def target_quant_info(self) -> LoadedModelQuantInfo | None:
        return self._target_quant_info

    def draft_quant_info(self) -> LoadedModelQuantInfo | None:
        return self._draft_quant_info

    def speculation_status(self) -> SpeculationStatus | None:
        return self._speculation_status

    def _sample_gpu_memory(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        current = query_process_gpu_memory_mib(self._proc.pid)
        if current is None:
            return
        if self._gpu_memory_peak_mib is None or current > self._gpu_memory_peak_mib:
            self._gpu_memory_peak_mib = current

    def _probe_server_model_props(self) -> tuple[str | None, str | int | None, str | None]:
        """Query `GET /props` (with fallback to `GET /v1/models`) for loaded target path and ftype."""
        if self._client is None or self._port is None:
            return None, None, None
        model_path: str | None = None
        model_ftype: str | int | None = None
        ftype_source: str | None = None
        try:
            resp = self._client.get(f"{self.base_url}/props", timeout=5.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    raw_path = data.get("model_path")
                    if isinstance(raw_path, str):
                        stripped = raw_path.strip()
                        if stripped and stripped.lower() != "none":
                            model_path = stripped
                    raw_ftype = data.get("model_ftype")
                    if isinstance(raw_ftype, int) and not isinstance(raw_ftype, bool):
                        model_ftype = raw_ftype
                        ftype_source = "props"
                    elif isinstance(raw_ftype, str) and raw_ftype.strip():
                        model_ftype = raw_ftype.strip()
                        ftype_source = "props"
        except Exception:
            pass

        if model_ftype is None:
            try:
                resp = self._client.get(f"{self.base_url}/v1/models", timeout=5.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict):
                        entries = data.get("data")
                        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
                            meta = entries[0].get("meta")
                            if isinstance(meta, dict):
                                raw_ftype = meta.get("ftype")
                                if isinstance(raw_ftype, int) and not isinstance(raw_ftype, bool):
                                    model_ftype = raw_ftype
                                    ftype_source = "models_api"
                                elif isinstance(raw_ftype, str) and raw_ftype.strip():
                                    model_ftype = raw_ftype.strip()
                                    ftype_source = "models_api"
            except Exception:
                pass

        return model_path, model_ftype, ftype_source

    def runtime_metadata(self) -> dict[str, Any]:
        status = self._speculation_status
        t_info = self._target_quant_info
        d_info = self._draft_quant_info
        return {
            "backend": "llama.cpp",
            "llama_version": self._llama_version,
            "llama_cmd": self._last_cmd,
            "cache_prompt": self.server.cache_prompt,
            "detected_target_file": self._detected_target_file,
            "detected_speculator_file": self._detected_speculator_file,
            "target_quant_verified": t_info.verified_quant if t_info else None,
            "target_quant_source": t_info.source if t_info else None,
            "target_tensor_types": dict(t_info.tensor_types) if t_info else {},
            "draft_quant_verified": d_info.verified_quant if d_info else None,
            "draft_quant_source": d_info.source if d_info else None,
            "draft_tensor_types": dict(d_info.tensor_types) if d_info else {},
            "active_spec_types": list(status.active_spec_types) if status else [],
            "silent_fallback": status.silent_fallback if status else False,
            "speculation_warnings": list(status.warnings) if status else [],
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
                lower = stripped.lower()
                with self._log_lock:
                    self._saw_startup_logs = True
                    self._log_tail.append(stripped)
                    if len(self._spec_log_lines) < 2000 and any(k in lower for k in _SPEC_LOG_KEYWORDS):
                        self._spec_log_lines.append(stripped)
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
        with self._log_lock:
            lines = list(self._log_tail)[-max_lines:]
        return "\n".join(lines)

    def start(self, draft_n_max: int) -> None:
        self.stop()

        port = self.server.port if self.server.port > 0 else pick_free_port(self.server.host)
        self._port = port
        cmd = build_llama_serve_command(self.model, self.server, draft_n_max=draft_n_max, port=port)
        self._last_cmd = cmd
        with self._log_lock:
            self._log_tail.clear()
            self._spec_log_lines.clear()
            self._saw_startup_logs = False
        self._gpu_memory_peak_mib = None
        self._requested_draft_n_max = draft_n_max
        self._effective_draft_n_max = draft_n_max
        self._detected_block_size = None
        self._detected_target_file = None
        self._detected_speculator_file = None
        self._detected_speculator_file_exact = False
        self._target_quant_info = None
        self._draft_quant_info = None
        self._speculation_status = None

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
        # Snapshot captured speculation/startup logs and verify activation & baseline isolation.
        with self._log_lock:
            spec_lines = list(self._spec_log_lines)
            tail_snapshot = list(self._log_tail)
            logs_seen = self._saw_startup_logs
        combined_lines = list(dict.fromkeys([*spec_lines, *tail_snapshot]))
        requested_spec_type = "none" if draft_n_max == 0 else self.model.resolved_spec_type
        status = parse_speculation_logs(
            combined_lines,
            requested_spec_type=requested_spec_type,
            requested_draft_n_max=draft_n_max,
            startup_logs_observed=logs_seen,
        )
        self._speculation_status = status
        if status.detected_block_size is not None:
            self._detected_block_size = status.detected_block_size
        self._effective_draft_n_max = status.effective_draft_n_max

        if draft_n_max == 0:
            if status.warnings:
                details = "; ".join(status.warnings)
                self.stop()
                raise RuntimeError(
                    f"Baseline isolation check failed for draft_n_max=0: {details}\n"
                    f"Command: {' '.join(self._last_cmd)}"
                )
        else:
            if status.loaded_draft_file and not self._detected_speculator_file_exact:
                self._detected_speculator_file = status.loaded_draft_file

        # Verify actual loaded target & drafter quantizations via /props, GGUF headers, and loader logs.
        props_model_path, props_ftype_raw, props_source = self._probe_server_model_props()
        target_loader_ftype, draft_loader_ftype = parse_loader_file_types(combined_lines)
        effective_target_path = props_model_path or status.loaded_target_path
        spec_repo_base = (
            self.model.speculator_repo.rsplit(":", 1)[0]
            if self.model.speculator_repo and ":" in self.model.speculator_repo
            else self.model.speculator_repo
        )
        target_q_info, draft_q_info = verify_loaded_quantizations(
            target_path=effective_target_path,
            props_ftype_raw=props_ftype_raw,
            props_source=props_source,
            target_loader_ftype=target_loader_ftype,
            draft_path=status.loaded_draft_path,
            draft_loader_ftype=draft_loader_ftype,
            draft_n_max=draft_n_max,
            requested_spec_type=requested_spec_type,
            mtp_context_created=status.mtp_context_created,
            model_repo_base=self.model.model_repo_base,
            speculator_repo_base=spec_repo_base,
        )
        self._target_quant_info = target_q_info
        self._draft_quant_info = draft_q_info
        status.target_quant_info = target_q_info
        status.draft_quant_info = draft_q_info
        if target_q_info is not None:
            if target_q_info.file_path:
                status.loaded_target_path = target_q_info.file_path
            if target_q_info.file_name:
                status.loaded_target_file = target_q_info.file_name
                self._detected_target_file = target_q_info.file_name
            for warn in target_q_info.warnings:
                if warn not in status.warnings:
                    status.warnings.append(warn)
        if draft_q_info is not None:
            if draft_q_info.file_name and not self._detected_speculator_file_exact and status.loaded_draft_path:
                self._detected_speculator_file = draft_q_info.file_name
            for warn in draft_q_info.warnings:
                if warn not in status.warnings:
                    status.warnings.append(warn)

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
            "cache_prompt": self.server.cache_prompt,
        }
        if generation.seed is not None:
            payload["seed"] = generation.seed
        if generation.extra_body:
            payload.update(generation.extra_body)
            payload["stream"] = False
            if not self.server.cache_prompt:
                payload["cache_prompt"] = False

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
