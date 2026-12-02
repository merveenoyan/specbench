from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

import gguf

from speculation_benchmark.config import extract_quant_label, is_quantized_label

_KNOWN_LLAMA_FTYPES: frozenset[str] = frozenset(
    member.name.removeprefix("ALL_").removeprefix("MOSTLY_")
    for member in gguf.LlamaFileType
    if member != gguf.LlamaFileType.GUESSED
)
_KNOWN_GGML_TYPES: frozenset[str] = frozenset(member.name for member in gguf.GGMLQuantizationType)
_FLOAT_GGML_TYPES: frozenset[str] = frozenset(
    {
        gguf.GGMLQuantizationType.F32.name,
        gguf.GGMLQuantizationType.F16.name,
        gguf.GGMLQuantizationType.BF16.name,
        gguf.GGMLQuantizationType.F64.name,
    }
)
_MTP_TENSOR_RE = re.compile(r"(?:^|[._-])(?:mtp|nextn)(?:[._-]|$)", re.IGNORECASE)
_K_FAMILY_RE = re.compile(r"^(Q[2-8]_K)(?:_(S|M|L|XL))?$")
_SIZE_WORDS = {"small": "S", "medium": "M", "large": "L"}


def _ftype_id_to_label(file_type_id: int) -> str | None:
    """Resolve a GGUF `general.file_type` integer via `gguf.LlamaFileType`."""
    if file_type_id == int(gguf.LlamaFileType.GUESSED):
        return None
    base = file_type_id & ~int(gguf.LlamaFileType.GUESSED)
    try:
        member = gguf.LlamaFileType(base)
    except ValueError:
        return None
    return member.name.removeprefix("ALL_").removeprefix("MOSTLY_")


@dataclass
class GGUFQuantInfo:
    """Quantization metadata read directly from a local GGUF file via `gguf.GGUFReader`."""

    path: str
    architecture: str | None = None
    file_type_id: int | None = None
    file_type_label: str | None = None
    quantization_version: int | None = None
    split_count: int = 1
    weight_tensor_types: dict[str, int] = field(default_factory=dict)
    weight_tensor_elements: dict[str, int] = field(default_factory=dict)
    mtp_tensor_types: dict[str, int] = field(default_factory=dict)
    mtp_tensor_elements: dict[str, int] = field(default_factory=dict)
    dominant_weight_type: str | None = None
    inferred_quant: str | None = None
    is_quantized: bool | None = None
    mtp_quant: str | None = None
    mtp_is_quantized: bool | None = None
    header_tensor_mismatch: bool = False
    dflash_block_size: int | None = None
    nextn_predict_layers: int | None = None


@dataclass
class LoadedModelQuantInfo:
    """Verified runtime quantization metadata for a loaded target or drafter model."""

    file_path: str | None = None
    file_name: str | None = None
    verified_quant: str | None = None
    verified_is_quantized: bool | None = None
    source: str | None = None
    gguf_file_type: str | None = None
    props_ftype: str | None = None
    tensor_types: dict[str, int] = field(default_factory=dict)
    mtp_tensor_types: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    dflash_block_size: int | None = None
    nextn_predict_layers: int | None = None


@dataclass
class ResolvedQuant:
    """Final quantization decision combining verified runtime info with config/filename metadata."""

    quant: str | None
    is_quantized: bool | None
    verified_quant: str | None
    source: str
    verified: bool
    mismatch_warning: str | None = None


def normalize_llama_ftype_name(raw: str | int | None) -> str | None:
    """Convert a `llama_ftype` ID (from `/v1/models`) or `llama_ftype_name()` string (from `/props` or logs) to a canonical quant label."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return _ftype_id_to_label(raw)
    text = raw.strip()
    if text.isdigit():
        return _ftype_id_to_label(int(text))
    if text.lower().startswith("(guessed)"):
        text = text[len("(guessed)") :].strip()
    if text.lower().startswith("all "):
        text = text[4:].strip()
    if not text or "unknown" in text.lower():
        return None

    head, sep, tail = text.partition(" - ")
    head_clean = head.strip()
    if head_clean.lower() == "iq3_s mix":
        return "IQ3_M"

    head_norm = _canonical_alias(head_clean.replace(" ", "_"))
    if sep:
        size = _SIZE_WORDS.get(tail.strip().lower())
        if size is not None:
            candidate = f"{head_norm}_{size}"
            if candidate in _KNOWN_LLAMA_FTYPES:
                return candidate
            if head_norm in _KNOWN_LLAMA_FTYPES:
                return head_norm

    if head_norm in _KNOWN_LLAMA_FTYPES or head_norm in _KNOWN_GGML_TYPES:
        return head_norm
    return extract_quant_label(None, head_norm)


def _canonical_alias(label: str) -> str:
    norm = label.strip().upper()
    if norm.startswith("UD-"):
        norm = norm[3:]
    norm = re.sub(r"[-_]IMAT$", "", norm)
    aliases = {
        "FP32": "F32",
        "FP16": "F16",
        "FP8": "F8_E4M3",
        "FP8_E4M3": "F8_E4M3",
        "MXFP4": "MXFP4_MOE",
        "Q2_K_M": "Q2_K",
    }
    return aliases.get(norm, norm)


def quant_labels_compatible(claimed: str | None, verified: str | None) -> bool:
    """Return True when `claimed` (config/filename) and `verified` (GGUF/runtime) describe the same quant family."""
    if not claimed or not verified:
        return True
    c = _canonical_alias(claimed)
    v = _canonical_alias(verified)
    if c == v:
        return True
    if "Q8_0" in {c, v} and {c, v} <= {"Q8_0", "Q8_K", "Q8_K_XL"}:
        return True
    cm = _K_FAMILY_RE.match(c)
    vm = _K_FAMILY_RE.match(v)
    if cm and vm and cm.group(1) == vm.group(1):
        # Compatible if either is the bare K-quant tensor type (`Q4_K` vs `Q4_K_M`)
        # or a dynamic/non-enum size tag (`Q4_K_XL` / `Q4_K_L` vs `Q4_K_M`).
        if cm.group(2) is None or vm.group(2) is None:
            return True
        if c not in _KNOWN_LLAMA_FTYPES or v not in _KNOWN_LLAMA_FTYPES:
            return True
    return False


def _dominant_type_by_elements(
    elements_by_type: dict[str, int],
    counts_by_type: dict[str, int],
) -> tuple[str | None, bool | None]:
    """Return `(dominant_ggml_type, is_quantized)` from 2D+ weight tensor statistics."""
    if not elements_by_type and not counts_by_type:
        return None, None
    weights = elements_by_type or counts_by_type
    quant_weights = {t: w for t, w in weights.items() if t not in _FLOAT_GGML_TYPES}
    if quant_weights:
        dominant = max(quant_weights.items(), key=lambda item: item[1])[0]
        return dominant, True
    dominant = max(weights.items(), key=lambda item: item[1])[0]
    return dominant, False


def _field_str(reader: gguf.GGUFReader, key: str) -> str | None:
    field_obj = reader.get_field(key)
    if field_obj is None:
        return None
    val = field_obj.contents()
    return val if isinstance(val, str) else None


def _field_int(reader: gguf.GGUFReader, key: str) -> int | None:
    field_obj = reader.get_field(key)
    if field_obj is None:
        return None
    val = field_obj.contents()
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=32)
def _inspect_gguf_cached(
    resolved_path: str,
    mtime_ns: int,
    size_bytes: int,
) -> GGUFQuantInfo | None:
    del mtime_ns, size_bytes  # Cache key components only.
    reader: gguf.GGUFReader | None = None
    try:
        reader = gguf.GGUFReader(resolved_path, "r")
        architecture = _field_str(reader, gguf.Keys.General.ARCHITECTURE)
        file_type_id = _field_int(reader, gguf.Keys.General.FILE_TYPE)
        quantization_version = _field_int(reader, gguf.Keys.General.QUANTIZATION_VERSION)
        split_count_val = _field_int(reader, gguf.Keys.Split.LLM_KV_SPLIT_COUNT)
        split_count = split_count_val if split_count_val is not None and split_count_val >= 1 else 1
        dflash_block_size = _field_int(reader, "dflash.block_size")
        if dflash_block_size is None and architecture:
            dflash_block_size = _field_int(reader, f"{architecture}.block_size")
        if dflash_block_size is not None and dflash_block_size <= 0:
            dflash_block_size = None
        nextn_predict_layers = (
            _field_int(reader, f"{architecture}.nextn_predict_layers")
            if architecture
            else None
        )
        if nextn_predict_layers is not None and nextn_predict_layers <= 0:
            nextn_predict_layers = None

        weight_tensor_types: dict[str, int] = {}
        weight_tensor_elements: dict[str, int] = {}
        mtp_tensor_types: dict[str, int] = {}
        mtp_tensor_elements: dict[str, int] = {}

        for tensor in reader.tensors:
            if len(tensor.shape) < 2:
                continue
            tlabel = tensor.tensor_type.name
            n_elems = int(tensor.n_elements)
            weight_tensor_types[tlabel] = weight_tensor_types.get(tlabel, 0) + 1
            weight_tensor_elements[tlabel] = weight_tensor_elements.get(tlabel, 0) + n_elems
            if _MTP_TENSOR_RE.search(tensor.name):
                mtp_tensor_types[tlabel] = mtp_tensor_types.get(tlabel, 0) + 1
                mtp_tensor_elements[tlabel] = mtp_tensor_elements.get(tlabel, 0) + n_elems
    except Exception:
        return None
    finally:
        if reader is not None:
            mmap_obj = getattr(reader.data, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass

    file_type_label = _ftype_id_to_label(file_type_id) if file_type_id is not None else None

    dominant_weight_type, tensors_is_quantized = _dominant_type_by_elements(
        weight_tensor_elements,
        weight_tensor_types,
    )
    mtp_quant, mtp_is_quantized = _dominant_type_by_elements(
        mtp_tensor_elements,
        mtp_tensor_types,
    )

    header_is_quantized = is_quantized_label(file_type_label)
    header_tensor_mismatch = False
    if (
        file_type_label is not None
        and dominant_weight_type is not None
        and split_count <= 1
        and header_is_quantized is not None
        and tensors_is_quantized is not None
        and header_is_quantized != tensors_is_quantized
    ):
        # E.g. `general.file_type` claims BF16 while 2D+ weight tensors are Q4_K, or vice versa.
        header_tensor_mismatch = True

    if header_tensor_mismatch:
        inferred_quant = dominant_weight_type
        is_quantized = tensors_is_quantized
    else:
        inferred_quant = file_type_label or dominant_weight_type
        if tensors_is_quantized is True:
            is_quantized = True
        elif header_is_quantized is True:
            is_quantized = True
        elif split_count <= 1 and tensors_is_quantized is not None:
            is_quantized = tensors_is_quantized
        else:
            is_quantized = header_is_quantized if header_is_quantized is not None else tensors_is_quantized

    return GGUFQuantInfo(
        path=resolved_path,
        architecture=architecture,
        file_type_id=file_type_id,
        file_type_label=file_type_label,
        quantization_version=quantization_version,
        split_count=split_count,
        weight_tensor_types=weight_tensor_types,
        weight_tensor_elements=weight_tensor_elements,
        mtp_tensor_types=mtp_tensor_types,
        mtp_tensor_elements=mtp_tensor_elements,
        dominant_weight_type=dominant_weight_type,
        inferred_quant=inferred_quant,
        is_quantized=is_quantized,
        mtp_quant=mtp_quant,
        mtp_is_quantized=mtp_is_quantized,
        header_tensor_mismatch=header_tensor_mismatch,
        dflash_block_size=dflash_block_size,
        nextn_predict_layers=nextn_predict_layers,
    )


def inspect_gguf_file(path: str | Path) -> GGUFQuantInfo | None:
    """Read GGUF header metadata and 2D+ tensor types using `gguf.GGUFReader`.

    Results are cached per `(resolved_path, mtime_ns, size)` so multi-step sweeps inspect each
    local GGUF file at most once. Returns `None` if `path` does not exist or cannot be parsed.
    """
    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        st = file_path.stat()
        resolved = str(file_path.resolve())
    except OSError:
        return None
    return _inspect_gguf_cached(resolved, st.st_mtime_ns, st.st_size)


def resolve_verified_quant(
    *,
    role: Literal["target", "drafter"],
    explicit_quant: str | None = None,
    inferred_quant: str | None = None,
    fallback_quant: str | None = None,
    verified_info: LoadedModelQuantInfo | None = None,
) -> ResolvedQuant:
    """Resolve final quantization metadata, verifying against actual loaded runtime/GGUF info.

    Precedence:
    - When `verified_info` provides an actual loaded quantization:
      - If compatible with `explicit_quant` or `inferred_quant` (e.g. `Q4_K_XL` / `UD-Q4_K_XL`
        with GGUF `file_type=Q4_K_M`), preserve the more specific compatible label while recording
        `verified_quant` and `verified=True`.
      - If incompatible (e.g. filename/override claims `Q8_0` or `BF16` while the loaded model is
        actually `Q4_K_M`), prefer the actual loaded quantization and return a mismatch warning.
      - If no explicit/inferred quant was given, populate directly from `verified_info`.
    - When no runtime verification is available, fall back to `explicit_quant`, then
      `inferred_quant`, then `fallback_quant`, with `verified=False`.
    """
    role_title = "Target" if role == "target" else "Drafter"
    claimed = explicit_quant or inferred_quant
    claimed_source = "config" if explicit_quant else ("filename" if inferred_quant else "")

    if verified_info is not None and verified_info.verified_quant:
        v_quant = verified_info.verified_quant
        v_is_q = (
            verified_info.verified_is_quantized
            if verified_info.verified_is_quantized is not None
            else is_quantized_label(v_quant)
        )
        v_src = verified_info.source or "runtime"
        if claimed:
            if quant_labels_compatible(claimed, v_quant):
                return ResolvedQuant(
                    quant=claimed,
                    is_quantized=v_is_q,
                    verified_quant=v_quant,
                    source=v_src,
                    verified=True,
                )
            claimed_desc = "configured" if explicit_quant else "filename/repo inferred"
            return ResolvedQuant(
                quant=v_quant,
                is_quantized=v_is_q,
                verified_quant=v_quant,
                source=v_src,
                verified=True,
                mismatch_warning=(
                    f"{role_title} quantization mismatch: {claimed_desc} {claimed!r} "
                    f"conflicts with actual loaded model {v_quant!r} (verified via {v_src}). "
                    f"Using verified {v_quant!r}."
                ),
            )
        return ResolvedQuant(
            quant=v_quant,
            is_quantized=v_is_q,
            verified_quant=v_quant,
            source=v_src,
            verified=True,
        )

    final_quant = claimed or fallback_quant
    source = claimed_source or ("target_fallback" if fallback_quant else "")
    return ResolvedQuant(
        quant=final_quant,
        is_quantized=is_quantized_label(final_quant),
        verified_quant=None,
        source=source,
        verified=False,
    )
