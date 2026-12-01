from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from speculation_benchmark.config import SuiteSpec
from speculation_benchmark.suites.base import (
    BenchmarkSample,
    build_chat_messages,
    encode_image_to_data_url,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLED_SUITES_DIR = Path(__file__).resolve().parent / "bundled"
DEFAULT_SUITES_DIR = (REPO_ROOT / "suites") if (REPO_ROOT / "suites").is_dir() else BUNDLED_SUITES_DIR


@dataclass(frozen=True)
class SuitePreset:
    name: str
    description: str
    kind: str  # "hf" | "hf_jsonl" | "local" | "aa_briefcase_lite"
    target: str
    hf_config: str | None = None
    hf_split: str = "test"
    hf_filename: str | None = None
    prompt_column: str | None = None
    image_columns: tuple[str, ...] = ()
    id_column: str | None = None
    options_column: str | None = None
    system_prompt: str | None = None


SUITE_PRESETS: dict[str, SuitePreset] = {
    "coding": SuitePreset(
        name="coding",
        description="Artificial Analysis SWE-Atlas-QnA-AA (124 software engineering questions across Go/Python/C/TS)",
        kind="hf",
        target="ArtificialAnalysis/SWE-Atlas-QnA-AA",
        hf_split="test",
        prompt_column="prompt",
        id_column="task_id",
        system_prompt="You are an expert software engineer. Provide a clear, technically accurate, and thorough answer.",
    ),
    "swe-atlas-qna": SuitePreset(
        name="swe-atlas-qna",
        description="Alias for ArtificialAnalysis/SWE-Atlas-QnA-AA",
        kind="hf",
        target="ArtificialAnalysis/SWE-Atlas-QnA-AA",
        hf_split="test",
        prompt_column="prompt",
        id_column="task_id",
        system_prompt="You are an expert software engineer. Provide a clear, technically accurate, and thorough answer.",
    ),
    "livecodebench": SuitePreset(
        name="livecodebench",
        description="LiveCodeBench code generation problems (livecodebench/code_generation_lite, release v6)",
        kind="hf_jsonl",
        target="livecodebench/code_generation_lite",
        hf_split="test",
        hf_filename="test6.jsonl",
        prompt_column="question_content",
        id_column="question_id",
        system_prompt="Write a clean, correct Python solution enclosed in a markdown code block.",
    ),
    "multimodal": SuitePreset(
        name="multimodal",
        description="MMMU Pro (standard 4 options) — Artificial Analysis multimodal evaluation dataset",
        kind="hf",
        target="MMMU/MMMU_Pro",
        hf_config="standard (4 options)",
        hf_split="test",
        prompt_column="question",
        image_columns=("image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7"),
        id_column="id",
        options_column="options",
        system_prompt="Analyze the provided image(s) carefully, show concise reasoning, and give the final answer.",
    ),
    "mmmu-pro": SuitePreset(
        name="mmmu-pro",
        description="Alias for MMMU/MMMU_Pro (standard 4 options)",
        kind="hf",
        target="MMMU/MMMU_Pro",
        hf_config="standard (4 options)",
        hf_split="test",
        prompt_column="question",
        image_columns=("image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7"),
        id_column="id",
        options_column="options",
        system_prompt="Analyze the provided image(s) carefully, show concise reasoning, and give the final answer.",
    ),
    "smoke-coding": SuitePreset(
        name="smoke-coding",
        description="Local offline coding smoke suite (suites/coding_smoke.jsonl)",
        kind="local",
        target=str(DEFAULT_SUITES_DIR / "coding_smoke.jsonl"),
    ),
    "smoke-multimodal": SuitePreset(
        name="smoke-multimodal",
        description="Local offline multimodal smoke suite (suites/multimodal_smoke.jsonl)",
        kind="local",
        target=str(DEFAULT_SUITES_DIR / "multimodal_smoke.jsonl"),
    ),
    "aa-briefcase-lite": SuitePreset(
        name="aa-briefcase-lite",
        description="Artificial Analysis AA-Briefcase-Lite (4 commercial due-diligence knowledge-work tasks)",
        kind="aa_briefcase_lite",
        target="ArtificialAnalysis/AA-Briefcase-Lite",
        system_prompt=(
            "You are a senior private-equity analyst working on a commercial due-diligence engagement. "
            "Produce a thorough, structured, publication-grade deliverable draft directly in your response."
        ),
    ),
    "knowledge-work": SuitePreset(
        name="knowledge-work",
        description="Alias for ArtificialAnalysis/AA-Briefcase-Lite",
        kind="aa_briefcase_lite",
        target="ArtificialAnalysis/AA-Briefcase-Lite",
        system_prompt=(
            "You are a senior private-equity analyst working on a commercial due-diligence engagement. "
            "Produce a thorough, structured, publication-grade deliverable draft directly in your response."
        ),
    ),
}


def _format_options(raw_options: Any) -> str:
    if raw_options is None:
        return ""
    options: list[Any]
    if isinstance(raw_options, str):
        stripped = raw_options.strip()
        if not stripped:
            return ""
        try:
            parsed = ast.literal_eval(stripped)
            options = parsed if isinstance(parsed, list) else [stripped]
        except Exception:
            options = [stripped]
    elif isinstance(raw_options, list):
        options = raw_options
    else:
        return ""

    if not options:
        return ""
    lines = ["Options:"]
    for idx, opt in enumerate(options):
        label = chr(ord("A") + idx)
        lines.append(f"({label}) {opt}")
    return "\n".join(lines)


def _normalize_existing_messages(
    raw_messages: list[dict[str, Any]],
    base_dir: Path | None,
) -> tuple[list[dict[str, Any]], bool]:
    normalized: list[dict[str, Any]] = []
    has_images = False
    for msg in raw_messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, list):
            parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    url_obj = part.get("image_url") or {}
                    raw_url = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
                    if raw_url:
                        data_url = encode_image_to_data_url(raw_url, base_dir=base_dir)
                        parts.append({"type": "image_url", "image_url": {"url": data_url}})
                        has_images = True
                elif part.get("type") == "image":
                    raw_img = part.get("image") or part.get("path")
                    if raw_img:
                        data_url = encode_image_to_data_url(raw_img, base_dir=base_dir)
                        parts.append({"type": "image_url", "image_url": {"url": data_url}})
                        has_images = True
                else:
                    parts.append(part)
            normalized.append({"role": role, "content": parts})
        else:
            normalized.append({"role": role, "content": str(content or "")})
    return normalized, has_images


def _load_local_file(path: Path, spec: SuiteSpec) -> list[BenchmarkSample]:
    if not path.exists():
        raise FileNotFoundError(f"Curated suite file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif path.suffix.lower() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"JSON suite {path} must be a top-level list of sample objects.")
        rows = loaded
    else:
        raise ValueError(f"Unsupported local suite file format: {path.suffix} (use .jsonl or .json)")

    samples: list[BenchmarkSample] = []
    base_dir = path.parent
    for idx, row in enumerate(rows):
        if spec.limit is not None and len(samples) >= spec.limit:
            break
        if not isinstance(row, dict):
            continue

        sample_id = str(row.get(spec.id_column or "id") or row.get("sample_id") or f"{spec.capability}-{idx}")
        capability = str(row.get("capability") or spec.capability)
        sys_prompt = row.get("system_prompt") or spec.system_prompt

        if "messages" in row and isinstance(row["messages"], list):
            messages, has_images = _normalize_existing_messages(row["messages"], base_dir=base_dir)
            if sys_prompt and (not messages or messages[0].get("role") != "system"):
                messages = [{"role": "system", "content": sys_prompt}, *messages]
        else:
            prompt_text = _detect_prompt(row, spec.prompt_column) or ""
            if not prompt_text:
                continue
            images_raw = row.get("images")
            if images_raw is None and row.get("image") is not None:
                images_raw = [row["image"]]
            messages, has_images = build_chat_messages(
                prompt=prompt_text,
                images=images_raw if isinstance(images_raw, list) else None,
                system_prompt=sys_prompt,
                base_dir=base_dir,
            )

        meta = {
            k: v
            for k, v in row.items()
            if k not in {"id", "sample_id", "prompt", "question", "messages", "images", "image", "system_prompt"}
        }
        samples.append(
            BenchmarkSample(
                sample_id=sample_id,
                capability=capability,
                source_dataset=str(path),
                messages=messages,
                has_images=has_images,
                metadata=meta,
            )
        )

    if not samples:
        raise RuntimeError(f"No usable samples loaded from {path}")
    return samples


_AUTO_PROMPT_COLUMNS: tuple[str, ...] = (
    "prompt",
    "question",
    "question_content",
    "instruction",
    "problem",
    "query",
    "input",
    "text",
    "content",
)

_SPLIT_PRIORITY: tuple[str, ...] = ("test", "validation", "val", "dev", "train")

_SHAREGPT_ROLE_MAP: dict[str, str] = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "system": "system",
}


def _detect_prompt(row: dict[str, Any], preferred_col: str | None) -> str | None:
    candidates = [preferred_col] if preferred_col else []
    candidates.extend(_AUTO_PROMPT_COLUMNS)
    for key in candidates:
        if not key:
            continue
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    turns = row.get("turns")
    if isinstance(turns, list) and turns:
        first = str(turns[0]).strip()
        if first:
            return first
    return None


def _extract_chat_messages(
    row: dict[str, Any],
    *,
    preferred_col: str | None,
    images: list[Any],
    system_prompt: str | None,
) -> tuple[list[dict[str, Any]], bool] | None:
    """Normalize OpenAI `messages` or ShareGPT `conversations` columns to raw chat messages.

    Trailing assistant turns are stripped so the target model generates a fresh completion,
    while llama-server applies the target model's own GGUF chat template.
    """
    chat_candidates = [preferred_col] if preferred_col else []
    chat_candidates.extend(["messages", "conversations"])
    raw_turns: list[Any] | None = None
    for key in chat_candidates:
        if not key:
            continue
        val = row.get(key)
        if isinstance(val, list) and val and isinstance(val[0], dict):
            raw_turns = val
            break
    if not raw_turns:
        return None

    normalized_input: list[dict[str, Any]] = []
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        if "role" in turn:
            role = str(turn.get("role", "user")).strip().lower()
            content = turn.get("content")
        elif "from" in turn:
            role = _SHAREGPT_ROLE_MAP.get(str(turn.get("from", "human")).strip().lower(), "user")
            content = turn.get("value", turn.get("content"))
        else:
            continue
        normalized_input.append({"role": role, "content": content})

    # Drop trailing assistant turns so we prompt the model to generate the response
    while normalized_input and normalized_input[-1].get("role") == "assistant":
        normalized_input.pop()

    if not normalized_input or not any(m.get("role") == "user" for m in normalized_input):
        return None

    messages, has_images = _normalize_existing_messages(normalized_input, base_dir=None)
    if system_prompt and (not messages or messages[0].get("role") != "system"):
        messages = [{"role": "system", "content": system_prompt}, *messages]

    if images and not has_images:
        # Attach row-level images to the final user turn
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].get("role") == "user":
                user_content = messages[idx].get("content")
                parts: list[dict[str, Any]] = (
                    list(user_content)
                    if isinstance(user_content, list)
                    else [{"type": "text", "text": str(user_content or "")}]
                )
                for img in images:
                    data_url = encode_image_to_data_url(img)
                    parts.append({"type": "image_url", "image_url": {"url": data_url}})
                messages[idx]["content"] = parts
                has_images = True
                break

    return messages, has_images


def _parse_hf_source(raw: str) -> tuple[str, dict[str, str]]:
    """Parse `hf:<repo_id>[?config=...&split=...&prompt_column=...&image_columns=...&id_column=...]`."""
    body = raw.removeprefix("hf:").strip()
    if "?" not in body:
        return body, {}
    repo_part, query_part = body.split("?", 1)
    parsed = parse_qs(query_part, keep_blank_values=False)
    params = {k.strip(): v[-1].strip() for k, v in parsed.items() if v}
    return repo_part.strip(), params


def _resolve_hf_config_and_split(
    repo_id: str,
    hf_config: str | None,
    hf_split: str | None,
) -> tuple[str | None, str]:
    """Auto-detect dataset config (when unambiguous) and split (test -> validation -> val -> dev -> train)."""
    from datasets import get_dataset_config_names, get_dataset_split_names

    resolved_config = hf_config
    if resolved_config is None:
        try:
            configs = get_dataset_config_names(repo_id)
        except Exception:
            configs = []
        if len(configs) == 1:
            resolved_config = configs[0]
        elif "default" in configs:
            resolved_config = "default"
        elif len(configs) > 1:
            preview = ", ".join(configs[:8])
            suffix = f" (+{len(configs) - 8} more)" if len(configs) > 8 else ""
            raise ValueError(
                f"Dataset {repo_id!r} has multiple configs ({preview}{suffix}). "
                f"Specify one with `hf:{repo_id}?config=<name>` or `hf_config` in YAML."
            )

    if hf_split:
        return resolved_config, hf_split

    try:
        splits = list(get_dataset_split_names(repo_id, config_name=resolved_config))
    except Exception:
        splits = []

    for preferred in _SPLIT_PRIORITY:
        if preferred in splits:
            return resolved_config, preferred
    if splits:
        return resolved_config, splits[0]
    return resolved_config, "test"


def _extract_images(row: dict[str, Any], image_columns: list[str] | None) -> list[Any]:
    cols = image_columns if image_columns else [
        "image",
        "images",
        "img",
        "image_1",
        "image_2",
        "image_3",
        "image_4",
        "image_5",
        "image_6",
        "image_7",
    ]
    found: list[Any] = []
    for col in cols:
        if col not in row:
            continue
        val = row[col]
        if val is None:
            continue
        if isinstance(val, list):
            found.extend(item for item in val if item is not None)
        else:
            found.append(val)
    return found


def _load_hf_dataset(
    repo_id: str,
    spec: SuiteSpec,
    preset: SuitePreset | None = None,
    query_params: dict[str, str] | None = None,
) -> list[BenchmarkSample]:
    from datasets import load_dataset

    qp = query_params or {}
    raw_config = (
        spec.hf_config
        if spec.hf_config is not None
        else qp.get("config", preset.hf_config if preset else None)
    )
    raw_split = (
        spec.hf_split
        if spec.hf_split is not None
        else qp.get("split", preset.hf_split if preset else None)
    )
    hf_config, hf_split = _resolve_hf_config_and_split(repo_id, raw_config, raw_split)

    prompt_col = spec.prompt_column or qp.get("prompt_column") or (preset.prompt_column if preset else None)
    qp_image_cols = [c.strip() for c in qp["image_columns"].split(",") if c.strip()] if qp.get("image_columns") else None
    image_cols = spec.image_columns or qp_image_cols or (list(preset.image_columns) if preset and preset.image_columns else None)
    id_col = spec.id_column or qp.get("id_column") or (preset.id_column if preset else None)
    options_col = preset.options_column if preset else "options"
    sys_prompt = spec.system_prompt if spec.system_prompt is not None else (preset.system_prompt if preset else None)

    split_expr = f"{hf_split}[:{spec.limit}]" if (spec.limit is not None and "[" not in hf_split) else hf_split
    try:
        ds = load_dataset(repo_id, name=hf_config, split=split_expr)
    except Exception:
        ds = load_dataset(repo_id, name=hf_config, split=hf_split)

    samples: list[BenchmarkSample] = []
    for idx, row_raw in enumerate(ds):
        if spec.limit is not None and len(samples) >= spec.limit:
            break
        row = dict(row_raw)
        images = _extract_images(row, image_cols)

        chat_result = _extract_chat_messages(
            row,
            preferred_col=prompt_col,
            images=images,
            system_prompt=sys_prompt,
        )
        if chat_result is not None:
            messages, has_images = chat_result
        else:
            prompt_text = _detect_prompt(row, prompt_col)
            if not prompt_text:
                continue

            if options_col and row.get(options_col) is not None:
                opts_text = _format_options(row[options_col])
                if opts_text:
                    prompt_text = f"{prompt_text}\n\n{opts_text}"

            messages, has_images = build_chat_messages(
                prompt=prompt_text,
                images=images,
                system_prompt=sys_prompt,
            )

        sample_id = str(
            (row.get(id_col) if id_col else None)
            or row.get("id")
            or row.get("task_id")
            or row.get("question_id")
            or f"{spec.capability}-{idx}"
        )

        source_label = f"{repo_id}" + (f"/{hf_config}" if hf_config else "") + f"[{hf_split}]"
        samples.append(
            BenchmarkSample(
                sample_id=sample_id,
                capability=spec.capability,
                source_dataset=source_label,
                messages=messages,
                has_images=has_images,
                metadata={
                    k: str(v)[:200]
                    for k, v in row.items()
                    if isinstance(v, (str, int, float, bool)) and k not in {prompt_col, "prompt", "question", "options"}
                },
            )
        )

    if not samples:
        raise RuntimeError(
            f"No usable samples loaded from HF dataset {repo_id!r} (config={hf_config!r}, split={hf_split!r}). "
            "Pass ?prompt_column=<col> if your prompt column has a custom name."
        )
    return samples


def _load_aa_briefcase_lite(
    repo_id: str,
    spec: SuiteSpec,
    preset: SuitePreset,
) -> list[BenchmarkSample]:
    """Load ArtificialAnalysis/AA-Briefcase-Lite tasks with inlined scenario, week, and task briefs."""
    from huggingface_hub import hf_hub_download

    def _read_repo_text(filename: str) -> str:
        local_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        return Path(local_path).read_text(encoding="utf-8").strip()

    tasks_text = _read_repo_text("tasks.jsonl")
    task_rows = [json.loads(line) for line in tasks_text.splitlines() if line.strip()]

    text_cache: dict[str, str] = {}

    def _cached_text(filename: str) -> str:
        if filename not in text_cache:
            text_cache[filename] = _read_repo_text(filename)
        return text_cache[filename]

    sys_prompt = spec.system_prompt if spec.system_prompt is not None else preset.system_prompt
    samples: list[BenchmarkSample] = []

    for row in task_rows:
        if spec.limit is not None and len(samples) >= spec.limit:
            break

        task_id = str(row["task_id"])
        scenario_overview = _cached_text(row["scenario_overview_path"])
        week_overview = _cached_text(row["week_overview_path"])
        task_brief = _cached_text(row["task_md_path"])
        deliverables = row.get("deliverable_filenames") or []
        source_files = [*(row.get("shared_files") or []), *(row.get("week_files") or [])]

        deliverables_block = "\n".join(f"- {name}" for name in deliverables)
        sources_preview = "\n".join(f"- {path}" for path in source_files[:40])
        if len(source_files) > 40:
            sources_preview += f"\n- ... ({len(source_files) - 40} more source files)"

        prompt = (
            f"<scenario_overview>\n{scenario_overview}\n</scenario_overview>\n\n"
            f"<week_overview>\n{week_overview}\n</week_overview>\n\n"
            f"<task_description>\n{task_brief}\n</task_description>\n\n"
            f"<deliverables>\n{deliverables_block}\n</deliverables>\n\n"
            f"<source_pool_index count=\"{len(source_files)}\">\n{sources_preview}\n</source_pool_index>\n\n"
            "Draft the deliverable content and analytical plan for this task in detail, noting key assumptions "
            "and confirmatory diligence questions."
        )

        messages, has_images = build_chat_messages(
            prompt=prompt,
            images=None,
            system_prompt=sys_prompt,
        )
        samples.append(
            BenchmarkSample(
                sample_id=task_id,
                capability=spec.capability,
                source_dataset=f"{repo_id}[tasks]",
                messages=messages,
                has_images=has_images,
                metadata={
                    "week": str(row.get("week", "")),
                    "deliverables": ", ".join(deliverables),
                    "source_file_count": str(len(source_files)),
                },
            )
        )

    if not samples:
        raise RuntimeError(f"No tasks loaded from {repo_id}")
    return samples


def _load_hf_jsonl(
    repo_id: str,
    spec: SuiteSpec,
    preset: SuitePreset,
) -> list[BenchmarkSample]:
    """Load a raw JSONL file from a HF dataset repo (avoids legacy dataset script errors on datasets>=4)."""
    from huggingface_hub import hf_hub_download

    filename = preset.hf_filename or "test.jsonl"
    local_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
    prompt_col = spec.prompt_column or preset.prompt_column
    id_col = spec.id_column or preset.id_column
    sys_prompt = spec.system_prompt if spec.system_prompt is not None else preset.system_prompt

    samples: list[BenchmarkSample] = []
    with local_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if spec.limit is not None and len(samples) >= spec.limit:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt_text = _detect_prompt(row, prompt_col)
            if not prompt_text:
                continue
            messages, has_images = build_chat_messages(
                prompt=prompt_text,
                images=None,
                system_prompt=sys_prompt,
            )
            sample_id = str(
                (row.get(id_col) if id_col else None)
                or row.get("id")
                or row.get("task_id")
                or row.get("question_id")
                or f"{spec.capability}-{idx}"
            )
            samples.append(
                BenchmarkSample(
                    sample_id=sample_id,
                    capability=spec.capability,
                    source_dataset=f"{repo_id}/{filename}",
                    messages=messages,
                    has_images=has_images,
                    metadata={
                        k: str(v)[:200]
                        for k, v in row.items()
                        if isinstance(v, (str, int, float, bool)) and k not in {prompt_col, "prompt", "question"}
                    },
                )
            )
    if not samples:
        raise RuntimeError(f"No usable samples loaded from {repo_id}/{filename}")
    return samples


def load_suite(spec: SuiteSpec) -> list[BenchmarkSample]:
    """Load a BenchmarkSample list from a preset, local JSONL/JSON file, or HF dataset."""
    source = spec.source.strip()
    if source.startswith("preset:"):
        preset_name = source.removeprefix("preset:").strip().replace("_", "-")
        if preset_name not in SUITE_PRESETS:
            available = ", ".join(sorted(SUITE_PRESETS))
            raise ValueError(f"Unknown suite preset {preset_name!r}. Available presets: {available}")
        preset = SUITE_PRESETS[preset_name]
        if preset.kind == "local":
            return _load_local_file(Path(preset.target), spec)
        if preset.kind == "aa_briefcase_lite":
            return _load_aa_briefcase_lite(preset.target, spec, preset)
        if preset.kind == "hf_jsonl":
            return _load_hf_jsonl(preset.target, spec, preset)
        return _load_hf_dataset(preset.target, spec, preset=preset)

    if source.startswith("hf:"):
        repo_id, query_params = _parse_hf_source(source)
        if not repo_id:
            raise ValueError("Empty HF dataset repo ID in suite source 'hf:'.")
        return _load_hf_dataset(repo_id, spec, query_params=query_params)

    return _load_local_file(Path(source), spec)


def load_all_suites(specs: list[SuiteSpec]) -> dict[str, list[BenchmarkSample]]:
    """Load all configured capability suites keyed by capability name."""
    grouped: dict[str, list[BenchmarkSample]] = {}
    for spec in specs:
        loaded = load_suite(spec)
        grouped.setdefault(spec.capability, []).extend(loaded)
    return grouped
