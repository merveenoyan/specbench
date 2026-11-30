from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass
class BenchmarkSample:
    """Normalized prompt sample passed to a speculative decoding backend."""

    sample_id: str
    capability: str
    source_dataset: str
    messages: list[dict[str, Any]]
    has_images: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def encode_image_to_data_url(
    image: Image.Image | str | Path | bytes | dict[str, Any],
    base_dir: Path | None = None,
    max_side: int | None = 1536,
) -> str:
    """Convert a PIL image, file path, bytes, HF image dict, or URL into an OpenAI image_url value."""
    if isinstance(image, str):
        if image.startswith(("data:image/", "http://", "https://")):
            return image
        path = Path(image)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        with Image.open(path) as pil_img:
            return _pil_to_data_url(pil_img, max_side=max_side)

    if isinstance(image, Path):
        path = image if image.is_absolute() or base_dir is None else base_dir / image
        with Image.open(path) as pil_img:
            return _pil_to_data_url(pil_img, max_side=max_side)

    if isinstance(image, bytes):
        with Image.open(io.BytesIO(image)) as pil_img:
            return _pil_to_data_url(pil_img, max_side=max_side)

    if isinstance(image, dict):
        if image.get("bytes"):
            with Image.open(io.BytesIO(image["bytes"])) as pil_img:
                return _pil_to_data_url(pil_img, max_side=max_side)
        if image.get("path"):
            return encode_image_to_data_url(image["path"], base_dir=base_dir, max_side=max_side)
        raise ValueError(f"Unsupported image dict payload keys: {list(image.keys())}")

    if isinstance(image, Image.Image):
        return _pil_to_data_url(image, max_side=max_side)

    raise TypeError(f"Unsupported image type: {type(image)!r}")


def _pil_to_data_url(img: Image.Image, max_side: int | None = 1536) -> str:
    working = img.convert("RGB")
    if max_side is not None and max(working.size) > max_side:
        working = working.copy()
        working.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    working.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_chat_messages(
    prompt: str,
    images: list[Any] | None = None,
    system_prompt: str | None = None,
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Build OpenAI-compatible chat messages (with multimodal image_url blocks when images exist)."""
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    valid_images = [img for img in (images or []) if img is not None]
    if valid_images:
        content: list[dict[str, Any]] = []
        for img in valid_images:
            data_url = encode_image_to_data_url(img, base_dir=base_dir)
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        return messages, True

    messages.append({"role": "user", "content": prompt})
    return messages, False
