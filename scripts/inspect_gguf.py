#!/usr/bin/env python3
"""Pure-Python GGUF v2/v3 inspector for parameter count and Ollama capability hints."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF value type IDs mapped to (struct_format, byte_size) for fixed-width primitives.
_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_exact(fp: BinaryIO, size: int) -> bytes:
    """Read exactly `size` bytes or raise ValueError on unexpected EOF."""
    data = fp.read(size)
    if len(data) != size:
        raise ValueError(f"Unexpected EOF: expected {size} bytes, got {len(data)}")
    return data


def _read_u32(fp: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(fp, 4))[0]


def _read_u64(fp: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(fp, 8))[0]


def _read_string(fp: BinaryIO) -> str:
    length = _read_u64(fp)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Suspicious GGUF string length: {length}")
    raw = _read_exact(fp, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(fp: BinaryIO, value_type: int, keep_arrays: bool = False) -> Any:
    """Decode a single GGUF metadata value; skip bulky array payloads unless requested."""
    if value_type in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[value_type]
        return struct.unpack(fmt, _read_exact(fp, size))[0]
    if value_type == 8:
        return _read_string(fp)
    if value_type == 9:
        elem_type = _read_u32(fp)
        count = _read_u64(fp)
        if elem_type in _SCALAR_FORMATS and not keep_arrays:
            _, size = _SCALAR_FORMATS[elem_type]
            fp.seek(count * size, 1)
            return f"<array[{count}]>"
        items = [_read_value(fp, elem_type, keep_arrays=keep_arrays) for _ in range(count)]
        return items if keep_arrays else f"<array[{count}]>"
    raise ValueError(f"Unsupported GGUF value type: {value_type}")


def inspect_gguf(path: Path) -> dict[str, Any]:
    """Parse GGUF header, metadata, and tensor table to extract model facts."""
    with path.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid GGUF magic {magic!r}")
        version = _read_u32(fp)
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        tensor_count = _read_u64(fp)
        kv_count = _read_u64(fp)

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(fp)
            value_type = _read_u32(fp)
            metadata[key] = _read_value(fp, value_type, keep_arrays=False)

        total_params = 0
        tensor_names: list[str] = []
        for _ in range(tensor_count):
            t_name = _read_string(fp)
            n_dims = _read_u32(fp)
            dims = [_read_u64(fp) for _ in range(n_dims)]
            _ggml_type = _read_u32(fp)
            _offset = _read_u64(fp)
            total_params += math.prod(dims) if dims else 0
            tensor_names.append(t_name)

    arch = str(metadata.get("general.architecture", "unknown"))
    chat_template = str(metadata.get("tokenizer.chat_template", "") or "")
    pooling_type = metadata.get(f"{arch}.pooling_type")
    if pooling_type is None:
        pooling_type = metadata.get("pooling_type")

    has_vision = bool(
        metadata.get("has_vision_encoder")
        or metadata.get("vision.block_count")
        or metadata.get(f"{arch}.vision.block_count")
        or any(
            n.startswith(("vision.", "v.", "mm.")) or "vision_encoder" in n
            for n in tensor_names
        )
    )
    has_audio = bool(
        metadata.get("has_audio_encoder")
        or metadata.get(f"{arch}.has_audio_encoder")
        or metadata.get("audio.block_count")
        or any(
            n.startswith(("audio.", "a.")) or "audio_encoder" in n
            for n in tensor_names
        )
    )
    is_embedding = pooling_type is not None and pooling_type != 0

    template_lower = chat_template.lower()
    template_hints = {
        "tools_hint": ("tool_call" in template_lower) or ("tools" in template_lower),
        "thinking_hint": ("<think>" in template_lower)
        or ("<|think|>" in template_lower)
        or ("enable_thinking" in template_lower),
    }

    supported_by_artifact: list[str] = []
    if is_embedding:
        supported_by_artifact.append("embedding")
    else:
        supported_by_artifact.append("completion")
        if has_vision:
            supported_by_artifact.append("vision")
        if has_audio:
            supported_by_artifact.append("audio")

    return {
        "file": str(path),
        "gguf_version": version,
        "architecture": arch,
        "name": metadata.get("general.name"),
        "file_type": metadata.get("general.file_type"),
        "quantization_version": metadata.get("general.quantization_version"),
        "tensor_count": tensor_count,
        "total_parameters": total_params,
        "parameters_billions": round(total_params / 1e9, 4),
        "context_length": metadata.get(f"{arch}.context_length"),
        "embedding_length": metadata.get(f"{arch}.embedding_length"),
        "pooling_type": pooling_type,
        "has_chat_template": bool(chat_template),
        "detected_encoders": {
            "vision": has_vision,
            "audio": has_audio,
            "embedding_pooling": is_embedding,
        },
        "template_hints": template_hints,
        "artifact_backed_capabilities": supported_by_artifact,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect a GGUF artifact for parameter count and Ollama capability evidence."
    )
    parser.add_argument("gguf_path", type=Path, help="Path to the .gguf file")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if not args.gguf_path.is_file():
        print(f"Error: GGUF file not found: {args.gguf_path}", file=sys.stderr)
        return 2

    info = inspect_gguf(args.gguf_path)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"File:               {info['file']}")
        print(f"Architecture:       {info['architecture']}")
        print(f"Name:               {info['name']}")
        print(f"Total Parameters:   {info['total_parameters']:,} ({info['parameters_billions']}B)")
        print(f"Context Length:     {info['context_length']}")
        print(f"Embedding Length:   {info['embedding_length']}")
        print(f"Detected Encoders:  {info['detected_encoders']}")
        print(f"Template Hints:     {info['template_hints']}")
        print(f"Artifact Capabilities: {', '.join(info['artifact_backed_capabilities'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
