#!/usr/bin/env python3
"""Validate variants.json, license consistency, and artifact capability alignment."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inspect_gguf import inspect_gguf

VALID_OLLAMA_CAPABILITIES = {
    "completion",
    "audio",
    "speech",
    "vision",
    "tools",
    "thinking",
    "embedding",
    "decision",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_manifest(
    manifest_path: Path,
    require_artifacts: bool = False,
) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) after validating variants.json and any present artifacts."""
    errors: list[str] = []
    warnings: list[str] = []

    if not manifest_path.is_file():
        return [f"Manifest not found: {manifest_path}"], warnings

    data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    repo_root = manifest_path.resolve().parent

    license_rel = data.get("license_file", "LICENSE")
    license_path = repo_root / license_rel
    if not license_path.is_file():
        errors.append(f"License file missing: {license_path}")
    else:
        lic_text = license_path.read_text(encoding="utf-8", errors="replace")
        if data.get("license") == "Apache-2.0" and "Apache License" not in lic_text:
            errors.append(f"{license_path} does not appear to contain Apache License text")

    variants = data.get("variants")
    if not isinstance(variants, list) or not variants:
        errors.append("variants.json must contain a non-empty 'variants' list")
        return errors, warnings

    seen_tags: set[str] = set()
    seen_paths: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    ranges: list[tuple[str, float, float]] = []

    for variant in variants:
        tag = str(variant.get("tag", "")).strip()
        if not tag:
            errors.append("Variant entry missing 'tag'")
            continue
        if tag in seen_tags:
            errors.append(f"Duplicate variant tag: {tag}")
        seen_tags.add(tag)

        min_b = float(variant.get("min_params_b", 0))
        max_b = float(variant.get("max_params_b", 0))
        if min_b <= 0 or max_b <= min_b:
            errors.append(f"[{tag}] Invalid parameter range [{min_b}, {max_b}]")
        else:
            for prev_tag, p_min, p_max in ranges:
                if max(min_b, p_min) < min(max_b, p_max):
                    errors.append(
                        f"[{tag}] Parameter range [{min_b}, {max_b}] overlaps with [{prev_tag}] [{p_min}, {p_max}]"
                    )
            ranges.append((tag, min_b, max_b))

        caps = list(variant.get("intended_capabilities", []))
        invalid = [c for c in caps if c not in VALID_OLLAMA_CAPABILITIES]
        if invalid:
            errors.append(f"[{tag}] Invalid Ollama capabilities: {invalid}")

        if "embedding" in caps and any(c in caps for c in ("tools", "thinking", "audio", "vision")):
            errors.append(
                f"[{tag}] 'embedding' cannot be combined with generative capabilities on the same model artifact"
            )
        if "decision" in caps and not variant.get("allow_decision_head", False):
            errors.append(
                f"[{tag}] 'decision' requires a dedicated decision-head artifact (allow_decision_head: true)"
            )

        artifact_raw = variant.get("artifact_path")
        if not artifact_raw:
            msg = f"[{tag}] No artifact_path configured yet (status={variant.get('status')})"
            if require_artifacts:
                errors.append(msg)
            else:
                warnings.append(msg)
            continue

        artifact_path = (repo_root / artifact_raw).resolve()
        if not artifact_path.exists():
            errors.append(f"[{tag}] Configured artifact_path does not exist: {artifact_path}")
            continue

        norm_path = str(artifact_path)
        if norm_path in seen_paths:
            errors.append(
                f"[{tag}] Duplicate artifact_path shared with '{seen_paths[norm_path]}': {norm_path}"
            )
        seen_paths[norm_path] = tag

        if artifact_path.is_file():
            file_hash = _sha256_file(artifact_path)
            if file_hash in seen_hashes:
                errors.append(
                    f"[{tag}] Duplicate artifact weights (identical SHA-256) with '{seen_hashes[file_hash]}'"
                )
            seen_hashes[file_hash] = tag

            if artifact_path.suffix.lower() == ".gguf":
                gguf = inspect_gguf(artifact_path)
                params_b = gguf["parameters_billions"]
                if not (min_b <= params_b <= max_b):
                    errors.append(
                        f"[{tag}] GGUF parameter count {params_b}B outside declared range [{min_b}B, {max_b}B]"
                    )
                encoders = gguf["detected_encoders"]
                mmproj_raw = variant.get("mmproj_path")
                has_mmproj = False
                if mmproj_raw:
                    mmproj_path = (repo_root / mmproj_raw).resolve()
                    if not mmproj_path.is_file():
                        errors.append(f"[{tag}] Configured mmproj_path does not exist: {mmproj_path}")
                    elif mmproj_path.suffix.lower() == ".gguf":
                        mmproj_info = inspect_gguf(mmproj_path)
                        has_mmproj = bool(mmproj_info["detected_encoders"]["vision"])
                if "vision" in caps and not (encoders["vision"] or has_mmproj):
                    errors.append(
                        f"[{tag}] Claims 'vision' but GGUF and mmproj_path lack vision encoder metadata/tensors"
                    )
                if "audio" in caps and not encoders["audio"]:
                    errors.append(f"[{tag}] Claims 'audio' but GGUF lacks audio encoder metadata/tensors")
                if "embedding" in caps and not encoders["embedding_pooling"]:
                    errors.append(f"[{tag}] Claims 'embedding' but GGUF lacks pooling_type metadata")

    default_alias = data.get("default_alias_tag")
    if default_alias and default_alias not in seen_tags:
        errors.append(f"default_alias_tag '{default_alias}' is not in variants")

    return errors, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate SOUNDMIND Ollama variant manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("variants.json"),
        help="Path to variants.json",
    )
    parser.add_argument(
        "--require-artifacts",
        action="store_true",
        help="Fail if any variant is missing a real artifact_path",
    )
    args = parser.parse_args(argv)

    errors, warnings = validate_manifest(args.manifest, require_artifacts=args.require_artifacts)
    for w in warnings:
        print(f"WARN:  {w}")
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)

    if errors:
        return 1
    print(f"OK: {args.manifest} passed validation ({len(warnings)} warning(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
