#!/usr/bin/env python3
"""Export a merged SOUNDMIND VLM checkpoint to GGUF + mmproj and register it in variants.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inspect_gguf import inspect_gguf


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def export_to_gguf(
    merged_dir: Path,
    llama_cpp_dir: Path,
    out_dir: Path,
    tag: str,
    quant: str = "Q4_K_M",
    keep_f16: bool = False,
) -> tuple[Path, Path]:
    """Convert merged HF safetensors to quantized LLM GGUF + F16 mmproj GGUF via llama.cpp."""
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantizer = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not converter.is_file():
        raise FileNotFoundError(f"llama.cpp converter not found: {converter}")
    if quant.upper() != "F16" and not quantizer.is_file():
        raise FileNotFoundError(f"llama-quantize binary not found: {quantizer}")

    out_dir.mkdir(parents=True, exist_ok=True)
    f16_gguf = out_dir / f"soundmind-{tag}-f16.gguf"
    final_gguf = out_dir / f"soundmind-{tag}-{quant.lower()}.gguf"
    mmproj_gguf = out_dir / f"mmproj-soundmind-{tag}-f16.gguf"

    _run([sys.executable, str(converter), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"])
    _run(
        [
            sys.executable,
            str(converter),
            str(merged_dir),
            "--mmproj",
            "--outfile",
            str(mmproj_gguf),
            "--outtype",
            "f16",
        ]
    )

    if quant.upper() == "F16":
        final_gguf = f16_gguf
    else:
        _run([str(quantizer), str(f16_gguf), str(final_gguf), quant.upper()])
        if not keep_f16 and f16_gguf.exists():
            f16_gguf.unlink()

    return final_gguf, mmproj_gguf


def update_variants_manifest(
    manifest_path: Path,
    tag: str,
    artifact_path: Path,
    mmproj_path: Path | None,
    capabilities: list[str],
) -> None:
    """Update a variant entry in variants.json with exported artifact paths and status='ready'."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    repo_root = manifest_path.resolve().parent

    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(repo_root))
        except ValueError:
            return str(p.resolve())

    updated = False
    for variant in data.get("variants", []):
        if variant.get("tag") == tag:
            variant["artifact_path"] = _rel(artifact_path)
            if mmproj_path is not None:
                variant["mmproj_path"] = _rel(mmproj_path)
            variant["intended_capabilities"] = capabilities
            variant["status"] = "ready"
            updated = True
            break
    if not updated:
        raise ValueError(f"Tag '{tag}' not found in {manifest_path}")

    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export merged SOUNDMIND VLM checkpoint to GGUF + mmproj.")
    parser.add_argument("--merged-dir", type=Path, required=True, help="Path to merged Hugging Face checkpoint")
    parser.add_argument("--llama-cpp-dir", type=Path, required=True, help="Path to built llama.cpp repository")
    parser.add_argument("--tag", required=True, help="Variant tag (e.g. 2b, 4b, 8b)")
    parser.add_argument("--quant", default="Q4_K_M", help="GGUF quantization type (default: Q4_K_M)")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/gguf"))
    parser.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 GGUF after quantization")
    parser.add_argument("--update-manifest", type=Path, help="Optional variants.json path to update")
    args = parser.parse_args(argv)

    llm_gguf, mmproj_gguf = export_to_gguf(
        merged_dir=args.merged_dir,
        llama_cpp_dir=args.llama_cpp_dir,
        out_dir=args.out_dir,
        tag=args.tag,
        quant=args.quant,
        keep_f16=args.keep_f16,
    )
    info = inspect_gguf(llm_gguf)
    mmproj_info = inspect_gguf(mmproj_gguf)
    print("LLM GGUF:", json.dumps(info, indent=2))
    print("MMPROJ GGUF:", json.dumps(mmproj_info, indent=2))

    if args.update_manifest:
        update_variants_manifest(
            manifest_path=args.update_manifest,
            tag=args.tag,
            artifact_path=llm_gguf,
            mmproj_path=mmproj_gguf,
            capabilities=["vision", "tools", "thinking"],
        )
        print(f"Updated {args.update_manifest} for tag '{args.tag}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
