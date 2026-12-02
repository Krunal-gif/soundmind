#!/usr/bin/env python3
"""Render Ollama Modelfiles from variants.json only for variants with real artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from check_variants import validate_manifest


def render_modelfile(
    variant: dict[str, Any],
    repo_root: Path,
    system_prompt: str,
    license_text: str,
) -> str:
    """Build a valid Modelfile for a single variant backed by a real artifact."""
    artifact = (repo_root / variant["artifact_path"]).resolve()
    lines = [
        f"FROM {artifact}",
    ]
    if variant.get("mmproj_path"):
        mmproj = (repo_root / variant["mmproj_path"]).resolve()
        lines.append(f"FROM {mmproj}")
    lines.extend(
        [
            "",
            f"PARAMETER num_ctx {int(variant['num_ctx'])}",
            f"PARAMETER temperature {variant['temperature']}",
            f"PARAMETER top_p {variant['top_p']}",
            "",
        ]
    )

    for cap in variant.get("intended_capabilities", []):
        lines.append(f"CAPABILITY {cap}")
    if variant.get("intended_capabilities"):
        lines.append("")

    safe_system = system_prompt.replace('"""', '\\"\\"\\"').strip()
    safe_license = license_text.replace('"""', '\\"\\"\\"').strip()
    lines.append(f'SYSTEM """\n{safe_system}\n"""')
    lines.append("")
    lines.append(f'LICENSE """\n{safe_license}\n"""')
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render Modelfiles for SOUNDMIND variants that have real artifacts."
    )
    parser.add_argument("--manifest", type=Path, default=Path("variants.json"))
    parser.add_argument("--system", type=Path, default=Path("modelfiles/SYSTEM.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("build"))
    args = parser.parse_args(argv)

    errors, _warnings = validate_manifest(args.manifest, require_artifacts=False)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    repo_root = args.manifest.resolve().parent
    system_prompt = args.system.read_text(encoding="utf-8")
    license_text = (repo_root / data.get("license_file", "LICENSE")).read_text(encoding="utf-8")

    rendered = 0
    for variant in data["variants"]:
        tag = variant["tag"]
        if not variant.get("artifact_path"):
            print(f"SKIP [{tag}]: no artifact_path configured (status={variant.get('status')}).")
            continue
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / f"Modelfile.{tag}"
        out_path.write_text(
            render_modelfile(variant, repo_root, system_prompt, license_text),
            encoding="utf-8",
        )
        print(f"WROTE {out_path}")
        rendered += 1

    if rendered == 0:
        print("No Modelfiles rendered because no trained artifacts are configured yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
