#!/usr/bin/env python3
"""Convert a machine audio .wav file to a mel-spectrogram and diagnose it with SOUNDMIND via Ollama."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (SCRIPTS_DIR, TRAINING_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from spectrogram import wav_to_mel_spectrogram_png
from verify_ollama_model import _normalize_host, _post_json


def analyze_wav(
    wav_path: Path,
    model: str = "krunalbhavsar7999/soundmind:latest",
    host: str = "http://127.0.0.1:11434",
    machine_type: str = "industrial_machine",
    rpm: float | int = 1800,
    think: bool = True,
    save_spectrogram: Path | None = None,
    timeout: int = 300,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate a mel-spectrogram from wav_path and run SOUNDMIND analysis via Ollama /api/chat."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        png_path = save_spectrogram if save_spectrogram is not None else Path(tmp_dir) / "spectrogram.png"
        stats = wav_to_mel_spectrogram_png(wav_path, png_path)
        prompt = (
            f"Analyze the attached mel-spectrogram for asset `{machine_type}` running at {rpm} RPM. "
            f"Measured RMS={stats['rms']}, peak={stats['peak_amp']}, dominant_peak={stats['dominant_hz']} Hz. "
            "Provide your diagnostic reasoning, tool usage if baseline verification helps, and final verdict."
        )
        if dry_run:
            return {
                "model": model,
                "wav": str(wav_path),
                "spectrogram": str(png_path),
                "stats": stats,
                "prompt": prompt,
                "dry_run": True,
            }

        img_b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        res = _post_json(
            f"{_normalize_host(host)}/api/chat",
            {
                "model": model,
                "stream": False,
                "think": think,
                "options": {"temperature": 0.2, "num_predict": 512},
                "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
            },
            timeout=timeout,
        )
        msg = res.get("message") or {}
        return {
            "model": model,
            "wav": str(wav_path),
            "stats": stats,
            "thinking": msg.get("thinking", ""),
            "response": msg.get("content", ""),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze a machine .wav recording with SOUNDMIND.")
    parser.add_argument("--wav", type=Path, required=True, help="Path to input PCM .wav recording")
    parser.add_argument("--model", default="krunalbhavsar7999/soundmind:latest", help="Ollama model name")
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        help="Ollama server URL",
    )
    parser.add_argument("--machine-type", default="industrial_machine", help="Asset type label")
    parser.add_argument("--rpm", type=float, default=1800, help="Shaft speed in RPM")
    parser.add_argument("--no-think", action="store_true", help="Disable thinking trace")
    parser.add_argument("--save-spectrogram", type=Path, help="Optional output path to save PNG spectrogram")
    parser.add_argument("--timeout", type=int, default=300, help="Ollama HTTP timeout in seconds")
    parser.add_argument("--dry-run", action="store_true", help="Generate spectrogram and stats without calling Ollama")
    args = parser.parse_args(argv)

    result = analyze_wav(
        wav_path=args.wav,
        model=args.model,
        host=args.host,
        machine_type=args.machine_type,
        rpm=args.rpm,
        think=not args.no_think,
        save_spectrogram=args.save_spectrogram,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
