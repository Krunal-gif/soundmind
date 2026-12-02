#!/usr/bin/env python3
"""Prepare SOUNDMIND spectrogram VLM datasets from MIMII/ToyADMOS2, custom WAV/JSONL, or synthetic clips."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from spectrogram import wav_to_mel_spectrogram_png, write_wav_mono

SYSTEM_PROMPT = (
    "You are SOUNDMIND, an acoustic intelligence diagnostic assistant. "
    "Analyze machine mel-spectrograms and operating telemetry, reason step by step, "
    "use diagnostic tools when baseline or maintenance lookup is needed, and report evidence-based findings."
)

FAULT_PROFILES = [
    {
        "fault_label": "healthy",
        "anomaly": False,
        "machine_type": "centrifugal_pump",
        "rpm": 1800,
        "fundamental_hz": 30.0,
        "harmonic_hz": 60.0,
        "noise_level": 0.04,
        "impulse_amp": 0.0,
        "diagnosis": "Normal shaft rotation at 1X (30 Hz) and low 2X harmonic without high-frequency bearing impacts.",
        "action": "Continue routine condition-monitoring schedule.",
    },
    {
        "fault_label": "bearing_outer_race",
        "anomaly": True,
        "machine_type": "induction_motor",
        "rpm": 1800,
        "fundamental_hz": 30.0,
        "harmonic_hz": 142.5,
        "noise_level": 0.06,
        "impulse_amp": 0.42,
        "diagnosis": "Elevated narrowband energy at 142.5 Hz (BPFO) with broadband impact modulation indicating outer-race spalling.",
        "action": "Schedule bearing inspection and ultrasonic lubrication check during next maintenance window.",
    },
    {
        "fault_label": "rotor_imbalance",
        "anomaly": True,
        "machine_type": "industrial_fan",
        "rpm": 1500,
        "fundamental_hz": 25.0,
        "harmonic_hz": 50.0,
        "noise_level": 0.05,
        "impulse_amp": 0.0,
        "diagnosis": "Strong 1X rotational peak at 25 Hz (+14 dB above baseline) characteristic of rotor mass imbalance.",
        "action": "Inspect fan blades for material buildup and perform single-plane dynamic balancing.",
    },
    {
        "fault_label": "pump_cavitation",
        "anomaly": True,
        "machine_type": "centrifugal_pump",
        "rpm": 2950,
        "fundamental_hz": 49.2,
        "harmonic_hz": 2400.0,
        "noise_level": 0.24,
        "impulse_amp": 0.28,
        "diagnosis": "High-frequency broadband floor elevation (>2 kHz) and random crackling impulses consistent with cavitation.",
        "action": "Verify suction valve opening, NPSH margin, and inlet strainer pressure drop.",
    },
]


def _make_record(
    image_path: Path,
    machine_type: str,
    rpm: float | int,
    stats: dict[str, float],
    fault_label: str,
    anomaly: bool,
    diagnosis: str,
    action: str,
    include_tool_call: bool = True,
) -> dict[str, Any]:
    """Build a Qwen3-VL compatible multimodal conversation sample with thinking and optional tool_call."""
    user_text = (
        f"Analyze the attached mel-spectrogram for asset `{machine_type}` running at {rpm} RPM. "
        f"Measured RMS={stats['rms']}, peak={stats['peak_amp']}, dominant_peak={stats['dominant_hz']} Hz. "
        "Provide your diagnostic reasoning, tool usage if baseline verification helps, and final verdict."
    )

    thinking = (
        f"1. Asset: {machine_type} at {rpm} RPM (1X={round(float(rpm) / 60.0, 2)} Hz). "
        f"2. Observed spectrogram summary: dominant peak near {stats['dominant_hz']} Hz, RMS={stats['rms']}, peak={stats['peak_amp']}. "
        f"3. Evidence evaluation: {diagnosis} "
        f"4. Classification: anomaly={str(anomaly).lower()}, fault_label={fault_label}."
    )

    tool_block = ""
    if include_tool_call:
        call = {
            "name": "get_acoustic_baseline",
            "arguments": {"asset_type": machine_type, "rpm": rpm, "dominant_hz": stats["dominant_hz"]},
        }
        tool_block = f"\n<tool_call>\n{json.dumps(call)}\n</tool_call>"

    final_answer = json.dumps(
        {
            "anomaly_detected": anomaly,
            "fault_label": fault_label,
            "evidence_hz": stats["dominant_hz"],
            "diagnosis": diagnosis,
            "recommended_action": action,
        },
        indent=2,
    )

    assistant_text = f"<think>\n{thinking}\n</think>{tool_block}\n{final_answer}"

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": user_text},
                ],
            },
            {"role": "assistant", "content": assistant_text},
        ],
        "metadata": {
            "machine_type": machine_type,
            "fault_label": fault_label,
            "anomaly": anomaly,
            "rpm": rpm,
        },
    }


def generate_synthetic_dataset(
    out_dir: Path,
    count: int = 24,
    seed: int = 42,
    sample_rate: int = 16000,
    duration_s: float = 1.5,
) -> list[dict[str, Any]]:
    """Synthesize deterministic machine WAV clips, spectrogram PNGs, and training records."""
    rng = random.Random(seed)
    n_samples = int(sample_rate * duration_s)
    records: list[dict[str, Any]] = []

    for idx in range(count):
        prof = FAULT_PROFILES[idx % len(FAULT_PROFILES)]
        f0 = float(prof["fundamental_hz"])
        f1 = float(prof["harmonic_hz"])
        noise = float(prof["noise_level"])
        imp_amp = float(prof["impulse_amp"])
        is_imbalance = prof["fault_label"] == "rotor_imbalance"

        samples: list[float] = []
        for n in range(n_samples):
            t = n / sample_rate
            sig = (0.45 if is_imbalance else 0.18) * math.sin(2.0 * math.pi * f0 * t)
            sig += (0.35 if prof["anomaly"] else 0.08) * math.sin(2.0 * math.pi * f1 * t)
            if imp_amp > 0.0 and (n % 220 < 8):
                sig += imp_amp * math.sin(2.0 * math.pi * 2800.0 * t)
            sig += rng.uniform(-noise, noise)
            samples.append(max(-0.98, min(0.98, sig)))

        wav_path = out_dir / "wav" / f"synth_{idx:04d}_{prof['fault_label']}.wav"
        png_path = out_dir / "images" / f"synth_{idx:04d}_{prof['fault_label']}.png"
        write_wav_mono(wav_path, samples, sample_rate=sample_rate)
        stats = wav_to_mel_spectrogram_png(wav_path, png_path)

        records.append(
            _make_record(
                image_path=png_path,
                machine_type=str(prof["machine_type"]),
                rpm=int(prof["rpm"]),
                stats=stats,
                fault_label=str(prof["fault_label"]),
                anomaly=bool(prof["anomaly"]),
                diagnosis=str(prof["diagnosis"]),
                action=str(prof["action"]),
                include_tool_call=(idx % 2 == 0),
            )
        )
    return records


def ingest_mimii_directory(mimii_root: Path, out_dir: Path, max_files: int | None = None) -> list[dict[str, Any]]:
    """Ingest MIMII/ToyADMOS-style directories (`*/id_*/normal|anomaly/*.wav`) into training records."""
    wav_files = sorted(mimii_root.rglob("*.wav"))
    if max_files is not None:
        wav_files = wav_files[:max_files]

    records: list[dict[str, Any]] = []
    for idx, wav_path in enumerate(wav_files):
        parts_lower = [p.lower() for p in wav_path.parts]
        is_anomaly = "anomaly" in parts_lower or "abnormal" in parts_lower
        machine_type = "industrial_machine"
        for candidate in ("fan", "pump", "slider", "valve", "bearing", "gearbox", "motor"):
            if any(candidate in p for p in parts_lower):
                machine_type = candidate
                break

        fault_label = f"{machine_type}_anomaly" if is_anomaly else "healthy"
        diagnosis = (
            f"Anomalous acoustic energy pattern detected in {machine_type} recording ({wav_path.name})."
            if is_anomaly
            else f"Baseline acoustic pattern consistent with normal {machine_type} operation."
        )
        action = (
            f"Inspect {machine_type} mechanical condition and compare against asset baseline."
            if is_anomaly
            else "Continue routine monitoring."
        )
        png_path = out_dir / "images" / f"mimii_{idx:05d}_{fault_label}.png"
        stats = wav_to_mel_spectrogram_png(wav_path, png_path)
        records.append(
            _make_record(
                image_path=png_path,
                machine_type=machine_type,
                rpm=1800,
                stats=stats,
                fault_label=fault_label,
                anomaly=is_anomaly,
                diagnosis=diagnosis,
                action=action,
                include_tool_call=is_anomaly,
            )
        )
    return records


def ingest_custom_jsonl(manifest_jsonl: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Convert custom WAV+JSONL metadata entries into spectrogram VLM training records."""
    base_dir = manifest_jsonl.resolve().parent
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(manifest_jsonl.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        item = json.loads(line)
        wav_path = (base_dir / item["audio_path"]).resolve()
        fault_label = str(item.get("fault_label", "unknown"))
        anomaly = bool(item.get("anomaly", fault_label != "healthy"))
        machine_type = str(item.get("machine_type", "industrial_machine"))
        rpm = item.get("rpm", 1800)
        diagnosis = str(item.get("diagnosis", f"Acoustic pattern classified as {fault_label}."))
        action = str(item.get("recommended_action", "Verify against sensor telemetry and inspect asset."))

        png_path = out_dir / "images" / f"custom_{idx:05d}_{fault_label}.png"
        stats = wav_to_mel_spectrogram_png(wav_path, png_path)
        records.append(
            _make_record(
                image_path=png_path,
                machine_type=machine_type,
                rpm=rpm,
                stats=stats,
                fault_label=fault_label,
                anomaly=anomaly,
                diagnosis=diagnosis,
                action=action,
                include_tool_call=bool(item.get("include_tool_call", True)),
            )
        )
    return records


def write_splits(records: list[dict[str, Any]], out_dir: Path, val_ratio: float = 0.2, seed: int = 42) -> tuple[Path, Path]:
    """Shuffle and write train.jsonl and val.jsonl splits."""
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) > 1 else 0
    val_records = shuffled[:val_count]
    train_records = shuffled[val_count:] if val_count < len(shuffled) else shuffled

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_records) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_records) + "\n", encoding="utf-8")
    return train_path, val_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare SOUNDMIND spectrogram VLM dataset splits.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--synthetic-count", type=int, default=0, help="Generate N synthetic WAV+spectrogram samples")
    parser.add_argument("--mimii-dir", type=Path, help="Optional MIMII/ToyADMOS2 WAV directory")
    parser.add_argument("--custom-jsonl", type=Path, help="Optional custom WAV+metadata JSONL manifest")
    parser.add_argument("--max-mimii-files", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    records: list[dict[str, Any]] = []
    if args.synthetic_count > 0:
        records.extend(generate_synthetic_dataset(args.out_dir, count=args.synthetic_count, seed=args.seed))
    if args.mimii_dir:
        records.extend(ingest_mimii_directory(args.mimii_dir, args.out_dir, max_files=args.max_mimii_files))
    if args.custom_jsonl:
        records.extend(ingest_custom_jsonl(args.custom_jsonl, args.out_dir))

    if not records:
        print("Error: specify at least one source (--synthetic-count, --mimii-dir, or --custom-jsonl)", file=sys.stderr)
        return 2

    train_path, val_path = write_splits(records, args.out_dir, val_ratio=args.val_ratio, seed=args.seed)
    print(f"Prepared {len(records)} total samples -> {train_path} and {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
