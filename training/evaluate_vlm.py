#!/usr/bin/env python3
"""Evaluate a published/local SOUNDMIND Ollama model on held-out val.jsonl spectrograms."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verify_ollama_model import _normalize_host, _post_json


def _extract_json_block(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def evaluate_ollama_model(
    model: str,
    val_jsonl: Path,
    host: str,
    limit: int | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run val_jsonl samples against /api/chat and compute accuracy, F1, and thinking rate."""
    host = _normalize_host(host)
    lines = [ln for ln in val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit is not None:
        lines = lines[:limit]
    if not lines:
        raise ValueError(f"No evaluation records found in {val_jsonl}")

    tp = fp = fn = tn = 0
    fault_correct = 0
    thinking_present = 0
    json_valid = 0
    total = 0

    for line in lines:
        item = json.loads(line)
        meta = item.get("metadata") or {}
        gt_anomaly = bool(meta.get("anomaly", False))
        gt_fault = str(meta.get("fault_label", ""))

        user_msg = next(m for m in item["messages"] if m["role"] == "user")
        text_parts: list[str] = []
        images_b64: list[str] = []
        for part in user_msg["content"]:
            if part.get("type") == "text":
                text_parts.append(part["text"])
            elif part.get("type") == "image":
                img_path = Path(part["image"])
                images_b64.append(base64.b64encode(img_path.read_bytes()).decode("ascii"))

        res = _post_json(
            f"{host}/api/chat",
            {
                "model": model,
                "stream": False,
                "think": True,
                "options": {"temperature": 0.0, "num_predict": 384},
                "messages": [
                    {
                        "role": "user",
                        "content": "\n".join(text_parts),
                        "images": images_b64,
                    }
                ],
            },
            timeout=timeout,
        )

        msg = res.get("message") or {}
        if str(msg.get("thinking") or "").strip():
            thinking_present += 1

        parsed = _extract_json_block(str(msg.get("content") or ""))
        total += 1
        if parsed is None:
            if gt_anomaly:
                fn += 1
            else:
                fp += 1
            continue

        json_valid += 1
        pred_anomaly = bool(parsed.get("anomaly_detected", False))
        pred_fault = str(parsed.get("fault_label", ""))

        if pred_anomaly and gt_anomaly:
            tp += 1
        elif pred_anomaly and not gt_anomaly:
            fp += 1
        elif not pred_anomaly and gt_anomaly:
            fn += 1
        else:
            tn += 1

        if pred_fault == gt_fault:
            fault_correct += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "model": model,
        "samples": total,
        "anomaly_accuracy": round((tp + tn) / total, 4),
        "anomaly_f1": round(f1, 4),
        "fault_classification_accuracy": round(fault_correct / total, 4),
        "json_valid_rate": round(json_valid / total, 4),
        "thinking_trace_rate": round(thinking_present / total, 4),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate SOUNDMIND Ollama model on val.jsonl.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--out", type=Path, help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    report = evaluate_ollama_model(
        model=args.model,
        val_jsonl=args.val_jsonl,
        host=args.host,
        limit=args.limit,
        timeout=args.timeout,
    )
    formatted = json.dumps(report, indent=2)
    print(formatted)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(formatted + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
