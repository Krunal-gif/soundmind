#!/usr/bin/env python3
"""Pre-publication verification suite for a SOUNDMIND Ollama model variant (Section 14.D)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Validated 1x1 transparent PNG for non-empty multimodal vision probes.
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

SIZE_TIER_BOUNDS_B: dict[str, tuple[float, float]] = {
    "1b": (0.5, 1.8),
    "2b": (1.6, 2.8),
    "3b": (2.2, 4.5),
    "4b": (3.5, 5.2),
    "7b": (6.0, 9.5),
    "8b": (7.0, 9.8),
}


def _normalize_host(host: str) -> str:
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/")


def _post_json(url: str, payload: dict[str, Any], timeout: int = 120) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_param_size_billions(raw: str) -> float | None:
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([BMK])\s*$", raw or "", re.IGNORECASE)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).upper()
    if unit == "B":
        return val
    if unit == "M":
        return val / 1000.0
    if unit == "K":
        return val / 1_000_000.0
    return None


def _probe_capability(
    host: str,
    model: str,
    cap: str,
    audio_file: Path | None,
    timeout: int = 180,
    supports_thinking: bool = False,
) -> tuple[bool, str]:
    """Run a live API functional check for a single claimed capability."""
    def _chat_payload(
        messages: list[dict[str, Any]],
        num_predict: int,
        temperature: float = 0.0,
        think: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "options": {"num_predict": num_predict, "temperature": temperature},
            "messages": messages,
        }
        if think is not None:
            payload["think"] = think
        elif supports_thinking:
            payload["think"] = False
        if tools is not None:
            payload["tools"] = tools
        return payload

    if cap == "completion":
        res = _post_json(
            f"{host}/api/chat",
            _chat_payload(
                [{"role": "user", "content": "Reply with OK."}],
                num_predict=512 if supports_thinking else 32,
            ),
            timeout=timeout,
        )
        content = (res.get("message") or {}).get("content", "")
        return (bool(content.strip()), f"completion response length={len(content)}")

    if cap == "tools":
        res = _post_json(
            f"{host}/api/chat",
            _chat_payload(
                [
                    {
                        "role": "user",
                        "content": "Fetch acoustic baseline for asset pump-04 at 1800 RPM using the tool.",
                    }
                ],
                num_predict=512 if supports_thinking else 128,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_acoustic_baseline",
                            "description": "Retrieve baseline acoustic spectrum for a machine asset.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "asset_id": {"type": "string"},
                                    "rpm": {"type": "number"},
                                },
                                "required": ["asset_id", "rpm"],
                            },
                        },
                    }
                ],
            ),
            timeout=timeout,
        )
        calls = (res.get("message") or {}).get("tool_calls") or []
        return (len(calls) > 0, f"tool_calls count={len(calls)}")

    if cap == "thinking":
        res = _post_json(
            f"{host}/api/chat",
            _chat_payload(
                [
                    {
                        "role": "user",
                        "content": "A bearing shows a 142 Hz peak at 1800 RPM. Give a brief 1-sentence hypothesis.",
                    }
                ],
                num_predict=192,
                temperature=0.2,
                think=True,
            ),
            timeout=timeout,
        )
        thinking = (res.get("message") or {}).get("thinking", "")
        return (bool(str(thinking).strip()), f"thinking trace length={len(str(thinking))}")

    if cap == "vision":
        res = _post_json(
            f"{host}/api/chat",
            _chat_payload(
                [
                    {
                        "role": "user",
                        "content": "Describe this spectrogram test image in one sentence.",
                        "images": [_TINY_PNG_B64],
                    }
                ],
                num_predict=512 if supports_thinking else 64,
            ),
            timeout=timeout,
        )
        content = (res.get("message") or {}).get("content", "")
        return (bool(content.strip()), f"vision response length={len(content)}")

    if cap == "embedding":
        res = _post_json(
            f"{host}/api/embed",
            {"model": model, "input": "bearing outer race fault 142 Hz"},
            timeout=timeout,
        )
        embeddings = res.get("embeddings") or []
        dim = len(embeddings[0]) if embeddings and isinstance(embeddings[0], list) else 0
        return (dim > 0, f"embedding dimension={dim}")

    if cap == "audio":
        if not audio_file:
            return (
                False,
                "audio capability requires --audio-file <path.wav> to execute functional audio probe",
            )
        encoded = base64.b64encode(audio_file.read_bytes()).decode("ascii")
        res = _post_json(
            f"{host}/api/chat",
            _chat_payload(
                [
                    {
                        "role": "user",
                        "content": "Identify any acoustic anomaly in this machine recording.",
                        "images": [encoded],
                    }
                ],
                num_predict=64,
            ),
            timeout=timeout,
        )
        content = (res.get("message") or {}).get("content", "")
        return (bool(content.strip()), f"audio response length={len(content)}")

    if cap == "decision":
        res = _post_json(
            f"{host}/v1/systemone",
            {
                "model": model,
                "state": "Bearing temperature normal, 142 Hz amplitude +14 dB over baseline.",
                "choices": ["healthy", "anomaly_detected"],
            },
            timeout=timeout,
        )
        return (bool(res), f"decision keys={list(res.keys())}")

    return (False, f"no functional probe defined for capability '{cap}'")


def verify_model(
    model: str,
    host: str,
    expected_capabilities: list[str],
    expected_size_tier: str | None = None,
    expected_license: str | None = None,
    pull_first: bool = False,
    audio_file: Path | None = None,
    registry_url: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run full pre-publication verification and return structured results."""
    host = _normalize_host(host)
    checks: list[dict[str, Any]] = []

    if pull_first:
        proc = subprocess.run(
            ["ollama", "pull", model],
            capture_output=True,
            text=True,
            check=False,
        )
        checks.append(
            {
                "name": "ollama_pull",
                "passed": proc.returncode == 0,
                "detail": proc.stderr.strip() or proc.stdout.strip() or "pulled",
            }
        )
        if proc.returncode != 0:
            return {"model": model, "passed": False, "checks": checks}

    try:
        show = _post_json(f"{host}/api/show", {"model": model})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        checks.append(
            {
                "name": "show_model",
                "passed": False,
                "detail": f"HTTP {exc.code} from /api/show ({body or 'model not found — create or pull it first'})",
            }
        )
        return {"model": model, "passed": False, "checks": checks}
    except urllib.error.URLError as exc:
        checks.append(
            {
                "name": "show_model",
                "passed": False,
                "detail": f"Cannot reach Ollama at {host}: {exc.reason}",
            }
        )
        return {"model": model, "passed": False, "checks": checks}

    reported_caps = list(show.get("capabilities") or [])
    details = show.get("details") or {}
    raw_param = str(details.get("parameter_size", ""))
    license_text = str(show.get("license", ""))

    missing_caps = [c for c in expected_capabilities if c not in reported_caps]
    checks.append(
        {
            "name": "show_capabilities",
            "passed": len(missing_caps) == 0,
            "detail": f"reported={reported_caps}, missing={missing_caps}",
        }
    )

    if expected_size_tier:
        bounds = SIZE_TIER_BOUNDS_B.get(expected_size_tier.lower())
        parsed_b = _parse_param_size_billions(raw_param)
        in_range = bool(bounds and parsed_b is not None and bounds[0] <= parsed_b <= bounds[1])
        checks.append(
            {
                "name": "parameter_size",
                "passed": in_range,
                "detail": f"reported={raw_param!r} ({parsed_b}B), expected_tier={expected_size_tier} {bounds}",
            }
        )

    if expected_license:
        lic_ok = expected_license.lower() in license_text.lower()
        checks.append(
            {
                "name": "license",
                "passed": lic_ok,
                "detail": f"expected substring {expected_license!r} in /api/show license (len={len(license_text)})",
            }
        )

    supports_thinking = "thinking" in reported_caps
    for cap in expected_capabilities:
        try:
            ok, detail = _probe_capability(
                host,
                model,
                cap,
                audio_file,
                timeout=timeout,
                supports_thinking=supports_thinking,
            )
        except urllib.error.HTTPError as exc:
            ok, detail = False, f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}"
        except Exception as exc:
            ok, detail = False, str(exc)
        checks.append({"name": f"probe_{cap}", "passed": ok, "detail": detail})

    if registry_url:
        try:
            req = urllib.request.Request(registry_url, headers={"User-Agent": "soundmind-verifier/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                html = resp.read().decode("utf-8", errors="replace")
                status_ok = resp.status == 200
                badge_caps = [c for c in expected_capabilities if c != "completion"]
                missing_badges = [c for c in badge_caps if c not in html.lower()]
                checks.append(
                    {
                        "name": "public_listing",
                        "passed": status_ok and len(missing_badges) == 0,
                        "detail": f"HTTP {resp.status}, missing_in_page={missing_badges}",
                    }
                )
        except Exception as exc:
            checks.append({"name": "public_listing", "passed": False, "detail": str(exc)})

    all_passed = all(c["passed"] for c in checks)
    return {"model": model, "passed": all_passed, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify an Ollama model variant before publication.")
    parser.add_argument("--model", required=True, help="Ollama model reference, e.g. user/soundmind:3b")
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        help="Ollama server URL",
    )
    parser.add_argument(
        "--expected-capabilities",
        default="completion",
        help="Comma-separated capabilities to verify via /api/show and live probes",
    )
    parser.add_argument(
        "--expected-size-tier",
        choices=sorted(SIZE_TIER_BOUNDS_B.keys()),
    )
    parser.add_argument("--expected-license", default="Apache")
    parser.add_argument("--pull", action="store_true", help="Run 'ollama pull <model>' first")
    parser.add_argument("--audio-file", type=Path, help="Sample audio file for 'audio' probe")
    parser.add_argument("--registry-url", help="Public Ollama listing URL to verify")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout in seconds per probe")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)

    caps = [c.strip() for c in args.expected_capabilities.split(",") if c.strip()]
    report = verify_model(
        model=args.model,
        host=args.host,
        expected_capabilities=caps,
        expected_size_tier=args.expected_size_tier,
        expected_license=args.expected_license,
        pull_first=args.pull,
        audio_file=args.audio_file,
        registry_url=args.registry_url,
        timeout=args.timeout,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for check in report["checks"]:
            status = "PASS" if check["passed"] else "FAIL"
            print(f"[{status}] {check['name']}: {check['detail']}")
        print(f"Overall: {'PASS' if report['passed'] else 'FAIL'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
