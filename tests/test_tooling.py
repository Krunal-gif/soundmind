#!/usr/bin/env python3
"""Unit tests for SOUNDMIND GGUF inspection, variant checks, rendering, and Ollama verification."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (SCRIPTS_DIR, TRAINING_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_audio import analyze_wav
from check_variants import validate_manifest
from evaluate_vlm import evaluate_ollama_model
from export_gguf import update_variants_manifest
from inspect_gguf import inspect_gguf
from prepare_dataset import generate_synthetic_dataset, write_splits
from render_modelfiles import render_modelfile
from spectrogram import wav_to_mel_spectrogram_png, write_wav_mono
from train_vlm import run_training
from verify_ollama_model import verify_model


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(
    path: Path,
    kvs: list[tuple[str, int, Any]],
    tensors: list[tuple[str, list[int]]],
) -> None:
    """Create a minimal valid GGUF v3 binary file for deterministic testing."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3
    buf.extend(struct.pack("<Q", len(tensors)))
    buf.extend(struct.pack("<Q", len(kvs)))

    for key, val_type, val in kvs:
        buf.extend(_pack_string(key))
        buf.extend(struct.pack("<I", val_type))
        if val_type == 4:  # UINT32
            buf.extend(struct.pack("<I", int(val)))
        elif val_type == 7:  # BOOL
            buf.extend(struct.pack("<?", bool(val)))
        elif val_type == 8:  # STRING
            buf.extend(_pack_string(str(val)))
        else:
            raise ValueError(f"Unsupported test KV type: {val_type}")

    for name, dims in tensors:
        buf.extend(_pack_string(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<I", 0))  # ggml_type F32
        buf.extend(struct.pack("<Q", 0))  # offset

    path.write_bytes(bytes(buf))


class TestGGUFAndVariants(unittest.TestCase):
    def test_repo_manifest_passes_with_planned_warnings(self) -> None:
        manifest = REPO_ROOT / "variants.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        missing_count = sum(1 for v in data["variants"] if not v.get("artifact_path"))

        errors, warnings = validate_manifest(manifest, require_artifacts=False)
        self.assertEqual(errors, [])
        self.assertEqual(len(warnings), missing_count)

        req_errors, _ = validate_manifest(manifest, require_artifacts=True)
        self.assertEqual(len(req_errors), missing_count)

    def test_inspect_gguf_text_and_multimodal_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1B-class text model with tool + thinking template hints
            text_gguf = tmp_dir / "text_1b.gguf"
            _build_synthetic_gguf(
                text_gguf,
                kvs=[
                    ("general.architecture", 8, "qwen3"),
                    ("general.name", 8, "soundmind-1b-test"),
                    ("qwen3.context_length", 4, 8192),
                    ("qwen3.embedding_length", 4, 1536),
                    ("tokenizer.chat_template", 8, "{{ tools }}<think>{{ content }}</think><tool_call>"),
                ],
                tensors=[
                    ("token_embd.weight", [1000, 1000]),       # 1M
                    ("blk.0.attn_q.weight", [1_000_000, 1200]),  # 1.2B
                ],
            )
            info = inspect_gguf(text_gguf)
            self.assertEqual(info["architecture"], "qwen3")
            self.assertEqual(info["total_parameters"], 1_201_000_000)
            self.assertAlmostEqual(info["parameters_billions"], 1.201, places=3)
            self.assertFalse(info["detected_encoders"]["vision"])
            self.assertFalse(info["detected_encoders"]["audio"])
            self.assertTrue(info["template_hints"]["tools_hint"])
            self.assertTrue(info["template_hints"]["thinking_hint"])
            self.assertEqual(info["artifact_backed_capabilities"], ["completion"])

            # Multimodal vision + audio GGUF
            omni_gguf = tmp_dir / "omni_3b.gguf"
            _build_synthetic_gguf(
                omni_gguf,
                kvs=[
                    ("general.architecture", 8, "lfm3"),
                    ("has_vision_encoder", 7, True),
                    ("has_audio_encoder", 7, True),
                ],
                tensors=[
                    ("blk.0.ffn.weight", [3_000_000, 1000]),  # 3.0B
                    ("vision.patch_embed.weight", [768, 768]),
                    ("audio.conv1.weight", [512, 80]),
                ],
            )
            omni_info = inspect_gguf(omni_gguf)
            self.assertTrue(omni_info["detected_encoders"]["vision"])
            self.assertTrue(omni_info["detected_encoders"]["audio"])
            self.assertEqual(
                omni_info["artifact_backed_capabilities"],
                ["completion", "vision", "audio"],
            )

            # Embedding GGUF
            embed_gguf = tmp_dir / "embed.gguf"
            _build_synthetic_gguf(
                embed_gguf,
                kvs=[
                    ("general.architecture", 8, "bert"),
                    ("bert.pooling_type", 4, 1),
                ],
                tensors=[("embeddings.weight", [100_000, 1000])],
            )
            embed_info = inspect_gguf(embed_gguf)
            self.assertTrue(embed_info["detected_encoders"]["embedding_pooling"])
            self.assertEqual(embed_info["artifact_backed_capabilities"], ["embedding"])

    def test_validate_manifest_rejects_duplicate_weights_and_fake_caps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "LICENSE").write_text("Apache License\nVersion 2.0", encoding="utf-8")

            gguf_a = tmp_dir / "a.gguf"
            gguf_b = tmp_dir / "b.gguf"
            _build_synthetic_gguf(
                gguf_a,
                kvs=[("general.architecture", 8, "qwen3")],
                tensors=[("w", [1_200_000, 1000])],  # 1.2B
            )
            gguf_b.write_bytes(gguf_a.read_bytes())  # Identical weights!

            manifest = tmp_dir / "variants.json"
            manifest.write_text(
                json.dumps(
                    {
                        "model_name": "soundmind",
                        "license": "Apache-2.0",
                        "license_file": "LICENSE",
                        "default_alias_tag": "1b",
                        "variants": [
                            {
                                "tag": "1b",
                                "min_params_b": 0.5,
                                "max_params_b": 1.8,
                                "intended_capabilities": ["tools", "audio"],
                                "artifact_path": "a.gguf",
                            },
                            {
                                "tag": "3b",
                                "min_params_b": 2.2,
                                "max_params_b": 4.5,
                                "intended_capabilities": ["embedding", "tools"],
                                "artifact_path": "b.gguf",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            errors, _ = validate_manifest(manifest, require_artifacts=True)
            joined = "\n".join(errors)
            self.assertIn("lacks audio encoder", joined)
            self.assertIn("Duplicate artifact weights", joined)
            self.assertIn("outside declared range", joined)
            self.assertIn("'embedding' cannot be combined", joined)

    def test_render_modelfile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gguf = tmp_dir / "soundmind-3b.gguf"
            gguf.write_bytes(b"stub")
            rendered = render_modelfile(
                variant={
                    "tag": "3b",
                    "artifact_path": "soundmind-3b.gguf",
                    "num_ctx": 16384,
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "intended_capabilities": ["tools", "thinking"],
                },
                repo_root=tmp_dir,
                system_prompt="Acoustic diagnostic system.",
                license_text="Apache License 2.0",
            )
            self.assertIn(f"FROM {gguf.resolve()}", rendered)
            self.assertIn("CAPABILITY tools", rendered)
            self.assertIn("CAPABILITY thinking", rendered)
            self.assertIn("PARAMETER num_ctx 16384", rendered)


class _MockOllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/soundmind/soundmind":
            body = (
                b"<html><body><h1>soundmind</h1>"
                b"<span>vision</span><span>tools</span><span>thinking</span><span>3b</span>"
                b"</body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/show":
            if payload.get("model") == "soundmind/soundmind:missing":
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"error":"model not found"}')
                return
            resp = {
                "capabilities": ["completion", "tools", "thinking", "vision"],
                "details": {"parameter_size": "3.2B", "family": "lfm3"},
                "license": "Apache License\nVersion 2.0",
            }
        elif self.path == "/api/chat":
            msg: dict[str, Any] = {"role": "assistant", "content": "Bearing outer race anomaly suspected."}
            if payload.get("tools"):
                msg["tool_calls"] = [
                    {"function": {"name": "get_acoustic_baseline", "arguments": {"asset_id": "pump-04", "rpm": 1800}}}
                ]
            if payload.get("think") is True:
                msg["thinking"] = "142 Hz matches BPFO harmonic at 1800 RPM."
            elif payload.get("think") is None:
                # Simulate thinking models consuming short num_predict budgets if think wasn't explicitly disabled
                msg["content"] = ""
                msg["tool_calls"] = []
            resp = {"message": msg}
        elif self.path == "/api/embed":
            resp = {"embeddings": [[0.1, 0.2, 0.3]]}
        else:
            self.send_response(404)
            self.end_headers()
            return

        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(raw)


class TestVerifyOllamaModel(unittest.TestCase):
    def test_verify_model_against_mock_server(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host = f"http://127.0.0.1:{server.server_port}"

        try:
            ok_report = verify_model(
                model="soundmind/soundmind:3b",
                host=host,
                expected_capabilities=["completion", "tools", "thinking", "vision"],
                expected_size_tier="3b",
                expected_license="Apache",
                registry_url=f"{host}/soundmind/soundmind",
            )
            self.assertTrue(ok_report["passed"], ok_report)

            # Should fail when claiming an unsupported capability ('audio') or wrong tier ('7b')
            fail_report = verify_model(
                model="soundmind/soundmind:3b",
                host=host,
                expected_capabilities=["tools", "audio"],
                expected_size_tier="7b",
                expected_license="Apache",
            )
            self.assertFalse(fail_report["passed"])
            by_name = {c["name"]: c["passed"] for c in fail_report["checks"]}
            self.assertFalse(by_name["show_capabilities"])
            self.assertFalse(by_name["parameter_size"])
            self.assertFalse(by_name["probe_audio"])

            # Missing model on /api/show should return a clean failure rather than raising
            missing_report = verify_model(
                model="soundmind/soundmind:missing",
                host=host,
                expected_capabilities=["completion"],
            )
            self.assertFalse(missing_report["passed"])
            self.assertEqual(missing_report["checks"][0]["name"], "show_model")
            self.assertFalse(missing_report["checks"][0]["passed"])
        finally:
            server.shutdown()
            server.server_close()


class TestTrainingPipeline(unittest.TestCase):
    def test_spectrogram_dataset_and_dry_run_training(self) -> None:
        import math

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Verify pure-tone WAV -> mel spectrogram frequency peak detection
            sr = 16000
            tone = [0.6 * math.sin(2.0 * math.pi * 1000.0 * i / sr) for i in range(4000)]
            wav_path = tmp_dir / "tone.wav"
            png_path = tmp_dir / "tone.png"
            write_wav_mono(wav_path, tone, sample_rate=sr)
            stats = wav_to_mel_spectrogram_png(wav_path, png_path)
            self.assertTrue(png_path.is_file())
            self.assertAlmostEqual(stats["dominant_hz"], 1000.0, delta=65.0)

            # Generate synthetic dataset splits and validate train_vlm --dry-run
            data_dir = tmp_dir / "dataset"
            records = generate_synthetic_dataset(data_dir, count=8, seed=7)
            self.assertEqual(len(records), 8)
            train_path, val_path = write_splits(records, data_dir, val_ratio=0.25, seed=7)
            summary = run_training(
                config_path=REPO_ROOT / "training" / "configs" / "2b.json",
                train_jsonl=train_path,
                val_jsonl=val_path,
                dry_run=True,
            )
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["tag"], "2b")
            self.assertEqual(summary["train_samples"], 6)
            self.assertEqual(summary["val_samples"], 2)

    def test_split_mmproj_validation_and_manifest_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "LICENSE").write_text("Apache License\nVersion 2.0", encoding="utf-8")

            llm_gguf = tmp_dir / "soundmind-4b-q4_k_m.gguf"
            mmproj_gguf = tmp_dir / "mmproj-soundmind-4b-f16.gguf"
            _build_synthetic_gguf(
                llm_gguf,
                kvs=[("general.architecture", 8, "qwen3vl")],
                tensors=[("blk.0.attn_q.weight", [4_000_000, 1000])],  # 4.0B
            )
            _build_synthetic_gguf(
                mmproj_gguf,
                kvs=[("vision.block_count", 4, 24)],
                tensors=[("v.patch_embed.weight", [1024, 1024])],
            )

            manifest = tmp_dir / "variants.json"
            manifest.write_text(
                json.dumps(
                    {
                        "model_name": "soundmind",
                        "license": "Apache-2.0",
                        "license_file": "LICENSE",
                        "default_alias_tag": "4b",
                        "variants": [
                            {
                                "tag": "4b",
                                "min_params_b": 3.5,
                                "max_params_b": 5.2,
                                "intended_capabilities": ["vision", "tools", "thinking"],
                                "artifact_path": None,
                                "mmproj_path": None,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            update_variants_manifest(
                manifest_path=manifest,
                tag="4b",
                artifact_path=llm_gguf,
                mmproj_path=mmproj_gguf,
                capabilities=["vision", "tools", "thinking"],
            )
            errors, warnings = validate_manifest(manifest, require_artifacts=True)
            self.assertEqual(errors, [])
            self.assertEqual(warnings, [])

            rendered = render_modelfile(
                variant={
                    "tag": "4b",
                    "artifact_path": "soundmind-4b-q4_k_m.gguf",
                    "mmproj_path": "mmproj-soundmind-4b-f16.gguf",
                    "num_ctx": 16384,
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "intended_capabilities": ["vision", "tools", "thinking"],
                },
                repo_root=tmp_dir,
                system_prompt="Diagnostic system.",
                license_text="Apache License 2.0",
            )
            self.assertIn(f"FROM {llm_gguf.resolve()}", rendered)
            self.assertIn(f"FROM {mmproj_gguf.resolve()}", rendered)

    def test_evaluate_vlm_against_mock_server(self) -> None:
        class _EvalHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                body = json.dumps(
                    {
                        "message": {
                            "role": "assistant",
                            "thinking": "Observed 25 Hz 1X peak.",
                            "content": json.dumps(
                                {
                                    "anomaly_detected": True,
                                    "fault_label": "bearing_outer_race",
                                }
                            ),
                        }
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _EvalHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                records = generate_synthetic_dataset(data_dir, count=4, seed=11)
                _, val_path = write_splits(records, data_dir, val_ratio=0.5, seed=11)
                report = evaluate_ollama_model(
                    model="krunalbhavsar7999/soundmind:4b",
                    val_jsonl=val_path,
                    host=f"http://127.0.0.1:{server.server_port}",
                )
                self.assertEqual(report["samples"], 2)
                self.assertEqual(report["json_valid_rate"], 1.0)
                self.assertEqual(report["thinking_trace_rate"], 1.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_colab_notebook_is_valid_nbformat(self) -> None:
        nb_path = REPO_ROOT / "training" / "soundmind_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells") or []
        self.assertGreaterEqual(len(cells), 6)
        code_joined = "\n".join(
            "".join(c.get("source") or []) for c in cells if c.get("cell_type") == "code"
        )
        self.assertIn("training/prepare_dataset.py", code_joined)
        self.assertIn("training/train_vlm.py", code_joined)
        self.assertIn("training/export_gguf.py", code_joined)

    def test_analyze_audio_dry_run_and_mock_server(self) -> None:
        import math

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 16000
            tone = [0.5 * math.sin(2.0 * math.pi * 142.5 * i / sr) for i in range(4000)]
            wav_path = tmp_dir / "bearing.wav"
            png_path = tmp_dir / "bearing.png"
            write_wav_mono(wav_path, tone, sample_rate=sr)

            dry = analyze_wav(
                wav_path=wav_path,
                machine_type="induction_motor",
                rpm=1800,
                save_spectrogram=png_path,
                dry_run=True,
            )
            self.assertTrue(dry["dry_run"])
            self.assertTrue(png_path.is_file())
            self.assertIn("dominant_hz", dry["stats"])

            server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                live = analyze_wav(
                    wav_path=wav_path,
                    model="krunalbhavsar7999/soundmind:latest",
                    host=f"http://127.0.0.1:{server.server_port}",
                    machine_type="induction_motor",
                    rpm=1800,
                    think=True,
                )
                self.assertIn("Bearing outer race", live["response"])
                self.assertTrue(live["thinking"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
