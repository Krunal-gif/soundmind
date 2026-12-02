# soundmind
Open-source acoustic intelligence AI for machine sound analysis, anomaly detection, and evidence-based fault diagnosis. Designed for lightweight local inference and integration with Ollama.

## Ollama Packaging, Training & Verification Tooling

> **Status:** Architecture specification, GPU training pipeline, and verification tooling ready — checkpoints are not yet trained (`2b`, `4b`, `8b` targets on Apache-2.0 `Qwen3-VL` spectrogram VLM bases).

* [docs/OLLAMA_LIBRARY_SPEC.md](docs/OLLAMA_LIBRARY_SPEC.md) — Capability tag policy (`audio`, `vision`, `tools`, `thinking`, `embedding`, `decision`), parameter-size variant rules, and `ollama.com` registry requirements.
* [docs/LIBRARY_MODEL_CARD.md](docs/LIBRARY_MODEL_CARD.md) — Ollama library presentation template (pending post-training measurements).
* [variants.json](variants.json) & [modelfiles/SYSTEM.txt](modelfiles/SYSTEM.txt) — Declarative variant targets (`2b`, `4b`, `8b`) and diagnostic system prompt.
* [training/README.md](training/README.md) & [requirements-train.txt](requirements-train.txt) — Spectrogram dataset prep (`prepare_dataset.py`, `spectrogram.py`), QLoRA training (`train_vlm.py`), GGUF + `mmproj` export (`export_gguf.py`), and evaluation (`evaluate_vlm.py`).
* `scripts/inspect_gguf.py` — Pure-Python GGUF v2/v3 parser for parameter counts and encoder metadata checks.
* `scripts/check_variants.py` — Validates `variants.json`, license consistency, unique weights per size tag, `mmproj_path`, and capability alignment.
* `scripts/render_modelfiles.py` — Renders `build/Modelfile.<tag>` only for variants backed by real artifacts.
* `scripts/verify_ollama_model.py` — Pre-publication verification against `/api/show`, live capability probes, `ollama pull`, and public listing URLs.

### Running Checks

```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_variants.py
python3 training/prepare_dataset.py --out-dir data/smoke --synthetic-count 8
python3 training/train_vlm.py --config training/configs/2b.json --train-jsonl data/smoke/train.jsonl --val-jsonl data/smoke/val.jsonl --dry-run
```
