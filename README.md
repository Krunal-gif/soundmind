# soundmind
Open-source acoustic intelligence AI for machine sound analysis, anomaly detection, and evidence-based fault diagnosis. Designed for lightweight local inference and integration with Ollama.

> **Status:** `krunalbhavsar7999/soundmind:2b` (and `:latest` alias) is **published and verified** on Ollama (`vision`, `tools`, `thinking`, `2.13B` total parameters, `1.9 GB` Q4_K_M + F16 mmproj). `4b` and `8b` variants are planned.

## Quickstart (Ollama)

```bash
# Pull & run default (:latest -> :2b)
ollama pull krunalbhavsar7999/soundmind
ollama run krunalbhavsar7999/soundmind

# Or pull the explicit 2b tag
ollama run krunalbhavsar7999/soundmind:2b
```

### Analyze a Machine `.wav` Recording Locally

Convert any `.wav` clip into a log-mel spectrogram PNG and send it to your local `soundmind` Ollama model (requires only Python stdlib + Pillow):

```bash
python3 scripts/analyze_audio.py --wav path/to/motor.wav --machine-type induction_motor --rpm 1800
```

## Ollama Packaging, Training & Verification Tooling

* [docs/OLLAMA_LIBRARY_SPEC.md](docs/OLLAMA_LIBRARY_SPEC.md) — Capability tag policy (`audio`, `vision`, `tools`, `thinking`, `embedding`, `decision`), parameter-size variant rules, and `ollama.com` registry requirements.
* [docs/LIBRARY_MODEL_CARD.md](docs/LIBRARY_MODEL_CARD.md) — Ollama library model card for `krunalbhavsar7999/soundmind`.
* [variants.json](variants.json) & [modelfiles/SYSTEM.txt](modelfiles/SYSTEM.txt) — Declarative variant targets (`2b`, `4b`, `8b`) and diagnostic system prompt.
* [training/README.md](training/README.md) & [requirements-train.txt](requirements-train.txt) — Spectrogram dataset prep (`prepare_dataset.py`, `spectrogram.py`), QLoRA training (`train_vlm.py`), GGUF + `mmproj` export (`export_gguf.py`), and evaluation (`evaluate_vlm.py`).
* `scripts/analyze_audio.py` — End-to-end local `.wav` to mel-spectrogram diagnostic CLI via Ollama.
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
