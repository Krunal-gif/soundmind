# SOUNDMIND Training, GGUF Export & Publishing Runbook

This directory contains the portable GPU training pipeline for the **SOUNDMIND** Spectrogram Vision + Tools + Thinking family built on Apache-2.0 `Qwen3-VL` bases (`2b`, `4b`, `8b`).

* **No local GPU?** Upload [training/soundmind_colab.ipynb](soundmind_colab.ipynb) to **Google Colab** (free T4 16 GB GPU, supports `2b`) or **Kaggle** (free T4/P100 + 30 GB RAM, supports `2b` and `4b`), run all cells, and extract the downloaded `soundmind_gguf_bundle.zip` into the repo root on your local PC.

## 1. Environment Setup (GPU Machine)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-train.txt
```

## 2. Prepare Spectrogram Dataset

You can combine MIMII/ToyADMOS2 WAV directories, custom WAV+JSONL manifests, and synthetic machine-sound clips:

```bash
# Quick pipeline smoke dataset (synthetic WAVs -> mel-spectrogram PNGs -> train/val JSONL)
python3 training/prepare_dataset.py --out-dir data/processed --synthetic-count 64

# Real industrial data (MIMII / ToyADMOS2 + custom metadata)
python3 training/prepare_dataset.py \
  --out-dir data/processed \
  --mimii-dir /datasets/mimii \
  --custom-jsonl /datasets/custom_faults.jsonl
```

## 3. Fine-Tune Each Variant (`2b`, `4b`, `8b`)

Validate config and dataset first (`--dry-run` works on CPU):

```bash
python3 training/train_vlm.py --config training/configs/2b.json --dry-run
```

Run QLoRA training + adapter merge on GPU:

```bash
python3 training/train_vlm.py --config training/configs/2b.json
python3 training/train_vlm.py --config training/configs/4b.json
python3 training/train_vlm.py --config training/configs/8b.json
```

## 4. Export to GGUF + `mmproj` & Update `variants.json`

Using a built `llama.cpp` checkout:

```bash
python3 training/export_gguf.py \
  --merged-dir artifacts/checkpoints/soundmind-4b/merged \
  --llama-cpp-dir /opt/llama.cpp \
  --tag 4b \
  --quant Q4_K_M \
  --update-manifest variants.json
```

*(Alternatively, Ollama `0.40+` can import a merged safetensors directory directly with `ollama create -q Q4_K_M`.)*

## 5. Validate, Build, Evaluate & Push

```bash
python3 scripts/check_variants.py --require-artifacts
python3 scripts/render_modelfiles.py

ollama create krunalbhavsar7999/soundmind:4b -f build/Modelfile.4b

python3 scripts/verify_ollama_model.py \
  --model krunalbhavsar7999/soundmind:4b \
  --expected-capabilities completion,vision,tools,thinking \
  --expected-size-tier 4b \
  --expected-license Apache

python3 training/evaluate_vlm.py \
  --model krunalbhavsar7999/soundmind:4b \
  --val-jsonl data/processed/val.jsonl \
  --out reports/eval_4b.json

ollama push krunalbhavsar7999/soundmind:4b
```
