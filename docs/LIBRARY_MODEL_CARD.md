# SOUNDMIND — Ollama Library Presentation Draft

> **Important Notice:** Values marked `[PENDING TRAINING & VERIFICATION]` must **only** be populated with measured values after real model checkpoints are trained, quantized, and verified. Do not publish placeholder metrics.

---

## 1. Model Name

* **Community / Org Namespace:** `krunalbhavsar7999/soundmind`
* **Target Official Library Slug (upon Ollama review):** `soundmind` (`https://ollama.com/library/soundmind`)

---

## 2. Short Model Description

Open-source acoustic intelligence model for industrial machine sound analysis, anomaly detection, and evidence-based fault diagnosis.

---

## 3. Detailed Model Introduction

**SOUNDMIND** is an open-source family of lightweight diagnostic models built for local acoustic condition monitoring and predictive maintenance. Designed to run locally via Ollama on edge gateways, field laptops, and plant workstations, SOUNDMIND analyzes machine acoustic signatures, spectral features, and sensor telemetry to surface anomalies, reason step-by-step over acoustic evidence, invoke diagnostic tools, and produce actionable maintenance findings without sending proprietary plant audio to external cloud APIs.

---

## 4. Capability Tags

> **Rule:** Publish **only** the badges confirmed by `/api/show` and functional verification for the released artifact.

* **Planned Generative Diagnostic Variants (`2b`, `4b`, `8b`):**
  * `vision` *(mel-spectrogram / waterfall / thermal image understanding via `mmproj`)*
  * `tools` *(verified structured tool/function calling for telemetry, FFT queries, and CMMS alerts)*
  * `thinking` *(verified explicit diagnostic reasoning trace)*
* **Not Claimed on Spectrogram VLM Variants:**
  * `audio` *(inputs are mel-spectrogram images, not raw waveform audio encoders)*
  * `embedding` *(reserved for a separate embedding-only model if released)*
  * `decision` *(reserved for a separate System-One decision-head model if released)*

---

## 5. Parameter-Size Variants

| Variant Tag | Tier | Base Model | Actual Parameter Count | Download Size | Context Window | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `soundmind:2b` | Lightweight | `Qwen3-VL-2B-Thinking` | `[PENDING]` | `[PENDING]` | `8192` | Target — not yet trained |
| `soundmind:4b` | Balanced | `Qwen3-VL-4B-Thinking` | `[PENDING]` | `[PENDING]` | `16384` | Target — not yet trained |
| `soundmind:8b` | Advanced | `Qwen3-VL-8B-Thinking` | `[PENDING]` | `[PENDING]` | `32768` | Target — not yet trained |

---

## 6. Download and Usage Commands

```bash
# Pull a specific variant
ollama pull krunalbhavsar7999/soundmind:2b
ollama pull krunalbhavsar7999/soundmind:4b
ollama pull krunalbhavsar7999/soundmind:8b

# Run interactively
ollama run krunalbhavsar7999/soundmind:4b
```

### API Example (Spectrogram Vision + Thinking + Tools)

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "krunalbhavsar7999/soundmind:4b",
  "think": true,
  "messages": [
    {
      "role": "user",
      "content": "Analyze this motor mel-spectrogram: 1800 RPM, dominant peak at 142.5 Hz.",
      "images": ["<base64-png-spectrogram>"]
    }
  ]
}'
```

---

## 7. Model Architecture Information

* **Base Architecture:** `[PENDING — specify exact upstream base model & GGUF architecture, e.g., LFM3-Audio / Gemma 4 / Qwen]`
* **Modality Encoders:** `[PENDING — audio encoder details and/or vision projector details]`
* **Quantization Formats:** `[PENDING — e.g., Q4_K_M, Q8_0]`
* **Chat Template / Tool & Thinking Format:** `[PENDING — exact template & special tokens]`

---

## 8. Hardware Requirements

> Measure with `ollama ps` after loading each quantized variant at target `num_ctx`.

| Variant | Minimum System RAM / VRAM | Recommended GPU / CPU | Measured Footprint (`ollama ps`) |
| :--- | :--- | :--- | :--- |
| `2b` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `4b` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| `8b` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

---

## 9. License

* **Code & Repository License:** Apache License, Version 2.0 ([LICENSE](file:///home/acquaint/ai-web/soundmind/LICENSE))
* **Model Weights License:** `[PENDING — verify compatibility with chosen base model weights before release]`

---

## 10. Benchmarks

> Only report reproducible scores evaluated on the actual published GGUF/safetensors artifacts.

| Benchmark / Dataset | Metric | `2b` | `4b` | `8b` |
| :--- | :--- | :--- | :--- | :--- |
| Industrial Acoustic Anomaly Detection (e.g., MIMII / ToyADMOS2) | AUC / F1 | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Bearing & Motor Fault Classification | Macro-F1 | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Diagnostic Tool-Calling Accuracy | Pass@1 | `[PENDING]` | `[PENDING]` | `[PENDING]` |

---

## 11. Example Inputs and Outputs

> Populate with verbatim transcripts captured from `ollama run` / `/api/chat` on the final published artifact.

* **Input:** `[PENDING — sample acoustic clip / spectrogram + operating metadata (RPM, load, sensor placement)]`
* **Thinking Trace (`thinking`):** `[PENDING — verbatim diagnostic reasoning steps evaluating harmonic frequencies and noise floor]`
* **Tool Call (`tools`):** `[PENDING — verbatim structured function call if external telemetry lookup is triggered]`
* **Final Diagnostic Output:** `[PENDING — structured fault hypothesis, confidence/evidence, and inspection recommendation]`

---

## 12. Limitations and Safety Information

* **Advisory Only — Not a Safety-Certified Protection System:** SOUNDMIND is intended for condition-monitoring decision support and maintenance triage. It must **not** replace certified hardware vibration/acoustic interlocks, emergency-stop systems, or qualified mechanical/electrical inspection.
* **Acoustic Environment Sensitivity:** Background shop noise, microphone clipping, sensor mounting differences, and out-of-distribution machinery speeds can degrade diagnostic accuracy.
* **Hallucination & Tool-Use Verification:** Diagnostic hypotheses and tool arguments should be validated against physical sensor measurements before scheduling invasive shutdowns or repairs.
* **Privacy & Site Security:** Local execution avoids external audio transmission, but recordings captured near personnel may contain speech and should follow facility data-governance policies.
