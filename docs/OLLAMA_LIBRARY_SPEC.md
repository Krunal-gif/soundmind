# SOUNDMIND — Ollama Library Tags, Capabilities & Model Variants Specification

> **Status:** Pre-training / Architecture & Verification Specification  
> **Repository:** `soundmind` (Apache-2.0)  
> **Ollama CLI Reference:** Verified against `ollama` `0.40.16`

This document defines the capability policy, parameter-size variant structure, registry publishing requirements, and pre-publication verification gates for the **SOUNDMIND** acoustic intelligence model family.

---

## 1. How Ollama Determines Capabilities & Library Badges

Adding descriptive text to a `Modelfile` (in `SYSTEM`, comments, or `README.md`) **does not** grant Ollama runtime support or `ollama.com` capability badges. Ollama determines model capabilities through a combination of artifact inspection, template/parser matching, and validated `CAPABILITY` declarations:

1. **GGUF / Safetensors Artifact Inspection (`server/images.go`):**
   * **`vision`**: Detected from vision tower / multimodal projector metadata and tensors (`has_vision_encoder`, `vision.block_count`).
   * **`audio` / `speech`**: Requires a genuinely supported audio/speech architecture in the artifact (e.g., `.has_audio_encoder` / LFM3-Audio/Omni config, or speech codecs such as `CapabilitySpeech`). Ollama explicitly suppresses `audio` when a projector configuration is incompatible (`suppressAudioCapability` / `projectorSuppressesAudioCapability`).
   * **`embedding`**: Determined from embedding/pooling metadata (e.g., `*.pooling_type`) for vector-embedding architectures routed through `/api/embed`.
   * **`decision`**: Requires a supported decision-head / classification artifact (`decision_head.json` / `/v1/systemone`, `CapabilityDecision`).
2. **Template & Parser Support:**
   * **`tools`**: Requires a chat `TEMPLATE` and tool-call parser compatible with the model's trained tool-call tokens/JSON schema.
   * **`thinking`**: Requires native reasoning tokens/tags (e.g., `<think>...</think>` or `<|think|>` / `<|channel>thought`) recognized by Ollama's thinking parser and exposed via `/api/show`.
3. **Explicit `CAPABILITY` Instruction (`parser/parser.go`, `server/create.go`):**
   * Validated via `model.Capability(c).IsValid()` (unrecognized names fail with `unknown capability`).
   * Declaring `CAPABILITY` in a `Modelfile` without matching weights, tensors, or templates does **not** make the feature work and must never be used to misrepresent a model.

---

## 2. SOUNDMIND Capability Policy (Section 14.A)

Only capabilities backed by the published weights, architecture, and passing functional tests may be advertised.

| Capability | Ollama Support Mechanism | SOUNDMIND Policy | Allowed on Generative Variants? |
| :--- | :--- | :--- | :--- |
| **`audio`** | Native audio encoder / codec (`has_audio_encoder`, LFM3-Audio/Omni, Gemma-4-style audio) | **Target Core Capability** — advertise **only** when built on an Ollama-supported native audio architecture that passes raw audio clip inference tests via Ollama. | **Yes (if native audio artifact)**; omit if text-only or spectrogram-only |
| **`tools`** | Trained tool-calling + compatible `TEMPLATE` | **Target Core Capability** — advertise when fine-tuned for acoustic diagnostic tool calls (e.g., querying FFT bands, sensor telemetry, maintenance logs) and verified via `/api/chat` `tools`. | **Yes (once verified)** |
| **`thinking`** | Native reasoning trace tokens + parser | **Target Core Capability** — advertise when trained for step-by-step evidence-based acoustic fault reasoning and `/api/show` exposes `thinking`. | **Yes (once verified)** |
| **`vision`** | Vision tower / projector (`has_vision_encoder`, `vision.block_count`) | **Conditional** — advertise **only** on multimodal variants trained to ingest spectrogram / waterfall / thermal images alongside text. | **Only on vision-enabled builds** |
| **`embedding`** | Pooling / embedding architecture (`/api/embed`) | **Separate Model Only** — do **not** attach `embedding` to generative chat/diagnostic models. If acoustic/report embeddings are shipped, publish a dedicated `:embed` model variant. | **No** (dedicated embedding artifact only) |
| **`decision`** | Dedicated classification/routing head (`decision_head.json`, `/v1/systemone`) | **Excluded by Default** — do **not** attach `decision` to generative diagnostic LLMs. Only advertise if a dedicated System-One classification variant is built and verified on `/v1/systemone`. | **No** (dedicated decision artifact only) |

### Recommended Base Architecture Paths for Genuine Capabilities

Because standard text-only LLM checkpoints (e.g., plain Qwen2.5 / Qwen3 / Llama 3 text weights) have **no native audio encoder** in Ollama:

* **Selected Primary Path — Spectrogram Vision + Thinking + Tools Family (`Qwen3-VL`):** Built on Apache-2.0 `Qwen3-VL` dense variants (`2b`, `4b`, `8b`), converting machine `.wav` recordings into log-mel spectrogram PNGs (`training/spectrogram.py`). Tags are **`vision`**, **`tools`**, and **`thinking`**—and **`audio` is explicitly omitted** because inputs are spectrogram images rather than raw waveforms.
* **Alternative Path — Native Audio + Tools Omni Family:** Build on an architecture with native Ollama audio support (such as **Liquid AI LFM3-Audio / LFM3-Omni**) if migrating to raw waveform ingestion in a future release.
* **Optional Dedicated Companion Models:**
  * `soundmind-embed` (separate embedding artifact -> `embedding` badge only).
  * `soundmind-triage` (separate decision-head artifact -> `decision` badge only).

---

## 3. Parameter-Size Variants Policy (Section 14.B)

Each size tag must correspond to a **distinct, separately trained/distilled checkpoint** with a verified parameter count—never duplicated weights or relabeled aliases.

The original target sizes (`1B`, `3B`, `7B`) map cleanly to the actual Apache-2.0 `Qwen3-VL` dense checkpoints (`2B`, `4B`, `8B`), so the published Ollama tags match true parameter counts:

| Tag | Tier | Base Model (`Apache-2.0`) | Target Parameter Range | Intended Deployment | Current Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2b` | Lightweight | `Qwen/Qwen3-VL-2B-Thinking` | `1.6B – 2.8B` | Edge gateways, industrial IoT, low-RAM CPUs | **Not yet trained / built** |
| `4b` | Balanced | `Qwen/Qwen3-VL-4B-Thinking` | `3.5B – 5.2B` | Laptops, field diagnostics, local workstations | **Not yet trained / built** |
| `8b` | Advanced | `Qwen/Qwen3-VL-8B-Thinking` | `7.0B – 9.8B` | Plant servers, multi-fault root-cause analysis | **Not yet trained / built** |

### Variant Integrity Rules

1. **Distinct Artifacts:** Every tag (`2b`, `4b`, `8b`) must have a unique GGUF/safetensors digest and distinct parameter count matching its label.
2. **Default `:latest` Alias:** `:latest` points to the current single recommended published default (`2b` until `4b` is trained and verified), clearly documented as an alias—never counted as a separate parameter size.
3. **Quantization Suffixes:** Standard quantizations (e.g., `3b-q4_K_M`, `3b-q8_0`) may be published only if tested for capability retention (especially `tools` JSON reliability and `thinking` trace fidelity).

---

## 4. Official `ollama.com/library/` vs. Namespace Publishing

* **`ollama.com/<namespace>/soundmind` (Self-Service):**
  1. Create an account/organization on `ollama.com` (e.g., `soundmind` or maintainer namespace).
  2. Add the local Ollama Ed25519 public key (`~/.ollama/id_ed25519.pub`) under **Settings → Keys**.
  3. Authenticate with `ollama signin`.
  4. Build each variant locally (`ollama create <namespace>/soundmind:<tag> -f Modelfile`) and publish (`ollama push <namespace>/soundmind:<tag>`).
* **`ollama.com/library/soundmind` (Official Library):**
  * The root `library/` namespace (like `https://ollama.com/library/bonsai-2`) is restricted to curated models managed with the Ollama team.
  * Standard `ollama push library/soundmind` calls are rejected by the registry.
  * Obtaining a root `library/` listing requires releasing genuine, verified open-weight artifacts (e.g., on Hugging Face + `<namespace>/soundmind` on Ollama) and coordinating integration/review with the Ollama maintainers.

---

## 5. Pre-Publication Verification Gates (Section 14.D)

No variant may be marked published or tagged on Ollama until **all** checks pass via `scripts/check_variants.py` and `scripts/verify_ollama_model.py`:

1. **Artifact Metadata Inspection (`scripts/inspect_gguf.py`):**
   * Verify architecture family, exact parameter count matches tag tier (`1b`, `3b`, `7b`), quantization type, and presence of encoder tensors (`vision`, `audio`, `pooling`) for any multimodal/embedding claim.
2. **Variant Policy Check (`scripts/check_variants.py`):**
   * Verify unique digests/paths per size tag, valid capability combinations, and Apache-2.0 `LICENSE` consistency.
3. **Fresh Pull & Download Verification:**
   * Remove local copy and `ollama pull <namespace>/soundmind:<tag>` cleanly on a target host.
4. **API Capability & Functional Verification (`scripts/verify_ollama_model.py`):**
   * Inspect `/api/show` `capabilities`, `details.parameter_size`, and `license`.
   * Run live functional probes for every claimed capability (`tools`, `thinking`, `vision`, `audio`, `embedding`, `decision`).
5. **Public Registry Page Audit:**
   * Inspect the published `ollama.com/<namespace>/soundmind` (or `library/soundmind`) page and confirm displayed size tags and capability badges match verified behavior.
