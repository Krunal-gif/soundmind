#!/usr/bin/env python3
"""Pure-Python (+ Pillow) WAV reader and log-mel spectrogram PNG generator.

Works locally with Python stdlib + Pillow (no numpy/scipy required), and uses
a clean precomputed mel filterbank + DFT over short Hann-windowed frames.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from PIL import Image


def read_wav_mono(path: Path, max_seconds: float = 10.0) -> tuple[list[float], int]:
    """Read a PCM WAV file (8/16/24/32-bit, mono or stereo) into normalized floats [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = min(wf.getnframes(), int(max_seconds * framerate))
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        samples = [(b - 128) / 128.0 for b in raw]
    elif sampwidth == 2:
        count = len(raw) // 2
        ints = struct.unpack(f"<{count}h", raw)
        samples = [v / 32768.0 for v in ints]
    elif sampwidth == 3:
        samples = []
        for i in range(0, len(raw), 3):
            b0, b1, b2 = raw[i], raw[i + 1], raw[i + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            samples.append(val / 8388608.0)
    elif sampwidth == 4:
        count = len(raw) // 4
        ints = struct.unpack(f"<{count}i", raw)
        samples = [v / 2147483648.0 for v in ints]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        mono = [
            sum(samples[i : i + n_channels]) / n_channels
            for i in range(0, len(samples) - n_channels + 1, n_channels)
        ]
        return mono, framerate
    return samples, framerate


def write_wav_mono(path: Path, samples: list[float], sample_rate: int = 16000) -> None:
    """Write normalized mono float samples [-1, 1] as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clamped = [max(-1.0, min(1.0, s)) for s in samples]
    ints = [int(round(s * 32767.0)) for s in clamped]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _radix2_fft_mag_sq(frame: list[float]) -> list[float]:
    """Compute power spectrum of a real power-of-2 length frame using iterative Cooley-Tukey FFT."""
    n = len(frame)
    # Bit-reversal permutation
    real = list(frame)
    imag = [0.0] * n
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            real[i], real[j] = real[j], real[i]

    size = 2
    while size <= n:
        half = size // 2
        angle_step = -2.0 * math.pi / size
        w_r_step = math.cos(angle_step)
        w_i_step = math.sin(angle_step)
        for start in range(0, n, size):
            w_r, w_i = 1.0, 0.0
            for k in range(half):
                idx_even = start + k
                idx_odd = idx_even + half
                t_r = w_r * real[idx_odd] - w_i * imag[idx_odd]
                t_i = w_r * imag[idx_odd] + w_i * real[idx_odd]
                real[idx_odd] = real[idx_even] - t_r
                imag[idx_odd] = imag[idx_even] - t_i
                real[idx_even] += t_r
                imag[idx_even] += t_i
                w_r, w_i = w_r * w_r_step - w_i * w_i_step, w_r * w_i_step + w_i * w_r_step
        size <<= 1

    half_n = n // 2 + 1
    return [real[k] * real[k] + imag[k] * imag[k] for k in range(half_n)]


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 20.0,
    fmax: float | None = None,
) -> list[list[float]]:
    if fmax is None:
        fmax = sample_rate / 2.0
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(fmax)
    mel_points = [mel_min + (mel_max - mel_min) * i / (n_mels + 1) for i in range(n_mels + 2)]
    hz_points = [_mel_to_hz(m) for m in mel_points]
    bins = [int(math.floor((n_fft + 1) * h / sample_rate)) for h in hz_points]
    n_freqs = n_fft // 2 + 1

    bank: list[list[float]] = []
    for m in range(1, n_mels + 1):
        row = [0.0] * n_freqs
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(max(0, left), min(n_freqs, center)):
                row[k] = (k - left) / (center - left)
        if right > center:
            for k in range(max(0, center), min(n_freqs, right)):
                row[k] = (right - k) / (right - center)
        bank.append(row)
    return bank


def _viridis_rgb(t: float) -> tuple[int, int, int]:
    """Compact perceptual colormap (dark indigo -> teal -> yellow) for clear visual peaks."""
    t = max(0.0, min(1.0, t))
    if t < 0.33:
        u = t / 0.33
        r = int(20 + 25 * u)
        g = int(12 + 80 * u)
        b = int(60 + 95 * u)
    elif t < 0.66:
        u = (t - 0.33) / 0.33
        r = int(45 + 75 * u)
        g = int(92 + 100 * u)
        b = int(155 - 45 * u)
    else:
        u = (t - 0.66) / 0.34
        r = int(120 + 135 * u)
        g = int(192 + 55 * u)
        b = int(110 - 80 * u)
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def wav_to_mel_spectrogram_png(
    wav_path: Path,
    out_png: Path,
    n_fft: int = 512,
    hop_length: int = 256,
    n_mels: int = 96,
    image_size: tuple[int, int] = (448, 448),
    max_seconds: float = 5.0,
) -> dict[str, float]:
    """Render a log-mel spectrogram PNG from a WAV file and return basic acoustic summary stats."""
    samples, sr = read_wav_mono(wav_path, max_seconds=max_seconds)
    if len(samples) < n_fft:
        samples = samples + [0.0] * (n_fft - len(samples))

    rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples)))
    peak_amp = max(abs(s) for s in samples) if samples else 0.0

    window = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n_fft - 1))) for i in range(n_fft)]
    mel_bank = _build_mel_filterbank(sr, n_fft, n_mels)

    spec_cols: list[list[float]] = []
    peak_bin_energy = 0.0
    dominant_bin = 0
    for start in range(0, len(samples) - n_fft + 1, hop_length):
        frame = [samples[start + i] * window[i] for i in range(n_fft)]
        pwr = _radix2_fft_mag_sq(frame)
        for b_idx in range(1, len(pwr)):
            if pwr[b_idx] > peak_bin_energy:
                peak_bin_energy = pwr[b_idx]
                dominant_bin = b_idx
        mel_col = []
        for row in mel_bank:
            energy = sum(row[k] * pwr[k] for k in range(len(pwr)))
            mel_col.append(math.log10(max(energy, 1e-10)))
        spec_cols.append(mel_col)

    flat = [v for col in spec_cols for v in col]
    v_min = min(flat) if flat else -10.0
    v_max = max(flat) if flat else 0.0
    span = max(v_max - v_min, 1e-6)

    width = len(spec_cols)
    height = n_mels
    img = Image.new("RGB", (width, height))
    pixels = img.load()
    for x, col in enumerate(spec_cols):
        for m, val in enumerate(col):
            norm = (val - v_min) / span
            # Low frequencies at the bottom (height - 1 - m)
            pixels[x, height - 1 - m] = _viridis_rgb(norm)

    resized = img.resize(image_size, Image.Resampling.BICUBIC)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    resized.save(out_png, format="PNG")

    dominant_hz = round(dominant_bin * sr / n_fft, 1)
    return {
        "sample_rate": float(sr),
        "duration_s": round(len(samples) / sr, 3),
        "rms": round(rms, 5),
        "peak_amp": round(peak_amp, 5),
        "dominant_hz": dominant_hz,
    }
