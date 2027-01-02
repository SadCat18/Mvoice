"""Fast speaking-pitch (F0) estimator and automatic per-preset pitch/formant recommender."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from mvoice.config import VoicePreset

# Calibrated median speaking F0 (Hz) for built-in voice presets
PRESET_TARGET_F0_HZ: dict[str, float] = {
    "ai-yangyang": 255.0,
    "ai-phrolova": 225.0,
    "ai-dafeiyu": 265.0,
    "ai-nanpiao": 135.0,
    "ai-shinchan": 205.0,
    "ai-nahida": 285.0,
    "ai-frieren": 240.0,
    "ai-lanyangyang": 215.0,
    "ai-dingzhen": 135.0,
    "ai-trump": 115.0,
    "ai-miku": 280.0,
    "ai-manbo": 230.0,
    "ai-yansang": 112.0,
    "ai-xuejie": 235.0,
    "dsp-clean": 140.0,
    "dsp-bright": 195.0,
    "dsp-deep": 105.0,
    "dsp-studio": 130.0,
}


def estimate_speaking_f0(
    audio: np.ndarray,
    sample_rate: int = 48000,
    fmin: float = 70.0,
    fmax: float = 420.0,
) -> tuple[float, float]:
    """Estimate speaker's median voiced F0 (Hz) using pure-NumPy YIN (zero PyTorch required).

    Returns `(median_f0_hz, voiced_ratio)`. Raises `ValueError` if insufficient speech detected.
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < sample_rate // 4:
        raise ValueError("录音时长不足，请正常说话 3 秒。")

    # Resample to 16kHz & bandpass (70..1000Hz) for clean pitch tracking
    if sample_rate != 16000:
        if sample_rate == 48000:
            x16 = resample_poly(x, 1, 3).astype(np.float32)
        else:
            x16 = resample_poly(x, 16000, sample_rate).astype(np.float32)
    else:
        x16 = x.copy()

    sos = butter(2, [65.0, 1200.0], btype="bandpass", fs=16000, output="sos")
    x16 = sosfilt(sos, x16).astype(np.float32)

    sr = 16000
    win = 640   # 40ms analysis window
    hop = 160   # 10ms hop
    tau_min = max(16, int(sr / fmax))
    tau_max = min(win // 2 - 2, int(sr / fmin))

    rms_all = np.sqrt(np.mean(x16 * x16) + 1e-12)
    energy_floor = max(0.006, rms_all * 0.25)

    f0_vals: list[float] = []
    n_frames = max(1, (x16.size - win) // hop)
    for i in range(n_frames):
        frame = x16[i * hop : i * hop + win]
        f_rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        if f_rms < energy_floor:
            continue

        # YIN cumulative mean normalized difference function (CMNDF)
        n_half = win - tau_max
        base = frame[:n_half]
        diffs = np.empty(tau_max + 1, dtype=np.float64)
        diffs[0] = 0.0
        for tau in range(1, tau_max + 1):
            d = base - frame[tau : tau + n_half]
            diffs[tau] = float(np.dot(d, d))

        cmndf = np.ones(tau_max + 1, dtype=np.float64)
        running = np.cumsum(diffs[1:])
        taus = np.arange(1, tau_max + 1, dtype=np.float64)
        cmndf[1:] = diffs[1:] * taus / np.maximum(running, 1e-12)

        sub = cmndf[tau_min : tau_max + 1]
        best_rel = int(np.argmin(sub))
        # Prefer the first local dip below 0.16 to avoid octave-halving errors
        below = np.where(sub < 0.16)[0]
        if below.size > 0:
            idx0 = int(below[0])
            while idx0 + 1 < sub.size and sub[idx0 + 1] < sub[idx0]:
                idx0 += 1
            best_rel = idx0

        best_val = float(sub[best_rel])
        if best_val < 0.22:
            tau_best = tau_min + best_rel
            # Parabolic interpolation for sub-sample Hz accuracy
            if 1 <= tau_best < tau_max:
                y0, y1, y2 = cmndf[tau_best - 1], cmndf[tau_best], cmndf[tau_best + 1]
                denom = 2.0 * (y0 - 2.0 * y1 + y2)
                delta = (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                tau_refined = tau_best + float(np.clip(delta, -0.5, 0.5))
            else:
                tau_refined = float(tau_best)
            hz = sr / max(tau_refined, 1.0)
            if fmin <= hz <= fmax:
                f0_vals.append(hz)

    voiced_ratio = len(f0_vals) / float(n_frames)
    if len(f0_vals) < 12 or voiced_ratio < 0.04:
        raise ValueError("未检测到足够清晰的说话人声，请靠近麦克风正常朗读一句话。")

    arr = np.asarray(f0_vals, dtype=np.float32)
    # Trim extreme 10% outlier tails for robust speaking median
    lo, hi = np.percentile(arr, [10, 90])
    core = arr[(arr >= lo) & (arr <= hi)]
    median_hz = float(np.median(core if core.size >= 5 else arr))
    return median_hz, voiced_ratio


def recommend_voice_tuning(
    user_f0_hz: float,
    preset: VoicePreset,
) -> tuple[float, float, float]:
    """Compute `(recommended_pitch_semitones, recommended_formant_shift, target_f0_hz)`."""
    user_f0 = max(65.0, min(420.0, float(user_f0_hz)))
    if preset.id in PRESET_TARGET_F0_HZ:
        target_f0 = PRESET_TARGET_F0_HZ[preset.id]
    else:
        # Infer target speaking pitch from custom preset default assuming ~135Hz male baseline
        target_f0 = 135.0 * (2.0 ** (float(preset.pitch_semitones) / 12.0))

    raw_semi = 12.0 * math.log2(target_f0 / user_f0)
    # Round to clean 0.5-semitone step within [-12, +12]
    pitch_semi = float(np.clip(round(raw_semi * 2.0) / 2.0, -12.0, 12.0))

    # Recommend natural vocal-tract formant shift when crossing gender/register
    if preset.id == "dsp-clean":
        pitch_semi = 0.0
        formant = 0.0
    elif pitch_semi >= 8.0:
        formant = 0.35
    elif pitch_semi >= 4.5:
        formant = 0.25
    elif pitch_semi <= -6.0:
        formant = -0.35
    elif pitch_semi <= -3.5:
        formant = -0.20
    else:
        formant = 0.0

    return pitch_semi, formant, target_f0
