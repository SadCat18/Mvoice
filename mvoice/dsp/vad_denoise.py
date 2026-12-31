"""Real-time Pre-DSP: input gain, high-pass filter, zero-artifact soft noise expander, AGC, and ONNX Silero VAD."""

from __future__ import annotations

import importlib.util
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

from mvoice.config import DspSettings

logger = logging.getLogger(__name__)


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def rms_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)) + 1e-12))
    return max(-96.0, 20.0 * math.log10(rms))


class StreamingSpectralDenoiser:
    """Zero-artifact time-domain soft-knee noise expander (replaces glitchy STFT subtraction).

    Attenuates steady background hiss/fan noise between words without introducing
    FFT phase distortion, musical noise, or chunk-boundary clicks.
    """

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._env: float = 0.0
        self._gain: float = 1.0
        self._noise_floor: float = 0.002

    def reset(self) -> None:
        self._env = 0.0
        self._gain = 1.0
        self._noise_floor = 0.002

    def process(self, x: np.ndarray, strength: float = 0.5, is_speech: bool = False) -> np.ndarray:
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength <= 0.01 or x.size == 0:
            return x.astype(np.float32, copy=False)

        x = np.asarray(x, dtype=np.float32)
        chunk_rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))

        # Slowly track quiet room floor only during non-speech
        if not is_speech:
            self._noise_floor = 0.90 * self._noise_floor + 0.10 * min(chunk_rms, 0.025)
        else:
            self._noise_floor = 0.995 * self._noise_floor + 0.005 * min(chunk_rms * 0.3, 0.015)

        threshold = max(self._noise_floor * (1.8 + 1.5 * strength), 0.0025)
        min_gain = max(0.08, 1.0 - 0.88 * strength)

        if is_speech or chunk_rms >= threshold:
            target_gain = 1.0
        else:
            # Smooth soft-knee downward expansion
            ratio = chunk_rms / max(threshold, 1e-6)
            target_gain = max(min_gain, ratio * ratio)

        # Smooth per-sample linear ramp from previous gain -> target_gain (zero clicks!)
        start_g = self._gain
        # Faster attack (opening), gentler release (closing)
        alpha = 0.75 if target_gain > start_g else 0.35
        end_g = start_g + alpha * (target_gain - start_g)
        self._gain = end_g

        if abs(end_g - start_g) < 1e-5:
            return (x * end_g).astype(np.float32)
        ramp = np.linspace(start_g, end_g, x.size, dtype=np.float32)
        return (x * ramp).astype(np.float32)


class SmoothSpeechAgc:
    """Gentle automatic gain control that lifts quiet laptop mics toward -16 dBFS cleanly."""

    def __init__(self, target_rms: float = 0.16, max_gain: float = 6.0) -> None:
        self.target_rms = target_rms
        self.max_gain = max_gain
        self._gain = 1.0

    def reset(self) -> None:
        self._gain = 1.0

    def process(self, x: np.ndarray, is_speech: bool) -> np.ndarray:
        if x.size == 0:
            return x
        chunk_rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))
        if is_speech and chunk_rms > 0.003:
            desired = float(np.clip(self.target_rms / chunk_rms, 0.75, self.max_gain))
            # Prevent clipping peaks
            peak = float(np.max(np.abs(x)))
            if peak * desired > 0.92:
                desired = 0.92 / max(peak, 1e-6)
            alpha = 0.25 if desired < self._gain else 0.12
            target = self._gain + alpha * (desired - self._gain)
        else:
            # Hold gain gently during pauses so background noise never pumps up
            target = self._gain * 0.98 + 1.0 * 0.02

        start_g = self._gain
        self._gain = target
        if abs(target - start_g) < 1e-5:
            return np.clip(x * target, -0.98, 0.98).astype(np.float32)
        ramp = np.linspace(start_g, target, x.size, dtype=np.float32)
        return np.clip(x * ramp, -0.98, 0.98).astype(np.float32)


@dataclass
class PreDspResult:
    audio: np.ndarray
    vad_active: bool
    vad_prob: float
    input_db: float


class PreDspProcessor:
    """Runs input gain, high-pass filter, pure-ONNX Silero VAD, soft noise expander, and AGC."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._hpf_hz: float = 0.0
        self._sos: np.ndarray | None = None
        self._zi: np.ndarray | None = None
        self._denoiser = StreamingSpectralDenoiser(sample_rate=sample_rate)
        self._agc = SmoothSpeechAgc(target_rms=0.16, max_gain=5.5)

        self._vad_sess = None
        self._vad_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._vad_ctx = np.zeros((1, 64), dtype=np.float32)
        self._vad_sr_arr = np.array(16000, dtype=np.int64)
        self._vad_loaded = False
        self._vad_16k_buf = np.zeros(0, dtype=np.float32)
        self._hangover_samples_left = 0
        self._hangover_ms = 360
        self._last_speech_state = False

    def warm_up(self) -> None:
        """Pre-load Silero VAD (pure ONNX Runtime, zero PyTorch) before opening audio streams."""
        self._ensure_vad()

    def reset(self) -> None:
        self._zi = None
        self._denoiser.reset()
        self._agc.reset()
        self._vad_16k_buf = np.zeros(0, dtype=np.float32)
        self._vad_state.fill(0.0)
        self._vad_ctx.fill(0.0)
        self._hangover_samples_left = 0
        self._last_speech_state = False

    def _ensure_hpf(self, cutoff_hz: float) -> None:
        cutoff_hz = float(np.clip(cutoff_hz, 0.0, 300.0))
        if abs(cutoff_hz - self._hpf_hz) < 1.0 and self._sos is not None:
            return
        self._hpf_hz = cutoff_hz
        if cutoff_hz < 15.0:
            self._sos = None
            self._zi = None
            return
        self._sos = butter(2, cutoff_hz, btype="highpass", fs=self.sample_rate, output="sos")
        self._zi = sosfilt_zi(self._sos) * 0.0

    def _ensure_vad(self) -> None:
        if self._vad_loaded:
            return
        self._vad_loaded = True
        try:
            spec = importlib.util.find_spec("silero_vad")
            if spec is None or not spec.submodule_search_locations:
                raise FileNotFoundError("silero_vad package not found")
            onnx_path = Path(list(spec.submodule_search_locations)[0]) / "data" / "silero_vad.onnx"
            if not onnx_path.exists():
                raise FileNotFoundError(f"silero_vad.onnx not found at {onnx_path}")

            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self._vad_sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            logger.info("Silero VAD (pure ONNX Runtime, zero-torch) loaded successfully.")
        except Exception as exc:
            logger.warning("Silero VAD unavailable, falling back to energy gate: %s", exc)
            self._vad_sess = None

    def _eval_vad_prob(self, audio_48k: np.ndarray) -> float:
        self._ensure_vad()
        if self._vad_sess is None:
            level_db = rms_db(audio_48k)
            return float(np.clip((level_db + 60.0) / 35.0, 0.0, 1.0))

        if self.sample_rate == 48000:
            audio_16k = resample_poly(audio_48k, 1, 3).astype(np.float32)
        elif self.sample_rate != 16000:
            audio_16k = resample_poly(audio_48k, 16000, self.sample_rate).astype(np.float32)
        else:
            audio_16k = audio_48k.astype(np.float32, copy=False)

        vad_probe = np.clip(audio_16k * 4.0, -1.0, 1.0)
        self._vad_16k_buf = np.concatenate([self._vad_16k_buf, vad_probe])
        max_prob = 0.0
        ran = False
        try:
            while self._vad_16k_buf.size >= 512:
                frame = self._vad_16k_buf[:512].reshape(1, 512)
                self._vad_16k_buf = self._vad_16k_buf[512:]
                inp = np.concatenate([self._vad_ctx, frame], axis=1)
                out, state_n = self._vad_sess.run(
                    None,
                    {
                        "input": inp,
                        "state": self._vad_state,
                        "sr": self._vad_sr_arr,
                    },
                )
                self._vad_state = state_n
                self._vad_ctx = frame[:, -64:]
                prob = float(out[0, 0])
                if prob > max_prob:
                    max_prob = prob
                ran = True
        except Exception:
            level_db = rms_db(audio_48k)
            return float(np.clip((level_db + 60.0) / 35.0, 0.0, 1.0))

        if not ran:
            return 1.0 if self._last_speech_state else 0.0
        return max_prob

    def process(
        self,
        chunk: np.ndarray,
        dsp_cfg: DspSettings,
        input_gain_db: float = 0.0,
    ) -> PreDspResult:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return PreDspResult(audio=x, vad_active=False, vad_prob=0.0, input_db=-96.0)

        # 1. Input gain
        gain = db_to_linear(input_gain_db)
        if abs(gain - 1.0) > 1e-4:
            x = np.clip(x * gain, -1.0, 1.0)

        # 2. High-pass filter (removes fan rumble & desk thumps cleanly)
        self._ensure_hpf(dsp_cfg.highpass_hz)
        if self._sos is not None and self._zi is not None:
            x, self._zi = sosfilt(self._sos, x, zi=self._zi)
            x = x.astype(np.float32, copy=False)

        level_db = rms_db(x)

        # 3. VAD + noise gate with hangover
        if dsp_cfg.vad_enabled:
            prob = self._eval_vad_prob(x)
            above_gate = level_db >= dsp_cfg.noise_gate_db
            detected = above_gate and (prob >= dsp_cfg.vad_threshold)
            if detected:
                self._hangover_samples_left = int(self.sample_rate * self._hangover_ms / 1000)
                vad_active = True
            elif self._hangover_samples_left > 0:
                self._hangover_samples_left = max(0, self._hangover_samples_left - x.size)
                vad_active = True
            else:
                vad_active = False
        else:
            prob = 1.0 if level_db >= dsp_cfg.noise_gate_db else 0.0
            vad_active = level_db >= dsp_cfg.noise_gate_db

        self._last_speech_state = vad_active

        # 4. Zero-artifact soft noise expander (preserves 100% voice clarity)
        if dsp_cfg.denoise_enabled and dsp_cfg.denoise_strength > 0.01:
            x = self._denoiser.process(x, strength=dsp_cfg.denoise_strength, is_speech=vad_active)

        # 5. Gentle speech AGC so quiet laptop mics reach a crisp, strong level for RVC & chat
        x = self._agc.process(x, is_speech=vad_active)

        return PreDspResult(
            audio=x,
            vad_active=vad_active,
            vad_prob=prob,
            input_db=rms_db(x),
        )
