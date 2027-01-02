"""Pure-DSP voice transformer and Post-DSP studio effect chain (powered by Pedalboard)."""

from __future__ import annotations

import numpy as np
from pedalboard import (
    Gain,
    HighShelfFilter,
    Limiter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    PitchShift,
    Reverb,
)

from mvoice.audio.sola import SolaStitcher
from mvoice.config import DspSettings


class DspEffectChain:
    """Zero-VRAM real-time DSP pitch/formant voice changer + studio post-processing chain."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate

        # Pure-DSP voice shaping chain (PitchShift via SOLA-stitched RubberBand + IIR formant EQ)
        self._pitch = PitchShift(semitones=0.0)
        self._formant_chest = LowShelfFilter(cutoff_frequency_hz=260.0, gain_db=0.0)
        self._formant_body = PeakFilter(cutoff_frequency_hz=1100.0, gain_db=0.0, q=1.1)
        self._formant_air = HighShelfFilter(cutoff_frequency_hz=2600.0, gain_db=0.0)
        self._formant_board = Pedalboard(
            [self._formant_chest, self._formant_body, self._formant_air]
        )
        self._dsp_sola = SolaStitcher(
            crossfade_samples=int(sample_rate * 0.015),
            search_samples=int(sample_rate * 0.008),
        )
        self._pitch_ctx = np.zeros(int(sample_rate * 0.14), dtype=np.float32)

        # Shared post-processing chain (clean EQ, subtle vocal clarity presence, Reverb, Gain, Limiter)
        self._clarity_mud = PeakFilter(cutoff_frequency_hz=260.0, gain_db=0.0, q=1.1)
        self._clarity_pres = HighShelfFilter(cutoff_frequency_hz=3200.0, gain_db=0.0)
        self._eq_low = LowShelfFilter(cutoff_frequency_hz=220.0, gain_db=0.0)
        self._eq_mid = PeakFilter(cutoff_frequency_hz=1200.0, gain_db=0.0, q=1.0)
        self._eq_high = HighShelfFilter(cutoff_frequency_hz=4500.0, gain_db=0.0)
        self._reverb = Reverb(room_size=0.35, damping=0.55, wet_level=0.0, dry_level=1.0)
        self._gain = Gain(gain_db=0.0)
        self._limiter = Limiter(threshold_db=-1.0, release_ms=60.0)
        self._post_board = Pedalboard(
            [
                self._clarity_mud,
                self._clarity_pres,
                self._eq_low,
                self._eq_mid,
                self._eq_high,
                self._reverb,
                self._gain,
                self._limiter,
            ]
        )

    def reset(self) -> None:
        self._formant_board.reset()
        self._post_board.reset()
        self._dsp_sola.reset()
        self._pitch_ctx.fill(0.0)

    def process_pure_dsp(
        self,
        audio: np.ndarray,
        cfg: DspSettings,
        offline: bool = False,
    ) -> np.ndarray:
        """Apply zero-VRAM pitch shift + vocal-tract formant EQ shaping."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x

        semi = float(np.clip(cfg.pitch_semitones, -12.0, 12.0))
        formant = float(np.clip(cfg.formant_shift, -1.0, 1.0))

        # Skip pitch vocoder when neutral for lowest latency & cleanest voice
        if abs(semi) < 0.05 and abs(formant) < 0.03:
            return x

        y = x
        if abs(semi) >= 0.05:
            self._pitch.semitones = semi
            if offline or x.size >= self.sample_rate // 2:
                shifted = self._pitch(x, self.sample_rate, reset=True)
                y = np.asarray(shifted, dtype=np.float32).reshape(-1)[: x.size]
                if y.size < x.size:
                    y = np.pad(y, (0, x.size - y.size))
            else:
                # Sliding window + SOLA crossfade guarantees exact block length and zero clicks
                n = x.size
                if n >= self._pitch_ctx.size:
                    self._pitch_ctx = x.copy()
                else:
                    self._pitch_ctx[:-n] = self._pitch_ctx[n:]
                    self._pitch_ctx[-n:] = x
                need = n + self._dsp_sola.crossfade_samples + self._dsp_sola.search_samples
                win_len = min(self._pitch_ctx.size, max(need + int(self.sample_rate * 0.025), need))
                window = self._pitch_ctx[-win_len:]
                shifted = np.asarray(
                    self._pitch(window, self.sample_rate, reset=True), dtype=np.float32
                ).reshape(-1)
                y = self._dsp_sola.process(shifted, n)

        if abs(formant) >= 0.03:
            self._formant_chest.gain_db = -formant * 7.5
            self._formant_body.gain_db = formant * 3.0
            self._formant_air.gain_db = formant * 6.0
            y = np.asarray(
                self._formant_board(y, self.sample_rate, reset=offline), dtype=np.float32
            ).reshape(-1)

        return y

    def process_post(
        self,
        audio: np.ndarray,
        cfg: DspSettings,
        output_gain_db: float = 0.0,
    ) -> np.ndarray:
        """Apply EQ, Reverb, Output Gain, and soft Limiter continuously without glitches."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x

        clarity_on = bool(getattr(cfg, "vocal_clarity_enabled", True))
        self._clarity_mud.gain_db = -1.5 if clarity_on else 0.0
        self._clarity_pres.gain_db = 2.2 if clarity_on else 0.0

        self._eq_low.gain_db = float(np.clip(cfg.eq_low_db, -12.0, 12.0))
        self._eq_mid.gain_db = float(np.clip(cfg.eq_mid_db, -12.0, 12.0))
        self._eq_high.gain_db = float(np.clip(cfg.eq_high_db, -12.0, 12.0))

        wet = float(np.clip(cfg.reverb_wet, 0.0, 0.75))
        self._reverb.room_size = float(np.clip(cfg.reverb_room, 0.05, 0.95))
        self._reverb.wet_level = wet
        self._reverb.dry_level = max(0.35, 1.0 - wet * 0.45)

        self._gain.gain_db = float(np.clip(output_gain_db, -24.0, 18.0))
        self._limiter.threshold_db = -1.0 if cfg.limiter_enabled else 0.0

        y = self._post_board(x, self.sample_rate, reset=False)
        return np.clip(np.asarray(y, dtype=np.float32).reshape(-1), -1.0, 1.0)
