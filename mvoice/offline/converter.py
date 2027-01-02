"""Offline single/batch audio converter reusing the unified AI + DSP pipeline."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from mvoice.audio.soundboard import load_audio_mono
from mvoice.config import AppConfig
from mvoice.dsp.effects import DspEffectChain
from mvoice.dsp.vad_denoise import PreDspProcessor
from mvoice.engines.base import BaseVoiceEngine, ConversionParams


def save_audio_file(audio: np.ndarray, sample_rate: int, output_path: str | Path) -> Path:
    """Save float32 mono audio to WAV, FLAC, OGG, or MP3 (via ffmpeg)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ext = dest.suffix.lower()

    if ext in (".wav", ".flac", ".ogg"):
        sf.write(str(dest), audio, sample_rate)
        return dest

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        # Fallback to WAV if ffmpeg unavailable
        fallback = dest.with_suffix(".wav")
        sf.write(str(fallback), audio, sample_rate)
        return fallback

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        sf.write(str(tmp_path), audio, sample_rate)
        cmd = [
            ffmpeg,
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(tmp_path),
            "-b:a",
            "256k",
            str(dest),
        ]
        subprocess.run(cmd, check=True)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dest


def convert_audio_file(
    input_path: str | Path,
    output_path: str | Path,
    config: AppConfig,
    ai_engine: BaseVoiceEngine | None = None,
    use_ai: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Convert an audio file offline using AI (RVC v2) or Pure DSP + Post-DSP."""
    sr = config.audio.sample_rate
    if progress_cb:
        progress_cb(0.05, "正在解码音频...")
    wav = load_audio_mono(input_path, target_sr=sr)
    if wav.size == 0:
        raise ValueError("音频文件为空，无法转换。")

    # Optional pre-DSP cleanup (highpass + denoise, without aggressive VAD silence dropping)
    if config.dsp.denoise_enabled:
        if progress_cb:
            progress_cb(0.15, "正在降噪与预处理...")
        pre = PreDspProcessor(sample_rate=sr)
        dsp_copy = config.dsp.__class__(**config.dsp.__dict__)
        dsp_copy.vad_enabled = False
        wav = pre.process(wav, dsp_copy, input_gain_db=config.audio.input_gain_db).audio

    effects = DspEffectChain(sample_rate=sr)

    if use_ai and ai_engine is not None and ai_engine.is_loaded:
        if progress_cb:
            progress_cb(0.25, f"正在运行 AI 变声 ({ai_engine.model_name})...")
        params = ConversionParams(
            pitch_semitones=config.dsp.pitch_semitones,
            formant_shift=config.dsp.formant_shift,
            index_rate=config.ai.index_rate,
            protect=config.ai.protect,
            rms_mix_rate=config.ai.rms_mix_rate,
            f0_method=config.ai.f0_method_offline,
        )

        def _ai_prog(p: float) -> None:
            if progress_cb:
                progress_cb(0.25 + 0.60 * p, f"正在 AI 推理转换 ({int(p * 100)}%)...")

        out = ai_engine.convert_full(wav, sr, params, progress_cb=_ai_prog)
    else:
        if progress_cb:
            progress_cb(0.45, "正在运行纯 DSP 变声...")
        out = effects.process_pure_dsp(wav, config.dsp, offline=True)

    if progress_cb:
        progress_cb(0.88, "正在应用后级混响/均衡器...")
    out = effects.process_post(out, config.dsp, output_gain_db=config.audio.output_gain_db)

    if progress_cb:
        progress_cb(0.95, "正在导出文件...")
    saved = save_audio_file(out, sr, output_path)
    if progress_cb:
        progress_cb(1.0, f"转换完成: {saved.name}")
    return saved
