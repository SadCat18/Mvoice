"""Thread-safe Soundboard clip loader and real-time mixer."""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio_mono(file_path: str | Path, target_sr: int = 48000) -> np.ndarray:
    """Decode any audio file (WAV/FLAC/OGG/MP3/M4A) into mono float32 at `target_sr`."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
        if sr != target_sr:
            mono = resample_poly(mono, target_sr, sr).astype(np.float32)
        return mono
    except Exception:
        # Fallback to ffmpeg for MP3/M4A/AAC/MP4/WebM
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("无法解码该音频格式，且系统未检测到 ffmpeg。")
        cmd = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


@dataclass
class _ActivePlay:
    clip_id: str
    samples: np.ndarray
    pos: int
    gain: float


class SoundboardEngine:
    """Low-latency RAM-cached soundboard mixer safe to read from audio callbacks."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}
        self._playing: list[_ActivePlay] = []
        self._master_volume: float = 0.9

    def set_sample_rate(self, sample_rate: int) -> None:
        with self._lock:
            if sample_rate != self.sample_rate:
                self.sample_rate = sample_rate
                self._cache.clear()
                self._playing.clear()

    def set_master_volume(self, volume: float) -> None:
        with self._lock:
            self._master_volume = float(np.clip(volume, 0.0, 1.5))

    def preload(self, clip_id: str, file_path: str | Path) -> float:
        """Load and cache audio clip in RAM; returns clip duration in seconds."""
        pcm = load_audio_mono(file_path, self.sample_rate)
        with self._lock:
            self._cache[clip_id] = pcm
        return len(pcm) / float(self.sample_rate)

    def remove(self, clip_id: str) -> None:
        with self._lock:
            self._cache.pop(clip_id, None)
            self._playing = [p for p in self._playing if p.clip_id != clip_id]

    def play(self, clip_id: str, file_path: str | Path, volume: float = 0.85) -> bool:
        """Trigger playback of a clip (loads into cache if not yet loaded)."""
        with self._lock:
            pcm = self._cache.get(clip_id)
        if pcm is None:
            try:
                self.preload(clip_id, file_path)
            except Exception:
                return False
            with self._lock:
                pcm = self._cache.get(clip_id)
        if pcm is None or pcm.size == 0:
            return False

        gain = float(np.clip(volume, 0.0, 1.5))
        with self._lock:
            # Replace existing instance of the same clip to avoid ugly doubling
            self._playing = [p for p in self._playing if p.clip_id != clip_id]
            self._playing.append(_ActivePlay(clip_id=clip_id, samples=pcm, pos=0, gain=gain))
        return True

    def stop_all(self) -> None:
        with self._lock:
            self._playing.clear()

    def is_playing(self) -> bool:
        with self._lock:
            return bool(self._playing)

    def render(self, num_frames: int) -> np.ndarray:
        """Pull `num_frames` of mixed soundboard audio (called from audio callback)."""
        out = np.zeros(num_frames, dtype=np.float32)
        with self._lock:
            if not self._playing:
                return out
            remaining: list[_ActivePlay] = []
            master = self._master_volume
            for item in self._playing:
                avail = item.samples.size - item.pos
                take = min(num_frames, avail)
                if take > 0:
                    out[:take] += item.samples[item.pos : item.pos + take] * (item.gain * master)
                    item.pos += take
                if item.pos < item.samples.size:
                    remaining.append(item)
            self._playing = remaining
        return out
