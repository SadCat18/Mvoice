"""Thread-safe Soundboard clip loader, loop support, progress telemetry, ducking, and local preview."""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

from mvoice.audio.devices import list_audio_devices, resolve_device_id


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
    loop: bool = False


class SoundboardEngine:
    """Low-latency RAM-cached soundboard mixer with looping, ducking, and progress reporting."""

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._cache: dict[str, np.ndarray] = {}
        self._playing: list[_ActivePlay] = []
        self._master_volume: float = 0.9

        # Smooth voice-activated audio ducking state
        self._duck_target: float = 1.0
        self._duck_gain: float = 1.0

        # Standalone local preview stream when live voice engine is stopped
        self._preview_stream: sd.OutputStream | None = None
        self._preview_clip_id: str = ""
        self._preview_pos: int = 0
        self._preview_loop: bool = False
        self._preview_samples: np.ndarray | None = None

    def set_sample_rate(self, sample_rate: int) -> None:
        with self._lock:
            if sample_rate != self.sample_rate:
                self.sample_rate = sample_rate
                self._cache.clear()
                self._playing.clear()

    def set_master_volume(self, volume: float) -> None:
        with self._lock:
            self._master_volume = float(np.clip(volume, 0.0, 1.5))

    def set_ducking(self, speaking: bool, enabled: bool = True, duck_level: float = 0.38) -> None:
        """Notify soundboard whether the user is currently speaking so BGM ducks smoothly."""
        target = float(np.clip(duck_level, 0.1, 1.0)) if (enabled and speaking) else 1.0
        with self._lock:
            self._duck_target = target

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
        if self._preview_clip_id == clip_id:
            self.stop_local_preview()

    def stop_clip(self, clip_id: str) -> None:
        with self._lock:
            self._playing = [p for p in self._playing if p.clip_id != clip_id]
        if self._preview_clip_id == clip_id:
            self.stop_local_preview()

    def is_clip_playing(self, clip_id: str) -> bool:
        with self._lock:
            if any(p.clip_id == clip_id for p in self._playing):
                return True
            if self._preview_clip_id == clip_id and self._preview_samples is not None:
                return True
        return False

    def play(
        self,
        clip_id: str,
        file_path: str | Path,
        volume: float = 0.85,
        loop: bool = False,
    ) -> bool:
        """Trigger playback of a clip (toggle off if a looping clip is already playing)."""
        with self._lock:
            if loop and any(p.clip_id == clip_id for p in self._playing):
                self._playing = [p for p in self._playing if p.clip_id != clip_id]
                return True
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
            self._playing = [p for p in self._playing if p.clip_id != clip_id]
            self._playing.append(
                _ActivePlay(clip_id=clip_id, samples=pcm, pos=0, gain=gain, loop=loop)
            )
        return True

    def play_local_preview(
        self,
        clip_id: str,
        file_path: str | Path,
        volume: float = 0.85,
        loop: bool = False,
        device_id: int | None = None,
        device_name: str = "",
    ) -> bool:
        """Play clip directly to local headphones/speakers when real-time stream is stopped."""
        if loop and self._preview_clip_id == clip_id and self._preview_samples is not None:
            self.stop_local_preview()
            return True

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

        self.stop_local_preview()
        _, outs = list_audio_devices(prefer_wasapi=True)
        target_dev = resolve_device_id(outs, device_id, device_name, prefer_virtual=False)
        if target_dev is None:
            return False
        info = sd.query_devices(target_dev, kind="output")
        ch = min(2, max(1, int(info["max_output_channels"])))
        gain = float(np.clip(volume * self._master_volume, 0.0, 1.5))
        data = np.clip(pcm * gain, -1.0, 1.0).astype(np.float32)

        with self._lock:
            self._preview_clip_id = clip_id
            self._preview_samples = data
            self._preview_pos = 0
            self._preview_loop = loop

        def _cb(outdata: np.ndarray, frames: int, time_info, status) -> None:
            out = np.zeros(frames, dtype=np.float32)
            done = False
            with self._lock:
                buf = self._preview_samples
                pos = self._preview_pos
                is_loop = self._preview_loop
                if buf is None or buf.size == 0:
                    done = True
                else:
                    written = 0
                    while written < frames:
                        avail = buf.size - pos
                        if avail <= 0:
                            if is_loop:
                                pos = 0
                                avail = buf.size
                            else:
                                done = True
                                break
                        take = min(frames - written, avail)
                        out[written : written + take] = buf[pos : pos + take]
                        pos += take
                        written += take
                    self._preview_pos = pos
                    if done:
                        self._preview_samples = None
                        self._preview_clip_id = ""
            outdata[:] = out[:, None]
            if done:
                raise sd.CallbackStop()

        try:
            self._preview_stream = sd.OutputStream(
                device=target_dev,
                samplerate=self.sample_rate,
                channels=ch,
                dtype="float32",
                latency="low",
                callback=_cb,
            )
            self._preview_stream.start()
            return True
        except Exception:
            self.stop_local_preview()
            return False

    def stop_local_preview(self) -> None:
        stream = self._preview_stream
        self._preview_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        with self._lock:
            self._preview_samples = None
            self._preview_clip_id = ""
            self._preview_pos = 0
            self._preview_loop = False

    def stop_all(self) -> None:
        with self._lock:
            self._playing.clear()
        self.stop_local_preview()

    def is_playing(self) -> bool:
        with self._lock:
            return bool(self._playing) or (self._preview_samples is not None)

    def get_playback_progress(self) -> dict[str, float]:
        """Return `{clip_id: 0.0..1.0}` for every currently playing clip."""
        prog: dict[str, float] = {}
        with self._lock:
            for item in self._playing:
                if item.samples.size > 0:
                    prog[item.clip_id] = min(1.0, item.pos / float(item.samples.size))
            if self._preview_samples is not None and self._preview_samples.size > 0 and self._preview_clip_id:
                prog[self._preview_clip_id] = min(
                    1.0, self._preview_pos / float(self._preview_samples.size)
                )
        return prog

    def render(self, num_frames: int) -> np.ndarray:
        """Pull `num_frames` of mixed soundboard audio with smooth voice ducking."""
        out = np.zeros(num_frames, dtype=np.float32)
        with self._lock:
            if not self._playing:
                return out
            remaining: list[_ActivePlay] = []
            master = self._master_volume
            for item in self._playing:
                written = 0
                buf = item.samples
                g = item.gain * master
                while written < num_frames:
                    avail = buf.size - item.pos
                    if avail <= 0:
                        if item.loop:
                            item.pos = 0
                            avail = buf.size
                        else:
                            break
                    take = min(num_frames - written, avail)
                    out[written : written + take] += buf[item.pos : item.pos + take] * g
                    item.pos += take
                    written += take
                if item.loop or item.pos < buf.size:
                    remaining.append(item)
            self._playing = remaining

            # Smooth audio ducking ramp (fast duck when speaking, smooth recovery when silent)
            start_d = self._duck_gain
            target_d = self._duck_target
            alpha = 0.30 if target_d < start_d else 0.06
            end_d = start_d + alpha * (target_d - start_d)
            self._duck_gain = end_d

        if abs(end_d - start_d) > 1e-4:
            out *= np.linspace(start_d, end_d, num_frames, dtype=np.float32)
        elif abs(end_d - 1.0) > 1e-4:
            out *= end_d
        return out
