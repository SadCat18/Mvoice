"""Abstract pluggable interface for all neural voice conversion backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ConversionParams:
    pitch_semitones: float = 0.0
    formant_shift: float = 0.0  # [-1.0, +1.0] -> maps to +-2.5 semitones vocal-tract formant shift
    index_rate: float = 0.30
    protect: float = 0.33
    rms_mix_rate: float = 0.25
    f0_method: str = "rmvpe"  # "rmvpe" | "fcpe"
    speaker_id: int = 0
    return_frames: int = 0  # 0 = full window; >0 = decode only final `return_frames` (10ms/frame) via skip_head


@dataclass(frozen=True)
class EngineCapabilities:
    name: str
    supports_realtime: bool = True
    supports_offline: bool = True
    supports_index: bool = True
    device_label: str = "CPU"


class BaseVoiceEngine(ABC):
    """Unified interface enabling seamless swapping between PyTorch RVC, ONNX/DirectML, and Zero-shot."""

    @property
    @abstractmethod
    def capabilities(self) -> EngineCapabilities:
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @abstractmethod
    def load_model(self, model_path: str, index_path: str = "") -> None:
        """Load voice model (and optional retrieval index) into the accelerator."""

    @abstractmethod
    def unload_model(self) -> None:
        """Release model weights and clear GPU/VRAM cache."""

    @abstractmethod
    def convert_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int,
        params: ConversionParams,
    ) -> np.ndarray:
        """Convert a mono float32 audio window and return mono float32 at `sample_rate`."""

    def convert_full(
        self,
        audio: np.ndarray,
        sample_rate: int,
        params: ConversionParams,
        progress_cb=None,
    ) -> np.ndarray:
        """Convert an offline audio array in overlapped chunks to prevent VRAM OOM."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        chunk_sec = 8.0
        overlap_sec = 0.5
        chunk_len = int(sample_rate * chunk_sec)
        overlap = int(sample_rate * overlap_sec)

        if x.size <= chunk_len:
            if progress_cb:
                progress_cb(0.2)
            out = self.convert_chunk(x, sample_rate, params)
            if progress_cb:
                progress_cb(1.0)
            return out[: x.size]

        step = chunk_len - overlap
        out = np.zeros(x.size, dtype=np.float32)
        fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
        pos = 0
        total_steps = max(1, (x.size + step - 1) // step)
        idx = 0

        while pos < x.size:
            end = min(x.size, pos + chunk_len)
            seg = x[pos:end]
            conv = self.convert_chunk(seg, sample_rate, params)[: seg.size]
            if pos == 0:
                out[: conv.size] = conv
            else:
                ov = min(overlap, conv.size, x.size - pos)
                out[pos : pos + ov] = out[pos : pos + ov] * (1.0 - fade[:ov]) + conv[:ov] * fade[:ov]
                if conv.size > ov:
                    out[pos + ov : pos + conv.size] = conv[ov:]
            pos += step
            idx += 1
            if progress_cb:
                progress_cb(min(1.0, idx / total_steps))
        return out
